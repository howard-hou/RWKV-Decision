"""Fit only the position-invariant (PI) Choice readout on frozen features."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from ..adapter import Adapter
from ..backbone import RWKV7
from ..files import ADAPTER, BACKBONE, records, sha256
from ..model import DecisionModel, select_device, tokenizer
from ..prompts import TEMPERATURE, branches, document_text
from .losses import distribution

Features = tuple[Tensor, Tensor, Tensor]


@torch.no_grad()
def features(model: DecisionModel, rows: list[dict]) -> Features:
    xs, ys = [], []
    for i, row in enumerate(rows, 1):
        q = row["question"]
        plan = branches(q)
        if plan.kind != "slot" or len(set(plan.prompts)) != len(plan.keys):
            raise ValueError("PI fitting requires distinct descriptions and presentation IDs")
        target = distribution(q, plan.keys)
        x = torch.empty(len(plan.keys), model.adapter.mean.numel())
        doc = model.prefill(row["state"])
        for indices, hidden in model.branch_features(doc, plan.prompts):
            x[indices] = model.adapter.normalize(hidden).cpu()
        if not x.isfinite().all():
            raise ValueError(f"Non-finite features at row {i}")
        xs.append(x)
        ys.append(target)
        if i % 100 == 0:
            print(f"Encoded {i}/{len(rows)}", flush=True)
    return (
        pad_sequence(xs, batch_first=True).double(),
        pad_sequence(ys, batch_first=True).double(),
        pad_sequence([torch.ones_like(y, dtype=torch.bool) for y in ys], batch_first=True),
    )


def objective(weight: Tensor, data: Features) -> Tensor:
    x, y, mask = data
    logits = (x @ weight) / TEMPERATURE
    normalizer = torch.logsumexp(logits.masked_fill(~mask, -torch.inf), dim=1)
    return (normalizer - (y * logits).sum(1)).mean()


def fit(prior: Tensor, train: Features, validation: Features) -> tuple[Tensor, dict]:
    """Fit on CPU in float64. Select shrinkage using validation CE after FP32 rounding."""
    prior = prior.detach().cpu().double()

    def candidate(l2: float):
        weight = prior.clone().requires_grad_()
        opt = torch.optim.LBFGS([weight], max_iter=100, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = objective(weight, train) + 0.5 * l2 * (weight - prior).square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        trained = weight.detach().float()
        val_ce = float(objective(trained.double(), validation))
        if not torch.isfinite(trained).all() or not math.isfinite(val_ce):
            raise ValueError("Non-finite PI solution")
        return trained, {"l2": l2, "val_ce": val_ce}

    return min(
        (candidate(v) for v in (0.1, 1.0, 10.0, 100.0, 1000.0)), key=lambda r: r[1]["val_ce"]
    )


def load_splits(train: Path, validation: Path) -> tuple[list[dict], list[dict]]:
    seen = set()
    splits = []
    for path, split in ((train, "train"), (validation, "validation")):
        rows = list(records(path))
        if not rows:
            raise ValueError(f"Empty {split} split")
        for row in rows:
            if row.get("split", split) != split:
                raise ValueError(f"Unexpected split in {path}")
            state = document_text(row["state"])
            if state in seen:
                raise ValueError("Repeated document in PI training or validation")
            seen.add(state)
        splits.append(rows)
    return splits[0], splits[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--base", type=Path, default=ADAPTER, help="DS08 or PI adapter")
    parser.add_argument("--backbone", type=Path, default=BACKBONE)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--out", type=Path, required=True, help="New .safetensors file")
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".safetensors":
        parser.error("--out must be a new .safetensors file")
    torch.set_num_threads(4)
    train, validation = load_splits(args.train, args.validation)
    device = select_device(args.device)
    adapter = Adapter.load(args.base, with_pi=False).to(device)
    model = DecisionModel(RWKV7.load(args.backbone, device), adapter, tokenizer())
    weight, metrics = fit(
        adapter.head.weight[0], features(model, train), features(model, validation)
    )
    tensors = {**adapter.cpu().state_dict(), "slot_head.weight": weight[None]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    print(
        json.dumps(
            {
                "train": len(train),
                "validation": len(validation),
                **metrics,
                "sha256": sha256(args.out),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
