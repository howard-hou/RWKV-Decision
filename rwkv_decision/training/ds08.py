"""Fine-tune the shared DS08 decision token, readout and prompt-span LoRA."""

import argparse
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import Tensor

from ..adapter import Adapter
from ..backbone import RWKV7, groups
from ..files import BACKBONE, INITIALIZER, SHA256, records, sha256
from ..model import tokenizer
from ..prompts import branches, document_text, passages, rank_prompt
from .losses import decision_loss, distribution, rank_loss

SHARD_SHA256 = "b8f5d95ec096d939f486eac72baa5e01c509fe046e99cdb3793271500a19bed6"
TEMPLATE_SWITCH = 1864
RATES = (3e-4, 1e-5, 5e-5)


@dataclass
class Example:
    rows: list[list[int]]
    starts: list[int]
    target: Tensor

    @property
    def width(self) -> int:
        return max(map(len, self.rows)) + 1


def encode(tok, batch: dict, *, initial: bool) -> list[Example]:
    items = []
    for row in batch["rows"]:
        if batch["channel"] == "rank":
            docs = [tok.encode(p) for p in passages(row)]
            suffix = tok.encode(rank_prompt(row["q"], initial_template=initial))
            if len(docs) != len(row["y"]) or not docs or not set(row["y"]) <= {0, 1}:
                raise ValueError("Expected a binary label per passage")
            items.append(
                Example([d + suffix for d in docs], list(map(len, docs)), torch.tensor(row["y"]))
            )
        else:
            question = row["question"]
            plan = branches(question, pi=False, initial_template=initial)
            if plan.kind != batch["channel"]:
                raise ValueError("Mixed channels in one batch")
            doc = tok.encode(document_text(row["state"]))
            rows = [doc + tok.encode(prompt) for prompt in plan.prompts]
            items.append(Example(rows, [len(doc)] * len(rows), distribution(question, plan.keys)))
    if not items:
        raise ValueError("Empty training batch")
    return items


def microbatches(items: list[Example], budget: int) -> Iterator[list[Example]]:
    """Keep every question's denominator intact and minimize padding."""
    part, count = [], 0
    for item in sorted(items, key=lambda x: x.width, reverse=True):
        if part and (count + len(item.rows)) * part[0].width > budget:
            yield part
            part, count = [], 0
        part.append(item)
        count += len(item.rows)
    if part:
        yield part


def _replay(
    chunks: list[list[int]],
    forward: Callable[[list[int]], Tensor],
    objective: Callable[[Tensor], Tensor],
) -> Tensor:
    """Differentiate one global loss, then replay each chunk with its exact logit gradient."""
    with torch.no_grad():
        parts = [forward(ids) for ids in chunks]
        order = torch.tensor([i for ids in chunks for i in ids], device=parts[0].device)
        scores = torch.cat(parts)[order.argsort()]
    loss = objective(scores.requires_grad_())
    (grad,) = torch.autograd.grad(loss, scores)
    for ids in chunks:
        forward(ids).backward(grad[ids])
    return loss.detach()


def backward(
    network: RWKV7, adapter: Adapter, items: list[Example], channel: str, budget: int
) -> float:
    def run(rows, starts, recompute=False):
        hidden = network.features(rows, adapter, starts=starts, recompute=recompute)
        return adapter(hidden)

    if channel == "rank":
        rows = [r for item in items for r in item.rows]
        starts = [s for item in items for s in item.starts]
        labels = torch.stack([item.target for item in items]).to(network.device)

        def rank_chunk(ids):
            part = [rows[i] for i in ids]
            return run(part, [starts[i] for i in ids], max(map(len, part)) >= min(1024, budget))

        return float(
            _replay(
                list(groups(rows, budget)),
                rank_chunk,
                lambda z: rank_loss(z.view_as(labels), labels),
            )
        )

    def typed_step(part):
        rows = [r for item in part for r in item.rows]
        starts = [s for item in part for s in item.starts]
        sizes = [len(item.rows) for item in part]
        targets = [item.target.to(network.device) for item in part]

        def objective(scores):
            losses = (
                decision_loss(z, y, channel)
                for z, y in zip(scores.split(sizes), targets, strict=True)
            )
            return sum(losses) / len(items)

        if len(rows) * part[0].width <= budget:
            loss = objective(run(rows, starts, part[0].width > 1024))
            loss.backward()
            return loss.detach().item()

        # One oversized question: keep original candidate order across the two passes.
        size = max(1, budget // part[0].width)
        chunks = [list(range(i, min(i + size, len(rows)))) for i in range(0, len(rows), size)]

        def forward(ids):
            return run([rows[i] for i in ids], [starts[i] for i in ids], True)

        return _replay(chunks, forward, objective).item()

    return sum(typed_step(part) for part in microbatches(items, budget))


def optimizer(adapter: Adapter) -> torch.optim.AdamW:
    modules = (adapter.head, adapter.token, adapter.tail)
    return torch.optim.AdamW(
        [{"params": m.parameters(), "lr": lr} for m, lr in zip(modules, RATES, strict=True)],
        weight_decay=0.0,
    )


def train(args: argparse.Namespace) -> None:
    init_path = args.init or (INITIALIZER if args.reference else None)
    signature = {
        "data": sha256(args.data),
        "init": sha256(init_path) if init_path is not None else None,
        "backbone": sha256(args.backbone),
        "reference": args.reference,
        "budget": args.micro_budget,
    }
    if args.reference and (
        signature["data"] != SHARD_SHA256
        or signature["init"] != SHA256[INITIALIZER]
        or signature["backbone"] != SHA256[BACKBONE]
    ):
        raise ValueError("Reference mode requires the pinned shard, DS08 initializer and backbone")
    args.out.mkdir(parents=True, exist_ok=True)
    resume = args.out / "resume.pt"
    dest = args.out / "adapter.safetensors"
    if not args.resume and (resume.exists() or dest.exists()):
        raise FileExistsError("Choose a new --out directory or pass --resume")
    torch.manual_seed(17)
    torch.set_num_threads(4)
    adapter = Adapter.load(init_path, with_pi=False) if init_path else Adapter(with_pi=False)
    adapter.to(args.device).train()
    opt = optimizer(adapter)
    last = 0
    if args.resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("Data, initial weights or training settings changed")
        adapter.load_state_dict(saved["adapter"])
        opt.load_state_dict(saved["optimizer"])
        last = saved["step"]

    def save(step):
        state = {
            "signature": signature,
            "step": step,
            "adapter": adapter.state_dict(),
            "optimizer": opt.state_dict(),
        }
        tmp = resume.with_suffix(".partial")
        torch.save(state, tmp)
        tmp.replace(resume)

    network, tok = RWKV7.load(args.backbone, args.device), tokenizer()
    step = 0
    for step, batch in enumerate(records(args.data), 1):
        if batch["step"] != step:
            raise ValueError(f"Expected contiguous steps, starting at 1; missing step {step}")
        if step > last:
            initial = args.reference and step <= TEMPLATE_SWITCH
            # The reference schedule resets AdamW and warms up again at the template switch.
            if args.reference and step == TEMPLATE_SWITCH + 1:
                opt = optimizer(adapter)
            age = step - TEMPLATE_SWITCH if args.reference and not initial else step
            for group, rate in zip(opt.param_groups, RATES, strict=True):
                group["lr"] = rate * min(age / 64, 1.0)
            budget = args.micro_budget
            if args.reference:
                budget = 1536 if TEMPLATE_SWITCH < step <= 7207 else 3072
            items = encode(tok, batch, initial=initial)
            opt.zero_grad(set_to_none=True)
            loss = backward(network, adapter, items, batch["channel"], budget)
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite loss at step {step}")
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step % 32 == 0 or step == last + 1:
                save(step)
                print(f"step={step} channel={batch['channel']} loss={loss:.6f}", flush=True)
        if args.max_steps == step:
            break
    if step < last or not step:
        raise ValueError("Empty shard or requested stop precedes the saved step")
    save(step)
    tmp = dest.with_suffix(".partial")
    save_file(adapter.cpu().state_dict(), str(tmp))
    tmp.replace(dest)
    print(f"Saved step {step} to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="DS08 batches (.jsonl or .jsonl.gz)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backbone", type=Path, default=BACKBONE)
    parser.add_argument(
        "--init",
        type=Path,
        help="Local adapter to fine-tune (default: fresh weights outside --reference)",
    )
    parser.add_argument("--resume", action="store_true", help="Continue from --out/resume.pt")
    parser.add_argument("--max-steps", type=int, help="Stop at this absolute step")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--micro-budget", type=int, default=3072, help="Padded tokens per microbatch")
    mode.add_argument(
        "--reference", action="store_true", help="Use the locked DS08 training schedule"
    )
    args = parser.parse_args()
    if args.micro_budget < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Training limits must be positive")
    train(args)


if __name__ == "__main__":
    main()
