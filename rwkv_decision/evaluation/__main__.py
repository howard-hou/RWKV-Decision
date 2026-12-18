"""Run live decisions or replay the published scoring records without model weights."""

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

import torch

from ..files import ADAPTER, BACKBONE, records, sha256
from ..model import DecisionModel
from . import lite, position, retrieval
from .board import SCORERS, leaderboard, replay


def evaluate(model: DecisionModel, mode: str, cases: list[dict]) -> list[dict]:
    if mode == "retrieval":
        return list(retrieval.evaluate(model, cases))
    if mode == "lite":
        if len({r["case_id"] for r in cases}) != len(cases):
            raise ValueError("Lite expects one row per unique case_id")
        predictions = (
            {"case_id": r["case_id"], "answers": model.predict(r["state"], r["questions"])}
            for r in cases
        )
        return list(lite.observations(cases, predictions))
    return [obs for c in cases for obs in position.probe(model, c, slots=mode == "slots")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    offline = sub.add_parser("replay", help="Recompute metrics without inference")
    offline.add_argument("--records", type=Path, default=Path("results/records"))
    offline.add_argument("--markdown", action="store_true", help="Print the final leaderboard")
    live = argparse.ArgumentParser(add_help=False)
    live.add_argument("--data", type=Path, required=True)
    live.add_argument("--backbone", type=Path, default=BACKBONE)
    live.add_argument("--adapter", type=Path, default=ADAPTER)
    live.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    live.add_argument("--limit", type=int, help="First N input cases, for smoke runs only")
    live.add_argument("--save", type=Path, help="Write scoring rows to a new JSONL file")
    for name, help_text in (
        ("lite", "Labeled decisions with grouped confidence intervals"),
        ("slots", "Rotate descriptions under fixed presentation keys"),
        ("order", "Rotate whole key/value pairs, including Typed Decisions"),
        ("retrieval", "Complete evidence in the top three passages"),
    ):
        sub.add_parser(name, parents=[live], help=help_text)
    args = parser.parse_args()
    if args.mode == "replay":
        report = replay(args.records)
        if args.markdown:
            print(leaderboard(report))
            return
    else:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.save and (args.save.exists() or args.save.suffix != ".jsonl"):
            parser.error("--save must be a new .jsonl file")
        cases = list(islice(records(args.data), args.limit))
        if not cases:
            parser.error("Empty evaluation file")
        torch.set_num_threads(4)
        model = DecisionModel.from_pretrained(args.backbone, args.adapter, device=args.device)
        print(f"{args.mode}: {len(cases)} cases on {model.network.device}", file=sys.stderr)
        rows = evaluate(model, args.mode, cases)
        report = {
            "mode": args.mode,
            "device": str(model.network.device),
            "cases": len(cases),
            "limit": args.limit,
            "data_sha256": sha256(args.data),
            "adapter_sha256": sha256(args.adapter),
            "metrics": SCORERS[args.mode](rows),
        }
        if args.save:
            args.save.parent.mkdir(exist_ok=True, parents=True)
            with args.save.open("x", encoding="utf-8") as stream:
                for row in rows:
                    print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
