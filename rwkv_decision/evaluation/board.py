"""Recompute the release leaderboard using only de-identified numeric observations."""

from pathlib import Path

from ..files import records
from . import lite, position, retrieval

SCORERS = {
    "lite": lite.summarize,
    "slots": position.summarize,
    "order": position.summarize,
    "typed": position.summarize,
    "retrieval": retrieval.summarize,
}


def replay(directory: Path) -> dict:
    return {
        name: score(list(records(directory / f"{name}.jsonl"))) for name, score in SCORERS.items()
    }


def leaderboard(results: dict) -> str:
    acc = results["lite"]
    lo, hi = acc["ci95"]
    rank = results["retrieval"]
    lines = [
        "# Final leaderboard",
        "",
        "**RWKV-7 V2-H1-PI-64k** | G1l 1.5B | MPS, BF16 projections, FP32 recurrence",
        "",
        "[Protocol and limitations](README.md) | [Scoring records](records/)",
        "",
        "## Lite",
        "",
        "| Split | Correct / labeled | Accuracy | ECE | Secondary metric |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| **All** | {acc['correct']:,} / {acc['n']:,} | **{acc['accuracy']:.2%}** | "
        f"{acc['ece']:.4f} | 95% CI [{lo:.2%}, {hi:.2%}] |",
    ]
    for key, metric, label in (
        ("choice", "macro_f1", "Macro F1"),
        ("noul", "auroc", "AUROC"),
        ("score", "qwk", "QWK"),
    ):
        r = acc[key]
        lines.append(
            f"| {key.title()} | {r['correct']:,} / {r['n']:,} | {r['accuracy']:.2%} | "
            f"{r['ece']:.4f} | {label} {r[metric]:.4f} |"
        )
    lines += [
        "",
        "## Position bias",
        "",
        "| Probe | Presentations | Flips / questions | Mean TVD | Correct at every shift |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("slots", "Fixed IDs"), ("order", "Whole pairs"), ("typed", "Typed pairs")):
        r = results[key]
        lines.append(
            f"| {label} | {r['presentations']:,} | {r['flips']} / {r['n']} | "
            f"{r['mean_tvd']:.5f} | {r['all_shifts_correct']} / {r['n']} |"
        )
    lines += [
        "",
        "## Retrieval",
        "",
        "| Source | Complete hits / groups | Recall@3 |",
        "| :--- | ---: | ---: |",
    ]
    for key, label in (
        ("squad", "SQuAD"),
        ("musique", "MuSiQue"),
        ("hotpot", "HotpotQA"),
        ("marco", "MS MARCO"),
    ):
        r = rank["sources"][key]
        lines.append(f"| {label} | {r['hits']} / {r['n']} | {r['recall_at_3']:.1%} |")
    lines += [
        f"| **Source macro** | {rank['n']:,} groups | **{rank['recall_at_3']:.1%}** |",
        "",
        "Regenerate from the repository root: `python -m rwkv_decision.evaluation replay --markdown`.",
    ]
    return "\n".join(lines)
