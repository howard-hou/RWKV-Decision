"""Cyclic Choice probes. Compare answer content, not the displayed answer key."""

import math
from collections.abc import Iterator

from ..model import DecisionModel
from ..prompts import indexed


def rotate(question: dict, shift: int, *, slots: bool) -> tuple[dict, dict]:
    options = question["criteria"]
    keys = list(options)
    shifted = keys[shift:] + keys[:shift]
    if slots and (not indexed(options) or len({v.strip() for v in options.values()}) != len(keys)):
        raise ValueError("Slot probes require presentation IDs and distinct descriptions")
    # For order, move whole pairs. For slots, keep the keys and move only the content.
    back = dict(zip(keys if slots else shifted, shifted, strict=True))
    variant = {
        "type": "choice",
        "instructions": question["instructions"],
        "criteria": {k: options[original] for k, original in back.items()},
    }
    return variant, back


def observation(keys: list[str], target: str, aligned: list[dict]) -> dict:
    return {
        "gold": keys.index(target),
        "picks": [keys.index(a["choice"]) for a in aligned],
        "probabilities": [[a["p"][k] for k in keys] for a in aligned],
    }


def probe(model: DecisionModel, case: dict, *, slots: bool) -> Iterator[dict]:
    questions = {k: q for k, q in case["questions"].items() if q["type"] == "choice"}
    sizes = {len(q["criteria"]) for q in questions.values()}
    if len(sizes) != 1:
        raise ValueError("Each position case must contain Choice questions with a common K")
    document = model.prefill(case["state"])
    samples = {k: [] for k in questions}
    for shift in range(sizes.pop()):
        edits = {k: rotate(q, shift, slots=slots) for k, q in questions.items()}
        answers = model.predict_from_state(document, {k: edit[0] for k, edit in edits.items()})
        for name, (_, back) in edits.items():
            ans = answers[name]
            samples[name].append(
                {
                    "choice": back[ans["choice"]],
                    "p": {back[k]: p for k, p in ans["probabilities"].items()},
                }
            )
    for name, q in questions.items():
        yield observation(list(q["criteria"]), q["target"], samples[name])


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No Choice observations")
    flips = original = robust = varied = presentations = 0
    mean_acc = tv = worst = 0.0
    for r in rows:
        gold, picks, probs = r["gold"], r["picks"], r["probabilities"]
        k = len(picks)
        if k < 2 or gold not in range(k) or len(probs) != k:
            raise ValueError("Expected a valid target and K presentations")
        for pick, p in zip(picks, probs, strict=True):
            if (
                len(p) != k
                or pick not in range(k)
                or p[pick] != max(p)
                or min(p) < 0
                or not math.isclose(sum(p), 1, abs_tol=1e-6)
            ):
                raise ValueError("Invalid aligned prediction")
        presentations += k
        flips += len(set(picks)) > 1
        original += picks[0] == gold
        robust += all(pick == gold for pick in picks)
        mean_acc += picks.count(gold) / k
        varied += any(p != probs[0] for p in probs[1:])
        for p in probs[1:]:
            diff = [abs(a - b) for a, b in zip(probs[0], p, strict=True)]
            tv += sum(diff) / (2 * (k - 1))
            worst = max(worst, max(diff))
    return {
        "n": len(rows),
        "presentations": presentations,
        "flips": flips,
        "flip_rate": flips / len(rows),
        "varying_distributions": varied,
        "mean_tvd": tv / len(rows),
        "max_delta_p": worst,
        "original_correct": original,
        "mean_shift_accuracy": mean_acc / len(rows),
        "all_shifts_correct": robust,
    }
