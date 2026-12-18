"""Strict, question-weighted scoring on the deduplicated Lite split."""

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import groupby


def _prediction(question, answer, labels):
    kind = question["type"]
    if answer.get("refused") or answer.get("type") != kind:
        raise ValueError("Missing or refused answer")
    if kind == "noul":
        p = float(answer["noul"])
        if not 0 <= p <= 1:
            raise ValueError("Invalid binary probability")
        return {"pick": int(p >= 0.5), "confidence": max(p, 1 - p), "positive": p}

    probs = answer["probabilities"]
    if probs.keys() != set(labels) or not math.isclose(sum(probs.values()), 1.0, abs_tol=1e-6):
        raise ValueError("Invalid distribution")
    if not all(0 <= p <= 1 for p in probs.values()):
        raise ValueError("Invalid probability")
    if kind == "choice":
        key = answer["choice"]
        return {"pick": labels[key], "confidence": probs[key]}
    # Exact accuracy uses the mode; quadratic kappa uses the rounded expectation.
    mode = max(probs, key=probs.__getitem__)
    return {"pick": int(mode), "confidence": probs[mode], "rounded": round(answer["score"])}


def observations(cases: list[dict], predictions: Iterable[dict]) -> Iterator[dict]:
    """Export only scoring inputs, replacing group names and Choice keys with integers."""
    groups = {k: i for i, k in enumerate(sorted({c["group_id"] for c in cases}))}
    codes = {}
    for case, pred in zip(cases, predictions, strict=True):
        if case["case_id"] != pred["case_id"]:
            raise ValueError("Case and prediction order differ")
        for name, question in case["questions"].items():
            target = question.get("target")
            if target is None or question.get("abstention_expected"):
                continue
            kind = question["type"]
            labels = {}
            if kind == "choice":
                labels = {k: codes.setdefault(k, len(codes)) for k in question["criteria"]}
                gold = labels[target]
            elif kind == "score":
                labels = {str(i): i for i in range(len(question["criteria"]))}
                gold = round(target)
            elif kind == "noul":
                gold = int(target)
            else:
                raise ValueError(f"Unknown question type: {kind}")
            try:
                result = _prediction(question, pred["answers"][name], labels)
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                result = {"pick": -1, "confidence": 0.0}
            yield {"group": groups[case["group_id"]], "type": kind, "gold": gold, **result}


def _interval(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["pick"] == r["gold"])
    if len(groups) < 2:
        return None
    totals = [(sum(values), len(values)) for _, values in sorted(groups.items())]
    rng = random.Random(0)
    samples = []
    for _ in range(2000):
        hits = count = 0
        for _ in totals:
            h, n = rng.choice(totals)
            hits += h
            count += n
        samples.append(hits / count)
    samples.sort()
    tail = len(samples) // 40
    return [samples[tail], samples[-tail - 1]]


def _accuracy(rows):
    hits = 0
    bins = [0.0] * 10
    for r in rows:
        hit = r["pick"] == r["gold"]
        hits += hit
        confidence = r["confidence"]
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence outside [0, 1]")
        bins[min(9, int(confidence * 10))] += hit - confidence
    return {
        "n": len(rows),
        "correct": hits,
        "accuracy": hits / len(rows),
        "ece": sum(map(abs, bins)) / len(rows),
    }


def _macro_f1(rows):
    actual = Counter(r["gold"] for r in rows)
    predicted = Counter(r["pick"] for r in rows)
    hits = Counter(r["gold"] for r in rows if r["gold"] == r["pick"])
    return sum(2 * hits[k] / (actual[k] + predicted[k]) for k in actual) / len(actual)


def _auroc(rows):
    negatives = positives = wins = 0
    pairs = sorted((r["positive"], r["gold"]) for r in rows if r["pick"] != -1)
    for _, group in groupby(pairs, key=lambda p: p[0]):
        labels = [y for _, y in group]
        pos = sum(labels)
        neg = len(labels) - pos
        wins += pos * (negatives + 0.5 * neg)
        negatives += neg
        positives += pos
    return wins / (negatives * positives) if negatives and positives else None


def _qwk(rows):
    pairs = [(r["gold"], r["rounded"]) for r in rows if r["pick"] != -1]
    if not pairs:
        return None
    observed = sum((a - b) ** 2 for a, b in pairs)
    # The common quadratic weight scale cancels in observed / expected disagreement.
    expected = sum(a * a + b * b for a, b in pairs)
    expected -= 2 * sum(a for a, _ in pairs) * sum(b for _, b in pairs) / len(pairs)
    return 1 - observed / expected if expected else 1.0


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No labeled Lite questions")
    result = {
        **_accuracy(rows),
        "invalid": sum(r["pick"] == -1 for r in rows),
        "groups": len({r["group"] for r in rows}),
        "ci95": _interval(rows),
    }
    for kind, name, metric in (
        ("choice", "macro_f1", _macro_f1),
        ("noul", "auroc", _auroc),
        ("score", "qwk", _qwk),
    ):
        subset = [r for r in rows if r["type"] == kind]
        if subset:
            result[kind] = {**_accuracy(subset), name: metric(subset)}
    return result
