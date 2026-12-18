"""Complete-evidence Recall@3, macro-averaged across sources."""

import math
from collections import defaultdict
from collections.abc import Iterator

import torch

from ..model import DecisionModel
from ..prompts import passages


def evaluate(model: DecisionModel, rows: list[dict]) -> Iterator[dict]:
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        pairs = [(r["q"], doc) for r in batch for doc in passages(r)]
        scores = model.score_passages(pairs)
        offset = 0
        for row in batch:
            end = offset + len(row["docs"])
            yield {"source": row["src"], "labels": row["y"], "scores": scores[offset:end]}
            offset = end


def summarize(rows: list[dict]) -> dict:
    hits = defaultdict(list)
    for row in rows:
        labels, scores = row["labels"], row["scores"]
        if (
            len(labels) != len(scores)
            or len(labels) < 3
            or not set(labels) <= {0, 1}
            or not all(map(math.isfinite, scores))
        ):
            raise ValueError("Expected matching binary labels and finite passage scores")
        if not 1 <= sum(labels) <= 3:
            continue
        top = torch.tensor(scores, dtype=torch.float32).topk(3).indices.tolist()
        hits[row["source"]].append(sum(labels[i] for i in top) == sum(labels))
    if not hits:
        raise ValueError("No eligible retrieval groups")
    sources = {
        src: {"n": len(values), "hits": sum(values), "recall_at_3": sum(values) / len(values)}
        for src, values in hits.items()
    }
    return {
        "n": sum(v["n"] for v in sources.values()),
        "recall_at_3": sum(v["recall_at_3"] for v in sources.values()) / len(sources),
        "sources": sources,
    }
