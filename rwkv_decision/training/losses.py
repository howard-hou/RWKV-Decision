"""Question-level targets and the four DS08 objectives."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..prompts import TEMPERATURE


def distribution(question: dict, keys: list[str]) -> Tensor:
    """Put label mass in prompt order. Fractional scores interpolate adjacent levels."""
    soft = question.get("target_distribution")
    if soft is not None:
        if not soft.keys() <= set(keys) or any(
            p < 0 or not math.isfinite(p) for p in soft.values()
        ):
            raise ValueError("Invalid soft labels")
        if abs(sum(soft.values()) - 1) > 1e-3:
            raise ValueError("Target mass must sum to one")
        target = torch.tensor([soft.get(key, 0.0) for key in keys], dtype=torch.float32)
        return target / target.sum()

    value = question.get("target")
    if value is None:
        raise ValueError("Each training question needs a target or target_distribution")
    if question["type"] == "choice":
        value = keys.index(value)
    elif question["type"] == "noul" and not isinstance(value, bool):
        raise ValueError("Noul targets must be boolean")
    if not 0 <= value <= len(keys) - 1:
        raise ValueError("Target outside the rubric")
    target = torch.zeros(len(keys))
    i = math.floor(value)
    target[i] = 1 - (value - i)
    if value > i:
        target[i + 1] = value - i
    return target


def decision_loss(scores: Tensor, target: Tensor, channel: str) -> Tensor:
    logits = scores / TEMPERATURE
    ce = F.cross_entropy(logits, target)
    if channel == "score":
        cdf = logits.softmax(0).cumsum(0)[:-1]
        return ce + 2 * (cdf - target.cumsum(0)[:-1]).square().mean()
    return ce


def rank_loss(scores: Tensor, labels: Tensor) -> Tensor:
    """Multi-positive InfoNCE: positives compete only with negatives, not each other."""
    losses = []
    for logits, row in zip(scores / TEMPERATURE, labels, strict=True):
        positive = row.bool()
        if not positive.any() or positive.all():
            continue
        pos = logits[positive]
        negatives = torch.logsumexp(logits[~positive], dim=0)
        losses.append((torch.logaddexp(pos, negatives) - pos).mean())
    return torch.stack(losses).mean() if losses else scores.sum() * 0
