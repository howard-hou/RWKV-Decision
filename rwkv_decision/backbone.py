"""Frozen, vocabulary-head-free RWKV-7. Adapted from BlinkDL/RWKV-LM (Apache-2.0)."""

from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .adapter import Adapter, PromptLoRA
from .wkv import HEAD, wkv

LayerState = tuple[Tensor, Tensor, Tensor]
Document = tuple[LayerState, ...]


def groups(sequences: Sequence[list[int]], budget: int = 3072) -> Iterator[list[int]]:
    """Bound padded tokens without truncating any sequence or its learned final token."""
    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]))
    start = 0
    while start < len(order):
        size = max(1, budget // (len(sequences[order[start]]) + 1))
        yield order[start : start + size]
        start += size


def _norm(x, weights, name):
    return F.layer_norm(x, (x.size(-1),), weights[name + ".weight"], weights[name + ".bias"])


def _shift(x, previous):
    if previous is None:
        return F.pad(x[:, :-1], (0, 0, 1, 0)) - x
    return torch.cat((previous.expand(len(x), -1, -1), x[:, :-1]), dim=1) - x


def _block(
    weights: dict[str, Tensor],
    layer: int,
    x: Tensor,
    first: Tensor | None,
    tail: PromptLoRA | None,
    positions: tuple[Tensor, Tensor] | None,
    past: LayerState | None,
) -> tuple[Tensor, Tensor, LayerState | None]:
    def project(t, name, index):
        base = F.linear(t, weights[name + ".weight"])
        if tail is None:
            return base
        if positions is None:
            return base + tail(t, layer, index)
        return base.index_put(positions, tail(t[positions], layer, index), accumulate=True)

    batch, length, width = x.shape

    def heads(t):
        return t.reshape(batch, length, width // HEAD, HEAD)

    y = _norm(x, weights, "ln1")
    delta = _shift(y, past[0] if past else None)
    xr, xw, xk, xv, xa, xg = (y + delta * weights["att.x_" + c] for c in "rwkvag")
    r = project(xr, "att.receptance", 0)
    k = project(xk, "att.key", 1)
    v = project(xv, "att.value", 2)
    if first is None:
        first = v
    else:
        mix = (weights["att.v0"] + xv @ weights["att.v1"] @ weights["att.v2"]).sigmoid()
        v = v + (first - v) * mix
    decay = weights["att.w0"] + (xw @ weights["att.w1"]).tanh() @ weights["att.w2"]
    alpha = (weights["att.a0"] + xa @ weights["att.a1"] @ weights["att.a2"]).sigmoid()
    gate = (xg @ weights["att.g1"]).sigmoid() @ weights["att.g2"]
    kk = F.normalize(heads(k * weights["att.k_k"]), dim=-1)
    k = heads(k * (1 + (alpha - 1) * weights["att.k_a"]))
    r, v = heads(r), heads(v)
    out, state = wkv(
        (r, heads(decay), k, v, -kk, kk * heads(alpha)),
        initial=past[2] if past else None,
        save_state=tail is None,
    )
    out = F.group_norm(
        out.reshape(batch * length, width),
        width // HEAD,
        weights["att.ln_x.weight"],
        weights["att.ln_x.bias"],
        eps=64e-5,
    )
    skip = v * (r * k * weights["att.r_k"]).sum(-1, keepdim=True)
    x = x + project((out.reshape_as(x) + skip.reshape_as(x)) * gate, "att.output", 3)
    z = _norm(x, weights, "ln2")
    saved = (y[:, -1:].clone(), z[:, -1:].clone(), state) if state is not None else None
    z = z + _shift(z, past[1] if past else None) * weights["ffn.x_k"]
    key = project(z, "ffn.key", 4).relu().square()
    return x + project(key, "ffn.value", 5), first, saved


class RWKV7:
    def __init__(self, weights: dict[str, Tensor], device: str):
        self.device = torch.device(device)
        dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.blocks: list[dict[str, Tensor]] = [{} for name in weights if name.endswith(".att.r_k")]
        self.output = {}
        for name, tensor in weights.items():
            if name.startswith("blocks."):
                _, index, key = name.split(".", 2)
                self.blocks[int(index)][key] = tensor.detach().to(self.device, dtype)
            elif name.startswith("ln_out."):
                self.output[name] = tensor.detach().to(self.device, dtype)
        self.embedding = weights["emb.weight"].detach().to(self.device, dtype)

    @classmethod
    def load(cls, path: Path, device: str) -> "RWKV7":
        weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if (
            weights["emb.weight"].shape != (65536, 2048)
            or sum(name.endswith(".att.r_k") for name in weights) != 24
        ):
            raise ValueError("Expected the 24-layer RWKV-7 G1l 1.5B backbone")
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        return cls(weights, device)

    @torch.no_grad()
    def prefill(self, ids: list[int]) -> Document:
        """Cache only the frozen prefix: two shifts and one WKV matrix per layer."""
        if not ids:
            raise ValueError("Empty document")
        x = self.embedding[torch.tensor(ids, device=self.device)][None]
        x = _norm(x, self.blocks[0], "ln0")
        states, first = [], None
        for i, block in enumerate(self.blocks):
            x, first, saved = _block(block, i, x, first, None, None, None)
            states.append(saved)
        return tuple(states)

    def features(
        self,
        rows: list[list[int]],
        adapter: Adapter,
        *,
        document: Document | None = None,
        starts: list[int] | None = None,
        recompute: bool = False,
    ) -> Tensor:
        """Score suffixes on a cached prefix, or full rows with explicit suffix boundaries."""
        if not rows or (document is None) == (starts is None):
            raise ValueError("Provide non-empty rows and exactly one of document or starts")
        lengths = [len(row) for row in rows]
        width = max(lengths) + 1
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=self.device)
        last = (
            torch.arange(len(rows), device=self.device),
            torch.tensor(lengths, device=self.device),
        )
        x = F.embedding(ids, self.embedding)
        x = x.index_put(last, adapter.token.weight.to(x).expand(len(rows), -1))
        positions = None
        if starts is not None:
            # Apply all six LoRA projections to the suffix and decision token only.
            indices = []
            for i, (start, end) in enumerate(zip(starts, lengths, strict=True)):
                if not 0 <= start <= end:
                    raise ValueError("Invalid suffix start")
                indices.extend((i, j) for j in range(start, end + 1))
            positions = torch.tensor(indices, device=self.device).unbind(1)
        x = _norm(x, self.blocks[0], "ln0")
        first = None
        for i, block in enumerate(self.blocks):
            past = document[i] if document is not None else None
            args = (block, i, x, first, adapter.tail, positions, past)
            if recompute and torch.is_grad_enabled():
                x, first, _ = checkpoint(_block, *args, use_reentrant=False)
            else:
                x, first, _ = _block(*args)
        return _norm(x[last], self.output, "ln_out").float()
