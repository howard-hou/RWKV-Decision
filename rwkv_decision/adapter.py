"""The DS08 rank-8 prompt adapter and its two scalar readouts."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F


class PromptLoRA(nn.Module):
    def __init__(self, layers: int, width: int):
        super().__init__()
        self.down = nn.Parameter(torch.empty(layers, 4, 8, width))
        self.up = nn.Parameter(torch.zeros(layers, 4, width, 8))
        self.ffn_key_down = nn.Parameter(torch.empty(layers, 8, width))
        self.ffn_key_up = nn.Parameter(torch.zeros(layers, 4 * width, 8))
        self.ffn_val_down = nn.Parameter(torch.empty(layers, 8, 4 * width))
        self.ffn_val_up = nn.Parameter(torch.zeros(layers, width, 8))
        for weight in (self.down, self.ffn_key_down, self.ffn_val_down):
            bound = weight.size(-1) ** -0.5
            nn.init.uniform_(weight, -bound, bound)

    def forward(self, x: Tensor, layer: int, projection: int) -> Tensor:
        # TimeMix R/K/V/O followed by ChannelMix key/value. Alpha / rank = 16 / 8.
        if projection < 4:
            down, up = self.down[layer, projection], self.up[layer, projection]
        elif projection == 4:
            down, up = self.ffn_key_down[layer], self.ffn_key_up[layer]
        else:
            down, up = self.ffn_val_down[layer], self.ffn_val_up[layer]
        return (F.linear(F.linear(x.float(), down), up) * 2).to(x.dtype)


class Adapter(nn.Module):
    def __init__(self, *, with_pi: bool, layers: int = 24, width: int = 2048):
        super().__init__()
        self.tail = PromptLoRA(layers, width)
        self.token = nn.Embedding(1, width)
        self.head = nn.Linear(width, 1)
        self.slot_head = nn.Linear(width, 1, bias=False) if with_pi else None
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(()))

    @classmethod
    def load(cls, path: Path, *, with_pi: bool) -> "Adapter":
        if not path.is_file():
            raise FileNotFoundError(
                f"No local adapter at {path}. Supply a SafeTensors file or train one "
                "with the README quick start. The downloader only fetches the backbone."
            )
        tensors = load_file(str(path))
        if not with_pi:
            # Refit from a local adapter without leaking the fitted PI solution.
            tensors.pop("slot_head.weight", None)
        if any(t.dtype != torch.float32 or not t.isfinite().all() for t in tensors.values()):
            raise ValueError("Expected finite FP32 adapter weights")
        model = cls(with_pi=with_pi)
        model.load_state_dict(tensors, strict=True)
        if model.scale.item() <= 0:
            raise ValueError("Invalid feature scale")
        return model

    def normalize(self, hidden: Tensor) -> Tensor:
        return (hidden.float() - self.mean) / self.scale

    def forward(self, hidden: Tensor, *, slot: bool = False) -> Tensor:
        head = self.slot_head if slot else self.head
        if head is None:
            raise ValueError("Indexed Choice requires the fitted PI head")
        return head(self.normalize(hidden)).squeeze(-1)
