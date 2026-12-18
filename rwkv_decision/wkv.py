"""RWKV-7 recurrence. States are FP32 matrices indexed by key, then value."""

from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.utils.cpp_extension import load

from .metal import branch_wkv

HEAD = 64
CHUNK = 16


@cache
def _cuda_kernel():
    root = Path(__file__).with_name("cuda")
    flags = [f"-D_N_={HEAD}", f"-D_CHUNK_LEN_={CHUNK}"]
    load(
        name="rwkv_decision_wkv",
        sources=[str(root / p) for p in ("binding.cpp", "rwkv7_clampw.cu")],
        extra_cflags=flags,
        extra_cuda_cflags=[*flags, "-O3", "--use_fast_math"],
        is_python_module=False,
    )
    return torch.ops.rwkv_decision_wkv.run


class _CudaWKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        y, state, sa = _cuda_kernel()(list(args))
        ctx.save_for_backward(*args, state, sa)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        *args, state, sa = ctx.saved_tensors
        return tuple(_cuda_kernel()([*args, dy.contiguous(), state, sa]))


def _reference(r, w, k, v, a, b, initial):
    batch, length, heads, width = r.shape
    state = r.new_zeros(batch, heads, width, width) if initial is None else initial
    decay = (-0.6065306597126334 * w.sigmoid()).exp()
    outputs = []
    for t in range(length):
        sa = (state * a[:, t, :, :, None]).sum(-2, keepdim=True)
        state = (
            state * decay[:, t, :, :, None]
            + b[:, t, :, :, None] * sa
            + k[:, t, :, :, None] * v[:, t, :, None, :]
        )
        outputs.append((state * r[:, t, :, :, None]).sum(-2))
    return torch.stack(outputs, dim=1), state


def wkv(
    args: tuple[Tensor, ...], *, initial: Tensor | None, save_state: bool
) -> tuple[Tensor, Tensor | None]:
    """Run a full sequence or branch independent rows from a read-only prefix."""
    r = args[0]
    if r.device.type == "mps":
        return branch_wkv(args, initial=initial, save_state=save_state)
    if r.is_cuda and initial is None:
        # Zero writes and -inf decay logits make padding an identity transition.
        length = r.size(1)
        pad = (0, 0, 0, 0, 0, -length % CHUNK)
        xs = [
            F.pad(t, pad, value=-torch.inf if i == 1 and save_state else 0.0).contiguous()
            for i, t in enumerate(args)
        ]
        if save_state:
            out, state, _ = _cuda_kernel()(xs)
            return out[:, :length], state[:, :, -1].clone()
        return _CudaWKV.apply(*xs)[:, :length], None
    # The CUDA training kernel starts from zero. Use the same recurrence as
    # CPU for short CUDA suffixes, broadcasting the prefix on the first update.
    out, state = _reference(*(x.float() for x in args), initial)
    return out.to(r.dtype), state if save_state else None
