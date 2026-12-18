"""Inference-only RWKV-7 recurrence for Apple GPUs (PyTorch 2.8+)."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _shader():
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;

        // Each lane owns one value column. Siblings read the same immutable
        // prefix but never share an accumulator or write to the prefix.
        kernel void branch(
            device const bfloat4 *r, device const bfloat4 *w, device const bfloat4 *k,
            device const bfloat *v, device const bfloat4 *a, device const bfloat4 *b,
            device const float *prefix, device bfloat *out, device float *last,
            constant int &T, constant int &H, constant int &read_prefix,
            constant int &save_state, uint tid [[thread_position_in_grid]]) {
            uint row = tid / (H * 64), head = (tid / 64) % H, col = tid % 64;
            float4 s[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint p = (head * 64 + j * 4) * 64 + col;
                s[j] = read_prefix ? float4(prefix[p], prefix[p+64], prefix[p+128], prefix[p+192]) : 0.f;
            }
            for (int t = 0; t < T; ++t) {
                uint offset = ((row * T + t) * H + head) * 16;
                float4 sa = 0.f, y = 0.f;
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    sa += s[j] * float4(a[offset+j]);
                float d = dot(sa, float4(1.f)), value = float(v[offset * 4 + col]);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float4 decay = exp(-0.6065306597f / (1.f + exp(-float4(w[offset+j]))));
                    s[j] = s[j] * decay + (float4(b[offset+j]) * d + float4(k[offset+j]) * value);
                    y += s[j] * float4(r[offset+j]);
                }
                out[offset * 4 + col] = bfloat(dot(y, float4(1.f)));
            }
            if (save_state) {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    for (int i = 0; i < 4; ++i)
                        last[((row * H + head) * 64 + j * 4 + i) * 64 + col] = s[j][i];
            }
        }
    """)


def branch_wkv(args, initial=None, *, save_state=True):
    """Read independent rows from zero or from one shared, read-only prefix."""
    r = args[0]
    batch, length, heads, width = r.shape
    if (
        len(args) != 6
        or not r.numel()
        or width != 64
        or r.device.type != "mps"
        or any(
            x.shape != r.shape or x.dtype != torch.bfloat16 or x.device != r.device for x in args
        )
    ):
        raise ValueError("Expected six matching [B,T,H,64] Metal bf16 inputs")
    if torch.is_grad_enabled() and any(x.requires_grad for x in args):
        raise ValueError("Metal branch kernel is inference only")
    out = torch.empty_like(r, memory_format=torch.contiguous_format)
    if initial is not None and (
        initial.shape != (1, heads, 64, 64)
        or initial.dtype != torch.float32
        or initial.device != r.device
    ):
        raise ValueError("Expected one FP32 document state on the same device")
    # Metal requires a buffer binding even if the kernel never accesses it.
    save_state = initial is None and save_state
    state = torch.empty(
        (batch, heads, 64, 64) if save_state else (1,), dtype=torch.float32, device=r.device
    )
    prefix = state if initial is None else initial.contiguous()
    _shader().branch(
        *(x.contiguous() for x in args),
        prefix,
        out,
        state,
        length,
        heads,
        int(initial is not None),
        int(save_state),
        threads=batch * heads * width,
        group_size=64,
    )
    return out, state if save_state else None
