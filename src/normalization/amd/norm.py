# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl

FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _rmsnorm_scale_kernel(
    X,
    W,
    OUT,
    OUT_FP32,
    OUT2,
    SCALE,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_MOE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    x = tl.load(X + row * HIDDEN + cols, mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN + eps)
    y = x * inv_rms * tl.load(W + cols, mask, other=0.0).to(tl.float32)
    # Divide by the scale as a multiply by its reciprocal, and saturate like the CUDA conversion.
    q = tl.minimum(tl.maximum(y * (1.0 / tl.load(SCALE)), -FP8_MAX), FP8_MAX)
    tl.store(OUT + row * HIDDEN + cols, q.to(tl.float8e4nv), mask)
    if IS_MOE:
        tl.store(OUT_FP32 + row * HIDDEN + cols, y, mask)
        q2 = tl.minimum(tl.maximum(y * (1.0 / tl.load(SCALE + 1)), -FP8_MAX), FP8_MAX)
        tl.store(OUT2 + row * HIDDEN + cols, q2.to(tl.float8e4nv), mask)


def rmsnorm_with_scale_async(x, weight, scale, eps, is_moe, out, out_fp32, out2):
    rows, hidden = x.shape
    if not rows:
        return
    block = triton.next_power_of_2(hidden)
    warps = 1 if block <= 512 else (4 if block <= 4096 else 8)
    with torch.cuda.device(x.device):
        _rmsnorm_scale_kernel[(rows,)](
            x, weight, out, out_fp32, out2, scale, eps, hidden, block, is_moe, num_warps=warps
        )
