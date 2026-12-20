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
    STORE_CM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    x = tl.load(X + row * HIDDEN + cols, mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN + eps)
    y = x * inv_rms * tl.load(W + cols, mask, other=0.0).to(tl.float32)
    # Divide by the scale as a multiply by its reciprocal, and saturate like the CUDA conversion.
    q = tl.minimum(tl.maximum(y * (1.0 / tl.load(SCALE)), -FP8_MAX), FP8_MAX)
    tl.store(OUT + row * HIDDEN + cols, q.to(tl.float8e4nv), mask, cache_modifier=STORE_CM)
    if IS_MOE:
        tl.store(OUT_FP32 + row * HIDDEN + cols, y, mask, cache_modifier=STORE_CM)
        q2 = tl.minimum(tl.maximum(y * (1.0 / tl.load(SCALE + 1)), -FP8_MAX), FP8_MAX)
        tl.store(OUT2 + row * HIDDEN + cols, q2.to(tl.float8e4nv), mask, cache_modifier=STORE_CM)


@triton.jit
def _norm_chunk(
    x, w_ptr, cols, inv_rms, inv_scale, OUT, OUT_FP32, OUT2, row, HIDDEN: tl.constexpr, base,
    SCALE, IS_MOE: tl.constexpr, STORE_CM: tl.constexpr,
):  # fmt: skip
    y = x * inv_rms * tl.load(w_ptr + cols).to(tl.float32)
    q = tl.minimum(tl.maximum(y * inv_scale, -FP8_MAX), FP8_MAX)
    tl.store(OUT + row * HIDDEN + base + cols, q.to(tl.float8e4nv), cache_modifier=STORE_CM)
    if IS_MOE:
        tl.store(OUT_FP32 + row * HIDDEN + base + cols, y, cache_modifier=STORE_CM)
        q2 = tl.minimum(tl.maximum(y * (1.0 / tl.load(SCALE + 1)), -FP8_MAX), FP8_MAX)
        tl.store(OUT2 + row * HIDDEN + base + cols, q2.to(tl.float8e4nv), cache_modifier=STORE_CM)


@triton.jit
def _rmsnorm_scale_chunked_kernel(
    X,
    W,
    OUT,
    OUT_FP32,
    OUT2,
    SCALE,
    eps,
    HIDDEN: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    IS_MOE: tl.constexpr,
    STORE_CM: tl.constexpr,
):
    """RMSNorm for a hidden size that is not a power of two: the row is split into up to three
    power-of-two chunks (5120 = 4096 + 1024) instead of padding it to the next power of two, which
    left a third of the lanes of a 5120 row idle. The sum of squares is accumulated chunk by chunk,
    so it can differ from the padded tree sum in the last bit."""
    row = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, C0)
    x0 = tl.load(X + row * HIDDEN + cols0).to(tl.float32)
    ss = tl.sum(x0 * x0, 0)
    cols1 = tl.arange(0, C1)
    x1 = tl.load(X + row * HIDDEN + C0 + cols1).to(tl.float32)
    ss += tl.sum(x1 * x1, 0)
    if C2 > 0:
        cols2 = tl.arange(0, C2 if C2 > 0 else 1)
        x2 = tl.load(X + row * HIDDEN + C0 + C1 + cols2).to(tl.float32)
        ss += tl.sum(x2 * x2, 0)
    inv_rms = tl.rsqrt(ss / HIDDEN + eps)
    inv_scale = 1.0 / tl.load(SCALE)
    _norm_chunk(
        x0, W, cols0, inv_rms, inv_scale, OUT, OUT_FP32, OUT2, row, HIDDEN, 0, SCALE, IS_MOE,
        STORE_CM,
    )  # fmt: skip
    _norm_chunk(
        x1, W + C0, cols1, inv_rms, inv_scale, OUT, OUT_FP32, OUT2, row, HIDDEN, C0, SCALE, IS_MOE,
        STORE_CM,
    )  # fmt: skip
    if C2 > 0:
        _norm_chunk(
            x2, W + C0 + C1, cols2, inv_rms, inv_scale, OUT, OUT_FP32, OUT2, row, HIDDEN, C0 + C1,
            SCALE, IS_MOE, STORE_CM,
        )  # fmt: skip


_WRITE_THROUGH_MIN_ROWS = 256  # MoE variant only
_CHUNKED_MIN_ROWS = 1024  # below this the padded kernel is 12-25% faster (D=5120, 512 rows)


def _pow2_chunks(hidden):
    """Descending powers of two that sum to hidden (its set bits)."""
    return [1 << b for b in range(hidden.bit_length() - 1, -1, -1) if hidden >> b & 1]


def _chunked_warps(hidden):
    # One row per program: small rows want one wave, 5K-6K rows two (swept on MI355; more is slower).
    return 1 if hidden <= 3072 else 2


def rmsnorm_with_scale_async(x, weight, scale, eps, is_moe, out, out_fp32, out2):
    rows, hidden = x.shape
    if not rows:
        return
    # Write-through stores are 4-50% faster from 512 rows on and for the static output at any row
    # count; the three-output MoE variant loses 1-4% at 1-64 rows (the outputs are never read back).
    store_cm = ".wt" if (not is_moe or rows >= _WRITE_THROUGH_MIN_ROWS) else ""
    block = triton.next_power_of_2(hidden)
    chunks = _pow2_chunks(hidden)
    if (
        (block - hidden) * 4 >= block
        and hidden >= 1024
        and len(chunks) <= 3
        and rows >= _CHUNKED_MIN_ROWS
    ):
        c = chunks + [0] * (3 - len(chunks))
        with torch.cuda.device(x.device):
            _rmsnorm_scale_chunked_kernel[(rows,)](
                x,
                weight,
                out,
                out_fp32,
                out2,
                scale,
                eps,
                hidden,
                c[0],
                c[1],
                c[2],
                is_moe,
                store_cm,
                num_warps=_chunked_warps(hidden),
            )
        return
    warps = 1 if block <= 512 else (4 if block <= 4096 else 8)
    with torch.cuda.device(x.device):
        _rmsnorm_scale_kernel[(rows,)](
            x,
            weight,
            out,
            out_fp32,
            out2,
            scale,
            eps,
            hidden,
            block,
            is_moe,
            store_cm,
            num_warps=warps,
        )
