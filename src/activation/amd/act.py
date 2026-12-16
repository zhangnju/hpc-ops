# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl

FP8_MAX = tl.constexpr(448.0)  # largest finite float8_e4m3fn


@triton.jit
def _silu_mul(gate, up, USE_BF16_MUL: tl.constexpr):
    silu = gate / (1.0 + tl.exp(-gate))
    if USE_BF16_MUL:
        # The reference rounds silu(gate) to bf16, multiplies in bf16 and widens again.
        return (silu.to(tl.bfloat16).to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)
    return silu * up


@triton.jit
def _act_mul_quant_kernel(
    OUT,
    X,
    SCALE,
    VALID_ROWS,
    NUM_PER_EXPERT,
    CAPACITY,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_BF16_MUL: tl.constexpr,
    HAS_VALID_ROWS: tl.constexpr,
    MASKED: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if HAS_VALID_ROWS:
        if row >= tl.load(VALID_ROWS):
            return
    if MASKED:
        if row % CAPACITY >= tl.load(NUM_PER_EXPERT + row // CAPACITY):
            return
    mask = cols < INTER
    base = X + row.to(tl.int64) * (2 * INTER)
    gate = tl.load(base + cols, mask, other=0).to(tl.float32)
    up = tl.load(base + INTER + cols, mask, other=0).to(tl.float32)
    value = _silu_mul(gate, up, USE_BF16_MUL) * tl.load(SCALE)
    # Saturate like the CUDA conversion; a plain cast turns out-of-range values into NaN.
    value = tl.minimum(tl.maximum(value, -FP8_MAX), FP8_MAX)
    tl.store(OUT + row.to(tl.int64) * INTER + cols, value.to(tl.float8e4nv), mask)


@triton.jit
def _act_mul_blockwise_quant_kernel(
    OUT,
    OUT_SCALE,
    X,
    VALID_ROWS,
    NUM_PER_EXPERT,
    CAPACITY,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_VALID_ROWS: tl.constexpr,
    MASKED: tl.constexpr,
):
    row = tl.program_id(0)
    if HAS_VALID_ROWS:
        if row >= tl.load(VALID_ROWS):
            return
    if MASKED:
        if row % CAPACITY >= tl.load(NUM_PER_EXPERT + row // CAPACITY):
            return
    groups: tl.constexpr = BLOCK // 128
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    base = X + row.to(tl.int64) * (2 * INTER)
    gate = tl.load(base + cols, mask, other=0).to(tl.float32)
    up = tl.load(base + INTER + cols, mask, other=0).to(tl.float32)
    value = _silu_mul(gate, up, False)
    blocks = tl.reshape(value, (groups, 128))
    scale = tl.max(tl.abs(blocks), 1) / FP8_MAX
    quantized = blocks / (scale[:, None] + 1e-8)
    quantized = tl.reshape(quantized, (BLOCK,))
    tl.store(OUT + row.to(tl.int64) * INTER + cols, quantized.to(tl.float8e4nv), mask)
    group_ids = tl.program_id(1) * groups + tl.arange(0, groups)
    tl.store(
        OUT_SCALE + row.to(tl.int64) * (INTER // 128) + group_ids, scale, group_ids < INTER // 128
    )


@triton.jit
def _scaled_quant_kernel(OUT, X, SCALE, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    value = tl.load(X + offsets, mask, other=0).to(tl.float32) * (1.0 / tl.load(SCALE))
    value = tl.minimum(tl.maximum(value, -FP8_MAX), FP8_MAX)
    tl.store(OUT + offsets, value.to(tl.float8e4nv), mask)


def act_mul_and_quant_async(out, x, scale, use_bf16_mul, valid_rows=None):
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    block = min(1024, triton.next_power_of_2(inter))
    with torch.cuda.device(x.device):
        _act_mul_quant_kernel[(rows, triton.cdiv(inter, block))](
            out,
            x,
            scale,
            valid_rows,
            None,
            1,
            inter,
            block,
            use_bf16_mul,
            valid_rows is not None,
            False,
            num_warps=4,
        )


def masked_act_mul_and_quant_async(out, x, scale, num_per_expert):
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    capacity = rows // num_per_expert.numel()
    block = min(1024, triton.next_power_of_2(inter))
    with torch.cuda.device(x.device):
        _act_mul_quant_kernel[(rows, triton.cdiv(inter, block))](
            out,
            x,
            scale,
            None,
            num_per_expert,
            capacity,
            inter,
            block,
            False,
            False,
            True,
            num_warps=4,
        )


def masked_act_mul_and_blockwise_quant_async(out, out_scale, x, num_per_expert):
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    capacity = rows // num_per_expert.numel()
    block = max(min(1024, triton.next_power_of_2(inter)), 128)
    with torch.cuda.device(x.device):
        _act_mul_blockwise_quant_kernel[(rows, triton.cdiv(inter, block))](
            out,
            out_scale,
            x,
            None,
            num_per_expert,
            capacity,
            inter,
            block,
            False,
            True,
            num_warps=4,
        )


def act_mul_and_blockwise_quant_async(out, out_scale, x, valid_rows):
    """SwiGLU + per-128 FP8 quantization of the first valid_rows[0] rows (device scalar)."""
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    block = max(min(1024, triton.next_power_of_2(inter)), 128)
    with torch.cuda.device(x.device):
        _act_mul_blockwise_quant_kernel[(rows, triton.cdiv(inter, block))](
            out, out_scale, x, valid_rows, None, 1, inter, block, True, False, num_warps=4
        )


def scaled_fp8_quant_async(out, x, scale):
    numel = x.numel()
    block = 4096
    with torch.cuda.device(x.device):
        _scaled_quant_kernel[(triton.cdiv(numel, block),)](out, x, scale, numel, block, num_warps=4)
