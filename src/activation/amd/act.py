# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl

FP8_MAX = tl.constexpr(448.0)  # largest finite float8_e4m3fn


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _div(x, d):
    """x / d for finite d > 0 as a reciprocal plus one Markstein correction step.

    An IEEE fp32 division is ~10 VALU instructions (v_div_scale/fmas/fixup) and was the bulk of
    the work in these bandwidth-bound kernels. The correction makes the result match the
    correctly rounded quotient. Known difference: when 1/d is below the smallest normal float (d
    above ~8.5e37) the hardware flushes the reciprocal, so a result of magnitude < 1e-36 comes out
    as zero (only silu at gate in about [-88.7, -87.3] reaches that). Triton's fma carries nsz, so
    the sign of a zero result is not preserved either: x = -0.0 gives +0.0. Both only change the sign
    of values that are zero to within 1e-36."""
    r = _rcp(d)
    q = x * r
    return tl.fma(tl.fma(-d, q, x), r, q)


@triton.jit
def _silu_mul(gate, up, USE_BF16_MUL: tl.constexpr):
    den = 1.0 + tl.exp(-gate)
    # exp(-gate) overflows to inf for gate below about -88.7, where gate / inf is exactly -0; the
    # correction step would turn that into NaN, so that case is selected explicitly.
    silu = tl.where(den == float("inf"), -0.0, _div(gate, tl.minimum(den, 3.4028234e38)))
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
    TILES: tl.constexpr,
    LCM: tl.constexpr,
    USE_BF16_MUL: tl.constexpr,
    HAS_VALID_ROWS: tl.constexpr,
    MASKED: tl.constexpr,
    EVEN: tl.constexpr,
):
    # Column tiles fastest: the programs resident at once cover whole, contiguous rows rather than
    # one narrow column stripe of many rows. Row-major order is 8-17% faster at 4K-64K rows.
    cols = tl.program_id(0) % TILES * BLOCK + tl.arange(0, BLOCK)
    if MASKED:
        # Grid (capacity * TILES, num_experts): the expert is a grid coordinate, so the validity
        # check needs one scalar load and no integer division before the data loads can issue.
        row_in_expert = tl.program_id(0) // TILES
        if row_in_expert >= tl.load(NUM_PER_EXPERT + tl.program_id(1)):
            return
        row = tl.program_id(1) * CAPACITY + row_in_expert
    else:
        row = tl.program_id(0) // TILES
    if HAS_VALID_ROWS:
        if row >= tl.load(VALID_ROWS):
            return
    mask = cols < INTER
    base = X + row.to(tl.int64) * (2 * INTER)
    if EVEN:
        gate = tl.load(base + cols, cache_modifier=LCM).to(tl.float32)
        up = tl.load(base + INTER + cols, cache_modifier=LCM).to(tl.float32)
    else:
        gate = tl.load(base + cols, mask, other=0, cache_modifier=LCM).to(tl.float32)
        up = tl.load(base + INTER + cols, mask, other=0, cache_modifier=LCM).to(tl.float32)
    value = _silu_mul(gate, up, USE_BF16_MUL) * tl.load(SCALE)
    # Saturate like the CUDA conversion; a plain cast turns out-of-range values into NaN.
    value = tl.minimum(tl.maximum(value, -FP8_MAX), FP8_MAX)
    if EVEN:
        tl.store(OUT + row.to(tl.int64) * INTER + cols, value.to(tl.float8e4nv))
    else:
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
    TILES: tl.constexpr,
    LCM: tl.constexpr,
    HAS_VALID_ROWS: tl.constexpr,
    MASKED: tl.constexpr,
    EVEN: tl.constexpr,
):
    tile = tl.program_id(0) % TILES
    if MASKED:
        row_in_expert = tl.program_id(0) // TILES
        if row_in_expert >= tl.load(NUM_PER_EXPERT + tl.program_id(1)):
            return
        row = tl.program_id(1) * CAPACITY + row_in_expert
    else:
        row = tl.program_id(0) // TILES
    if HAS_VALID_ROWS:
        if row >= tl.load(VALID_ROWS):
            return
    groups: tl.constexpr = BLOCK // 128
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    base = X + row.to(tl.int64) * (2 * INTER)
    if EVEN:  # whole blocks only: no column mask, so the loads vectorise to 16 bytes
        gate = tl.load(base + cols, cache_modifier=LCM).to(tl.float32)
        up = tl.load(base + INTER + cols, cache_modifier=LCM).to(tl.float32)
    else:
        gate = tl.load(base + cols, mask, other=0, cache_modifier=LCM).to(tl.float32)
        up = tl.load(base + INTER + cols, mask, other=0, cache_modifier=LCM).to(tl.float32)
    value = _silu_mul(gate, up, False)
    blocks = tl.reshape(value, (groups, 128))
    scale = tl.max(tl.abs(blocks), 1) / FP8_MAX
    quantized = _div(blocks, scale[:, None] + 1e-8)
    quantized = tl.reshape(quantized, (BLOCK,))
    if EVEN:
        tl.store(OUT + row.to(tl.int64) * INTER + cols, quantized.to(tl.float8e4nv))
    else:
        tl.store(OUT + row.to(tl.int64) * INTER + cols, quantized.to(tl.float8e4nv), mask)
    group_ids = tile * groups + tl.arange(0, groups)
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


_SMALL_PROBLEM = 1 << 21  # elements; below this the kernels are launch bound


def _small(inter, rows):
    return rows * inter <= _SMALL_PROBLEM


def _load_modifier(inter, rows):
    """Cache modifier of the gate / up loads: non-temporal (".cg" sets the nt and sc0 bits on
    gfx950) once the problem is large. The input is read exactly once, and streaming it keeps it
    from evicting the stores: 5-15% faster at 4K+ rows, but 5-10% slower when launch bound."""
    return "" if _small(inter, rows) else ".cg"


def _tile_config(inter, rows, min_block):
    """(BLOCK, num_warps) of the SwiGLU + FP8 kernels.

    Large problems: 512-wide single-wave programs (8 elements per lane, one 16-byte load each for
    gate and up). Many small programs, ordered row by row, keep the most memory requests in flight,
    and 512 divides the common intermediate sizes (4608, 7168, 12288), so there is no masked tail.
    On MI355 this is 10-40% faster than 1024-4096-wide programs of 4 waves (the 4608 case was
    padded to 8192 lanes per row). Up to about 2M elements the kernel is launch bound and fewer
    4-wave programs are 3-8% faster."""
    if _small(inter, rows):
        return max(min(1024, triton.next_power_of_2(inter)), min_block), 4
    return max(min(512, triton.next_power_of_2(inter)), min_block), 1


def _pertensor_launch_config(inter, rows):
    """(BLOCK, num_warps) for the per-tensor quantisation kernels."""
    return _tile_config(inter, rows, 1)


def _blockwise_launch_config(inter, rows):
    """(BLOCK, num_warps) for the per-128 quantisation kernels (a program holds whole groups)."""
    return _tile_config(inter, rows, 128)


def act_mul_and_quant_async(out, x, scale, use_bf16_mul, valid_rows=None):
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    block, warps = _pertensor_launch_config(inter, rows)
    nontemporal = _load_modifier(inter, rows)
    with torch.cuda.device(x.device):
        tiles = triton.cdiv(inter, block)
        _act_mul_quant_kernel[(rows * tiles,)](
            out,
            x,
            scale,
            valid_rows,
            None,
            1,
            inter,
            block,
            tiles,
            nontemporal,
            use_bf16_mul,
            valid_rows is not None,
            False,
            inter % block == 0,
            num_warps=warps,
        )


def masked_act_mul_and_quant_async(out, x, scale, num_per_expert):
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    capacity = rows // num_per_expert.numel()
    block, warps = _pertensor_launch_config(inter, rows)
    nontemporal = _load_modifier(inter, rows)
    with torch.cuda.device(x.device):
        tiles = triton.cdiv(inter, block)
        _act_mul_quant_kernel[(capacity * tiles, num_per_expert.numel())](
            out,
            x,
            scale,
            None,
            num_per_expert,
            capacity,
            inter,
            block,
            tiles,
            nontemporal,
            False,
            False,
            True,
            inter % block == 0,
            num_warps=warps,
        )


def masked_act_mul_and_blockwise_quant_async(out, out_scale, x, num_per_expert):
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    capacity = rows // num_per_expert.numel()
    block, warps = _blockwise_launch_config(inter, rows)
    lcm = _load_modifier(inter, rows)
    tiles = triton.cdiv(inter, block)
    with torch.cuda.device(x.device):
        _act_mul_blockwise_quant_kernel[(capacity * tiles, num_per_expert.numel())](
            out, out_scale, x, None, num_per_expert, capacity, inter, block, tiles, lcm, False, True,
            inter % block == 0, num_warps=warps,
        )  # fmt: skip


def act_mul_and_blockwise_quant_async(out, out_scale, x, valid_rows):
    """SwiGLU + per-128 FP8 quantization of the first valid_rows[0] rows (device scalar)."""
    rows, width = x.shape
    inter = width // 2
    if not rows or not inter:
        return
    block, warps = _blockwise_launch_config(inter, rows)
    lcm = _load_modifier(inter, rows)
    tiles = triton.cdiv(inter, block)
    with torch.cuda.device(x.device):
        _act_mul_blockwise_quant_kernel[(rows * tiles,)](
            out, out_scale, x, valid_rows, None, 1, inter, block, tiles, lcm, True, False,
            inter % block == 0, num_warps=warps,
        )  # fmt: skip


def scaled_fp8_quant_async(out, x, scale):
    numel = x.numel()
    block = 4096
    with torch.cuda.device(x.device):
        _scaled_quant_kernel[(triton.cdiv(numel, block),)](out, x, scale, numel, block, num_warps=4)
