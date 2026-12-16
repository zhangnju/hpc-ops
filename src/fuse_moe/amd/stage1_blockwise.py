# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

"""Stage 1 of the blockwise FP8 MoE in one kernel: gather + gate/up GEMM + SwiGLU + 128-block quantization.

The unfused path gathers the FP8 rows and their per-128 x scales into a grouped copy, runs the
blockwise GEMM into a bf16 [rows, 2I] intermediate, and a third kernel reads that back to apply SwiGLU
and quantize per 128 channels. Here a program owns one 128-wide block of the output: it computes the
gate tile and the matching up tile for the same rows (two accumulators, scaled per 128 of K like the
plain blockwise kernel), applies SwiGLU in registers, takes the per-row max over the 128 columns,
quantizes and writes the FP8 activation plus the per-128 scale the down GEMM consumes. The A rows and
their x scales are gathered by token index inside the loads. Rounding follows the unfused path: gate
and up are rounded to bf16 before the activation, the scale is amax / 448 and the value is divided
by (scale + 1e-8).
"""


import torch
import triton
import triton.language as tl

from hpc._amd.activation.act import FP8_MAX, _silu_mul, act_mul_and_blockwise_quant_async
from hpc._amd.group_gemm.group_gemm import (
    _MAX_BUFFER_BYTES,
    _locate_tile,
    _num_cus,
    _num_xcd,
    _padded_grid,
    _tile_coords,
    _xcd_run,
)


@triton.jit
def _stage1_blockwise_kernel(
    X,
    XS,
    W,
    WS,
    OUT,
    OUT_SCALE,
    LENGTHS,
    CU,
    IDX,
    I: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    BM: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XCD_RUN: tl.constexpr,
    WIDE_W: tl.constexpr,
):
    BK: tl.constexpr = 128
    BN: tl.constexpr = 128
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, I // BN, NUM_XCD, XCD_RUN
    )
    if not in_range:
        return
    group, row0, length, _ = _locate_tile(LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, 0, 0, GROUPS)
    if group >= GROUPS:
        return
    start = tl.load(CU + group).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    abs_rows = start + rows
    row_mask = rows < length
    src = tl.load(IDX + abs_rows, row_mask, other=0).to(tl.int64)
    cols = tile_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    a_ptrs = X + src[:, None] * K + ks[None, :]
    xs_ptrs = XS + src * (K // BK)
    # W is [groups, 2I, K]: gate rows first, then up rows.
    if WIDE_W:
        # Weights past 2 GiB: the expert's base is a 64-bit scalar and the in-expert offsets are 32-bit.
        gate_ptrs = W + group.to(tl.int64) * (2 * I) * K + cols[None, :] * K + ks[:, None]
    else:
        gate_ptrs = (
            W + group.to(tl.int64) * (2 * I) * K + cols[None, :].to(tl.int64) * K + ks[:, None]
        )
    up_ptrs = gate_ptrs + I * K
    # WS is [groups, 2I/128, KP]: one scale per 128x128 weight block.
    ws_gate = WS + (group.to(tl.int64) * (2 * I // BN) + tile_n) * KP
    ws_up = ws_gate + (I // BN) * KP
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    for kb in range(0, K // BK):
        a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
        xs = tl.load(xs_ptrs + kb, row_mask, other=0.0)
        bg = tl.load(gate_ptrs + kb * BK)
        bu = tl.load(up_ptrs + kb * BK)
        acc_g += tl.dot(a, bg) * (xs * tl.load(ws_gate + kb))[:, None]
        acc_u += tl.dot(a, bu) * (xs * tl.load(ws_up + kb))[:, None]
    gate = acc_g.to(tl.bfloat16).to(tl.float32)
    up = acc_u.to(tl.bfloat16).to(tl.float32)
    value = _silu_mul(gate, up, False)
    scale = tl.max(tl.abs(value), 1) / FP8_MAX
    quantized = value / (scale[:, None] + 1e-8)
    out = OUT + abs_rows[:, None] * I + cols[None, :]
    tl.store(out, quantized.to(tl.float8e4nv), row_mask[:, None])
    tl.store(OUT_SCALE + abs_rows * (I // BN) + tile_n, scale, row_mask)


@triton.jit
def _stage1_blockwise_gemm_kernel(
    X,
    XS,
    W,
    WS,
    GU,
    LENGTHS,
    CU,
    IDX,
    I: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    UNROLL: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XCD_RUN: tl.constexpr,
    WIDE_W: tl.constexpr,
):
    """Gather + gate/up GEMM only: bf16 [rows, 2I] (gate then up), narrow tiles for decode.

    The fused kernel's 128-column tile is what the 128-block quantization needs, which leaves a decode
    launch (a handful of experts) with fewer programs than CUs. Here a program owns BN <= 128 columns of
    gate and of up, and a separate kernel applies SwiGLU and the quantization.
    """
    BK: tl.constexpr = 128
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, I // BN, NUM_XCD, XCD_RUN
    )
    if not in_range:
        return
    group, row0, length, _ = _locate_tile(LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, 0, 0, GROUPS)
    if group >= GROUPS:
        return
    start = tl.load(CU + group).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    abs_rows = start + rows
    row_mask = rows < length
    src = tl.load(IDX + abs_rows, row_mask, other=0).to(tl.int64)
    cols = tile_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    a_ptrs = X + src[:, None] * K + ks[None, :]
    xs_ptrs = XS + src * (K // BK)
    if WIDE_W:
        gate_ptrs = W + group.to(tl.int64) * (2 * I) * K + cols[None, :] * K + ks[:, None]
    else:
        gate_ptrs = (
            W + group.to(tl.int64) * (2 * I) * K + cols[None, :].to(tl.int64) * K + ks[:, None]
        )
    up_ptrs = gate_ptrs + I * K
    ws_gate = WS + (group.to(tl.int64) * (2 * I // 128) + (tile_n * BN) // 128) * KP
    ws_up = ws_gate + (I // 128) * KP
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    for kb0 in range(0, K // BK, UNROLL):
        for u in tl.static_range(UNROLL):
            kb = kb0 + u
            a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
            xs = tl.load(xs_ptrs + kb, row_mask, other=0.0)
            bg = tl.load(gate_ptrs + kb * BK)
            bu = tl.load(up_ptrs + kb * BK)
            acc_g += tl.dot(a, bg) * (xs * tl.load(ws_gate + kb))[:, None]
            acc_u += tl.dot(a, bu) * (xs * tl.load(ws_up + kb))[:, None]
    out = GU + abs_rows[:, None] * (2 * I) + cols[None, :]
    tl.store(out, acc_g.to(tl.bfloat16), row_mask[:, None])
    tl.store(out + I, acc_u.to(tl.bfloat16), row_mask[:, None])


def can_fuse_stage1_blockwise(x, gate_up_weight, rows):
    """Operands are addressed with 32-bit buffer offsets, so each must stay under 2 GiB, and the
    output width must be a whole number of 128-blocks."""
    inter = gate_up_weight.shape[1] // 2
    return (
        rows > 0
        and inter % 128 == 0
        and x.shape[1] % 128 == 0
        and x.untyped_storage().size() <= _MAX_BUFFER_BYTES
        and 2 * inter * x.shape[1] <= _MAX_BUFFER_BYTES
        and rows * inter <= _MAX_BUFFER_BYTES
        # Weights past 2 GiB are addressed with plain 64-bit loads: that only pays for decode-sized
        # launches (past them the unfused path with 2 GiB windows is up to 10% faster).
        and (
            gate_up_weight.untyped_storage().size() <= _MAX_BUFFER_BYTES
            or _decode_split(rows, inter, x.device.index or 0)
        )
    )


def pick_stage1_blockwise_config(avg, groups, inter, device_index):
    """(BM, num_warps, num_stages) from the average rows per expert.

    Measured on MI355 (E=32, H=7168, I=2048; CUDA-graph us, T tokens x topk 8 -> avg = T / 4), best of
    16/32/64/128 rows x 2/4/8 waves x 2/3 stages. The weights are streamed once per M tile, so a small
    tile that just covers the group wins while the op is weight-bandwidth bound; from ~64 rows on, 128
    rows with 8 waves and 3 stages hides the loads better, except at ~128 rows where two 64-row tiles
    still win:
      T=32 (avg 8):  16x4x2 247    T=64:  64x4x2 253    T=128: 64x4x2 267   T=256: 128x8x3 361 (64x4x2 385)
      T=512: 64x4x2 543 (128x8x3 571)   T=1024: 128x8x3 853 (64x4x2 858)   T=4096: 128x8x3 2587 (2674)
    """
    if avg <= 8:
        return 16, 4, 2
    if avg < 48 or 96 <= avg < 192:
        return 64, 4, 2
    return 128, 8, 3


_SPLIT_BN = 32


def _decode_split(rows, inter, device_index):
    """Decode-sized launch: at most 4 CUs' worth of 128-column weight tiles (T <= 8 at topk 8, I = 2048)."""
    return rows * (inter // 128) <= 4 * _num_cus(device_index)


def stage1_blockwise_async(
    x,
    x_scale,
    gate_up_weight,
    gate_up_weight_scale,
    seqlens,
    cu_seqlens,
    tokens,
    out,
    out_scale,
    avg,
):
    """out[r], out_scale[r] = blockwise-fp8(swiglu(x[tokens[r]] @ W[g].T)) for every routed row r."""
    groups, width, k = gate_up_weight.shape
    inter = width // 2
    rows = tokens.numel()
    dev = x.device.index or 0
    bm, warps, stages = pick_stage1_blockwise_config(avg, groups, inter, dev)
    num_xcd = _num_xcd(dev)
    run = _xcd_run(1)
    max_tiles_m = min(triton.cdiv(rows, bm) + groups, rows)
    if _decode_split(rows, inter, dev):
        gu = torch.empty((rows, 2 * inter), device=x.device, dtype=torch.bfloat16)
        bn = _SPLIT_BN
        unroll = 2 if (k // 128) % 2 == 0 else 1
        grid = _padded_grid(max_tiles_m, inter // bn, num_xcd, run)
        with torch.cuda.device(x.device):
            _stage1_blockwise_gemm_kernel[grid](
                x,
                x_scale,
                gate_up_weight,
                gate_up_weight_scale,
                gu,
                seqlens,
                cu_seqlens,
                tokens,
                inter,
                k,
                gate_up_weight_scale.shape[2],
                groups,
                triton.next_power_of_2(groups),
                max_tiles_m,
                bm,
                bn,
                unroll,
                num_xcd,
                run,
                gate_up_weight.untyped_storage().size() > _MAX_BUFFER_BYTES,
                num_warps=2,
                num_stages=2,
            )
        act_mul_and_blockwise_quant_async(out, out_scale, gu, cu_seqlens[groups:])
        return
    grid = _padded_grid(max_tiles_m, inter // 128, num_xcd, run)
    with torch.cuda.device(x.device):
        _stage1_blockwise_kernel[grid](
            x,
            x_scale,
            gate_up_weight,
            gate_up_weight_scale,
            out,
            out_scale,
            seqlens,
            cu_seqlens,
            tokens,
            inter,
            k,
            gate_up_weight_scale.shape[2],
            groups,
            triton.next_power_of_2(groups),
            max_tiles_m,
            bm,
            num_xcd,
            run,
            gate_up_weight.untyped_storage().size() > _MAX_BUFFER_BYTES,
            num_warps=warps,
            num_stages=stages,
        )
