# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

"""Stage 1 of the per-tensor FP8 MoE in one kernel: gather + gate/up GEMM + SwiGLU + FP8 quantization.

The unfused path writes the bf16 [rows, 2I] gate/up product, then a second kernel reads it back,
applies SwiGLU and quantizes. Here a program computes the gate tile and the matching up tile of the
same rows (two accumulators), applies the epilogue in registers and writes the FP8 [rows, I]
activation the down GEMM consumes. The A rows are gathered by token index inside the GEMM loads.
Rounding follows the unfused path: gate and up are rounded to bf16 before the activation.
"""

import torch
import triton
import triton.language as tl

from hpc._amd.activation.act import FP8_MAX, _silu_mul
from hpc._amd.group_gemm.group_gemm import (
    _MAX_BUFFER_BYTES,
    _locate_tile,
    _num_cus,
    _num_xcd,
    _padded_grid,
    _tile_coords,
    _xcd_run,
    pick_config,
)


@triton.jit
def _stage1_swiglu_kernel(
    X,
    W,
    OUT,
    LENGTHS,
    CU,
    YSCALE,
    ACT_SCALE,
    IDX,
    I: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XCD_RUN: tl.constexpr,
    USE_BF16_MUL: tl.constexpr,
    WIDE_W: tl.constexpr,
):
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (I + BN - 1) // BN, NUM_XCD, XCD_RUN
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
    cols = tile_n * BN + tl.arange(0, BN)
    col_mask = cols < I
    ks = tl.arange(0, BK)
    src_rows = tl.load(IDX + abs_rows, row_mask, other=0).to(tl.int64)
    a_ptrs = X + src_rows[:, None] * K + ks[None, :]
    # W is [groups, 2I, K]: gate rows first, then up rows.
    if WIDE_W:
        # Weights past 2 GiB: the expert's base is a 64-bit scalar and the in-expert offsets are 32-bit.
        gate_ptrs = W + group.to(tl.int64) * (2 * I) * K + cols[None, :] * K + ks[:, None]
    else:
        gate_ptrs = (
            W + group.to(tl.int64) * (2 * I) * K + cols[None, :].to(tl.int64) * K + ks[:, None]
        )
    up_ptrs = gate_ptrs + I * K
    acc_g = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + ks) < K
        a = tl.load(a_ptrs + k0, row_mask[:, None] & k_mask[None, :], other=0.0)
        bg = tl.load(gate_ptrs + k0, k_mask[:, None] & col_mask[None, :], other=0.0)
        bu = tl.load(up_ptrs + k0, k_mask[:, None] & col_mask[None, :], other=0.0)
        acc_g = tl.dot(a, bg, acc_g)
        acc_u = tl.dot(a, bu, acc_u)
    scale = tl.load(YSCALE + group)
    gate = (acc_g * scale).to(tl.bfloat16).to(tl.float32)
    up = (acc_u * scale).to(tl.bfloat16).to(tl.float32)
    value = _silu_mul(gate, up, USE_BF16_MUL) * tl.load(ACT_SCALE)
    value = tl.minimum(tl.maximum(value, -FP8_MAX), FP8_MAX)
    out = OUT + abs_rows[:, None] * I + cols[None, :]
    tl.store(out, value.to(tl.float8e4nv), row_mask[:, None] & col_mask[None, :])


def can_fuse_stage1(x, gate_up_weight, rows):
    """The fused kernel addresses A, W and the output with 32-bit buffer offsets, so every operand
    must stay under 2 GiB (the unfused path windows larger ones)."""
    inter = gate_up_weight.shape[1] // 2
    return (
        rows > 0
        and x.untyped_storage().size() <= _MAX_BUFFER_BYTES
        and rows * inter <= _MAX_BUFFER_BYTES
        and 2 * inter * gate_up_weight.shape[2] <= _MAX_BUFFER_BYTES
        # Weights past 2 GiB are addressed with plain 64-bit loads, which beat the unfused path with 2 GiB
        # windows up to T = 256 (E = 128/256: 4-26% faster) and lose from T = 1024 on (E = 256: 26% slower).
        and (gate_up_weight.untyped_storage().size() <= _MAX_BUFFER_BYTES or rows <= 2048)
    )


def stage1_swiglu_async(
    x, gate_up_weight, seqlens, cu_seqlens, gate_up_scale, act_scale, tokens, out, avg, use_bf16_mul
):
    """out[r] = fp8(swiglu(x[tokens[r]] @ W[g].T * scale[g]) * act_scale) for every routed row r."""
    groups, width, k = gate_up_weight.shape
    inter = width // 2
    rows = tokens.numel()
    bm, bn, bk, warps, stages = pick_config(avg, groups, width, x.device.index or 0)
    bn //= 2  # the gate and the up tile each take half of the usual tile width
    if rows * triton.cdiv(inter, bn) < 2 * _num_cus(x.device.index or 0):
        # Decode: at most `rows` experts have work and each owns a single m-tile, so there are fewer
        # tiles than twice the CUs. Narrower tiles give every CU two weight streams, and longer K steps
        # keep more bytes in flight per stream (E=32..256, T=1: 119..207 us -> 67..79 us with the grid fix).
        bn //= 2
        bk = max(bk, 512)
    num_xcd = _num_xcd(x.device.index or 0)
    run = _xcd_run(1)
    max_tiles_m = min(triton.cdiv(rows, bm) + groups, rows)
    grid = _padded_grid(max_tiles_m, triton.cdiv(inter, bn), num_xcd, run)
    with torch.cuda.device(x.device):
        _stage1_swiglu_kernel[grid](
            x,
            gate_up_weight,
            out,
            seqlens,
            cu_seqlens,
            gate_up_scale,
            act_scale,
            tokens,
            inter,
            k,
            groups,
            triton.next_power_of_2(groups),
            max_tiles_m,
            bm,
            bn,
            bk,
            num_xcd,
            run,
            use_bf16_mul,
            gate_up_weight.untyped_storage().size() > _MAX_BUFFER_BYTES,
            num_warps=warps,
            num_stages=stages,
        )
