# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl

from hpc._amd.group_gemm.group_gemm import (
    _group_chunks,
    _locate_tile,
    _num_xcd,
    _padded_grid,
    _tile_coords,
    _windowed,
    _xcd_run,
)

from .gather import gather_rows_async, route_tokens
from .reduce import reduce_async

FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _mx_gemm_kernel(
    X,
    XS,
    W,
    WS,
    Y,
    LENGTHS,
    CU,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_XCD: tl.constexpr,
    RUN: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    W_FP4: tl.constexpr,
):
    """Grouped y = x @ w.T with MX block scaling (one UE8M0 byte per 32 along K) on both operands.

    x is fp8 e4m3 with scales [rows, K/32] row-major; w is fp8 e4m3 [N, K] or packed e2m1 [N, K/2]
    with its scales in the flashinfer layout_128x4: per 128 rows x 4 scale columns, a 512-byte block
    with offset (r % 32) * 16 + (r % 128 // 32) * 4 + c % 4, blocks running (row block, column block).
    """
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (N + BN - 1) // BN, NUM_XCD, RUN
    )
    if not in_range:
        return
    group, row0, length, _ = _locate_tile(LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, 0, G0, G1)
    if group >= G1:
        return
    start = tl.load(CU + group).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    row_mask = rows < length
    col_mask = cols < N
    KS: tl.constexpr = K // 32
    KP: tl.constexpr = K // 2 if W_FP4 else K  # weight bytes per row
    BKP: tl.constexpr = BK // 2 if W_FP4 else BK
    ks = tl.arange(0, BK)
    kp = tl.arange(0, BKP)
    sc = tl.arange(0, BK // 32)
    a_ptrs = X + (start + rows[:, None]) * K + ks[None, :]
    a_scale_ptrs = XS + (start + rows[:, None]) * KS + sc[None, :]
    expert = (group - G0).to(tl.int64)
    w_ptrs = W + expert * N * KP + cols[None, :].to(tl.int64) * KP + kp[:, None]
    ws_base = WS + expert * N * KS
    r = cols[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_ptrs + k0, row_mask[:, None], other=0)
        a_scale = tl.load(a_scale_ptrs + k0 // 32, row_mask[:, None], other=0)
        w = tl.load(w_ptrs + (k0 // 2 if W_FP4 else k0), col_mask[None, :], other=0)
        c = k0 // 32 + sc[None, :]
        w_scale = tl.load(
            ws_base
            + ((r // 128) * (KS // 4) + c // 4) * 512
            + (r % 32) * 16
            + ((r % 128) // 32) * 4
            + c % 4,
            col_mask[:, None],
            other=0,
        )
        acc = tl.dot_scaled(a, a_scale, "e4m3", w, w_scale, "e2m1" if W_FP4 else "e4m3", acc)
    out = Y + (start + rows[:, None]) * N + cols[None, :]
    tl.store(out, acc, row_mask[:, None] & col_mask[None, :])


@triton.jit
def _swiglu_mxfp8_kernel(
    H,
    OUT,
    OUT_SCALE,
    CU,
    limit,
    NUM_EXPERT,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
):
    """SwiGLU on the 16-row interleaved gate/up projections, quantized to MXFP8 per 32 outputs."""
    row = tl.program_id(0)
    if row >= tl.load(CU + NUM_EXPERT):
        return
    out_cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = out_cols < INTER
    # output column j reads gate at (j // 16) * 32 + j % 16 and up 16 columns later
    gate_cols = (out_cols // 16) * 32 + out_cols % 16
    base = H + row.to(tl.int64) * (2 * INTER)
    gate = tl.load(base + gate_cols, mask, other=0.0).to(tl.float32)
    up = tl.load(base + gate_cols + 16, mask, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    act = gate / (1.0 + tl.exp(-gate)) * up
    blocks = tl.reshape(act, (BLOCK // 32, 32))
    peak = tl.max(tl.abs(blocks), 1)
    # power-of-two scale rounded up so no element exceeds the FP8 range: 2^ceil(log2(peak / 448))
    exponent = tl.math.ceil(tl.log2(tl.maximum(peak / FP8_MAX, 1e-30)))
    exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
    quantized = tl.reshape(blocks / tl.math.exp2(exponent)[:, None], (BLOCK,))
    tl.store(OUT + row.to(tl.int64) * INTER + out_cols, quantized.to(tl.float8e4nv), mask)
    groups = tl.program_id(1) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(
        OUT_SCALE + row.to(tl.int64) * (INTER // 32) + groups,
        (exponent + 127.0).to(tl.uint8),
        groups < INTER // 32,
    )


def mx_group_gemm_async(x, x_scale, weight, weight_scale, seqlens, cu_seqlens, avg, out, fp4):
    rows, k = x.shape
    groups, n = weight.shape[0], weight.shape[1]
    if not rows or not groups:
        return
    bm = 16 if avg <= 16 else 32 if avg <= 32 else 64 if avg <= 64 else 128
    bn, bk, warps, stages = 128, 128, 4, 2
    num_xcd = _num_xcd(x.device.index or 0)
    x8, w8 = x.view(torch.uint8), weight.view(torch.uint8)
    row_bytes = n * (k // 2 if fp4 else k)
    scale_bytes = n * (k // 32)
    chunks = _group_chunks(groups, max(row_bytes, scale_bytes))
    run = _xcd_run(len(chunks))
    with torch.cuda.device(x.device):
        for g0, g1 in chunks:
            max_tiles_m = triton.cdiv(rows, bm) + (g1 - g0)
            grid = _padded_grid(max_tiles_m, triton.cdiv(n, bn), num_xcd, run)
            _mx_gemm_kernel[grid](
                x8,
                x_scale,
                _windowed(w8[g0:g1]),
                _windowed(weight_scale[g0:g1]),
                out,
                seqlens,
                cu_seqlens,
                n,
                k,
                groups,
                triton.next_power_of_2(groups),
                max_tiles_m,
                bm,
                bn,
                bk,
                num_xcd,
                run,
                g0,
                g1,
                fp4,
                num_warps=warps,
                num_stages=stages,
            )


def fuse_moe_mxfp8_async(
    x,
    x_scale,
    gate_up_weight,
    gate_up_scale,
    down_weight,
    down_scale,
    topk_ids,
    topk_scale,
    shared_output,
    rank_ep,
    num_expert_total,
    limit,
    y,
):
    num_seq, hidden = x.shape
    num_topk = topk_ids.shape[1]
    num_expert = gate_up_weight.shape[0]
    fp4 = gate_up_weight.dtype == torch.uint8
    inter = down_weight.shape[2] * (2 if fp4 else 1)
    total = num_seq * num_topk
    device = x.device
    order, seqlens, cu_seqlens, topk_pos = route_tokens(topk_ids, num_expert, rank_ep)
    avg = max(1, total // num_expert_total)

    gate_up_input = torch.empty((total, hidden), device=device, dtype=x.dtype)
    gather_rows_async(gate_up_input, x, order, cu_seqlens, num_expert, num_topk)
    input_scale = torch.empty((total, hidden // 32), device=device, dtype=torch.uint8)
    gather_rows_async(input_scale, x_scale, order, cu_seqlens, num_expert, num_topk)

    # fp32 here: the result is requantized to FP8, where a bf16 rounding of the pre-activation moves
    # enough elements across a rounding boundary to break the 2% check (bf16 failed 24 of 54 cases).
    # The down projection feeds a bf16 reduction anyway, so its buffer is bf16.
    gate_up = torch.empty((total, 2 * inter), device=device, dtype=torch.float32)
    mx_group_gemm_async(
        gate_up_input,
        input_scale,
        gate_up_weight,
        gate_up_scale,
        seqlens,
        cu_seqlens,
        avg,
        gate_up,
        fp4,
    )

    act = torch.empty((total, inter), device=device, dtype=torch.float8_e4m3fn)
    act_scale = torch.empty((total, inter // 32), device=device, dtype=torch.uint8)
    block = 128
    has_limit = limit == limit and 0 < limit < float("inf")  # NaN, <= 0 and inf all mean "no clamp"
    with torch.cuda.device(device):
        if total:
            _swiglu_mxfp8_kernel[(total, triton.cdiv(inter, block))](
                gate_up,
                act,
                act_scale,
                cu_seqlens,
                float(limit) if has_limit else 0.0,
                num_expert,
                inter,
                block,
                has_limit,
                num_warps=4,
            )

    down = torch.empty((total, hidden), device=device, dtype=torch.bfloat16)
    mx_group_gemm_async(
        act, act_scale, down_weight, down_scale, seqlens, cu_seqlens, avg, down, fp4
    )
    reduce_async(down, topk_pos, topk_scale, shared_output, y)
