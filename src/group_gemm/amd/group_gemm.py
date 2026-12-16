# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import contextlib
import functools

import torch
import triton
import triton.language as tl
from triton import knobs

# Async global->LDS copies for the big-tile GEMMs. Measured on MI355 with FlagTree 3.6 (GPU time, K=7168,
# G=32, N=4096, m=1024): per-tensor 2010 -> 2133 TFLOPS, UE8M0 1860 -> 2000. They hurt small tiles (the
# fused MoE at T=256 gets 27% slower) and the plain blockwise kernel, so only 256-row tiles use them.
# "auto": 256-row tiles only; "1" forces them on for every tile, "0" turns them off (tests / tuning hook).
_GEMM_ASYNC_COPY = "auto"


@contextlib.contextmanager
def _async_copy_scope(big_tile):
    """Compile and launch with async copies on, for this launch only.

    The knob is process-wide and read at compile time (it is part of the kernel cache key), so it is
    set around the launch and restored, leaving every other operator's kernels as they were.
    """
    enabled = _GEMM_ASYNC_COPY == "1" or (_GEMM_ASYNC_COPY == "auto" and big_tile)
    if not enabled:
        yield
        return
    previous = knobs.amd.use_async_copy
    knobs.amd.use_async_copy = True
    try:
        yield
    finally:
        knobs.amd.use_async_copy = previous


@triton.jit
def _locate_tile(
    LENGTHS,
    tile_m,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BM: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
):
    """Map a flat m-tile index to (group, first row of the tile, group length, scale start).

    Groups are laid out back to back, each taking cdiv(length, BM) tiles, so the group is the
    first one whose running tile count exceeds tile_m. Only groups [G0, G1) own tiles (a launch
    may cover a window of the groups); group >= G1 means "past the end".
    scale start is where the group's x_scale columns begin: the running sum of lengths aligned
    up to SCALE_TILE, the layout reformat_x_scale produces (unused when SCALE_TILE == 0).
    """
    groups = tl.arange(0, BLOCK_GROUPS)
    lengths = tl.load(LENGTHS + groups, groups < GROUPS, other=0)
    tiles = tl.where((groups >= G0) & (groups < G1), (lengths + BM - 1) // BM, 0)
    ends = tl.cumsum(tiles, 0)
    group = tl.sum((ends <= tile_m).to(tl.int32), 0)
    begin = tl.sum(tl.where(groups == group, ends - tiles, 0), 0)
    length = tl.sum(tl.where(groups == group, lengths, 0), 0)
    scale_start = 0
    if SCALE_TILE > 0:
        aligned = (lengths + SCALE_TILE - 1) // SCALE_TILE * SCALE_TILE
        scale_start = tl.sum(tl.where(groups < group, aligned, 0), 0)
    return group, (tile_m - begin) * BM, length, scale_start


@triton.jit
def _remap_xcd(pid, total, NUM_XCD: tl.constexpr, RUN: tl.constexpr):
    """Keep tiles that share a weight block on one XCD.

    Workgroups are dealt round-robin to the XCDs, each with its own L2, so tiles that share a weight
    block would otherwise be spread over all of them and each XCD would fetch the block again.
    RUN == 0 gives each XCD one contiguous slab of the tiles (best when the whole grid works).
    RUN > 0 deals runs of RUN tiles out to the XCDs in turn, which keeps every XCD busy when only
    part of the grid does any work, as with row or group windows. The grid is padded (to a multiple
    of NUM_XCD, or NUM_XCD * RUN) and the caller drops tiles past the real total.
    """
    if NUM_XCD > 1:
        if RUN == 0:
            per_xcd = (total + NUM_XCD - 1) // NUM_XCD
            return (pid % NUM_XCD) * per_xcd + pid // NUM_XCD
        xcd = pid % NUM_XCD
        within = pid // NUM_XCD
        return ((within // RUN) * NUM_XCD + xcd) * RUN + within % RUN
    return pid


@triton.jit
def _tile_coords(
    pid, MAX_TILES_M: tl.constexpr, TILES_N: tl.constexpr, NUM_XCD: tl.constexpr, RUN: tl.constexpr
):
    """Flat program id -> (tile_m, tile_n, in_range); tile_m advances fastest so a group's m-tiles
    run together and share its weight tile. (Visiting n-tiles in blocks was tried: no consistent gain.)
    """
    TOTAL: tl.constexpr = MAX_TILES_M * TILES_N
    pid = _remap_xcd(pid, TOTAL, NUM_XCD, RUN)
    return pid % MAX_TILES_M, pid // MAX_TILES_M, pid < TOTAL


@triton.jit
def _total_m_tiles(
    LENGTHS,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BM: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
):
    """Number of m-tiles of the groups [G0, G1): the sum of cdiv(length, BM)."""
    groups = tl.arange(0, BLOCK_GROUPS)
    lengths = tl.load(LENGTHS + groups, groups < GROUPS, other=0)
    return tl.sum(tl.where((groups >= G0) & (groups < G1), (lengths + BM - 1) // BM, 0), 0)


@triton.jit
def _tile_coords_grouped(
    pid, T, TILES_N: tl.constexpr, NUM_XCD: tl.constexpr, GROUP_M: tl.constexpr
):
    """Flat program id -> (tile_m, tile_n, in_range) for T m-tiles, built for L2 locality.

    Three differences from _tile_coords, each worth several percent on MI355 (G=1 4096x7168 m=8192,
    TFLOPS 1894 -> 2015; G=8 m=2048 1806 -> 1910; G=128 m=256 1393 -> 1507):
    - T is the true tile count read from the group lengths, so the grid has no dead slot in the
      middle of the order (a dead slot per n-column shifted every batch of 256 resident workgroups off
      the column boundaries: -7%); the dead programs are only the tail of the grid;
    - each XCD takes one contiguous slab of the order (its own L2 keeps one region of the problem), and
    - inside the order tiles are grouped GROUP_M m-tiles at a time, so the 32 workgroups an XCD runs
      concurrently form a GROUP_M x (32 / GROUP_M) block that shares operands (the plain slab order
      made them 32 m-tiles of one n-column: 32 A tiles and one B tile).
    """
    T = tl.maximum(T, 1)
    total = T * TILES_N
    ok = pid < total
    lin = pid
    if NUM_XCD > 1:
        per = (total + NUM_XCD - 1) // NUM_XCD
        within = pid // NUM_XCD
        lin = (pid % NUM_XCD) * per + within
        ok = (within < per) & (lin < total)
    npg = GROUP_M * TILES_N
    first_m = (lin // npg) * GROUP_M
    gsz = tl.minimum(T - first_m, GROUP_M)
    r = lin % npg
    return first_m + r % gsz, r // gsz, ok


def _ms4_group_m(num_seq_per_group_avg):
    """GROUP_M for _tile_coords_grouped: the m-tiles of one group, rounded down to a power of two in
    [2, 8], so a swizzle group stays inside one expert's weights (G=8 m=2048: 8 beat 4 by 5%; G=32
    m=1024 and G=4 m=1024: 4; G=64 m=512: 2; one tile per group: 2)."""
    tiles = max(1, num_seq_per_group_avg // 256)
    return min(8, max(2, 1 << (tiles.bit_length() - 1)))


@triton.jit
def _group_gemm_pertensor_kernel(
    X,
    W,
    Y,
    LENGTHS,
    CU,
    YSCALE,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XCD_RUN: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    R0,
    R1,
    IDX=None,
    GATHER: tl.constexpr = False,
    WIDE_W: tl.constexpr = False,
):
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (N + BN - 1) // BN, NUM_XCD, XCD_RUN
    )
    if not in_range:
        return
    group, row0, length, _ = _locate_tile(LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, 0, G0, G1)
    if group >= G1:
        return
    start = tl.load(CU + group).to(tl.int64)
    # X and Y are windows holding rows [R0, R1); a tile outside the window belongs to another launch.
    if start + row0 >= R1:
        return
    if start + row0 + BM <= R0:
        return
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    abs_rows = start + rows
    row_mask = (rows < length) & (abs_rows >= R0) & (abs_rows < R1)
    rel_rows = abs_rows - R0
    col_mask = cols < N
    ks = tl.arange(0, BK)
    if GATHER:
        # x is the whole pool: row r of the compact layout is pool row IDX[r].
        src_rows = tl.load(IDX + abs_rows, row_mask, other=0).to(tl.int64)
        a_ptrs = X + src_rows[:, None] * K + ks[None, :]
    else:
        a_ptrs = X + rel_rows[:, None] * K + ks[None, :]
    # W is the window of groups [G0, G1), so the group index is relative to its base.
    if WIDE_W:
        # All groups in one launch over weights past 2 GiB: 64-bit scalar group base, 32-bit offsets inside.
        b_ptrs = W + (group - G0).to(tl.int64) * N * K + cols[None, :] * K + ks[:, None]
    else:
        b_ptrs = (
            W + (group - G0).to(tl.int64) * N * K + cols[None, :].to(tl.int64) * K + ks[:, None]
        )
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + ks) < K
        a = tl.load(a_ptrs + k0, row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs + k0, k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    acc = acc * tl.load(YSCALE + group)
    out = Y + rel_rows[:, None] * N + cols[None, :]
    tl.store(out, acc.to(tl.bfloat16), row_mask[:, None] & col_mask[None, :])


@triton.jit
def _group_gemm_blockwise_kernel(
    X,
    W,
    Y,
    LENGTHS,
    CU,
    XS,
    WS,
    XS_STRIDE,
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XS_ROWMAJOR: tl.constexpr,
    XCD_RUN: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    SPLIT_K: tl.constexpr,
    KS: tl.constexpr,
    R0,
    R1,
    FLAG,
    GATED: tl.constexpr,
    WIDE_W: tl.constexpr = False,
):
    # Scales are per 128 of K (x: per token, w: per 128 of N), so each K step is one scale block.
    if GATED:
        if (
            tl.load(FLAG) == 0
        ):  # a UE8M0 launch took this problem (all scales are powers of two): nothing to do
            return
    BK: tl.constexpr = 128
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (N + BN - 1) // BN, NUM_XCD, XCD_RUN
    )
    if not in_range:
        return
    group, row0, length, scale_start = _locate_tile(
        LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, SCALE_TILE, G0, G1
    )
    if group >= G1:
        return
    start = tl.load(CU + group).to(tl.int64)
    if start + row0 >= R1:
        return
    if start + row0 + BM <= R0:
        return
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    abs_rows = start + rows
    row_mask = (rows < length) & (abs_rows >= R0) & (abs_rows < R1)
    rel_rows = abs_rows - R0
    col_mask = cols < N
    ks = tl.arange(0, BK)
    a_ptrs = X + rel_rows[:, None] * K + ks[None, :]
    if WIDE_W:
        # All groups in one launch over weights past 2 GiB: 64-bit scalar group base, 32-bit offsets inside.
        b_ptrs = W + (group - G0).to(tl.int64) * N * K + cols[None, :] * K + ks[:, None]
    else:
        b_ptrs = (
            W + (group - G0).to(tl.int64) * N * K + cols[None, :].to(tl.int64) * K + ks[:, None]
        )
    if XS_ROWMAJOR:
        # x_scale is [rows, K/128] indexed by the absolute row; kb steps by one column.
        xs_ptrs = XS + rel_rows * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs = XS + (scale_start + rows).to(tl.int64)
        xs_kb_stride = XS_STRIDE
    acc = tl.zeros((BM, BN), tl.float32)
    # Split-K: program_id(1) owns K steps [kb0, kb1); with SPLIT_K == 1 that is the whole range.
    split = tl.program_id(1)
    kb0 = split * KS
    kb1 = tl.minimum(K // BK, kb0 + KS)
    if BN == 128:
        # One weight scale per K step: fold it into the per-token scale (a vector multiply).
        ws_ptr = WS + ((group - G0).to(tl.int64) * (N // 128) + tile_n) * KP
        for kb in range(kb0, kb1):
            a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
            b = tl.load(b_ptrs + kb * BK, col_mask[None, :], other=0.0)
            xs = tl.load(xs_ptrs + kb * xs_kb_stride, row_mask, other=0.0)
            acc += tl.dot(a, b) * (xs * tl.load(ws_ptr + kb))[:, None]
    else:
        ws_ptrs = WS + ((group - G0).to(tl.int64) * (N // 128) + cols // 128) * KP
        for kb in range(kb0, kb1):
            a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
            b = tl.load(b_ptrs + kb * BK, col_mask[None, :], other=0.0)
            xs = tl.load(xs_ptrs + kb * xs_kb_stride, row_mask, other=0.0)
            ws = tl.load(ws_ptrs + kb, col_mask, other=0.0)
            acc += tl.dot(a, b) * xs[:, None] * ws[None, :]
    if SPLIT_K == 1:
        out = Y + rel_rows[:, None] * N + cols[None, :]
        tl.store(out, acc.to(tl.bfloat16), row_mask[:, None] & col_mask[None, :])
    else:
        # fp32 partial sums, one [rows, N] slab per K split; _blockwise_splitk_reduce adds them up.
        slab = tl.full((), 1, tl.int64) * (R1 - R0) * N
        out = P + split * slab + rel_rows[:, None] * N + cols[None, :]
        tl.store(out, acc, row_mask[:, None] & col_mask[None, :])


@triton.jit
def _group_gemm_blockwise_fused_kernel(
    X,
    W,
    Y,
    LENGTHS,
    CU,
    XS,
    WS,
    XS_STRIDE,
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XS_ROWMAJOR: tl.constexpr,
    XCD_RUN: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    SPLIT_K: tl.constexpr,
    KS: tl.constexpr,
    R0,
    R1,
    FLAG,
    GATED: tl.constexpr,
):
    """Blockwise grouped GEMM with the scales folded into the accumulator chain.

    The plain kernel does acc += dot(a, b) * s every K step, which keeps two fp32 tiles live (the
    accumulator and the dot result) and is why 256x256 tiles spill. Here the accumulator is kept in
    units of the *current* scale s_j = xs_j * ws_j: step j computes
        acc = dot(a, b, acc * (s_{j-1} / s_j))      # acc == (sum_{i<=j} s_i D_i) / s_j
    so the MFMA accumulates in place, there is one fp32 tile, and one VALU multiply per element per
    step remains (the floor for blockwise scaling). The result is acc * s_last. A tile of BN=256
    spans two 128-wide weight-scale blocks and keeps one accumulator per block.
    Scales may be negative (the tests use signed ones); only an exactly zero scale (an all-zero
    block) keeps the previous scale, which is exact when its quantized values are zero, as every
    quantizer produces.
    """
    if GATED:
        if (
            tl.load(FLAG) == 0
        ):  # a UE8M0 launch took this problem (all scales are powers of two): nothing to do
            return
    BK: tl.constexpr = 128
    NB: tl.constexpr = BN // 128
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (N + BN - 1) // BN, NUM_XCD, XCD_RUN
    )
    if not in_range:
        return
    group, row0, length, scale_start = _locate_tile(
        LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, SCALE_TILE, G0, G1
    )
    if group >= G1:
        return
    start = tl.load(CU + group).to(tl.int64)
    if start + row0 >= R1:
        return
    if start + row0 + BM <= R0:
        return
    rows = row0 + tl.arange(0, BM)
    abs_rows = start + rows
    row_mask = (rows < length) & (abs_rows >= R0) & (abs_rows < R1)
    rel_rows = abs_rows - R0
    ks = tl.arange(0, BK)
    cols0 = tile_n * BN + tl.arange(0, 128)
    cmask0 = cols0 < N
    a_ptrs = X + rel_rows[:, None] * K + ks[None, :]
    wbase = W + (group - G0).to(tl.int64) * N * K
    b_ptrs0 = wbase + cols0[None, :].to(tl.int64) * K + ks[:, None]
    if XS_ROWMAJOR:
        xs_ptrs = XS + rel_rows * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs = XS + (scale_start + rows).to(tl.int64)
        xs_kb_stride = XS_STRIDE
    ws_row = WS + (group - G0).to(tl.int64) * (N // 128) * KP
    ws0 = ws_row + (tile_n * NB) * KP
    split = tl.program_id(1)
    kb0 = split * KS
    kb1 = tl.minimum(K // BK, kb0 + KS)
    # Scales of the first step; masked rows use 1 so the ratios stay finite.
    xs_prev = tl.load(xs_ptrs + kb0 * xs_kb_stride, row_mask, other=1.0)
    s_prev0 = xs_prev * tl.load(ws0 + kb0)
    s_prev0 = tl.where(s_prev0 != 0, s_prev0, 1.0)
    acc0 = tl.zeros((BM, 128), tl.float32)
    if NB == 2:
        cols1 = cols0 + 128
        cmask1 = cols1 < N
        b_ptrs1 = wbase + cols1[None, :].to(tl.int64) * K + ks[:, None]
        ws1 = ws0 + tl.where((tile_n * BN + 128) < N, KP, 0)
        s_prev1 = xs_prev * tl.load(ws1 + kb0)
        s_prev1 = tl.where(s_prev1 != 0, s_prev1, 1.0)
        acc1 = tl.zeros((BM, 128), tl.float32)
    for kb in range(kb0, kb1):
        a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
        xs = tl.load(xs_ptrs + kb * xs_kb_stride, row_mask, other=1.0)
        b0 = tl.load(b_ptrs0 + kb * BK, cmask0[None, :], other=0.0)
        s0 = xs * tl.load(ws0 + kb)
        s0 = tl.where(s0 != 0, s0, s_prev0)
        acc0 = tl.dot(a, b0, acc0 * (s_prev0 / s0)[:, None])
        s_prev0 = s0
        if NB == 2:
            b1 = tl.load(b_ptrs1 + kb * BK, cmask1[None, :], other=0.0)
            s1 = xs * tl.load(ws1 + kb)
            s1 = tl.where(s1 != 0, s1, s_prev1)
            acc1 = tl.dot(a, b1, acc1 * (s_prev1 / s1)[:, None])
            s_prev1 = s1
    acc0 = acc0 * s_prev0[:, None]
    if SPLIT_K == 1:
        tl.store(
            Y + rel_rows[:, None] * N + cols0[None, :],
            acc0.to(tl.bfloat16),
            row_mask[:, None] & cmask0[None, :],
        )
        if NB == 2:
            tl.store(
                Y + rel_rows[:, None] * N + cols1[None, :],
                (acc1 * s_prev1[:, None]).to(tl.bfloat16),
                row_mask[:, None] & cmask1[None, :],
            )
    else:
        slab = tl.full((), 1, tl.int64) * (R1 - R0) * N
        tl.store(
            P + split * slab + rel_rows[:, None] * N + cols0[None, :],
            acc0,
            row_mask[:, None] & cmask0[None, :],
        )
        if NB == 2:
            tl.store(
                P + split * slab + rel_rows[:, None] * N + cols1[None, :],
                acc1 * s_prev1[:, None],
                row_mask[:, None] & cmask1[None, :],
            )


@triton.jit
def _group_gemm_blockwise_pp_kernel(
    X,
    W,
    Y,
    LENGTHS,
    CU,
    XS,
    WS,
    XS_STRIDE,
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XS_ROWMAJOR: tl.constexpr,
    XCD_RUN: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    SPLIT_K: tl.constexpr,
    KS: tl.constexpr,
    R0,
    R1,
    FLAG,
    GATED: tl.constexpr,
):
    """Blockwise grouped GEMM with the scaling software-pipelined against the MFMAs.

    The tile (BM x 256) is cut into four slices (two M halves x two 128-wide weight-scale blocks).
    Every slice's K128 dot product is kept as an *unscaled* partial; while the MFMAs of slice s run,
    the previous slice's partial is scaled into its accumulator (acc += p * (xs * ws), the same
    arithmetic as the plain kernel, no division, no zero-scale special case). Only one partial is in
    flight besides the accumulators, so the VALU work has no dependence on the MFMAs it is issued
    next to and the scheduler can hide it in their shadow. This is the structure of FlyDSL's 8-wave
    blockscale kernel (one partial FIFO, scalar weight scale per 128 columns, per-row activation
    scale per lane). Requires BN == 256 (two scale blocks per tile) and an even BM.
    """
    if GATED:
        if (
            tl.load(FLAG) == 0
        ):  # a UE8M0 launch took this problem (all scales are powers of two): nothing to do
            return
    BK: tl.constexpr = 128
    BH: tl.constexpr = BM // 2
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (N + BN - 1) // BN, NUM_XCD, XCD_RUN
    )
    if not in_range:
        return
    group, row0, length, scale_start = _locate_tile(
        LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, SCALE_TILE, G0, G1
    )
    if group >= G1:
        return
    start = tl.load(CU + group).to(tl.int64)
    if start + row0 >= R1:
        return
    if start + row0 + BM <= R0:
        return
    rows0 = row0 + tl.arange(0, BH)
    rows1 = rows0 + BH
    abs0 = start + rows0
    abs1 = start + rows1
    rm0 = (rows0 < length) & (abs0 >= R0) & (abs0 < R1)
    rm1 = (rows1 < length) & (abs1 >= R0) & (abs1 < R1)
    rel0 = abs0 - R0
    rel1 = abs1 - R0
    ks = tl.arange(0, BK)
    cols0 = tile_n * BN + tl.arange(0, 128)
    cols1 = cols0 + 128
    cm0 = cols0 < N
    cm1 = cols1 < N
    a_ptrs0 = X + rel0[:, None] * K + ks[None, :]
    a_ptrs1 = X + rel1[:, None] * K + ks[None, :]
    wbase = W + (group - G0).to(tl.int64) * N * K
    b_ptrs0 = wbase + cols0[None, :].to(tl.int64) * K + ks[:, None]
    b_ptrs1 = wbase + cols1[None, :].to(tl.int64) * K + ks[:, None]
    if XS_ROWMAJOR:
        xs_ptrs0 = XS + rel0 * XS_STRIDE
        xs_ptrs1 = XS + rel1 * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs0 = XS + (scale_start + rows0).to(tl.int64)
        xs_ptrs1 = XS + (scale_start + rows1).to(tl.int64)
        xs_kb_stride = XS_STRIDE
    ws0 = WS + ((group - G0).to(tl.int64) * (N // 128) + tile_n * 2) * KP
    # The right half of the tile is past N when N % 256 == 128: point it at a valid row (its columns
    # are masked out of the store) instead of masking the loads, which would branch inside the loop.
    ws1 = ws0 + tl.where((tile_n * BN + 128) < N, KP, 0)
    split = tl.program_id(1)
    kb0 = split * KS
    kb1 = tl.minimum(K // BK, kb0 + KS)
    acc00 = tl.zeros((BH, 128), tl.float32)
    acc01 = tl.zeros((BH, 128), tl.float32)
    acc10 = tl.zeros((BH, 128), tl.float32)
    acc11 = tl.zeros((BH, 128), tl.float32)
    p3 = tl.zeros((BH, 128), tl.float32)
    sc3 = tl.zeros((BH,), tl.float32)
    for kb in range(kb0, kb1):
        a0 = tl.load(a_ptrs0 + kb * BK, rm0[:, None], other=0.0)
        a1 = tl.load(a_ptrs1 + kb * BK, rm1[:, None], other=0.0)
        b0 = tl.load(b_ptrs0 + kb * BK, cm0[None, :], other=0.0)
        b1 = tl.load(b_ptrs1 + kb * BK, cm1[None, :], other=0.0)
        xs0 = tl.load(xs_ptrs0 + kb * xs_kb_stride, rm0, other=0.0)
        xs1 = tl.load(xs_ptrs1 + kb * xs_kb_stride, rm1, other=0.0)
        w0 = tl.load(ws0 + kb)
        w1 = tl.load(ws1 + kb)
        p0 = tl.dot(a0, b0)
        acc11 += p3 * sc3[:, None]
        p1 = tl.dot(a0, b1)
        acc00 += p0 * (xs0 * w0)[:, None]
        p2 = tl.dot(a1, b0)
        acc01 += p1 * (xs0 * w1)[:, None]
        p3 = tl.dot(a1, b1)
        acc10 += p2 * (xs1 * w0)[:, None]
        sc3 = xs1 * w1
    acc11 += p3 * sc3[:, None]
    if SPLIT_K == 1:
        y0 = Y + rel0[:, None] * N
        y1 = Y + rel1[:, None] * N
        tl.store(y0 + cols0[None, :], acc00.to(tl.bfloat16), rm0[:, None] & cm0[None, :])
        tl.store(y0 + cols1[None, :], acc01.to(tl.bfloat16), rm0[:, None] & cm1[None, :])
        tl.store(y1 + cols0[None, :], acc10.to(tl.bfloat16), rm1[:, None] & cm0[None, :])
        tl.store(y1 + cols1[None, :], acc11.to(tl.bfloat16), rm1[:, None] & cm1[None, :])
    else:
        slab = tl.full((), 1, tl.int64) * (R1 - R0) * N
        q0 = P + split * slab + rel0[:, None] * N
        q1 = P + split * slab + rel1[:, None] * N
        tl.store(q0 + cols0[None, :], acc00, rm0[:, None] & cm0[None, :])
        tl.store(q0 + cols1[None, :], acc01, rm0[:, None] & cm1[None, :])
        tl.store(q1 + cols0[None, :], acc10, rm1[:, None] & cm0[None, :])
        tl.store(q1 + cols1[None, :], acc11, rm1[:, None] & cm1[None, :])


@triton.jit
def _group_gemm_blockwise_ms4_kernel(
    X,
    W,
    Y,
    LENGTHS,
    CU,
    XS,
    WS,
    XS_STRIDE,
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XS_ROWMAJOR: tl.constexpr,
    XCD_RUN: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    SPLIT_K: tl.constexpr,
    KS: tl.constexpr,
    R0,
    R1,
    GROUP_M: tl.constexpr,
    FLAG,
    GATED: tl.constexpr,
):
    """256x256 tile blockwise GEMM, scaling software-pipelined against the MFMAs in 64-row slices.

    The tile is cut into four 64-row slices times the two 128-wide weight-scale blocks: eight
    (64 x 128) K128 dot products per K step, each kept as an *unscaled* partial while the previous
    unit's partial is scaled into its accumulator (acc += p * (xs * ws)); one partial is in flight
    (FlyDSL's single FIFO). 64-row units keep the partial at 16 registers per lane, so the eight
    accumulators (128 registers) plus operands fit in 256 VGPRs without spills: with 128-row units
    the partials are twice as large and the same tile spills (320 scratch slots, 255 TFLOPS).
    The tile must be launched with async copies on (operands go straight into LDS). A masked load
    cannot use that direct-to-LDS path (10% slower), so no load is masked: rows past the group or the
    row window, and columns past N, are read from the nearest valid row/column instead and the
    results of those rows/columns are dropped by the store mask (rows and columns of a GEMM do not
    interact). Requires BM == 256, BN == 256.
    """
    if GATED:
        if (
            tl.load(FLAG) == 0
        ):  # a UE8M0 launch took this problem (all scales are powers of two): nothing to do
            return
    BK: tl.constexpr = 128
    BR: tl.constexpr = BM // 4
    tile_m, tile_n, in_range = _tile_coords_grouped(
        tl.program_id(0),
        _total_m_tiles(LENGTHS, GROUPS, BLOCK_GROUPS, BM, G0, G1),
        (N + BN - 1) // BN,
        NUM_XCD,
        GROUP_M,
    )
    if not in_range:
        return
    group, row0, length, scale_start = _locate_tile(
        LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, SCALE_TILE, G0, G1
    )
    if group >= G1:
        return
    start = tl.load(CU + group).to(tl.int64)
    if start + row0 >= R1:
        return
    if start + row0 + BM <= R0:
        return
    ks = tl.arange(0, BK)
    cols0 = tile_n * BN + tl.arange(0, 128)
    cols1 = cols0 + 128
    cc0 = tl.minimum(cols0, N - 1)
    cc1 = tl.minimum(cols1, N - 1)
    wbase = W + (group - G0).to(tl.int64) * N * K
    b_ptrs0 = wbase + cc0[None, :].to(tl.int64) * K + ks[:, None]
    b_ptrs1 = wbase + cc1[None, :].to(tl.int64) * K + ks[:, None]
    ws0 = WS + ((group - G0).to(tl.int64) * (N // 128) + tile_n * 2) * KP
    # The right half of the tile is past N when N % 256 == 128: point it at a valid row (its columns
    # are masked out of the store) instead of masking the scale load.
    ws1 = ws0 + tl.where((tile_n * BN + 128) < N, KP, 0)
    rows0 = row0 + 0 * BR + tl.arange(0, BR)
    rowc0 = tl.minimum(rows0, length - 1)
    rel0 = (tl.minimum(tl.maximum(start + rowc0, R0), R1 - 1) - R0).to(tl.int64)
    a_ptrs0 = X + rel0[:, None] * K + ks[None, :]
    rows1 = row0 + 1 * BR + tl.arange(0, BR)
    rowc1 = tl.minimum(rows1, length - 1)
    rel1 = (tl.minimum(tl.maximum(start + rowc1, R0), R1 - 1) - R0).to(tl.int64)
    a_ptrs1 = X + rel1[:, None] * K + ks[None, :]
    rows2 = row0 + 2 * BR + tl.arange(0, BR)
    rowc2 = tl.minimum(rows2, length - 1)
    rel2 = (tl.minimum(tl.maximum(start + rowc2, R0), R1 - 1) - R0).to(tl.int64)
    a_ptrs2 = X + rel2[:, None] * K + ks[None, :]
    rows3 = row0 + 3 * BR + tl.arange(0, BR)
    rowc3 = tl.minimum(rows3, length - 1)
    rel3 = (tl.minimum(tl.maximum(start + rowc3, R0), R1 - 1) - R0).to(tl.int64)
    a_ptrs3 = X + rel3[:, None] * K + ks[None, :]
    if XS_ROWMAJOR:
        xs_ptrs0 = XS + rel0 * XS_STRIDE
        xs_ptrs1 = XS + rel1 * XS_STRIDE
        xs_ptrs2 = XS + rel2 * XS_STRIDE
        xs_ptrs3 = XS + rel3 * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs0 = XS + (scale_start + rowc0).to(tl.int64)
        xs_ptrs1 = XS + (scale_start + rowc1).to(tl.int64)
        xs_ptrs2 = XS + (scale_start + rowc2).to(tl.int64)
        xs_ptrs3 = XS + (scale_start + rowc3).to(tl.int64)
        xs_kb_stride = XS_STRIDE
    split = tl.program_id(1)
    if SPLIT_K == 1:
        # Compile-time bounds: the pipeliner needs no trip-count guards and keeps fewer values live.
        kb0 = 0
        kb1 = K // BK
    else:
        kb0 = split * KS
        kb1 = tl.minimum(K // BK, kb0 + KS)
    c00 = tl.zeros((BR, 128), tl.float32)
    c01 = tl.zeros((BR, 128), tl.float32)
    c10 = tl.zeros((BR, 128), tl.float32)
    c11 = tl.zeros((BR, 128), tl.float32)
    c20 = tl.zeros((BR, 128), tl.float32)
    c21 = tl.zeros((BR, 128), tl.float32)
    c30 = tl.zeros((BR, 128), tl.float32)
    c31 = tl.zeros((BR, 128), tl.float32)
    pp = tl.zeros((BR, 128), tl.float32)
    sc = tl.zeros((BR,), tl.float32)
    # Scales are loaded one K step ahead: vmcnt counts loads in issue order, so a scale load issued
    # next to the direct-to-LDS operand loads and consumed in the same step made the compiler wait on
    # all of them (vmcnt(0)) and serialised the pipeline (-10%).
    w0n = tl.load(ws0 + kb0)
    w1n = tl.load(ws1 + kb0)
    x0n = tl.load(xs_ptrs0 + kb0 * xs_kb_stride)
    x1n = tl.load(xs_ptrs1 + kb0 * xs_kb_stride)
    x2n = tl.load(xs_ptrs2 + kb0 * xs_kb_stride)
    x3n = tl.load(xs_ptrs3 + kb0 * xs_kb_stride)
    for kb in range(kb0, kb1):
        kn = tl.minimum(kb + 1, kb1 - 1)
        b0 = tl.load(b_ptrs0 + kb * BK)
        b1 = tl.load(b_ptrs1 + kb * BK)
        w0 = w0n
        w1 = w1n
        w0n = tl.load(ws0 + kn)
        w1n = tl.load(ws1 + kn)
        a0 = tl.load(a_ptrs0 + kb * BK)
        x0 = x0n
        x0n = tl.load(xs_ptrs0 + kn * xs_kb_stride)
        p = tl.dot(a0, b0)
        c31 += pp * sc[:, None]
        pp = p
        sc = x0 * w0
        p = tl.dot(a0, b1)
        c00 += pp * sc[:, None]
        pp = p
        sc = x0 * w1
        a1 = tl.load(a_ptrs1 + kb * BK)
        x1 = x1n
        x1n = tl.load(xs_ptrs1 + kn * xs_kb_stride)
        p = tl.dot(a1, b0)
        c01 += pp * sc[:, None]
        pp = p
        sc = x1 * w0
        p = tl.dot(a1, b1)
        c10 += pp * sc[:, None]
        pp = p
        sc = x1 * w1
        a2 = tl.load(a_ptrs2 + kb * BK)
        x2 = x2n
        x2n = tl.load(xs_ptrs2 + kn * xs_kb_stride)
        p = tl.dot(a2, b0)
        c11 += pp * sc[:, None]
        pp = p
        sc = x2 * w0
        p = tl.dot(a2, b1)
        c20 += pp * sc[:, None]
        pp = p
        sc = x2 * w1
        a3 = tl.load(a_ptrs3 + kb * BK)
        x3 = x3n
        x3n = tl.load(xs_ptrs3 + kn * xs_kb_stride)
        p = tl.dot(a3, b0)
        c21 += pp * sc[:, None]
        pp = p
        sc = x3 * w0
        p = tl.dot(a3, b1)
        c30 += pp * sc[:, None]
        pp = p
        sc = x3 * w1
    c31 += pp * sc[:, None]
    # Masks and store addresses are rebuilt here, not kept live through the loop (94 spilled
    # registers when they were).
    ecols0 = tile_n * BN + tl.arange(0, 128)
    ecols1 = ecols0 + 128
    ecm0 = ecols0 < N
    ecm1 = ecols1 < N
    if SPLIT_K == 1:
        erows0 = row0 + 0 * BR + tl.arange(0, BR)
        eabs0 = start + erows0
        erm0 = (erows0 < length) & (eabs0 >= R0) & (eabs0 < R1)
        erel0 = eabs0 - R0
        tl.store(
            Y + erel0[:, None] * N + ecols0[None, :],
            c00.to(tl.bfloat16),
            erm0[:, None] & ecm0[None, :],
        )
        tl.store(
            Y + erel0[:, None] * N + ecols1[None, :],
            c01.to(tl.bfloat16),
            erm0[:, None] & ecm1[None, :],
        )
        erows1 = row0 + 1 * BR + tl.arange(0, BR)
        eabs1 = start + erows1
        erm1 = (erows1 < length) & (eabs1 >= R0) & (eabs1 < R1)
        erel1 = eabs1 - R0
        tl.store(
            Y + erel1[:, None] * N + ecols0[None, :],
            c10.to(tl.bfloat16),
            erm1[:, None] & ecm0[None, :],
        )
        tl.store(
            Y + erel1[:, None] * N + ecols1[None, :],
            c11.to(tl.bfloat16),
            erm1[:, None] & ecm1[None, :],
        )
        erows2 = row0 + 2 * BR + tl.arange(0, BR)
        eabs2 = start + erows2
        erm2 = (erows2 < length) & (eabs2 >= R0) & (eabs2 < R1)
        erel2 = eabs2 - R0
        tl.store(
            Y + erel2[:, None] * N + ecols0[None, :],
            c20.to(tl.bfloat16),
            erm2[:, None] & ecm0[None, :],
        )
        tl.store(
            Y + erel2[:, None] * N + ecols1[None, :],
            c21.to(tl.bfloat16),
            erm2[:, None] & ecm1[None, :],
        )
        erows3 = row0 + 3 * BR + tl.arange(0, BR)
        eabs3 = start + erows3
        erm3 = (erows3 < length) & (eabs3 >= R0) & (eabs3 < R1)
        erel3 = eabs3 - R0
        tl.store(
            Y + erel3[:, None] * N + ecols0[None, :],
            c30.to(tl.bfloat16),
            erm3[:, None] & ecm0[None, :],
        )
        tl.store(
            Y + erel3[:, None] * N + ecols1[None, :],
            c31.to(tl.bfloat16),
            erm3[:, None] & ecm1[None, :],
        )
    else:
        slab = tl.full((), 1, tl.int64) * (R1 - R0) * N
        erows0 = row0 + 0 * BR + tl.arange(0, BR)
        eabs0 = start + erows0
        erm0 = (erows0 < length) & (eabs0 >= R0) & (eabs0 < R1)
        erel0 = eabs0 - R0
        tl.store(
            P + split * slab + erel0[:, None] * N + ecols0[None, :],
            c00,
            erm0[:, None] & ecm0[None, :],
        )
        tl.store(
            P + split * slab + erel0[:, None] * N + ecols1[None, :],
            c01,
            erm0[:, None] & ecm1[None, :],
        )
        erows1 = row0 + 1 * BR + tl.arange(0, BR)
        eabs1 = start + erows1
        erm1 = (erows1 < length) & (eabs1 >= R0) & (eabs1 < R1)
        erel1 = eabs1 - R0
        tl.store(
            P + split * slab + erel1[:, None] * N + ecols0[None, :],
            c10,
            erm1[:, None] & ecm0[None, :],
        )
        tl.store(
            P + split * slab + erel1[:, None] * N + ecols1[None, :],
            c11,
            erm1[:, None] & ecm1[None, :],
        )
        erows2 = row0 + 2 * BR + tl.arange(0, BR)
        eabs2 = start + erows2
        erm2 = (erows2 < length) & (eabs2 >= R0) & (eabs2 < R1)
        erel2 = eabs2 - R0
        tl.store(
            P + split * slab + erel2[:, None] * N + ecols0[None, :],
            c20,
            erm2[:, None] & ecm0[None, :],
        )
        tl.store(
            P + split * slab + erel2[:, None] * N + ecols1[None, :],
            c21,
            erm2[:, None] & ecm1[None, :],
        )
        erows3 = row0 + 3 * BR + tl.arange(0, BR)
        eabs3 = start + erows3
        erm3 = (erows3 < length) & (eabs3 >= R0) & (eabs3 < R1)
        erel3 = eabs3 - R0
        tl.store(
            P + split * slab + erel3[:, None] * N + ecols0[None, :],
            c30,
            erm3[:, None] & ecm0[None, :],
        )
        tl.store(
            P + split * slab + erel3[:, None] * N + ecols1[None, :],
            c31,
            erm3[:, None] & ecm1[None, :],
        )


@triton.jit
def _group_gemm_blockwise_dense_kernel(
    X,
    W,
    Y,
    LENGTHS,
    CU,
    XS,
    WS,
    XS_STRIDE,
    P,
    ROWS,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    XS_ROWMAJOR: tl.constexpr,
    SPLIT_K: tl.constexpr,
    KS: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """One group (dense GEMM) with few rows: the K walk of a program is a handful of loads.

    A small dense GEMM is bound by the latency of the weight loads, not by bandwidth or math, and
    _group_gemm_blockwise_kernel hides that latency only one K step ahead. This kernel issues the
    loads of UNROLL K steps (x tile, weight tile and both scales) before the first of their dots,
    so a program with a few K steps has all of them in flight at once. BN <= 128 (one weight scale
    per K step) and the accumulation order is the generic kernel's (its BN = 128 variant bit for
    bit; the narrower variants round (x scale * w scale) once instead of twice).
    """
    BK: tl.constexpr = 128
    pid = tl.program_id(0)
    tile_m = pid % TILES_M
    tile_n = pid // TILES_M
    length = tl.load(LENGTHS)
    row0 = tile_m * BM
    if row0 >= length:
        return
    start = tl.load(CU).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    row_mask = rows < length
    col_mask = cols < N
    ks = tl.arange(0, BK)
    abs_rows = start + rows
    a_ptrs = X + abs_rows[:, None] * K + ks[None, :]
    b_ptrs = W + cols[None, :].to(tl.int64) * K + ks[:, None]
    if XS_ROWMAJOR:
        xs_ptrs = XS + abs_rows * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs = XS + rows.to(tl.int64)
        xs_kb_stride = XS_STRIDE
    # BN <= 128, so a tile has one weight scale per K step.
    ws_ptr = WS + (tile_n * BN // 128).to(tl.int64) * KP
    acc = tl.zeros((BM, BN), tl.float32)
    split = tl.program_id(1)
    kb0 = split * KS
    kb1 = tl.minimum(K // BK, kb0 + KS)
    for kb in range(kb0, kb1, UNROLL):
        a = ()
        b = ()
        s = ()
        for u in tl.static_range(UNROLL):
            kk = kb + u
            ok = kk < kb1
            a = a + (tl.load(a_ptrs + kk * BK, row_mask[:, None] & ok, other=0.0),)
            b = b + (tl.load(b_ptrs + kk * BK, col_mask[None, :] & ok, other=0.0),)
            xs = tl.load(xs_ptrs + kk * xs_kb_stride, row_mask & ok, other=0.0)
            s = s + (xs * tl.load(ws_ptr + kk, mask=ok, other=0.0),)
        for u in tl.static_range(UNROLL):
            acc += tl.dot(a[u], b[u]) * s[u][:, None]
    mask = row_mask[:, None] & col_mask[None, :]
    if SPLIT_K == 1:
        tl.store(Y + abs_rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask)
    else:
        # fp32 partial sums, one [rows, N] slab per K split; _blockwise_splitk_reduce adds them up.
        slab = tl.full((), 1, tl.int64) * ROWS * N
        tl.store(P + split * slab + abs_rows[:, None] * N + cols[None, :], acc, mask)


@triton.jit
def _blockwise_splitk_reduce(
    P,
    Y,
    LENGTHS,
    CU,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    MAX_TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROWS,
    FLAG,
    GATED: tl.constexpr,
):
    """Sum the fp32 K-split partials of the rows each group owns and store them as bf16.

    Visits exactly the rows the GEMM kernel wrote (same tile -> group mapping and row mask), in a
    fixed order, so the result does not depend on scheduling.
    """
    if GATED:
        if (
            tl.load(FLAG) == 0
        ):  # a UE8M0 launch took this problem (all scales are powers of two): nothing to do
            return
    tile_m = tl.program_id(0)
    tile_n = tl.program_id(1)
    group, row0, length, _ = _locate_tile(LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, 0, 0, GROUPS)
    if group >= GROUPS:
        return
    start = tl.load(CU + group).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    rel_rows = start + rows
    mask = (rows < length)[:, None] & (cols < N)[None, :]
    # Triton passes an argument equal to 1 as a Python int, so build the int64 from a tensor.
    slab = tl.full((), 1, tl.int64) * ROWS * N
    ptrs = P + rel_rows[:, None] * N + cols[None, :]
    acc = tl.load(ptrs, mask, other=0.0)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(ptrs + s * slab, mask, other=0.0)
    tl.store(Y + rel_rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask)


# Compute units per XCD for the multi-XCD parts. The XCD count follows from the device's CU count,
# so compute partitions (SPX/DPX/QPX/CPX) are handled too; other architectures have one L2.
_CUS_PER_XCD = {"gfx950": 32, "gfx942": 38}


_XCD_RUN = 16  # tile-run length of the interleaved remap (tests/tuning may monkeypatch it)


def _xcd_run(launches):
    """Tile-run length for the XCD remap: contiguous slabs for a single launch, interleaved runs when
    the work is split into windows (each launch then has only part of its grid active)."""
    return _XCD_RUN if launches > 1 else 0


def _padded_grid(max_tiles_m, tiles_n, num_xcd, run):
    tiles = max_tiles_m * tiles_n
    unit = num_xcd * max(1, run)
    return (triton.cdiv(tiles, unit) * unit,) if num_xcd > 1 else (tiles,)


_MAX_BUFFER_BYTES = 2**31 - 1


class _Window:
    """A tensor that tells Triton how many bytes after its first element the kernel may address.

    Triton enables 32-bit buffer loads only for tensors whose whole *storage* is under 2GB, and
    without them the grouped GEMM runs about three times slower. A view of a large tensor is only
    ever addressed inside its own span, so claiming that span (when it is under 2GB) is accurate.
    """

    def __init__(self, tensor):
        self._tensor = tensor
        self._bytes = tensor.numel() * tensor.element_size()

    def ptr_range(self):
        return self._bytes

    def data_ptr(self):
        return self._tensor.data_ptr()

    def __getattr__(self, name):
        return getattr(self._tensor, name)


def _windowed(tensor):
    """The tensor as a kernel argument, with its own span as the addressable range if that helps."""
    nbytes = tensor.numel() * tensor.element_size()
    if tensor.untyped_storage().size() <= _MAX_BUFFER_BYTES or nbytes > _MAX_BUFFER_BYTES:
        return tensor
    return _Window(tensor)


def _row_chunks(rows, bytes_per_row):
    """Split the rows into windows whose x (or y) slice fits in 2GB; one chunk when they all do."""
    per_chunk = max(1, _MAX_BUFFER_BYTES // max(1, bytes_per_row))
    return [(r0, min(rows, r0 + per_chunk)) for r0 in range(0, rows, per_chunk)]


def _group_chunks(groups, bytes_per_group):
    """Split the groups so each chunk's weights fit in a 2GB window (one chunk when they do)."""
    per_chunk = max(1, _MAX_BUFFER_BYTES // max(1, bytes_per_group))
    return [(g0, min(groups, g0 + per_chunk)) for g0 in range(0, groups, per_chunk)]


@functools.lru_cache(maxsize=None)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _num_xcd(device_index):
    """XCDs on the device, from its CU count (1 on parts without a multi-XCD L2 layout)."""
    props = torch.cuda.get_device_properties(device_index)
    per_xcd = _CUS_PER_XCD.get(props.gcnArchName.split(":")[0])
    return max(1, round(props.multi_processor_count / per_xcd)) if per_xcd else 1


def pick_config(num_seq_per_group_avg, groups, n, device_index):
    """(BM, BN, BK, num_warps, num_stages) tuned on MI355 (gfx950, wave64).

    Small groups are bound by reading the weights, so tile M just covers the group and BK=256 keeps
    the loads long. Once groups are large the GEMM is compute bound and the 256x256 tile with 8
    waves wins (G=8,m=2048: 632us -> 477us; G=64,m=256: 473us -> 321us), but only if it still
    leaves two tiles per CU: G=8,m=512 makes just 256 tiles and is faster with 128x128 (170us vs 219us).
    """
    big_tiles = groups * triton.cdiv(num_seq_per_group_avg, 256) * triton.cdiv(n, 256)
    if num_seq_per_group_avg >= 256 and big_tiles >= 2 * _num_cus(device_index):
        return 256, 256, 128, 8, 2
    bm = next((size for size in (16, 32, 64) if num_seq_per_group_avg <= size), 128)
    return bm, 128, 256, 4, 2


def _row_windows(x, y, n, k):
    """Row windows [r0, r1) such that x[r0:r1] and y[r0:r1] each fit in a 2GB buffer range."""
    rows = x.shape[0]
    per_row = max(k * x.element_size(), n * y.element_size())
    if (
        x.untyped_storage().size() <= _MAX_BUFFER_BYTES
        and y.untyped_storage().size() <= _MAX_BUFFER_BYTES
    ):
        return [(0, rows)]
    return _row_chunks(rows, per_row)


def group_gemm_pertensor_async(
    x, weight, seqlens, cu_seqlens, y_scale, num_seq_per_group_avg, y, row_indices=None
):
    """y[g] = bf16(x[g] @ weight[g].T * y_scale[g]). With row_indices, x is a pool and row r of the
    compact layout is x[row_indices[r]] (the gather is fused into the A loads)."""
    k = x.shape[1]
    rows = x.shape[0] if row_indices is None else row_indices.numel()
    if row_indices is not None and x.untyped_storage().size() > _MAX_BUFFER_BYTES:
        # A pool this large cannot be addressed with 32-bit buffer loads; gather it up front.
        x, row_indices = x.index_select(0, row_indices.long()), None
    groups, n, _ = weight.shape
    if not rows or not groups or not n:
        return
    bm, bn, bk, warps, stages = pick_config(num_seq_per_group_avg, groups, n, x.device.index or 0)
    num_xcd = _num_xcd(x.device.index or 0)
    with torch.cuda.device(x.device), _async_copy_scope(bm == 256):
        # Windows over the rows (x and y) and over the groups (weights) keep every operand under
        # 2GB; each launch only computes the tiles inside its row window and group range, the
        # others exit at once (a launch does not know how many rows its groups own).
        gather = row_indices is not None
        row_windows = _row_windows(x if not gather else y, y, n, k)
        group_chunks = _group_chunks(groups, n * k * weight.element_size())
        # Decode-sized launches over weights past 2 GiB: one launch for all groups (see WIDE_W) instead
        # of one serialized, mostly idle launch per 2 GiB chunk.
        wide = len(group_chunks) > 1 and bm <= 32 and n * k <= _MAX_BUFFER_BYTES // 2
        if wide:
            group_chunks = [(0, groups)]
        run = _xcd_run(len(row_windows) * len(group_chunks))
        for r0, r1 in row_windows:
            x_arg = x if gather else _windowed(x[r0:r1])
            y_arg = _windowed(y[r0:r1])
            for g0, g1 in group_chunks:
                # Sum over groups of cdiv(length, bm) never exceeds min(cdiv(rows, bm) + groups, rows), so the
                # grid needs no device-side tile count; programs past the real total exit at once.
                max_tiles_m = min(triton.cdiv(rows, bm) + (g1 - g0), rows)
                grid = _padded_grid(max_tiles_m, triton.cdiv(n, bn), num_xcd, run)
                _group_gemm_pertensor_kernel[grid](
                    x_arg,
                    _windowed(weight[g0:g1]),
                    y_arg,
                    seqlens,
                    cu_seqlens,
                    y_scale,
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
                    r0,
                    r1,
                    IDX=row_indices,
                    GATHER=gather,
                    WIDE_W=wide,
                    num_warps=warps,
                    num_stages=stages,
                )


def pick_blockwise_config(num_seq_per_group_avg, groups, n, device_index, k=0):
    """(BM, BN, num_warps, num_stages) for the blockwise kernel on MI355.

    The per-step scaling keeps an extra fp32 tile live, so the 256x256 tile used by the per-tensor
    kernel spills (G=8,m=2048: 4070us vs 680us with 256x128), so 256x256 uses the scale-fused kernel.
    Large groups use 256x256 with 8 waves when that gives two tiles per CU, else 256x128 with 8 waves
    when that gives three, otherwise 128x128 with 4.
    """
    bm = next((size for size in (16, 32, 64) if num_seq_per_group_avg <= size), 128)
    if groups > 1 and num_seq_per_group_avg <= 16:
        # Several groups of a few rows (MoE experts): a 32-row tile is faster than a 16-row one.
        # MI355 GPU time (CUDA graph, two passes, min), G=8: 7168x2048 m=16 31.3 -> 23.2 us,
        # 4096x7168 m=16 59.5 -> 50 (44.1 with split 2); G=32: -1..-5%.
        bm = 32
    elif (
        groups > 1
        and num_seq_per_group_avg <= 32
        and groups * triton.cdiv(n, 128) * 4 <= 7 * _num_cus(device_index)
    ):
        # Likewise 64 rows for m = 17..32 while the 64-row tiles number at most 1.75 CUs' worth
        # (G=8: 4096x7168 m=32 61.4 -> 47.6 us with split 2, 7168x2048 32.2 -> 25.4); with more
        # (G=32) the taller tile is 12% slower.
        bm = 64
    # N <= 16384: the shapes measured; wider dense GEMMs (lm_head) keep the pipelined kernel's path
    # below. N = 16384..24576 (24576x1536) is included for the narrow tiles up to m = 128 below.
    if (
        groups == 1
        and _SMALL_M_TILES
        and num_seq_per_group_avg <= 256
        and n <= 24576
        and not (n > 16384 and num_seq_per_group_avg > 128)
    ):
        # A dense GEMM with few rows: smaller tiles beat the 64/128-row ones because they give the
        # GPU more, lighter programs without more K splits (every split costs fp32 partial traffic).
        # MI355, K=7168, GPU time (CUDA graph), best of three scan passes, vs the same split rule with
        # the old tile: m=64 bm 32 (4096x7168 17.0 -> 14.7 us, 7168x2048 14.5 -> 12.9), m=128 bm 64
        # (22.7 -> 18.9, 2048x7168 17.9 -> 14.7 with bn 64), m=256 bn 64 (28.0 -> 24.7, 21.2 -> 18.2).
        # With K=2048 (16 steps) at m=256 the narrow tile loses 8%, and beyond m=256 128x128 is best.
        # Very narrow (N < 4096) or wide (N > 16384) outputs want the 64-column tile even for tiny
        # m, with three stages (more weight bytes in flight) and, for 32 < m <= 64, only two waves.
        # MI355, GPU time (CUDA graph, two passes, min), K=1536..7168, old -> new us: 24576x1536
        # m=16 14.1 -> 12.5, m=32 16.1 -> 12.6, m=64 17.7 -> 14.5, m=128 21.6 -> 17.5; 2048x7168
        # m=16 10.7 -> 9.6, m=32 11.8 -> 10.1, m=64 13.1 -> 12.3; 1536x7168 m=16 10.4 -> 9.4, m=32
        # 11.5 -> 9.7, m=64 12.6 -> 11.6, m=128 13.8 -> 13.2.
        narrow_or_wide = n < 4096 or n > 16384
        if 0 < k <= 2048 and 4096 <= n <= 16384 and num_seq_per_group_avg > 64:
            # Few K steps (16): a split only adds fp32 partial traffic, so cover the GPU with many
            # small tiles instead and do not split. 7168x2048: m=128 bm 16/bn 64 18.1 -> 13.9 us,
            # m=256 bm 64/bn 64 20.5 -> 16.0 us (AITER ck_plain 15.7).
            # (m=256 with three stages: 7168x2048 16.2 -> 14.8 us.)
            few_rows = num_seq_per_group_avg <= 128
            return (16 if few_rows else 64), 64, 4, (2 if few_rows else 3)
        if num_seq_per_group_avg <= 32 and narrow_or_wide:
            return 16, 64, 4, 3
        if 16 < num_seq_per_group_avg <= 32:
            # Two 16-row tiles with three stages: 4096x7168 m=32 13.7 -> 12.9 us, 7168x2048 10.8 ->
            # 10.1, 5120x5120 14.2 -> 13.0.
            return 16, 128, 4, 3
        if num_seq_per_group_avg <= 64:
            if narrow_or_wide:
                return 32, 64, 2, 2
            bm = min(bm, 32)
            return bm, 128, 4, 2
        if num_seq_per_group_avg <= 128:
            # N = 4096..6144, m = 65..128: 64-column tiles with three stages beat 128 columns
            # with two. MI355 GPU time (CUDA graph, cold / warm weights), m = 128, us: 4096x4096
            # 17.7 -> 14.9 / 16.9 -> 13.6, 4096x5120 17.9 -> 16.3 / 17.0 -> 14.6, 4096x6144
            # 18.5 -> 16.9 / 17.4 -> 15.3, 5120x5120 19.1 -> 17.9 / 17.5 -> 16.0, 4096x7168
            # 19.7 -> 18.6 / 17.9 -> 16.4.
            if narrow_or_wide or n <= 6144:
                return 64, 64, 4, 3
            return 64, 128, 4, 2
        if k >= 4096:
            return (64, 64, 4, 3) if narrow_or_wide else (128, 64, 4, 2)
    # The 64-row-sliced 256x256 kernel (_group_gemm_blockwise_ms4_kernel, async copies) beats every
    # other blockwise kernel once its tiles fill the CUs. TFLOPS old default -> ms4 on MI355 (K=7168,
    # CUDA graph): G=1 4096x7168 m=8192 1644 -> 1890, 2048x7168 m=8192 1650 -> 1889, 7168x2048
    # (K=2048) 1349 -> 1595, G=4 m=1024 1460 -> 1931, G=8 m=2048 1538 -> 1809, G=32 m=1024 1458 ->
    # 1743, G=128 m=256 1133 -> 1408. With fewer 256x256 tiles than CUs it loses (G=1 m=2048, 128
    # tiles: 676 vs 1639), so those shapes keep the kernels below.
    tiles_ms4 = groups * triton.cdiv(num_seq_per_group_avg, 256) * triton.cdiv(n, 256)
    cus = _num_cus(device_index)
    ms4_ok = tiles_ms4 >= cus
    if groups == 1:
        # A single group (dense GEMM). The 256x256 kernel's time is one tile's walk along K per wave
        # (about 100 us at K=7168, 78 at 5120, 35 at 2048, whatever m), so it wins from about 0.53
        # of a wave of tiles up (MI355, GPU time, CUDA graph, two passes, min, 60 cells: 5120x5120
        # m=1792 (140 tiles) 107.1 -> 77.4 us, m=2048 (160) 108.1 -> 77.7, m=3072 (240) 128.3 ->
        # 83.3; 7168x2048 m=1280 (140) 46.5 -> 34.8, m=1536 (168) 53.8 -> 34.7; 4096x7168 m=2560
        # (160) 142.2 -> 102.2, m=3072 (192) 144.1 -> 104.1; 24576x1536 m=384 (192) 46.4 -> 30.2),
        # but loses to 128x128 with 128 tiles or fewer (4096x7168 m=2048: 75.0 vs 102.9 us) and when
        # the second wave is nearly empty (280-288 tiles, m <= 4096: 5120x5120 m=3584 134.9 vs
        # 145.3). Beyond m = 4096 it also wins at 144-160 tiles (1536x7168 m=6144 119.6 -> 101.3,
        # 2048x7168 m=5120 116.3 -> 101.4).
        wave_eff = tiles_ms4 / (cus * triton.cdiv(tiles_ms4, cus))
        ms4_ok = tiles_ms4 * 100 >= 53 * cus and (
            tiles_ms4 <= cus or num_seq_per_group_avg > 4096 or wave_eff >= 0.6
        )
    if _BLOCKWISE_FUSED in ("auto", "ms4") and num_seq_per_group_avg >= 256 and ms4_ok:
        return 256, 256, 8, 2
    # A single big group (dense GEMM) is best served by the software-pipelined kernel on a 128x256
    # tile (_group_gemm_blockwise_pp_kernel): TFLOPS plain/fused default -> pipelined at G=1,
    # K=7168: 4096x7168 m=4096 1600 -> 1658, 2048x7168 m=8192 1519 -> 1683, 7168x2048 m=8192 1219 ->
    # 1364, 4096x7168 m=1024 995 -> 1020. Only once its tiles fill the CUs: with fewer (2048x7168
    # m=1024 has 64) split-K on the old config wins by 9-14%. With several groups the 128-row tile
    # reads every weight block twice as often and loses (G=8 m=2048 1523 -> 1369, G=32 m=1024 1454
    # -> 1136). Up to m = 4096 the 128x128 tile (with the split rule) beats it: 4096x7168 m=2048
    # 84.7 -> 75.0 us, 2048x7168 m=4096 86.5 -> 77.9.
    if (
        groups == 1
        and _BLOCKWISE_FUSED in ("auto", "pp")
        and num_seq_per_group_avg > 4096
        and triton.cdiv(num_seq_per_group_avg, 128) * triton.cdiv(n, 256) >= _num_cus(device_index)
    ):
        return 128, 256, 8, 2
    if num_seq_per_group_avg >= 256:
        cus = _num_cus(device_index)
        # The scale-fused kernel (_group_gemm_blockwise_fused_kernel) keeps one fp32 tile live, so
        # a 256x256 tile fits where the plain kernel spills (254 TFLOPS). Measured on MI355 (K=7168,
        # TFLOPS plain 256x128 -> fused 256x256): G=8 m=2048 1287 -> 1443, G=32 m=1024 1317 -> 1417,
        # G=32 N=2048 m=2048 1308 -> 1448, G=128 m=256 1088 -> 1158, G=32 m=512 1292 -> 1315.
        if groups * triton.cdiv(num_seq_per_group_avg, 256) * triton.cdiv(n, 256) >= 2 * cus:
            return 256, 256, 8, 2
        tiles = groups * triton.cdiv(num_seq_per_group_avg, 256) * triton.cdiv(n, 128)
        if tiles >= 3 * cus:
            return 256, 128, 8, 2
    return bm, 128, 4, 2


# "auto": pick_blockwise_split_k decides; "<n>" forces n splits, "1" turns split-K off (tests / tuning hook).
_BLOCKWISE_SPLIT_K = "auto"
# Dense small-m tile choice (pick_blockwise_config); False restores the 16/32/64/128-row tiles.
_SMALL_M_TILES = True
# Split-K reduce tile (rows x columns) and warps. Small tiles on purpose: the reduce is a memory-bound
# pass over partials[split, rows, N] and a tile as tall as the GEMM's (64-128 rows x 256 columns) gave
# only 32 programs at m=64 for 256 CUs, which made it the slowest part of the launch (m=64: 18 us for
# 8 MB; 3 us with 16x64 tiles). 0 rows = the GEMM tile's rows.
_REDUCE_BM = 16
_REDUCE_BN = 64
_REDUCE_WARPS = 4
# "auto": the software-pipelined kernel for 128x256 tiles (dense GEMMs) and the scale-fused kernel
# for 256x256 tiles; "pp" forces the pipelined one for every BN=256 tile, "1" the fused one for any
# tile, "0" never uses either (plain kernel).
_BLOCKWISE_FUSED = "auto"


# Dense (one group) launches with fewer K steps than this are never split: a split program then has too
# little work to pay for the fp32 partial slab and the reduce pass. Measured on MI355 over 128 shapes
# (17 N x K, m = 16..2048, every split of 1/2/3/4/6/8/12/16 timed, min of three interleaved rounds):
# geometric-mean loss against the best split 4.12% -> 2.74%, shapes more than 10% off the best 18 -> 12
# (8192x1024 m=64 8.6 -> 5.5 us, 7168x2048 m=64 10.6 -> 9.0, 12288x1024 m=16..48 9% -> 0.2% off).
# The cost: 7168x2048 m=16 (+16%) and 10240x2048 m=16 (+4%), which have 56-80 tiles and 16 K steps.
_SPLIT_MIN_K_STEPS = 20


def pick_blockwise_split_k(tiles, k_steps, rows, n, device_index, groups=1, tile_area=128 * 128):
    """K splits for a blockwise launch that has too few tiles to fill the GPU.

    With few tiles (small m, or a single group) every program walks the whole K range serially, so
    the launch is latency bound: 4096x7168, m=64 has 32 tiles on 256 CUs and 56 K steps each. Splitting
    K gives that many times more programs, at the cost of an fp32 partial slab per split and a
    reduce pass (_blockwise_splitk_reduce).

    Several groups: four splits when K has at least 32 steps and the tiles number fewer than the CUs
    (the measured rule from before the reduce was parallelised).

    One group (dense GEMM), measured on MI355 with the 16x64-tile reduce (GPU time, CUDA graph):
    the best split makes the launch just fill the GPU, i.e. tiles * split ~ CUs (2 CUs' worth for
    tiles smaller than 128x128 and once m > 256, where programs are light or numerous). Each program
    needs at least 4 K steps, and a launch with fewer than _SPLIT_MIN_K_STEPS K steps in total is not
    split at all.
    The module constant _BLOCKWISE_SPLIT_K overrides the choice (an integer forces that many splits, 1
    turns split-K off); tests and tuning scripts set it directly.
    """
    cus = _num_cus(device_index)
    if _BLOCKWISE_SPLIT_K != "auto":
        split = max(1, int(_BLOCKWISE_SPLIT_K))
    elif groups > 1 or rows > 4096:  # not measured beyond m = 4096: keep the previous rule there
        if groups > 1 and cus <= tiles <= cus * 5 // 4 and rows <= 4096:
            # One almost full wave of tiles (G=8, N=4096: 256) leaves every CU one long K walk:
            # splitting in two shortens it, 4096x7168 G=8 m=16 59.5 -> 44.1 us, m=64 69.3 -> 62.3
            # (55.5 with 3), m=128 83.4 -> 68.9. More tiles (G >= 16, or N=7168) are at the weight
            # bandwidth limit and gain nothing.
            split = next((c for c in (4, 3, 2) if tiles * c <= 2 * cus and k_steps // c >= 4), 1)
        elif tiles >= cus or k_steps < 32:
            return 1
        else:
            split = 4
    elif k_steps < _SPLIT_MIN_K_STEPS:
        return 1
    else:
        # Light programs (a tile smaller than 128x128) want two per CU.
        target = cus if rows <= 256 and tile_area >= 128 * 128 else 2 * cus
        split = 1
        if target == 2 * cus:
            # Two waves of programs: the largest of 1/2/3/4/6/8/12/16 splits that keeps tiles *
            # split within them reproduces every best split measured (128x128 tiles: 144 -> 3, 160
            # -> 3, 192 -> 2, 240 -> 2, 256 -> 2, >= 288 -> 1; 4096x7168 m=768 55.2 -> 44.5 us,
            # m=1024 61.2 -> 50.6, 5120x5120 m=768 51.4 -> 40.3, 1536x7168 m=1536 50.8 -> 36.7;
            # light tiles: 5120x5120 m=64 16.7 -> 15.3 (6), m=256 27.4 -> 23.9 (3)). Powers of two
            # alone missed those.
            split = next((c for c in (16, 12, 8, 6, 4, 3, 2) if tiles * c <= target), 1)
        else:
            while split < 16 and tiles * split * 2 <= target:
                split *= 2
        while split > 1 and k_steps // split < 4:
            split //= 2
    while split > 1 and (k_steps // split < 2 or split * rows * n * 4 > (1 << 30)):
        split //= 2
    return split


# Dense (one group) GEMMs with few rows use _group_gemm_blockwise_dense_kernel when this is True;
# False restores the generic kernel for every launch (tests / tuning hook).
_BLOCKWISE_DENSE_SMALL = True
# Widest output and most rows the dense small-m kernel was measured on.
_DENSE_MAX_N = 8192
_DENSE_MAX_ROWS = 128


def pick_blockwise_dense_config(rows, n, k):
    """(BM, BN, num_warps, split, unroll) for _group_gemm_blockwise_dense_kernel, or None.

    MI355 GPU time (CUDA graph), generic path -> this kernel, us, with the weights rotated over
    1 GiB (cold: they come from HBM) / one copy (warm: they stay in the Infinity Cache):
    7168x2048 m=16 15.6 -> 7.4 / 7.9 -> 5.7, m=64 16.3 -> 9.5 / 9.4 -> 8.4; 8192x1024 m=16
    8.9 -> 4.7; 4096x1024 m=64 9.3 -> 6.9; 2048x2048 m=64 11.1 -> 8.6; 4096x4096 m=16 9.5 -> 7.9,
    m=64 13.3 -> 10.9; 4096x7168 m=16 12.4 -> 10.1 / 9.1 -> 7.9; 2048x7168 m=16 9.6 -> 7.7;
    1536x8192 m=16 8.5 -> 7.3.
    The tiles are narrow so that a launch has a few hundred programs. With K <= 2048 a program
    walks the whole K range (no split-K, so no reduce kernel); longer K is split so that a program
    owns 4 (16 rows) or 8 K steps.
    Only what won with cold and with warm weights is covered; the rest keeps the generic kernel
    (the same rule lost up to 19% warm and 6% cold at 1536x7168 m=32..64 or 8192x5120 m=48..64):
    N <= 8192; at most 16 rows for K = 4096..8192, 32 for K = 4096..6144, 64 for K = 4096 and
    K = 1024..2048, and 128 for K = 1024..2048 when N >= 7168.
    """
    if not _BLOCKWISE_DENSE_SMALL or n > _DENSE_MAX_N or rows > _DENSE_MAX_ROWS:
        return None
    k_steps = k // 128
    short_k = 8 <= k_steps <= 16
    if short_k:
        if rows > 64 and n < 7168:
            return None
    elif rows <= 16:
        if not 32 <= k_steps <= 64:
            return None
        if rows == 1 and n >= 6144 and k_steps <= 40:
            return None  # the generic kernel is already as fast here (6144x4096, 8192x5120)
    elif rows <= 32:
        if not 32 <= k_steps <= 48:
            return None
    elif rows > 64 or k_steps != 32:
        return None
    unroll = 4
    if short_k:
        # The whole K range in one program. 64-row tiles once N gives them 192 programs.
        bm = 64 if rows > 32 and n >= 6144 else 16
        return bm, 32, 2, 1, unroll
    if rows <= 16:
        # A program owns 4 K steps.
        return 16, 32, 2, triton.cdiv(k_steps, 4), unroll
    if rows <= 32:
        # ... and 8 K steps with the taller, wider tile.
        return 32, 64, 2, triton.cdiv(k_steps, 8), 2
    return 64, 32, 2, 4, unroll


def _blockwise_dense_async(x, weight, seqlens, cu_seqlens, x_scale, w_scale, y, rowmajor, config):
    rows, k = x.shape
    n = weight.shape[1]
    bm, bn, warps, split_k, unroll = config
    ks = triton.cdiv(k // 128, split_k)
    split_k = triton.cdiv(k // 128, ks)
    partials = (
        torch.empty((split_k, rows, n), dtype=torch.float32, device=x.device) if split_k > 1 else y
    )
    tiles_m = triton.cdiv(rows, bm)
    with torch.cuda.device(x.device):
        _group_gemm_blockwise_dense_kernel[(tiles_m * triton.cdiv(n, bn), split_k)](
            _windowed(x),
            _windowed(weight),
            _windowed(y),
            seqlens,
            cu_seqlens,
            _windowed(x_scale),
            _windowed(w_scale),
            x_scale.shape[1],
            partials,
            rows,
            n,
            k,
            w_scale.shape[2],
            tiles_m,
            bm,
            bn,
            rowmajor,
            split_k,
            ks,
            unroll,
            num_warps=warps,
            num_stages=1,
        )
        if split_k > 1:
            reduce_tiles_m = triton.cdiv(rows, _REDUCE_BM) + 1
            _blockwise_splitk_reduce[(reduce_tiles_m, triton.cdiv(n, _REDUCE_BN))](
                partials,
                y,
                seqlens,
                cu_seqlens,
                n,
                1,
                1,
                reduce_tiles_m,
                _REDUCE_BM,
                _REDUCE_BN,
                split_k,
                rows,
                None,
                False,
                num_warps=_REDUCE_WARPS,
            )


def group_gemm_blockwise_async(
    x,
    weight,
    seqlens,
    cu_seqlens,
    x_scale,
    w_scale,
    num_seq_per_group_avg,
    scale_tile,
    y,
    x_scale_rowmajor=False,
    gate=None,
):
    """gate: int32[1] device flag shared with a UE8M0 launch of the same problem. When given, every kernel
    of this launch exits at once unless the flag is non-zero (some scale is not a power of two)."""
    rows, k = x.shape
    groups, n, _ = weight.shape
    if not rows or not groups or not n:
        return
    dense = (
        pick_blockwise_dense_config(rows, n, k)
        if groups == 1 and gate is None and num_seq_per_group_avg <= _DENSE_MAX_ROWS
        else None
    )
    if dense is not None:
        _blockwise_dense_async(
            x, weight, seqlens, cu_seqlens, x_scale, w_scale, y, x_scale_rowmajor, dense
        )
        return
    bm, bn, warps, stages = pick_blockwise_config(
        num_seq_per_group_avg, groups, n, x.device.index or 0, k
    )
    num_xcd = _num_xcd(x.device.index or 0)
    use_ms4 = _BLOCKWISE_FUSED in ("auto", "ms4") and bm == 256 and bn == 256
    with torch.cuda.device(x.device), _async_copy_scope(use_ms4):
        row_windows = _row_windows(x, y, n, k)
        group_chunks = _group_chunks(groups, n * k * weight.element_size())
        # Decode-sized launches over weights past 2 GiB: one launch for all groups (see WIDE_W).
        wide = (
            len(group_chunks) > 1
            and bm <= 32
            and not use_ms4
            and _BLOCKWISE_FUSED != "1"
            and bn != 256
            and n * k <= _MAX_BUFFER_BYTES // 2
        )
        if wide:
            group_chunks = [(0, groups)]
        run = _xcd_run(len(row_windows) * len(group_chunks))
        split_k = 1
        # The 256x256 kernel is never split: it is only chosen with enough tiles to fill the GPU.
        if len(row_windows) == 1 and len(group_chunks) == 1 and not use_ms4:
            tiles = groups * triton.cdiv(num_seq_per_group_avg, bm) * triton.cdiv(n, bn)
            split_k = pick_blockwise_split_k(
                tiles, k // 128, rows, n, x.device.index or 0, groups, bm * bn
            )
        ks = triton.cdiv(k // 128, split_k)
        split_k = triton.cdiv(k // 128, ks)
        partials = (
            torch.empty((split_k, rows, n), dtype=torch.float32, device=x.device)
            if split_k > 1
            else y
        )
        for r0, r1 in row_windows:
            x_arg, y_arg = _windowed(x[r0:r1]), _windowed(y[r0:r1])
            # A row-major x_scale is indexed by row like x, so it follows the window; the
            # reformatted layout is addressed by its own offsets and is passed whole.
            xs_arg = _windowed(x_scale[r0:r1]) if x_scale_rowmajor else _windowed(x_scale)
            for g0, g1 in group_chunks:
                max_tiles_m = min(triton.cdiv(rows, bm) + (g1 - g0), rows)
                grid = _padded_grid(max_tiles_m, triton.cdiv(n, bn), num_xcd, run)
                if use_ms4:
                    kernel = _group_gemm_blockwise_ms4_kernel
                elif (
                    _BLOCKWISE_FUSED == "pp" or (_BLOCKWISE_FUSED == "auto" and bm == 128)
                ) and bn == 256:
                    kernel = _group_gemm_blockwise_pp_kernel
                elif (_BLOCKWISE_FUSED == "1" and bn % 128 == 0) or (
                    _BLOCKWISE_FUSED == "auto" and bn == 256
                ):
                    kernel = _group_gemm_blockwise_fused_kernel
                else:
                    kernel = _group_gemm_blockwise_kernel
                block_groups = triton.next_power_of_2(groups)
                if use_ms4 and block_groups == 64:
                    # BLOCK_GROUPS only sizes the group-length vectors of the tile lookup, but 64 (one
                    # element per lane) makes the compiler schedule the ms4 main loop worse: G=33..64
                    # lost 8-11% (G=64 m=512 N=2048: 1641 vs 1786 TFLOPS with 128). Other values are
                    # neutral or, for G=1 N=7168, slightly worse with 128, so only 64 is bumped.
                    block_groups = 128
                args = (
                    x_arg,
                    _windowed(weight[g0:g1]),
                    y_arg,
                    seqlens,
                    cu_seqlens,
                    xs_arg,
                    _windowed(w_scale[g0:g1]),
                    x_scale.shape[1],
                    partials,
                    n,
                    k,
                    w_scale.shape[2],
                    groups,
                    block_groups,
                    max_tiles_m,
                    scale_tile,
                    bm,
                    bn,
                    num_xcd,
                    x_scale_rowmajor,
                    run,
                    g0,
                    g1,
                    split_k,
                    ks,
                    r0,
                    r1,
                )
                if use_ms4:
                    args += (_ms4_group_m(num_seq_per_group_avg),)
                args += (gate, gate is not None)
                if wide:
                    args += (True,)
                kernel[(grid[0], split_k)](
                    *args,
                    num_warps=warps,
                    num_stages=stages,
                )
        if split_k > 1:
            reduce_bn = _REDUCE_BN
            reduce_bm = _REDUCE_BM or bm
            reduce_tiles_m = triton.cdiv(rows, reduce_bm) + groups
            _blockwise_splitk_reduce[(reduce_tiles_m, triton.cdiv(n, reduce_bn))](
                partials,
                y,
                seqlens,
                cu_seqlens,
                n,
                groups,
                triton.next_power_of_2(groups),
                reduce_tiles_m,
                reduce_bm,
                reduce_bn,
                split_k,
                rows,
                gate,
                gate is not None,
                num_warps=_REDUCE_WARPS,
            )
