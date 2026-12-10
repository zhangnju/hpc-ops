# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import functools
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _locate_tile(
    LENGTHS,
    tile_m,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BM: tl.constexpr,
    SCALE_TILE: tl.constexpr,
):
    """Map a flat m-tile index to (group, first row of the tile, group length, scale start).

    Groups are laid out back to back, each taking cdiv(length, BM) tiles, so the group is the
    first one whose running tile count exceeds tile_m. group == GROUPS means "past the end".
    scale start is where the group's x_scale columns begin: the running sum of lengths aligned
    up to SCALE_TILE, the layout reformat_x_scale produces (unused when SCALE_TILE == 0).
    """
    groups = tl.arange(0, BLOCK_GROUPS)
    lengths = tl.load(LENGTHS + groups, groups < GROUPS, other=0)
    tiles = (lengths + BM - 1) // BM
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
def _remap_xcd(pid, total, NUM_XCD: tl.constexpr):
    """Give each XCD a contiguous run of tiles.

    Workgroups are dealt round-robin to the XCDs, each with its own L2, so tiles that share a weight
    block would otherwise be spread over all of them and each XCD would fetch the block again.
    The grid is padded to a multiple of NUM_XCD; the caller drops pid >= total.
    """
    if NUM_XCD > 1:
        per_xcd = (total + NUM_XCD - 1) // NUM_XCD
        return (pid % NUM_XCD) * per_xcd + pid // NUM_XCD
    return pid


@triton.jit
def _tile_coords(pid, MAX_TILES_M: tl.constexpr, TILES_N: tl.constexpr, NUM_XCD: tl.constexpr):
    """Flat program id -> (tile_m, tile_n, in_range); tile_m advances fastest so a group's m-tiles
    run together and share its weight tile. (Visiting n-tiles in blocks was tried: no consistent gain.)
    """
    TOTAL: tl.constexpr = MAX_TILES_M * TILES_N
    pid = _remap_xcd(pid, TOTAL, NUM_XCD)
    return pid % MAX_TILES_M, pid // MAX_TILES_M, pid < TOTAL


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
):
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (N + BN - 1) // BN, NUM_XCD
    )
    if not in_range:
        return
    group, row0, length, _ = _locate_tile(LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, 0)
    if group >= GROUPS:
        return
    start = tl.load(CU + group).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    row_mask = rows < length
    col_mask = cols < N
    ks = tl.arange(0, BK)
    a_ptrs = X + (start + rows[:, None]) * K + ks[None, :]
    b_ptrs = W + group.to(tl.int64) * N * K + cols[None, :].to(tl.int64) * K + ks[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + ks) < K
        a = tl.load(a_ptrs + k0, row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs + k0, k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    acc = acc * tl.load(YSCALE + group)
    out = Y + (start + rows[:, None]) * N + cols[None, :]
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
):
    # Scales are per 128 of K (x: per token, w: per 128 of N), so each K step is one scale block.
    BK: tl.constexpr = 128
    tile_m, tile_n, in_range = _tile_coords(
        tl.program_id(0), MAX_TILES_M, (N + BN - 1) // BN, NUM_XCD
    )
    if not in_range:
        return
    group, row0, length, scale_start = _locate_tile(
        LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM, SCALE_TILE
    )
    if group >= GROUPS:
        return
    start = tl.load(CU + group).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    row_mask = rows < length
    col_mask = cols < N
    ks = tl.arange(0, BK)
    a_ptrs = X + (start + rows[:, None]) * K + ks[None, :]
    b_ptrs = W + group.to(tl.int64) * N * K + cols[None, :].to(tl.int64) * K + ks[:, None]
    if XS_ROWMAJOR:
        # x_scale is [rows, K/128] indexed by the absolute row; kb steps by one column.
        xs_ptrs = XS + (start + rows) * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs = XS + (scale_start + rows).to(tl.int64)
        xs_kb_stride = XS_STRIDE
    acc = tl.zeros((BM, BN), tl.float32)
    if BN == 128:
        # One weight scale per K step: fold it into the per-token scale (a vector multiply).
        ws_ptr = WS + (group.to(tl.int64) * (N // 128) + tile_n) * KP
        for kb in range(0, K // BK):
            a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
            b = tl.load(b_ptrs + kb * BK, col_mask[None, :], other=0.0)
            xs = tl.load(xs_ptrs + kb * xs_kb_stride, row_mask, other=0.0)
            acc += tl.dot(a, b) * (xs * tl.load(ws_ptr + kb))[:, None]
    else:
        ws_ptrs = WS + (group.to(tl.int64) * (N // 128) + cols // 128) * KP
        for kb in range(0, K // BK):
            a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
            b = tl.load(b_ptrs + kb * BK, col_mask[None, :], other=0.0)
            xs = tl.load(xs_ptrs + kb * xs_kb_stride, row_mask, other=0.0)
            ws = tl.load(ws_ptrs + kb, col_mask, other=0.0)
            acc += tl.dot(a, b) * xs[:, None] * ws[None, :]
    out = Y + (start + rows[:, None]) * N + cols[None, :]
    tl.store(out, acc.to(tl.bfloat16), row_mask[:, None] & col_mask[None, :])


# Compute units per XCD for the multi-XCD parts. The XCD count follows from the device's CU count,
# so compute partitions (SPX/DPX/QPX/CPX) are handled too; other architectures have one L2.
_CUS_PER_XCD = {"gfx950": 32, "gfx942": 38}


def _padded_grid(max_tiles_m, tiles_n, num_xcd):
    tiles = max_tiles_m * tiles_n
    return (triton.cdiv(tiles, num_xcd) * num_xcd,) if num_xcd > 1 else (tiles,)


@functools.lru_cache(maxsize=None)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _num_xcd(device_index):
    """XCDs on the device; HPC_AMD_NUM_XCD overrides the detection (1 disables the remap)."""
    forced = os.environ.get("HPC_AMD_NUM_XCD")
    if forced:
        return max(1, int(forced))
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


def group_gemm_pertensor_async(x, weight, seqlens, cu_seqlens, y_scale, num_seq_per_group_avg, y):
    rows, k = x.shape
    groups, n, _ = weight.shape
    if not rows or not groups or not n:
        return
    bm, bn, bk, warps, stages = pick_config(
        num_seq_per_group_avg, groups, n, x.device.index or 0
    )
    # Sum over groups of cdiv(length, bm) never exceeds cdiv(rows, bm) + groups, so the grid
    # needs no device-side tile count; programs past the real total exit immediately.
    max_tiles_m = triton.cdiv(rows, bm) + groups
    num_xcd = _num_xcd(x.device.index or 0)
    grid = _padded_grid(max_tiles_m, triton.cdiv(n, bn), num_xcd)
    with torch.cuda.device(x.device):
        _group_gemm_pertensor_kernel[grid](
            x,
            weight,
            y,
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
            num_warps=warps,
            num_stages=stages,
        )


def pick_blockwise_config(num_seq_per_group_avg, groups, n, device_index):
    """(BM, BN, num_warps, num_stages) for the blockwise kernel on MI355.

    The per-step scaling keeps an extra fp32 tile live, so the 256x256 tile used by the per-tensor
    kernel spills (G=8,m=2048: 4070us vs 680us with 256x128). Large groups use 256x128 with 8 waves
    when that still gives three tiles per CU, otherwise 128x128 with 4.
    """
    bm = next((size for size in (16, 32, 64) if num_seq_per_group_avg <= size), 128)
    if num_seq_per_group_avg >= 256:
        tiles = groups * triton.cdiv(num_seq_per_group_avg, 256) * triton.cdiv(n, 128)
        if tiles >= 3 * _num_cus(device_index):
            return 256, 128, 8, 2
    return bm, 128, 4, 2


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
):
    rows, k = x.shape
    groups, n, _ = weight.shape
    if not rows or not groups or not n:
        return
    bm, bn, warps, stages = pick_blockwise_config(
        num_seq_per_group_avg, groups, n, x.device.index or 0
    )
    max_tiles_m = triton.cdiv(rows, bm) + groups
    num_xcd = _num_xcd(x.device.index or 0)
    grid = _padded_grid(max_tiles_m, triton.cdiv(n, bn), num_xcd)
    with torch.cuda.device(x.device):
        _group_gemm_blockwise_kernel[grid](
            x,
            weight,
            y,
            seqlens,
            cu_seqlens,
            x_scale,
            w_scale,
            x_scale.shape[1],
            n,
            k,
            w_scale.shape[2],
            groups,
            triton.next_power_of_2(groups),
            max_tiles_m,
            scale_tile,
            bm,
            bn,
            num_xcd,
            x_scale_rowmajor,
            num_warps=warps,
            num_stages=stages,
        )
