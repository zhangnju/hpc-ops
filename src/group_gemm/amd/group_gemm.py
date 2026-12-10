# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import functools

import torch
import triton
import triton.language as tl


@triton.jit
def _locate_tile(LENGTHS, tile_m, GROUPS: tl.constexpr, BLOCK_GROUPS: tl.constexpr, BM: tl.constexpr):
    """Map a flat m-tile index to (group, first row of the tile, rows left in the group).

    Groups are laid out back to back, each taking cdiv(length, BM) tiles, so the group is the
    first one whose running tile count exceeds tile_m. group == GROUPS means "past the end".
    """
    groups = tl.arange(0, BLOCK_GROUPS)
    lengths = tl.load(LENGTHS + groups, groups < GROUPS, other=0)
    tiles = (lengths + BM - 1) // BM
    ends = tl.cumsum(tiles, 0)
    group = tl.sum((ends <= tile_m).to(tl.int32), 0)
    begin = tl.sum(tl.where(groups == group, ends - tiles, 0), 0)
    length = tl.sum(tl.where(groups == group, lengths, 0), 0)
    return group, (tile_m - begin) * BM, length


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
):
    pid = tl.program_id(0)
    tile_m = pid % MAX_TILES_M
    tile_n = pid // MAX_TILES_M
    group, row0, length = _locate_tile(LENGTHS, tile_m, GROUPS, BLOCK_GROUPS, BM)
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


@functools.lru_cache(maxsize=None)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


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
    grid = (max_tiles_m * triton.cdiv(n, bn),)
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
            num_warps=warps,
            num_stages=stages,
        )
