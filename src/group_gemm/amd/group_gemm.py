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
    a_ptrs = X + rel_rows[:, None] * K + ks[None, :]
    # W is the window of groups [G0, G1), so the group index is relative to its base.
    b_ptrs = W + (group - G0).to(tl.int64) * N * K + cols[None, :].to(tl.int64) * K + ks[:, None]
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
    R0,
    R1,
):
    # Scales are per 128 of K (x: per token, w: per 128 of N), so each K step is one scale block.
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
    b_ptrs = W + (group - G0).to(tl.int64) * N * K + cols[None, :].to(tl.int64) * K + ks[:, None]
    if XS_ROWMAJOR:
        # x_scale is [rows, K/128] indexed by the absolute row; kb steps by one column.
        xs_ptrs = XS + rel_rows * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs = XS + (scale_start + rows).to(tl.int64)
        xs_kb_stride = XS_STRIDE
    acc = tl.zeros((BM, BN), tl.float32)
    if BN == 128:
        # One weight scale per K step: fold it into the per-token scale (a vector multiply).
        ws_ptr = WS + ((group - G0).to(tl.int64) * (N // 128) + tile_n) * KP
        for kb in range(0, K // BK):
            a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
            b = tl.load(b_ptrs + kb * BK, col_mask[None, :], other=0.0)
            xs = tl.load(xs_ptrs + kb * xs_kb_stride, row_mask, other=0.0)
            acc += tl.dot(a, b) * (xs * tl.load(ws_ptr + kb))[:, None]
    else:
        ws_ptrs = WS + ((group - G0).to(tl.int64) * (N // 128) + cols // 128) * KP
        for kb in range(0, K // BK):
            a = tl.load(a_ptrs + kb * BK, row_mask[:, None], other=0.0)
            b = tl.load(b_ptrs + kb * BK, col_mask[None, :], other=0.0)
            xs = tl.load(xs_ptrs + kb * xs_kb_stride, row_mask, other=0.0)
            ws = tl.load(ws_ptrs + kb, col_mask, other=0.0)
            acc += tl.dot(a, b) * xs[:, None] * ws[None, :]
    out = Y + rel_rows[:, None] * N + cols[None, :]
    tl.store(out, acc.to(tl.bfloat16), row_mask[:, None] & col_mask[None, :])


# Compute units per XCD for the multi-XCD parts. The XCD count follows from the device's CU count,
# so compute partitions (SPX/DPX/QPX/CPX) are handled too; other architectures have one L2.
_CUS_PER_XCD = {"gfx950": 32, "gfx942": 38}


_XCD_RUN = int(os.environ.get("HPC_AMD_XCD_RUN", "16"))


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


def group_gemm_pertensor_async(x, weight, seqlens, cu_seqlens, y_scale, num_seq_per_group_avg, y):
    rows, k = x.shape
    groups, n, _ = weight.shape
    if not rows or not groups or not n:
        return
    bm, bn, bk, warps, stages = pick_config(num_seq_per_group_avg, groups, n, x.device.index or 0)
    num_xcd = _num_xcd(x.device.index or 0)
    with torch.cuda.device(x.device):
        # Windows over the rows (x and y) and over the groups (weights) keep every operand under
        # 2GB; each launch only computes the tiles inside its row window and group range, the
        # others exit at once (a launch does not know how many rows its groups own).
        row_windows = _row_windows(x, y, n, k)
        group_chunks = _group_chunks(groups, n * k * weight.element_size())
        run = _xcd_run(len(row_windows) * len(group_chunks))
        for r0, r1 in row_windows:
            x_arg, y_arg = _windowed(x[r0:r1]), _windowed(y[r0:r1])
            for g0, g1 in group_chunks:
                # Sum over groups of cdiv(length, bm) never exceeds cdiv(rows, bm) + groups, so the
                # grid needs no device-side tile count; programs past the real total exit at once.
                max_tiles_m = triton.cdiv(rows, bm) + (g1 - g0)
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
    num_xcd = _num_xcd(x.device.index or 0)
    with torch.cuda.device(x.device):
        row_windows = _row_windows(x, y, n, k)
        group_chunks = _group_chunks(groups, n * k * weight.element_size())
        run = _xcd_run(len(row_windows) * len(group_chunks))
        for r0, r1 in row_windows:
            x_arg, y_arg = _windowed(x[r0:r1]), _windowed(y[r0:r1])
            # A row-major x_scale is indexed by row like x, so it follows the window; the
            # reformatted layout is addressed by its own offsets and is passed whole.
            xs_arg = _windowed(x_scale[r0:r1]) if x_scale_rowmajor else _windowed(x_scale)
            for g0, g1 in group_chunks:
                max_tiles_m = triton.cdiv(rows, bm) + (g1 - g0)
                grid = _padded_grid(max_tiles_m, triton.cdiv(n, bn), num_xcd, run)
                _group_gemm_blockwise_kernel[grid](
                    x_arg,
                    _windowed(weight[g0:g1]),
                    y_arg,
                    seqlens,
                    cu_seqlens,
                    xs_arg,
                    _windowed(w_scale[g0:g1]),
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
                    run,
                    g0,
                    g1,
                    r0,
                    r1,
                    num_warps=warps,
                    num_stages=stages,
                )
