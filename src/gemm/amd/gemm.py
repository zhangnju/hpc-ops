# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import functools

import torch
import triton
import triton.language as tl


_CUS_PER_XCD = {"gfx950": 32, "gfx942": 38}


@functools.lru_cache(maxsize=None)
def _num_xcd(device_index):
    """XCDs on the device (CU count / CUs per XCD); 1 where the architecture has a single L2."""
    props = torch.cuda.get_device_properties(device_index)
    per_xcd = _CUS_PER_XCD.get(props.gcnArchName.split(":")[0])
    return max(1, round(props.multi_processor_count / per_xcd)) if per_xcd else 1


def _grid_tiles(tiles, num_xcd):
    return triton.cdiv(tiles, num_xcd) * num_xcd if num_xcd > 1 else tiles


@triton.jit
def _tile_order(pid, tiles_m, tiles_n, GROUP_M: tl.constexpr, NUM_XCD: tl.constexpr):
    """Walk the tiles in groups of GROUP_M rows so concurrent tiles share weight and activation reads.

    Workgroups are dealt round-robin to the XCDs (one L2 each); handing every XCD a contiguous slab
    of the tile order keeps tiles that share operands on one L2 (+15-20% on the large GEMMs). The
    grid is padded to a multiple of NUM_XCD and tiles past the real count exit.
    """
    total = tiles_m * tiles_n
    if NUM_XCD > 1:
        per_xcd = (total + NUM_XCD - 1) // NUM_XCD
        pid = (pid % NUM_XCD) * per_xcd + pid // NUM_XCD
    if pid >= total:
        return 0, 0, False
    width = GROUP_M * tiles_n
    group = pid // width
    first_m = group * GROUP_M
    size_m = tl.minimum(tiles_m - first_m, GROUP_M)
    return first_m + (pid % width) % size_m, (pid % width) // size_m, True


@triton.jit
def _bf16xfp32_kernel(
    X,
    WH,
    WL,
    Y,
    PARTIAL,
    scale,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCD: tl.constexpr,
    SPLIT_K: tl.constexpr,
    FP32_OUT: tl.constexpr,
):
    """y = x @ (w_high + scale * w_low).T with the two products accumulated separately."""
    tiles_m = tl.cdiv(M, BM)
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    tile_m, tile_n, valid = _tile_order(tl.program_id(0), tiles_m, tiles_n, GROUP_M, NUM_XCD)
    if not valid:
        return
    split = tl.program_id(1)
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    row_mask, col_mask = rows < M, cols < N
    # Each split covers a contiguous range of K blocks.
    k_blocks: tl.constexpr = (K + BK - 1) // BK
    per_split: tl.constexpr = (k_blocks + SPLIT_K - 1) // SPLIT_K
    k_begin = split * per_split * BK
    k_end = tl.minimum(K, k_begin + per_split * BK)
    x_ptrs = X + rows[:, None].to(tl.int64) * K + ks[None, :]
    w_offset = cols[None, :].to(tl.int64) * K + ks[:, None]
    high = tl.zeros((BM, BN), tl.float32)
    low = tl.zeros((BM, BN), tl.float32)
    for k0 in range(k_begin, k_end, BK):
        k_mask = (k0 + ks) < K
        x = tl.load(x_ptrs + k0, row_mask[:, None] & k_mask[None, :], other=0.0)
        wh = tl.load(WH + w_offset + k0, col_mask[None, :] & k_mask[:, None], other=0.0)
        wl = tl.load(WL + w_offset + k0, col_mask[None, :] & k_mask[:, None], other=0.0)
        high = tl.dot(x, wh, high)
        low = tl.dot(x, wl, low)
    acc = high + low * scale
    if SPLIT_K == 1:
        out = Y + rows[:, None].to(tl.int64) * N + cols[None, :]
        if FP32_OUT:
            tl.store(out, acc, row_mask[:, None] & col_mask[None, :])
        else:
            tl.store(out, acc.to(tl.bfloat16), row_mask[:, None] & col_mask[None, :])
    else:
        part = PARTIAL + (split * M + rows[:, None].to(tl.int64)) * N + cols[None, :]
        tl.store(part, acc, row_mask[:, None] & col_mask[None, :])


@triton.jit
def _reduce_splits_kernel(
    PARTIAL,
    Y,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    FP32_OUT: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < M * N
    total = tl.zeros((BLOCK,), tl.float32)
    for s in range(SPLIT_K):  # fixed order: the result does not depend on scheduling
        total += tl.load(PARTIAL + s * M * N + offsets, mask, other=0.0)
    if FP32_OUT:
        tl.store(Y + offsets, total, mask)
    else:
        tl.store(Y + offsets, total.to(tl.bfloat16), mask)


@triton.jit
def _gated_gemm_kernel(
    X,
    W,
    X2,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCD: tl.constexpr,
):
    """y = x2 * sigmoid(x @ w.T), the gate applied to the fp32 accumulator.

    No operand load is masked: rows past M and columns past N read the nearest valid row/column
    (rows and columns of a GEMM do not interact; the store mask drops them), and K is a multiple
    of BK so the K loop needs no masked tail iteration either. Removing the K mask shortens the
    loop body and, at the tile shapes used here, is worth a few percent over the masked version
    below. Callers must only use this kernel when BK divides K; see _gated_gemm_tail_kernel
    otherwise.
    """
    tiles_m = tl.cdiv(M, BM)
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    tile_m, tile_n, valid = _tile_order(tl.program_id(0), tiles_m, tiles_n, GROUP_M, NUM_XCD)
    if not valid:
        return
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    row_mask, col_mask = rows < M, cols < N
    x_ptrs = X + tl.minimum(rows, M - 1)[:, None].to(tl.int64) * K + ks[None, :]
    w_ptrs = W + tl.minimum(cols, N - 1)[None, :].to(tl.int64) * K + ks[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        acc = tl.dot(tl.load(x_ptrs + k0), tl.load(w_ptrs + k0), acc)
    offsets = rows[:, None].to(tl.int64) * N + cols[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    gate = tl.load(X2 + offsets, mask, other=0.0).to(tl.float32)
    tl.store(Y + offsets, (gate * tl.sigmoid(acc)).to(tl.bfloat16), mask)


@triton.jit
def _gated_gemm_tail_kernel(
    X,
    W,
    X2,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCD: tl.constexpr,
):
    """The same GEMM for a K that is not a multiple of BK (masked loads, general shapes)."""
    tiles_m = tl.cdiv(M, BM)
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    tile_m, tile_n, valid = _tile_order(tl.program_id(0), tiles_m, tiles_n, GROUP_M, NUM_XCD)
    if not valid:
        return
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    row_mask, col_mask = rows < M, cols < N
    x_ptrs = X + rows[:, None].to(tl.int64) * K + ks[None, :]
    w_ptrs = W + cols[None, :].to(tl.int64) * K + ks[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + ks) < K
        x = tl.load(x_ptrs + k0, row_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs + k0, col_mask[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
    offsets = rows[:, None].to(tl.int64) * N + cols[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    gate = tl.load(X2 + offsets, mask, other=0.0).to(tl.float32)
    tl.store(Y + offsets, (gate * tl.sigmoid(acc)).to(tl.bfloat16), mask)


# (m upper bound, BM, BN, BK, warps, split_k) per row bucket, swept on MI355 (K = 4096) with n = 192
# (narrow) and n = 2048 (wide). Small m streams two bf16 weights: many small programs and a deep split
# of K keep every CU reading; from m = 1024 the GEMM is compute bound and the large tile wins (a
# 256 x 128 tile holds both accumulators in 128 registers per lane and halves the operand reloads).
_BF16XFP32_NARROW = (
    (16, 16, 32, 256, 4, 16),
    (64, 16, 64, 256, 4, 16),
    (256, 128, 32, 128, 4, 16),
    (1024, 128, 64, 128, 8, 8),
    (4096, 128, 64, 128, 8, 4),
    (None, 128, 64, 64, 8, 1),
)
_BF16XFP32_WIDE = (
    (16, 16, 64, 128, 4, 16),
    (64, 64, 32, 128, 4, 8),
    (256, 128, 64, 128, 8, 4),
    (1024, 128, 64, 128, 8, 1),
    (None, 256, 128, 64, 8, 1),
)


def _bf16xfp32_config(m, n, k):
    """(BM, BN, BK, warps, stages, split_k) for the router-style GEMM: few tiles and a long K."""
    table = _BF16XFP32_NARROW if n <= 512 else _BF16XFP32_WIDE
    for bound, bm, bn, bk, warps, split_k in table:
        if bound is None or m <= bound:
            break
    return bm, bn, bk, warps, 2, max(1, min(split_k, triton.cdiv(k, bk)))


def gemm_bf16xfp32_async(x, w_high, w_low, scale, fp32_out, out):
    m, k = x.shape
    n = w_high.shape[0]
    if not m or not n:
        return
    bm, bn, bk, warps, stages, split_k = _bf16xfp32_config(m, n, k)
    partial = (
        torch.empty((split_k, m, n), device=x.device, dtype=torch.float32) if split_k > 1 else None
    )
    with torch.cuda.device(x.device):
        xcd = _num_xcd(x.device.index or 0)
        _bf16xfp32_kernel[(_grid_tiles(triton.cdiv(m, bm) * triton.cdiv(n, bn), xcd), split_k)](
            x,
            w_high,
            w_low,
            out,
            partial,
            float(scale),
            m,
            n,
            k,
            bm,
            bn,
            bk,
            8,
            xcd,
            split_k,
            fp32_out,
            num_warps=warps,
            num_stages=stages,
        )
        if split_k > 1:
            block = 1024
            _reduce_splits_kernel[(triton.cdiv(m * n, block),)](
                partial, out, m, n, split_k, block, fp32_out, num_warps=4
            )


def _gated_gemm_config(m):
    """(BM, BN, BK, warps, stages, GROUP_M) swept on MI355 (N=16384, K=6144).

    Small m is bound by reading the weights; the 64x64 tile with BK=256 (longer loads per step)
    beats BK=128 by about an eighth (m=16: 52 -> 45us) without giving up occupancy. m in (128, 256]
    has few enough tiles that the wider 128x128 BK=128 tile with 8 warps and a 3-stage pipeline
    keeps more weight bytes in flight and wins by about a quarter (m=256: 105 -> 78us) over the
    4-warp tile, which still wins once there are enough 128x128 tiles to fill the GPU (m >= ~320:
    the same 8-warp, BK=128 tile is 4-5% slower there, m=384: 124 -> 128us). Large m is
    compute-bound and the 256x256 tile with 8 waves wins outright, with GROUP_M=8 (the group_gemm
    default there is 16) giving tiles that share a 256-row band slightly better L2 reuse at this N
    (m=4096: 819 -> 794us, m=16384: 3388 -> 3195us).
    """
    if m <= 128:
        return 64, 64, 256, 4, 2, 16
    if m <= 256:
        return 128, 128, 128, 8, 3, 16
    if m <= 512:
        return 128, 128, 64, 4, 2, 16
    return 256, 256, 64, 8, 3, 8


def gated_mla_gemm_async(x, w, x2, out):
    m, k = x.shape
    n = w.shape[0]
    if not m or not n:
        return
    bm, bn, bk, warps, stages, group_m = _gated_gemm_config(m)
    xcd = _num_xcd(x.device.index or 0)
    # The fast kernel skips K masking (needed for the async-copy and no-mask paths it was tuned
    # with); it is only correct when BK divides K exactly. Any other K falls back to the masked
    # kernel with the same tile shape, which stays correct for every K.
    kernel = _gated_gemm_kernel if k % bk == 0 else _gated_gemm_tail_kernel
    with torch.cuda.device(x.device):
        kernel[(_grid_tiles(triton.cdiv(m, bm) * triton.cdiv(n, bn), xcd),)](
            x, w, x2, out, m, n, k, bm, bn, bk, group_m, xcd, num_warps=warps, num_stages=stages
        )
