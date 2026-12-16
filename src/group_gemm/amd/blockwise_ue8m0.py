# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

"""Blockwise FP8 grouped GEMM for power-of-two (UE8M0) scales, on the hardware scaled MFMA.

The generic blockwise kernel multiplies the accumulator by the fp32 scale product every 128-wide K
step: at least one VALU op per output element per step, about 10% of its time even in the best
software-pipelined form (2143 TFLOPS with the scaling, 2382 with the multiplies removed, G=1
4096x7168 m=8192). When every x and w scale is a power of two (the UE8M0 format of
DeepSeek-V3.2-style checkpoints) the scale is exactly an exponent byte, and gfx950's
v_mfma_scale_f32_32x32x64_f8f6f4 applies one such byte per 32 K elements to each operand inside
the matrix instruction, so the K loop is MFMA only: 2525 TFLOPS on the same shape, level with the
per-tensor kernel (2545), 65% of the 3.9 PFLOPS measured FP8 peak.

Scales are read from the same fp32 tensors as the generic kernel; the exponent is the bit field
(bits 30..23), so a negative, zero or non-power-of-two scale would be silently wrong. Nobody has to
promise anything: every launch first checks the scales on the GPU (_x_scale_pow2_kernel /
_w_scale_pow2_kernel set a device flag), then launches this kernel and the generic one back to back,
and whichever one the flag does not select exits at its first instruction. No host synchronisation,
so it works inside CUDA graph capture; non-power-of-two scales simply run the generic kernel.
"""

import torch
import triton
import triton.language as tl

from .group_gemm import (
    _async_copy_scope,
    _group_chunks,
    _locate_tile,
    _num_cus,
    _num_xcd,
    _padded_grid,
    _row_windows,
    _ms4_group_m,
    _tile_coords_grouped,
    _total_m_tiles,
    _windowed,
    _xcd_run,
)


@triton.jit
def _exp8(scale):
    """fp32 power of two -> its UE8M0 byte (the biased exponent)."""
    return ((scale.to(tl.int32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)


@triton.jit
def _group_gemm_blockwise_ue8m0_kernel(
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
    SCALE_TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NUM_XCD: tl.constexpr,
    XS_ROWMAJOR: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    R0,
    R1,
    GROUP_M: tl.constexpr,
    FLAG,
    GATED: tl.constexpr,
):
    """Blockwise GEMM on the hardware scaled MFMA (BK = 128, BN = 128 or 256).

    Each K step is one dot_scaled; the x scale of a row and the w scale of a 128-column block cover
    the four 32-wide MX groups of the step, so one exponent byte per row / column is loaded and
    broadcast over the four groups (a [BM, 4] replicated-address load made the compiler move four
    times the data and branch on its masks).
    What made this kernel 6-10% faster than the first version (G=1 4096x7168 m=8192: 2353 -> 2535
    TFLOPS, level with the per-tensor kernel's 2545): the tile order of _tile_coords_grouped
    (+3.5%), clamped addresses instead of masked loads, which keep the loop branch-free and the
    operand loads on the direct-to-LDS path (+1.3%), one load + broadcast per scale (+1.8%), and the
    scales of the next K step loaded one step ahead so no wait on them blocks the operand copies
    (+1%). All loads are unmasked: rows past the group or row window and columns past N read the
    nearest valid row/column and the store mask drops their results.
    """
    if GATED:
        if (
            tl.load(FLAG) != 0
        ):  # some scale is not a power of two: the generic kernel does this problem
            return
    BK: tl.constexpr = 128
    NB: tl.constexpr = BN // 128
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
    rows = row0 + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    abs_rows = start + rows
    rowc = tl.minimum(rows, length - 1)
    rel_rows = (tl.minimum(tl.maximum(start + rowc, R0), R1 - 1) - R0).to(tl.int64)
    colc = tl.minimum(cols, N - 1)
    ks = tl.arange(0, BK)
    a_ptrs = X + rel_rows[:, None] * K + ks[None, :]
    wbase = W + (group - G0).to(tl.int64) * N * K
    b_ptrs = wbase + colc[None, :].to(tl.int64) * K + ks[:, None]
    if XS_ROWMAJOR:
        xs_ptrs = XS + rel_rows * XS_STRIDE
        xs_kb_stride = 1
    else:
        xs_ptrs = XS + (scale_start + rowc).to(tl.int64)
        xs_kb_stride = XS_STRIDE
    # The w scale of the tile's first 128-column block; a second block (BN = 256) is one scale row
    # further, unless it lies past N (N % 256 == 128), where the first block is read again.
    ws0 = WS + ((group - G0).to(tl.int64) * (N // 128) + tile_n * NB) * KP
    ws1 = ws0 + tl.where((tile_n * BN + 128) < N, KP, 0)
    cl = tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    xn = tl.load(xs_ptrs)
    w0n = tl.load(ws0)
    w1n = tl.load(ws1)
    for kb in range(0, K // BK):
        a = tl.load(a_ptrs + kb * BK)
        b = tl.load(b_ptrs + kb * BK)
        xe = _exp8(xn)
        e0 = _exp8(w0n)
        e1 = _exp8(w1n)
        kn = tl.minimum(kb + 1, K // BK - 1)
        xn = tl.load(xs_ptrs + kn * xs_kb_stride)
        w0n = tl.load(ws0 + kn)
        w1n = tl.load(ws1 + kn)
        xs8 = tl.broadcast_to(xe[:, None], (BM, 4))
        if NB == 2:
            ws8 = tl.broadcast_to(tl.where(cl < 128, e0, e1)[:, None], (BN, 4))
        else:
            ws8 = tl.broadcast_to((e0 + tl.zeros((BN,), tl.uint8))[:, None], (BN, 4))
        acc = tl.dot_scaled(a, xs8, "e4m3", b, ws8, "e4m3", acc)
    row_mask = (rows < length) & (abs_rows >= R0) & (abs_rows < R1)
    out = Y + (abs_rows - R0)[:, None] * N + cols[None, :]
    tl.store(out, acc.to(tl.bfloat16), row_mask[:, None] & (cols < N)[None, :])


@triton.jit
def _is_pos_pow2(v):
    """True for a positive, finite, non-zero, non-denormal power of two (the bit pattern is 0 | exponent | 0)."""
    bits = v.to(tl.int32, bitcast=True)
    return ((bits & 0x7FFFFF) == 0) & (bits > 0) & (((bits >> 23) & 0xFF) != 0xFF)


@triton.jit
def _x_scale_pow2_kernel(
    XS,
    LENGTHS,
    FLAG,
    XS_STRIDE,
    NCOLS,
    KB: tl.constexpr,
    GROUPS: tl.constexpr,
    GP: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    ROWMAJOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sets FLAG to 1 if a scale that a token actually uses is not a positive power of two.

    Compact layout [K/128, M_pad]: group g owns the columns [start_g, start_g + len_g) with start_g the
    running sum of the SCALE_TILE-aligned lengths; the columns between are padding and may hold
    anything. Row-major layout [rows, K/128]: every row below NCOLS is a token."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if ROWMAJOR:
        valid = idx < NCOLS
    else:
        g = tl.arange(0, GP)
        lens = tl.load(LENGTHS + g, mask=g < GROUPS, other=0)
        aligned = (lens + SCALE_TILE - 1) // SCALE_TILE * SCALE_TILE
        starts = tl.cumsum(aligned, 0) - aligned
        inside = (idx[:, None] >= starts[None, :]) & (idx[:, None] < (starts + lens)[None, :])
        valid = tl.sum(inside.to(tl.int32), 1) > 0
    bad = tl.zeros((BLOCK,), tl.int32)
    for kb in range(KB):
        if ROWMAJOR:
            v = tl.load(XS + idx.to(tl.int64) * XS_STRIDE + kb, mask=valid, other=1.0)
        else:
            v = tl.load(XS + kb * XS_STRIDE + idx, mask=valid, other=1.0)
        bad += (valid & (~_is_pos_pow2(v))).to(tl.int32)
    if tl.sum(bad, 0) > 0:
        tl.atomic_max(FLAG, 1)


@triton.jit
def _w_scale_pow2_kernel(WS, FLAG, TOTAL, KB: tl.constexpr, KP: tl.constexpr, BLOCK: tl.constexpr):
    """Sets FLAG to 1 if a weight scale (the first K/128 of every padded row of KP entries) is not a
    positive power of two."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = (idx < TOTAL) & ((idx % KP) < KB)
    v = tl.load(WS + idx, mask=valid, other=1.0)
    if tl.sum((valid & (~_is_pos_pow2(v))).to(tl.int32), 0) > 0:
        tl.atomic_max(FLAG, 1)


def ue8m0_scale_flag(x_scale, w_scale, seqlens, scale_tile, rows, k, x_scale_rowmajor=False):
    """int32[1] device tensor: 0 when every scale in use is a positive power of two, else 1.

    Stays on the device (no synchronisation), so it can be captured in a CUDA graph. It costs two small
    kernels and a one-element memset: 5.0-5.2 us on MI355 for x_scale up to 7 MB (a 190 us GEMM)."""
    flag = torch.zeros(1, dtype=torch.int32, device=x_scale.device)
    groups = seqlens.numel()
    gp = max(2, triton.next_power_of_2(groups))
    block = max(8, min(128, 4096 // gp))
    ncols = rows if x_scale_rowmajor else x_scale.shape[1]
    _x_scale_pow2_kernel[(triton.cdiv(ncols, block),)](
        x_scale, seqlens, flag, x_scale.shape[1], ncols,
        k // 128, groups, gp, scale_tile, x_scale_rowmajor, block,
        num_warps=4,
    )  # fmt: skip
    _w_scale_pow2_kernel[(triton.cdiv(w_scale.numel(), 4096),)](
        w_scale, flag, w_scale.numel(), k // 128, w_scale.shape[2], 4096, num_warps=4
    )
    return flag


# Below this much work the two small kernels of the scale check (about 7 us) cost more than the scaled MFMA
# saves (6-16% of the GEMM): G=1 2048x7168 m=8192 (2.4e11 flop, ~100 us) only just breaks even.
_UE8M0_MIN_FLOPS = 2 * 10**11


def pick_ue8m0_config(num_seq_per_group_avg, groups, n, device_index):
    """(BM, BN, BK, num_warps, num_stages)."""
    bm = next((size for size in (16, 32, 64) if num_seq_per_group_avg <= size), 128)
    if num_seq_per_group_avg >= 256:
        tiles = groups * triton.cdiv(num_seq_per_group_avg, 256) * triton.cdiv(n, 256)
        # One 256x256 tile per CU is enough (G=1, N=2048, m=8192: 2042 vs 1438 TFLOPS with 256x128).
        if tiles >= _num_cus(device_index):
            return 256, 256, 128, 8, 2
        return 256, 128, 128, 8, 2
    return bm, 128, 128, 4, 2


def group_gemm_blockwise_ue8m0_async(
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
    config=None,
):
    """Same contract as group_gemm_blockwise_async, for positive power-of-two scales.

    Returns None without launching anything when the scaled-MFMA kernel is not the right tool, so the
    caller runs the generic kernel on its own:
      * the chosen tile gives fewer tiles than CUs: the launch is latency bound (small m, one
        group), where the generic kernel's split-K is 1.5-2x faster;
      * too little work to pay for the scale check (_UE8M0_MIN_FLOPS);
      * x or y over 2 GB would need row windows, which this kernel does not implement.
    Otherwise it checks the scales on the device, launches the scaled-MFMA kernel gated on the check
    and returns the int32[1] flag (0: all scales are powers of two and this kernel did the work, 1: it
    exited and the generic kernel must run). The caller passes the flag as `gate` to
    group_gemm_blockwise_async, which then runs only when the flag is 1.
    """
    rows, k = x.shape
    groups, n, _ = weight.shape
    if not rows or not groups or not n:
        return None
    if k % 128:
        return None
    dev = x.device.index or 0
    bm, bn, bk, warps, stages = config or pick_ue8m0_config(num_seq_per_group_avg, groups, n, dev)
    if config is None:
        tiles = groups * triton.cdiv(num_seq_per_group_avg, bm) * triton.cdiv(n, bn)
        if tiles < _num_cus(dev):
            return None
        if 2 * rows * n * k < _UE8M0_MIN_FLOPS:
            return None
    if bk != 128:
        return None
    num_xcd = _num_xcd(dev)
    with torch.cuda.device(x.device), _async_copy_scope(bm == 256):
        if len(_row_windows(x, y, n, k)) != 1:
            return None
        chunks = _group_chunks(groups, n * k * weight.element_size())
        run = _xcd_run(len(chunks))
        flag = ue8m0_scale_flag(x_scale, w_scale, seqlens, scale_tile, rows, k, x_scale_rowmajor)
        x8, w8 = x.view(torch.uint8), weight.view(torch.uint8)
        group_m = _ms4_group_m(num_seq_per_group_avg)
        for g0, g1 in chunks:
            max_tiles_m = triton.cdiv(rows, bm) + (g1 - g0)
            grid = _padded_grid(max_tiles_m, triton.cdiv(n, bn), num_xcd, run)
            _group_gemm_blockwise_ue8m0_kernel[grid](
                x8,
                _windowed(w8[g0:g1]),
                y,
                seqlens,
                cu_seqlens,
                x_scale,
                _windowed(w_scale[g0:g1]),
                x_scale.shape[1],
                n,
                k,
                w_scale.shape[2],
                groups,
                triton.next_power_of_2(groups),
                scale_tile,
                bm,
                bn,
                num_xcd,
                x_scale_rowmajor,
                g0,
                g1,
                0,
                rows,
                group_m,
                flag,
                True,
                num_warps=warps,
                num_stages=stages,
            )
    return flag
