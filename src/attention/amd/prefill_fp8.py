# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import contextlib
import math

import torch
import triton
import triton.language as tl

from .prefill import _tile_coords, async_copy

_LOG2E = 1.4426950408889634
# Block-sparse kernel tile: (BN, num_warps, num_stages, waves_per_eu, async copies); BM is 128, the
# mask block. Swept on MI355 at 8K..32K tokens, 64-token pages, 128x128 mask blocks:
# - per-tensor K scale: 128-wide steps with async copies. Without them the same tile is 26% slower;
#   a 64-wide step with three stages and async copies is within 1%.
# - per-token K scale: the extra key-scale vector pushes the tile to the register limit, so it keeps
#   a 64-wide step; three stages is 1.5% better than two, async copies 7% worse.
# - per-token K scale with pages that are not a multiple of 64 tokens (32): one step spans two pages,
#   which costs registers again; one stage and no async copies is the fastest of those swept.
BS_CONFIG_PT = (128, 4, 2, 2, True)
BS_CONFIG_PTK = (64, 4, 3, 2, False)
BS_CONFIG_PTK_SMALL_PAGE = (64, 4, 1, 2, False)
# Softmax weights are in [0, 1] after the running-max shift; this fixed factor spreads them over
# FP8's range before the P @ V product and is divided out again at the end.
P_SCALE = tl.constexpr(256.0)


@triton.jit
def _fp8_step(
    q,
    row_scale,
    q_pos,
    m_i,
    l_i,
    acc,
    n0,
    kv_len,
    block_row,
    KC,
    VC,
    KSCALE,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_ksc_b,
    stride_ksc_s,
    stride_ksc_h,
    stride_ksc_t,
    kv_head,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BS: tl.constexpr,
    BN: tl.constexpr,
    K_PER_TOKEN: tl.constexpr,
    MASKED: tl.constexpr,
    UNIFORM_PAGE: tl.constexpr = False,
):
    """One KV block of the online softmax; MASKED adds the causal and bounds handling."""
    offs_n = n0 + tl.arange(0, BN)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV)
    if MASKED:
        in_range = offs_n < kv_len
    if UNIFORM_PAGE:
        # BN divides BS, so the whole KV block sits in one page: a single scalar block-table read
        # instead of a vector of identical ones, and no per-element page arithmetic.
        if MASKED:
            pages = tl.load(block_row + n0 // BS, mask=n0 < kv_len, other=0).to(tl.int64)
        else:
            pages = tl.load(block_row + n0 // BS).to(tl.int64)
        pages_col = pages
    else:
        if MASKED:
            pages = tl.load(block_row + offs_n // BS, mask=in_range, other=0).to(tl.int64)
        else:
            pages = tl.load(block_row + offs_n // BS).to(tl.int64)
        pages_col = pages[:, None]
    slot = (offs_n % BS).to(tl.int64)
    k_ptrs = (
        KC
        + pages_col * stride_kb
        + slot[:, None] * stride_ks
        + kv_head * stride_kh
        + offs_dq[None, :]
    )
    if MASKED:
        k_rows = tl.load(k_ptrs, mask=in_range[:, None], other=0.0)
    else:
        k_rows = tl.load(k_ptrs)
    raw = tl.dot(q, tl.trans(k_rows))
    if K_PER_TOKEN:
        # One fp32 per (token, head), stored [block, slot // 32, head, slot % 32].
        ks_ptrs = (
            KSCALE
            + pages * stride_ksc_b
            + (slot // 32) * stride_ksc_s
            + kv_head * stride_ksc_h
            + (slot % 32) * stride_ksc_t
        )
        if MASKED:
            k_scale = tl.load(ks_ptrs, mask=in_range, other=0.0)
        else:
            k_scale = tl.load(ks_ptrs)
    # The softmax weights carry the factor P_SCALE (= 2**8) from here on, folded into the exponent
    # instead of a multiply per score; l_i and acc both carry it, so it cancels in the final divide.
    if (not K_PER_TOKEN) and (not MASKED):
        # Bulk blocks with one tensor-wide key scale (every score finite, row_scale > 0): take the row
        # max before scaling and fold the row scale and the max shift into one FMA ahead of exp2.
        # (With per-token key scales the extra live vector makes this slower, so they keep the plain form.)
        m_new = tl.maximum(m_i, tl.max(raw, 1) * row_scale)
        m_safe = m_new
        p = tl.math.exp2(raw * row_scale[:, None] - (m_safe[:, None] - 8.0))
    else:
        s = raw * row_scale[:, None]
        if K_PER_TOKEN:
            s = s * k_scale[None, :]
        if MASKED:
            visible = (offs_n[None, :] <= q_pos[:, None]) & in_range[None, :]
            s = tl.where(visible, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        else:
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = m_new
        p = tl.math.exp2(s - (m_safe[:, None] - 8.0))
    alpha = tl.math.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, 1)
    v_ptrs = (
        VC
        + pages_col * stride_vb
        + slot[:, None] * stride_vs
        + kv_head * stride_vh
        + offs_dv[None, :]
    )
    if MASKED:
        v = tl.load(v_ptrs, mask=in_range[:, None], other=0.0)
    else:
        v = tl.load(v_ptrs)
    acc = tl.dot(p.to(tl.float8e4nv), v, acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit
def _attn_kvcache_prefill_fp8_kernel(
    Q,
    KC,
    VC,
    O,
    QSCALE,
    KSCALE,
    VSCALE,
    CU,
    BLOCKS,
    KV_LENS,
    sm_scale_log2,
    stride_blocks,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_qs_b,
    stride_qs_h,
    stride_ksc_b,
    stride_ksc_s,
    stride_ksc_h,
    stride_ksc_t,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BS: tl.constexpr,
    TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_PER_TOKEN: tl.constexpr,
    NBH: tl.constexpr,
):
    tile, bh = _tile_coords(TILES_M, NBH)
    batch = bh // HQ
    head = bh % HQ
    kv_head = head // (HQ // HKV)
    q_start = tl.load(CU + batch).to(tl.int64)
    q_len = tl.load(CU + batch + 1) - tl.load(CU + batch)
    kv_len = tl.load(KV_LENS + batch)
    if tile * BM >= q_len:
        return
    offs_m = tile * BM + tl.arange(0, BM)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV)
    q = tl.load(
        Q + (q_start + offs_m)[:, None] * (HQ * DQ) + head * DQ + offs_dq[None, :],
        mask=(offs_m < q_len)[:, None],
        other=0.0,
    )
    # Per-token, per-head query scale; the tensor-wide key scale (mode 1) folds in once.
    q_scale = tl.load(
        QSCALE + batch.to(tl.int64) * stride_qs_b + head * stride_qs_h + offs_m,
        mask=offs_m < q_len,
        other=0.0,
    )
    if K_PER_TOKEN:
        row_scale = q_scale * sm_scale_log2
    else:
        row_scale = q_scale * (tl.load(KSCALE) * sm_scale_log2)
    q_pos = kv_len - q_len + offs_m
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    hi = tl.minimum(kv_len, kv_len - q_len + (tile + 1) * BM)
    block_row = BLOCKS + batch.to(tl.int64) * stride_blocks
    # Keys up to the tile's first row position are visible to all of its rows: those blocks run
    # without the causal/bounds mask (the bulk of a long sequence). Only the last blocks need it.
    full_end = (tl.minimum(hi, kv_len - q_len + tile * BM + 1) // BN) * BN
    for n0 in range(0, full_end, BN):
        m_i, l_i, acc = _fp8_step(
            q,
            row_scale,
            q_pos,
            m_i,
            l_i,
            acc,
            n0,
            kv_len,
            block_row,
            KC,
            VC,
            KSCALE,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_ksc_b,
            stride_ksc_s,
            stride_ksc_h,
            stride_ksc_t,
            kv_head,
            DQ,
            DV,
            BS,
            BN,
            K_PER_TOKEN,
            False,
        )
    for n0 in range(full_end, hi, BN):
        m_i, l_i, acc = _fp8_step(
            q,
            row_scale,
            q_pos,
            m_i,
            l_i,
            acc,
            n0,
            kv_len,
            block_row,
            KC,
            VC,
            KSCALE,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_ksc_b,
            stride_ksc_s,
            stride_ksc_h,
            stride_ksc_t,
            kv_head,
            DQ,
            DV,
            BS,
            BN,
            K_PER_TOKEN,
            True,
        )
    if K_PER_TOKEN:
        v_scale = tl.load(VSCALE + kv_head)
    else:
        v_scale = tl.load(VSCALE)
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None] * v_scale  # P_SCALE cancels (see _fp8_step)
    tl.store(
        O + (q_start + offs_m)[:, None] * (HQ * DV) + head * DV + offs_dv[None, :],
        out.to(tl.bfloat16),
        mask=(offs_m < q_len)[:, None],
    )


@triton.jit
def _active_cols(
    MASK,
    IDX,
    CNT,
    CU,
    KV_LENS,
    stride_mb,
    stride_mh,
    stride_mr,
    MASK_COLS,
    HQ: tl.constexpr,
    NC: tl.constexpr,
    R: tl.constexpr,
    TILES_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Compact one mask row into the ascending list of its active 128-wide KV columns.

    IDX[bh, tile, :] receives the column numbers, CNT[(bh * R + tile) * 2] the number of active
    columns fully visible to every row of the tile (no causal / bounds mask needed) and
    CNT[... + 1] the total, so the attention kernel runs a counted loop over a gathered list
    instead of testing one flag per KV step.
    """
    pid = tl.program_id(0)
    bh = pid // TILES_M
    tile = pid % TILES_M
    batch = bh // HQ
    head = bh % HQ
    q_len = tl.load(CU + batch + 1) - tl.load(CU + batch)
    kv_len = tl.load(KV_LENS + batch)
    row = bh * R + tile
    if tile * 128 >= q_len:
        tl.store(CNT + row * 2, 0)
        tl.store(CNT + row * 2 + 1, 0)
        return
    hi = tl.minimum(kv_len, kv_len - q_len + (tile + 1) * 128)
    full_cols = tl.minimum(hi, kv_len - q_len + tile * 128 + 1) // 128
    ncols = tl.minimum((hi + 127) // 128, MASK_COLS)
    mask_row = MASK + batch.to(tl.int64) * stride_mb + head * stride_mh + tile * stride_mr
    idx_row = IDX + row.to(tl.int64) * NC
    total = 0
    nfull = 0
    for c0 in range(0, ncols, BLOCK_C):
        cols = c0 + tl.arange(0, BLOCK_C)
        flag = (tl.load(mask_row + cols, mask=cols < ncols, other=0) != 0).to(tl.int32)
        pos = total + tl.cumsum(flag, 0) - 1
        tl.store(idx_row + pos, cols.to(tl.int16), mask=flag != 0)
        total += tl.sum(flag, 0)
        nfull += tl.sum(tl.where(cols < full_cols, flag, 0), 0)
    tl.store(CNT + row * 2, nfull)
    tl.store(CNT + row * 2 + 1, total)


@triton.jit
def _attn_kvcache_blocksparse_fp8_kernel(
    Q,
    KC,
    VC,
    O,
    QSCALE,
    KSCALE,
    VSCALE,
    CU,
    BLOCKS,
    KV_LENS,
    IDX,
    CNT,
    sm_scale_log2,
    stride_blocks,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_qs_b,
    stride_qs_h,
    stride_ksc_b,
    stride_ksc_s,
    stride_ksc_h,
    stride_ksc_t,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BS: tl.constexpr,
    TILES_M: tl.constexpr,
    R: tl.constexpr,
    NC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_PER_TOKEN: tl.constexpr,
    NBH: tl.constexpr,
):
    """Block-sparse FP8 prefill: BM == 128 rows per program, KV columns come from _active_cols."""
    tile, bh = _tile_coords(TILES_M, NBH)
    batch = bh // HQ
    head = bh % HQ
    kv_head = head // (HQ // HKV)
    q_start = tl.load(CU + batch).to(tl.int64)
    q_len = tl.load(CU + batch + 1) - tl.load(CU + batch)
    kv_len = tl.load(KV_LENS + batch)
    if tile * BM >= q_len:
        return
    offs_m = tile * BM + tl.arange(0, BM)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV)
    q = tl.load(
        Q + (q_start + offs_m)[:, None] * (HQ * DQ) + head * DQ + offs_dq[None, :],
        mask=(offs_m < q_len)[:, None],
        other=0.0,
    )
    q_scale = tl.load(
        QSCALE + batch.to(tl.int64) * stride_qs_b + head * stride_qs_h + offs_m,
        mask=offs_m < q_len,
        other=0.0,
    )
    if K_PER_TOKEN:
        row_scale = q_scale * sm_scale_log2
    else:
        row_scale = q_scale * (tl.load(KSCALE) * sm_scale_log2)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    block_row = BLOCKS + batch.to(tl.int64) * stride_blocks
    row = bh * R + tile
    nfull = tl.load(CNT + row * 2)
    total = tl.load(CNT + row * 2 + 1)
    idx_row = IDX + row.to(tl.int64) * NC
    SUB: tl.constexpr = 128 // BN
    kc_h = KC + kv_head * stride_kh
    vc_h = VC + kv_head * stride_vh
    ksc_h = KSCALE + kv_head * stride_ksc_h
    col = tl.load(idx_row + (0) // SUB)
    for it in range(0, nfull * SUB):
        # The next column is read one step ahead so no step waits for its own index load.
        n0 = col.to(tl.int32) * 128 + (it % SUB) * BN
        col = tl.load(idx_row + (it + 1) // SUB)
        m_i, l_i, acc = _fp8_step(
            # q_pos is read by the masked step only.
            q, row_scale, row_scale, m_i, l_i, acc, n0, kv_len, block_row, kc_h, vc_h, ksc_h,
            stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
            stride_ksc_b, stride_ksc_s, stride_ksc_h, stride_ksc_t, 0,
            DQ, DV, BS, BN, K_PER_TOKEN, False, BS % BN == 0,
        )  # fmt: skip
    q_pos = kv_len - q_len + offs_m
    col = tl.load(idx_row + (nfull * SUB) // SUB)
    for it in range(nfull * SUB, total * SUB):
        # The next column is read one step ahead so no step waits for its own index load.
        n0 = col.to(tl.int32) * 128 + (it % SUB) * BN
        col = tl.load(idx_row + (it + 1) // SUB)
        m_i, l_i, acc = _fp8_step(
            q, row_scale, q_pos, m_i, l_i, acc, n0, kv_len, block_row, kc_h, vc_h, ksc_h,
            stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
            stride_ksc_b, stride_ksc_s, stride_ksc_h, stride_ksc_t, 0,
            DQ, DV, BS, BN, K_PER_TOKEN, True, BS % BN == 0,
        )  # fmt: skip
    if K_PER_TOKEN:
        v_scale = tl.load(VSCALE + kv_head)
    else:
        v_scale = tl.load(VSCALE)
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None] * v_scale  # P_SCALE cancels (see _fp8_step)
    tl.store(
        O + (q_start + offs_m)[:, None] * (HQ * DV) + head * DV + offs_dv[None, :],
        out.to(tl.bfloat16),
        mask=(offs_m < q_len)[:, None],
    )


def attention_kvcache_prefill_fp8_async(
    q,
    kcache,
    vcache,
    qscale,
    kscale,
    vscale,
    cu_seqlens_q,
    block_ids,
    kv_lens,
    max_seqlens_q,
    k_per_token,
    out,
    block_mask=None,
):
    from .prefill import pick_config

    if block_mask is not None:
        return _blocksparse_prefill_fp8(
            q, kcache, vcache, qscale, kscale, vscale, cu_seqlens_q, block_ids, kv_lens,
            max_seqlens_q, k_per_token, out, block_mask,
        )  # fmt: skip
    total, hq, dq = q.shape
    block_size, hkv, dv = kcache.shape[1], kcache.shape[2], vcache.shape[3]
    num_batch = kv_lens.numel()
    if not total or not num_batch or not max_seqlens_q:
        return
    bm, bn, warps, stages = pick_config(max_seqlens_q)
    bn = max(bn, 64)
    options = {}
    use_async = False
    if k_per_token:
        # The per-token key scale is one more live vector per tile. On top of a kernel that already
        # uses ~256 registers it forces tens to hundreds of spills (11 ms instead of 0.3 ms at
        # 2K x 8K), so use a tile that fits: 64 wide, 8 waves, no software pipelining (swept; the
        # same behaviour shows on stock Triton 3.6, so it is not specific to FlagTree).
        bn, warps, stages = 64, 8, 1
        if max_seqlens_q > 128:
            # MI355: a 128x64 tile with four waves, two stages and two waves per EU is 1.2-1.7x faster
            # than the 256x64 / 8 wave / 1 stage tile above (q = 512..16K, relative error unchanged at
            # 0.02 against a dequantised bf16 reference). It spills only 6 registers; the per-tensor
            # rule's 128x128 tile spills ~680 here (the key-scale vector is live too) and is 40-60%
            # slower. waves_per_eu must be 2 (1: -30..45%, 3: -55..60%); stages=3 and bm=256 are slower.
            bm, bn, warps, stages = 128, 64, 4, 2
            options = {"waves_per_eu": 2}
    if max_seqlens_q > 128 and not k_per_token:
        # MI355, FP8 per-tensor K: a 128x128 tile with four waves, two stages, no async copies and
        # two waves per EU beats the 256x128 / 8 wave / 3 stage tile above by 1.23x (geomean over
        # q = 512..32K, -6% only at q=2K with kv=8K, +10..+50% elsewhere; relative error unchanged at
        # 0.02 against a dequantised bf16 reference). waves_per_eu=2 is what makes it work: 0 or 1
        # is 13-40% slower than the old tile. 8 waves, 3 stages and 128x256 are all slower.
        bm, bn, warps, stages = 128, 128, 4, 2
        options = {"waves_per_eu": 2}
        use_async = True
    tiles = triton.cdiv(max_seqlens_q, bm)
    ks = kscale.stride() if k_per_token else (0, 0, 0, 0)
    with torch.cuda.device(q.device), async_copy() if use_async else contextlib.nullcontext():
        _attn_kvcache_prefill_fp8_kernel[(tiles * num_batch * hq,)](
            q,
            kcache,
            vcache,
            out,
            qscale,
            kscale,
            vscale,
            cu_seqlens_q,
            block_ids,
            kv_lens,
            (1.0 / math.sqrt(dq)) * _LOG2E,
            block_ids.stride(0),
            kcache.stride(0),
            kcache.stride(1),
            kcache.stride(2),
            vcache.stride(0),
            vcache.stride(1),
            vcache.stride(2),
            qscale.stride(0),
            qscale.stride(1),
            ks[0],
            ks[1],
            ks[2],
            ks[3],
            hq,
            hkv,
            dq,
            dv,
            block_size,
            tiles,
            bm,
            bn,
            k_per_token,
            num_batch * hq,
            num_warps=warps,
            num_stages=stages,
            **options,
        )


def _blocksparse_prefill_fp8(
    q,
    kcache,
    vcache,
    qscale,
    kscale,
    vscale,
    cu_seqlens_q,
    block_ids,
    kv_lens,
    max_seqlens_q,
    k_per_token,
    out,
    block_mask,
):
    total, hq, dq = q.shape
    block_size, hkv, dv = kcache.shape[1], kcache.shape[2], vcache.shape[3]
    num_batch = kv_lens.numel()
    if not total or not num_batch or not max_seqlens_q:
        return
    bm = 128
    if not k_per_token:
        config = BS_CONFIG_PT
    else:
        config = BS_CONFIG_PTK if block_size % 64 == 0 else BS_CONFIG_PTK_SMALL_PAGE
    bn, warps, stages, wpe, use_async = config
    options = {"waves_per_eu": wpe} if wpe else {}
    tiles = triton.cdiv(max_seqlens_q, bm)
    rows, ncols = block_mask.shape[2], block_mask.shape[3]
    nbh = num_batch * hq
    idx = torch.empty(nbh * rows * ncols + 1, dtype=torch.int16, device=q.device)
    cnt = torch.empty((nbh, rows, 2), dtype=torch.int32, device=q.device)
    ks = kscale.stride() if k_per_token else (0, 0, 0, 0)
    with torch.cuda.device(q.device), async_copy() if use_async else contextlib.nullcontext():
        _active_cols[(tiles * nbh,)](
            block_mask,
            idx,
            cnt,
            cu_seqlens_q,
            kv_lens,
            *block_mask.stride()[:3],
            ncols,
            hq,
            ncols,
            rows,
            tiles,
            min(1024, triton.next_power_of_2(ncols)),
            num_warps=1,
        )
        _attn_kvcache_blocksparse_fp8_kernel[(tiles * nbh,)](
            q,
            kcache,
            vcache,
            out,
            qscale,
            kscale,
            vscale,
            cu_seqlens_q,
            block_ids,
            kv_lens,
            idx,
            cnt,
            (1.0 / math.sqrt(dq)) * _LOG2E,
            block_ids.stride(0),
            kcache.stride(0),
            kcache.stride(1),
            kcache.stride(2),
            vcache.stride(0),
            vcache.stride(1),
            vcache.stride(2),
            qscale.stride(0),
            qscale.stride(1),
            ks[0],
            ks[1],
            ks[2],
            ks[3],
            hq,
            hkv,
            dq,
            dv,
            block_size,
            tiles,
            rows,
            ncols,
            bm,
            bn,
            k_per_token,
            nbh,
            num_warps=warps,
            num_stages=stages,
            **options,
        )
