# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import math

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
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
):
    """One KV block of the online softmax; MASKED adds the causal and bounds handling."""
    offs_n = n0 + tl.arange(0, BN)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV)
    if MASKED:
        in_range = offs_n < kv_len
        pages = tl.load(block_row + offs_n // BS, mask=in_range, other=0).to(tl.int64)
    else:
        pages = tl.load(block_row + offs_n // BS).to(tl.int64)
    slot = (offs_n % BS).to(tl.int64)
    k_ptrs = (
        KC
        + pages[:, None] * stride_kb
        + slot[:, None] * stride_ks
        + kv_head * stride_kh
        + offs_dq[None, :]
    )
    if MASKED:
        k_rows = tl.load(k_ptrs, mask=in_range[:, None], other=0.0)
    else:
        k_rows = tl.load(k_ptrs)
    s = tl.dot(q, tl.trans(k_rows)) * row_scale[:, None]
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
        s = s * k_scale[None, :]
    if MASKED:
        visible = (offs_n[None, :] <= q_pos[:, None]) & in_range[None, :]
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = m_new
    p = tl.math.exp2(s - m_safe[:, None])
    alpha = tl.math.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, 1)
    v_ptrs = (
        VC
        + pages[:, None] * stride_vb
        + slot[:, None] * stride_vs
        + kv_head * stride_vh
        + offs_dv[None, :]
    )
    if MASKED:
        v = tl.load(v_ptrs, mask=in_range[:, None], other=0.0)
    else:
        v = tl.load(v_ptrs)
    acc = tl.dot((p * P_SCALE).to(tl.float8e4nv), v, acc * alpha[:, None])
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
    MASK,
    stride_mb,
    stride_mh,
    stride_mr,
    MASK_COLS,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BS: tl.constexpr,
    TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_PER_TOKEN: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    tile = TILES_M - 1 - tl.program_id(0)
    bh = tl.program_id(1)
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
        # A 128x128 mask block (rows are this program's tile, columns 128 KV positions) that is off
        # is skipped whole: neither its K nor its V is loaded.
        active = True
        if HAS_MASK:
            col = n0 // 128
            flag = tl.load(
                MASK + batch.to(tl.int64) * stride_mb + head * stride_mh + tile * stride_mr + col,
                mask=col < MASK_COLS,
                other=0,
            )
            active = flag != 0
        if active:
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
        active = True
        if HAS_MASK:
            col = n0 // 128
            flag = tl.load(
                MASK + batch.to(tl.int64) * stride_mb + head * stride_mh + tile * stride_mr + col,
                mask=col < MASK_COLS,
                other=0,
            )
            active = flag != 0
        if active:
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
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None] * (v_scale / P_SCALE)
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

    total, hq, dq = q.shape
    block_size, hkv, dv = kcache.shape[1], kcache.shape[2], vcache.shape[3]
    num_batch = kv_lens.numel()
    if not total or not num_batch or not max_seqlens_q:
        return
    bm, bn, warps, stages = pick_config(max_seqlens_q)
    bn = max(bn, 64)
    if block_mask is not None:
        # One program per 128-row mask block, so each KV step reads a single mask value. Swept on
        # MI355: a 64-wide KV step with 4 waves is ~1.8x faster than the dense kernel's 128 / 8.
        bm, bn, warps = 128, 64, 4
        stages = 1 if k_per_token else 2  # FP8 MFMA wants K >= 64 for the P @ V product
    if k_per_token:
        # The per-token key scale is one more live vector per tile. On top of a kernel that already
        # uses ~256 registers it forces tens to hundreds of spills (11 ms instead of 0.3 ms at
        # 2K x 8K), so use a tile that fits: 64 wide, 8 waves, no software pipelining (swept; the
        # same behaviour shows on stock Triton 3.6, so it is not specific to FlagTree).
        bn, warps, stages = 64, 8, 1
    tiles = triton.cdiv(max_seqlens_q, bm)
    ks = kscale.stride() if k_per_token else (0, 0, 0, 0)
    with torch.cuda.device(q.device):
        _attn_kvcache_prefill_fp8_kernel[(tiles, num_batch * hq)](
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
            block_mask,
            *(block_mask.stride()[:3] if block_mask is not None else (0, 0, 0)),
            block_mask.shape[3] if block_mask is not None else 0,
            hq,
            hkv,
            dq,
            dv,
            block_size,
            tiles,
            bm,
            bn,
            k_per_token,
            block_mask is not None,
            num_warps=warps,
            num_stages=stages,
        )
