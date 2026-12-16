# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import math

import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _attn_prefill_kernel(
    Q,
    K,
    V,
    O,
    SEQLENS,
    CU,
    scale_log2,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_ROWMAJOR: tl.constexpr,
):
    # Heavier (later) query tiles start first so the causal triangle does not leave a long tail.
    tile = TILES_M - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // HQ
    head = bh % HQ
    kv_head = head // (HQ // HKV)
    seqlen = tl.load(SEQLENS + batch)
    if tile * BM >= seqlen:
        return
    start = tl.load(CU + batch).to(tl.int64)
    offs_m = tile * BM + tl.arange(0, BM)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV)
    q = tl.load(
        Q + (start + offs_m)[:, None] * (HQ * DQ) + head * DQ + offs_dq[None, :],
        mask=(offs_m < seqlen)[:, None],
        other=0.0,
    )
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    # Causal: this tile only sees keys up to its last row.
    hi = tl.minimum(seqlen, (tile + 1) * BM)
    # Keys up to this tile's first row are visible to every row of it, so those blocks need no
    # causal mask, no bounds mask and no inf handling: the bulk of a long sequence.
    full_end = (tl.minimum(hi, tile * BM) // BN) * BN
    for n0 in range(0, full_end, BN):
        offs_n = n0 + tl.arange(0, BN)
        k_rows = tl.load(
            K + (start + offs_n)[:, None] * (HKV * DQ) + kv_head * DQ + offs_dq[None, :]
        )
        s = tl.dot(q, tl.trans(k_rows))
        # exp2(s*c - m*c) with the raw max m: one multiply-add per score instead of a scaling pass.
        m_new = tl.maximum(m_i, tl.max(s, 1) * scale_log2)
        p = tl.math.exp2(s * scale_log2 - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + (start + offs_n)[:, None] * (HKV * DV) + kv_head * DV + offs_dv[None, :])
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        m_i = m_new
    for n0 in range(full_end, hi, BN):
        offs_n = n0 + tl.arange(0, BN)
        k_rows = tl.load(
            K + (start + offs_n)[:, None] * (HKV * DQ) + kv_head * DQ + offs_dq[None, :],
            mask=(offs_n < seqlen)[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k_rows)) * scale_log2
        visible = (offs_m[:, None] >= offs_n[None, :]) & (offs_n < seqlen)[None, :]
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + (start + offs_n)[:, None] * (HKV * DV) + kv_head * DV + offs_dv[None, :],
            mask=(offs_n < seqlen)[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(
        O + (start + offs_m)[:, None] * (HQ * DV) + head * DV + offs_dv[None, :],
        out.to(tl.bfloat16),
        mask=(offs_m < seqlen)[:, None],
    )


def pick_config(max_seqlen):
    """(BM, BN, num_warps, num_stages) tuned on MI355 (gfx950, wave64) by the longest sequence.

    Long sequences want the 256x128 tile with three stages (S=8K: 255 -> 450 TFLOPS, S=16K:
    327 -> 598); below ~256 tokens a 256-row tile is mostly padding, so the tile shrinks with the
    sequence.
    """
    if max_seqlen <= 64:
        return 64, 64, 4, 1
    if max_seqlen <= 128:
        return 128, 32, 4, 1
    if max_seqlen <= 1024:
        return 256, 64, 8, 2
    return 256, 128, 8, 3


def attention_prefill_async(q, k, v, seqlens_q, cu_seqlens_q, max_seqlens_q, out):
    total, hq, dq = q.shape
    hkv, dv = k.shape[1], v.shape[2]
    num_batch = seqlens_q.numel()
    if not total or not num_batch or not max_seqlens_q:
        return
    bm, bn, warps, stages = pick_config(max_seqlens_q)
    tiles = triton.cdiv(max_seqlens_q, bm)
    with torch.cuda.device(q.device):
        _attn_prefill_kernel[(tiles, num_batch * hq)](
            q,
            k,
            v,
            out,
            seqlens_q,
            cu_seqlens_q,
            (1.0 / math.sqrt(dq)) * 1.4426950408889634,
            hq,
            hkv,
            dq,
            dv,
            tiles,
            bm,
            bn,
            True,
            num_warps=warps,
            num_stages=stages,
        )


@triton.jit
def _attn_kvcache_prefill_kernel(
    Q,
    KC,
    VC,
    O,
    CU,
    BLOCKS,
    KV_LENS,
    scale_log2,
    stride_blocks,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BS: tl.constexpr,
    TILES_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Prefill of the last q_len tokens of each request against its paged KV cache."""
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
    # Query i sits at kv position kv_len - q_len + i and sees keys up to and including it.
    q_pos = kv_len - q_len + offs_m
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    hi = tl.minimum(kv_len, kv_len - q_len + (tile + 1) * BM)
    block_row = BLOCKS + batch.to(tl.int64) * stride_blocks
    # Keys up to the tile's first row position are visible to all of its rows (see the dense kernel).
    full_end = (tl.minimum(hi, kv_len - q_len + tile * BM + 1) // BN) * BN
    for n0 in range(0, full_end, BN):
        offs_n = n0 + tl.arange(0, BN)
        pages = tl.load(block_row + offs_n // BS).to(tl.int64)
        slot = (offs_n % BS).to(tl.int64)
        k_rows = tl.load(
            KC
            + pages[:, None] * stride_kb
            + slot[:, None] * stride_ks
            + kv_head * stride_kh
            + offs_dq[None, :]
        )
        s = tl.dot(q, tl.trans(k_rows))
        m_new = tl.maximum(m_i, tl.max(s, 1) * scale_log2)
        p = tl.math.exp2(s * scale_log2 - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            VC
            + pages[:, None] * stride_vb
            + slot[:, None] * stride_vs
            + kv_head * stride_vh
            + offs_dv[None, :]
        )
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        m_i = m_new
    for n0 in range(full_end, hi, BN):
        offs_n = n0 + tl.arange(0, BN)
        in_range = offs_n < kv_len
        pages = tl.load(block_row + offs_n // BS, mask=in_range, other=0).to(tl.int64)
        slot = (offs_n % BS).to(tl.int64)
        k_rows = tl.load(
            KC
            + pages[:, None] * stride_kb
            + slot[:, None] * stride_ks
            + kv_head * stride_kh
            + offs_dq[None, :],
            mask=in_range[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k_rows)) * scale_log2
        visible = (offs_n[None, :] <= q_pos[:, None]) & in_range[None, :]
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # A row that has seen no key yet keeps m == -inf; subtract 0 there to avoid inf - inf.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            VC
            + pages[:, None] * stride_vb
            + slot[:, None] * stride_vs
            + kv_head * stride_vh
            + offs_dv[None, :],
            mask=in_range[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        m_i = m_new
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(
        O + (q_start + offs_m)[:, None] * (HQ * DV) + head * DV + offs_dv[None, :],
        out.to(tl.bfloat16),
        mask=(offs_m < q_len)[:, None],
    )


def attention_kvcache_prefill_async(
    q, kcache, vcache, cu_seqlens_q, block_ids, kv_lens, max_seqlens_q, out
):
    total, hq, dq = q.shape
    block_size, hkv, dv = kcache.shape[1], kcache.shape[2], vcache.shape[3]
    num_batch = kv_lens.numel()
    if not total or not num_batch or not max_seqlens_q:
        return
    bm, bn, warps, stages = pick_config(max_seqlens_q)
    tiles = triton.cdiv(max_seqlens_q, bm)
    with torch.cuda.device(q.device):
        _attn_kvcache_prefill_kernel[(tiles, num_batch * hq)](
            q,
            kcache,
            vcache,
            out,
            cu_seqlens_q,
            block_ids,
            kv_lens,
            (1.0 / math.sqrt(dq)) * 1.4426950408889634,
            block_ids.stride(0),
            kcache.stride(0),
            kcache.stride(1),
            kcache.stride(2),
            vcache.stride(0),
            vcache.stride(1),
            vcache.stride(2),
            hq,
            hkv,
            dq,
            dv,
            block_size,
            tiles,
            bm,
            bn,
            num_warps=warps,
            num_stages=stages,
        )
