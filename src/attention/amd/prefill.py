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
    for n0 in range(0, hi, BN):
        offs_n = n0 + tl.arange(0, BN)
        if K_ROWMAJOR:
            # Contiguous rows of K, transposed in registers/LDS for the dot.
            k_rows = tl.load(
                K + (start + offs_n)[:, None] * (HKV * DQ) + kv_head * DQ + offs_dq[None, :],
                mask=(offs_n < seqlen)[:, None],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k_rows)) * scale_log2
        else:
            k = tl.load(
                K + (start + offs_n)[None, :] * (HKV * DQ) + kv_head * DQ + offs_dq[:, None],
                mask=(offs_n < seqlen)[None, :],
                other=0.0,
            )
            s = tl.dot(q, k) * scale_log2
        visible = (offs_m[:, None] >= offs_n[None, :]) & (offs_n < seqlen)[None, :]
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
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
