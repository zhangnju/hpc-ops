# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import contextlib
import math

import torch
import triton
import triton.language as tl
from triton import knobs

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _tile_coords(TILES_M: tl.constexpr, NBH: tl.constexpr):
    """(query tile, batch*head) of this program for a 1-D grid of TILES_M * NBH programs.

    Programs are dispatched in launch order, so tile-major order is a global longest-processing-time
    schedule: the heaviest (last) causal query tiles of every (batch, head) go first and the light
    ones fill the gaps at the end. A head-major order (one grid axis per head) instead drains whole
    heads one after another and leaves most CUs idle in the tail: +10..+40% at 2K..32K tokens.
    The GPU deals consecutive programs to its 8 XCDs round-robin, so when NBH is a multiple of 8 the
    heads are laid out so that XCD x only sees heads x*NBH/8 ... (x+1)*NBH/8-1, which share few KV
    heads and so keep K/V in that XCD's L2 (+3%).
    """
    lin = tl.program_id(0)
    tile = TILES_M - 1 - lin // NBH
    r = lin % NBH
    if NBH % 8 == 0:
        bh = (r % 8) * (NBH // 8) + r // 8
    else:
        bh = r
    return tile, bh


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
    NBH: tl.constexpr,
):
    # Heavier (later) query tiles start first so the causal triangle does not leave a long tail.
    tile, bh = _tile_coords(TILES_M, NBH)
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
        # K as [DQ, BN]: the pipeliner stages it in the padded LDS layout the MFMA operand read wants.
        k_t = tl.load(K + (start + offs_n)[None, :] * (HKV * DQ) + kv_head * DQ + offs_dq[:, None])
        s = tl.dot(q, k_t)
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
        k_t = tl.load(
            K + (start + offs_n)[None, :] * (HKV * DQ) + kv_head * DQ + offs_dq[:, None],
            mask=(offs_n < seqlen)[None, :],
            other=0.0,
        )
        s = tl.dot(q, k_t) * scale_log2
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


@contextlib.contextmanager
def async_copy():
    """Compile and launch with FlagTree's async global->LDS copies on, for this launch only.

    The knob is process-wide and read at compile time (it is part of the kernel cache key), so it
    is set around the launch and restored, leaving every other operator's kernels as they were.
    """
    previous = knobs.amd.use_async_copy
    knobs.amd.use_async_copy = True
    try:
        yield
    finally:
        knobs.amd.use_async_copy = previous


def pick_dense_config(max_seqlen):
    """(BM, BN, num_warps, num_stages, async_copy, options) tuned on MI355 (gfx950, wave64).

    Beyond 128 tokens the 128x64 tile with four waves, async copies, the "attention" scheduling
    hint and two waves per EU wins at every length measured: 512 tokens 210 -> 301 TFLOPS, 2K
    392 -> 459, 8K 572 -> 718, 16K 738 -> 880, 32K 884 -> 947. Without async copies the hint and
    occupancy alone give about +8% at 8K; the bigger 256x128 tile with three stages (the previous
    choice) does not fit in LDS with them. 128x128 with async copies is slower and was once
    inexact, 256x64 with async copies is inexact (error 0.03 against 0.002), so neither is used.
    Below that the tile shrinks with the sequence, as a 128-row tile is mostly padding.
    """
    if max_seqlen <= 64:
        return 64, 64, 4, 1, False, {}
    if max_seqlen <= 128:
        return 128, 32, 4, 1, False, {}
    return 128, 64, 4, 2, True, {"schedule_hint": "attention", "waves_per_eu": 2}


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
    bm, bn, warps, stages, use_async, options = pick_dense_config(max_seqlens_q)
    tiles = triton.cdiv(max_seqlens_q, bm)
    with torch.cuda.device(q.device), async_copy() if use_async else contextlib.nullcontext():
        _attn_prefill_kernel[(tiles * num_batch * hq,)](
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
            num_batch * hq,
            num_warps=warps,
            num_stages=stages,
            **options,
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
    NBH: tl.constexpr,
    UNIFORM_PAGE: tl.constexpr = False,
):
    """Prefill of the last q_len tokens of each request against its paged KV cache.

    UNIFORM_PAGE: set when BN divides BS, so one KV step never crosses a page boundary and the
    whole step shares one page: the block table is then read once as a scalar instead of as a
    vector of BN identical entries (see the block-sparse fp8 kernel's _fp8_step for the same
    trick).
    """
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
        if UNIFORM_PAGE:
            page = tl.load(block_row + n0 // BS).to(tl.int64)
            pages_k, pages_v = page, page
        else:
            pages = tl.load(block_row + offs_n // BS).to(tl.int64)
            pages_k, pages_v = pages[None, :], pages[:, None]
        slot = (offs_n % BS).to(tl.int64)
        k_t = tl.load(
            KC
            + pages_k * stride_kb
            + slot[None, :] * stride_ks
            + kv_head * stride_kh
            + offs_dq[:, None]
        )
        s = tl.dot(q, k_t)
        m_new = tl.maximum(m_i, tl.max(s, 1) * scale_log2)
        p = tl.math.exp2(s * scale_log2 - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            VC
            + pages_v * stride_vb
            + slot[:, None] * stride_vs
            + kv_head * stride_vh
            + offs_dv[None, :]
        )
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        m_i = m_new
    for n0 in range(full_end, hi, BN):
        offs_n = n0 + tl.arange(0, BN)
        in_range = offs_n < kv_len
        if UNIFORM_PAGE:
            page = tl.load(block_row + n0 // BS, mask=n0 < kv_len, other=0).to(tl.int64)
            pages_k, pages_v = page, page
        else:
            pages = tl.load(block_row + offs_n // BS, mask=in_range, other=0).to(tl.int64)
            pages_k, pages_v = pages[None, :], pages[:, None]
        slot = (offs_n % BS).to(tl.int64)
        k_t = tl.load(
            KC
            + pages_k * stride_kb
            + slot[None, :] * stride_ks
            + kv_head * stride_kh
            + offs_dq[:, None],
            mask=in_range[None, :],
            other=0.0,
        )
        s = tl.dot(q, k_t) * scale_log2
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
            + pages_v * stride_vb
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
    bm, bn, warps, stages, use_async, options = pick_dense_config(max_seqlens_q)
    tiles = triton.cdiv(max_seqlens_q, bm)
    uniform_page = block_size % bn == 0
    with torch.cuda.device(q.device), async_copy() if use_async else contextlib.nullcontext():
        _attn_kvcache_prefill_kernel[(tiles * num_batch * hq,)](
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
            num_batch * hq,
            uniform_page,
            num_warps=warps,
            num_stages=stages,
            **options,
        )
