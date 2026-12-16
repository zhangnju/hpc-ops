# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import math

import torch
import triton
import triton.language as tl

from .decode import _segment_epilogue, decode_combine, decode_peel, decode_plan

_LOG2E = 1.4426950408889634
P_SCALE = tl.constexpr(256.0)


@triton.jit
def _decode_step_fp8(
    q, row_scale, q_pos, m_i, l_i, acc, n0, end, block_row, KC, VC, KSCALE,
    stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
    stride_ksb, stride_kss, stride_ksh, kv_head,
    DQ: tl.constexpr, DV: tl.constexpr, BS: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
    K_PER_TOKEN: tl.constexpr, MASKED: tl.constexpr,
):  # fmt: skip
    """One KV block of the fp8 online softmax; MASKED adds the causal / end-of-segment handling
    (see decode.py: the unmasked variant drops about a third of the per-score VALU work)."""
    offs_n = n0 + tl.arange(0, BN)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV)
    if MASKED:
        in_range = offs_n < end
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
    v_ptrs = (
        VC
        + pages[:, None] * stride_vb
        + slot[:, None] * stride_vs
        + kv_head * stride_vh
        + offs_dv[None, :]
    )
    if MASKED:
        k_rows = tl.load(k_ptrs, mask=in_range[:, None], other=0.0)
    else:
        k_rows = tl.load(k_ptrs)
    s = tl.dot(q, tl.trans(k_rows)) * row_scale[:, None]
    if K_PER_TOKEN:
        # kscale is the [blocks, 4*BS/D, heads, D] byte view of the fp32 scales: per head, BS
        # floats (4*BS bytes) laid out row after row, i.e. token t at byte 4t of the head's area.
        byte = slot * 4
        scale_ptr = (
            KSCALE
            + pages * stride_ksb
            + (byte // DQ) * stride_kss
            + kv_head * stride_ksh
            + byte % DQ
        ).to(tl.pointer_type(tl.float32))
        # Broadcast the per-token scales over the score rows with a tiny fp32 MFMA: a [4, BN] tile that
        # holds the scales in row 0 (and zeros elsewhere) times ones[BM, 4] lands directly in the
        # layout of s. The tile is an ordinary dot operand, so it is software pipelined like K; a
        # 1D scale load had to be prefetched by hand and a 2D broadcast load does not compile
        # once the loop is peeled. Four rows is the smallest K that works and the cheapest.
        kr = tl.arange(0, 4)
        scale_tile_ptr = scale_ptr[None, :] + kr[:, None] * 0
        if MASKED:
            scale_tile = tl.load(
                scale_tile_ptr, mask=(kr[:, None] == 0) & in_range[None, :], other=0.0
            )
        else:
            scale_tile = tl.load(scale_tile_ptr, mask=kr[:, None] == 0, other=0.0)
        ones = tl.full((BM, 4), 1.0, tl.float32)
        s = s * tl.dot(ones, scale_tile, input_precision="ieee")
    if MASKED:
        visible = (offs_n[None, :] <= q_pos[:, None]) & in_range[None, :]
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1))  # every score is finite here
        m_safe = m_new
    p = tl.math.exp2(s - m_safe[:, None])
    alpha = tl.math.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, 1)
    if MASKED:
        v = tl.load(v_ptrs, mask=in_range[:, None], other=0.0)
    else:
        v = tl.load(v_ptrs)
    acc = tl.dot((p * P_SCALE).to(tl.float8e4nv), v, acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit
def _decode_split_fp8_kernel(
    Q,
    KC,
    VC,
    BLOCKS,
    KV_LENS,
    QSCALE,
    KSCALE,
    PART_ACC,
    PART_M,
    PART_L,
    O,
    VSCALE,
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
    stride_ksb,
    stride_kss,
    stride_ksh,
    EXTRA,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BS: tl.constexpr,
    NTOK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CHUNK: tl.constexpr,
    SPLITS: tl.constexpr,
    K_PER_TOKEN: tl.constexpr,
    DIRECT: tl.constexpr,
    PEEL: tl.constexpr,
):
    """FP8 version of the split-KV decode kernel (see decode.py for the structure)."""
    split = tl.program_id(0)
    kv_head = tl.program_id(1)
    batch = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    kv_len = tl.load(KV_LENS + batch) + EXTRA
    begin = split * CHUNK
    if begin >= kv_len:
        return
    rows = tl.arange(0, BM)
    row_valid = rows < G * NTOK
    group = rows // NTOK
    token = rows % NTOK
    head = kv_head * G + group
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV)
    q = tl.load(
        Q + (batch * NTOK + token)[:, None] * (HQ * DQ) + head[:, None] * DQ + offs_dq[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    # One query scale per (request, head), shared by the request's draft tokens.
    q_scale = tl.load(
        QSCALE + batch.to(tl.int64) * stride_qs_b + head * stride_qs_h, mask=row_valid, other=0.0
    )
    if K_PER_TOKEN:
        row_scale = q_scale * sm_scale_log2
    else:
        row_scale = q_scale * (tl.load(KSCALE) * sm_scale_log2)
    q_pos = kv_len - NTOK + token
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    end = tl.minimum(begin + CHUNK, kv_len)
    block_row = BLOCKS + batch.to(tl.int64) * stride_blocks
    start = begin
    if PEEL:
        full_end = tl.minimum(end, kv_len - NTOK + 1)
        n_full = tl.maximum(full_end - begin, 0) // BN
        for i in range(0, n_full):
            m_i, l_i, acc = _decode_step_fp8(
                q, row_scale, q_pos, m_i, l_i, acc, begin + i * BN, end, block_row, KC, VC, KSCALE,
                stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
                stride_ksb, stride_kss, stride_ksh, kv_head,
                DQ, DV, BS, BN, BM, K_PER_TOKEN, False,
            )  # fmt: skip
        start = begin + n_full * BN
    for n0 in range(start, end, BN):
        m_i, l_i, acc = _decode_step_fp8(
            q, row_scale, q_pos, m_i, l_i, acc, n0, end, block_row, KC, VC, KSCALE,
            stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
            stride_ksb, stride_kss, stride_ksh, kv_head,
            DQ, DV, BS, BN, BM, K_PER_TOKEN, True,
        )  # fmt: skip
    _segment_epilogue(
        acc, m_i, l_i, PART_ACC, PART_M, PART_L, O, VSCALE, batch, kv_head, split, rows, offs_dv,
        HQ, HKV, DV, NTOK, BM, SPLITS, 2 if K_PER_TOKEN else 1, DIRECT,
    )  # fmt: skip


def attention_decode_fp8_async(
    q,
    kcache,
    vcache,
    block_size,
    qscale,
    kscale,
    vscale,
    block_ids,
    num_seq_kvcache,
    mtp,
    new_kv_included,
    splitk,
    k_per_token,
    out,
):
    total, hq, dq = q.shape
    hkv, dv = kcache.shape[2], vcache.shape[3]
    ntok = mtp + 1
    num_batch = num_seq_kvcache.numel()
    if not num_batch:
        return
    rows = (hq // hkv) * ntok
    max_kv = block_ids.shape[1] * block_size
    bm, bn, chunk, splits, warps, stages = decode_plan(
        num_batch, hkv, rows, max_kv, block_size, splitk, q.device.index or 0, fp8=True
    )
    bn = max(bn, 64)
    device = q.device
    direct = splits == 1
    if direct:
        part_acc = part_m = part_l = None
    else:
        part_acc = torch.empty(
            (num_batch * hkv * splits * bm, dv), device=device, dtype=torch.float32
        )
        part_m = torch.empty((num_batch * hkv * splits * bm,), device=device, dtype=torch.float32)
        part_l = torch.empty_like(part_m)
    # With many workgroups the 136 VGPRs of this kernel leave a CU room for 3 of the 4 it is handed,
    # so a last, mostly idle round of workgroups follows; capping VGPRs for 4 per CU is 3-9% faster.
    # With few workgroups (B=1) the cap only forces spills (+17%).
    programs = splits * hkv * num_batch
    waves_per_eu = 0
    if programs >= 512:
        # Capping at 4 waves per SIMD (128 VGPRs) only pays when a CU is handed 4 workgroups; the
        # per-token 32-row tile spills badly under it (10x slower), so it gets a looser cap.
        waves_per_eu = 4
        if k_per_token and bm >= 32:
            waves_per_eu = 2
        elif bm < 32 and programs < 1024:
            waves_per_eu = 3
    extra = 0 if new_kv_included else ntok
    kss = kscale.stride() if k_per_token else (0, 0, 0, 0)
    with torch.cuda.device(device):
        _decode_split_fp8_kernel[(splits, hkv, num_batch)](
            q,
            kcache,
            vcache,
            block_ids,
            num_seq_kvcache,
            qscale,
            kscale,
            part_acc,
            part_m,
            part_l,
            out,
            vscale,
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
            kss[0],
            kss[1],
            kss[2],
            extra,
            hq,
            hkv,
            dq,
            dv,
            block_size,
            ntok,
            bm,
            bn,
            chunk,
            splits,
            k_per_token,
            direct,
            decode_peel(chunk, bn),
            num_warps=warps,
            num_stages=stages,
            waves_per_eu=waves_per_eu,
        )
        if not direct:
            decode_combine(
                part_acc, part_m, part_l, num_seq_kvcache, out, extra, vscale, hq, hkv, dv, ntok,
                bm, chunk, splits, 2 if k_per_token else 1,
            )  # fmt: skip
