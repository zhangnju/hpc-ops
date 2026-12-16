# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import functools
import math

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _decode_split_kernel(
    Q,
    KC,
    VC,
    BLOCKS,
    KV_LENS,
    PART_ACC,
    PART_M,
    PART_L,
    scale_log2,
    stride_blocks,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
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
):
    """One KV segment of one (request, kv head): all its q heads and draft tokens as BM rows."""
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
    q_pos = kv_len - NTOK + token  # draft token t sees every cached key plus drafts up to itself
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    end = tl.minimum(begin + CHUNK, kv_len)
    block_row = BLOCKS + batch.to(tl.int64) * stride_blocks
    for n0 in range(begin, end, BN):
        offs_n = n0 + tl.arange(0, BN)
        in_range = offs_n < end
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
    slot_base = ((batch * HKV + kv_head) * SPLITS + split).to(tl.int64)
    tl.store(PART_ACC + (slot_base * BM + rows)[:, None] * DV + offs_dv[None, :], acc)
    tl.store(PART_M + slot_base * BM + rows, m_i)
    tl.store(PART_L + slot_base * BM + rows, l_i)


@triton.jit
def _decode_combine_kernel(
    PART_ACC,
    PART_M,
    PART_L,
    KV_LENS,
    O,
    EXTRA,
    VSCALE,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    DV: tl.constexpr,
    NTOK: tl.constexpr,
    BM: tl.constexpr,
    CHUNK: tl.constexpr,
    SPLITS: tl.constexpr,
    V_MODE: tl.constexpr,
):
    kv_head = tl.program_id(0)
    batch = tl.program_id(1)
    G: tl.constexpr = HQ // HKV
    kv_len = tl.load(KV_LENS + batch) + EXTRA
    used = (kv_len + CHUNK - 1) // CHUNK
    rows = tl.arange(0, BM)
    offs_dv = tl.arange(0, DV)
    m_run = tl.full((BM,), float("-inf"), tl.float32)
    l_run = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DV), tl.float32)
    for split in range(0, used):
        slot_base = ((batch * HKV + kv_head) * SPLITS + split).to(tl.int64)
        m_s = tl.load(PART_M + slot_base * BM + rows)
        l_s = tl.load(PART_L + slot_base * BM + rows)
        a_s = tl.load(PART_ACC + (slot_base * BM + rows)[:, None] * DV + offs_dv[None, :])
        m_new = tl.maximum(m_run, m_s)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        w_old = tl.math.exp2(m_run - m_safe)
        w_new = tl.math.exp2(m_s - m_safe)
        l_run = l_run * w_old + l_s * w_new
        acc = acc * w_old[:, None] + a_s * w_new[:, None]
        m_run = m_new
    out = acc / tl.where(l_run > 0, l_run, 1.0)[:, None]
    if V_MODE == 1:  # FP8 values, one scale for the tensor; P was scaled by 256 before quantizing
        out = out * (tl.load(VSCALE) / 256.0)
    elif V_MODE == 2:  # one scale per kv head
        out = out * (tl.load(VSCALE + kv_head) / 256.0)
    group = rows // NTOK
    token = rows % NTOK
    head = kv_head * G + group
    tl.store(
        O + (batch * NTOK + token)[:, None] * (HQ * DV) + head[:, None] * DV + offs_dv[None, :],
        out.to(tl.bfloat16),
        mask=(rows < G * NTOK)[:, None],
    )


@functools.lru_cache(maxsize=None)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def decode_plan(num_batch, hkv, rows, max_kv, block_size, splitk, device_index):
    """(BM, BN, CHUNK, SPLITS, warps, stages) from static sizes only, so the grid never depends
    on the lengths held in device memory (which keeps the op capturable in a CUDA graph).

    Tuned on MI355 by sweeping tile width, segment length, warps and stages: three stages always
    won; very few (request, kv head) pairs with a long KV want wide tiles and long segments.
    """
    bm = max(16, triton.next_power_of_2(rows))
    few_long = num_batch * hkv <= 8 and max_kv >= 16384
    bn, warps, min_chunk = (128, 8, 1024) if few_long else (64, 4, 256)
    stages = 3
    if not splitk:
        return bm, bn, triton.cdiv(max_kv, bn) * bn, 1, warps, stages
    # Aim for ~2 segments per CU, but keep each segment long enough to amortise its merge.
    wanted = max(1, -(-2 * _num_cus(device_index) // max(1, num_batch * hkv)))
    splits = max(1, min(wanted, triton.cdiv(max_kv, min_chunk)))
    chunk = triton.cdiv(triton.cdiv(max_kv, splits), bn) * bn
    return bm, bn, chunk, triton.cdiv(max_kv, chunk), warps, stages


def attention_decode_async(
    q, kcache, vcache, block_ids, num_seq_kvcache, mtp, new_kv_included, splitk, out
):
    total, hq, dq = q.shape
    block_size, hkv, dv = kcache.shape[1], kcache.shape[2], vcache.shape[3]
    ntok = mtp + 1
    num_batch = num_seq_kvcache.numel()
    if not num_batch:
        return
    rows = (hq // hkv) * ntok
    max_kv = block_ids.shape[1] * block_size
    bm, bn, chunk, splits, warps, stages = decode_plan(
        num_batch, hkv, rows, max_kv, block_size, splitk, q.device.index or 0
    )
    device = q.device
    part_acc = torch.empty((num_batch * hkv * splits * bm, dv), device=device, dtype=torch.float32)
    part_m = torch.empty((num_batch * hkv * splits * bm,), device=device, dtype=torch.float32)
    part_l = torch.empty_like(part_m)
    extra = 0 if new_kv_included else ntok
    with torch.cuda.device(device):
        _decode_split_kernel[(splits, hkv, num_batch)](
            q,
            kcache,
            vcache,
            block_ids,
            num_seq_kvcache,
            part_acc,
            part_m,
            part_l,
            (1.0 / math.sqrt(dq)) * _LOG2E,
            block_ids.stride(0),
            kcache.stride(0),
            kcache.stride(1),
            kcache.stride(2),
            vcache.stride(0),
            vcache.stride(1),
            vcache.stride(2),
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
            num_warps=warps,
            num_stages=stages,
        )
        _decode_combine_kernel[(hkv, num_batch)](
            part_acc,
            part_m,
            part_l,
            num_seq_kvcache,
            out,
            extra,
            None,
            hq,
            hkv,
            dv,
            ntok,
            bm,
            chunk,
            splits,
            0,
            num_warps=4,
        )
