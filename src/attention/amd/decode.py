# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import functools
import math

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _write_out(
    out, O, VSCALE, batch, kv_head, rows, offs_dv,
    HQ: tl.constexpr, HKV: tl.constexpr, DV: tl.constexpr, NTOK: tl.constexpr,
    BM: tl.constexpr, V_MODE: tl.constexpr,
):  # fmt: skip
    G: tl.constexpr = HQ // HKV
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


@triton.jit
def _segment_epilogue(
    acc, m_i, l_i, PART_ACC, PART_M, PART_L, O, VSCALE, batch, kv_head, split, rows, offs_dv,
    HQ: tl.constexpr, HKV: tl.constexpr, DV: tl.constexpr, NTOK: tl.constexpr,
    BM: tl.constexpr, SPLITS: tl.constexpr, V_MODE: tl.constexpr, DIRECT: tl.constexpr,
):  # fmt: skip
    """What a segment does with its partial result.

    DIRECT (one segment per pair): the output is final, so write it and skip the partial buffers
    and the merge kernel. Otherwise publish the partial result (valid rows only) for the merge."""
    G: tl.constexpr = HQ // HKV
    if DIRECT:
        out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
        _write_out(out, O, VSCALE, batch, kv_head, rows, offs_dv, HQ, HKV, DV, NTOK, BM, V_MODE)
    else:
        row_valid = rows < G * NTOK
        slot_base = ((batch * HKV + kv_head) * SPLITS + split).to(tl.int64)
        tl.store(
            PART_ACC + (slot_base * BM + rows)[:, None] * DV + offs_dv[None, :],
            acc,
            mask=row_valid[:, None],
        )
        tl.store(PART_M + slot_base * BM + rows, m_i, mask=row_valid)
        tl.store(PART_L + slot_base * BM + rows, l_i, mask=row_valid)


@triton.jit
def _decode_step(
    q, q_pos, m_i, l_i, acc, n0, end, block_row, KC, VC,
    stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh, kv_head, scale_log2,
    DQ: tl.constexpr, DV: tl.constexpr, BS: tl.constexpr, BN: tl.constexpr,
    MASKED: tl.constexpr,
):  # fmt: skip
    """One KV block of the online softmax. MASKED adds the causal and end-of-segment handling;
    the blocks below every row's causal limit and inside the segment need neither, and skipping
    the compare/select per score is about a third of the VALU work of a decode step."""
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
    s = tl.dot(q, tl.trans(k_rows)) * scale_log2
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
    acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
    return m_new, l_i, acc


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
    O,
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
    DIRECT: tl.constexpr,
    PEEL: tl.constexpr,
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
    # Blocks that lie inside the segment and below the causal limit of the FIRST draft token (which
    # sees the fewest keys) are visible to every row: they need no mask. Only the last few remain.
    start = begin
    if PEEL:
        full_end = tl.minimum(end, kv_len - NTOK + 1)
        n_full = tl.maximum(full_end - begin, 0) // BN
        for i in range(0, n_full):
            m_i, l_i, acc = _decode_step(
                q, q_pos, m_i, l_i, acc, begin + i * BN, end, block_row, KC, VC,
                stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh, kv_head, scale_log2,
                DQ, DV, BS, BN, False,
            )  # fmt: skip
        start = begin + n_full * BN
    for n0 in range(start, end, BN):
        m_i, l_i, acc = _decode_step(
            q, q_pos, m_i, l_i, acc, n0, end, block_row, KC, VC,
            stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh, kv_head, scale_log2,
            DQ, DV, BS, BN, True,
        )  # fmt: skip
    _segment_epilogue(
        acc, m_i, l_i, PART_ACC, PART_M, PART_L, O, None, batch, kv_head, split, rows, offs_dv,
        HQ, HKV, DV, NTOK, BM, SPLITS, 0, DIRECT,
    )  # fmt: skip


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
    BDV: tl.constexpr,
    SB: tl.constexpr,
):
    """Merge the per-segment partial results of one (request, kv head, DV slice).

    No dependency chain across segments: the global row max and the softmax denominator come from
    one pass over the (tiny) m/l arrays, after which every segment's accumulator is an independent
    load, so the loads pipeline instead of paying one memory latency per segment."""
    kv_head = tl.program_id(0)
    batch = tl.program_id(1)
    dv_off = tl.program_id(2) * BDV
    G: tl.constexpr = HQ // HKV
    kv_len = tl.load(KV_LENS + batch) + EXTRA
    used = (kv_len + CHUNK - 1) // CHUNK
    rows = tl.arange(0, BM)
    offs_dv = dv_off + tl.arange(0, BDV)
    base = ((batch * HKV + kv_head) * SPLITS).to(tl.int64)
    sp = tl.arange(0, SB)
    if (SB >= SPLITS) and (SPLITS > 1):
        # Every segment fits in one step: load m, l and the accumulators together (one memory round
        # trip instead of two), then take the max, the weights and the sums in registers.
        ok = (sp < used)[:, None] & (rows < G * NTOK)[None, :]  # only valid rows were written
        slot = (base + sp)[:, None] * BM + rows[None, :]
        m_s = tl.load(PART_M + slot, mask=ok, other=float("-inf"))
        l_s = tl.load(PART_L + slot, mask=ok, other=0.0)
        a_s = tl.load(
            PART_ACC + slot[:, :, None] * DV + offs_dv[None, None, :],
            mask=ok[:, :, None],
            other=0.0,
        )
        m_max = tl.max(m_s, axis=0)
        m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
        w = tl.math.exp2(m_s - m_safe[None, :])
        l_tot = tl.sum(l_s * w, axis=0)
        acc = tl.sum(a_s * w[:, :, None], axis=0)
    else:
        # Pass 1: global max over the used segments, then the denominator.
        m_max = tl.full((BM,), float("-inf"), tl.float32)
        if SPLITS == 1:  # a single segment: its own max is the global max
            m_max = tl.load(PART_M + base * BM + rows, mask=used > 0, other=float("-inf"))
        else:
            for s0 in range(0, used, SB):
                ok = (s0 + sp) < used
                slot = (base + s0 + sp)[:, None] * BM + rows[None, :]
                m_s = tl.load(PART_M + slot, mask=ok[:, None], other=float("-inf"))
                m_max = tl.maximum(m_max, tl.max(m_s, axis=0))
        m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
        l_tot = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, BDV), tl.float32)
        # Pass 2: weights are known, so the accumulator loads do not depend on each other.
        for s0 in range(0, used, SB):
            ok = (s0 + sp) < used
            slot = (base + s0 + sp)[:, None] * BM + rows[None, :]
            m_s = tl.load(PART_M + slot, mask=ok[:, None], other=float("-inf"))
            l_s = tl.load(PART_L + slot, mask=ok[:, None], other=0.0)
            w = tl.math.exp2(m_s - m_safe[None, :])
            l_tot += tl.sum(l_s * w, axis=0)
            a_s = tl.load(
                PART_ACC + slot[:, :, None] * DV + offs_dv[None, None, :],
                mask=ok[:, None, None],
                other=0.0,
            )
            acc += tl.sum(a_s * w[:, :, None], axis=0)
    out = acc / tl.where(l_tot > 0, l_tot, 1.0)[:, None]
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


def decode_peel(chunk, bn):
    """Split the loop into unmasked blocks plus a masked tail only when each workgroup runs enough
    blocks to pay for the second loop's pipeline prologue/epilogue (short loops get slower)."""
    return chunk // bn >= _PEEL_MIN_BLOCKS


_PEEL_MIN_BLOCKS = 24  # B=32/4K KV (17 blocks) and B=128/1K KV (16) get slower, 33+ get faster


def decode_combine(
    part_acc, part_m, part_l, kv_lens, out, extra, vscale, hq, hkv, dv, ntok, bm, chunk, splits,
    v_mode,
):  # fmt: skip
    """Launch the merge kernel; shared by the bf16 and fp8 decode paths.

    With few (request, kv head) pairs the merge is latency bound, so it is spread over narrow DV
    slices (many workgroups) and reads up to 32 segments per step; with many pairs the grid is
    already large, so wide slices and 8 segments per step are cheaper (within 1-3%)."""
    num_batch = kv_lens.numel()
    few_pairs = num_batch * hkv < 128
    bdv = 8 if few_pairs else 32
    sb = max(2, min(32 if few_pairs else 8, triton.next_power_of_2(splits)))
    if few_pairs and bm <= 16 and splits <= 64:
        # One step covers every segment. Only for <=16 rows: with 32 rows (B=8, 32/1) the larger tile
        # costs more than the saved round trip (+2..4%).
        sb = max(2, triton.next_power_of_2(splits))
    _decode_combine_kernel[(hkv, num_batch, dv // bdv)](
        part_acc, part_m, part_l, kv_lens, out, extra, vscale,
        hq, hkv, dv, ntok, bm, chunk, splits, v_mode, bdv, sb,
        num_warps=4,
    )  # fmt: skip


@functools.lru_cache(maxsize=None)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def decode_plan(num_batch, hkv, rows, max_kv, block_size, splitk, device_index, fp8=False):
    """(BM, BN, CHUNK, SPLITS, warps, stages) from static sizes only, so the grid never depends
    on the lengths held in device memory (which keeps the op capturable in a CUDA graph).

    Tuned on MI355 by sweeping tile width, segment length, warps and stages: three stages always
    won; very few (request, kv head) pairs with a long KV want wide tiles and long segments.
    For those, 4 warps beat 8 (fp8 -5..8%, bf16 B=8 -12%). The merge kernel is no longer a serial
    chain over segments, so 32-64 segments pay off (B=1, 16K KV: 30.7 -> ~19.5 us).
    """
    bm = max(16, triton.next_power_of_2(rows))
    few_long = num_batch * hkv <= 8 and max_kv >= 16384
    if few_long:
        # bf16: 64-wide blocks and 128-token minimum segments (B=1, 16K KV: 19.2 -> 17.5 us, 64K:
        # 37.0 -> 35.6); fp8 gains less from them (-4%) and loses at B=4, so it keeps 128 / 512.
        bn, warps, min_chunk = (128, 4, 512) if fp8 else (64, 4, 128)
    else:
        bn, warps, min_chunk = 64, 4, 256
    stages = 3
    if not splitk:
        return bm, bn, triton.cdiv(max_kv, bn) * bn, 1, warps, stages
    # Aim for ~2 segments per CU, but keep each segment long enough to amortise its merge.
    wanted = max(1, -(-2 * _num_cus(device_index) // max(1, num_batch * hkv)))
    # The merge costs ~0.1 us per segment even when spread out, so more than 64 never pays.
    splits = max(1, min(wanted, 64, triton.cdiv(max_kv, min_chunk)))
    if few_long and fp8 and bm >= 32 and num_batch * hkv * splits > _num_cus(device_index):
        # 32+ rows with 128-wide blocks over 3 stages need ~96 KB of LDS, so a CU holds one workgroup;
        # more workgroups than CUs then take a second, half-empty round (B=8, 32K KV, 32/1: 512
        # workgroups, 77.4 us). 64-wide over 2 stages halves the LDS: 33.2 us. Up to one workgroup
        # per CU (B=4, or B=8 at 16K) the wide tile is faster, so it is only used past that point.
        bn, stages = 64, 2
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
    direct = splits == 1
    if direct:
        part_acc = part_m = part_l = None
    else:
        part_acc = torch.empty(
            (num_batch * hkv * splits * bm, dv), device=device, dtype=torch.float32
        )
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
            out,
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
            direct,
            decode_peel(chunk, bn),
            num_warps=warps,
            num_stages=stages,
        )
        if not direct:
            decode_combine(
                part_acc, part_m, part_l, num_seq_kvcache, out, extra, None, hq, hkv, dv, ntok, bm,
                chunk, splits, 0,
            )  # fmt: skip
