# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl

# The only configuration the CUDA kernels support: 128-token stem blocks sampled with stride 16, so
# each block has 16 groups of 8 rows (row = group + 16 * sample) and 128-wide heads.
BLOCK = 128
STRIDE = 16
SAMPLES = BLOCK // STRIDE
DIM = 128
# OAM gemm tile configurations: (BM, BN, BK, num_warps, num_stages, XCD remap). The operands are
# re-read once per tile, so big problems want big tiles (less L2 traffic) while small ones need many
# tiles to keep the CUs busy; the two thresholds are 64 x 64 tile counts.
GEMM_TINY = (64, 64, 128, 4, 2, True)
GEMM_MEDIUM = (64, 128, 128, 8, 2, True)
GEMM_LARGE = (128, 128, 64, 8, 2, True)
GEMM_MEDIUM_TILES = 1024
GEMM_LARGE_TILES = 4096
GEMM_CONFIG = None  # override for experiments
STRIDE_C = tl.constexpr(STRIDE)
SAMPLES_C = tl.constexpr(SAMPLES)


@triton.jit
def _prep_kv_kernel(
    KC,
    VC,
    BLOCK_IDS,
    KV_LENS,
    KSCALE,
    VSCALE,
    KFLAT,
    V_NORM,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_ksc_b,
    stride_ksc_c,
    stride_ksc_h,
    stride_ids,
    max_blocks,
    max_k_down,
    HKV: tl.constexpr,
    BS: tl.constexpr,
    SCALE_CHUNK: tl.constexpr,
    K_PER_TOKEN: tl.constexpr,
):
    """K group sums (reversed group order) and per-group V norm maxima of one 128-token block."""
    sb = tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // HKV
    head = bh % HKV
    kv_len = tl.load(KV_LENS + batch)
    blocks = (kv_len + 127) // 128
    if sb >= blocks:
        return
    # Row = 16 * sample + group, loaded as [sample, group, dim]: the sample sum and the per-sample
    # group maximum then reduce along plain axes.
    rows = (
        sb * 128
        + tl.arange(0, SAMPLES_C)[:, None, None] * STRIDE_C
        + tl.arange(0, STRIDE_C)[None, :, None]
    )
    valid = rows < kv_len
    pages = tl.load(
        BLOCK_IDS + batch.to(tl.int64) * stride_ids + rows // BS, mask=valid, other=0
    ).to(tl.int64)
    slot = (rows % BS).to(tl.int64)
    dims_row = tl.arange(0, 128)
    dims = dims_row[None, None, :]
    k = tl.load(
        KC + pages * stride_kb + slot * stride_ks + head * stride_kh + dims,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    if K_PER_TOKEN:
        # one fp32 per cached token, stored [block, slot // chunk, head, slot % chunk]
        scale_at = (
            KSCALE
            + pages * stride_ksc_b
            + (slot // SCALE_CHUNK) * stride_ksc_c
            + head * stride_ksc_h
            + slot % SCALE_CHUNK
        )
        k = k * tl.load(scale_at, mask=valid, other=0.0)
    # Row r = group + 16 * sample: summing over the sample axis leaves one vector per group.
    group_sum = tl.sum(k, 0)
    if not K_PER_TOKEN:
        group_sum = group_sum * tl.load(KSCALE)
    groups = tl.arange(0, STRIDE_C)
    out = KFLAT + ((batch * HKV + head).to(tl.int64) * tl.num_programs(0) + sb) * (STRIDE_C * 128)
    # Segment 15 - group: the GEMM scores the sampled rows against the queries anti-diagonally.
    tl.store(
        out + ((STRIDE_C - 1) - groups)[:, None] * 128 + dims_row[None, :],
        group_sum.to(tl.bfloat16),
    )
    v = tl.load(
        VC + pages * stride_vb + slot * stride_vs + head * stride_vh + dims,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    if K_PER_TOKEN:
        v = v * tl.load(VSCALE + head)
    else:
        v = v * tl.load(VSCALE)
    norms = tl.sqrt(tl.sum(v * v, 2))  # padding rows are zero and cannot win the max
    down = tl.max(norms, 1)
    tl.store(
        V_NORM
        + (batch * HKV + head).to(tl.int64) * max_k_down
        + sb * SAMPLES_C
        + tl.arange(0, SAMPLES_C),
        down,
    )


@triton.jit
def _vbias_kernel(
    V_NORM,
    KV_LENS,
    VBIAS,
    max_k_down,
    max_blocks,
    lambda_mag,
    HKV: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Normalise log V norms over the request and average the positive part per 128-token block."""
    bh = tl.program_id(0)
    batch = bh // HKV
    kv_len = tl.load(KV_LENS + batch)
    blocks = (kv_len + 127) // 128
    n = blocks * SAMPLES_C  # padded length / stride
    if n == 0:
        return
    base = V_NORM + bh.to(tl.int64) * max_k_down
    offs = tl.arange(0, CHUNK)
    total = 0.0
    for start in range(0, n, CHUNK):
        x = tl.load(base + start + offs, mask=start + offs < n, other=1.0)
        total += tl.sum(tl.where(start + offs < n, tl.log(x + 1e-6), 0.0), 0)
    mean = total / n
    square = 0.0
    for start in range(0, n, CHUNK):
        x = tl.load(base + start + offs, mask=start + offs < n, other=1.0)
        diff = tl.where(start + offs < n, tl.log(x + 1e-6) - mean, 0.0)
        square += tl.sum(diff * diff, 0)
    std = tl.where(n > 1, tl.sqrt(square / tl.maximum(n - 1, 1)), 0.0)
    inv_std = 1.0 / (std + 1e-6)
    per_chunk: tl.constexpr = CHUNK // SAMPLES_C
    out = VBIAS + bh.to(tl.int64) * max_blocks
    for start in range(0, n, CHUNK):
        x = tl.load(base + start + offs, mask=start + offs < n, other=1.0)
        positive = lambda_mag * tl.maximum(0.0, (tl.log(x + 1e-6) - mean) * inv_std)
        positive = tl.where(start + offs < n, positive, 0.0)
        block_mean = tl.sum(tl.reshape(positive, (per_chunk, SAMPLES_C)), 1) / SAMPLES_C
        block_ids = start // SAMPLES_C + tl.arange(0, per_chunk)
        tl.store(out + block_ids, block_mean, mask=block_ids < blocks)


@triton.jit
def _prep_q_kernel(
    Q,
    QSCALE,
    Q_LENS,
    CU,
    QFLAT,
    stride_q,
    stride_qs_b,
    stride_qs_h,
    HQ: tl.constexpr,
):
    """Weighted group sums of one 128-token query block, in natural group order."""
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // HQ
    head = bh % HQ
    q_len = tl.load(Q_LENS + batch)
    if qb >= (q_len + 127) // 128:
        return
    # Token = 16 * sample + group: load as [sample, group, dim] so that the sum over samples needs
    # no reshape of the loaded data.
    tokens = (
        qb * 128
        + tl.arange(0, SAMPLES_C)[:, None, None] * STRIDE_C
        + tl.arange(0, STRIDE_C)[None, :, None]
    )
    valid = tokens < q_len
    start = tl.load(CU + batch).to(tl.int64)
    dims = tl.arange(0, 128)
    q = tl.load(
        Q + (start + tokens) * stride_q + head * 128 + dims[None, None, :],
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    scale = tl.load(
        QSCALE + batch.to(tl.int64) * stride_qs_b + head * stride_qs_h + tokens,
        mask=valid,
        other=0.0,
    )
    group_sum = tl.sum(q * scale, 0)
    groups = tl.arange(0, STRIDE_C)
    out = QFLAT + (bh.to(tl.int64) * tl.num_programs(0) + qb) * (STRIDE_C * 128)
    tl.store(out + groups[:, None] * 128 + dims[None, :], group_sum.to(tl.bfloat16))


@triton.jit
def _oam_gemm_kernel(
    QFLAT,
    KFLAT,
    VBIAS,
    Q_LENS,
    KV_LENS,
    Y,
    MAX_QB,
    MAX_KB,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CAUSAL: tl.constexpr,
    XCD_REMAP: tl.constexpr,
):
    """logits = qflat @ kflat.T / 64 + vbias, with -inf outside the request and above the diagonal."""
    tiles_m = tl.cdiv(MAX_QB, BM)
    tiles_n = tl.cdiv(MAX_KB, BN)
    GROUP: tl.constexpr = HQ // HKV
    pid = tl.program_id(0)
    if XCD_REMAP:
        # Consecutive hardware ids land on different XCDs (8 on MI355X, one L2 each); hand every
        # XCD a contiguous range of logical tiles so that tiles sharing a K block share an L2.
        total = tl.num_programs(0)
        per_xcd = total // 8
        extra = total % 8
        xcd = pid % 8
        pid = xcd * per_xcd + tl.minimum(xcd, extra) + pid // 8
    # Logical order: q heads of one kv head and query tiles fastest, so they reuse one K tile.
    head_in_group = pid % GROUP
    rest = pid // GROUP
    tile_m = rest % tiles_m
    rest = rest // tiles_m
    step = rest % tiles_n
    group_id = rest // tiles_n
    # Causal tiles above the diagonal are skipped, so alternate the heavy and the light end of the
    # K range: every contiguous slice of tiles then carries a similar amount of work.
    tile_n = tl.where(step % 2 == 0, step // 2, tiles_n - 1 - step // 2)
    batch = group_id // HKV
    kv_head = group_id % HKV
    head = kv_head * GROUP + head_in_group
    bh = batch * HQ + head
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    q_len = tl.load(Q_LENS + batch)
    kv_len = tl.load(KV_LENS + batch)
    num_qb = (q_len + 127) // 128
    num_kb = (kv_len + 127) // 128
    FLAT: tl.constexpr = 2048
    ks = tl.arange(0, BK)
    # Operand loads are unmasked: rows and columns past the allocation are clamped to a valid one
    # (their results are replaced by -inf below), which keeps the K loop free of selects.
    rows_in = tl.minimum(rows, MAX_QB - 1)
    cols_in = tl.minimum(cols, MAX_KB - 1)
    q_ptrs = QFLAT + (bh.to(tl.int64) * MAX_QB + rows_in[:, None]) * FLAT + ks[None, :]
    k_ptrs = (
        KFLAT
        + ((batch * HKV + kv_head).to(tl.int64) * MAX_KB + cols_in[None, :]) * FLAT
        + ks[:, None]
    )
    row_ok = rows < num_qb
    col_ok = cols < num_kb
    out = Y + (bh.to(tl.int64) * MAX_QB + rows[:, None]) * MAX_KB + cols[None, :]
    store_ok = (rows < MAX_QB)[:, None] & (cols < MAX_KB)[None, :]
    # A tile with no visible entry (beyond either request, or entirely above the diagonal) is
    # written as -inf without reading the 2048-wide operands.
    live = (tile_m * BM < num_qb) & (tile_n * BN < num_kb)
    if CAUSAL:
        offset = (kv_len - q_len + 127) // 128
        live = live & (tile_m * BM + BM - 1 + offset >= tile_n * BN)
    if live:
        acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, FLAT, BK):
            q = tl.load(q_ptrs + k0)
            k = tl.load(k_ptrs + k0)
            acc = tl.dot(q, k, acc)
        bias = tl.load(
            VBIAS + (batch * HKV + kv_head).to(tl.int64) * MAX_KB + cols_in, mask=col_ok, other=0.0
        )
        value = acc * (1.0 / 64.0) + bias[None, :]
        visible = row_ok[:, None] & col_ok[None, :]
        if CAUSAL:
            visible = visible & (rows[:, None] + offset >= cols[None, :])
        value = tl.where(visible, value, float("-inf"))
        tl.store(out, value.to(tl.bfloat16), mask=store_ok)
    else:
        tl.store(out, tl.full((BM, BN), float("-inf"), tl.bfloat16), mask=store_ok)


def prep_paged_kv_async(
    kcache, vcache, kscale, vscale, kv_indices, kv_seq_lens, lambda_mag, k_per_token
):
    batch, hkv = kv_seq_lens.numel(), kcache.shape[2]
    max_len = int(kv_seq_lens.max().item()) if batch else 0  # host read, as in the CUDA op
    max_blocks = (max_len + BLOCK - 1) // BLOCK
    device = kcache.device
    kflat = torch.empty((batch, hkv, max_blocks, STRIDE * DIM), device=device, dtype=torch.bfloat16)
    vbias = torch.empty((batch, hkv, max_blocks), device=device, dtype=torch.float32)
    if not batch or not max_blocks:
        return kflat, vbias
    max_k_down = max_blocks * SAMPLES
    v_norm = torch.empty((batch, hkv, max_k_down), device=device, dtype=torch.float32)
    ks = kscale.stride() if k_per_token else (0, 0, 0, 0)
    chunk_rows = kscale.shape[3] if k_per_token else 1
    with torch.cuda.device(device):
        _prep_kv_kernel[(max_blocks, batch * hkv)](
            kcache,
            vcache,
            kv_indices,
            kv_seq_lens,
            kscale,
            vscale,
            kflat,
            v_norm,
            kcache.stride(0),
            kcache.stride(1),
            kcache.stride(2),
            vcache.stride(0),
            vcache.stride(1),
            vcache.stride(2),
            ks[0],
            ks[1],
            ks[2],
            kv_indices.stride(0),
            kv_indices.shape[1],
            max_k_down,
            hkv,
            kcache.shape[1],
            chunk_rows,
            k_per_token,
            num_warps=4,
        )
        _vbias_kernel[(batch * hkv,)](
            v_norm,
            kv_seq_lens,
            vbias,
            max_k_down,
            max_blocks,
            float(lambda_mag),
            hkv,
            1024,
            num_warps=4,
        )
    return kflat, vbias


def prep_varlen_q_async(q_fp8, qscale, q_seq_lens, cu_seqlens_q):
    batch, hq = q_seq_lens.numel(), q_fp8.shape[1]
    max_len = int(q_seq_lens.max().item()) if batch else 0
    max_blocks = (max_len + BLOCK - 1) // BLOCK
    qflat = torch.empty(
        (batch, hq, max_blocks, STRIDE * DIM), device=q_fp8.device, dtype=torch.bfloat16
    )
    if not batch or not max_blocks:
        return qflat
    with torch.cuda.device(q_fp8.device):
        _prep_q_kernel[(max_blocks, batch * hq)](
            q_fp8,
            qscale,
            q_seq_lens,
            cu_seqlens_q,
            qflat,
            q_fp8.stride(0),
            qscale.stride(0),
            qscale.stride(1),
            hq,
            num_warps=4,
        )
    return qflat


def oam_gemm_async(qflat, kflat, vbias, q_seq_lens, kv_seq_lens, causal):
    batch, hq, max_qb = qflat.shape[0], qflat.shape[1], qflat.shape[2]
    hkv, max_kb = kflat.shape[1], kflat.shape[2]
    out = torch.empty((batch, hq, max_qb, max_kb), device=qflat.device, dtype=torch.bfloat16)
    if not out.numel():
        return out
    tiles = triton.cdiv(max_qb, 64) * triton.cdiv(max_kb, 64) * batch * hq
    if tiles >= GEMM_LARGE_TILES:
        config = GEMM_LARGE
    else:
        config = GEMM_MEDIUM if tiles >= GEMM_MEDIUM_TILES else GEMM_TINY
    config = GEMM_CONFIG or config
    bm, bn, bk, warps, stages, remap = config
    with torch.cuda.device(qflat.device):
        grid = (triton.cdiv(max_qb, bm) * triton.cdiv(max_kb, bn) * batch * hq,)
        _oam_gemm_kernel[grid](
            qflat,
            kflat,
            vbias,
            q_seq_lens,
            kv_seq_lens,
            out,
            max_qb,
            max_kb,
            hq,
            hkv,
            bm,
            bn,
            bk,
            causal,
            remap,
            num_warps=warps,
            num_stages=stages,
        )
    return out
