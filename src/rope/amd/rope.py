# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl


# RMSNorm over one 128-wide head held as two 64-wide halves, so the weight for
# the second half sits 64 elements further on.
@triton.jit
def _norm_pair(first, second, weight_first, weight_second):
    inv = tl.rsqrt(tl.sum(first * first + second * second, 1) / 128 + 1e-6)
    first = first * inv[:, None] * weight_first[None, :]
    second = second * inv[:, None] * weight_second[None, :]
    return first, second


@triton.jit
def _store_pair(destination, first, second, offsets, mask):
    tl.store(destination[:, None] + offsets[None, :], first, mask=mask, cache_modifier=".wt")
    tl.store(destination[:, None] + offsets[None, :] + 64, second, mask=mask, cache_modifier=".wt")


# FP8 stores multiply by the quantization multiplier and saturate; a plain cast would turn values
# past the range into NaN.
@triton.jit
def _store_pair_fp8(destination, first, second, offsets, multiplier, limit, mask):
    first = tl.minimum(tl.maximum(first * multiplier, -limit), limit)
    second = tl.minimum(tl.maximum(second * multiplier, -limit), limit)
    tl.store(
        destination[:, None] + offsets[None, :],
        first.to(tl.float8e4nv),
        mask=mask,
        cache_modifier=".wt",
    )
    tl.store(
        destination[:, None] + offsets[None, :] + 64,
        second.to(tl.float8e4nv),
        mask=mask,
        cache_modifier=".wt",
    )


# Last request whose QINDEX entry is at or below `row` (-1 when none).
@triton.jit
def _find_request(QINDEX, row, REQUESTS: tl.constexpr):
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), REQUESTS + 1, tl.int32)
    while lo < hi:
        mid = (lo + hi) // 2
        boundary = tl.load(QINDEX + mid)
        lo = tl.where(boundary <= row, mid + 1, lo)
        hi = tl.where(boundary <= row, hi, mid)
    return lo - 1


# Loads one tile of four heads of the token row: the two 64-wide halves and, for KV heads, the value.
@triton.jit
def _load_tile(
    QKV,
    input_offset,
    first_head,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    PARTIAL: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    heads = first_head + tl.arange(0, ROW_TILE)
    offsets = tl.arange(0, 64)
    if PARTIAL:
        live = (heads < Q_HEADS + KV_HEADS)[:, None]
    else:
        live = None
    source = QKV + input_offset + heads[:, None] * 128 + offsets[None, :]
    first = tl.load(source, mask=live).to(tl.float32)
    second = tl.load(source + 64, mask=live).to(tl.float32)
    kv_heads = heads - Q_HEADS
    vi = tl.arange(0, 128)
    value_mask = kv_heads[:, None] >= 0
    if PARTIAL:
        value_mask = value_mask & live
    value = tl.load(
        QKV + input_offset + (Q_HEADS + KV_HEADS + kv_heads[:, None]) * 128 + vi[None, :],
        mask=value_mask,
    )
    return first, second, value


@triton.jit
def _process_tile(
    first,
    second,
    value,
    first_head,
    is_query,
    weight_first,
    weight_second,
    cosine,
    sine,
    row,
    request,
    position,
    physical,
    QINDEX,
    Q,
    KCACHE,
    VCACHE,
    OUT_K,
    OUT_V,
    Q_SCALE,
    Q_SCALE_INV,
    K_SCALE,
    V_SCALE,
    upper_max,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    POLICY: tl.constexpr,
    SEPARATE_K: tl.constexpr,
    SEPARATE_V: tl.constexpr,
    QUANT: tl.constexpr,
    IS_PREFILL: tl.constexpr,
    SCALE_PAD: tl.constexpr,
    PARTIAL: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    heads = first_head + tl.arange(0, ROW_TILE)
    offsets = tl.arange(0, 64)
    if PARTIAL:
        live = (heads < Q_HEADS + KV_HEADS)[:, None]
    else:
        live = None
    if POLICY == 2:
        first, second = _norm_pair(first, second, weight_first, weight_second)
    # NeoX pairing: element i rotates against element i + 64.
    rotated_first = first * cosine[None, :] - second * sine[None, :]
    second = second * cosine[None, :] + first * sine[None, :]
    first = rotated_first
    if POLICY == 1:
        first, second = _norm_pair(first, second, weight_first, weight_second)
    if is_query:
        q_destination = Q + (row.to(tl.int64) * Q_HEADS + heads) * 128
        if QUANT == 0:
            _store_pair(q_destination, first, second, offsets, None)
        elif QUANT == 1:
            # dynamic: one scale per token and head from its absolute maximum
            peak = tl.max(tl.maximum(tl.abs(first), tl.abs(second)), 1)
            q_scale = peak / upper_max
            if IS_PREFILL:
                token = row - tl.load(QINDEX + request)
                scale_at = (request * Q_HEADS + heads).to(tl.int64) * SCALE_PAD + token
            else:
                scale_at = row.to(tl.int64) * Q_HEADS + heads
            tl.store(Q_SCALE + scale_at, q_scale)
            multiplier = tl.where(q_scale > 0, 1.0 / q_scale, 0.0)
            _store_pair_fp8(
                q_destination, first, second, offsets, multiplier[:, None], upper_max, None
            )
        else:
            _store_pair_fp8(
                q_destination, first, second, offsets, tl.load(Q_SCALE_INV), upper_max, None
            )
    else:
        kv_heads = heads - Q_HEADS
        kv_offset = (position % BLOCK_SIZE * KV_HEADS + kv_heads) * 128
        row_offset = (row.to(tl.int64) * KV_HEADS + kv_heads) * 128
        if SEPARATE_K:
            k_destination = OUT_K + row_offset
        else:
            k_destination = KCACHE + physical * K_STRIDE + kv_offset
        if QUANT == 0:
            _store_pair(k_destination, first, second, offsets, live)
        else:
            _store_pair_fp8(
                k_destination, first, second, offsets, 1.0 / tl.load(K_SCALE), upper_max, live
            )
        vi = tl.arange(0, 128)
        if SEPARATE_V:
            destination = OUT_V + row_offset
        else:
            destination = VCACHE + physical * V_STRIDE + kv_offset
        if QUANT == 0:
            tl.store(destination[:, None] + vi[None, :], value, mask=live, cache_modifier=".wt")
        else:
            v_quant = value.to(tl.float32) * (1.0 / tl.load(V_SCALE))
            v_quant = tl.minimum(tl.maximum(v_quant, -upper_max), upper_max)
            tl.store(
                destination[:, None] + vi[None, :],
                v_quant.to(tl.float8e4nv),
                mask=live,
                cache_modifier=".wt",
            )


# Each program handles TILES tiles of four heads of one token, so the request lookup and the RoPE
# coefficients are shared by up to eight heads and the data loads are in flight before the
# metadata chain resolves. The programs before the token programs clear the unused tail of each
# last block (and the split-K flag), so those long-running programs start first.
@triton.jit
def _rope_kernel(
    QKV,
    COS_SIN,
    LENGTHS,
    QINDEX,
    BLOCK_IDS,
    Q_WEIGHT,
    K_WEIGHT,
    Q,
    KCACHE,
    VCACHE,
    OUT_K,
    OUT_V,
    Q_SCALE,
    Q_SCALE_INV,
    SPLIT_FLAG,
    K_SCALE,
    V_SCALE,
    upper_max,
    ROWS: tl.constexpr,
    REQUESTS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    TILES: tl.constexpr,
    ROW_TILE: tl.constexpr,
    TAIL_SPLITS: tl.constexpr,
    TAIL_TILE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    POLICY: tl.constexpr,
    SEPARATE_K: tl.constexpr,
    SEPARATE_V: tl.constexpr,
    QUANT: tl.constexpr,
    IS_PREFILL: tl.constexpr,
    SCALE_PAD: tl.constexpr,
    CLEAR_FLAG: tl.constexpr,
    FLAG_TILE: tl.constexpr,
    CLEAR_TAIL: tl.constexpr,
):
    # Query heads fill whole programs; the last program of KV heads may be partly empty.
    program_heads: tl.constexpr = ROW_TILE * TILES
    q_groups: tl.constexpr = Q_HEADS // program_heads
    groups: tl.constexpr = q_groups + (KV_HEADS + program_heads - 1) // program_heads
    partial: tl.constexpr = KV_HEADS % program_heads != 0
    # no tail programs at all when there is neither a cache tail nor a split-K flag to clear
    tails: tl.constexpr = (CLEAR_TAIL or CLEAR_FLAG) * REQUESTS * TAIL_SPLITS
    program = tl.program_id(0)
    if program < tails:
        request = program // TAIL_SPLITS
        if CLEAR_FLAG:
            # the fp8 entry returns a zeroed [requests, kv_heads] flag; clearing it here saves a launch
            if program % TAIL_SPLITS == 0:
                lanes = tl.arange(0, FLAG_TILE)
                tl.store(
                    SPLIT_FLAG + request * KV_HEADS + lanes,
                    tl.zeros((FLAG_TILE,), tl.int32),
                    lanes < KV_HEADS,
                )
        length = tl.load(LENGTHS + request)
        used = (length - 1) % BLOCK_SIZE + 1
        if CLEAR_TAIL and (length > 0) & (used < BLOCK_SIZE):
            physical = tl.load(
                BLOCK_IDS + request.to(tl.int64) * MAX_BLOCKS + (length - 1) // BLOCK_SIZE
            ).to(tl.int64)
            page_width: tl.constexpr = KV_HEADS * 128
            first = used * page_width + (program % TAIL_SPLITS) * TAIL_TILE
            for start in range(first, BLOCK_SIZE * page_width, TAIL_SPLITS * TAIL_TILE):
                idx = start + tl.arange(0, TAIL_TILE)
                zero = tl.zeros((TAIL_TILE,), tl.float32)  # converts to the bf16 or fp8 cache type
                tl.store(
                    KCACHE + physical * K_STRIDE + idx,
                    zero,
                    idx < BLOCK_SIZE * page_width,
                    cache_modifier=".wt",
                )
                tl.store(
                    VCACHE + physical * V_STRIDE + idx,
                    zero,
                    idx < BLOCK_SIZE * page_width,
                    cache_modifier=".wt",
                )
    else:
        program = program - tails
        row = program // groups
        group = program % groups
        is_query = group < q_groups
        first_head = group * program_heads
        offsets = tl.arange(0, 64)
        input_offset = row.to(tl.int64) * (Q_HEADS + 2 * KV_HEADS) * 128
        # Data loads only depend on the row, so they are issued before the metadata chain.
        first0, second0, value0 = _load_tile(
            QKV, input_offset, first_head, Q_HEADS, KV_HEADS, partial, ROW_TILE
        )
        if TILES == 2:
            first1, second1, value1 = _load_tile(
                QKV, input_offset, first_head + ROW_TILE, Q_HEADS, KV_HEADS, partial, ROW_TILE
            )
        weight_first = offsets.to(tl.float32)
        weight_second = weight_first
        if POLICY != 0:
            weight = tl.where(is_query, Q_WEIGHT, K_WEIGHT)
            weight_first = tl.load(weight + offsets)
            weight_second = tl.load(weight + offsets + 64)
        request = _find_request(QINDEX, row, REQUESTS)
        if request >= 0 and request < REQUESTS:
            length = tl.load(LENGTHS + request)
            if length > 0:
                position = row + length - tl.load(QINDEX + request + 1)
                if position >= 0:
                    cosine = tl.load(COS_SIN + position.to(tl.int64) * 128 + offsets)
                    sine = tl.load(COS_SIN + position.to(tl.int64) * 128 + offsets + 64)
                    physical = tl.zeros((), tl.int64)
                    if not is_query:
                        if not SEPARATE_K or not SEPARATE_V:
                            physical = tl.load(
                                BLOCK_IDS
                                + request.to(tl.int64) * MAX_BLOCKS
                                + position // BLOCK_SIZE
                            ).to(tl.int64)
                    _process_tile(
                        first0,
                        second0,
                        value0,
                        first_head,
                        is_query,
                        weight_first,
                        weight_second,
                        cosine,
                        sine,
                        row,
                        request,
                        position,
                        physical,
                        QINDEX,
                        Q,
                        KCACHE,
                        VCACHE,
                        OUT_K,
                        OUT_V,
                        Q_SCALE,
                        Q_SCALE_INV,
                        K_SCALE,
                        V_SCALE,
                        upper_max,
                        Q_HEADS,
                        KV_HEADS,
                        BLOCK_SIZE,
                        K_STRIDE,
                        V_STRIDE,
                        POLICY,
                        SEPARATE_K,
                        SEPARATE_V,
                        QUANT,
                        IS_PREFILL,
                        SCALE_PAD,
                        partial,
                        ROW_TILE,
                    )
                    if TILES == 2:
                        _process_tile(
                            first1,
                            second1,
                            value1,
                            first_head + ROW_TILE,
                            is_query,
                            weight_first,
                            weight_second,
                            cosine,
                            sine,
                            row,
                            request,
                            position,
                            physical,
                            QINDEX,
                            Q,
                            KCACHE,
                            VCACHE,
                            OUT_K,
                            OUT_V,
                            Q_SCALE,
                            Q_SCALE_INV,
                            K_SCALE,
                            V_SCALE,
                            upper_max,
                            Q_HEADS,
                            KV_HEADS,
                            BLOCK_SIZE,
                            K_STRIDE,
                            V_STRIDE,
                            POLICY,
                            SEPARATE_K,
                            SEPARATE_V,
                            QUANT,
                            IS_PREFILL,
                            SCALE_PAD,
                            partial,
                            ROW_TILE,
                        )


TAIL_TILE = 2048
TAIL_PROGRAMS = 256
TWO_TILE_ROWS = 128
TWO_TILE_ROWS_SMALL = 512


def rope_norm_store_kv_async(
    kcache,
    vcache,
    qkv,
    cos_sin,
    num_seqlen_per_req,
    q_index,
    kvcache_indices,
    q_norm_weight,
    k_norm_weight,
    q,
    out_k,
    out_v,
    qk_norm_policy,
    quant=0,
    is_prefill=False,
    q_scale=None,
    q_scale_inv=None,
    k_scale=None,
    v_scale=None,
    upper_max=448.0,
    scale_pad=0,
    split_flag=None,
    clear_tail=True,
):
    rows = qkv.shape[0]
    requests = num_seqlen_per_req.shape[0]
    q_heads = q.shape[1]
    kv_heads = kcache.shape[2]
    if requests:
        # Four-row tiles for 8 KV heads; one-row tiles otherwise (these keep the reduction order of
        # the RMSNorm sum, so outputs stay bit-identical). Two tiles per program amortize the request
        # lookup but lengthen each program, which only pays once there are enough rows.
        row_tile = 4 if kv_heads == 8 else 1
        if kv_heads == 8:
            tiles = 2 if quant and rows >= TWO_TILE_ROWS else 1
        else:
            tiles = 2 if rows >= TWO_TILE_ROWS_SMALL else 1
        groups = q_heads // (row_tile * tiles) + triton.cdiv(kv_heads, row_tile * tiles)
        # Split the wide cache tails when too few requests can fill the GPU.
        tail_tile = TAIL_TILE
        tail_splits = (
            max(
                1,
                min(
                    triton.cdiv(kcache.shape[1] * kv_heads * 128, tail_tile),
                    triton.cdiv(TAIL_PROGRAMS, requests),
                ),
            )
            if clear_tail
            else 1
        )
        with torch.cuda.device(qkv.device):
            tail_programs = requests * tail_splits if (clear_tail or split_flag is not None) else 0
            _rope_kernel[(rows * groups + tail_programs,)](
                qkv,
                cos_sin,
                num_seqlen_per_req,
                q_index,
                kvcache_indices,
                q_norm_weight if qk_norm_policy else None,
                k_norm_weight if qk_norm_policy else None,
                q,
                kcache,
                vcache,
                out_k,
                out_v,
                q_scale,
                q_scale_inv,
                split_flag,
                k_scale,
                v_scale,
                upper_max,
                rows,
                requests,
                q_heads,
                kv_heads,
                tiles,
                row_tile,
                tail_splits,
                tail_tile,
                kcache.shape[1],
                kvcache_indices.shape[1],
                kcache.stride(0),
                vcache.stride(0),
                qk_norm_policy,
                out_k is not None,
                out_v is not None,
                quant,
                is_prefill,
                scale_pad,
                split_flag is not None,
                triton.next_power_of_2(kv_heads),
                clear_tail,
                num_warps=1,
                enable_fp_fusion=False,
            )
