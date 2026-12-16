# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import functools

import torch
import triton
import triton.language as tl


# Order-preserving uint32 key for an FP32 value, so comparing keys compares the
# floats: negatives invert, non-negatives flip the sign bit, NaN sorts above all.
@triton.jit
def _ordered(x):
    bits = x.to(tl.uint32, bitcast=True)
    key = tl.where(bits & 0x80000000 != 0, ~bits, bits ^ 0x80000000)
    return tl.where(x != x, 0xFFFFFFFF, key).to(tl.uint32)


@triton.jit
def _count_at_pivots(keys, valid, first, last):
    # Register-resident selections have at most 16384 keys, so two 16-bit
    # counts fit into one 32-bit reduction.
    a = (valid & (keys >= first)).to(tl.uint32)
    b = (valid & (keys >= last)).to(tl.uint32)
    counts = tl.sum(a | (b << 16), 0)
    return (counts & 65535).to(tl.int32), (counts >> 16).to(tl.int32)


# Half-width, in standard deviations, of the bracket around the estimated rank-th value. The
# bracket is only a hint (it is checked against the full row), so it does not need to be wide.
BRACKET = tl.constexpr(0.18)
# Blocks at least this wide use the moment-bracketed interpolation search; smaller ones use the
# ternary one.
MOMENTS_MIN_BLOCK = tl.constexpr(4096)
# Interpolation passes before the search falls back to bisection.
INTERP_LIMIT = tl.constexpr(12)


@triton.jit
def _unordered(key):
    bits = tl.where(key & 0x80000000 != 0, key ^ 0x80000000, ~key)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _interpolated_threshold(keys, valid, rank, low, high, a, b):
    """The rank-th largest key by bracketed interpolation.

    low/high are int64 keys with count(keys >= low) = a >= rank and count(keys >= high) = b < rank
    (high may be 2**32, one past the largest key). Interpolates in VALUE space: keys are
    order-preserving but wildly non-linear in the value (the median of zero-centred data sits in a
    sliver of key space that spans 2**31 keys), and key-space interpolation then degrades to
    bisection (25 passes at k = N/2). Bisects when interpolation has not converged quickly."""
    exact = a == rank
    iteration = 0
    while (high - low > 1) & ~exact:
        span = high - low
        ratio = tl.fdiv((a - rank).to(tl.float32), (a - b).to(tl.float32), ieee_rounding=False)
        lo_f = _unordered(low.to(tl.uint32))
        hi_f = _unordered((high - 1).to(tl.uint32))
        usable = (lo_f > -float("inf")) & (hi_f < float("inf")) & (hi_f > lo_f)
        by_value = _ordered(lo_f + (hi_f - lo_f) * ratio).to(tl.int64)
        by_key = low + (span.to(tl.float32) * ratio).to(tl.int64)
        guess = tl.where(usable, by_value, by_key)
        pivot = tl.where(iteration < INTERP_LIMIT, guess, low + (span >> 1))
        pivot = tl.maximum(low + 1, tl.minimum(high - 1, pivot))
        count = tl.sum((valid & (keys >= pivot.to(tl.uint32))).to(tl.int32), 0)
        above = count >= rank
        low = tl.where(above, pivot, low)
        high = tl.where(above, high, pivot)
        a = tl.where(above, count, a)
        b = tl.where(above, b, count)
        exact = count == rank
        iteration += 1
    return low.to(tl.uint32), exact, iteration


@triton.jit
def _rank_threshold_ternary(keys, valid, rank):
    # Robust fixed-cost search for the candidate buffer: it holds only the tail of a row, whose
    # skewed distribution makes interpolation from the full key range stall on one side.
    low = tl.min(tl.where(valid, keys, 0xFFFFFFFF))
    high = tl.max(tl.where(valid, keys, 0))
    exact = False
    while low < high:
        span = high - low
        step = tl.maximum(span // 3, 1)
        first = low + step
        last = high - step + 1
        a, b = _count_at_pivots(keys, valid, first, last)
        low = tl.where(b >= rank, last, tl.where(a >= rank, first, low))
        high = tl.where(a < rank, first - 1, tl.where(b < rank, last - 1, high))
        exact = (a == rank) | (b == rank)
        high = tl.where(exact, low, high)
    return low, exact


@triton.jit
def _rank_threshold(keys, valid, rank, length):
    low = tl.min(tl.where(valid, keys, 0xFFFFFFFF)).to(tl.int64)
    high = tl.max(tl.where(valid, keys, 0)).to(tl.int64) + 1
    zero = tl.zeros((), tl.int32)
    threshold, exact, _ = _interpolated_threshold(keys, valid, rank, low, high, length, zero)
    return threshold, exact


@triton.jit
def _add_moments(a, aa, b, bb):
    return a + b, aa + bb


@triton.jit
def _sample_moments(X, length, SAMPLES: tl.constexpr, SHORT_ROW: tl.constexpr):
    # Adjacent samples keep each group of loads coalesced.
    samples = tl.arange(0, SAMPLES)
    group = samples // 4
    if not SHORT_ROW:
        group = group.to(tl.int64)
    start = group * length // (SAMPLES // 4)
    indices = start // 4 * 4 + samples % 4
    x = tl.load(X + indices, indices < length, other=0)
    finite = (indices < length) & (tl.abs(x) < float("inf"))
    if SHORT_ROW:
        count = SAMPLES
    else:
        count = tl.maximum(tl.sum(finite.to(tl.int32), 0), 1)
    x = tl.where(finite, x, 0.0)
    total, squares = tl.reduce((x, x * x), 0, _add_moments)
    mean = total / count
    variance = squares / count - mean * mean
    return mean, tl.sqrt(tl.maximum(variance, 0))


@triton.jit
def _row_moments(values, valid, length):
    # Exact mean/std of the row from the values already in registers: no second trip to global
    # memory (the sampled version cost a whole extra memory latency) and no sampling error.
    finite = valid & (tl.abs(values) < float("inf"))
    x = tl.where(finite, values, 0.0)
    total, squares = tl.reduce((x, x * x), 0, _add_moments)
    count = tl.maximum(length.to(tl.float32), 1.0)
    mean = total / count
    variance = squares / count - mean * mean
    return mean, tl.sqrt(tl.maximum(variance, 0))


@triton.jit
def _normal_quantile(tail):
    t = tl.sqrt(-2 * tl.log(tail))
    return t - (2.515517 + t * (0.802853 + t * 0.010328)) / (
        1 + t * (1.432788 + t * (0.189269 + t * 0.001308))
    )


@triton.jit
def _short_rank_threshold(values, keys, valid, length, TOPK: tl.constexpr):
    mean, std = _row_moments(values, valid, length)
    fraction = TOPK / length.to(tl.float32)
    z = _normal_quantile(tl.minimum(fraction, 1.0 - fraction))
    z = tl.where(fraction > 0.5, -z, z)
    low = _ordered(mean + std * (z - BRACKET))
    high = _ordered(mean + std * (z + BRACKET))
    a, b = _count_at_pivots(keys, valid, low, high)
    # Use the sampled bracket when the full row confirms it; otherwise search the whole key range
    # (the three extra reductions are only paid on that path).
    if (low < high) & (a >= TOPK) & (b < TOPK):
        lo = low.to(tl.int64)
        hi = high.to(tl.int64)
        ca = a
        cb = b
    else:
        lo = tl.min(tl.where(valid, keys, 0xFFFFFFFF)).to(tl.int64)
        hi = tl.max(tl.where(valid, keys, 0)).to(tl.int64) + 1
        ca = length
        cb = tl.zeros((), tl.int32)
    threshold, exact, _ = _interpolated_threshold(keys, valid, TOPK, lo, hi, ca, cb)
    return threshold, exact


# Elements each thread owns contiguously during the compaction scan (see _inclusive_rank).
CHUNK = tl.constexpr(16)


@triton.jit
def _inclusive_rank(flags):
    """1-based rank of every set flag in index order, for a [R, CHUNK] int32 0/1 tensor.

    A flat 1D `tl.cumsum` scans every register's worth of strided elements across lanes (2.7 us
    for 4096 keys, 6 us for 8192). Here each thread owns CHUNK contiguous elements: an in-thread
    scan, then ONE cross-thread scan over the per-chunk totals (0.5 us, measured)."""
    inner = tl.cumsum(flags, 1)
    total = tl.sum(flags, 1)
    return tl.cumsum(total, 0)[:, None] - total[:, None] + inner


@triton.jit
def _emit_topk(Y, keys, indices, valid, threshold, exact, TOPK: tl.constexpr):
    rows: tl.constexpr = keys.shape[0] // CHUNK
    k2 = tl.reshape(keys, (rows, CHUNK))
    v2 = tl.reshape(valid, (rows, CHUNK))
    i2 = tl.reshape(indices, (rows, CHUNK))
    if exact:
        take = v2 & (k2 >= threshold)
    else:
        above = v2 & (k2 > threshold)
        ties = v2 & (k2 == threshold)
        quota = TOPK - tl.sum(above.to(tl.int32))
        take = above | (ties & (_inclusive_rank(ties.to(tl.int32)) <= quota))
    rank = _inclusive_rank(take.to(tl.int32)) - 1
    tl.store(Y + rank, i2, take)


@triton.jit
def _select_long_row(X, Y, length, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    # Exact bounded-memory fallback for rows whose samples under- or over-select.
    cols = tl.arange(0, BLOCK)
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    prefix_mask = tl.full((), 0, tl.uint32)
    remaining = tl.full((), TOPK, tl.int32)
    for shift in range(24, -1, -8):
        histogram = tl.full((256,), 0, tl.int32)
        for start in range(0, length, BLOCK):
            indices = start + cols
            value = tl.load(X + indices, indices < length, other=0)
            key = _ordered(value)
            active = (indices < length) & ((key & prefix_mask) == prefix)
            histogram += tl.histogram(((key >> shift) & 255).to(tl.int32), 256, active)
        # bucket is the highest byte whose keys-at-or-above still cover
        # the quota; remaining is then the quota left for prefix matches.
        counts = tl.cumsum(histogram, 0, reverse=True)
        bucket = tl.max(tl.where(counts >= remaining, bins, 0), 0)
        remaining -= tl.sum(tl.where(bins > bucket, histogram, 0), 0)
        prefix |= bucket.to(tl.uint32) << shift
        prefix_mask |= tl.full((), 255, tl.uint32) << shift
    # Keys above the threshold all go in; keys equal to it fill the
    # remaining quota in column order, so exact ties cannot overflow.
    written = tl.full((), 0, tl.int32)
    ties_seen = tl.full((), 0, tl.int32)
    for start in range(0, length, BLOCK):
        indices = start + cols
        value = tl.load(X + indices, indices < length, other=0)
        key = _ordered(value)
        ties = (indices < length) & (key == prefix)
        tie_rank = tl.cumsum(ties.to(tl.int32), 0)
        selected = (indices < length) & (
            (key > prefix) | (ties & (ties_seen + tie_rank <= remaining))
        )
        ranks = tl.cumsum(selected.to(tl.int32), 0)
        tl.store(Y + written + ranks - 1, indices, selected)
        written += tl.sum(selected.to(tl.int32), 0)
        ties_seen += tl.sum(ties.to(tl.int32), 0)


@triton.jit
def _moments_and_nans(values, valid, length):
    """Exact mean/std of the finite values already in registers, plus the NaN count (one pass)."""
    finite = valid & (tl.abs(values) < float("inf"))
    x = tl.where(finite, values, 0.0)
    nan = (valid & (values != values)).to(tl.float32)
    total, squares, nans = tl.reduce((x, x * x, nan), 0, _add_moments3)
    count = tl.maximum(length.to(tl.float32), 1.0)
    mean = total / count
    variance = squares / count - mean * mean
    return mean, tl.sqrt(tl.maximum(variance, 0)), nans


@triton.jit
def _add_moments3(a, aa, an, b, bb, bn):
    return a + b, aa + bb, an + bn


@triton.jit
def _float_threshold(values, rank, lo, hi, ca, cb):
    """The rank-th largest of `values` (padding is -inf, no NaN) by interpolation in FLOAT value
    space. lo/hi are finite with count(values >= lo) = ca >= rank > cb = count(values >= hi).
    Compares floats directly, so a pass is one compare + one reduction and a few float ops (the key
    space version spends ~350 instructions per pass on 64-bit conversions). Returns the threshold
    (the largest pivot that still has >= rank values at or above it) and whether it has exactly
    `rank` values at or above it."""
    exact = ca == rank
    live = ~exact
    iteration = 0
    while live & (iteration < 48):
        gap = hi - lo
        ratio = tl.fdiv((ca - rank).to(tl.float32), (ca - cb).to(tl.float32), ieee_rounding=False)
        mid = lo + gap * 0.5
        pivot = tl.where(iteration < INTERP_LIMIT, lo + gap * ratio, mid)
        pivot = tl.where((pivot > lo) & (pivot < hi), pivot, mid)
        inside = (pivot > lo) & (pivot < hi)  # false only when lo and hi are adjacent floats
        count = tl.sum((values >= pivot).to(tl.int32), 0)
        above = inside & (count >= rank)
        below = inside & (count < rank)
        lo = tl.where(above, pivot, lo)
        hi = tl.where(below, pivot, hi)
        ca = tl.where(above, count, ca)
        cb = tl.where(below, count, cb)
        exact = exact | (inside & (count == rank))
        live = inside & ~exact
        iteration += 1
    return lo, exact


@triton.jit
def _emit_topk_float(Y, values, indices, threshold, exact, quota, TOPK: tl.constexpr):
    rows: tl.constexpr = values.shape[0] // CHUNK
    v2 = tl.reshape(values, (rows, CHUNK))
    i2 = tl.reshape(indices, (rows, CHUNK))
    if exact:
        take = v2 >= threshold
    else:
        above = v2 > threshold
        ties = v2 == threshold
        take = above | (ties & (_inclusive_rank(ties.to(tl.int32)) <= quota))
    rank = _inclusive_rank(take.to(tl.int32)) - 1
    tl.store(Y + rank, i2, take)


@triton.jit
def _select_resident_keys(
    values, valid, indices, destination, length, TOPK: tl.constexpr
):  # fmt: skip
    keys = _ordered(tl.where(valid, values, 0.0))
    threshold, exact = _short_rank_threshold(values, keys, valid, length, TOPK)
    _emit_topk(destination, keys, indices, valid, threshold, exact, TOPK)


@triton.jit
def _select_resident_float(source, destination, length, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    """Rows of finite values (or +-inf): the whole search runs on floats. Anything else (a NaN, a
    bracket the data does not confirm, a search that stalled on float arithmetic) takes the
    key-space path, which is exact for every bit pattern. A search that did not hit TOPK exactly is
    only trusted if the row confirms it (fewer than TOPK values above the threshold, at least TOPK
    at or above it): an interval that stalled before its ends were adjacent floats would otherwise
    select too many values."""
    indices = tl.arange(0, BLOCK)
    valid = indices < length
    values = tl.load(source + indices, valid, other=float("-inf"))
    mean, std, nans = _moments_and_nans(values, valid, length)
    fraction = TOPK / length.to(tl.float32)
    z = _normal_quantile(tl.minimum(fraction, 1.0 - fraction))
    z = tl.where(fraction > 0.5, -z, z)
    lo = mean + std * (z - BRACKET)
    hi = mean + std * (z + BRACKET)
    packed = tl.sum((values >= lo).to(tl.uint32) | ((values >= hi).to(tl.uint32) << 16), 0)
    a = (packed & 65535).to(tl.int32)
    b = (packed >> 16).to(tl.int32)
    bracket = (nans == 0) & (lo > -float("inf")) & (hi < float("inf")) & (lo < hi)
    bracket = bracket & (a >= TOPK) & (b < TOPK)
    threshold = lo
    exact = False
    safe = False
    quota = TOPK
    if bracket:
        threshold, exact = _float_threshold(values, TOPK, lo, hi, a, b)
        if exact:
            safe = True
        else:
            packed2 = tl.sum(
                (values > threshold).to(tl.uint32) | ((values == threshold).to(tl.uint32) << 16), 0
            )
            above = (packed2 & 65535).to(tl.int32)
            ties = (packed2 >> 16).to(tl.int32)
            safe = (above < TOPK) & (above + ties >= TOPK)
            quota = TOPK - above
    if safe:
        _emit_topk_float(destination, values, indices, threshold, exact, quota, TOPK)
    else:
        _select_resident_keys(values, valid, indices, destination, length, TOPK)


@triton.jit
def _select_resident(
    source, destination, length, TOPK: tl.constexpr, BLOCK: tl.constexpr, FLOAT_MAX: tl.constexpr
):
    # The whole row (<= BLOCK keys) stays in registers across the threshold reductions.
    if (BLOCK >= MOMENTS_MIN_BLOCK) and (BLOCK <= FLOAT_MAX):
        _select_resident_float(source, destination, length, TOPK, BLOCK)
        return
    indices = tl.arange(0, BLOCK)
    valid = indices < length
    values = tl.load(source + indices, valid, other=0)
    keys = _ordered(values)
    if BLOCK >= MOMENTS_MIN_BLOCK:
        threshold, exact = _short_rank_threshold(values, keys, valid, length, TOPK)
    else:
        # Small blocks: a pass is cheap (<= 2048 keys), and the fixed-cost search beats the costlier
        # interpolation passes (7.4 vs 10.4 us at 64 rows x 1024).
        threshold, exact = _rank_threshold_ternary(keys, valid, TOPK)
    _emit_topk(destination, keys, indices, valid, threshold, exact, TOPK)


@triton.jit
def _select_kernel(
    X,
    LENGTHS,
    LIVE,
    Y,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    SHORT_ROW: tl.constexpr,
    CLASSES: tl.constexpr,
    FLOAT_MAX: tl.constexpr,
):
    row = tl.program_id(0)
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        destination = Y + row.to(tl.int64) * OUT_STRIDE
        if length <= TOPK:
            direct = tl.arange(0, TOPK)
            tl.store(destination + direct, direct, direct < length)
        else:
            source = X + row.to(tl.int64) * STRIDE
            if SHORT_ROW:
                # One block size per row-length class (2*TOPK, 4*TOPK, ...): the reductions cost
                # time in proportion to the block, so a short row must not pay for the widest one.
                for i in tl.static_range(CLASSES):
                    if (length > ((2 * TOPK << i) >> 1) * (i > 0)) & (length <= (2 * TOPK << i)):
                        _select_resident(
                            source, destination, length, TOPK, 2 * TOPK << i, FLOAT_MAX
                        )
            else:
                _select_long_row(source, destination, length, TOPK, BLOCK)


@triton.jit
def _sample_cutoff(
    X,
    LENGTHS,
    LIVE,
    META,
    row_base,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    SAMPLES: tl.constexpr,
):
    """Unfused path: one program per row writes the row's [cutoff, mean, std, count=0] record."""
    local = tl.program_id(0)
    row = row_base + local
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        meta = META + local * 4
        tl.store(meta + 3, 0)
        if length > TOPK:
            mean, std = _sample_moments(X + row.to(tl.int64) * STRIDE, length, SAMPLES, False)
            # A normal-tail estimate is only a hint to collect candidates.
            # Their count is checked before any result is accepted.
            fraction = tl.minimum(0.495, 2.0 * TOPK / length.to(tl.float32))
            tl.store(meta, _ordered(mean + std * _normal_quantile(fraction)))
            tl.store(meta + 1, mean.to(tl.uint32, bitcast=True))
            tl.store(meta + 2, std.to(tl.uint32, bitcast=True))


@triton.jit
def _gather_candidates(
    X,
    LENGTHS,
    LIVE,
    META,
    COUNT,
    CANDIDATES,
    row_base,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLES: tl.constexpr,
    COUNT_STRIDE: tl.constexpr,
    FUSED: tl.constexpr,
):
    """FUSED: every tile program samples its row itself (the loads overlap with its own tile's), so
    no cutoff kernel is needed; tile 0 also publishes the row's moments for the select. Otherwise
    the cutoff comes from the record `_sample_cutoff` wrote."""
    tile, local = tl.program_id(0), tl.program_id(1)
    row = row_base + local
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        start = tile * BLOCK
        if (length > TOPK) & (start < length):
            source = X + row.to(tl.int64) * STRIDE
            indices = start + tl.arange(0, BLOCK)
            valid = indices < length
            keys = _ordered(tl.load(source + indices, valid, other=0))
            meta = META + local * 4
            if FUSED:
                mean, std = _sample_moments(source, length, SAMPLES, False)
                fraction = tl.minimum(0.495, 2.0 * TOPK / length.to(tl.float32))
                cutoff = _ordered(mean + std * _normal_quantile(fraction))
                if tile == 0:
                    tl.store(meta, cutoff)
                    tl.store(meta + 1, mean.to(tl.uint32, bitcast=True))
                    tl.store(meta + 2, std.to(tl.uint32, bitcast=True))
            else:
                cutoff = tl.load(meta)
            selected = valid & (keys >= cutoff)
            count = tl.sum(selected.to(tl.int32), 0)
            if count > 0:
                base = tl.atomic_add(COUNT + local * COUNT_STRIDE, count, sem="relaxed")
                rows: tl.constexpr = BLOCK // CHUNK
                s2 = tl.reshape(selected, (rows, CHUNK))
                rank = base + _inclusive_rank(s2.to(tl.int32)) - 1
                pairs = (keys.to(tl.uint64) << 32) | indices.to(tl.uint64)
                tl.store(
                    CANDIDATES + local.to(tl.int64) * CAPACITY + rank,
                    tl.reshape(pairs, (rows, CHUNK)),
                    s2 & (rank < CAPACITY),
                )


@triton.jit
def _add_counts3(a, b, c, d, e, f):
    return a + d, b + e, c + f


@triton.jit
def _candidate_threshold(
    keys, valid, indices, destination, length, cutoff, mean, std, TOPK: tl.constexpr
):
    """Select the TOPK largest of a candidate set (every key >= cutoff, at least TOPK of them).

    The candidate count is ~2*TOPK, so the TOPK-th largest sits near the normal quantile for
    TOPK/length: a bracket around it is confirmed in one pass and the float search interpolates
    inside it. A NaN, an unconfirmed bracket (heavy tails) or a search that did not verify falls
    back to the fixed-cost ternary search on the keys, so skewed rows stay exact and bounded."""
    values = tl.where(valid, _unordered(keys), float("-inf"))
    fraction = TOPK / length.to(tl.float32)
    z = _normal_quantile(tl.minimum(fraction, 1.0 - fraction))
    z = tl.where(fraction > 0.5, -z, z)
    lo = tl.maximum(mean + std * (z - CANDIDATE_BRACKET), _unordered(cutoff))
    hi = mean + std * (z + CANDIDATE_BRACKET)
    a, b, nans = tl.reduce(
        (
            (values >= lo).to(tl.int32),
            (values >= hi).to(tl.int32),
            (valid & (values != values)).to(tl.int32),
        ),
        0,
        _add_counts3,
    )
    bracket = (nans == 0) & (lo > -float("inf")) & (hi < float("inf")) & (lo < hi)
    bracket = bracket & (a >= TOPK) & (b < TOPK)
    threshold = lo
    exact = False
    safe = False
    quota = TOPK
    if bracket:
        threshold, exact = _float_threshold(values, TOPK, lo, hi, a, b)
        if exact:
            safe = True
        else:
            packed = tl.sum(
                (values > threshold).to(tl.uint32) | ((values == threshold).to(tl.uint32) << 16), 0
            )
            above = (packed & 65535).to(tl.int32)
            ties = (packed >> 16).to(tl.int32)
            safe = (above < TOPK) & (above + ties >= TOPK)
            quota = TOPK - above
    if safe:
        _emit_topk_float(destination, values, indices, threshold, exact, quota, TOPK)
    else:
        key_threshold, key_exact = _rank_threshold_ternary(keys, valid, TOPK)
        _emit_topk(destination, keys, indices, valid, key_threshold, key_exact, TOPK)


@triton.jit
def _select_candidates(
    X,
    LENGTHS,
    LIVE,
    META,
    COUNT,
    CANDIDATES,
    Y,
    row_base,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    CAPACITY: tl.constexpr,
    FALLBACK_BLOCK: tl.constexpr,
    COUNT_STRIDE: tl.constexpr,
    FUSED: tl.constexpr,
):
    local = tl.program_id(0)
    row = row_base + local
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        destination = Y + row.to(tl.int64) * OUT_STRIDE
        if length <= TOPK:
            direct = tl.arange(0, TOPK)
            tl.store(destination + direct, direct, direct < length)
        else:
            count = tl.load(COUNT + local * COUNT_STRIDE)
            if (count >= TOPK) & (count <= CAPACITY):
                slots = tl.arange(0, CAPACITY)
                valid = slots < count
                pairs = tl.load(CANDIDATES + local.to(tl.int64) * CAPACITY + slots, valid, other=0)
                keys = (pairs >> 32).to(tl.uint32)
                indices = pairs.to(tl.int32)
                meta = META + local * 4
                cutoff = tl.load(meta)
                mean = tl.load(meta + 1).to(tl.float32, bitcast=True)
                std = tl.load(meta + 2).to(tl.float32, bitcast=True)
                if TOPK >= 2048:
                    _candidate_threshold(
                        keys, valid, indices, destination, length, cutoff, mean, std, TOPK
                    )
                else:
                    # 2048 slots: the ternary search is already cheap and the float search's extra
                    # bracket and verification passes cost more than they save (+6-7% measured).
                    key_threshold, key_exact = _rank_threshold_ternary(keys, valid, TOPK)
                    _emit_topk(destination, keys, indices, valid, key_threshold, key_exact, TOPK)
            else:
                # An underfull sample or a truncated candidate buffer can never
                # be used to emit a partial answer.
                source = X + row.to(tl.int64) * STRIDE
                _select_long_row(source, destination, length, TOPK, FALLBACK_BLOCK)
            if FUSED:
                # The counters are handed back zeroed, ready for the next launch.
                tl.store(COUNT + local * COUNT_STRIDE, 0)


# Half-width (in sigmas) of the bracket around the estimated rank-th value inside the candidate
# set. The moments come from 1024 samples, so it is wider than the whole-row BRACKET.
CANDIDATE_BRACKET = tl.constexpr(0.25)

# Rows up to this width are selected by ONE program each with the whole row in registers; wider
# rows (32768 measured: slower) take the chunked candidate path below.
_SHORT_ROW_WIDTH = 16384
_SELECT_WARPS = 8
_GATHER_SAMPLES = 1024
_FALLBACK_BLOCK = 4096
# Rows per candidate pool (and so per chunk of launches). Larger pools mean fewer serial
# sample/gather/select rounds for tall launches (1024 rows: 8 chunks of 128 -> 2 of 512, 2.1x) at
# 64 KiB of candidate scratch per row; the pool stays within the recommended workspace size.
_MAX_WORKSPACE_ROWS = 512
_MAX_TOPK = 2048
_CANDIDATE_MULTIPLIER = 4
_FUSED_MAX_PROGRAMS = 1024


@functools.lru_cache(maxsize=None)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _scratch_bytes(capacity):
    # Candidate pairs plus a 16-byte record per row: [cutoff, mean, std, count].
    return 8 * capacity + 16


def topk_filtered_workspace_size(num_rows, max_kv_len):
    if max_kv_len <= _SHORT_ROW_WIDTH or num_rows == 0:
        return 4, 4
    rows = min(num_rows, _MAX_WORKSPACE_ROWS)
    # One int32 arrival counter per pooled row, kept zeroed between launches.
    return 4 * rows, rows * _scratch_bytes(_MAX_TOPK * _CANDIDATE_MULTIPLIER)


def topk_filtered_min_workspace_size(max_kv_len):
    return 4


def topk_filtered_peak_workspace_size(max_kv_len):
    return topk_filtered_workspace_size(_MAX_WORKSPACE_ROWS, max_kv_len)[1]


def _gather_config(pool, rows, width):
    """(block, warps) of the gather. Tuned on MI355 (wave64): wide blocks with 8 waves cut
    M=64,N=128K from 157us to 52us, but with few rows they leave too few blocks to fill the GPU
    (M=1..4 lost up to 17%). The narrow config wins until it would launch ~512 blocks."""
    narrow_blocks = min(pool, rows) * triton.cdiv(width, 512)
    return (4096, 8) if narrow_blocks >= 512 else (512, 1)


def _chunked_candidates(
    logits, ke, output, topk, num_valid_rows, workspace, counters, pool, rows, width, stride,
    out_stride, capacity,
):  # fmt: skip
    """Candidate path for rows wider than the resident limit, in chunks of `pool` rows.

    FUSED (a zeroed `counters` buffer was supplied and the gather grid is small): two kernels per
    chunk, the gather samples the row itself and the select hands the counters back zeroed. The
    fused gather repeats the row sampling in every tile program; past ~1000 programs they no longer
    fit one round on the GPU and that repeated dependent chain costs more than the cutoff kernel it
    replaces (64 rows x 90000: +2%), so those launches keep the separate kernel."""
    pairs_bytes = pool * capacity * 8
    candidates = workspace[:pairs_bytes].view(torch.uint64)
    meta = workspace[pairs_bytes : pairs_bytes + pool * 16].view(torch.uint32)
    block, gather_warps = _gather_config(pool, rows, width)
    fused = (
        counters is not None
        and counters.data_ptr() % 4 == 0
        and counters.numel() >= 4 * pool
        and min(pool, rows) * triton.cdiv(width, block) <= _FUSED_MAX_PROGRAMS
    )
    if fused:
        count, count_stride = counters[: pool * 4].view(torch.int32), 1
    else:
        count, count_stride = meta.view(torch.int32)[3:], 4
    for row_base in range(0, rows, pool):
        active = min(pool, rows - row_base)
        if not fused:
            _sample_cutoff[(active,)](
                logits, ke, num_valid_rows, meta, row_base, width, stride, topk, _GATHER_SAMPLES,
                num_warps=4,
            )  # fmt: skip
        _gather_candidates[(triton.cdiv(width, block), active)](
            logits, ke, num_valid_rows, meta, count, candidates, row_base, width, stride, topk,
            capacity, block, _GATHER_SAMPLES, count_stride, fused, num_warps=gather_warps,
        )  # fmt: skip
        _select_candidates[(active,)](
            logits, ke, num_valid_rows, meta, count, candidates, output, row_base, width, stride,
            out_stride, topk, capacity, _FALLBACK_BLOCK, count_stride, fused,
            num_warps=_SELECT_WARPS,
        )  # fmt: skip


def topk_filtered_async(logits, ke, output, topk, num_valid_rows, workspace, counters=None):
    rows = ke.numel()
    if not rows:
        return
    width = logits.shape[1]
    stride, out_stride = logits.stride(0), output.stride(0)
    short = width <= _SHORT_ROW_WIDTH
    capacity = topk * _CANDIDATE_MULTIPLIER
    pool = 0
    if not short and workspace is not None and workspace.data_ptr() % 8 == 0:
        pool = min(rows, _MAX_WORKSPACE_ROWS, workspace.numel() // _scratch_bytes(capacity))
        if pool:
            # Equal chunks: 1024 rows over a 768-row pool (a bigger caller workspace) run as
            # 512 + 512 instead of 768 + 256.
            pool = triton.cdiv(rows, triton.cdiv(rows, pool))

    with torch.cuda.device(logits.device):
        if not pool:
            if short:
                # Block sizes 2*topk, 4*topk, ... up to the row width; one per row-length class.
                block = max(triton.next_power_of_2(max(width, 1)), 2 * topk)
                classes = (block // (2 * topk)).bit_length()
                warps = 4 if block <= 4096 else 8
                # The float search is faster per pass but raises the kernel's VGPR count (157 vs
                # 116 with 8 waves), which halves how many rows a CU holds. Rows that all fit on the
                # GPU at once (decode) do not care; a throughput launch (prefill) does, so the more
                # rows there are, the narrower the blocks that get it.
                cus = _num_cus(logits.device.index or 0)
                float_max = 16384 if rows <= cus else (8192 if rows <= 4 * cus else 4096)
            else:
                block, classes, warps = _FALLBACK_BLOCK, 1, 4
                float_max = 0
            _select_kernel[(rows,)](
                logits,
                ke,
                num_valid_rows,
                output,
                width,
                stride,
                out_stride,
                topk,
                block,
                short,
                classes,
                float_max,
                num_warps=warps,
            )
            return

        _chunked_candidates(
            logits, ke, output, topk, num_valid_rows, workspace.view(-1), counters, pool, rows,
            width, stride, out_stride, capacity,
        )  # fmt: skip
