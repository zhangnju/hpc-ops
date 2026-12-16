# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_rows_kernel(
    OUT,
    X,
    ORDER,
    CU,
    NUM_EXPERT,
    NUM_TOPK: tl.constexpr,
    ROW: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    NCHUNK: tl.constexpr,
):
    """Copy ROWS rows per program; rows are viewed as 4- or 8-byte words (16 bytes per lane)."""
    # Only the first cu_seqlens[-1] rows are routed to this rank's experts.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = rows < tl.load(CU + NUM_EXPERT)
    token = tl.load(ORDER + rows, live, other=0).to(tl.int64) // NUM_TOPK
    rows = rows.to(tl.int64)
    for chunk in tl.static_range(NCHUNK):
        cols = chunk * BLOCK + tl.arange(0, BLOCK)
        mask = live[:, None] & (cols[None, :] < ROW)
        value = tl.load(X + token[:, None] * ROW + cols[None, :], mask)
        tl.store(OUT + rows[:, None] * ROW + cols[None, :], value, mask)


@triton.jit
def _route_small_kernel(
    TOPK_IDS,
    ORDER,
    SEQLENS,
    CU,
    POS,
    TOKENS,
    TILES,
    CUT,
    count,
    RANK_START,
    TILE,
    NUM_EXPERT: tl.constexpr,
    BLOCK: tl.constexpr,
    BINS: tl.constexpr,
    TOPK: tl.constexpr,
    TABLES: tl.constexpr,
):
    """Whole routing in one program: sort (expert, flat index) pairs, count, prefix-sum, invert."""
    idx = tl.arange(0, BLOCK)
    valid = idx < count
    local = tl.load(TOPK_IDS + idx, valid, other=0) - RANK_START
    mine = valid & (local >= 0) & (local < NUM_EXPERT)
    key = tl.where(mine, local, NUM_EXPERT)  # other ranks sort after every local expert
    # The flat index is the low part of the sort key, which makes the order stable.
    ordered = tl.sort(tl.where(valid, key * BLOCK + idx, NUM_EXPERT * BLOCK + 2 * BLOCK))
    sorted_key = ordered // BLOCK
    sorted_idx = ordered % BLOCK
    in_range = idx < count
    tl.store(ORDER + idx, sorted_idx, in_range)
    # The source token of each sorted row, so the GEMM can gather its A rows directly.
    tl.store(TOKENS + idx, sorted_idx // TOPK, in_range)
    tl.store(POS + sorted_idx, tl.where(sorted_key < NUM_EXPERT, idx, -1), in_range)
    counts = tl.histogram(tl.where(valid, key, NUM_EXPERT + 1), BINS)
    experts = tl.arange(0, BINS)
    tl.store(SEQLENS + experts, counts, experts < NUM_EXPERT)
    tl.store(CU + experts + 1, tl.cumsum(counts, 0), experts < NUM_EXPERT)
    tl.store(CU, 0)
    if TABLES:
        tiles = (counts + TILE - 1) // TILE
        tl.store(TILES + experts, tiles, experts < NUM_EXPERT)
        tl.store(CUT + experts + 1, tl.cumsum(tiles, 0), experts < NUM_EXPERT)
        tl.store(CUT, 0)


_SMALL_ROUTE_LIMIT = 1024


def _route_small(topk_ids, num_expert, rank_ep, tile=None):
    device = topk_ids.device
    count = topk_ids.numel()
    order = torch.empty(count, device=device, dtype=torch.int32)
    seqlens = torch.empty(num_expert, device=device, dtype=torch.int32)
    cu_seqlens = torch.empty(num_expert + 1, device=device, dtype=torch.int32)
    topk_pos = torch.empty(topk_ids.shape, device=device, dtype=torch.int32)
    tokens = torch.empty(count, device=device, dtype=torch.int32)
    tables = tile is not None
    tiles = torch.empty(num_expert, device=device, dtype=torch.int32) if tables else seqlens
    cu_tiles = torch.empty(num_expert + 1, device=device, dtype=torch.int32) if tables else seqlens
    with torch.cuda.device(device):
        _route_small_kernel[(1,)](
            topk_ids,
            order,
            seqlens,
            cu_seqlens,
            topk_pos,
            tokens,
            tiles,
            cu_tiles,
            count,
            rank_ep * num_expert,
            tile or 1,
            num_expert,
            triton.next_power_of_2(count),
            triton.next_power_of_2(num_expert + 2),
            topk_ids.shape[1],
            tables,
            num_warps=8,
        )
    outs = (order, seqlens, cu_seqlens, topk_pos, tokens)
    return outs + (tiles, cu_tiles) if tables else outs


@triton.jit
def _route_count_kernel(
    TOPK_IDS,
    COUNTS,
    count,
    NSLICE,
    RANK_START,
    NUM_EXPERT: tl.constexpr,
    SLICE: tl.constexpr,
    BINS: tl.constexpr,
):
    """Per slice of SLICE pairs: how many go to each local expert (row NUM_EXPERT: other ranks)."""
    part = tl.program_id(0)
    idx = part * SLICE + tl.arange(0, SLICE)
    valid = idx < count
    local = tl.load(TOPK_IDS + idx, valid, other=0) - RANK_START
    mine = valid & (local >= 0) & (local < NUM_EXPERT)
    key = tl.where(mine, local, BINS)
    bins = tl.arange(0, BINS)
    counts = tl.sum((key[:, None] == bins[None, :]).to(tl.int32), 0)
    # COUNTS is [expert, slice]: the scan below reads one expert's slices contiguously.
    tl.store(COUNTS + bins * NSLICE + part, counts, bins < NUM_EXPERT)
    other = tl.sum(valid.to(tl.int32), 0) - tl.sum(mine.to(tl.int32), 0)
    tl.store(COUNTS + NUM_EXPERT * NSLICE + part, other)


@triton.jit
def _route_scan_kernel(COUNTS, OFFSETS, TOTALS, NSLICE, NSLICE_PAD: tl.constexpr):
    """Per expert (and one for the other ranks): exclusive prefix of the slice counts."""
    expert = tl.program_id(0)
    parts = tl.arange(0, NSLICE_PAD)
    mask = parts < NSLICE
    counts = tl.load(COUNTS + expert * NSLICE + parts, mask, other=0)
    tl.store(OFFSETS + expert * NSLICE + parts, tl.cumsum(counts, 0) - counts, mask)
    tl.store(TOTALS + expert, tl.sum(counts, 0))


@triton.jit
def _route_place_kernel(
    TOPK_IDS,
    OFFSETS,
    TOTALS,
    ORDER,
    POS,
    TOKENS,
    SEQLENS,
    CU,
    TILES,
    CUT,
    NSLICE,
    count,
    RANK_START,
    TILE,
    NUM_EXPERT: tl.constexpr,
    SLICE: tl.constexpr,
    BINS: tl.constexpr,
    TOPK: tl.constexpr,
    TABLES: tl.constexpr,
):
    """Stable placement: group start + pairs of earlier slices + earlier pairs of this slice."""
    part = tl.program_id(0)
    idx = part * SLICE + tl.arange(0, SLICE)
    valid = idx < count
    local = tl.load(TOPK_IDS + idx, valid, other=0) - RANK_START
    mine = valid & (local >= 0) & (local < NUM_EXPERT)
    key = tl.where(mine, local, NUM_EXPERT)  # other ranks sort after every local expert
    # Earlier pairs of the slice with the same key (the slice is small: all-pairs compare).
    lane = tl.arange(0, SLICE)
    before = (key[:, None] == key[None, :]) & (lane[None, :] < lane[:, None])
    rank = tl.sum(before.to(tl.int32), 1)
    bins = tl.arange(0, BINS)
    totals = tl.load(TOTALS + bins, bins < NUM_EXPERT, other=0)
    start = tl.sum(tl.where(bins[None, :] < key[:, None], totals[None, :], 0), 1)
    start = tl.where(mine, start, tl.sum(totals, 0))
    pos = start + tl.load(OFFSETS + key * NSLICE + part, valid, other=0) + rank
    tl.store(ORDER + pos, idx, valid)
    tl.store(TOKENS + pos, idx // TOPK, valid)
    tl.store(POS + idx, tl.where(mine, pos, -1), valid)
    if part == 0:
        inclusive = tl.cumsum(totals, 0)
        tl.store(SEQLENS + bins, totals, bins < NUM_EXPERT)
        tl.store(CU + bins + 1, inclusive, bins < NUM_EXPERT)
        tl.store(CU, 0)
        if TABLES:
            tiles = (totals + TILE - 1) // TILE
            tl.store(TILES + bins, tiles, bins < NUM_EXPERT)
            tl.store(CUT + bins + 1, tl.cumsum(tiles, 0), bins < NUM_EXPERT)
            tl.store(CUT, 0)


# The pair count one counting-sort launch handles (the slice tables are [experts, slices] int32).
_ROUTE_BLOCK = 256
_ROUTE_MAX_BLOCKS = 4096
_ROUTE_MAX_EXPERTS = 512


def _route_slice(count, num_expert):
    """(pairs per slice, warps): all-pairs compares per slice favour tiny slices and one wave."""
    if count <= 16384:
        return 16, 1
    if count <= 65536 or num_expert < 128:
        return 32, 1 if num_expert <= 256 else 2
    return 64, 1 if num_expert <= 256 else 2


def _route_multi(topk_ids, num_expert, rank_ep, tile=None):
    """Routing for more pairs than one program can sort: stable counting sort in three launches."""
    device = topk_ids.device
    count = topk_ids.numel()
    slice_len, warps = _route_slice(count, num_expert)
    slices = triton.cdiv(count, slice_len)
    bins = max(2, triton.next_power_of_2(num_expert))
    counts = torch.empty((num_expert + 1, slices), device=device, dtype=torch.int32)
    offsets = torch.empty((num_expert + 1, slices), device=device, dtype=torch.int32)
    totals = torch.empty(num_expert + 1, device=device, dtype=torch.int32)
    order = torch.empty(count, device=device, dtype=torch.int32)
    tokens = torch.empty(count, device=device, dtype=torch.int32)
    seqlens = torch.empty(num_expert, device=device, dtype=torch.int32)
    cu_seqlens = torch.empty(num_expert + 1, device=device, dtype=torch.int32)
    topk_pos = torch.empty(topk_ids.shape, device=device, dtype=torch.int32)
    tables = tile is not None
    tiles = torch.empty(num_expert, device=device, dtype=torch.int32) if tables else seqlens
    cu_tiles = torch.empty(num_expert + 1, device=device, dtype=torch.int32) if tables else seqlens
    rank_start = rank_ep * num_expert
    with torch.cuda.device(device):
        _route_count_kernel[(slices,)](
            topk_ids,
            counts,
            count,
            slices,
            rank_start,
            num_expert,
            slice_len,
            bins,
            num_warps=warps,
        )
        _route_scan_kernel[(num_expert + 1,)](
            counts, offsets, totals, slices, triton.next_power_of_2(slices), num_warps=4
        )
        _route_place_kernel[(slices,)](
            topk_ids,
            offsets,
            totals,
            order,
            topk_pos,
            tokens,
            seqlens,
            cu_seqlens,
            tiles,
            cu_tiles,
            slices,
            count,
            rank_start,
            tile or 1,
            num_expert,
            slice_len,
            bins,
            topk_ids.shape[1],
            tables,
            num_warps=warps,
        )
    outs = (order, seqlens, cu_seqlens, topk_pos, tokens)
    return outs + (tiles, cu_tiles) if tables else outs


def route_tokens(topk_ids, num_expert, rank_ep):
    """route_tokens_rows without the per-row source token (kept for the other callers)."""
    return route_tokens_rows(topk_ids, num_expert, rank_ep)[:4]


def route_tokens_rows(topk_ids, num_expert, rank_ep, tile=None):
    """Group the (token, slot) pairs by local expert, keeping the token-major order inside an expert.

    Returns (order, seqlens, cu_seqlens, topk_pos, tokens); tokens[j] = order[j] // topk is the source
    token of row j. order[j] is the flat (token * topk + slot)
    index placed at row j; pairs routed to other ranks sort last and get topk_pos == -1. Everything
    stays on the device, so it can be captured in a CUDA graph.

    With tile, (tiles, cu_tiles) follow: the group sizes in tiles of that many rows and their prefix
    sum, written by the same launch.
    """
    device = topk_ids.device
    flat = topk_ids.reshape(-1)
    count = flat.numel()
    if 0 < count <= _SMALL_ROUTE_LIMIT:
        return _route_small(topk_ids, num_expert, rank_ep, tile)
    if num_expert <= _ROUTE_MAX_EXPERTS and 0 < count <= _ROUTE_BLOCK * _ROUTE_MAX_BLOCKS:
        return _route_multi(topk_ids, num_expert, rank_ep, tile)
    local = flat - rank_ep * num_expert
    key = torch.where((local >= 0) & (local < num_expert), local, num_expert).to(torch.int32)
    order = torch.sort(key, stable=True).indices
    seqlens_all = torch.zeros(num_expert + 1, device=device, dtype=torch.int32)
    seqlens_all.scatter_add_(0, key.long(), torch.ones(count, device=device, dtype=torch.int32))
    seqlens = seqlens_all[:num_expert].contiguous()
    cu_seqlens = torch.zeros(num_expert + 1, device=device, dtype=torch.int32)
    torch.cumsum(seqlens, 0, out=cu_seqlens[1:])
    position = torch.empty(count, device=device, dtype=torch.int32)
    position[order] = torch.arange(count, device=device, dtype=torch.int32)
    topk_pos = torch.where(key == num_expert, -1, position).reshape(topk_ids.shape)
    order = order.to(torch.int32)
    outs = (order, seqlens, cu_seqlens, topk_pos.contiguous(), order // topk_ids.shape[1])
    if tile is None:
        return outs
    tiles = (seqlens + tile - 1) // tile
    cu_tiles = torch.zeros(num_expert + 1, device=device, dtype=torch.int32)
    torch.cumsum(tiles, 0, out=cu_tiles[1:])
    return outs + (tiles, cu_tiles)


def gather_rows_async(out, x, order, cu_seqlens, num_expert, num_topk):
    rows = out.shape[0]
    if not rows:
        return
    row_bytes = x.shape[1] * x.element_size()
    # Rows move as 8- or 4-byte words so every lane loads 16 bytes; ROWS rows share a program.
    word = 8 if row_bytes % 8 == 0 else 4 if row_bytes % 4 == 0 else 1
    dtype = {8: torch.int64, 4: torch.int32, 1: torch.uint8}[word]
    row = row_bytes // word
    block = min(1024, triton.next_power_of_2(row))
    rows_per_program = max(1, 2048 // block)
    with torch.cuda.device(x.device):
        _gather_rows_kernel[(triton.cdiv(rows, rows_per_program),)](
            out.view(torch.uint8).view(dtype),
            x.view(torch.uint8).view(dtype),
            order,
            cu_seqlens,
            num_expert,
            num_topk,
            row,
            rows_per_program,
            block,
            triton.cdiv(row, block),
            num_warps=4,
        )
