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
    ROW_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # Only the first cu_seqlens[-1] rows are routed to this rank's experts.
    if row >= tl.load(CU + NUM_EXPERT):
        return
    token = tl.load(ORDER + row).to(tl.int64) // NUM_TOPK
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < ROW_BYTES
    value = tl.load(X + token * ROW_BYTES + cols, mask)
    tl.store(OUT + row.to(tl.int64) * ROW_BYTES + cols, value, mask)


@triton.jit
def _route_small_kernel(
    TOPK_IDS,
    ORDER,
    SEQLENS,
    CU,
    POS,
    count,
    RANK_START,
    NUM_EXPERT: tl.constexpr,
    BLOCK: tl.constexpr,
    BINS: tl.constexpr,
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
    tl.store(POS + sorted_idx, tl.where(sorted_key < NUM_EXPERT, idx, -1), in_range)
    counts = tl.histogram(tl.where(valid, key, NUM_EXPERT + 1), BINS)
    experts = tl.arange(0, BINS)
    tl.store(SEQLENS + experts, counts, experts < NUM_EXPERT)
    tl.store(CU + experts + 1, tl.cumsum(counts, 0), experts < NUM_EXPERT)
    tl.store(CU, 0)


_SMALL_ROUTE_LIMIT = 4096


def _route_small(topk_ids, num_expert, rank_ep):
    device = topk_ids.device
    count = topk_ids.numel()
    order = torch.empty(count, device=device, dtype=torch.int32)
    seqlens = torch.empty(num_expert, device=device, dtype=torch.int32)
    cu_seqlens = torch.empty(num_expert + 1, device=device, dtype=torch.int32)
    topk_pos = torch.empty(topk_ids.shape, device=device, dtype=torch.int32)
    with torch.cuda.device(device):
        _route_small_kernel[(1,)](
            topk_ids,
            order,
            seqlens,
            cu_seqlens,
            topk_pos,
            count,
            rank_ep * num_expert,
            num_expert,
            triton.next_power_of_2(count),
            triton.next_power_of_2(num_expert + 2),
            num_warps=8,
        )
    return order, seqlens, cu_seqlens, topk_pos


def route_tokens(topk_ids, num_expert, rank_ep):
    """Group the (token, slot) pairs by local expert, keeping the token-major order inside an expert.

    Returns (order, key, seqlens, cu_seqlens, topk_pos). order[j] is the flat (token * topk + slot)
    index placed at row j; pairs routed to other ranks sort last and get topk_pos == -1. Everything
    stays on the device, so it can be captured in a CUDA graph.
    """
    device = topk_ids.device
    flat = topk_ids.reshape(-1)
    count = flat.numel()
    if 0 < count <= _SMALL_ROUTE_LIMIT:
        return _route_small(topk_ids, num_expert, rank_ep)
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
    return order.to(torch.int32), seqlens, cu_seqlens, topk_pos.contiguous()


def gather_rows_async(out, x, order, cu_seqlens, num_expert, num_topk):
    rows = out.shape[0]
    if not rows:
        return
    row_bytes = x.shape[1] * x.element_size()
    block = min(1024, triton.next_power_of_2(row_bytes))
    with torch.cuda.device(x.device):
        _gather_rows_kernel[(rows, triton.cdiv(row_bytes, block))](
            out.view(torch.uint8),
            x.view(torch.uint8),
            order,
            cu_seqlens,
            num_expert,
            num_topk,
            row_bytes,
            block,
            num_warps=4,
        )
