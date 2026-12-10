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


def route_tokens(topk_ids, num_expert, rank_ep):
    """Group the (token, slot) pairs by local expert, keeping the token-major order inside an expert.

    Returns (order, key, seqlens, cu_seqlens, topk_pos). order[j] is the flat (token * topk + slot)
    index placed at row j; pairs routed to other ranks sort last and get topk_pos == -1. Everything
    stays on the device, so it can be captured in a CUDA graph.
    """
    device = topk_ids.device
    flat = topk_ids.reshape(-1)
    count = flat.numel()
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
