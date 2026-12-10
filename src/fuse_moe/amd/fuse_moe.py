# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.activation.act import act_mul_and_blockwise_quant_async, act_mul_and_quant_async
from hpc._amd.group_gemm.group_gemm import group_gemm_blockwise_async, group_gemm_pertensor_async

from .gather import gather_rows_async, route_tokens
from .reduce import reduce_async


def fuse_moe_pertensor_async(
    x,
    gate_up_weight,
    down_weight,
    gate_up_scale,
    down_scale,
    act_and_mul_scale,
    topk_ids,
    topk_scale,
    shared_output,
    rank_ep,
    num_expert_total,
    use_bf16_mul,
    y,
):
    """Routed MoE FFN with per-tensor FP8 scales, composed of the single-purpose kernels.

    Rows are grouped by local expert (all on the device), then gate/up GEMM, SwiGLU with FP8
    quantization, the down GEMM and the weighted reduction back to tokens run in sequence.
    """
    num_seq, hidden = x.shape
    num_topk = topk_ids.shape[1]
    num_expert, gate_up_width, _ = gate_up_weight.shape
    total = num_seq * num_topk
    device = x.device
    order, seqlens, cu_seqlens, topk_pos = route_tokens(topk_ids, num_expert, rank_ep)
    # The same group-size hint the CUDA path derives, used to pick the GEMM tile.
    avg = max(1, total // num_expert_total)

    gate_up_input = torch.empty((total, hidden), device=device, dtype=x.dtype)
    gather_rows_async(gate_up_input, x, order, cu_seqlens, num_expert, num_topk)

    gate_up_output = torch.empty((total, gate_up_width), device=device, dtype=torch.bfloat16)
    group_gemm_pertensor_async(
        gate_up_input, gate_up_weight, seqlens, cu_seqlens, gate_up_scale, avg, gate_up_output
    )

    down_input = torch.empty((total, gate_up_width // 2), device=device, dtype=x.dtype)
    # Rows past the last routed one hold no data, so the activation skips them.
    act_mul_and_quant_async(
        down_input, gate_up_output, act_and_mul_scale, use_bf16_mul, cu_seqlens[num_expert:]
    )

    down_output = torch.empty((total, hidden), device=device, dtype=torch.bfloat16)
    group_gemm_pertensor_async(
        down_input, down_weight, seqlens, cu_seqlens, down_scale, avg, down_output
    )
    reduce_async(down_output, topk_pos, topk_scale, shared_output, y)


def fuse_moe_blockwise_async(
    x,
    x_scale,
    gate_up_weight,
    gate_up_weight_scale,
    down_weight,
    down_weight_scale,
    topk_ids,
    topk_scale,
    shared_output,
    rank_ep,
    num_expert_total,
    y,
):
    """Routed MoE FFN with blockwise FP8 scales (per 128 of K for tokens, 128x128 for weights).

    Same stages as the per-tensor path; the activation re-quantizes per 128 channels and returns
    the scales the down GEMM consumes, so no scale reformatting is needed between the GEMMs.
    """
    num_seq, hidden = x.shape
    num_topk = topk_ids.shape[1]
    num_expert, gate_up_width, _ = gate_up_weight.shape
    inter = gate_up_width // 2
    total = num_seq * num_topk
    device = x.device
    order, seqlens, cu_seqlens, topk_pos = route_tokens(topk_ids, num_expert, rank_ep)
    avg = max(1, total // num_expert_total)

    gate_up_input = torch.empty((total, hidden), device=device, dtype=x.dtype)
    gather_rows_async(gate_up_input, x, order, cu_seqlens, num_expert, num_topk)
    gate_up_input_scale = torch.empty((total, hidden // 128), device=device, dtype=torch.float32)
    gather_rows_async(gate_up_input_scale, x_scale, order, cu_seqlens, num_expert, num_topk)

    gate_up_output = torch.empty((total, gate_up_width), device=device, dtype=torch.bfloat16)
    group_gemm_blockwise_async(
        gate_up_input,
        gate_up_weight,
        seqlens,
        cu_seqlens,
        gate_up_input_scale,
        gate_up_weight_scale,
        avg,
        0,
        gate_up_output,
        x_scale_rowmajor=True,
    )

    down_input = torch.empty((total, inter), device=device, dtype=x.dtype)
    down_input_scale = torch.empty((total, inter // 128), device=device, dtype=torch.float32)
    act_mul_and_blockwise_quant_async(
        down_input, down_input_scale, gate_up_output, cu_seqlens[num_expert:]
    )

    down_output = torch.empty((total, hidden), device=device, dtype=torch.bfloat16)
    group_gemm_blockwise_async(
        down_input,
        down_weight,
        seqlens,
        cu_seqlens,
        down_input_scale,
        down_weight_scale,
        avg,
        0,
        down_output,
        x_scale_rowmajor=True,
    )
    reduce_async(down_output, topk_pos, topk_scale, shared_output, y)
