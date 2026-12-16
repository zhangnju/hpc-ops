# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.


import torch

from hpc._amd.activation.act import act_mul_and_blockwise_quant_async, act_mul_and_quant_async
from hpc._amd.group_gemm.group_gemm import group_gemm_blockwise_async, group_gemm_pertensor_async

from .gather import gather_rows_async, route_tokens, route_tokens_rows
from .reduce import reduce_async
from .stage1 import can_fuse_stage1, stage1_swiglu_async
from .stage1_blockwise import can_fuse_stage1_blockwise, stage1_blockwise_async

# Gather the stage-1 rows inside the GEMM loads (no separate gather kernel). On for every shape: over 96 configs
# (2 modes x 4 expert shapes x T = 8..16384) always fusing is 2.9% from the per-config best, any threshold on
# rows per expert is worse (4.4-5.2%, up to 160% slower for E=8 blockwise at large T). Tests switch it off.
_FUSE_STAGE1 = True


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
    order, seqlens, cu_seqlens, topk_pos, tokens = route_tokens_rows(topk_ids, num_expert, rank_ep)
    # The same group-size hint the CUDA path derives, used to pick the GEMM tile.
    avg = max(1, total // num_expert_total)

    down_input = torch.empty((total, gate_up_width // 2), device=device, dtype=x.dtype)
    if _FUSE_STAGE1 and can_fuse_stage1(x, gate_up_weight, total):
        # Gather, gate/up GEMM, SwiGLU and FP8 quantization in one kernel; no bf16 intermediate.
        stage1_swiglu_async(
            x,
            gate_up_weight,
            seqlens,
            cu_seqlens,
            gate_up_scale,
            act_and_mul_scale,
            tokens,
            down_input,
            avg,
            use_bf16_mul,
        )
    else:
        # The gather is fused into the GEMM's A loads: row r of the grouped layout is x[tokens[r]].
        gate_up_output = torch.empty((total, gate_up_width), device=device, dtype=torch.bfloat16)
        group_gemm_pertensor_async(
            x,
            gate_up_weight,
            seqlens,
            cu_seqlens,
            gate_up_scale,
            avg,
            gate_up_output,
            row_indices=tokens,
        )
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
    order, seqlens, cu_seqlens, topk_pos, tokens = route_tokens_rows(topk_ids, num_expert, rank_ep)
    avg = max(1, total // num_expert_total)

    down_input = torch.empty((total, inter), device=device, dtype=x.dtype)
    down_input_scale = torch.empty((total, inter // 128), device=device, dtype=torch.float32)
    if _FUSE_STAGE1 and can_fuse_stage1_blockwise(x, gate_up_weight, total):
        # Gather (rows and x scales), gate/up GEMM, SwiGLU and the 128-block quantization in one
        # kernel; no grouped copy of the input and no bf16 intermediate.
        stage1_blockwise_async(
            x,
            x_scale,
            gate_up_weight,
            gate_up_weight_scale,
            seqlens,
            cu_seqlens,
            tokens,
            down_input,
            down_input_scale,
            avg,
        )
    else:
        gate_up_input = torch.empty((total, hidden), device=device, dtype=x.dtype)
        gather_rows_async(gate_up_input, x, order, cu_seqlens, num_expert, num_topk)
        gate_up_input_scale = torch.empty(
            (total, hidden // 128), device=device, dtype=torch.float32
        )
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
