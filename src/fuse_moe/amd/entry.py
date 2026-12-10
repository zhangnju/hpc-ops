# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_bf16, check_tensor, require

from hpc._amd.group_gemm.reformat import get_reformat_tile_size

from .fuse_moe import fuse_moe_blockwise_async, fuse_moe_pertensor_async
from .gather import gather_rows_async, route_tokens
from .reduce import reduce_async


_FUSE_MOE_SCHEMA = (
    "{name}(Tensor x, Tensor gate_up_weight, Tensor down_weight, Tensor gate_up_scale, "
    "Tensor down_scale, Tensor act_and_mul_scale, Tensor topk_ids, Tensor topk_scale, "
    "Tensor ? shared_output, int rank_ep, int num_expert_total, bool use_bf16_mul, "
    "Tensor ? output) -> (Tensor)"
)

_FUSE_MOE_BLOCKWISE_SCHEMA = (
    "{name}(Tensor x, Tensor x_scale, Tensor gate_up_weight, Tensor gate_up_weight_scale, "
    "Tensor down_weight, Tensor down_weight_scale, Tensor topk_ids, Tensor topk_scale, "
    "Tensor ? shared_output, int rank_ep, int num_expert_total, Tensor ? output) -> (Tensor)"
)

SCHEMAS = (
    "reduce(Tensor x, Tensor topk_pos, Tensor topk_scale, Tensor ? shared_output) -> (Tensor)",
    "count_and_gather(Tensor x, Tensor topk_ids, int num_expert, int rank_ep, int "
    "intermediate_size, int num_seq_per_group_avg) -> (Tensor, Tensor, Tensor, Tensor, Tensor, "
    "Tensor, Tensor, Tensor, Tensor)",
    _FUSE_MOE_SCHEMA.format(name="fuse_moe"),
    _FUSE_MOE_SCHEMA.format(name="fuse_moe_pertensor_fp8"),
    _FUSE_MOE_BLOCKWISE_SCHEMA.format(name="fuse_moe_blockwise"),
    _FUSE_MOE_BLOCKWISE_SCHEMA.format(name="fuse_moe_blockwise_fp8"),
)


def reduce(x, topk_pos, topk_scale, shared_output=None):
    check_bf16(x, x, "x")
    check_tensor(topk_pos, x, torch.int32, "topk_pos")
    check_tensor(topk_scale, x, torch.float32, "topk_scale")
    require(
        x.ndim == 2 and topk_pos.ndim == 2 and topk_scale.shape == topk_pos.shape,
        "expected x [tokens,D], topk_pos and topk_scale [N,K]",
    )
    rows, topk = topk_pos.shape
    hidden = x.shape[1]
    require(topk <= 128, "num_topk must be <= 128")
    if shared_output is not None:
        check_bf16(shared_output, x, "shared_output")
        require(shared_output.shape == (rows, hidden), "shared_output must have shape [N,D]")
    y = torch.empty((rows, hidden), device=x.device, dtype=x.dtype)
    reduce_async(x, topk_pos, topk_scale, shared_output, y)
    return y


def count_and_gather(
    x, topk_ids, num_expert, rank_ep, intermediate_size, num_seq_per_group_avg
):
    """Group the tokens routed to this rank's experts; see hpc.count_and_gather.

    The TMA descriptor buffers are CUDA-only and come back empty, the tile tables follow the
    grouped GEMM's tile choice.
    """
    check_tensor(topk_ids, topk_ids, torch.int32, "topk_ids")
    require(x.is_cuda and x.is_contiguous(), "x must be a contiguous CUDA tensor")
    require(x.ndim == 2 and topk_ids.ndim == 2, "expected x [N,D] and topk_ids [N,topk]")
    require(x.shape[0] == topk_ids.shape[0], "x and topk_ids must share the same num_seq")
    require(num_expert > 0, "num_expert must be positive")
    num_seq, hidden = x.shape
    num_topk = topk_ids.shape[1]
    total = num_seq * num_topk
    device = x.device
    order, seqlens, cu_seqlens, topk_pos = route_tokens(topk_ids, num_expert, rank_ep)
    gate_up_input = torch.empty((total, hidden), device=device, dtype=x.dtype)
    gather_rows_async(gate_up_input, x, order, cu_seqlens, num_expert, num_topk)
    gate_up_output = torch.empty((total, intermediate_size), device=device, dtype=torch.bfloat16)
    tile = get_reformat_tile_size(num_seq_per_group_avg)
    tiles = (seqlens + tile - 1) // tile
    cu_tiles = torch.zeros(num_expert + 1, device=device, dtype=torch.int32)
    torch.cumsum(tiles, 0, out=cu_tiles[1:])
    tmas = torch.empty((num_expert * 2, 128), device=device, dtype=torch.int8)
    return (
        gate_up_input,
        gate_up_output,
        topk_pos,
        seqlens,
        cu_seqlens,
        tiles.to(torch.int32),
        cu_tiles,
        tmas,
        torch.empty_like(tmas),
    )


def fuse_moe(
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
    output=None,
):
    """Routed FP8 MoE FFN with per-tensor scales (see hpc.fuse_moe)."""
    fp8 = torch.float8_e4m3fn
    require(
        x.dtype == fp8 and gate_up_weight.dtype == fp8 and down_weight.dtype == fp8,
        "x, gate_up_weight and down_weight dtype must be fp8_e4m3",
    )
    check_tensor(x, x, fp8, "x")
    check_tensor(gate_up_weight, x, fp8, "gate_up_weight")
    check_tensor(down_weight, x, fp8, "down_weight")
    check_tensor(topk_ids, x, torch.int32, "topk_ids")
    check_tensor(topk_scale, x, torch.float32, "topk_scale")
    check_tensor(gate_up_scale, x, torch.float32, "gate_up_scale")
    check_tensor(down_scale, x, torch.float32, "down_scale")
    check_tensor(act_and_mul_scale, x, torch.float32, "act_and_mul_scale")
    require(x.ndim == 2 and topk_ids.ndim == 2, "expected x [N,D] and topk_ids [N,topk]")
    require(
        topk_ids.shape == topk_scale.shape and x.shape[0] == topk_ids.shape[0],
        "x, topk_ids and topk_scale must share num_seq (and topk_ids/topk_scale num_topk)",
    )
    require(gate_up_weight.ndim == 3 and down_weight.ndim == 3, "weights must be 3-D")
    require(x.shape[1] == gate_up_weight.shape[2], "x and gate_up_weight must share the same k")
    require(
        gate_up_weight.shape[0] == down_weight.shape[0],
        "gate_up_weight and down_weight must share the same num_expert",
    )
    require(num_expert_total > 0, "num_expert_total must be positive")
    num_seq, hidden = x.shape
    num_expert = gate_up_weight.shape[0]
    gate_up_width = gate_up_weight.shape[1]
    require(topk_ids.shape[1] <= 128, "num_topk must be <= 128")
    require(num_expert <= 512, "num_expert_local must be <= 512")
    require(gate_up_width % 128 == 0, "gate_up_weight.size(1) must be a multiple of 128")
    require(hidden % 64 == 0, "hidden_size must be a multiple of 64")
    require(
        down_weight.shape == (num_expert, hidden, gate_up_width // 2),
        "down_weight must have shape [E, hidden, intermediate]",
    )
    for name, tensor, count in (
        ("gate_up_scale", gate_up_scale, num_expert),
        ("down_scale", down_scale, num_expert),
        ("act_and_mul_scale", act_and_mul_scale, 1),
    ):
        require(tensor.numel() == count, f"{name} must have {count} element(s)")
    if shared_output is not None:
        check_bf16(shared_output, x, "shared_output")
        require(shared_output.shape == (num_seq, hidden), "shared_output shape must match x")
    if output is None:
        output = torch.empty((num_seq, hidden), device=x.device, dtype=torch.bfloat16)
    else:
        check_bf16(output, x, "output")
        require(output.shape == (num_seq, hidden), "output shape must be [num_seq, hidden_size]")
    if num_seq:
        fuse_moe_pertensor_async(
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
            output,
        )
    return output


def fuse_moe_blockwise(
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
    output=None,
):
    """Routed FP8 MoE FFN with blockwise scales (see hpc.fuse_moe_blockwise)."""
    fp8 = torch.float8_e4m3fn
    require(
        x.dtype == fp8 and gate_up_weight.dtype == fp8 and down_weight.dtype == fp8,
        "x, gate_up_weight and down_weight dtype must be fp8_e4m3",
    )
    check_tensor(x, x, fp8, "x")
    check_tensor(gate_up_weight, x, fp8, "gate_up_weight")
    check_tensor(down_weight, x, fp8, "down_weight")
    check_tensor(topk_ids, x, torch.int32, "topk_ids")
    check_tensor(topk_scale, x, torch.float32, "topk_scale")
    check_tensor(x_scale, x, torch.float32, "x_scale")
    check_tensor(gate_up_weight_scale, x, torch.float32, "gate_up_weight_scale")
    check_tensor(down_weight_scale, x, torch.float32, "down_weight_scale")
    require(x.ndim == 2 and topk_ids.ndim == 2, "expected x [N,D] and topk_ids [N,topk]")
    require(
        topk_ids.shape == topk_scale.shape and x.shape[0] == topk_ids.shape[0],
        "x, topk_ids and topk_scale must share num_seq (and topk_ids/topk_scale num_topk)",
    )
    require(gate_up_weight.ndim == 3 and down_weight.ndim == 3, "weights must be 3-D")
    num_seq, hidden = x.shape
    num_expert, gate_up_width, _ = gate_up_weight.shape
    require(x.shape[1] == gate_up_weight.shape[2], "x and weight must share the same k")
    require(down_weight.shape[0] == num_expert, "weights must share the same num_expert")
    require(num_expert_total > 0, "num_expert_total must be positive")
    require(topk_ids.shape[1] <= 128, "num_topk must be <= 128")
    require(num_expert <= 512, "num_expert_local must be <= 512")
    require(hidden % 128 == 0 and gate_up_width % 256 == 0, "sizes must be multiples of 128")
    inter = gate_up_width // 2
    require(down_weight.shape == (num_expert, hidden, inter), "down_weight must be [E, D, I]")
    require(x_scale.shape == (num_seq, hidden // 128), "x_scale must be per 128 blockwise quant")
    pad = lambda k: (k // 128 + 3) // 4 * 4  # noqa: E731
    require(
        gate_up_weight_scale.shape == (num_expert, gate_up_width // 128, pad(hidden)),
        "gate_up_weight_scale must be [E, 2I/128, pad4(D/128)]",
    )
    require(
        down_weight_scale.shape == (num_expert, hidden // 128, pad(inter)),
        "down_weight_scale must be [E, D/128, pad4(I/128)]",
    )
    if shared_output is not None:
        check_bf16(shared_output, x, "shared_output")
        require(shared_output.shape == (num_seq, hidden), "shared_output shape must match x")
    if output is None:
        output = torch.empty((num_seq, hidden), device=x.device, dtype=torch.bfloat16)
    else:
        check_bf16(output, x, "output")
        require(output.shape == (num_seq, hidden), "output shape must be [num_seq, hidden_size]")
    if num_seq:
        fuse_moe_blockwise_async(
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
            output,
        )
    return output


def register(library):
    implementations = {
        "reduce": reduce,
        "count_and_gather": count_and_gather,
        "fuse_moe": fuse_moe,
        "fuse_moe_pertensor_fp8": fuse_moe,
        "fuse_moe_blockwise": fuse_moe_blockwise,
        "fuse_moe_blockwise_fp8": fuse_moe_blockwise,
    }
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")


# TODO(amd): the MXFP8 fused MoE entry is not implemented yet.
