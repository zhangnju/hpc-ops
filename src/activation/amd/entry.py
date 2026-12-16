# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_tensor, require

from .act import (
    act_mul_and_quant_async,
    masked_act_mul_and_blockwise_quant_async,
    masked_act_mul_and_quant_async,
    scaled_fp8_quant_async,
)


SCHEMAS = (
    "act_mul_and_quant(Tensor input, Tensor scale, bool use_bf16_mul, Tensor? output) -> (Tensor)",
    "masked_act_mul_and_quant(Tensor input, Tensor scale, Tensor num_per_expert, Tensor? output) -> (Tensor)",
    "masked_act_mul_and_blockwise_quant(Tensor input, Tensor num_per_expert, Tensor? output, Tensor? output_scale) -> (Tensor output, Tensor output_scale)",
    "scaled_fp8_quant(Tensor input, Tensor? scale, Tensor? output) -> (Tensor, Tensor)",
)


def _gate_up(input):
    check_tensor(input, input, torch.bfloat16, "input")
    require(input.ndim == 2 and input.shape[1] % 2 == 0, "input must be [rows, 2*D]")
    return input.shape[0], input.shape[1] // 2


def _output(output, input, shape):
    if output is None:
        return torch.empty(shape, device=input.device, dtype=torch.float8_e4m3fn)
    check_tensor(output, input, torch.float8_e4m3fn, "output")
    require(tuple(output.shape) == tuple(shape), "output has the wrong shape")
    return output


def act_mul_and_quant(input, scale, use_bf16_mul, output=None):
    rows, inter = _gate_up(input)
    check_tensor(scale, input, torch.float32, "scale")
    require(scale.numel() == 1, "scale must contain one element")
    out = _output(output, input, (rows, inter))
    act_mul_and_quant_async(out, input, scale, use_bf16_mul)
    return out


def masked_act_mul_and_quant(input, scale, num_per_expert, output=None):
    rows, inter = _gate_up(input)
    check_tensor(scale, input, torch.float32, "scale")
    check_tensor(num_per_expert, input, torch.int32, "num_per_expert")
    require(scale.numel() == 1, "scale must contain one element")
    require(
        num_per_expert.ndim == 1
        and num_per_expert.numel() > 0
        and rows % num_per_expert.numel() == 0,
        "rows must be num_expert * capacity",
    )
    out = _output(output, input, (rows, inter))
    masked_act_mul_and_quant_async(out, input, scale, num_per_expert)
    return out


def masked_act_mul_and_blockwise_quant(input, num_per_expert, output=None, output_scale=None):
    rows, inter = _gate_up(input)
    check_tensor(num_per_expert, input, torch.int32, "num_per_expert")
    require(inter % 128 == 0, "intermediate size must be a multiple of 128")
    require(
        num_per_expert.ndim == 1
        and num_per_expert.numel() > 0
        and rows % num_per_expert.numel() == 0,
        "rows must be num_expert * capacity",
    )
    out = _output(output, input, (rows, inter))
    if output_scale is None:
        output_scale = torch.empty((rows, inter // 128), device=input.device, dtype=torch.float32)
    else:
        check_tensor(output_scale, input, torch.float32, "output_scale")
        require(output_scale.shape == (rows, inter // 128), "output_scale has the wrong shape")
    masked_act_mul_and_blockwise_quant_async(out, output_scale, input, num_per_expert)
    return out, output_scale


def scaled_fp8_quant(input, scale=None, output=None):
    require(
        input.dtype in (torch.float32, torch.float16, torch.bfloat16),
        "input must be float32, float16 or bfloat16",
    )
    require(input.is_cuda and input.is_contiguous() and input.numel() > 0, "invalid input")
    require(scale is not None, "scale is required for scaled_fp8_quant")
    check_tensor(scale, input, torch.float32, "scale")
    require(scale.numel() == 1, "scale must contain one element")
    out = _output(output, input, input.shape)
    scaled_fp8_quant_async(out, input, scale)
    return out, scale


def register(library):
    implementations = {
        "act_mul_and_quant": act_mul_and_quant,
        "masked_act_mul_and_quant": masked_act_mul_and_quant,
        "masked_act_mul_and_blockwise_quant": masked_act_mul_and_blockwise_quant,
        "scaled_fp8_quant": scaled_fp8_quant,
    }
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
