# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_tensor, require

from .norm import rmsnorm_with_scale_async


SCHEMAS = (
    "fused_rmsnorm_with_scale(Tensor input, Tensor weight, Tensor scale, float eps, bool is_moe) "
    "-> (Tensor, Tensor, Tensor)",
)


def fused_rmsnorm_with_scale(input, weight, scale, eps, is_moe):
    """RMSNorm followed by FP8 quantization (division by scale[0]); see hpc.normalization.

    Returns (fp8 result, fp32 norm, fp8 result with scale[1]). The last two exist only for MoE; the
    CUDA op allocates them either way and the Python wrapper drops them, so here they are empty
    tensors when is_moe is false.
    """
    check_tensor(input, input, torch.bfloat16, "input")
    check_tensor(weight, input, torch.bfloat16, "weight")
    check_tensor(scale, input, torch.float32, "scale")
    require(input.ndim == 2, "input must be [batch, hidden]")
    rows, hidden = input.shape
    require(weight.numel() == hidden, "weight must have one element per hidden unit")
    require(scale.numel() == (2 if is_moe else 1), "scale must hold 2 values for MoE, else 1")
    out = torch.empty((rows, hidden), device=input.device, dtype=torch.float8_e4m3fn)
    if is_moe:
        out_fp32 = torch.empty((rows, hidden), device=input.device, dtype=torch.float32)
        out2 = torch.empty((rows, hidden), device=input.device, dtype=torch.float8_e4m3fn)
    else:
        out_fp32 = out2 = torch.empty(0, device=input.device, dtype=torch.float32)
        out2 = torch.empty(0, device=input.device, dtype=torch.float8_e4m3fn)
    rmsnorm_with_scale_async(input, weight, scale, float(eps), bool(is_moe), out, out_fp32, out2)
    return out, out_fp32, out2


def register(library):
    implementations = {"fused_rmsnorm_with_scale": fused_rmsnorm_with_scale}
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
