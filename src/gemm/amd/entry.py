# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_bf16, check_tensor, require

from .gemm import gated_mla_gemm_async, gemm_bf16xfp32_async


SCHEMAS = (
    "gemm_bf16xfp32(Tensor x, Tensor w_high, Tensor w_low, float scale, bool use_fp32_output, bool use_splitk, Tensor? split_flag) -> (Tensor)",
    "gated_mla_gemm(Tensor x, Tensor w, Tensor x2) -> Tensor",
)


def gemm_bf16xfp32(x, w_high, w_low, scale, use_fp32_output, use_splitk, split_flag=None):
    """x @ (w_high + scale * w_low).T: an fp32-weight GEMM from two bf16 products.

    use_splitk and split_flag are the CUDA kernel's scheduling controls and are accepted without
    effect: the split of K is chosen from the shape, reduced in a fixed order, and split_flag is
    left untouched.
    """
    check_bf16(x, x, "x")
    check_bf16(w_high, x, "w_high")
    check_bf16(w_low, x, "w_low")
    require(
        x.ndim == 2 and w_high.ndim == 2 and w_high.shape == w_low.shape,
        "expected x [m,k] and w_high/w_low [n,k]",
    )
    require(x.shape[1] == w_high.shape[1], "x and the weights must share k")
    m, n = x.shape[0], w_high.shape[0]
    out = torch.empty(
        (m, n), device=x.device, dtype=torch.float32 if use_fp32_output else torch.bfloat16
    )
    gemm_bf16xfp32_async(x, w_high, w_low, scale, bool(use_fp32_output), out)
    return out


def gated_mla_gemm(x, w, x2):
    """y = x2 * sigmoid(x @ w.T) in bfloat16, returned as a new tensor."""
    check_bf16(x, x, "x")
    check_bf16(w, x, "w")
    check_bf16(x2, x, "x2")
    require(x.ndim == 2 and w.ndim == 2 and x2.ndim == 2, "expected x [m,k], w [n,k] and x2 [m,n]")
    require(x.shape[1] == w.shape[1], "x and w must share k")
    require(x2.shape == (x.shape[0], w.shape[0]), "x2 must be [m, n]")
    out = torch.empty_like(x2)
    gated_mla_gemm_async(x, w, x2, out)
    return out


def register(library):
    implementations = {"gemm_bf16xfp32": gemm_bf16xfp32, "gated_mla_gemm": gated_mla_gemm}
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
