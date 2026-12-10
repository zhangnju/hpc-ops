# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_tensor, require

from .group_gemm import group_gemm_pertensor_async
from .reformat import get_reformat_tile_size, reformat_x_scale_async


_GEMM_SCHEMA = (
    "{name}(Tensor x, Tensor weight, Tensor seqlens, Tensor cu_seqlens, Tensor y_scale, "
    "int num_seq_per_group_avg, Tensor? output, Tensor? tma_desc, Tensor? task_map_workspace) -> (Tensor)"
)

SCHEMAS = (
    _GEMM_SCHEMA.format(name="group_gemm_fp8"),
    _GEMM_SCHEMA.format(name="group_gemm_pertensor_fp8"),
    "reformat_x_scale(Tensor x_scale, Tensor seqlens, Tensor cu_seqlens, Tensor? out_x_scale, int num_seq_per_group_avg) -> (Tensor)",
)


def reformat_x_scale(x_scale, seqlens, cu_seqlens, out_x_scale, num_seq_per_group_avg):
    check_tensor(x_scale, x_scale, torch.float32, "x_scale")
    check_tensor(seqlens, x_scale, torch.int32, "seqlens")
    check_tensor(cu_seqlens, x_scale, torch.int32, "cu_seqlens")
    require(
        x_scale.ndim == 2 and x_scale.shape[1] in (16, 32, 56),
        "x_scale must have shape [M,16/32/56]",
    )
    require(
        seqlens.ndim == 1 and cu_seqlens.shape == (seqlens.numel() + 1,),
        "invalid group metadata shapes",
    )
    rows, cols = x_scale.shape
    groups = seqlens.numel()
    require(groups > 0 or rows == 0, "nonempty x_scale requires groups")
    tile = get_reformat_tile_size(num_seq_per_group_avg)
    require(
        not groups or (rows % groups == 0 and (rows // groups) % tile == 0),
        "per-group input capacity must align to the selected tile size",
    )
    output = (
        out_x_scale
        if out_x_scale is not None
        else torch.empty((cols, rows), device=x_scale.device, dtype=x_scale.dtype)
    )
    check_tensor(output, x_scale, torch.float32, "out_x_scale")
    require(output.shape == (cols, rows), "out_x_scale must have shape [N,M]")
    if rows and groups:
        reformat_x_scale_async(x_scale, output, seqlens, cu_seqlens, num_seq_per_group_avg)
    return output


def group_gemm_fp8(
    x,
    weight,
    seqlens,
    cu_seqlens,
    y_scale,
    num_seq_per_group_avg,
    output=None,
    tma_desc=None,
    task_map_workspace=None,
):
    """Per-group scaled FP8 GEMM, y[g] = bf16(x[g] @ weight[g].T * y_scale[g]).

    tma_desc and task_map_workspace are CUDA scheduling buffers; they are accepted and ignored.
    """
    require(
        x.dtype == torch.float8_e4m3fn and weight.dtype == torch.float8_e4m3fn,
        "x and weight dtype must be fp8_e4m3",
    )
    check_tensor(x, x, torch.float8_e4m3fn, "x")
    check_tensor(weight, x, torch.float8_e4m3fn, "weight")
    check_tensor(seqlens, x, torch.int32, "seqlens")
    check_tensor(cu_seqlens, x, torch.int32, "cu_seqlens")
    check_tensor(y_scale, x, torch.float32, "y_scale")
    require(x.ndim == 2 and weight.ndim == 3, "expected x [M,K] and weight [G,N,K]")
    require(seqlens.shape == (weight.shape[0],), "seqlens and weight must share the same num_group")
    require(cu_seqlens.shape == (weight.shape[0] + 1,), "cu_seqlens must have num_group + 1 entries")
    require(y_scale.shape == (weight.shape[0],), "y_scale must have one entry per group")
    require(x.shape[1] == weight.shape[2], "x and weight must share the same k")
    m, n = x.shape[0], weight.shape[1]
    if output is None:
        output = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    else:
        check_tensor(output, x, torch.bfloat16, "output")
        require(output.shape == (m, n), "output must have shape [M,N]")
    group_gemm_pertensor_async(
        x, weight, seqlens, cu_seqlens, y_scale, num_seq_per_group_avg, output
    )
    return output


# TODO(amd): blockwise FP8 grouped GEMM and the cp_async variants are not implemented yet.


def register(library):
    for schema in SCHEMAS:
        library.define(schema)
    implementations = {
        "group_gemm_fp8": group_gemm_fp8,
        "group_gemm_pertensor_fp8": group_gemm_fp8,
        "reformat_x_scale": reformat_x_scale,
    }
    for schema in SCHEMAS:
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
