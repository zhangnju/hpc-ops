# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.


import torch

from hpc._amd.utils.validation import check_tensor, require

from .blockwise_ue8m0 import group_gemm_blockwise_ue8m0_async
from .group_gemm import group_gemm_blockwise_async, group_gemm_pertensor_async
from .reformat import get_reformat_tile_size, reformat_x_scale_async

_GEMM_SCHEMA = (
    "{name}(Tensor x, Tensor weight, Tensor seqlens, Tensor cu_seqlens, Tensor y_scale, "
    "int num_seq_per_group_avg, Tensor? output, Tensor? tma_desc, Tensor? task_map_workspace) -> (Tensor)"
)

SCHEMAS = (
    _GEMM_SCHEMA.format(name="group_gemm_fp8"),
    _GEMM_SCHEMA.format(name="group_gemm_pertensor_fp8"),
    "group_gemm_blockwise_fp8(Tensor x, Tensor weight, Tensor seqlens, Tensor cu_seqlens, "
    "Tensor xscale, Tensor wscale, int num_seq_per_group_avg, Tensor? output, "
    "Tensor? tma_desc, Tensor? task_map_workspace) -> (Tensor)",
    "group_gemm_fp8_cp_async(Tensor x, Tensor weight, Tensor y_scale, Tensor seqlens, Tensor cu_seqlens, Tensor tiles, Tensor cu_tiles, bool use_task_map=False) -> (Tensor)",
    "group_gemm_fp8_scatter_cp_async(Tensor x, Tensor weight, Tensor y_scale, Tensor row_indices, Tensor seqlens, Tensor cu_seqlens, Tensor tiles, Tensor cu_tiles, bool use_task_map=False) -> (Tensor)",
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
    require(
        cu_seqlens.shape == (weight.shape[0] + 1,), "cu_seqlens must have num_group + 1 entries"
    )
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


def group_gemm_blockwise_fp8(
    x,
    weight,
    seqlens,
    cu_seqlens,
    xscale,
    wscale,
    num_seq_per_group_avg,
    output=None,
    tma_desc=None,
    task_map_workspace=None,
):
    """Blockwise-scaled FP8 GEMM: scales are per 128 of K, x per token and weight per 128x128 tile.

    xscale is [K/128, M_pad] with each group starting at the running sum of its length aligned to
    the reformat_x_scale tile (see hpc.reformat_x_scale); wscale is [G, N/128, pad4(K/128)].
    """
    check_tensor(x, x, torch.float8_e4m3fn, "x")
    check_tensor(weight, x, torch.float8_e4m3fn, "weight")
    check_tensor(seqlens, x, torch.int32, "seqlens")
    check_tensor(cu_seqlens, x, torch.int32, "cu_seqlens")
    check_tensor(xscale, x, torch.float32, "xscale")
    check_tensor(wscale, x, torch.float32, "wscale")
    require(x.ndim == 2 and weight.ndim == 3, "expected x [M,K] and weight [G,N,K]")
    groups, n, k = weight.shape
    require(seqlens.shape == (groups,), "seqlens and weight must share the same num_group")
    require(cu_seqlens.shape == (groups + 1,), "cu_seqlens must have num_group + 1 entries")
    require(x.shape[1] == k, "x and weight must share the same k")
    require(k % 128 == 0 and n % 128 == 0, "k and n must be multiples of 128")
    require(
        xscale.ndim == 2 and xscale.shape[0] == k // 128 and xscale.shape[1] >= x.shape[0],
        "xscale must have shape [K/128, M_pad] with M_pad >= M",
    )
    require(
        wscale.shape == (groups, n // 128, (k // 128 + 3) // 4 * 4),
        "wscale must have shape [G, N/128, pad4(K/128)]",
    )
    m = x.shape[0]
    if output is None:
        output = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    else:
        check_tensor(output, x, torch.bfloat16, "output")
        require(output.shape == (m, n), "output must have shape [M,N]")
    scale_tile = get_reformat_tile_size(num_seq_per_group_avg)
    # UE8M0 path. When every x and w scale is a positive power of two the scaled MFMA applies them
    # (about 1.16-1.18x faster than the generic kernel on large groups: G=1 4096x7168 m=8192 2525 vs
    # 2169 TFLOPS, G=32 m=1024 2299 vs 1943; same results up to accumulation order). The scales are
    # checked on the device, so nothing is synchronised and CUDA graphs work: the UE8M0 launch returns
    # the check's flag, and the generic launch below is gated on it (each of the two exits at once
    # unless the flag selects it). None means the UE8M0 kernel is not the right tool for this problem
    # (small, latency bound, or too little work to pay for the check) and nothing was launched.
    gate = group_gemm_blockwise_ue8m0_async(
        x,
        weight,
        seqlens,
        cu_seqlens,
        xscale,
        wscale,
        num_seq_per_group_avg,
        scale_tile,
        output,
    )
    group_gemm_blockwise_async(
        x,
        weight,
        seqlens,
        cu_seqlens,
        xscale,
        wscale,
        num_seq_per_group_avg,
        scale_tile,
        output,
        gate=gate,
    )
    return output


def _check_cp_async(x, weight, y_scale, seqlens, cu_seqlens, rows):
    check_tensor(x, x, torch.float8_e4m3fn, "x")
    check_tensor(weight, x, torch.float8_e4m3fn, "weight")
    check_tensor(y_scale, x, torch.float32, "y_scale")
    check_tensor(seqlens, x, torch.int32, "seqlens")
    check_tensor(cu_seqlens, x, torch.int32, "cu_seqlens")
    require(x.ndim == 2 and weight.ndim == 3, "expected x [M,K] and weight [G,N,K]")
    groups = weight.shape[0]
    require(seqlens.shape == (groups,), "seqlens and weight must share the same num_group")
    require(cu_seqlens.shape == (groups + 1,), "cu_seqlens must have num_group + 1 entries")
    require(y_scale.shape == (groups,), "y_scale must have one entry per group")
    require(x.shape[1] == weight.shape[2], "x and weight must share the same k")
    return torch.empty((rows, weight.shape[1]), device=x.device, dtype=torch.bfloat16)


def group_gemm_fp8_cp_async(
    x, weight, y_scale, seqlens, cu_seqlens, tiles, cu_tiles, use_task_map=False
):
    """Per-group scaled FP8 GEMM on compact rows. tiles, cu_tiles and use_task_map describe the
    CUDA kernel's tile schedule; the Triton kernel derives its own and ignores them."""
    output = _check_cp_async(x, weight, y_scale, seqlens, cu_seqlens, x.shape[0])
    avg = max(1, x.shape[0] // max(1, weight.shape[0]))
    group_gemm_pertensor_async(x, weight, seqlens, cu_seqlens, y_scale, avg, output)
    return output


def group_gemm_fp8_scatter_cp_async(
    x, weight, y_scale, row_indices, seqlens, cu_seqlens, tiles, cu_tiles, use_task_map=False
):
    """As group_gemm_fp8_cp_async, but row r of the compact layout is x[row_indices[r]]; the
    output stays in compact order."""
    check_tensor(row_indices, x, torch.int32, "row_indices")
    require(row_indices.ndim == 1, "row_indices must be 1-D")
    output = _check_cp_async(x, weight, y_scale, seqlens, cu_seqlens, row_indices.numel())
    avg = max(1, row_indices.numel() // max(1, weight.shape[0]))
    group_gemm_pertensor_async(
        x, weight, seqlens, cu_seqlens, y_scale, avg, output, row_indices=row_indices
    )
    return output


def register(library):
    for schema in SCHEMAS:
        library.define(schema)
    implementations = {
        "group_gemm_fp8": group_gemm_fp8,
        "group_gemm_pertensor_fp8": group_gemm_fp8,
        "group_gemm_blockwise_fp8": group_gemm_blockwise_fp8,
        "group_gemm_fp8_cp_async": group_gemm_fp8_cp_async,
        "group_gemm_fp8_scatter_cp_async": group_gemm_fp8_scatter_cp_async,
        "reformat_x_scale": reformat_x_scale,
    }
    for schema in SCHEMAS:
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
