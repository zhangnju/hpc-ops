# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from hpc._amd.utils.validation import check_bf16, check_tensor, require

from .entry import world_group


@triton.jit
def _add_rmsnorm_kernel(SUM, RES, W, OUT, OUT_RES, eps, HIDDEN: tl.constexpr, BLOCK: tl.constexpr):
    """out_res = sum + res and out = rmsnorm(out_res) * w, rounding to bf16 where the reference does."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    total = tl.load(SUM + row * HIDDEN + cols, mask, other=0.0)
    residual = tl.load(RES + row * HIDDEN + cols, mask, other=0.0)
    merged = (total + residual).to(tl.bfloat16)  # the residual sum is a bf16 add
    tl.store(OUT_RES + row * HIDDEN + cols, merged, mask)
    x = merged.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN + eps)
    normed = (x * inv).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(W + cols, mask, other=0.0).to(tl.float32)
    tl.store(OUT + row * HIDDEN + cols, (normed * weight).to(tl.bfloat16), mask)


def _add_rmsnorm(total, residual, weight, eps, out, out_residual):
    rows, hidden = total.shape
    if not rows:
        return
    block = triton.next_power_of_2(hidden)
    with torch.cuda.device(total.device):
        _add_rmsnorm_kernel[(rows,)](
            total,
            residual,
            weight,
            out,
            out_residual,
            float(eps),
            hidden,
            block,
            num_warps=4 if block <= 4096 else 8,
        )


def _full_buffer(slice_view, world_size, rank):
    """The whole symmetric buffer a [rows, H] slice (this rank's share) was cut from."""
    rows, hidden = slice_view.shape
    require(
        slice_view.storage_offset() == rank * rows * hidden,
        "the slice must be this rank's share of the buffer (rank * N / world_size rows)",
    )
    full = torch.empty(0, dtype=slice_view.dtype, device=slice_view.device)
    return full.set_(slice_view.untyped_storage(), 0, (rows * world_size, hidden))


def fuse_allreduce_rmsnorm_high_throughput(
    input,
    mc_input,
    in_residual,
    weight,
    signal,
    rank,
    world_size,
    num_max_blocks,
    rms_norm_eps,
    output,
    mc_output,
    out_residual,
):
    """Reduce-scatter of the symmetric input buffer, residual add + RMSNorm on this rank's rows,
    then all-gather of the normalised rows into every rank's output buffer.

    input / output are this rank's share (rows [rank*N/world, (rank+1)*N/world)) of full symmetric
    buffers; out_residual receives only this rank's rows. The multicast views, the signal table and
    num_max_blocks belong to the CUDA kernel and are unused: the collectives run on RCCL.
    """
    for name, tensor in (
        ("input", input),
        ("in_residual", in_residual),
        ("output", output),
        ("out_residual", out_residual),
    ):
        check_bf16(tensor, input, name)
    check_bf16(weight, input, "weight")
    require(
        input.ndim == 2 and input.shape == in_residual.shape == output.shape == out_residual.shape,
        "input, residual and outputs must share the [rows, hidden] shape",
    )
    require(
        weight.numel() == input.shape[1] and input.is_contiguous(),
        "weight must be [hidden]; the input slice must be contiguous",
    )
    group = world_group(rank, world_size)
    full_in = _full_buffer(input, world_size, rank)
    full_out = _full_buffer(output, world_size, rank)
    reduced = torch.empty_like(input)
    dist.reduce_scatter_tensor(reduced, full_in, group=group)
    normed = torch.empty_like(input)
    _add_rmsnorm(reduced, in_residual, weight, rms_norm_eps, normed, out_residual)
    dist.all_gather_into_tensor(full_out, normed, group=group)


def fuse_allreduce_rmsnorm_low_latency(
    input_x,
    multicast_x,
    data_buffer_ptrs,
    multinode_x,
    buffer_flags,
    world_size,
    rank,
    rmsnorm_fusion,
    launch_with_pdl,
    use_two_shot,
    output_x,
    residual_out,
    residual_in,
    weight_gamma,
    rms_norm_eps,
):
    """allreduce(input_x) + residual_in, then RMSNorm; every rank gets the full result.

    The Lamport workspace, its flags and the multicast view are the CUDA kernel's machinery and are
    left untouched; the reduction runs on RCCL.
    """
    for name, tensor in (
        ("input_x", input_x),
        ("residual_in", residual_in),
        ("output_x", output_x),
        ("residual_out", residual_out),
    ):
        check_bf16(tensor, input_x, name)
    check_bf16(weight_gamma, input_x, "weight_gamma")
    require(rmsnorm_fusion, "only the RMSNorm-fused variant is supported")
    require(
        input_x.ndim == 2
        and input_x.shape == residual_in.shape == output_x.shape == residual_out.shape,
        "tensors must share the [rows, hidden] shape",
    )
    require(weight_gamma.numel() == input_x.shape[1], "weight_gamma must be [hidden]")
    group = world_group(rank, world_size)
    total = input_x.contiguous().clone()  # the CUDA op leaves input_x alone, so reduce a copy
    dist.all_reduce(total, group=group)
    out, out_res = output_x, residual_out
    if not out.is_contiguous() or not out_res.is_contiguous():
        raise RuntimeError("output_x and residual_out must be contiguous")
    _add_rmsnorm(total, residual_in.contiguous(), weight_gamma, rms_norm_eps, out, out_res)


SCHEMAS = (
    "fuse_allreduce_rmsnorm_high_throughput(Tensor input, Tensor mc_input, Tensor in_residual, Tensor weight, Tensor signal, int rank, int world_size, int num_max_blocks, float rms_norm_eps, Tensor output, Tensor mc_output, Tensor out_residual) -> ()",
    "fuse_allreduce_rmsnorm_low_latency(Tensor input_x, Tensor multicast_x, Tensor data_buffer_ptrs, Tensor! multinode_x, Tensor buffer_flags, int world_size, int rank, bool rmsnorm_fusion, bool launch_with_pdl, bool use_two_shot, Tensor! output_x, Tensor! residual_out, Tensor residual_in, Tensor weight_gamma, float rms_norm_eps) -> ()",
)


def register(library):
    implementations = {
        "fuse_allreduce_rmsnorm_high_throughput": fuse_allreduce_rmsnorm_high_throughput,
        "fuse_allreduce_rmsnorm_low_latency": fuse_allreduce_rmsnorm_low_latency,
    }
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
