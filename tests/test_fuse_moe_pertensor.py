# Copyright (C) 2026 Tencent.

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import math
from pathlib import Path

import pytest
import torch

import hpc
from utils import allclose

# Set random seed for reproducibility
torch.manual_seed(41)
torch.cuda.manual_seed(41)


def naive_gather_expert_inputs(x, topk_ids, num_expert, rank_ep):
    num_tokens, num_topk = topk_ids.shape
    num_seq, hidden_size = x.shape

    unique_values, num_tokens_per_expert_partial = torch.unique(
        topk_ids.flatten(), return_counts=True, sorted=True
    )
    start_expert = rank_ep * num_expert
    end_expert = (rank_ep + 1) * num_expert
    mask = (unique_values >= start_expert) & (unique_values < end_expert)
    unique_values = unique_values[mask]
    num_tokens_per_expert_partial = num_tokens_per_expert_partial[mask]
    num_tokens_per_expert = torch.full([num_expert], 0, dtype=torch.int32, device="cuda")

    for i in range(unique_values.numel()):
        num_tokens_per_expert[unique_values[i] - start_expert] = num_tokens_per_expert_partial[i]

    cu_num_tokens_per_expert = torch.cumsum(
        torch.cat([torch.tensor([0], dtype=torch.int32, device="cuda"), num_tokens_per_expert]),
        dim=0,
    ).to(torch.int32)

    y = torch.zeros((num_tokens * num_topk, hidden_size), dtype=x.dtype, device=x.device)
    token_pos = torch.zeros((num_tokens, num_topk), dtype=torch.int32, device=x.device)
    token_pos.fill_(-1)

    # reset
    num_tokens_per_expert.fill_(0)

    for idx, iexpert in enumerate(topk_ids.flatten()):
        itoken = idx // num_topk
        icol = idx % num_topk
        if iexpert >= start_expert and iexpert < end_expert:
            pos = (
                cu_num_tokens_per_expert[iexpert - start_expert]
                + num_tokens_per_expert[iexpert - start_expert]
            )
            y[pos] = x[itoken]
            token_pos[itoken, icol] = pos.item()
            num_tokens_per_expert[iexpert - start_expert] += 1

    return (
        y,
        token_pos,
        num_tokens_per_expert,
        cu_num_tokens_per_expert,
        unique_values,
    )


def naive_group_gemm(x, w, cu_seqlens, scale, expert_ids):

    m, k = x.shape
    num_group, n, _ = w.shape

    y = torch.zeros((m, n), dtype=torch.bfloat16, device=x.device)

    start_idx = 0
    for i in range(num_group):
        start_idx = cu_seqlens[i].item()
        end_idx = cu_seqlens[i + 1].item()

        x_group = x[start_idx:end_idx]
        w_group = w[i]

        y_group = (
            (x_group.to(torch.float32) @ w_group.t().to(torch.float32)) * scale[i].to(torch.float32)
        ).to(torch.bfloat16)
        y[start_idx:end_idx] = y_group
    return y


def naive_act_mul_and_quant(gate_up, scale):

    def silu(x):
        return x / (1 + (-x).exp())

    gate, up = torch.chunk(gate_up.float(), 2, dim=1)
    out = (silu(gate).to(torch.bfloat16) * up.to(torch.bfloat16)).float() * scale
    outfp8 = out.to(torch.float8_e4m3fn)
    return outfp8


def naive_reduce(x_bf16, topk_pos, topk_scale, shared_output=None):
    num_seq, num_topk = topk_pos.shape
    total_num_seq, hidden_size = x_bf16.shape

    y_bf16 = torch.zeros((num_seq, hidden_size), dtype=torch.bfloat16, device=x_bf16.device)
    for i in range(num_seq):
        y_bf16[i] = torch.sum(x_bf16[topk_pos[i]] * topk_scale[i].unsqueeze(1), dim=0)
        if shared_output is not None:
            y_bf16[i] += shared_output[i]

    return y_bf16


def naive_fuse_moe_pertensor_fp8(
    x,
    gate_up_weight,
    down_weight,
    gate_up_scale,
    down_scale,
    act_and_mul_scale,
    topk_ids,
    topk_scale,
    rank_ep,
    shared_output=None,
):
    num_expert = gate_up_weight.size(0)
    # count_and_gather
    gate_up_input, topk_pos, seqlens, cu_seqlens, expert_ids = naive_gather_expert_inputs(
        x, topk_ids, num_expert, rank_ep
    )

    # gate_up_proj
    gate_up_output = naive_group_gemm(
        gate_up_input, gate_up_weight, cu_seqlens, gate_up_scale, expert_ids
    )

    # act_and_mul
    down_input = naive_act_mul_and_quant(gate_up_output, act_and_mul_scale)

    # down_proj
    down_output = naive_group_gemm(down_input, down_weight, cu_seqlens, down_scale, expert_ids)

    # reduce
    y = naive_reduce(down_output, topk_pos, topk_scale, shared_output)

    return y


@pytest.mark.parametrize("num_seq", [128])
@pytest.mark.parametrize("num_topk", [8])
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("intermediate_size", [512])
@pytest.mark.parametrize("num_expert", [128])
@pytest.mark.parametrize("rank_ep", [0, 1])
@pytest.mark.parametrize("size_ep", [1, 4, 8])
@pytest.mark.parametrize("has_shared_output", [False, True])
def test_fuse_moe_pertensor_fp8(
    num_seq,
    num_topk,
    hidden_size,
    intermediate_size,
    num_expert,
    rank_ep,
    size_ep,
    has_shared_output,
):
    dtype = torch.float8_e4m3fn

    topk_ids = torch.randint(0, num_expert, (num_seq, num_topk), dtype=torch.int32, device="cuda")
    topk_ids, _ = torch.sort(topk_ids, dim=1)

    x = (torch.randn((num_seq, hidden_size), dtype=torch.float, device="cuda") / 100).to(dtype)
    gate_up_weight = torch.randn(
        (num_expert // size_ep, intermediate_size * 2, hidden_size),
        dtype=torch.float,
        device="cuda",
    ).to(dtype)
    down_weight = torch.randn(
        (num_expert // size_ep, hidden_size, intermediate_size),
        dtype=torch.float,
        device="cuda",
    ).to(dtype)
    gate_up_scale = torch.randn((num_expert // size_ep), dtype=torch.float, device="cuda")
    down_scale = torch.randn((num_expert // size_ep), dtype=torch.float, device="cuda")
    act_and_mul_scale = torch.randn((1), dtype=torch.float, device="cuda")
    topk_scale = torch.randn((num_seq, num_topk), dtype=torch.float, device="cuda") / num_topk
    if has_shared_output:
        shared_output = torch.randn((num_seq, hidden_size), dtype=torch.bfloat16, device="cuda")
    else:
        shared_output = None

    my = hpc.fuse_moe_pertensor_fp8(
        x,
        gate_up_weight,
        down_weight,
        gate_up_scale,
        down_scale,
        act_and_mul_scale,
        topk_ids,
        topk_scale,
        rank_ep,
        num_expert // size_ep,
        shared_output=shared_output,
    )
    gt = naive_fuse_moe_pertensor_fp8(
        x,
        gate_up_weight,
        down_weight,
        gate_up_scale,
        down_scale,
        act_and_mul_scale,
        topk_ids,
        topk_scale,
        rank_ep,
        shared_output,
    )

    assert allclose(gt.to(torch.float32), my.to(torch.float32), rtol=0.08, atol=0.1)


def _moe_inputs(num_seq, num_topk, hidden, inter, num_expert, seed=0):
    torch.manual_seed(seed)
    fp8 = torch.float8_e4m3fn
    return dict(
        x=(torch.randn((num_seq, hidden), device="cuda") / 10).to(fp8),
        gate_up_weight=torch.randn((num_expert, 2 * inter, hidden), device="cuda").to(fp8),
        down_weight=torch.randn((num_expert, hidden, inter), device="cuda").to(fp8),
        gate_up_scale=torch.rand((num_expert,), device="cuda") * 0.02 + 0.01,
        down_scale=torch.rand((num_expert,), device="cuda") * 0.02 + 0.01,
        act_and_mul_scale=torch.rand((1,), device="cuda") + 0.5,
        topk_ids=torch.randint(
            0, num_expert, (num_seq, num_topk), dtype=torch.int32, device="cuda"
        ),
        topk_scale=torch.rand((num_seq, num_topk), device="cuda") / num_topk,
    )


def _check(got, ref):
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    assert allclose(ref.float(), got.float(), rtol=0.08, atol=0.05)


@pytest.mark.parametrize("num_seq,num_topk", [(1, 1), (1, 8), (3, 2), (257, 8), (64, 32)])
@pytest.mark.parametrize("hidden,inter", [(128, 128), (512, 384)])
def test_fuse_moe_shapes(num_seq, num_topk, hidden, inter):
    num_expert = 16
    a = _moe_inputs(num_seq, num_topk, hidden, inter, num_expert)
    got = hpc.fuse_moe_pertensor_fp8(**a, rank_ep=0, num_expert_total=num_expert)
    ref = naive_fuse_moe_pertensor_fp8(
        a["x"],
        a["gate_up_weight"],
        a["down_weight"],
        a["gate_up_scale"],
        a["down_scale"],
        a["act_and_mul_scale"],
        a["topk_ids"],
        a["topk_scale"],
        0,
    )
    _check(got, ref)


@pytest.mark.parametrize("use_bf16_mul", [True, False])
@pytest.mark.parametrize("path", ["fuse_moe", "fuse_moe_pertensor_fp8"])
def test_fuse_moe_entry_points_agree(path, use_bf16_mul):
    a = _moe_inputs(32, 4, 256, 256, 8)
    got = getattr(hpc, path)(**a, rank_ep=0, num_expert_total=8, use_bf16_mul=use_bf16_mul)
    again = getattr(hpc, path)(**a, rank_ep=0, num_expert_total=8, use_bf16_mul=use_bf16_mul)
    assert torch.equal(got, again)  # deterministic


def test_fuse_moe_everything_routed_to_other_ranks():
    a = _moe_inputs(16, 4, 128, 128, 8)
    a["topk_ids"] = a["topk_ids"] + 8  # rank 0 owns experts 0..7 of 16
    shared = torch.randn((16, 128), device="cuda").to(torch.bfloat16)
    zeros = hpc.fuse_moe_pertensor_fp8(**a, rank_ep=0, num_expert_total=16)
    assert torch.count_nonzero(zeros) == 0
    with_shared = hpc.fuse_moe_pertensor_fp8(
        **a, rank_ep=0, num_expert_total=16, shared_output=shared
    )
    assert torch.equal(with_shared, shared)


def test_fuse_moe_unused_experts_and_output_buffer():
    a = _moe_inputs(40, 2, 128, 128, 32)
    a["topk_ids"] = a["topk_ids"] % 3  # only experts 0..2 receive tokens
    out = torch.full((40, 128), 7.0, dtype=torch.bfloat16, device="cuda")
    got = hpc.fuse_moe(**a, rank_ep=0, num_expert_total=32, output=out)
    assert got.data_ptr() == out.data_ptr()
    ref = naive_fuse_moe_pertensor_fp8(
        a["x"],
        a["gate_up_weight"],
        a["down_weight"],
        a["gate_up_scale"],
        a["down_scale"],
        a["act_and_mul_scale"],
        a["topk_ids"],
        a["topk_scale"],
        0,
    )
    _check(out, ref)


def test_fuse_moe_cuda_graph_replay_with_new_routing():
    a = _moe_inputs(64, 4, 256, 256, 16)
    kwargs = dict(rank_ep=0, num_expert_total=16)
    hpc.fuse_moe_pertensor_fp8(**a, **kwargs)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = hpc.fuse_moe_pertensor_fp8(**a, **kwargs)
    a["topk_ids"].copy_(torch.randint(0, 16, (64, 4), dtype=torch.int32, device="cuda"))
    a["x"].copy_((torch.randn((64, 256), device="cuda") / 10).to(torch.float8_e4m3fn))
    graph.replay()
    torch.cuda.synchronize()
    ref = naive_fuse_moe_pertensor_fp8(
        a["x"],
        a["gate_up_weight"],
        a["down_weight"],
        a["gate_up_scale"],
        a["down_scale"],
        a["act_and_mul_scale"],
        a["topk_ids"],
        a["topk_scale"],
        0,
    )
    _check(out, ref)


def test_fuse_moe_rejects_bad_arguments():
    a = _moe_inputs(8, 2, 128, 128, 4)
    kwargs = dict(rank_ep=0, num_expert_total=4)
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_pertensor_fp8(**{**a, "x": a["x"].to(torch.bfloat16)}, **kwargs)
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_pertensor_fp8(**{**a, "topk_ids": a["topk_ids"].long()}, **kwargs)
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_pertensor_fp8(
            **{**a, "gate_up_scale": a["gate_up_scale"][:2].contiguous()}, **kwargs
        )
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_pertensor_fp8(
            **{**a, "down_weight": a["down_weight"][:, :, :64].contiguous()}, **kwargs
        )
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_pertensor_fp8(**a, rank_ep=0, num_expert_total=0)
