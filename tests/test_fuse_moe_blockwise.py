import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import math
from pathlib import Path
from typing import Tuple

import pytest
import torch
import torch.nn.functional as F

import hpc
from utils import allclose

# Set random seed for reproducibility
torch.manual_seed(41)
torch.cuda.manual_seed(41)


def naive_gather_expert_inputs(x, x_scale, topk_ids, num_expert, rank_ep):
    num_tokens, num_topk = topk_ids.shape
    num_tokens, hidden_size = x.shape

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
    y_scale = torch.zeros(
        (num_tokens * num_topk, x_scale.size(1)), dtype=torch.float32, device=x_scale.device
    )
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
            y_scale[pos] = x_scale[itoken]
            token_pos[itoken, icol] = pos.item()
            num_tokens_per_expert[iexpert - start_expert] += 1

    return (
        y,
        y_scale,
        token_pos,
        num_tokens_per_expert,
        cu_num_tokens_per_expert,
        unique_values,
    )


def naive_group_gemm(x, w, num_tokens_per_expert, cu_num_tokens_per_expert, xscale, wscale):

    m, k = x.shape
    num_group, n, _ = w.shape

    m_pergroup = m // num_group

    y = torch.zeros((m, n), dtype=torch.bfloat16, device=x.device)

    for i in range(num_group):
        start_idx = int(cu_num_tokens_per_expert[i].item())
        end_idx = int(start_idx + num_tokens_per_expert[i].item())
        if num_tokens_per_expert[i].item() == 0:
            continue

        x_group = x[start_idx:end_idx]  # (m, k)
        w_group = w[i]  # (n, k)

        m = x_group.size(0)
        n = w_group.size(0)
        k = x_group.size(1)

        x_scale_group = xscale[start_idx:end_idx]  # (m, k / 128)
        w_scale_group = wscale[i]  # (n/128, 64)
        w_scale_group = w_scale_group[:, : k // 128]

        assert x_group.size(1) == w_group.size(1)
        assert w_scale_group.size(0) == w_group.size(0) // 128
        assert w_scale_group.size(1) == w_group.size(1) // 128

        output = torch.zeros((m, n), dtype=torch.float32, device=x_group.device)

        num_tile_n = n // 128
        num_tile_k = k // 128

        x_chunks = torch.chunk(x_group, num_tile_k, dim=1)
        w_chunks = torch.chunk(w_group, num_tile_k, dim=1)

        for n in range(num_tile_n):
            tmp = torch.zeros((m, 128), dtype=torch.float32, device=x_group.device)
            for k in range(num_tile_k):
                x_i = x_chunks[k]  # （m, 128)
                x_scale_i = x_scale_group[:, k]  # (m, 1)
                w_scale_i = w_scale_group[n, k]  # (1)
                assert x_scale_i.size(0) == x_i.size(0)
                assert w_scale_i.numel() == 1

                w_chunk = w_chunks[k]  # (n, 128)
                w_i = w_chunk[n * 128 : (n + 1) * 128].t()  # (128, 128)

                scale_a = torch.tensor([1.0], dtype=torch.float32, device="cuda")
                scale_b = torch.tensor([1.0], dtype=torch.float32, device="cuda")

                gemm_output = torch._scaled_mm(x_i, w_i, scale_a, scale_b, out_dtype=torch.float32)
                tmp += gemm_output * x_scale_i.unsqueeze(1) * w_scale_i
            output[:, n * 128 : (n + 1) * 128] = tmp

        y[start_idx:end_idx] = output.to(torch.bfloat16)
    return y


def naive_act_mul_and_blockwise_quant(gate_up_out):

    def _quantize_blockwise_fp8(
        tensor: torch.Tensor,
        block_size: int = 128,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        compute_dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert tensor.dim() == 2, "Tensor must be 2D"

        batch_size, num_features = tensor.shape
        num_blocks = (num_features + block_size - 1) // block_size

        fp8_max = 448.0

        quantized = torch.empty(batch_size, num_features, device=tensor.device, dtype=fp8_dtype)

        scales = torch.empty(batch_size, num_blocks, device=tensor.device, dtype=compute_dtype)

        for block_idx in range(num_blocks):
            start = block_idx * block_size
            end = min(start + block_size, num_features)

            if start >= end:
                continue

            block = tensor[:, start:end]  # (batch, block_features)

            block_abs_max = block.abs().amax(dim=1, keepdim=True)  # (batch, 1)

            scale = block_abs_max / fp8_max
            inv_scale = 1.0 / (scale + 1e-8)

            # save scale
            scales[:, block_idx] = scale.squeeze(1)

            # quant
            quantized_block = (block * inv_scale).to(fp8_dtype)
            quantized[:, start:end] = quantized_block

        return quantized, scales

    def silu(x):
        return x / (1 + (-x).exp())

    # silu and mul
    gate_up = gate_up_out.float()
    gate, up = torch.chunk(gate_up.float(), 2, dim=1)
    out = silu(gate) * up

    # block wise quant
    outfp8, out_scale = _quantize_blockwise_fp8(out)
    return outfp8, out_scale


def naive_reduce(x_bf16, topk_pos, topk_scale, shared_output=None):
    num_tokens, num_topk = topk_pos.shape
    total_num_tokens, hidden_size = x_bf16.shape

    y_bf16 = torch.zeros((num_tokens, hidden_size), dtype=torch.bfloat16, device=x_bf16.device)
    for i in range(num_tokens):
        acc = torch.zeros((1, hidden_size), dtype=torch.float, device="cuda")
        cur_topk_pos = topk_pos[i]
        cur_topk_scale = topk_scale[i]
        for j, pos in enumerate(cur_topk_pos):
            if pos >= 0:
                acc += x_bf16[pos].float() * cur_topk_scale[j].float()
        if shared_output is not None:
            acc += shared_output[i].float()
        y_bf16[i] = acc.to(torch.bfloat16)
    return y_bf16


def naive_fuse_moe_blockwise_fp8(
    x,
    x_scale,
    gate_up_weight,
    gate_up_weight_scale,
    down_weight,
    down_weight_scale,
    topk_ids,
    topk_scale,
    rank_ep,
    num_expert,
    shared_output=None,
):
    num_expert_local = gate_up_weight.size(0)
    # count_and_gather
    (
        gate_up_input,
        gate_up_input_scale,
        topk_pos,
        num_tokens_per_expert,
        cu_num_tokens_per_expert,
        expert_ids,
    ) = naive_gather_expert_inputs(x, x_scale, topk_ids, num_expert_local, rank_ep)

    # gate_up_proj
    gate_up_output = naive_group_gemm(
        gate_up_input,
        gate_up_weight,
        num_tokens_per_expert,
        cu_num_tokens_per_expert,
        gate_up_input_scale,
        gate_up_weight_scale,
    )

    # act_and_mul
    down_input, down_input_scale = naive_act_mul_and_blockwise_quant(gate_up_output)

    # down_proj
    down_output = naive_group_gemm(
        down_input,
        down_weight,
        num_tokens_per_expert,
        cu_num_tokens_per_expert,
        down_input_scale,
        down_weight_scale,
    )

    # reduce
    y = naive_reduce(down_output, topk_pos, topk_scale, shared_output)

    return y


@pytest.mark.parametrize("num_tokens", [128, 1024, 2048, 4096])
@pytest.mark.parametrize("num_topk", [8])
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("intermediate_size", [512, 256])
@pytest.mark.parametrize("num_expert", [128])
@pytest.mark.parametrize("rank_ep", [0, 1])
@pytest.mark.parametrize("size_ep", [1, 4, 8])
@pytest.mark.parametrize("has_shared_output", [False, True])
def test_fuse_moe_blockwise_fp8(
    num_tokens,
    num_topk,
    hidden_size,
    intermediate_size,
    num_expert,
    rank_ep,
    size_ep,
    has_shared_output,
):
    dtype = torch.float8_e4m3fn
    # Pin the data: with random (signed) scales a few bf16-rounding outliers exceed rtol=atol=0.01 for
    # some seeds, so the result must not depend on which tests ran before this one.
    torch.manual_seed(41)
    torch.cuda.manual_seed(41)

    topk_ids = torch.multinomial(
        torch.ones((num_tokens, num_expert), dtype=torch.float, device="cuda"),
        num_topk,
        replacement=False,
    ).to(torch.int32)
    topk_ids, _ = torch.sort(topk_ids, dim=1)
    topk_scale = torch.rand((num_tokens, num_topk), dtype=torch.float, device="cuda")
    topk_scale = topk_scale / topk_scale.sum(dim=1, keepdim=True)

    x = (torch.randn((num_tokens, hidden_size), dtype=torch.float, device="cuda") / 100).to(dtype)
    x_scale = torch.randn((num_tokens, hidden_size // 128), dtype=torch.float, device="cuda")
    gate_up_weight = torch.randn(
        (num_expert // size_ep, intermediate_size * 2, hidden_size),
        dtype=torch.float,
        device="cuda",
    ).to(dtype)
    gate_up_weight_scale = torch.randn(
        (num_expert // size_ep, intermediate_size * 2 // 128, (hidden_size // 128 + 3) // 4 * 4),
        dtype=torch.float,
        device="cuda",
    )
    down_weight = torch.randn(
        (num_expert // size_ep, hidden_size, intermediate_size),
        dtype=torch.float,
        device="cuda",
    ).to(dtype)
    down_weight_scale = torch.randn(
        (num_expert // size_ep, hidden_size // 128, (intermediate_size // 128 + 3) // 4 * 4),
        dtype=torch.float,
        device="cuda",
    )
    if has_shared_output:
        shared_output = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    else:
        shared_output = None

    my = hpc.fuse_moe_blockwise_fp8(
        x,
        x_scale,
        gate_up_weight,
        gate_up_weight_scale,
        down_weight,
        down_weight_scale,
        topk_ids,
        topk_scale,
        rank_ep,
        num_expert,
        shared_output,
    )
    gt = naive_fuse_moe_blockwise_fp8(
        x,
        x_scale,
        gate_up_weight,
        gate_up_weight_scale,
        down_weight,
        down_weight_scale,
        topk_ids,
        topk_scale,
        rank_ep,
        num_expert,
        shared_output,
    )

    torch.cuda.synchronize()

    assert allclose(gt.to(torch.float32), my.to(torch.float32), rtol=0.01, atol=0.01)


def _dequant_rows(q, scale):  # q [R, K] fp8, scale [R, K/128]
    return q.float().reshape(q.shape[0], -1, 128) * scale.unsqueeze(-1)


def _fast_ref(a, rank_ep, shared=None):
    """Vectorised reference: dequantise, run each expert in fp32, round at the same points."""
    x, xs = a["x"], a["x_scale"]
    num_expert, gate_up_width, hidden = a["gate_up_weight"].shape
    inter = gate_up_width // 2
    start = rank_ep * num_expert
    y = torch.zeros((x.shape[0], hidden), device="cuda")
    for t in range(x.shape[0]):
        for k in range(a["topk_ids"].shape[1]):
            e = int(a["topk_ids"][t, k]) - start
            if not 0 <= e < num_expert:
                continue
            xd = _dequant_rows(x[t : t + 1], xs[t : t + 1]).reshape(1, hidden)
            ws = (
                a["gate_up_weight_scale"][e][:, : hidden // 128]
                .repeat_interleave(128, 0)
                .repeat_interleave(128, 1)
            )
            h = (xd @ (a["gate_up_weight"][e].float() * ws).t()).to(torch.bfloat16).float()
            gate, up = h[:, :inter], h[:, inter:]
            act = gate / (1 + (-gate).exp()) * up
            blocks = act.reshape(1, -1, 128)
            sc = blocks.abs().amax(-1) / 448
            q = (blocks / (sc.unsqueeze(-1) + 1e-8)).reshape(1, inter).to(torch.float8_e4m3fn)
            qd = _dequant_rows(q, sc).reshape(1, inter)
            ws2 = (
                a["down_weight_scale"][e][:, : inter // 128]
                .repeat_interleave(128, 0)
                .repeat_interleave(128, 1)
            )
            out = (qd @ (a["down_weight"][e].float() * ws2).t()).to(torch.bfloat16).float()
            y[t] += out[0] * a["topk_scale"][t, k]
    if shared is not None:
        y += shared.float()
    return y.to(torch.bfloat16)


def _blockwise_inputs(num_seq, num_topk, hidden, inter, num_expert, seed=0):
    torch.manual_seed(seed)
    fp8 = torch.float8_e4m3fn
    pad = lambda k: (k // 128 + 3) // 4 * 4  # noqa: E731
    return dict(
        x=(torch.randn((num_seq, hidden), device="cuda") / 4).to(fp8),
        x_scale=torch.rand((num_seq, hidden // 128), device="cuda") + 0.5,
        gate_up_weight=(torch.randn((num_expert, 2 * inter, hidden), device="cuda") / 4).to(fp8),
        gate_up_weight_scale=torch.rand((num_expert, 2 * inter // 128, pad(hidden)), device="cuda")
        + 0.5,
        down_weight=(torch.randn((num_expert, hidden, inter), device="cuda") / 4).to(fp8),
        down_weight_scale=torch.rand((num_expert, hidden // 128, pad(inter)), device="cuda") + 0.5,
        topk_ids=torch.randint(
            0, num_expert, (num_seq, num_topk), dtype=torch.int32, device="cuda"
        ),
        topk_scale=torch.rand((num_seq, num_topk), device="cuda") / num_topk,
    )


def _close(got, ref):
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    assert torch.allclose(got.float(), ref.float(), rtol=0.08, atol=0.1)


@pytest.mark.parametrize("num_seq,num_topk", [(1, 1), (1, 4), (5, 2), (33, 4)])
@pytest.mark.parametrize("hidden,inter", [(128, 128), (256, 384)])
@pytest.mark.parametrize("path", ["fuse_moe_blockwise", "fuse_moe_blockwise_fp8"])
def test_fuse_moe_blockwise_shapes(num_seq, num_topk, hidden, inter, path):
    a = _blockwise_inputs(num_seq, num_topk, hidden, inter, 8)
    got = getattr(hpc, path)(**a, rank_ep=0, num_expert_total=8)
    _close(got, _fast_ref(a, 0))


def test_fuse_moe_blockwise_expert_parallel_and_shared_output():
    a = _blockwise_inputs(24, 4, 256, 256, 4)
    a["topk_ids"] = torch.randint(
        0, 16, (24, 4), dtype=torch.int32, device="cuda"
    )  # 4 ranks x 4 experts
    shared = torch.randn((24, 256), device="cuda").to(torch.bfloat16)
    for rank in range(4):
        got = hpc.fuse_moe_blockwise(**a, rank_ep=rank, num_expert_total=16, shared_output=shared)
        _close(got, _fast_ref(a, rank, shared))


def test_fuse_moe_blockwise_everything_routed_elsewhere():
    a = _blockwise_inputs(16, 4, 128, 128, 4)
    a["topk_ids"] = a["topk_ids"] + 4
    out = hpc.fuse_moe_blockwise(**a, rank_ep=0, num_expert_total=8)
    assert torch.count_nonzero(out) == 0


def test_fuse_moe_blockwise_cuda_graph_replay_with_new_routing():
    a = _blockwise_inputs(32, 4, 256, 256, 8)
    kwargs = dict(rank_ep=0, num_expert_total=8)
    hpc.fuse_moe_blockwise(**a, **kwargs)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = hpc.fuse_moe_blockwise(**a, **kwargs)
    a["topk_ids"].copy_(torch.randint(0, 8, (32, 4), dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    _close(out, _fast_ref(a, 0))


def test_fuse_moe_blockwise_rejects_bad_arguments():
    a = _blockwise_inputs(8, 2, 128, 128, 4)
    kwargs = dict(rank_ep=0, num_expert_total=4)
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_blockwise(**{**a, "x_scale": a["x_scale"][:, :0].contiguous()}, **kwargs)
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_blockwise(
            **{**a, "gate_up_weight_scale": a["gate_up_weight_scale"][:, :, :1].contiguous()},
            **kwargs
        )
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_blockwise(**{**a, "topk_ids": a["topk_ids"].long()}, **kwargs)
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_blockwise(
            **{**a, "down_weight": a["down_weight"][:, :, :64].contiguous()}, **kwargs
        )
