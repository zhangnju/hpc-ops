import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

from typing import Tuple

import pytest
import torch

import hpc
from utils import allclose

# Set random seed for reproducibility
torch.manual_seed(41)
torch.cuda.manual_seed(41)


def _act_mul_and_quant(gate_up, scale):

    def silu(x):
        return x / (1 + (-x).exp())

    gate, up = torch.chunk(gate_up.float(), 2, dim=1)
    out = (silu(gate).to(torch.bfloat16) * up.to(torch.bfloat16)).to(torch.float32) * scale
    outfp8 = out.to(torch.float8_e4m3fn)
    return outfp8


def ref_masked_act_mul_and_quant(gate_up, scale, num_per_expert):

    def silu(x):
        return x / (1 + (-x).exp())

    gate, up = torch.chunk(gate_up.float(), 2, dim=1)
    out = silu(gate) * up * scale
    outfp8 = out.to(torch.float8_e4m3fn)
    return outfp8


@pytest.mark.parametrize("num_batch", [128 * 1024])
@pytest.mark.parametrize("intermediate_size", [4608])
@pytest.mark.parametrize("use_output", [True, False])
def test_act_mul_and_quant(num_batch, intermediate_size, use_output):
    gate_up_out = torch.randn(
        (num_batch, intermediate_size * 2), dtype=torch.bfloat16, device="cuda"
    )
    scale = torch.rand((1,), dtype=torch.float32, device="cuda") + 1.0

    if use_output:
        out = torch.empty(num_batch, intermediate_size, dtype=torch.float8_e4m3fn, device="cuda")
        hpc.act_mul_and_quant(gate_up_out, scale, output=out)
    else:
        out = hpc.act_mul_and_quant(gate_up_out, scale)

    gt = _act_mul_and_quant(gate_up_out, scale)

    assert allclose(gt.to(torch.float32), out.to(torch.float32))


@pytest.mark.parametrize("num_expert", [32])
@pytest.mark.parametrize("num_max_tokens_per_expert", [336])
@pytest.mark.parametrize("num_intermediate_size", [2048])
def test_masked_act_mul_and_quant(num_expert, num_max_tokens_per_expert, num_intermediate_size):

    num_tokens = num_expert * num_max_tokens_per_expert

    gate_up_out = torch.randn(
        (num_tokens, num_intermediate_size * 2), dtype=torch.bfloat16, device="cuda"
    )

    scale = torch.randn((1,), dtype=torch.float32, device="cuda")

    num_per_expert = torch.randint(
        1, num_max_tokens_per_expert, (num_expert,), dtype=torch.int32, device="cuda"
    )

    output = torch.empty((num_tokens, num_intermediate_size), device="cuda").to(
        dtype=torch.float8_e4m3fn
    )
    my = hpc.masked_act_mul_and_quant(gate_up_out, scale, num_per_expert, output=output)
    gt = ref_masked_act_mul_and_quant(gate_up_out, scale, num_per_expert)

    assert gt.device == my.device
    assert gt.dtype == my.dtype
    assert gt.shape == my.shape

    # zero out the unmasked data
    idx = torch.arange(num_tokens, device="cuda")
    iexpert = idx // num_max_tokens_per_expert
    itoken = idx % num_max_tokens_per_expert

    keep = itoken < num_per_expert[iexpert]

    gt = gt.to(torch.float)
    my = my.to(torch.float)

    gt[~keep] = 0.0
    my[~keep] = 0.0

    assert allclose(gt.to(torch.float32), my.to(torch.float32), atol=0.15, rtol=0.0125)


def ref_masked_act_mul_and_blockwise_quant(gate_up, num_per_expert):

    def silu(x):
        return x / (1 + (-x).exp())

    gate, up = torch.chunk(gate_up.float(), 2, dim=1)
    out = silu(gate) * up
    scale = out.abs().reshape(out.size(0), -1, 128).max(dim=-1).values / 448
    scale_cp = scale.repeat_interleave(128, dim=-1)
    outfp8 = (out / (scale_cp + 1e-8)).to(torch.float8_e4m3fn)
    return outfp8, scale


@pytest.mark.parametrize("num_expert", [32])
@pytest.mark.parametrize("num_max_tokens_per_expert", [336])
@pytest.mark.parametrize("num_intermediate_size", [2048])
def test_masked_act_mul_and_blockwise_quant(
    num_expert, num_max_tokens_per_expert, num_intermediate_size
):

    num_tokens = num_expert * num_max_tokens_per_expert

    gate_up_out = torch.randn(
        (num_tokens, num_intermediate_size * 2), dtype=torch.bfloat16, device="cuda"
    )

    num_per_expert = torch.randint(
        0, num_max_tokens_per_expert, (num_expert,), dtype=torch.int32, device="cuda"
    )

    gt, gt_scale = ref_masked_act_mul_and_blockwise_quant(gate_up_out, num_per_expert)
    output = torch.empty((num_tokens, num_intermediate_size), device="cuda").to(
        dtype=torch.float8_e4m3fn
    )
    output_scale = torch.empty(
        (num_tokens, num_intermediate_size // 128), device="cuda", dtype=torch.float32
    )
    my, my_scale = hpc.masked_act_mul_and_blockwise_quant(
        gate_up_out, num_per_expert, output=output, output_scale=output_scale
    )

    assert gt.device == my.device
    assert gt.dtype == my.dtype
    assert gt.shape == my.shape
    assert gt_scale.device == my_scale.device
    assert gt_scale.dtype == my_scale.dtype
    assert gt_scale.shape == my_scale.shape

    # zero out the unmasked data
    idx = torch.arange(num_tokens, device="cuda")
    iexpert = idx // num_max_tokens_per_expert
    itoken = idx % num_max_tokens_per_expert

    keep = itoken < num_per_expert[iexpert]

    gt = gt.to(torch.float)
    my = my.to(torch.float)

    gt[~keep] = 0.0
    my[~keep] = 0.0
    gt_scale[~keep] = 0.0
    my_scale[~keep] = 0.0

    assert allclose(gt.to(torch.float32), my.to(torch.float32), atol=32, rtol=0.0125)
    assert allclose(
        gt_scale.to(torch.float32),
        my_scale.to(torch.float32),
        atol=0.15,
        rtol=0.0125,
    )


@pytest.mark.parametrize("use_bf16_mul", [True, False])
@pytest.mark.parametrize("rows,inter", [(1, 64), (5, 130), (33, 1000), (300, 4608)])
def test_act_mul_and_quant_shapes_and_modes(rows, inter, use_bf16_mul):
    torch.manual_seed(rows)
    gate_up = torch.randn((rows, 2 * inter), dtype=torch.bfloat16, device="cuda") * 3
    scale = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    out = hpc.act_mul_and_quant(gate_up, scale, use_bf16_mul)

    gate, up = torch.chunk(gate_up.float(), 2, dim=1)
    silu = gate / (1 + (-gate).exp())
    if use_bf16_mul:
        m = (silu.to(torch.bfloat16) * up.to(torch.bfloat16)).float()
    else:
        m = silu * up
    ref = (m * scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert out.shape == (rows, inter) and out.dtype == torch.float8_e4m3fn
    assert allclose(ref.float(), out.float(), atol=0.1, rtol=0.07)


def test_act_mul_and_quant_saturates_instead_of_nan():
    gate_up = torch.full((4, 64), 30.0, dtype=torch.bfloat16, device="cuda")
    out = hpc.act_mul_and_quant(gate_up, torch.tensor([1000.0], device="cuda"), True)
    assert torch.isfinite(out.float()).all() and float(out.float().max()) == 448.0


def test_act_mul_and_quant_rejects_bad_arguments():
    gate_up = torch.randn((4, 64), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError):
        hpc.act_mul_and_quant(gate_up.float(), torch.ones(1, device="cuda"), True)
    with pytest.raises(RuntimeError):
        hpc.act_mul_and_quant(gate_up, torch.ones(2, device="cuda"), True)
    with pytest.raises(RuntimeError):
        hpc.act_mul_and_quant(gate_up[:, :63].contiguous(), torch.ones(1, device="cuda"), True)


def test_masked_act_leaves_invalid_rows_untouched():
    experts, capacity, inter = 4, 16, 256
    gate_up = torch.randn((experts * capacity, 2 * inter), dtype=torch.bfloat16, device="cuda")
    counts = torch.tensor([0, 3, 16, 9], dtype=torch.int32, device="cuda")
    sentinel = torch.full((experts * capacity, inter), 1.0, device="cuda").to(torch.float8_e4m3fn)
    out = sentinel.clone()
    hpc.masked_act_mul_and_quant(gate_up, torch.ones(1, device="cuda"), counts, output=out)
    row = torch.arange(experts * capacity, device="cuda")
    invalid = (row % capacity) >= counts[row // capacity]
    assert torch.equal(out.view(torch.uint8)[invalid], sentinel.view(torch.uint8)[invalid])
    assert not torch.equal(out.view(torch.uint8)[~invalid], sentinel.view(torch.uint8)[~invalid])


@pytest.mark.parametrize("inter", [128, 384, 2048])
def test_masked_blockwise_scales_and_roundtrip(inter):
    experts, capacity = 3, 20
    gate_up = torch.randn((experts * capacity, 2 * inter), dtype=torch.bfloat16, device="cuda") * 2
    counts = torch.tensor([20, 0, 7], dtype=torch.int32, device="cuda")
    out, scale = hpc.masked_act_mul_and_blockwise_quant(gate_up, counts)
    assert out.shape == (experts * capacity, inter) and scale.shape == (
        experts * capacity,
        inter // 128,
    )
    gate, up = torch.chunk(gate_up.float(), 2, dim=1)
    full = gate / (1 + (-gate).exp()) * up
    row = torch.arange(experts * capacity, device="cuda")
    valid = (row % capacity) < counts[row // capacity]
    ref_scale = full.abs().reshape(full.shape[0], -1, 128).amax(-1) / 448
    assert allclose(ref_scale[valid], scale[valid], atol=1e-6, rtol=1e-3)
    deq = out.float().reshape(full.shape[0], -1, 128) * scale.unsqueeze(-1)
    assert allclose(full.reshape(full.shape[0], -1, 128)[valid], deq[valid], atol=0.1, rtol=0.1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1,), (7, 33), (64, 1000)])
def test_scaled_fp8_quant(dtype, shape):
    x = (torch.randn(shape, device="cuda") * 5).to(dtype)
    scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    out, returned_scale = hpc.scaled_fp8_quant(x, scale)
    assert returned_scale.data_ptr() == scale.data_ptr()
    ref = (x.float() / 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert out.shape == x.shape and out.dtype == torch.float8_e4m3fn
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    huge = (
        torch.full((8,), 1e6, device="cuda").to(dtype)
        if dtype != torch.float16
        else torch.full((8,), 6e4, dtype=dtype, device="cuda")
    )
    assert float(hpc.scaled_fp8_quant(huge, scale)[0].float().max()) == 448.0
    with pytest.raises(RuntimeError):
        hpc.scaled_fp8_quant(x, None)
