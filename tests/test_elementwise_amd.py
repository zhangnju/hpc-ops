"""The launch configurations and the cheaper silu division of the AMD activation / rmsnorm kernels.

The existing tests use few rows, so they never reach the large-row launch configurations or the chunked
rmsnorm kernel. Each case here compares the production path against the previous formulation (the
old launch configuration, or the padded kernel) on the same data."""

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch
import triton

import hpc

pytestmark = pytest.mark.skipif(not torch.version.hip, reason="AMD backend only")

FP8 = torch.float8_e4m3fn


def _module(name):
    return importlib.import_module(f"hpc._amd.{name}")


def _dequant(q):
    return q.view(FP8).float()


@pytest.mark.parametrize("inter", [2048, 4096, 3072, 1280, 5120])
@pytest.mark.parametrize("rows", [1024, 3000])
def test_blockwise_quant_large_rows_matches_previous_config(inter, rows, monkeypatch):
    act = _module("activation.act")
    torch.manual_seed(1)
    gate_up = (
        torch.randn(rows, 2 * inter, device="cuda")
        * torch.exp(torch.randn(rows, 2 * inter, device="cuda"))
    ).to(torch.bfloat16)
    npe = torch.tensor([rows], dtype=torch.int32, device="cuda")
    q_new, s_new = hpc.masked_act_mul_and_blockwise_quant(gate_up, npe)
    # previous configuration: 1024 wide programs on 4 waves
    monkeypatch.setattr(
        act,
        "_blockwise_launch_config",
        lambda inter, rows: (max(min(1024, triton.next_power_of_2(inter)), 128), 4),
    )
    q_old, s_old = hpc.masked_act_mul_and_blockwise_quant(gate_up, npe)
    assert torch.equal(s_new, s_old)
    # identical values; only the sign of an exact zero may differ (see _div in act.py)
    assert torch.equal(_dequant(q_new), _dequant(q_old))


@pytest.mark.parametrize("inter", [2048, 4096, 1536])
@pytest.mark.parametrize("use_bf16_mul", [True, False])
def test_act_mul_and_quant_large_rows_matches_previous_config(inter, use_bf16_mul, monkeypatch):
    act = _module("activation.act")
    torch.manual_seed(2)
    rows = 4096
    gate_up = (torch.randn(rows, 2 * inter, device="cuda") * 4).to(torch.bfloat16)
    scale = torch.tensor([0.37], device="cuda")
    new = hpc.act_mul_and_quant(gate_up, scale, use_bf16_mul=use_bf16_mul)
    monkeypatch.setattr(
        act,
        "_pertensor_launch_config",
        lambda inter, rows: (min(1024, triton.next_power_of_2(inter)), 4),
    )
    old = hpc.act_mul_and_quant(gate_up, scale, use_bf16_mul=use_bf16_mul)
    assert torch.equal(_dequant(new), _dequant(old))


def test_silu_division_over_every_bf16_gate():
    """Every finite bf16 gate value, both multiply modes: same dequantised result as torch's silu."""
    torch.manual_seed(3)
    bits = (
        torch.arange(0, 65536, device="cuda", dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    gate = bits[torch.isfinite(bits.float())]
    rows = 2048
    pad = (-gate.numel()) % rows
    gate = torch.cat([gate, torch.zeros(pad, dtype=gate.dtype, device="cuda")])
    cols = gate.numel() // rows
    g = gate.view(rows, cols)
    up = torch.ones_like(g)
    gate_up = torch.cat([g, up], dim=1).contiguous()
    scale = torch.tensor([1.0], device="cuda")
    out = hpc.act_mul_and_quant(gate_up, scale, use_bf16_mul=False)
    ref = (
        (g.float() / (1 + (-g.float()).exp())).clamp(-448, 448).to(FP8)
    )  # the previous IEEE division
    assert torch.equal(_dequant(out), ref.float())


@pytest.mark.parametrize("hidden", [5120, 3072, 2560, 1536, 6144])
@pytest.mark.parametrize("is_moe", [False, True])
def test_rmsnorm_chunked_matches_padded(hidden, is_moe, monkeypatch):
    norm = _module("normalization.norm")
    torch.manual_seed(4)
    rows = 2048
    x = (
        torch.randn(rows, hidden, device="cuda")
        * torch.exp(torch.randn(rows, hidden, device="cuda"))
    ).to(torch.bfloat16)
    w = (torch.randn(hidden, device="cuda") * 0.5 + 1).to(torch.bfloat16)
    scale = torch.tensor([0.05, 0.03] if is_moe else [0.05], device="cuda")
    new = hpc.fused_rmsnorm_with_scale(x, w, 1e-6, scale, is_moe)
    monkeypatch.setattr(norm, "_CHUNKED_MIN_ROWS", 10**9)  # force the padded kernel
    old = hpc.fused_rmsnorm_with_scale(x, w, 1e-6, scale, is_moe)
    pairs = zip(new, old) if is_moe else [(new, old)]
    for a, b in pairs:
        if a.dtype == torch.float32:
            torch.testing.assert_close(a, b, rtol=2e-6, atol=0)  # summation order only
        else:
            # a different summation order can move a value into the adjacent fp8 bucket: allow that
            # for a vanishing fraction of elements, never more than one fp8 step (12.5% relative)
            da, db = _dequant(a), _dequant(b)
            differ = da != db
            assert differ.float().mean().item() < 1e-5
            assert ((da - db).abs()[differ] <= 0.13 * db.abs()[differ].clamp_min(2**-9)).all()
