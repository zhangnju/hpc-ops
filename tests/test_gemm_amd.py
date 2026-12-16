"""gemm_bf16xfp32 and gated_mla_gemm on any device (the upstream tests only run on SM90 / SM100)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc


def _split_weight(w, scale=1 / 256):
    high = w.to(torch.bfloat16)
    low = ((w - high.float()) / scale).to(torch.bfloat16)
    return high, low, scale


@pytest.fixture(autouse=True)
def _exact_fp32_matmul():
    # Another test module sets torch.backends.cuda.matmul.allow_tf32 at import, which would turn the
    # fp32 reference matmul into TF32 (error ~0.4 here) and fail an exact result.
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.parametrize("m", [1, 3, 16, 17, 100, 129, 1000, 4097])
@pytest.mark.parametrize("n,k", [(64, 256), (192, 4096), (1000, 640), (2048, 1000), (1, 128)])
@pytest.mark.parametrize("fp32_out", [True, False])
def test_bf16xfp32_matches_fp32_and_beats_plain_bf16(m, n, k, fp32_out):
    torch.manual_seed(m * 7 + n)
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    w = torch.randn((n, k), device="cuda")
    high, low, scale = _split_weight(w)
    out = hpc.gemm_bf16xfp32(x, high, low, scale, fp32_out, True)
    want = x.float() @ w.t()
    assert out.shape == (m, n) and out.dtype == (torch.float32 if fp32_out else torch.bfloat16)
    tol = (
        2e-3 if fp32_out else 8e-3
    )  # relative to the output scale; bf16 output adds its own rounding
    assert (out.float() - want).abs().max() < tol * want.abs().max() + 1e-3
    if fp32_out and k >= 640:
        plain = (
            x @ w.to(torch.bfloat16).t()
        ).float()  # a single bf16 product loses the low weight bits
        assert (out - want).abs().mean() < (plain - want).abs().mean()


@pytest.mark.parametrize("split_k_shape", [(16, 192, 4096), (1, 512, 8192), (64, 128, 16384)])
def test_bf16xfp32_split_k_is_deterministic(split_k_shape):
    m, n, k = split_k_shape
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    high, low, scale = _split_weight(torch.randn((n, k), device="cuda"))
    first = hpc.gemm_bf16xfp32(x, high, low, scale, True, True)
    for _ in range(3):
        assert torch.equal(first, hpc.gemm_bf16xfp32(x, high, low, scale, True, True))


def test_bf16xfp32_leaves_the_split_flag_alone_and_rejects_bad_arguments():
    x = torch.randn((8, 256), device="cuda").to(torch.bfloat16)
    high, low, scale = _split_weight(torch.randn((64, 256), device="cuda"))
    flag = hpc.get_gemm_bf16xfp32_workspace(64)
    hpc.gemm_bf16xfp32(x, high, low, scale, False, True, flag)
    assert (flag == 0).all()
    with pytest.raises(RuntimeError):
        hpc.gemm_bf16xfp32(x.float(), high, low, scale, False, True)
    with pytest.raises(RuntimeError):
        hpc.gemm_bf16xfp32(x, high, low[:32].contiguous(), scale, False, True)
    with pytest.raises(RuntimeError):
        hpc.gemm_bf16xfp32(x[:, :128].contiguous(), high, low, scale, False, True)


@pytest.mark.parametrize("m", [1, 15, 16, 64, 100, 513, 4096])
@pytest.mark.parametrize("n,k", [(256, 256), (1000, 640), (4096, 6144), (130, 100)])
def test_gated_mla_gemm_matches_reference(m, n, k):
    torch.manual_seed(m + n)
    x = (torch.randn((m, k), device="cuda") / 8).to(torch.bfloat16)
    w = (torch.randn((n, k), device="cuda") / 8).to(torch.bfloat16)
    x2 = torch.randn((m, n), device="cuda").to(torch.bfloat16)
    out = hpc.gated_mla_gemm(x, w, x2)
    want = x2.float() * torch.sigmoid(x.float() @ w.float().t())
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), want, atol=0.03, rtol=0.02)


def test_gated_mla_gemm_does_not_alias_its_inputs_and_rejects_bad_arguments():
    x = torch.randn((8, 128), device="cuda").to(torch.bfloat16)
    w = torch.randn((64, 128), device="cuda").to(torch.bfloat16)
    x2 = torch.randn((8, 64), device="cuda").to(torch.bfloat16)
    snapshot = x2.clone()
    out = hpc.gated_mla_gemm(x, w, x2)
    assert out.data_ptr() != x2.data_ptr() and torch.equal(x2, snapshot)
    with pytest.raises(RuntimeError):
        hpc.gated_mla_gemm(x, w, x2[:, :32].contiguous())
    with pytest.raises(RuntimeError):
        hpc.gated_mla_gemm(x.float(), w, x2)
    with pytest.raises(RuntimeError):
        hpc.gated_mla_gemm(x, w[:, :64].contiguous(), x2)
