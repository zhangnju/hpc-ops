import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import math

import pytest
import torch

import hpc
from utils import allclose

# Set random seed for reproducibility
torch.manual_seed(41)
torch.cuda.manual_seed(41)


def naive_group_gemm_pertensor_fp8(x, w, seqlens, cu_seqlens, scale):

    m, k = x.shape
    num_group, n, _ = w.shape

    y = torch.zeros((m, n), dtype=torch.bfloat16, device=x.device)

    start_idx = 0
    for i in range(num_group):
        start_idx = int(cu_seqlens[i].item())
        end_idx = int(start_idx + seqlens[i].item())  # cu_seqlens[i + 1].item()
        if seqlens[i].item() == 0:
            continue

        x_group = x[start_idx:end_idx]
        w_group = w[i]

        y_group = torch._scaled_mm(
            x_group, w_group.t(), scale_a=scale, scale_b=scale, bias=None, out_dtype=torch.bfloat16
        )
        y[start_idx:end_idx] = y_group

        start_idx = end_idx

    return y


@pytest.mark.parametrize("num_group", [8])
@pytest.mark.parametrize("actual_m", [8, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("m", [512])
@pytest.mark.parametrize("n", [4096])
@pytest.mark.parametrize("k", [7168])
def test_group_gemm_pertensor_fp8(num_group, actual_m, m, n, k):
    dtype = torch.float8_e4m3fn

    seqlens = torch.full((num_group,), actual_m, dtype=torch.int32, device="cuda")

    total_seq = torch.sum(seqlens)
    mean_seq = int(total_seq / num_group)
    x = torch.randn((total_seq, k), dtype=torch.float, device="cuda").to(dtype)
    w = torch.randn((num_group, n, k), dtype=torch.float, device="cuda").to(dtype)
    scale = torch.tensor(1.0, dtype=torch.float, device="cuda")
    scale_hpc = torch.full((num_group,), 1.0, dtype=torch.float, device="cuda")

    cu_seqlens = torch.cumsum(
        torch.cat([torch.tensor([0], dtype=torch.int32, device="cuda"), seqlens]), dim=0
    ).to(torch.int32)

    gt = naive_group_gemm_pertensor_fp8(x, w, seqlens, cu_seqlens, scale)
    my = hpc.group_gemm_pertensor_fp8(
        x, w, seqlens, cu_seqlens, scale_hpc, num_seq_per_group_avg=mean_seq
    )

    abs_diff = torch.abs(gt - my)
    vals, idxs = torch.topk(abs_diff.view(-1), 10)
    idxs = [torch.unravel_index(idx, gt.shape) for idx in idxs]

    assert allclose(gt.to(torch.float32), my.to(torch.float32), rtol=0.08, atol=0.01)


def _ref_by_group(x, w, seqlens, cu_seqlens, y_scale):
    """fp32 reference with a per-group output scale."""
    y = torch.zeros((x.shape[0], w.shape[1]), dtype=torch.bfloat16, device=x.device)
    for g in range(w.shape[0]):
        n_rows = int(seqlens[g])
        if n_rows == 0:
            continue
        s = int(cu_seqlens[g])
        acc = x[s : s + n_rows].float() @ w[g].float().t()
        y[s : s + n_rows] = (acc * y_scale[g]).to(torch.bfloat16)
    return y


def _make(seq_list, n, k, seed=3, pad_rows=0):
    torch.manual_seed(seed)
    g = len(seq_list)
    seqlens = torch.tensor(seq_list, dtype=torch.int32, device="cuda")
    cu = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), seqlens]), 0).to(
        torch.int32
    )
    total = int(sum(seq_list)) + pad_rows
    x = torch.randn((total, k), device="cuda").to(torch.float8_e4m3fn)
    w = torch.randn((g, n, k), device="cuda").to(torch.float8_e4m3fn)
    scale = torch.rand((g,), dtype=torch.float32, device="cuda") + 0.5
    return x, w, seqlens, cu, scale


@pytest.mark.parametrize("fn", ["group_gemm_pertensor_fp8", "group_gemm_fp8"])
@pytest.mark.parametrize(
    "seq_list",
    [
        [1],
        [5, 0, 17, 0, 0, 130],  # ragged with empty groups
        [0, 0, 0],  # nothing to do
        [1, 2, 3, 4, 5, 6, 7, 8],
        [127, 128, 129, 255, 256, 257],  # tile boundaries
        [300] * 16,
        [600, 257, 256, 1030],  # large-tile path (avg >= 256)
        [2048, 1, 0, 33],
    ],
)
@pytest.mark.parametrize(
    "n,k", [(4096, 7168), (1536, 2048), (200, 256), (384, 640)]
)  # 200: ragged N tile; 640: K tail
def test_group_gemm_ragged(fn, seq_list, n, k):
    x, w, seqlens, cu, scale = _make(seq_list, n, k)
    avg = max(1, sum(seq_list) // len(seq_list))
    y = getattr(hpc, fn)(x, w, seqlens, cu, scale, num_seq_per_group_avg=avg)
    assert y.shape == (x.shape[0], n) and y.dtype == torch.bfloat16
    ref = _ref_by_group(x, w, seqlens, cu, scale)
    assert allclose(ref.float(), y.float(), rtol=0.05, atol=0.5)


@pytest.mark.parametrize("avg", [1, 8, 16, 32, 48, 64, 256])
def test_group_gemm_tile_choice_does_not_change_result(avg):
    x, w, seqlens, cu, scale = _make([40, 3, 70, 0, 129], 1024, 1024)
    ref = _ref_by_group(x, w, seqlens, cu, scale)
    y = hpc.group_gemm_pertensor_fp8(x, w, seqlens, cu, scale, num_seq_per_group_avg=avg)
    assert allclose(ref.float(), y.float(), rtol=0.05, atol=0.5)


def test_group_gemm_padding_rows_and_output_buffer():
    # Rows beyond the last group are untouched; a caller-provided output is filled in place.
    x, w, seqlens, cu, scale = _make([10, 20], 512, 512, pad_rows=7)
    out = torch.full((x.shape[0], 512), 123.0, dtype=torch.bfloat16, device="cuda")
    y = hpc.group_gemm_pertensor_fp8(x, w, seqlens, cu, scale, 16, output=out)
    assert y.data_ptr() == out.data_ptr()
    assert torch.all(out[30:] == 123.0)
    ref = _ref_by_group(x, w, seqlens, cu, scale)
    assert allclose(ref[:30].float(), out[:30].float(), rtol=0.05, atol=0.5)


def test_group_gemm_rejects_bad_arguments():
    x, w, seqlens, cu, scale = _make([4, 4], 256, 256)
    with pytest.raises(RuntimeError):
        hpc.group_gemm_pertensor_fp8(x.to(torch.bfloat16), w, seqlens, cu, scale, 4)
    with pytest.raises(RuntimeError):
        hpc.group_gemm_pertensor_fp8(x, w, seqlens.long(), cu, scale, 4)
    with pytest.raises(RuntimeError):
        hpc.group_gemm_pertensor_fp8(x, w, seqlens, cu, scale[:1].contiguous(), 4)
    with pytest.raises(RuntimeError):
        hpc.group_gemm_pertensor_fp8(x[:, :128].contiguous(), w, seqlens, cu, scale, 4)


@pytest.mark.parametrize("k", [1, 3, 7, 16, 17, 100, 127, 129, 1000, 1030])
@pytest.mark.parametrize("n", [1, 7, 130, 257])
@pytest.mark.parametrize("seq_list", [[3], [5, 0, 33, 130], [300] * 4])
def test_group_gemm_unaligned_k_and_n(k, n, seq_list):
    # The CUDA kernel needs TMA-aligned shapes; the AMD kernel masks every tail, so any K and N work.
    x, w, seqlens, cu, scale = _make(seq_list, n, k)
    avg = max(1, sum(seq_list) // len(seq_list))
    y = hpc.group_gemm_pertensor_fp8(x, w, seqlens, cu, scale, num_seq_per_group_avg=avg)
    ref = _ref_by_group(x, w, seqlens, cu, scale)
    assert allclose(ref.float(), y.float(), rtol=0.05, atol=0.5)


def test_group_gemm_weights_over_2gb_are_chunked_and_exact():
    # Triton only uses fast 32-bit loads for tensors under 2GB, so larger weights are processed
    # in windows of groups; groups on both sides of the window boundary must be right.
    g, n, k = 300, 1024, 8192  # 2.5GB of weights -> two windows (256 groups each at most)
    seq_list = [(i % 4) + (i % 7 == 0) for i in range(g)]
    x, w, seqlens, cu, scale = _make(seq_list, n, k)
    assert w.untyped_storage().size() > 2**31
    y = hpc.group_gemm_pertensor_fp8(x, w, seqlens, cu, scale, num_seq_per_group_avg=2)
    ref = _ref_by_group(x, w, seqlens, cu, scale)
    assert allclose(ref.float(), y.float(), rtol=0.05, atol=1.0)
    # an exact check around the boundary, where an off-by-window bug would show first
    for group in (0, 254, 255, 256, 257, 299):
        s, e = int(cu[group]), int(cu[group] + seqlens[group])
        if e > s:
            assert allclose(ref[s:e].float(), y[s:e].float(), rtol=0.05, atol=1.0), group


@pytest.mark.parametrize(
    "m,n,k",
    [
        (300_000, 512, 8192),  # x is 2.5GB: split into two row windows
        (150_000, 8192, 1024),  # y is 2.5GB
    ],
)
def test_group_gemm_activations_or_outputs_over_2gb_are_windowed_and_exact(m, n, k):
    g = 40
    base = m // g
    seq_list = [base + (i % 5) * 37 - 70 for i in range(g)]
    seq_list[-1] += m - sum(seq_list)  # exact total, groups straddle every window boundary
    x, w, seqlens, cu, scale = _make(seq_list, n, k)
    y = hpc.group_gemm_pertensor_fp8(x, w, seqlens, cu, scale, num_seq_per_group_avg=base)
    assert max(x.untyped_storage().size(), y.untyped_storage().size()) > 2**31
    ref = _ref_by_group(x, w, seqlens, cu, scale)
    assert allclose(ref.float(), y.float(), rtol=0.05, atol=1.0)
    # rows on both sides of the first window boundary, where a window bug shows first
    boundary = (2**31 - 1) // max(k, 2 * n)
    lo, hi = max(0, boundary - 300), min(m, boundary + 300)
    assert allclose(ref[lo:hi].float(), y[lo:hi].float(), rtol=0.05, atol=1.0)
