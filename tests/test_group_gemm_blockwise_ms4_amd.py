"""64-row-sliced 256x256 blockwise grouped GEMM on AMD (_group_gemm_blockwise_ms4_kernel).

Its auto-selection needs at least one 256x256 tile per CU, so the default test shapes never reach it; these
tests make the threshold trivially true (one fake CU) and check that the kernel really runs, against the
dequantize-then-matmul reference: ragged groups, empty groups, N not a multiple of 256, split-K."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))
sys.path.insert(0, str(Path(__file__).parent))

import pytest
import torch

import hpc
from test_group_gemm_blockwise import _make_blockwise, _ref_blockwise

if not hasattr(torch.version, "hip") or torch.version.hip is None:
    pytest.skip("AMD-only kernel", allow_module_level=True)

from hpc._amd.group_gemm import group_gemm as gg


class _Spy:
    """Wraps a Triton kernel and counts launches."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.launches = 0

    def __getitem__(self, grid):
        self.launches += 1
        return self.kernel[grid]


@pytest.fixture
def ms4(monkeypatch):
    spy = _Spy(gg._group_gemm_blockwise_ms4_kernel)
    monkeypatch.setattr(gg, "_group_gemm_blockwise_ms4_kernel", spy)
    monkeypatch.setattr(gg, "_BLOCKWISE_FUSED", "auto")
    monkeypatch.setattr(gg, "_num_cus", lambda device_index: 1)
    return spy


@pytest.mark.parametrize(
    "seq_list",
    [
        [256],
        [300, 513, 256, 1000],
        [1, 5, 1000, 18],  # avg 256: tiny groups next to big ones
        [512, 0, 0, 700],  # empty groups between tiles
        [257] * 4,
        [511, 513],
    ],
)
@pytest.mark.parametrize("n,k", [(512, 256), (384, 640), (640, 384), (1024, 128)])
def test_ms4_matches_reference(ms4, seq_list, n, k):
    x, w, seqlens, cu, xscale, wscale, starts, avg = _make_blockwise(seq_list, n, k)
    y = hpc.group_gemm_blockwise_fp8(x, w, seqlens, cu, xscale, wscale, num_seq_per_group_avg=avg)
    ref = _ref_blockwise(x, w, seq_list, starts, xscale, wscale)
    assert ms4.launches >= 1, "the ms4 kernel was not selected"
    assert torch.allclose(y.float(), ref.float(), rtol=0.05, atol=0.5)


def test_ms4_split_k(ms4, monkeypatch):
    # Force the split-K path of the kernel (partials + reduce) with a K that does not divide evenly.
    monkeypatch.setattr(gg, "_BLOCKWISE_SPLIT_K", "3")
    seq_list, n, k = [300, 513, 256, 1000], 512, 1024
    x, w, seqlens, cu, xscale, wscale, starts, avg = _make_blockwise(seq_list, n, k)
    y = hpc.group_gemm_blockwise_fp8(x, w, seqlens, cu, xscale, wscale, num_seq_per_group_avg=avg)
    ref = _ref_blockwise(x, w, seq_list, starts, xscale, wscale)
    assert ms4.launches >= 1
    assert torch.allclose(y.float(), ref.float(), rtol=0.05, atol=0.5)


def test_ms4_is_deterministic(ms4):
    seq_list, n, k = [600, 301, 777], 512, 512
    x, w, seqlens, cu, xscale, wscale, _, avg = _make_blockwise(seq_list, n, k)
    first = hpc.group_gemm_blockwise_fp8(
        x, w, seqlens, cu, xscale, wscale, num_seq_per_group_avg=avg
    )
    for _ in range(10):
        again = hpc.group_gemm_blockwise_fp8(
            x, w, seqlens, cu, xscale, wscale, num_seq_per_group_avg=avg
        )
        assert torch.equal(first, again)


def test_ms4_group_m_follows_tiles_per_group():
    # The swizzle group is the m-tiles of one expert, rounded down to a power of two in [2, 8].
    for avg, expected in [
        (1, 2),
        (255, 2),
        (256, 2),
        (511, 2),
        (512, 2),
        (768, 2),
        (1024, 4),
        (2048, 8),
    ]:
        assert gg._ms4_group_m(avg) == expected, avg
    assert gg._ms4_group_m(100000) == 8


@pytest.mark.parametrize("num_xcd", [1, 3, 8])
@pytest.mark.parametrize("groups", [3, 33, 48, 64, 65])
def test_ms4_tile_order_covers_every_tile(ms4, monkeypatch, groups, num_xcd):
    # Tile counts that are not multiples of GROUP_M or of the XCD count, an empty group, and the group
    # counts around BLOCK_GROUPS == 64 (bumped to 128 for this kernel): every tile must be computed once.
    monkeypatch.setattr(gg, "_num_xcd", lambda device_index: num_xcd)
    g = torch.Generator().manual_seed(groups * 10 + num_xcd)
    seq_list = [int(v) for v in torch.randint(200, 700, (groups,), generator=g)]
    seq_list[groups // 2] = 0
    n, k = 640, 256
    x, w, seqlens, cu, xscale, wscale, starts, avg = _make_blockwise(seq_list, n, k)
    y = hpc.group_gemm_blockwise_fp8(x, w, seqlens, cu, xscale, wscale, num_seq_per_group_avg=avg)
    ref = _ref_blockwise(x, w, seq_list, starts, xscale, wscale)
    assert ms4.launches >= 1, "the ms4 kernel was not selected"
    assert torch.allclose(y.float(), ref.float(), rtol=0.05, atol=0.5)
