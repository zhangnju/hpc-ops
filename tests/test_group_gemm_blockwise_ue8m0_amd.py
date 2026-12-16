"""UE8M0 (power-of-two scale) blockwise grouped GEMM on AMD: the scaled-MFMA kernel against the
dequantize-then-matmul reference, and the opt-in dispatch from hpc.group_gemm_blockwise_fp8."""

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

from hpc._amd.group_gemm import blockwise_ue8m0 as bu
from hpc._amd.group_gemm.blockwise_ue8m0 import group_gemm_blockwise_ue8m0_async
from hpc._amd.group_gemm.reformat import get_reformat_tile_size


def _pow2(scale):
    """Round positive scales to the nearest power of two, in log space."""
    return torch.exp2(torch.round(torch.log2(scale.abs())))


def _inputs(seq_list, n, k, seed=11):
    x, w, seqlens, cu, xscale, wscale, starts, avg = _make_blockwise(seq_list, n, k, seed)
    xscale = _pow2(xscale * 2.0) * (2.0 ** torch.randint(-2, 3, xscale.shape, device="cuda"))
    wscale = _pow2(wscale * 2.0) * (2.0 ** torch.randint(-2, 3, wscale.shape, device="cuda"))
    return x, w, seqlens, cu, xscale, wscale, starts, avg


def _run(seq_list, n, k, config):
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs(seq_list, n, k)
    y = torch.zeros((x.shape[0], n), dtype=torch.bfloat16, device="cuda")
    flag = group_gemm_blockwise_ue8m0_async(
        x, w, seqlens, cu, xscale, wscale, avg, get_reformat_tile_size(avg), y, config=config
    )
    if x.shape[0] == 0:
        assert flag is None  # nothing to compute, nothing launched
    else:
        assert (
            flag is not None and int(flag.item()) == 0
        )  # launched, and every scale is a power of two
    return y, _ref_blockwise(x, w, seq_list, starts, xscale, wscale)


@pytest.mark.parametrize(
    "seq_list",
    [
        [1],
        [5, 0, 17, 0, 0, 130],
        [0, 0, 0],
        [31, 32, 33, 63, 64, 65],
        [300] * 8,
        [600, 257, 256, 1030],
    ],
)
@pytest.mark.parametrize("n,k", [(1024, 2048), (384, 640), (640, 1152)])
@pytest.mark.parametrize(
    "config", [(128, 128, 128, 4, 2), (256, 256, 128, 8, 2), (256, 128, 128, 8, 2)]
)
def test_ue8m0_matches_reference(seq_list, n, k, config):
    y, ref = _run(seq_list, n, k, config)
    assert torch.allclose(y.float(), ref.float(), rtol=0.02, atol=0.1)


def test_ue8m0_declines_bk_other_than_128():
    # One scale block per K step: other BK values are not implemented and fall back to the caller.
    seq_list = [300] * 4
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs(seq_list, 512, 1024)
    y = torch.zeros((x.shape[0], 512), dtype=torch.bfloat16, device="cuda")
    assert (
        group_gemm_blockwise_ue8m0_async(
            x,
            w,
            seqlens,
            cu,
            xscale,
            wscale,
            avg,
            get_reformat_tile_size(avg),
            y,
            config=(128, 128, 256, 4, 2),
        )
        is None
    )


def test_ue8m0_does_not_touch_rows_outside_groups():
    # y rows that belong to no group (padding between ragged groups) must keep their contents.
    seq_list = [5, 0, 17]
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs(seq_list, 256, 256)
    y = torch.full((x.shape[0] + 8, 256), 7.0, dtype=torch.bfloat16, device="cuda")
    assert (
        group_gemm_blockwise_ue8m0_async(
            x,
            w,
            seqlens,
            cu,
            xscale,
            wscale,
            avg,
            get_reformat_tile_size(avg),
            y,
            config=(128, 128, 128, 4, 2),
        )
        is not None
    )
    assert bool((y[x.shape[0] :] == 7.0).all())


def test_ue8m0_declines_when_tiles_do_not_fill_the_gpu():
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs([64] * 2, 256, 256)
    y = torch.zeros((x.shape[0], 256), dtype=torch.bfloat16, device="cuda")
    assert (
        group_gemm_blockwise_ue8m0_async(
            x, w, seqlens, cu, xscale, wscale, avg, get_reformat_tile_size(avg), y
        )
        is None
    )


@pytest.fixture
def flag_spy(monkeypatch):
    """Records every device flag the dispatch computes, and lowers the work threshold to zero so the
    small problems of these tests are eligible for the scaled-MFMA kernel."""
    calls = []
    real = bu.ue8m0_scale_flag

    def spy(*args, **kwargs):
        flag = real(*args, **kwargs)
        calls.append(flag)
        return flag

    monkeypatch.setattr(bu, "ue8m0_scale_flag", spy)
    monkeypatch.setattr(bu, "_UE8M0_MIN_FLOPS", 0)
    return calls


def _entry(x, w, seqlens, cu, xscale, wscale, avg):
    return hpc.group_gemm_blockwise_fp8(
        x, w, seqlens, cu, xscale, wscale, num_seq_per_group_avg=avg
    )


def _generic(monkeypatch, *args):
    """The same call with the scaled-MFMA path switched off (a threshold nothing reaches)."""
    with monkeypatch.context() as m:
        m.setattr(bu, "_UE8M0_MIN_FLOPS", 10**30)
        return _entry(*args)


def test_entry_takes_the_scaled_kernel_for_powers_of_two(monkeypatch, flag_spy):
    # 40 groups x 512 rows x N=2048 gives enough 256x256 tiles that the dispatch takes the new kernel.
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs([512] * 40, 2048, 1024)
    args = (x, w, seqlens, cu, xscale, wscale, avg)
    fast = _entry(*args)
    assert len(flag_spy) == 1 and int(flag_spy[0].item()) == 0
    generic = _generic(monkeypatch, *args)
    assert len(flag_spy) == 1  # the generic reference skipped the check
    assert torch.allclose(fast.float(), generic.float(), rtol=0.01, atol=0.05)


def _scale_cases():
    return [
        ("x*1.5", lambda xs, ws: (xs * 1.5, ws)),
        ("-x", lambda xs, ws: (-xs, ws)),
        ("w*3", lambda xs, ws: (xs, ws * 3.0)),
        ("one x zero", lambda xs, ws: (_poke(xs, 0.0), ws)),
        ("one x inf", lambda xs, ws: (_poke(xs, float("inf")), ws)),
        ("one x nan", lambda xs, ws: (_poke(xs, float("nan")), ws)),
        ("one w denormal", lambda xs, ws: (xs, _poke(ws, 1.5e-45))),
    ]


def _poke(t, value):
    t = t.clone()
    t.view(-1)[t.numel() // 3] = value
    return t


@pytest.mark.parametrize("name,mutate", _scale_cases(), ids=[c[0] for c in _scale_cases()])
def test_entry_falls_back_to_the_generic_kernel_otherwise(monkeypatch, flag_spy, name, mutate):
    # Not powers of two (or not positive / finite): the scaled kernel must leave the output alone and
    # the generic kernel must produce exactly what it produces without any UE8M0 path.
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs([512] * 40, 2048, 1024)
    xscale, wscale = mutate(xscale, wscale)
    args = (x, w, seqlens, cu, xscale, wscale, avg)
    auto = _entry(*args)
    assert len(flag_spy) == 1 and int(flag_spy[0].item()) == 1, name
    generic = _generic(monkeypatch, *args)
    torch.testing.assert_close(auto, generic, rtol=0, atol=0, equal_nan=True)


def test_small_problems_skip_the_scale_check(monkeypatch):
    # Below the work threshold the two check kernels cost more than the scaled MFMA saves: not launched.
    calls = []
    monkeypatch.setattr(bu, "ue8m0_scale_flag", lambda *a, **k: calls.append(1))
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs([512] * 40, 2048, 1024)
    _entry(x, w, seqlens, cu, xscale, wscale, avg)
    assert not calls


def _pow2_exact(exponents):
    """Exact fp32 powers of two from integer exponents (built from the bit pattern: powf/ldexp are
    not exact for every exponent)."""
    return ((exponents.int() + 127) << 23).view(torch.float32)


@pytest.mark.parametrize("bad_value", [3.0, -2.0, 0.0, float("inf"), float("nan"), 1.5e-45])
def test_scale_flag_looks_only_at_scales_in_use(bad_value):
    # Ragged groups leave padding columns in x_scale and padding entries at the end of every w_scale row
    # (K/128 = 5 is padded to 8): garbage there must not matter, a bad value anywhere in use must.
    seq_list = [5, 0, 17, 130]
    n, k = 256, 640
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs(seq_list, n, k)
    tile = get_reformat_tile_size(avg)
    used = torch.zeros(xscale.shape[1], dtype=torch.bool, device="cuda")
    start = 0
    for length in seq_list:
        used[start : start + length] = True
        start += (length + tile - 1) // tile * tile
    xscale = xscale.clone()
    wscale = wscale.clone()
    xscale[:, ~used] = 3.0
    wscale[:, :, k // 128 :] = 3.0
    assert not used.all() and wscale.shape[2] > k // 128  # there is padding to poison
    args = (seqlens, tile, x.shape[0], k)
    assert int(bu.ue8m0_scale_flag(xscale, wscale, *args).item()) == 0
    for target in ("x", "w"):
        xs, ws = xscale.clone(), wscale.clone()
        if target == "x":
            xs[2, int(used.nonzero()[3])] = bad_value
        else:
            ws[1, 0, 4] = bad_value
        assert int(bu.ue8m0_scale_flag(xs, ws, *args).item()) == 1, (target, bad_value)


def test_scale_flag_row_major_layout():
    x_rows, k = 300, 512
    xs = _pow2_exact(torch.randint(-8, 8, (x_rows, k // 128), device="cuda"))
    ws = _pow2_exact(torch.randint(-8, 8, (2, 4, 4), device="cuda"))
    seqlens = torch.tensor([200, 100], dtype=torch.int32, device="cuda")
    assert (
        int(bu.ue8m0_scale_flag(xs, ws, seqlens, 64, x_rows, k, x_scale_rowmajor=True).item()) == 0
    )
    xs[299, 3] = 3.0  # the last token's last scale
    assert (
        int(bu.ue8m0_scale_flag(xs, ws, seqlens, 64, x_rows, k, x_scale_rowmajor=True).item()) == 1
    )


def test_dispatch_is_graph_capturable_and_decides_on_the_device(monkeypatch, flag_spy):
    # The scales change after the capture, so the choice between the two kernels has to be made by
    # the device on every replay: no host read of the scales is possible inside a capture.
    x, w, seqlens, cu, xscale, wscale, starts, avg = _inputs([512] * 40, 2048, 1024)
    args = (x, w, seqlens, cu, xscale, wscale, avg)
    _entry(*args)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _entry(*args)
    graph.replay()
    torch.cuda.synchronize()
    scaled = out.clone()
    assert torch.allclose(
        scaled.float(), _generic(monkeypatch, *args).float(), rtol=0.01, atol=0.05
    )
    xscale.view(-1)[7] = 3.0  # not a power of two any more
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _generic(monkeypatch, *args), rtol=0, atol=0, equal_nan=True)
