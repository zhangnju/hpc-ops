import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import hpc
import pytest
import torch
from utils import allclose


def naive_reduce(x, topk_pos, topk_scale, shared_output=None):
    """fp32 reference: y[i] = sum_k x[topk_pos[i, k]] * topk_scale[i, k] (+ shared_output[i])."""
    num_seq, num_topk = topk_pos.shape
    valid = (topk_pos >= 0) & (topk_pos < x.shape[0])
    gathered = x[topk_pos.clamp(0, x.shape[0] - 1).long()].float()  # [N, K, D]
    scale = torch.where(valid, topk_scale, torch.zeros_like(topk_scale))
    y = (gathered * scale.unsqueeze(-1)).sum(dim=1)
    if shared_output is not None:
        y = y + shared_output.float()
    return y.to(torch.bfloat16)


def make_inputs(num_seq, num_topk, hidden, total=None, shared=False, seed=0):
    torch.manual_seed(seed)
    total = num_seq * num_topk if total is None else total
    x = torch.randn((total, hidden), dtype=torch.float32, device="cuda").to(torch.bfloat16)
    pos = torch.randint(0, max(total, 1), (num_seq, num_topk), dtype=torch.int32, device="cuda")
    scale = torch.rand((num_seq, num_topk), dtype=torch.float32, device="cuda") / num_topk
    so = (
        torch.randn((num_seq, hidden), dtype=torch.float32, device="cuda").to(torch.bfloat16)
        if shared
        else None
    )
    return x, pos, scale, so


@pytest.mark.parametrize("num_seq", [1, 7, 128, 1000, 4096])
@pytest.mark.parametrize("num_topk", [1, 2, 8, 32, 128])
@pytest.mark.parametrize("hidden", [128, 4096, 6144])
@pytest.mark.parametrize("has_shared", [False, True])
def test_reduce(num_seq, num_topk, hidden, has_shared):
    if num_seq * num_topk * hidden > 2**29:  # keep the worst case under ~1GB of bf16
        pytest.skip("too large")
    x, pos, scale, so = make_inputs(num_seq, num_topk, hidden, shared=has_shared)
    y = hpc.reduce(x, pos, scale, so)
    assert y.shape == (num_seq, hidden) and y.dtype == torch.bfloat16
    assert allclose(naive_reduce(x, pos, scale, so), y, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("hidden", [32, 1000, 1024, 1025, 2048, 4100, 7168])
def test_reduce_hidden_not_multiple_of_block(hidden):
    # The kernel tiles hidden by 1024; ragged tails must be masked, not read or written.
    x, pos, scale, so = make_inputs(64, 8, hidden, shared=True)
    y = hpc.reduce(x, pos, scale, so)
    assert allclose(naive_reduce(x, pos, scale, so), y, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("total", [1, 5, 64])
def test_reduce_fewer_input_rows_than_routes(total):
    # Several routes (and several tokens) may point at the same input row.
    x, pos, scale, so = make_inputs(200, 8, 2048, total=total, shared=True)
    y = hpc.reduce(x, pos, scale, so)
    assert allclose(naive_reduce(x, pos, scale, so), y, atol=2e-2, rtol=1e-2)


def test_reduce_more_input_rows_than_routes():
    x, pos, scale, so = make_inputs(16, 4, 2048, total=100_000)
    y = hpc.reduce(x, pos, scale, so)
    assert allclose(naive_reduce(x, pos, scale, so), y, atol=2e-2, rtol=1e-2)


def test_reduce_invalid_positions_contribute_nothing():
    # AMD kernel contract: negative or out-of-range positions are skipped (no read, no fault).
    x, pos, scale, _ = make_inputs(64, 8, 2048)
    pos[::3, 0] = -1
    pos[1::3, 1] = x.shape[0]
    pos[2::3, 2] = 2**31 - 1
    y = hpc.reduce(x, pos, scale)
    assert allclose(naive_reduce(x, pos, scale), y, atol=2e-2, rtol=1e-2)
    zero = torch.full_like(pos, -1)
    assert torch.count_nonzero(hpc.reduce(x, zero, scale)) == 0


def test_reduce_zero_scale_and_nan_free():
    x, pos, scale, so = make_inputs(32, 8, 2048, shared=True)
    y = hpc.reduce(x, pos, torch.zeros_like(scale), so)
    assert torch.equal(y, so)
    assert torch.isfinite(hpc.reduce(x, pos, scale, so).float()).all()


def test_reduce_empty_tokens():
    x, _, _, _ = make_inputs(4, 4, 2048)
    pos = torch.empty((0, 4), dtype=torch.int32, device="cuda")
    scale = torch.empty((0, 4), dtype=torch.float32, device="cuda")
    assert hpc.reduce(x, pos, scale).shape == (0, 2048)


def test_reduce_deterministic():
    x, pos, scale, so = make_inputs(512, 8, 4096, shared=True)
    first = hpc.reduce(x, pos, scale, so)
    for _ in range(3):
        assert torch.equal(first, hpc.reduce(x, pos, scale, so))


def test_reduce_does_not_modify_inputs():
    x, pos, scale, so = make_inputs(128, 8, 4096, shared=True)
    snapshot = [t.clone() for t in (x, pos, scale, so)]
    hpc.reduce(x, pos, scale, so)
    for before, after in zip(snapshot, (x, pos, scale, so)):
        assert torch.equal(before, after)


def test_reduce_cuda_graph_replay():
    x, pos, scale, so = make_inputs(256, 8, 4096, shared=True)
    hpc.reduce(x, pos, scale, so)  # compile outside capture
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            y = hpc.reduce(x, pos, scale, so)
    # Replay with new routing written in place.
    pos.copy_(torch.randint(0, x.shape[0], pos.shape, dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert allclose(naive_reduce(x, pos, scale, so), y, atol=2e-2, rtol=1e-2)


def test_reduce_fake_tensor():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty((64, 2048), dtype=torch.bfloat16, device="cuda")
        pos = torch.empty((8, 8), dtype=torch.int32, device="cuda")
        scale = torch.empty((8, 8), dtype=torch.float32, device="cuda")
        y = hpc.reduce(x, pos, scale)
        assert y.shape == (8, 2048) and y.dtype == torch.bfloat16


def test_reduce_rejects_bad_arguments():
    x, pos, scale, so = make_inputs(16, 8, 2048, shared=True)
    with pytest.raises(RuntimeError):  # dtype
        hpc.reduce(x.float(), pos, scale)
    with pytest.raises(RuntimeError):
        hpc.reduce(x, pos.long(), scale)
    with pytest.raises(RuntimeError):
        hpc.reduce(x, pos, scale.half())
    with pytest.raises(RuntimeError):  # non-contiguous
        hpc.reduce(x, pos.t().contiguous().t(), scale)
    with pytest.raises(RuntimeError):  # topk_pos / topk_scale shape mismatch
        hpc.reduce(x, pos, scale[:, :4].contiguous())
    with pytest.raises(RuntimeError):  # shared_output shape
        hpc.reduce(x, pos, scale, so[:8].contiguous())
    with pytest.raises(RuntimeError):  # shared_output dtype
        hpc.reduce(x, pos, scale, so.float())
    big_pos = torch.zeros((4, 129), dtype=torch.int32, device="cuda")
    big_scale = torch.zeros((4, 129), dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="num_topk"):
        hpc.reduce(x, big_pos, big_scale)
