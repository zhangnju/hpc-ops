"""Row-resident Top-K (ROCm): one program per row selects rows up to 16384 keys, with a block size
per row-length class. Checked against torch.topk on the VALUE multiset (ties pick any index)."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import torch  # noqa: E402

import hpc  # noqa: E402

pytestmark = pytest.mark.skipif(torch.version.hip is None, reason="ROCm backend")


def _order_key(x):
    bits = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = torch.where((bits & 0x80000000) != 0, (~bits) & 0xFFFFFFFF, bits | 0x80000000)
    return torch.where(torch.isnan(x), torch.full_like(key, 0xFFFFFFFF), key)


def _data(kind, rows, width, seed):
    torch.manual_seed(seed)
    x = torch.randn(rows, width, device="cuda")
    if kind == "ties":
        x = torch.round(x * 8) / 8
    elif kind == "special":
        x = x * 3
        m = torch.rand(rows, width, device="cuda")
        x = torch.where(m < 0.002, torch.full_like(x, float("inf")), x)
        x = torch.where((m > 0.002) & (m < 0.004), torch.full_like(x, float("-inf")), x)
        x = torch.where((m > 0.004) & (m < 0.005), torch.full_like(x, float("nan")), x)
    elif kind == "const":
        x = torch.full((rows, width), 0.5, device="cuda")
    elif kind == "skew":
        x = torch.exp(x * 2) - 5
    return x


def _lengths(rows, width, k, seed):
    torch.manual_seed(seed + 1)
    choices = [0, 1, k - 1, k, k + 1, 2 * k, width // 3, width // 2, width - 1, width]
    picks = torch.randint(0, len(choices), (rows,))
    values = [min(max(choices[int(i)], 0), width) for i in picks]
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _check_rows(x, ke, out, live, k):
    for r in range(x.shape[0]):
        n = int(ke[r])
        if r >= live:
            assert bool((out[r] == -7).all()), f"row {r} beyond num_valid_rows was modified"
        elif n <= k:
            expected = torch.arange(n, device="cuda", dtype=torch.int32)
            assert torch.equal(out[r, :n], expected), f"row {r}: short row (n={n}) must be 0..n-1"
        else:
            idx = out[r].long()
            assert int((idx < 0).sum()) == 0 and int((idx >= n).sum()) == 0, f"row {r}: range"
            assert len(torch.unique(idx)) == k, f"row {r}: duplicate indices"
            got = torch.sort(_order_key(x[r, idx]), descending=True).values
            ref = torch.sort(_order_key(x[r, :n]), descending=True).values[:k]
            assert torch.equal(got, ref), f"row {r} (n={n}): selected values differ"


@pytest.mark.parametrize("kind", ["randn", "ties", "special", "const", "skew"])
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "rows, width",
    [
        (32, 1000),
        (32, 3000),
        (32, 4096),
        (24, 8192),
        (24, 10000),
        (12, 16384),
        (6, 16383),
        (4, 20000),
    ],
)
def test_matches_torch_topk(kind, k, rows, width):
    x = _data(kind, rows, width, seed=width + k)
    ke = _lengths(rows, width, k, seed=width)
    live = max(1, rows - 3)
    out = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    num_valid_rows = torch.tensor([live], dtype=torch.int32, device="cuda")
    counters_bytes, workspace_bytes = hpc.topk_workspace_size(rows, width)
    counters = torch.zeros(counters_bytes, dtype=torch.uint8, device="cuda")
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")
    hpc.topk(x, ke, out, num_valid_rows, k, counters, workspace)
    torch.cuda.synchronize()
    _check_rows(x, ke, out, live, k)


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("rows, width", [(40, 4096), (24, 16384)])
def test_graph_replay_updates_lengths(k, rows, width):
    x = _data("randn", rows, width, seed=7)
    ke = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    num_valid_rows = torch.tensor([rows], dtype=torch.int32, device="cuda")
    out = torch.full((rows, k), -1, dtype=torch.int32, device="cuda")
    counters_bytes, workspace_bytes = hpc.topk_workspace_size(rows, width)
    counters = torch.zeros(counters_bytes, dtype=torch.uint8, device="cuda")
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        hpc.topk(x, ke, out, num_valid_rows, k, counters, workspace)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        hpc.topk(x, ke, out, num_valid_rows, k, counters, workspace)
    for step in range(3):
        # Lengths, live-row count and data change AFTER capture; the launch must follow them.
        x.copy_(_data("randn", rows, width, seed=100 + step))
        ke.copy_(_lengths(rows, width, k, seed=step))
        live = 1 + (step * 7) % rows
        num_valid_rows.fill_(live)
        out.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        _check_rows(x, ke, out, live, k)
