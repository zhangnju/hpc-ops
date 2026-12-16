"""Float-space threshold search and the candidate path (ROCm). Checked against torch.topk on the
VALUE multiset (ties pick any index; NaN == NaN and -0.0 == +0.0 as values).

The float search compares floats directly, so it is only trusted where float compares and float
arithmetic are exact; these cases are the ones that tripped it while it was being written:
fp32 denormals (arithmetic on them is where a search can stall), signed zeros (an emission keyed on
the wrong zero would write more than k entries), values whose squares overflow (a non-finite
bracket) and NaN/inf rows (key-space fallback)."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import torch  # noqa: E402

import hpc  # noqa: E402

pytestmark = pytest.mark.skipif(torch.version.hip is None, reason="ROCm backend")


def _data(kind, rows, width, seed):
    torch.manual_seed(seed)
    x = torch.randn(rows, width, device="cuda")
    if kind == "randn":
        return x
    if kind == "denorm":
        return x * 1e-39
    if kind == "mixed_denorm":
        return torch.where(torch.rand(rows, width, device="cuda") < 0.5, x * 1e-40, x * 1e-3)
    if kind == "signed_zeros":
        r = torch.rand(rows, width, device="cuda")
        return torch.where(
            r < 0.35,
            torch.full_like(x, -0.0),
            torch.where(r < 0.7, torch.zeros_like(x), x * 1e-2),
        )
    if kind == "huge":
        return x * 1e30
    if kind == "special":
        m = torch.rand(rows, width, device="cuda")
        x = x * 3
        x = torch.where(m < 0.01, torch.full_like(x, float("inf")), x)
        x = torch.where((m > 0.01) & (m < 0.02), torch.full_like(x, float("-inf")), x)
        return torch.where((m > 0.02) & (m < 0.025), torch.full_like(x, float("nan")), x)
    if kind == "ties":
        return torch.randint(0, 50, (rows, width), device="cuda").float()
    if kind == "skew":
        return torch.rand(rows, width, device="cuda") ** 8 * 100
    raise ValueError(kind)


def _check(logits, ke, out, k):
    for r in range(0, logits.shape[0], max(1, logits.shape[0] // 40)):
        n = int(ke[r])
        got = out[r][out[r] >= 0].long()
        want = min(k, n)
        assert got.numel() == want, f"row {r} (len {n}): {got.numel()} indices, expected {want}"
        if not n:
            continue
        assert int(got.max()) < n and got.unique().numel() == got.numel(), f"row {r}: bad indices"
        gv = logits[r][got].sort(descending=True).values
        tv = logits[r, :n].topk(want).values
        same = (gv == tv) | (torch.isnan(gv) & torch.isnan(tv))
        assert same.all(), f"row {r} (len {n}): top-{k} values differ from torch.topk"


def _run(rows, width, k, kind, lens, counters="zeroed", seed=0, launches=1):
    logits = _data(kind, rows, width, seed)
    if lens == "random":
        ke = torch.randint(0, width + 1, (rows,), device="cuda", dtype=torch.int32)
    else:
        ke = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    nv = torch.tensor([rows], dtype=torch.int32, device="cuda")
    cnt_bytes, ws_bytes = hpc.topk_workspace_size(rows, width)
    ws = torch.full((ws_bytes,), 0xA5, dtype=torch.uint8, device="cuda")  # contents must not matter
    cnt = {
        "zeroed": torch.zeros(cnt_bytes, dtype=torch.uint8, device="cuda"),
        "missing": None,
        "too_small": torch.zeros(4, dtype=torch.uint8, device="cuda"),
    }[counters]
    for _ in range(launches):
        out = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
        hpc.topk(logits, ke, out, nv, k, cnt, ws)
        torch.cuda.synchronize()
        if counters == "zeroed":
            assert not cnt.any(), "counters must come back zeroed"
        _check(logits, ke, out, k)


@pytest.mark.parametrize(
    "kind",
    ["randn", "denorm", "mixed_denorm", "signed_zeros", "huge", "special", "ties", "skew"],
)
@pytest.mark.parametrize(
    "rows,width,k", [(4, 4096, 512), (64, 8192, 2048), (4, 16384, 2048), (257, 12288, 2048)]
)
@pytest.mark.parametrize("lens", ["full", "random"])
def test_resident_float_search_edge_values(kind, rows, width, k, lens):
    _run(rows, width, k, kind, lens)


@pytest.mark.parametrize("kind", ["randn", "special", "huge", "signed_zeros", "ties", "skew"])
@pytest.mark.parametrize("counters", ["zeroed", "missing", "too_small"])
@pytest.mark.parametrize(
    "rows,width,k",
    [
        (4, 32768, 2048),  # few tile programs: fused gather
        (64, 90000, 2048),  # ~1400 tile programs: separate cutoff kernel
        (200, 32768, 512),  # more rows than one workspace pool held before it grew to 512 rows
        (700, 32768, 512),  # more rows than the 512-row pool: two equal chunks of 350
        (1100, 32768, 2048),  # three equal chunks of 367 (the last one is not padded to a pool)
    ],
)
def test_chunked_candidate_path(kind, counters, rows, width, k):
    # Two launches on the same buffers: the second proves the counters were handed back zeroed.
    _run(rows, width, k, kind, "random", counters=counters, launches=2)
