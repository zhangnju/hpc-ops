import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc


def reference(x, topk_ids, num_expert, rank_ep):
    """Token-major, stable placement of the pairs routed to this rank's experts."""
    num_seq, num_topk = topk_ids.shape
    ids = topk_ids.cpu().tolist()
    start = rank_ep * num_expert
    buckets = [[] for _ in range(num_expert)]
    for t in range(num_seq):
        for k in range(num_topk):
            e = ids[t][k] - start
            if 0 <= e < num_expert:
                buckets[e].append((t, k))
    seqlens = [len(b) for b in buckets]
    cu = [0]
    for n in seqlens:
        cu.append(cu[-1] + n)
    pos = torch.full((num_seq, num_topk), -1, dtype=torch.int32)
    rows = []
    for b in buckets:
        for t, k in b:
            pos[t, k] = len(rows)
            rows.append(t)
    return rows, pos, torch.tensor(seqlens, dtype=torch.int32), torch.tensor(cu, dtype=torch.int32)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize(
    "num_seq,num_topk,num_expert_total", [(1, 1, 8), (7, 3, 16), (128, 8, 128), (1000, 8, 64)]
)
@pytest.mark.parametrize("size_ep", [1, 4])
@pytest.mark.parametrize("rank_ep", [0, 1])
def test_count_and_gather(dtype, num_seq, num_topk, num_expert_total, size_ep, rank_ep):
    if rank_ep >= size_ep:
        pytest.skip("rank outside the group")
    torch.manual_seed(num_seq + num_topk)
    num_expert = num_expert_total // size_ep
    hidden = 256
    x = torch.randn((num_seq, hidden), device="cuda").to(dtype)
    topk_ids = torch.randint(
        0, num_expert_total, (num_seq, num_topk), dtype=torch.int32, device="cuda"
    )
    out = hpc.count_and_gather(
        x, topk_ids, num_expert, rank_ep, 2 * 128, max(1, num_seq * num_topk // num_expert_total)
    )
    gate_up_input, gate_up_output, topk_pos, seqlens, cu_seqlens = out[:5]

    rows, pos, ref_seqlens, ref_cu = reference(x, topk_ids, num_expert, rank_ep)
    assert gate_up_input.shape == (num_seq * num_topk, hidden) and gate_up_input.dtype == dtype
    assert (
        gate_up_output.shape == (num_seq * num_topk, 256) and gate_up_output.dtype == torch.bfloat16
    )
    assert torch.equal(seqlens.cpu(), ref_seqlens)
    assert torch.equal(cu_seqlens.cpu(), ref_cu)
    assert torch.equal(topk_pos.cpu(), pos)
    if rows:
        expected = x.view(torch.uint8).view(num_seq, -1)[torch.tensor(rows, device="cuda")]
        got = gate_up_input.view(torch.uint8).view(num_seq * num_topk, -1)[: len(rows)]
        assert torch.equal(got, expected)
    assert len(out) == 9


def test_count_and_gather_all_remote_and_empty_experts():
    x = torch.randn((16, 128), device="cuda").to(torch.float8_e4m3fn)
    topk_ids = torch.full(
        (16, 4), 100, dtype=torch.int32, device="cuda"
    )  # none on rank 0 of 8 experts
    out = hpc.count_and_gather(x, topk_ids, 8, 0, 256, 8)
    assert int(out[3].sum()) == 0 and int(out[4][-1]) == 0
    assert torch.all(out[2] == -1)


def test_count_and_gather_is_graph_capturable():
    # No host synchronization: routing can change between replays.
    x = torch.randn((64, 128), device="cuda").to(torch.float8_e4m3fn)
    topk_ids = torch.randint(0, 32, (64, 4), dtype=torch.int32, device="cuda")
    hpc.count_and_gather(x, topk_ids, 32, 0, 256, 8)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = hpc.count_and_gather(x, topk_ids, 32, 0, 256, 8)
    topk_ids.copy_(torch.randint(0, 32, (64, 4), dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    rows, pos, ref_seqlens, ref_cu = reference(x, topk_ids, 32, 0)
    assert torch.equal(out[3].cpu(), ref_seqlens) and torch.equal(out[2].cpu(), pos)


def test_count_and_gather_rejects_bad_arguments():
    x = torch.randn((4, 128), device="cuda").to(torch.float8_e4m3fn)
    ids = torch.zeros((4, 2), dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError):
        hpc.count_and_gather(x, ids.long(), 8, 0, 256, 4)
    with pytest.raises(RuntimeError):
        hpc.count_and_gather(x, ids[:2].contiguous(), 8, 0, 256, 4)
    with pytest.raises(RuntimeError):
        hpc.count_and_gather(x, ids, 0, 0, 256, 4)


@pytest.mark.parametrize("count", [1, 2, 31, 256, 4095, 4096, 4097])
@pytest.mark.parametrize("num_expert,rank_ep", [(1, 0), (8, 0), (100, 1), (512, 0)])
def test_single_kernel_routing_matches_generic_routing(count, num_expert, rank_ep, monkeypatch):
    # The fused small-batch router and the sort/scatter fallback must agree bit for bit.
    from hpc._amd.fuse_moe import gather

    torch.manual_seed(count + num_expert)
    num_topk = 1 if count % 2 else 2
    ids = torch.randint(
        0, num_expert * 3, (count // num_topk or 1, num_topk), dtype=torch.int32, device="cuda"
    )
    monkeypatch.setattr(gather, "_SMALL_ROUTE_LIMIT", 1 << 20)
    fused = gather.route_tokens(ids, num_expert, rank_ep)
    monkeypatch.setattr(gather, "_SMALL_ROUTE_LIMIT", 0)
    generic = gather.route_tokens(ids, num_expert, rank_ep)
    for a, b in zip(fused, generic):
        assert torch.equal(a, b)
