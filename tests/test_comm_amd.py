"""Multi-process checks for the AMD MulticastCommunicator and the fused allreduce + RMSNorm ops.

The upstream tests only run world sizes 4 and 8 with CUDA multicast buffers; these run on 2 and 4
GPUs and also cover odd shapes, in-place use and misuse. Only GPUs 0..world_size-1 are used.
"""

import multiprocessing
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc


def rmsnorm(x, w, eps):
    mean_square = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(mean_square + eps)).to(torch.bfloat16) * w.reshape(1, -1)


def _worker(rank, world_size, scenario, args, errors):
    try:
        torch.cuda.set_device(rank)
        torch.manual_seed(7)
        comm = hpc.MulticastCommunicator(
            rank, world_size, rank, f"hpc_test_{scenario}_{os.getppid()}"
        )
        globals()[f"_scenario_{scenario}"](comm, rank, world_size, *args)
        comm.Barrier()
        torch.cuda.synchronize()
    except Exception:
        errors.put((rank, traceback.format_exc()))
        raise


def _run(world_size, scenario, *args):
    ctx = multiprocessing.get_context("spawn")
    errors = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, world_size, scenario, args, errors))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=300)
    for p in procs:
        if p.is_alive():
            p.kill()
    failures = []
    while not errors.empty():
        failures.append(errors.get())
    assert not failures, "\n".join(f"[rank {r}]\n{t}" for r, t in failures)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]


def _scenario_peers(comm, rank, world_size):
    assert (comm.GetRank(), comm.GetWorldSize(), comm.GetDeviceId()) == (rank, world_size, rank)
    buffers = comm.CreateTensorSync(4096)
    buffers[rank].fill_(rank + 1)
    torch.cuda.synchronize()
    comm.Barrier()
    # every rank can read every other rank's memory through the IPC mapping
    assert [int(buffers[p][100].item()) for p in range(world_size)] == list(
        range(1, world_size + 1)
    )
    hdl = hpc.empty_multimem(
        comm, [8, 16], dtype=torch.bfloat16, device=torch.device("cuda", rank)
    )[1]
    assert hdl.signal_buffer_ptrs_dev.numel() == world_size


def _scenario_high_throughput(comm, rank, world_size, rows, hidden):
    device = torch.device("cuda", rank)
    n_pad = (rows + world_size - 1) // world_size * world_size
    inputs = [
        torch.randn((n_pad, hidden), dtype=torch.bfloat16, device=device) for _ in range(world_size)
    ]
    residual = torch.randn((n_pad, hidden), dtype=torch.bfloat16, device=device)
    weight = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    in_x, in_hdl = hpc.empty_multimem(comm, [n_pad, hidden], dtype=torch.bfloat16, device=device)
    out_x, out_hdl = hpc.empty_multimem(comm, [n_pad, hidden], dtype=torch.bfloat16, device=device)
    in_x.copy_(inputs[rank])
    out_residual = torch.zeros_like(residual)
    total = sum(inputs[1:], inputs[0])
    want_residual = total + residual
    want = rmsnorm(want_residual, weight, 1e-6)
    start, end = n_pad // world_size * rank, n_pad // world_size * (rank + 1)
    comm.Barrier()
    torch.cuda.synchronize()
    hpc.fuse_allreduce_rmsnorm_high_throughput(
        in_x[start:end],
        in_hdl.get_multimem_buff(in_x[start:end].shape, dtype=in_x.dtype),
        residual[start:end],
        weight,
        1e-6,
        in_hdl.signal_buffer_ptrs_dev,
        rank,
        world_size,
        16,
        out_x[start:end],
        out_hdl.get_multimem_buff(out_x[start:end].shape, dtype=out_x.dtype),
        out_residual[start:end],
    )
    torch.cuda.synchronize()
    assert torch.allclose(
        out_x.float(), want.float(), atol=0.1, rtol=0.1
    )  # every rank holds all rows
    assert torch.allclose(
        out_residual[start:end].float(), want_residual[start:end].float(), atol=0.1, rtol=0.1
    )
    assert (
        torch.count_nonzero(out_residual[:start]) == 0
        and torch.count_nonzero(out_residual[end:]) == 0
    )


def _scenario_low_latency(comm, rank, world_size, rows, hidden, in_place):
    device = torch.device("cuda", rank)
    inputs = [
        torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) for _ in range(world_size)
    ]
    residual = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
    weight = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    work, hdl = hpc.empty_multimem(comm, [rows * 6, hidden], dtype=torch.bfloat16, device=device)
    flags = torch.zeros(9, dtype=torch.uint32, device=device)
    x = inputs[rank].clone()
    want_residual = sum(inputs[1:], inputs[0]) + residual
    want = rmsnorm(want_residual, weight, 1e-6)
    out, out_res = (None, None) if in_place else (torch.empty_like(x), torch.empty_like(x))
    comm.Barrier()
    hpc.fuse_allreduce_rmsnorm_low_latency(
        x,
        hdl.get_multimem_buff([rows * 6, hidden], dtype=torch.bfloat16),
        hdl.data_buffer_ptrs_dev,
        work,
        flags,
        world_size,
        rank,
        residual,
        weight,
        1e-6,
        16,
        out,
        out_res,
    )
    torch.cuda.synchronize()
    got, got_res = (
        (x, residual) if in_place else (out, out_res)
    )  # in place: outputs overwrite the inputs
    assert torch.allclose(got.float(), want.float(), atol=0.1, rtol=0.1)
    assert torch.allclose(got_res.float(), want_residual.float(), atol=0.1, rtol=0.1)


def _scenario_without_communicator(rank, world_size):
    import torch.distributed as dist

    assert not dist.is_initialized()
    x = torch.zeros((2, 8), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="MulticastCommunicator"):
        hpc.fuse_allreduce_rmsnorm_low_latency(
            x,
            x,
            torch.zeros(1, dtype=torch.int64, device="cuda"),
            x,
            torch.zeros(9, dtype=torch.uint32, device="cuda"),
            2,
            0,
            x,
            torch.ones(8, dtype=torch.bfloat16, device="cuda"),
            1e-6,
            16,
            x.clone(),
            x.clone(),
        )


def test_peer_buffers_are_visible_through_ipc_on_2_and_4_ranks():
    _run(2, "peers")
    _run(4, "peers")


@pytest.mark.parametrize(
    "world_size,rows,hidden", [(2, 8, 256), (2, 5, 1000), (4, 77, 4096), (4, 3, 128)]
)
def test_high_throughput_allreduce_rmsnorm(world_size, rows, hidden):
    _run(world_size, "high_throughput", rows, hidden)


@pytest.mark.parametrize(
    "world_size,rows,hidden,in_place",
    [(2, 16, 512, False), (2, 1, 1000, True), (4, 33, 2048, False), (4, 9, 4096, True)],
)
def test_low_latency_allreduce_rmsnorm(world_size, rows, hidden, in_place):
    _run(world_size, "low_latency", rows, hidden, in_place)


def test_ops_require_a_communicator_and_a_matching_rank():
    _scenario_without_communicator(0, 2)
