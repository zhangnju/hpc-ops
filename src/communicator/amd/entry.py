# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import atexit
import datetime
import os
import socket
import tempfile
import time

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _rendezvous_store(rank, world_size, comm_name):
    """A TCPStore the ranks meet at without agreeing on a port beforehand.

    HPC_COMM_PORT fixes the port (for ranks that do not share a parent process). Otherwise rank 0
    picks a free port and publishes it in a file named after the communicator and the launcher's pid
    (the ranks of one launch share it), which the other ranks wait for. A port derived from the name
    alone can collide with an unrelated service on a shared machine.
    """
    timeout = datetime.timedelta(seconds=120)
    forced = os.environ.get("HPC_COMM_PORT")
    if forced:
        port = int(forced)
    else:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in comm_name)
        path = os.path.join(tempfile.gettempdir(), f"hpc-comm-{safe}-{os.getppid()}.port")
        if rank == 0:
            port = _free_port()
            with open(path + ".tmp", "w") as handle:
                handle.write(str(port))
            os.replace(path + ".tmp", path)  # readers never see a partial file
        else:
            deadline = time.time() + timeout.total_seconds()
            while not os.path.exists(path):
                if time.time() > deadline:
                    raise TimeoutError(f"rank 0 did not publish a rendezvous port at {path}")
                time.sleep(0.05)
            port = int(open(path).read())
    store = dist.TCPStore("127.0.0.1", port, world_size, is_master=(rank == 0), timeout=timeout)
    if rank == 0 and not forced:
        # every rank has connected (wait_for_workers), so the file has done its job
        os.remove(path)
    return store


class MulticastCommunicator:
    """Single-node communicator with the interface of the CUDA NVLink-multicast one.

    AMD GPUs have no multicast memory, so this bootstraps a torch.distributed (RCCL) group among the
    ranks, shares every rank's buffers with the others through IPC handles, and lets the fused
    allreduce ops run their collectives on that group. There is no multicast mapping: the entry the
    CUDA version returns for it (key -1) is only a local stand-in with the same size.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        device_id: int = -1,
        comm_name: str = "hpc-comm.sock",
    ):
        if device_id < 0:
            device_id = rank
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} is outside the world of {world_size}")
        torch.cuda.set_device(device_id)
        self._rank, self._world_size, self._device_id = rank, world_size, device_id
        self._buffers = []  # keeps the local buffers (and the peers' mappings) alive
        if dist.is_initialized():
            if dist.get_world_size() != world_size or dist.get_rank() != rank:
                raise RuntimeError(
                    "torch.distributed is already initialised with a different rank or world size"
                )
            self._owns_group = False
        else:
            store = _rendezvous_store(rank, world_size, comm_name)
            dist.init_process_group(
                "nccl",
                store=store,
                rank=rank,
                world_size=world_size,
                device_id=torch.device("cuda", device_id),
            )
            self._owns_group = True
            atexit.register(self._shutdown)
        self.Barrier()

    def _shutdown(self):
        if self._owns_group and dist.is_initialized():
            dist.destroy_process_group()
            self._owns_group = False

    def GetRank(self) -> int:
        return self._rank

    def GetWorldSize(self) -> int:
        return self._world_size

    def GetDeviceId(self) -> int:
        return self._device_id

    def Barrier(self):
        dist.barrier(device_ids=[self._device_id])

    def CreateTensorSync(self, nbytes: int):
        """Allocate nbytes on every rank and return {rank: uint8 tensor} (peers map the remote memory)."""
        device = torch.device("cuda", self._device_id)
        local = torch.zeros(nbytes, dtype=torch.uint8, device=device)
        torch.cuda.synchronize(device)
        shared = [None] * self._world_size
        dist.all_gather_object(shared, reduce_tensor(local))
        tensors = {}
        for peer, (rebuild, args) in enumerate(shared):
            tensors[peer] = local if peer == self._rank else rebuild(*args)
        tensors[-1] = torch.zeros(
            nbytes, dtype=torch.uint8, device=device
        )  # no multicast mapping on AMD
        self._buffers.append(tensors)
        self.Barrier()
        return tensors


def world_group(rank, world_size):
    """The process group the fused ops communicate on, checked against the caller's rank."""
    if not dist.is_initialized():
        raise RuntimeError(
            "create an hpc.MulticastCommunicator before using the fused allreduce ops"
        )
    if dist.get_world_size() != world_size or dist.get_rank() != rank:
        raise RuntimeError(
            f"rank/world_size ({rank}/{world_size}) do not match the communicator "
            f"({dist.get_rank()}/{dist.get_world_size()})"
        )
    return dist.group.WORLD
