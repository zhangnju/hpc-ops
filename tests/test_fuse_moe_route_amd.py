import os
import sys
from pathlib import Path

sys.path.insert(0, "/home/work/hpcops_bench/gather3/pkg")

import pytest
import torch

import hpc  # noqa: F401  (loads the backend)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip), reason="ROCm backend only"
)


@pytest.mark.parametrize(
    "tokens,topk,num_expert,rank,total_experts",
    [
        (600, 8, 32, 0, 32),
        (1024, 8, 32, 0, 32),
        (2048, 8, 32, 0, 32),
        (1500, 8, 16, 1, 64),
        (777, 4, 8, 3, 32),
        (4096, 8, 32, 0, 256),
        (512, 8, 128, 0, 128),
        (2048, 8, 128, 1, 512),
        (1024, 8, 256, 0, 256),
        (3000, 6, 100, 2, 300),
    ],
)
def test_multi_block_route_matches_sorted_route(tokens, topk, num_expert, rank, total_experts):
    """The counting-sort routing used past the single-program limit gives exactly the stable-sort
    result: same row order, group sizes, positions and source tokens (other ranks' pairs last)."""
    from hpc._amd.fuse_moe import gather

    torch.manual_seed(1)
    ids = torch.randint(0, total_experts, (tokens, topk), dtype=torch.int32, device="cuda")
    got = gather.route_tokens_rows(ids, num_expert, rank)
    limit = gather._ROUTE_MAX_BLOCKS
    gather._ROUTE_MAX_BLOCKS = 0  # force the torch sort path as the reference
    try:
        ref = gather.route_tokens_rows(ids, num_expert, rank)
    finally:
        gather._ROUTE_MAX_BLOCKS = limit
    for name, a, b in zip(("order", "seqlens", "cu", "topk_pos", "tokens"), got, ref):
        assert torch.equal(a.long(), b.long()), name


@pytest.mark.parametrize("tokens,num_expert", [(1, 32), (100, 32), (600, 128), (4096, 256)])
def test_route_tile_tables_match_seqlens(tokens, num_expert):
    """The routing launch writes the group sizes in tiles and their prefix sum."""
    from hpc._amd.fuse_moe import gather

    torch.manual_seed(2)
    ids = torch.randint(0, num_expert * 2, (tokens, 8), dtype=torch.int32, device="cuda")
    for tile in (16, 128):
        out = gather.route_tokens_rows(ids, num_expert, 1, tile)
        seqlens, tiles, cu_tiles = out[1], out[5], out[6]
        want = (seqlens + tile - 1) // tile
        assert torch.equal(tiles, want)
        assert cu_tiles[0] == 0
        assert torch.equal(cu_tiles[1:], torch.cumsum(want, 0, dtype=torch.int32))
