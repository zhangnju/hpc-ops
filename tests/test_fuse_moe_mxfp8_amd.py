"""Run the upstream MXFP8 fused-MoE tests on any device.

The upstream file skips everything outside SM120. Its reference (torch_ref, the quantisers and the
layout_128x4 helper) is device independent, so importing the tests here and dropping its
module-level skip marks runs the same checks against the AMD implementation.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

from test_fuse_moe_mxfp8 import *  # noqa: F401,F403,E402
from test_fuse_moe_mxfp8 import (
    make_inputs,
    to_layout_128x4,
    interleave_gate_up,
    hpc,
    torch,
    pytest,
)  # noqa: E402

del pytestmark  # noqa: F821  (the SM120-only skip)


@pytest.mark.parametrize("w_fp4", [False, True])
def test_fuse_moe_mxfp8_cuda_graph_replay_with_new_routing(w_fp4):
    # No host synchronisation anywhere in the op: routing may change between replays.
    from test_fuse_moe_mxfp8 import torch_ref

    x, w_gu, w_dn, topk_ids, topk_scale = make_inputs(64, 1024, 384, 16, 16, w_fp4=w_fp4)
    args = (
        x[0],
        x[1],
        interleave_gate_up(w_gu[0]),
        to_layout_128x4(interleave_gate_up(w_gu[1])),
        w_dn[0],
        to_layout_128x4(w_dn[1]),
        topk_ids,
        topk_scale,
        0,
        16,
    )
    hpc.fuse_moe_mxfp8(*args)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = hpc.fuse_moe_mxfp8(*args)
    topk_ids.copy_(
        torch.rand((64, 16), device="cuda").argsort(-1, descending=True)[:, :8].to(torch.int32)
    )
    graph.replay()
    torch.cuda.synchronize()
    expected = torch_ref(x, w_gu, w_dn, topk_ids, topk_scale, None, 0, float("inf"))
    torch.testing.assert_close(
        out.float(), expected, rtol=0.02, atol=0.02 * expected.abs().max().item()
    )
