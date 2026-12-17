"""hpc fuse_moe_mxfp8 (mxfp8 and mxfp4 weights): graph/eager GPU time + roofline. H=7168 I=2048 E=32 topk=8. usage: c5_mxfp8.py T [T ...] [--hpc-path DIR]
Accuracy: float64 rel-L2 vs the upstream torch_ref at the first T<=... (checked at a small T=64 with H=1024 I=384 E=16 via the test's make_inputs).
"""

import sys
from common import *

sys.path.insert(0, benchenv.tests_dir())
import torch

hpc = use_hpc()
from gt import measure
from test_fuse_moe_mxfp8 import make_inputs, to_layout_128x4, interleave_gate_up, torch_ref


def args_of(x, w_gu, w_dn, ids, sc, E):
    return (
        x[0],
        x[1],
        interleave_gate_up(w_gu[0]),
        to_layout_128x4(interleave_gate_up(w_gu[1])),
        w_dn[0],
        to_layout_128x4(w_dn[1]),
        ids,
        sc,
        0,
        E,
    )


for fp4 in (False, True):
    x, w_gu, w_dn, ids, sc = make_inputs(64, 1024, 384, 16, 16, w_fp4=fp4)
    o = hpc.fuse_moe_mxfp8(*args_of(x, w_gu, w_dn, ids, sc, 16)).double()
    r = torch_ref(x, w_gu, w_dn, ids, sc, None, 0, float("inf")).double()
    emit(
        op="check",
        fp4=fp4,
        shape="T64 H1024 I384 E16",
        rel_l2_f64=((o - r).norm() / r.norm()).item(),
    )
H, I, E, topk = 7168, 2048, 32, 8
for fp4 in (False, True):
    for T in [int(a) for a in sys.argv[1:]]:
        x, w_gu, w_dn, ids, sc = make_inputs(T, H, I, E, E, w_fp4=fp4)
        a = args_of(x, w_gu, w_dn, ids, sc, E)
        f = lambda: hpc.fuse_moe_mxfp8(*a)
        f()
        torch.cuda.synchronize()
        r = measure([f], "")
        fl = 2 * T * topk * 3 * H * I
        wb = (
            E * 3 * H * I * (0.5 if fp4 else 1.0) * (1 + 1 / 16 if False else 1.0)
            + E * 3 * H * I / 32
        )  # weights + UE8M0 scales
        Et = E * (1 - (1 - topk / E) ** T)
        by = Et / E * wb + T * H * (1 + 1 / 32) + T * H * 2
        emit(
            op="ours_fuse_moe_mxfp8",
            w="fp4" if fp4 else "fp8",
            T=T,
            eager_us=r["eager"],
            graph_us=r["graph"],
            graph_tf=fl / r["graph"] / 1e6,
            roof=roofline(fl, by, r["graph"], FP8_PEAK),
            errs={k: v for k, v in r.items() if k.endswith("_err")},
        )
        del x, w_gu, w_dn, a
