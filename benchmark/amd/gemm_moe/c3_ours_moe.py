"""hpc-ops fuse_moe_pertensor_fp8 / fuse_moe_blockwise_fp8: graph/eager GPU time, H=7168 I=2048 topk=8.
usage: c3_ours_moe.py <pertensor|blockwise> E T [T ...] [--hpc-path DIR]     (accuracy check: float64 rel-L2 vs the tests' naive reference at T=16, E<=32)
"""

import sys
from common import *
import torch
from gt import measure

mode, E = sys.argv[1], int(sys.argv[2])
Ts = [int(a) for a in sys.argv[3:]]
topk, H, I = 8, 7168, 2048
fp8 = torch.float8_e4m3fn
torch.manual_seed(0)
gw = torch.randn(E, 2 * I, H, device="cuda").to(fp8)
dw = torch.randn(E, H, I, device="cuda").to(fp8)
kb = lambda k: (k // 128 + 3) // 4 * 4
if mode == "blockwise":
    gws = torch.rand(E, 2 * I // 128, kb(H), device="cuda") + 0.5
    dws = torch.rand(E, H // 128, kb(I), device="cuda") + 0.5
else:
    gs = torch.rand(E, device="cuda") * 0.02 + 0.01
    ds = torch.rand(E, device="cuda") * 0.02 + 0.01


def inputs(T):
    ids = torch.rand(T, E, device="cuda").argsort(-1)[:, :topk].to(torch.int32).contiguous()
    sc = torch.rand(T, topk, device="cuda")
    sc = sc / sc.sum(1, keepdim=True)
    x = (torch.randn(T, H, device="cuda") / 10).to(fp8)
    if mode == "blockwise":
        xs = torch.rand(T, H // 128, device="cuda") + 0.5
        return (
            x,
            xs,
            ids,
            sc,
            (lambda: hpc.fuse_moe_blockwise_fp8(x, xs, gw, gws, dw, dws, ids, sc, 0, E)),
        )
    return (
        x,
        None,
        ids,
        sc,
        (
            lambda: hpc.fuse_moe_pertensor_fp8(
                x, gw, dw, gs, ds, torch.ones(1, device="cuda"), ids, sc, 0, E
            )
        ),
    )


hpc = use_hpc()
sys.path.insert(0, benchenv.tests_dir())
if E <= 32:
    Tc = 16
    x, xs, ids, sc, f = inputs(Tc)
    out = f()
    torch.cuda.synchronize()
    if mode == "blockwise":
        from test_fuse_moe_blockwise import naive_fuse_moe_blockwise_fp8

        ref = naive_fuse_moe_blockwise_fp8(x, xs, gw, gws, dw, dws, ids, sc, 0, E)
    else:
        from test_fuse_moe_pertensor import naive_fuse_moe_pertensor_fp8

        ref = naive_fuse_moe_pertensor_fp8(
            x, gw, dw, gs, ds, torch.ones(1, device="cuda"), ids, sc, 0
        )
    o, r = out.double(), ref.double()
    emit(
        op="check",
        mode=mode,
        E=E,
        T=Tc,
        rel_l2_f64=((o - r).norm() / r.norm()).item(),
        cos=torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item(),
    )
for T in Ts:
    x, xs, ids, sc, f = inputs(T)
    f()
    torch.cuda.synchronize()
    r = measure([f])
    fl = 2 * T * topk * 3 * H * I
    Et = E * (1 - (1 - topk / E) ** T)
    by = Et * 3 * H * I + T * H + T * H * 2
    emit(
        op="ours_moe_" + mode,
        E=E,
        T=T,
        eager_us=r["eager"],
        graph_us=r["graph"],
        graph_tf=fl / r["graph"] / 1e6,
        E_touched=Et,
        roof=roofline(fl, by, r["graph"]),
        errs={k: v for k, v in r.items() if k.endswith("_err")},
    )
