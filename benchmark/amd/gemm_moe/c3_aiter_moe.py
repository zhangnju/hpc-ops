"""AITER fused_moe a8w8, H=7168 I=2048 topk=8, graph/eager GPU time (same gt.py method as hpc-ops).
usage: c3_aiter_moe.py <per_tensor|per_token|blockscale> E T [T ...] [--aiter-path DIR]
blockscale = per_128x128 weights / per-1x128 activations (same scale granularity as hpc fuse_moe_blockwise_fp8, but AITER quantizes bf16 x inside the op).
Accuracy: float64 rel-L2 vs a dequantized-weight fp64 MoE reference on bf16 x at T=16, E<=32 (includes AITER's activation quantization error).
"""

import sys
from common import *

benchenv.need_aiter()
import torch, aiter
from aiter import dtypes
from aiter.fused_moe import fused_moe, fused_topk
from aiter.ops.shuffle import shuffle_weight
from gt import measure

mode, E = sys.argv[1], int(sys.argv[2])
Ts = [int(a) for a in sys.argv[3:]]
topk, H, I = 8, 7168, 2048
qt = {
    "per_tensor": aiter.QuantType.per_Tensor,
    "per_token": aiter.QuantType.per_Token,
    "blockscale": aiter.QuantType.per_1x128,
}[mode]
dt = torch.bfloat16
torch.manual_seed(0)
fp8 = dtypes.fp8
w1q = torch.randn(E, 2 * I, H, device="cuda").to(fp8)
w2q = torch.randn(E, H, I, device="cuda").to(fp8)
if mode == "per_tensor":
    w1s = torch.rand(E, 1, device="cuda") * 0.02 + 0.01
    w2s = torch.rand(E, 1, device="cuda") * 0.02 + 0.01
elif mode == "per_token":
    w1s = torch.rand(E, 2 * I, 1, device="cuda") * 0.02 + 0.01
    w2s = torch.rand(E, H, 1, device="cuda") * 0.02 + 0.01
else:
    w1s = torch.rand(E, 2 * I // 128, H // 128, device="cuda") + 0.5
    w2s = torch.rand(E, H // 128, I // 128, device="cuda") + 0.5
w1k, w2k = shuffle_weight(w1q, (16, 16)), shuffle_weight(w2q, (16, 16))


def dq(w, s):
    if mode == "blockscale":
        return w.double() * s.double().repeat_interleave(128, 1).repeat_interleave(128, 2)
    return w.double() * s.double().view(w.shape[0], -1, 1)


def ref_moe(x, tw, ti):
    y = torch.zeros(x.shape[0], H, dtype=torch.float64, device="cuda")
    for e in range(E):
        tk, sl = (ti == e).nonzero(as_tuple=True)
        if tk.numel() == 0:
            continue
        h = x[tk].double() @ dq(w1q[e : e + 1], w1s[e : e + 1])[0].t()
        g, u = h.chunk(2, 1)
        o = (torch.nn.functional.silu(g) * u) @ dq(w2q[e : e + 1], w2s[e : e + 1])[0].t()
        y.index_add_(0, tk, o * tw[tk, sl].double()[:, None])
    return y


def run(x, tw, ti):
    return fused_moe(
        x,
        w1k,
        w2k,
        tw,
        ti,
        w1_scale=w1s,
        w2_scale=w2s,
        quant_type=qt,
        activation=aiter.ActivationType.Silu,
        doweight_stage1=False,
    )


if E <= 32:
    x = torch.randn(16, H, dtype=dt, device="cuda") / 10
    score = torch.randn(16, E, dtype=dt, device="cuda")
    tw, ti = fused_topk(x, score, topk, True)
    o = run(x, tw, ti).double()
    r = ref_moe(x, tw, ti)
    emit(
        op="check",
        mode=mode,
        E=E,
        T=16,
        rel_l2_f64=((o - r).norm() / r.norm()).item(),
        cos=torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item(),
    )
for T in Ts:
    x = torch.randn(T, H, dtype=dt, device="cuda") / 10
    score = torch.randn(T, E, dtype=dt, device="cuda")
    tw, ti = fused_topk(x, score, topk, True)
    f = lambda: run(x, tw, ti)
    try:
        f()
        torch.cuda.synchronize()
        r = measure([f])
        fl = 2 * T * topk * 3 * H * I
        Et = E * (1 - (1 - topk / E) ** T)
        emit(
            op="aiter_fused_moe_" + mode,
            E=E,
            T=T,
            eager_us=r["eager"],
            graph_us=r["graph"],
            graph_tf=fl / r["graph"] / 1e6,
            roof=roofline(fl, Et * 3 * H * I + T * H * 2 + T * H * 2, r["graph"]),
            errs={k: v for k, v in r.items() if k.endswith("_err")},
        )
    except Exception as e:
        emit(op="aiter_fused_moe_" + mode, E=E, T=T, error=f"{type(e).__name__}: {str(e)[:200]}")
