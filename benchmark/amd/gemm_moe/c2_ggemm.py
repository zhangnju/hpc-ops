"""hpc-ops grouped FP8 GEMMs (pertensor / blockwise / legacy group_gemm_fp8), uniform m per group, graph+eager GPU time.
usage: c2_ggemm.py G N K rot m [m ...] [--hpc-path DIR]   rot=1: rotate weight copies to span >= 1 GiB (cold caches); rot=0: single copy (same as the earlier FlyDSL-comparable runs)
Accuracy (float64 rel-L2 vs dequantized per-group reference) is emitted once per op at the first m.
"""

import sys
from common import *
import torch

hpc = use_hpc()
from gt import measure

G, N, K, rot = [int(a) for a in sys.argv[1:5]]
ms = [int(a) for a in sys.argv[5:]]
fp8 = torch.float8_e4m3fn
torch.manual_seed(0)
R = int(min(8, max(1, -(-(1 << 30) // (G * N * K))))) if rot else 1
ws_ = [(torch.randn(G, N, K, device="cuda") / 4).to(fp8) for _ in range(R)]
kb = (K // 128 + 3) // 4 * 4
wsc = torch.rand(G, N // 128, kb, device="cuda") + 0.5
ys = torch.rand(G, device="cuda") + 0.5
first = True
for m in ms:
    tile = next((s for s in (8, 16, 32, 48) if m <= s), 64)
    mp = (m + tile - 1) // tile * tile
    seq = torch.full((G,), m, dtype=torch.int32, device="cuda")
    cu = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), seq]), 0).to(
        torch.int32
    )
    x = (torch.randn(G * m, K, device="cuda") / 4).to(fp8)
    xs = torch.rand(K // 128, G * mp, device="cuda") + 0.5
    fl = 2 * G * m * N * K
    by = G * N * K + G * m * K + G * m * N * 2
    ops = {
        "blockwise": [
            (
                lambda w=w: hpc.group_gemm_blockwise_fp8(
                    x, w, seq, cu, xs, wsc, num_seq_per_group_avg=m
                )
            )
            for w in ws_
        ],
        "pertensor": [
            (lambda w=w: hpc.group_gemm_pertensor_fp8(x, w, seq, cu, ys, num_seq_per_group_avg=m))
            for w in ws_
        ],
        "legacy_fp8": [
            (lambda w=w: hpc.group_gemm_fp8(x, w, seq, cu, ys, num_seq_per_group_avg=m))
            for w in ws_
        ],
    }
    if first:
        xd = x.double().view(G, m, K)
        refs = {
            "pertensor": torch.stack(
                [(xd[g] @ ws_[0][g].double().t()) * ys[g].double() for g in range(G)]
            ).view(G * m, N)
        }
        refs["legacy_fp8"] = refs["pertensor"]
        refs["blockwise"] = torch.stack(
            [
                (
                    (xd[g] * xs[:, g * mp : g * mp + m].t().double().repeat_interleave(128, 1))
                    @ (
                        ws_[0][g].double()
                        * wsc[g, :, : K // 128]
                        .double()
                        .repeat_interleave(128, 0)
                        .repeat_interleave(128, 1)
                    ).t()
                )
                for g in range(G)
            ]
        ).view(G * m, N)
    for name, fs in ops.items():
        try:
            o = fs[0]()
            torch.cuda.synchronize()
            rel = None
            if first:
                r = refs[name]
                rel = ((o.double() - r).norm() / r.norm()).item()
            t = measure(fs)
            emit(
                op="ours_" + name,
                G=G,
                N=N,
                K=K,
                m=m,
                R=R,
                eager_us=t["eager"],
                graph_us=t["graph"],
                graph_tf=fl / t["graph"] / 1e6,
                rel_l2_f64=rel,
                roof=roofline(fl, by, t["graph"]),
                errs={k: v for k, v in t.items() if k.endswith("_err")},
            )
        except Exception as e:
            emit(op="ours_" + name, G=G, N=N, K=K, m=m, error=f"{type(e).__name__}: {str(e)[:150]}")
    first = False
