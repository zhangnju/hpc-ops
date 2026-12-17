"""bf16 GEMMs: hpc gemm_bf16xfp32 (router) and gated_mla_gemm vs AITER gemm_a16w16 and FlyDSL gemm_a16w16_gfx950 (+ torch F.linear bf16 for context).
usage: c4_bf16.py router|gated [--aiter-path DIR] [--flydsl-path DIR] [--hpc-path DIR]
Weights rotated to span >=1 GiB (cold caches) for every library.  Time = CUDA-graph GPU time per call (gt.py).
"""

import sys

from common import *

benchenv.need_aiter()
benchenv.need_flydsl()
import torch, aiter

hpc = use_hpc()
from aiter.tuned_gemm import gemm_a16w16 as aiter_gemm
import torch.nn.functional as F
from gt import measure, graph_us
from kernels.gemm.gemm_a16w16_gfx950 import gemm_a16w16 as fly_gemm

which = sys.argv[1]
bf = torch.bfloat16
torch.manual_seed(0)
# (bm,bn,bk,stages,split_k,m_waves,n_waves,k_waves,group_m,hti): from FlyDSL's own tests' per-m policies
FLY_CFGS = [
    (16, 16, 256, 4, 1, 1, 1, 2, 4, False),
    (16, 64, 256, 2, 1, 1, 2, 2, 4, False),
    (16, 64, 256, 2, 4, 1, 2, 1, 0, False),
    (16, 32, 256, 4, 1, 1, 2, 2, 4, False),
    (32, 32, 128, 6, 1, 2, 2, 1, 4, False),
    (32, 64, 128, 5, 1, 2, 2, 1, 4, False),
    (32, 64, 64, 5, 8, 2, 2, 1, 0, False),
    (64, 64, 128, 4, 1, 4, 2, 1, 0, False),
    (64, 128, 64, 5, 1, 2, 4, 1, 4, False),
    (128, 128, 64, 4, 1, 2, 4, 1, 4, False),
    (256, 256, 64, 2, 1, 2, 4, 1, 4, True),
    (256, 128, 64, 3, 1, 4, 2, 2, 0, False),
    (256, 256, 64, 2, 1, 2, 4, 1, 0, False),
]


def kw(c):
    return dict(
        block_m=c[0],
        block_n=c[1],
        block_k=c[2],
        stages=c[3],
        split_k=c[4],
        m_waves=c[5],
        n_waves=c[6],
        k_waves=c[7],
        group_m=c[8],
        use_half_tile_interleaved=c[9],
    )


def fly_best(xs, ws, out_dtype, truth):
    """sweep FLY_CFGS; returns (best_us, cfg, results, y) ; xs: x, ws: list of w [N,K] (we pass w.t() => 'nt')."""
    x = xs
    res = {}
    best = None
    for c in FLY_CFGS:
        try:
            fs = [
                (
                    lambda w=w: fly_gemm(
                        x, w.t(), user_kwargs=kw(c), layout="nt", out_dtype=out_dtype
                    )
                )
                for w in ws
            ]
            y = fs[0]()
            torch.cuda.synchronize()
            e = ((y.double() - truth).norm() / truth.norm()).item()
            if e > 0.02:
                res[str(c)] = f"WRONG rel={e:.3g}"
                continue
            t = graph_us(fs)
            res[str(c)] = t
            if best is None or t < best[0]:
                best = (t, c, y, fs)
        except Exception as e:
            res[str(c)] = f"{type(e).__name__}"
    return best, res


def rot(nbytes, cap=512):
    return int(min(cap, max(2, -(-(1 << 30) // nbytes))))


if which == "router":
    K = 4096
    for n in (192, 2048):
        R = rot(n * K * 4)
        w32 = [torch.randn(n, K, device="cuda") for _ in range(R)]
        wh = [w.to(bf) for w in w32]
        wl = [((w - h.float()) * 256).to(bf) for w, h in zip(w32, wh)]
        for m in (1, 16, 64, 256, 1024, 4096, 32768):
            x = torch.randn(m, K, device="cuda").to(bf)
            xd = x.double()
            truth = xd @ w32[0].double().t()
            truth_bf = xd @ wh[0].double().t()
            rel = lambda o, t: ((o.double() - t).norm() / t.norm()).item()
            fl2, fl1 = 4 * m * n * K, 2 * m * n * K
            by_ours = 2 * n * K * 2 + m * K * 2 + m * n * 4
            by_ref = n * K * 2 + m * K * 2 + m * n * 2
            ours = [
                (lambda h=h, l=l: hpc.gemm_bf16xfp32(x, h, l, 1 / 256, True, True))
                for h, l in zip(wh, wl)
            ]
            ours_b = [
                (lambda h=h, l=l: hpc.gemm_bf16xfp32(x, h, l, 1 / 256, False, True))
                for h, l in zip(wh, wl)
            ]
            rows = {
                "ours_fp32out": (ours, fl2, by_ours, 2),
                "ours_bf16out": (ours_b, fl2, by_ours - m * n * 2, 2),
                "aiter_a16w16": ([(lambda h=h: aiter_gemm(x, h)) for h in wh], fl1, by_ref, 1),
                "torch_bf16_linear": ([(lambda h=h: F.linear(x, h)) for h in wh], fl1, by_ref, 1),
            }
            for name, (fs, fl, by, nmm) in rows.items():
                try:
                    o = fs[0]()
                    torch.cuda.synchronize()
                    t = measure(fs)
                    emit(
                        op=name,
                        n=n,
                        K=K,
                        m=m,
                        R=R,
                        eager_us=t["eager"],
                        graph_us=t["graph"],
                        flops_counted=fl,
                        tf=fl / t["graph"] / 1e6,
                        rel_l2_vs_fp32_truth=rel(o, truth),
                        rel_l2_vs_bf16w_truth=rel(o, truth_bf),
                        roof=roofline(fl, by, t["graph"], BF16_PEAK),
                    )
                except Exception as e:
                    emit(op=name, n=n, K=K, m=m, error=f"{type(e).__name__}: {str(e)[:150]}")
            try:
                best, res = fly_best(x, wh, torch.float32, truth_bf)
                t, c, y, _ = best
                emit(
                    op="flydsl_a16w16_fp32out",
                    n=n,
                    K=K,
                    m=m,
                    R=R,
                    graph_us=t,
                    cfg=c,
                    tf=fl1 / t / 1e6,
                    rel_l2_vs_fp32_truth=rel(y, truth),
                    rel_l2_vs_bf16w_truth=rel(y, truth_bf),
                    roof=roofline(fl1, by_ref + m * n * 2, t, BF16_PEAK),
                    all_cfgs=res,
                )
            except Exception as e:
                emit(
                    op="flydsl_a16w16_fp32out",
                    n=n,
                    K=K,
                    m=m,
                    error=f"{type(e).__name__}: {str(e)[:150]}",
                )
else:
    n, K = 16384, 6144
    R = rot(n * K * 2)
    ws = [torch.randn(n, K, device="cuda").to(bf) for _ in range(R)]
    for m in (16, 64, 256, 1024, 4096, 16384):
        x = torch.randn(m, K, device="cuda").to(bf)
        x2 = torch.randn(m, n, device="cuda").to(bf)
        g = x.double() @ ws[0].double().t()
        truth = x2.double() * torch.sigmoid(g)
        rel = lambda o, t: ((o.double() - t).norm() / t.norm()).item()
        fl = 2 * m * n * K
        by = n * K * 2 + m * K * 2 + m * n * 2 * 2
        gate = lambda yg, x2=x2: x2 * torch.sigmoid(yg)
        rows = {
            "ours_gated_mla_gemm": [(lambda w=w: hpc.gated_mla_gemm(x, w, x2)) for w in ws],
            "aiter_a16w16+gate(torch)": [(lambda w=w: gate(aiter_gemm(x, w))) for w in ws],
            "aiter_a16w16_gemm_only": [(lambda w=w: aiter_gemm(x, w)) for w in ws],
            "torch_bf16+gate": [(lambda w=w: gate(F.linear(x, w))) for w in ws],
            "torch_bf16_gemm_only": [(lambda w=w: F.linear(x, w)) for w in ws],
        }
        for name, fs in rows.items():
            try:
                o = fs[0]()
                torch.cuda.synchronize()
                t = measure(fs)
                gated = "gemm_only" not in name
                emit(
                    op=name,
                    n=n,
                    K=K,
                    m=m,
                    R=R,
                    eager_us=t["eager"],
                    graph_us=t["graph"],
                    tf=fl / t["graph"] / 1e6,
                    rel_l2_f64=rel(o, truth) if gated else rel(o, g),
                    roof=roofline(fl, by if gated else by - m * n * 2, t["graph"], BF16_PEAK),
                )
            except Exception as e:
                emit(op=name, n=n, K=K, m=m, error=f"{type(e).__name__}: {str(e)[:150]}")
        try:
            best, res = fly_best(x, ws, bf, g)
            t, c, y, _ = best
            yg = gate(y)
            torch.cuda.synchronize()
            fs = [
                (lambda w=w, c=c: gate(fly_gemm(x, w.t(), user_kwargs=kw(c), layout="nt")))
                for w in ws
            ]
            tg = graph_us(fs)
            emit(
                op="flydsl_a16w16_gemm_only",
                n=n,
                K=K,
                m=m,
                R=R,
                graph_us=t,
                cfg=c,
                tf=fl / t / 1e6,
                rel_l2_f64=rel(y, g),
                roof=roofline(fl, by - m * n * 2, t, BF16_PEAK),
                all_cfgs=res,
            )
            emit(
                op="flydsl_a16w16+gate(torch)",
                n=n,
                K=K,
                m=m,
                R=R,
                graph_us=tg,
                cfg=c,
                tf=fl / tg / 1e6,
                rel_l2_f64=rel(yg, truth),
                roof=roofline(fl, by, tg, BF16_PEAK),
            )
        except Exception as e:
            emit(
                op="flydsl_a16w16_gemm_only",
                n=n,
                K=K,
                m=m,
                error=f"{type(e).__name__}: {str(e)[:150]}",
            )
