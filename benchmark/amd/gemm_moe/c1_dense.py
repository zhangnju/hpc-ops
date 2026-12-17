"""Dense FP8 blockwise GEMM (fp32 128x128 scales, same convention for every library), G=1:
ours (hpc.group_gemm_blockwise_fp8, snapshot) vs AITER gemm_a8w8_blockscale backends (ck/asm/triton/flydsl).
usage: c1_dense.py N K m [m ...] [--warm] [--aiter-path DIR] [--flydsl-path DIR] [--hpc-path DIR]
output: one JSON line per (backend, m) on stdout.  --warm keeps a single weight copy (hot caches).
"""

import json
import sys

from common import *

benchenv.need_aiter()
import torch, aiter

hpc = use_hpc()
WARM = "--warm" in sys.argv
if WARM:
    sys.argv.remove("--warm")
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_flydsl
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    kernel_fits_shape,
    kernelInstance,
)
from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import gemm_a8w8_blockscale_preshuffle
from gt import measure

N, K = int(sys.argv[1]), int(sys.argv[2])
fp8 = torch.float8_e4m3fn
bf = torch.bfloat16
torch.manual_seed(0)
R = (
    1 if WARM else int(min(40, max(2, -(-(1 << 30) // (N * K)))))
)  # weight copies so the rotation spans ~1 GiB (cold caches)
w0 = torch.randn(N, K, device="cuda").to(fp8)
ws = torch.rand(N // 128, K // 128, device="cuda") + 0.5
ws_ours = torch.zeros(1, N // 128, (K // 128 + 3) // 4 * 4, device="cuda")
ws_ours[0, :, : K // 128] = ws
ws_list = [w0.clone() for _ in range(R)]
wshuf_list = [shuffle_weight(w, layout=(16, 16)) for w in ws_list]
fl_name = kernelInstance(True).name
for m in [int(a) for a in sys.argv[3:]]:
    x = torch.randn(m, K, device="cuda").to(fp8)
    xs = torch.rand(m, K // 128, device="cuda") + 0.5  # [m, K/128] (AITER layout)
    xs_t = xs.transpose(0, 1).contiguous().view(*xs.shape)  # memory layout [K/128, m]
    mp = -(-m // 64) * 64 if m > 48 else -(-m // 8) * 8
    xs_ours = torch.zeros(K // 128, mp, device="cuda")
    xs_ours[:, :m] = xs.t()
    seq = torch.tensor([m], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, m], dtype=torch.int32, device="cuda")
    ref = (x.double() * xs.double().repeat_interleave(128, 1)) @ (
        w0.double() * ws.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    ).t()
    flops = 2 * m * N * K
    out_buf = torch.empty(m, N, dtype=bf, device="cuda")
    B = {}
    B["ours"] = [
        (
            lambda w=w: hpc.group_gemm_blockwise_fp8(
                x, w[None], seq, cu, xs_ours, ws_ours, num_seq_per_group_avg=m
            )
        )
        for w in ws_list
    ]
    B["aiter_ck"] = [
        (lambda w=w: aiter.gemm_a8w8_blockscale_bpreshuffle(x, w, xs_t, ws, bf)) for w in wshuf_list
    ]
    B["aiter_ck_plain"] = [
        (lambda w=w: aiter.gemm_a8w8_blockscale(x, w, xs, ws, bf)) for w in ws_list
    ]
    B["aiter_asm"] = [
        (
            lambda w=w: aiter.gemm_a8w8_blockscale_bpreshuffle_asm(
                x, w, torch.empty(m, N, dtype=bf, device="cuda"), xs_t, ws
            )
        )
        for w in wshuf_list
    ]
    B["aiter_triton"] = [
        (
            lambda w=w: gemm_a8w8_blockscale_preshuffle(
                x, w.reshape(N // 16, K * 16), xs_t, ws, dtype=bf, backend=None
            )
        )
        for w in wshuf_list
    ]
    if get_gfx() == "gfx950" and kernel_fits_shape(kernelInstance(True), m, N, K, get_gfx()):
        B["aiter_flydsl"] = [
            (
                lambda w=w: gemm_a8w8_blockscale_flydsl(
                    x,
                    w,
                    xs_t,
                    ws,
                    torch.empty(m, N, dtype=bf, device="cuda"),
                    {"kernelName": fl_name},
                    True,
                )
            )
            for w in wshuf_list
        ]
    for name, fs in B.items():
        try:
            o = fs[0]()
            torch.cuda.synchronize()
            cos = torch.nn.functional.cosine_similarity(
                o.double().flatten(), ref.flatten(), dim=0
            ).item()
            rel = ((o.double() - ref).norm() / ref.norm()).item()
            r = measure(fs)
            row = dict(
                backend=name,
                N=N,
                K=K,
                m=m,
                R=R,
                cos=round(cos, 6),
                rel_l2_f64=rel,
                eager_us=r["eager"],
                graph_us=r["graph"],
                prof_us=r.get("prof"),
                graph_tf=flops / r["graph"] / 1e6,
                roof=roofline(flops, N * K + m * K + m * N * 2, r["graph"]),
                errs={k: v for k, v in r.items() if k.endswith("_err")},
            )
        except Exception as e:
            row = dict(backend=name, N=N, K=K, m=m, error=f"{type(e).__name__}: {str(e)[:120]}")
        print(json.dumps(row), flush=True)
