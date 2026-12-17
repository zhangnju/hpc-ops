"""hpc blocksparse fp8 prefill (no AITER/FlyDSL equivalent with the same block-mask contract). Roofline only.
Reference for the dense point: hpc dense fp8 and (optionally) AITER/FlyDSL dense fp8 are in the prefill table.
Also verifies blocksparse output against a float64 masked reference once (S=2048, keep=0.5).
usage: bench_blocksparse.py [--out-dir DIR] [--hpc-path DIR]"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

hpc = use_hpc()
HQ, HKV, D, BS, B = 32, 4, 128, 64, 1
OUT = os.path.join(benchenv.out_dir("attention"), "blocksparse_fp8_hpc.jsonl")
one = torch.ones(1, device="cuda")
QT = hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR


def setup(S):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = (torch.randn(B, S, HQ, D, device="cuda", generator=g) / 3).to(FP8)
    k = (torch.randn(B, S, HKV, D, device="cuda", generator=g) / 3).to(FP8)
    v = torch.randn(B, S, HKV, D, device="cuda", generator=g).to(FP8)
    nb = S // BS
    pool = B * nb
    table = torch.randperm(pool, device="cuda").to(torch.int32).view(B, nb)
    kc = torch.empty(pool, BS, HKV, D, dtype=FP8, device="cuda")
    vc = torch.empty_like(kc)
    kc[table.long().flatten()] = k.reshape(pool, BS, HKV, D)
    vc[table.long().flatten()] = v.reshape(pool, BS, HKV, D)
    cu = torch.tensor([0, S], dtype=torch.int32, device="cuda")
    kv = torch.full((B,), S, dtype=torch.int32, device="cuda")
    qs = torch.ones(B, HQ, S, device="cuda")
    return q, k, v, q.reshape(S, HQ, D), kc, vc, table, cu, kv, qs


def mk_mask(S, keep, seed=0):
    nt = S // 128
    g = torch.Generator(device="cuda").manual_seed(seed)
    mask = (torch.rand((B, HQ, nt, nt), device="cuda", generator=g) < keep).to(torch.uint8)
    idx = torch.arange(nt, device="cuda")
    mask[:, :, idx, idx] = 1
    tril = torch.tril(torch.ones(nt, nt, dtype=torch.bool, device="cuda"))
    active = mask.bool() & tril
    return mask, active, nt


# verify
S = 2048
q, k, v, q2, kc, vc, table, cu, kv, qs = setup(S)
mask, active, nt = mk_mask(S, 0.5)
o = hpc.attention_with_kvcache_blocksparse_prefill_fp8(
    q2, kc, vc, qs, one, one, cu, table, kv, S, quant_type=QT, block_mask=mask
)
# reference: 128x128 block mask (+ causal inside diagonal blocks)
qf, kf, vf = q.double(), k.double(), v.double()
ref = torch.empty(1, S, HQ, D, dtype=torch.float64, device="cuda")
g = HQ // HKV
tri = torch.tril(torch.ones(S, S, dtype=torch.bool, device="cuda"))
for h in range(HQ):
    s = (qf[0, :, h] @ kf[0, :, h // g].T) * D**-0.5
    m = active[0, h].repeat_interleave(128, 0).repeat_interleave(128, 1) & tri
    s = s.masked_fill(~m, float("-inf"))
    ref[0, :, h] = torch.softmax(s, -1) @ vf[0, :, h // g]
emit(OUT, dict(op="blocksparse_verify", S=S, keep=0.5, **metrics(o.reshape(1, S, HQ, D), ref)))
for S in (8192, 16384, 32768):
    q, k, v, q2, kc, vc, table, cu, kv, qs = setup(S)
    f = lambda: hpc.attention_with_kvcache_prefill_fp8(
        q2, kc, vc, qs, one, one, cu, table, kv, S, quant_type=QT
    )
    td = bench_graph(f) * 1e3
    fl_dense = 4.0 * B * HQ * S * S * D / 2
    emit(
        OUT,
        dict(
            op="blocksparse_fp8",
            variant="dense_fp8_ref",
            S=S,
            keep=1.0,
            us=td,
            tflops=fl_dense / td / 1e6,
            roof_pct=100 * fl_dense / td / 1e6 / CEIL_FP8_TF,
        ),
    )
    for keep in (1.0, 0.5, 0.25, 0.1):
        mask, active, nt = mk_mask(S, keep)
        fb = lambda: hpc.attention_with_kvcache_blocksparse_prefill_fp8(
            q2, kc, vc, qs, one, one, cu, table, kv, S, quant_type=QT, block_mask=mask
        )
        tb = bench_graph(fb) * 1e3
        # effective flops: active 128x128 blocks (full block flops, diagonal blocks are half-masked -> count 0.5)
        nact = float(active.sum())
        ndiag = B * HQ * nt
        eff_blocks = nact - 0.5 * ndiag
        fl = eff_blocks * 4.0 * 128 * 128 * D
        causal_blocks = B * HQ * (nt * (nt + 1) / 2 - 0.5 * nt)
        emit(
            OUT,
            dict(
                op="blocksparse_fp8",
                variant="blocksparse",
                S=S,
                keep=keep,
                active_frac=nact / (B * HQ * nt * (nt + 1) / 2),
                us=tb,
                eff_tflops=fl / tb / 1e6,
                roof_pct=100 * fl / tb / 1e6 / CEIL_FP8_TF,
                speedup_vs_dense=td / tb,
                timing="do_bench_cudagraph",
            ),
        )
