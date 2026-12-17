"""Decode benchmark. usage: bench_decode.py LIB MODE [verify] [--out-dir DIR] [--cases B:ctx:mtp,...]
                                 [--hpc-path DIR] [--aiter-path DIR] [--flydsl-path DIR]
LIB: hpc | aiter_asm | aiter_hip | flydsl     MODE: bf16 | fp8 (per-tensor) | fp8tok (per-token K)
Timing: CUDA graph over R rotating KV copies (R*kv >= ~1.5 GB so MALL cannot serve re-reads), us per launch = replay/R.
Shapes HQ32/HKV4/D128. mtp=m  <=> qlen = m+1 query tokens per request. KV bytes = 2*B*ctx*HKV*D*elem (scales excluded).
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

lib, mode = sys.argv[1], sys.argv[2]
verify = len(sys.argv) > 3 and sys.argv[3] == "verify"
HQ, HKV, D = 32, 4, 128
OUT = os.path.join(
    benchenv.out_dir("attention"), f"decode_{mode}_{lib}{'_verify' if verify else ''}.jsonl"
)
fp8 = mode != "bf16"
esz = 1 if fp8 else 2
if lib == "hpc":
    hpc = use_hpc()
    BS = 64
elif lib.startswith("aiter"):
    benchenv.need_aiter()
    import aiter
    from aiter import dtypes
    from aiter import paged_attn as ops

    BS = 16
elif lib == "flydsl":
    benchenv.need_flydsl()
    benchenv.need_aiter()  # FlyDSL's test helpers import AITER
    BS = 1024
    from tests.kernels import test_pa as TP
    from kernels.attention.pa_decode_fp8 import (
        pa_decode_ps_launch,
        get_pa_metadata,
        get_recommended_splits,
    )


def rnd(shape, scale=1.0):
    t = torch.empty(shape, dtype=torch.bfloat16, device="cuda").normal_()
    if scale != 1.0:
        t.mul_(scale)
    return t.to(FP8) if fp8 else t


def asm_V_shuffle(VC):
    x = 16 // VC.element_size()
    nb, h, d, bs = VC.shape
    return VC.view(nb, h, d, bs // x, x).permute(0, 1, 3, 2, 4).contiguous()


def logical_to_layout(kl, vl, table):
    """kl/vl logical [B,ctx,HKV,D] -> paged caches of the chosen lib (zero padded)."""
    B, ctx = kl.shape[:2]
    nb = table.shape[1]
    pool = B * nb
    pad = nb * BS - ctx
    kp = torch.nn.functional.pad(kl, (0, 0, 0, 0, 0, pad)).reshape(B * nb, BS, HKV, D)
    vp = torch.nn.functional.pad(vl, (0, 0, 0, 0, 0, pad)).reshape(B * nb, BS, HKV, D)
    kc = torch.zeros(pool, BS, HKV, D, dtype=kl.dtype, device="cuda")
    vc = torch.zeros_like(kc)
    kc[table.long().flatten()] = kp
    vc[table.long().flatten()] = vp
    return kc, vc  # NHD [pool,BS,HKV,D]


def build(B, ctx, mtp, logical=None):
    """returns (make(i)->callable, out_getter-less) ; logical=(q,kl,vl) for verify"""
    qlen = mtp + 1
    nb = (ctx + BS - 1) // BS
    pool = B * nb
    table = torch.randperm(pool, device="cuda").to(torch.int32).view(B, nb)
    seq = torch.full((B,), ctx, dtype=torch.int32, device="cuda")
    if logical is not None:
        q = logical[0]
    else:
        q = (torch.randn(B * qlen, HQ, D, device="cuda") / 3).to(torch.bfloat16)
    if fp8:
        q = q.to(FP8).to(torch.bfloat16)  # fp8-representable q so every lib sees identical values
    qo = torch.arange(0, (B + 1) * qlen, qlen, dtype=torch.int32, device="cuda")
    scale = D**-0.5

    def kvpair(i):
        if logical is not None:
            kc, vc = logical_to_layout(logical[1], logical[2], table)
        else:
            kc = rnd((pool, BS, HKV, D), 0.5)
            vc = rnd((pool, BS, HKV, D))
        return kc, vc

    def make(i):
        kc, vc = kvpair(i)
        if lib == "hpc":
            if not fp8:
                return lambda: hpc.attention_decode_bf16(
                    q, kc, vc, table, seq, mtp=mtp, new_kv_included=True
                )
            q8 = q.to(FP8)
            qs = torch.ones(B, HQ, device="cuda")
            vs1 = torch.ones(1, device="cuda")
            if mode == "fp8":
                ks, vs, qt = (
                    torch.ones(1, device="cuda"),
                    vs1,
                    hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR,
                )
            else:
                rows = BS * 4 // D
                ks = (
                    torch.ones(pool, HKV, BS, device="cuda")
                    .view(FP8)
                    .reshape(pool, HKV, rows, D)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                )
                vs = torch.ones(HKV, device="cuda")
                qt = hpc.QuantType.QPERTOKEN_PERHEAD_KPERTOKEN_PERHEAD_VPERHEAD
                # NB: ks holds raw bytes of fp32 ones viewed as fp8 -> scale 1.0
            return lambda: hpc.attention_decode_fp8(
                q8, kc, vc, table, seq, qs, ks, vs, mtp=mtp, new_kv_included=True, quant_type=qt
            )
        if lib.startswith("aiter"):
            x = 16 // esz
            k = (
                kc.permute(0, 2, 3, 1)
                .reshape(pool, HKV, D // x, x, BS)
                .permute(0, 1, 2, 4, 3)
                .contiguous()
            )  # [pool,HKV,D/x,BS,x]
            v = vc.permute(0, 2, 3, 1).contiguous()  # [pool,HKV,D,BS]
            if lib == "aiter_asm":
                vsh = asm_V_shuffle(v)
                if not fp8:
                    return lambda: aiter.pa_fwd_asm(
                        q,
                        k,
                        vsh,
                        table,
                        seq,
                        table.stride(0),
                        qlen,
                        None,
                        None,
                        None,
                        qo if qlen > 1 else None,
                    )
                ksc = torch.ones((pool, HKV, BS), dtype=torch.float32, device="cuda")
                vsc = ksc.clone()
                return lambda: aiter.pa_fwd_asm(
                    q,
                    k,
                    vsh,
                    table,
                    seq,
                    table.stride(0),
                    qlen,
                    ksc,
                    vsc,
                    None,
                    qo if qlen > 1 else None,
                )
            if not fp8:
                one = torch.tensor(1.0, device="cuda")
                return lambda: ops.PagedAttention.forward_decode(
                    q, k, v, table, seq, ctx, "auto", HKV, scale, None, one, one, mtp=qlen
                )
            ksc = torch.ones((pool * BS, HKV), dtype=torch.float32, device="cuda")
            vsc = ksc.clone()
            return lambda: ops.PagedAttention.forward_decode(
                q, k, v, table, seq, ctx, "fp8", HKV, scale, None, ksc, vsc, mtp=qlen
            )
        if lib == "flydsl":
            x = 16
            k = (
                kc.permute(0, 2, 3, 1)
                .reshape(pool, HKV, D // x, x, BS)
                .permute(0, 1, 2, 4, 3)
                .contiguous()
            )  # [pool,HKV,D/16,BS,16]
            v = TP.shuffle_value_cache_layout(
                vc.permute(0, 2, 3, 1).contiguous()
            )  # [pool,HKV,BS/16,D,16]
            indptr = torch.zeros(B + 1, dtype=torch.int32, device="cuda")
            indptr[1:] = torch.cumsum(torch.full((B,), nb, device="cuda"), 0)
            pages = table.flatten().to(torch.int32)
            if mode == "fp8":
                ksc = torch.ones(1, dtype=torch.float32, device="cuda")
                vsc = torch.ones(1, dtype=torch.float32, device="cuda")
            else:
                ksc = torch.ones(pool, HKV, BS, 1, dtype=torch.float32, device="cuda")
                vsc = ksc.clone()
            out = torch.empty(B * qlen, HQ, D, dtype=torch.bfloat16, device="cuda")
            meta = get_pa_metadata(q, k, seq, indptr, HQ, HKV, per_token_kv=(mode == "fp8tok"))
            mpn = get_recommended_splits(
                B, HKV, BS // 256, sliding_window=0, context_partition_size=256, query_length=qlen
            )
            shp = (B, HKV, mpn, qlen * (HQ // HKV))
            es = torch.empty(shp, dtype=torch.float32, device="cuda")
            ml = torch.empty(shp, dtype=torch.float32, device="cuda")
            to = torch.empty(*shp, D, dtype=torch.bfloat16, device="cuda")

            def f():
                pa_decode_ps_launch(
                    out,
                    q,
                    k,
                    v,
                    seq,
                    pages,
                    indptr,
                    scale,
                    key_scale=ksc,
                    value_scale=vsc,
                    metadata=meta,
                    block_tables=table,
                    max_context_partition_num=mpn,
                    exp_sums=es,
                    max_logits=ml,
                    temporary_output=to,
                )
                return out

            return f

    return make, q


CASES = [
    (B, ctx, m)
    for m in (0, 2)
    for ctx in (2048, 4096, 8192, 16384, 32768)
    for B in (1, 8, 32, 64, 128, 256)
]
CASES = benchenv.filter_cases(CASES)
if verify:
    ref_cases = [(4, 2048, 0), (4, 2048, 2)]
    for B, ctx, mtp in ref_cases:
        rec = dict(op=f"decode_{mode}", lib=lib, B=B, ctx=ctx, mtp=mtp)
        try:
            qlen = mtp + 1
            g = torch.Generator(device="cuda").manual_seed(7)
            q = (torch.randn(B * qlen, HQ, D, device="cuda", generator=g) / 3).bfloat16()
            kl = torch.randn(B, ctx, HKV, D, device="cuda", generator=g) * 0.5
            vl = torch.randn(B, ctx, HKV, D, device="cuda", generator=g)
            kl = kl.to(FP8).bfloat16() if fp8 else kl.bfloat16()
            vl = vl.to(FP8).bfloat16() if fp8 else vl.bfloat16()
            if fp8:
                kl, vl = kl.to(FP8), vl.to(FP8)
            make, qq = build(B, ctx, mtp, (q, kl, vl))
            f = make(0)
            o = f()
            torch.cuda.synchronize()
            o = o[0] if isinstance(o, (tuple, list)) else o
            o = o.reshape(B, qlen, HQ, D)
            qr = qq.reshape(B, qlen, HQ, D)
            # candidate semantic: seq includes the qlen new tokens; query t sees ctx-(qlen-1-t) keys (causal inside the MTP window)
            ref = ref_attn_f64(qr, kl, vl, True)  # bottom-right aligned causal = that semantic
            rec.update(metrics(o, ref))
            # alt: every query sees all ctx keys
            ref2 = ref_attn_f64(qr, kl, vl, False)
            rec["alt_noncausal"] = metrics(o, ref2)
        except Exception as e:
            rec["error"] = repr(e)[:300]
        emit(OUT, rec)
    sys.exit(0)

for B, ctx, mtp in CASES:
    qlen = mtp + 1
    rec = dict(op=f"decode_{mode}", lib=lib, B=B, ctx=ctx, mtp=mtp, HQ=HQ, HKV=HKV, D=D)
    kvb = 2 * B * ctx * HKV * D * esz
    rec["kv_bytes"] = kvb
    try:
        while gpu_use_ok() > benchenv.ARGS.max_use:
            time.sleep(20)
        make, _ = build(B, ctx, mtp)
        us, R = graph_time_rot(make, kvb)
        rec.update(us=us, R=R, kv_TBs=kvb / us / 1e6, timing="cuda graph, rotating KV copies")
    except Exception as e:
        rec["error"] = repr(e).replace("\n", " ")[:300]
    emit(OUT, rec)
    torch.cuda.empty_cache()
