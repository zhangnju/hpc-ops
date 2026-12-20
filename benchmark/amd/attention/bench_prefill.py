"""Prefill benchmark. usage: bench_prefill.py LIB MODE [verify] [--out-dir DIR] [--cases S:B,...]
                                  [--hpc-path DIR] [--aiter-path DIR] [--flydsl-path DIR]
LIB: hpc | hpc_kv | aiter | flydsl      MODE: bf16 | fp8
fp8 uses all scales = 1 (per-tensor), data in e4m3fn; hpc_kv also does per-token K quant ("fp8tok").
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

lib, mode = sys.argv[1], sys.argv[2]
verify = len(sys.argv) > 3 and sys.argv[3] == "verify"
HQ, HKV, D, BS = 32, 4, 128, 64
OUT = os.path.join(
    benchenv.out_dir("attention"), f"prefill_{mode}_{lib}{'_verify' if verify else ''}.jsonl"
)
if lib.startswith("hpc"):
    hpc = use_hpc()
if lib == "aiter":
    benchenv.need_aiter()
    import aiter
    from aiter.ops.mha import flash_attn_func, flash_attn_fp8_pertensor_func
if lib == "flydsl":
    benchenv.need_flydsl()
    from kernels.attention.flash_attn_interface import flydsl_flash_attn_func

CASES = [
    (1024, 1),
    (1024, 8),
    (1024, 32),
    (2048, 1),
    (2048, 4),
    (2048, 16),
    (4096, 1),
    (4096, 4),
    (4096, 8),
    (8192, 1),
    (8192, 2),
    (8192, 4),
    (16384, 1),
    (16384, 2),
    (32768, 1),
]
if verify:
    CASES = [(2048, 1), (1024, 2)]
CASES = benchenv.filter_cases(CASES)


def make_inputs(B, S):
    g = torch.Generator(device="cuda").manual_seed(1234)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    if mode == "bf16":
        q = (r(B, S, HQ, D) / 11).bfloat16()
        k = (r(B, S, HKV, D) / 11).bfloat16()
        v = r(B, S, HKV, D).bfloat16()
    else:  # values representable in fp8; scale chosen so scores are O(1)
        q = (r(B, S, HQ, D) / 3).to(FP8)
        k = (r(B, S, HKV, D) / 3).to(FP8)
        v = r(B, S, HKV, D).to(FP8)
    return q, k, v


def build(B, S, q, k, v, variant="tensor"):
    T = B * S
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    if lib == "hpc":
        assert mode == "bf16"
        seq = torch.full((B,), S, dtype=torch.int32, device="cuda")
        cu = (torch.arange(B + 1, device="cuda") * S).to(torch.int32)
        q2, k2, v2 = q.reshape(T, HQ, D), k.reshape(T, HKV, D), v.reshape(T, HKV, D)
        return lambda: hpc.attention_prefill_bf16(q2, k2, v2, seq, cu, S)
    if lib == "hpc_kv":
        nb = S // BS
        pool = B * nb
        table = torch.randperm(pool, device="cuda").to(torch.int32).view(B, nb)
        kc = torch.empty(pool, BS, HKV, D, dtype=k.dtype, device="cuda")
        vc = torch.empty_like(kc)
        kc[table.long().flatten()] = k.reshape(B * nb, BS, HKV, D)
        vc[table.long().flatten()] = v.reshape(B * nb, BS, HKV, D)
        cu = (torch.arange(B + 1, device="cuda") * S).to(torch.int32)
        kv = torch.full((B,), S, dtype=torch.int32, device="cuda")
        q2 = q.reshape(T, HQ, D)
        if mode == "bf16":
            return lambda: hpc.attention_with_kvcache_prefill_bf16(q2, kc, vc, cu, table, kv, S)
        qs = torch.ones(B, HQ, (S + 127) // 128 * 128, device="cuda")
        if variant == "tensor":
            return lambda: hpc.attention_with_kvcache_prefill_fp8(
                q2,
                kc,
                vc,
                qs,
                one,
                one,
                cu,
                table,
                kv,
                S,
                quant_type=hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR,
            )
        ks = torch.ones(pool, BS // 32, HKV, 32, device="cuda")
        vs = torch.ones(HKV, device="cuda")
        return lambda: hpc.attention_with_kvcache_prefill_fp8(
            q2,
            kc,
            vc,
            qs,
            ks,
            vs,
            cu,
            table,
            kv,
            S,
            quant_type=hpc.QuantType.QPERTOKEN_PERHEAD_KPERTOKEN_PERHEAD_VPERHEAD,
        )
    if lib == "aiter":
        if mode == "bf16":
            return lambda: flash_attn_func(q, k, v, causal=True)
        return lambda: flash_attn_fp8_pertensor_func(q, k, v, one, one, one, causal=True)
    if lib == "flydsl":
        if mode == "bf16":
            return lambda: flydsl_flash_attn_func(q, k, v, causal=True, num_kv_heads=HKV)
        return lambda: flydsl_flash_attn_func(
            q, k, v, causal=True, num_kv_heads=HKV, q_descale=one, k_descale=one, v_descale=one
        )


variants = ["tensor", "token"] if (lib == "hpc_kv" and mode == "fp8") else ["tensor"]
for S, B in CASES:
    for var in variants:
        if gpu_use_ok() > benchenv.ARGS.max_use:
            time.sleep(20)
        rec = dict(op=f"prefill_{mode}", lib=lib, variant=var, B=B, S=S, HQ=HQ, HKV=HKV, D=D)
        try:
            q, k, v = make_inputs(B, S)
            f = build(B, S, q, k, v, var)
            t0 = time.time()
            o = f()
            torch.cuda.synchronize()
            rec["first_call_s"] = round(time.time() - t0, 1)
            rec["finite"] = bool(torch.isfinite(o.float()).all())
            if verify:
                ref = ref_attn_f64(q, k, v, True)
                rec.update(metrics(o.reshape(B, S, HQ, D), ref))
            else:
                ms = bench_graph(f)
                fl = 4.0 * B * HQ * S * S * D / 2
                rec.update(
                    us=ms * 1e3,
                    tflops=fl / (ms * 1e-3) / 1e12,
                    timing="graph_bench(rep=100ms,median of 10 replays,n from device time)",
                )
        except Exception as e:
            rec["error"] = repr(e)[:300]
        emit(OUT, rec)
        torch.cuda.empty_cache()
