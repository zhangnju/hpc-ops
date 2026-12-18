from lib import *
import hpc

wait_idle(tries=30)
BF16_TF = 1840.0  # measured bf16 MFMA ceiling; the OAM gemm multiplies bf16 qflat by bf16 kflat
torch.manual_seed(0)


def nbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts)


# ---- OAM prep_kv / prep_q / gemm ----
for B, S, HQ, HKV in ((1, 32768, 32, 4), (4, 16384, 32, 4), (1, 131072, 32, 4)):
    BS = 64
    nb = S // BS
    pool = B * nb
    k8 = torch.randn(pool, BS, HKV, 128, device=dev).to(FP8)
    v8 = torch.randn(pool, BS, HKV, 128, device=dev).to(FP8)
    table = torch.randperm(pool, device=dev).to(torch.int32).view(B, nb)
    kv = torch.full((B,), S, dtype=torch.int32, device=dev)
    ks = torch.ones(1, device=dev)
    vs = torch.ones(1, device=dev)
    q8 = torch.randn(B * S, HQ, 128, device=dev).to(FP8)
    qs = torch.rand(B, HQ, S, device=dev) + 0.1
    cu = (torch.arange(B + 1, device=dev) * S).to(torch.int32)
    case = f"B={B} S={S} HQ={HQ} HKV={HKV}"
    kflat, vbias = hpc.stem_oam_prep_paged_kv(k8, v8, ks, vs, table, kv, 0.3, 128, 16)
    qflat = hpc.stem_oam_prep_varlen_q(q8, qs, kv, cu, 128, 16)
    run(
        "stem_oam_prep_paged_kv",
        case,
        "hpc stem_oam_prep_paged_kv",
        lambda: hpc.stem_oam_prep_paged_kv(k8, v8, ks, vs, table, kv, 0.3, 128, 16),
        nbytes(k8, v8) + nbytes(kflat, vbias),
        "bytes = K,V fp8 read + kflat,vbias write; no AITER equivalent (roofline only)",
    )
    run(
        "stem_oam_prep_varlen_q",
        case,
        "hpc stem_oam_prep_varlen_q",
        lambda: hpc.stem_oam_prep_varlen_q(q8, qs, kv, cu, 128, 16),
        nbytes(q8, qs) + nbytes(qflat),
        "bytes = q fp8 + qscale read + qflat write; roofline only",
    )
    qb = S // 128
    fl = 2 * B * HQ * qb * qb * 2048 / 2
    r = run(
        "stem_oam_gemm",
        case,
        "hpc stem_oam_gemm (causal)",
        lambda: hpc.stem_oam_gemm(qflat, kflat, vbias, kv, kv, 128, 16, True),
        nbytes(qflat, kflat, vbias),
        "compute-bound OAM score gemm; TFLOPS counted causal 2*B*HQ*qb^2*2048/2 (formula from bench_stem.py); bytes=operand reads only",
    )
    if r:
        tf = fl / (r["us"] * 1e-6) / 1e12
        with open(OUT, "a") as f:
            f.write(
                json.dumps(
                    dict(
                        op="stem_oam_gemm",
                        case=case,
                        impl="hpc stem_oam_gemm (causal) [TFLOPS]",
                        us=r["us"],
                        tflops=round(tf, 1),
                        pct_mfma=round(100 * tf / BF16_TF, 1),
                        note="vs 1.84 PF measured bf16 MFMA ceiling (bf16 operands)",
                    )
                )
                + "\n"
            )
        log(f"    stem_oam_gemm {tf:.0f} TFLOPS = {100*tf/BF16_TF:.1f}% of bf16 MFMA ceiling")
    del k8, v8, q8, qs, kflat, qflat
# ---- tpd ----
for B, Hq, Qb in ((1, 32, 128), (1, 32, 512), (4, 32, 256), (1, 32, 1024)):
    Kb = Qb
    lg = torch.randn(B, Hq, Qb, Kb, device=dev).to(BF)
    tri = torch.ones(Qb, Kb, device=dev, dtype=torch.bool).triu(1)
    lg = lg.masked_fill(tri, float("-inf"))
    n = Qb * 128
    ql = torch.full((B,), n, dtype=torch.int32, device=dev)
    mask = hpc.stem_tpd(lg, ql, ql.clone(), ql.clone(), 128)
    run(
        "stem_tpd",
        f"B={B} Hq={Hq} Qb=Kb={Qb} (seq={n})",
        "hpc stem_tpd",
        lambda: hpc.stem_tpd(lg, ql, ql.clone(), ql.clone(), 128),
        nbytes(lg) + nbytes(mask),
        f"bytes = logits read + mask write (mask dtype {mask.dtype}); roofline only",
    )
# ---- paged_kv (OAM prep + gemm + tpd end to end) ----
Hq, Hkv, blk = 32, 8, 64
for B, seq in ((1, 8192), (1, 32768), (4, 16384)):
    nbk = (seq + blk - 1) // blk
    pool = B * nbk
    kc = torch.randn(pool, blk, Hkv, 128, device=dev).to(FP8)
    vc = torch.randn(pool, blk, Hkv, 128, device=dev).to(FP8)
    table = torch.randperm(pool, device=dev, dtype=torch.int32).view(B, nbk)
    kv = torch.full((B,), seq, dtype=torch.int32, device=dev)
    q8 = torch.randn(B * seq, Hq, 128, device=dev).to(FP8)
    qscale = torch.rand(B, Hq, seq, device=dev) + 0.1
    cu = torch.arange(0, (B + 1) * seq, seq, dtype=torch.int32, device=dev)
    ks = torch.rand(1, device=dev) + 0.5
    vs = torch.rand(1, device=dev) + 0.5
    run(
        "stem_paged_kv",
        f"B={B} seq={seq} Hq={Hq} Hkv={Hkv}",
        "hpc stem_paged_kv",
        lambda: hpc.stem_paged_kv(q8, kc, vc, qscale, ks, vs, table, cu, kv, kv.clone()),
        nbytes(q8, kc, vc, qscale),
        "end-to-end prep+gemm+tpd; bytes = q,k,v,qscale reads only (compute-heavy gemm not counted); roofline only",
    )
    del kc, vc, q8
log("DONE")
