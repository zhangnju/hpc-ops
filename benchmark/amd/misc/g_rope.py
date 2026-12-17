from lib import *

benchenv.need_aiter()
benchenv.need_flydsl()
import hpc, aiter
import rope_inputs as BE
from aiter.ops.fused_qk_norm_rope_cache_quant import (
    fused_qk_norm_rope_cache_quant_shuffle as aiter_fused,
)
from kernels.attention.fused_rope_cache_kernel import build_fused_rope_cache_module

wait_idle(tries=30)
D, BLK = 128, 64
cases = [
    ("decode", False, 1, 2048, 64, 8),
    ("decode", False, 64, 2048, 64, 8),
    ("decode", False, 256, 2048, 64, 8),
    ("decode", False, 64, 2048, 8, 1),
    ("prefill", True, 8, 512, 64, 8),
    ("prefill", True, 8, 2048, 64, 8),
    ("prefill", True, 8, 2048, 8, 1),
    ("prefill", True, 4, 8192, 64, 8),
]
for name, pf, nreq, seq, nq, nkv in cases:
    c = BE.make_rope(nreq, pf, seq, nq, nkv, D, BLK)
    R = c["rows"]
    hid = (nq + 2 * nkv) * D
    nblocks = c["kc"].shape[0]
    case = f"{name} req={nreq} {'newtok' if pf else 'ctx'}={seq} rows={R} nq/nkv={nq}/{nkv}"
    b2 = 2
    nb_h = R * (hid * b2 + nq * D * b2 + 2 * nkv * D * b2)  # qkv read + q out + k/v cache write
    qw = torch.rand(D, device=dev) + 0.5
    kw = torch.rand(D, device=dev) + 0.5
    # ---- hpc ----
    run(
        "rope_norm_store_kv",
        case,
        "hpc rope_norm_store_kv (rope only, policy 0)",
        lambda: hpc.rope_norm_store_kv(
            c["kc"], c["vc"], c["qkv"], c["cs"], c["ns"], c["qi"], c["ki"], pf
        ),
        nb_h,
        "bf16; bytes=qkv in + q out + k,v cache write",
    )
    run(
        "rope_norm_store_kv",
        case,
        "hpc rope_norm_store_kv (norm->rope, policy 2)",
        lambda: hpc.rope_norm_store_kv(
            c["kc"],
            c["vc"],
            c["qkv"],
            c["cs"],
            c["ns"],
            c["qi"],
            c["ki"],
            pf,
            qw,
            kw,
            None,
            None,
            None,
            2,
        ),
        nb_h,
        "RMSNorm then RoPE (matches aiter fused order)",
    )
    run(
        "rope_norm_store_kv",
        case,
        "hpc rope_norm_store_kv (rope only, policy 0, clear_tail=False)",
        lambda: hpc.rope_norm_store_kv(
            c["kc"], c["vc"], c["qkv"], c["cs"], c["ns"], c["qi"], c["ki"], pf, clear_tail=False
        ),
        nb_h,
        "clear_tail=False: skips zeroing unused rows of last block",
    )
    run(
        "rope_norm_store_kv",
        case,
        "hpc rope_norm_store_kv (norm->rope, policy 2, clear_tail=False)",
        lambda: hpc.rope_norm_store_kv(
            c["kc"],
            c["vc"],
            c["qkv"],
            c["cs"],
            c["ns"],
            c["qi"],
            c["ki"],
            pf,
            qw,
            kw,
            None,
            None,
            None,
            2,
            clear_tail=False,
        ),
        nb_h,
        "clear_tail=False",
    )
    # ---- aiter fused norm+rope+cache (shuffled layout) ----
    x = 8  # 16 // bf16
    kcs = torch.zeros(nblocks, nkv, D // x, BLK, x, device=dev, dtype=BF)
    vcs = torch.zeros(nblocks, nkv, D, BLK, device=dev, dtype=BF)
    qkv_a = c["qkv"].clone()
    q_a, k_a, v_a = (
        qkv_a[:, : nq * D],
        qkv_a[:, nq * D : (nq + nkv) * D],
        qkv_a[:, (nq + nkv) * D :],
    )
    cs_b = c["cs"].to(BF)
    pos = c["pos"].long().contiguous()
    slot = c["slot"].long().contiguous()
    ks = torch.zeros(nblocks, nkv, BLK, device=dev)
    vs = torch.zeros(nblocks, nkv, BLK, device=dev)
    qwb, kwb = qw.to(BF), kw.to(BF)
    f_aiter = lambda: aiter_fused(
        q_a,
        k_a,
        v_a,
        nq,
        nkv,
        nkv,
        D,
        1e-6,
        qwb,
        kwb,
        cs_b,
        True,
        pos,
        kcs,
        vcs,
        slot,
        "auto",
        ks,
        vs,
    )
    run(
        "rope_norm_store_kv",
        case,
        "aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)",
        f_aiter,
        nb_h,
        "norm+rope+cache write; shuffled cache layout; q/k rewritten in place (also writes k back)",
    )
    # ---- aiter fp8 kv cache ----
    kc8 = torch.zeros(nblocks, nkv, D // 16, BLK, 16, device=dev, dtype=FP8)
    vc8 = torch.zeros(nblocks, nkv, D, BLK, device=dev, dtype=FP8)
    f_aiter8 = lambda: aiter_fused(
        q_a,
        k_a,
        v_a,
        nq,
        nkv,
        nkv,
        D,
        1e-6,
        qwb,
        kwb,
        cs_b,
        True,
        pos,
        kc8,
        vc8,
        slot,
        "fp8_e4m3",
        ks,
        vs,
    )
    nb_a8 = R * (hid * 2 + nq * D * 2 + 2 * nkv * D)
    run(
        "rope_norm_store_kv_fp8",
        case,
        "aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)",
        f_aiter8,
        nb_a8,
        "fp8 K/V cache per-token scales; q stays bf16 (not fp8 like hpc)",
    )
    # hpc fp8 (policy 1 dyn q + fp8 kv)
    k8, v8 = c["kc"].to(FP8), c["vc"].to(FP8)
    ksc = torch.full((1,), 0.1, device=dev)
    vsc = torch.full((1,), 0.1, device=dev)
    qinv = torch.full((1,), 0.5, device=dev)
    maxlen = seq if pf else 1
    nb_h8 = R * (hid * 2 + nq * D + 2 * nkv * D + nq * 4)
    run(
        "rope_norm_store_kv_fp8",
        case,
        "hpc rope_norm_store_kv_fp8 (norm->rope, dyn q fp8)",
        lambda: hpc.rope_norm_store_kv_fp8(
            k8,
            v8,
            c["qkv"],
            c["cs"],
            c["ns"],
            c["qi"],
            c["ki"],
            pf,
            ksc,
            vsc,
            1,
            max_seqlens=maxlen,
            q_norm_weight=qw,
            k_norm_weight=kw,
            qk_norm_policy=2,
        ),
        nb_h8,
        "q fp8 out + per-token-head dyn scale, kv fp8 static; bytes=qkv in + q8 + kv8 + q scales",
    )
    run(
        "rope_norm_store_kv_fp8",
        case,
        "hpc rope_norm_store_kv_fp8 (norm->rope, dyn q fp8, clear_tail=False)",
        lambda: hpc.rope_norm_store_kv_fp8(
            k8,
            v8,
            c["qkv"],
            c["cs"],
            c["ns"],
            c["qi"],
            c["ki"],
            pf,
            ksc,
            vsc,
            1,
            max_seqlens=maxlen,
            q_norm_weight=qw,
            k_norm_weight=kw,
            qk_norm_policy=2,
            clear_tail=False,
        ),
        nb_h8,
        "clear_tail=False",
    )
    # ---- flydsl fused rope cache (rope only, flash layout == hpc cache layout) ----
    if True:
        try:
            launch = build_fused_rope_cache_module(
                head_dim=D,
                num_q_heads=nq,
                num_kv_heads=nkv,
                block_size=BLK,
                is_neox=True,
                flash_layout=True,
                dtype_str="bf16",
                apply_scale=False,
                reuse_freqs_front_part=True,
                pos_dtype="i32",
            )
            q_f = c["qkv"][:, : nq * D].contiguous().view(R, nq, D)
            k_f = c["qkv"][:, nq * D : (nq + nkv) * D].contiguous().view(R, nkv, D)
            v_f = c["qkv"][:, (nq + nkv) * D :].contiguous().view(R, nkv, D)
            cosc = c["cs"][:, : D // 2].to(BF).contiguous()
            sinc = c["cs"][:, D // 2 :].to(BF).contiguous()
            pos32 = c["pos"].int().contiguous()
            slot32 = slot.int().contiguous()
            kcf = torch.zeros_like(c["kc"])
            vcf = torch.zeros_like(c["vc"])
            q_o = torch.empty_like(q_f)
            k_o = torch.empty_like(k_f)
            one = torch.ones(1, device=dev)
            stream = torch.cuda.current_stream()
            f_fly = lambda: launch(
                q_f,
                k_f,
                v_f,
                pos32,
                cosc,
                sinc,
                slot32,
                kcf,
                vcf,
                q_o,
                k_o,
                R,
                one,
                one,
                stream=torch.cuda.current_stream(),
            )
            nb_f = R * (
                hid * 2 + 2 * nq * D * 0 + nq * D * 2 + nkv * D * 2 + 2 * nkv * D * 2
            )  # qkv in, q out, k_out, k/v cache
            run(
                "rope_norm_store_kv",
                case,
                "flydsl fused_rope_cache (rope only, flash layout)",
                f_fly,
                nb_f,
                "rope only (no norm); separate q/k/v inputs; also writes k_out; cos/sin bf16 [pos,D/2]; bytes include k_out",
            )
        except Exception as e:
            log("flydsl rope failed", type(e).__name__, str(e)[:200])
    # ---- agreement (once) ----
    if (name, nreq, nq) in (("prefill", 8, 64), ("decode", 64, 8)) and seq in (512, 2048):
        kc2, vc2 = c["kc"].clone(), c["vc"].clone()
        # hpc rope-only vs fly
        qh = hpc.rope_norm_store_kv(kc2, vc2, c["qkv"], c["cs"], c["ns"], c["qi"], c["ki"], pf)
        torch.cuda.synchronize()
        msg = f"  AGREE rope {case}: "
        try:
            f_fly()
            torch.cuda.synchronize()
            msg += f"hpc(rope)-vs-flydsl q {maxdiff(qh.view(R, nq, D), q_o):.3g} k-cache(at slots) {maxdiff(kc2.view(-1, nkv, D)[slot], kcf.view(-1, nkv, D)[slot]):.3g}; "
        except Exception as e:
            msg += f"fly cmp failed {e}; "
        qh2 = hpc.rope_norm_store_kv(
            kc2, vc2, c["qkv"], c["cs"], c["ns"], c["qi"], c["ki"], pf, qw, kw, None, None, None, 2
        )
        qkv_c = c["qkv"].clone()
        qa = qkv_c[:, : nq * D]
        ka = qkv_c[:, nq * D : (nq + nkv) * D]
        va = qkv_c[:, (nq + nkv) * D :]
        kcs.zero_()
        vcs.zero_()
        aiter_fused(
            qa,
            ka,
            va,
            nq,
            nkv,
            nkv,
            D,
            1e-6,
            qwb,
            kwb,
            cs_b,
            True,
            pos,
            kcs,
            vcs,
            slot,
            "auto",
            ks,
            vs,
        )
        torch.cuda.synchronize()
        k_a_view = kcs.permute(0, 3, 1, 2, 4).reshape(nblocks, BLK, nkv, D)
        msg += f"hpc(norm->rope)-vs-aiter q {maxdiff(qh2.view(R, nq*D), qa):.3g} k-cache(at slots) {maxdiff(kc2.view(-1, nkv, D)[slot], k_a_view.reshape(-1, nkv, D)[slot]):.3g}"
        log(msg)
    del c
log("DONE")
