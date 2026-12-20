#!/usr/bin/env python3
"""Build benchmark/amd/operators_perf_roofline.md (and the per-row CSVs) from the raw benchmark data.

This script runs no GPU code.  Inputs, all under --raw-dir (default: ../data/raw, the data of the
reported run; point it at the --out-dir of run_bench.py to regenerate from a new run):
  attention/pass1, pass2     attention raw jsonl (2 passes; value = min over passes)
  gemm_moe/rep1..rep3        GEMM / MoE raw jsonl (3 reps; value = min over reps)
  misc/results_post.jsonl    misc operators raw jsonl (3 passes; value = min over passes)
  --compare-csv              old-vs-new comparison (only quoted, not recomputed)
  --catalog                  operator catalog generated at hpc-ops 34544d5
  git -C <repo> show 34544d5:<path>   used to verify every permalink line number (--repo)

usage: python3 gen_ops_perf_roofline.py [--raw-dir DIR] [--compare-csv FILE] [--catalog FILE]
                                        [--repo DIR] [--out DOC.md] [--csvdir DIR]
"""
import argparse, collections, csv, glob, json, math, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
AMD = os.path.dirname(HERE)  # benchmark/amd
RUN = os.path.join(AMD, "data", "raw")  # --raw-dir
COMPARE = None  # --compare-csv (default: <raw-dir>/compare_all.csv)
CATALOG = None  # --catalog (default: <raw-dir>/ops_catalog_34544d5.md)
REPO = os.path.dirname(os.path.dirname(AMD))  # --repo
COMMIT = "34544d5"
GH = "https://github.com/zhangnju/hpc-ops"
CEIL_BF16, CEIL_FP8, CEIL_HBM = (
    1840.0,
    3900.0,
    5.8,
)  # TFLOPS, TFLOPS, TB/s (measured on this machine)
SMALL_MB = 200  # working set below this may be served by the MALL / Infinity Cache
LAT_US = 10.0  # kernels faster than this (us) are launch/latency bound, no roofline claim


# ------------------------------------------------------------------ small helpers
def jl(path):
    out = []
    try:
        for line in open(path):
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return out


def gm(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")


def med(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return float("nan")
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def rel(ref_us, our_us):
    """relative performance in % = reference time / our time x 100"""
    return 100.0 * ref_us / our_us if ref_us and our_us else None


def fr(x):
    """'104% [快 4%]' / '93% [慢 7%]' (x = relative performance in %)"""
    if x is None or x != x:
        return "-"
    r = int(round(x))
    if r == 100:
        return "100% [持平]"
    return f"{r}% [{'快' if r > 100 else '慢'} {abs(r - 100)}%]"


def rng(v):
    """best / median / worst in the same form"""
    v = [x for x in v if x]
    if not v:
        return "-"
    return f"{fr(max(v))} / {fr(med(v))} / {fr(min(v))}"


def f0(v):
    return "-" if v is None or v == "" else f"{float(v):.0f}"


def f1(v):
    return "-" if v is None or v == "" else f"{float(v):.1f}"


def f2(v):
    return "-" if v is None or v == "" else f"{float(v):.2f}"


def us(v):
    if v is None or v == "":
        return "-"
    v = float(v)
    return f"{v:.1f}" if v < 1000 else f"{v:.0f}"


def mn(d, k, v, rec):
    if v is None or v != v:
        return
    if k not in d or v < d[k][0]:
        d[k] = (v, rec)


def table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def show_ext(rows, pick, n=3):
    """worst n / best n rows by pick(row) (relative performance)"""
    rr = [r for r in rows if pick(r)]
    rr.sort(key=pick)
    return rr[:n], rr[::-1][:n]


# ------------------------------------------------------------------ attention
def load_attn():
    d = {}
    for dd in sorted(glob.glob(RUN + "/attention/pass[0-9]")):
        for f in glob.glob(dd + "/*.jsonl"):
            if "verify" in f:
                continue
            for r in jl(f):
                if "us" not in r:
                    continue
                k = tuple(
                    r.get(x) for x in ("op", "lib", "variant", "B", "S", "ctx", "mtp", "keep")
                )
                mn(d, k, r["us"], r)
    return d


HQ, HKV, DH = 32, 4, 128


def prefill_flops(B, S):
    return 4.0 * B * HQ * S * S * DH / 2  # causal


def attn_rows(A):
    """long rows for the CSV + structured dicts for the document"""
    rows = []
    t = lambda *k: (A.get(k) or (None,))[0]
    # prefill bf16 / fp8
    for op, mode, ceil in (("prefill_bf16", "bf16", CEIL_BF16), ("prefill_fp8", "fp8", CEIL_FP8)):
        keys = sorted({(k[4], k[3]) for k in A if k[0] == op})
        libs = (
            [("hpc", "tensor"), ("hpc_kv", "tensor")]
            if mode == "bf16"
            else [("hpc_kv", "tensor"), ("hpc_kv", "token")]
        )
        for S, B in keys:
            a, f = t(op, "aiter", "tensor", B, S, None, None, None), t(
                op, "flydsl", "tensor", B, S, None, None, None
            )
            for lib, var in libs:
                h = t(op, lib, var, B, S, None, None, None)
                if not h:
                    continue
                fam = {
                    ("prefill_bf16", "hpc", "tensor"): "prefill_bf16_contig",
                    ("prefill_bf16", "hpc_kv", "tensor"): "prefill_bf16_paged",
                    ("prefill_fp8", "hpc_kv", "tensor"): "prefill_fp8_pertensor",
                    ("prefill_fp8", "hpc_kv", "token"): "prefill_fp8_pertoken",
                }[(op, lib, var)]
                tf = prefill_flops(B, S) / h / 1e6
                rows.append(
                    dict(
                        family=fam,
                        B=B,
                        S=S,
                        ctx="",
                        mtp="",
                        hpc_us=h,
                        aiter_us=a,
                        flydsl_us=f,
                        rel_vs_aiter_pct=rel(a, h),
                        rel_vs_flydsl_pct=rel(f, h),
                        achieved=tf,
                        unit="TFLOPS",
                        ceiling=ceil,
                        roof_pct=100 * tf / ceil,
                        bound="compute",
                        working_set_mb="",
                        latency_bound=h < LAT_US,
                    )
                )
    # decode
    for op, refs in (
        ("decode_bf16", ("aiter_asm", "aiter_hip")),
        ("decode_fp8", ("aiter_asm", "aiter_hip", "flydsl")),
        ("decode_fp8tok", ("flydsl", "aiter_asm", "aiter_hip")),
    ):
        keys = sorted({(k[5], k[3], k[6]) for k in A if k[0] == op})
        for ctx, B, mtp in keys:
            hk = (op, "hpc", None, B, None, ctx, mtp, None)
            h = A.get(hk)
            if not h:
                continue
            hus, rec = h
            kvb = rec["kv_bytes"]
            r = {}
            for lib in ("aiter_asm", "aiter_hip", "flydsl"):
                # fp8tok has no same-convention AITER counterpart: use the per-tensor fp8 AITER decode as an analogy
                src = "decode_fp8" if (op == "decode_fp8tok" and lib.startswith("aiter")) else op
                r[lib] = t(src, lib, None, B, None, ctx, mtp, None)
            aiters = [v for v in (r["aiter_asm"], r["aiter_hip"]) if v]
            best_a = min(aiters) if aiters else None
            tbs = kvb / hus / 1e6
            fam = {
                "decode_bf16": "decode_bf16",
                "decode_fp8": "decode_fp8_pertensor",
                "decode_fp8tok": "decode_fp8_pertoken",
            }[op]
            rows.append(
                dict(
                    family=fam,
                    B=B,
                    S="",
                    ctx=ctx,
                    mtp=mtp,
                    hpc_us=hus,
                    aiter_asm_us=r["aiter_asm"],
                    aiter_hip_us=r["aiter_hip"],
                    flydsl_us=r["flydsl"],
                    aiter_us=best_a,
                    rel_vs_aiter_pct=rel(best_a, hus),
                    rel_vs_aiter_asm_pct=rel(r["aiter_asm"], hus),
                    rel_vs_aiter_hip_pct=rel(r["aiter_hip"], hus),
                    rel_vs_flydsl_pct=rel(r["flydsl"], hus),
                    achieved=tbs,
                    unit="TB/s",
                    ceiling=CEIL_HBM,
                    roof_pct=100 * tbs / CEIL_HBM,
                    bound="memory",
                    working_set_mb=kvb / 1e6,
                    latency_bound=hus < LAT_US,
                )
            )
    # blocksparse (roofline only)
    for k, (v, rec) in sorted(A.items(), key=lambda kv: str(kv[0])):
        if k[0] == "blocksparse_fp8" and k[2] == "blocksparse":
            dense = A.get(("blocksparse_fp8", None, "dense_fp8_ref", None, k[4], None, None, 1.0))
            rows.append(
                dict(
                    family="blocksparse_fp8",
                    B=1,
                    S=k[4],
                    keep=k[7],
                    hpc_us=v,
                    dense_us=dense[0] if dense else None,
                    achieved=rec["eff_tflops"],
                    unit="TFLOPS(eff)",
                    ceiling=CEIL_FP8,
                    roof_pct=100 * rec["eff_tflops"] / CEIL_FP8,
                    bound="compute",
                    active_frac=rec.get("active_frac"),
                    latency_bound=v < LAT_US,
                )
            )
    return rows


# ------------------------------------------------------------------ GEMM / MoE
GM_KEYS = ("op", "backend", "N", "K", "m", "G", "E", "T", "n", "w", "mode", "fp4", "tile", "ref")


def load_gm():
    """{file name: [records]} with the min graph_us over the reps for every key (same keying as scripts/compare.py and agg_post.py)"""
    out = {}
    names = sorted({os.path.basename(f) for f in glob.glob(RUN + "/gemm_moe/rep*/*.jsonl")})
    for nm in names:
        best, order = {}, []
        for rep in sorted(glob.glob(RUN + "/gemm_moe/rep*")):
            for r in jl(f"{rep}/{nm}"):
                if r.get("op") == "check":
                    continue
                k = tuple(str(r.get(x)) for x in GM_KEYS)
                t = r.get("graph_us", r.get("us"))
                if k not in best:
                    order.append(k)
                if t is None or t != t:
                    best.setdefault(k, r)
                    continue
                cur = best.get(k)
                ct = None if cur is None else cur.get("graph_us", cur.get("us"))
                if cur is None or ct is None or t < ct or "graph_us" not in cur:
                    best[k] = r
        out[nm] = [best[k] for k in order]
    return out


def gm_rows(GM):
    L = lambda pat: [r for nm in sorted(GM) if glob.fnmatch.fnmatch(nm, pat) for r in GM[nm]]
    ok = (
        lambda r: r is not None and r.get("graph_us") is not None and r["graph_us"] == r["graph_us"]
    )
    gus = lambda r: r["graph_us"] if ok(r) else None
    rows = []

    def add(fam, shape, h, aiter=None, fly=None, aiter_lbl="", fly_lbl="", note="", **kw):
        ref = [(v, n) for v, n in ((aiter, "AITER"), (fly, "FlyDSL")) if v]
        best = min(ref)[0] if ref else None
        rows.append(
            dict(
                family=fam,
                shape=shape,
                hpc_us=h["graph_us"],
                aiter_us=aiter,
                aiter_backend=aiter_lbl,
                flydsl_us=fly,
                flydsl_note=fly_lbl,
                rel_vs_aiter_pct=rel(aiter, h["graph_us"]),
                rel_vs_flydsl_pct=rel(fly, h["graph_us"]),
                rel_vs_best_pct=rel(best, h["graph_us"]),
                achieved=h.get("graph_tf", h.get("tf")),
                unit="TFLOPS",
                roof_pct=h["roof"]["roof_pct"],
                bound=h["roof"]["bound"],
                tbs=h["roof"].get("tbs"),
                ai_flop_per_byte=(
                    (h["roof"]["tf"] / h["roof"]["tbs"]) if h["roof"].get("tbs") else None
                ),
                ws_mb=(h["roof"]["tbs"] * h["graph_us"]) if h["roof"].get("tbs") else None,
                latency_bound=h["graph_us"] < LAT_US,
                note=note,
                **kw,
            )
        )

    # dense blockwise (G=1) vs AITER backends
    for tag in ("cold", "warm"):
        cur = collections.defaultdict(dict)
        for r in L(f"dense_{tag}_*.jsonl"):
            if "error" not in r and ok(r):
                cur[(r["N"], r["K"], r["m"])][r["backend"]] = r
        for key in sorted(cur, key=lambda k: (-k[0] * k[1], -k[0], k[2])):
            N, K, m = key
            b = cur[key]
            h = b.get("ours")
            refs = {k: v for k, v in b.items() if k != "ours"}
            if not h or not refs:
                continue
            best = min(refs, key=lambda k: refs[k]["graph_us"])
            add(
                f"dense_blockwise_{tag}",
                f"{N}x{K} m={m}",
                h,
                aiter=refs[best]["graph_us"],
                aiter_lbl=best.replace("aiter_", ""),
            )
    # grouped GEMM vs FlyDSL (G=32 stage1 / stage2 of a MoE)
    fly = collections.defaultdict(dict)
    for r in L("c3_fly_E*_T*.jsonl"):
        fly[(r["E"], r["T"])][r["op"].replace("flydsl_", "")] = r
    miss = {(r["E"], r["T"]): r for r in L("c3_fly_missing_E*.jsonl")}
    for st, fn, flk in (
        ("stage1", "c2_stage1.jsonl", "stage1"),
        ("stage2", "c2_stage2.jsonl", "stage2_reduce"),
    ):
        d = collections.defaultdict(dict)
        for r in GM.get(fn, []):
            if "error" not in r:
                d[r["m"]][r["op"]] = r
        for m in sorted(d):
            fu = gus(fly.get((32, 4 * m), {}).get(flk))
            for opn, lab in (("ours_pertensor", "pt"), ("ours_blockwise", "bw")):
                h = d[m].get(opn)
                if ok(h):
                    add(
                        f"ggemm_{lab}_vs_flydsl",
                        f"G=32 {st} {h['N']}x{h['K']} m/grp={m}",
                        h,
                        fly=fu,
                        note=f"T={4*m}",
                    )
    for fn in ("c2_g8_4096x7168", "c2_g32_2048x7168", "c2_g64_7168x2048"):
        d = collections.defaultdict(dict)
        for r in GM.get(fn + ".jsonl", []):
            if "error" not in r:
                d[r["m"]][r["op"]] = r
        for m in sorted(d):
            for opn, lab in (
                ("ours_pertensor", "ggemm_pt_sweep"),
                ("ours_blockwise", "ggemm_bw_sweep"),
                ("ours_legacy_fp8", "group_gemm_fp8_legacy"),
            ):
                h = d[m].get(opn)
                if ok(h):
                    add(lab, f"G={h['G']} {h['N']}x{h['K']} m/grp={m}", h, note="roofline only")
    # fuse_moe
    for E in (32, 128, 256):
        ours = {
            md: {
                r["T"]: r
                for r in L(f"c3_ours_{md}_E{E}.jsonl")
                if str(r.get("op", "")).startswith("ours")
            }
            for md in ("pertensor", "blockwise")
        }
        ai = {
            md: {
                r["T"]: r
                for r in L(f"c3_aiter_{md}_E{E}.jsonl")
                if str(r.get("op", "")).startswith("aiter")
            }
            for md in ("per_tensor", "per_token", "blockscale")
        }
        for T in (1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096, 16384):
            fr_ = fly.get((E, T), {})
            s1, s2 = fr_.get("stage1"), fr_.get("stage2_reduce")
            ms = miss.get((E, T))
            fsum = s1["graph_us"] + s2["graph_us"] if ok(s1) and ok(s2) else None
            fest = (
                fsum + sum(ms[k]["graph_us"] for k in ("sort", "quant_x", "quant_stage1_out"))
                if fsum and ms
                else None
            )
            for md, arefs in (
                ("pertensor", ("per_tensor", "per_token")),
                ("blockwise", ("blockscale",)),
            ):
                h = ours[md].get(T)
                if not ok(h):
                    continue
                av = [(gus(ai[k].get(T)), k) for k in arefs if gus(ai[k].get(T))]
                a = min(av) if av else (None, "")
                add(
                    f"fuse_moe_{md}",
                    f"E={E} T={T}",
                    h,
                    aiter=a[0],
                    fly=fest,
                    aiter_lbl=a[1],
                    fly_lbl="FlyDSL s1+s2+sort+quant (estimate)" if fest else "",
                    note=("E=256: FlyDSL faults, no FlyDSL row" if E == 256 else ""),
                    E=E,
                    T=T,
                )
    # gemm_bf16xfp32 / gated_mla_gemm
    rt = collections.defaultdict(dict)
    for r in GM.get("c4_router.jsonl", []):
        rt[(r["n"], r["m"])][r["op"]] = r
    for n, m in sorted(rt):
        d = rt[(n, m)]
        h, a, f = d.get("ours_fp32out"), d.get("aiter_a16w16"), d.get("flydsl_a16w16_fp32out")
        if ok(h):
            add(
                "gemm_bf16xfp32",
                f"n={n} K=4096 m={m}",
                h,
                aiter=gus(a),
                fly=gus(f),
                note="",
                rel_vs_2x_aiter_pct=rel(2 * gus(a), h["graph_us"]) if gus(a) else None,
                rel_vs_2x_flydsl_pct=rel(2 * gus(f), h["graph_us"]) if gus(f) else None,
            )
    gt = collections.defaultdict(dict)
    for r in GM.get("c4_gated.jsonl", []):
        gt[r["m"]][r["op"]] = r
    for m in sorted(gt):
        d = gt[m]
        h = d.get("ours_gated_mla_gemm")
        if ok(h):
            add(
                "gated_mla_gemm",
                f"N=16384 K=6144 m={m}",
                h,
                aiter=gus(d.get("aiter_a16w16+gate(torch)")),
                fly=gus(d.get("flydsl_a16w16+gate(torch)")),
                note="",
            )
    for r in GM.get("c5_mxfp8.jsonl", []):
        if r.get("op") == "ours_fuse_moe_mxfp8" and ok(r):
            add("fuse_moe_mxfp8", f"{r['w']} weights E=32 T={r['T']}", r, note="roofline only")
    return rows


# ------------------------------------------------------------------ misc operators
def load_misc():
    d, tf = {}, {}
    for r in jl(RUN + "/misc/results_post.jsonl"):
        if "tflops" in r and "bytes" not in r:
            k = (r["op"], r["case"], r["impl"].replace(" [TFLOPS]", ""))
            if k not in tf or r["us"] < tf[k]["us"]:
                tf[k] = r
            continue
        if r.get("us") is None or r["us"] < 0.3 or "bytes" not in r:
            continue
        mn(d, (r["op"], r["case"], r["impl"]), r["us"], r)
    return d, tf


MISC_BASE = {
    "rmsnorm": "static fp8 out",
    "act_mul_and_quant": "hpc act_mul_and_quant",
    "masked_act_mul_and_quant": "hpc masked_act_mul_and_quant",
    "masked_act_mul_and_blockwise_quant": "hpc masked_act_mul_and_blockwise_quant",
    "scaled_fp8_quant": "hpc scaled_fp8_quant",
    "count_and_gather": "hpc count_and_gather",
    "reduce": "identity pos",
    "topk": "hpc topk (workspace)",
    "rope_norm_store_kv_fp8": "hpc rope_norm_store_kv_fp8",
}


def misc_base(op, impl):
    if op == "fused_sampler":
        return "topk20+topp" if "top_k_top_p" in impl else "temp-only"
    if op == "rope_norm_store_kv":
        return "policy 0" if "flydsl" in impl else "policy 2"
    return MISC_BASE.get(op, "hpc")


def misc_rows(D, TF):
    cases = collections.OrderedDict()
    for k in D:
        cases.setdefault((k[0], k[1]), []).append(k[2])
    rows = []
    for (op, case), impls in sorted(cases.items()):
        hp = [i for i in impls if i.startswith("hpc")]
        refs = [i for i in impls if not i.startswith("hpc")]
        for h in hp:
            hus, hr = D[(op, case, h)]
            mr = [r for r in refs if misc_base(op, r) in h]
            for r in mr or [None]:
                rus = D[(op, case, r)][0] if r else None
                t = TF.get((op, case, h))
                rows.append(
                    dict(
                        op=op,
                        shape=case,
                        hpc_impl=h,
                        ref_impl=r or "",
                        hpc_us=hus,
                        ref_us=rus,
                        rel_pct=rel(rus, hus),
                        hpc_GBs=hr["gbs"],
                        roof_pct_of_5p8TBs=100 * hr["gbs"] / 5800.0,
                        bytes=hr["bytes"],
                        small_ws=hr["bytes"] < SMALL_MB * 1e6,
                        latency_bound=hus < LAT_US,
                        tflops=t["tflops"] if t else None,
                        pct_fp8_mfma=None,
                        note=hr.get("note", ""),
                    )
                )
                if (
                    t
                ):  # compute-bound operator (bf16 operands): roofline against the bf16 MFMA ceiling
                    rows[-1].update(
                        bound="compute",
                        roof_pct=100 * t["tflops"] / CEIL_BF16,
                        achieved=t["tflops"],
                        unit="TFLOPS",
                        small_ws=False,
                    )
                else:
                    rows[-1].update(
                        bound="memory",
                        roof_pct=100 * hr["gbs"] / 5800.0,
                        achieved=hr["gbs"] / 1000.0,
                        unit="TB/s",
                    )
    return rows


# ------------------------------------------------------------------ statistics helpers
def roof_valid(r):
    """a roofline percentage is only quoted for rows that are not launch-bound and (if memory-bound) not cache-resident"""
    if r.get("latency_bound"):
        return False
    if r.get("small_ws"):
        return False
    if (
        r.get("bound") == "memory"
        and r.get("ws_mb") is not None
        and r["ws_mb"] < SMALL_MB
        and not str(r.get("family", "")).endswith("_cold")
    ):
        return False
    return True


def roof_cell(rows):
    """'median / max (n valid of N)' and the all-row median in brackets"""
    if not rows:
        return "-"
    v = [r["roof_pct"] for r in rows if roof_valid(r) and r.get("roof_pct") is not None]
    a = [r["roof_pct"] for r in rows if r.get("roof_pct") is not None]
    if not v:
        return f"不给百分比(全部 {len(rows)} 行为小工作集/延迟受限;参考:全部行中位 {med(a):.0f}%,可能被缓存抬高或被启动开销支配)"
    s = f"{med(v):.0f}% / {max(v):.0f}% ({len(v)}/{len(rows)} 行有效)"
    if len(v) < len(rows):
        s += f";含无效行的中位 {med(a):.0f}%(含延迟受限/小工作集行,仅供参考)"
    return s


def bound_cell(rows):
    c = collections.Counter(r.get("bound") for r in rows)
    parts = []
    if c.get("compute"):
        parts.append(f"计算 {c['compute']}")
    if c.get("memory"):
        parts.append(f"访存 {c['memory']}")
    return "/".join(parts)


def rel_stats(vals):
    v = [x for x in vals if x]
    if not v:
        return None
    return dict(n=len(v), geo=gm(v), best=max(v), med=med(v), worst=min(v))


def stat_cells(vals):
    s = rel_stats(vals)
    if not s:
        return "-", "-"
    return fr(s["geo"]), f"{fr(s['best'])} / {fr(s['med'])} / {fr(s['worst'])} (n={s['n']})"


def by_group(rows, keyf, pick):
    g = collections.OrderedDict()
    for r in rows:
        g.setdefault(keyf(r), []).append(r)
    return [(k, v) for k, v in g.items()]


def fam_lines(rows, refs, title_extra=""):
    """per-family stats table lines (one row per reference)"""
    out = []
    hdr = ["对比对象", "n", "几何平均", "最好 / 中位 / 最差"]
    body = []
    for lbl, key in refs:
        g, rg = stat_cells([r.get(key) for r in rows])
        n = len([1 for r in rows if r.get(key)])
        if n:
            body.append([lbl, n, g, rg])
    return table(hdr, body) if body else []


# ------------------------------------------------------------------ overview table with verified GitHub permalinks
_show_cache = {}
LINK_FAIL = []
LINK_OK = [0]


def git_lines(path):
    if path not in _show_cache:
        p = subprocess.run(
            ["git", "-C", REPO, "show", f"{COMMIT}:{path}"], capture_output=True, text=True
        )
        _show_cache[path] = p.stdout.splitlines() if p.returncode == 0 else None
    return _show_cache[path]


def link(path, line=None, label=None):
    """GitHub permalink at the fixed commit; a line number is verified against `git show COMMIT:path` (must be a def/class line)"""
    url = f"{GH}/blob/{COMMIT}/{path}" + (f"#L{line}" if line else "")
    txt = label or (f"{path}:{line}" if line else path)
    L = git_lines(path)
    if L is None:
        LINK_FAIL.append(f"{path} (not in {COMMIT})")
    elif line:
        if 1 <= int(line) <= len(L) and re.match(r"\s*(async\s+)?(def|class)\s", L[int(line) - 1]):
            LINK_OK[0] += 1
        else:
            LINK_FAIL.append(f"{path}:{line}")
    return f"[`{txt}`]({url})"


HELPERS = {
    "get_gemm_bf16xfp32_workspace",
    "get_attention_decode_task_workspace",
    "print_attention_decode_task",
    "assign_attention_decode_task",
    "reformat_x_scale",
    "stem_paged_kv",
    "topk_workspace_size",
    "topk_min_workspace_size",
    "topk_peak_workspace_size",
}
SECTION_OF = {}  # op name -> section label filled by build_doc


def parse_catalog():
    rows = []
    for line in open(CATALOG):
        m = re.match(r"^\| (.+?) \| `(.+?)` \| `(.+?)` \| `(.+?)` \| (.+?) \|$", line.strip())
        if m and m.group(1) not in ("类别",):
            rows.append(
                dict(
                    cat=m.group(1),
                    name=m.group(2),
                    py=m.group(3),
                    entry=m.group(4),
                    kern=m.group(5),
                )
            )
    return rows


EXTRA_OPS = [  # registered torch.ops names that have no Python wrapper of the same name (src/group_gemm/amd/entry.py, src/sampler/amd/entry.py, src/C/amd/__init__.py)
    (
        "GEMM(仅 torch.ops)",
        "group_gemm_fp8_cp_async",
        None,
        ("src/group_gemm/amd/entry.py", 197),
        "group_gemm.py",
    ),
    (
        "GEMM(仅 torch.ops)",
        "group_gemm_fp8_scatter_cp_async",
        None,
        ("src/group_gemm/amd/entry.py", 208),
        "group_gemm.py",
    ),
    (
        "采样(仅 torch.ops)",
        "fused_sampler_temperature_sample",
        None,
        ("src/sampler/amd/entry.py", 55),
        "sampler.py",
    ),
]


_tree = []


def resolve_kernel(kdir, name):
    """kernel file next to the entry; a cross-operator import (e.g. fuse_moe's use of group_gemm/amd/reformat.py) is found in the commit tree"""
    p = f"{kdir}/{name}"
    if git_lines(p) is not None:
        return p
    if not _tree:
        _tree.extend(
            subprocess.run(
                ["git", "-C", REPO, "ls-tree", "-r", "--name-only", COMMIT],
                capture_output=True,
                text=True,
            ).stdout.splitlines()
        )
    hit = [t for t in _tree if re.fullmatch(r"src/[^/]+/amd/" + re.escape(name), t)]
    return hit[0] if len(hit) == 1 else p


def overview_lines(cat_rows, SEC):
    out = []
    hdr = ["类别", "算子 `hpc.<name>`", "Python 接口", "AMD 入口", "Kernel / launcher", "性能节"]
    body = []
    for r in cat_rows:
        py = r["py"]
        pp, pl = py.rsplit(":", 1)
        pycell = link(pp, pl)
        if r["entry"] in ("—", "-", ""):
            ent = "—"
            kdir = None
        else:
            ep, el = r["entry"].rsplit(":", 1)
            ent = link(ep, el)
            kdir = os.path.dirname(ep)
        if r["kern"] in ("—", "-") or not kdir:
            kc = "—"
        else:
            kc = ", ".join(link(resolve_kernel(kdir, k.strip())) for k in r["kern"].split(","))
        nm = r["name"] + (" (辅助)" if r["name"] in HELPERS else "")
        body.append([r["cat"], f"`{nm}`", pycell, ent, kc, SEC.get(r["name"], "—")])
    for cat, name, py, (ep, el), kern in EXTRA_OPS:
        body.append(
            [
                cat,
                f"`{name}`",
                "—",
                link(ep, el),
                link(os.path.dirname(ep) + "/" + kern),
                SEC.get(name, "—"),
            ]
        )
    return table(hdr, body)


# ------------------------------------------------------------------ document sections: performance
def prefill_table(rows, ceil):
    rows = sorted(rows, key=lambda r: (r["S"], r["B"]))
    body = []
    for r in rows:
        body.append(
            [
                f"B={r['B']} S={r['S']}",
                us(r["hpc_us"]),
                us(r["aiter_us"]),
                us(r["flydsl_us"]),
                fr(r["rel_vs_aiter_pct"]),
                fr(r["rel_vs_flydsl_pct"]),
                f0(r["achieved"]),
                f"{r['roof_pct']:.1f}%" + (" (延迟受限)" if r["latency_bound"] else ""),
            ]
        )
    return table(
        [
            "形状",
            "我们 us",
            "AITER us",
            "FlyDSL us",
            "达到 AITER",
            "达到 FlyDSL",
            "TFLOPS",
            f"占实测 {ceil:.0f} TF 峰值",
        ],
        body,
    )


def decode_group_table(rows):
    body = []
    for mtp in (0, 2):
        for B in (1, 8, 32, 64, 128, 256):
            rr = [r for r in rows if r["mtp"] == mtp and r["B"] == B]
            if not rr:
                continue
            g1, _ = stat_cells([r.get("rel_vs_aiter_pct") for r in rr])
            w1 = min([r["rel_vs_aiter_pct"] for r in rr if r.get("rel_vs_aiter_pct")], default=None)
            g2, _ = stat_cells([r.get("rel_vs_flydsl_pct") for r in rr])
            w2 = min(
                [r["rel_vs_flydsl_pct"] for r in rr if r.get("rel_vs_flydsl_pct")], default=None
            )
            v = [r["roof_pct"] for r in rr if roof_valid(r)]
            body.append(
                [
                    mtp,
                    B,
                    len(rr),
                    g1,
                    fr(w1) if w1 else "-",
                    g2,
                    fr(w2) if w2 else "-",
                    f"{med(v):.0f}% / {max(v):.0f}%" if v else "延迟受限",
                    f"{min(r['hpc_us'] for r in rr):.0f}–{max(r['hpc_us'] for r in rr):.0f}",
                ]
            )
    return table(
        [
            "mtp",
            "B",
            "ctx 数",
            "达到最快 AITER(几何平均)",
            "最差",
            "达到 FlyDSL(几何平均)",
            "最差",
            "KV 带宽占 5.8 TB/s 中位 / 最高",
            "我们 us 范围",
        ],
        body,
    )


def extremes(rows, key, n=3, lab=lambda r: r["shape"]):
    rr = sorted([r for r in rows if r.get(key)], key=lambda r: r[key])
    if not rr:
        return ""
    w = ";".join(f"{lab(r)} {fr(r[key])}" for r in rr[:n])
    b = ";".join(f"{lab(r)} {fr(r[key])}" for r in rr[::-1][:n])
    return f"最差 {n} 个:{w}。最好 {n} 个:{b}。"


def sec_attention(attn, SEC):
    out = [
        "## 3. Attention(代码 `src/attention/amd/{prefill,prefill_fp8,decode,decode_fp8}.py`)",
        "",
    ]
    out += [
        "形状:HQ=32、HKV=4、D=128、causal;prefill 为 B×S 的 15 个组合(S=1024–32768),decode 为 ctx∈{2048,4096,8192,16384,32768} × B∈{1,8,32,64,128,256} × mtp∈{0,2}(mtp=2 即每序列 3 个 query)。"
        "KV cache 页大小:我们 64,AITER decode 16,FlyDSL decode 1024(各自原生布局,数据值相同)。prefill 吞吐 = 4·B·HQ·S²·D/2 ÷ 时间(causal);decode 的 KV 带宽 = (2·B·ctx·HKV·D·元素字节) ÷ 时间,"
        "计时用多份 KV 轮换(≥1.5 GB)避免 MALL/L2 命中。decode 的算术强度 = HQ·(mtp+1)/HKV = 8 或 24 FLOP/字节(bf16)/ 16 或 48(fp8),远低于 bf16 平衡点 "
        f"{CEIL_BF16/CEIL_HBM:.0f} FLOP/B、fp8 平衡点 {CEIL_FP8/CEIL_HBM:.0f} FLOP/B,所以 decode 访存受限;prefill 的算术强度约 S/4(按元素)量级,计算受限。",
        "",
    ]
    fams = [
        (
            "prefill_bf16_contig",
            "3.1 bf16 prefill,连续 K/V — `attention_prefill_bf16`",
            "AITER `ops.mha.flash_attn_func`(CK FMHA v3 汇编,causal);FlyDSL `kernels.attention.flash_attn_interface.flydsl_flash_attn_func`。同约定,同输入。",
            CEIL_BF16,
            ["attention_prefill_bf16"],
        ),
        (
            "prefill_bf16_paged",
            "3.2 bf16 prefill,paged KV — `attention_with_kvcache_prefill_bf16`",
            "参考与 3.1 相同(连续 K/V 的非分页实现):我们读 paged cache,参考读连续张量,**不是严格同约定**,分页开销落在我们身上。",
            CEIL_BF16,
            ["attention_with_kvcache_prefill_bf16"],
        ),
        (
            "prefill_fp8_pertensor",
            "3.3 fp8 per-tensor prefill — `attention_with_kvcache_prefill_fp8`",
            "AITER `ops.mha.flash_attn_fp8_pertensor_func`;FlyDSL `flydsl_flash_attn_func`(q/k/v descale=1)。我们读 paged cache(quant_type=QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR,scale 全 1);参考读连续张量。",
            CEIL_FP8,
            ["attention_with_kvcache_prefill_fp8"],
        ),
        (
            "prefill_fp8_pertoken",
            "3.4 fp8 per-token K prefill — `attention_with_kvcache_prefill_fp8`(K 按 token 量化)",
            "AITER/FlyDSL **没有 per-token-K 的 prefill**;下表对的是它们的 per-tensor 实现,只能当类比(本身多一次 per-token scale 读取与乘法),**不是同约定**。",
            CEIL_FP8,
            [],
        ),
    ]
    for fam, title, note, ceil, ops in fams:
        rr = [r for r in attn if r["family"] == fam]
        out += [f"### {title}", "", f"对比:{note}", ""]
        for o in ops:
            SEC[o] = "§" + title.split()[0]
        if fam == "prefill_fp8_pertoken":
            SEC["attention_with_kvcache_prefill_fp8"] = "§3.3, §3.4"
        out += fam_lines(rr, [("AITER", "rel_vs_aiter_pct"), ("FlyDSL", "rel_vs_flydsl_pct")]) + [
            ""
        ]
        out += [
            f"roofline(计算受限,实测 {ceil:.0f} TFLOPS):TFLOPS 中位 {med([r['achieved'] for r in rr]):.0f}、最高 {max(r['achieved'] for r in rr):.0f};占峰值 {roof_cell(rr)}。",
            "",
        ]
        out += prefill_table(rr, ceil) + [""]
    # blocksparse
    rr = [r for r in attn if r["family"] == "blocksparse_fp8"]
    SEC["attention_with_kvcache_blocksparse_prefill_fp8"] = "§3.5"
    out += [
        "### 3.5 blocksparse fp8 prefill — `attention_with_kvcache_blocksparse_prefill_fp8`",
        "",
        "无对应:AITER/FlyDSL 没有同一 128×128 块掩码约定的算子(掩码与量化约定不同),只给 roofline。B=1、128×128 块掩码、随机保留概率 keep(对角块恒保留);有效 TFLOPS 只计算活跃块;"
        "`dense` = 同一 kernel 族不加掩码(keep=1.0 时相当于 fp8 稠密 prefill)。",
        "",
    ]
    body = []
    for r in sorted(rr, key=lambda r: (r["S"], -r["keep"])):
        body.append(
            [
                r["S"],
                r["keep"],
                f"{r['active_frac']:.3f}",
                us(r["hpc_us"]),
                us(r["dense_us"]),
                fr(rel(r["dense_us"], r["hpc_us"])) if r["dense_us"] else "-",
                f0(r["achieved"]),
                f"{r['roof_pct']:.1f}%",
            ]
        )
    out += table(
        [
            "S",
            "keep",
            "活跃因果块占比",
            "我们 us",
            "稠密(keep=1)us",
            "相对稠密 kernel(稠密耗时 ÷ 我们耗时)",
            "有效 TFLOPS",
            "占 fp8 峰值",
        ],
        body,
    ) + [""]
    out += [
        f"roofline:占 fp8 峰值 {roof_cell(rr)};keep=1 时已接近稠密 fp8 prefill(约低 8%–11%);keep 越低,每个 program 的固定开销(加载 Q、写 O、调度,8K 约 47 µs、32K 约 200 µs)占比越高,仍低于稠密。",
        "",
    ]
    # decode
    dec = [
        (
            "decode_bf16",
            "3.6 bf16 decode — `attention_decode_bf16`",
            'AITER `aiter.pa_fwd_asm`(汇编)与 `paged_attn.PagedAttention.forward_decode`(HIP),取每个形状更快者为"最快 AITER";FlyDSL 没有 bf16 decode。',
        ),
        (
            "decode_fp8_pertensor",
            "3.7 fp8 per-tensor decode — `attention_decode_fp8`(KPERTENSOR)",
            "AITER `pa_fwd_asm`(fp8)/ `forward_decode`(fp8,HIP);FlyDSL `kernels.attention.pa_decode_fp8.pa_decode_ps_launch`。注意 AITER HIP fp8 的数值误差更大(相对误差约 0.13,其余约 0.027),其时间对应较低精度。",
        ),
        (
            "decode_fp8_pertoken",
            "3.8 fp8 per-token K decode — `attention_decode_fp8`(KPERTOKEN)",
            'FlyDSL `pa_decode_ps_launch(per_token_kv=True)` 为同约定;AITER 没有 per-token-K decode,表中"AITER"行是它的 per-tensor fp8 kernel(类比,**不同约定**:我们多读 per-token scale)。',
        ),
    ]
    for fam, title, note in dec:
        rr = [r for r in attn if r["family"] == fam]
        out += [f"### {title}", "", f"对比:{note}", ""]
        refs = [
            ("最快 AITER(asm / HIP 取优)", "rel_vs_aiter_pct"),
            ("AITER 汇编 `pa_fwd_asm`", "rel_vs_aiter_asm_pct"),
            ("AITER HIP `forward_decode`", "rel_vs_aiter_hip_pct"),
            ("FlyDSL", "rel_vs_flydsl_pct"),
        ]
        out += fam_lines(rr, refs) + [""]
        out += [
            f"roofline(访存受限,KV 带宽对 {CEIL_HBM} TB/s):{roof_cell(rr)};{len([r for r in rr if r['latency_bound']])} 个形状 <{LAT_US:.0f} µs 属延迟受限,不计入百分比。",
            "",
        ]
        out += decode_group_table(rr) + [""]
        out += [
            extremes(
                rr, "rel_vs_aiter_pct", lab=lambda r: f"mtp={r['mtp']} B={r['B']} ctx={r['ctx']}"
            )
            + "(对最快 AITER)",
            "",
        ]
    SEC["attention_decode_fp8"] = "§3.7, §3.8"
    SEC["attention_decode_bf16"] = "§3.6"
    SEC["assign_attention_decode_task"] = "§3.6–3.8(调度辅助,不单独计时)"
    return out


def gm_table(rows, show_a=True, show_f=True):
    hdr = ["形状", "我们 us"]
    if show_a:
        hdr += ["AITER us (后端)"]
    if show_f:
        hdr += ["FlyDSL us"]
    if show_a:
        hdr += ["达到 AITER"]
    if show_f:
        hdr += ["达到 FlyDSL"]
    hdr += ["TFLOPS", "roofline", "受限", "AI(FLOP/B)", "标注"]
    body = []
    for r in rows:
        c = [r["shape"], us(r["hpc_us"])]
        if show_a:
            c.append(
                us(r["aiter_us"])
                + (
                    f" ({r['aiter_backend']})"
                    if r.get("aiter_backend") and r.get("aiter_us")
                    else ""
                )
            )
        if show_f:
            c.append(us(r["flydsl_us"]))
        if show_a:
            c.append(fr(r["rel_vs_aiter_pct"]))
        if show_f:
            c.append(fr(r["rel_vs_flydsl_pct"]))
        flag = []
        if r.get("latency_bound"):
            flag.append("延迟受限")
        if not roof_valid(r) and not r.get("latency_bound"):
            flag.append("小工作集")
        pct = f"{r['roof_pct']:.0f}%" + ("*" if not roof_valid(r) else "")
        c += [
            f0(r["achieved"]),
            pct,
            {"compute": "计算", "memory": "访存"}.get(r["bound"], ""),
            f1(r.get("ai_flop_per_byte")),
            ("、".join(flag) + (" " if flag else "") + r.get("note", "")).strip(),
        ]
        body.append(c)
    return table(hdr, body)


def m_bucket(r):
    m = (
        int(re.search(r"m(?:/grp)?=(\d+)", r["shape"]).group(1))
        if "m" in r["shape"] and re.search(r"m(?:/grp)?=(\d+)", r["shape"])
        else None
    )
    if m is None:
        m = r.get("T")
    return "小(≤16)" if m <= 16 else ("中(17–512)" if m <= 512 else "大(≥1024)")


def grouped_table(rows, keyf, refs, cap=""):
    g = collections.OrderedDict()
    for r in rows:
        g.setdefault(keyf(r), []).append(r)
    hdr = (
        [cap or "分组", "n"]
        + [f"达到 {l}(几何平均 / 最差)" for l, _ in refs]
        + ["roofline 中位 / 最高(有效行)"]
    )
    body = []
    for k, rr in g.items():
        cells = []
        for _, key in refs:
            v = [r[key] for r in rr if r.get(key)]
            cells.append(f"{fr(gm(v))} / {fr(min(v))}" if v else "-")
        vv = [r["roof_pct"] for r in rr if roof_valid(r)]
        body.append(
            [k, len(rr)]
            + cells
            + [f"{med(vv):.0f}% / {max(vv):.0f}% ({len(vv)}/{len(rr)})" if vv else "不给百分比"]
        )
    return table(hdr, body)


def gm_roof_line(rows, unit="TFLOPS"):
    ai = [r["ai_flop_per_byte"] for r in rows if r.get("ai_flop_per_byte")]
    return (
        f"roofline:achieved {med([r['achieved'] for r in rows]):.0f} / {max(r['achieved'] for r in rows):.0f} TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 {roof_cell(rows)};"
        f"受限类型 {bound_cell(rows)};算术强度 {min(ai):.1f}–{max(ai):.1f} FLOP/B(机器平衡点:fp8 {CEIL_FP8/CEIL_HBM:.0f}、bf16 {CEIL_BF16/CEIL_HBM:.0f})。"
        if ai
        else ""
    )


def sec_gemm(gmr, misc, SEC):
    out = [
        "## 4. GEMM(代码 `src/group_gemm/amd/`、`src/gemm/amd/`)",
        "",
        "roofline 模型(各 benchmark 脚本一致,`gemm_moe/common.py::roofline`):ideal 时间 = max(FLOPs ÷ 峰值, 字节 ÷ 5.8 TB/s),roofline % = ideal ÷ 实测时间;字节 = 权重 + 激活 + 输出(各自脚本的模型)。"
        "标 `*` 的百分比属于小工作集(<200 MB 且访存受限)或延迟受限(<10 µs)行,可能被 MALL 抬高或被启动开销支配,不作结论。",
        "",
    ]
    # 4.1 dense
    SEC["group_gemm_blockwise_fp8"] = "§4.1, §4.3, §4.4"
    SEC["reformat_x_scale"] = "§4.7(辅助)"
    out += [
        "### 4.1 稠密 blockwise FP8 GEMM(G=1)— `group_gemm_blockwise_fp8`",
        "",
        "对比:AITER `gemm_a8w8_blockscale` 的 5 个后端取最快者:CK `gemm_a8w8_blockscale_bpreshuffle`、CK 非预混洗 `gemm_a8w8_blockscale`、汇编 `gemm_a8w8_blockscale_bpreshuffle_asm`、Triton `gemm_a8w8_blockscale_preshuffle`、"
        '以及 AITER 封装的 FlyDSL 后端 `gemm_a8w8_blockscale_flydsl`。**注意:**预混洗后端需要离线重排权重(计时里不含重排),我们读原始布局;所以"最快 AITER"常常是预混洗后端,对我们不利。'
        "约定相同:fp32 128×128 权重 scale、per-1×128 激活 scale。**冷权重** = 权重多份轮换跨约 1 GiB 以避开缓存;**热权重** = 同一份权重反复使用(缓存常驻)。N×K 取 4096×7168、7168×2048、2048×7168、1536×8192,m∈{1,16,32,64,128,256,1024,4096,8192}。",
        "",
    ]
    for tag, nm in (("cold", "冷权重"), ("warm", "热权重")):
        rr = [r for r in gmr if r["family"] == f"dense_blockwise_{tag}"]
        out += (
            [f"**{nm}**(n={len(rr)})", ""]
            + fam_lines(rr, [("最快 AITER 后端", "rel_vs_aiter_pct")])
            + [""]
        )
        out += [gm_roof_line(rr), ""]
        out += grouped_table(
            rr, lambda r: r["shape"].split(" m=")[0], [("AITER", "rel_vs_aiter_pct")], "按 N×K"
        ) + [""]
        out += grouped_table(rr, m_bucket, [("AITER", "rel_vs_aiter_pct")], "按 m") + [""]
        out += [extremes(rr, "rel_vs_aiter_pct"), ""]
    # 4.2/4.3
    for fam, title, ops, nm in (
        (
            "ggemm_pt_vs_flydsl",
            "4.2 分组 GEMM per-tensor — `group_gemm_pertensor_fp8` / `group_gemm_fp8`",
            ["group_gemm_pertensor_fp8", "group_gemm_fp8"],
            "per-tensor",
        ),
        (
            "ggemm_bw_vs_flydsl",
            "4.3 分组 GEMM blockwise — `group_gemm_blockwise_fp8`",
            [],
            "blockwise",
        ),
    ):
        rr = [r for r in gmr if r["family"] == fam]
        for o in ops:
            SEC[o] = "§4.2, §4.4"
        out += [
            f"### {title}",
            "",
            "对比:FlyDSL `kernels.moe.moe_gemm_2stage` 的 stage1 / stage2(+reduce)(G=32 个专家、N×K=4096×7168 与 7168×2048,m/组=8–4096)。**不是严格 apples-to-apples:**FlyDSL 的 stage 同时做 gather / SiLU / reduce,而我们这里只测裸分组 GEMM;"
            "AITER 没有对应的分组 GEMM,故不比 AITER。",
            "",
        ]
        out += (
            fam_lines(rr, [("FlyDSL", "rel_vs_flydsl_pct")])
            + [""]
            + [gm_roof_line(rr), ""]
            + gm_table(rr, show_a=False)
            + [""]
        )
    # 4.4 sweeps
    out += [
        "### 4.4 分组 GEMM 扫描(仅 roofline,无对应)— `group_gemm_pertensor_fp8`、`group_gemm_blockwise_fp8`、`group_gemm_fp8`(旧入口)",
        "",
        "三种形状 G=8 N4096 K7168 / G=32 N2048 K7168 / G=64 N7168 K2048,m/组=8–2048。无 AITER/FlyDSL 的同约定分组 GEMM,只给 roofline。",
        "",
    ]
    for fam, nm in (
        ("ggemm_pt_sweep", "per-tensor"),
        ("ggemm_bw_sweep", "blockwise"),
        ("group_gemm_fp8_legacy", "旧入口 `group_gemm_fp8`"),
    ):
        rr = [r for r in gmr if r["family"] == fam]
        out += [f"**{nm}**(n={len(rr)}):{gm_roof_line(rr)}", ""]
        out += grouped_table(rr, lambda r: r["shape"].split(" m/grp=")[0], [], "按形状") + [""]
    # 4.5 bf16xfp32
    rr = [r for r in gmr if r["family"] == "gemm_bf16xfp32"]
    SEC["gemm_bf16xfp32"] = "§4.5"
    SEC["get_gemm_bf16xfp32_workspace"] = "§4.5(辅助)"
    out += [
        "### 4.5 `gemm_bf16xfp32`(路由 GEMM,fp32 级精度)",
        "",
        "对比:AITER `tuned_gemm.gemm_a16w16`、FlyDSL `kernels.gemm.gemm_a16w16_gfx950`(fp32 输出)。**不同口径:**我们用两次 bf16 GEMM(w_high + w_low)得到 fp32 级精度,参考只做一次 GEMM(权重被舍入到 bf16)。"
        '下表"达到"列是对**单次**参考调用(对我们不利);"对 2× 参考"把参考时间乘 2 作等精度类比(推断,不是实测的同精度 kernel)。n∈{192,2048},K=4096。',
        "",
    ]
    out += fam_lines(
        rr,
        [
            ("AITER(单次)", "rel_vs_aiter_pct"),
            ("FlyDSL(单次)", "rel_vs_flydsl_pct"),
            ("AITER ×2(类比)", "rel_vs_2x_aiter_pct"),
            ("FlyDSL ×2(类比)", "rel_vs_2x_flydsl_pct"),
        ],
    ) + [""]
    out += [gm_roof_line(rr), ""] + gm_table(rr) + [""]
    # 4.6 gated
    rr = [r for r in gmr if r["family"] == "gated_mla_gemm"]
    SEC["gated_mla_gemm"] = "§4.6"
    out += [
        "### 4.6 `gated_mla_gemm`",
        "",
        '对比:AITER / FlyDSL 的 bf16 GEMM(`gemm_a16w16`)**再加** torch 的 sigmoid×mul(两个库都没有融合版);所以参考是"GEMM + 单独的门控 kernel",我们是融合 kernel。N=16384、K=6144。',
        "",
    ]
    out += (
        fam_lines(rr, [("AITER+门控", "rel_vs_aiter_pct"), ("FlyDSL+门控", "rel_vs_flydsl_pct")])
        + [""]
        + [gm_roof_line(rr), ""]
        + gm_table(rr)
        + [""]
    )
    out += [
        "### 4.7 `reformat_x_scale`(辅助,blockwise 激活 scale 重排)",
        "",
        "访存型小 kernel,AITER/FlyDSL 无对应,只给 roofline。",
        "",
    ]
    out += misc_group_tables([r for r in misc if r["op"] == "reformat_x_scale"]) + [""]
    return out


def sec_moe(gmr, misc, SEC):
    out = ["## 5. MoE(代码 `src/fuse_moe/amd/`)", ""]
    SEC["fuse_moe"] = SEC["fuse_moe_pertensor_fp8"] = "§5.1"
    SEC["fuse_moe_blockwise"] = SEC["fuse_moe_blockwise_fp8"] = "§5.2"
    SEC["fuse_moe_mxfp8"] = "§5.3"
    SEC["count_and_gather"] = "§5.4"
    SEC["reduce"] = "§5.5"
    out += [
        '融合 MoE 为 gather → stage1(GEMM+SwiGLU)→ stage2(GEMM+reduce)。形状:E∈{32,128,256},T∈{1,2,4,8,16,32,64,256,1024,4096,16384}(top-8),FP8 权重,"冷权重"计时。'
        "**对比口径(不是严格 apples-to-apples):**AITER `fused_moe.fused_moe` 接受 bf16 输入并在内部量化,且 per-tensor 对应 `QuantType.per_Tensor`/`per_Token` 两种取优;blockwise 对应 `per_1x128`;"
        'FlyDSL 没有整套融合 MoE,参考值 = FlyDSL stage1 + stage2_reduce 的实测 + 排序、输入量化、stage1 输出量化的实测之和(**估算**,标为"FlyDSL 估算");**E=256 时 FlyDSL 发生访存故障,没有 FlyDSL 行**(E=128 可作代理)。',
        "roofline 模型(`c3_ours_moe.py`):FLOPs = 2·T·topk·3·H·I;字节 = E_touched·3·H·I(FP8 权重)+ T·H + 2·T·H,其中 E_touched = E·(1−(1−topk/E)^T) 是随机路由下被命中专家数的**期望**;"
        "因此个别行的 roofline 略超过 100%(模型对被命中专家数的估计误差,或缓存辅助),不是物理上超过上限。",
        "",
    ]
    for fam, title, nm in (
        (
            "fuse_moe_pertensor",
            "5.1 `fuse_moe` / `fuse_moe_pertensor_fp8`(per-tensor FP8)",
            "per-tensor",
        ),
        (
            "fuse_moe_blockwise",
            "5.2 `fuse_moe_blockwise` / `fuse_moe_blockwise_fp8`(blockwise FP8)",
            "blockwise",
        ),
    ):
        rr = [r for r in gmr if r["family"] == fam]
        out += (
            [f"### {title}", ""]
            + fam_lines(
                rr,
                [
                    ("AITER", "rel_vs_aiter_pct"),
                    ("FlyDSL 估算", "rel_vs_flydsl_pct"),
                    ("两者中更快者", "rel_vs_best_pct"),
                ],
            )
            + [""]
        )
        out += [gm_roof_line(rr), ""]
        out += grouped_table(
            rr,
            lambda r: f"E={r['E']}",
            [("AITER", "rel_vs_aiter_pct"), ("最快参考", "rel_vs_best_pct")],
            "按专家数 E",
        ) + [""]
        out += grouped_table(
            rr,
            lambda r: "T " + m_bucket(r),
            [("AITER", "rel_vs_aiter_pct"), ("最快参考", "rel_vs_best_pct")],
            "按 token 数 T",
        ) + [""]
        out += [extremes(rr, "rel_vs_best_pct", lab=lambda r: r["shape"]) + "(对两者中更快者)", ""]
    rr = [r for r in gmr if r["family"] == "fuse_moe_mxfp8"]
    out += [
        "### 5.3 `fuse_moe_mxfp8`(MXFP8 / 打包 MXFP4 权重)",
        "",
        "无对应:权重/scale 布局(FlashInfer `layout_128x4`)与 AITER、FlyDSL 的 mxfp 实现不同,无法同输入比较,只给 roofline。E=32。",
        "",
    ]
    out += [gm_roof_line(rr), ""] + gm_table(rr, show_a=False, show_f=False) + [""]
    return out


def misc_group_tables(rows, intro_ref_note=""):
    """per (op, hpc variant, reference) stats + a roofline table per (op, hpc variant)"""
    g = collections.OrderedDict()
    for r in rows:
        g.setdefault((r["op"], r["hpc_impl"], r["ref_impl"]), []).append(r)
    body = []
    for (op, h, ref), rr in g.items():
        v = [r["rel_pct"] for r in rr if r["rel_pct"]]
        if not v:
            continue
        s = rel_stats(v)
        lo = min((r for r in rr if r["rel_pct"]), key=lambda r: r["rel_pct"])
        hi = max((r for r in rr if r["rel_pct"]), key=lambda r: r["rel_pct"])
        body.append(
            [
                f"`{h.replace('hpc ', '')}`",
                ref or "-",
                s["n"],
                fr(s["geo"]),
                f"{fr(s['best'])} / {fr(s['med'])} / {fr(s['worst'])}",
                f"{lo['shape'][:48]}",
                f"{hi['shape'][:48]}",
            ]
        )
    out = (
        table(
            [
                "我们的变体",
                "对比对象",
                "n",
                "几何平均",
                "最好 / 中位 / 最差",
                "最差用例",
                "最好用例",
            ],
            body,
        )
        if body
        else []
    )
    # roofline table
    g2 = collections.OrderedDict()
    seen = set()
    for r in rows:
        if (r["op"], r["hpc_impl"], r["shape"]) in seen:
            continue
        seen.add((r["op"], r["hpc_impl"], r["shape"]))
        g2.setdefault((r["op"], r["hpc_impl"]), []).append(r)
    b2 = []
    for (op, h), rr in g2.items():
        b2.append(
            [
                f"`{h.replace('hpc ', '')}`",
                len(rr),
                bound_cell(rr),
                f"{med([r['achieved'] for r in rr if r['achieved'] is not None]):.2f} {rr[0]['unit']}",
                roof_cell(rr),
                sum(1 for r in rr if r["small_ws"]),
                sum(1 for r in rr if r["latency_bound"]),
            ]
        )
    out += [""] + table(
        [
            "我们的变体",
            "n",
            "受限类型",
            "achieved 中位",
            "roofline(中位 / 最高,有效行)",
            "小工作集行数",
            "延迟受限行数",
        ],
        b2,
    )
    return out


def sec_misc(misc, SEC):
    sections = [
        (
            "6",
            "iHC(代码 `src/iHC/amd/iHC.py`)",
            ["fuse_ihc_pre", "fuse_ihc_post", "fuse_ihc_head", "fuse_ihc_post_pre"],
            "对比:AITER `mhc_pre`(24 mixes,sinkhorn×20;head 用 hc_head 模式)、`mhc_post`(comb=identity)、`mhc_fused_post_pre`。同一类 hyper-connection 算法,**接口不同**(只能参考算法/性能);FlyDSL 无对应。"
            "形状:H∈{4096,6144}、N=批 token 数。访存受限的小 kernel。",
        ),
        (
            "7",
            "RoPE + KV 写入(代码 `src/rope/amd/rope.py`)",
            ["rope_norm_store_kv", "rope_norm_store_kv_fp8"],
            "对比:AITER `fused_qk_norm_rope_cache_quant_shuffle`(norm→rope→写 cache,与 `policy 2` 同流程);FlyDSL `fused_rope_cache`(仅 rope、flash 布局,对 `policy 0`)。"
            "**两种变体要分开看:**默认 `clear_tail=True` 保持原语义(清零每个请求最后一个 KV 块的未用行),`clear_tail=False` 跳过清零(仅当没人读这些行时才可用;CUDA 侧尚未实现,会报错)。"
            "AITER 的 cache 布局为 shuffle 布局,与我们不同(各自原生布局)。",
        ),
        (
            "8",
            "激活与量化(代码 `src/activation/amd/act.py`)",
            [
                "act_mul_and_quant",
                "masked_act_mul_and_quant",
                "masked_act_mul_and_blockwise_quant",
                "scaled_fp8_quant",
            ],
            "对比:AITER `scaled_silu_and_mul`(静态 scale,同约定)、`silu_and_mul_quant`(per-128 动态量化,**约定不同**)、`static_per_tensor_quant`(同约定,逐位一致)、`dynamic_per_tensor_quant`(动态,**约定不同**)。"
            'masked 变体:AITER 没有 mask,"dense" 行是只处理有效行的稠密调用(对我们不利),"all padded rows" 行是 AITER 处理含填充行的全部行(对我们有利,AITER 需要处理填充)。FlyDSL 无对应(只有测试用 quant)。',
        ),
        (
            "9",
            "归一化(代码 `src/normalization/amd/norm.py`)",
            ["rmsnorm"],
            "对比:AITER `rmsnorm2d_fwd_opus`(bf16 输出,不量化)、`rmsnorm2d_fwd_with_dynamicquant_opus`(动态量化);FlyDSL `kernels.norm.rmsnorm_kernel.rmsnorm_fwd`(bf16 输出)。**输出类型不同:**我们写静态 scale 的 fp8(字节更少),参考写 bf16;`is_moe` 变体输出 fp32 + 2×fp8,无对应。",
        ),
        (
            "10",
            "TopK(代码 `src/topk/amd/topk.py`)",
            ["topk"],
            "对比:AITER `ops.topk.top_k_per_row_prefill`、`ops.topk_select.topk_select`、`torch.topk(sorted=False)`。AMD 侧注册名为 `topk_filtered`(Python 包装 `hpc.topk`);形状:M 行 × N 列 logits,k∈{512,2048}。FlyDSL 无对应。",
        ),
        (
            "11",
            "采样(代码 `src/sampler/amd/sampler.py`)",
            ["fused_sampler"],
            "对比:AITER `ops.sample.random_sample`(temperature + Gumbel,同类)、`greedy_sample`(argmax 下限,**语义不同**,只是下限参考)、`softmax + top_k_top_p_sampling_from_probs`(管线类比,不同约定)。FlyDSL 无对应。vocab=120832。",
        ),
        (
            "12",
            "STEM(代码 `src/stem/amd/`)",
            [
                "stem_oam_prep_paged_kv",
                "stem_oam_prep_varlen_q",
                "stem_oam_gemm",
                "stem_tpd",
                "stem_paged_kv",
            ],
            "无对应:AITER 的 `qsa`/`msa_block_select`/`vsa_sparse_attention` 是不同的稀疏注意力算法,FlyDSL 无;只给 roofline(见 `hpcops_aiter_flydsl.md` 对照表)。",
        ),
    ]
    out = []
    for num, title, ops, note in sections:
        out += [f"## {num}. {title}", "", note, ""]
        rr = [r for r in misc if r["op"] in ops or (r["op"] == "rmsnorm" and "rmsnorm" in ops)]
        for o in ops:
            SEC[{"rmsnorm": "fused_rmsnorm_with_scale", "topk": "topk"}.get(o, o)] = f"§{num}"
        out += misc_group_tables(rr) + [""]
    SEC["topk_filtered"] = SEC["topk_workspace_size"] = SEC["topk_min_workspace_size"] = SEC[
        "topk_peak_workspace_size"
    ] = "§10(辅助)"
    SEC["topk_filtered_workspace_size"] = SEC["topk_filtered_min_workspace_size"] = SEC[
        "topk_filtered_peak_workspace_size"
    ] = "§10(辅助)"
    SEC["fused_sampler_temperature_sample"] = "§11"
    SEC["stem_paged_kv"] = "§12(辅助)"
    return out


def misc_moe_lines(misc):
    out = []
    for op, title, note in (
        (
            "count_and_gather",
            "### 5.4 `count_and_gather`(路由排序 + gather)",
            "对比:AITER `moe_sorting_fwd`(CK,仅排序)、`moe_sorting_opus_fwd`、`fused_moe.moe_sorting` 默认后端(仅排序);`moe_sorting_fwd + torch index_select`(排序 + gather 的代理,**唯一口径对齐的一项**);FlyDSL `moe_sorting_flydsl`(仅排序)。"
            '我们的 kernel 同时做排序与 gather fp8 行,所以对"纯排序"参考不公平(对我们不利),只有带 gather 的代理是同口径。',
        ),
        (
            "reduce",
            "### 5.5 `reduce`(MoE 输出加权求和)",
            "对比:AITER `ops.moe_op.moe_sum`(identity 位置、score=1、无共享专家的最简口径,K=8 时 AITER 退化为 `torch.sum`)、FlyDSL `compile_moe_reduction`;随机 pos + score + shared 变体无对应。",
        ),
    ):
        out += [title, "", note, ""] + misc_group_tables([r for r in misc if r["op"] == op]) + [""]
    return out


# ------------------------------------------------------------------ headline table + summary
def cl(h):
    return f"[`{h}`]({GH}/commit/{h})"


PR03 = "[PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)"
AH_MIN = 100.5  # X rounds to >= 101: counted as "ahead"


def sel(misc, op, hsub, rsub):
    return [
        r
        for r in misc
        if r["op"] == op and hsub in r["hpc_impl"] and (rsub is None or rsub in r["ref_impl"])
    ]


def mkrec(shape, row, ours, ref_us, refname, kind, extra=""):
    X = rel(ref_us, ours)
    if X is None:
        return None
    roof = "-"
    if row.get("roof_pct") is not None:
        roof = f"{row['roof_pct']:.0f}%" + ("" if roof_valid(row) else "*")
    note = []
    if row.get("latency_bound"):
        note.append("延迟/启动开销主导")
    if extra:
        note.append(extra)
    return dict(
        X=X,
        shape=shape,
        ours=ours,
        ref_us=ref_us,
        refname=refname,
        kind=kind,
        roof=roof,
        note="、".join(note),
        row=row,
        ahead=X >= AH_MIN,
    )


def attrs_of(rec):
    r = rec["row"]
    d = {}
    for k in ("B", "S", "ctx", "mtp", "E", "T"):
        if r.get(k) not in (None, ""):
            d[k] = r[k]
    for k, v in re.findall(r"([A-Za-z/]+)=(\d+)", rec["shape"]):
        d.setdefault(k, int(v))
    return d


def headline(attn, gmr, misc):
    H = []
    A = lambda fam: [r for r in attn if r["family"] == fam]
    G = lambda fam: [r for r in gmr if r["family"] == fam]

    def add(cat, label, sec, A_, F_, roof, note, dep, tag):
        A_ = [x for x in A_ if x]
        F_ = [x for x in F_ if x]
        H.append(
            dict(
                cat=cat,
                label=label,
                sec=sec,
                A=A_,
                F=F_,
                aiter=[x["X"] for x in A_],
                fly=[x["X"] for x in F_],
                roof=roof,
                note=note,
                dep=dep,
                tag=tag,
            )
        )

    pshape = lambda r: f"B={r['B']} S={r['S']}"
    dshape = lambda r: f"mtp={r['mtp']} B={r['B']} ctx={r['ctx']}"
    for fam, lab, sec, note, an, dep, tag in (
        (
            "prefill_bf16_contig",
            "bf16 prefill(连续 K/V)",
            "§3.1",
            "",
            "AITER flash_attn_func",
            f"{cl('ea1eeb4')}(tile-major grid、XCD head 重映射、K 转置加载);FlagTree 不依赖(PR03 对 bf16 prefill 约 ±1%)",
            "ea1eeb4",
        ),
        (
            "prefill_bf16_paged",
            "bf16 prefill(paged KV)",
            "§3.2",
            "参考非分页",
            "AITER flash_attn_func(非分页)",
            f"{cl('ea1eeb4')};FlagTree 不依赖",
            "ea1eeb4",
        ),
        (
            "prefill_fp8_pertensor",
            "fp8 prefill per-tensor",
            "§3.3",
            "参考非分页",
            "AITER flash_attn_fp8_pertensor_func(非分页)",
            f"{cl('ea1eeb4')}(fp8 异步拷贝路径)+ {PR03}(无它 fp8 prefill 慢 16–36%)",
            "ea1eeb4+PR03",
        ),
        (
            "prefill_fp8_pertoken",
            "fp8 prefill per-token K",
            "§3.4",
            "对 per-tensor 参考,类比",
            "AITER flash_attn_fp8_pertensor_func(类比)",
            f"{cl('ea1eeb4')}",
            "ea1eeb4",
        ),
    ):
        r = A(fam)
        fn = (
            an.replace("AITER", "FlyDSL")
            .split("(")[0]
            .replace("flash_attn_func", "flydsl_flash_attn_func")
            .replace("flash_attn_fp8_pertensor_func", "flydsl_flash_attn_func")
        )
        add(
            "Attention",
            lab,
            sec,
            [mkrec(pshape(x), x, x["hpc_us"], x["aiter_us"], an, "AITER") for x in r],
            [mkrec(pshape(x), x, x["hpc_us"], x["flydsl_us"], fn, "FlyDSL") for x in r],
            r,
            note,
            dep,
            tag,
        )
    r = A("blocksparse_fp8")
    add("Attention", "blocksparse fp8 prefill", "§3.5", [], [], r, "无对应", "无参考", "—")

    def dec_a(x, ana=False):
        asm, hip = x.get("aiter_asm_us"), x.get("aiter_hip_us")
        cands = [
            (v, n)
            for v, n in ((asm, "AITER pa_fwd_asm"), (hip, "AITER paged_attn.forward_decode(HIP)"))
            if v
        ]
        if not cands:
            return None
        v, n = min(cands)
        ex = "AITER HIP fp8 精度较低" if ("HIP" in n and x["family"] != "decode_bf16") else ""
        if ana:
            ex = (ex + "、" if ex else "") + "AITER 为 per-tensor kernel(类比)"
        return mkrec(dshape(x), x, x["hpc_us"], v, n, "AITER", ex)

    for fam, lab, sec, note, an, dep, tag in (
        (
            "decode_bf16",
            "bf16 decode",
            "§3.6",
            "FlyDSL 无 bf16 decode",
            False,
            f"{cl('903cd7a')}(split-KV combine、decode_plan 重调);FlagTree 不依赖",
            "903cd7a",
        ),
        (
            "decode_fp8_pertensor",
            "fp8 per-tensor decode",
            "§3.7",
            "AITER HIP fp8 精度较低;对 AITER 的最好 case 是对其 HIP 路径,同形状 FlyDSL 更快",
            False,
            f"{cl('903cd7a')};FlagTree 不依赖(decode 在原版编译器上 ±1%)",
            "903cd7a",
        ),
        (
            "decode_fp8_pertoken",
            "fp8 per-token K decode",
            "§3.8",
            "AITER 行为 per-tensor 类比",
            True,
            f"{cl('903cd7a')}(per-token 的 waves_per_eu 规则与 scale 广播)",
            "903cd7a",
        ),
    ):
        r = A(fam)
        add(
            "Attention",
            lab,
            sec,
            [dec_a(x, an) for x in r],
            [
                mkrec(
                    dshape(x),
                    x,
                    x["hpc_us"],
                    x["flydsl_us"],
                    "FlyDSL pa_decode_ps_launch",
                    "FlyDSL",
                )
                for x in r
                if x.get("flydsl_us")
            ],
            r,
            note,
            dep,
            tag,
        )
    # GEMM
    for fam, lab, note in (
        (
            "dense_blockwise_cold",
            "稠密 blockwise GEMM(冷权重)",
            "AITER 取 5 后端最快,含预混洗权重后端(对我们不利)",
        ),
        ("dense_blockwise_warm", "稠密 blockwise GEMM(热权重)", "同上"),
    ):
        r = G(fam)
        add(
            "GEMM",
            lab,
            "§4.1",
            [
                mkrec(
                    x["shape"],
                    x,
                    x["hpc_us"],
                    x["aiter_us"],
                    f"AITER gemm_a8w8_blockscale 后端 {x['aiter_backend']}",
                    "AITER",
                )
                for x in r
            ],
            [],
            r,
            note,
            f"{cl('fdb9e0e')}(稠密小 m kernel;冷权重 7168×2048 m≤64:15.7→7.3 µs);blockwise 另有 {PR03}(约 2–5%)",
            "fdb9e0e+PR03",
        )
    r = G("ggemm_pt_vs_flydsl")
    add(
        "GEMM",
        "分组 GEMM per-tensor",
        "§4.2",
        [],
        [
            mkrec(
                x["shape"],
                x,
                x["hpc_us"],
                x["flydsl_us"],
                "FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)",
                "FlyDSL",
                "FlyDSL stage 做额外工作,有利于我们",
            )
            for x in r
        ],
        r,
        "FlyDSL stage 含额外工作(对我们有利的口径)",
        f"{PR03}(无它 per-tensor 分组 GEMM 慢 4–11%);{cl('9f55cad')}/{cl('7fa57d4')}(>2 GB 分窗)",
        "PR03",
    )
    r = G("ggemm_bw_vs_flydsl")
    add(
        "GEMM",
        "分组 GEMM blockwise",
        "§4.3",
        [],
        [
            mkrec(
                x["shape"],
                x,
                x["hpc_us"],
                x["flydsl_us"],
                "FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)",
                "FlyDSL",
                "FlyDSL stage 做额外工作,有利于我们",
            )
            for x in r
        ],
        r,
        "FlyDSL stage 含额外工作(对我们有利的口径)",
        f"{cl('fdb9e0e')}(blockwise 重写)+ {PR03}(约 2–5%)",
        "fdb9e0e+PR03",
    )
    r = G("gemm_bf16xfp32")
    add(
        "GEMM",
        "`gemm_bf16xfp32`(单次参考口径)",
        "§4.5",
        [
            mkrec(
                x["shape"],
                x,
                x["hpc_us"],
                x["aiter_us"],
                "AITER tuned_gemm.gemm_a16w16(单次)",
                "AITER",
            )
            for x in r
        ],
        [
            mkrec(
                x["shape"],
                x,
                x["hpc_us"],
                x["flydsl_us"],
                "FlyDSL gemm_a16w16_gfx950(单次)",
                "FlyDSL",
            )
            for x in r
        ],
        r,
        "我们 2 次 GEMM 得 fp32 精度,参考 1 次;对 AITER 的 3 个领先是对其'没有调优配置'的兜底路径(hipBLASLt / skinny kernel)",
        "无专门性能提交(功能提交)",
        "—",
    )
    r = G("gated_mla_gemm")
    add(
        "GEMM",
        "`gated_mla_gemm`",
        "§4.6",
        [
            mkrec(
                x["shape"], x, x["hpc_us"], x["aiter_us"], "AITER gemm_a16w16 + torch 门控", "AITER"
            )
            for x in r
        ],
        [
            mkrec(
                x["shape"],
                x,
                x["hpc_us"],
                x["flydsl_us"],
                "FlyDSL gemm_a16w16 + torch 门控",
                "FlyDSL",
            )
            for x in r
        ],
        r,
        "参考 = GEMM + torch 门控;领先主要来自省掉参考的门控 kernel,对 AITER 单纯 GEMM 在 m≥1024 仍落后(m=1024 约 67%),只有 m=256 例外",
        "无专门性能提交",
        "—",
    )
    for fam, lab, sec in (
        ("ggemm_pt_sweep", "分组 GEMM per-tensor 扫描", "§4.4"),
        ("ggemm_bw_sweep", "分组 GEMM blockwise 扫描", "§4.4"),
        ("group_gemm_fp8_legacy", "`group_gemm_fp8`(旧入口)", "§4.4"),
    ):
        add("GEMM", lab, sec, [], [], G(fam), "无对应", "无参考", "—")
    for fam, lab, sec, dep, tag in (
        (
            "fuse_moe_pertensor",
            "`fuse_moe` per-tensor",
            "§5.1",
            f"{cl('28c7237')}(路由/gather/解码路径)、{cl('c20a311')};T=4096 另有 {PR03}(约 2.3%)",
            "28c7237",
        ),
        (
            "fuse_moe_blockwise",
            "`fuse_moe_blockwise`",
            "§5.2",
            f"{cl('28c7237')}(窄 stage1)+ {cl('fdb9e0e')};大 T 另有 {PR03}",
            "28c7237+fdb9e0e",
        ),
    ):
        r = G(fam)
        add(
            "MoE",
            lab,
            sec,
            [
                mkrec(
                    x["shape"],
                    x,
                    x["hpc_us"],
                    x["aiter_us"],
                    f"AITER fused_moe({x['aiter_backend']})",
                    "AITER",
                    "AITER 内部量化 bf16 输入,有利于我们",
                )
                for x in r
                if x.get("aiter_us")
            ],
            [
                mkrec(
                    x["shape"],
                    x,
                    x["hpc_us"],
                    x["flydsl_us"],
                    "FlyDSL stage1+stage2+sort+quant(估算)",
                    "FlyDSL",
                    "FlyDSL 为估算",
                )
                for x in r
                if x.get("flydsl_us")
            ],
            r,
            "FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL",
            dep,
            tag,
        )
    add("MoE", "`fuse_moe_mxfp8`", "§5.3", [], [], G("fuse_moe_mxfp8"), "无对应", "无参考", "—")

    # misc
    def M(cat, lab, sec, op, a, f, note, dep, tag, extraA=None):
        ra = sel(misc, op, *a) if a else []
        rf = sel(misc, op, *f) if f else []
        base = ra or rf
        roofrows = [
            r
            for r in sel(misc, op, (a or f)[0], None)
            if r["ref_impl"] == (base[0]["ref_impl"] if base else "")
        ] or sel(misc, op, (a or f)[0], None)
        mk = lambda x, kind: mkrec(
            x["shape"],
            x,
            x["hpc_us"],
            x["ref_us"],
            x["ref_impl"],
            kind,
            (extraA or "") if kind == "AITER" else "",
        )
        add(
            cat,
            lab,
            sec,
            [mk(x, "AITER") for x in ra],
            [mk(x, "FlyDSL") for x in rf],
            roofrows,
            note,
            dep,
            tag,
        )

    M(
        "MoE",
        "`count_and_gather`(对 AITER 排序 + gather 代理)",
        "§5.4",
        "count_and_gather",
        ("hpc count_and_gather", "index_select"),
        None,
        "代理里含 3 个胶水 kernel(profiler);S=4096 我们自己的 gather 比 torch 慢约 9%;`fuse_moe` 不走这个 gather",
        f"{cl('28c7237')}(gather 重写、三 launch 排序)",
        "28c7237",
    )
    M(
        "MoE",
        "`count_and_gather`(对纯排序参考)",
        "§5.4",
        "count_and_gather",
        ("hpc count_and_gather", "sort only"),
        ("hpc count_and_gather", "flydsl"),
        "口径不同:参考只排序,我们还做 gather(对我们不利)",
        f"{cl('28c7237')}",
        "28c7237",
    )
    M(
        "MoE",
        "`reduce`",
        "§5.5",
        "reduce",
        ("identity pos", "moe_sum"),
        ("identity pos", "compile_moe_reduction"),
        "K=8 时 AITER 退化为 torch.sum;K=4 S=4096 的领先落在 MALL 常驻的工作集上,K=8 大 S 比 torch.sum 慢约 11%",
        "无专门性能提交(功能提交)",
        "—",
    )
    for op, lab in (
        ("fuse_ihc_pre", "`fuse_ihc_pre`"),
        ("fuse_ihc_post", "`fuse_ihc_post`"),
        ("fuse_ihc_head", "`fuse_ihc_head`"),
        ("fuse_ihc_post_pre", "`fuse_ihc_post_pre`"),
    ):
        M(
            "iHC",
            lab,
            "§6",
            op,
            (f"hpc {op}", "mhc_"),
            None,
            "接口不同,类比",
            f"{cl('34544d5')}(H=6144 重写,仅 H=6144 行)",
            "34544d5",
        )
    M(
        "RoPE",
        "`rope_norm_store_kv` 默认(clear_tail=True)",
        "§7",
        "rope_norm_store_kv",
        ("(norm->rope, policy 2)", "aiter"),
        ("(rope only, policy 0)", "flydsl"),
        "FlyDSL 仅 rope(对 policy 0)",
        f"{cl('134ffa9')}(清零 program 拆分、加载提前)",
        "134ffa9",
    )
    M(
        "RoPE",
        "`rope_norm_store_kv` clear_tail=False",
        "§7",
        "rope_norm_store_kv",
        ("(norm->rope, policy 2, clear_tail=False)", "aiter"),
        ("(rope only, policy 0, clear_tail=False)", "flydsl"),
        "前提:无人读 KV 尾部",
        f"{cl('134ffa9')}(`clear_tail` 参数)",
        "134ffa9",
        "clear_tail=False 前提",
    )
    M(
        "RoPE",
        "`rope_norm_store_kv_fp8` 默认",
        "§7",
        "rope_norm_store_kv_fp8",
        ("(norm->rope, dyn q fp8)", "aiter"),
        None,
        "",
        f"{cl('134ffa9')}",
        "134ffa9",
    )
    M(
        "RoPE",
        "`rope_norm_store_kv_fp8` clear_tail=False",
        "§7",
        "rope_norm_store_kv_fp8",
        ("(norm->rope, dyn q fp8, clear_tail=False)", "aiter"),
        None,
        "前提:无人读 KV 尾部",
        f"{cl('134ffa9')}",
        "134ffa9",
        "clear_tail=False 前提",
    )
    M(
        "激活",
        "`act_mul_and_quant`",
        "§8",
        "act_mul_and_quant",
        ("hpc act_mul_and_quant", "scaled_silu_and_mul"),
        None,
        "同约定",
        f"{cl('6c50159')}",
        "6c50159",
    )
    M(
        "激活",
        "`act_mul_and_quant`(对 per-128 动态量化)",
        "§8",
        "act_mul_and_quant",
        ("hpc act_mul_and_quant", "per-128"),
        None,
        "约定不同(AITER 做 per-128 动态量化)",
        f"{cl('6c50159')}",
        "6c50159",
    )
    M(
        "激活",
        "`masked_act_mul_and_quant`(对 AITER 稠密)",
        "§8",
        "masked_act_mul_and_quant",
        ("hpc masked_act_mul_and_quant", "(dense)"),
        None,
        "AITER 无 mask",
        f"{cl('6c50159')}",
        "6c50159",
    )
    M(
        "激活",
        "`masked_act_mul_and_quant`(对 AITER 全部含填充行)",
        "§8",
        "masked_act_mul_and_quant",
        ("hpc masked_act_mul_and_quant", "all padded"),
        None,
        "AITER 需处理填充行,有利于我们",
        f"{cl('6c50159')}",
        "6c50159",
    )
    M(
        "激活",
        "`masked_act_mul_and_blockwise_quant`",
        "§8",
        "masked_act_mul_and_blockwise_quant",
        ("hpc masked_act_mul_and_blockwise_quant", "gs=128"),
        None,
        "",
        f"{cl('6c50159')}",
        "6c50159",
    )
    M(
        "激活",
        "`scaled_fp8_quant`(对 static)",
        "§8",
        "scaled_fp8_quant",
        ("hpc scaled_fp8_quant", "static_per_tensor_quant"),
        None,
        "逐位一致",
        "无专门性能提交",
        "—",
    )
    M(
        "激活",
        "`scaled_fp8_quant`(对 dynamic)",
        "§8",
        "scaled_fp8_quant",
        ("hpc scaled_fp8_quant", "dynamic_per_tensor_quant"),
        None,
        "约定不同(AITER 动态 scale)",
        "无专门性能提交",
        "—",
    )
    M(
        "归一化",
        "`fused_rmsnorm_with_scale`(对 bf16 输出)",
        "§9",
        "rmsnorm",
        ("static fp8 out", "rmsnorm2d_fwd_opus (bf16 out)"),
        ("static fp8 out", "flydsl"),
        "输出类型不同(我们 fp8,字节更少)",
        f"{cl('6c50159')}(仅 H=5120 拆分)",
        "6c50159",
    )
    M(
        "归一化",
        "`fused_rmsnorm_with_scale`(对动态量化)",
        "§9",
        "rmsnorm",
        ("static fp8 out", "dynamicquant"),
        None,
        "约定不同(AITER 动态量化)",
        f"{cl('6c50159')}",
        "6c50159",
    )
    M(
        "TopK",
        "`topk`(对 `top_k_per_row_prefill`)",
        "§10",
        "topk",
        ("hpc topk (workspace)", "top_k_per_row_prefill"),
        None,
        "FlyDSL 无对应",
        f"{cl('190ee67')}",
        "190ee67",
    )
    M(
        "TopK",
        "`topk`(对 `topk_select`)",
        "§10",
        "topk",
        ("hpc topk (workspace)", "topk_select"),
        None,
        "",
        f"{cl('190ee67')}",
        "190ee67",
    )
    M(
        "采样",
        "`fused_sampler`(temperature,对 `random_sample`)",
        "§11",
        "fused_sampler",
        ("temp-only", "random_sample"),
        None,
        "B=1 的差距来自 AITER `random_sample` 是单 block 串行 kernel(grid=[1],51 µs),不是启动开销;B=256 持平(profiler 实测)",
        "无专门性能提交(功能提交)",
        "—",
    )
    M(
        "采样",
        "`fused_sampler`(temperature,对 `greedy_sample`)",
        "§11",
        "fused_sampler",
        ("temp-only", "greedy_sample"),
        None,
        "语义不同:argmax 下限",
        "无专门性能提交",
        "—",
    )
    M(
        "采样",
        "`fused_sampler`(topk+topp,对 softmax+`top_k_top_p`)",
        "§11",
        "fused_sampler",
        ("topk20+topp", "top_k_top_p"),
        None,
        "管线类比,约定不同",
        "无专门性能提交",
        "—",
    )
    for op, lab in (
        ("stem_oam_prep_paged_kv", "`stem_oam_prep_paged_kv`"),
        ("stem_oam_prep_varlen_q", "`stem_oam_prep_varlen_q`"),
        ("stem_oam_gemm", "`stem_oam_gemm`"),
        ("stem_tpd", "`stem_tpd`"),
    ):
        add("STEM", lab, "§12", [], [], [r for r in misc if r["op"] == op], "无对应", "无参考", "—")
    return H


def best_rec(recs):
    return max(recs, key=lambda x: x["X"]) if recs else None


def worst_rec(recs):
    return min(recs, key=lambda x: x["X"]) if recs else None


def fx(x):
    return fr(x["X"]) if x else "-"


def side_cells(recs):
    """geomean | ahead n/N | best (shape) | median | worst (shape)"""
    if not recs:
        return ["-", "-", "-", "-", "-"]
    X = [x["X"] for x in recs]
    b, w = best_rec(recs), worst_rec(recs)
    n = sum(1 for x in recs if x["ahead"])
    return [
        fr(gm(X)),
        f"{n}/{len(recs)}",
        f"{fr(b['X'])}({b['shape']})",
        fr(med(X)),
        f"{fr(w['X'])}({w['shape']})",
    ]


def headline_lines(H):
    body = []
    for h in H:
        a, f = side_cells(h["A"]), side_cells(h["F"])
        body.append(
            [h["cat"], h["label"], h["sec"]]
            + [f"AITER {a[0]}", a[1], a[2], a[3], a[4]]
            + ([f"FlyDSL {f[0]}", f[1], f[2], f[3], f[4]])
            + [roof_cell(h["roof"]) if h["roof"] else "-", h["note"]]
        )
    return table(
        [
            "类别",
            "算子 / 变体",
            "节",
            "AITER 几何平均",
            "领先 AITER 的形状数 n/N",
            "对 AITER 最好 case(形状)",
            "对 AITER 中位",
            "对 AITER 最差(形状)",
            "FlyDSL 几何平均",
            "领先 FlyDSL 的形状数 n/N",
            "对 FlyDSL 最好 case(形状)",
            "对 FlyDSL 中位",
            "对 FlyDSL 最差(形状)",
            "roofline:中位 / 最高(有效行)",
            "备注",
        ],
        body,
    )


SUBKEYS = {
    "bf16 prefill(连续 K/V)": ["S", "B"],
    "bf16 prefill(paged KV)": ["S", "B"],
    "fp8 prefill per-tensor": ["S", "B"],
    "fp8 prefill per-token K": ["S", "B"],
    "bf16 decode": ["mtp", "B", "ctx"],
    "fp8 per-tensor decode": ["mtp", "B", "ctx"],
    "fp8 per-token K decode": ["mtp", "B", "ctx"],
    "稠密 blockwise GEMM(冷权重)": ["m"],
    "稠密 blockwise GEMM(热权重)": ["m"],
    "分组 GEMM per-tensor": ["m/grp"],
    "分组 GEMM blockwise": ["m/grp"],
    "`gemm_bf16xfp32`(单次参考口径)": ["n", "m"],
    "`gated_mla_gemm`": ["m"],
    "`fuse_moe` per-tensor": ["E", "T"],
    "`fuse_moe_blockwise`": ["E", "T"],
    "`count_and_gather`(对 AITER 排序 + gather 代理)": ["S"],
    "`reduce`": ["S"],
    "`rope_norm_store_kv` 默认(clear_tail=True)": ["req"],
    "`rope_norm_store_kv_fp8` 默认": ["req"],
    "`fused_rmsnorm_with_scale`(对 bf16 输出)": ["T", "H"],
    "`topk`(对 `top_k_per_row_prefill`)": ["M", "N"],
    "`fused_sampler`(temperature,对 `random_sample`)": ["B"],
    "`act_mul_and_quant`": ["rows"],
    "`fuse_ihc_pre`": ["B", "H"],
    "`fuse_ihc_post`": ["B", "H"],
    "`fuse_ihc_head`": ["B", "H"],
    "`fuse_ihc_post_pre`": ["B", "H"],
}


def sub_table(H):
    body = []
    for h in H:
        for key in SUBKEYS.get(h["label"], []):
            vals = sorted(
                {attrs_of(x).get(key) for x in h["A"] + h["F"] if attrs_of(x).get(key) is not None}
            )
            for v in vals:
                ra = [x for x in h["A"] if attrs_of(x).get(key) == v]
                rf = [x for x in h["F"] if attrs_of(x).get(key) == v]
                if not ra and not rf:
                    continue
                ca, cf = side_cells(ra), side_cells(rf)
                body.append([h["label"], f"{key}={v}", ca[1], ca[2], ca[0], cf[1], cf[2], cf[0]])
    return table(
        [
            "算子 / 变体",
            "维度=取值",
            "领先 AITER n/N",
            "对 AITER 最好 case",
            "AITER 几何平均",
            "领先 FlyDSL n/N",
            "对 FlyDSL 最好 case",
            "FlyDSL 几何平均",
        ],
        body,
    )


def pattern_line(recs, allrecs):
    """which values of the shape dimensions the ahead cases cluster in"""
    keys = {}
    for x in allrecs:
        for k, v in attrs_of(x).items():
            keys.setdefault(k, set()).add(v)
    parts = []
    for k, allv in sorted(keys.items()):
        if len(allv) < 2 or len(allv) > 12:
            continue
        av = {attrs_of(x).get(k) for x in recs if x["ahead"]}
        av.discard(None)
        if av and av != allv:
            parts.append(
                f"{k}∈{{{','.join(str(v) for v in sorted(av))}}}(全部 {{{','.join(str(v) for v in sorted(allv))}}})"
            )
    return ";".join(parts) if parts else "无明显集中(各形状都有领先 case)"


def ahead_section(H, csvdir, topn=25):
    out = [
        "## 1A. 我们领先的 case 清单",
        "",
        "下面列出**每一个**相对性能 X ≥ 100.5%(取整后快 ≥1%)的 case:对 AITER 和/或对 FlyDSL 我们更快。按算子族分组,按优势从大到小排序;一个族超过 25 行只列前 25 行,**完整列表**在 "
        "[`benchmark/amd/data/ahead_cases.csv`](data/ahead_cases.csv)(每个 case 一行,含 AITER/FlyDSL 函数名、X、roofline、依赖),各 per-row CSV 里也有 `ahead` 列。"
        '"roofline"列带 `*` 表示小工作集/延迟受限行(不作结论)。"依赖"列:`ea1eeb4` 等是 hpc-ops 提交(链接见各族标题行与 §15.1),`PR03` 是 FlagTree PR03(§15.2,没有它这一类在原版编译器上会更慢);`—` = 没有专门性能提交可归因(功能提交里的实现)。'
        '**不要过度解读:**"注意"列标出了对比不严格同口径(输出类型不同、量化约定不同、FlyDSL stage 做额外工作、AITER 内部量化、`clear_tail=False`、B=1 启动开销主导等)的行;这些行的"领先"部分来自口径差异。',
        "",
    ]
    allrows = []
    for h in H:
        recs = h["A"] + h["F"]
        if not recs:
            continue
        ah = sorted([x for x in recs if x["ahead"]], key=lambda x: -x["X"])
        na = sum(1 for x in h["A"] if x["ahead"])
        nf = sum(1 for x in h["F"] if x["ahead"])
        out += [
            f"### {h['cat']} / {h['label']}({h['sec']})",
            "",
            f"- 领先数:对 AITER {na}/{len(h['A'])},对 FlyDSL {nf}/{len(h['F'])};几何平均 AITER {fr(gm([x['X'] for x in h['A']])) if h['A'] else '-'}、FlyDSL {fr(gm([x['X'] for x in h['F']])) if h['F'] else '-'}。"
            f"最好:{('AITER ' + fx(best_rec(h['A'])) + '(' + best_rec(h['A'])['shape'] + ')') if h['A'] else ''}{';' if h['A'] and h['F'] else ''}{('FlyDSL ' + fx(best_rec(h['F'])) + '(' + best_rec(h['F'])['shape'] + ')') if h['F'] else ''}。",
            (
                f"- 领先出现的条件:{pattern_line(h['A'], h['A']) if h['A'] else ''}{'(对 AITER)' if h['A'] else ''}{';' if h['A'] and h['F'] else ''}{(pattern_line(h['F'], h['F']) + '(对 FlyDSL)') if h['F'] else ''}。"
                if ah
                else "- **没有任何领先 case**(对所有参考、所有形状 X < 100.5%)。"
            ),
            f"- 依赖:{h['dep']}。口径:{h['note'] or '同约定'}。",
            "",
        ]
        for x in ah:
            allrows.append(
                dict(
                    category=h["cat"],
                    family=h["label"],
                    section=h["sec"],
                    shape=x["shape"],
                    our_us=x["ours"],
                    ref_us=x["ref_us"],
                    reference=x["refname"],
                    ref_kind=x["kind"],
                    X_pct=x["X"],
                    faster_by_pct=x["X"] - 100,
                    roofline_pct=x["roof"],
                    depends_on=h["tag"],
                    caveat=(h["note"] + ("、" if h["note"] and x["note"] else "") + x["note"]),
                )
            )
        if ah:
            body = [
                [
                    x["shape"],
                    us(x["ours"]),
                    f"{us(x['ref_us'])} ({x['refname']})",
                    x["kind"],
                    fr(x["X"]),
                    x["roof"],
                    h["tag"],
                    x["note"],
                ]
                for x in ah[:topn]
            ]
            out += table(
                [
                    "形状 / 参数",
                    "我们 us",
                    "参考 us(函数)",
                    "对谁",
                    "X% [快 Y%]",
                    "roofline",
                    "依赖",
                    "注意",
                ],
                body,
            ) + [""]
            if len(ah) > topn:
                out += [
                    f"(共 {len(ah)} 个领先 case,以上为前 {topn};其余见 `ahead_cases.csv`。)",
                    "",
                ]
    write_csv(csvdir + "/ahead_cases.csv", allrows)
    return out, allrows


def ahead_summary(H):
    """leading part of the summary: ahead / on par / trailing, by (family, reference)"""
    pairs = []
    for h in H:
        for kind, recs in (("AITER", h["A"]), ("FlyDSL", h["F"])):
            if recs:
                pairs.append((h, kind, recs))
    out = [
        "### A. 我们领先的地方(按领先 case 占比从高到低;含局部领先)",
        "",
        '占比 = 领先形状数 ÷ 总形状数(X ≥ 100.5%)。几何平均 < 100% 但有领先 case 的行是**局部领先**(见"领先条件")。',
        "",
    ]
    rowsA = []
    for h, kind, recs in sorted(
        pairs, key=lambda t: -sum(1 for x in t[2] if x["ahead"]) / len(t[2])
    ):
        n = sum(1 for x in recs if x["ahead"])
        if not n:
            continue
        b = best_rec(recs)
        rowsA.append(
            [
                f"{h['label']}({h['sec']})",
                kind,
                f"{n}/{len(recs)}({100 * n / len(recs):.0f}%)",
                f"{fr(b['X'])}({b['shape']})",
                fr(gm([x["X"] for x in recs])),
                pattern_line(recs, recs),
                h["note"] or "同约定",
            ]
        )
    out += table(
        [
            "算子 / 变体",
            "对谁",
            "领先形状占比",
            "最好 case(形状)",
            "几何平均",
            "领先条件",
            "口径 / 防止过度解读",
        ],
        rowsA,
    ) + [""]
    never = [
        f"{h['label']} 对 {kind}" for h, kind, recs in pairs if not any(x["ahead"] for x in recs)
    ]
    out += ["**从未领先的(算子,参考):** " + ("、".join(never) if never else "无") + "。", ""]
    out += ["### B. 基本持平(几何平均在 ±5% 内,95%–105%)", ""]
    rowsB = []
    for h, kind, recs in pairs:
        g = gm([x["X"] for x in recs])
        if 95 <= g <= 105:
            w = worst_rec(recs)
            rowsB.append(
                [
                    f"{h['label']}({h['sec']})",
                    kind,
                    fr(g),
                    f"{sum(1 for x in recs if x['ahead'])}/{len(recs)}",
                    f"{fr(w['X'])}({w['shape']})",
                    h["note"] or "同约定",
                ]
            )
    out += table(
        ["算子 / 变体", "对谁", "几何平均", "领先 n/N", "最差 case(形状)", "口径"], rowsB
    ) + [""]
    out += ["### C. 我们落后的地方(几何平均 < 95%;保留最差 case 与原因)", ""]
    REASON = {
        "prefill": "Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销",
        "decode": "mtp=2 与大 batch 需要 K/V 直入 MFMA 寄存器等更底层的控制(status 第 27 节,推断)",
        "gemm_bf16xfp32": "我们做两次 GEMM 取 fp32 精度,参考一次;不是同口径",
        "gated_mla_gemm": "m≤256 已调优,m≥1024 仍落后 17%–22%(受限于该编译器能稳定构建的 tile / 调度)",
        "topk": "缺 LDS 原子与显式 wave 扫描(status 第 27 节,推断)",
        "reduce": "FlyDSL 的 reduction kernel 更小,小 S 落后",
        "fuse_moe_blockwise": "blockwise 大 T 离 roofline 比 per-tensor 更远",
        "稠密 blockwise": "AITER 最快后端用预混洗权重;大 m 离 roofline 约 40–50%",
    }
    rowsC = []
    for h, kind, recs in sorted(pairs, key=lambda t: gm([x["X"] for x in t[2]])):
        g = gm([x["X"] for x in recs])
        if g < 95:
            w = worst_rec(recs)
            lab = h["label"]
            if lab.startswith("`topk`"):
                reason = REASON["topk"]
            elif "count_and_gather" in lab:
                reason = "口径问题而非落后:参考只做排序,我们还做 gather"
            elif "greedy" in lab:
                reason = "argmax 下限,语义不同,不是同类比较"
            elif "reduce" in lab:
                reason = "小 S(S=64)落后,原因未分析"
            elif "prefill" in lab:
                reason = REASON["prefill"] + (
                    "(我们读 paged cache,参考读连续张量)"
                    if ("paged" in lab or "fp8" in lab)
                    else ""
                )
            elif "decode" in lab:
                reason = REASON["decode"]
            else:
                reason = next((v for k, v in REASON.items() if k in lab), "")
            rowsC.append(
                [
                    f"{h['label']}({h['sec']})",
                    kind,
                    fr(g),
                    f"{sum(1 for x in recs if x['ahead'])}/{len(recs)}",
                    f"{fr(w['X'])}({w['shape']})",
                    reason,
                    h["note"] or "同约定",
                ]
            )
    out += table(
        ["算子 / 变体", "对谁", "几何平均", "领先 n/N", "最差 case(形状)", "原因", "口径"], rowsC
    ) + [""]
    out += [
        "几何平均掩盖分布:同一算子内部常常小形状更快、大形状更慢;分区间的领先计数见 §1 末尾的分维度表与 §1A。",
        "",
    ]
    return out


def valid_med(rows):
    v = [r["roof_pct"] for r in rows if roof_valid(r) and r.get("roof_pct") is not None]
    return (med(v), max(v), len(v)) if v else None


def sec_summary(H, attn, gmr, misc, num):
    out = [f"## {num}. 汇总:我们在哪里更快、在哪里更慢、离 roofline 多远", ""]
    out += ahead_summary(H)
    # ----- known gaps with refreshed numbers
    g = []
    c = lambda fam: [r for r in attn if r["family"] == fam]
    big = lambda rows, key, th=8192: [
        r[key] for r in rows if r["S"] != "" and int(r["S"]) >= th and r.get(key)
    ]

    def rg(vals):
        return f"{fr(min(vals))} – {fr(max(vals))}" if vals else "-"

    g.append(
        (
            "prefill 大序列(S≥8192)",
            f"bf16 连续对 AITER {rg(big(c('prefill_bf16_contig'), 'rel_vs_aiter_pct'))}(几何平均 {fr(gm(big(c('prefill_bf16_contig'), 'rel_vs_aiter_pct')))});"
            f"bf16 paged 对 AITER {rg(big(c('prefill_bf16_paged'), 'rel_vs_aiter_pct'))};fp8 per-tensor 对 AITER {rg(big(c('prefill_fp8_pertensor'), 'rel_vs_aiter_pct'))};"
            f"fp8 per-token K(全部形状)对 per-tensor 类比 {rg([r['rel_vs_aiter_pct'] for r in c('prefill_fp8_pertoken') if r.get('rel_vs_aiter_pct')])};roofline bf16 ≤ {max(r['roof_pct'] for r in c('prefill_bf16_contig')):.0f}%、fp8 ≤ {max(r['roof_pct'] for r in c('prefill_fp8_pertensor')):.0f}%。"
            "已知原因(status 第 28 节):Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理,K 转置加载已合入,再抠估计 <5%(推断)。",
        )
    )
    for fam in ("decode_bf16", "decode_fp8_pertensor", "decode_fp8_pertoken"):
        rr = c(fam)
        a0 = [r["rel_vs_aiter_pct"] for r in rr if r["mtp"] == 0 and r.get("rel_vs_aiter_pct")]
        a2 = [r["rel_vs_aiter_pct"] for r in rr if r["mtp"] == 2 and r.get("rel_vs_aiter_pct")]
        f0_ = [r["rel_vs_flydsl_pct"] for r in rr if r["mtp"] == 0 and r.get("rel_vs_flydsl_pct")]
        f2_ = [r["rel_vs_flydsl_pct"] for r in rr if r["mtp"] == 2 and r.get("rel_vs_flydsl_pct")]
        g.append(
            (
                f"{fam} 的 mtp=2",
                f"对最快 AITER:mtp=0 几何平均 {fr(gm(a0))}(最差 {fr(min(a0))}),mtp=2 几何平均 {fr(gm(a2))}(最差 {fr(min(a2))})"
                + (
                    f";对 FlyDSL:mtp=0 {fr(gm(f0_))},mtp=2 {fr(gm(f2_))}(最差 {fr(min(f2_))})"
                    if f2_
                    else ""
                )
                + (
                    "。mtp=2 最弱的是 B=1 与 B≥64(见 §3.6–§3.8 的 (mtp, B) 分组表);根因按 status 第 27 节是需要 K/V 直入 MFMA 寄存器等更底层的控制(推断)。"
                    if fam == "decode_bf16"
                    else "。"
                ),
            )
        )
    dc = [
        r
        for r in gmr
        if r["family"] == "dense_blockwise_cold" and r["shape"].startswith("4096x7168")
    ]
    big_m = [
        r["rel_vs_aiter_pct"] for r in dc if int(re.search(r"m=(\d+)", r["shape"]).group(1)) >= 1024
    ]
    big_roof = [
        r["roof_pct"] for r in dc if int(re.search(r"m=(\d+)", r["shape"]).group(1)) >= 1024
    ]
    g.append(
        (
            "稠密 blockwise GEMM 大 m",
            f"4096×7168、m≥1024(冷权重)对最快 AITER 后端 {rg(big_m)};roofline 中位 {med(big_roof):.0f}%。AITER 最快后端为预混洗权重的 CK/汇编。",
        )
    )
    fb = [r for r in gmr if r["family"] == "fuse_moe_blockwise"]
    g.append(
        (
            "`fuse_moe_blockwise`",
            f"对两者中更快者几何平均 {fr(gm([r['rel_vs_best_pct'] for r in fb if r.get('rel_vs_best_pct')]))},最差 {fr(min(r['rel_vs_best_pct'] for r in fb if r.get('rel_vs_best_pct')))}({min((r for r in fb if r.get('rel_vs_best_pct')), key=lambda r: r['rel_vs_best_pct'])['shape']});"
            f"roofline {roof_cell(fb)};T≥1024 的 roofline 中位 {med([r['roof_pct'] for r in fb if r['T'] >= 1024]):.0f}%,同形状 per-tensor 为 {med([r['roof_pct'] for r in gmr if r['family'] == 'fuse_moe_pertensor' and r['T'] >= 1024]):.0f}%(blockwise 大 T 比自家 per-tensor 离 roofline 更远,与 status 第 27 节一致)。",
        )
    )
    gg = [r for r in gmr if r["family"] == "gated_mla_gemm"]
    g.append(
        (
            "`gated_mla_gemm`",
            f"对 AITER+门控 {rg([r['rel_vs_aiter_pct'] for r in gg])},对 FlyDSL+门控 {rg([r['rel_vs_flydsl_pct'] for r in gg])};roofline {roof_cell(gg)}。m≤256 已调优(提交 `0ad1086`),m≥1024 仍落后。",
        )
    )
    tk = [r for r in misc if r["op"] == "topk" and "hpc topk (workspace)" in r["hpc_impl"]]
    tk_small = [r for r in tk if int(re.search(r"M=(\d+)", r["shape"]).group(1)) <= 64]
    g.append(
        (
            "`topk`",
            f"对 `top_k_per_row_prefill` {rg([r['rel_pct'] for r in tk if 'top_k_per_row_prefill' in r['ref_impl']])}、对 `topk_select` {rg([r['rel_pct'] for r in tk if 'topk_select' in r['ref_impl']])};"
            f"M≤64 的行对两者最差 {fr(min(r['rel_pct'] for r in tk_small if r['rel_pct']))};全部形状最差 {fr(min(r['rel_pct'] for r in tk if r['rel_pct']))}({min((r for r in tk if r['rel_pct']), key=lambda r: r['rel_pct'])['shape']},对 {min((r for r in tk if r['rel_pct']), key=lambda r: r['rel_pct'])['ref_impl'].split()[1]});带宽占比有效行 {roof_cell(list({r['shape']: r for r in tk}.values()))}。缺 LDS 原子与显式 wave 扫描(status 第 27 节,推断)。",
        )
    )
    ih = [r for r in misc if r["op"].startswith("fuse_ihc") and r["rel_pct"] and r["rel_pct"] < 95]
    g.append(
        (
            "iHC(`fuse_ihc_*`)对 AITER `mhc_*` 慢于 95% 的形状",
            ";".join(
                f"{r['op']} {r['shape']} {fr(r['rel_pct'])}"
                for r in sorted(ih, key=lambda r: r["rel_pct"])
            )
            + "。其中 H=6144 的 `fuse_ihc_post_pre` 最明显(接口不同,类比;status 第 27 节记录的 iHC H=6144 缺口只在 `post_pre` 上还能看到)。",
        )
    )
    gb = [r for r in gmr if r["family"] == "gemm_bf16xfp32"]
    g.append(
        (
            "`gemm_bf16xfp32`",
            f"单次参考口径 {rg([r['rel_vs_aiter_pct'] for r in gb])}(对 AITER),但我们做两次 GEMM 取 fp32 精度;对 2×AITER 类比几何平均 {fr(gm([r['rel_vs_2x_aiter_pct'] for r in gb if r.get('rel_vs_2x_aiter_pct')]))}。",
        )
    )
    out += [
        '### 已知缺口(用最新数据刷新;原因栏引用 `hpcops_status.md` 第 27/28 节,标注"推断"的是未经实验证实的判断)',
        "",
    ]
    out += table(["缺口", "当前数据"], [[a, b] for a, b in g]) + [""]
    # ----- roofline distance
    rows = []
    for h in H:
        vm = valid_med(h["roof"]) if h["roof"] else None
        if vm and vm[2] >= 3:
            rows.append((vm[0], h, vm))
    rows.sort(key=lambda t: t[0])
    out += [
        "### 离 roofline 的距离(有效行中位数,从远到近)",
        "",
        '"影响"的排序依据是离上限的差距与算子在推理中的体量(体量为推断,没有端到端测量):prefill / 分组 GEMM / MoE 体量最大;表尾的小 kernel(`reduce`、rmsnorm、`fuse_ihc_post` 等)已接近带宽上限,绝对耗时也小。',
        "",
    ]
    out += table(
        ["算子 / 变体", "节", "roofline 中位 / 最高(有效行数)", "受限"],
        [
            [
                t[1]["label"],
                t[1]["sec"],
                f"{t[2][0]:.0f}% / {t[2][1]:.0f}% ({t[2][2]})",
                bound_cell(t[1]["roof"]),
            ]
            for t in rows
        ],
    ) + [""]
    near = [t for t in rows if t[0] >= 75]
    out += [
        "接近上限(中位 ≥ 75%):"
        + (";".join(f"{t[1]['label']} {t[0]:.0f}%" for t in near) if near else "无")
        + "。",
        "",
    ]
    return out


# ------------------------------------------------------------------ agreement with the earlier baseline
def agreement():
    rows = list(csv.DictReader(open(COMPARE)))
    out = {}
    for dom in ("attn", "gemm_moe", "misc"):
        for kind in ("hpc", "ref"):
            c = [
                float(r["change_pct"])
                for r in rows
                if r["domain"] == dom and r["kind"] == kind and r["change_pct"] != ""
            ]
            if c:
                geo = math.exp(sum(math.log(1 + x / 100) for x in c) / len(c))
                fl = [
                    r
                    for r in rows
                    if r["domain"] == dom
                    and r["kind"] == "hpc"
                    and r["change_pct"] != ""
                    and abs(float(r["change_pct"])) > 3
                    and float(r["base_us"]) > 3
                ]
                out[(dom, kind)] = (len(c), geo, len(fl) if kind == "hpc" else None)
    return out


# ------------------------------------------------------------------ static text: reproduction
COMMITS = [  # (hash, subject, what it changes, operators / numbers it moves (from the commit message))
    (
        "6c50159",
        "speed up act_mul_and_quant and fused_rmsnorm_with_scale",
        "一维 grid、`.cg` 加载、512 宽单 wave tile(512 整除 4608/7168/12288,旧配置把 4608 补到 8192);masked 变体把 expert 作为 grid 坐标;rmsnorm H=5120 拆 4096+1024",
        "`act_mul_and_quant`、`masked_act_mul_and_quant`、`masked_act_mul_and_blockwise_quant`、`fused_rmsnorm_with_scale`;4096 行×inter 4608:24.3→17.5 µs,32768 行 196.8→126.2 µs(与 AITER `scaled_silu_and_mul` 持平);输出逐位一致",
    ),
    (
        "fdb9e0e",
        "rework the FP8 group GEMM paths (blockwise, UE8M0, small m)",
        "稠密小 m blockwise kernel(K≤2048 不用 split-K)、256×256 tile ms4、融合/pingpong 变体、WIDE_W(>2 GiB 权重单 kernel)、UE8M0 scaled-MFMA 路径,移除所有 `HPC_AMD_*` 环境开关",
        "`group_gemm_blockwise_fp8`、`group_gemm_pertensor_fp8`/`group_gemm_fp8`;冷权重 7168×2048 m≤64:15.7→7.3 µs;稠密小 m 对 AITER 的优势来自这里",
    ),
    (
        "28c7237",
        "speed up the fused MoE routing, gather and decode paths",
        "gather 按 8/4 字节字、每 lane 16 字节;大专家数用三 launch 稳定计数排序(与旧稳定排序逐位一致);stage1(gather+GEMM+SwiGLU)独立文件,T≤64 解码专用路径",
        "`count_and_gather`(S=16384,E=256,H=7168:620→286 µs)、`fuse_moe_pertensor_fp8`(E=256 T=1:179→70 µs,E=32 T=1:111→61 µs)、`fuse_moe_blockwise` 窄 stage1(T≤8)",
    ),
    (
        "ea1eeb4",
        "speed up the prefill attention kernels",
        "一维 tile-major grid(最重的因果 tile 先发)、跨 8 XCD 的 head 重映射、fp8 per-tensor 路径用异步拷贝(128×128 tile,4 warp,2 stage)、bf16 以 [D,BN] 转置指针加载 K",
        "`attention_prefill_bf16`、`attention_with_kvcache_prefill_bf16/fp8`;bf16 1×8192 732→977 TF、1×32768 964→1130 TF(K 转置约占 4%);fp8 per-tensor B1 q8192 992→1475 TF;fp8 per-token 669→976 TF。**fp8 per-tensor 这部分依赖 FlagTree PR03**(见下)",
    ),
    (
        "903cd7a",
        "speed up the decode attention kernels",
        "split-KV combine 去掉串行依赖链、masked/unmasked 分段并剥离无掩码迭代、重调 `decode_plan`;fp8 per-token K 的慢来自 `waves_per_eu=4` 下的寄存器溢出,改规则并用小 fp32 MFMA 广播 scale",
        "`attention_decode_bf16`、`attention_decode_fp8`;B=1 ctx=16K bf16 30.7→19.3 µs、fp8 28.6→18.5 µs;per-token B=64 kv=8192 358→151 µs",
    ),
    (
        "190ee67",
        "speed up topk (resident rows, float search, larger candidate pool)",
        "短行驻留寄存器的 resident kernel、float 空间阈值搜索(NaN/inf 行回退 key 空间)、候选池 128→512 行并切分高 launch",
        "`topk`(M=1024 N=32768 k=2048:216→97 µs,N=131072:372→241 µs;M≤128 不变)",
    ),
    (
        "134ffa9",
        "speed up rope_norm_store_kv and add an optional clear_tail",
        "先跑 cache 尾部清零 program 并拆更多 program、fp8 split-K 标志在 rope kernel 内清零、行/norm 权重提前加载;新增可选 `clear_tail`(默认 True 保持语义)",
        "`rope_norm_store_kv`、`rope_norm_store_kv_fp8`;decode req=64 (64/8 头) 8.6→4.5 µs;`clear_tail=False` req=1024 46.8→9.4 µs(CUDA 侧仅加 schema,False 会报错)",
    ),
    (
        "34544d5",
        "speed up the iHC kernels at hidden size 6144 and drop HPC_TRITON_USE_TLE",
        "H=6144 用行组 head 路径与 `_pre_head_tiled_kernel`(4096+2048 无掩码 tile、4 warp);删除 `HPC_TRITON_USE_TLE` 环境变量",
        "`fuse_ihc_head`(H=6144 B=1024 37.7→26.9 µs,B=4096 136.7→74.0 µs)、`fuse_ihc_pre`、`fuse_ihc_post_pre`(H=6144 B=4096 347→205 µs)",
    ),
    (
        "a44cc6b",
        "style: format the Python sources with black",
        "仅格式化(AST 不变)",
        "不改变性能(见 §0:提交前后同树逐字节相同)",
    ),
    (
        "7453963",
        "speed up the OAM gemm and the q/kv prep kernels (STEM)",
        "完全在因果对角线上方的 tile 直接写 -inf 并跳过 K 循环;操作数下标钳位,K 循环无掩码加载;一维 grid + XCD 感知的 tile 顺序;按 64×64 tile 数选 tile 尺寸(64×64 / 64×128×128 / 128×128×64);prep_q、prep_kv 改用 [8,16,128] 三维加载直接求和(避免经 LDS 的布局转换归约)",
        "`stem_oam_gemm`(B=1 S=32768 18.6→17.5 µs,B=4 S=16384 26.2→16.9 µs,S=131072 232→109 µs)、`stem_oam_prep_varlen_q`(减少 58%–62%)、`stem_oam_prep_paged_kv`(减少 24%–41%)、`stem_paged_kv`(减少 29%–53%);`stem_tpd` 未改;`qflat` 最多差 1 个 bf16 ulp,`kflat`/`vbias` 逐位一致",
    ),
    (
        "ffece37",
        "compact the block mask and pipeline the block-sparse fp8 prefill",
        "新增 `_active_cols` 小 kernel 把每行 128×128 掩码压成按序的活动 KV 列表;专用块稀疏 kernel 按计数循环先跑无掩码步再跑少数带掩码步并提前预取下一列;tile 沿用稠密 per-tensor(128 宽、异步拷贝、`waves_per_eu=2`);页号读取加可选的 `UNIFORM_PAGE`(BN 整除页大小时用标量);per-token K 用 64 宽 3 stage;稠密 kernel 去掉掩码参数",
        "`attention_with_kvcache_blocksparse_prefill_fp8`(两种变体):耗时减少 32%–71%(15 个形状),占 fp8 上限 20%–27% → 36%–42%(keep=1);per-token K 输出与之前逐位一致;稠密 fp8 prefill 同卡 A/B 无差别(±0.1%)",
    ),
    (
        "0ad1086",
        "tune gated_mla_gemm tiles and drop the K mask on the fast path",
        "按 m 分 4 档(≤128、≤256、≤512、>512)选 (BM, BN, BK, warps, stages, GROUP_M);BK 整除 K 时用无 K 掩码的 kernel,否则回退原带掩码 kernel;>512 档 GROUP_M 16→8",
        "`gated_mla_gemm`(N=16384 K=6144):m=16 51.6→45.6 µs、m=64 56.4→48.1 µs、m=256 105.7→78.4 µs、m≥1024 提升 0.5%–3.8%;数值与之前一致(相对 L2 误差 4 位有效数字不变)",
    ),
    (
        "0d7501b",
        "tune the gemm_bf16xfp32 ROCm tile and split-K tables",
        "`_bf16xfp32_config` 改为按 m 分档的两张表(窄 n≤512、宽 n>512),每行 (m 上界, BM, BN, BK, warps, split_k);大 m 用 256×128×64 8 warp,小 m 用更深的 split-K;删除未使用的 `_num_cus`;kernel 本体和数值不变",
        "`gemm_bf16xfp32`:14 个形状全部变快(耗时减少 0.4%–35%,n=2048 m=256 30.2→19.7 µs),对 AITER 单次参考几何平均 65% → 74%;相对 L2 误差约 2.5e-6 不变",
    ),
]
EARLY = [
    ("f49bf54", "topk gather 配置按 launch 宽度选择"),
    ("9ae10eb", "从设备检测 XCD 数"),
    ("c20a311", "小 MoE batch 单 kernel 路由"),
    ("9f55cad", "分组 GEMM 权重分窗避开 >2 GB 慢路径"),
    ("7fa57d4", "分组 GEMM 激活/输出按 2 GB 分窗、XCD 均衡"),
    ("9712588", "prefill 内因果 KV 循环拆分"),
]

PRS = [  # (id, PR, title, fork branch, head, commits, in measured compiler, what hpc-ops needs it for, what happens without it)
    (
        "PR01",
        "1985",
        "**已合并**(2026-12-17,main 上的合并提交 `2f003bd86`)[BACKEND] AMD membar: fix the async-copy WAR hazard in the async-wait barrier filter",
        "pr1-amd-membar-async-copy-war",
        "fdcb1cf3a",
        "3(`ef53e6b7e`、`eee58b2fe`、`fdcb1cf3a`;测量编译器里对应 cherry-pick 为 `5a8c2ca1b`、`5b6a34d40`、`3b28c4244`,patch-id 相同)",
        "是",
        "正确性/稳定性:修复 `num_stages≥4` + async copy 的写后读竞争(`128,64,4,4`、`128,32,4,4` 原版 42%–100% 运行出错,PR01 后 0/320)。**hpc-ops 生产配置(`128,64,4,2`)不依赖它**,性能 ±0.4% 内。",
        "原版上生产 kernel 仍正确且逐位可重复、全部 3133 个测试通过;只有把 prefill 改成 4 stage 会静默出错。注:`256,64,8,4` 在 PR01 后仍有约 4–8% 运行出错(PR01 不修这个,见 PR08)",
    ),
    (
        "PR03",
        "1984",
        "**已合并**(2026-12-17,main 上的合并提交 `92ffd056d`)[BACKEND] AMD: padded LDS layouts for CDNA4 async copy (fp8, small tiles) and shared padded layout for multi-dot loads",
        "pr3-amd-padded-layout-cdna4-async-copy",
        "3c198fd44",
        "7(4 个上游移植 #9074 #9442 #9544 #11890 + 共享 padded 布局 + 来源注释 + S=2048 代价修复 `3c198fd44`)",
        "是",
        "**唯一对性能必需的一项**:fp8 per-tensor prefill、per-tensor / blockwise 分组 GEMM、`fuse_moe` 大 T、`gated_mla_gemm` m=16384 的数字依赖它(`ds_bpermute` 32→0,LDS 约 +1.5%)。`Utility.cpp` 与 `LowerLoops.cpp` 两处必须一起,缺后者(只有 `Utility.cpp`)时 blockwise 分组 GEMM 失去异步拷贝流水,只达到两处改动都有时的 19% [慢 81%](早先研究 G8 N4096 K7168 m2048:2740 µs 对 496 µs)。",
        '见下表"不含 PR03"。正确性与确定性不受影响(原版全部测试通过)。含 S=2048 代价修复后 bf16 prefill 的编译产物与原版逐位相同(原 PR03 在 S=2048 慢 2.1%)',
    ),
    (
        "PR08",
        "2049",
        "[BACKEND] AMD BlockPingpong: make 8-warp chained-dot async waits cover both warp groups' copies",
        "pr8-amd-blockpingpong-8warp-async-wait",
        "05daa6e38",
        "1(测量编译器里为 `05a720a79`,patch-id 相同;提交时单独基于 `e9c0b247f`,与 PR01 无文件依赖)",
        "是",
        "正确性:修复 `256,64,8,4` 在 PR01 后残留的错误结果(120/640 → 0/640)。**非 hpc-ops 生产配置**,对生产性能无影响。",
        "原版/仅 PR01 上 `256,64,8,x` 配置仍有错误结果;hpc-ops 不使用这些配置",
    ),
    (
        "PR05",
        "2051",
        "[BACKEND] AMD BlockPingpong: port upstream correctness fixes (masked loads, LDS race, scaled dots, dot dominance, num_stages)",
        "pr5-amd-blockpingpong-correctness",
        "5137e797e",
        "1(压成一个提交,树与原 6 个提交的末端 `174f67ce7` 逐字节相同:5 个上游移植 #8906 #9027 #11208 #10585 #11765 + 来源注释)",
        "**否**(未包含在测量编译器里)",
        "正确性移植;生产 prefill 三个配置的 ISA 不变(CPU 编译验证),**未在 GPU 上计时**。",
        "无已知影响(推断:生产 kernel 不走这些路径)",
    ),
]


def static_repro(H_agree):
    out = [
        "## 15. 如何复现",
        "",
        "本节说明这些数字依赖哪些代码:hpc-ops 的哪些提交、FlagTree 的哪些 PR,以及逐步命令。benchmark 驱动脚本、空闲门控和本文的生成脚本都在 [`benchmark/amd/`](README.md)(见 §17):hpc-ops 取自仓库的 `build/lib.*`,AITER 与 FlyDSL 的源码目录用命令行参数 `--aiter-path`、`--flydsl-path` 传入,不写死任何本机路径。",
        "",
        "### 15.1 hpc-ops 提交(分支 `amd_impl`,HEAD `34544d5`)",
        "",
        f"除 STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32` 四个算子(在含 `7453963`、`ffece37`、`0ad1086`、`0d7501b` 的树上重测;这四个提交只改 `oam.py`、`prefill_fp8.py`、`gemm.py` 三个文件)外,测量用的源码树就是 `34544d5`(树 id `f59ecc6ada20…`,与改写历史前的 `60d3d5a`、`8695ff9` **逐字节相同**:三者的 `git rev-parse <h>^{{tree}}` 一致,所以旧报告里的哈希指同一份代码;历史经 filter-branch 改写,**哈希与旧笔记不同**)。`origin/amd_impl` 的远端头已核对为 `34544d5`(`git ls-remote origin refs/heads/amd_impl`)。"
        "`build/lib.*/hpc` 下的 `hpc/*.py` 与 `src/*/amd/*.py` 与该树逐文件 `cmp` 一致。",
        "",
    ]
    out += table(
        ["提交", "改了什么", "影响的算子 / 数字(取自提交说明)"],
        [[f"[`{h}`]({GH}/commit/{h})", f"{s}:{w}", o] for h, s, w, o in COMMITS],
    ) + [""]
    out += [
        "前 8 个性能提交加 1 个格式化提交都在 2026-12-16 的同一天,后 4 个(STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32`)在 2026-12-18 摘进 `amd_impl`;此前 2026-12-10 还有 6 个小性能提交:"
        + "、".join(f"[`{h}`]({GH}/commit/{h})({d})" for h, d in EARLY)
        + '。算子的功能提交(`feat(amd): add ...`)在更早的历史里,按算子见 `git log amd_impl -- src/<op>/amd`。各算子的"提速来自哪个提交"见上表最后一列;一个算子的最终数字是这些提交的累计结果。',
        "",
    ]
    out += [
        "### 15.2 FlagTree 编译器(上游 `flagos-ai/FlagTree` 的 `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057))",
        "",
        "测量编译器 = 上游 `e9c0b247fe61a2e0b2b73692ee84d2c7c35dc72a`(2026-12-16 的 main)按顺序 cherry-pick PR01、PR03、PR08、PR09,本地分支 `repro-pr1-3-8-9`,头 `1beacc879`(12 个提交,无冲突),"
        "版本 `0.8.0+amd.git1beacc87`,`libtriton.so` md5 `c26f885e4a506aca6de1c4257d16ab71`,快照目录 `final_cmp/repro_pr1_3_8_9/compiler/triton`(测量时通过 `PYTHONPATH=…/compiler` 使用)。"
        "**不包含** PR02、PR04、PR05、PR06(PR05 已提交 #2051,但没参与本次测量)。**#1984、#1985 已合并进 FlagTree main**(合并提交 `92ffd056d`、`2f003bd86`),所以以后可以直接用包含这两个合并提交的 main,再 cherry-pick #2049、#2057;下面的步骤仍然有效(`pull/N/head` 仍可取)。含这两个合并提交的最新 main 与测量编译器是否逐位相同没有验证。",
        "",
    ]
    out += table(
        [
            "#",
            "PR(GitHub)",
            "fork 分支 / 头提交",
            "提交数",
            "在测量编译器里?",
            "hpc-ops 对它的依赖",
            "没有它会怎样",
        ],
        [
            [
                p[0],
                f"[#{p[1]}](https://github.com/flagos-ai/FlagTree/pull/{p[1]}) {p[2]}",
                f"`zhangnju/FlagTree:{p[3]}` @ `{p[4]}`",
                p[5],
                p[6],
                p[7],
                p[8],
            ]
            for p in PRS
        ]
        + [
            [
                "PR09",
                "[#2057](https://github.com/flagos-ai/FlagTree/pull/2057) [BACKEND] AMD range analysis: use the smallest lower bound for the loop trip count estimate",
                "`zhangnju/FlagTree:pr9-amd-range-analysis-trip-count` @ `5010cd231`;测量编译器里为 `1beacc879`(patch-id `192a1d9b12f1`)",
                "1",
                "是",
                "改变 `128,64,4,2`(bf16 prefill 生产配置)的编译产物(ISA 在 56 个 kernel 里只有 3 个 prefill kernel 与基线不同;bf16 prefill 的 SGPR 溢出 21→16);修复 `256,64,8,2/3` 的确定性错误行(非生产配置)",
                "A/B(A0=干净上游、A=PR01+PR03+PR08、B=再加 PR09,8 轮交替,对照噪声 ±0.3%):bf16 prefill 持平或快 0%–2.0%;kv-cache bf16 prefill 1×4096 慢 2.1%、1×2048 慢 0.5%、1×8192 起快 0.4%–0.6%;fp8 per-tensor prefill 1×4096–1×32768 慢 0.7%–1.1%、2×8192 快 2.5%;decode、分组 GEMM、per-token prefill 的 ISA 不变。此前相对旧基线的 1.3%–2.5% 偏慢在干净上游上复现不出来,推断来自旧基线编译器的差异(未重建旧基线验证)",
            ]
        ],
    ) + [""]
    out += [
        "**PR09 已提交为 [#2057](https://github.com/flagos-ai/FlagTree/pull/2057),尚未合并。**补丁文件(同一提交,方便离线应用):[`benchmark/amd/data/patches/0001-AMD-RangeAnalysis-take-the-smallest-lower-bound-for-.patch`](data/patches/0001-AMD-RangeAnalysis-take-the-smallest-lower-bound-for-.patch),"
        "sha256 `e76917351afad69883ba52a8fab5645cb7da211f2daff4fc0909da5904f28617`(3 行改动 + lit 期望)。不打 PR09 时,PR01+PR03+PR08 的编译器与本报告数字的差别仅限于 `128,64,4,2` 的 prefill 编译产物,A/B 见上(最差慢 2.1%,出现在 kv-cache bf16 prefill 1×4096)。",
        "",
    ]
    out += [
        '**不含 PR03(上游原版)时的预期**(取自 `flagtree_prs/hw_validation/HW_VALIDATION.md` §5.2 与 `PR3_COST_FIX.md`,上游 main `310295e32` 上的 U 对 P3 实测;"达到"= 含 PR03 的耗时 ÷ 不含 PR03 的耗时 × 100,即不含 PR03 相对含 PR03 的性能):',
        "",
    ]
    wo = [
        ("fp8 per-tensor prefill 1×8192×8192", 16.4),
        ("fp8 per-tensor prefill 2×16384×16384", 35.7),
        ("fp8 per-tensor prefill 4×1000×4000", 35.3),
        ("分组 GEMM per-tensor G8 N4096 K7168 m2048", 11.4),
        ("分组 GEMM per-tensor G32 N2048 K7168 m512", 7.0),
        ("分组 GEMM per-tensor G64 N7168 K2048 m2048", 5.9),
        ("分组 GEMM blockwise G8 N4096 K7168 m2048", 4.9),
        ("分组 GEMM blockwise G32 N2048 K7168 m512", 1.7),
        ("分组 GEMM blockwise G64 N7168 K2048 m2048", 3.8),
        ("`fuse_moe` per-tensor T=4096", 2.3),
    ]
    out += table(
        ["形状", "不含 PR03 耗时多", "不含 PR03 相对含 PR03 的性能"],
        [[n, f"{x}%", fr(100.0 / (1 + x / 100.0))] for n, x in wo],
    ) + [""]
    out += [
        "bf16 prefill、kv-cache bf16 prefill、fp8 per-token prefill、decode、`gemm_bf16xfp32`、`gated_mla_gemm`(m=16384 除外,约 2.6%)在原版上与本报告相差在约 ±1.5% 内;"
        "在含代价修复的 PR03 上 bf16 prefill 与原版编译产物逐位相同。即:**fp8 per-tensor prefill、per-tensor/blockwise 分组 GEMM 与 `fuse_moe` 大 T 的数字在原版 FlagTree 上不可复现,需要 PR03**。",
        "",
    ]
    out += [
        "### 15.3 逐步命令",
        "",
        "```bash",
        "# 1) FlagTree:克隆上游并固定到 e9c0b247f,取 PR 头,按 PR01 → PR03 → PR08 的顺序 cherry-pick",
        "git clone https://github.com/flagos-ai/FlagTree.git && cd FlagTree",
        "git checkout -b repro-pr1-3-8-9 e9c0b247fe61a2e0b2b73692ee84d2c7c35dc72a",
        "git fetch origin pull/1985/head:pr01 pull/1984/head:pr03 pull/2049/head:pr08",
        "git cherry-pick $(git rev-list --reverse e9c0b247f..pr01)     # 3 个提交",
        "git cherry-pick $(git rev-list --reverse e9c0b247f..pr03)     # 7 个提交",
        "git cherry-pick $(git rev-list --reverse e9c0b247f..pr08)     # 1 个提交",
        "git fetch origin pull/2057/head:pr09 && git cherry-pick $(git rev-list --reverse e9c0b247f..pr09)   # PR09 (#2057):也可 git fetch origin pull/2057/head;离线补丁见本仓库 benchmark/amd/data/patches/",
        "# 2) 构建并确认导入的是这份 triton(ROCm 自带的 triton 会抢先被导入,必要时先卸载)",
        "FLAGTREE_BACKEND=amd MAX_JOBS=96 pip install -e . --no-build-isolation -v",
        "pip uninstall -y triton   # 仅当 site-packages 里残留 ROCm 官方 triton 时",
        'python3 -c "import triton; print(triton.__file__, triton.__version__)"   # 应指向 FlagTree 源码目录,版本 3.6.0',
        "# 3) hpc-ops(ROCm 后端只有 Python/Triton 源码,没有 .so)",
        "git clone -b amd_impl https://github.com/zhangnju/hpc-ops.git && cd hpc-ops && git checkout 34544d5",
        "make rocm                       # = HPC_BACKEND=rocm python3 setup.py build,生成 build/lib.*/hpc",
        "python3 -m pytest -q $(ls tests/test_*.py | grep -v -E 'test_comm_amd|test_fuse_allreduce')   # 本机 3133 passed / 91 skipped(通信类需多进程,排除)",
        "# 4) 重新跑三组 benchmark(用法、门控参数和输出格式见 benchmark/amd/README.md;rocm-smi 序号与 HIP 序号不一致,run_bench.py 按 PCI 总线号自动对应)",
        'B=benchmark/amd; ARGS="--device 0 --out-dir bench_out --aiter-path <aiter-src> --flydsl-path <flydsl-src> --max-use 5"',
        "for p in 1 2; do python3 $B/run_bench.py attention --pass $p $ARGS; done   # attention:prefill / blocksparse / decode,AITER 与 FlyDSL 同会话;两遍取最小值(第 1 遍先跑 reference 校验)",
        "for p in 1 2 3; do python3 $B/run_bench.py gemm_moe --pass $p $ARGS; done  # GEMM / MoE:3 个 rep",
        "for p in 1 2 3; do python3 $B/run_bench.py misc --pass $p $ARGS; done      # 杂项算子:3 遍",
        "# 5) 重新生成本文与 CSV(不带 --raw-dir 时读本仓库自带的原始数据 benchmark/amd/data/raw,输出与本文一致)",
        "python3 $B/report/gen_ops_perf_roofline.py --raw-dir bench_out --compare-csv $B/data/raw/compare_all.csv --catalog $B/data/raw/ops_catalog_34544d5.md --out /tmp/perf.md --csvdir /tmp/perf_csv",
        "```",
        "",
        '预期结果:本文所有"达到对方的 X%"在重跑后应落在 ±1% 的噪声带内(几何平均);单行(尤其 <10 µs 的小 kernel、topk、AITER 的 JIT 后端)可能波动 3–5%,以多遍最小值为准。AITER 首次调用每个算子会 JIT 编译(20 秒到 20 多分钟),缓存在 `~/.aiter/build`;计时前要等 JIT 结束。',
        "",
    ]
    out += [
        "### 15.4 AITER / FlyDSL 参考值怎么复现",
        "",
        "- AITER:`<aiter-src>`,commit `300869ea28e54d093908bc405be1f13445f9fe15`,用 `--aiter-path <aiter-src>` 指定(或 `PYTHONPATH=<aiter-src>`);需额外安装 `psutil`、`tabulate`、`einops`。",
        "- FlyDSL:源码 `<flydsl-src>`,commit `fb3664a827d080e073b252e5779abeaec278c30a`(工作树有无关未跟踪文件),用 `--flydsl-path <flydsl-src>` 指定(或 `PYTHONPATH=<flydsl-src>`),运行库为 PyPI wheel `flydsl==0.5.5`(预编译 MLIR 绑定,`pip install flydsl==0.5.5 --no-deps`)。",
        "- torch `2.10.0+rocm7.2.4.lw.git3d3aa833`,Python `/opt/venv`。",
        "- 对照函数逐个列在各节开头,调用方式见 `benchmark/amd/{attention,gemm_moe,misc}` 下的脚本:attention 的 `bench_prefill.py`、`bench_decode.py`;GEMM/MoE 的 `c1_dense.py`(稠密)、`c2_ggemm.py`、`c3_aiter_moe.py`、`c3_fly_moe.py`、`c3_fly_missing.py`、`c4_bf16.py`、`c5_mxfp8.py`;杂项的 `g_*.py`。",
        "- 所有参考值与我们的数字在**同一会话、同一 GPU、同一计时方法、同输入**下重测(不复用旧数据)。",
        "",
    ]
    return out


# ------------------------------------------------------------------ section 0 and the closing sections
EXEC_SUMMARY = [
    "## 摘要:相对 AITER / FlyDSL 的优势",
    "",
    "### 这段时间做了什么",
    "",
    "- **hpc-ops(分支 `amd_impl`,`34544d5` 加最近 4 个提交):** 在 AMD 后端上对 attention(prefill、decode)、FP8 分组 GEMM 与稠密 blockwise GEMM、`fuse_moe`、topk、RoPE + KV 写入、iHC、激活与归一化做了性能优化,共 12 个性能提交加 1 个格式化提交(最近一轮 4 个:STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32`;提交清单和每个提交拉动的算子见 §15.1);同时校验了正确性(完整测试 3133 通过 / 91 跳过)。",
    "- **FlagTree 编译器:** 在 hpc-ops 的优化与测试中发现并定位了编译器问题,向 `flagos-ai/FlagTree` 提交了 5 个 PR:#1985(membar 写后读修复)、#1984(CDNA4 异步拷贝 padded LDS 布局,其中包含对 bf16 prefill S=2048 变慢的修复)、#2049(8 warp BlockPingpong 的 `async_wait` 修复)、#2051(BlockPingpong 正确性修复的上游移植)、[#2057](https://github.com/flagos-ai/FlagTree/pull/2057)(range analysis trip count 修复,PR09)。其中 #1984、#1985 已于 2026-12-17 合并进 FlagTree main(合并提交 `92ffd056d`、`2f003bd86`)。对 hpc-ops 的性能真正必需的只有 PR03,其余是正确性或稳定性修复(§15.2)。",
    "- **对比与复现:** 在同一台机器、同一会话里与 AITER、FlyDSL 对比,并用上游 `e9c0b247f` 加上述 PR 的编译器完整重跑了 attention、GEMM/MoE、其他算子三组 benchmark;§15 给出了 hpc-ops 提交、FlagTree PR 与逐步命令。",
    "",
    "### 相对 AITER / FlyDSL 的优势",
    "",
    '在 MI355X (gfx950) 上,hpc-ops 的 AMD 后端覆盖 47 个注册算子,其中 37 个有同口径或类比的 AITER / FlyDSL 对照数据。**相对性能 X = 参考耗时 ÷ 我们耗时 × 100**,X > 100 表示我们更快(快 (X−100)%);下面按"整个算子族都领先"和"部分形状领先"分开写,数字来自 §1 / §1A / §14,明细和每个 case 见后文与 `ops_perf_roofline_csv/ahead_cases.csv`(339 个领先 case)。',
    "",
    "**整个算子族基本都领先的:**",
    "",
    "- **MoE / 分组 GEMM(FP8):** 分组 GEMM 对 FlyDSL 在 9/10 个形状领先,几何平均 per-tensor 134% [快 34%]、blockwise 121% [快 21%],最好 164% [快 64%](注意 FlyDSL 的 stage 还含 gather/SiLU/reduce,口径对我们有利)。`fuse_moe` per-tensor 对 AITER 在 24/33 个形状领先,几何平均 110% [快 10%],最好 152% [快 52%](E=128, T=16384),roofline 约 95%;`fuse_moe_blockwise` 对 AITER 最好 201% [快 101%](E=128, T=16384),几何平均 105% [快 5%]。",
    "- **稠密 blockwise GEMM(对 AITER 5 个后端中最快者):** 冷权重几何平均 119% [快 19%],m ≤ 1024 时在 17/36 个形状领先,最好 415% [快 315%](1536×8192, m=1);m ≥ 4096 时落后 14%–25%,因为 AITER 最快的后端使用预混洗权重。",
    "- **访存型小算子:** RoPE + KV 写入对 AITER 默认配置 6/8 个形状领先,几何平均 199% [快 99%],最好 372% [快 272%];RMSNorm(输出 fp8)对 AITER 12/12 领先,几何平均 170% [快 70%];`count_and_gather` 对 AITER 排序 + gather 的代理 4/4 领先,几何平均 161% [快 61%](代理含 3 个胶水 kernel,S=4096 我们自己的 gather 比 torch 慢约 9%);`reduce` 对 AITER 3/5 领先(120% [快 20%],部分落在 MALL 常驻的工作集上,K=8 大 S 比 `torch.sum` 慢约 11%);iHC head 6/6 领先(124% [快 24%]);`act_mul_and_quant` 对 per-128 动态量化 4/4 领先(150% [快 50%])。其中 RMSNorm、动态量化相关行的输出类型或量化约定与参考不同,RoPE 的 `clear_tail=False` 变体只在无人读 KV 尾部时有效,采样器 B=1 的大幅领先来自 AITER `random_sample` 的单 block 串行 kernel;`gated_mla_gemm` 的领先主要来自省掉参考的门控 kernel,`gemm_bf16xfp32` 对 AITER 的领先是对其无调优配置的兜底路径,`fuse_moe` per-tensor 对 FlyDSL 的估算在小 T 时含 AITER 多出的 kernel;这些都已在各行标注。",
    "",
    "**部分形状领先的(以小序列 / 小批量为主):**",
    "",
    "- **Attention prefill:** 对 AITER,bf16 连续 K/V 和 fp8 per-tensor 在 B=1、S ≤ 2048 时领先(最好分别 154% [快 54%]、150% [快 50%]),大序列落后(bf16 整体几何平均 91% [慢 9%],fp8 per-tensor 85% [慢 15%]);对 FlyDSL(按修正后的计时重测),bf16 连续 K/V 只在 1/15 个形状领先(B=1 S=1024,114% [快 14%]),几何平均 91% [慢 9%];paged 0/15,84% [慢 16%]。",
    "- **Attention decode:** fp8 per-tensor 对 AITER 和 FlyDSL 各在 17/60 个形状领先,最好分别 139% [快 39%](mtp=2, B=8, ctx=32768)和 190% [快 90%](mtp=0, B=1, ctx=16384);bf16 对 AITER 在 16/60 个形状领先(最好 111% [快 11%]);整体几何平均 92%–97%,接近持平。",
    "",
    "**依赖与前提:** fp8 prefill、分组 GEMM 和 `fuse_moe` 的领先依赖 FlagTree 的 padded LDS 布局改动(PR03,#1984);没有它,fp8 prefill 慢 16%–36%、分组 GEMM 慢 1.7%–11%(§15)。这些数字使用的是 §15 给出的整合编译器和 hpc-ops 提交,复现步骤见 §15。",
    "",
    "**仍然落后的(完整列表见 §14 C):** fp8 per-token K prefill(对 AITER 的 per-tensor 类比,从不领先)、`gated_mla_gemm` 的大 m(m≥1024,对 AITER 78%–83%)、topk(对 AITER 66%–72%)、大序列 prefill、mtp=2 的 decode 在 B=1 和大 batch 时低至 58%–66%、大 m 的 blockwise GEMM。",
    "",
]


def sec0(agree):
    out = [
        "## 0. 口径",
        "",
        '**相对性能(全文唯一定义)**:相对性能 X = 参考耗时 ÷ 我们耗时 × 100,写作"达到对方的 X%"。X > 100 表示我们**更快**,快 (X−100)%;X < 100 表示我们**更慢**,慢 (100−X)%;X = 100 持平。'
        '所以快/慢 X% 指**性能(吞吐)**相差 X%,即 |参考耗时 ÷ 我们耗时 − 1|,**不是**耗时相差 X%(例:179% = 快 79%,对应耗时约少 44%;93% = 慢 7%)。全文每个相对性能都同时写出两种形式,如 `104% [快 4%]`、`93% [慢 7%]`;范围写作 "最好 / 中位 / 最差"。'
        '几何平均 = 各形状 X 的几何平均。CSV 里的 `rel_*_pct` 列就是 X;旧明细表的 `ratio` 列是它的倒数(我们耗时 ÷ 参考耗时)。不使用"N 倍"的说法。',
        "",
        "### 硬件与软件",
        "",
        "- 硬件:AMD Instinct MI355X(gfx950,256 CU,8 XCD)。",
        "- hpc-ops:`34544d5` 加 `7453963`、`ffece37`、`0ad1086`、`0d7501b`(分支 `amd_impl`;`34544d5` 是此前性能数字所用的树,后四个提交只影响 STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32`,这四个算子已重测),工作树干净(仅有未跟踪的 `.claude/`),`build/lib.*/hpc` 与源码一致(见 §15.1)。",
        "- 编译器:FlagTree `0.8.0+amd.git1beacc87`(Triton 3.6.0)= 上游 `flagos-ai/FlagTree` `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057)(分支 `repro-pr1-3-8-9`,头 `1beacc879`)。torch `2.10.0+rocm7.2.4.lw.git3d3aa833`。",
        "- 参考库:AITER `<aiter-src>` @ `300869ea2`(`PYTHONPATH`);FlyDSL 源码 `<flydsl-src>` @ `fb3664a82` + PyPI `flydsl==0.5.5`。对照到哪个函数见各节开头。",
        "",
        "### 计时方法",
        "",
        "- 所有时间是 GPU 时间:HIP graph(attention prefill 与杂项用 `graph_timing.graph_bench`,见下;个别捕获失败的用 profiler kernel 时间)。hpc-ops 与 AITER 的行来自原来的同会话测量;**FlyDSL 的 bf16 prefill 以及 RoPE / RMSNorm / MoE 小算子行用修正后的计时在另一张卡(HIP 6、7)上重测**(原来的计时把 FlyDSL 高估了,见下);hpc-ops 与 AITER 在两种计时方法下的差别在 0.3% 内(bf16 prefill B=1 S=1024/4096/16384 的对照),所以它们的行沿用。",
        "- attention prefill:`graph_bench(rep=100 ms)`(每张图的调用次数由设备时间估计决定,10 次回放取中位;原来用 `do_bench_cudagraph` 由 eager 时间决定调用次数,对 host 开销大的库(FlyDSL,eager 一次约 128 ms)会变成一次调用一张图,多计约 10–120 µs,bf16 prefill 高估 5%–34%);decode:把 R 份 KV 轮换放进一个 graph(目标 ≥1.5 GB,R≤64)以避开 MALL/L2 命中,取 20 次回放中位 ÷ R。attention 跑 2 遍,**取每个用例的最小值**。",
        '- GEMM/MoE:`graph_us`,跑 3 个 rep,取最小值;"冷权重"= 多份权重轮换跨约 1 GiB。杂项:30 次预热,5 次 graph 测量取最小,3 遍再取最小。',
        "- 空闲门控:每个批次开始前 GPU 占用 ≤ 5%,批次后冷却 20 秒再检查,被外来负载干扰的批次丢弃重跑(attention 最多重试 3 次,第 3 次接受并标记)。本次重跑所有批次一次通过,占用前后为 0–1%(`final_cmp/repro_pr1_3_8_9/logs/status.log`、各 `progress.txt`/`gate_*.log`)。",
        "",
        "### roofline 定义与上限",
        "",
        f"- 实测上限(本机,Triton 可达;`hpcops_bench/mfma_peak.py`、`bw_ceiling.py`):fp8 MFMA ≈ {CEIL_FP8/1000:.1f} PFLOPS,bf16 MFMA ≈ {CEIL_BF16/1000:.2f} PFLOPS,HBM 读 ≈ {CEIL_HBM} TB/s。"
        "公开峰值(约 5 PFLOPS fp8、约 8 TB/s)**未经本机验证,本文不使用**,仅作脚注参考。",
        "- attention prefill:TFLOPS = 4·B·HQ·S²·D/2 ÷ 时间(causal),% = TFLOPS ÷ 对应 MFMA 上限;decode:KV TB/s = 2·B·ctx·HKV·D·元素字节 ÷ 时间,% = ÷ 5.8 TB/s。GEMM/MoE:ideal 时间 = max(FLOPs ÷ 峰值, 字节 ÷ 5.8 TB/s),roofline % = ideal ÷ 实测(模型见 §4);杂项:% = 有效字节 ÷ 时间 ÷ 5.8 TB/s(`stem_oam_gemm` 用 fp8 MFMA 上限)。",
        '- 杂项与 MoE 的 roofline 个别行略超过 100%:5.8 TB/s 是读上限,读写混合 kernel 可略超,字节模型有估计成分(MoE 用期望命中专家数),或有缓存辅助;不是错误,但也不是"超过硬件上限"的证据。',
        "- 算术强度(AI)= FLOP ÷ 字节;AI 低于机器平衡点(fp8 %.0f、bf16 %.0f FLOP/B)为访存受限,高于为计算受限。"
        % (CEIL_FP8 / CEIL_HBM, CEIL_BF16 / CEIL_HBM),
        f'- **不给百分比的情况**:工作集 < {SMALL_MB} MB 且访存受限的行可能被 MALL/Infinity Cache 服务(百分比可超过 100%);耗时 < {LAT_US:.0f} µs 的行由启动/爬坡开销支配。这些行在表中标 `*` 或"延迟受限/小工作集",统计 roofline 时只用"有效行";全部行都无效的算子写"不给百分比"。',
        "",
    ]
    return out


def sec_honesty(agree):
    return [
        "## 16. 可复现性与诚实说明",
        "",
        "**已端到端验证的:**",
        "- 整合编译器(上游 `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057))上重跑了 attention、GEMM/MoE、杂项三组全部 benchmark,并跑了完整测试(3133 passed / 91 skipped,与基线编译器相同),本文数字全部来自这次重跑。",
        "- 每个 GitHub 永久链接的行号已对 `git show 34544d5:<path>` 逐个核对(必须落在 `def`/`class` 行);提交 `34544d5` 已确认在远端 `origin/amd_impl`。",
        "",
        "**未验证 / 有限制的:**",
        "- **PR09 已提交为 [#2057](https://github.com/flagos-ai/FlagTree/pull/2057),尚未合并;**A/B 结果见 §15.2;不打 PR09 的编译器(PR01+PR03+PR08)没有按本文所有 benchmark 重跑过。bf16 prefill 在 B=1、S=4096–32768 的耗时比旧基线增加 1.3%–2.5%(相对旧基线的性能 98% [慢 2%] – 99% [慢 1%])在干净上游和不含 PR09 的编译器上复现不出来,推断来自旧基线编译器的差异(未重建旧基线验证)。",
        "- PR05(#2051)不在测量编译器里;PR01/PR08 只影响非生产配置。",
        "- 只测了一种 GPU(MI355X,gfx950);**gfx942 / gfx90a 未测**。只验证了 hpc-ops 自己的 kernel 与上述参考函数;hpc-ops 之外的 GEMM(用户自己的 Triton kernel)是否同样依赖 PR03 **未测**。",
        "- 多卡通信算子(`fuse_allreduce_rmsnorm_*`、`MulticastCommunicator`)需要多进程,**本文没有测**,无性能与 roofline 数据(见 §13)。",
        "- FlyDSL 在 `fuse_moe` E=256 发生访存故障,没有该行;`fuse_moe` 的 FlyDSL 值是各 stage 实测之和加估算(§5)。AITER 的 MoE 在内部量化 bf16 输入,我们吃已量化输入,口径不同。",
        "- **非 apples-to-apples 的对比**(精度、量化粒度、布局或参考实现不同),已在各节标注:paged prefill 对非分页参考;fp8 per-token K 对 per-tensor 参考;`gemm_bf16xfp32`(我们两次 GEMM 取 fp32 精度)、`gated_mla_gemm`(参考为 GEMM + torch 门控)、分组 GEMM 对 FlyDSL(其 stage 含 gather/SiLU/reduce);"
        "`count_and_gather`(我们含 gather,多数参考只排序)、rmsnorm(输出类型不同)、AITER 动态量化(约定不同)、iHC 对 AITER `mhc_*`(接口不同)、sampler 的 `greedy_sample`(argmax 下限)与 `top_k_top_p` 管线(类比)。AITER HIP fp8 decode 的数值误差较大(约 0.13 对约 0.027),其时间对应较低精度。",
        "- rope 的 `clear_tail=False` 仅在没有人读 KV 尾部时才等价,CUDA 侧未实现;引用 rope 数字时必须区分默认(`True`)与 `False`。",
        "- 噪声:attention 各用例两遍取最小,GEMM/MoE 三遍取最小,小 kernel(<10 µs)、topk 与 AITER JIT 后端可能波动 3–5%;表中只在表头/备注标出延迟受限与小工作集行,没有逐行 spread(逐行 spread 在原始 jsonl)。",
        '- 带"(推断)"的内容(例如某缺口的原因、算子体量排序)是判断而不是实验结论。',
        "",
    ]


def sec_sources():
    return [
        "## 17. 数据来源与重新生成",
        "",
        "本文的数字由原始数据(attention、GEMM/MoE、杂项三组的 `jsonl`)汇编而成,取每个用例多遍运行的最小值。benchmark 驱动脚本、运行与空闲门控脚本、生成脚本和本次重跑的原始数据都在 [`benchmark/amd/`](README.md)(用法见 [`README.md`](README.md)):",
        "",
        "| 内容 | 文件 |",
        "|---|---|",
        "| 逐行数据(完整 shape 列表,含相对性能、roofline、依赖标签) | [`benchmark/amd/data/attention.csv`](data/attention.csv)、[`gemm_moe.csv`](data/gemm_moe.csv)、[`misc.csv`](data/misc.csv) |",
        "| 全部领先 case | [`benchmark/amd/data/ahead_cases.csv`](data/ahead_cases.csv) |",
        "| PR09 补丁(已提交为 #2057) | [`benchmark/amd/data/patches/`](data/patches/) |",
        "| 运行与空闲门控脚本 | [`benchmark/amd/run_bench.py`](run_bench.py)(`attention` / `gemm_moe` / `misc` 三组) |",
        "| benchmark 驱动脚本 | [`attention/`](attention/)(`bench_prefill.py`、`bench_decode.py`、`bench_blocksparse.py`)、[`gemm_moe/`](gemm_moe/)(`c1_dense.py`、`c2_ggemm.py`、`c3_*.py`、`c4_bf16.py`、`c5_mxfp8.py`)、[`misc/`](misc/)(`g_*.py`) |",
        "| 原始 jsonl 数据(本文数字的来源) | [`benchmark/amd/data/raw/`](data/raw/):`attention/pass{1,2}`、`gemm_moe/rep{1,2,3}`、`misc/results_post.jsonl`,另有新旧对比 `compare_all.csv`、`compare_hpc_flagged.md` 与算子清单 `ops_catalog_34544d5.md` |",
        "| 本文生成脚本 | [`benchmark/amd/report/gen_ops_perf_roofline.py`](report/gen_ops_perf_roofline.py)(无自定义环境变量、无密钥;不跑 GPU) |",
        "",
        "重新生成:`python3 benchmark/amd/report/gen_ops_perf_roofline.py --out <文件> --csvdir <目录>`,默认读 `data/raw`,生成的文本与本文逐字一致;`--raw-dir` 指向 `run_bench.py` 的 `--out-dir` 即可用新一轮数据刷新全文(`--compare-csv`、`--catalog` 仍指向 `data/raw` 里的文件)。"
        '脚本按"取最小"规则读原始数据,并对每个永久链接行号对 `--repo` 指定的仓库执行 `git show`。',
        "",
        "脚注:公开峰值(约 5 PFLOPS fp8、约 8 TB/s)未验证;若按公开峰值折算,所有 roofline 百分比会更低,本文不做。",
        "",
    ]


def sec_comm():
    return [
        "## 13. 多卡通信(未测)",
        "",
        "`fuse_allreduce_rmsnorm_high_throughput`、`fuse_allreduce_rmsnorm_low_latency`、`MulticastCommunicator` 在 AMD 侧已注册(`src/communicator/amd/allreduce.py`、`entry.py`),"
        "但需要多进程/多卡,而本次测量按空闲门控只用单卡,单卡/受限环境下这些测试会挂起,**没有性能数据,也没有 roofline**。对照物:AITER `ops.custom_all_reduce` / `quick_all_reduce`、FlyDSL `kernels.comm.custom_all_reduce*`(都是 P2P/IPC 实现,没有 NVLink multicast),本次**未测**。",
        "",
    ]


# ------------------------------------------------------------------ main
def main():
    global RUN, COMPARE, CATALOG, REPO
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=RUN, help="raw data directory (default: ../data/raw)")
    ap.add_argument(
        "--compare-csv", help="old-vs-new comparison csv (default: <raw-dir>/compare_all.csv)"
    )
    ap.add_argument(
        "--catalog", help="operator catalog (default: <raw-dir>/ops_catalog_34544d5.md)"
    )
    ap.add_argument("--repo", default=REPO, help="hpc-ops checkout used for `git show` link checks")
    ap.add_argument("--out", default="operators_perf_roofline.md", help="document to write")
    ap.add_argument("--csvdir", default="perf_roofline_csv", help="directory for the per-row CSVs")
    a = ap.parse_args()
    RUN, REPO = os.path.abspath(a.raw_dir), os.path.abspath(a.repo)
    COMPARE = a.compare_csv or os.path.join(RUN, "compare_all.csv")
    CATALOG = a.catalog or os.path.join(RUN, "ops_catalog_34544d5.md")
    os.makedirs(a.csvdir, exist_ok=True)
    A = load_attn()
    attn = attn_rows(A)
    GM = load_gm()
    gmr = gm_rows(GM)
    D, TF = load_misc()
    misc = misc_rows(D, TF)

    def ahead_flag(a_, f_):
        k = [n for n, v in (("AITER", a_), ("FlyDSL", f_)) if v and v >= AH_MIN]
        return "+".join(k)

    for r in attn + gmr:
        r["ahead"] = ahead_flag(r.get("rel_vs_aiter_pct"), r.get("rel_vs_flydsl_pct"))
    for r in misc:
        v = r["rel_pct"]
        kind = (
            "FlyDSL"
            if "flydsl" in r["ref_impl"]
            else ("AITER" if "aiter" in r["ref_impl"] else ("torch" if r["ref_impl"] else ""))
        )
        r["ahead"] = kind if v and v >= AH_MIN else ""
    write_csv(a.csvdir + "/attention.csv", attn)
    write_csv(a.csvdir + "/gemm_moe.csv", gmr)
    write_csv(a.csvdir + "/misc.csv", misc)
    SEC = {}
    cat_rows = parse_catalog()
    agree = agreement()
    s_attn = sec_attention(attn, SEC)
    s_gemm = sec_gemm(gmr, misc, SEC)
    s_moe = sec_moe(gmr, misc, SEC) + misc_moe_lines(misc)
    s_misc = sec_misc(misc, SEC)
    for o in (
        "fuse_allreduce_rmsnorm_high_throughput",
        "fuse_allreduce_rmsnorm_low_latency",
        "MulticastCommunicator",
    ):
        SEC[o] = "§13(未测)"
    SEC["version"] = SEC["built_json"] = "—(版本信息)"
    H = headline(attn, gmr, misc)
    s_sum = sec_summary(H, attn, gmr, misc, "14")
    ov = overview_lines(cat_rows, SEC)
    n_attn, n_gm, n_misc = len(attn), len(gmr), len(misc)
    doc = [
        "# hpc-ops 在 AMD MI355(gfx950)上的算子:接口、性能(对 AITER / FlyDSL)与 roofline",
        "",
        f"hpc-ops `{COMMIT}` 加最近 4 个优化提交(分支 `amd_impl`)· 整合编译器 FlagTree(上游 `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057))· AITER `300869ea2` · FlyDSL `fb3664a82` · MI355X。"
        f""
        "阅读顺序:摘要 → §0 口径(含相对性能的定义)→ §1 性能摘要 → §1A 我们领先的 case 清单 → §2 算子与代码链接 → §3–§13 分类详情 → §14 汇总(更快/更慢/离 roofline)→ **§15 如何复现(hpc-ops 提交与 FlagTree PR)** → §16 诚实说明 → §17 数据来源。",
        "",
    ]
    doc += EXEC_SUMMARY
    doc += sec0(agree)
    doc += [
        "## 1. 性能摘要(每个算子族一行)",
        "",
        '"达到 AITER / FlyDSL 的"= 参考耗时 ÷ 我们耗时 × 100(定义见 §0;`快`/`慢`标注的是性能差)。每族列出:几何平均、领先形状数 n/N(X ≥ 100.5%,即取整后快 ≥1%)、最好 case(带形状)、中位、最差(带形状)。**几何平均会掩盖局部领先**,每个领先 case 的完整清单见 §1A。roofline 只用有效行(非延迟受限、非小工作集),括号为 有效行数/总行数;`—`表示没有对应的参考。'
        '标注为"类比/估算/接口不同"的行不是严格同约定,看各节的口径说明。',
        "",
    ]
    doc += headline_lines(H) + [""]
    doc += [
        "**分维度的领先计数**(同一族按形状维度拆开:prefill 按 S、B;decode 按 mtp、B、ctx;稠密 GEMM 按 m;`fuse_moe` 按 E、T;其余算子按各自的主要维度):",
        "",
    ]
    doc += sub_table(H) + [""]
    adoc, _ = ahead_section(H, a.csvdir)
    doc += adoc
    doc += [
        "## 2. 算子总览与代码链接",
        "",
        f"`import hpc` 后 `torch._C._jit_get_all_schemas()` 在 `{COMMIT}` 的 build 上枚举出 47 个 `hpc::` 注册名(含 `version`、`built_json` 等辅助);下表是 Python 层公开的 {len(cat_rows)} 项(含 4 个纯 Python 辅助和 `MulticastCommunicator` 类,`topk*` 的 Python 包装对应注册名 `topk_filtered*`),再加 3 个只以 `torch.ops` 形式暴露的注册名。"
        "合计覆盖全部 47 个注册名(`version`/`built_json` 见 `src/C/amd/__init__.py`)。调用链(ROCm):`hpc/<文件>.py` → `torch.ops.hpc.<name>` → `src/<类别>/amd/entry.py`(注册、校验、分配、选择启动配置)→ `src/<类别>/amd/<kernel>.py`(Triton kernel 与 launcher)。"
        f'所有位置是固定在 `{COMMIT}` 的 GitHub 永久链接,行号已对 `git show {COMMIT}:<路径>` 核对;kernel 列链接到文件。"性能节"指向本文对应的小节。',
        "",
    ]
    doc += ov + [""]
    doc += [
        "**主要约束(取自入口里的 `require` 校验,完整列表见算子清单)**",
        "",
        "- Attention:`head_dim` 为 2 的幂,bf16 在 [16,256]、fp8 在 [32,256];`num_head_q` 是 `num_head_kv` 的整数倍;paged cache 为 `[num_blocks, block_size, num_head_kv, dim]`、`block_ids` 行连续;fp8 需 `float8_e4m3fn` 与 `qscale [num_batch, num_head_q, pad]`(覆盖 `max_seqlens_q`);decode 的 q 行数 = `num_batch·(mtp+1)`。",
        "- GEMM:fp8 分组 GEMM 的 x `[M,K]`、weight `[G,N,K]` 为 `float8_e4m3fn`,per-tensor 版 `y_scale` 每组一个;blockwise 版 `k`、`n` 为 128 的倍数,`xscale [K/128, M_pad]`、`wscale [G, N/128, pad4(K/128)]`;`gemm_bf16xfp32` 要 `x [m,k]`、`w_high/w_low [n,k]`;`gated_mla_gemm` 要 `x [m,k]`、`w [n,k]`、`x2 [m,n]`。",
        "- MoE:权重为 3 维 `float8_e4m3fn`;`num_topk ≤ 128`、`num_expert_local ≤ 512`;`gate_up_weight.size(1)` 为 128 的倍数、`hidden` 为 64 的倍数;blockwise 要 128 的倍数与 per-128 `x_scale`;`fuse_moe_mxfp8` 的 `hidden` 与 `2·intermediate` 为 128 的倍数、scale 按 32 分组。",
        "- iHC:`x [N,4,D]`,`D ∈ {4096, 6144}`。RoPE:`head_dim=128`,(Q 头, KV 头) ∈ {(8,1),(64,8)},`qk_norm_policy ∈ {0,1,2}`;fp8 版 `quant_policy ∈ {1,2}`、`k_scale/v_scale` 各 1 个元素。",
        "- 激活/归一化:输入 `[rows, 2·D]`、`scale` 1 个元素;blockwise 要 `intermediate` 为 128 的倍数;`fused_rmsnorm_with_scale` 的 `scale` 在 MoE 模式为 2 个值。TopK:`topk ∈ {512, 2048}`;采样:logits 为 float32/bf16,`max_topk ∈ {32, 64}`;STEM:仅 `stem_block_size=128`、`stem_stride=16`。",
        "",
    ]
    doc += (
        s_attn
        + s_gemm
        + s_moe
        + s_misc
        + sec_comm()
        + s_sum
        + static_repro(agree)
        + sec_honesty(agree)
        + sec_sources()
    )
    text = "\n".join(doc) + "\n"
    open(a.out, "w").write(text)
    print(
        "wrote",
        a.out,
        len(text.splitlines()),
        "lines;",
        "links verified:",
        LINK_OK[0],
        "failed:",
        LINK_FAIL,
    )


if __name__ == "__main__":
    main()
