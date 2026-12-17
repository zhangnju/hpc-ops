from lib import *

benchenv.need_aiter()
benchenv.need_flydsl()
import hpc, aiter
import aiter.fused_moe as fm
from aiter.ops.moe_op import moe_sum
from aiter.utility import dtypes as adt
from kernels.moe.moe_sorting_kernel import moe_sorting_flydsl
from kernels.moe.moe_gemm_2stage import compile_moe_reduction
from kernels.common.tensor_shim import _run_compiled
import flydsl.compiler as flyc, flydsl.expr as fx

wait_idle(tries=30)
E, K, H, INTER, BLK = 256, 8, 7168, 4096, 32

# ---------------- count_and_gather vs moe_sorting ----------------
for S in (1, 64, 4096, 16384):
    x = (torch.randn(S, H, device=dev, dtype=BF)).to(FP8)
    ids = torch.rand(S, E, device=dev).topk(K, dim=1).indices.int().contiguous()
    w = torch.rand(S, K, device=dev, dtype=torch.float32)
    case = f"S={S} K={K} E={E} H={H}"
    avg = max(1, S * K // E)
    nb_full = S * H + S * K * H + S * K * 8
    run(
        "count_and_gather",
        case,
        "hpc count_and_gather (sort+gather fp8 rows)",
        lambda: hpc.count_and_gather(x, ids, E, 0, INTER, avg),
        nb_full,
        "sort + K-fold row gather; outputs seqlens/cu_seqlens/tiles/pos",
    )
    mp = S * K + E * BLK - K
    mb = (mp + BLK - 1) // BLK
    sid = torch.empty(mp, dtype=torch.int32, device=dev)
    sw = torch.empty(mp, dtype=torch.float32, device=dev)
    seid = torch.empty(mb, dtype=torch.int32, device=dev)
    nv = torch.empty(2, dtype=torch.int32, device=dev)
    mbuf = torch.empty(S, 8, dtype=BF, device=dev)
    nb_sort = S * K * 16
    run(
        "count_and_gather",
        case,
        "aiter moe_sorting_fwd (CK, sort only)",
        lambda: aiter.moe_sorting_fwd(ids, w, sid, sw, seid, nv, mbuf, E, BLK),
        nb_sort,
        "index-only sort; no data gather; moe_buf tiny",
    )
    ws = aiter.moe_sorting_opus_get_workspace_size(S, E, K, 0)
    wsb = torch.empty(max(ws, 1), dtype=torch.uint8, device=dev)
    run(
        "count_and_gather",
        case,
        "aiter moe_sorting_opus_fwd (sort only)",
        lambda: aiter.moe_sorting_opus_fwd(
            ids, w, sid, sw, seid, nv, mbuf, E, BLK, None, None, wsb, 0
        ),
        nb_sort,
        "index-only sort; no data gather",
    )
    run(
        "count_and_gather",
        case,
        "aiter fused_moe.moe_sorting (default backend)",
        lambda: fm.moe_sorting(ids, w, E, 128, BF, BLK, accumulate=False),
        nb_sort,
        "public API default backend; moe_buf alloc (128 cols)",
    )
    fsid = torch.empty(mp, dtype=torch.int32, device=dev)
    fsw = torch.empty(mp, dtype=torch.float32, device=dev)
    fseid = torch.empty(mb, dtype=torch.int32, device=dev)
    fnv = torch.empty(2, dtype=torch.int32, device=dev)
    run(
        "count_and_gather",
        case,
        "flydsl moe_sorting_flydsl (sort only)",
        lambda: moe_sorting_flydsl(ids, w, fsid, fsw, fseid, fnv, mbuf, E, BLK),
        nb_sort,
        "index-only sort; moe_buf tiny",
    )

    def sort_gather():
        aiter.moe_sorting_fwd(ids, w, sid, sw, seid, nv, mbuf, E, BLK)
        idx = (sid[: S * K] & 0xFFFFFF).clamp_(max=S - 1).long()
        return x.view(torch.uint8).index_select(0, idx)

    run(
        "count_and_gather",
        case,
        "aiter moe_sorting_fwd + torch index_select (proxy)",
        sort_gather,
        nb_full,
        "pipeline proxy: sort + gather of first S*K sorted ids (byte-equivalent, not padding-exact)",
    )
    if S == 64:
        aiter.moe_sorting_fwd(ids, w, sid, sw, seid, nv, mbuf, E, BLK)
        moe_sorting_flydsl(ids, w, fsid, fsw, fseid, fnv, mbuf, E, BLK)
        torch.cuda.synchronize()
        n1, n2 = int(nv[0]), int(fnv[0])
        out = hpc.count_and_gather(x, ids, E, 0, INTER, avg)
        seq = out[3]
        hp_tot = int(seq.sum())
        pad_aiter = int(
            ((torch.bincount(ids.flatten().long(), minlength=E) + BLK - 1) // BLK * BLK).sum()
        )
        log(
            f"  AGREE sort: aiter num_valid={n1} flydsl num_valid={n2} expected(padded)={pad_aiter}; eids equal {torch.equal(seid[:n1//BLK], fseid[:n1//BLK])}; hpc seqlens sum={hp_tot} == S*K {S*K}; hpc seqlens==bincount: {torch.equal(seq.long(), torch.bincount(ids.flatten().long(), minlength=E))}"
        )


# ---------------- reduce ----------------
def fly_reduce(Xt, Yt, topk, H):
    exe = compile_moe_reduction(
        topk=topk, model_dim=H, dtype_str="bf16", use_mask=False, num_experts=0
    )
    emp = torch.empty(0, device=dev, dtype=torch.int32)
    ptr = lambda t: flyc.from_c_void_p(fx.Uint8, t.data_ptr())
    S = Xt.shape[0]
    px, py, pe = ptr(Xt), ptr(Yt), ptr(emp)
    return lambda: _run_compiled(exe, px, py, pe, pe, S, torch.cuda.current_stream())


for K2, H2, Ss in ((8, 7168, (1, 64, 4096, 16384)), (4, 7168, (4096,))):
    for S in Ss:
        x = torch.randn(S * K2, H2, device=dev, dtype=BF)
        case = f"S={S} K={K2} H={H2}"
        # (a) full semantics: gather by pos + score + shared
        pos = torch.randperm(S * K2, device=dev, dtype=torch.int32).view(S, K2)
        sc = torch.rand(S, K2, device=dev) / K2
        sh = torch.randn(S, H2, device=dev, dtype=BF)
        nb_a = S * K2 * H2 * 2 + S * H2 * 2 * 2 + S * K2 * 8
        run(
            "reduce",
            case,
            "hpc reduce (random pos + score + shared)",
            lambda: hpc.reduce(x, pos, sc, sh),
            nb_a,
            "gather by topk_pos, weight, +shared (full semantics)",
        )
        # (b) plain sum of contiguous [S,K,H]: identity pos, unit score, no shared
        posi = torch.arange(S * K2, device=dev, dtype=torch.int32).view(S, K2)
        one = torch.ones(S, K2, device=dev)
        nb_b = (S * K2 * H2 + S * H2) * 2
        run(
            "reduce",
            case,
            "hpc reduce (identity pos, score=1, no shared)",
            lambda: torch.ops.hpc.reduce(x, posi, one, None),
            nb_b,
            "plain sum semantics, apples-to-apples with moe_sum/flydsl",
        )
        xs = x.view(S, K2, H2)
        out_a = torch.empty(S, H2, device=dev, dtype=BF)
        out_f = torch.empty(S, H2, device=dev, dtype=BF)
        note = (
            "K in {2,4,5}: real aiter kernel"
            if K2 in (2, 4, 5)
            else "K=8: aiter falls back to torch.sum"
        )
        run("reduce", case, "aiter moe_sum", lambda: moe_sum(xs, out_a), nb_b, note)
        run(
            "reduce",
            case,
            "flydsl compile_moe_reduction",
            fly_reduce(xs, out_f, K2, H2),
            nb_b,
            "plain sum of [S,K,H]",
        )
        if S == 64 or (S == 4096 and K2 == 4):
            r = xs.float().sum(1)
            o_h = torch.ops.hpc.reduce(x, posi, one, None)
            moe_sum(xs, out_a)
            fly_reduce(xs, out_f, K2, H2)()
            torch.cuda.synchronize()
            log(
                f"  AGREE reduce {case}: hpc {maxdiff(o_h, r):.3g} aiter {maxdiff(out_a, r):.3g} flydsl {maxdiff(out_f, r):.3g} (vs fp32 ref sum; bf16 rounding ~0.03)"
            )
log("DONE")
