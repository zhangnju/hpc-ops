from lib import *

benchenv.need_aiter()
import hpc, aiter

wait_idle(tries=30)
mult = 4
for B, H in ((1, 4096), (128, 4096), (4096, 4096), (4096, 6144), (16384, 4096), (16384, 6144)):
    torch.manual_seed(13)
    x = torch.rand(B, mult, H, device=dev).to(BF)
    w8 = torch.rand(2 * mult, mult * H, device=dev) * 6e-3
    fn24 = torch.cat([w8, torch.rand(16, mult * H, device=dev) * 6e-3], 0).contiguous()
    fn4 = w8[:4].contiguous()
    hs = torch.rand(1, device=dev)
    hb4 = torch.rand(mult, device=dev)
    hs2 = torch.rand(2, device=dev)
    hb8 = torch.rand(8, device=dev)
    sc3 = torch.cat([hs2, torch.rand(1, device=dev)])
    base24 = torch.cat([hb8, torch.rand(16, device=dev)])
    case = f"B={B} hc=4 H={H}"
    wbytes = lambda n: n * mult * H * 4
    # ---- head ----
    nb = B * mult * H * 2 + B * H * 2 + wbytes(4)
    run(
        "fuse_ihc_head",
        case,
        "hpc fuse_ihc_head",
        lambda: hpc.fuse_ihc_head(x, fn4, hs, hb4, 1e-5, 1e-6),
        nb,
        "bytes = x in + y out + w(4 rows)",
    )
    sc3h = torch.cat([hs, torch.zeros(2, device=dev)])
    run(
        "fuse_ihc_head",
        case,
        "aiter mhc_pre (hc_head mode, sinkhorn_repeat=0)",
        lambda: aiter.mhc_pre(x, fn4, sc3h, hb4, 1e-5, 1e-6, 1e-6, 1.0, 0),
        nb,
        "same math as hpc head (sigmoid gating + weighted sum); allocs split-k scratch",
    )
    # ---- pre ----
    nb = B * mult * H * 2 + B * H * 2 + wbytes(8)
    run(
        "fuse_ihc_pre",
        case,
        "hpc fuse_ihc_pre",
        lambda: hpc.fuse_ihc_pre(x, w8, hs2, hb8, 1e-5, 1e-6, 2.0),
        nb,
        "bytes = x + y + w(8 rows); outputs y, H_post[8->4]",
    )
    run(
        "fuse_ihc_pre",
        case,
        "aiter mhc_pre (24 mixes, sinkhorn x20)",
        lambda: aiter.mhc_pre(x, fn24, sc3, base24, 1e-5, 1e-6, 1e-6, 2.0, 20),
        nb + wbytes(16),
        "NOT equal work: also computes 4x4 comb mix + Sinkhorn; bytes include 16 extra w rows",
    )
    # ---- post ----
    xa = torch.rand(B, H, device=dev).to(BF)
    res = torch.rand(B, mult, H, device=dev).to(BF)
    hpi = torch.rand(B, mult, device=dev)
    nb = (B * H + 2 * B * mult * H) * 2
    run(
        "fuse_ihc_post",
        case,
        "hpc fuse_ihc_post",
        lambda: hpc.fuse_ihc_post(xa, res, hpi),
        nb,
        "out = hp*x + res",
    )
    out_a = torch.empty(B, mult, H, device=dev, dtype=BF)
    plm = hpi.unsqueeze(-1).contiguous()
    comb = torch.eye(mult, device=dev).expand(B, mult, mult).contiguous()
    run(
        "fuse_ihc_post",
        case,
        "aiter mhc_post (comb=identity)",
        lambda: aiter.mhc_post(out_a, xa, res, plm, comb),
        nb,
        "out = post*x + comb@res (superset, identity comb here); same bytes",
    )
    # ---- post_pre ----
    w2 = w8
    nb = (B * H + 3 * B * mult * H + B * H) * 2 + wbytes(8)
    run(
        "fuse_ihc_post_pre",
        case,
        "hpc fuse_ihc_post_pre",
        lambda: hpc.fuse_ihc_post_pre(xa, res, hpi, w2, hs2, hb8, 1e-5, 1e-6, 2.0),
        nb,
        "post then pre, fused",
    )
    try:
        run(
            "fuse_ihc_post_pre",
            case,
            "aiter mhc_fused_post_pre (24 mixes, sinkhorn x20)",
            lambda: aiter.mhc_fused_post_pre(
                xa, res, plm, comb, fn24, sc3, base24, 1e-5, 1e-6, 1e-6, 2.0, 20
            ),
            nb + wbytes(16),
            "NOT equal work: + comb mix/sinkhorn, 16 extra w rows",
        )
    except Exception as e:
        log("aiter fused_post_pre failed", type(e).__name__, str(e)[:200])
    # ---- agreement (once, mid size) ----
    if (B, H) == (128, 4096):
        yh = hpc.fuse_ihc_head(x, fn4, hs, hb4, 1e-5, 1e-6)
        ya = aiter.mhc_pre(x, fn4, sc3h, hb4, 1e-5, 1e-6, 1e-6, 1.0, 0)[2]
        yp, hpost = hpc.fuse_ihc_pre(x, w8, hs2, hb8, 1e-5, 1e-6, 2.0)
        pm, cm, ly = aiter.mhc_pre(x, fn24, sc3, base24, 1e-5, 1e-6, 1e-6, 2.0, 20)
        aiter.mhc_post(out_a, xa, res, plm, comb)
        oh = hpc.fuse_ihc_post(xa, res, hpi)
        r = hpc.fuse_ihc_post_pre(xa, res, hpi, w2, hs2, hb8, 1e-5, 1e-6, 2.0)
        ra = aiter.mhc_fused_post_pre(
            xa, res, plm, comb, fn24, sc3, base24, 1e-5, 1e-6, 1e-6, 2.0, 20
        )
        torch.cuda.synchronize()
        log(
            f"  AGREE ihc {case}: head y hpc-vs-aiter {maxdiff(yh, ya):.3g} | pre y {maxdiff(yp, ly):.3g}, H_post {maxdiff(hpost.flatten(), pm.flatten()):.3g} (aiter post_mix lacks +eps) | post {maxdiff(oh, out_a):.3g} | post_pre y {maxdiff(r[0], ra[3]):.3g} z {maxdiff(r[1], ra[2]):.3g}"
        )
        log(
            f"  types: pre returns {[tuple(t.shape) for t in (yp, hpost)]}; post_pre returns {[tuple(t.shape) for t in r]}"
        )
log("DONE")
