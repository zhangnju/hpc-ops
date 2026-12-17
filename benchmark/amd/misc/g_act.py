from lib import *

benchenv.need_aiter()
import hpc, aiter
import torch.nn.functional as F
from aiter.utility import dtypes as adt

wait_idle(tries=30)
A8 = adt.fp8
log("aiter fp8:", A8)


def deq_ref(gu):
    d = gu.shape[1] // 2
    return (F.silu(gu[:, :d].float()).to(BF) * gu[:, d:]).float()


# ---- act_mul_and_quant (static per-tensor scale) ----
for rows, inter in ((1, 4608), (64, 4608), (4096, 4608), (32768, 4608)):
    gu = torch.randn(rows, 2 * inter, device=dev, dtype=BF)
    sc = torch.tensor([1.5], device=dev)
    isc = (1.0 / sc).contiguous()
    case = f"rows={rows} inter={inter}"
    nb = rows * 2 * inter * 2 + rows * inter
    out_h = torch.empty(rows, inter, dtype=FP8, device=dev)
    out_a = torch.empty(rows, inter, dtype=A8, device=dev)
    run(
        "act_mul_and_quant",
        case,
        "hpc act_mul_and_quant",
        lambda: hpc.act_mul_and_quant(gu, sc, True, out_h),
        nb,
        "bf16 in, fp8 out, out = silu*up*scale",
    )
    run(
        "act_mul_and_quant",
        case,
        "aiter scaled_silu_and_mul",
        lambda: aiter.scaled_silu_and_mul(out_a, gu, isc),
        nb,
        "scale arg = 1/scale (aiter divides)",
    )
    gs = torch.empty(rows, inter // 128, dtype=torch.float32, device=dev)
    nb2 = nb + rows * (inter // 128) * 4
    run(
        "act_mul_and_quant",
        case,
        "aiter silu_and_mul_quant (per-128 dyn)",
        lambda: aiter.silu_and_mul_quant(out_a, gu, gs, 128, 0.0),
        nb2,
        "dynamic per-group scales (different quant convention, ref only)",
    )
    if rows == 64:
        hpc.act_mul_and_quant(gu, sc, True, out_h)
        aiter.scaled_silu_and_mul(out_a, gu, isc)
        r = deq_ref(gu) * 1.5
        log(
            f"  AGREE act rows=64: hpc-vs-ref {maxdiff(out_h.float(), r):.3g}  aiter-vs-ref {maxdiff(out_a.float(), r):.3g}  hpc-vs-aiter {maxdiff(out_h.float(), out_a.float()):.3g} mismatch-frac {(out_h.float()!=out_a.float()).float().mean():.4f}"
        )

# ---- masked variants ----
for E, cap, inter in ((32, 336, 2048), (128, 128, 2048), (32, 1024, 4096)):
    torch.manual_seed(1234 + E)  # deterministic per-expert counts so passes can be merged
    R = E * cap
    gu = torch.randn(R, 2 * inter, device=dev, dtype=BF)
    sc = torch.tensor([1.5], device=dev)
    isc = (1.0 / sc).contiguous()
    out = torch.zeros(R, inter, dtype=FP8, device=dev)
    osc = torch.zeros(R, inter // 128, device=dev)
    out_a = torch.empty(R, inter, dtype=A8, device=dev)
    gs = torch.empty(R, inter // 128, dtype=torch.float32, device=dev)
    for tag, npe in (
        ("partial", torch.randint(cap // 4, cap, (E,), dtype=torch.int32, device=dev)),
        ("full", torch.full((E,), cap, dtype=torch.int32, device=dev)),
    ):
        valid = int(npe.sum())
        case = f"E={E} cap={cap} inter={inter} valid={valid} ({tag})"
        nb1 = valid * (2 * inter * 2 + inter)
        nb2 = nb1 + valid * (inter // 128) * 4
        run(
            "masked_act_mul_and_quant",
            case,
            "hpc masked_act_mul_and_quant",
            lambda: hpc.masked_act_mul_and_quant(gu, sc, npe, output=out),
            nb1,
            "bytes=valid rows only",
        )
        run(
            "masked_act_mul_and_blockwise_quant",
            case,
            "hpc masked_act_mul_and_blockwise_quant",
            lambda: hpc.masked_act_mul_and_blockwise_quant(gu, npe, output=out, output_scale=osc),
            nb2,
            "bytes=valid rows only",
        )
        if tag == "full":
            # aiter has no masked variant: dense kernel over all E*cap rows (== valid rows here)
            run(
                "masked_act_mul_and_quant",
                case,
                "aiter scaled_silu_and_mul (dense)",
                lambda: aiter.scaled_silu_and_mul(out_a, gu, isc),
                nb1,
                "dense, no mask support",
            )
            run(
                "masked_act_mul_and_blockwise_quant",
                case,
                "aiter silu_and_mul_quant gs=128 (dense)",
                lambda: aiter.silu_and_mul_quant(out_a, gu, gs, 128, 0.0),
                nb2,
                "dense, no mask support; dyn fp32 scale per 128",
            )
            if E == 128:
                hpc.masked_act_mul_and_blockwise_quant(gu, npe, output=out, output_scale=osc)
                aiter.silu_and_mul_quant(out_a, gu, gs, 128, 0.0)
                r = deq_ref(gu)
                dq = lambda o, s: (o.float().view(R, inter // 128, 128) * s.view(R, -1, 1)).view(
                    R, inter
                )
                log(
                    f"  AGREE blockwise: hpc dequant-vs-ref {maxdiff(dq(out, osc), r):.3g} aiter {maxdiff(dq(out_a, gs), r):.3g}; scale max diff hpc-vs-aiter {maxdiff(osc, gs):.3g}"
                )
        else:
            # aiter on padded rows (what a consumer without mask support must process)
            run(
                "masked_act_mul_and_quant",
                case,
                "aiter scaled_silu_and_mul (all padded rows)",
                lambda: aiter.scaled_silu_and_mul(out_a, gu, isc),
                R * (2 * inter * 2 + inter),
                "processes padded rows too; bytes=all rows",
            )

# ---- scaled_fp8_quant ----
for rows, H in ((1, 7168), (64, 7168), (4096, 7168), (16384, 4096), (65536, 7168)):
    x = torch.randn(rows, H, device=dev, dtype=BF)
    sc = torch.tensor([0.5], device=dev)
    case = f"rows={rows} H={H}"
    nb = rows * H * 3
    oh = torch.empty(rows, H, dtype=FP8, device=dev)
    oa = torch.empty(rows, H, dtype=A8, device=dev)
    run(
        "scaled_fp8_quant",
        case,
        "hpc scaled_fp8_quant",
        lambda: hpc.scaled_fp8_quant(x, sc, oh),
        nb,
        "static per-tensor, y=x/scale",
    )
    run(
        "scaled_fp8_quant",
        case,
        "aiter static_per_tensor_quant",
        lambda: aiter.static_per_tensor_quant(oa, x, sc),
        nb,
        "static per-tensor, y=x/scale",
    )
    s1 = torch.empty(1, dtype=torch.float32, device=dev)
    run(
        "scaled_fp8_quant",
        case,
        "aiter dynamic_per_tensor_quant",
        lambda: aiter.dynamic_per_tensor_quant(oa, x, s1),
        nb + rows * H * 2,
        "computes absmax then quant (2 passes; ref only)",
    )
    if rows == 64:
        hpc.scaled_fp8_quant(x, sc, oh)
        aiter.static_per_tensor_quant(oa, x, sc)
        log(
            f"  AGREE sq: hpc-vs-aiter bitwise-equal frac {(oh.view(torch.uint8)==oa.view(torch.uint8)).float().mean():.5f}"
        )
log("DONE")
