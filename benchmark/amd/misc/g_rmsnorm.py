from lib import *

benchenv.need_aiter()
benchenv.need_flydsl()
import hpc
import aiter
from aiter.ops.rmsnorm import rmsnorm2d_fwd_opus, rmsnorm2d_fwd_with_dynamicquant_opus
from kernels.norm.rmsnorm_kernel import rmsnorm_fwd as fly_rmsnorm_fwd
from aiter.utility import dtypes as dt

wait_idle(tries=30)
FP8A = dt.fp8
log("aiter fp8 dtype", FP8A)
for H in (4096, 5120, 7168):
    for T in (1, 64, 4096, 65536):
        x = torch.randn(T, H, dtype=BF, device=dev)
        w = torch.rand(H, dtype=BF, device=dev)
        sc1 = torch.tensor([2.5], device=dev)
        sc2 = torch.tensor([2.5, 5.0], device=dev)
        case = f"H={H} T={T}"
        n = T * H
        ws = n * 2 * 2  # in+out bf16 for ws estimate
        run(
            "rmsnorm",
            case,
            "hpc fused_rmsnorm_with_scale (static fp8 out)",
            lambda: hpc.normalization.fused_rmsnorm_with_scale(
                x, w, scale=sc1, eps=1e-6, is_moe=False
            ),
            n * 3,
            note="in bf16, out fp8 (static scale)",
        )
        run(
            "rmsnorm",
            case,
            "hpc fused_rmsnorm_with_scale is_moe (fp32+2xfp8)",
            lambda: hpc.normalization.fused_rmsnorm_with_scale(
                x, w, scale=sc2, eps=1e-6, is_moe=True
            ),
            n * (2 + 4 + 2),
            note="in bf16, out fp32+fp8+fp8",
        )
        run(
            "rmsnorm",
            case,
            "aiter rmsnorm2d_fwd_opus (bf16 out)",
            lambda: rmsnorm2d_fwd_opus(x, w, 1e-6),
            n * 4,
            note="out bf16, no quant: bytes in2+out2",
        )
        o8 = torch.empty(T, H, dtype=FP8A, device=dev)
        ys = torch.empty(T, 1, dtype=torch.float32, device=dev)
        run(
            "rmsnorm",
            case,
            "aiter rmsnorm2d_fwd_with_dynamicquant_opus",
            lambda: rmsnorm2d_fwd_with_dynamicquant_opus(o8, x, ys, w, 1e-6),
            n * 3 + T * 4,
            note="out fp8 + per-token dynamic scale (differs from hpc static)",
        )
        run(
            "rmsnorm",
            case,
            "flydsl rmsnorm_fwd (bf16 out)",
            lambda: fly_rmsnorm_fwd(x, w, 1e-6),
            n * 4,
            note="out bf16, no quant",
        )
        # agreement (once per H, small T)
        if T == 64:
            ref = (
                x.float()
                * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
                * w.float()
            )
            a = rmsnorm2d_fwd_opus(x, w, 1e-6)
            f, _ = fly_rmsnorm_fwd(x, w, 1e-6)
            h = hpc.normalization.fused_rmsnorm_with_scale(x, w, scale=sc1, eps=1e-6, is_moe=False)
            hm = hpc.normalization.fused_rmsnorm_with_scale(x, w, scale=sc2, eps=1e-6, is_moe=True)[
                0
            ]
            log(
                f"  AGREE H={H}: aiter-vs-ref {maxdiff(a,ref):.3g} fly-vs-ref {maxdiff(f,ref):.3g} hpc(fp32 out, moe)-vs-ref {maxdiff(hm,ref):.3g} hpc fp8*scale-vs-ref {maxdiff(h.float()*2.5,ref):.3g} (fp8 quant err expected)"
            )
            rq = ref / 2.5
            log(f"  AGREE aiter dynamicquant dequant err {maxdiff(o8.float()*ys, ref):.3g}")
