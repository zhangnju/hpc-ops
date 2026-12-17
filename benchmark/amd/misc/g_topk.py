from lib import *

benchenv.need_aiter()
import hpc, aiter
from aiter.ops.topk_select import topk_select
from aiter.ops.topk import top_k_per_row_prefill

wait_idle(tries=30)
log("hpc topk workspace fn:", hpc.topk_workspace_size(64, 32768))
CASES = [
    (64, 16384, 512),
    (64, 32768, 512),
    (64, 32768, 2048),
    (64, 65536, 2048),
    (64, 131072, 512),
    (64, 131072, 2048),
    (1024, 32768, 2048),
    (1024, 131072, 2048),
    (8, 131072, 2048),
]
for M, N, K in CASES:
    lg = torch.randn(M, N, device=dev)
    ke = torch.full((M,), N, dtype=torch.int32, device=dev)
    out = torch.full((M, K), -1, dtype=torch.int32, device=dev)
    nv = torch.tensor([M], dtype=torch.int32, device=dev)
    cb, wb = hpc.topk_workspace_size(M, N)
    c = torch.zeros(cb, dtype=torch.uint8, device=dev)
    w = torch.zeros(wb, dtype=torch.uint8, device=dev)
    case = f"M={M} N={N} k={K}"
    nb = M * N * 4 + M * K * 4
    run(
        "topk",
        case,
        "hpc topk (workspace)",
        lambda: hpc.topk(lg, ke, out, nv, K, counters=c, workspace=w),
        nb,
        "fp32 rows, exact, unordered idx; bytes = logits read once + idx write",
    )
    run(
        "topk",
        case,
        "hpc topk (no workspace arg)",
        lambda: hpc.topk(lg, ke, out, nv, K),
        nb,
        "default workspace path",
    )
    run(
        "topk",
        case,
        "aiter topk_select",
        lambda: topk_select(lg, K),
        nb,
        "aiter dispatcher, indices only, full-width rows",
    )
    rs = torch.zeros(M, dtype=torch.int32, device=dev)
    re_ = ke.clone()
    oi = torch.empty(M, K, dtype=torch.int32, device=dev)
    run(
        "topk",
        case,
        "aiter top_k_per_row_prefill",
        lambda: top_k_per_row_prefill(lg, rs, re_, oi, None, M, lg.stride(0), lg.stride(1), K),
        nb,
        "direct entry (workspace cached internally)",
    )
    run(
        "topk",
        case,
        "torch.topk (sorted=False)",
        lambda: torch.topk(lg, K, dim=-1, sorted=False),
        nb,
        "values+indices produced; ref only",
    )
    if (M, N, K) in ((64, 32768, 2048), (64, 131072, 512), (1024, 32768, 2048)):
        hpc.topk(lg, ke, out, nv, K, counters=c, workspace=w)
        _, ia = topk_select(lg, K)[0], topk_select(lg, K)[1]
        top_k_per_row_prefill(lg, rs, re_, oi, None, M, lg.stride(0), lg.stride(1), K)
        ref = torch.topk(lg, K, dim=-1).indices

        def setmatch(a, b):
            sa = torch.sort(a.long(), dim=1).values
            sb = torch.sort(b.long(), dim=1).values
            return float((sa == sb).all(1).float().mean())

        log(
            f"  AGREE topk {case}: row-set equality vs torch.topk: hpc {setmatch(out[:, :K], ref):.3f} aiter topk_select {setmatch(ia, ref):.3f} aiter per_row {setmatch(oi, ref):.3f}"
        )
    del lg
log("DONE")
