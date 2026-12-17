from lib import *

benchenv.need_aiter()
import hpc, aiter
from aiter.ops.sample import greedy_sample, random_sample, random_sample_outer_exponential
from hpc.sampler import SoftmaxPolicy

wait_idle(tries=30)
V = 120832
for B in (1, 8, 64, 256):
    for dt in (torch.float32, BF):
        lg = torch.randn(B, V, device=dev).to(dt)
        esz = lg.element_size()
        nb = B * V * esz
        case = f"B={B} V={V} {str(dt).split('.')[-1]}"
        run(
            "fused_sampler",
            case,
            "hpc fused_sampler temp-only (in-kernel RNG, full-vocab gumbel-max)",
            lambda: hpc.fused_sampler(lg, temperature=0.8, seed=1),
            nb,
            "temperature + Gumbel + argmax over full V",
        )
        out = torch.empty(B, dtype=torch.int32, device=dev)
        temps = torch.full((B,), 0.8, device=dev, dtype=torch.float32)
        try:
            run(
                "fused_sampler",
                case,
                "aiter random_sample (in-kernel philox, temp)",
                lambda: random_sample(out, lg, temps),
                nb,
                "temperature + exponential noise + argmax (same sub-path; RNG differs)",
            )
        except Exception as e:
            log("aiter random_sample failed", e)
        run(
            "fused_sampler",
            case,
            "aiter greedy_sample (argmax floor)",
            lambda: greedy_sample(out, lg),
            nb,
            "no RNG/temperature: lower bound for a V-wide read+argmax",
        )
    lg = torch.randn(B, V, device=dev)
    case = f"B={B} V={V} float32"
    topk = torch.full((B,), 20, dtype=torch.int32, device=dev)
    run(
        "fused_sampler",
        case,
        "hpc fused_sampler topk20 (max_topk=32)",
        lambda: hpc.fused_sampler(lg, topk=20, max_topk=32, seed=1),
        B * V * 4,
        "topk-then-gumbel on logits",
    )
    topp = torch.full((B,), 0.9, device=dev)
    run(
        "fused_sampler",
        case,
        "hpc fused_sampler topk20+topp0.9 AFTER_TOPK",
        lambda: hpc.fused_sampler(
            lg, softmax_policy=SoftmaxPolicy.AFTER_TOPK, topk=topk, topp=topp, max_topk=32, seed=1
        ),
        B * V * 4,
        "",
    )
    # aiter pipeline: softmax(logits/T) then top_k_top_p_sampling_from_probs
    try:
        from aiter.ops.sampling import top_k_top_p_sampling_from_probs

        def pipe():
            p = torch.softmax(lg / 0.8, dim=-1)
            return top_k_top_p_sampling_from_probs(p, None, topk, 20, topp, 0.9)

        pipe()
        run(
            "fused_sampler",
            case,
            "torch.softmax + aiter top_k_top_p_sampling_from_probs",
            pipe,
            B * V * 4 * 3,
            "pipeline analog (softmax materialised; conventions differ: probs in, no penalty)",
        )
    except Exception as e:
        log("aiter top_k_top_p failed:", type(e).__name__, str(e)[:200])
# statistical agreement of the temperature path (RNG differs, so compare sampled frequencies to softmax)
B = 256
lgS = torch.full((B, V), -30.0, device=dev)
vals = torch.tensor([2.0, 1.0, 0.0, -1.0], device=dev)
lgS[:, :4] = vals
p = torch.softmax(vals / 0.8, 0)
ch = torch.zeros(4, device=dev)
ca = torch.zeros(4, device=dev)
temps = torch.full((B,), 0.8, device=dev)
out = torch.empty(B, dtype=torch.int32, device=dev)
for it in range(40):
    t = hpc.fused_sampler(lgS, temperature=0.8, seed=100 + it).flatten()
    ch += torch.bincount(t.long().clamp(max=3), minlength=4).float()
    random_sample(out, lgS, temps)
    ca += torch.bincount(out.long().clamp(max=3), minlength=4).float()
log(
    f"  AGREE sampler freq: expected {p.tolist()} hpc {(ch/ch.sum()).tolist()} aiter {(ca/ca.sum()).tolist()}"
)
log("DONE")
