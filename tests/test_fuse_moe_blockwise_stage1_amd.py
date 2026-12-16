import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc  # noqa: F401  (loads the backend)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip), reason="ROCm backend only"
)

FP8 = torch.float8_e4m3fn


def _reference_stage1(x, x_scale, w, ws, tokens, seqlens, cu):
    """Torch reference: gather + blockwise-scaled gate/up GEMM (fp32) -> bf16 -> SwiGLU -> per-128 fp8."""
    groups, width, k = w.shape
    inter = width // 2
    rows = int(cu[groups].item())
    xd = x.float() * x_scale.repeat_interleave(128, 1)
    out_q = torch.zeros(rows, inter, dtype=torch.float32, device=x.device)
    out_s = torch.zeros(rows, inter // 128, dtype=torch.float32, device=x.device)
    for g in range(groups):
        lo, hi = int(cu[g].item()), int(cu[g].item() + seqlens[g].item())
        if hi == lo:
            continue
        wd = w[g].float() * ws[g][:, : k // 128].repeat_interleave(128, 0).repeat_interleave(128, 1)
        gu = (xd[tokens[lo:hi].long()] @ wd.t()).to(torch.bfloat16).float()
        gate, up = gu.chunk(2, 1)
        value = gate / (1 + (-gate).exp()) * up
        blocks = value.view(hi - lo, inter // 128, 128)
        scale = blocks.abs().amax(2) / 448.0
        q = (blocks / (scale[..., None] + 1e-8)).to(FP8).float()
        out_q[lo:hi] = (q * scale[..., None]).view(hi - lo, inter)
        out_s[lo:hi] = scale
    return out_q, out_s


@pytest.mark.parametrize(
    "tokens,topk,num_expert,total_experts,rank,hidden,inter,signed",
    [
        (24, 8, 32, 32, 0, 1024, 512, False),  # tiny groups: BM=16
        (300, 8, 32, 32, 0, 1024, 512, False),  # BM=64 / 128 depending on the average
        (512, 8, 8, 64, 3, 2048, 1024, True),  # other ranks' pairs sort last; signed scales
        (96, 4, 16, 16, 0, 512, 256, True),  # a narrow output (two 128-blocks)
        (1500, 8, 8, 8, 0, 1024, 256, False),  # large groups: BM=128, 8 warps
    ],
)
def test_stage1_blockwise_matches_reference(
    tokens, topk, num_expert, total_experts, rank, hidden, inter, signed
):
    from hpc._amd.fuse_moe import gather
    from hpc._amd.fuse_moe.stage1_blockwise import stage1_blockwise_async

    torch.manual_seed(7)
    ids = torch.randint(0, total_experts, (tokens, topk), dtype=torch.int32, device="cuda")
    x = (torch.randn(tokens, hidden, device="cuda") / 10).to(FP8)
    scale = (
        (lambda *s: torch.randn(*s, device="cuda") * 0.02)
        if signed
        else (lambda *s: torch.rand(*s, device="cuda") * 0.02 + 0.01)
    )
    x_scale = scale(tokens, hidden // 128)
    w = torch.randn(num_expert, 2 * inter, hidden, device="cuda").to(FP8)
    pad = (hidden // 128 + 3) // 4 * 4
    ws = scale(num_expert, 2 * inter // 128, pad)
    _, seqlens, cu, _, src = gather.route_tokens_rows(ids, num_expert, rank)
    rows = tokens * topk
    out = torch.zeros(rows, inter, dtype=FP8, device="cuda")
    out_scale = torch.zeros(rows, inter // 128, dtype=torch.float32, device="cuda")
    avg = max(1, rows // total_experts)
    stage1_blockwise_async(x, x_scale, w, ws, seqlens, cu, src, out, out_scale, avg)
    valid = int(cu[num_expert].item())
    assert valid > 0
    ref_q, ref_s = _reference_stage1(x, x_scale, w, ws, src, seqlens, cu)
    got = out[:valid].float() * out_scale[:valid][:, :, None].repeat_interleave(128, 2).view(
        valid, inter
    )
    # fp8 rounding of a value that sits on a rounding boundary can flip one step, so compare as a whole.
    rel = ((got - ref_q).norm() / ref_q.norm()).item()
    assert rel < 0.02, rel
    assert torch.allclose(out_scale[:valid], ref_s, rtol=0.03, atol=1e-6)
    # Rows past the routed ones are left untouched.
    assert not out[valid:].view(torch.uint8).any()
    assert not out_scale[valid:].any()


def test_blockwise_moe_end_to_end_matches_unfused_path(monkeypatch):
    """hpc.fuse_moe_blockwise_fp8 with the fused stage 1 equals the unfused composition."""
    from hpc._amd.fuse_moe import fuse_moe

    torch.manual_seed(3)
    tokens, topk, experts, hidden, inter = 200, 8, 16, 1024, 512
    ids = torch.stack([torch.randperm(experts, device="cuda")[:topk] for _ in range(tokens)]).to(
        torch.int32
    )
    args = dict(
        x=(torch.randn(tokens, hidden, device="cuda") / 10).to(FP8),
        x_scale=torch.rand(tokens, hidden // 128, device="cuda") * 0.02 + 0.01,
        gate_up_weight=torch.randn(experts, 2 * inter, hidden, device="cuda").to(FP8),
        gate_up_weight_scale=torch.rand(experts, 2 * inter // 128, 8, device="cuda") * 0.02 + 0.01,
        down_weight=torch.randn(experts, hidden, inter, device="cuda").to(FP8),
        down_weight_scale=torch.rand(experts, hidden // 128, 4, device="cuda") * 0.02 + 0.01,
        topk_ids=ids,
        topk_scale=torch.softmax(torch.randn(tokens, topk, device="cuda"), 1),
    )
    fused = hpc.fuse_moe_blockwise_fp8(**args, rank_ep=0, num_expert_total=experts)
    monkeypatch.setattr(fuse_moe, "_FUSE_STAGE1", False)
    unfused = hpc.fuse_moe_blockwise_fp8(**args, rank_ep=0, num_expert_total=experts)
    rel = ((fused.float() - unfused.float()).norm() / unfused.float().norm()).item()
    assert rel < 5e-3, rel
