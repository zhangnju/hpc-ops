"""STEM OAM preprocessing and block-logit GEMM against a torch implementation of the CUDA kernels' math."""

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc

FP8 = torch.float8_e4m3fn
BLOCK, STRIDE = 128, 16


def _cache(batch, kv_lens, hkv, block_size, mode, seed=0, layout="NHD"):
    torch.manual_seed(seed)
    blocks = [(n + block_size - 1) // block_size for n in kv_lens]
    pool = sum(blocks) + 3
    k8 = torch.randn((pool, block_size, hkv, 128), device="cuda").to(FP8)
    v8 = torch.randn((pool, block_size, hkv, 128), device="cuda").to(FP8)
    if layout == "HND":
        k8 = k8.transpose(1, 2).contiguous().transpose(1, 2)
        v8 = v8.transpose(1, 2).contiguous().transpose(1, 2)
    perm = torch.randperm(pool, device="cuda").to(torch.int32)
    table = torch.zeros((batch, max(blocks)), dtype=torch.int32, device="cuda")
    used = 0
    for i, n in enumerate(blocks):
        table[i, :n] = perm[used : used + n]
        used += n
    if mode == "tensor":
        kscale = torch.rand(1, device="cuda") + 0.5
        vscale = torch.rand(1, device="cuda") + 0.5
        k_tok = kscale.expand(pool, block_size, hkv).contiguous()
        v_head = vscale.expand(hkv)
    else:
        rows = block_size // 32
        raw = torch.rand((pool, rows, hkv, 32), device="cuda") + 0.5
        kscale = raw
        k_tok = raw.permute(0, 1, 3, 2).reshape(pool, block_size, hkv)
        vscale = torch.rand(hkv, device="cuda") + 0.5
        v_head = vscale
    return (
        k8,
        v8,
        kscale,
        vscale,
        k_tok,
        v_head,
        table,
        torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
    )


def ref_prep_kv(k8, v8, k_tok, v_head, table, kv_lens, lambda_mag):
    batch, hkv = len(kv_lens), k8.shape[2]
    bs = k8.shape[1]
    nb_max = (max(kv_lens) + BLOCK - 1) // BLOCK
    kflat = torch.zeros((batch, hkv, nb_max, STRIDE * 128), device="cuda")
    vbias = torch.zeros((batch, hkv, nb_max), device="cuda")
    for b, n in enumerate(kv_lens):
        pages = table[b, : (n + bs - 1) // bs].long()
        k = (k8[pages].float() * k_tok[pages].unsqueeze(-1)).reshape(-1, hkv, 128)[:n]
        v = (v8[pages].float() * v_head.view(1, 1, hkv, 1)).reshape(-1, hkv, 128)[:n]
        nb = (n + BLOCK - 1) // BLOCK
        pad = nb * BLOCK - n
        k = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, pad))  # zeros past the end
        v = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, pad))
        for h in range(hkv):
            groups = (
                k[:, h].reshape(nb, BLOCK // STRIDE, STRIDE, 128).sum(1)
            )  # [nb, 16, 128] over row = g + 16 s
            kflat[b, h, :nb] = groups.flip(1).reshape(nb, -1)  # reversed group order
            down = v[:, h].norm(dim=-1).reshape(-1, STRIDE).max(1).values  # [nb * 8]
            logs = torch.log(down + 1e-6)
            mean = logs.mean()
            std = logs.std() if len(logs) > 1 else torch.zeros((), device="cuda")
            normed = (logs - mean) / (std + 1e-6)
            vbias[b, h, :nb] = (lambda_mag * torch.relu(normed)).reshape(nb, -1).mean(1)
    return kflat, vbias


def ref_logits(qflat, kflat, vbias, q_lens, kv_lens, causal):
    batch, hq, qb, _ = qflat.shape
    hkv, kb = kflat.shape[1], kflat.shape[2]
    out = torch.full((batch, hq, qb, kb), float("-inf"), device="cuda")
    for b in range(batch):
        nq, nk = (q_lens[b] + BLOCK - 1) // BLOCK, (kv_lens[b] + BLOCK - 1) // BLOCK
        offset = (kv_lens[b] - q_lens[b] + BLOCK - 1) // BLOCK
        for h in range(hq):
            g = h // (hq // hkv)
            val = (
                qflat[b, h, :nq].float() @ kflat[b, g, :nk].float().t() / 64
                + vbias[b, g, :nk][None, :]
            )
            if causal:
                allowed = (
                    torch.arange(nq, device="cuda")[:, None] + offset
                    >= torch.arange(nk, device="cuda")[None, :]
                )
                val = val.masked_fill(~allowed, float("-inf"))
            out[b, h, :nq, :nk] = val
    return out


@pytest.mark.parametrize("mode", ["tensor", "token"])
@pytest.mark.parametrize("block_size", [32, 64])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("kv_lens", [[300], [1, 127, 128, 129], [1000, 17, 512]])
def test_prep_paged_kv_matches_reference(mode, block_size, layout, kv_lens):
    hkv = 2
    k8, v8, kscale, vscale, k_tok, v_head, table, kv = _cache(
        len(kv_lens), kv_lens, hkv, block_size, mode, layout=layout
    )
    quant = (
        hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR
        if mode == "tensor"
        else hpc.QuantType.QPERTOKEN_PERHEAD_KPERTOKEN_PERHEAD_VPERHEAD
    )
    ks_arg = (
        kscale.view(FP8) if mode == "token" and block_size == 64 else kscale
    )  # byte view or plain fp32
    kflat, vbias = hpc.stem_oam_prep_paged_kv(
        k8, v8, ks_arg, vscale, table, kv, 0.3, 128, 16, quant
    )
    want_k, want_b = ref_prep_kv(k8, v8, k_tok, v_head, table, kv_lens, 0.3)
    assert (
        kflat.shape == want_k.shape
        and kflat.dtype == torch.bfloat16
        and vbias.dtype == torch.float32
    )
    for b, n in enumerate(kv_lens):
        nb = (n + BLOCK - 1) // BLOCK
        assert torch.allclose(kflat[b, :, :nb].float(), want_k[b, :, :nb], rtol=0.02, atol=0.05)
        assert torch.allclose(vbias[b, :, :nb], want_b[b, :, :nb], rtol=0.02, atol=2e-3)


@pytest.mark.parametrize("q_lens", [[1], [128], [200, 129, 7], [1000]])
def test_prep_varlen_q_matches_reference(q_lens):
    torch.manual_seed(5)
    hq = 4
    total, pad = sum(q_lens), (max(q_lens) + 127) // 128 * 128
    q8 = torch.randn((total, hq, 128), device="cuda").to(FP8)
    qscale = torch.rand((len(q_lens), hq, pad), device="cuda") + 0.1
    lens = torch.tensor(q_lens, dtype=torch.int32, device="cuda")
    cu = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device="cuda"), lens.cumsum(0).to(torch.int32)]
    )
    qflat = hpc.stem_oam_prep_varlen_q(q8, qscale, lens, cu, 128, 16)
    nb_max = (max(q_lens) + 127) // 128
    assert qflat.shape == (len(q_lens), hq, nb_max, STRIDE * 128) and qflat.dtype == torch.bfloat16
    for b, n in enumerate(q_lens):
        nb = (n + 127) // 128
        rows = q8[int(cu[b]) : int(cu[b]) + n].float() * qscale[b, :, :n].t().unsqueeze(-1)
        rows = torch.nn.functional.pad(rows, (0, 0, 0, 0, 0, nb * 128 - n))
        want = (
            rows.permute(1, 0, 2).reshape(hq, nb, 8, 16, 128).sum(2).reshape(hq, nb, -1)
        )  # natural group order
        assert torch.allclose(qflat[b, :, :nb].float(), want, rtol=0.02, atol=0.05)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("hq,hkv", [(4, 1), (8, 2), (4, 4)])
@pytest.mark.parametrize(
    "q_lens,kv_lens", [([300], [300]), ([128, 40], [1000, 40]), ([1, 129, 256], [500, 129, 256])]
)
def test_oam_gemm_matches_reference_with_masks(causal, hq, hkv, q_lens, kv_lens):
    torch.manual_seed(2)
    b = len(q_lens)
    qb, kb = (max(q_lens) + 127) // 128, (max(kv_lens) + 127) // 128
    qflat = torch.randn((b, hq, qb, 2048), device="cuda").to(torch.bfloat16)
    kflat = torch.randn((b, hkv, kb, 2048), device="cuda").to(torch.bfloat16)
    vbias = torch.rand((b, hkv, kb), device="cuda")
    ql = torch.tensor(q_lens, dtype=torch.int32, device="cuda")
    kl = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    out = hpc.stem_oam_gemm(qflat, kflat, vbias, ql, kl, 128, 16, causal)
    want = ref_logits(qflat, kflat, vbias, q_lens, kv_lens, causal)
    assert out.shape == want.shape and out.dtype == torch.bfloat16
    assert torch.equal(torch.isinf(out.float()), torch.isinf(want))  # the same cells are masked
    finite = torch.isfinite(want)
    assert torch.allclose(out.float()[finite], want[finite], rtol=0.02, atol=0.2)


def test_stem_pipeline_end_to_end_with_tpd():
    kv_lens = [1500, 700]
    k8, v8, kscale, vscale, k_tok, v_head, table, kv = _cache(2, kv_lens, 2, 64, "tensor")
    q_lens = [1500, 700]
    q8 = torch.randn((sum(q_lens), 4, 128), device="cuda").to(FP8)
    qscale = torch.rand((2, 4, 1536), device="cuda") + 0.1
    ql = torch.tensor(q_lens, dtype=torch.int32, device="cuda")
    cu = torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), ql.cumsum(0).to(torch.int32)])
    kflat, vbias = hpc.stem_oam_prep_paged_kv(k8, v8, kscale, vscale, table, kv, 0.3, 128, 16)
    qflat = hpc.stem_oam_prep_varlen_q(q8, qscale, ql, cu, 128, 16)
    logits = hpc.stem_oam_gemm(qflat, kflat, vbias, ql, kv, 128, 16, True)
    mask = hpc.stem_tpd(logits, ql, kv, kv.clone(), 128)
    assert mask.shape == logits.shape and mask.dtype == torch.uint8
    assert mask.any() and not mask.all()


def test_stem_oam_rejects_bad_arguments():
    k8, v8, kscale, vscale, k_tok, v_head, table, kv = _cache(1, [300], 1, 64, "tensor")
    q = torch.randn((2, 4, 128), device="cuda").to(FP8)
    with pytest.raises(RuntimeError):
        hpc.stem_oam_prep_paged_kv(
            k8, v8, kscale, vscale, table, kv, 0.3, 64, 16
        )  # unsupported block size
    with pytest.raises(RuntimeError):
        hpc.stem_oam_prep_paged_kv(
            k8.to(torch.bfloat16), v8, kscale, vscale, table, kv, 0.3, 128, 16
        )
    with pytest.raises(RuntimeError):
        hpc.stem_oam_prep_paged_kv(k8, v8, kscale, vscale, table, kv.long(), 0.3, 128, 16)
    with pytest.raises(RuntimeError):
        hpc.stem_oam_prep_varlen_q(q, torch.ones((1, 4, 128), device="cuda"), kv[:0], kv, 128, 16)
    with pytest.raises(RuntimeError):
        hpc.stem_oam_gemm(
            torch.zeros((1, 4, 1, 1024), device="cuda").to(torch.bfloat16),
            torch.zeros((1, 1, 1, 1024), device="cuda").to(torch.bfloat16),
            torch.zeros((1, 1, 1), device="cuda"),
            kv,
            kv,
            128,
            16,
            True,
        )
