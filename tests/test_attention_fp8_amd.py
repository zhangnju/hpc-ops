"""FP8 attention against a dequantised fp32 reference (the FP8 P @ V product adds a few % error)."""

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch
import torch.nn.functional as F

import hpc

FP8 = torch.float8_e4m3fn
PER_TOKEN = hpc.QuantType.QPERTOKEN_PERHEAD_KPERTOKEN_PERHEAD_VPERHEAD
PER_TENSOR = hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR


def _make(q_lens, kv_lens, hq, hkv, dim, block_size, mode, layout="NHD", seed=4):
    torch.manual_seed(seed)
    b = len(q_lens)
    pad = (max(q_lens) + 127) // 128 * 128
    q8 = (torch.randn((sum(q_lens), hq, dim), device="cuda") / math.sqrt(dim)).to(FP8)
    qscale = torch.rand((b, hq, pad), device="cuda") / 5 + 0.05
    blocks = [(n + block_size - 1) // block_size for n in kv_lens]
    pool = sum(blocks) + 4
    k8 = (torch.randn((pool, block_size, hkv, dim), device="cuda") / 2).to(FP8)
    v8 = torch.randn((pool, block_size, hkv, dim), device="cuda").to(FP8)
    if layout == "HND":
        k8 = k8.transpose(1, 2).contiguous().transpose(1, 2)
        v8 = v8.transpose(1, 2).contiguous().transpose(1, 2)
    if mode == "tensor":
        kscale = torch.rand(1, device="cuda") * 2 + 0.5
        vscale = torch.rand(1, device="cuda") + 0.5
        k_tok = kscale.expand(pool, block_size, hkv)  # [pool, BS, hkv]
        v_head = vscale.expand(hkv)
    else:
        k_tok_raw = torch.rand((pool, block_size // 32, hkv, 32), device="cuda") + 0.5
        kscale = k_tok_raw.view(FP8) if seed % 2 else k_tok_raw  # fp8 byte view or plain fp32
        vscale = torch.rand(hkv, device="cuda") + 0.5
        k_tok = k_tok_raw.permute(0, 1, 3, 2).reshape(pool, block_size, hkv)
        v_head = vscale
    perm = torch.randperm(pool, device="cuda").to(torch.int32)
    table = torch.zeros((b, max(blocks)), dtype=torch.int32, device="cuda")
    used = 0
    for i, n in enumerate(blocks):
        table[i, :n] = perm[used : used + n]
        used += n
    cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device="cuda")
    kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    ref = torch.zeros((sum(q_lens), hq, dim), device="cuda")
    row = 0
    for i, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        pages = table[i, : blocks[i]].long()
        k = (k8[pages].float() * k_tok[pages].unsqueeze(-1)).reshape(-1, hkv, dim)[:kl]
        v = (v8[pages].float() * v_head.view(1, 1, hkv, 1)).reshape(-1, hkv, dim)[:kl]
        k = k.transpose(0, 1).repeat_interleave(hq // hkv, 0)
        v = v.transpose(0, 1).repeat_interleave(hq // hkv, 0)
        qi = (q8[row : row + ql].float() * qscale[i, :, :ql].t().unsqueeze(-1)).transpose(0, 1)
        s = qi @ k.transpose(1, 2) / math.sqrt(dim)
        mask = (
            torch.arange(kl, device="cuda")[None, :]
            > (kl - ql + torch.arange(ql, device="cuda"))[:, None]
        )
        ref[row : row + ql] = (F.softmax(s.masked_fill(mask, float("-inf")), -1) @ v).transpose(
            0, 1
        )
        row += ql
    return q8, k8, v8, qscale, kscale, vscale, cu, table, kv, max(q_lens), ref


def _close(out, ref):
    err = (out.float() - ref).abs()
    assert err.max() < 0.08 * ref.abs().max() + 0.02, float(err.max())
    assert err.mean() < 0.01 * ref.abs().mean() + 0.002


@pytest.mark.parametrize("mode", ["tensor", "token"])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [([1], [1]), ([100, 7], [300, 7]), ([64, 130, 1], [64, 1000, 129]), ([512], [512])],
)
def test_fp8_prefill_modes_layouts_and_lengths(mode, layout, block_size, q_lens, kv_lens):
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, ref = _make(
        q_lens, kv_lens, 8, 2, 128, block_size, mode, layout
    )
    qt = PER_TENSOR if mode == "tensor" else PER_TOKEN
    out = hpc.attention_with_kvcache_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=qt
    )
    assert out.dtype == torch.bfloat16 and out.shape == ref.shape
    _close(out, ref)


@pytest.mark.parametrize("hq,hkv", [(1, 1), (4, 1), (16, 2), (32, 4)])
@pytest.mark.parametrize("mode", ["tensor", "token"])
def test_fp8_prefill_gqa_ratios(hq, hkv, mode):
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, ref = _make(
        [200, 33], [700, 33], hq, hkv, 128, 64, mode
    )
    qt = PER_TENSOR if mode == "tensor" else PER_TOKEN
    _close(
        hpc.attention_with_kvcache_prefill_fp8(
            q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=qt
        ),
        ref,
    )


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_fp8_prefill_head_dims(dim):
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, ref = _make(
        [50, 20], [200, 20], 4, 1, dim, 64, "tensor"
    )
    _close(
        hpc.attention_with_kvcache_prefill_fp8(
            q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=PER_TENSOR
        ),
        ref,
    )


def test_fp8_prefill_ignores_stale_cache_beyond_kv_len_and_fills_output_buffer():
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, ref = _make([20], [50], 4, 1, 128, 64, "tensor")
    out = hpc.attention_with_kvcache_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=PER_TENSOR
    )
    page = int(table[0, 0])
    k2, v2 = k8.clone(), v8.clone()
    k2[page, 50:] = torch.tensor(400.0).to(FP8)
    v2[page, 50:] = torch.tensor(400.0).to(FP8)
    buf = torch.zeros_like(out)
    again = hpc.attention_with_kvcache_prefill_fp8(
        q8, k2, v2, qs, ks, vs, cu, table, kv, mq, quant_type=PER_TENSOR, output=buf
    )
    assert again.data_ptr() == buf.data_ptr() and torch.equal(out, buf)


def test_fp8_prefill_rejects_bad_arguments():
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, ref = _make([8], [8], 4, 1, 128, 64, "tensor")
    call = lambda **kw: hpc.attention_with_kvcache_prefill_fp8(  # noqa: E731
        kw.get("q", q8),
        kw.get("k", k8),
        kw.get("v", v8),
        kw.get("qs", qs),
        kw.get("ks", ks),
        kw.get("vs", vs),
        cu,
        table,
        kv,
        kw.get("mq", mq),
        quant_type=kw.get("qt", PER_TENSOR),
    )
    call()
    with pytest.raises(RuntimeError):
        call(q=q8.to(torch.bfloat16))
    with pytest.raises(RuntimeError):
        call(k=k8.to(torch.bfloat16))
    with pytest.raises(RuntimeError):
        call(ks=torch.ones(2, device="cuda"))
    with pytest.raises(RuntimeError):
        call(qs=qs[:, :, :4].contiguous())  # fewer scale columns than max_seqlens_q
    with pytest.raises(RuntimeError):
        call(qt=hpc.QuantType.QPERTENSOR_KPERTENSOR_VPERTENSOR)
    with pytest.raises(RuntimeError):
        call(qt=PER_TOKEN)  # per-token needs per-token k scales


def _decode_fp8_case(kv_before, ntok, hq, hkv, dim, block_size, mode, layout="NHD", seed=6):
    torch.manual_seed(seed)
    b = len(kv_before)
    totals = [n + ntok for n in kv_before]
    blocks = [(n + block_size - 1) // block_size for n in totals]
    pool = sum(blocks) + 3
    q8 = (torch.randn((b * ntok, hq, dim), device="cuda") / math.sqrt(dim)).to(FP8)
    qscale = torch.rand((b, hq), device="cuda") / 5 + 0.05
    k8 = (torch.randn((pool, block_size, hkv, dim), device="cuda") / 2).to(FP8)
    v8 = torch.randn((pool, block_size, hkv, dim), device="cuda").to(FP8)
    if layout == "HND":
        k8 = k8.transpose(1, 2).contiguous().transpose(1, 2)
        v8 = v8.transpose(1, 2).contiguous().transpose(1, 2)
    if mode == "tensor":
        kscale = torch.rand(1, device="cuda") * 2 + 0.5
        vscale = torch.rand(1, device="cuda") + 0.5
        k_tok = kscale.expand(pool, block_size, hkv)
        v_head = vscale.expand(hkv)
        quant = PER_TENSOR
    else:
        k_tok = torch.rand((pool, block_size, hkv), device="cuda") + 0.5  # fp32 per token and head
        rows = block_size * 4 // dim
        kscale = (
            k_tok.permute(0, 2, 1)
            .contiguous()
            .view(FP8)
            .reshape(pool, hkv, rows, dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        vscale = torch.rand(hkv, device="cuda") + 0.5
        v_head = vscale
        quant = PER_TOKEN
    perm = torch.randperm(pool, device="cuda").to(torch.int32)
    table = torch.zeros((b, max(blocks)), dtype=torch.int32, device="cuda")
    used = 0
    for i, n in enumerate(blocks):
        table[i, :n] = perm[used : used + n]
        used += n
    ref = torch.zeros((b * ntok, hq, dim), device="cuda")
    for i in range(b):
        pages = table[i, : blocks[i]].long()
        k = (k8[pages].float() * k_tok[pages].unsqueeze(-1)).reshape(-1, hkv, dim)[: totals[i]]
        v = (v8[pages].float() * v_head.view(1, 1, hkv, 1)).reshape(-1, hkv, dim)[: totals[i]]
        k = k.transpose(0, 1).repeat_interleave(hq // hkv, 0)
        v = v.transpose(0, 1).repeat_interleave(hq // hkv, 0)
        qi = (q8[i * ntok : (i + 1) * ntok].float() * qscale[i].view(1, hq, 1)).transpose(0, 1)
        s = qi @ k.transpose(1, 2) / math.sqrt(dim)
        mask = (
            torch.arange(totals[i], device="cuda")[None, :]
            > (kv_before[i] + torch.arange(ntok, device="cuda"))[:, None]
        )
        ref[i * ntok : (i + 1) * ntok] = (
            F.softmax(s.masked_fill(mask, float("-inf")), -1) @ v
        ).transpose(0, 1)
    kv = torch.tensor(kv_before, dtype=torch.int32, device="cuda")
    return q8, k8, v8, qscale, kscale, vscale, table, kv, quant, ref


@pytest.mark.parametrize("mode", ["tensor", "token"])
@pytest.mark.parametrize("splitk", [True, False])
@pytest.mark.parametrize("new_kv_included", [True, False])
@pytest.mark.parametrize("mtp", [0, 1, 3])
@pytest.mark.parametrize("hq,hkv", [(8, 1), (32, 4), (16, 2)])
def test_fp8_decode_modes(mode, splitk, new_kv_included, mtp, hq, hkv):
    ntok = mtp + 1
    q8, k8, v8, qs, ks, vs, table, kv, quant, ref = _decode_fp8_case(
        [1, 63, 64, 700, 3000], ntok, hq, hkv, 128, 64, mode
    )
    given = kv + ntok if new_kv_included else kv
    out = hpc.attention_decode_fp8(
        q8,
        k8,
        v8,
        table,
        given,
        qs,
        ks,
        vs,
        mtp=mtp,
        new_kv_included=new_kv_included,
        quant_type=quant,
        splitk=splitk,
    )
    assert out.dtype == torch.bfloat16 and out.shape == ref.shape
    _close(out, ref)


@pytest.mark.parametrize("mode", ["tensor", "token"])
@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_fp8_decode_block_sizes_and_layouts(mode, block_size, layout):
    q8, k8, v8, qs, ks, vs, table, kv, quant, ref = _decode_fp8_case(
        [10, 200, 999], 2, 16, 2, 128, block_size, mode, layout
    )
    out = hpc.attention_decode_fp8(q8, k8, v8, table, kv, qs, ks, vs, mtp=1, quant_type=quant)
    _close(out, ref)


def test_fp8_decode_cuda_graph_replay_with_new_lengths():
    q8, k8, v8, qs, ks, vs, table, kv, quant, ref = _decode_fp8_case(
        [400] * 6, 2, 32, 4, 128, 64, "tensor"
    )
    hpc.attention_decode_fp8(q8, k8, v8, table, kv, qs, ks, vs, mtp=1, quant_type=quant)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = hpc.attention_decode_fp8(
                q8, k8, v8, table, kv, qs, ks, vs, mtp=1, quant_type=quant
            )
    kv.copy_(torch.tensor([10, 100, 200, 300, 399, 1], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        out, hpc.attention_decode_fp8(q8, k8, v8, table, kv, qs, ks, vs, mtp=1, quant_type=quant)
    )


def test_fp8_decode_rejects_bad_arguments():
    q8, k8, v8, qs, ks, vs, table, kv, quant, ref = _decode_fp8_case(
        [30, 40], 1, 8, 1, 128, 64, "token"
    )
    call = lambda **kw: hpc.attention_decode_fp8(  # noqa: E731
        kw.get("q", q8),
        kw.get("k", k8),
        kw.get("v", v8),
        table,
        kv,
        kw.get("qs", qs),
        kw.get("ks", ks),
        kw.get("vs", vs),
        mtp=kw.get("mtp", 0),
        quant_type=kw.get("qt", quant),
    )
    call()
    with pytest.raises(RuntimeError):
        call(q=q8.to(torch.bfloat16))
    with pytest.raises(RuntimeError):
        call(qs=qs[:1].contiguous())
    with pytest.raises(RuntimeError):
        call(vs=vs[:0])
    with pytest.raises(RuntimeError):
        call(ks=ks.view(torch.float32)[..., :4].contiguous())  # fp32 instead of the byte view
    with pytest.raises(RuntimeError):
        call(mtp=1)  # rows != batch * (mtp + 1)
    with pytest.raises(RuntimeError):
        call(qt=hpc.QuantType.QPERTENSOR_KPERTENSOR_VPERTENSOR)


def _block_mask(batch, hq, q_max, kv_max, keep, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    tiles_q, tiles_kv = (q_max + 127) // 128, (kv_max + 127) // 128
    return (torch.rand((batch, hq, tiles_q, tiles_kv), device="cuda", generator=g) < keep).to(
        torch.uint8
    )


def _masked_reference(case, mask):
    """Dequantised reference with the 128x128 block mask applied on top of causality."""
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, ref_dense = case
    # recompute with the mask by reusing the dense helper's inputs
    b, hq, dim = len(kv), q8.shape[1], q8.shape[2]
    hkv = k8.shape[2]
    bs = k8.shape[1]
    k_tok = ks.expand(k8.shape[0], bs, hkv) if ks.numel() == 1 else None
    ref = torch.zeros(q8.shape, device="cuda")
    row = 0
    for i in range(b):
        ql, kl = int(cu[i + 1] - cu[i]), int(kv[i])
        pages = table[i, : (kl + bs - 1) // bs].long()
        k = (
            (k8[pages].float() * k_tok[pages].unsqueeze(-1))
            .reshape(-1, hkv, dim)[:kl]
            .transpose(0, 1)
            .repeat_interleave(hq // hkv, 0)
        )
        v = (
            (v8[pages].float() * vs.view(1, 1, 1, 1))
            .reshape(-1, hkv, dim)[:kl]
            .transpose(0, 1)
            .repeat_interleave(hq // hkv, 0)
        )
        qi = (q8[row : row + ql].float() * qs[i, :, :ql].t().unsqueeze(-1)).transpose(0, 1)
        s = qi @ k.transpose(1, 2) / math.sqrt(dim)
        rows = torch.arange(ql, device="cuda")
        cols = torch.arange(kl, device="cuda")
        causal = cols[None, :] > (kl - ql + rows)[:, None]
        block = ~mask[i][:, rows // 128][:, :, cols // 128].bool() if True else None
        block = ~torch.stack(
            [mask[i][h][(rows // 128)[:, None], (cols // 128)[None, :]].bool() for h in range(hq)]
        )
        s = s.masked_fill(causal[None] | block, float("-inf"))
        p = F.softmax(s, -1).nan_to_num(0.0)
        ref[row : row + ql] = (p @ v).transpose(0, 1)
        row += ql
    return ref


@pytest.mark.parametrize("keep", [1.0, 0.6, 0.25])
@pytest.mark.parametrize(
    "q_lens,kv_lens", [([512], [512]), ([300, 129], [900, 129]), ([1024], [4096])]
)
def test_blocksparse_matches_masked_reference(keep, q_lens, kv_lens):
    case = _make(q_lens, kv_lens, 8, 2, 128, 64, "tensor")
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, _ = case
    mask = _block_mask(len(q_lens), 8, max(q_lens), max(kv_lens), keep)
    # every row block keeps its causal diagonal block, as the docs recommend
    for i, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        for r in range((ql + 127) // 128):
            mask[i, :, r, min((kl - ql + min(ql, r * 128 + 127)) // 128, mask.shape[3] - 1)] = 1
    out = hpc.attention_with_kvcache_blocksparse_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=PER_TENSOR, block_mask=mask
    )
    ref = _masked_reference(case, mask)
    _close(out, ref)


@pytest.mark.parametrize("mode", ["tensor", "token"])
def test_blocksparse_full_mask_equals_dense(mode):
    case = _make([400, 77], [1000, 77], 8, 2, 128, 64, mode)
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, _ = case
    qt = PER_TENSOR if mode == "tensor" else PER_TOKEN
    full = torch.ones((2, 8, 4, 8), dtype=torch.uint8, device="cuda")
    sparse = hpc.attention_with_kvcache_blocksparse_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=qt, block_mask=full
    )
    dense = hpc.attention_with_kvcache_blocksparse_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=qt, block_mask=None
    )
    plain = hpc.attention_with_kvcache_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=qt
    )
    assert torch.allclose(sparse.float(), plain.float(), atol=0.02, rtol=0.02)
    assert torch.equal(dense, plain)


def test_blocksparse_row_with_no_active_block_is_zero_and_bool_mask_is_accepted():
    case = _make([256], [256], 4, 1, 128, 64, "tensor")
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, _ = case
    mask = torch.ones((1, 4, 2, 2), dtype=torch.bool, device="cuda")
    mask[0, 1, 0, :] = False  # head 1, first row block: nothing to attend
    out = hpc.attention_with_kvcache_blocksparse_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=PER_TENSOR, block_mask=mask
    )
    assert torch.count_nonzero(out[:128, 1]) == 0 and torch.isfinite(out.float()).all()
    assert torch.count_nonzero(out[:128, 0]) > 0


def test_blocksparse_rejects_bad_masks():
    case = _make([256], [256], 4, 1, 128, 64, "tensor")
    q8, k8, v8, qs, ks, vs, cu, table, kv, mq, _ = case
    call = lambda m: hpc.attention_with_kvcache_blocksparse_prefill_fp8(
        q8, k8, v8, qs, ks, vs, cu, table, kv, mq, quant_type=PER_TENSOR, block_mask=m
    )  # noqa: E731
    with pytest.raises(RuntimeError):
        call(torch.ones((1, 4, 2, 2), dtype=torch.float32, device="cuda"))
    with pytest.raises(RuntimeError):
        call(torch.ones((1, 3, 2, 2), dtype=torch.uint8, device="cuda"))  # wrong head count
    with pytest.raises(RuntimeError):
        call(torch.ones((1, 4, 1, 2), dtype=torch.uint8, device="cuda"))  # too few row blocks
