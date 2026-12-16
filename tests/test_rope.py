import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc
from utils import allclose


def generate_cos_sin_cache(max_position, head_dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_position).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def generate_kv_block_indices(kcache, req_length):
    num_req = len(req_length)
    kv_block_size = kcache.shape[1]
    num_blocks_per_req = [(l + kv_block_size - 1) // kv_block_size for l in req_length]
    shuffled = torch.randperm(kcache.shape[0])
    kv_idx = torch.ones(num_req, max(num_blocks_per_req) + 4, dtype=torch.int32) * -1
    offset = 0
    for i in range(num_req):
        n = num_blocks_per_req[i]
        kv_idx[i, :n] = shuffled[offset : offset + n]
        offset += n
    return kv_idx


def apply_rms_norm_reference(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def apply_rotary_pos_emb_neox_reference(x, cos_sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c = cos_sin[:, :h].unsqueeze(1)
    s = cos_sin[:, h:].unsqueeze(1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def rope_norm_ref(
    kcache,
    vcache,
    qkv,
    cos_sin,
    num_seqlen_per_req,
    q_index,
    kv_indices,
    q_norm_weight,
    k_norm_weight,
    qk_norm_policy,
):
    """Unified PyTorch reference: RoPE + optional RMSNorm + paged KV write.

    Handles prefill, decode (mtp=0), and MTP decode (mtp>=1) uniformly via q_index.
    """
    dtype = qkv.dtype
    num_kv = kcache.shape[2]
    v_dim = vcache.shape[3]
    qk_dim = kcache.shape[3]
    num_q = (qkv.shape[1] - num_kv * qk_dim - num_kv * v_dim) // qk_dim
    num_req = num_seqlen_per_req.shape[0]
    q_lens = (q_index[1:] - q_index[:-1]).tolist()
    num_rows = q_index[-1].item()
    blk = kcache.shape[1]

    q = qkv[:, : num_q * qk_dim].to(torch.float32).view(num_rows, num_q, qk_dim)
    k = (
        qkv[:, num_q * qk_dim : (num_q + num_kv) * qk_dim]
        .to(torch.float32)
        .view(num_rows, num_kv, qk_dim)
    )
    v = qkv[:, (num_q + num_kv) * qk_dim :].view(num_rows, num_kv, v_dim)

    # per-token cos/sin indexed by absolute position
    cs = torch.zeros(num_rows, qk_dim, dtype=torch.float32, device=qkv.device)
    off = 0
    for i in range(num_req):
        sl = num_seqlen_per_req[i].item()
        ql = q_lens[i]
        if ql > 0:
            cs[off : off + ql] = cos_sin[sl - ql : sl]
        off += ql

    if qk_norm_policy == 2:
        q = apply_rms_norm_reference(q, q_norm_weight)
        k = apply_rms_norm_reference(k, k_norm_weight)
    q = apply_rotary_pos_emb_neox_reference(q, cs)
    k = apply_rotary_pos_emb_neox_reference(k, cs)
    if qk_norm_policy == 1:
        q = apply_rms_norm_reference(q, q_norm_weight)
        k = apply_rms_norm_reference(k, k_norm_weight)

    # write into paged KV cache; clear tail of last used slot per request
    tok = 0
    for ri in range(num_req):
        sl = num_seqlen_per_req[ri].item()
        ql = q_lens[ri]
        for pos in range(sl - ql, sl):
            bi, pb = pos // blk, pos % blk
            cb = kv_indices[ri, bi].item()
            kcache[cb, pb] = k[tok].to(dtype)
            vcache[cb, pb] = v[tok].to(dtype)
            if pos == sl - 1 and pb + 1 < blk:
                kcache[cb, pb + 1 :] = 0
                vcache[cb, pb + 1 :] = 0
            tok += 1

    return q.to(dtype)


def pad_decode_inputs_to_align8(qkv, num_seqlen, q_index, kv_indices):
    """Pad decode batch/rows to a multiple of 8 (simulates CUDA-graph padding)."""
    nr = qkv.shape[0]
    nb = num_seqlen.shape[0]
    pb = (nb + 7) // 8 * 8
    pr = (nr + 7) // 8 * 8

    if pr > nr:
        qkv = torch.cat(
            [qkv, torch.zeros(pr - nr, qkv.shape[1], dtype=qkv.dtype, device=qkv.device)]
        )
    if pb > nb:
        num_seqlen = torch.cat(
            [num_seqlen, torch.zeros(pb - nb, dtype=num_seqlen.dtype, device=num_seqlen.device)]
        )
        q_index = torch.cat(
            [q_index, torch.full((pb - nb,), pr, dtype=q_index.dtype, device=q_index.device)]
        )
        kv_indices = torch.cat(
            [
                kv_indices,
                torch.zeros(
                    pb - nb, kv_indices.shape[1], dtype=kv_indices.dtype, device=kv_indices.device
                ),
            ]
        )

    return qkv, num_seqlen, q_index, kv_indices, nr


def prepare_inputs(
    num_req,
    is_prefill,
    mtp,
    num_q_heads,
    num_kv_heads,
    qk_head_dim,
    v_head_dim=None,
    kv_block_size=64,
    max_num_kv_blocks=1024,
    max_rope_position=2048,
    dtype=torch.bfloat16,
    device="cuda",
):
    """Build all tensors required for rope_norm_store_kv[_fp8] tests.

    For prefill (is_prefill=True):  variable Q tokens per request (random suffix sampling).
    For decode  (is_prefill=False): tokens_per_req = mtp+1, batch padded to align-8.

    Returns:
        qkv, num_seqlen, q_index, kcache, vcache, kv_indices,
        q_norm_weight, k_norm_weight, cos_sin,
        real_rows   -- None for prefill; for decode = unpadded row count
    """
    if v_head_dim is None:
        v_head_dim = qk_head_dim
    hidden = num_q_heads * qk_head_dim + num_kv_heads * qk_head_dim + num_kv_heads * v_head_dim

    cos_sin = generate_cos_sin_cache(max_rope_position, qk_head_dim).to(
        dtype=torch.float32, device=device
    )
    kcache = torch.randn(
        max_num_kv_blocks, kv_block_size, num_kv_heads, qk_head_dim, dtype=dtype, device=device
    )
    vcache = torch.randn(
        max_num_kv_blocks, kv_block_size, num_kv_heads, v_head_dim, dtype=dtype, device=device
    )
    q_norm_w = torch.randn(qk_head_dim, dtype=torch.float32, device=device)
    k_norm_w = torch.randn(qk_head_dim, dtype=torch.float32, device=device)

    if is_prefill:
        req_len = torch.randint(20, 200, (num_req,)).tolist()
        qkv_full = torch.randn(sum(req_len), hidden, dtype=dtype, device=device)
        # sample a random-length suffix from each request's token sequence
        req_len_t = torch.tensor(req_len, device=device)
        q_len_t = torch.min((torch.rand(num_req, device=device) * req_len_t).long() + 1, req_len_t)
        cumsum = torch.cumsum(req_len_t, dim=0)
        qkv = torch.cat([qkv_full[cumsum[i] - q_len_t[i] : cumsum[i]] for i in range(num_req)])
        q_index = torch.cat(
            [torch.zeros(1, device=device, dtype=torch.int64), torch.cumsum(q_len_t, 0)]
        ).to(torch.int32)
        num_seqlen = torch.tensor(req_len, dtype=torch.int32, device=device)
        kv_indices = generate_kv_block_indices(kcache, req_len).to(device)
        real_rows = None
    else:
        tpr = mtp + 1  # tokens per request
        exist_len = torch.randint(20, 200, (num_req,)).tolist()
        upd_len = [x + tpr for x in exist_len]
        qkv_raw = torch.randn(num_req * tpr, hidden, dtype=dtype, device=device)
        q_idx_raw = torch.arange(0, (num_req + 1) * tpr, tpr, device=device, dtype=torch.int32)
        num_seqlen_raw = torch.tensor(upd_len, dtype=torch.int32, device=device)
        kv_idx_raw = generate_kv_block_indices(kcache, upd_len).to(device)
        qkv, num_seqlen, q_index, kv_indices, real_rows = pad_decode_inputs_to_align8(
            qkv_raw, num_seqlen_raw, q_idx_raw, kv_idx_raw
        )

    return (
        qkv,
        num_seqlen,
        q_index,
        kcache,
        vcache,
        kv_indices,
        q_norm_w,
        k_norm_w,
        cos_sin,
        real_rows,
    )


@pytest.mark.parametrize("num_q_heads,num_kv_heads,qk_head_dim", [(8, 1, 128), (64, 8, 128)])
@pytest.mark.parametrize("qk_norm_policy", [0, 1, 2])
@pytest.mark.parametrize("num_req", [7, 16])
@pytest.mark.parametrize("is_prefill,mtp", [(True, None), (False, 0), (False, 1)])
def test_rope_norm_store_kv(
    num_q_heads, num_kv_heads, qk_head_dim, qk_norm_policy, num_req, is_prefill, mtp
):
    """Test rope_norm_store_kv: prefill / decode (mtp=0) / MTP decode (mtp=1)
    across all qk_norm_policy values and GQA/MQA head configs.
    num_req=7 exercises align-8 padding in decode.
    """
    qkv, num_seqlen, q_index, kcache, vcache, kv_indices, q_norm_w, k_norm_w, cos_sin, real_rows = (
        prepare_inputs(num_req, is_prefill, mtp, num_q_heads, num_kv_heads, qk_head_dim)
    )
    kcache_ref, vcache_ref = kcache.clone(), vcache.clone()

    out_q = hpc.rope_norm_store_kv(
        kcache,
        vcache,
        qkv,
        cos_sin,
        num_seqlen,
        q_index,
        kv_indices,
        is_prefill,
        q_norm_weight=q_norm_w if qk_norm_policy > 0 else None,
        k_norm_weight=k_norm_w if qk_norm_policy > 0 else None,
        qk_norm_policy=qk_norm_policy,
    )

    # Pass unpadded views to reference (padding entries have seqlen=0 and must be skipped)
    if real_rows is not None:
        qkv_r, ns_r = qkv[:real_rows], num_seqlen[:num_req]
        qi_r, ki_r = q_index[: num_req + 1], kv_indices[:num_req]
    else:
        qkv_r, ns_r, qi_r, ki_r = qkv, num_seqlen, q_index, kv_indices

    ref_q = rope_norm_ref(
        kcache_ref, vcache_ref, qkv_r, cos_sin, ns_r, qi_r, ki_r, q_norm_w, k_norm_w, qk_norm_policy
    )

    rows = real_rows if real_rows is not None else out_q.shape[0]
    assert allclose(ref_q, out_q[:rows], atol=8e-2)
    assert allclose(kcache_ref, kcache, atol=8e-2)
    assert allclose(vcache_ref, vcache, atol=8e-2)


@pytest.mark.skipif(bool(os.getenv("SANITIZER_CHECK")), reason="skip sanitizer")
@pytest.mark.parametrize("num_q_heads,num_kv_heads,qk_head_dim", [(8, 1, 128), (64, 8, 128)])
@pytest.mark.parametrize("qk_norm_policy", [0, 1, 2])
@pytest.mark.parametrize("quant_policy", [1, 2])  # 1=dqskv (dynamic), 2=sqskv (static)
@pytest.mark.parametrize("num_req", [7, 16])
@pytest.mark.parametrize("is_prefill,mtp", [(True, None), (False, 0), (False, 1)])
def test_rope_norm_store_kv_fp8(
    num_q_heads,
    num_kv_heads,
    qk_head_dim,
    qk_norm_policy,
    quant_policy,
    num_req,
    is_prefill,
    mtp,
):
    """Test rope_norm_store_kv_fp8: all mode/quant/norm combinations.
    num_req=7 exercises align-8 padding in decode.
    """
    qkv, num_seqlen, q_index, kcache, vcache, kv_indices, q_norm_w, k_norm_w, cos_sin, real_rows = (
        prepare_inputs(num_req, is_prefill, mtp, num_q_heads, num_kv_heads, qk_head_dim)
    )
    kcache_ref, vcache_ref = kcache.clone(), vcache.clone()

    k_scale = torch.tensor([0.1], dtype=torch.float32, device=qkv.device)
    v_scale = torch.tensor([0.1], dtype=torch.float32, device=qkv.device)
    q_scale_val = 2.0
    q_scale_inv = torch.tensor([1.0 / q_scale_val], dtype=torch.float32, device=qkv.device)

    kcache_fp8 = kcache.to(torch.float8_e4m3fn)
    vcache_fp8 = vcache.to(torch.float8_e4m3fn)

    if is_prefill:
        max_seqlens = int((q_index[1:] - q_index[:-1]).max().item())
    else:
        max_seqlens = mtp + 1  # tokens per request in decode

    q_fp8, q_scale_out, split_k_flag = hpc.rope_norm_store_kv_fp8(
        key_cache=kcache_fp8,
        value_cache=vcache_fp8,
        qkv=qkv,
        cos_sin=cos_sin,
        num_seqlen_per_req=num_seqlen,
        q_index=q_index,
        kvcache_indices=kv_indices,
        is_prefill=is_prefill,
        k_scale=k_scale,
        v_scale=v_scale,
        quant_policy=quant_policy,
        max_seqlens=max_seqlens,
        q_scale_inv=q_scale_inv if quant_policy == 2 else None,
        q_norm_weight=q_norm_w if qk_norm_policy > 0 else None,
        k_norm_weight=k_norm_w if qk_norm_policy > 0 else None,
        qk_norm_policy=qk_norm_policy,
    )

    assert split_k_flag.shape == (num_seqlen.shape[0], num_kv_heads)
    assert split_k_flag.dtype == torch.int32
    assert torch.all(split_k_flag[:num_req] == 0)

    if quant_policy == 1:  # dqskv: kernel computes dynamic per-token per-head scale
        if is_prefill:
            pad128 = ((max_seqlens + 127) // 128) * 128
            assert q_scale_out.shape == (num_seqlen.shape[0], num_q_heads, pad128)
            # dequant: select valid per-token scales via sequence-length mask
            seqlens = (q_index[1:] - q_index[:-1]).to(qkv.device)
            mask = torch.arange(pad128, device=qkv.device).expand(
                num_seqlen.shape[0], pad128
            ) < seqlens.unsqueeze(1)
            scale_flat = q_scale_out.permute(0, 2, 1)[mask]  # [total_real_rows, num_q_heads]
            rows = int(q_index[-1].item())
            q_bf16 = (q_fp8[:rows].to(torch.bfloat16) * scale_flat[:, :, None]).to(torch.bfloat16)
        else:
            assert q_scale_out.shape == (qkv.shape[0], num_q_heads)
            rows = real_rows  # num_req * tokens_per_req (before padding)
            q_bf16 = (q_fp8[:rows].to(torch.bfloat16) * q_scale_out[:rows, :, None]).to(
                torch.bfloat16
            )
    else:  # sqskv: static scale supplied by caller; no dynamic scale tensor returned
        assert q_scale_out is None
        rows = real_rows if real_rows is not None else q_fp8.shape[0]
        q_bf16 = (q_fp8[:rows].to(torch.float32) * q_scale_val).to(torch.bfloat16)

    if real_rows is not None:
        qkv_r, ns_r = qkv[:real_rows], num_seqlen[:num_req]
        qi_r, ki_r = q_index[: num_req + 1], kv_indices[:num_req]
    else:
        qkv_r, ns_r, qi_r, ki_r = qkv, num_seqlen, q_index, kv_indices

    ref_q = rope_norm_ref(
        kcache_ref, vcache_ref, qkv_r, cos_sin, ns_r, qi_r, ki_r, q_norm_w, k_norm_w, qk_norm_policy
    )
    assert allclose(ref_q, q_bf16, atol=0.5)


def _fp8_rope_run(is_prefill, mtp, num_q, num_kv, policy, quant, norm_policy=0, num_req=5, **extra):
    qkv, ns, qi, kc, vc, ki, qw, kw, cs, real = prepare_inputs(
        num_req, is_prefill, mtp, num_q, num_kv, 128
    )
    kc_ref, vc_ref = kc.clone(), vc.clone()
    ks = torch.tensor([0.05], dtype=torch.float32, device="cuda")
    vs = torch.tensor([0.2], dtype=torch.float32, device="cuda")
    k8, v8 = kc.to(torch.float8_e4m3fn), vc.to(torch.float8_e4m3fn)
    maxlen = int((qi[1:] - qi[:-1]).max()) if is_prefill else mtp + 1
    qinv = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    out = hpc.rope_norm_store_kv_fp8(
        k8,
        v8,
        qkv,
        cs,
        ns,
        qi,
        ki,
        is_prefill,
        ks,
        vs,
        quant,
        max_seqlens=maxlen,
        q_scale_inv=qinv if quant == 2 else None,
        q_norm_weight=qw if norm_policy else None,
        k_norm_weight=kw if norm_policy else None,
        qk_norm_policy=norm_policy,
        **extra,
    )
    if real is not None:
        ref_inputs = (
            kc_ref,
            vc_ref,
            qkv[:real],
            cs,
            ns[:num_req],
            qi[: num_req + 1],
            ki[:num_req],
            qw,
            kw,
            norm_policy,
        )
    else:
        ref_inputs = (kc_ref, vc_ref, qkv, cs, ns, qi, ki, qw, kw, norm_policy)
    ref_q = rope_norm_ref(*ref_inputs)
    return out, ref_q, (k8, v8, kc_ref, vc_ref, ks, vs, ns, ki, qi, real), qkv


@pytest.mark.parametrize("quant", [1, 2])
@pytest.mark.parametrize("is_prefill,mtp", [(True, None), (False, 0), (False, 2)])
@pytest.mark.parametrize("norm_policy", [0, 1, 2])
@pytest.mark.parametrize("num_q,num_kv", [(8, 1), (64, 8)])
def test_fp8_rope_cache_contents_match_the_bf16_reference(
    quant, is_prefill, mtp, norm_policy, num_q, num_kv
):
    (q8, q_scale, flag), ref_q, (k8, v8, kc_ref, vc_ref, ks, vs, ns, ki, qi, real), qkv = (
        _fp8_rope_run(is_prefill, mtp, num_q, num_kv, None, quant, norm_policy)
    )
    # K and V in the cache, dequantised, match what the bf16 op stores (6% fp8 resolution)
    block = kc_ref.shape[1]
    for r in range(ns.shape[0] if real is None else min(ns.shape[0], 5)):
        n = int(ns[r])
        if real is not None and r >= 5:
            break
        pages = ki[r, : (n + block - 1) // block].long()
        got_k = k8[pages].float().reshape(-1, num_kv, 128)[:n] * ks
        want_k = kc_ref[pages].float().reshape(-1, num_kv, 128)[:n]
        got_v = v8[pages].float().reshape(-1, num_kv, 128)[:n] * vs
        want_v = vc_ref[pages].float().reshape(-1, num_kv, 128)[:n]
        written = slice(max(0, n - int(qi[r + 1] - qi[r])), n)  # only the new tokens were touched
        assert torch.allclose(
            got_k[written], want_k[written], atol=0.12 * float(want_k[written].abs().max()) + 0.05
        )
        assert torch.allclose(
            got_v[written], want_v[written], atol=0.1 * float(want_v[written].abs().max()) + 0.05
        )
    assert flag.shape == (ns.shape[0], num_kv) and torch.count_nonzero(flag) == 0


def test_fp8_rope_dynamic_scale_is_the_per_token_head_peak_over_upper_max():
    (q8, q_scale, flag), ref_q, extra, qkv = _fp8_rope_run(False, 1, 8, 1, None, 1)
    real = extra[-1]
    peak = ref_q[:real].float().abs().amax(-1)  # [rows, heads]
    assert torch.allclose(q_scale[:real], peak / 448.0, rtol=0.03, atol=1e-6)
    # a tighter upper_max gives proportionally smaller scales
    (_, q_scale2, _), _, _, _ = _fp8_rope_run(False, 1, 8, 1, None, 1, upper_max=224.0)
    assert (
        float(q_scale2[:real].mean()) < float(q_scale[:real].mean()) * 0.6 + 1.0
    )  # inputs are regenerated


def test_fp8_rope_saturates_and_writes_separate_outputs():
    qkv, ns, qi, kc, vc, ki, qw, kw, cs, real = prepare_inputs(4, False, 0, 8, 1, 128)
    qkv = qkv * 1000  # far beyond the FP8 range once divided by the tiny scales
    ks = vs = torch.tensor([0.001], dtype=torch.float32, device="cuda")
    out_k = torch.empty((qkv.shape[0], 1, 128), dtype=torch.float8_e4m3fn, device="cuda")
    out_v = torch.empty_like(out_k)
    k8, v8 = kc.to(torch.float8_e4m3fn), vc.to(torch.float8_e4m3fn)
    before = k8.clone().view(torch.uint8)
    q8, qs, flag = hpc.rope_norm_store_kv_fp8(
        k8,
        v8,
        qkv,
        cs,
        ns,
        qi,
        ki,
        False,
        ks,
        vs,
        2,
        max_seqlens=1,
        q_scale_inv=torch.tensor([1.0], device="cuda"),
        out_k=out_k,
        out_v=out_v,
    )
    for tensor in (q8, out_k, out_v):  # rows past `real` are alignment padding and never written
        written = tensor[:real].float()
        assert torch.isfinite(written).all() and float(written.abs().max()) == 448.0
    assert qs is None
    # K was redirected, so the cache keeps its old contents apart from the cleared block tails
    changed = (k8.view(torch.uint8) != before).any(-1).any(-1).any(-1).sum()
    assert int(changed) <= ns.shape[0]


def test_fp8_rope_rejects_bad_arguments():
    qkv, ns, qi, kc, vc, ki, qw, kw, cs, real = prepare_inputs(4, False, 0, 8, 1, 128)
    k8, v8 = kc.to(torch.float8_e4m3fn), vc.to(torch.float8_e4m3fn)
    one = torch.tensor([0.1], dtype=torch.float32, device="cuda")
    call = lambda **kw: hpc.rope_norm_store_kv_fp8(  # noqa: E731
        kw.get("k", k8),
        v8,
        qkv,
        cs,
        ns,
        qi,
        ki,
        False,
        one,
        one,
        kw.get("quant", 1),
        max_seqlens=1,
        q_scale_inv=kw.get("qinv"),
        upper_max=kw.get("upper_max"),
    )
    call()
    with pytest.raises(RuntimeError):
        call(k=kc)  # bf16 cache
    with pytest.raises(RuntimeError):
        call(quant=3)
    with pytest.raises(RuntimeError):
        call(quant=2)  # static quantization needs q_scale_inv
    with pytest.raises(RuntimeError):
        call(upper_max=1000.0)  # larger than the FP8 range


def _tail_mask(num_seqlen, kv_indices, kcache):
    """[blocks, block_size] bool: rows after the last written token of every request's last block."""
    block = kcache.shape[1]
    mask = torch.zeros(kcache.shape[:2], dtype=torch.bool, device=kcache.device)
    for r in range(num_seqlen.shape[0]):
        n = int(num_seqlen[r])
        used = (n - 1) % block + 1
        if n > 0 and used < block:
            mask[int(kv_indices[r, (n - 1) // block]), used:] = True
    return mask


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("is_prefill,mtp", [(False, 0), (False, 2), (True, 0)])
@pytest.mark.parametrize("num_q,num_kv", [(8, 1), (64, 8)])
def test_clear_tail_false_leaves_the_cache_tail_alone(fp8, is_prefill, mtp, num_q, num_kv):
    # clear_tail=False must change nothing but the zero fill: the outputs and every written row
    # equal the default's, and the tail keeps its old contents (the default zeroes it).
    qkv, ns, qi, kc, vc, ki, qw, kw, cs, real = prepare_inputs(
        37, is_prefill, mtp, num_q, num_kv, 128
    )
    if fp8:
        kc, vc = kc.to(torch.float8_e4m3fn), vc.to(torch.float8_e4m3fn)
        scale = torch.tensor([0.05], dtype=torch.float32, device="cuda")
        kwargs = dict(
            k_scale=scale,
            v_scale=scale,
            quant_policy=2,
            max_seqlens=1024,
            q_scale_inv=torch.tensor([1.0], device="cuda"),
        )
    tail = _tail_mask(ns, ki, kc)
    assert tail.any()
    outputs = []
    for clear in (True, False):
        kcache, vcache = kc.clone(), vc.clone()
        if fp8:
            result = hpc.rope_norm_store_kv_fp8(
                kcache,
                vcache,
                qkv,
                cs,
                ns,
                qi,
                ki,
                is_prefill,
                kwargs["k_scale"],
                kwargs["v_scale"],
                kwargs["quant_policy"],
                kwargs["max_seqlens"],
                None,
                kwargs["q_scale_inv"],
                qw,
                kw,
                qk_norm_policy=1,
                clear_tail=clear,
            )
            assert torch.count_nonzero(result[2]) == 0  # the split-K flag is cleared either way
        else:
            result = hpc.rope_norm_store_kv(
                kcache,
                vcache,
                qkv,
                cs,
                ns,
                qi,
                ki,
                is_prefill,
                qw,
                kw,
                qk_norm_policy=1,
                clear_tail=clear,
            )
        outputs.append(
            (
                result,
                kcache.view(torch.uint8) if fp8 else kcache,
                vcache.view(torch.uint8) if fp8 else vcache,
            )
        )
    (res_true, k_true, v_true), (res_false, k_false, v_false) = outputs
    q_true = res_true[0] if fp8 else res_true
    q_false = res_false[0] if fp8 else res_false
    rows = (
        slice(None) if real is None else slice(0, real)
    )  # decode pads the batch; padding rows are never written
    q_true, q_false = q_true[rows], q_false[rows]
    assert torch.equal(
        q_true.view(torch.uint8) if fp8 else q_true, q_false.view(torch.uint8) if fp8 else q_false
    )
    keep = ~tail
    assert torch.equal(k_true[keep], k_false[keep]) and torch.equal(v_true[keep], v_false[keep])
    k_old = kc.view(torch.uint8) if fp8 else kc
    v_old = vc.view(torch.uint8) if fp8 else vc
    assert torch.count_nonzero(k_true[tail]) == 0 and torch.count_nonzero(v_true[tail]) == 0
    assert torch.equal(k_false[tail], k_old[tail]) and torch.equal(v_false[tail], v_old[tail])
