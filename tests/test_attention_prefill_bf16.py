import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import math

import torch
import torch.nn.functional as F

import hpc
from utils import allclose

# Set random seed for reproducibility
torch.manual_seed(41)
torch.cuda.manual_seed(41)


def naive_attn_func(q, k, v, causal=True):
    num_batch, num_seq_q, num_head_q, num_dim_qk = q.shape
    _, num_seq_kv, num_head_kv, _ = k.shape
    _, _, _, num_dim_v = v.shape

    assert k.shape[:3] == v.shape[:3]
    assert num_head_q % num_head_kv == 0

    num_groups = num_head_q // num_head_kv

    q = q.transpose(1, 2)
    k = k.transpose(1, 2).repeat_interleave(num_groups, dim=1)
    v = v.transpose(1, 2).repeat_interleave(num_groups, dim=1)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(num_dim_qk)
    if causal:
        causal_mask = (
            torch.tril(torch.ones(num_seq_q, num_seq_kv, device=q.device, dtype=torch.bool))
            .unsqueeze(0)
            .unsqueeze(0)
        )  # (1, 1, num_seq_q, num_seq_kv)
    else:
        causal_mask = causal_mask.view(1, 1, num_seq_q, num_seq_kv)

    scores = scores.masked_fill(~causal_mask, float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)

    output = torch.matmul(attn_weights, v)

    return output.transpose(1, 2)


def naive_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale=None,
    causal=False,
    return_attn_probs=False,
):
    """
    q: (total_q, num_heads, head_dim)
    k, v: (total_k, num_heads, head_dim)
    cu_seqlens_q/k: (batch_size + 1,)
    """
    total_q, num_heads, head_dim = q.shape
    total_k = k.shape[0]
    batch_size = cu_seqlens_q.shape[0] - 1

    outputs = []
    attn_probs = [] if return_attn_probs else None

    for i in range(batch_size):
        q_start, q_end = cu_seqlens_q[i], cu_seqlens_q[i + 1]
        k_start, k_end = cu_seqlens_k[i], cu_seqlens_k[i + 1]

        qi = q[q_start:q_end]  # (seqlen_q, num_heads, head_dim)
        ki = k[k_start:k_end]  # (seqlen_k, num_heads, head_dim)
        vi = v[k_start:k_end]  # (seqlen_k, num_heads, head_dim)

        scores = torch.einsum("qhd,khd->hqk", qi, ki)  # (num_heads, seqlen_q, seqlen_k)

        if softmax_scale is None:
            softmax_scale = 1.0 / (head_dim**0.5)
        scores = scores * softmax_scale

        if causal:
            causal_mask = (
                torch.triu(torch.ones(qi.shape[0], ki.shape[0]), diagonal=1)
                .bool()
                .to(device=qi.device)
            )  # (seqlen_q, seqlen_k)
            scores.masked_fill_(causal_mask, float("-inf"))

        attn_prob = F.softmax(scores, dim=-1)  # (num_heads, seqlen_q, seqlen_k)

        out = torch.einsum("hqk,khd->qhd", attn_prob, vi)  # (seqlen_q, num_heads, head_dim)
        outputs.append(out)

        if return_attn_probs:
            attn_probs.append(attn_prob)

    output = torch.cat(outputs, dim=0)  # (total_q, num_heads, head_dim)

    if return_attn_probs:
        return output, attn_probs
    return output


try:
    from flash_attn_interface import flash_attn_func, flash_attn_varlen_func

    gt_attention_func = flash_attn_varlen_func
except Exception as e:
    print(f"execute naive_attn_func: {e}")
    gt_attention_func = naive_attn_varlen_func


@pytest.mark.parametrize("num_batch", [1, 4])
@pytest.mark.parametrize("num_seq_q", [2007, 3907])
@pytest.mark.parametrize("num_seq_kv", [2007, 3907])
@pytest.mark.parametrize("num_head_q", [4])
@pytest.mark.parametrize("num_head_kv", [1])
@pytest.mark.parametrize("num_dim_qk", [128])
@pytest.mark.parametrize("num_dim_v", [128])
@pytest.mark.parametrize("use_output", [True, False])
def test_attention_prefill_bf16(
    num_batch, num_seq_q, num_seq_kv, num_head_q, num_head_kv, num_dim_qk, num_dim_v, use_output
):

    total_seq_q = num_batch * num_seq_q
    q = torch.randn(
        (total_seq_q, num_head_q, num_dim_qk), dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(num_dim_qk)
    k = torch.randn(
        (total_seq_q, num_head_kv, num_dim_qk), dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(num_dim_qk)
    v = torch.randn((total_seq_q, num_head_kv, num_dim_v), dtype=torch.bfloat16, device="cuda")

    seqlens_q = torch.full((num_batch,), num_seq_q, dtype=torch.int32, device="cuda")

    cu_seqlens_q = torch.cumsum(
        torch.cat([torch.tensor([0], dtype=torch.int32, device="cuda"), seqlens_q]), dim=0
    ).to(torch.int32)

    max_seqlens_q = max(seqlens_q)

    gt = gt_attention_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_q,
        max_seqlen_q=max_seqlens_q,
        max_seqlen_k=max_seqlens_q,
        causal=True,
    )

    if use_output:
        my = torch.empty_like(q)
        hpc.attention_prefill_bf16(q, k, v, seqlens_q, cu_seqlens_q, max_seqlens_q, output=my)
    else:
        my = hpc.attention_prefill_bf16(q, k, v, seqlens_q, cu_seqlens_q, max_seqlens_q)

    gt = gt.reshape(-1, num_head_q, num_dim_v)

    assert allclose(gt, my, atol=0.016)


def _fp32_reference(q, k, v, seq_list):
    """Per-sequence causal attention in fp32, GQA by repeating the kv heads."""
    hq, hkv, dq = q.shape[1], k.shape[1], q.shape[2]
    out = torch.zeros((q.shape[0], hq, v.shape[2]), dtype=torch.float32, device=q.device)
    row = 0
    for length in seq_list:
        if length:
            qi = q[row : row + length].float().transpose(0, 1)  # [Hq, L, Dq]
            ki = k[row : row + length].float().transpose(0, 1).repeat_interleave(hq // hkv, 0)
            vi = v[row : row + length].float().transpose(0, 1).repeat_interleave(hq // hkv, 0)
            s = (qi @ ki.transpose(1, 2)) / math.sqrt(dq)
            mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=q.device), 1)
            p = F.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
            out[row : row + length] = (p @ vi).transpose(0, 1)
        row += length
    return out


def _run(seq_list, hq, hkv, dq, dv, seed=1):
    torch.manual_seed(seed)
    total = sum(seq_list)
    q = (torch.randn((total, hq, dq), device="cuda") / math.sqrt(dq)).to(torch.bfloat16)
    k = (torch.randn((total, hkv, dq), device="cuda") / math.sqrt(dq)).to(torch.bfloat16)
    v = torch.randn((total, hkv, dv), device="cuda").to(torch.bfloat16)
    seqlens = torch.tensor(seq_list, dtype=torch.int32, device="cuda")
    cu = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), seqlens]), 0).to(
        torch.int32
    )
    out = hpc.attention_prefill_bf16(q, k, v, seqlens, cu, max(seq_list) if seq_list else 0)
    return out, _fp32_reference(q, k, v, seq_list)


@pytest.mark.parametrize("hq,hkv", [(1, 1), (4, 1), (8, 2), (16, 2), (32, 4), (8, 8)])
@pytest.mark.parametrize("seq_list", [[1], [7, 129], [128, 127, 1], [300, 0, 64, 513], [1024]])
def test_attention_prefill_gqa_and_ragged_lengths(hq, hkv, seq_list):
    out, ref = _run(seq_list, hq, hkv, 128, 128)
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("dq,dv", [(64, 64), (128, 64), (64, 128), (256, 256), (128, 128)])
def test_attention_prefill_head_dims(dq, dv):
    out, ref = _run([200, 33], 8, 2, dq, dv)
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


def test_attention_prefill_causality_and_isolation_between_sequences():
    # Changing a later token must not change earlier outputs, nor another sequence's.
    torch.manual_seed(5)
    seq_list = [96, 64]
    q = torch.randn((160, 4, 128), device="cuda").to(torch.bfloat16) / 11
    k = torch.randn((160, 1, 128), device="cuda").to(torch.bfloat16) / 11
    v = torch.randn((160, 1, 128), device="cuda").to(torch.bfloat16)
    seqlens = torch.tensor(seq_list, dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 96, 160], dtype=torch.int32, device="cuda")
    base = hpc.attention_prefill_bf16(q, k, v, seqlens, cu, 96)
    k2, v2 = k.clone(), v.clone()
    k2[50:96] = torch.randn_like(k2[50:96])
    v2[50:96] = torch.randn_like(v2[50:96])
    changed = hpc.attention_prefill_bf16(q, k2, v2, seqlens, cu, 96)
    assert torch.equal(base[:50], changed[:50])  # earlier tokens of the same sequence
    assert torch.equal(base[96:], changed[96:])  # the other sequence
    assert not torch.equal(base[50:96], changed[50:96])


def test_attention_prefill_output_buffer_and_empty_inputs():
    out, ref = _run([40, 9], 4, 1, 128, 128)
    buf = torch.full_like(out, 3.0)
    q = torch.randn((49, 4, 128), device="cuda").to(torch.bfloat16)
    k = torch.randn((49, 1, 128), device="cuda").to(torch.bfloat16)
    v = torch.randn((49, 1, 128), device="cuda").to(torch.bfloat16)
    seqlens = torch.tensor([40, 9], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 40, 49], dtype=torch.int32, device="cuda")
    got = hpc.attention_prefill_bf16(q, k, v, seqlens, cu, 40, output=buf)
    assert got.data_ptr() == buf.data_ptr()
    empty = hpc.attention_prefill_bf16(q[:0], k[:0], v[:0], seqlens[:0], cu[:1], 0)
    assert empty.shape == (0, 4, 128)


def test_attention_prefill_rejects_bad_arguments():
    q = torch.randn((8, 4, 128), device="cuda").to(torch.bfloat16)
    k = torch.randn((8, 1, 128), device="cuda").to(torch.bfloat16)
    v = torch.randn((8, 1, 128), device="cuda").to(torch.bfloat16)
    seqlens = torch.tensor([8], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError):
        hpc.attention_prefill_bf16(q.float(), k, v, seqlens, cu, 8)
    with pytest.raises(RuntimeError):
        hpc.attention_prefill_bf16(q, k.repeat(1, 3, 1), v.repeat(1, 3, 1), seqlens, cu, 8)  # 4 % 3
    with pytest.raises(RuntimeError):
        hpc.attention_prefill_bf16(q, k, v, seqlens, cu[:1], 8)
    with pytest.raises(RuntimeError):
        hpc.attention_prefill_bf16(
            q[:, :, :100].contiguous(), k[:, :, :100].contiguous(), v, seqlens, cu, 8
        )
