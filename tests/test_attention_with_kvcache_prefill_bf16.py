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


def naive_attn_with_kvcache_func(
    q,
    k_cache,
    v_cache,
    cache_seqlens,
    page_table,
    causal=True,
):

    num_batch, num_seq_q, num_head_q, num_dim_qk = q.shape
    num_blocks, block_size, num_head_kv, _ = k_cache.shape
    _, _, _, num_dim_v = v_cache.shape

    num_group = num_head_q // num_head_kv
    output = torch.empty_like(q)

    kvcache_blocks = (cache_seqlens + block_size - 1) // block_size

    for i in range(num_batch):
        BQ = q[i].transpose(0, 1).float()  # [num_heads, sq, head_dim]
        blk_ids = page_table[i, : kvcache_blocks[i]]
        num_seq_kv = cache_seqlens[i]
        BK = (
            k_cache[blk_ids, :, :, :]
            .reshape(-1, num_head_kv, num_dim_qk)
            .transpose(0, 1)[:, :num_seq_kv, :]
            .repeat_interleave(num_group, dim=0)
        ).float()
        BV = (
            v_cache[blk_ids, :, :, :]
            .reshape(-1, num_head_kv, num_dim_v)
            .transpose(0, 1)[:, :num_seq_kv, :]
            .repeat_interleave(num_group, dim=0)
        ).float()

        scores = torch.matmul(BQ, BK.transpose(-2, -1)) / math.sqrt(num_dim_qk)
        if causal:
            causal_mask = (
                torch.tril(torch.ones(num_seq_kv, num_seq_kv, device=q.device, dtype=torch.bool))[
                    (num_seq_kv - num_seq_q) :, :
                ]
                .unsqueeze(0)
                .unsqueeze(0)
            )  # (1, 1, num_seq_q, num_seq_kv)
        else:
            causal_mask = causal_mask.view(1, 1, num_seq_q, num_seq_kv)

        scores = scores.masked_fill(~causal_mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)

        output[i] = torch.matmul(attn_weights, BV).transpose(1, 2)

    return output


try:
    from flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache

    gt_attention_func = flash_attn_with_kvcache
except Exception as e:
    print(f"execute naive_attn_func: {e}")
    gt_attention_func = naive_attn_with_kvcache_func


@pytest.mark.parametrize("num_batch", [1, 2, 4, 8])
@pytest.mark.parametrize("num_seq_q", [100, 500, 1000, 1500])
@pytest.mark.parametrize("num_seq_kv", [1500, 3000])
@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("num_head_q", [4])
@pytest.mark.parametrize("num_head_kv", [1])
@pytest.mark.parametrize("num_dim_qk", [128])
@pytest.mark.parametrize("num_dim_v", [128])
@pytest.mark.parametrize("use_output", [True])
def test_attention_with_kvcache_prefill_bf16(
    num_batch,
    num_seq_q,
    num_seq_kv,
    block_size,
    num_head_q,
    num_head_kv,
    num_dim_qk,
    num_dim_v,
    use_output,
):

    q = torch.randn(
        (num_batch, num_seq_q, num_head_q, num_dim_qk),
        dtype=torch.bfloat16,
        device="cuda",
    ) / math.sqrt(num_dim_qk)
    k = torch.randn(
        (num_batch * num_seq_q, num_head_kv, num_dim_qk), dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(num_dim_qk)
    v = torch.randn(
        (num_batch * num_seq_q, num_head_kv, num_dim_v), dtype=torch.bfloat16, device="cuda"
    )

    seqlens_q = torch.full((num_batch,), num_seq_q, dtype=torch.int32, device="cuda")
    seqlens_kvcache = torch.full((num_batch,), num_seq_kv, dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.cumsum(
        torch.cat([torch.tensor([0], dtype=torch.int32, device="cuda"), seqlens_q]), dim=0
    ).to(torch.int32)
    cu_seqlens_kvcache = torch.cumsum(
        torch.cat([torch.tensor([0], dtype=torch.int32, device="cuda"), seqlens_kvcache]), dim=0
    ).to(torch.int32)

    max_num_blocks = num_batch * (num_seq_kv + block_size - 1) // block_size * 2
    kvcache_blocks = (seqlens_kvcache + block_size - 1) // block_size
    total_kvcache_blocks = sum(kvcache_blocks)
    max_kvcache_blocks = max(kvcache_blocks)
    max_seqlens_q = max(seqlens_q)
    max_seqlens_kvcache = max(seqlens_kvcache)

    kvcache = torch.randn(
        max_num_blocks, 2, block_size, num_head_kv, num_dim_qk, dtype=torch.bfloat16, device="cuda"
    )
    packed_block_ids = torch.randperm(max_num_blocks)[:total_kvcache_blocks].to(torch.int32).cuda()

    cu_blocks = 0
    block_ids = torch.empty(num_batch, max_kvcache_blocks, dtype=torch.int32, device="cuda")
    for i in range(num_batch):
        block_ids[i, : kvcache_blocks[i]] = packed_block_ids[
            cu_blocks : cu_blocks + kvcache_blocks[i]
        ]
        cu_blocks += kvcache_blocks[i]

    gt = gt_attention_func(
        q=q,
        k_cache=kvcache[:, 0, :, :],
        v_cache=kvcache[:, 1, :, :],
        cache_seqlens=seqlens_kvcache,
        page_table=block_ids,
        causal=True,
    )

    my = torch.empty_like(q.reshape(-1, num_head_q, num_dim_qk))
    hpc.attention_with_kvcache_prefill_bf16(
        q.reshape(-1, num_head_q, num_dim_qk),
        kvcache[:, 0, :, :, :],
        kvcache[:, 1, :, :, :],
        cu_seqlens_q,
        block_ids,
        seqlens_kvcache,
        max_seqlens_q,
        output=my,
    )

    gt = gt.reshape(-1, num_head_q, num_dim_v)

    assert allclose(gt, my, atol=0.016)


def _paged_case(q_lens, kv_lens, hq, hkv, dq, dv, block_size, layout="NHD", seed=2):
    torch.manual_seed(seed)
    b = len(q_lens)
    q = (torch.randn((sum(q_lens), hq, dq), device="cuda") / math.sqrt(dq)).to(torch.bfloat16)
    blocks = [(n + block_size - 1) // block_size for n in kv_lens]
    pool = sum(blocks) * 2 + 3
    kc = torch.randn((pool, block_size, hkv, dq), device="cuda").to(torch.bfloat16) / 4
    vc = torch.randn((pool, block_size, hkv, dv), device="cuda").to(torch.bfloat16)
    if layout == "HND":  # same logical shape, heads before tokens in memory
        kc = kc.transpose(1, 2).contiguous().transpose(1, 2)
        vc = vc.transpose(1, 2).contiguous().transpose(1, 2)
    order = torch.randperm(pool, device="cuda").to(torch.int32)
    table = torch.zeros((b, max(blocks)), dtype=torch.int32, device="cuda")
    used = 0
    for i, n in enumerate(blocks):
        table[i, :n] = order[used : used + n]
        used += n
    cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device="cuda")
    kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    out = hpc.attention_with_kvcache_prefill_bf16(q, kc, vc, cu, table, kv, max(q_lens))
    # fp32 reference with an explicit gather of every request's pages
    ref = torch.zeros((sum(q_lens), hq, dv), device="cuda")
    row = 0
    for i, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        pages = table[i, : blocks[i]].long()
        k = (
            kc[pages]
            .reshape(-1, hkv, dq)[:kl]
            .float()
            .transpose(0, 1)
            .repeat_interleave(hq // hkv, 0)
        )
        v = (
            vc[pages]
            .reshape(-1, hkv, dv)[:kl]
            .float()
            .transpose(0, 1)
            .repeat_interleave(hq // hkv, 0)
        )
        qi = q[row : row + ql].float().transpose(0, 1)
        s = qi @ k.transpose(1, 2) / math.sqrt(dq)
        mask = (
            torch.arange(kl, device="cuda")[None, :]
            > (kl - ql + torch.arange(ql, device="cuda"))[:, None]
        )
        ref[row : row + ql] = (F.softmax(s.masked_fill(mask, float("-inf")), -1) @ v).transpose(
            0, 1
        )
        row += ql
    return out, ref, (q, kc, vc, cu, table, kv)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("block_size", [16, 32, 64, 128, 48])
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ([1], [1]),
        ([1, 1, 1], [500, 17, 1025]),
        ([100, 7], [300, 7]),
        ([64, 130, 1], [64, 1000, 129]),
    ],
)
def test_kvcache_prefill_layouts_block_sizes_and_lengths(layout, block_size, q_lens, kv_lens):
    out, ref, _ = _paged_case(q_lens, kv_lens, 8, 2, 128, 128, block_size, layout)
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("hq,hkv", [(1, 1), (4, 1), (16, 2), (32, 4)])
def test_kvcache_prefill_gqa_ratios(hq, hkv):
    out, ref, _ = _paged_case([200, 33], [700, 33], hq, hkv, 128, 128, 64)
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("dq,dv", [(64, 64), (128, 64), (256, 256)])
def test_kvcache_prefill_head_dims(dq, dv):
    out, ref, _ = _paged_case([50, 20], [200, 20], 4, 1, dq, dv, 32)
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


def test_kvcache_prefill_without_prefix_equals_dense_prefill():
    # kv_len == q_len with the keys in pages must reproduce the dense kernel bit for bit.
    q_lens = [96, 40, 1]
    out, _, (q, kc, vc, cu, table, kv) = _paged_case(q_lens, q_lens, 8, 2, 128, 128, 16)
    blocks = [(n + 15) // 16 for n in q_lens]
    k = torch.cat(
        [kc[table[i, : blocks[i]].long()].reshape(-1, 2, 128)[: q_lens[i]] for i in range(3)]
    )
    v = torch.cat(
        [vc[table[i, : blocks[i]].long()].reshape(-1, 2, 128)[: q_lens[i]] for i in range(3)]
    )
    dense = hpc.attention_prefill_bf16(q, k, v, kv, cu, max(q_lens))
    assert torch.equal(out, dense)


def test_kvcache_prefill_ignores_stale_cache_beyond_kv_len():
    q_lens, kv_lens = [20], [50]
    out, ref, (q, kc, vc, cu, table, kv) = _paged_case(q_lens, kv_lens, 4, 1, 128, 128, 64)
    kc2, vc2 = kc.clone(), vc.clone()
    page = int(table[0, 0])
    kc2[page, 50:] = 1e4  # slots after the valid length hold garbage
    vc2[page, 50:] = 1e4
    again = hpc.attention_with_kvcache_prefill_bf16(q, kc2, vc2, cu, table, kv, 20)
    assert torch.equal(out, again)


def test_kvcache_prefill_cuda_graph_replay_with_new_lengths():
    out, ref, (q, kc, vc, cu, table, kv) = _paged_case([32, 32], [200, 200], 8, 2, 128, 128, 64)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            res = hpc.attention_with_kvcache_prefill_bf16(q, kc, vc, cu, table, kv, 32)
    kv.copy_(torch.tensor([150, 190], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    fresh = hpc.attention_with_kvcache_prefill_bf16(q, kc, vc, cu, table, kv, 32)
    assert torch.equal(res, fresh)


def test_kvcache_prefill_rejects_bad_arguments():
    out, ref, (q, kc, vc, cu, table, kv) = _paged_case([8], [8], 4, 1, 128, 128, 16)
    with pytest.raises(RuntimeError):
        hpc.attention_with_kvcache_prefill_bf16(q.float(), kc, vc, cu, table, kv, 8)
    with pytest.raises(RuntimeError):
        hpc.attention_with_kvcache_prefill_bf16(q, kc, vc, cu, table.long(), kv, 8)
    with pytest.raises(RuntimeError):
        hpc.attention_with_kvcache_prefill_bf16(q, kc[:, :, :, ::2], vc, cu, table, kv, 8)
    with pytest.raises(RuntimeError):
        hpc.attention_with_kvcache_prefill_bf16(q, kc, vc[:-1], cu, table, kv, 8)
    with pytest.raises(RuntimeError):
        hpc.attention_with_kvcache_prefill_bf16(q, kc, vc, cu[:1], table, kv, 8)
