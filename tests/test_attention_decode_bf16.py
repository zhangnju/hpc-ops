import sys
import os
import pytest
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import hpc
import torch
import math
import torch.nn.functional as F
from utils import allclose


def ref_attn_with_paged_kvcache_func(
    q, k, v, kvcache, block_ids, nblocks, seqlenq, cu_seqlenq, num_seq_kvcache
):

    num_batch = seqlenq.shape[0]
    num_head_q = q.shape[1]
    num_head_kv = k.shape[1]
    head_dim = v.shape[2]
    block_size = kvcache.shape[2]
    head_per_group = num_head_q // num_head_kv
    q = q.reshape(num_batch, -1, num_head_q, head_dim)
    output = torch.empty_like(q)
    for bi in range(num_batch):
        q_batch = q[bi].transpose(0, 1).float()  # [num_heads, sq, head_dim]
        blk_ids = block_ids[bi, : nblocks[bi]]
        seqlen = seqlenq[bi] + num_seq_kvcache[bi]
        k_batch = (
            kvcache[blk_ids, 0, :, :, :]
            .reshape(-1, num_head_kv, head_dim)
            .transpose(0, 1)[:, :seqlen, :]
            .repeat_interleave(head_per_group, dim=0)
        ).float()
        v_batch = (
            kvcache[blk_ids, 1, :, :, :]
            .reshape(-1, num_head_kv, head_dim)
            .transpose(0, 1)[:, :seqlen, :]
            .repeat_interleave(head_per_group, dim=0)
        ).float()

        p = q_batch @ k_batch.transpose(-1, -2)
        p = p / math.sqrt(head_dim)
        causal_mask = torch.ones(
            seqlenq[bi], seqlen - seqlenq[bi], device=q.device, dtype=torch.bool
        )
        tail_causal_mask = torch.tril(
            torch.ones(seqlenq[bi], seqlenq[bi], device=q.device, dtype=torch.bool)
        )
        causal_mask = torch.cat([causal_mask, tail_causal_mask], dim=-1).unsqueeze(0)

        p = p.masked_fill(~causal_mask, float("-inf"))
        attn_weights = F.softmax(p, dim=-1)
        y = torch.matmul(attn_weights, v_batch)
        output[bi] = y.transpose(0, 1)

    return output.reshape(-1, num_head_q, head_dim)


def attention_decode_bf16_test_func(
    num_batch,
    num_seq_q,
    max_seq_kv,
    block_size,
    kv_head_q_head,
    head_dim,
    new_kv_included,
    use_output,
    splitk,
    use_dynamic_sched,
    kvcache_shape,
):
    torch.manual_seed(41)
    torch.cuda.manual_seed(41)

    num_head_kv, num_head_q = kv_head_q_head

    num_dim_qk = head_dim
    num_dim_v = head_dim
    max_num_blocks = int(num_batch * max_seq_kv // block_size * 1.2)

    q = torch.randn(
        (num_batch * num_seq_q, num_head_q, num_dim_qk), dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(num_dim_qk)
    k = torch.randn(
        (num_batch * num_seq_q, num_head_kv, num_dim_qk), dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(num_dim_qk)
    v = torch.randn(
        (num_batch * num_seq_q, num_head_kv, num_dim_v), dtype=torch.bfloat16, device="cuda"
    )

    num_seq_kvcache = torch.randint(1, max_seq_kv, (num_batch,), dtype=torch.int32, device="cuda")

    task_map = None
    if use_dynamic_sched:
        task_map_for_cpu = hpc.get_attention_decode_task_workspace(
            num_batch, max_seq_kv + num_seq_q, num_head_kv, min_process_len=64
        )
        task_map_for_cuda = hpc.get_attention_decode_task_workspace(
            num_batch, max_seq_kv + num_seq_q, num_head_kv, min_process_len=64
        )

        hpc.assign_attention_decode_task(
            num_seq_kvcache.cpu() + num_seq_q,
            task_map_for_cpu,
            num_head_kv,
            num_seq_q,
            new_kv_included,
            min_process_len=64,
        )

        hpc.assign_attention_decode_task(
            num_seq_kvcache + num_seq_q,
            task_map_for_cuda,
            num_head_kv,
            num_seq_q,
            new_kv_included,
            min_process_len=64,
        )

        num_total_ctas = task_map_for_cuda.view(torch.int32)[1]

        sched_need_byte_size = (task_map_for_cpu.view(torch.int32)[0] * num_total_ctas + 1) * 48 + (
            num_batch * num_head_kv * 4 + 47
        ) // 48 * 48
        assert torch.allclose(
            task_map_for_cpu[:sched_need_byte_size], task_map_for_cuda[:sched_need_byte_size]
        )

        task_map = task_map_for_cuda
        # hpc.print_attention_decode_task(task_map)

    nblocks = (num_seq_kvcache + num_seq_q + block_size - 1) // block_size
    total_blocks = sum(nblocks)
    kvcache = torch.randn(
        max_num_blocks, 2, block_size, num_head_kv, num_dim_qk, dtype=torch.bfloat16, device="cuda"
    )

    if kvcache_shape == "HND":
        kvcache = kvcache.permute(0, 1, 3, 2, 4).contiguous().permute(0, 1, 3, 2, 4)

    packed_block_ids = torch.randperm(max_num_blocks)[:total_blocks].to(torch.int32).cuda()

    max_num_block2 = max(nblocks)
    block_ids = torch.empty(num_batch, max_num_block2, dtype=torch.int32, device="cuda")
    seqlenq = torch.tensor([num_seq_q] * num_batch, dtype=torch.int32, device="cuda")
    cu_seqlenq = torch.cumsum(seqlenq, dtype=torch.int32, dim=0)

    cu_blocks = 0
    for i in range(num_batch):
        block_ids[i, : nblocks[i]] = packed_block_ids[cu_blocks : cu_blocks + nblocks[i]]
        cu_blocks += nblocks[i]
        for sqi in range(seqlenq[i]):
            si = sqi + num_seq_kvcache[i]
            blk_id = si // block_size
            slot_id = si % block_size
            kvcache[block_ids[i, blk_id], 0, slot_id] = k.reshape(
                num_batch, num_seq_q, num_head_kv, num_dim_qk
            )[i, sqi]
            kvcache[block_ids[i, blk_id], 1, slot_id] = v.reshape(
                num_batch, num_seq_q, num_head_kv, num_dim_qk
            )[i, sqi]

    gt = ref_attn_with_paged_kvcache_func(
        q, k, v, kvcache, block_ids, nblocks, seqlenq, cu_seqlenq, num_seq_kvcache
    )

    if use_output:
        my = torch.empty_like(q)
        hpc.attention_decode_bf16(
            q,
            kvcache[:, 0, :, :, :],
            kvcache[:, 1, :, :, :],
            block_ids,
            num_seq_kvcache + num_seq_q if new_kv_included else num_seq_kvcache,
            mtp=num_seq_q - 1,
            new_kv_included=new_kv_included,
            splitk=splitk,
            task_map=task_map,
            output=my,
        )
    else:
        num_seq_kvcache_input = num_seq_kvcache + num_seq_q if new_kv_included else num_seq_kvcache
        my = hpc.attention_decode_bf16(
            q,
            kvcache[:, 0, :, :, :],
            kvcache[:, 1, :, :, :],
            block_ids,
            num_seq_kvcache_input,
            mtp=num_seq_q - 1,
            new_kv_included=new_kv_included,
            splitk=splitk,
            task_map=task_map,
        )

    print("\ngt\n")
    print(gt[0, :, :])
    print("\nmy\n")
    print(my[0, :, :])

    assert allclose(my, gt, atol=0.016)


@pytest.mark.parametrize("num_batch", [1, 16, 200])
@pytest.mark.parametrize("num_seq_q", [1, 2, 3])
@pytest.mark.parametrize("max_seq_kv", [1024, 4096])
@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("kv_head_q_head", [(1, 8), (4, 32)])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("new_kv_included", [True])
@pytest.mark.parametrize("use_output", [False])
@pytest.mark.parametrize("splitk", [True])
@pytest.mark.parametrize("use_dynamic_sched", [False, True])
@pytest.mark.parametrize("kvcache_shape", ["NHD", "HND"])
def test_attn_bf16_sm90(
    num_batch,
    num_seq_q,
    max_seq_kv,
    block_size,
    kv_head_q_head,
    head_dim,
    new_kv_included,
    use_output,
    splitk,
    use_dynamic_sched,
    kvcache_shape,
):
    attention_decode_bf16_test_func(
        num_batch,
        num_seq_q,
        max_seq_kv,
        block_size,
        kv_head_q_head,
        head_dim,
        new_kv_included,
        use_output,
        splitk,
        use_dynamic_sched,
        kvcache_shape,
    )


def _decode_case(num_batch, ntok, kv_before, hq, hkv, dim, block_size, layout="NHD", seed=3):
    """Cache with the new tokens already written; returns inputs and an fp32 reference."""
    torch.manual_seed(seed)
    totals = [n + ntok for n in kv_before]
    blocks = [(n + block_size - 1) // block_size for n in totals]
    pool = sum(blocks) + 5
    kc = (torch.randn((pool, block_size, hkv, dim), device="cuda") / 4).to(torch.bfloat16)
    vc = torch.randn((pool, block_size, hkv, dim), device="cuda").to(torch.bfloat16)
    if layout == "HND":
        kc = kc.transpose(1, 2).contiguous().transpose(1, 2)
        vc = vc.transpose(1, 2).contiguous().transpose(1, 2)
    perm = torch.randperm(pool, device="cuda").to(torch.int32)
    table = torch.zeros((num_batch, max(blocks)), dtype=torch.int32, device="cuda")
    used = 0
    for i, n in enumerate(blocks):
        table[i, :n] = perm[used : used + n]
        used += n
    q = (torch.randn((num_batch * ntok, hq, dim), device="cuda") / math.sqrt(dim)).to(
        torch.bfloat16
    )
    ref = torch.zeros((num_batch * ntok, hq, dim), device="cuda")
    for i in range(num_batch):
        pages = table[i, : blocks[i]].long()
        k = (
            kc[pages]
            .reshape(-1, hkv, dim)[: totals[i]]
            .float()
            .transpose(0, 1)
            .repeat_interleave(hq // hkv, 0)
        )
        v = (
            vc[pages]
            .reshape(-1, hkv, dim)[: totals[i]]
            .float()
            .transpose(0, 1)
            .repeat_interleave(hq // hkv, 0)
        )
        qi = q[i * ntok : (i + 1) * ntok].float().transpose(0, 1)
        s = qi @ k.transpose(1, 2) / math.sqrt(dim)
        mask = (
            torch.arange(totals[i], device="cuda")[None, :]
            > (kv_before[i] + torch.arange(ntok, device="cuda"))[:, None]
        )
        ref[i * ntok : (i + 1) * ntok] = (
            F.softmax(s.masked_fill(mask, float("-inf")), -1) @ v
        ).transpose(0, 1)
    return q, kc, vc, table, torch.tensor(kv_before, dtype=torch.int32, device="cuda"), ref


@pytest.mark.parametrize("splitk", [True, False])
@pytest.mark.parametrize("new_kv_included", [True, False])
@pytest.mark.parametrize("mtp", [0, 1, 4])
@pytest.mark.parametrize("hq,hkv", [(8, 1), (32, 4), (16, 16), (4, 2)])
def test_decode_modes_mtp_and_head_ratios(splitk, new_kv_included, mtp, hq, hkv):
    ntok = mtp + 1
    kv_before = [1, 63, 64, 65, 700, 3000]
    q, kc, vc, table, kv, ref = _decode_case(len(kv_before), ntok, kv_before, hq, hkv, 128, 64)
    given = kv + ntok if new_kv_included else kv
    out = hpc.attention_decode_bf16(
        q, kc, vc, table, given, mtp=mtp, new_kv_included=new_kv_included, splitk=splitk
    )
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("block_size", [16, 32, 48, 64, 128])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_decode_block_sizes_and_layouts(block_size, layout):
    q, kc, vc, table, kv, ref = _decode_case(
        5, 2, [10, 200, 513, 31, 1999], 16, 2, 128, block_size, layout
    )
    out = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=1, new_kv_included=False)
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_decode_head_dims(dim):
    q, kc, vc, table, kv, ref = _decode_case(3, 1, [40, 900, 17], 8, 2, dim, 64)
    out = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=0, new_kv_included=False)
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)


def test_decode_matches_paged_prefill_kernel():
    q, kc, vc, table, kv, ref = _decode_case(4, 3, [120, 5, 700, 64], 32, 4, 128, 64)
    cu = torch.arange(5, device="cuda").to(torch.int32) * 3
    dec = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=2, new_kv_included=False)
    pre = hpc.attention_with_kvcache_prefill_bf16(q, kc, vc, cu, table, kv + 3, 3)
    assert torch.allclose(dec.float(), pre.float(), atol=0.02, rtol=0.02)


def test_decode_split_count_does_not_change_the_result_much():
    # More KV segments change only the order of the reduction.
    q, kc, vc, table, kv, ref = _decode_case(2, 1, [2900, 3500], 32, 4, 128, 64)
    a = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=0, splitk=True)
    b = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=0, splitk=False)
    assert torch.allclose(a.float(), b.float(), atol=0.01, rtol=0.01)
    assert torch.allclose(a.float(), ref, atol=0.02, rtol=0.02)


def test_decode_ignores_garbage_beyond_the_valid_length():
    q, kc, vc, table, kv, ref = _decode_case(2, 1, [30, 90], 8, 1, 128, 64)
    kc2, vc2 = kc.clone(), vc.clone()
    for i, n in enumerate([31, 91]):
        page, slot = int(table[i, n // 64]), n % 64
        kc2[page, slot:] = 1e4
        vc2[page, slot:] = 1e4
    out = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=0)
    again = hpc.attention_decode_bf16(q, kc2, vc2, table, kv, mtp=0)
    assert torch.equal(out, again)


def test_decode_cuda_graph_replay_with_new_lengths():
    q, kc, vc, table, kv, ref = _decode_case(8, 2, [500] * 8, 32, 4, 128, 64)
    hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=1)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=1)
    kv.copy_(torch.tensor([100, 200, 300, 400, 450, 10, 1, 499], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=1))


def test_decode_accepts_scheduler_buffers_and_empty_batch():
    q, kc, vc, table, kv, ref = _decode_case(3, 1, [50, 60, 70], 8, 1, 128, 64)
    task_map = hpc.get_attention_decode_task_workspace(3, 200, 1, min_process_len=64)
    hpc.assign_attention_decode_task(kv + 1, task_map, 1, 0, True, min_process_len=64)
    flag = torch.zeros(16, dtype=torch.int32, device="cuda")
    out = hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=0, task_map=task_map, split_flag=flag)
    assert torch.allclose(out.float(), ref, atol=0.02, rtol=0.02)
    empty = hpc.attention_decode_bf16(q[:0], kc, vc, table[:0], kv[:0], mtp=0)
    assert empty.shape == (0, 8, 128)


def test_assign_attention_decode_task_cpu_and_gpu_agree_and_keep_workspace_geometry():
    lens = torch.tensor([100, 1, 5000, 64], dtype=torch.int32)
    host = hpc.get_attention_decode_task_workspace(4, 5100, 2, min_process_len=128)
    dev = hpc.get_attention_decode_task_workspace(4, 5100, 2, min_process_len=128)
    geometry = host.view(torch.int32)[2:5].clone()
    hpc.assign_attention_decode_task(lens, host, 2, 0, True, min_process_len=128)
    hpc.assign_attention_decode_task(lens.cuda(), dev, 2, 0, True, min_process_len=128)
    assert torch.equal(host.view(torch.int32)[2:5], geometry)  # allocator fields untouched
    assert torch.equal(host.cpu(), dev.cpu())
    table = dev[48 : 48 + 4 * 2 * 4].view(torch.int32).cpu().reshape(4, 2)
    assert table[:, 0].tolist() == [1, 1, 40, 1] and torch.equal(table[:, 0], table[:, 1])


def test_decode_rejects_bad_arguments():
    q, kc, vc, table, kv, ref = _decode_case(2, 1, [20, 30], 8, 1, 128, 64)
    with pytest.raises(RuntimeError):
        hpc.attention_decode_bf16(q.float(), kc, vc, table, kv, mtp=0)
    with pytest.raises(RuntimeError):
        hpc.attention_decode_bf16(q, kc, vc, table, kv, mtp=1)  # rows != batch * (mtp + 1)
    with pytest.raises(RuntimeError):
        hpc.attention_decode_bf16(q, kc, vc, table.long(), kv, mtp=0)
    with pytest.raises(RuntimeError):
        hpc.attention_decode_bf16(q, kc, vc, table, kv[:1], mtp=0)
    with pytest.raises(RuntimeError):
        hpc.attention_decode_bf16(q, kc[:, :, :, ::2], vc, table, kv, mtp=0)
