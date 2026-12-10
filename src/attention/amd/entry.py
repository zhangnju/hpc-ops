# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_tensor, require

from .prefill import attention_kvcache_prefill_async, attention_prefill_async


SCHEMAS = (
    "attention_prefill_bf16(Tensor q, Tensor k, Tensor v, Tensor seqlens_q, Tensor cu_seqlens_q, "
    "int max_seqlens_q, Tensor? output) -> (Tensor)",
    "attention_with_kvcache_prefill_bf16(Tensor q, Tensor kcache, Tensor vcache, "
    "Tensor cu_seqlens_q, Tensor block_ids, Tensor num_seq_kvcache, int max_seqlens_q, "
    "Tensor? output) -> (Tensor)",
)


def _is_pow2(value):
    return value > 0 and value & (value - 1) == 0


def attention_prefill_bf16(q, k, v, seqlens_q, cu_seqlens_q, max_seqlens_q, output=None):
    """Causal self-attention over variable-length sequences, grouped-query, softmax scale 1/sqrt(Dqk)."""
    check_tensor(q, q, torch.bfloat16, "q")
    check_tensor(k, q, torch.bfloat16, "k")
    check_tensor(v, q, torch.bfloat16, "v")
    check_tensor(seqlens_q, q, torch.int32, "seqlens_q")
    check_tensor(cu_seqlens_q, q, torch.int32, "cu_seqlens_q")
    require(q.ndim == 3 and k.ndim == 3 and v.ndim == 3, "q, k and v must be [total_seq, heads, dim]")
    total, hq, dq = q.shape
    require(k.shape[0] == total and v.shape[0] == total, "q, k and v must share total_seq")
    require(k.shape[1] == v.shape[1] and k.shape[2] == dq, "k must be [total_seq, num_head_kv, dim_qk]")
    hkv, dv = k.shape[1], v.shape[2]
    require(hkv > 0 and hq % hkv == 0, "num_head_q must be a multiple of num_head_kv")
    require(_is_pow2(dq) and _is_pow2(dv) and 16 <= dq <= 256 and 16 <= dv <= 256, "head dims must be powers of two in [16, 256]")
    require(
        seqlens_q.ndim == 1 and cu_seqlens_q.shape == (seqlens_q.numel() + 1,),
        "seqlens_q must be [B] and cu_seqlens_q [B+1]",
    )
    require(max_seqlens_q >= 0, "max_seqlens_q must be non-negative")
    if output is None:
        output = torch.empty((total, hq, dv), device=q.device, dtype=torch.bfloat16)
    else:
        check_tensor(output, q, torch.bfloat16, "output")
        require(output.shape == (total, hq, dv), "output must be [total_seq, num_head_q, dim_v]")
    attention_prefill_async(q, k, v, seqlens_q, cu_seqlens_q, int(max_seqlens_q), output)
    return output


def attention_with_kvcache_prefill_bf16(
    q, kcache, vcache, cu_seqlens_q, block_ids, num_seq_kvcache, max_seqlens_q, output=None
):
    """Causal attention of the last q_len tokens of each request over its paged KV cache.

    num_seq_kvcache is each request's total KV length (the queries' own keys included, already in
    the cache); query i sits at position kv_len - q_len + i. kcache and vcache keep their logical
    [num_blocks, block_size, num_head_kv, dim] shape but may have any strides (NHD, HND, slices).
    """
    check_tensor(q, q, torch.bfloat16, "q")
    check_tensor(cu_seqlens_q, q, torch.int32, "cu_seqlens_q")
    check_tensor(block_ids, q, torch.int32, "block_ids")
    check_tensor(num_seq_kvcache, q, torch.int32, "num_seq_kvcache")
    for name, cache in (("kcache", kcache), ("vcache", vcache)):
        require(cache.is_cuda and cache.device == q.device, f"{name} must be on the same GPU as q")
        require(cache.dtype == torch.bfloat16, f"{name} must be bfloat16")
        require(cache.ndim == 4, f"{name} must be [num_blocks, block_size, num_head_kv, dim]")
        require(cache.stride(3) == 1, f"{name} must be contiguous along the head dimension")
    require(q.ndim == 3, "q must be [total_seq, num_head_q, dim_qk]")
    total, hq, dq = q.shape
    num_blocks, block_size, hkv, kdim = kcache.shape
    require(vcache.shape[:3] == kcache.shape[:3], "kcache and vcache must share their leading dims")
    require(kdim == dq, "q and kcache must share dim_qk")
    require(hkv > 0 and hq % hkv == 0, "num_head_q must be a multiple of num_head_kv")
    dv = vcache.shape[3]
    require(_is_pow2(dq) and _is_pow2(dv) and 16 <= dq <= 256 and 16 <= dv <= 256, "head dims must be powers of two in [16, 256]")
    batch = num_seq_kvcache.numel()
    require(num_seq_kvcache.ndim == 1 and cu_seqlens_q.shape == (batch + 1,), "cu_seqlens_q must be [B+1]")
    require(block_ids.ndim == 2 and block_ids.shape[0] == batch, "block_ids must be [B, max_blocks]")
    require(block_ids.stride(1) == 1, "block_ids rows must be contiguous")
    require(max_seqlens_q >= 0, "max_seqlens_q must be non-negative")
    if output is None:
        output = torch.empty((total, hq, dv), device=q.device, dtype=torch.bfloat16)
    else:
        check_tensor(output, q, torch.bfloat16, "output")
        require(output.shape == (total, hq, dv), "output must be [total_seq, num_head_q, dim_v]")
    attention_kvcache_prefill_async(
        q, kcache, vcache, cu_seqlens_q, block_ids, num_seq_kvcache, int(max_seqlens_q), output
    )
    return output


def register(library):
    implementations = {
        "attention_prefill_bf16": attention_prefill_bf16,
        "attention_with_kvcache_prefill_bf16": attention_with_kvcache_prefill_bf16,
    }
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
