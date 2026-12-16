# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_bf16, check_tensor, require

from .rope import rope_norm_store_kv_async


SCHEMAS = (
    "rope_norm_store_kv_fp8(Tensor! kcache, Tensor! vcache, Tensor qkv, Tensor cos_sin, Tensor num_seqlen_per_req, Tensor q_index, Tensor kvcache_indices, bool is_prefill, Tensor k_scale, Tensor v_scale, int quant_policy, int max_seqlens, float? upper_max, Tensor? q_scale_inv, Tensor? q_norm_weight, Tensor? k_norm_weight, Tensor? out_q=None, Tensor? out_k=None, Tensor? out_v=None, int qk_norm_policy=0, bool clear_tail=True) -> (Tensor, Tensor, Tensor)",
    "rope_norm_store_kv(Tensor! kcache, Tensor! vcache, Tensor qkv, Tensor cos_sin, Tensor num_seqlen_per_req, Tensor q_index, Tensor kvcache_indices, bool is_prefill, Tensor? q_norm_weight, Tensor? k_norm_weight, Tensor? out_q=None, Tensor? out_k=None, Tensor? out_v=None, int qk_norm_policy=0, bool clear_tail=True) -> Tensor",
)


def rope_norm_store_kv(
    kcache,
    vcache,
    qkv,
    cos_sin,
    num_seqlen_per_req,
    q_index,
    kvcache_indices,
    is_prefill,
    q_norm_weight,
    k_norm_weight,
    out_q=None,
    out_k=None,
    out_v=None,
    qk_norm_policy=0,
    clear_tail=True,
):
    check_bf16(qkv, qkv, "qkv")
    check_tensor(cos_sin, qkv, torch.float32, "cos_sin")
    check_tensor(num_seqlen_per_req, qkv, torch.int32, "num_seqlen_per_req")
    check_tensor(q_index, qkv, torch.int32, "q_index")
    check_tensor(kvcache_indices, qkv, torch.int32, "kvcache_indices")
    require(
        qkv.ndim == 2 and cos_sin.ndim == 2 and cos_sin.shape[1] == 128,
        "invalid RoPE input dimensions; head_dim must be 128",
    )
    require(
        num_seqlen_per_req.ndim == 1 and q_index.ndim == 1 and kvcache_indices.ndim == 2,
        "invalid request metadata dimensions",
    )
    for name, cache in (("key_cache", kcache), ("value_cache", vcache)):
        check_tensor(cache, qkv, torch.bfloat16, name, contiguous=False)
        require(cache.ndim == 4, "KV caches must be 4-D")
        require(
            cache.shape[3] == 128
            and cache.stride(3) == 1
            and cache.stride(2) == 128
            and cache.stride(1) == cache.shape[2] * 128
            and cache.stride(0) >= cache.shape[1] * cache.stride(1),
            "KV cache rows must be contiguous and non-overlapping",
        )
    require(
        kcache.shape == vcache.shape and kcache.shape[1] > 0,
        "K/V cache shapes must match and block_size must be positive",
    )
    requests = num_seqlen_per_req.shape[0]
    require(
        q_index.shape == (requests + 1,)
        and kvcache_indices.shape[0] == requests
        and (requests == 0 or kvcache_indices.shape[1] > 0),
        "request metadata shapes do not match",
    )
    kv_heads = kcache.shape[2]
    require(kv_heads > 0 and qkv.shape[1] % 128 == 0, "invalid QKV width")
    q_heads = qkv.shape[1] // 128 - 2 * kv_heads
    require(
        (q_heads, kv_heads) in ((8, 1), (64, 8)),
        "supported (Q heads, KV heads) are (8,1) and (64,8)",
    )
    require(qk_norm_policy in (0, 1, 2), "qk_norm_policy must be 0, 1 or 2")
    if qk_norm_policy:
        require(
            q_norm_weight is not None and k_norm_weight is not None,
            "Q/K norm weights are required for qk_norm_policy != 0",
        )
        for weight in (q_norm_weight, k_norm_weight):
            check_tensor(weight, qkv, torch.float32, "norm weight")
            require(weight.shape == (128,), "norm weight must have shape [128]")
    rows = qkv.shape[0]
    q = (
        out_q
        if out_q is not None
        else torch.empty((rows, q_heads, 128), device=qkv.device, dtype=qkv.dtype)
    )
    for output, heads in ((q, q_heads), (out_k, kv_heads), (out_v, kv_heads)):
        if output is not None:
            check_bf16(output, qkv, "output")
            require(output.shape == (rows, heads, 128), "output has an invalid shape")
    rope_norm_store_kv_async(
        kcache,
        vcache,
        qkv,
        cos_sin,
        num_seqlen_per_req,
        q_index,
        kvcache_indices,
        q_norm_weight,
        k_norm_weight,
        q,
        out_k,
        out_v,
        qk_norm_policy,
        clear_tail=clear_tail,
    )
    return q


def rope_norm_store_kv_fp8(
    kcache,
    vcache,
    qkv,
    cos_sin,
    num_seqlen_per_req,
    q_index,
    kvcache_indices,
    is_prefill,
    k_scale,
    v_scale,
    quant_policy,
    max_seqlens,
    upper_max,
    q_scale_inv,
    q_norm_weight,
    k_norm_weight,
    out_q=None,
    out_k=None,
    out_v=None,
    qk_norm_policy=0,
    clear_tail=True,
):
    """RoPE (+ optional QK RMSNorm) with FP8 output: Q quantized, K/V stored quantized in the cache.

    quant_policy 1 quantizes Q dynamically per token and head and returns the scales; 2 uses the
    caller's q_scale_inv and returns None for q_scale. K and V are multiplied by 1/k_scale and
    1/v_scale. Returns (q fp8, q_scale, split_k_flag), the last being zeros of shape [requests, kv heads].
    """
    fp8 = torch.float8_e4m3fn
    check_bf16(qkv, qkv, "qkv")
    check_tensor(cos_sin, qkv, torch.float32, "cos_sin")
    check_tensor(num_seqlen_per_req, qkv, torch.int32, "num_seqlen_per_req")
    check_tensor(q_index, qkv, torch.int32, "q_index")
    check_tensor(kvcache_indices, qkv, torch.int32, "kvcache_indices")
    check_tensor(k_scale, qkv, torch.float32, "k_scale")
    check_tensor(v_scale, qkv, torch.float32, "v_scale")
    require(
        k_scale.numel() == 1 and v_scale.numel() == 1, "k_scale and v_scale must contain 1 element"
    )
    require(quant_policy in (1, 2), "quant_policy must be 1 or 2")
    require(
        qkv.ndim == 2 and cos_sin.ndim == 2 and cos_sin.shape[1] == 128,
        "invalid RoPE input dimensions; head_dim must be 128",
    )
    require(
        num_seqlen_per_req.ndim == 1 and q_index.ndim == 1 and kvcache_indices.ndim == 2,
        "invalid request metadata dimensions",
    )
    for name, cache in (("key_cache", kcache), ("value_cache", vcache)):
        check_tensor(cache, qkv, fp8, name, contiguous=False)
        require(cache.ndim == 4, "KV caches must be 4-D")
        require(
            cache.shape[3] == 128
            and cache.stride(3) == 1
            and cache.stride(2) == 128
            and cache.stride(1) == cache.shape[2] * 128
            and cache.stride(0) >= cache.shape[1] * cache.stride(1),
            "KV cache rows must be contiguous and non-overlapping",
        )
    require(
        kcache.shape == vcache.shape and kcache.shape[1] > 0,
        "K/V cache shapes must match and block_size must be positive",
    )
    requests = num_seqlen_per_req.shape[0]
    require(
        q_index.shape == (requests + 1,)
        and kvcache_indices.shape[0] == requests
        and (requests == 0 or kvcache_indices.shape[1] > 0),
        "request metadata shapes do not match",
    )
    kv_heads = kcache.shape[2]
    require(kv_heads > 0 and qkv.shape[1] % 128 == 0, "invalid QKV width")
    q_heads = qkv.shape[1] // 128 - 2 * kv_heads
    require(
        (q_heads, kv_heads) in ((8, 1), (64, 8)),
        "supported (Q heads, KV heads) are (8,1) and (64,8)",
    )
    require(qk_norm_policy in (0, 1, 2), "qk_norm_policy must be 0, 1 or 2")
    if qk_norm_policy:
        require(
            q_norm_weight is not None and k_norm_weight is not None,
            "Q/K norm weights are required for qk_norm_policy != 0",
        )
        for weight in (q_norm_weight, k_norm_weight):
            check_tensor(weight, qkv, torch.float32, "norm weight")
            require(weight.shape == (128,), "norm weight must have shape [128]")
    limit = 448.0 if upper_max is None else float(upper_max)
    require(0 < limit <= 448.0, "upper_max should not be larger than fp8_max")
    if quant_policy == 2:
        require(q_scale_inv is not None, "q_scale_inv is required when quant_policy=2")
        check_tensor(q_scale_inv, qkv, torch.float32, "q_scale_inv")
        require(q_scale_inv.numel() == 1, "q_scale_inv must contain 1 element")
    rows = qkv.shape[0]
    device = qkv.device
    q = out_q if out_q is not None else torch.empty((rows, q_heads, 128), device=device, dtype=fp8)
    for name, output, heads in (
        ("out_q", q, q_heads),
        ("out_k", out_k, kv_heads),
        ("out_v", out_v, kv_heads),
    ):
        if output is not None:
            check_tensor(output, qkv, fp8, name)
            require(output.shape == (rows, heads, 128), f"{name} has an invalid shape")
    scale_pad = 0
    q_scale = None  # static quantization returns no scale (an undefined tensor, None in Python)
    if quant_policy == 1:
        if is_prefill:
            scale_pad = (int(max_seqlens) + 127) // 128 * 128
            q_scale = torch.empty(
                (requests, q_heads, scale_pad), device=device, dtype=torch.float32
            )
        else:
            q_scale = torch.empty((rows, q_heads), device=device, dtype=torch.float32)
    split_k_flag = torch.empty(
        (requests, kv_heads), device=device, dtype=torch.int32
    )  # cleared by the kernel
    rope_norm_store_kv_async(
        kcache,
        vcache,
        qkv,
        cos_sin,
        num_seqlen_per_req,
        q_index,
        kvcache_indices,
        q_norm_weight,
        k_norm_weight,
        q,
        out_k,
        out_v,
        qk_norm_policy,
        quant=quant_policy,
        is_prefill=bool(is_prefill),
        clear_tail=clear_tail,
        q_scale=q_scale,
        q_scale_inv=q_scale_inv,
        k_scale=k_scale,
        v_scale=v_scale,
        upper_max=limit,
        scale_pad=scale_pad,
        split_flag=split_k_flag if requests else None,
    )
    return q, q_scale, split_k_flag


def register(library):
    implementations = {
        "rope_norm_store_kv": rope_norm_store_kv,
        "rope_norm_store_kv_fp8": rope_norm_store_kv_fp8,
    }
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
