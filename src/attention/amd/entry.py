# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_tensor, require

from .decode import attention_decode_async
from .decode_fp8 import attention_decode_fp8_async
from .prefill import attention_kvcache_prefill_async, attention_prefill_async
from .prefill_fp8 import attention_kvcache_prefill_fp8_async


SCHEMAS = (
    "attention_prefill_bf16(Tensor q, Tensor k, Tensor v, Tensor seqlens_q, Tensor cu_seqlens_q, "
    "int max_seqlens_q, Tensor? output) -> (Tensor)",
    "attention_with_kvcache_prefill_bf16(Tensor q, Tensor kcache, Tensor vcache, "
    "Tensor cu_seqlens_q, Tensor block_ids, Tensor num_seq_kvcache, int max_seqlens_q, "
    "Tensor? output) -> (Tensor)",
    "attention_with_kvcache_prefill_fp8(Tensor q, Tensor kcache, Tensor vcache, Tensor qscale, "
    "Tensor kscale, Tensor vscale, Tensor cu_seqlens_q, Tensor block_ids, "
    "Tensor num_seq_kvcache, int max_seqlens_q, int quant_type, Tensor? output) -> (Tensor)",
    "attention_with_kvcache_blocksparse_prefill_fp8(Tensor q, Tensor kcache, Tensor vcache, "
    "Tensor qscale, Tensor kscale, Tensor vscale, Tensor cu_seqlens_q, Tensor block_ids, "
    "Tensor num_seq_kvcache, int max_seqlens_q, int quant_type, Tensor? block_mask, "
    "Tensor? output) -> (Tensor)",
    "attention_decode_bf16(Tensor q, Tensor! kcache, Tensor! vcache, Tensor block_ids, "
    "Tensor num_seq_kvcache, int mtp, bool new_kv_included, bool use_splitk, Tensor? task_map, "
    "Tensor? split_flag, Tensor? output) -> (Tensor)",
    "attention_decode_fp8(Tensor q, Tensor! kcache, Tensor! vcache, Tensor block_ids, "
    "Tensor num_seq_kvcache, Tensor qscale, Tensor kscale, Tensor vscale, int mtp, "
    "bool new_kv_included, int quant_type, bool use_splitk, Tensor? task_map, "
    "Tensor? split_flag, Tensor? output) -> (Tensor)",
    "assign_attention_decode_task(Tensor num_seq_kvcache, int num_head_kv, int num_seq_q, "
    "bool new_kv_included, int min_process_len, Tensor? task_map) -> (Tensor)",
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
    require(
        q.ndim == 3 and k.ndim == 3 and v.ndim == 3, "q, k and v must be [total_seq, heads, dim]"
    )
    total, hq, dq = q.shape
    require(k.shape[0] == total and v.shape[0] == total, "q, k and v must share total_seq")
    require(
        k.shape[1] == v.shape[1] and k.shape[2] == dq, "k must be [total_seq, num_head_kv, dim_qk]"
    )
    hkv, dv = k.shape[1], v.shape[2]
    require(hkv > 0 and hq % hkv == 0, "num_head_q must be a multiple of num_head_kv")
    require(
        _is_pow2(dq) and _is_pow2(dv) and 16 <= dq <= 256 and 16 <= dv <= 256,
        "head dims must be powers of two in [16, 256]",
    )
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
    require(
        _is_pow2(dq) and _is_pow2(dv) and 16 <= dq <= 256 and 16 <= dv <= 256,
        "head dims must be powers of two in [16, 256]",
    )
    batch = num_seq_kvcache.numel()
    require(
        num_seq_kvcache.ndim == 1 and cu_seqlens_q.shape == (batch + 1,),
        "cu_seqlens_q must be [B+1]",
    )
    require(
        block_ids.ndim == 2 and block_ids.shape[0] == batch, "block_ids must be [B, max_blocks]"
    )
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


_TASK_HEADER_BYTES = 48


def _validate_cache(name, cache, q):
    require(cache.is_cuda and cache.device == q.device, f"{name} must be on the same GPU as q")
    require(cache.dtype == torch.bfloat16, f"{name} must be bfloat16")
    require(cache.ndim == 4, f"{name} must be [num_blocks, block_size, num_head_kv, dim]")
    require(cache.stride(3) == 1, f"{name} must be contiguous along the head dimension")


def attention_decode_bf16(
    q,
    kcache,
    vcache,
    block_ids,
    num_seq_kvcache,
    mtp,
    new_kv_included,
    use_splitk,
    task_map=None,
    split_flag=None,
    output=None,
):
    """Decode attention over a paged KV cache with mtp + 1 query tokens per request.

    The new tokens' K/V are already in the cache. num_seq_kvcache is the length before them
    (or including them when new_kv_included). The KV range is split over several programs and
    merged afterwards; the split depends only on static sizes, so the op is graph-capturable.
    task_map and split_flag are CUDA scheduling buffers: accepted, validated and not used.
    """
    check_tensor(q, q, torch.bfloat16, "q")
    check_tensor(block_ids, q, torch.int32, "block_ids")
    check_tensor(num_seq_kvcache, q, torch.int32, "num_seq_kvcache")
    _validate_cache("kcache", kcache, q)
    _validate_cache("vcache", vcache, q)
    require(mtp >= 0, "mtp must be non-negative")
    require(q.ndim == 3, "q must be [num_batch * (mtp + 1), num_head_q, dim_qk]")
    total, hq, dq = q.shape
    hkv, kdim = kcache.shape[2], kcache.shape[3]
    require(vcache.shape[:3] == kcache.shape[:3], "kcache and vcache must share their leading dims")
    require(kdim == dq, "q and kcache must share dim_qk")
    require(hkv > 0 and hq % hkv == 0, "num_head_q must be a multiple of num_head_kv")
    dv = vcache.shape[3]
    require(
        _is_pow2(dq) and _is_pow2(dv) and 16 <= dq <= 256 and 16 <= dv <= 256,
        "head dims must be powers of two in [16, 256]",
    )
    batch = num_seq_kvcache.numel()
    require(num_seq_kvcache.ndim == 1, "num_seq_kvcache must be [num_batch]")
    require(total == batch * (mtp + 1), "q must have num_batch * (mtp + 1) rows")
    require(
        block_ids.ndim == 2 and block_ids.shape[0] == batch,
        "block_ids must be [num_batch, max_blocks]",
    )
    require(block_ids.stride(1) == 1, "block_ids rows must be contiguous")
    for name, buffer in (("task_map", task_map), ("split_flag", split_flag)):
        require(
            buffer is None or (buffer.is_cuda and buffer.is_contiguous()),
            f"{name} must be a contiguous CUDA tensor",
        )
    if output is None:
        output = torch.empty((total, hq, dv), device=q.device, dtype=torch.bfloat16)
    else:
        check_tensor(output, q, torch.bfloat16, "output")
        require(
            output.shape == (total, hq, dv),
            "output must be [num_batch * (mtp + 1), num_head_q, dim_v]",
        )
    attention_decode_async(
        q,
        kcache,
        vcache,
        block_ids,
        num_seq_kvcache,
        int(mtp),
        bool(new_kv_included),
        bool(use_splitk),
        output,
    )
    return output


def attention_decode_fp8(
    q,
    kcache,
    vcache,
    block_ids,
    num_seq_kvcache,
    qscale,
    kscale,
    vscale,
    mtp,
    new_kv_included,
    quant_type,
    use_splitk,
    task_map=None,
    split_flag=None,
    output=None,
):
    """FP8 decode over the paged cache; same positions and masking as attention_decode_bf16.

    quant_type 1: q per (request, head), k and v per tensor. quant_type 0: q as above, k per token
    with the fp32 scales given as a float8 byte view of the rows stored after the token rows
    (4*BS bytes per head), v per head.
    """
    fp8 = torch.float8_e4m3fn
    check_tensor(q, q, fp8, "q")
    check_tensor(block_ids, q, torch.int32, "block_ids")
    check_tensor(num_seq_kvcache, q, torch.int32, "num_seq_kvcache")
    check_tensor(qscale, q, torch.float32, "qscale", contiguous=False)
    check_tensor(vscale, q, torch.float32, "vscale")
    for name, cache in (("kcache", kcache), ("vcache", vcache)):
        require(cache.is_cuda and cache.device == q.device, f"{name} must be on the same GPU as q")
        require(cache.dtype == fp8, f"{name} must be float8_e4m3fn")
        require(cache.ndim == 4, f"{name} must be [num_blocks, block_size, num_head_kv, dim]")
        require(cache.stride(3) == 1, f"{name} must be contiguous along the head dimension")
    require(quant_type in (_QUANT_K_PER_TOKEN, _QUANT_K_PER_TENSOR), "unsupported quant_type")
    require(mtp >= 0, "mtp must be non-negative")
    require(q.ndim == 3, "q must be [num_batch * (mtp + 1), num_head_q, dim_qk]")
    total, hq, dq = q.shape
    hkv = kcache.shape[2]
    dv = vcache.shape[3]
    require(kcache.shape[3] == dq and vcache.shape[2] == hkv, "caches must match q")
    require(hkv > 0 and hq % hkv == 0, "num_head_q must be a multiple of num_head_kv")
    require(
        _is_pow2(dq) and _is_pow2(dv) and 32 <= dq <= 256 and 32 <= dv <= 256,
        "head dims must be powers of two in [32, 256]",
    )
    batch = num_seq_kvcache.numel()
    require(total == batch * (mtp + 1), "q must have num_batch * (mtp + 1) rows")
    require(
        block_ids.ndim == 2 and block_ids.shape[0] == batch and block_ids.stride(1) == 1,
        "block_ids must be [num_batch, max_blocks]",
    )
    require(
        qscale.ndim == 2
        and qscale.shape[0] >= batch
        and qscale.shape[1] == hq
        and qscale.stride(1) == 1,
        "qscale must be [num_batch, num_head_q]",
    )
    k_per_token = quant_type == _QUANT_K_PER_TOKEN
    block_size = kcache.shape[1]
    if k_per_token:
        require(vscale.numel() == hkv, "vscale must have one element per kv head")
        # The fp32 key scales arrive as a float8 byte view of the rows kept after the token rows.
        require(
            kscale.is_cuda and kscale.device == q.device and kscale.dtype == torch.float8_e4m3fn,
            "kscale must be the float8 byte view of the per-token scales",
        )
        require(
            kscale.ndim == 4 and kscale.shape[2] == hkv and kscale.shape[3] == dq,
            "kscale must be [num_blocks, 4*block_size/dim, num_head_kv, dim]",
        )
        require(
            kscale.shape[1] * dq == 4 * block_size and kscale.shape[0] >= kcache.shape[0],
            "kscale must hold 4 bytes per cached token",
        )
        require(kscale.stride(3) == 1, "kscale must be contiguous along its last dimension")
        kscale_arg = kscale
    else:
        require(
            kscale.dtype == torch.float32 and kscale.numel() == 1 and kscale.is_cuda,
            "kscale must hold one float32",
        )
        require(vscale.numel() == 1, "vscale must hold one element")
        kscale_arg = kscale
    if output is None:
        output = torch.empty((total, hq, dv), device=q.device, dtype=torch.bfloat16)
    else:
        check_tensor(output, q, torch.bfloat16, "output")
        require(
            output.shape == (total, hq, dv),
            "output must be [num_batch * (mtp + 1), num_head_q, dim_v]",
        )
    attention_decode_fp8_async(
        q,
        kcache,
        vcache,
        block_size,
        qscale,
        kscale_arg,
        vscale,
        block_ids,
        num_seq_kvcache,
        int(mtp),
        bool(new_kv_included),
        bool(use_splitk),
        k_per_token,
        output,
    )
    return output


def assign_attention_decode_task(
    num_seq_kvcache, num_head_kv, num_seq_q, new_kv_included, min_process_len, task_map=None
):
    """Fill the task_map for the CUDA scheduler's API; written in torch so CPU and GPU agree.

    Layout (AMD): 48-byte header of int32s [0] = 0 task records, [1] = total segments,
    [5] = longest segment count, then one int32 segment count per (request, kv head), zero padded
    to a multiple of 48 bytes. Header words 2-4 belong to the workspace allocator and are left
    alone. The AMD decode kernel derives its own split and does not read the table.
    """
    require(min_process_len > 0 and num_head_kv > 0, "invalid scheduling parameters")
    device = num_seq_kvcache.device
    lengths = num_seq_kvcache.to(torch.int64) + (0 if new_kv_included else num_seq_q)
    chunks = ((lengths + min_process_len - 1) // min_process_len).clamp(min=1).to(torch.int32)
    table = chunks.reshape(-1, 1).expand(-1, num_head_kv).reshape(-1).contiguous()
    table_bytes = (
        (table.numel() * 4 + _TASK_HEADER_BYTES - 1) // _TASK_HEADER_BYTES * _TASK_HEADER_BYTES
    )
    size = _TASK_HEADER_BYTES + table_bytes
    if task_map is None:
        task_map = torch.zeros(size, device=device, dtype=torch.int8)
    else:
        require(task_map.dtype == torch.int8 and task_map.numel() >= size, "task_map is too small")
        require(task_map.device == device, "task_map must live with num_seq_kvcache")
    # Only the fields owned here are written: get_attention_decode_task_workspace keeps the
    # geometry (heads, max batch, size) in header words 2-4, which must survive.
    header = task_map[:_TASK_HEADER_BYTES].view(torch.int32)
    header[0] = 0
    header[1] = table.sum() if table.numel() else 0
    header[5] = table.max() if table.numel() else 0
    end = _TASK_HEADER_BYTES + table.numel() * 4
    if table.numel():
        task_map[_TASK_HEADER_BYTES:end].view(torch.int32).copy_(table)
    task_map[end : _TASK_HEADER_BYTES + table_bytes].zero_()  # padding, and any stale longer table
    return task_map


# QuantType values the FP8 attention ops support (hpc.QuantType).
_QUANT_K_PER_TOKEN = 0  # q per token+head, k per token+head, v per head
_QUANT_K_PER_TENSOR = 1  # q per token+head, k and v per tensor


def _fp8_scales(quant_type, qscale, kscale, vscale, q, hkv):
    """Validate the scale tensors for a quant mode; returns (k_per_token, kscale as fp32)."""
    require(quant_type in (_QUANT_K_PER_TOKEN, _QUANT_K_PER_TENSOR), "unsupported quant_type")
    check_tensor(qscale, q, torch.float32, "qscale", contiguous=False)
    require(
        qscale.ndim == 3 and qscale.stride(2) == 1,
        "qscale must be [num_batch, num_head_q, max_seqlens_q_pad]",
    )
    if quant_type == _QUANT_K_PER_TENSOR:
        check_tensor(kscale, q, torch.float32, "kscale")
        check_tensor(vscale, q, torch.float32, "vscale")
        require(
            kscale.numel() == 1 and vscale.numel() == 1, "kscale and vscale must hold one element"
        )
        return False, kscale
    check_tensor(vscale, q, torch.float32, "vscale")
    require(vscale.numel() == hkv, "vscale must have one element per kv head")
    require(kscale.is_cuda and kscale.device == q.device, "kscale must be on the same GPU as q")
    if kscale.dtype != torch.float32:
        # The scales are fp32 values handed over as bytes (a float8 view, 4 bytes per scale).
        require(
            kscale.dtype == torch.float8_e4m3fn
            and kscale.stride(-1) == 1
            and kscale.shape[-1] % 4 == 0,
            "kscale must be float32 (or a float8 view of it)",
        )
        kscale = kscale.view(torch.float32)
    require(
        kscale.ndim == 4 and kscale.shape[2] == hkv,
        "kscale must be [num_blocks, block_size/32, num_head_kv, 32]",
    )
    return True, kscale


def _prefill_fp8(
    q,
    kcache,
    vcache,
    qscale,
    kscale,
    vscale,
    cu_seqlens_q,
    block_ids,
    num_seq_kvcache,
    max_seqlens_q,
    quant_type,
    output,
    block_mask,
):
    fp8 = torch.float8_e4m3fn
    check_tensor(q, q, fp8, "q")
    check_tensor(cu_seqlens_q, q, torch.int32, "cu_seqlens_q")
    check_tensor(block_ids, q, torch.int32, "block_ids")
    check_tensor(num_seq_kvcache, q, torch.int32, "num_seq_kvcache")
    for name, cache in (("kcache", kcache), ("vcache", vcache)):
        require(cache.is_cuda and cache.device == q.device, f"{name} must be on the same GPU as q")
        require(cache.dtype == fp8, f"{name} must be float8_e4m3fn")
        require(cache.ndim == 4, f"{name} must be [num_blocks, block_size, num_head_kv, dim]")
        require(cache.stride(3) == 1, f"{name} must be contiguous along the head dimension")
    require(q.ndim == 3, "q must be [total_seq, num_head_q, dim_qk]")
    total, hq, dq = q.shape
    hkv = kcache.shape[2]
    require(
        vcache.shape[:3] == kcache.shape[:3] and kcache.shape[3] == dq, "kcache/vcache must match q"
    )
    require(hkv > 0 and hq % hkv == 0, "num_head_q must be a multiple of num_head_kv")
    dv = vcache.shape[3]
    require(
        _is_pow2(dq) and _is_pow2(dv) and 32 <= dq <= 256 and 32 <= dv <= 256,
        "head dims must be powers of two in [32, 256]",
    )
    batch = num_seq_kvcache.numel()
    require(
        cu_seqlens_q.shape == (batch + 1,) and block_ids.ndim == 2 and block_ids.shape[0] == batch,
        "inconsistent batch dimensions",
    )
    require(block_ids.stride(1) == 1, "block_ids rows must be contiguous")
    require(
        qscale.shape[0] == batch and qscale.shape[1] == hq,
        "qscale must be [num_batch, num_head_q, pad]",
    )
    require(qscale.shape[2] >= max_seqlens_q, "qscale must cover max_seqlens_q tokens")
    k_per_token, kscale = _fp8_scales(quant_type, qscale, kscale, vscale, q, hkv)
    if k_per_token:
        require(
            kcache.shape[1] % 32 == 0,
            "per-token k scales need a block size that is a multiple of 32",
        )
        require(
            kscale.shape[1] * 32 == kcache.shape[1],
            "kscale must be [num_blocks, block_size/32, num_head_kv, 32]",
        )
    if output is None:
        output = torch.empty((total, hq, dv), device=q.device, dtype=torch.bfloat16)
    else:
        check_tensor(output, q, torch.bfloat16, "output")
        require(output.shape == (total, hq, dv), "output must be [total_seq, num_head_q, dim_v]")
    if block_mask is not None:
        require(
            block_mask.is_cuda and block_mask.device == q.device,
            "block_mask must be on the same GPU as q",
        )
        require(block_mask.dtype in (torch.uint8, torch.bool), "block_mask must be uint8 (or bool)")
        require(
            block_mask.ndim == 4 and block_mask.stride(3) == 1,
            "block_mask must be [num_batch, num_head_q, tile_m, tile_kv]",
        )
        require(
            block_mask.shape[0] == batch
            and block_mask.shape[1] == hq
            and block_mask.shape[2] * 128 >= max_seqlens_q,
            "block_mask must cover every request, head and 128-row query tile",
        )
        if block_mask.dtype == torch.bool:
            block_mask = block_mask.view(torch.uint8)
    attention_kvcache_prefill_fp8_async(
        q,
        kcache,
        vcache,
        qscale,
        kscale,
        vscale,
        cu_seqlens_q,
        block_ids,
        num_seq_kvcache,
        int(max_seqlens_q),
        k_per_token,
        output,
        block_mask,
    )
    return output


def attention_with_kvcache_prefill_fp8(
    q,
    kcache,
    vcache,
    qscale,
    kscale,
    vscale,
    cu_seqlens_q,
    block_ids,
    num_seq_kvcache,
    max_seqlens_q,
    quant_type,
    output=None,
):
    """FP8 paged prefill (same positions and masking as the bf16 op); see hpc docs for the scales."""
    return _prefill_fp8(
        q,
        kcache,
        vcache,
        qscale,
        kscale,
        vscale,
        cu_seqlens_q,
        block_ids,
        num_seq_kvcache,
        max_seqlens_q,
        quant_type,
        output,
        None,
    )


def attention_with_kvcache_blocksparse_prefill_fp8(
    q,
    kcache,
    vcache,
    qscale,
    kscale,
    vscale,
    cu_seqlens_q,
    block_ids,
    num_seq_kvcache,
    max_seqlens_q,
    quant_type,
    block_mask=None,
    output=None,
):
    """FP8 paged prefill that only computes the 128x128 blocks marked in block_mask.

    block_mask[b, h, i, j] selects query rows 128i..128i+127 (within request b) against KV
    positions 128j..128j+127; it is combined with the causal mask. Skipped blocks are never read.
    A query row left with no active block produces zeros (the CUDA kernel produces NaN there).
    """
    return _prefill_fp8(
        q,
        kcache,
        vcache,
        qscale,
        kscale,
        vscale,
        cu_seqlens_q,
        block_ids,
        num_seq_kvcache,
        max_seqlens_q,
        quant_type,
        output,
        block_mask,
    )


def register(library):
    implementations = {
        "attention_prefill_bf16": attention_prefill_bf16,
        "attention_with_kvcache_prefill_bf16": attention_with_kvcache_prefill_bf16,
        "attention_with_kvcache_prefill_fp8": attention_with_kvcache_prefill_fp8,
        "attention_with_kvcache_blocksparse_prefill_fp8": attention_with_kvcache_blocksparse_prefill_fp8,
        "attention_decode_bf16": attention_decode_bf16,
        "attention_decode_fp8": attention_decode_fp8,
        "assign_attention_decode_task": assign_attention_decode_task,
    }
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
        if name == "assign_attention_decode_task":
            library.impl(name, implementations[name], "CPU")
