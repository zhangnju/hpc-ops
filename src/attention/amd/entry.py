# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_tensor, require

from .prefill import attention_prefill_async


SCHEMAS = (
    "attention_prefill_bf16(Tensor q, Tensor k, Tensor v, Tensor seqlens_q, Tensor cu_seqlens_q, "
    "int max_seqlens_q, Tensor? output) -> (Tensor)",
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


def register(library):
    implementations = {"attention_prefill_bf16": attention_prefill_bf16}
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        library.impl(name, implementations[name], "CUDA")
