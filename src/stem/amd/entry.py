# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch

from hpc._amd.utils.validation import check_bf16, check_tensor, require

from .oam import BLOCK, DIM, STRIDE, oam_gemm_async, prep_paged_kv_async, prep_varlen_q_async
from .stem_tpd import stem_tpd_async


SCHEMAS = (
    "stem_oam_prep_paged_kv(Tensor kcache, Tensor vcache, Tensor kscale, Tensor vscale, Tensor kv_indices, Tensor kv_seq_lens, float lambda_mag, int stem_block_size, int stem_stride, int quant_type) -> (Tensor, Tensor)",
    "stem_oam_prep_varlen_q(Tensor q_fp8, Tensor qscale, Tensor q_seq_lens, Tensor cu_seqlens_q, int stem_block_size, int stem_stride) -> Tensor",
    "stem_oam_gemm(Tensor qflat, Tensor kflat, Tensor vbias, Tensor q_seq_lens, Tensor kv_seq_lens, int stem_block_size, int stem_stride, bool causal) -> Tensor",
    "stem_tpd(Tensor block_logits, Tensor q_seq_lens, Tensor kv_seq_lens, Tensor num_prompt_tokens, int block_size, float alpha, int initial_blocks, int window_size, float k_block_num_rate_medium, int k_block_num_bias_medium, float k_block_num_rate_large, int k_block_num_bias_large) -> Tensor",
)


def stem_tpd(
    block_logits,
    q_seq_lens,
    kv_seq_lens,
    num_prompt_tokens,
    block_size,
    alpha,
    initial_blocks,
    window_size,
    k_block_num_rate_medium,
    k_block_num_bias_medium,
    k_block_num_rate_large,
    k_block_num_bias_large,
):
    check_bf16(block_logits, block_logits, "block_logits")
    require(block_logits.ndim == 4, "block_logits must have shape [B,H,Q,K]")
    batch, heads, qrows, kcols = block_logits.shape
    require(kcols <= 32768 and block_size > 0, "K must be <= 32768 and block_size positive")
    for tensor, name in (
        (q_seq_lens, "q_seq_lens"),
        (kv_seq_lens, "kv_seq_lens"),
        (num_prompt_tokens, "num_prompt_tokens"),
    ):
        check_tensor(tensor, block_logits, torch.int32, name)
        require(tensor.shape == (batch,), f"{name} must have shape [B]")
    output = torch.empty_like(block_logits, dtype=torch.uint8)
    stem_tpd_async(
        block_logits,
        output,
        q_seq_lens,
        kv_seq_lens,
        num_prompt_tokens,
        block_size,
        alpha,
        initial_blocks,
        window_size,
        k_block_num_rate_medium,
        k_block_num_bias_medium,
        k_block_num_rate_large,
        k_block_num_bias_large,
    )
    return output


# TODO(amd): STEM preprocessing consumes FP8; OAM GEMM needs matrix-unit kernels.


def _require_stem_config(block_size, stride):
    require(
        block_size == BLOCK and stride == STRIDE,
        "only stem_block_size=128 and stem_stride=16 are supported",
    )


def stem_oam_prep_paged_kv(
    kcache,
    vcache,
    kscale,
    vscale,
    kv_indices,
    kv_seq_lens,
    lambda_mag,
    stem_block_size,
    stem_stride,
    quant_type,
):
    """K group sums (reversed group order, bf16) and the V importance bias from a paged FP8 cache.

    The output size follows the longest request, which is read back to the host (as in the CUDA op),
    so this op cannot be captured in a CUDA graph.
    """
    fp8 = torch.float8_e4m3fn
    _require_stem_config(stem_block_size, stem_stride)
    require(quant_type in (0, 1), "quant_type only supports 0/1")
    for name, cache in (("kcache", kcache), ("vcache", vcache)):
        require(
            cache.is_cuda and cache.dtype == fp8 and cache.ndim == 4,
            f"{name} must be a 4-D float8_e4m3fn CUDA tensor",
        )
        require(
            cache.shape[3] == DIM and cache.stride(3) == 1,
            f"{name} must have head dim 128, contiguous",
        )
    require(vcache.shape[:3] == kcache.shape[:3], "kcache and vcache must share their leading dims")
    check_tensor(kv_indices, kcache, torch.int32, "kv_indices", contiguous=False)
    check_tensor(kv_seq_lens, kcache, torch.int32, "kv_seq_lens")
    require(
        kv_indices.ndim == 2
        and kv_indices.stride(1) == 1
        and kv_indices.shape[0] == kv_seq_lens.numel(),
        "kv_indices must be [num_batch, max_blocks]",
    )
    hkv = kcache.shape[2]
    k_per_token = quant_type == 0
    if k_per_token:
        check_tensor(vscale, kcache, torch.float32, "vscale")
        require(vscale.numel() == hkv, "vscale must have one element per kv head")
        require(
            kscale.is_cuda and kscale.ndim == 4 and kscale.shape[2] == hkv,
            "kscale must be [num_blocks, block_size/32, num_head_kv, 32]",
        )
        if kscale.dtype != torch.float32:
            require(
                kscale.dtype == fp8 and kscale.stride(-1) == 1 and kscale.shape[-1] % 4 == 0,
                "kscale must be float32 or its float8 byte view",
            )
            kscale = kscale.view(torch.float32)
        require(
            kscale.shape[1] * kscale.shape[3] == kcache.shape[1],
            "kscale must cover every token slot of a cache block",
        )
    else:
        check_tensor(kscale, kcache, torch.float32, "kscale")
        check_tensor(vscale, kcache, torch.float32, "vscale")
        require(
            kscale.numel() == 1 and vscale.numel() == 1, "kscale and vscale must hold one element"
        )
    return prep_paged_kv_async(
        kcache, vcache, kscale, vscale, kv_indices, kv_seq_lens, lambda_mag, k_per_token
    )


def stem_oam_prep_varlen_q(q_fp8, qscale, q_seq_lens, cu_seqlens_q, stem_block_size, stem_stride):
    """Weighted group sums of the queries (bf16, natural group order) per 128-token block."""
    _require_stem_config(stem_block_size, stem_stride)
    require(
        q_fp8.is_cuda and q_fp8.dtype == torch.float8_e4m3fn and q_fp8.ndim == 3,
        "q_fp8 must be a 3-D float8_e4m3fn CUDA tensor",
    )
    require(
        q_fp8.shape[2] == DIM and q_fp8.is_contiguous(),
        "q_fp8 must be contiguous [total, heads, 128]",
    )
    check_tensor(qscale, q_fp8, torch.float32, "qscale", contiguous=False)
    check_tensor(q_seq_lens, q_fp8, torch.int32, "q_seq_lens")
    check_tensor(cu_seqlens_q, q_fp8, torch.int32, "cu_seqlens_q")
    batch = q_seq_lens.numel()
    require(cu_seqlens_q.shape == (batch + 1,), "cu_seqlens_q must be [num_batch + 1]")
    require(
        qscale.ndim == 3
        and qscale.shape[0] == batch
        and qscale.shape[1] == q_fp8.shape[1]
        and qscale.stride(2) == 1,
        "qscale must be [num_batch, num_head_q, max_q_pad]",
    )
    return prep_varlen_q_async(q_fp8, qscale, q_seq_lens, cu_seqlens_q)


def stem_oam_gemm(
    qflat, kflat, vbias, q_seq_lens, kv_seq_lens, stem_block_size, stem_stride, causal
):
    """Block logits qflat @ kflat.T / 64 + vbias, -inf outside each request and above the causal diagonal."""
    _require_stem_config(stem_block_size, stem_stride)
    check_bf16(qflat, qflat, "qflat")
    check_bf16(kflat, qflat, "kflat")
    check_tensor(vbias, qflat, torch.float32, "vbias")
    check_tensor(q_seq_lens, qflat, torch.int32, "q_seq_lens")
    check_tensor(kv_seq_lens, qflat, torch.int32, "kv_seq_lens")
    require(
        qflat.ndim == 4 and kflat.ndim == 4 and vbias.ndim == 3,
        "expected qflat/kflat [B, H, blocks, 2048] and vbias [B, Hkv, blocks]",
    )
    require(
        qflat.shape[0] == kflat.shape[0] == vbias.shape[0],
        "qflat, kflat and vbias must share the batch",
    )
    require(
        qflat.shape[3] == kflat.shape[3] == STRIDE * DIM,
        "the flattened dimension must be stride * 128",
    )
    require(
        kflat.shape[1] > 0 and qflat.shape[1] % kflat.shape[1] == 0,
        "num_head_q must be a multiple of num_head_kv",
    )
    require(
        vbias.shape[1] == kflat.shape[1] and vbias.shape[2] == kflat.shape[2],
        "vbias must be [B, Hkv, Kb]",
    )
    require(
        q_seq_lens.shape == (qflat.shape[0],) and kv_seq_lens.shape == (qflat.shape[0],),
        "sequence lengths must be [num_batch]",
    )
    return oam_gemm_async(qflat, kflat, vbias, q_seq_lens, kv_seq_lens, bool(causal))


def register(library):
    for schema in SCHEMAS:
        library.define(schema)
    for name, fn in (
        ("stem_oam_prep_paged_kv", stem_oam_prep_paged_kv),
        ("stem_oam_prep_varlen_q", stem_oam_prep_varlen_q),
        ("stem_oam_gemm", stem_oam_gemm),
        ("stem_tpd", stem_tpd),
    ):
        library.impl(name, fn, "CUDA")
