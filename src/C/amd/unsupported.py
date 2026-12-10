# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

SCHEMAS = (
    "fuse_moe_mxfp8(Tensor x, Tensor x_scale, Tensor gate_up_weight, Tensor gate_up_weight_scale, Tensor down_weight, Tensor down_weight_scale, Tensor topk_ids, Tensor topk_scale, Tensor? shared_output, int rank_ep, int num_expert_total, float limit, Tensor? output) -> (Tensor)",
    "group_gemm_fp8_cp_async(Tensor x, Tensor weight, Tensor y_scale, Tensor seqlens, Tensor cu_seqlens, Tensor tiles, Tensor cu_tiles, bool use_task_map=False) -> (Tensor)",
    "group_gemm_fp8_scatter_cp_async(Tensor x, Tensor weight, Tensor y_scale, Tensor row_indices, Tensor seqlens, Tensor cu_seqlens, Tensor tiles, Tensor cu_tiles, bool use_task_map=False) -> (Tensor)",
)

DEFERRED = {
    # TODO(amd): fuse_moe_mxfp8: MXFP8 data path.
    "fuse_moe_mxfp8": "MXFP8 data path",
    # TODO(amd): group_gemm_fp8_cp_async: FP8 data path.
    "group_gemm_fp8_cp_async": "FP8 data path",
    # TODO(amd): group_gemm_fp8_scatter_cp_async: FP8 data path.
    "group_gemm_fp8_scatter_cp_async": "FP8 data path",
}


def _unimplemented(name, reason):
    def entry(*args, **kwargs):
        raise NotImplementedError(f"hpc::{name}: TODO(amd): {reason}")

    return entry


def register(library):
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        entry = _unimplemented(name, DEFERRED[name])
        library.impl(name, entry, "CUDA")
