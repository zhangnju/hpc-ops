| domain | row | base us | repro us | change % |
|---|---|---:|---:|---:|
| attn | decode_bf16 | hpc | None | 64 | None | 16384 | 2 | None | 403.60 | 415.76 | +3.0 |
| attn | decode_bf16 | hpc | None | 64 | None | 2048 | 2 | None | 64.60 | 68.04 | +5.3 |
| attn | decode_bf16 | hpc | None | 8 | None | 32768 | 2 | None | 111.19 | 116.93 | +5.2 |
| attn | decode_fp8 | hpc | None | 64 | None | 8192 | 2 | None | 130.75 | 134.92 | +3.2 |
| attn | decode_fp8tok | hpc | None | 128 | None | 4096 | 0 | None | 117.20 | 113.67 | -3.0 |
| attn | decode_fp8tok | hpc | None | 8 | None | 32768 | 2 | None | 88.33 | 85.50 | -3.2 |
| attn | prefill_bf16 | hpc | tensor | 1 | 1024 | None | None | None | 21.35 | 22.19 | +3.9 |
| gemm_moe | c2_stage2.jsonl | ours_blockwise | None | 7168 | 2048 | 8 | 32 | None | None | None | None | None | None | None | None | 86.23 | 89.40 | +3.7 |
| gemm_moe | c3_ours_pertensor_E256.jsonl | ours_moe_pertensor | None | None | None | None | None | 256 | 1 | None | None | None | None | None | None | 71.97 | 69.68 | -3.2 |
| gemm_moe | c3_ours_pertensor_E256.jsonl | ours_moe_pertensor | None | None | None | None | None | 256 | 1024 | None | None | None | None | None | None | 2238.20 | 2314.38 | +3.4 |
| gemm_moe | c3_ours_pertensor_E256.jsonl | ours_moe_pertensor | None | None | None | None | None | 256 | 16 | None | None | None | None | None | None | 735.55 | 758.31 | +3.1 |
| misc | rope_norm_store_kv_fp8 | decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | hpc rope_norm_store_kv_fp8 (norm->rope, dyn q fp8) | 8.84 | 9.11 | +3.0 |
| misc | stem_oam_prep_paged_kv | B=1 S=32768 HQ=32 HKV=4 | hpc stem_oam_prep_paged_kv | 34.99 | 33.90 | -3.1 |
| misc | topk | M=1024 N=131072 k=2048 | hpc topk (no workspace arg) | 237.44 | 229.67 | -3.3 |
| misc | topk | M=64 N=16384 k=512 | hpc topk (no workspace arg) | 16.67 | 16.05 | -3.7 |
| misc | topk | M=64 N=16384 k=512 | hpc topk (workspace) | 16.68 | 16.09 | -3.5 |
| misc | topk | M=8 N=131072 k=2048 | hpc topk (no workspace arg) | 18.88 | 19.81 | +4.9 |
| misc | topk | M=8 N=131072 k=2048 | hpc topk (workspace) | 18.79 | 19.84 | +5.6 |
