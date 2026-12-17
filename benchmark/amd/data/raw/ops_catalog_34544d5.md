# hpc-ops 在 AMD MI355(gfx950)上的算子目录

> 自动生成于 2026-12-17,来源:hpc-ops 工作区(`import hpc` 运行时枚举 + 对 `src/*/amd/*.py` 的 AST 解析)。由内部脚本 `gen_catalog.py` 生成(未随仓库提供)。

**调用链**(ROCm):`hpc/<文件>.py`(Python 接口)→ `torch.ops.hpc.<name>` → `src/<类别>/amd/entry.py`(注册、校验、分配输出、选择启动配置)→ `src/<类别>/amd/<kernel>.py`(Triton kernel 与 launcher)。CUDA 后端走 `src/<类别>/entry.cc` 与 `sm<arch>/`,接口与 schema 两边共用。

**规模**:`torch.ops.hpc` 共注册 47 个算子(含 `version`、`built_json` 等辅助);`unsupported.py` 中的"未移植"清单为空。下表按功能分类。

**说明**:"约束"一栏来自入口函数里的 `require(..., "...")` 校验信息,是代码里实际会检查的条件;"注册了"不等于所有形状/dtype 都支持。


## 总览(一页速查)

| 类别 | 算子(`hpc.<name>`) | Python 接口 | AMD 入口 | Kernel / launcher |
| --- | --- | --- | --- | --- |
| 注意力 Attention | `attention_prefill_bf16` | `hpc/attention.py:15` | `src/attention/amd/entry.py:43` | prefill.py |
| 注意力 Attention | `attention_with_kvcache_prefill_bf16` | `hpc/attention.py:70` | `src/attention/amd/entry.py:78` | prefill.py |
| 注意力 Attention | `attention_with_kvcache_prefill_fp8` | `hpc/attention.py:148` | `src/attention/amd/entry.py:497` | prefill_fp8.py |
| 注意力 Attention | `attention_with_kvcache_blocksparse_prefill_fp8` | `hpc/attention.py:253` | `src/attention/amd/entry.py:529` | prefill_fp8.py |
| 注意力 Attention | `attention_decode_bf16` | `hpc/attention.py:341` | `src/attention/amd/entry.py:138` | decode.py |
| 注意力 Attention | `attention_decode_fp8` | `hpc/attention.py:420` | `src/attention/amd/entry.py:210` | decode_fp8.py |
| 注意力 Attention | `assign_attention_decode_task` | `hpc/attention.py:585` | `src/attention/amd/entry.py:322` | — |
| 注意力 Attention | `get_attention_decode_task_workspace` | `hpc/attention.py:520` | `—` | — |
| 注意力 Attention | `print_attention_decode_task` | `hpc/attention.py:629` | `—` | — |
| GEMM | `gemm_bf16xfp32` | `hpc/gemm.py:16` | `src/gemm/amd/entry.py:17` | gemm.py |
| GEMM | `get_gemm_bf16xfp32_workspace` | `hpc/gemm.py:7` | `—` | — |
| GEMM | `gated_mla_gemm` | `hpc/gemm.py:64` | `src/gemm/amd/entry.py:40` | gemm.py |
| GEMM | `group_gemm_pertensor_fp8` | `hpc/group_gemm.py:51` | `src/group_gemm/amd/entry.py:62` | group_gemm.py |
| GEMM | `group_gemm_fp8` | `hpc/group_gemm.py:110` | `src/group_gemm/amd/entry.py:62` | group_gemm.py |
| GEMM | `group_gemm_blockwise_fp8` | `hpc/group_gemm.py:134` | `src/group_gemm/amd/entry.py:105` | blockwise_ue8m0.py, group_gemm.py, reformat.py |
| GEMM | `reformat_x_scale` | `hpc/group_gemm.py:8` | `src/group_gemm/amd/entry.py:30` | reformat.py |
| MoE | `count_and_gather` | `hpc/fuse_moe.py:8` | `src/fuse_moe/amd/entry.py:61` | gather.py, reformat.py |
| MoE | `reduce` | `hpc/fuse_moe.py:88` | `src/fuse_moe/amd/entry.py:42` | reduce.py |
| MoE | `fuse_moe` | `hpc/fuse_moe.py:136` | `src/fuse_moe/amd/entry.py:97` | fuse_moe.py |
| MoE | `fuse_moe_pertensor_fp8` | `hpc/fuse_moe.py:169` | `src/fuse_moe/amd/entry.py:97` | fuse_moe.py |
| MoE | `fuse_moe_blockwise` | `hpc/fuse_moe.py:232` | `src/fuse_moe/amd/entry.py:182` | fuse_moe.py |
| MoE | `fuse_moe_blockwise_fp8` | `hpc/fuse_moe.py:202` | `src/fuse_moe/amd/entry.py:182` | fuse_moe.py |
| MoE | `fuse_moe_mxfp8` | `hpc/fuse_moe.py:263` | `src/fuse_moe/amd/entry.py:262` | mxfp8.py |
| iHC | `fuse_ihc_pre` | `hpc/iHC.py:9` | `src/iHC/amd/entry.py:68` | iHC.py |
| iHC | `fuse_ihc_post` | `hpc/iHC.py:81` | `src/iHC/amd/entry.py:121` | iHC.py |
| iHC | `fuse_ihc_head` | `hpc/iHC.py:105` | `src/iHC/amd/entry.py:95` | iHC.py |
| iHC | `fuse_ihc_post_pre` | `hpc/iHC.py:141` | `src/iHC/amd/entry.py:135` | iHC.py |
| RoPE + KV 写入 | `rope_norm_store_kv` | `hpc/rope.py:7` | `src/rope/amd/entry.py:17` | rope.py |
| RoPE + KV 写入 | `rope_norm_store_kv_fp8` | `hpc/rope.py:110` | `src/rope/amd/entry.py:114` | rope.py |
| 激活与量化 | `act_mul_and_quant` | `hpc/act.py:7` | `src/activation/amd/entry.py:38` | act.py |
| 激活与量化 | `masked_act_mul_and_quant` | `hpc/act.py:37` | `src/activation/amd/entry.py:47` | act.py |
| 激活与量化 | `masked_act_mul_and_blockwise_quant` | `hpc/act.py:70` | `src/activation/amd/entry.py:63` | act.py |
| 激活与量化 | `scaled_fp8_quant` | `hpc/act.py:108` | `src/activation/amd/entry.py:83` | act.py |
| 归一化 | `fused_rmsnorm_with_scale` | `hpc/normalization.py:6` | `src/normalization/amd/entry.py:17` | norm.py |
| 采样 | `fused_sampler` | `hpc/sampler.py:42` | `src/sampler/amd/entry.py:90` | sampler.py |
| TopK | `topk` | `hpc/topk.py:7` | `src/topk/amd/entry.py:44` | topk.py |
| TopK | `topk_workspace_size` | `hpc/topk.py:49` | `src/topk/amd/entry.py:28` | topk.py |
| TopK | `topk_min_workspace_size` | `hpc/topk.py:54` | `src/topk/amd/entry.py:34` | topk.py |
| TopK | `topk_peak_workspace_size` | `hpc/topk.py:59` | `src/topk/amd/entry.py:39` | topk.py |
| STEM | `stem_oam_prep_paged_kv` | `hpc/stem.py:16` | `src/stem/amd/entry.py:74` | oam.py |
| STEM | `stem_oam_prep_varlen_q` | `hpc/stem.py:81` | `src/stem/amd/entry.py:142` | oam.py |
| STEM | `stem_oam_gemm` | `hpc/stem.py:123` | `src/stem/amd/entry.py:168` | oam.py |
| STEM | `stem_tpd` | `hpc/stem.py:173` | `src/stem/amd/entry.py:20` | stem_tpd.py |
| STEM | `stem_paged_kv` | `hpc/stem.py:237` | `—` | — |
| 多卡通信(需多卡,单卡无法测试) | `fuse_allreduce_rmsnorm_high_throughput` | `hpc/allreduce.py:7` | `src/communicator/amd/allreduce.py:61` | entry.py |
| 多卡通信(需多卡,单卡无法测试) | `fuse_allreduce_rmsnorm_low_latency` | `hpc/allreduce.py:78` | `src/communicator/amd/allreduce.py:108` | entry.py |
| 多卡通信(需多卡,单卡无法测试) | `MulticastCommunicator` | `src/communicator/amd/entry.py:56` | `src/communicator/amd/entry.py:56` | — |


## 注意力 Attention

### `hpc.attention_prefill_bf16`

- **Python 接口**:`hpc/attention.py:15` — `attention_prefill_bf16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seqlens_q: torch.Tensor, cu_seqlens_q: torch.Tensor, max_seqlens_q: int, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.attention_prefill_bf16`
- **AMD 入口**:`src/attention/amd/entry.py:43`(`attention_prefill_bf16`,注册名 `attention_prefill_bf16`)
- **Kernel / launcher 文件**:`src/attention/amd/prefill.py`
- **CUDA 对应入口**:`src/attention/entry.cc`
- **约束(入口校验)**:`q, k and v must be [total_seq, heads, dim]`;`q, k and v must share total_seq`;`k must be [total_seq, num_head_kv, dim_qk]`;`num_head_q must be a multiple of num_head_kv`;`head dims must be powers of two in [16, 256]`;`seqlens_q must be [B] and cu_seqlens_q [B+1]`;`max_seqlens_q must be non-negative`;`output must be [total_seq, num_head_q, dim_v]`
- **测试**:`tests/test_attention_prefill_bf16.py`, `tests/test_attention_with_kvcache_prefill_bf16.py`

### `hpc.attention_with_kvcache_prefill_bf16`

- **Python 接口**:`hpc/attention.py:70` — `attention_with_kvcache_prefill_bf16(q: torch.Tensor, kcache: torch.Tensor, vcache: torch.Tensor, cu_seqlens_q: torch.Tensor, block_ids: torch.Tensor, seqlens_kvcache: torch.Tensor, max_seqlens_q: int, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.attention_with_kvcache_prefill_bf16`
- **AMD 入口**:`src/attention/amd/entry.py:78`(`attention_with_kvcache_prefill_bf16`,注册名 `attention_with_kvcache_prefill_bf16`)
- **Kernel / launcher 文件**:`src/attention/amd/prefill.py`
- **CUDA 对应入口**:`src/attention/entry.cc`
- **约束(入口校验)**:`q must be [total_seq, num_head_q, dim_qk]`;`kcache and vcache must share their leading dims`;`q and kcache must share dim_qk`;`num_head_q must be a multiple of num_head_kv`;`head dims must be powers of two in [16, 256]`;`cu_seqlens_q must be [B+1]`;`block_ids must be [B, max_blocks]`;`block_ids rows must be contiguous`;`max_seqlens_q must be non-negative`;`{..} must be on the same GPU as q`;`{..} must be bfloat16`;`{..} must be [num_blocks, block_size, num_head_kv, dim]`…
- **测试**:`tests/test_attention_decode_bf16.py`, `tests/test_attention_with_kvcache_prefill_bf16.py`

### `hpc.attention_with_kvcache_prefill_fp8`

- **Python 接口**:`hpc/attention.py:148` — `attention_with_kvcache_prefill_fp8(q: torch.Tensor, kcache: torch.Tensor, vcache: torch.Tensor, qscale: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor, cu_seqlens_q: torch.Tensor, block_ids: torch.Tensor, seqlens_kvcache: torch.Tensor, max_seqlens_q: int, quant_type: hpc.attention.QuantType = <QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR: 1>, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.attention_with_kvcache_prefill_fp8`
- **AMD 入口**:`src/attention/amd/entry.py:497`(`attention_with_kvcache_prefill_fp8`,注册名 `attention_with_kvcache_prefill_fp8`)
- **Kernel / launcher 文件**:`src/attention/amd/prefill_fp8.py`
- **CUDA 对应入口**:`src/attention/entry.cc`
- **约束(入口校验)**:`q must be [total_seq, num_head_q, dim_qk]`;`kcache/vcache must match q`;`num_head_q must be a multiple of num_head_kv`;`head dims must be powers of two in [32, 256]`;`inconsistent batch dimensions`;`block_ids rows must be contiguous`;`qscale must be [num_batch, num_head_q, pad]`;`qscale must cover max_seqlens_q tokens`;`{..} must be on the same GPU as q`;`{..} must be float8_e4m3fn`;`{..} must be [num_blocks, block_size, num_head_kv, dim]`;`{..} must be contiguous along the head dimension`…
- **测试**:`tests/test_attention_fp8_amd.py`, `tests/test_attention_with_kvcache_qkpertoken_perhead_vperhead_prefill_fp8.py`, `tests/test_attention_with_kvcache_qpertoken_perhead_kvpertensor_prefill_fp8.py`

### `hpc.attention_with_kvcache_blocksparse_prefill_fp8`

- **Python 接口**:`hpc/attention.py:253` — `attention_with_kvcache_blocksparse_prefill_fp8(q: torch.Tensor, kcache: torch.Tensor, vcache: torch.Tensor, qscale: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor, cu_seqlens_q: torch.Tensor, block_ids: torch.Tensor, seqlens_kvcache: torch.Tensor, max_seqlens_q: int, quant_type: hpc.attention.QuantType = <QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR: 1>, block_mask: Optional[torch.Tensor] = None, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.attention_with_kvcache_blocksparse_prefill_fp8`
- **AMD 入口**:`src/attention/amd/entry.py:529`(`attention_with_kvcache_blocksparse_prefill_fp8`,注册名 `attention_with_kvcache_blocksparse_prefill_fp8`)
- **Kernel / launcher 文件**:`src/attention/amd/prefill_fp8.py`
- **CUDA 对应入口**:`src/attention/entry.cc`
- **约束(入口校验)**:`q must be [total_seq, num_head_q, dim_qk]`;`kcache/vcache must match q`;`num_head_q must be a multiple of num_head_kv`;`head dims must be powers of two in [32, 256]`;`inconsistent batch dimensions`;`block_ids rows must be contiguous`;`qscale must be [num_batch, num_head_q, pad]`;`qscale must cover max_seqlens_q tokens`;`{..} must be on the same GPU as q`;`{..} must be float8_e4m3fn`;`{..} must be [num_blocks, block_size, num_head_kv, dim]`;`{..} must be contiguous along the head dimension`…
- **测试**:`tests/test_attention_blocksparse_qkpertoken_perhead_vperhead_fp8.py`, `tests/test_attention_blocksparse_qpertoken_perhead_kvpertensor_fp8.py`, `tests/test_attention_fp8_amd.py`

### `hpc.attention_decode_bf16`

- **Python 接口**:`hpc/attention.py:341` — `attention_decode_bf16(q: torch.Tensor, kcache: torch.Tensor, vcache: torch.Tensor, block_ids: torch.Tensor, num_seq_kvcache: torch.Tensor, mtp: int = 0, new_kv_included: bool = False, splitk: bool = True, task_map: torch.Tensor = None, split_flag: torch.Tensor = None, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.attention_decode_bf16`
- **AMD 入口**:`src/attention/amd/entry.py:138`(`attention_decode_bf16`,注册名 `attention_decode_bf16`)
- **Kernel / launcher 文件**:`src/attention/amd/decode.py`
- **CUDA 对应入口**:`src/attention/entry.cc`
- **约束(入口校验)**:`mtp must be non-negative`;`q must be [num_batch * (mtp + 1), num_head_q, dim_qk]`;`kcache and vcache must share their leading dims`;`q and kcache must share dim_qk`;`num_head_q must be a multiple of num_head_kv`;`head dims must be powers of two in [16, 256]`;`num_seq_kvcache must be [num_batch]`;`q must have num_batch * (mtp + 1) rows`;`block_ids must be [num_batch, max_blocks]`;`block_ids rows must be contiguous`;`{..} must be a contiguous CUDA tensor`;`output must be [num_batch * (mtp + 1), num_head_q, dim_v]`…
- **测试**:`tests/test_attention_decode_bf16.py`

### `hpc.attention_decode_fp8`

- **Python 接口**:`hpc/attention.py:420` — `attention_decode_fp8(q: torch.Tensor, kcache: torch.Tensor, vcache: torch.Tensor, block_ids: torch.Tensor, num_seq_kvcache: torch.Tensor, qscale: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor, mtp: int = 0, new_kv_included: bool = False, quant_type: hpc.attention.QuantType = <QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR: 1>, splitk: bool = True, task_map: torch.Tensor = None, split_flag: torch.Tensor = None, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.attention_decode_fp8`
- **AMD 入口**:`src/attention/amd/entry.py:210`(`attention_decode_fp8`,注册名 `attention_decode_fp8`)
- **Kernel / launcher 文件**:`src/attention/amd/decode_fp8.py`
- **CUDA 对应入口**:`src/attention/entry.cc`
- **约束(入口校验)**:`unsupported quant_type`;`mtp must be non-negative`;`q must be [num_batch * (mtp + 1), num_head_q, dim_qk]`;`caches must match q`;`num_head_q must be a multiple of num_head_kv`;`head dims must be powers of two in [32, 256]`;`q must have num_batch * (mtp + 1) rows`;`block_ids must be [num_batch, max_blocks]`;`qscale must be [num_batch, num_head_q]`;`{..} must be on the same GPU as q`;`{..} must be float8_e4m3fn`;`{..} must be [num_blocks, block_size, num_head_kv, dim]`…
- **测试**:`tests/test_attention_decode_qkpertoken_perhead_vperhead_fp8.py`, `tests/test_attention_decode_qpertoken_perhead_kvpertensor_fp8.py`, `tests/test_attention_fp8_amd.py`

### `hpc.assign_attention_decode_task`

- **Python 接口**:`hpc/attention.py:585` — `assign_attention_decode_task(num_seq_kvcache: torch.Tensor, task_map: torch.Tensor, num_head_kv: int, mtp: int, new_kv_included: bool, min_process_len: int = 512) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.assign_attention_decode_task`
- **AMD 入口**:`src/attention/amd/entry.py:322`(`assign_attention_decode_task`,注册名 `assign_attention_decode_task`)
- **CUDA 对应入口**:`src/attention/entry.cc`
- **约束(入口校验)**:`invalid scheduling parameters`;`task_map is too small`;`task_map must live with num_seq_kvcache`
- **测试**:`tests/test_attention_decode_bf16.py`, `tests/test_attention_decode_qkpertoken_perhead_vperhead_fp8.py`, `tests/test_attention_decode_qpertoken_perhead_kvpertensor_fp8.py`

### `hpc.get_attention_decode_task_workspace`

- **Python 接口**:`hpc/attention.py:520` — `get_attention_decode_task_workspace(max_num_batch: int, max_seqlen: int, num_head_kv: int, min_process_len: int = 512)`
- **AMD 入口**:无独立 `torch.ops` 入口(纯 Python 辅助/组合接口)
- **测试**:`tests/test_attention_decode_bf16.py`, `tests/test_attention_decode_qkpertoken_perhead_vperhead_fp8.py`, `tests/test_attention_decode_qpertoken_perhead_kvpertensor_fp8.py`

### `hpc.print_attention_decode_task`

- **Python 接口**:`hpc/attention.py:629` — `print_attention_decode_task(task_map: torch.Tensor) -> None`
- **AMD 入口**:无独立 `torch.ops` 入口(纯 Python 辅助/组合接口)
- **测试**:`tests/test_attention_decode_bf16.py`, `tests/test_attention_decode_qkpertoken_perhead_vperhead_fp8.py`, `tests/test_attention_decode_qpertoken_perhead_kvpertensor_fp8.py`


## GEMM

### `hpc.gemm_bf16xfp32`

- **Python 接口**:`hpc/gemm.py:16` — `gemm_bf16xfp32(x: torch.Tensor, w_high: torch.Tensor, w_low: torch.Tensor, scale: torch.Tensor, use_fp32_output: bool = False, use_splitk: bool = True, split_flag: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.gemm_bf16xfp32`
- **AMD 入口**:`src/gemm/amd/entry.py:17`(`gemm_bf16xfp32`,注册名 `gemm_bf16xfp32`)
- **Kernel / launcher 文件**:`src/gemm/amd/gemm.py`
- **CUDA 对应入口**:`src/gemm/entry.cc`
- **约束(入口校验)**:`expected x [m,k] and w_high/w_low [n,k]`;`x and the weights must share k`
- **测试**:`tests/test_gemm_amd.py`, `tests/test_gemm_bf16xfp32.py`

### `hpc.get_gemm_bf16xfp32_workspace`

- **Python 接口**:`hpc/gemm.py:7` — `get_gemm_bf16xfp32_workspace(max_weight_hidden_size: int, max_tokens: int = 131072) -> torch.Tensor`
- **AMD 入口**:无独立 `torch.ops` 入口(纯 Python 辅助/组合接口)
- **测试**:`tests/test_gemm_amd.py`, `tests/test_gemm_bf16xfp32.py`

### `hpc.gated_mla_gemm`

- **Python 接口**:`hpc/gemm.py:64` — `gated_mla_gemm(x: torch.Tensor, weight: torch.Tensor, atten_output: torch.Tensor)`
- **torch.ops**:`torch.ops.hpc.gated_mla_gemm`
- **AMD 入口**:`src/gemm/amd/entry.py:40`(`gated_mla_gemm`,注册名 `gated_mla_gemm`)
- **Kernel / launcher 文件**:`src/gemm/amd/gemm.py`
- **CUDA 对应入口**:`src/gemm/entry.cc`
- **约束(入口校验)**:`expected x [m,k], w [n,k] and x2 [m,n]`;`x and w must share k`;`x2 must be [m, n]`
- **测试**:`tests/test_gated_mla_gemm.py`, `tests/test_gemm_amd.py`

### `hpc.group_gemm_pertensor_fp8`

- **Python 接口**:`hpc/group_gemm.py:51` — `group_gemm_pertensor_fp8(x: torch.Tensor, weight: torch.Tensor, seqlens: torch.Tensor, cu_seqlens: torch.Tensor, y_scale: torch.Tensor, num_seq_per_group_avg: int = 32, output: torch.Tensor = None, tma_desc: torch.Tensor = None, task_map_workspace: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.group_gemm_pertensor_fp8`
- **AMD 入口**:`src/group_gemm/amd/entry.py:62`(`group_gemm_fp8`,注册名 `group_gemm_pertensor_fp8`);与 `group_gemm_fp8` **共用同一个实现**
- **Kernel / launcher 文件**:`src/group_gemm/amd/group_gemm.py`
- **CUDA 对应入口**:`src/group_gemm/entry.cc`
- **约束(入口校验)**:`x and weight dtype must be fp8_e4m3`;`expected x [M,K] and weight [G,N,K]`;`seqlens and weight must share the same num_group`;`cu_seqlens must have num_group + 1 entries`;`y_scale must have one entry per group`;`x and weight must share the same k`;`output must have shape [M,N]`
- **测试**:`tests/test_group_gemm_pertensor.py`

### `hpc.group_gemm_fp8`

- **Python 接口**:`hpc/group_gemm.py:110` — `group_gemm_fp8(x: torch.Tensor, weight: torch.Tensor, seqlens: torch.Tensor, cu_seqlens: torch.Tensor, y_scale: torch.Tensor, num_seq_per_group_avg: int = 32, output: torch.Tensor = None, tma_desc: torch.Tensor = None, task_map_workspace: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.group_gemm_fp8`
- **AMD 入口**:`src/group_gemm/amd/entry.py:62`(`group_gemm_fp8`,注册名 `group_gemm_fp8`);与 `group_gemm_pertensor_fp8` **共用同一个实现**
- **Kernel / launcher 文件**:`src/group_gemm/amd/group_gemm.py`
- **CUDA 对应入口**:`src/group_gemm/entry.cc`
- **约束(入口校验)**:`x and weight dtype must be fp8_e4m3`;`expected x [M,K] and weight [G,N,K]`;`seqlens and weight must share the same num_group`;`cu_seqlens must have num_group + 1 entries`;`y_scale must have one entry per group`;`x and weight must share the same k`;`output must have shape [M,N]`
- **测试**:`tests/test_group_gemm_cp_async.py`, `tests/test_group_gemm_pertensor.py`

### `hpc.group_gemm_blockwise_fp8`

- **Python 接口**:`hpc/group_gemm.py:134` — `group_gemm_blockwise_fp8(x: torch.Tensor, weight: torch.Tensor, seqlens: torch.Tensor, cu_seqlens: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor, num_seq_per_group_avg: int = 32, output: torch.Tensor = None, tma_desc: torch.Tensor = None, task_map_workspace: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.group_gemm_blockwise_fp8`
- **AMD 入口**:`src/group_gemm/amd/entry.py:105`(`group_gemm_blockwise_fp8`,注册名 `group_gemm_blockwise_fp8`)
- **Kernel / launcher 文件**:`src/group_gemm/amd/blockwise_ue8m0.py`, `src/group_gemm/amd/group_gemm.py`, `src/group_gemm/amd/reformat.py`
- **CUDA 对应入口**:`src/group_gemm/entry.cc`
- **约束(入口校验)**:`expected x [M,K] and weight [G,N,K]`;`seqlens and weight must share the same num_group`;`cu_seqlens must have num_group + 1 entries`;`x and weight must share the same k`;`k and n must be multiples of 128`;`xscale must have shape [K/128, M_pad] with M_pad >= M`;`wscale must have shape [G, N/128, pad4(K/128)]`;`output must have shape [M,N]`
- **测试**:`tests/test_group_gemm_blockwise.py`, `tests/test_group_gemm_blockwise_ms4_amd.py`, `tests/test_group_gemm_blockwise_ue8m0_amd.py`

### `hpc.reformat_x_scale`

- **Python 接口**:`hpc/group_gemm.py:8` — `reformat_x_scale(x_scale: torch.Tensor, seqlens: torch.Tensor, cu_seqlens: torch.Tensor, num_seq_per_group_avg: int, output: Optional[torch.Tensor] = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.reformat_x_scale`
- **AMD 入口**:`src/group_gemm/amd/entry.py:30`(`reformat_x_scale`,注册名 `reformat_x_scale`)
- **Kernel / launcher 文件**:`src/group_gemm/amd/reformat.py`
- **CUDA 对应入口**:`src/group_gemm/entry.cc`
- **约束(入口校验)**:`x_scale must have shape [M,16/32/56]`;`invalid group metadata shapes`;`nonempty x_scale requires groups`;`per-group input capacity must align to the selected tile size`;`out_x_scale must have shape [N,M]`
- **测试**:`tests/test_group_gemm_blockwise.py`


## MoE

### `hpc.count_and_gather`

- **Python 接口**:`hpc/fuse_moe.py:8` — `count_and_gather(x: torch.Tensor, topk_ids: torch.Tensor, num_expert: int, rank_ep: int, intermediate_size: int, num_seq_per_group_avg: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]`
- **torch.ops**:`torch.ops.hpc.count_and_gather`
- **AMD 入口**:`src/fuse_moe/amd/entry.py:61`(`count_and_gather`,注册名 `count_and_gather`)
- **Kernel / launcher 文件**:`src/fuse_moe/amd/gather.py`, `src/group_gemm/amd/reformat.py`
- **CUDA 对应入口**:`src/fuse_moe/entry.cc`
- **约束(入口校验)**:`x must be a contiguous CUDA tensor`;`expected x [N,D] and topk_ids [N,topk]`;`x and topk_ids must share the same num_seq`;`num_expert must be positive`
- **测试**:`tests/test_count_and_gather.py`, `tests/test_fuse_moe_blockwise.py`, `tests/test_fuse_moe_pertensor.py`

### `hpc.reduce`

- **Python 接口**:`hpc/fuse_moe.py:88` — `reduce(x: torch.Tensor, topk_pos: torch.Tensor, topk_scale: torch.Tensor, shared_output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.reduce`
- **AMD 入口**:`src/fuse_moe/amd/entry.py:42`(`reduce`,注册名 `reduce`)
- **Kernel / launcher 文件**:`src/fuse_moe/amd/reduce.py`
- **CUDA 对应入口**:`src/fuse_moe/entry.cc`
- **约束(入口校验)**:`expected x [tokens,D], topk_pos and topk_scale [N,K]`;`num_topk must be <= 128`;`shared_output must have shape [N,D]`
- **测试**:`tests/test_fuse_allreduce_rmsnorm_high_throughput.py`, `tests/test_fuse_moe_blockwise.py`, `tests/test_fuse_moe_pertensor.py`, `tests/test_group_gemm_blockwise_ms4_amd.py`, `tests/test_reduce.py`

### `hpc.fuse_moe`

- **Python 接口**:`hpc/fuse_moe.py:136` — `fuse_moe(x: torch.Tensor, gate_up_weight: torch.Tensor, down_weight: torch.Tensor, gate_up_scale: torch.Tensor, down_scale: torch.Tensor, act_and_mul_scale: torch.Tensor, topk_ids: torch.Tensor, topk_scale: torch.Tensor, rank_ep: int, num_expert_total: int, use_bf16_mul: bool = True, shared_output: torch.Tensor = None, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fuse_moe`
- **AMD 入口**:`src/fuse_moe/amd/entry.py:97`(`fuse_moe`,注册名 `fuse_moe`);与 `fuse_moe_pertensor_fp8` **共用同一个实现**
- **Kernel / launcher 文件**:`src/fuse_moe/amd/fuse_moe.py`
- **CUDA 对应入口**:`src/fuse_moe/entry.cc`
- **约束(入口校验)**:`x, gate_up_weight and down_weight dtype must be fp8_e4m3`;`expected x [N,D] and topk_ids [N,topk]`;`x, topk_ids and topk_scale must share num_seq (and topk_ids/topk_scale num_topk)`;`weights must be 3-D`;`x and gate_up_weight must share the same k`;`gate_up_weight and down_weight must share the same num_expert`;`num_expert_total must be positive`;`num_topk must be <= 128`;`num_expert_local must be <= 512`;`gate_up_weight.size(1) must be a multiple of 128`;`hidden_size must be a multiple of 64`;`down_weight must have shape [E, hidden, intermediate]`…
- **测试**:`tests/test_count_and_gather.py`, `tests/test_fuse_moe_blockwise_stage1_amd.py`, `tests/test_fuse_moe_cp_async.py`, `tests/test_fuse_moe_pertensor.py`, `tests/test_fuse_moe_route_amd.py`

### `hpc.fuse_moe_pertensor_fp8`

- **Python 接口**:`hpc/fuse_moe.py:169` — `fuse_moe_pertensor_fp8(x: torch.Tensor, gate_up_weight: torch.Tensor, down_weight: torch.Tensor, gate_up_scale: torch.Tensor, down_scale: torch.Tensor, act_and_mul_scale: torch.Tensor, topk_ids: torch.Tensor, topk_scale: torch.Tensor, rank_ep: int, num_expert_total: int, use_bf16_mul: bool = True, shared_output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fuse_moe_pertensor_fp8`
- **AMD 入口**:`src/fuse_moe/amd/entry.py:97`(`fuse_moe`,注册名 `fuse_moe_pertensor_fp8`);与 `fuse_moe` **共用同一个实现**
- **Kernel / launcher 文件**:`src/fuse_moe/amd/fuse_moe.py`
- **CUDA 对应入口**:`src/fuse_moe/entry.cc`
- **约束(入口校验)**:`x, gate_up_weight and down_weight dtype must be fp8_e4m3`;`expected x [N,D] and topk_ids [N,topk]`;`x, topk_ids and topk_scale must share num_seq (and topk_ids/topk_scale num_topk)`;`weights must be 3-D`;`x and gate_up_weight must share the same k`;`gate_up_weight and down_weight must share the same num_expert`;`num_expert_total must be positive`;`num_topk must be <= 128`;`num_expert_local must be <= 512`;`gate_up_weight.size(1) must be a multiple of 128`;`hidden_size must be a multiple of 64`;`down_weight must have shape [E, hidden, intermediate]`…
- **测试**:`tests/test_fuse_moe_pertensor.py`

### `hpc.fuse_moe_blockwise`

- **Python 接口**:`hpc/fuse_moe.py:232` — `fuse_moe_blockwise(x: torch.Tensor, x_scale: torch.Tensor, gate_up_weight: torch.Tensor, gate_up_weight_scale: torch.Tensor, down_weight: torch.Tensor, down_weight_scale: torch.Tensor, topk_ids: torch.Tensor, topk_scale: torch.Tensor, rank_ep: int, num_expert_total: int, shared_output: torch.Tensor = None, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fuse_moe_blockwise`
- **AMD 入口**:`src/fuse_moe/amd/entry.py:182`(`fuse_moe_blockwise`,注册名 `fuse_moe_blockwise`);与 `fuse_moe_blockwise_fp8` **共用同一个实现**
- **Kernel / launcher 文件**:`src/fuse_moe/amd/fuse_moe.py`
- **CUDA 对应入口**:`src/fuse_moe/entry.cc`
- **约束(入口校验)**:`x, gate_up_weight and down_weight dtype must be fp8_e4m3`;`expected x [N,D] and topk_ids [N,topk]`;`x, topk_ids and topk_scale must share num_seq (and topk_ids/topk_scale num_topk)`;`weights must be 3-D`;`x and weight must share the same k`;`weights must share the same num_expert`;`num_expert_total must be positive`;`num_topk must be <= 128`;`num_expert_local must be <= 512`;`sizes must be multiples of 128`;`down_weight must be [E, D, I]`;`x_scale must be per 128 blockwise quant`…
- **测试**:`tests/test_fuse_moe_blockwise.py`

### `hpc.fuse_moe_blockwise_fp8`

- **Python 接口**:`hpc/fuse_moe.py:202` — `fuse_moe_blockwise_fp8(x: torch.Tensor, x_scale: torch.Tensor, gate_up_weight: torch.Tensor, gate_up_weight_scale: torch.Tensor, down_weight: torch.Tensor, down_weight_scale: torch.Tensor, topk_ids: torch.Tensor, topk_scale: torch.Tensor, rank_ep: int, num_expert_total: int, shared_output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fuse_moe_blockwise_fp8`
- **AMD 入口**:`src/fuse_moe/amd/entry.py:182`(`fuse_moe_blockwise`,注册名 `fuse_moe_blockwise_fp8`);与 `fuse_moe_blockwise` **共用同一个实现**
- **Kernel / launcher 文件**:`src/fuse_moe/amd/fuse_moe.py`
- **CUDA 对应入口**:`src/fuse_moe/entry.cc`
- **约束(入口校验)**:`x, gate_up_weight and down_weight dtype must be fp8_e4m3`;`expected x [N,D] and topk_ids [N,topk]`;`x, topk_ids and topk_scale must share num_seq (and topk_ids/topk_scale num_topk)`;`weights must be 3-D`;`x and weight must share the same k`;`weights must share the same num_expert`;`num_expert_total must be positive`;`num_topk must be <= 128`;`num_expert_local must be <= 512`;`sizes must be multiples of 128`;`down_weight must be [E, D, I]`;`x_scale must be per 128 blockwise quant`…
- **测试**:`tests/test_fuse_moe_blockwise.py`, `tests/test_fuse_moe_blockwise_stage1_amd.py`

### `hpc.fuse_moe_mxfp8`

- **Python 接口**:`hpc/fuse_moe.py:263` — `fuse_moe_mxfp8(x: torch.Tensor, x_scale: torch.Tensor, gate_up_weight: torch.Tensor, gate_up_weight_scale: torch.Tensor, down_weight: torch.Tensor, down_weight_scale: torch.Tensor, topk_ids: torch.Tensor, topk_scale: torch.Tensor, rank_ep: int, num_expert_total: int, limit: float = inf, shared_output: torch.Tensor = None, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fuse_moe_mxfp8`
- **AMD 入口**:`src/fuse_moe/amd/entry.py:262`(`fuse_moe_mxfp8`,注册名 `fuse_moe_mxfp8`)
- **Kernel / launcher 文件**:`src/fuse_moe/amd/mxfp8.py`
- **CUDA 对应入口**:`src/fuse_moe/entry.cc`
- **约束(入口校验)**:`x, topk_ids and topk_scale must share num_seq`;`weights must be 3-D`;`gate_up_weight and down_weight must both be float8_e4m3fn (mxfp8) or both uint8 (packed mxfp4)`;`hidden and 2 * intermediate must be multiples of 128`;`intermediate must be a multiple of 128`;`gate_up_weight has the wrong shape`;`down_weight must be [E, hidden, intermediate(/2)]`;`x_scale must be [num_seq, hidden/32]`;`gate_up_weight_scale must be [E, 2I, hidden/32]`;`down_weight_scale must be [E, hidden, intermediate/32]`;`x must be 16B and x_scale 4B aligned`;`{..} weights must be {..}B aligned`…
- **测试**:`tests/test_fuse_moe_mxfp8.py`, `tests/test_fuse_moe_mxfp8_amd.py`


## iHC

### `hpc.fuse_ihc_pre`

- **Python 接口**:`hpc/iHC.py:9` — `fuse_ihc_pre(x: torch.Tensor, w: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm_eps: float = 1e-05, hc_eps: float = 1e-06, magnitude: float = 2.0, rms_weight: torch.Tensor = None, rms_eps: float = 0.0, cast_bfloat_for_norm: bool = True) -> Tuple[torch.Tensor, torch.Tensor]`
- **torch.ops**:`torch.ops.hpc.fuse_ihc_pre`
- **AMD 入口**:`src/iHC/amd/entry.py:68`(`pre`,注册名 `fuse_ihc_pre`)
- **Kernel / launcher 文件**:`src/iHC/amd/iHC.py`
- **CUDA 对应入口**:`src/iHC/entry.cc`
- **约束(入口校验)**:`x must have shape [N,4,D]`;`hidden dim must be 4096 or 6144`;`w has an invalid projection shape`;`hc_scale has an invalid shape`;`hc_base has an invalid shape`;`rms_weight must have shape [D]`;`x must have shape [N,D]`;`residual must have shape [N,4,D]`;`H_post must have shape [N,4]`
- **测试**:`tests/test_iHC.py`

### `hpc.fuse_ihc_post`

- **Python 接口**:`hpc/iHC.py:81` — `fuse_ihc_post(x: torch.Tensor, residual: torch.Tensor, H_post: torch.Tensor) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fuse_ihc_post`
- **AMD 入口**:`src/iHC/amd/entry.py:121`(`post`,注册名 `fuse_ihc_post`)
- **Kernel / launcher 文件**:`src/iHC/amd/iHC.py`
- **CUDA 对应入口**:`src/iHC/entry.cc`
- **约束(入口校验)**:`x must have shape [N,D]`;`hidden dim must be 4096 or 6144`;`residual must have shape [N,4,D]`;`H_post must have shape [N,4]`
- **测试**:`tests/test_iHC.py`

### `hpc.fuse_ihc_head`

- **Python 接口**:`hpc/iHC.py:105` — `fuse_ihc_head(x: torch.Tensor, w: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm_eps: float = 1e-05, hc_eps: float = 1e-06) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fuse_ihc_head`
- **AMD 入口**:`src/iHC/amd/entry.py:95`(`head`,注册名 `fuse_ihc_head`)
- **Kernel / launcher 文件**:`src/iHC/amd/iHC.py`
- **CUDA 对应入口**:`src/iHC/entry.cc`
- **约束(入口校验)**:`x must have shape [N,4,D]`;`hidden dim must be 4096 or 6144`;`w has an invalid projection shape`;`hc_scale has an invalid shape`;`hc_base has an invalid shape`;`rms_weight must have shape [D]`;`x must have shape [N,D]`;`residual must have shape [N,4,D]`;`H_post must have shape [N,4]`
- **测试**:`tests/test_iHC.py`

### `hpc.fuse_ihc_post_pre`

- **Python 接口**:`hpc/iHC.py:141` — `fuse_ihc_post_pre(xa: torch.Tensor, residual: torch.Tensor, H_post_in: torch.Tensor, w: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm_eps: float = 1e-05, hc_eps: float = 1e-06, magnitude: float = 2.0, rms_weight: torch.Tensor = None, rms_eps: float = 0.0, cast_bfloat_for_norm: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]`
- **torch.ops**:`torch.ops.hpc.fuse_ihc_post_pre`
- **AMD 入口**:`src/iHC/amd/entry.py:135`(`post_pre`,注册名 `fuse_ihc_post_pre`)
- **Kernel / launcher 文件**:`src/iHC/amd/iHC.py`
- **CUDA 对应入口**:`src/iHC/entry.cc`
- **约束(入口校验)**:`residual must have shape [N,4,D]`;`xa must have shape [N,D]`;`H_post_in must have shape [N,4]`;`x must have shape [N,4,D]`;`hidden dim must be 4096 or 6144`;`w has an invalid projection shape`;`hc_scale has an invalid shape`;`hc_base has an invalid shape`;`rms_weight must have shape [D]`;`x must have shape [N,D]`;`H_post must have shape [N,4]`
- **测试**:`tests/test_iHC.py`


## RoPE + KV 写入

### `hpc.rope_norm_store_kv`

- **Python 接口**:`hpc/rope.py:7` — `rope_norm_store_kv(key_cache: torch.Tensor, value_cache: torch.Tensor, qkv: torch.Tensor, cos_sin: torch.Tensor, num_seqlen_per_req: torch.Tensor, q_index: torch.Tensor, kvcache_indices: torch.Tensor, is_prefill: bool, q_norm_weight: Optional[torch.Tensor] = None, k_norm_weight: Optional[torch.Tensor] = None, out_q: Optional[torch.Tensor] = None, out_k: Optional[torch.Tensor] = None, out_v: Optional[torch.Tensor] = None, qk_norm_policy: int = 0, clear_tail: bool = True) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.rope_norm_store_kv`
- **AMD 入口**:`src/rope/amd/entry.py:17`(`rope_norm_store_kv`,注册名 `rope_norm_store_kv`)
- **Kernel / launcher 文件**:`src/rope/amd/rope.py`
- **CUDA 对应入口**:`src/rope/entry.cc`
- **约束(入口校验)**:`invalid RoPE input dimensions; head_dim must be 128`;`invalid request metadata dimensions`;`K/V cache shapes must match and block_size must be positive`;`request metadata shapes do not match`;`invalid QKV width`;`supported (Q heads, KV heads) are (8,1) and (64,8)`;`qk_norm_policy must be 0, 1 or 2`;`KV caches must be 4-D`;`KV cache rows must be contiguous and non-overlapping`;`Q/K norm weights are required for qk_norm_policy != 0`;`norm weight must have shape [128]`;`output has an invalid shape`
- **测试**:`tests/test_rope.py`

### `hpc.rope_norm_store_kv_fp8`

- **Python 接口**:`hpc/rope.py:110` — `rope_norm_store_kv_fp8(key_cache: torch.Tensor, value_cache: torch.Tensor, qkv: torch.Tensor, cos_sin: torch.Tensor, num_seqlen_per_req: torch.Tensor, q_index: torch.Tensor, kvcache_indices: torch.Tensor, is_prefill: bool, k_scale: torch.Tensor, v_scale: torch.Tensor, quant_policy: int, max_seqlens: int = 0, upper_max: Optional[float] = None, q_scale_inv: Optional[torch.Tensor] = None, q_norm_weight: Optional[torch.Tensor] = None, k_norm_weight: Optional[torch.Tensor] = None, out_q: Optional[torch.Tensor] = None, out_k: Optional[torch.Tensor] = None, out_v: Optional[torch.Tensor] = None, qk_norm_policy: int = 0, clear_tail: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]`
- **torch.ops**:`torch.ops.hpc.rope_norm_store_kv_fp8`
- **AMD 入口**:`src/rope/amd/entry.py:114`(`rope_norm_store_kv_fp8`,注册名 `rope_norm_store_kv_fp8`)
- **Kernel / launcher 文件**:`src/rope/amd/rope.py`
- **CUDA 对应入口**:`src/rope/entry.cc`
- **约束(入口校验)**:`k_scale and v_scale must contain 1 element`;`quant_policy must be 1 or 2`;`invalid RoPE input dimensions; head_dim must be 128`;`invalid request metadata dimensions`;`K/V cache shapes must match and block_size must be positive`;`request metadata shapes do not match`;`invalid QKV width`;`supported (Q heads, KV heads) are (8,1) and (64,8)`;`qk_norm_policy must be 0, 1 or 2`;`upper_max should not be larger than fp8_max`;`KV caches must be 4-D`;`KV cache rows must be contiguous and non-overlapping`…
- **测试**:`tests/test_rope.py`


## 激活与量化

### `hpc.act_mul_and_quant`

- **Python 接口**:`hpc/act.py:7` — `act_mul_and_quant(gate_up: torch.Tensor, scale: torch.Tensor, use_bf16_mul: bool = True, output: torch.Tensor = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.act_mul_and_quant`
- **AMD 入口**:`src/activation/amd/entry.py:38`(`act_mul_and_quant`,注册名 `act_mul_and_quant`)
- **Kernel / launcher 文件**:`src/activation/amd/act.py`
- **CUDA 对应入口**:`src/activation/entry.cc`
- **约束(入口校验)**:`scale must contain one element`;`input must be [rows, 2*D]`;`output has the wrong shape`
- **测试**:`tests/test_act.py`, `tests/test_elementwise_amd.py`

### `hpc.masked_act_mul_and_quant`

- **Python 接口**:`hpc/act.py:37` — `masked_act_mul_and_quant(gate_up: torch.Tensor, scale: torch.Tensor, num_per_expert: torch.Tensor, output: Optional[torch.Tensor] = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.masked_act_mul_and_quant`
- **AMD 入口**:`src/activation/amd/entry.py:47`(`masked_act_mul_and_quant`,注册名 `masked_act_mul_and_quant`)
- **Kernel / launcher 文件**:`src/activation/amd/act.py`
- **CUDA 对应入口**:`src/activation/entry.cc`
- **约束(入口校验)**:`scale must contain one element`;`rows must be num_expert * capacity`;`input must be [rows, 2*D]`;`output has the wrong shape`
- **测试**:`tests/test_act.py`

### `hpc.masked_act_mul_and_blockwise_quant`

- **Python 接口**:`hpc/act.py:70` — `masked_act_mul_and_blockwise_quant(gate_up: torch.Tensor, num_per_expert: torch.Tensor, output: Optional[torch.Tensor] = None, output_scale: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]`
- **torch.ops**:`torch.ops.hpc.masked_act_mul_and_blockwise_quant`
- **AMD 入口**:`src/activation/amd/entry.py:63`(`masked_act_mul_and_blockwise_quant`,注册名 `masked_act_mul_and_blockwise_quant`)
- **Kernel / launcher 文件**:`src/activation/amd/act.py`
- **CUDA 对应入口**:`src/activation/entry.cc`
- **约束(入口校验)**:`intermediate size must be a multiple of 128`;`rows must be num_expert * capacity`;`output_scale has the wrong shape`;`input must be [rows, 2*D]`;`output has the wrong shape`
- **测试**:`tests/test_act.py`, `tests/test_elementwise_amd.py`

### `hpc.scaled_fp8_quant`

- **Python 接口**:`hpc/act.py:108` — `scaled_fp8_quant(input: torch.Tensor, scale: torch.Tensor, output: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]`
- **torch.ops**:`torch.ops.hpc.scaled_fp8_quant`
- **AMD 入口**:`src/activation/amd/entry.py:83`(`scaled_fp8_quant`,注册名 `scaled_fp8_quant`)
- **Kernel / launcher 文件**:`src/activation/amd/act.py`
- **CUDA 对应入口**:`src/activation/entry.cc`
- **约束(入口校验)**:`input must be float32, float16 or bfloat16`;`invalid input`;`scale is required for scaled_fp8_quant`;`scale must contain one element`;`output has the wrong shape`
- **测试**:`tests/test_act.py`


## 归一化

### `hpc.fused_rmsnorm_with_scale`

- **Python 接口**:`hpc/normalization.py:6` — `fused_rmsnorm_with_scale(a: torch.Tensor, weight: torch.Tensor, eps: float = 1.1920928955078125e-07, scale: torch.Tensor = tensor([1.]), is_moe: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor]]`
- **torch.ops**:`torch.ops.hpc.fused_rmsnorm_with_scale`
- **AMD 入口**:`src/normalization/amd/entry.py:17`(`fused_rmsnorm_with_scale`,注册名 `fused_rmsnorm_with_scale`)
- **Kernel / launcher 文件**:`src/normalization/amd/norm.py`
- **CUDA 对应入口**:`src/normalization/entry.cc`
- **约束(入口校验)**:`input must be [batch, hidden]`;`weight must have one element per hidden unit`;`scale must hold 2 values for MoE, else 1`
- **测试**:`tests/test_elementwise_amd.py`, `tests/test_normalization.py`


## 采样

### `hpc.fused_sampler`

- **Python 接口**:`hpc/sampler.py:42` — `fused_sampler(logits: torch.Tensor, *, penalty_mask: Optional[torch.Tensor] = None, slot_id: Optional[torch.Tensor] = None, repetition_penalty: Union[torch.Tensor, float] = 0.0, temperature: Union[torch.Tensor, float] = 0.0, softmax_policy: hpc.sampler.SoftmaxPolicy = <SoftmaxPolicy.NONE: 0>, topk: Union[torch.Tensor, int] = 0, topp: Union[torch.Tensor, float] = 0.0, max_topk: int = 32, gumbel_noise: Optional[torch.Tensor] = None, draft_token_ids: Optional[torch.Tensor] = None, seed: int = 0) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.fused_sampler`, `torch.ops.hpc.fused_sampler_temperature_sample`
- **AMD 入口**:`src/sampler/amd/entry.py:90`(`fused_sampler`,注册名 `fused_sampler`)
- **Kernel / launcher 文件**:`src/sampler/amd/sampler.py`
- **CUDA 对应入口**:`src/sampler/entry.cc`
- **约束(入口校验)**:`invalid softmax_policy`;`max_topk must be 32 or 64`;`penalty_mask and slot_id must both be provided or omitted`;`repetition_penalty requires penalty_mask/slot_id`;`topp requires topk`;`topp requires softmax_policy != NONE`;`softmax_policy requires topp`;`seed must be > 0 when gumbel_noise is not provided`;`topk dtype must be int32 or int64`;`invalid penalty_mask shape`;`logits dtype must be float32 or bfloat16`;`unsupported vocab_size; expected 120832`…
- **测试**:`tests/test_sampler.py`


## TopK

### `hpc.topk`

- **Python 接口**:`hpc/topk.py:7` — `topk(logits: torch.Tensor, ke: torch.Tensor, output: torch.Tensor, num_valid_rows: torch.Tensor, top_k: int = 2048, counters: Optional[torch.Tensor] = None, workspace: Optional[torch.Tensor] = None) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.topk_filtered`
- **AMD 入口**:`src/topk/amd/entry.py:44`(`topk_filtered`,注册名 `topk_filtered`)
- **Kernel / launcher 文件**:`src/topk/amd/topk.py`
- **CUDA 对应入口**:`src/topk/entry.cc`
- **约束(入口校验)**:`logits must have non-overlapping rows and contiguous inner stride`;`topk must be 512 or 2048`;`invalid ke shape`;`num_valid_rows must contain one element`;`invalid output shape or strides`;`{..} must have at least four aligned bytes`;`{..} must fit a non-negative int32`
- **测试**:`tests/test_fuse_moe_blockwise_stage1_amd.py`, `tests/test_fuse_moe_cp_async.py`, `tests/test_fuse_moe_mxfp8.py`, `tests/test_fuse_moe_route_amd.py`, `tests/test_group_gemm_blockwise.py`, `tests/test_group_gemm_pertensor.py`, `tests/test_sampler.py`, `tests/test_topk.py`, `tests/test_topk_resident_amd.py`, `tests/test_topk_search_amd.py`

### `hpc.topk_workspace_size`

- **Python 接口**:`hpc/topk.py:49` — `topk_workspace_size(num_rows: int, max_kv_len: int) -> Tuple[int, int]`
- **torch.ops**:`torch.ops.hpc.topk_filtered_workspace_size`
- **AMD 入口**:`src/topk/amd/entry.py:28`(`workspace_size`,注册名 `topk_filtered_workspace_size`)
- **Kernel / launcher 文件**:`src/topk/amd/topk.py`
- **CUDA 对应入口**:`src/topk/entry.cc`
- **约束(入口校验)**:`{..} must fit a non-negative int32`
- **测试**:`tests/test_topk.py`, `tests/test_topk_resident_amd.py`, `tests/test_topk_search_amd.py`

### `hpc.topk_min_workspace_size`

- **Python 接口**:`hpc/topk.py:54` — `topk_min_workspace_size(max_kv_len: int) -> int`
- **torch.ops**:`torch.ops.hpc.topk_filtered_min_workspace_size`
- **AMD 入口**:`src/topk/amd/entry.py:34`(`min_workspace_size`,注册名 `topk_filtered_min_workspace_size`)
- **Kernel / launcher 文件**:`src/topk/amd/topk.py`
- **CUDA 对应入口**:`src/topk/entry.cc`
- **约束(入口校验)**:`{..} must fit a non-negative int32`
- **测试**:`tests/test_topk.py`

### `hpc.topk_peak_workspace_size`

- **Python 接口**:`hpc/topk.py:59` — `topk_peak_workspace_size(max_kv_len: int) -> int`
- **torch.ops**:`torch.ops.hpc.topk_filtered_peak_workspace_size`
- **AMD 入口**:`src/topk/amd/entry.py:39`(`peak_workspace_size`,注册名 `topk_filtered_peak_workspace_size`)
- **Kernel / launcher 文件**:`src/topk/amd/topk.py`
- **CUDA 对应入口**:`src/topk/entry.cc`
- **约束(入口校验)**:`{..} must fit a non-negative int32`
- **测试**:`tests/test_topk.py`


## STEM

### `hpc.stem_oam_prep_paged_kv`

- **Python 接口**:`hpc/stem.py:16` — `stem_oam_prep_paged_kv(kcache: torch.Tensor, vcache: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor, kv_indices: torch.Tensor, kv_seq_lens: torch.Tensor, lambda_mag: float = 0.3, stem_block_size: int = 128, stem_stride: int = 16, quant_type: hpc.attention.QuantType = <QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR: 1>) -> Tuple[torch.Tensor, torch.Tensor]`
- **torch.ops**:`torch.ops.hpc.stem_oam_prep_paged_kv`
- **AMD 入口**:`src/stem/amd/entry.py:74`(`stem_oam_prep_paged_kv`,注册名 `stem_oam_prep_paged_kv`)
- **Kernel / launcher 文件**:`src/stem/amd/oam.py`
- **CUDA 对应入口**:`src/stem/entry.cc`
- **约束(入口校验)**:`quant_type only supports 0/1`;`kcache and vcache must share their leading dims`;`kv_indices must be [num_batch, max_blocks]`;`{..} must be a 4-D float8_e4m3fn CUDA tensor`;`{..} must have head dim 128, contiguous`;`vscale must have one element per kv head`;`kscale must be [num_blocks, block_size/32, num_head_kv, 32]`;`kscale must cover every token slot of a cache block`;`kscale and vscale must hold one element`;`kscale must be float32 or its float8 byte view`;`only stem_block_size=128 and stem_stride=16 are supported`
- **测试**:`tests/test_stem_oam_amd.py`, `tests/test_stem_qkpertoken_perhead_vperhead.py`, `tests/test_stem_qpertoken_perhead_kvpertensor.py`

### `hpc.stem_oam_prep_varlen_q`

- **Python 接口**:`hpc/stem.py:81` — `stem_oam_prep_varlen_q(q_fp8: torch.Tensor, qscale: torch.Tensor, q_seq_lens: torch.Tensor, cu_seqlens_q: torch.Tensor, stem_block_size: int = 128, stem_stride: int = 16) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.stem_oam_prep_varlen_q`
- **AMD 入口**:`src/stem/amd/entry.py:142`(`stem_oam_prep_varlen_q`,注册名 `stem_oam_prep_varlen_q`)
- **Kernel / launcher 文件**:`src/stem/amd/oam.py`
- **CUDA 对应入口**:`src/stem/entry.cc`
- **约束(入口校验)**:`q_fp8 must be a 3-D float8_e4m3fn CUDA tensor`;`q_fp8 must be contiguous [total, heads, 128]`;`cu_seqlens_q must be [num_batch + 1]`;`qscale must be [num_batch, num_head_q, max_q_pad]`;`only stem_block_size=128 and stem_stride=16 are supported`
- **测试**:`tests/test_stem_oam_amd.py`, `tests/test_stem_qpertoken_perhead_kvpertensor.py`

### `hpc.stem_oam_gemm`

- **Python 接口**:`hpc/stem.py:123` — `stem_oam_gemm(qflat: torch.Tensor, kflat: torch.Tensor, vbias: torch.Tensor, q_seq_lens: torch.Tensor, kv_seq_lens: torch.Tensor, stem_block_size: int = 128, stem_stride: int = 16, causal: bool = True) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.stem_oam_gemm`
- **AMD 入口**:`src/stem/amd/entry.py:168`(`stem_oam_gemm`,注册名 `stem_oam_gemm`)
- **Kernel / launcher 文件**:`src/stem/amd/oam.py`
- **CUDA 对应入口**:`src/stem/entry.cc`
- **约束(入口校验)**:`expected qflat/kflat [B, H, blocks, 2048] and vbias [B, Hkv, blocks]`;`qflat, kflat and vbias must share the batch`;`the flattened dimension must be stride * 128`;`num_head_q must be a multiple of num_head_kv`;`vbias must be [B, Hkv, Kb]`;`sequence lengths must be [num_batch]`;`only stem_block_size=128 and stem_stride=16 are supported`
- **测试**:`tests/test_stem_oam_amd.py`, `tests/test_stem_qpertoken_perhead_kvpertensor.py`

### `hpc.stem_tpd`

- **Python 接口**:`hpc/stem.py:173` — `stem_tpd(block_logits: torch.Tensor, q_seq_lens: torch.Tensor, kv_seq_lens: torch.Tensor, num_prompt_tokens: torch.Tensor, block_size: int = 128, alpha: float = 1.0, initial_blocks: int = 4, window_size: int = 4, k_block_num_rate_medium: float = 0.2, k_block_num_bias_medium: int = 30, k_block_num_rate_large: float = 0.1, k_block_num_bias_large: int = 30) -> torch.Tensor`
- **torch.ops**:`torch.ops.hpc.stem_tpd`
- **AMD 入口**:`src/stem/amd/entry.py:20`(`stem_tpd`,注册名 `stem_tpd`)
- **Kernel / launcher 文件**:`src/stem/amd/stem_tpd.py`
- **CUDA 对应入口**:`src/stem/entry.cc`
- **约束(入口校验)**:`block_logits must have shape [B,H,Q,K]`;`K must be <= 32768 and block_size positive`;`{..} must have shape [B]`
- **测试**:`tests/test_stem_oam_amd.py`, `tests/test_stem_qpertoken_perhead_kvpertensor.py`

### `hpc.stem_paged_kv`

- **Python 接口**:`hpc/stem.py:237` — `stem_paged_kv(q_fp8: torch.Tensor, kcache: torch.Tensor, vcache: torch.Tensor, qscale: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor, kv_indices: torch.Tensor, cu_seqlens_q: torch.Tensor, kv_seq_lens: torch.Tensor, num_prompt_tokens: torch.Tensor, lambda_mag: float = 0.3, alpha: float = 1.0, stem_block_size: int = 128, stem_stride: int = 16, causal: bool = True, initial_blocks: int = 4, window_size: int = 4, k_block_num_rate_medium: float = 0.2, k_block_num_bias_medium: int = 30, k_block_num_rate_large: float = 0.1, k_block_num_bias_large: int = 30, quant_type: hpc.attention.QuantType = <QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR: 1>) -> torch.Tensor`
- **AMD 入口**:无独立 `torch.ops` 入口(纯 Python 辅助/组合接口)
- **测试**:`tests/test_stem_qkpertoken_perhead_vperhead.py`, `tests/test_stem_qpertoken_perhead_kvpertensor.py`


## 多卡通信(需多卡,单卡无法测试)

### `hpc.fuse_allreduce_rmsnorm_high_throughput`

- **Python 接口**:`hpc/allreduce.py:7` — `fuse_allreduce_rmsnorm_high_throughput(x: torch.Tensor, multicast_x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, rms_norm_eps: float, signal: torch.Tensor, rank: int, world_size: int, num_max_blocks: int, output_x: Optional[torch.Tensor] = None, output_multicast_x: Optional[torch.Tensor] = None, output_residual: Optional[torch.Tensor] = None) -> None`
- **torch.ops**:`torch.ops.hpc.fuse_allreduce_rmsnorm_high_throughput`
- **AMD 入口**:`src/communicator/amd/allreduce.py:61`(`fuse_allreduce_rmsnorm_high_throughput`,注册名 `fuse_allreduce_rmsnorm_high_throughput`)
- **Kernel / launcher 文件**:`src/communicator/amd/entry.py`
- **CUDA 对应入口**:`src/communicator/entry.cc`
- **约束(入口校验)**:`input, residual and outputs must share the [rows, hidden] shape`;`weight must be [hidden]; the input slice must be contiguous`;`the slice must be this rank's share of the buffer (rank * N / world_size rows)`
- **测试**:`tests/test_comm_amd.py`, `tests/test_fuse_allreduce_rmsnorm_high_throughput.py`

### `hpc.fuse_allreduce_rmsnorm_low_latency`

- **Python 接口**:`hpc/allreduce.py:78` — `fuse_allreduce_rmsnorm_low_latency(input_x: torch.Tensor, multicast_x: torch.Tensor, data_buffer_ptrs: torch.Tensor, multinode_x: torch.Tensor, buffer_flags: torch.Tensor, world_size: int, rank: int, residual_in: torch.Tensor, weight_gamma: torch.Tensor, rms_norm_eps: float, num_max_blocks: int, output_x: Optional[torch.Tensor] = None, residual_out: Optional[torch.Tensor] = None, launch_with_pdl: bool = True) -> None`
- **torch.ops**:`torch.ops.hpc.fuse_allreduce_rmsnorm_low_latency`
- **AMD 入口**:`src/communicator/amd/allreduce.py:108`(`fuse_allreduce_rmsnorm_low_latency`,注册名 `fuse_allreduce_rmsnorm_low_latency`)
- **Kernel / launcher 文件**:`src/communicator/amd/entry.py`
- **CUDA 对应入口**:`src/communicator/entry.cc`
- **约束(入口校验)**:`only the RMSNorm-fused variant is supported`;`tensors must share the [rows, hidden] shape`;`weight_gamma must be [hidden]`;`output_x and residual_out must be contiguous`
- **测试**:`tests/test_comm_amd.py`, `tests/test_fuse_allreduce_rmsnorm_low_latency.py`

### `hpc.MulticastCommunicator`

- **Python 接口**:`src/communicator/amd/entry.py:56` — `MulticastCommunicator(rank: int, world_size: int, device_id: int = -1, comm_name: str = 'hpc-comm.sock')`
- **AMD 入口**:`src/communicator/amd/entry.py:56`(`MulticastCommunicator`,注册名 `MulticastCommunicator`)
- **CUDA 对应入口**:`src/communicator/entry.cc`
- **测试**:`tests/test_comm_amd.py`, `tests/test_fuse_allreduce_rmsnorm_high_throughput.py`, `tests/test_fuse_allreduce_rmsnorm_low_latency.py`


## 其它公开名字(类型/辅助)

- `QuantType`、`SoftmaxPolicy`:枚举;`MulticastHandle`、`empty_multimem`:多卡通信辅助;`version()`、`built_json`:版本信息。
- `is_ue8m0_scale`、`ue8m0_scale_ok`:UE8M0 路径的辅助函数(**计划删除**:改为代码内自动判断 scale,见内部笔记)。
- `torch.ops.hpc.group_gemm_fp8_cp_async` / `group_gemm_fp8_scatter_cp_async` / `fused_sampler_temperature_sample`:仅以 `torch.ops` 形式暴露(无同名 Python 包装,见各自入口)。
