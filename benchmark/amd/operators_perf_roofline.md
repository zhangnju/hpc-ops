# hpc-ops 在 AMD MI355(gfx950)上的算子:接口、性能(对 AITER / FlyDSL)与 roofline

本文档回答一个问题:**hpc-ops 在 AMD GPU 上的算子实现,单个算子的 GPU 耗时与 AMD 的两个参考库相比如何,离硬件理论上限还有多远。**

- **hpc-ops** 是面向大模型推理的算子库(attention、GEMM、MoE、归一化、采样等),主后端是 NVIDIA CUDA;AMD(ROCm)后端用 Python + Triton 实现了其中一部分,通过 `torch.ops.hpc.<算子名>` 调用。本文只关心这个 AMD 后端。
- **测什么:** 一张 AMD Instinct MI355X(gfx950)上,逐个算子、逐个测试形状,在随机合成输入下测单次调用的 GPU 耗时,并与 AITER、FlyDSL(两个 AMD 平台的算子库,见 §0.2)里的**同类算子**对比,再估计离 roofline(硬件算力/带宽上限)多远。
- **不测什么:** 这些都是**单个算子**的数字,**不是**整个模型的端到端延迟、吞吐或首 token 时间(§0.1)。
- **可复现的版本:** hpc-ops `34544d5` 加最近 4 个提交(分支 `amd_impl`)、整合编译器 FlagTree(上游 `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057))、AITER `300869ea2`、FlyDSL `fb3664a82`;逐步命令见 §15,驱动脚本与运行方法见 [`README.md`](README.md)。
- **阅读顺序:** §0 如何阅读这些数字(相对性能的定义、`n/N`、几何平均、形状符号)→ 摘要 → §1 性能摘要(每个算子一行)→ §1A 我们领先的 case 清单 → §2 算子与代码链接 → §3–§13 各类算子(每节先说明该算子是什么)→ §14 汇总(更快/更慢/离 roofline)→ §15 如何复现 → §16 诚实说明 → §17 数据来源 → 附录 A 术语表(不熟悉的词先查这里)。

## 0. 如何阅读这些数字:测了什么、没测什么、怎么算

### 0.1 测的是什么,不是什么

- **一个数字 = 一个算子、一次调用的 GPU 设备耗时。** '算子'指 hpc-ops 通过 `torch.ops.hpc.<name>` 注册的一个 operator(例如 `attention_prefill_bf16`:输入 Q、K、V,输出 attention 结果)。耗时用 HIP graph 计时(把很多次调用录进一个图再回放,去掉 CPU 侧的 launch 开销,见'计时方法'),输入是**随机合成数据**,形状取自表中标出的组合,运行在**一张 MI355X** 上。
- **不是模型级的数字。** 表里没有端到端延迟、吞吐(tokens/s)或首 token 时间(TTFT)。真实模型每个 Transformer 层都要调用一次 attention 算子,一次完整的 prefill 还包含 QKV 投影、RoPE、输出投影、MLP 等其他算子,还有调度、通信和采样;所以不能把单个算子的数字当成整个阶段的数字。例如'`attention_prefill_bf16` 比 FlyDSL 的同类算子慢 9%'只表示:**这个 attention 算子在这 15 个测试形状上平均慢 9%**,不表示'prefill 阶段慢 9%'。
- **prefill 与 decode 是推理的两个阶段,不是一个算子:** prefill = 一次并行处理整条 prompt;decode = 每个请求每步只生成 1 个(或 1+mtp 个)新 token,要读已缓存的 K/V。本文里带 prefill / decode 字样的行,指的都是'该阶段使用的某个 attention 算子',每个算子的注册名在各节标题里。
- **多卡通信算子没有测**(§13)。**只测了 gfx950(MI355X)**,gfx942 / gfx90a 未测(§16)。

### 0.2 参考库:AITER 与 FlyDSL

- **AITER**(AI Tensor Engine for ROCm,[ROCm/aiter](https://github.com/ROCm/aiter)):AMD 的高性能 AI 算子库,汇集 Composable Kernel(CK,AMD 的 C++ 模板 kernel 库)、手写汇编、Triton、HIP 等多种后端实现的 attention、GEMM、MoE、归一化、采样等算子,供 vLLM、SGLang 等推理框架直接调用。本文用它的源码 checkout(commit `300869ea2`);具体调用了哪个 AITER 函数,写在每一节开头的'对比:'一行。
- **FlyDSL**(Flexible layout Python DSL,[ROCm/FlyDSL](https://github.com/ROCm/FlyDSL)):一个用 Python 写 GPU kernel、经 MLIR 编译栈编译的 DSL;它的仓库里带有用 FlyDSL 写好的 attention、GEMM、MoE、归一化等 kernel,本文调用这些 kernel(`kernels.*`),版本为源码 commit `fb3664a82` 加 PyPI `flydsl==0.5.5`。FlyDSL 没有的算子,表中记作 `-`。
- 两个库**都是在同一台机器、同一会话、同一 GPU、同一计时方法、同一输入形状下重测的**,没有引用它们的公开数字。它们的算子与 hpc-ops 的算子在接口、精度、量化约定上不一定相同,见 §0.5。

### 0.3 相对性能怎么算(全文唯一定义)

**相对性能(全文唯一定义)**:相对性能 X = 参考耗时 ÷ 我们耗时 × 100,写作"达到对方的 X%"。这里"我们"= hpc-ops 的 AMD 实现,"参考"= AITER 或 FlyDSL 里的同类算子。X > 100 表示我们**更快**,快 (X−100)%;X < 100 表示我们**更慢**,慢 (100−X)%;X = 100 持平。所以快/慢 X% 指**性能(吞吐)**相差 X%,即 |参考耗时 ÷ 我们耗时 − 1|,**不是**耗时相差 X%(例:179% = 快 79%,对应耗时约少 44%;93% = 慢 7%)。全文每个相对性能都同时写出两种形式,如 `104% [快 4%]`、`93% [慢 7%]`;范围写作 "最好 / 中位 / 最差"。CSV 里的 `rel_*_pct` 列就是 X;本文只用"X% [快/慢 Y%]"的写法。

**算例:** 我们 20 µs、参考 30 µs → X = 30 ÷ 20 × 100 = 150%,写作 `150% [快 50%]`(我们的耗时是参考的 67%,相对性能是 150%);反过来我们 30 µs、参考 20 µs → X = 20 ÷ 30 × 100 ≈ 67%,写作 `67% [慢 33%]`。真实数据行:attention 算子 `B=1 S=1024`,我们 22.2 µs、AITER 34.1 µs → 34.1 ÷ 22.2 × 100 ≈ 154%,即 `154% [快 54%]`(§3.1 第一行)。

### 0.4 汇总数字:n/N、几何平均、最好/中位/最差、'领先'

- **形状(case)与 N:** 一个算子被放在若干个测试形状上测(例如 attention prefill 阶段的算子有 15 个 (B, S) 组合,decode 阶段的有 60 个 (mtp, B, ctx) 组合,§0.6);N 就是这个算子在该参考库上测到的形状总数。
- **'领先'与 n/N:** 某个形状上 X ≥ 100.5%(取整后快至少 1%)就称 hpc-ops 在该形状'领先'。`n/N` = N 个形状里有 n 个形状领先,用话说就是'在 N 个形状中有 n 个形状上,hpc-ops 比该参考库的同类算子快'。例:`2/15` = 15 个形状里 2 个更快;`0/15` = 15 个形状全部不更快。
- **几何平均(geomean):** 对 N 个 X 取几何平均,即 exp(平均(ln X))。用几何平均是因为 X 是比值:耗时只有参考一半的形状(200%)和耗时是参考两倍的形状(50%)应当抵消成持平,几何平均给出 100%,算术平均会给出 125% 而高估;它也不容易被单个极端形状带偏。但它会**掩盖局部领先**(小形状更快、大形状更慢时几何平均可能 < 100%),所以另给 n/N 和 §1A 的完整领先清单。
- **最好 / 中位 / 最差:** 这 N 个 X 里最大的、居中的、最小的一个,括号里写对应的形状。
- **roofline 利用率**(表里写作'roofline')= 理想耗时 ÷ 实测耗时,理想耗时按本机**实测**的算力/带宽上限算(§0 末的'roofline 定义与上限'),越接近 100% 越逼近硬件极限;带 `*` 或写作'延迟受限 / 小工作集'的行不作结论(原因同节)。

### 0.5 比较是否同口径(请务必看)

X 只有在'同输入、同语义、同精度'时才是严格的同约定比较。很多参考库没有与 hpc-ops 完全对应的算子,本文在每一节开头的'对比:'一行和表的'标注/注意/口径'列里说明,常见情形:参考算子读连续张量而我们读 paged KV cache(对我们不利);参考只做一次 GEMM 而我们做两次以得到 fp32 精度(`gemm_bf16xfp32`,对我们不利);FlyDSL 的 MoE stage 额外做 gather/SiLU/reduce(分组 GEMM 对 FlyDSL,口径对我们有利);参考只排序而我们还做 gather(`count_and_gather`,对我们不利);参考的输出类型、量化粒度、cache 布局不同;参考没有对应算子时只能用相近算子'类比'或根本没有对应(只给 roofline)。**标注为'类比 / 估算 / 接口不同'的行,其 X 只能当粗略参考,不要当作严格结论。** 完整清单见 §16。

### 0.6 形状符号

表里的形状是 `名=值` 的组合。同名符号在不同算子里含义可能略有不同,以下按出现的算子说明(详细术语见附录 A):

| 符号 | 含义 | 出现在 |
|---|---|---|
| B | 批大小:同一次调用里并行处理的序列(请求)条数 | attention、iHC、sampler 等 |
| S | 每条序列的 token 数(prompt 长度);MoE 前后处理里指 token 数 | attention prefill 阶段的算子、`count_and_gather`、`reduce`、STEM |
| ctx | decode 时每个请求**已缓存**的 KV 长度(token 数) | attention decode 阶段的算子 |
| mtp | 每个请求这一步一起验证的草稿 token 数(multi-token prediction):mtp=0 → 每请求 1 个 query token,mtp=2 → 3 个 | attention decode 阶段的算子 |
| HQ / HKV | query 头数 / KV 头数(GQA:多个 query 头共用一个 KV 头);本文 attention 固定 HQ=32、HKV=4 | attention、STEM |
| D | attention 的头维度(head dim),本文 D=128;**在 iHC 里 D / H 指 hidden 维** | attention、iHC |
| m | GEMM 的激活行数(同时处理的 token 数);GEMM 为 y[m,n] = x[m,k]·w[n,k]ᵀ | GEMM |
| N×K、n、k | 权重矩阵的输出维 × 输入维(`4096x7168` = N=4096、K=7168) | GEMM |
| G、m/grp | 分组 GEMM 的组数(MoE 里 = 专家数)、每组 token 数 | 分组 GEMM |
| E、T、topk | MoE 的专家数、本次调用的 token 数、每个 token 选中的专家数(本文 topk=8) | MoE |
| H、I | MoE / iHC / norm 的 hidden 维、MoE 专家的 intermediate 维 | MoE、iHC、norm、激活 |
| rows、inter、cap、valid | 激活算子的行数、intermediate 维、每专家容量、有效行数 | 激活与量化 |
| req、newtok、nq/nkv | RoPE 算子的请求数、prefill 时每请求新 token 数、Q 头数/KV 头数 | RoPE + KV 写入 |
| M、N、k | topk 算子的行数、每行 logits 数、选出的个数 | `topk` |
| V | 词表大小 | `fused_sampler` |

### 0.7 表格里的列和标记速查

- **`X% [快 Y%]` / `X% [慢 Y%]`:** 相对性能,定义见 §0.3。**越大越好**;耗时列(µs)**越小越好**。
- **n/N、领先形状数:** 见 §0.4。**几何平均 / 最好 / 中位 / 最差:** 同上。
- **roofline、占峰值、受限类型、AI:** roofline 利用率;受限类型 = 计算受限(算力是瓶颈)或访存受限(带宽是瓶颈);AI = 算术强度(每搬 1 字节做多少 FLOP),与机器平衡点比较决定受限类型(见'roofline 定义与上限')。
- **`*`、延迟受限、小工作集:** 耗时 < 10 µs(延迟受限,启动开销为主)或工作集 < 200 MB 且访存受限(小工作集,可能被 Infinity Cache 服务)的行,roofline 百分比不作结论。
- **依赖(§1A 的列):** 这一行的性能由哪个 hpc-ops 提交(哈希)或 FlagTree PR 带来,`PR03` 表示没有该 FlagTree 补丁就会明显变慢(§15.2),`—` 表示没有专门性能提交可归因。
- **口径 / 注意 / 标注 / 备注:** 该行与参考库对比时的口径差异或注意事项(§0.5),**对'领先'的解读要结合它**。
- **冷权重 / 热权重:** 冷 = 权重多份轮换跨约 1 GiB,每次调用都从 HBM 读;热 = 同一份权重反复用,可能留在缓存里。

### 硬件与软件

- 硬件:AMD Instinct MI355X(gfx950,256 CU,8 XCD)。
- hpc-ops:`34544d5` 加 `7453963`、`ffece37`、`0ad1086`、`0d7501b`(分支 `amd_impl`;`34544d5` 是此前性能数字所用的树,后四个提交只影响 STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32`,这四个算子已重测),工作树干净(仅有未跟踪的 `.claude/`),`build/lib.*/hpc` 与源码一致(见 §15.1)。
- 编译器:FlagTree `0.8.0+amd.git1beacc87`(Triton 3.6.0)= 上游 `flagos-ai/FlagTree` `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057)(分支 `repro-pr1-3-8-9`,头 `1beacc879`)。torch `2.10.0+rocm7.2.4.lw.git3d3aa833`。
- 参考库:AITER `<aiter-src>` @ `300869ea2`(`PYTHONPATH`);FlyDSL 源码 `<flydsl-src>` @ `fb3664a82` + PyPI `flydsl==0.5.5`。对照到哪个函数见各节开头。

### 计时方法

- 所有时间是 GPU 时间:HIP graph(attention prefill 阶段的算子与杂项算子用 `graph_timing.graph_bench`,见下;个别捕获失败的用 profiler kernel 时间)。hpc-ops 与 AITER 的行来自原来的同会话测量;**FlyDSL 的 `attention_prefill_bf16` 对照行以及 RoPE / RMSNorm / MoE 小算子行用修正后的计时在另一张卡(HIP 6、7)上重测**(原来的计时把 FlyDSL 高估了,见下);hpc-ops 与 AITER 在两种计时方法下的差别在 0.3% 内(`attention_prefill_bf16` 在 B=1 S=1024/4096/16384 的对照),所以它们的行沿用。
- attention prefill 阶段的算子:`graph_bench(rep=100 ms)`(每张图的调用次数由设备时间估计决定,10 次回放取中位;原来用 `do_bench_cudagraph` 由 eager 时间决定调用次数,对 host 开销大的库(FlyDSL,eager 一次约 128 ms)会变成一次调用一张图,多计约 10–120 µs,使 FlyDSL `attention_prefill_bf16` 对照耗时高估 5%–34%);decode 阶段的算子:把 R 份 KV 轮换放进一个 graph(目标 ≥1.5 GB,R≤64)以避开 MALL/L2 命中,取 20 次回放中位 ÷ R。attention 跑 2 遍,**取每个用例的最小值**。
- GEMM/MoE:`graph_us`,跑 3 个 rep,取最小值;"冷权重"= 多份权重轮换跨约 1 GiB。杂项:30 次预热,5 次 graph 测量取最小,3 遍再取最小。
- 空闲门控:每个批次开始前 GPU 占用 ≤ 5%,批次后冷却 20 秒再检查,被外来负载干扰的批次丢弃重跑(attention 最多重试 3 次,第 3 次接受并标记)。本次重跑所有批次一次通过,占用前后为 0–1%(`final_cmp/repro_pr1_3_8_9/logs/status.log`、各 `progress.txt`/`gate_*.log`:维护者本机的运行日志,不在仓库里)。

### roofline 定义与上限

- 实测上限(本机,Triton 可达;`hpcops_bench/mfma_peak.py`、`bw_ceiling.py`:维护者本机的微基准,不在仓库里):fp8 MFMA ≈ 3.9 PFLOPS,bf16 MFMA ≈ 1.84 PFLOPS,HBM 读 ≈ 5.8 TB/s。公开峰值(约 5 PFLOPS fp8、约 8 TB/s)**未经本机验证,本文不使用**,仅作脚注参考。用实测上限的原因:公开峰值没有在本机验证过,真实 kernel 通常也达不到;本文问的是'离本机用 Triton 能达到的上限还有多远'。
- attention prefill 阶段的算子:TFLOPS = 4·B·HQ·S²·D/2 ÷ 时间(causal),% = TFLOPS ÷ 对应 MFMA 上限;decode 阶段的算子:KV TB/s = 2·B·ctx·HKV·D·元素字节 ÷ 时间,% = ÷ 5.8 TB/s。GEMM/MoE:ideal 时间 = max(FLOPs ÷ 峰值, 字节 ÷ 5.8 TB/s),roofline % = ideal ÷ 实测(模型见 §4);杂项:% = 有效字节 ÷ 时间 ÷ 5.8 TB/s(`stem_oam_gemm` 用 fp8 MFMA 上限)。
- 杂项与 MoE 的 roofline 个别行略超过 100%:5.8 TB/s 是读上限,读写混合 kernel 可略超,字节模型有估计成分(MoE 用期望命中专家数),或有缓存辅助;不是错误,但也不是"超过硬件上限"的证据。
- 算术强度(AI)= FLOP ÷ 字节;AI 低于机器平衡点(fp8 672、bf16 317 FLOP/B)为访存受限,高于为计算受限。
- **不给百分比的情况**:工作集 < 200 MB 且访存受限的行可能被 MALL/Infinity Cache 服务(百分比可超过 100%);耗时 < 10 µs 的行由启动/爬坡开销支配。这些行在表中标 `*` 或"延迟受限/小工作集",统计 roofline 时只用"有效行";全部行都无效的算子写"不给百分比"。

## 摘要:相对 AITER / FlyDSL 的优势

**先说明怎么读这一节:** 下面每个'相对性能'都是 hpc-ops 的某个**算子**对 AITER / FlyDSL 里**同类算子**的单次调用 GPU 耗时之比(参考耗时 ÷ hpc-ops 耗时 × 100,`X% [快 Y%]` 表示 hpc-ops 更快 Y%,`[慢 Y%]` 表示更慢,算例见 §0.3),在若干测试形状上统计;'a/b'(如 24/33)表示'测了 b 个形状,其中 a 个形状上 hpc-ops 更快'(§0.4)。它们**不是**整个模型的 prefill / decode 延迟或吞吐。

在 MI355X (gfx950) 上,hpc-ops 的 AMD 后端覆盖 47 个注册算子,其中 37 个有同口径或类比的 AITER / FlyDSL 对照数据。**相对性能 X = 参考耗时 ÷ 我们耗时 × 100**,X > 100 表示我们更快(快 (X−100)%);下面按"整个算子族都领先"和"部分形状领先"分开写,数字来自 §1 / §1A / §14,明细和每个 case 见后文与 `benchmark/amd/data/ahead_cases.csv`(339 个领先 case)。

**整个算子族基本都领先的:**

- **GEMM / MoE 算子(FP8):** 分组 GEMM 算子(`group_gemm_pertensor_fp8`、`group_gemm_blockwise_fp8`)对 FlyDSL 的 MoE stage 在 9/10 个形状更快,几何平均 per-tensor 134% [快 34%]、blockwise 121% [快 21%],最好 164% [快 64%](注意 FlyDSL 的 stage 还含 gather/SiLU/reduce,口径对我们有利)。融合 MoE 算子 `fuse_moe`(per-tensor fp8)对 AITER 在 24/33 个 (E, T) 形状更快,几何平均 110% [快 10%],最好 152% [快 52%](E=128, T=16384),roofline 约 95%;`fuse_moe_blockwise` 对 AITER 最好 201% [快 101%](E=128, T=16384),几何平均 105% [快 5%]。
- **`group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,对 AITER 5 个后端中最快者):** 冷权重几何平均 119% [快 19%],m ≤ 1024 时在 17/36 个形状更快,最好 415% [快 315%](1536×8192, m=1);m ≥ 4096 时落后 14%–25%,因为 AITER 最快的后端使用预混洗权重。
- **访存型小算子:** `rope_norm_store_kv` 对 AITER 默认配置 8/8 个形状更快,几何平均 217% [快 117%],最好 386% [快 286%];`fused_rmsnorm_with_scale`(输出 fp8)对 AITER(bf16 输出)12/12 更快,几何平均 180% [快 80%];`count_and_gather` 对 AITER 排序 + gather 的代理 4/4 更快,几何平均 161% [快 61%](代理含 3 个胶水 kernel,S=4096 我们自己的 gather 比 torch 慢约 9%);`reduce` 对 AITER 3/5 更快(120% [快 20%],部分落在 MALL 常驻的工作集上,K=8 大 S 比 `torch.sum` 慢约 11%);`fuse_ihc_head` 6/6 更快(124% [快 24%]);`act_mul_and_quant` 对 per-128 动态量化 4/4 更快(150% [快 50%])。其中 `fused_rmsnorm_with_scale`、动态量化相关行的输出类型或量化约定与参考不同,`rope_norm_store_kv` 的 `clear_tail=False` 变体只在无人读 KV 尾部时有效,采样算子 `fused_sampler` 在 B=1 的大幅领先来自 AITER `random_sample` 的单 block 串行 kernel;`gated_mla_gemm` 的领先主要来自省掉参考的门控 kernel,`gemm_bf16xfp32` 对 AITER 的领先是对其无调优配置的兜底路径,`fuse_moe` per-tensor 对 FlyDSL 的估算在小 T 时含 AITER 多出的 kernel;这些都已在各行标注。

**部分形状领先的(以小序列 / 小批量为主):**

- **attention prefill 阶段的算子**(`attention_prefill_bf16`、`attention_with_kvcache_prefill_bf16/fp8`;注意这是单个 attention 算子,不是整个模型的 prefill):对 AITER,`attention_prefill_bf16` 和 `attention_with_kvcache_prefill_fp8`(K/V per-tensor)在 B=1、S ≤ 2048 的形状更快(最好分别 154% [快 54%]、150% [快 50%]),大序列落后(`attention_prefill_bf16` 在 15 个形状上的几何平均 91% [慢 9%],`attention_with_kvcache_prefill_fp8` per-tensor 85% [慢 15%]);对 FlyDSL(按修正后的计时重测),`attention_prefill_bf16` 只在 1/15 个形状更快(B=1 S=1024,114% [快 14%]),15 个形状的几何平均 91% [慢 9%];`attention_with_kvcache_prefill_bf16`(paged KV)1/15,85% [慢 15%]。
- **attention decode 阶段的算子**(`attention_decode_bf16`、`attention_decode_fp8`;同样是单个 attention 算子):`attention_decode_fp8`(K per-tensor)对 AITER 和 FlyDSL 各在 17/60 个形状更快(60 个 (mtp, B, ctx) 组合),最好分别 139% [快 39%](mtp=2, B=8, ctx=32768)和 190% [快 90%](mtp=0, B=1, ctx=16384);`attention_decode_bf16` 对 AITER 在 16/60 个形状更快(最好 111% [快 11%]);几何平均 92%–97%,接近持平。

**依赖与前提:** `attention_with_kvcache_prefill_fp8`、分组 GEMM 和 `fuse_moe` 这些算子的领先依赖 FlagTree 的 padded LDS 布局改动(PR03,#1984);没有它,`attention_with_kvcache_prefill_fp8`(K/V per-tensor)的单次耗时慢 16%–36%、分组 GEMM 算子慢 1.7%–11%(§15)。这些数字使用的是 §15 给出的整合编译器和 hpc-ops 提交,复现步骤见 §15。

**仍然落后的(完整列表见 §14 C):** `attention_with_kvcache_prefill_fp8`(K per-token;对 AITER 的 per-tensor 算子类比,从不领先)、`gated_mla_gemm` 的大 m(m≥1024,对 AITER 78%–83%)、`topk`(对 AITER 66%–72%)、attention prefill 算子的大序列形状、`attention_decode_bf16` / `attention_decode_fp8` 在 mtp=2、B=1 和大 batch 时低至 58%–66%、`group_gemm_blockwise_fp8` 稠密 GEMM 的大 m。

### 给维护者:这段时间做了什么(项目记录,只想读结果的读者可跳过)

- **hpc-ops(分支 `amd_impl`,`34544d5` 加最近 4 个提交):** 在 AMD 后端上对 attention(prefill、decode)、FP8 分组 GEMM 与稠密 blockwise GEMM、`fuse_moe`、topk、RoPE + KV 写入、iHC、激活与归一化做了性能优化,共 12 个性能提交加 1 个格式化提交(最近一轮 4 个:STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32`;提交清单和每个提交拉动的算子见 §15.1);同时校验了正确性(完整测试 3133 通过 / 91 跳过)。
- **FlagTree 编译器:** 在 hpc-ops 的优化与测试中发现并定位了编译器问题,向 `flagos-ai/FlagTree` 提交了 5 个 PR:#1985(membar 写后读修复)、#1984(CDNA4 异步拷贝 padded LDS 布局,其中包含对 `attention_prefill_bf16` 在 S=2048 变慢的修复)、#2049(8 warp BlockPingpong 的 `async_wait` 修复)、#2051(BlockPingpong 正确性修复的上游移植)、[#2057](https://github.com/flagos-ai/FlagTree/pull/2057)(range analysis trip count 修复,PR09)。其中 #1984、#1985、#2049 已合并进 FlagTree main(合并提交 `92ffd056d`、`2f003bd86`、`b733a5c0d`)。对 hpc-ops 的性能真正必需的只有 PR03,其余是正确性或稳定性修复(§15.2)。
- **对比与复现:** 在同一台机器、同一会话里与 AITER、FlyDSL 对比,并用上游 `e9c0b247f` 加上述 PR 的编译器完整重跑了 attention、GEMM/MoE、其他算子三组 benchmark;§15 给出了 hpc-ops 提交、FlagTree PR 与逐步命令。

## 1. 性能摘要(每个算子族一行)

**怎么读下表:**每一行是 hpc-ops 的一个算子(变体)与 AITER / FlyDSL 里**同类算子**的逐形状对比再汇总;相对性能 X = 参考耗时 ÷ hpc-ops 耗时 × 100(定义与算例见 §0;X > 100% 表示 hpc-ops 更快,`快`/`慢`标注的是性能差);每行列出:几何平均、比参考快的形状数 n/N(X ≥ 100.5%,即取整后快 ≥1%;N = 该行测的形状总数)、最好 case(带形状)、中位、最差(带形状)。**几何平均会掩盖局部领先**,每个领先 case 的完整清单见 §1A。roofline 只用有效行(非延迟受限、非小工作集),括号为 有效行数/总行数;`-`表示没有对应的参考。标注为"类比/估算/接口不同"的行不是严格同约定,看各节的口径说明。

| 类别 | 算子(注册名与变体) | 详情节 | 对 AITER 的相对性能:几何平均 | 比 AITER 快的形状数 n/N(N = 该行测的形状总数) | 对 AITER 的相对性能:最好(形状) | 对 AITER 的相对性能:中位 | 对 AITER 的相对性能:最差(形状) | 对 FlyDSL 的相对性能:几何平均 | 比 FlyDSL 快的形状数 n/N(N = 该行测的形状总数) | 对 FlyDSL 的相对性能:最好(形状) | 对 FlyDSL 的相对性能:中位 | 对 FlyDSL 的相对性能:最差(形状) | roofline 利用率:中位 / 最高(有效行数/总行数) | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Attention | `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | §3.1 | AITER 91% [慢 9%] | 2/15 | 154% [快 54%](B=1 S=1024) | 86% [慢 14%] | 83% [慢 17%](B=1 S=4096) | FlyDSL 91% [慢 9%] | 1/15 | 114% [快 14%](B=1 S=1024) | 89% [慢 11%] | 85% [慢 15%](B=1 S=4096) | 53% / 62% (15/15 行有效) |  |
| Attention | `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | §3.2 | AITER 86% [慢 14%] | 2/15 | 141% [快 41%](B=1 S=1024) | 81% [慢 19%] | 77% [慢 23%](B=1 S=4096) | FlyDSL 85% [慢 15%] | 1/15 | 104% [快 4%](B=1 S=1024) | 82% [慢 18%] | 79% [慢 21%](B=1 S=4096) | 51% / 58% (15/15 行有效) | 参考非分页 |
| Attention | `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | §3.3 | AITER 85% [慢 15%] | 2/15 | 150% [快 50%](B=1 S=1024) | 79% [慢 21%] | 77% [慢 23%](B=2 S=16384) | FlyDSL 92% [慢 8%] | 1/15 | 134% [快 34%](B=1 S=2048) | 89% [慢 11%] | 87% [慢 13%](B=2 S=8192) | 37% / 46% (15/15 行有效) | 参考非分页 |
| Attention | `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | §3.4 | AITER 58% [慢 42%] | 0/15 | 87% [慢 13%](B=1 S=1024) | 55% [慢 45%] | 52% [慢 48%](B=1 S=4096) | FlyDSL 62% [慢 38%] | 0/15 | 85% [慢 15%](B=1 S=2048) | 62% [慢 38%] | 57% [慢 43%](B=1 S=1024) | 26% / 32% (15/15 行有效) | 对 per-tensor 参考,类比 |
| Attention | `attention_with_kvcache_blocksparse_prefill_fp8`(fp8,prefill 阶段,块稀疏) | §3.5 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 36% / 42% (12/12 行有效) | 无对应 |
| Attention | `attention_decode_bf16`(bf16,decode 阶段) | §3.6 | AITER 92% [慢 8%] | 16/60 | 111% [快 11%](mtp=2 B=8 ctx=32768) | 95% [慢 5%] | 66% [慢 34%](mtp=2 B=1 ctx=16384) | FlyDSL - | - | - | - | - | 80% / 106% (60/60 行有效) | FlyDSL 无 bf16 decode |
| Attention | `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | §3.7 | AITER 94% [慢 6%] | 17/60 | 139% [快 39%](mtp=2 B=8 ctx=32768) | 94% [慢 6%] | 60% [慢 40%](mtp=2 B=64 ctx=2048) | FlyDSL 97% [慢 3%] | 17/60 | 190% [快 90%](mtp=0 B=1 ctx=16384) | 95% [慢 5%] | 67% [慢 33%](mtp=2 B=64 ctx=2048) | 74% / 98% (58/60 行有效);含无效行的中位 73%(含延迟受限/小工作集行,仅供参考) | AITER HIP fp8 精度较低;对 AITER 的最好 case 是对其 HIP 路径,同形状 FlyDSL 更快 |
| Attention | `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | §3.8 | AITER 84% [慢 16%] | 10/60 | 119% [快 19%](mtp=0 B=8 ctx=32768) | 84% [慢 16%] | 58% [慢 42%](mtp=2 B=64 ctx=2048) | FlyDSL 90% [慢 10%] | 7/60 | 160% [快 60%](mtp=0 B=1 ctx=16384) | 88% [慢 12%] | 73% [慢 27%](mtp=2 B=64 ctx=2048) | 60% / 95% (59/60 行有效);含无效行的中位 60%(含延迟受限/小工作集行,仅供参考) | AITER 行为 per-tensor 类比 |
| GEMM | `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | §4.1 | AITER 119% [快 19%] | 17/36 | 415% [快 315%](1536x8192 m=1) | 100% [持平] | 71% [慢 29%](1536x8192 m=8192) | FlyDSL - | - | - | - | - | 29% / 52% (27/36 行有效);含无效行的中位 31%(含延迟受限/小工作集行,仅供参考) | AITER 取 5 后端最快,含预混洗权重后端(对我们不利) |
| GEMM | `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | §4.1 | AITER 108% [快 8%] | 16/36 | 297% [快 197%](4096x7168 m=1) | 97% [慢 3%] | 67% [慢 33%](7168x2048 m=32) | FlyDSL - | - | - | - | - | 41% / 52% (12/36 行有效);含无效行的中位 36%(含延迟受限/小工作集行,仅供参考) | 同上 |
| GEMM | `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8) | §4.2 | AITER - | - | - | - | - | FlyDSL 134% [快 34%] | 9/10 | 164% [快 64%](G=32 stage2 7168x2048 m/grp=1024) | 149% [快 49%] | 99% [慢 1%](G=32 stage2 7168x2048 m/grp=8) | 65% / 102% (10/10 行有效) | FlyDSL stage 含额外工作(对我们有利的口径) |
| GEMM | `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8) | §4.3 | AITER - | - | - | - | - | FlyDSL 121% [快 21%] | 9/10 | 143% [快 43%](G=32 stage2 7168x2048 m/grp=1024) | 130% [快 30%] | 95% [慢 5%](G=32 stage2 7168x2048 m/grp=8) | 59% / 97% (10/10 行有效) | FlyDSL stage 含额外工作(对我们有利的口径) |
| GEMM | `gemm_bf16xfp32`(单次参考口径) | §4.5 | AITER 74% [慢 26%] | 3/14 | 146% [快 46%](n=192 K=4096 m=16) | 71% [慢 29%] | 36% [慢 64%](n=2048 K=4096 m=32768) | FlyDSL 75% [慢 25%] | 0/14 | 100% [持平](n=192 K=4096 m=64) | 78% [慢 22%] | 50% [慢 50%](n=2048 K=4096 m=32768) | 47% / 60% (5/14 行有效);含无效行的中位 36%(含延迟受限/小工作集行,仅供参考) | 我们 2 次 GEMM 得 fp32 精度,参考 1 次;对 AITER 的 3 个领先是对其'没有调优配置'的兜底路径(hipBLASLt / skinny kernel) |
| GEMM | `gated_mla_gemm` | §4.6 | AITER 90% [慢 10%] | 1/6 | 117% [快 17%](N=16384 K=6144 m=256) | 87% [慢 13%] | 78% [慢 22%](N=16384 K=6144 m=16384) | FlyDSL 91% [慢 9%] | 2/6 | 105% [快 5%](N=16384 K=6144 m=64) | 91% [慢 9%] | 81% [慢 19%](N=16384 K=6144 m=16384) | 55% / 80% (6/6 行有效) | 参考 = GEMM + torch 门控;领先主要来自省掉参考的门控 kernel,对 AITER 单纯 GEMM 在 m≥1024 仍落后(m=1024 约 67%),只有 m=256 例外 |
| GEMM | `group_gemm_pertensor_fp8`(分组 GEMM 扫描,只有 roofline) | §4.4 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 67% / 102% (15/15 行有效) | 无对应 |
| GEMM | `group_gemm_blockwise_fp8`(分组 GEMM 扫描,只有 roofline) | §4.4 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 62% / 98% (15/15 行有效) | 无对应 |
| GEMM | `group_gemm_fp8`(旧入口) | §4.4 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 67% / 102% (15/15 行有效) | 无对应 |
| MoE | `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | §5.1 | AITER 110% [快 10%] | 24/33 | 152% [快 52%](E=128 T=16384) | 107% [快 7%] | 89% [慢 11%](E=32 T=4) | FlyDSL 110% [快 10%] | 17/22 | 143% [快 43%](E=128 T=16384) | 107% [快 7%] | 88% [慢 12%](E=128 T=1024) | 95% / 108% (33/33 行有效) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| MoE | `fuse_moe_blockwise` | §5.2 | AITER 105% [快 5%] | 10/33 | 201% [快 101%](E=128 T=16384) | 98% [慢 2%] | 81% [慢 19%](E=32 T=4) | FlyDSL 96% [慢 4%] | 8/22 | 111% [快 11%](E=32 T=8) | 96% [慢 4%] | 73% [慢 27%](E=128 T=1024) | 89% / 106% (33/33 行有效) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| MoE | `fuse_moe_mxfp8` | §5.3 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 39% / 86% (9/10 行有效);含无效行的中位 39%(含延迟受限/小工作集行,仅供参考) | 无对应 |
| MoE | `count_and_gather`(对 AITER 排序 + gather 代理) | §5.4 | AITER 161% [快 61%] | 4/4 | 328% [快 228%](S=1 K=8 E=256 H=7168) | 145% [快 45%] | 102% [快 2%](S=4096 K=8 E=256 H=7168) | FlyDSL - | - | - | - | - | 60% / 62% (2/4 行有效);含无效行的中位 33%(含延迟受限/小工作集行,仅供参考) | 代理里含 3 个胶水 kernel(profiler);S=4096 我们自己的 gather 比 torch 慢约 9%;`fuse_moe` 不走这个 gather |
| MoE | `count_and_gather`(对纯排序参考) | §5.4 | AITER 27% [慢 73%] | 2/12 | 150% [快 50%](S=1 K=8 E=256 H=7168) | 39% [慢 61%] | 4% [慢 96%](S=16384 K=8 E=256 H=7168) | FlyDSL 25% [慢 75%] | 0/4 | 67% [慢 33%](S=64 K=8 E=256 H=7168) | 39% [慢 61%] | 7% [慢 93%](S=16384 K=8 E=256 H=7168) | 60% / 62% (2/4 行有效);含无效行的中位 33%(含延迟受限/小工作集行,仅供参考) | 口径不同:参考只排序,我们还做 gather(对我们不利) |
| MoE | `reduce` | §5.5 | AITER 120% [快 20%] | 3/5 | 159% [快 59%](S=64 K=8 H=7168) | 134% [快 34%] | 88% [慢 12%](S=4096 K=8 H=7168) | FlyDSL 93% [慢 7%] | 1/5 | 101% [快 1%](S=16384 K=8 H=7168) | 98% [慢 2%] | 80% [慢 20%](S=64 K=8 H=7168) | 87% / 120% (3/5 行有效);含无效行的中位 86%(含延迟受限/小工作集行,仅供参考) | K=8 时 AITER 退化为 torch.sum;K=4 S=4096 的领先落在 MALL 常驻的工作集上,K=8 大 S 比 torch.sum 慢约 11% |
| iHC | `fuse_ihc_pre` | §6 | AITER 105% [快 5%] | 4/6 | 123% [快 23%](B=1 hc=4 H=4096) | 106% [快 6%] | 83% [慢 17%](B=128 hc=4 H=4096) | FlyDSL - | - | - | - | - | 47% / 50% (3/6 行有效);含无效行的中位 43%(含延迟受限/小工作集行,仅供参考) | 接口不同,类比 |
| iHC | `fuse_ihc_post` | §6 | AITER 98% [慢 2%] | 1/6 | 105% [快 5%](B=128 hc=4 H=4096) | 98% [慢 2%] | 94% [慢 6%](B=4096 hc=4 H=4096) | FlyDSL - | - | - | - | - | 99% / 102% (4/6 行有效);含无效行的中位 96%(含延迟受限/小工作集行,仅供参考) | 接口不同,类比 |
| iHC | `fuse_ihc_head` | §6 | AITER 124% [快 24%] | 6/6 | 153% [快 53%](B=4096 hc=4 H=4096) | 123% [快 23%] | 107% [快 7%](B=1 hc=4 H=4096) | FlyDSL - | - | - | - | - | 58% / 59% (3/6 行有效);含无效行的中位 55%(含延迟受限/小工作集行,仅供参考) | 接口不同,类比 |
| iHC | `fuse_ihc_post_pre` | §6 | AITER 101% [快 1%] | 3/6 | 135% [快 35%](B=1 hc=4 H=4096) | 99% [慢 1%] | 84% [慢 16%](B=4096 hc=4 H=6144) | FlyDSL - | - | - | - | - | 64% / 70% (4/6 行有效);含无效行的中位 61%(含延迟受限/小工作集行,仅供参考) | 接口不同,类比 |
| RoPE | `rope_norm_store_kv` 默认(clear_tail=True) | §7 | AITER 217% [快 117%] | 8/8 | 386% [快 286%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 208% [快 108%] | 101% [快 1%](decode req=256 ctx=2048 rows=256 nq/nkv=64/8) | FlyDSL 181% [快 81%] | 6/8 | 358% [快 258%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 210% [快 110%] | 67% [慢 33%](decode req=256 ctx=2048 rows=256 nq/nkv=64/8) | 107% / 107% (2/8 行有效);含无效行的中位 47%(含延迟受限/小工作集行,仅供参考) | FlyDSL 仅 rope(对 policy 0) |
| RoPE | `rope_norm_store_kv` clear_tail=False | §7 | AITER 259% [快 159%] | 8/8 | 384% [快 284%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 256% [快 156%] | 170% [快 70%](decode req=1 ctx=2048 rows=1 nq/nkv=64/8) | FlyDSL 217% [快 117%] | 8/8 | 357% [快 257%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 219% [快 119%] | 127% [快 27%](decode req=64 ctx=2048 rows=64 nq/nkv=8/1) | 107% / 107% (2/8 行有效);含无效行的中位 63%(含延迟受限/小工作集行,仅供参考) | 前提:无人读 KV 尾部 |
| RoPE | `rope_norm_store_kv_fp8` 默认 | §7 | AITER 189% [快 89%] | 8/8 | 338% [快 238%](prefill req=8 newtok=512 rows=4096 nq/nkv=64/8) | 154% [快 54%] | 114% [快 14%](decode req=64 ctx=2048 rows=64 nq/nkv=64/8) | FlyDSL - | - | - | - | - | 70% / 71% (2/8 行有效);含无效行的中位 25%(含延迟受限/小工作集行,仅供参考) |  |
| RoPE | `rope_norm_store_kv_fp8` clear_tail=False | §7 | AITER 210% [快 110%] | 8/8 | 338% [快 238%](prefill req=8 newtok=512 rows=4096 nq/nkv=64/8) | 180% [快 80%] | 148% [快 48%](decode req=64 ctx=2048 rows=64 nq/nkv=64/8) | FlyDSL - | - | - | - | - | 70% / 70% (2/8 行有效);含无效行的中位 30%(含延迟受限/小工作集行,仅供参考) | 前提:无人读 KV 尾部 |
| 激活 | `act_mul_and_quant` | §8 | AITER 100% [持平] | 2/4 | 102% [快 2%](rows=4096 inter=4608) | 100% [持平] | 96% [慢 4%](rows=32768 inter=4608) | FlyDSL - | - | - | - | - | 103% / 103% (1/4 行有效);含无效行的中位 57%(含延迟受限/小工作集行,仅供参考) | 同约定 |
| 激活 | `act_mul_and_quant`(对 per-128 动态量化) | §8 | AITER 150% [快 50%] | 4/4 | 155% [快 55%](rows=32768 inter=4608) | 151% [快 51%] | 142% [快 42%](rows=1 inter=4608) | FlyDSL - | - | - | - | - | 103% / 103% (1/4 行有效);含无效行的中位 57%(含延迟受限/小工作集行,仅供参考) | 约定不同(AITER 做 per-128 动态量化) |
| 激活 | `masked_act_mul_and_quant`(对 AITER 稠密) | §8 | AITER 104% [快 4%] | 3/3 | 105% [快 5%](E=32 cap=1024 inter=4096 valid=32768 (full)) | 105% [快 5%] | 104% [快 4%](E=32 cap=336 inter=2048 valid=10752 (full)) | FlyDSL - | - | - | - | - | 113% / 113% (1/3 行有效);含无效行的中位 106%(含延迟受限/小工作集行,仅供参考) | AITER 无 mask |
| 激活 | `masked_act_mul_and_quant`(对 AITER 全部含填充行) | §8 | AITER 136% [快 36%] | 3/3 | 139% [快 39%](E=128 cap=128 inter=2048 valid=10517 (partial)) | 137% [快 37%] | 133% [快 33%](E=32 cap=336 inter=2048 valid=6780 (partial)) | FlyDSL - | - | - | - | - | 99% / 99% (1/3 行有效);含无效行的中位 90%(含延迟受限/小工作集行,仅供参考) | AITER 需处理填充行,有利于我们 |
| 激活 | `masked_act_mul_and_blockwise_quant` | §8 | AITER 101% [快 1%] | 1/3 | 108% [快 8%](E=32 cap=1024 inter=4096 valid=32768 (full)) | 98% [慢 2%] | 97% [慢 3%](E=32 cap=336 inter=2048 valid=10752 (full)) | FlyDSL - | - | - | - | - | 103% / 103% (1/3 行有效);含无效行的中位 98%(含延迟受限/小工作集行,仅供参考) |  |
| 激活 | `scaled_fp8_quant`(对 static) | §8 | AITER 103% [快 3%] | 4/5 | 106% [快 6%](rows=65536 H=7168) | 104% [快 4%] | 100% [持平](rows=16384 H=4096) | FlyDSL - | - | - | - | - | 114% / 126% (2/5 行有效);含无效行的中位 102%(含延迟受限/小工作集行,仅供参考) | 逐位一致 |
| 激活 | `scaled_fp8_quant`(对 dynamic) | §8 | AITER 439% [快 339%] | 5/5 | 794% [快 694%](rows=16384 H=4096) | 421% [快 321%] | 300% [快 200%](rows=1 H=7168) | FlyDSL - | - | - | - | - | 114% / 126% (2/5 行有效);含无效行的中位 102%(含延迟受限/小工作集行,仅供参考) | 约定不同(AITER 动态 scale) |
| 归一化 | `fused_rmsnorm_with_scale`(对 bf16 输出) | §9 | AITER 180% [快 80%] | 12/12 | 242% [快 142%](H=7168 T=64) | 170% [快 70%] | 142% [快 42%](H=7168 T=65536) | FlyDSL 120% [快 20%] | 10/12 | 182% [快 82%](H=4096 T=4096) | 119% [快 19%] | 92% [慢 8%](H=4096 T=1) | 104% / 105% (3/12 行有效);含无效行的中位 55%(含延迟受限/小工作集行,仅供参考) | 输出类型不同(我们 fp8,字节更少) |
| 归一化 | `fused_rmsnorm_with_scale`(对动态量化) | §9 | AITER 283% [快 183%] | 12/12 | 440% [快 340%](H=7168 T=64) | 298% [快 198%] | 196% [快 96%](H=7168 T=65536) | FlyDSL - | - | - | - | - | 104% / 105% (3/12 行有效);含无效行的中位 55%(含延迟受限/小工作集行,仅供参考) | 约定不同(AITER 动态量化) |
| TopK | `topk`(对 `top_k_per_row_prefill`) | §10 | AITER 72% [慢 28%] | 0/9 | 93% [慢 7%](M=64 N=65536 k=2048) | 73% [慢 27%] | 51% [慢 49%](M=1024 N=32768 k=2048) | FlyDSL - | - | - | - | - | 41% / 41% (1/9 行有效);含无效行的中位 11%(含延迟受限/小工作集行,仅供参考) | FlyDSL 无对应 |
| TopK | `topk`(对 `topk_select`) | §10 | AITER 66% [慢 34%] | 1/9 | 136% [快 36%](M=64 N=32768 k=512) | 73% [慢 27%] | 32% [慢 68%](M=1024 N=32768 k=2048) | FlyDSL - | - | - | - | - | 41% / 41% (1/9 行有效);含无效行的中位 11%(含延迟受限/小工作集行,仅供参考) |  |
| 采样 | `fused_sampler`(temperature,对 `random_sample`) | §11 | AITER 431% [快 331%] | 8/8 | 1181% [快 1081%](B=1 V=120832 float32) | 575% [快 475%] | 112% [快 12%](B=256 V=120832 float32) | FlyDSL - | - | - | - | - | 不给百分比(全部 8 行为小工作集/延迟受限;参考:全部行中位 13%,可能被缓存抬高或被启动开销支配) | B=1 的差距来自 AITER `random_sample` 是单 block 串行 kernel(grid=[1],51 µs),不是启动开销;B=256 持平(profiler 实测) |
| 采样 | `fused_sampler`(temperature,对 `greedy_sample`) | §11 | AITER 82% [慢 18%] | 4/8 | 218% [快 118%](B=1 V=120832 float32) | 97% [慢 3%] | 23% [慢 77%](B=256 V=120832 bfloat16) | FlyDSL - | - | - | - | - | 不给百分比(全部 8 行为小工作集/延迟受限;参考:全部行中位 13%,可能被缓存抬高或被启动开销支配) | 语义不同:argmax 下限 |
| 采样 | `fused_sampler`(topk+topp,对 softmax+`top_k_top_p`) | §11 | AITER 506% [快 406%] | 4/4 | 1043% [快 943%](B=8 V=120832 float32) | 584% [快 484%] | 194% [快 94%](B=256 V=120832 float32) | FlyDSL - | - | - | - | - | 不给百分比(全部 4 行为小工作集/延迟受限;参考:全部行中位 5%,可能被缓存抬高或被启动开销支配) | 管线类比,约定不同 |
| STEM | `stem_oam_prep_paged_kv` | §12 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 不给百分比(全部 3 行为小工作集/延迟受限;参考:全部行中位 43%,可能被缓存抬高或被启动开销支配) | 无对应 |
| STEM | `stem_oam_prep_varlen_q` | §12 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 62% / 63% (2/3 行有效);含无效行的中位 62%(含延迟受限/小工作集行,仅供参考) | 无对应 |
| STEM | `stem_oam_gemm` | §12 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 14% / 34% (3/3 行有效) | 无对应 |
| STEM | `stem_tpd` | §12 | AITER - | - | - | - | - | FlyDSL - | - | - | - | - | 不给百分比(全部 4 行为小工作集/延迟受限;参考:全部行中位 19%,可能被缓存抬高或被启动开销支配) | 无对应 |

图例:每行 = 一个 hpc-ops 算子(的一个变体)在若干个测试形状上与 AITER / FlyDSL 的**同类算子**逐形状比较、再汇总;N = 该行的形状总数(attention prefill 每个算子 15 个 (B, S) 组合,decode 每个算子 60 个 (mtp, B, ctx) 组合,其余算子见各节);相对性能 X = 参考耗时 ÷ hpc-ops 耗时 × 100,>100% 表示 hpc-ops 更快(**越大越好**),单元格写作 `X% [快/慢 Y%]`;'n/N' = 在 N 个形状中有 n 个形状上 hpc-ops 比该参考快(X ≥ 100.5%,即取整后快至少 1%);几何平均 = N 个 X 的几何平均,最好/中位/最差 = N 个 X 里最大/居中/最小的一个(括号里是对应形状);`-` = 该参考库没有对应算子;所有数字都是**单个算子**的 GPU 耗时之比,不是模型级的延迟或吞吐;形状符号(B、S、mtp、ctx、m、E、T 等)见 §0 的'形状符号'表,术语见附录 A。

**分维度的领先计数**(同一族按形状维度拆开:prefill 按 S、B;decode 按 mtp、B、ctx;稠密 GEMM 按 m;`fuse_moe` 按 E、T;其余算子按各自的主要维度):

| 算子(注册名与变体) | 只看这一子集:维度=取值 | 比 AITER 快的形状数 n/N(N = 子集形状数) | 对 AITER 的相对性能:最好 case | 对 AITER 的相对性能:几何平均 | 比 FlyDSL 快的形状数 n/N(N = 子集形状数) | 对 FlyDSL 的相对性能:最好 case | 对 FlyDSL 的相对性能:几何平均 |
|---|---|---|---|---|---|---|---|
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | S=1024 | 1/3 | 154% [快 54%](B=1 S=1024) | 111% [快 11%] | 1/3 | 114% [快 14%](B=1 S=1024) | 100% [持平] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | S=2048 | 1/3 | 107% [快 7%](B=1 S=2048) | 95% [慢 5%] | 0/3 | 98% [慢 2%](B=1 S=2048) | 92% [慢 8%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | S=4096 | 0/3 | 86% [慢 14%](B=4 S=4096) | 85% [慢 15%] | 0/3 | 86% [慢 14%](B=4 S=4096) | 86% [慢 14%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | S=8192 | 0/3 | 86% [慢 14%](B=2 S=8192) | 85% [慢 15%] | 0/3 | 90% [慢 10%](B=2 S=8192) | 88% [慢 12%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | S=16384 | 0/2 | 86% [慢 14%](B=2 S=16384) | 85% [慢 15%] | 0/2 | 89% [慢 11%](B=2 S=16384) | 88% [慢 12%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | S=32768 | 0/1 | 84% [慢 16%](B=1 S=32768) | 84% [慢 16%] | 0/1 | 87% [慢 13%](B=1 S=32768) | 87% [慢 13%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | B=1 | 2/6 | 154% [快 54%](B=1 S=1024) | 97% [慢 3%] | 1/6 | 114% [快 14%](B=1 S=1024) | 92% [慢 8%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | B=2 | 0/2 | 86% [慢 14%](B=2 S=8192) | 86% [慢 14%] | 0/2 | 90% [慢 10%](B=2 S=8192) | 89% [慢 11%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | B=4 | 0/3 | 88% [慢 12%](B=4 S=2048) | 86% [慢 14%] | 0/3 | 90% [慢 10%](B=4 S=2048) | 88% [慢 12%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | B=8 | 0/2 | 94% [慢 6%](B=8 S=1024) | 90% [慢 10%] | 0/2 | 95% [慢 5%](B=8 S=1024) | 91% [慢 9%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | B=16 | 0/1 | 91% [慢 9%](B=16 S=2048) | 91% [慢 9%] | 0/1 | 90% [慢 10%](B=16 S=2048) | 90% [慢 10%] |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | B=32 | 0/1 | 94% [慢 6%](B=32 S=1024) | 94% [慢 6%] | 0/1 | 93% [慢 7%](B=32 S=1024) | 93% [慢 7%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | S=1024 | 1/3 | 141% [快 41%](B=1 S=1024) | 104% [快 4%] | 1/3 | 104% [快 4%](B=1 S=1024) | 94% [慢 6%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | S=2048 | 1/3 | 103% [快 3%](B=1 S=2048) | 91% [慢 9%] | 0/3 | 94% [慢 6%](B=1 S=2048) | 88% [慢 12%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | S=4096 | 0/3 | 82% [慢 18%](B=4 S=4096) | 80% [慢 20%] | 0/3 | 82% [慢 18%](B=4 S=4096) | 81% [慢 19%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | S=8192 | 0/3 | 80% [慢 20%](B=1 S=8192) | 79% [慢 21%] | 0/3 | 83% [慢 17%](B=2 S=8192) | 82% [慢 18%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | S=16384 | 0/2 | 79% [慢 21%](B=2 S=16384) | 79% [慢 21%] | 0/2 | 82% [慢 18%](B=2 S=16384) | 82% [慢 18%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | S=32768 | 0/1 | 78% [慢 22%](B=1 S=32768) | 78% [慢 22%] | 0/1 | 81% [慢 19%](B=1 S=32768) | 81% [慢 19%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | B=1 | 2/6 | 141% [快 41%](B=1 S=1024) | 91% [慢 9%] | 1/6 | 104% [快 4%](B=1 S=1024) | 87% [慢 13%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | B=2 | 0/2 | 79% [慢 21%](B=2 S=8192) | 79% [慢 21%] | 0/2 | 83% [慢 17%](B=2 S=8192) | 82% [慢 18%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | B=4 | 0/3 | 86% [慢 14%](B=4 S=2048) | 82% [慢 18%] | 0/3 | 87% [慢 13%](B=4 S=2048) | 84% [慢 16%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | B=8 | 0/2 | 89% [慢 11%](B=8 S=1024) | 85% [慢 15%] | 0/2 | 91% [慢 9%](B=8 S=1024) | 86% [慢 14%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | B=16 | 0/1 | 85% [慢 15%](B=16 S=2048) | 85% [慢 15%] | 0/1 | 84% [慢 16%](B=16 S=2048) | 84% [慢 16%] |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | B=32 | 0/1 | 90% [慢 10%](B=32 S=1024) | 90% [慢 10%] | 0/1 | 89% [慢 11%](B=32 S=1024) | 89% [慢 11%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | S=1024 | 1/3 | 150% [快 50%](B=1 S=1024) | 102% [快 2%] | 0/3 | 98% [慢 2%](B=1 S=1024) | 94% [慢 6%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | S=2048 | 1/3 | 116% [快 16%](B=1 S=2048) | 91% [慢 9%] | 1/3 | 134% [快 34%](B=1 S=2048) | 102% [快 2%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | S=4096 | 0/3 | 79% [慢 21%](B=1 S=4096) | 78% [慢 22%] | 0/3 | 88% [慢 12%](B=1 S=4096) | 88% [慢 12%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | S=8192 | 0/3 | 79% [慢 21%](B=1 S=8192) | 78% [慢 22%] | 0/3 | 89% [慢 11%](B=1 S=8192) | 87% [慢 13%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | S=16384 | 0/2 | 79% [慢 21%](B=1 S=16384) | 78% [慢 22%] | 0/2 | 90% [慢 10%](B=1 S=16384) | 88% [慢 12%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | S=32768 | 0/1 | 77% [慢 23%](B=1 S=32768) | 77% [慢 23%] | 0/1 | 89% [慢 11%](B=1 S=32768) | 89% [慢 11%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | B=1 | 2/6 | 150% [快 50%](B=1 S=1024) | 93% [慢 7%] | 1/6 | 134% [快 34%](B=1 S=2048) | 97% [慢 3%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | B=2 | 0/2 | 77% [慢 23%](B=2 S=8192) | 77% [慢 23%] | 0/2 | 87% [慢 13%](B=2 S=16384) | 87% [慢 13%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | B=4 | 0/3 | 81% [慢 19%](B=4 S=2048) | 79% [慢 21%] | 0/3 | 90% [慢 10%](B=4 S=2048) | 88% [慢 12%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | B=8 | 0/2 | 84% [慢 16%](B=8 S=1024) | 81% [慢 19%] | 0/2 | 91% [慢 9%](B=8 S=1024) | 89% [慢 11%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | B=16 | 0/1 | 80% [慢 20%](B=16 S=2048) | 80% [慢 20%] | 0/1 | 89% [慢 11%](B=16 S=2048) | 89% [慢 11%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | B=32 | 0/1 | 84% [慢 16%](B=32 S=1024) | 84% [慢 16%] | 0/1 | 92% [慢 8%](B=32 S=1024) | 92% [慢 8%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | S=1024 | 0/3 | 87% [慢 13%](B=1 S=1024) | 64% [慢 36%] | 0/3 | 61% [慢 39%](B=32 S=1024) | 59% [慢 41%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | S=2048 | 0/3 | 74% [慢 26%](B=1 S=2048) | 61% [慢 39%] | 0/3 | 85% [慢 15%](B=1 S=2048) | 69% [慢 31%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | S=4096 | 0/3 | 55% [慢 45%](B=8 S=4096) | 54% [慢 46%] | 0/3 | 62% [慢 38%](B=4 S=4096) | 60% [慢 40%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | S=8192 | 0/3 | 56% [慢 44%](B=4 S=8192) | 55% [慢 45%] | 0/3 | 62% [慢 38%](B=4 S=8192) | 62% [慢 38%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | S=16384 | 0/2 | 55% [慢 45%](B=2 S=16384) | 54% [慢 46%] | 0/2 | 62% [慢 38%](B=2 S=16384) | 62% [慢 38%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | S=32768 | 0/1 | 54% [慢 46%](B=1 S=32768) | 54% [慢 46%] | 0/1 | 62% [慢 38%](B=1 S=32768) | 62% [慢 38%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | B=1 | 0/6 | 87% [慢 13%](B=1 S=1024) | 61% [慢 39%] | 0/6 | 85% [慢 15%](B=1 S=2048) | 63% [慢 37%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | B=2 | 0/2 | 55% [慢 45%](B=2 S=8192) | 55% [慢 45%] | 0/2 | 62% [慢 38%](B=2 S=16384) | 62% [慢 38%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | B=4 | 0/3 | 56% [慢 44%](B=4 S=2048) | 56% [慢 44%] | 0/3 | 62% [慢 38%](B=4 S=8192) | 62% [慢 38%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | B=8 | 0/2 | 55% [慢 45%](B=8 S=4096) | 55% [慢 45%] | 0/2 | 62% [慢 38%](B=8 S=4096) | 60% [慢 40%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | B=16 | 0/1 | 56% [慢 44%](B=16 S=2048) | 56% [慢 44%] | 0/1 | 62% [慢 38%](B=16 S=2048) | 62% [慢 38%] |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | B=32 | 0/1 | 56% [慢 44%](B=32 S=1024) | 56% [慢 44%] | 0/1 | 61% [慢 39%](B=32 S=1024) | 61% [慢 39%] |
| `attention_decode_bf16`(bf16,decode 阶段) | mtp=0 | 11/30 | 109% [快 9%](mtp=0 B=32 ctx=32768) | 96% [慢 4%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | mtp=2 | 5/30 | 111% [快 11%](mtp=2 B=8 ctx=32768) | 87% [慢 13%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | B=1 | 0/10 | 89% [慢 11%](mtp=0 B=1 ctx=32768) | 78% [慢 22%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | B=8 | 3/10 | 111% [快 11%](mtp=2 B=8 ctx=32768) | 97% [慢 3%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | B=32 | 7/10 | 111% [快 11%](mtp=2 B=32 ctx=32768) | 102% [快 2%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | B=64 | 0/10 | 100% [持平](mtp=0 B=64 ctx=32768) | 90% [慢 10%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | B=128 | 4/10 | 104% [快 4%](mtp=0 B=128 ctx=32768) | 94% [慢 6%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | B=256 | 2/10 | 101% [快 1%](mtp=0 B=256 ctx=16384) | 90% [慢 10%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | ctx=2048 | 0/12 | 99% [慢 1%](mtp=0 B=128 ctx=2048) | 90% [慢 10%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | ctx=4096 | 2/12 | 103% [快 3%](mtp=0 B=32 ctx=4096) | 93% [慢 7%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | ctx=8192 | 4/12 | 105% [快 5%](mtp=2 B=32 ctx=8192) | 92% [慢 8%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | ctx=16384 | 5/12 | 110% [快 10%](mtp=2 B=32 ctx=16384) | 91% [慢 9%] | - | - | - |
| `attention_decode_bf16`(bf16,decode 阶段) | ctx=32768 | 5/12 | 111% [快 11%](mtp=2 B=8 ctx=32768) | 92% [慢 8%] | - | - | - |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | mtp=0 | 10/30 | 127% [快 27%](mtp=0 B=8 ctx=16384) | 99% [慢 1%] | 12/30 | 190% [快 90%](mtp=0 B=1 ctx=16384) | 106% [快 6%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | mtp=2 | 7/30 | 139% [快 39%](mtp=2 B=8 ctx=32768) | 90% [慢 10%] | 5/30 | 124% [快 24%](mtp=2 B=1 ctx=16384) | 89% [慢 11%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | B=1 | 0/10 | 99% [慢 1%](mtp=2 B=1 ctx=2048) | 84% [慢 16%] | 9/10 | 190% [快 90%](mtp=0 B=1 ctx=16384) | 130% [快 30%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | B=8 | 8/10 | 139% [快 39%](mtp=2 B=8 ctx=32768) | 110% [快 10%] | 5/10 | 114% [快 14%](mtp=0 B=8 ctx=4096) | 94% [慢 6%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | B=32 | 6/10 | 129% [快 29%](mtp=2 B=32 ctx=32768) | 104% [快 4%] | 2/10 | 109% [快 9%](mtp=0 B=32 ctx=2048) | 89% [慢 11%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | B=64 | 0/10 | 97% [慢 3%](mtp=0 B=64 ctx=32768) | 83% [慢 17%] | 0/10 | 99% [慢 1%](mtp=0 B=64 ctx=2048) | 87% [慢 13%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | B=128 | 3/10 | 103% [快 3%](mtp=0 B=128 ctx=32768) | 93% [慢 7%] | 1/10 | 101% [快 1%](mtp=0 B=128 ctx=8192) | 94% [慢 6%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | B=256 | 0/10 | 100% [持平](mtp=0 B=256 ctx=16384) | 94% [慢 6%] | 0/10 | 96% [慢 4%](mtp=0 B=256 ctx=32768) | 94% [慢 6%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | ctx=2048 | 1/12 | 101% [快 1%](mtp=2 B=8 ctx=2048) | 89% [慢 11%] | 4/12 | 111% [快 11%](mtp=0 B=8 ctx=2048) | 95% [慢 5%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | ctx=4096 | 1/12 | 101% [快 1%](mtp=0 B=8 ctx=4096) | 90% [慢 10%] | 4/12 | 131% [快 31%](mtp=0 B=1 ctx=4096) | 96% [慢 4%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | ctx=8192 | 5/12 | 122% [快 22%](mtp=0 B=8 ctx=8192) | 95% [慢 5%] | 4/12 | 153% [快 53%](mtp=0 B=1 ctx=8192) | 97% [慢 3%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | ctx=16384 | 5/12 | 127% [快 27%](mtp=0 B=8 ctx=16384) | 96% [慢 4%] | 3/12 | 190% [快 90%](mtp=0 B=1 ctx=16384) | 99% [慢 1%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | ctx=32768 | 5/12 | 139% [快 39%](mtp=2 B=8 ctx=32768) | 101% [快 1%] | 2/12 | 180% [快 80%](mtp=0 B=1 ctx=32768) | 99% [慢 1%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | mtp=0 | 5/30 | 119% [快 19%](mtp=0 B=8 ctx=32768) | 91% [慢 9%] | 5/30 | 160% [快 60%](mtp=0 B=1 ctx=16384) | 96% [慢 4%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | mtp=2 | 5/30 | 119% [快 19%](mtp=2 B=8 ctx=32768) | 77% [慢 23%] | 2/30 | 113% [快 13%](mtp=2 B=1 ctx=16384) | 84% [慢 16%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | B=1 | 0/10 | 83% [慢 17%](mtp=2 B=1 ctx=2048) | 73% [慢 27%] | 6/10 | 160% [快 60%](mtp=0 B=1 ctx=16384) | 113% [快 13%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | B=8 | 6/10 | 119% [快 19%](mtp=0 B=8 ctx=32768) | 101% [快 1%] | 1/10 | 105% [快 5%](mtp=0 B=8 ctx=4096) | 90% [慢 10%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | B=32 | 4/10 | 108% [快 8%](mtp=0 B=32 ctx=32768) | 94% [慢 6%] | 0/10 | 98% [慢 2%](mtp=0 B=32 ctx=2048) | 84% [慢 16%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | B=64 | 0/10 | 94% [慢 6%](mtp=0 B=64 ctx=32768) | 74% [慢 26%] | 0/10 | 89% [慢 11%](mtp=0 B=64 ctx=2048) | 82% [慢 18%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | B=128 | 0/10 | 97% [慢 3%](mtp=0 B=128 ctx=32768) | 80% [慢 20%] | 0/10 | 90% [慢 10%](mtp=0 B=128 ctx=4096) | 85% [慢 15%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | B=256 | 0/10 | 99% [慢 1%](mtp=0 B=256 ctx=16384) | 83% [慢 17%] | 0/10 | 92% [慢 8%](mtp=0 B=256 ctx=8192) | 87% [慢 13%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | ctx=2048 | 0/12 | 91% [慢 9%](mtp=0 B=256 ctx=2048) | 79% [慢 21%] | 0/12 | 98% [慢 2%](mtp=0 B=8 ctx=2048) | 88% [慢 12%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | ctx=4096 | 0/12 | 93% [慢 7%](mtp=0 B=256 ctx=4096) | 81% [慢 19%] | 2/12 | 113% [快 13%](mtp=0 B=1 ctx=4096) | 88% [慢 12%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | ctx=8192 | 2/12 | 108% [快 8%](mtp=0 B=8 ctx=8192) | 85% [慢 15%] | 1/12 | 135% [快 35%](mtp=0 B=1 ctx=8192) | 90% [慢 10%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | ctx=16384 | 4/12 | 112% [快 12%](mtp=0 B=8 ctx=16384) | 85% [慢 15%] | 2/12 | 160% [快 60%](mtp=0 B=1 ctx=16384) | 91% [慢 9%] |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | ctx=32768 | 4/12 | 119% [快 19%](mtp=0 B=8 ctx=32768) | 89% [慢 11%] | 2/12 | 154% [快 54%](mtp=0 B=1 ctx=32768) | 91% [慢 9%] |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=1 | 3/4 | 415% [快 315%](1536x8192 m=1) | 191% [快 91%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=16 | 3/4 | 398% [快 298%](1536x8192 m=16) | 172% [快 72%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=32 | 2/4 | 285% [快 185%](1536x8192 m=32) | 142% [快 42%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=64 | 2/4 | 238% [快 138%](1536x8192 m=64) | 125% [快 25%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=128 | 3/4 | 207% [快 107%](1536x8192 m=128) | 129% [快 29%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=256 | 2/4 | 159% [快 59%](1536x8192 m=256) | 103% [快 3%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=1024 | 2/4 | 104% [快 4%](1536x8192 m=1024) | 93% [慢 7%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=4096 | 0/4 | 95% [慢 5%](1536x8192 m=4096) | 86% [慢 14%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | m=8192 | 0/4 | 83% [慢 17%](7168x2048 m=8192) | 76% [慢 24%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=1 | 3/4 | 297% [快 197%](4096x7168 m=1) | 145% [快 45%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=16 | 3/4 | 245% [快 145%](4096x7168 m=16) | 136% [快 36%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=32 | 3/4 | 193% [快 93%](1536x8192 m=32) | 126% [快 26%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=64 | 2/4 | 213% [快 113%](1536x8192 m=64) | 123% [快 23%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=128 | 3/4 | 162% [快 62%](1536x8192 m=128) | 119% [快 19%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=256 | 1/4 | 126% [快 26%](1536x8192 m=256) | 92% [慢 8%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=1024 | 1/4 | 102% [快 2%](7168x2048 m=1024) | 90% [慢 10%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=4096 | 0/4 | 99% [慢 1%](1536x8192 m=4096) | 87% [慢 13%] | - | - | - |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | m=8192 | 0/4 | 82% [慢 18%](7168x2048 m=8192) | 76% [慢 24%] | - | - | - |
| `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8) | m/grp=8 | - | - | - | 1/2 | 112% [快 12%](G=32 stage1 4096x7168 m/grp=8) | 105% [快 5%] |
| `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8) | m/grp=64 | - | - | - | 2/2 | 107% [快 7%](G=32 stage1 4096x7168 m/grp=64) | 105% [快 5%] |
| `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8) | m/grp=256 | - | - | - | 2/2 | 150% [快 50%](G=32 stage1 4096x7168 m/grp=256) | 149% [快 49%] |
| `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8) | m/grp=1024 | - | - | - | 2/2 | 164% [快 64%](G=32 stage2 7168x2048 m/grp=1024) | 163% [快 63%] |
| `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8) | m/grp=4096 | - | - | - | 2/2 | 160% [快 60%](G=32 stage1 4096x7168 m/grp=4096) | 160% [快 60%] |
| `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8) | m/grp=8 | - | - | - | 1/2 | 107% [快 7%](G=32 stage1 4096x7168 m/grp=8) | 101% [快 1%] |
| `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8) | m/grp=64 | - | - | - | 2/2 | 104% [快 4%](G=32 stage1 4096x7168 m/grp=64) | 104% [快 4%] |
| `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8) | m/grp=256 | - | - | - | 2/2 | 139% [快 39%](G=32 stage2 7168x2048 m/grp=256) | 136% [快 36%] |
| `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8) | m/grp=1024 | - | - | - | 2/2 | 143% [快 43%](G=32 stage2 7168x2048 m/grp=1024) | 138% [快 38%] |
| `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8) | m/grp=4096 | - | - | - | 2/2 | 137% [快 37%](G=32 stage2 7168x2048 m/grp=4096) | 131% [快 31%] |
| `gemm_bf16xfp32`(单次参考口径) | n=192 | 2/7 | 146% [快 46%](n=192 K=4096 m=16) | 87% [慢 13%] | 0/7 | 100% [持平](n=192 K=4096 m=64) | 86% [慢 14%] |
| `gemm_bf16xfp32`(单次参考口径) | n=2048 | 1/7 | 122% [快 22%](n=2048 K=4096 m=1) | 63% [慢 37%] | 0/7 | 78% [慢 22%](n=2048 K=4096 m=256) | 65% [慢 35%] |
| `gemm_bf16xfp32`(单次参考口径) | m=1 | 1/2 | 122% [快 22%](n=2048 K=4096 m=1) | 86% [慢 14%] | 0/2 | 95% [慢 5%](n=192 K=4096 m=1) | 83% [慢 17%] |
| `gemm_bf16xfp32`(单次参考口径) | m=16 | 1/2 | 146% [快 46%](n=192 K=4096 m=16) | 96% [慢 4%] | 0/2 | 94% [慢 6%](n=192 K=4096 m=16) | 83% [慢 17%] |
| `gemm_bf16xfp32`(单次参考口径) | m=64 | 1/2 | 127% [快 27%](n=192 K=4096 m=64) | 94% [慢 6%] | 0/2 | 100% [持平](n=192 K=4096 m=64) | 88% [慢 12%] |
| `gemm_bf16xfp32`(单次参考口径) | m=256 | 0/2 | 94% [慢 6%](n=192 K=4096 m=256) | 85% [慢 15%] | 0/2 | 82% [慢 18%](n=192 K=4096 m=256) | 80% [慢 20%] |
| `gemm_bf16xfp32`(单次参考口径) | m=1024 | 0/2 | 84% [慢 16%](n=192 K=4096 m=1024) | 70% [慢 30%] | 0/2 | 91% [慢 9%](n=192 K=4096 m=1024) | 74% [慢 26%] |
| `gemm_bf16xfp32`(单次参考口径) | m=4096 | 0/2 | 74% [慢 26%](n=192 K=4096 m=4096) | 58% [慢 42%] | 0/2 | 78% [慢 22%](n=192 K=4096 m=4096) | 65% [慢 35%] |
| `gemm_bf16xfp32`(单次参考口径) | m=32768 | 0/2 | 58% [慢 42%](n=192 K=4096 m=32768) | 46% [慢 54%] | 0/2 | 69% [慢 31%](n=192 K=4096 m=32768) | 58% [慢 42%] |
| `gated_mla_gemm` | m=16 | 0/1 | 91% [慢 9%](N=16384 K=6144 m=16) | 91% [慢 9%] | 0/1 | 99% [慢 1%](N=16384 K=6144 m=16) | 99% [慢 1%] |
| `gated_mla_gemm` | m=64 | 0/1 | 98% [慢 2%](N=16384 K=6144 m=64) | 98% [慢 2%] | 1/1 | 105% [快 5%](N=16384 K=6144 m=64) | 105% [快 5%] |
| `gated_mla_gemm` | m=256 | 1/1 | 117% [快 17%](N=16384 K=6144 m=256) | 117% [快 17%] | 1/1 | 103% [快 3%](N=16384 K=6144 m=256) | 103% [快 3%] |
| `gated_mla_gemm` | m=1024 | 0/1 | 83% [慢 17%](N=16384 K=6144 m=1024) | 83% [慢 17%] | 0/1 | 83% [慢 17%](N=16384 K=6144 m=1024) | 83% [慢 17%] |
| `gated_mla_gemm` | m=4096 | 0/1 | 81% [慢 19%](N=16384 K=6144 m=4096) | 81% [慢 19%] | 0/1 | 81% [慢 19%](N=16384 K=6144 m=4096) | 81% [慢 19%] |
| `gated_mla_gemm` | m=16384 | 0/1 | 78% [慢 22%](N=16384 K=6144 m=16384) | 78% [慢 22%] | 0/1 | 81% [慢 19%](N=16384 K=6144 m=16384) | 81% [慢 19%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | E=32 | 9/11 | 147% [快 47%](E=32 T=16384) | 113% [快 13%] | 10/11 | 140% [快 40%](E=32 T=16384) | 114% [快 14%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | E=128 | 10/11 | 152% [快 52%](E=128 T=16384) | 113% [快 13%] | 7/11 | 143% [快 43%](E=128 T=16384) | 106% [快 6%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | E=256 | 5/11 | 137% [快 37%](E=256 T=16384) | 105% [快 5%] | - | - | - |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=1 | 3/3 | 124% [快 24%](E=256 T=1) | 121% [快 21%] | 1/2 | 110% [快 10%](E=32 T=1) | 104% [快 4%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=2 | 3/3 | 117% [快 17%](E=128 T=2) | 113% [快 13%] | 2/2 | 118% [快 18%](E=32 T=2) | 116% [快 16%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=4 | 1/3 | 110% [快 10%](E=128 T=4) | 99% [慢 1%] | 1/2 | 105% [快 5%](E=128 T=4) | 101% [快 1%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=8 | 2/3 | 107% [快 7%](E=128 T=8) | 103% [快 3%] | 2/2 | 109% [快 9%](E=32 T=8) | 106% [快 6%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=16 | 2/3 | 115% [快 15%](E=128 T=16) | 105% [快 5%] | 2/2 | 109% [快 9%](E=32 T=16) | 106% [快 6%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=32 | 2/3 | 110% [快 10%](E=128 T=32) | 104% [快 4%] | 2/2 | 109% [快 9%](E=32 T=32) | 105% [快 5%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=64 | 2/3 | 104% [快 4%](E=128 T=64) | 102% [快 2%] | 1/2 | 101% [快 1%](E=32 T=64) | 100% [持平] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=256 | 3/3 | 108% [快 8%](E=32 T=256) | 106% [快 6%] | 1/2 | 102% [快 2%](E=32 T=256) | 99% [慢 1%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=1024 | 1/3 | 133% [快 33%](E=32 T=1024) | 105% [快 5%] | 1/2 | 126% [快 26%](E=32 T=1024) | 105% [快 5%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=4096 | 2/3 | 145% [快 45%](E=32 T=4096) | 120% [快 20%] | 2/2 | 138% [快 38%](E=32 T=4096) | 131% [快 31%] |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | T=16384 | 3/3 | 152% [快 52%](E=128 T=16384) | 145% [快 45%] | 2/2 | 143% [快 43%](E=128 T=16384) | 141% [快 41%] |
| `fuse_moe_blockwise` | E=32 | 4/11 | 190% [快 90%](E=32 T=4096) | 110% [快 10%] | 5/11 | 111% [快 11%](E=32 T=8) | 99% [慢 1%] |
| `fuse_moe_blockwise` | E=128 | 3/11 | 201% [快 101%](E=128 T=16384) | 105% [快 5%] | 3/11 | 106% [快 6%](E=128 T=8) | 94% [慢 6%] |
| `fuse_moe_blockwise` | E=256 | 3/11 | 174% [快 74%](E=256 T=16384) | 100% [持平] | - | - | - |
| `fuse_moe_blockwise` | T=1 | 0/3 | 100% [持平](E=256 T=1) | 100% [持平] | 1/2 | 106% [快 6%](E=32 T=1) | 101% [快 1%] |
| `fuse_moe_blockwise` | T=2 | 0/3 | 91% [慢 9%](E=256 T=2) | 88% [慢 12%] | 2/2 | 109% [快 9%](E=32 T=2) | 105% [快 5%] |
| `fuse_moe_blockwise` | T=4 | 0/3 | 92% [慢 8%](E=128 T=4) | 85% [慢 15%] | 1/2 | 103% [快 3%](E=128 T=4) | 96% [慢 4%] |
| `fuse_moe_blockwise` | T=8 | 1/3 | 101% [快 1%](E=128 T=8) | 94% [慢 6%] | 2/2 | 111% [快 11%](E=32 T=8) | 109% [快 9%] |
| `fuse_moe_blockwise` | T=16 | 0/3 | 93% [慢 7%](E=32 T=16) | 87% [慢 13%] | 1/2 | 110% [快 10%](E=32 T=16) | 97% [慢 3%] |
| `fuse_moe_blockwise` | T=32 | 0/3 | 98% [慢 2%](E=128 T=32) | 93% [慢 7%] | 1/2 | 110% [快 10%](E=32 T=32) | 105% [快 5%] |
| `fuse_moe_blockwise` | T=64 | 1/3 | 102% [快 2%](E=256 T=64) | 95% [慢 5%] | 0/2 | 96% [慢 4%](E=128 T=64) | 93% [慢 7%] |
| `fuse_moe_blockwise` | T=256 | 1/3 | 129% [快 29%](E=32 T=256) | 107% [快 7%] | 0/2 | 93% [慢 7%](E=32 T=256) | 92% [慢 8%] |
| `fuse_moe_blockwise` | T=1024 | 1/3 | 147% [快 47%](E=32 T=1024) | 111% [快 11%] | 0/2 | 84% [慢 16%](E=32 T=1024) | 78% [慢 22%] |
| `fuse_moe_blockwise` | T=4096 | 3/3 | 190% [快 90%](E=32 T=4096) | 146% [快 46%] | 0/2 | 93% [慢 7%](E=32 T=4096) | 89% [慢 11%] |
| `fuse_moe_blockwise` | T=16384 | 3/3 | 201% [快 101%](E=128 T=16384) | 181% [快 81%] | 0/2 | 98% [慢 2%](E=128 T=16384) | 95% [慢 5%] |
| `count_and_gather`(对 AITER 排序 + gather 代理) | S=1 | 1/1 | 328% [快 228%](S=1 K=8 E=256 H=7168) | 328% [快 228%] | - | - | - |
| `count_and_gather`(对 AITER 排序 + gather 代理) | S=64 | 1/1 | 170% [快 70%](S=64 K=8 E=256 H=7168) | 170% [快 70%] | - | - | - |
| `count_and_gather`(对 AITER 排序 + gather 代理) | S=4096 | 1/1 | 102% [快 2%](S=4096 K=8 E=256 H=7168) | 102% [快 2%] | - | - | - |
| `count_and_gather`(对 AITER 排序 + gather 代理) | S=16384 | 1/1 | 120% [快 20%](S=16384 K=8 E=256 H=7168) | 120% [快 20%] | - | - | - |
| `reduce` | S=1 | 1/1 | 150% [快 50%](S=1 K=8 H=7168) | 150% [快 50%] | 0/1 | 86% [慢 14%](S=1 K=8 H=7168) | 86% [慢 14%] |
| `reduce` | S=64 | 1/1 | 159% [快 59%](S=64 K=8 H=7168) | 159% [快 59%] | 0/1 | 80% [慢 20%](S=64 K=8 H=7168) | 80% [慢 20%] |
| `reduce` | S=4096 | 1/2 | 134% [快 34%](S=4096 K=4 H=7168) | 109% [快 9%] | 0/2 | 100% [持平](S=4096 K=8 H=7168) | 99% [慢 1%] |
| `reduce` | S=16384 | 0/1 | 89% [慢 11%](S=16384 K=8 H=7168) | 89% [慢 11%] | 1/1 | 101% [快 1%](S=16384 K=8 H=7168) | 101% [快 1%] |
| `fuse_ihc_pre` | B=1 | 1/1 | 123% [快 23%](B=1 hc=4 H=4096) | 123% [快 23%] | - | - | - |
| `fuse_ihc_pre` | B=128 | 0/1 | 83% [慢 17%](B=128 hc=4 H=4096) | 83% [慢 17%] | - | - | - |
| `fuse_ihc_pre` | B=4096 | 2/2 | 115% [快 15%](B=4096 hc=4 H=4096) | 108% [快 8%] | - | - | - |
| `fuse_ihc_pre` | B=16384 | 1/2 | 111% [快 11%](B=16384 hc=4 H=4096) | 105% [快 5%] | - | - | - |
| `fuse_ihc_pre` | H=4096 | 3/4 | 123% [快 23%](B=1 hc=4 H=4096) | 107% [快 7%] | - | - | - |
| `fuse_ihc_pre` | H=6144 | 1/2 | 101% [快 1%](B=4096 hc=4 H=6144) | 100% [持平] | - | - | - |
| `fuse_ihc_post` | B=1 | 0/1 | 100% [持平](B=1 hc=4 H=4096) | 100% [持平] | - | - | - |
| `fuse_ihc_post` | B=128 | 1/1 | 105% [快 5%](B=128 hc=4 H=4096) | 105% [快 5%] | - | - | - |
| `fuse_ihc_post` | B=4096 | 0/2 | 96% [慢 4%](B=4096 hc=4 H=6144) | 95% [慢 5%] | - | - | - |
| `fuse_ihc_post` | B=16384 | 0/2 | 100% [持平](B=16384 hc=4 H=6144) | 97% [慢 3%] | - | - | - |
| `fuse_ihc_post` | H=4096 | 1/4 | 105% [快 5%](B=128 hc=4 H=4096) | 98% [慢 2%] | - | - | - |
| `fuse_ihc_post` | H=6144 | 0/2 | 100% [持平](B=16384 hc=4 H=6144) | 98% [慢 2%] | - | - | - |
| `fuse_ihc_head` | B=1 | 1/1 | 107% [快 7%](B=1 hc=4 H=4096) | 107% [快 7%] | - | - | - |
| `fuse_ihc_head` | B=128 | 1/1 | 120% [快 20%](B=128 hc=4 H=4096) | 120% [快 20%] | - | - | - |
| `fuse_ihc_head` | B=4096 | 2/2 | 153% [快 53%](B=4096 hc=4 H=4096) | 143% [快 43%] | - | - | - |
| `fuse_ihc_head` | B=16384 | 2/2 | 125% [快 25%](B=16384 hc=4 H=4096) | 117% [快 17%] | - | - | - |
| `fuse_ihc_head` | H=4096 | 4/4 | 153% [快 53%](B=4096 hc=4 H=4096) | 125% [快 25%] | - | - | - |
| `fuse_ihc_head` | H=6144 | 2/2 | 134% [快 34%](B=4096 hc=4 H=6144) | 121% [快 21%] | - | - | - |
| `fuse_ihc_post_pre` | B=1 | 1/1 | 135% [快 35%](B=1 hc=4 H=4096) | 135% [快 35%] | - | - | - |
| `fuse_ihc_post_pre` | B=128 | 1/1 | 106% [快 6%](B=128 hc=4 H=4096) | 106% [快 6%] | - | - | - |
| `fuse_ihc_post_pre` | B=4096 | 1/2 | 101% [快 1%](B=4096 hc=4 H=4096) | 92% [慢 8%] | - | - | - |
| `fuse_ihc_post_pre` | B=16384 | 0/2 | 98% [慢 2%](B=16384 hc=4 H=4096) | 94% [慢 6%] | - | - | - |
| `fuse_ihc_post_pre` | H=4096 | 3/4 | 135% [快 35%](B=1 hc=4 H=4096) | 109% [快 9%] | - | - | - |
| `fuse_ihc_post_pre` | H=6144 | 0/2 | 90% [慢 10%](B=16384 hc=4 H=6144) | 87% [慢 13%] | - | - | - |
| `rope_norm_store_kv` 默认(clear_tail=True) | req=1 | 1/1 | 169% [快 69%](decode req=1 ctx=2048 rows=1 nq/nkv=64/8) | 169% [快 69%] | 1/1 | 163% [快 63%](decode req=1 ctx=2048 rows=1 nq/nkv=64/8) | 163% [快 63%] |
| `rope_norm_store_kv` 默认(clear_tail=True) | req=4 | 1/1 | 385% [快 285%](prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8) | 385% [快 285%] | 1/1 | 355% [快 255%](prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8) | 355% [快 255%] |
| `rope_norm_store_kv` 默认(clear_tail=True) | req=8 | 3/3 | 386% [快 286%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 327% [快 227%] | 3/3 | 358% [快 258%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 302% [快 202%] |
| `rope_norm_store_kv` 默认(clear_tail=True) | req=64 | 2/2 | 170% [快 70%](decode req=64 ctx=2048 rows=64 nq/nkv=8/1) | 147% [快 47%] | 1/2 | 120% [快 20%](decode req=64 ctx=2048 rows=64 nq/nkv=8/1) | 105% [快 5%] |
| `rope_norm_store_kv` 默认(clear_tail=True) | req=256 | 1/1 | 101% [快 1%](decode req=256 ctx=2048 rows=256 nq/nkv=64/8) | 101% [快 1%] | 0/1 | 67% [慢 33%](decode req=256 ctx=2048 rows=256 nq/nkv=64/8) | 67% [慢 33%] |
| `rope_norm_store_kv_fp8` 默认 | req=1 | 1/1 | 158% [快 58%](decode req=1 ctx=2048 rows=1 nq/nkv=64/8) | 158% [快 58%] | - | - | - |
| `rope_norm_store_kv_fp8` 默认 | req=4 | 1/1 | 327% [快 227%](prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8) | 327% [快 227%] | - | - | - |
| `rope_norm_store_kv_fp8` 默认 | req=8 | 3/3 | 338% [快 238%](prefill req=8 newtok=512 rows=4096 nq/nkv=64/8) | 253% [快 153%] | - | - | - |
| `rope_norm_store_kv_fp8` 默认 | req=64 | 2/2 | 140% [快 40%](decode req=64 ctx=2048 rows=64 nq/nkv=8/1) | 127% [快 27%] | - | - | - |
| `rope_norm_store_kv_fp8` 默认 | req=256 | 1/1 | 121% [快 21%](decode req=256 ctx=2048 rows=256 nq/nkv=64/8) | 121% [快 21%] | - | - | - |
| `act_mul_and_quant` | rows=1 | 0/1 | 99% [慢 1%](rows=1 inter=4608) | 99% [慢 1%] | - | - | - |
| `act_mul_and_quant` | rows=64 | 1/1 | 102% [快 2%](rows=64 inter=4608) | 102% [快 2%] | - | - | - |
| `act_mul_and_quant` | rows=4096 | 1/1 | 102% [快 2%](rows=4096 inter=4608) | 102% [快 2%] | - | - | - |
| `act_mul_and_quant` | rows=32768 | 0/1 | 96% [慢 4%](rows=32768 inter=4608) | 96% [慢 4%] | - | - | - |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | T=1 | 3/3 | 198% [快 98%](H=7168 T=1) | 179% [快 79%] | 2/3 | 114% [快 14%](H=7168 T=1) | 103% [快 3%] |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | T=64 | 3/3 | 242% [快 142%](H=7168 T=64) | 225% [快 125%] | 2/3 | 114% [快 14%](H=7168 T=64) | 104% [快 4%] |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | T=4096 | 3/3 | 222% [快 122%](H=4096 T=4096) | 172% [快 72%] | 3/3 | 182% [快 82%](H=4096 T=4096) | 142% [快 42%] |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | T=65536 | 3/3 | 158% [快 58%](H=5120 T=65536) | 151% [快 51%] | 3/3 | 136% [快 36%](H=5120 T=65536) | 135% [快 35%] |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | H=4096 | 4/4 | 222% [快 122%](H=4096 T=4096) | 186% [快 86%] | 2/4 | 182% [快 82%](H=4096 T=4096) | 122% [快 22%] |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | H=5120 | 4/4 | 216% [快 116%](H=5120 T=64) | 174% [快 74%] | 4/4 | 136% [快 36%](H=5120 T=65536) | 115% [快 15%] |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | H=7168 | 4/4 | 242% [快 142%](H=7168 T=64) | 179% [快 79%] | 4/4 | 133% [快 33%](H=7168 T=65536) | 122% [快 22%] |
| `topk`(对 `top_k_per_row_prefill`) | M=8 | 0/1 | 81% [慢 19%](M=8 N=131072 k=2048) | 81% [慢 19%] | - | - | - |
| `topk`(对 `top_k_per_row_prefill`) | M=64 | 0/6 | 93% [慢 7%](M=64 N=65536 k=2048) | 76% [慢 24%] | - | - | - |
| `topk`(对 `top_k_per_row_prefill`) | M=1024 | 0/2 | 72% [慢 28%](M=1024 N=131072 k=2048) | 61% [慢 39%] | - | - | - |
| `topk`(对 `top_k_per_row_prefill`) | N=16384 | 0/1 | 62% [慢 38%](M=64 N=16384 k=512) | 62% [慢 38%] | - | - | - |
| `topk`(对 `top_k_per_row_prefill`) | N=32768 | 0/3 | 86% [慢 14%](M=64 N=32768 k=512) | 70% [慢 30%] | - | - | - |
| `topk`(对 `top_k_per_row_prefill`) | N=65536 | 0/1 | 93% [慢 7%](M=64 N=65536 k=2048) | 93% [慢 7%] | - | - | - |
| `topk`(对 `top_k_per_row_prefill`) | N=131072 | 0/4 | 81% [慢 19%](M=8 N=131072 k=2048) | 73% [慢 27%] | - | - | - |
| `fused_sampler`(temperature,对 `random_sample`) | B=1 | 2/2 | 1181% [快 1081%](B=1 V=120832 float32) | 1173% [快 1073%] | - | - | - |
| `fused_sampler`(temperature,对 `random_sample`) | B=8 | 2/2 | 856% [快 756%](B=8 V=120832 bfloat16) | 847% [快 747%] | - | - | - |
| `fused_sampler`(temperature,对 `random_sample`) | B=64 | 2/2 | 312% [快 212%](B=64 V=120832 bfloat16) | 309% [快 209%] | - | - | - |
| `fused_sampler`(temperature,对 `random_sample`) | B=256 | 2/2 | 113% [快 13%](B=256 V=120832 bfloat16) | 112% [快 12%] | - | - | - |

图例:每行 = 把上一张表的某个算子只取一个形状子集(例如 `S=1024` = 只看序列长度 1024 的所有形状)重新统计;n/N = 该子集的 N 个形状中 hpc-ops 比该参考快的有 n 个;相对性能 X 的定义同上(>100% = hpc-ops 更快,越大越好);`-` = 该子集没有对应参考数据。

## 1A. 我们领先的 case 清单

下面列出**每一个** hpc-ops 比参考库更快的形状(case = 一个算子在一个形状上与一个参考库的对比,相对性能 X ≥ 100.5%,即取整后快至少 1%;X 的定义见 §0)。每个小节对应一个 hpc-ops 算子(变体),列出它对 AITER 和/或 FlyDSL **同类算子**更快的形状。按算子族分组,按优势从大到小排序;一个族超过 25 行只列前 25 行,**完整列表**在 [`benchmark/amd/data/ahead_cases.csv`](data/ahead_cases.csv)(每个 case 一行,含 AITER/FlyDSL 函数名、X、roofline、依赖),各 per-row CSV 里也有 `ahead` 列。"roofline 利用率"列带 `*` 表示小工作集/延迟受限行(不作结论)。"依赖"列:`ea1eeb4` 等是 hpc-ops 提交(链接见各族标题行与 §15.1),`PR03` 是 FlagTree PR03(§15.2,没有它这一类在原版编译器上会更慢);`—` = 没有专门性能提交可归因(功能提交里的实现)。**不要过度解读:**"注意"列标出了对比不严格同口径(输出类型不同、量化约定不同、FlyDSL stage 做额外工作、AITER 内部量化、`clear_tail=False`、B=1 启动开销主导等)的行;这些行的"领先"部分来自口径差异。

### Attention · `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V)(§3.1)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 2/15,对 FlyDSL 1/15;对参考库的相对性能几何平均 AITER 91% [慢 9%]、FlyDSL 91% [慢 9%]。相对性能最好的形状:AITER 154% [快 54%](B=1 S=1024);FlyDSL 114% [快 14%](B=1 S=1024)。
- 领先的形状集中在:B∈{1}(全部 {1,2,4,8,16,32});S∈{1024,2048}(全部 {1024,2048,4096,8192,16384,32768})(对 AITER);B∈{1}(全部 {1,2,4,8,16,32});S∈{1024}(全部 {1024,2048,4096,8192,16384,32768})(对 FlyDSL)。
- 依赖:[`ea1eeb4`](https://github.com/zhangnju/hpc-ops/commit/ea1eeb4)(tile-major grid、XCD head 重映射、K 转置加载);FlagTree 不依赖(PR03 对 `attention_prefill_bf16` 约 ±1%)。口径:同约定。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=1 S=1024 | 22.2 | 34.1 (AITER flash_attn_func) | AITER | 154% [快 54%] | 21% | ea1eeb4 |  |
| B=1 S=1024 | 22.2 | 25.2 (FlyDSL flydsl_flash_attn_func) | FlyDSL | 114% [快 14%] | 21% | ea1eeb4 |  |
| B=1 S=2048 | 48.3 | 51.9 (AITER flash_attn_func) | AITER | 107% [快 7%] | 39% | ea1eeb4 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### Attention · `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache)(§3.2)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 2/15,对 FlyDSL 1/15;对参考库的相对性能几何平均 AITER 86% [慢 14%]、FlyDSL 85% [慢 15%]。相对性能最好的形状:AITER 141% [快 41%](B=1 S=1024);FlyDSL 104% [快 4%](B=1 S=1024)。
- 领先的形状集中在:B∈{1}(全部 {1,2,4,8,16,32});S∈{1024,2048}(全部 {1024,2048,4096,8192,16384,32768})(对 AITER);B∈{1}(全部 {1,2,4,8,16,32});S∈{1024}(全部 {1024,2048,4096,8192,16384,32768})(对 FlyDSL)。
- 依赖:[`ea1eeb4`](https://github.com/zhangnju/hpc-ops/commit/ea1eeb4);FlagTree 不依赖。口径:参考非分页。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=1 S=1024 | 24.1 | 34.1 (AITER flash_attn_func(非分页)) | AITER | 141% [快 41%] | 19% | ea1eeb4 |  |
| B=1 S=1024 | 24.1 | 25.2 (FlyDSL flydsl_flash_attn_func) | FlyDSL | 104% [快 4%] | 19% | ea1eeb4 |  |
| B=1 S=2048 | 50.3 | 51.9 (AITER flash_attn_func(非分页)) | AITER | 103% [快 3%] | 37% | ea1eeb4 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### Attention · `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale)(§3.3)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 2/15,对 FlyDSL 1/15;对参考库的相对性能几何平均 AITER 85% [慢 15%]、FlyDSL 92% [慢 8%]。相对性能最好的形状:AITER 150% [快 50%](B=1 S=1024);FlyDSL 134% [快 34%](B=1 S=2048)。
- 领先的形状集中在:B∈{1}(全部 {1,2,4,8,16,32});S∈{1024,2048}(全部 {1024,2048,4096,8192,16384,32768})(对 AITER);B∈{1}(全部 {1,2,4,8,16,32});S∈{2048}(全部 {1024,2048,4096,8192,16384,32768})(对 FlyDSL)。
- 依赖:[`ea1eeb4`](https://github.com/zhangnju/hpc-ops/commit/ea1eeb4)(fp8 异步拷贝路径)+ [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)(无它该 fp8 prefill attention 算子慢 16–36%)。口径:参考非分页。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=1 S=1024 | 18.6 | 27.8 (AITER flash_attn_fp8_pertensor_func(非分页)) | AITER | 150% [快 50%] | 12% | ea1eeb4+PR03 |  |
| B=1 S=2048 | 34.4 | 46.3 (FlyDSL flydsl_flash_attn_func) | FlyDSL | 134% [快 34%] | 26% | ea1eeb4+PR03 |  |
| B=1 S=2048 | 34.4 | 40.1 (AITER flash_attn_fp8_pertensor_func(非分页)) | AITER | 116% [快 16%] | 26% | ea1eeb4+PR03 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### Attention · `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale)(§3.4)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 0/15,对 FlyDSL 0/15;对参考库的相对性能几何平均 AITER 58% [慢 42%]、FlyDSL 62% [慢 38%]。相对性能最好的形状:AITER 87% [慢 13%](B=1 S=1024);FlyDSL 85% [慢 15%](B=1 S=2048)。
- **没有任何领先 case**(对所有参考、所有形状 X < 100.5%)。
- 依赖:[`ea1eeb4`](https://github.com/zhangnju/hpc-ops/commit/ea1eeb4)。口径:对 per-tensor 参考,类比。

### Attention · `attention_decode_bf16`(bf16,decode 阶段)(§3.6)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 16/60,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 92% [慢 8%]、FlyDSL -。相对性能最好的形状:AITER 111% [快 11%](mtp=2 B=8 ctx=32768)。
- 领先的形状集中在:B∈{8,32,128,256}(全部 {1,8,32,64,128,256});ctx∈{4096,8192,16384,32768}(全部 {2048,4096,8192,16384,32768})(对 AITER)。
- 依赖:[`903cd7a`](https://github.com/zhangnju/hpc-ops/commit/903cd7a)(split-KV combine、decode_plan 重调);FlagTree 不依赖。口径:FlyDSL 无 bf16 decode。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| mtp=2 B=8 ctx=32768 | 116.9 | 129.9 (AITER paged_attn.forward_decode(HIP)) | AITER | 111% [快 11%] | 79% | 903cd7a |  |
| mtp=2 B=32 ctx=32768 | 409.2 | 452.6 (AITER pa_fwd_asm) | AITER | 111% [快 11%] | 90% | 903cd7a |  |
| mtp=2 B=32 ctx=16384 | 210.0 | 231.2 (AITER pa_fwd_asm) | AITER | 110% [快 10%] | 88% | 903cd7a |  |
| mtp=0 B=32 ctx=32768 | 392.1 | 428.2 (AITER pa_fwd_asm) | AITER | 109% [快 9%] | 94% | 903cd7a |  |
| mtp=0 B=32 ctx=16384 | 203.6 | 217.3 (AITER pa_fwd_asm) | AITER | 107% [快 7%] | 91% | 903cd7a |  |
| mtp=2 B=32 ctx=8192 | 115.2 | 120.6 (AITER pa_fwd_asm) | AITER | 105% [快 5%] | 80% | 903cd7a |  |
| mtp=0 B=128 ctx=32768 | 1397 | 1454 (AITER pa_fwd_asm) | AITER | 104% [快 4%] | 106% | 903cd7a |  |
| mtp=0 B=32 ctx=8192 | 108.0 | 112.1 (AITER pa_fwd_asm) | AITER | 104% [快 4%] | 86% | 903cd7a |  |
| mtp=0 B=128 ctx=16384 | 714.2 | 735.4 (AITER pa_fwd_asm) | AITER | 103% [快 3%] | 104% | 903cd7a |  |
| mtp=0 B=32 ctx=4096 | 56.4 | 58.0 (AITER pa_fwd_asm) | AITER | 103% [快 3%] | 82% | 903cd7a |  |
| mtp=2 B=8 ctx=16384 | 68.0 | 69.7 (AITER paged_attn.forward_decode(HIP)) | AITER | 102% [快 2%] | 68% | 903cd7a |  |
| mtp=0 B=8 ctx=32768 | 110.0 | 111.9 (AITER paged_attn.forward_decode(HIP)) | AITER | 102% [快 2%] | 84% | 903cd7a |  |
| mtp=0 B=128 ctx=8192 | 370.7 | 377.0 (AITER pa_fwd_asm) | AITER | 102% [快 2%] | 100% | 903cd7a |  |
| mtp=0 B=256 ctx=16384 | 1440 | 1459 (AITER pa_fwd_asm) | AITER | 101% [快 1%] | 103% | 903cd7a |  |
| mtp=0 B=256 ctx=8192 | 734.3 | 742.3 (AITER pa_fwd_asm) | AITER | 101% [快 1%] | 101% | 903cd7a |  |
| mtp=0 B=128 ctx=4096 | 190.9 | 192.7 (AITER pa_fwd_asm) | AITER | 101% [快 1%] | 97% | 903cd7a |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### Attention · `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale)(§3.7)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 17/60,对 FlyDSL 17/60;对参考库的相对性能几何平均 AITER 94% [慢 6%]、FlyDSL 97% [慢 3%]。相对性能最好的形状:AITER 139% [快 39%](mtp=2 B=8 ctx=32768);FlyDSL 190% [快 90%](mtp=0 B=1 ctx=16384)。
- 领先的形状集中在:B∈{8,32,128}(全部 {1,8,32,64,128,256})(对 AITER);B∈{1,8,32,128}(全部 {1,8,32,64,128,256})(对 FlyDSL)。
- 依赖:[`903cd7a`](https://github.com/zhangnju/hpc-ops/commit/903cd7a);FlagTree 不依赖(`attention_decode_*` 算子在原版编译器上 ±1%)。口径:AITER HIP fp8 精度较低;对 AITER 的最好 case 是对其 HIP 路径,同形状 FlyDSL 更快。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| mtp=0 B=1 ctx=16384 | 15.0 | 28.6 (FlyDSL pa_decode_ps_launch) | FlyDSL | 190% [快 90%] | 19% | 903cd7a |  |
| mtp=0 B=1 ctx=32768 | 17.9 | 32.2 (FlyDSL pa_decode_ps_launch) | FlyDSL | 180% [快 80%] | 32% | 903cd7a |  |
| mtp=0 B=1 ctx=8192 | 12.0 | 18.3 (FlyDSL pa_decode_ps_launch) | FlyDSL | 153% [快 53%] | 12% | 903cd7a |  |
| mtp=2 B=8 ctx=32768 | 73.1 | 101.7 (AITER paged_attn.forward_decode(HIP)) | AITER | 139% [快 39%] | 63% | 903cd7a | AITER HIP fp8 精度较低 |
| mtp=0 B=1 ctx=4096 | 9.4 | 12.3 (FlyDSL pa_decode_ps_launch) | FlyDSL | 131% [快 31%] | 8%* | 903cd7a | 延迟/启动开销主导 |
| mtp=2 B=32 ctx=32768 | 247.3 | 317.9 (AITER pa_fwd_asm) | AITER | 129% [快 29%] | 75% | 903cd7a |  |
| mtp=0 B=8 ctx=16384 | 31.4 | 40.0 (AITER paged_attn.forward_decode(HIP)) | AITER | 127% [快 27%] | 74% | 903cd7a | AITER HIP fp8 精度较低 |
| mtp=0 B=8 ctx=32768 | 60.6 | 75.9 (AITER paged_attn.forward_decode(HIP)) | AITER | 125% [快 25%] | 76% | 903cd7a | AITER HIP fp8 精度较低 |
| mtp=2 B=32 ctx=16384 | 132.5 | 164.6 (AITER pa_fwd_asm) | AITER | 124% [快 24%] | 70% | 903cd7a |  |
| mtp=2 B=1 ctx=16384 | 23.0 | 28.6 (FlyDSL pa_decode_ps_launch) | FlyDSL | 124% [快 24%] | 13% | 903cd7a |  |
| mtp=0 B=8 ctx=8192 | 19.3 | 23.5 (AITER paged_attn.forward_decode(HIP)) | AITER | 122% [快 22%] | 60% | 903cd7a | AITER HIP fp8 精度较低 |
| mtp=2 B=1 ctx=8192 | 16.6 | 19.1 (FlyDSL pa_decode_ps_launch) | FlyDSL | 115% [快 15%] | 9% | 903cd7a |  |
| mtp=2 B=32 ctx=8192 | 74.1 | 85.4 (AITER pa_fwd_asm) | AITER | 115% [快 15%] | 62% | 903cd7a |  |
| mtp=2 B=1 ctx=32768 | 28.0 | 32.3 (FlyDSL pa_decode_ps_launch) | FlyDSL | 115% [快 15%] | 21% | 903cd7a |  |
| mtp=0 B=8 ctx=4096 | 13.4 | 15.3 (FlyDSL pa_decode_ps_launch) | FlyDSL | 114% [快 14%] | 43% | 903cd7a |  |
| mtp=0 B=32 ctx=32768 | 209.1 | 237.8 (AITER pa_fwd_asm) | AITER | 114% [快 14%] | 89% | 903cd7a |  |
| mtp=0 B=8 ctx=8192 | 19.3 | 21.5 (FlyDSL pa_decode_ps_launch) | FlyDSL | 112% [快 12%] | 60% | 903cd7a |  |
| mtp=2 B=1 ctx=4096 | 12.9 | 14.5 (FlyDSL pa_decode_ps_launch) | FlyDSL | 112% [快 12%] | 6% | 903cd7a |  |
| mtp=0 B=8 ctx=2048 | 10.9 | 12.1 (FlyDSL pa_decode_ps_launch) | FlyDSL | 111% [快 11%] | 27% | 903cd7a |  |
| mtp=0 B=1 ctx=2048 | 8.5 | 9.4 (FlyDSL pa_decode_ps_launch) | FlyDSL | 111% [快 11%] | 4%* | 903cd7a | 延迟/启动开销主导 |
| mtp=0 B=32 ctx=16384 | 110.1 | 121.7 (AITER pa_fwd_asm) | AITER | 111% [快 11%] | 84% | 903cd7a |  |
| mtp=2 B=8 ctx=16384 | 52.7 | 58.1 (AITER paged_attn.forward_decode(HIP)) | AITER | 110% [快 10%] | 44% | 903cd7a | AITER HIP fp8 精度较低 |
| mtp=0 B=8 ctx=16384 | 31.4 | 34.4 (FlyDSL pa_decode_ps_launch) | FlyDSL | 109% [快 9%] | 74% | 903cd7a |  |
| mtp=0 B=32 ctx=2048 | 18.8 | 20.4 (FlyDSL pa_decode_ps_launch) | FlyDSL | 109% [快 9%] | 62% | 903cd7a |  |
| mtp=0 B=32 ctx=8192 | 60.1 | 62.5 (AITER pa_fwd_asm) | AITER | 104% [快 4%] | 77% | 903cd7a |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

(共 34 个领先 case,以上为前 25;其余见 `ahead_cases.csv`。)

### Attention · `attention_decode_fp8`(fp8,decode 阶段,K per-token scale)(§3.8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 10/60,对 FlyDSL 7/60;对参考库的相对性能几何平均 AITER 84% [慢 16%]、FlyDSL 90% [慢 10%]。相对性能最好的形状:AITER 119% [快 19%](mtp=0 B=8 ctx=32768);FlyDSL 160% [快 60%](mtp=0 B=1 ctx=16384)。
- 领先的形状集中在:B∈{8,32}(全部 {1,8,32,64,128,256});ctx∈{8192,16384,32768}(全部 {2048,4096,8192,16384,32768})(对 AITER);B∈{1,8}(全部 {1,8,32,64,128,256});ctx∈{4096,8192,16384,32768}(全部 {2048,4096,8192,16384,32768})(对 FlyDSL)。
- 依赖:[`903cd7a`](https://github.com/zhangnju/hpc-ops/commit/903cd7a)(per-token 的 waves_per_eu 规则与 scale 广播)。口径:AITER 行为 per-tensor 类比。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| mtp=0 B=1 ctx=16384 | 17.7 | 28.2 (FlyDSL pa_decode_ps_launch) | FlyDSL | 160% [快 60%] | 16% | 903cd7a |  |
| mtp=0 B=1 ctx=32768 | 20.4 | 31.4 (FlyDSL pa_decode_ps_launch) | FlyDSL | 154% [快 54%] | 28% | 903cd7a |  |
| mtp=0 B=1 ctx=8192 | 13.5 | 18.3 (FlyDSL pa_decode_ps_launch) | FlyDSL | 135% [快 35%] | 11% | 903cd7a |  |
| mtp=0 B=8 ctx=32768 | 63.6 | 75.9 (AITER paged_attn.forward_decode(HIP)) | AITER | 119% [快 19%] | 73% | 903cd7a | AITER HIP fp8 精度较低、AITER 为 per-tensor kernel(类比) |
| mtp=2 B=8 ctx=32768 | 85.5 | 101.7 (AITER paged_attn.forward_decode(HIP)) | AITER | 119% [快 19%] | 54% | 903cd7a | AITER HIP fp8 精度较低、AITER 为 per-tensor kernel(类比) |
| mtp=2 B=1 ctx=16384 | 25.9 | 29.3 (FlyDSL pa_decode_ps_launch) | FlyDSL | 113% [快 13%] | 11% | 903cd7a |  |
| mtp=0 B=1 ctx=4096 | 10.9 | 12.3 (FlyDSL pa_decode_ps_launch) | FlyDSL | 113% [快 13%] | 7% | 903cd7a |  |
| mtp=0 B=8 ctx=16384 | 35.7 | 40.0 (AITER paged_attn.forward_decode(HIP)) | AITER | 112% [快 12%] | 65% | 903cd7a | AITER HIP fp8 精度较低、AITER 为 per-tensor kernel(类比) |
| mtp=2 B=1 ctx=32768 | 30.6 | 33.8 (FlyDSL pa_decode_ps_launch) | FlyDSL | 111% [快 11%] | 19% | 903cd7a |  |
| mtp=0 B=8 ctx=8192 | 21.7 | 23.5 (AITER paged_attn.forward_decode(HIP)) | AITER | 108% [快 8%] | 53% | 903cd7a | AITER HIP fp8 精度较低、AITER 为 per-tensor kernel(类比) |
| mtp=0 B=32 ctx=32768 | 219.8 | 237.8 (AITER pa_fwd_asm) | AITER | 108% [快 8%] | 84% | 903cd7a | AITER 为 per-tensor kernel(类比) |
| mtp=2 B=8 ctx=16384 | 54.0 | 58.1 (AITER paged_attn.forward_decode(HIP)) | AITER | 108% [快 8%] | 43% | 903cd7a | AITER HIP fp8 精度较低、AITER 为 per-tensor kernel(类比) |
| mtp=0 B=32 ctx=16384 | 115.4 | 121.7 (AITER pa_fwd_asm) | AITER | 106% [快 6%] | 80% | 903cd7a | AITER 为 per-tensor kernel(类比) |
| mtp=2 B=8 ctx=8192 | 31.7 | 33.3 (AITER paged_attn.forward_decode(HIP)) | AITER | 105% [快 5%] | 37% | 903cd7a | AITER HIP fp8 精度较低、AITER 为 per-tensor kernel(类比) |
| mtp=0 B=8 ctx=4096 | 14.9 | 15.6 (FlyDSL pa_decode_ps_launch) | FlyDSL | 105% [快 5%] | 39% | 903cd7a |  |
| mtp=2 B=32 ctx=32768 | 307.7 | 317.9 (AITER pa_fwd_asm) | AITER | 103% [快 3%] | 60% | 903cd7a | AITER 为 per-tensor kernel(类比) |
| mtp=2 B=32 ctx=16384 | 162.8 | 164.6 (AITER pa_fwd_asm) | AITER | 101% [快 1%] | 57% | 903cd7a | AITER 为 per-tensor kernel(类比) |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### GEMM · `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重)(§4.1)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 17/36,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 119% [快 19%]、FlyDSL -。相对性能最好的形状:AITER 415% [快 315%](1536x8192 m=1)。
- 领先的形状集中在:m∈{1,16,32,64,128,256,1024}(全部 {1,16,32,64,128,256,1024,4096,8192})(对 AITER)。
- 依赖:[`fdb9e0e`](https://github.com/zhangnju/hpc-ops/commit/fdb9e0e)(稠密小 m kernel;冷权重 7168×2048 m≤64:15.7→7.3 µs);blockwise 另有 [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)(约 2–5%)。口径:AITER 取 5 后端最快,含预混洗权重后端(对我们不利)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| 1536x8192 m=1 | 7.0 | 28.9 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 415% [快 315%] | 31%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 1536x8192 m=16 | 7.4 | 29.5 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 398% [快 298%] | 30%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 1536x8192 m=32 | 10.3 | 29.4 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 285% [快 185%] | 22% | fdb9e0e+PR03 |  |
| 1536x8192 m=64 | 12.3 | 29.2 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 238% [快 138%] | 19% | fdb9e0e+PR03 |  |
| 4096x7168 m=1 | 9.8 | 21.4 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 218% [快 118%] | 52%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 1536x8192 m=128 | 13.9 | 28.9 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 207% [快 107%] | 17% | fdb9e0e+PR03 |  |
| 4096x7168 m=16 | 11.0 | 21.1 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 192% [快 92%] | 46% | fdb9e0e+PR03 |  |
| 1536x8192 m=256 | 18.2 | 29.0 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 159% [快 59%] | 15% | fdb9e0e+PR03 |  |
| 4096x7168 m=32 | 13.7 | 21.2 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 155% [快 55%] | 38% | fdb9e0e+PR03 |  |
| 2048x7168 m=1 | 7.3 | 10.8 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 147% [快 47%] | 34%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 4096x7168 m=128 | 18.4 | 25.9 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 141% [快 41%] | 29% | fdb9e0e+PR03 |  |
| 4096x7168 m=64 | 15.8 | 21.1 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 134% [快 34%] | 33% | fdb9e0e+PR03 |  |
| 2048x7168 m=16 | 7.8 | 9.1 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 117% [快 17%] | 33%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 2048x7168 m=128 | 14.4 | 15.4 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 107% [快 7%] | 19% | fdb9e0e+PR03 |  |
| 1536x8192 m=1024 | 34.1 | 35.4 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 104% [快 4%] | 19% | fdb9e0e+PR03 |  |
| 4096x7168 m=256 | 25.4 | 26.1 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 103% [快 3%] | 23% | fdb9e0e+PR03 |  |
| 7168x2048 m=1024 | 25.5 | 25.9 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 101% [快 1%] | 30% | fdb9e0e+PR03 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### GEMM · `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重)(§4.1)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 16/36,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 108% [快 8%]、FlyDSL -。相对性能最好的形状:AITER 297% [快 197%](4096x7168 m=1)。
- 领先的形状集中在:m∈{1,16,32,64,128,256,1024}(全部 {1,16,32,64,128,256,1024,4096,8192})(对 AITER)。
- 依赖:[`fdb9e0e`](https://github.com/zhangnju/hpc-ops/commit/fdb9e0e)(稠密小 m kernel;冷权重 7168×2048 m≤64:15.7→7.3 µs);blockwise 另有 [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)(约 2–5%)。口径:同上。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| 4096x7168 m=1 | 6.8 | 20.1 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 297% [快 197%] | 75%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 4096x7168 m=16 | 7.9 | 19.4 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 245% [快 145%] | 64%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 1536x8192 m=64 | 9.3 | 19.8 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 213% [快 113%] | 25%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 1536x8192 m=1 | 5.5 | 11.0 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 200% [快 100%] | 40%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 1536x8192 m=16 | 6.0 | 11.8 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 197% [快 97%] | 37%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 1536x8192 m=32 | 7.5 | 14.4 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 193% [快 93%] | 30%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 4096x7168 m=32 | 10.5 | 19.7 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 187% [快 87%] | 49%* | fdb9e0e+PR03 |  |
| 1536x8192 m=128 | 12.5 | 20.2 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 162% [快 62%] | 19%* | fdb9e0e+PR03 |  |
| 4096x7168 m=64 | 13.0 | 20.5 (AITER gemm_a8w8_blockscale 后端 ck_plain) | AITER | 157% [快 57%] | 40%* | fdb9e0e+PR03 |  |
| 4096x7168 m=128 | 16.4 | 22.3 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 136% [快 36%] | 33%* | fdb9e0e+PR03 |  |
| 1536x8192 m=256 | 16.7 | 21.0 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 126% [快 26%] | 16%* | fdb9e0e+PR03 |  |
| 2048x7168 m=128 | 13.3 | 15.1 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 114% [快 14%] | 21%* | fdb9e0e+PR03 |  |
| 2048x7168 m=16 | 6.1 | 6.4 (AITER gemm_a8w8_blockscale 后端 ck) | AITER | 105% [快 5%] | 42%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 2048x7168 m=1 | 5.7 | 5.9 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 104% [快 4%] | 44%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 2048x7168 m=32 | 7.5 | 7.7 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 103% [快 3%] | 34%* | fdb9e0e+PR03 | 延迟/启动开销主导 |
| 7168x2048 m=1024 | 26.3 | 26.9 (AITER gemm_a8w8_blockscale 后端 triton) | AITER | 102% [快 2%] | 29% | fdb9e0e+PR03 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### GEMM · `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8)(§4.2)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 0/0,对 FlyDSL 9/10;对参考库的相对性能几何平均 AITER -、FlyDSL 134% [快 34%]。相对性能最好的形状:FlyDSL 164% [快 64%](G=32 stage2 7168x2048 m/grp=1024)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 FlyDSL)。
- 依赖:[PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)(无它 per-tensor 分组 GEMM 慢 4–11%);[`9f55cad`](https://github.com/zhangnju/hpc-ops/commit/9f55cad)/[`7fa57d4`](https://github.com/zhangnju/hpc-ops/commit/7fa57d4)(>2 GB 分窗)。口径:FlyDSL stage 含额外工作(对我们有利的口径)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| G=32 stage2 7168x2048 m/grp=1024 | 513.1 | 839.2 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 164% [快 64%] | 48% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=1024 | 823.4 | 1339 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 163% [快 63%] | 60% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=4096 | 3151 | 5049 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 160% [快 60%] | 63% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage2 7168x2048 m/grp=4096 | 1983 | 3152 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 159% [快 59%] | 50% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=256 | 270.2 | 406.2 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 150% [快 50%] | 68% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage2 7168x2048 m/grp=256 | 172.4 | 254.9 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 148% [快 48%] | 60% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=8 | 159.9 | 178.6 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 112% [快 12%] | 102% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=64 | 197.1 | 210.3 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 107% [快 7%] | 85% | PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage2 7168x2048 m/grp=64 | 106.8 | 110.7 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 104% [快 4%] | 81% | PR03 | FlyDSL stage 做额外工作,有利于我们 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### GEMM · `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8)(§4.3)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 0/0,对 FlyDSL 9/10;对参考库的相对性能几何平均 AITER -、FlyDSL 121% [快 21%]。相对性能最好的形状:FlyDSL 143% [快 43%](G=32 stage2 7168x2048 m/grp=1024)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 FlyDSL)。
- 依赖:[`fdb9e0e`](https://github.com/zhangnju/hpc-ops/commit/fdb9e0e)(blockwise 重写)+ [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)(约 2–5%)。口径:FlyDSL stage 含额外工作(对我们有利的口径)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| G=32 stage2 7168x2048 m/grp=1024 | 588.0 | 839.2 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 143% [快 43%] | 42% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage2 7168x2048 m/grp=256 | 183.2 | 254.9 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 139% [快 39%] | 57% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage2 7168x2048 m/grp=4096 | 2309 | 3152 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 137% [快 37%] | 43% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=256 | 303.7 | 406.2 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 134% [快 34%] | 60% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=1024 | 1002 | 1339 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 134% [快 34%] | 49% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=4096 | 4025 | 5049 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 125% [快 25%] | 49% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=8 | 167.6 | 178.6 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 107% [快 7%] | 97% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage1 4096x7168 m/grp=64 | 201.9 | 210.3 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 104% [快 4%] | 83% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |
| G=32 stage2 7168x2048 m/grp=64 | 106.9 | 110.7 (FlyDSL moe_gemm_2stage(stage 含 gather/SiLU/reduce)) | FlyDSL | 104% [快 4%] | 81% | fdb9e0e+PR03 | FlyDSL stage 做额外工作,有利于我们 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### GEMM · `gemm_bf16xfp32`(单次参考口径)(§4.5)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 3/14,对 FlyDSL 0/14;对参考库的相对性能几何平均 AITER 74% [慢 26%]、FlyDSL 75% [慢 25%]。相对性能最好的形状:AITER 146% [快 46%](n=192 K=4096 m=16);FlyDSL 100% [持平](n=192 K=4096 m=64)。
- 领先的形状集中在:m∈{1,16,64}(全部 {1,16,64,256,1024,4096,32768})(对 AITER);无明显集中(各形状都有领先 case)(对 FlyDSL)。
- 依赖:无专门性能提交(功能提交)。口径:我们 2 次 GEMM 得 fp32 精度,参考 1 次;对 AITER 的 3 个领先是对其'没有调优配置'的兜底路径(hipBLASLt / skinny kernel)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| n=192 K=4096 m=16 | 5.4 | 7.8 (AITER tuned_gemm.gemm_a16w16(单次)) | AITER | 146% [快 46%] | 11%* | — | 延迟/启动开销主导 |
| n=192 K=4096 m=64 | 6.0 | 7.6 (AITER tuned_gemm.gemm_a16w16(单次)) | AITER | 127% [快 27%] | 11%* | — | 延迟/启动开销主导 |
| n=2048 K=4096 m=1 | 9.4 | 11.5 (AITER tuned_gemm.gemm_a16w16(单次)) | AITER | 122% [快 22%] | 61%* | — | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### GEMM · `gated_mla_gemm`(§4.6)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 1/6,对 FlyDSL 2/6;对参考库的相对性能几何平均 AITER 90% [慢 10%]、FlyDSL 91% [慢 9%]。相对性能最好的形状:AITER 117% [快 17%](N=16384 K=6144 m=256);FlyDSL 105% [快 5%](N=16384 K=6144 m=64)。
- 领先的形状集中在:m∈{256}(全部 {16,64,256,1024,4096,16384})(对 AITER);m∈{64,256}(全部 {16,64,256,1024,4096,16384})(对 FlyDSL)。
- 依赖:无专门性能提交。口径:参考 = GEMM + torch 门控;领先主要来自省掉参考的门控 kernel,对 AITER 单纯 GEMM 在 m≥1024 仍落后(m=1024 约 67%),只有 m=256 例外。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| N=16384 K=6144 m=256 | 77.8 | 90.7 (AITER gemm_a16w16 + torch 门控) | AITER | 117% [快 17%] | 49% | — |  |
| N=16384 K=6144 m=64 | 46.4 | 48.7 (FlyDSL gemm_a16w16 + torch 门控) | FlyDSL | 105% [快 5%] | 77% | — |  |
| N=16384 K=6144 m=256 | 77.8 | 80.0 (FlyDSL gemm_a16w16 + torch 门控) | FlyDSL | 103% [快 3%] | 49% | — |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### MoE · `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8)(§5.1)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 24/33,对 FlyDSL 17/22;对参考库的相对性能几何平均 AITER 110% [快 10%]、FlyDSL 110% [快 10%]。相对性能最好的形状:AITER 152% [快 52%](E=128 T=16384);FlyDSL 143% [快 43%](E=128 T=16384)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER);无明显集中(各形状都有领先 case)(对 FlyDSL)。
- 依赖:[`28c7237`](https://github.com/zhangnju/hpc-ops/commit/28c7237)(路由/gather/解码路径)、[`c20a311`](https://github.com/zhangnju/hpc-ops/commit/c20a311);T=4096 另有 [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)(约 2.3%)。口径:FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| E=128 T=16384 | 6251 | 9488 (AITER fused_moe(per_tensor)) | AITER | 152% [快 52%] | 47% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=16384 | 6019 | 8865 (AITER fused_moe(per_tensor)) | AITER | 147% [快 47%] | 49% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=4096 | 1624 | 2354 (AITER fused_moe(per_tensor)) | AITER | 145% [快 45%] | 46% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=16384 | 6251 | 8931 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 143% [快 43%] | 47% | 28c7237 | FlyDSL 为估算 |
| E=32 T=16384 | 6019 | 8431 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 140% [快 40%] | 49% | 28c7237 | FlyDSL 为估算 |
| E=32 T=4096 | 1624 | 2236 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 138% [快 38%] | 46% | 28c7237 | FlyDSL 为估算 |
| E=256 T=16384 | 7192 | 9861 (AITER fused_moe(per_tensor)) | AITER | 137% [快 37%] | 41% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=1024 | 545.7 | 724.7 (AITER fused_moe(per_tensor)) | AITER | 133% [快 33%] | 45% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=1024 | 545.7 | 686.1 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 126% [快 26%] | 45% | 28c7237 | FlyDSL 为估算 |
| E=128 T=4096 | 2152 | 2688 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 125% [快 25%] | 46% | 28c7237 | FlyDSL 为估算 |
| E=256 T=1 | 69.7 | 86.6 (AITER fused_moe(per_tensor)) | AITER | 124% [快 24%] | 87% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=4096 | 2152 | 2675 (AITER fused_moe(per_tensor)) | AITER | 124% [快 24%] | 46% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=1 | 70.8 | 86.4 (AITER fused_moe(per_tensor)) | AITER | 122% [快 22%] | 86% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=2 | 114.0 | 134.4 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 118% [快 18%] | 93% | 28c7237 | FlyDSL 为估算 |
| E=128 T=2 | 116.3 | 136.3 (AITER fused_moe(per_tensor)) | AITER | 117% [快 17%] | 101% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=256 T=2 | 124.9 | 144.7 (AITER fused_moe(per_tensor)) | AITER | 116% [快 16%] | 96% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=1 | 66.8 | 77.2 (AITER fused_moe(per_token)) | AITER | 115% [快 15%] | 91% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=16 | 581.1 | 668.1 (AITER fused_moe(per_tensor)) | AITER | 115% [快 15%] | 108% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=2 | 116.3 | 133.4 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 115% [快 15%] | 101% | 28c7237 | FlyDSL 为估算 |
| E=128 T=32 | 810.8 | 890.1 (AITER fused_moe(per_tensor)) | AITER | 110% [快 10%] | 105% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=1 | 66.8 | 73.3 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 110% [快 10%] | 91% | 28c7237 | FlyDSL 为估算 |
| E=128 T=4 | 225.1 | 246.7 (AITER fused_moe(per_tensor)) | AITER | 110% [快 10%] | 98% | 28c7237 | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=16 | 249.5 | 272.7 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 109% [快 9%] | 96% | 28c7237 | FlyDSL 为估算 |
| E=32 T=8 | 227.1 | 247.9 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 109% [快 9%] | 96% | 28c7237 | FlyDSL 为估算 |
| E=32 T=32 | 253.1 | 275.5 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 109% [快 9%] | 96% | 28c7237 | FlyDSL 为估算 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

(共 41 个领先 case,以上为前 25;其余见 `ahead_cases.csv`。)

### MoE · `fuse_moe_blockwise`(§5.2)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 10/33,对 FlyDSL 8/22;对参考库的相对性能几何平均 AITER 105% [快 5%]、FlyDSL 96% [慢 4%]。相对性能最好的形状:AITER 201% [快 101%](E=128 T=16384);FlyDSL 111% [快 11%](E=32 T=8)。
- 领先的形状集中在:T∈{8,64,256,1024,4096,16384}(全部 {1,2,4,8,16,32,64,256,1024,4096,16384})(对 AITER);T∈{1,2,4,8,16,32}(全部 {1,2,4,8,16,32,64,256,1024,4096,16384})(对 FlyDSL)。
- 依赖:[`28c7237`](https://github.com/zhangnju/hpc-ops/commit/28c7237)(窄 stage1)+ [`fdb9e0e`](https://github.com/zhangnju/hpc-ops/commit/fdb9e0e);大 T 另有 [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984)。口径:FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| E=128 T=16384 | 9078 | 18288 (AITER fused_moe(blockscale)) | AITER | 201% [快 101%] | 33% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=4096 | 2402 | 4567 (AITER fused_moe(blockscale)) | AITER | 190% [快 90%] | 31% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=256 T=16384 | 10217 | 17744 (AITER fused_moe(blockscale)) | AITER | 174% [快 74%] | 29% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=16384 | 9204 | 15592 (AITER fused_moe(blockscale)) | AITER | 169% [快 69%] | 32% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=1024 | 814.4 | 1193 (AITER fused_moe(blockscale)) | AITER | 147% [快 47%] | 30% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=4096 | 3132 | 4446 (AITER fused_moe(blockscale)) | AITER | 142% [快 42%] | 32% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=256 | 360.2 | 466.0 (AITER fused_moe(blockscale)) | AITER | 129% [快 29%] | 68% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=256 T=4096 | 4331 | 4947 (AITER fused_moe(blockscale)) | AITER | 114% [快 14%] | 45% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=32 T=8 | 223.7 | 247.9 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 111% [快 11%] | 98% | 28c7237+fdb9e0e | FlyDSL 为估算 |
| E=32 T=32 | 251.0 | 275.5 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 110% [快 10%] | 97% | 28c7237+fdb9e0e | FlyDSL 为估算 |
| E=32 T=16 | 248.8 | 272.7 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 110% [快 10%] | 97% | 28c7237+fdb9e0e | FlyDSL 为估算 |
| E=32 T=2 | 122.7 | 134.4 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 109% [快 9%] | 87% | 28c7237+fdb9e0e | FlyDSL 为估算 |
| E=128 T=8 | 374.2 | 397.7 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 106% [快 6%] | 105% | 28c7237+fdb9e0e | FlyDSL 为估算 |
| E=32 T=1 | 69.0 | 73.3 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 106% [快 6%] | 88% | 28c7237+fdb9e0e | FlyDSL 为估算 |
| E=128 T=4 | 230.0 | 236.1 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 103% [快 3%] | 96% | 28c7237+fdb9e0e | FlyDSL 为估算 |
| E=256 T=64 | 1620 | 1649 (AITER fused_moe(blockscale)) | AITER | 102% [快 2%] | 104% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=8 | 374.2 | 376.8 (AITER fused_moe(blockscale)) | AITER | 101% [快 1%] | 105% | 28c7237+fdb9e0e | AITER 内部量化 bf16 输入,有利于我们 |
| E=128 T=2 | 132.6 | 133.4 (FlyDSL stage1+stage2+sort+quant(估算)) | FlyDSL | 101% [快 1%] | 89% | 28c7237+fdb9e0e | FlyDSL 为估算 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### MoE · `count_and_gather`(对 AITER 排序 + gather 代理)(§5.4)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 4/4,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 161% [快 61%]、FlyDSL -。相对性能最好的形状:AITER 328% [快 228%](S=1 K=8 E=256 H=7168)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`28c7237`](https://github.com/zhangnju/hpc-ops/commit/28c7237)(gather 重写、三 launch 排序)。口径:代理里含 3 个胶水 kernel(profiler);S=4096 我们自己的 gather 比 torch 慢约 9%;`fuse_moe` 不走这个 gather。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| S=1 K=8 E=256 H=7168 | 4.9 | 16.1 (aiter moe_sorting_fwd + torch index_select (proxy)) | AITER | 328% [快 228%] | 0%* | 28c7237 | 延迟/启动开销主导 |
| S=64 K=8 E=256 H=7168 | 7.8 | 13.2 (aiter moe_sorting_fwd + torch index_select (proxy)) | AITER | 170% [快 70%] | 9%* | 28c7237 | 延迟/启动开销主导 |
| S=16384 K=8 E=256 H=7168 | 292.9 | 350.6 (aiter moe_sorting_fwd + torch index_select (proxy)) | AITER | 120% [快 20%] | 62% | 28c7237 |  |
| S=4096 K=8 E=256 H=7168 | 80.3 | 81.6 (aiter moe_sorting_fwd + torch index_select (proxy)) | AITER | 102% [快 2%] | 57% | 28c7237 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### MoE · `count_and_gather`(对纯排序参考)(§5.4)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 2/12,对 FlyDSL 0/4;对参考库的相对性能几何平均 AITER 27% [慢 73%]、FlyDSL 25% [慢 75%]。相对性能最好的形状:AITER 150% [快 50%](S=1 K=8 E=256 H=7168);FlyDSL 67% [慢 33%](S=64 K=8 E=256 H=7168)。
- 领先的形状集中在:S∈{1}(全部 {1,64,4096,16384})(对 AITER);无明显集中(各形状都有领先 case)(对 FlyDSL)。
- 依赖:[`28c7237`](https://github.com/zhangnju/hpc-ops/commit/28c7237)。口径:口径不同:参考只排序,我们还做 gather(对我们不利)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| S=1 K=8 E=256 H=7168 | 4.9 | 7.4 (aiter moe_sorting_opus_fwd (sort only)) | AITER | 150% [快 50%] | 0%* | 28c7237 | 延迟/启动开销主导 |
| S=1 K=8 E=256 H=7168 | 4.9 | 6.8 (aiter moe_sorting_fwd (CK, sort only)) | AITER | 139% [快 39%] | 0%* | 28c7237 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### MoE · `reduce`(§5.5)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 3/5,对 FlyDSL 1/5;对参考库的相对性能几何平均 AITER 120% [快 20%]、FlyDSL 93% [慢 7%]。相对性能最好的形状:AITER 159% [快 59%](S=64 K=8 H=7168);FlyDSL 101% [快 1%](S=16384 K=8 H=7168)。
- 领先的形状集中在:S∈{1,64,4096}(全部 {1,64,4096,16384})(对 AITER);K∈{8}(全部 {4,8});S∈{16384}(全部 {1,64,4096,16384})(对 FlyDSL)。
- 依赖:无专门性能提交(功能提交)。口径:K=8 时 AITER 退化为 torch.sum;K=4 S=4096 的领先落在 MALL 常驻的工作集上,K=8 大 S 比 torch.sum 慢约 11%。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| S=64 K=8 H=7168 | 2.3 | 3.6 (aiter moe_sum) | AITER | 159% [快 59%] | 63%* | — | 延迟/启动开销主导 |
| S=1 K=8 H=7168 | 1.8 | 2.7 (aiter moe_sum) | AITER | 150% [快 50%] | 1%* | — | 延迟/启动开销主导 |
| S=4096 K=4 H=7168 | 42.2 | 56.6 (aiter moe_sum) | AITER | 134% [快 34%] | 120% | — |  |
| S=16384 K=8 H=7168 | 421.9 | 425.5 (flydsl compile_moe_reduction) | FlyDSL | 101% [快 1%] | 86% | — |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### iHC · `fuse_ihc_pre`(§6)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 4/6,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 105% [快 5%]、FlyDSL -。相对性能最好的形状:AITER 123% [快 23%](B=1 hc=4 H=4096)。
- 领先的形状集中在:B∈{1,4096,16384}(全部 {1,128,4096,16384})(对 AITER)。
- 依赖:[`34544d5`](https://github.com/zhangnju/hpc-ops/commit/34544d5)(H=6144 重写,仅 H=6144 行)。口径:接口不同,类比。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=1 hc=4 H=4096 | 5.7 | 7.0 (aiter mhc_pre (24 mixes, sinkhorn x20)) | AITER | 123% [快 23%] | 2%* | 34544d5 | 延迟/启动开销主导 |
| B=4096 hc=4 H=4096 | 67.3 | 77.7 (aiter mhc_pre (24 mixes, sinkhorn x20)) | AITER | 115% [快 15%] | 43%* | 34544d5 |  |
| B=16384 hc=4 H=4096 | 230.3 | 255.4 (aiter mhc_pre (24 mixes, sinkhorn x20)) | AITER | 111% [快 11%] | 50% | 34544d5 |  |
| B=4096 hc=4 H=6144 | 99.6 | 100.6 (aiter mhc_pre (24 mixes, sinkhorn x20)) | AITER | 101% [快 1%] | 44% | 34544d5 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### iHC · `fuse_ihc_post`(§6)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 1/6,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 98% [慢 2%]、FlyDSL -。相对性能最好的形状:AITER 105% [快 5%](B=128 hc=4 H=4096)。
- 领先的形状集中在:B∈{128}(全部 {1,128,4096,16384});H∈{4096}(全部 {4096,6144})(对 AITER)。
- 依赖:[`34544d5`](https://github.com/zhangnju/hpc-ops/commit/34544d5)(H=6144 重写,仅 H=6144 行)。口径:接口不同,类比。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=128 hc=4 H=4096 | 2.5 | 2.6 (aiter mhc_post (comb=identity)) | AITER | 105% [快 5%] | 65%* | 34544d5 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### iHC · `fuse_ihc_head`(§6)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 6/6,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 124% [快 24%]、FlyDSL -。相对性能最好的形状:AITER 153% [快 53%](B=4096 hc=4 H=4096)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`34544d5`](https://github.com/zhangnju/hpc-ops/commit/34544d5)(H=6144 重写,仅 H=6144 行)。口径:接口不同,类比。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=4096 hc=4 H=4096 | 49.9 | 76.2 (aiter mhc_pre (hc_head mode, sinkhorn_repeat=0)) | AITER | 153% [快 53%] | 58%* | 34544d5 |  |
| B=4096 hc=4 H=6144 | 73.8 | 98.6 (aiter mhc_pre (hc_head mode, sinkhorn_repeat=0)) | AITER | 134% [快 34%] | 59% | 34544d5 |  |
| B=16384 hc=4 H=4096 | 200.6 | 250.5 (aiter mhc_pre (hc_head mode, sinkhorn_repeat=0)) | AITER | 125% [快 25%] | 58% | 34544d5 |  |
| B=128 hc=4 H=4096 | 6.4 | 7.6 (aiter mhc_pre (hc_head mode, sinkhorn_repeat=0)) | AITER | 120% [快 20%] | 15%* | 34544d5 | 延迟/启动开销主导 |
| B=16384 hc=4 H=6144 | 334.4 | 364.6 (aiter mhc_pre (hc_head mode, sinkhorn_repeat=0)) | AITER | 109% [快 9%] | 52% | 34544d5 |  |
| B=1 hc=4 H=4096 | 6.0 | 6.4 (aiter mhc_pre (hc_head mode, sinkhorn_repeat=0)) | AITER | 107% [快 7%] | 1%* | 34544d5 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### iHC · `fuse_ihc_post_pre`(§6)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 3/6,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 101% [快 1%]、FlyDSL -。相对性能最好的形状:AITER 135% [快 35%](B=1 hc=4 H=4096)。
- 领先的形状集中在:B∈{1,128,4096}(全部 {1,128,4096,16384});H∈{4096}(全部 {4096,6144})(对 AITER)。
- 依赖:[`34544d5`](https://github.com/zhangnju/hpc-ops/commit/34544d5)(H=6144 重写,仅 H=6144 行)。口径:接口不同,类比。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=1 hc=4 H=4096 | 5.9 | 8.0 (aiter mhc_fused_post_pre (24 mixes, sinkhorn x20)) | AITER | 135% [快 35%] | 2%* | 34544d5 | 延迟/启动开销主导 |
| B=128 hc=4 H=4096 | 11.7 | 12.4 (aiter mhc_fused_post_pre (24 mixes, sinkhorn x20)) | AITER | 106% [快 6%] | 22%* | 34544d5 |  |
| B=4096 hc=4 H=4096 | 122.5 | 123.4 (aiter mhc_fused_post_pre (24 mixes, sinkhorn x20)) | AITER | 101% [快 1%] | 66% | 34544d5 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### RoPE · `rope_norm_store_kv` 默认(clear_tail=True)(§7)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 8/8,对 FlyDSL 6/8;对参考库的相对性能几何平均 AITER 217% [快 117%]、FlyDSL 181% [快 81%]。相对性能最好的形状:AITER 386% [快 286%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8);FlyDSL 358% [快 258%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER);req∈{1,4,8,64}(全部 {1,4,8,64,256});rows∈{1,64,4096,16384,32768}(全部 {1,64,256,4096,16384,32768})(对 FlyDSL)。
- 依赖:[`134ffa9`](https://github.com/zhangnju/hpc-ops/commit/134ffa9)(清零 program 拆分、加载提前)。口径:FlyDSL 仅 rope(对 policy 0)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 | 108.1 | 417.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 386% [快 286%] | 107% | 134ffa9 |  |
| prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8 | 216.0 | 831.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 385% [快 285%] | 107% | 134ffa9 |  |
| prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 | 23.7 | 87.5 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 369% [快 269%] | 122%* | 134ffa9 |  |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 | 107.4 | 384.3 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 358% [快 258%] | 108% | 134ffa9 |  |
| prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8 | 214.2 | 759.4 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 355% [快 255%] | 108% | 134ffa9 |  |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=8/1 | 19.4 | 58.5 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 302% [快 202%] | 75%* | 134ffa9 |  |
| prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 | 23.7 | 60.6 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 256% [快 156%] | 122%* | 134ffa9 |  |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=8/1 | 19.5 | 48.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 246% [快 146%] | 74%* | 134ffa9 |  |
| decode req=64 ctx=2048 rows=64 nq/nkv=8/1 | 2.0 | 3.4 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 170% [快 70%] | 3%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=1 ctx=2048 rows=1 nq/nkv=64/8 | 1.8 | 3.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 169% [快 69%] | 0%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=1 ctx=2048 rows=1 nq/nkv=64/8 | 1.7 | 2.8 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 163% [快 63%] | 0%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=64 ctx=2048 rows=64 nq/nkv=64/8 | 3.4 | 4.3 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 127% [快 27%] | 13%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=64 ctx=2048 rows=64 nq/nkv=8/1 | 2.0 | 2.4 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 120% [快 20%] | 3%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | 9.2 | 9.3 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 101% [快 1%] | 20%* | 134ffa9 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### RoPE · `rope_norm_store_kv` clear_tail=False(§7)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 8/8,对 FlyDSL 8/8;对参考库的相对性能几何平均 AITER 259% [快 159%]、FlyDSL 217% [快 117%]。相对性能最好的形状:AITER 384% [快 284%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8);FlyDSL 357% [快 257%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER);无明显集中(各形状都有领先 case)(对 FlyDSL)。
- 依赖:[`134ffa9`](https://github.com/zhangnju/hpc-ops/commit/134ffa9)(`clear_tail` 参数)。口径:前提:无人读 KV 尾部。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 | 108.5 | 417.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 384% [快 284%] | 107% | 134ffa9 | clear_tail=False 前提 |
| prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8 | 216.3 | 831.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 384% [快 284%] | 107% | 134ffa9 | clear_tail=False 前提 |
| prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 | 23.7 | 87.5 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 369% [快 269%] | 122%* | 134ffa9 | clear_tail=False 前提 |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 | 107.5 | 384.3 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 357% [快 257%] | 108% | 134ffa9 |  |
| prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8 | 214.6 | 759.4 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 354% [快 254%] | 108% | 134ffa9 |  |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=8/1 | 19.2 | 58.5 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 304% [快 204%] | 75%* | 134ffa9 |  |
| decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | 3.5 | 9.3 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 264% [快 164%] | 51%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |
| prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 | 23.7 | 60.6 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 256% [快 156%] | 122%* | 134ffa9 |  |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=8/1 | 19.4 | 48.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 248% [快 148%] | 75%* | 134ffa9 | clear_tail=False 前提 |
| decode req=64 ctx=2048 rows=64 nq/nkv=64/8 | 2.3 | 4.3 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 191% [快 91%] | 20%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |
| decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | 3.4 | 6.2 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 182% [快 82%] | 53%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=64 ctx=2048 rows=64 nq/nkv=8/1 | 1.9 | 3.4 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 176% [快 76%] | 3%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |
| decode req=1 ctx=2048 rows=1 nq/nkv=64/8 | 1.8 | 3.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache)) | AITER | 170% [快 70%] | 0%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |
| decode req=1 ctx=2048 rows=1 nq/nkv=64/8 | 1.7 | 2.8 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 163% [快 63%] | 0%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=64 ctx=2048 rows=64 nq/nkv=64/8 | 2.3 | 3.1 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 134% [快 34%] | 20%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=64 ctx=2048 rows=64 nq/nkv=8/1 | 1.9 | 2.4 (flydsl fused_rope_cache (rope only, flash layout)) | FlyDSL | 127% [快 27%] | 3%* | 134ffa9 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### RoPE · `rope_norm_store_kv_fp8` 默认(§7)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 8/8,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 189% [快 89%]、FlyDSL -。相对性能最好的形状:AITER 338% [快 238%](prefill req=8 newtok=512 rows=4096 nq/nkv=64/8)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`134ffa9`](https://github.com/zhangnju/hpc-ops/commit/134ffa9)。口径:同约定。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 | 26.8 | 90.7 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 338% [快 238%] | 82%* | 134ffa9 |  |
| prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8 | 247.2 | 808.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 327% [快 227%] | 71% | 134ffa9 |  |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 | 125.5 | 402.6 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 321% [快 221%] | 70% | 134ffa9 |  |
| decode req=1 ctx=2048 rows=1 nq/nkv=64/8 | 2.1 | 3.4 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 158% [快 58%] | 0%* | 134ffa9 | 延迟/启动开销主导 |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=8/1 | 34.2 | 51.2 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 150% [快 50%] | 32%* | 134ffa9 |  |
| decode req=64 ctx=2048 rows=64 nq/nkv=8/1 | 2.9 | 4.1 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 140% [快 40%] | 1%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | 8.0 | 9.7 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 121% [快 21%] | 17%* | 134ffa9 | 延迟/启动开销主导 |
| decode req=64 ctx=2048 rows=64 nq/nkv=64/8 | 4.1 | 4.6 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 114% [快 14%] | 8%* | 134ffa9 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### RoPE · `rope_norm_store_kv_fp8` clear_tail=False(§7)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 8/8,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 210% [快 110%]、FlyDSL -。相对性能最好的形状:AITER 338% [快 238%](prefill req=8 newtok=512 rows=4096 nq/nkv=64/8)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`134ffa9`](https://github.com/zhangnju/hpc-ops/commit/134ffa9)。口径:前提:无人读 KV 尾部。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 | 26.9 | 90.7 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 338% [快 238%] | 81%* | 134ffa9 | clear_tail=False 前提 |
| prefill req=4 newtok=8192 rows=32768 nq/nkv=64/8 | 249.2 | 808.0 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 324% [快 224%] | 70% | 134ffa9 | clear_tail=False 前提 |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 | 126.4 | 402.6 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 319% [快 219%] | 69% | 134ffa9 | clear_tail=False 前提 |
| decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | 4.8 | 9.7 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 202% [快 102%] | 29%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |
| decode req=1 ctx=2048 rows=1 nq/nkv=64/8 | 2.2 | 3.4 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 158% [快 58%] | 0%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |
| decode req=64 ctx=2048 rows=64 nq/nkv=8/1 | 2.6 | 4.1 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 156% [快 56%] | 2%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |
| prefill req=8 newtok=2048 rows=16384 nq/nkv=8/1 | 34.1 | 51.2 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 150% [快 50%] | 32%* | 134ffa9 | clear_tail=False 前提 |
| decode req=64 ctx=2048 rows=64 nq/nkv=64/8 | 3.1 | 4.6 (aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache)) | AITER | 148% [快 48%] | 11%* | 134ffa9 | 延迟/启动开销主导、clear_tail=False 前提 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 激活 · `act_mul_and_quant`(§8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 2/4,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 100% [持平]、FlyDSL -。相对性能最好的形状:AITER 102% [快 2%](rows=4096 inter=4608)。
- 领先的形状集中在:rows∈{64,4096}(全部 {1,64,4096,32768})(对 AITER)。
- 依赖:[`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159)。口径:同约定。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| rows=4096 inter=4608 | 16.4 | 16.7 (aiter scaled_silu_and_mul) | AITER | 102% [快 2%] | 99%* | 6c50159 |  |
| rows=64 inter=4608 | 1.8 | 1.9 (aiter scaled_silu_and_mul) | AITER | 102% [快 2%] | 14%* | 6c50159 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 激活 · `act_mul_and_quant`(对 per-128 动态量化)(§8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 4/4,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 150% [快 50%]、FlyDSL -。相对性能最好的形状:AITER 155% [快 55%](rows=32768 inter=4608)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159)。口径:约定不同(AITER 做 per-128 动态量化)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| rows=32768 inter=4608 | 126.2 | 195.9 (aiter silu_and_mul_quant (per-128 dyn)) | AITER | 155% [快 55%] | 103% | 6c50159 |  |
| rows=4096 inter=4608 | 16.4 | 25.1 (aiter silu_and_mul_quant (per-128 dyn)) | AITER | 153% [快 53%] | 99%* | 6c50159 |  |
| rows=64 inter=4608 | 1.8 | 2.8 (aiter silu_and_mul_quant (per-128 dyn)) | AITER | 149% [快 49%] | 14%* | 6c50159 | 延迟/启动开销主导 |
| rows=1 inter=4608 | 1.7 | 2.5 (aiter silu_and_mul_quant (per-128 dyn)) | AITER | 142% [快 42%] | 0%* | 6c50159 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 激活 · `masked_act_mul_and_quant`(对 AITER 稠密)(§8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 3/3,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 104% [快 4%]、FlyDSL -。相对性能最好的形状:AITER 105% [快 5%](E=32 cap=1024 inter=4096 valid=32768 (full))。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159)。口径:AITER 无 mask。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| E=32 cap=1024 inter=4096 valid=32768 (full) | 102.4 | 107.3 (aiter scaled_silu_and_mul (dense)) | AITER | 105% [快 5%] | 113% | 6c50159 |  |
| E=128 cap=128 inter=2048 valid=16384 (full) | 27.4 | 28.6 (aiter scaled_silu_and_mul (dense)) | AITER | 105% [快 5%] | 106%* | 6c50159 |  |
| E=32 cap=336 inter=2048 valid=10752 (full) | 18.4 | 19.1 (aiter scaled_silu_and_mul (dense)) | AITER | 104% [快 4%] | 103%* | 6c50159 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 激活 · `masked_act_mul_and_quant`(对 AITER 全部含填充行)(§8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 3/3,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 136% [快 36%]、FlyDSL -。相对性能最好的形状:AITER 139% [快 39%](E=128 cap=128 inter=2048 valid=10517 (partial))。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159)。口径:AITER 需处理填充行,有利于我们。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| E=128 cap=128 inter=2048 valid=10517 (partial) | 20.5 | 28.6 (aiter scaled_silu_and_mul (all padded rows)) | AITER | 139% [快 39%] | 90%* | 6c50159 |  |
| E=32 cap=1024 inter=4096 valid=21852 (partial) | 78.2 | 107.1 (aiter scaled_silu_and_mul (all padded rows)) | AITER | 137% [快 37%] | 99% | 6c50159 |  |
| E=32 cap=336 inter=2048 valid=6780 (partial) | 14.4 | 19.1 (aiter scaled_silu_and_mul (all padded rows)) | AITER | 133% [快 33%] | 83%* | 6c50159 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 激活 · `masked_act_mul_and_blockwise_quant`(§8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 1/3,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 101% [快 1%]、FlyDSL -。相对性能最好的形状:AITER 108% [快 8%](E=32 cap=1024 inter=4096 valid=32768 (full))。
- 领先的形状集中在:E∈{32}(全部 {32,128});cap∈{1024}(全部 {128,336,1024});inter∈{4096}(全部 {2048,4096});valid∈{32768}(全部 {10752,16384,32768})(对 AITER)。
- 依赖:[`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159)。口径:同约定。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| E=32 cap=1024 inter=4096 valid=32768 (full) | 113.1 | 121.7 (aiter silu_and_mul_quant gs=128 (dense)) | AITER | 108% [快 8%] | 103% | 6c50159 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 激活 · `scaled_fp8_quant`(对 static)(§8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 4/5,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 103% [快 3%]、FlyDSL -。相对性能最好的形状:AITER 106% [快 6%](rows=65536 H=7168)。
- 领先的形状集中在:H∈{7168}(全部 {4096,7168});rows∈{1,64,4096,65536}(全部 {1,64,4096,16384,65536})(对 AITER)。
- 依赖:无专门性能提交。口径:逐位一致。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| rows=65536 H=7168 | 237.5 | 252.4 (aiter static_per_tensor_quant) | AITER | 106% [快 6%] | 102% | — |  |
| rows=64 H=7168 | 1.8 | 1.9 (aiter static_per_tensor_quant) | AITER | 105% [快 5%] | 13%* | — | 延迟/启动开销主导 |
| rows=4096 H=7168 | 12.7 | 13.2 (aiter static_per_tensor_quant) | AITER | 104% [快 4%] | 119%* | — |  |
| rows=1 H=7168 | 1.7 | 1.7 (aiter static_per_tensor_quant) | AITER | 101% [快 1%] | 0%* | — | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 激活 · `scaled_fp8_quant`(对 dynamic)(§8)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 5/5,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 439% [快 339%]、FlyDSL -。相对性能最好的形状:AITER 794% [快 694%](rows=16384 H=4096)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:无专门性能提交。口径:约定不同(AITER 动态 scale)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| rows=16384 H=4096 | 27.6 | 219.3 (aiter dynamic_per_tensor_quant) | AITER | 794% [快 694%] | 126% | — |  |
| rows=4096 H=7168 | 12.7 | 65.3 (aiter dynamic_per_tensor_quant) | AITER | 513% [快 413%] | 119%* | — |  |
| rows=65536 H=7168 | 237.5 | 999.8 (aiter dynamic_per_tensor_quant) | AITER | 421% [快 321%] | 102% | — |  |
| rows=64 H=7168 | 1.8 | 5.7 (aiter dynamic_per_tensor_quant) | AITER | 318% [快 218%] | 13%* | — | 延迟/启动开销主导 |
| rows=1 H=7168 | 1.7 | 5.0 (aiter dynamic_per_tensor_quant) | AITER | 300% [快 200%] | 0%* | — | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 归一化 · `fused_rmsnorm_with_scale`(对 bf16 输出)(§9)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 12/12,对 FlyDSL 10/12;对参考库的相对性能几何平均 AITER 180% [快 80%]、FlyDSL 120% [快 20%]。相对性能最好的形状:AITER 242% [快 142%](H=7168 T=64);FlyDSL 182% [快 82%](H=4096 T=4096)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER);无明显集中(各形状都有领先 case)(对 FlyDSL)。
- 依赖:[`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159)(仅 H=5120 拆分)。口径:输出类型不同(我们 fp8,字节更少)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| H=7168 T=64 | 2.1 | 5.1 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 242% [快 142%] | 11%* | 6c50159 | 延迟/启动开销主导 |
| H=4096 T=4096 | 6.2 | 13.7 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 222% [快 122%] | 141%* | 6c50159 | 延迟/启动开销主导 |
| H=4096 T=64 | 1.9 | 4.1 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 218% [快 118%] | 7%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=64 | 2.1 | 4.5 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 216% [快 116%] | 8%* | 6c50159 | 延迟/启动开销主导 |
| H=7168 T=1 | 1.8 | 3.6 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 198% [快 98%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=4096 T=4096 | 6.2 | 11.2 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 182% [快 82%] | 141%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=1 | 1.8 | 3.2 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 178% [快 78%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=4096 T=1 | 1.7 | 2.8 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 162% [快 62%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=65536 | 166.4 | 263.4 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 158% [快 58%] | 104% | 6c50159 |  |
| H=4096 T=65536 | 131.7 | 201.9 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 153% [快 53%] | 105% | 6c50159 |  |
| H=7168 T=4096 | 14.3 | 21.6 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 151% [快 51%] | 107%* | 6c50159 |  |
| H=5120 T=4096 | 11.0 | 16.6 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 151% [快 51%] | 99%* | 6c50159 |  |
| H=7168 T=65536 | 242.4 | 343.5 (aiter rmsnorm2d_fwd_opus (bf16 out)) | AITER | 142% [快 42%] | 100% | 6c50159 |  |
| H=5120 T=65536 | 166.4 | 226.7 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 136% [快 36%] | 104% | 6c50159 |  |
| H=4096 T=65536 | 131.7 | 178.4 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 136% [快 36%] | 105% | 6c50159 |  |
| H=7168 T=65536 | 242.4 | 322.0 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 133% [快 33%] | 100% | 6c50159 |  |
| H=7168 T=4096 | 14.3 | 18.2 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 128% [快 28%] | 107%* | 6c50159 |  |
| H=5120 T=4096 | 11.0 | 13.6 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 124% [快 24%] | 99%* | 6c50159 |  |
| H=7168 T=1 | 1.8 | 2.1 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 114% [快 14%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=7168 T=64 | 2.1 | 2.4 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 114% [快 14%] | 11%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=1 | 1.8 | 1.8 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 104% [快 4%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=64 | 2.1 | 2.1 (flydsl rmsnorm_fwd (bf16 out)) | FlyDSL | 101% [快 1%] | 8%* | 6c50159 | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 归一化 · `fused_rmsnorm_with_scale`(对动态量化)(§9)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 12/12,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 283% [快 183%]、FlyDSL -。相对性能最好的形状:AITER 440% [快 340%](H=7168 T=64)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:[`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159)。口径:约定不同(AITER 动态量化)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| H=7168 T=64 | 2.1 | 9.2 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 440% [快 340%] | 11%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=64 | 2.1 | 8.0 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 385% [快 285%] | 8%* | 6c50159 | 延迟/启动开销主导 |
| H=4096 T=64 | 1.9 | 6.8 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 369% [快 269%] | 7%* | 6c50159 | 延迟/启动开销主导 |
| H=7168 T=1 | 1.8 | 6.5 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 362% [快 262%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=1 | 1.8 | 5.6 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 316% [快 216%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=4096 T=4096 | 6.2 | 19.4 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 316% [快 216%] | 141%* | 6c50159 | 延迟/启动开销主导 |
| H=4096 T=1 | 1.7 | 4.9 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 280% [快 180%] | 0%* | 6c50159 | 延迟/启动开销主导 |
| H=5120 T=65536 | 166.4 | 375.2 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 226% [快 126%] | 104% | 6c50159 |  |
| H=4096 T=65536 | 131.7 | 294.1 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 223% [快 123%] | 105% | 6c50159 |  |
| H=5120 T=4096 | 11.0 | 23.1 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 209% [快 109%] | 99%* | 6c50159 |  |
| H=7168 T=4096 | 14.3 | 28.5 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 200% [快 100%] | 107%* | 6c50159 |  |
| H=7168 T=65536 | 242.4 | 475.5 (aiter rmsnorm2d_fwd_with_dynamicquant_opus) | AITER | 196% [快 96%] | 100% | 6c50159 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### TopK · `topk`(对 `top_k_per_row_prefill`)(§10)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 0/9,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 72% [慢 28%]、FlyDSL -。相对性能最好的形状:AITER 93% [慢 7%](M=64 N=65536 k=2048)。
- **没有任何领先 case**(对所有参考、所有形状 X < 100.5%)。
- 依赖:[`190ee67`](https://github.com/zhangnju/hpc-ops/commit/190ee67)。口径:FlyDSL 无对应。

### TopK · `topk`(对 `topk_select`)(§10)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 1/9,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 66% [慢 34%]、FlyDSL -。相对性能最好的形状:AITER 136% [快 36%](M=64 N=32768 k=512)。
- 领先的形状集中在:M∈{64}(全部 {8,64,1024});N∈{32768}(全部 {16384,32768,65536,131072});k∈{512}(全部 {512,2048})(对 AITER)。
- 依赖:[`190ee67`](https://github.com/zhangnju/hpc-ops/commit/190ee67)。口径:同约定。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| M=64 N=32768 k=512 | 16.7 | 22.7 (aiter topk_select) | AITER | 136% [快 36%] | 9%* | 190ee67 |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 采样 · `fused_sampler`(temperature,对 `random_sample`)(§11)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 8/8,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 431% [快 331%]、FlyDSL -。相对性能最好的形状:AITER 1181% [快 1081%](B=1 V=120832 float32)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:无专门性能提交(功能提交)。口径:B=1 的差距来自 AITER `random_sample` 是单 block 串行 kernel(grid=[1],51 µs),不是启动开销;B=256 持平(profiler 实测)。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=1 V=120832 float32 | 4.3 | 50.5 (aiter random_sample (in-kernel philox, temp)) | AITER | 1181% [快 1081%] | 2%* | — | 延迟/启动开销主导 |
| B=1 V=120832 bfloat16 | 4.3 | 50.6 (aiter random_sample (in-kernel philox, temp)) | AITER | 1166% [快 1066%] | 1%* | — | 延迟/启动开销主导 |
| B=8 V=120832 bfloat16 | 6.0 | 51.3 (aiter random_sample (in-kernel philox, temp)) | AITER | 856% [快 756%] | 6%* | — | 延迟/启动开销主导 |
| B=8 V=120832 float32 | 6.1 | 51.3 (aiter random_sample (in-kernel philox, temp)) | AITER | 839% [快 739%] | 11%* | — | 延迟/启动开销主导 |
| B=64 V=120832 bfloat16 | 16.8 | 52.5 (aiter random_sample (in-kernel philox, temp)) | AITER | 312% [快 212%] | 16%* | — |  |
| B=64 V=120832 float32 | 17.1 | 52.2 (aiter random_sample (in-kernel philox, temp)) | AITER | 305% [快 205%] | 31%* | — |  |
| B=256 V=120832 bfloat16 | 50.1 | 56.6 (aiter random_sample (in-kernel philox, temp)) | AITER | 113% [快 13%] | 21%* | — |  |
| B=256 V=120832 float32 | 51.6 | 57.6 (aiter random_sample (in-kernel philox, temp)) | AITER | 112% [快 12%] | 41%* | — |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 采样 · `fused_sampler`(temperature,对 `greedy_sample`)(§11)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 4/8,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 82% [慢 18%]、FlyDSL -。相对性能最好的形状:AITER 218% [快 118%](B=1 V=120832 float32)。
- 领先的形状集中在:B∈{1,8}(全部 {1,8,64,256})(对 AITER)。
- 依赖:无专门性能提交。口径:语义不同:argmax 下限。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=1 V=120832 float32 | 4.3 | 9.3 (aiter greedy_sample (argmax floor)) | AITER | 218% [快 118%] | 2%* | — | 延迟/启动开销主导 |
| B=1 V=120832 bfloat16 | 4.3 | 7.8 (aiter greedy_sample (argmax floor)) | AITER | 179% [快 79%] | 1%* | — | 延迟/启动开销主导 |
| B=8 V=120832 float32 | 6.1 | 9.7 (aiter greedy_sample (argmax floor)) | AITER | 159% [快 59%] | 11%* | — | 延迟/启动开销主导 |
| B=8 V=120832 bfloat16 | 6.0 | 8.2 (aiter greedy_sample (argmax floor)) | AITER | 136% [快 36%] | 6%* | — | 延迟/启动开销主导 |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

### 采样 · `fused_sampler`(topk+topp,对 softmax+`top_k_top_p`)(§11)

- 比参考库快的形状数 n/N(N = 该算子测的形状总数):对 AITER 4/4,对 FlyDSL 0/0;对参考库的相对性能几何平均 AITER 506% [快 406%]、FlyDSL -。相对性能最好的形状:AITER 1043% [快 943%](B=8 V=120832 float32)。
- 领先的形状集中在:无明显集中(各形状都有领先 case)(对 AITER)。
- 依赖:无专门性能提交。口径:管线类比,约定不同。

| 形状 / 参数 | hpc-ops 耗时 µs | 参考库耗时 µs(所调用的函数) | 对哪个参考库 | 相对性能 X%(括号:快/慢 Y%) | roofline 利用率 | 依赖(提交 / FlagTree PR) | 注意(口径差异) |
|---|---|---|---|---|---|---|---|
| B=8 V=120832 float32 | 24.0 | 250.5 (torch.softmax + aiter top_k_top_p_sampling_from_probs) | AITER | 1043% [快 943%] | 3%* | — |  |
| B=1 V=120832 float32 | 23.2 | 165.6 (torch.softmax + aiter top_k_top_p_sampling_from_probs) | AITER | 715% [快 615%] | 0%* | — |  |
| B=64 V=120832 float32 | 74.7 | 339.4 (torch.softmax + aiter top_k_top_p_sampling_from_probs) | AITER | 454% [快 354%] | 7%* | — |  |
| B=256 V=120832 float32 | 235.8 | 457.2 (torch.softmax + aiter top_k_top_p_sampling_from_probs) | AITER | 194% [快 94%] | 9%* | — |  |

图例:每行 = 一个 hpc-ops 比参考库更快的形状(X ≥ 100.5%);形状符号见 §0 的'形状符号'表;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 带 `*` 表示小工作集/延迟受限行。

## 2. 算子总览与代码链接

`import hpc` 后 `torch._C._jit_get_all_schemas()` 在 `34544d5` 的 build 上枚举出 47 个 `hpc::` 注册名(含 `version`、`built_json` 等辅助);下表是 Python 层公开的 47 项(含 4 个纯 Python 辅助和 `MulticastCommunicator` 类,`topk*` 的 Python 包装对应注册名 `topk_filtered*`),再加 3 个只以 `torch.ops` 形式暴露的注册名。合计覆盖全部 47 个注册名(`version`/`built_json` 见 `src/C/amd/__init__.py`)。调用链(ROCm):`hpc/<文件>.py` → `torch.ops.hpc.<name>` → `src/<类别>/amd/entry.py`(注册、校验、分配、选择启动配置)→ `src/<类别>/amd/<kernel>.py`(Triton kernel 与 launcher)。所有位置是固定在 `34544d5` 的 GitHub 永久链接,行号已对 `git show 34544d5:<路径>` 核对;kernel 列链接到文件。"性能节"指向本文对应的小节。

| 类别 | 算子 `hpc.<name>` | Python 接口 | AMD 入口 | Kernel / launcher | 性能节 |
|---|---|---|---|---|---|
| 注意力 Attention | `attention_prefill_bf16` | [`hpc/attention.py:15`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L15) | [`src/attention/amd/entry.py:43`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/entry.py#L43) | [`src/attention/amd/prefill.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/prefill.py) | §3.1 |
| 注意力 Attention | `attention_with_kvcache_prefill_bf16` | [`hpc/attention.py:70`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L70) | [`src/attention/amd/entry.py:78`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/entry.py#L78) | [`src/attention/amd/prefill.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/prefill.py) | §3.2 |
| 注意力 Attention | `attention_with_kvcache_prefill_fp8` | [`hpc/attention.py:148`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L148) | [`src/attention/amd/entry.py:497`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/entry.py#L497) | [`src/attention/amd/prefill_fp8.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/prefill_fp8.py) | §3.3, §3.4 |
| 注意力 Attention | `attention_with_kvcache_blocksparse_prefill_fp8` | [`hpc/attention.py:253`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L253) | [`src/attention/amd/entry.py:529`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/entry.py#L529) | [`src/attention/amd/prefill_fp8.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/prefill_fp8.py) | §3.5 |
| 注意力 Attention | `attention_decode_bf16` | [`hpc/attention.py:341`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L341) | [`src/attention/amd/entry.py:138`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/entry.py#L138) | [`src/attention/amd/decode.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/decode.py) | §3.6 |
| 注意力 Attention | `attention_decode_fp8` | [`hpc/attention.py:420`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L420) | [`src/attention/amd/entry.py:210`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/entry.py#L210) | [`src/attention/amd/decode_fp8.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/decode_fp8.py) | §3.7, §3.8 |
| 注意力 Attention | `assign_attention_decode_task (辅助)` | [`hpc/attention.py:585`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L585) | [`src/attention/amd/entry.py:322`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/attention/amd/entry.py#L322) | — | §3.6–3.8(调度辅助,不单独计时) |
| 注意力 Attention | `get_attention_decode_task_workspace (辅助)` | [`hpc/attention.py:520`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L520) | — | — | — |
| 注意力 Attention | `print_attention_decode_task (辅助)` | [`hpc/attention.py:629`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/attention.py#L629) | — | — | — |
| GEMM | `gemm_bf16xfp32` | [`hpc/gemm.py:16`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/gemm.py#L16) | [`src/gemm/amd/entry.py:17`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/gemm/amd/entry.py#L17) | [`src/gemm/amd/gemm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/gemm/amd/gemm.py) | §4.5 |
| GEMM | `get_gemm_bf16xfp32_workspace (辅助)` | [`hpc/gemm.py:7`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/gemm.py#L7) | — | — | §4.5(辅助) |
| GEMM | `gated_mla_gemm` | [`hpc/gemm.py:64`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/gemm.py#L64) | [`src/gemm/amd/entry.py:40`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/gemm/amd/entry.py#L40) | [`src/gemm/amd/gemm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/gemm/amd/gemm.py) | §4.6 |
| GEMM | `group_gemm_pertensor_fp8` | [`hpc/group_gemm.py:51`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/group_gemm.py#L51) | [`src/group_gemm/amd/entry.py:62`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/entry.py#L62) | [`src/group_gemm/amd/group_gemm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/group_gemm.py) | §4.2, §4.4 |
| GEMM | `group_gemm_fp8` | [`hpc/group_gemm.py:110`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/group_gemm.py#L110) | [`src/group_gemm/amd/entry.py:62`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/entry.py#L62) | [`src/group_gemm/amd/group_gemm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/group_gemm.py) | §4.2, §4.4 |
| GEMM | `group_gemm_blockwise_fp8` | [`hpc/group_gemm.py:134`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/group_gemm.py#L134) | [`src/group_gemm/amd/entry.py:105`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/entry.py#L105) | [`src/group_gemm/amd/blockwise_ue8m0.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/blockwise_ue8m0.py), [`src/group_gemm/amd/group_gemm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/group_gemm.py), [`src/group_gemm/amd/reformat.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/reformat.py) | §4.1, §4.3, §4.4 |
| GEMM | `reformat_x_scale (辅助)` | [`hpc/group_gemm.py:8`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/group_gemm.py#L8) | [`src/group_gemm/amd/entry.py:30`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/entry.py#L30) | [`src/group_gemm/amd/reformat.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/reformat.py) | §4.7(辅助) |
| MoE | `count_and_gather` | [`hpc/fuse_moe.py:8`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/fuse_moe.py#L8) | [`src/fuse_moe/amd/entry.py:61`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/entry.py#L61) | [`src/fuse_moe/amd/gather.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/gather.py), [`src/group_gemm/amd/reformat.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/reformat.py) | §5.4 |
| MoE | `reduce` | [`hpc/fuse_moe.py:88`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/fuse_moe.py#L88) | [`src/fuse_moe/amd/entry.py:42`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/entry.py#L42) | [`src/fuse_moe/amd/reduce.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/reduce.py) | §5.5 |
| MoE | `fuse_moe` | [`hpc/fuse_moe.py:136`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/fuse_moe.py#L136) | [`src/fuse_moe/amd/entry.py:97`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/entry.py#L97) | [`src/fuse_moe/amd/fuse_moe.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/fuse_moe.py) | §5.1 |
| MoE | `fuse_moe_pertensor_fp8` | [`hpc/fuse_moe.py:169`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/fuse_moe.py#L169) | [`src/fuse_moe/amd/entry.py:97`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/entry.py#L97) | [`src/fuse_moe/amd/fuse_moe.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/fuse_moe.py) | §5.1 |
| MoE | `fuse_moe_blockwise` | [`hpc/fuse_moe.py:232`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/fuse_moe.py#L232) | [`src/fuse_moe/amd/entry.py:182`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/entry.py#L182) | [`src/fuse_moe/amd/fuse_moe.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/fuse_moe.py) | §5.2 |
| MoE | `fuse_moe_blockwise_fp8` | [`hpc/fuse_moe.py:202`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/fuse_moe.py#L202) | [`src/fuse_moe/amd/entry.py:182`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/entry.py#L182) | [`src/fuse_moe/amd/fuse_moe.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/fuse_moe.py) | §5.2 |
| MoE | `fuse_moe_mxfp8` | [`hpc/fuse_moe.py:263`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/fuse_moe.py#L263) | [`src/fuse_moe/amd/entry.py:262`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/entry.py#L262) | [`src/fuse_moe/amd/mxfp8.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/fuse_moe/amd/mxfp8.py) | §5.3 |
| iHC | `fuse_ihc_pre` | [`hpc/iHC.py:9`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/iHC.py#L9) | [`src/iHC/amd/entry.py:68`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/entry.py#L68) | [`src/iHC/amd/iHC.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/iHC.py) | §6 |
| iHC | `fuse_ihc_post` | [`hpc/iHC.py:81`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/iHC.py#L81) | [`src/iHC/amd/entry.py:121`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/entry.py#L121) | [`src/iHC/amd/iHC.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/iHC.py) | §6 |
| iHC | `fuse_ihc_head` | [`hpc/iHC.py:105`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/iHC.py#L105) | [`src/iHC/amd/entry.py:95`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/entry.py#L95) | [`src/iHC/amd/iHC.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/iHC.py) | §6 |
| iHC | `fuse_ihc_post_pre` | [`hpc/iHC.py:141`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/iHC.py#L141) | [`src/iHC/amd/entry.py:135`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/entry.py#L135) | [`src/iHC/amd/iHC.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/iHC/amd/iHC.py) | §6 |
| RoPE + KV 写入 | `rope_norm_store_kv` | [`hpc/rope.py:7`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/rope.py#L7) | [`src/rope/amd/entry.py:17`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/rope/amd/entry.py#L17) | [`src/rope/amd/rope.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/rope/amd/rope.py) | §7 |
| RoPE + KV 写入 | `rope_norm_store_kv_fp8` | [`hpc/rope.py:110`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/rope.py#L110) | [`src/rope/amd/entry.py:114`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/rope/amd/entry.py#L114) | [`src/rope/amd/rope.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/rope/amd/rope.py) | §7 |
| 激活与量化 | `act_mul_and_quant` | [`hpc/act.py:7`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/act.py#L7) | [`src/activation/amd/entry.py:38`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/entry.py#L38) | [`src/activation/amd/act.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/act.py) | §8 |
| 激活与量化 | `masked_act_mul_and_quant` | [`hpc/act.py:37`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/act.py#L37) | [`src/activation/amd/entry.py:47`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/entry.py#L47) | [`src/activation/amd/act.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/act.py) | §8 |
| 激活与量化 | `masked_act_mul_and_blockwise_quant` | [`hpc/act.py:70`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/act.py#L70) | [`src/activation/amd/entry.py:63`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/entry.py#L63) | [`src/activation/amd/act.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/act.py) | §8 |
| 激活与量化 | `scaled_fp8_quant` | [`hpc/act.py:108`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/act.py#L108) | [`src/activation/amd/entry.py:83`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/entry.py#L83) | [`src/activation/amd/act.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/activation/amd/act.py) | §8 |
| 归一化 | `fused_rmsnorm_with_scale` | [`hpc/normalization.py:6`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/normalization.py#L6) | [`src/normalization/amd/entry.py:17`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/normalization/amd/entry.py#L17) | [`src/normalization/amd/norm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/normalization/amd/norm.py) | §9 |
| 采样 | `fused_sampler` | [`hpc/sampler.py:42`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/sampler.py#L42) | [`src/sampler/amd/entry.py:90`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/sampler/amd/entry.py#L90) | [`src/sampler/amd/sampler.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/sampler/amd/sampler.py) | §11 |
| TopK | `topk` | [`hpc/topk.py:7`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/topk.py#L7) | [`src/topk/amd/entry.py:44`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/entry.py#L44) | [`src/topk/amd/topk.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/topk.py) | §10 |
| TopK | `topk_workspace_size (辅助)` | [`hpc/topk.py:49`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/topk.py#L49) | [`src/topk/amd/entry.py:28`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/entry.py#L28) | [`src/topk/amd/topk.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/topk.py) | §10(辅助) |
| TopK | `topk_min_workspace_size (辅助)` | [`hpc/topk.py:54`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/topk.py#L54) | [`src/topk/amd/entry.py:34`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/entry.py#L34) | [`src/topk/amd/topk.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/topk.py) | §10(辅助) |
| TopK | `topk_peak_workspace_size (辅助)` | [`hpc/topk.py:59`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/topk.py#L59) | [`src/topk/amd/entry.py:39`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/entry.py#L39) | [`src/topk/amd/topk.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/topk/amd/topk.py) | §10(辅助) |
| STEM | `stem_oam_prep_paged_kv` | [`hpc/stem.py:16`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/stem.py#L16) | [`src/stem/amd/entry.py:74`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/entry.py#L74) | [`src/stem/amd/oam.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/oam.py) | §12 |
| STEM | `stem_oam_prep_varlen_q` | [`hpc/stem.py:81`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/stem.py#L81) | [`src/stem/amd/entry.py:142`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/entry.py#L142) | [`src/stem/amd/oam.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/oam.py) | §12 |
| STEM | `stem_oam_gemm` | [`hpc/stem.py:123`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/stem.py#L123) | [`src/stem/amd/entry.py:168`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/entry.py#L168) | [`src/stem/amd/oam.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/oam.py) | §12 |
| STEM | `stem_tpd` | [`hpc/stem.py:173`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/stem.py#L173) | [`src/stem/amd/entry.py:20`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/entry.py#L20) | [`src/stem/amd/stem_tpd.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/stem/amd/stem_tpd.py) | §12 |
| STEM | `stem_paged_kv (辅助)` | [`hpc/stem.py:237`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/stem.py#L237) | — | — | §12(辅助) |
| 多卡通信(需多卡,单卡无法测试) | `fuse_allreduce_rmsnorm_high_throughput` | [`hpc/allreduce.py:7`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/allreduce.py#L7) | [`src/communicator/amd/allreduce.py:61`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/communicator/amd/allreduce.py#L61) | [`src/communicator/amd/entry.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/communicator/amd/entry.py) | §13(未测) |
| 多卡通信(需多卡,单卡无法测试) | `fuse_allreduce_rmsnorm_low_latency` | [`hpc/allreduce.py:78`](https://github.com/zhangnju/hpc-ops/blob/34544d5/hpc/allreduce.py#L78) | [`src/communicator/amd/allreduce.py:108`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/communicator/amd/allreduce.py#L108) | [`src/communicator/amd/entry.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/communicator/amd/entry.py) | §13(未测) |
| 多卡通信(需多卡,单卡无法测试) | `MulticastCommunicator` | [`src/communicator/amd/entry.py:56`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/communicator/amd/entry.py#L56) | [`src/communicator/amd/entry.py:56`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/communicator/amd/entry.py#L56) | — | §13(未测) |
| GEMM(仅 torch.ops) | `group_gemm_fp8_cp_async` | — | [`src/group_gemm/amd/entry.py:197`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/entry.py#L197) | [`src/group_gemm/amd/group_gemm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/group_gemm.py) | — |
| GEMM(仅 torch.ops) | `group_gemm_fp8_scatter_cp_async` | — | [`src/group_gemm/amd/entry.py:208`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/entry.py#L208) | [`src/group_gemm/amd/group_gemm.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/group_gemm/amd/group_gemm.py) | — |
| 采样(仅 torch.ops) | `fused_sampler_temperature_sample` | — | [`src/sampler/amd/entry.py:55`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/sampler/amd/entry.py#L55) | [`src/sampler/amd/sampler.py`](https://github.com/zhangnju/hpc-ops/blob/34544d5/src/sampler/amd/sampler.py) | §11 |

图例:每行 = 一个注册算子;'算子 `hpc.<name>`' = Python 里调用的 `hpc.<name>`(背后是 `torch.ops.hpc.<name>`);'Python 接口'、'AMD 入口'、'Kernel / launcher' 三列链接到定义它们的源码行/文件(Python 包装与文档字符串、校验与分配、Triton kernel);'性能节'指向本文测它的小节,'—' 表示没有单独计时;'(辅助)' = 不做主计算的辅助函数。

**主要约束(取自入口里的 `require` 校验,完整列表见算子清单)**

- Attention:`head_dim` 为 2 的幂,bf16 在 [16,256]、fp8 在 [32,256];`num_head_q` 是 `num_head_kv` 的整数倍;paged cache 为 `[num_blocks, block_size, num_head_kv, dim]`、`block_ids` 行连续;fp8 需 `float8_e4m3fn` 与 `qscale [num_batch, num_head_q, pad]`(覆盖 `max_seqlens_q`);decode 的 q 行数 = `num_batch·(mtp+1)`。
- GEMM:fp8 分组 GEMM 的 x `[M,K]`、weight `[G,N,K]` 为 `float8_e4m3fn`,per-tensor 版 `y_scale` 每组一个;blockwise 版 `k`、`n` 为 128 的倍数,`xscale [K/128, M_pad]`、`wscale [G, N/128, pad4(K/128)]`;`gemm_bf16xfp32` 要 `x [m,k]`、`w_high/w_low [n,k]`;`gated_mla_gemm` 要 `x [m,k]`、`w [n,k]`、`x2 [m,n]`。
- MoE:权重为 3 维 `float8_e4m3fn`;`num_topk ≤ 128`、`num_expert_local ≤ 512`;`gate_up_weight.size(1)` 为 128 的倍数、`hidden` 为 64 的倍数;blockwise 要 128 的倍数与 per-128 `x_scale`;`fuse_moe_mxfp8` 的 `hidden` 与 `2·intermediate` 为 128 的倍数、scale 按 32 分组。
- iHC:`x [N,4,D]`,`D ∈ {4096, 6144}`。RoPE:`head_dim=128`,(Q 头, KV 头) ∈ {(8,1),(64,8)},`qk_norm_policy ∈ {0,1,2}`;fp8 版 `quant_policy ∈ {1,2}`、`k_scale/v_scale` 各 1 个元素。
- 激活/归一化:输入 `[rows, 2·D]`、`scale` 1 个元素;blockwise 要 `intermediate` 为 128 的倍数;`fused_rmsnorm_with_scale` 的 `scale` 在 MoE 模式为 2 个值。TopK:`topk ∈ {512, 2048}`;采样:logits 为 float32/bf16,`max_topk ∈ {32, 64}`;STEM:仅 `stem_block_size=128`、`stem_stride=16`。

## 3. Attention 算子(代码 `src/attention/amd/{prefill,prefill_fp8,decode,decode_fp8}.py`)

**本节测的是什么:** attention 算子就是 Transformer 每一层里"让每个 query token 去看(加权求和)它能看到的所有 K/V"的那一步,即 softmax(Q·Kᵀ/√D)·V。真实模型**每层调用一次**;一次完整的 prefill 还包含 QKV 投影、RoPE、输出投影、MLP 等其他算子。所以本节每一行都是**单个 attention 算子、一次调用**的 GPU 耗时(随机合成输入、给定形状、一张 MI355X),**不是**整层、整个模型的 prefill 或 decode 延迟、吞吐,也不是首 token 时间(TTFT)。prefill 阶段 = 一次并行处理整条 prompt(很多 query token);decode 阶段 = 每个请求每步只生成 1 个(或 1+mtp 个)新 token,Q 很短但要读已缓存的全部 K/V。本文把 attention 的 prefill 与 decode 阶段的算子分开测,各有不同的注册名(见各小节标题)。

**形状与测量范围:** HQ=32(query 头数)、HKV=4(KV 头数,GQA)、D=128(头维度)、causal(因果掩码);prefill 为 15 个 (B, S) 组合(B = 批大小,即同时处理的序列条数;S = 每条序列的 token 数 = prompt 长度,1024–32768),decode 为 ctx∈{2048,4096,8192,16384,32768}(ctx = 每个请求已缓存的 KV 长度)× B∈{1,8,32,64,128,256}(B = 并发请求数)× mtp∈{0,2} 共 60 个组合(mtp=2 即每个请求这一步有 3 个 query token)。KV cache 页大小:我们 64,AITER decode 16,FlyDSL decode 1024(各自原生布局,数据值相同)。prefill 吞吐 = 4·B·HQ·S²·D/2 ÷ 时间(causal);decode 的 KV 带宽 = (2·B·ctx·HKV·D·元素字节) ÷ 时间,计时用多份 KV 轮换(≥1.5 GB)避免 MALL/L2 命中。decode 的算术强度 = HQ·(mtp+1)/HKV = 8 或 24 FLOP/字节(bf16)/ 16 或 48(fp8),远低于 bf16 平衡点 317 FLOP/B、fp8 平衡点 672 FLOP/B,所以 decode 访存受限;prefill 的算术强度约 S/4(按元素)量级,计算受限。

### 3.1 Attention · `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V)

**算子是什么:**`attention_prefill_bf16`:prefill 阶段的 attention。输入 q `[total_seq, HQ, D]`、k、v `[total_seq, HKV, D]`(bf16;total_seq = 批内所有序列的 token 拼在一起,用 `cu_seqlens_q` 划分各序列),输出 `[total_seq, HQ, D]`;K/V 是普通连续张量,不经过 KV cache。本表每行 = B 条长度为 S 的序列、因果(causal)掩码、单次调用。

对比:AITER `ops.mha.flash_attn_func`(CK FMHA v3 汇编,causal);FlyDSL `kernels.attention.flash_attn_interface.flydsl_flash_attn_func`。同约定,同输入。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER | 15 | 91% [慢 9%] | 154% [快 54%] / 86% [慢 14%] / 83% [慢 17%] (n=15) |
| FlyDSL | 15 | 91% [慢 9%] | 114% [快 14%] / 89% [慢 11%] / 85% [慢 15%] (n=15) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline(计算受限,实测 1840 TFLOPS):TFLOPS 中位 981、最高 1147;占峰值 53% / 62% (15/15 行有效)。

| 形状(B=批大小, S=序列长度) | hpc-ops 耗时 µs | AITER 耗时 µs | FlyDSL 耗时 µs | 对 AITER 的相对性能 X | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | 占本机实测 1840 TFLOPS 上限 |
|---|---|---|---|---|---|---|---|
| B=1 S=1024 | 22.2 | 34.1 | 25.2 | 154% [快 54%] | 114% [快 14%] | 387 | 21.0% |
| B=8 S=1024 | 97.4 | 91.3 | 92.8 | 94% [慢 6%] | 95% [慢 5%] | 706 | 38.4% |
| B=32 S=1024 | 401.5 | 377.1 | 372.2 | 94% [慢 6%] | 93% [慢 7%] | 685 | 37.2% |
| B=1 S=2048 | 48.3 | 51.9 | 47.4 | 107% [快 7%] | 98% [慢 2%] | 711 | 38.6% |
| B=4 S=2048 | 156.7 | 138.6 | 140.8 | 88% [慢 12%] | 90% [慢 10%] | 877 | 47.7% |
| B=16 S=2048 | 635.8 | 575.9 | 570.8 | 91% [慢 9%] | 90% [慢 10%] | 865 | 47.0% |
| B=1 S=4096 | 142.3 | 117.6 | 121.2 | 83% [慢 17%] | 85% [慢 15%] | 966 | 52.5% |
| B=4 S=4096 | 556.6 | 480.8 | 479.9 | 86% [慢 14%] | 86% [慢 14%] | 988 | 53.7% |
| B=8 S=4096 | 1120 | 959.2 | 965.1 | 86% [慢 14%] | 86% [慢 14%] | 981 | 53.3% |
| B=1 S=8192 | 513.0 | 430.3 | 442.3 | 84% [慢 16%] | 86% [慢 14%] | 1072 | 58.2% |
| B=2 S=8192 | 998.4 | 859.5 | 895.0 | 86% [慢 14%] | 90% [慢 10%] | 1101 | 59.9% |
| B=4 S=8192 | 2050 | 1719 | 1785 | 84% [慢 16%] | 87% [慢 13%] | 1073 | 58.3% |
| B=1 S=16384 | 1959 | 1651 | 1713 | 84% [慢 16%] | 87% [慢 13%] | 1123 | 61.0% |
| B=2 S=16384 | 3835 | 3297 | 3425 | 86% [慢 14%] | 89% [慢 11%] | 1147 | 62.3% |
| B=1 S=32768 | 7697 | 6474 | 6715 | 84% [慢 16%] | 87% [慢 13%] | 1143 | 62.1% |

图例:每行 = 一个形状;`B=1 S=1024` = 批大小 B 为 1 条序列、每条序列长 S 为 1024 个 token(整条 prompt 一次处理),HQ=32、HKV=4、D=128 固定;三列耗时是**单次调用这个 attention 算子**的 GPU 时间(随机输入,不含模型其他层,不是整个模型 prefill 的耗时);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;有效算力 = 因果 attention 的 FLOP 数 ÷ 耗时;最后一列是它占本机实测 MFMA 上限的比例。

### 3.2 Attention · `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache)

**算子是什么:**`attention_with_kvcache_prefill_bf16`:同样是 prefill 阶段的 attention,但 K/V 从**分页 KV cache** 读:cache 形状 `[num_blocks, block_size, HKV, D]`,`block_ids` 是每个请求的块表(逻辑块号 → 物理块号),`seqlens_kvcache` 给出每个请求的 KV 长度。这是推理引擎里 prefill 与 KV cache 配合的实际形态(接口也允许 cache 里已有之前的 token)。本测试里每个请求的 cache 长度 = S,页大小 64。

对比:参考与 3.1 相同(连续 K/V 的非分页实现):我们读 paged cache,参考读连续张量,**不是严格同约定**,分页开销落在我们身上。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER | 15 | 86% [慢 14%] | 141% [快 41%] / 81% [慢 19%] / 77% [慢 23%] (n=15) |
| FlyDSL | 15 | 85% [慢 15%] | 104% [快 4%] / 82% [慢 18%] / 79% [慢 21%] (n=15) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline(计算受限,实测 1840 TFLOPS):TFLOPS 中位 930、最高 1060;占峰值 51% / 58% (15/15 行有效)。

| 形状(B=批大小, S=序列长度) | hpc-ops 耗时 µs | AITER 耗时 µs | FlyDSL 耗时 µs | 对 AITER 的相对性能 X | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | 占本机实测 1840 TFLOPS 上限 |
|---|---|---|---|---|---|---|---|
| B=1 S=1024 | 24.1 | 34.1 | 25.2 | 141% [快 41%] | 104% [快 4%] | 356 | 19.3% |
| B=8 S=1024 | 102.1 | 91.3 | 92.8 | 89% [慢 11%] | 91% [慢 9%] | 673 | 36.6% |
| B=32 S=1024 | 420.1 | 377.1 | 372.2 | 90% [慢 10%] | 89% [慢 11%] | 654 | 35.6% |
| B=1 S=2048 | 50.3 | 51.9 | 47.4 | 103% [快 3%] | 94% [慢 6%] | 683 | 37.1% |
| B=4 S=2048 | 162.1 | 138.6 | 140.8 | 86% [慢 14%] | 87% [慢 13%] | 848 | 46.1% |
| B=16 S=2048 | 680.4 | 575.9 | 570.8 | 85% [慢 15%] | 84% [慢 16%] | 808 | 43.9% |
| B=1 S=4096 | 152.9 | 117.6 | 121.2 | 77% [慢 23%] | 79% [慢 21%] | 899 | 48.9% |
| B=4 S=4096 | 583.5 | 480.8 | 479.9 | 82% [慢 18%] | 82% [慢 18%] | 942 | 51.2% |
| B=8 S=4096 | 1183 | 959.2 | 965.1 | 81% [慢 19%] | 82% [慢 18%] | 930 | 50.5% |
| B=1 S=8192 | 540.3 | 430.3 | 442.3 | 80% [慢 20%] | 82% [慢 18%] | 1018 | 55.3% |
| B=2 S=8192 | 1084 | 859.5 | 895.0 | 79% [慢 21%] | 83% [慢 17%] | 1014 | 55.1% |
| B=4 S=8192 | 2188 | 1719 | 1785 | 79% [慢 21%] | 82% [慢 18%] | 1005 | 54.6% |
| B=1 S=16384 | 2093 | 1651 | 1713 | 79% [慢 21%] | 82% [慢 18%] | 1051 | 57.1% |
| B=2 S=16384 | 4174 | 3297 | 3425 | 79% [慢 21%] | 82% [慢 18%] | 1054 | 57.3% |
| B=1 S=32768 | 8295 | 6474 | 6715 | 78% [慢 22%] | 81% [慢 19%] | 1060 | 57.6% |

图例:每行 = 一个形状;`B=1 S=1024` = 批大小 B 为 1 条序列、每条序列长 S 为 1024 个 token(整条 prompt 一次处理),HQ=32、HKV=4、D=128 固定;三列耗时是**单次调用这个 attention 算子**的 GPU 时间(随机输入,不含模型其他层,不是整个模型 prefill 的耗时);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;有效算力 = 因果 attention 的 FLOP 数 ÷ 耗时;最后一列是它占本机实测 MFMA 上限的比例。

### 3.3 Attention · `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale)

**算子是什么:**`attention_with_kvcache_prefill_fp8`:与上一个相同,但 Q、K、V 用 fp8(e4m3)存储并用 fp8 矩阵指令计算(带宽减半、算力上限更高),输出仍为 bf16。Q 带 per-token-per-head 的 scale `qscale`;这一变体的 K、V 各用一个 per-tensor scale(本测试 scale 全为 1)。

对比:AITER `ops.mha.flash_attn_fp8_pertensor_func`;FlyDSL `flydsl_flash_attn_func`(q/k/v descale=1)。我们读 paged cache(quant_type=QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR,scale 全 1);参考读连续张量。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER | 15 | 85% [慢 15%] | 150% [快 50%] / 79% [慢 21%] / 77% [慢 23%] (n=15) |
| FlyDSL | 15 | 92% [慢 8%] | 134% [快 34%] / 89% [慢 11%] / 87% [慢 13%] (n=15) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline(计算受限,实测 3900 TFLOPS):TFLOPS 中位 1462、最高 1786;占峰值 37% / 46% (15/15 行有效)。

| 形状(B=批大小, S=序列长度) | hpc-ops 耗时 µs | AITER 耗时 µs | FlyDSL 耗时 µs | 对 AITER 的相对性能 X | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | 占本机实测 3900 TFLOPS 上限 |
|---|---|---|---|---|---|---|---|
| B=1 S=1024 | 18.6 | 27.8 | 18.2 | 150% [快 50%] | 98% [慢 2%] | 462 | 11.9% |
| B=8 S=1024 | 74.2 | 62.4 | 67.7 | 84% [慢 16%] | 91% [慢 9%] | 927 | 23.8% |
| B=32 S=1024 | 299.3 | 252.0 | 274.7 | 84% [慢 16%] | 92% [慢 8%] | 919 | 23.6% |
| B=1 S=2048 | 34.4 | 40.1 | 46.3 | 116% [快 16%] | 134% [快 34%] | 998 | 25.6% |
| B=4 S=2048 | 111.2 | 90.4 | 99.6 | 81% [慢 19%] | 90% [慢 10%] | 1235 | 31.7% |
| B=16 S=2048 | 456.0 | 364.6 | 406.3 | 80% [慢 20%] | 89% [慢 11%] | 1206 | 30.9% |
| B=1 S=4096 | 94.0 | 74.6 | 83.0 | 79% [慢 21%] | 88% [慢 12%] | 1462 | 37.5% |
| B=4 S=4096 | 373.4 | 290.8 | 328.8 | 78% [慢 22%] | 88% [慢 12%] | 1472 | 37.8% |
| B=8 S=4096 | 767.2 | 594.4 | 665.4 | 77% [慢 23%] | 87% [慢 13%] | 1433 | 36.7% |
| B=1 S=8192 | 331.7 | 262.4 | 293.8 | 79% [慢 21%] | 89% [慢 11%] | 1657 | 42.5% |
| B=2 S=8192 | 680.3 | 525.3 | 588.5 | 77% [慢 23%] | 87% [慢 13%] | 1616 | 41.4% |
| B=4 S=8192 | 1364 | 1064 | 1192 | 78% [慢 22%] | 87% [慢 13%] | 1612 | 41.3% |
| B=1 S=16384 | 1250 | 982.2 | 1119 | 79% [慢 21%] | 90% [慢 10%] | 1760 | 45.1% |
| B=2 S=16384 | 2588 | 1985 | 2252 | 77% [慢 23%] | 87% [慢 13%] | 1699 | 43.6% |
| B=1 S=32768 | 4925 | 3797 | 4359 | 77% [慢 23%] | 89% [慢 11%] | 1786 | 45.8% |

图例:每行 = 一个形状;`B=1 S=1024` = 批大小 B 为 1 条序列、每条序列长 S 为 1024 个 token(整条 prompt 一次处理),HQ=32、HKV=4、D=128 固定;三列耗时是**单次调用这个 attention 算子**的 GPU 时间(随机输入,不含模型其他层,不是整个模型 prefill 的耗时);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;有效算力 = 因果 attention 的 FLOP 数 ÷ 耗时;最后一列是它占本机实测 MFMA 上限的比例。

### 3.4 Attention · `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale)

**算子是什么:**`attention_with_kvcache_prefill_fp8`(同一个注册算子,换 `quant_type`):K 按 token 量化,即每个 token、每个 head 有自己的 K scale(存放在 `kscale` 里),V 按 head 量化。比 per-tensor 多读一份 scale、多一次乘法,精度更高。

对比:AITER/FlyDSL **没有 per-token-K 的 prefill**;下表对的是它们的 per-tensor 实现,只能当类比(本身多一次 per-token scale 读取与乘法),**不是同约定**。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER | 15 | 58% [慢 42%] | 87% [慢 13%] / 55% [慢 45%] / 52% [慢 48%] (n=15) |
| FlyDSL | 15 | 62% [慢 38%] | 85% [慢 15%] / 62% [慢 38%] / 57% [慢 43%] (n=15) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline(计算受限,实测 3900 TFLOPS):TFLOPS 中位 1020、最高 1247;占峰值 26% / 32% (15/15 行有效)。

| 形状(B=批大小, S=序列长度) | hpc-ops 耗时 µs | AITER 耗时 µs | FlyDSL 耗时 µs | 对 AITER 的相对性能 X | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | 占本机实测 3900 TFLOPS 上限 |
|---|---|---|---|---|---|---|---|
| B=1 S=1024 | 31.9 | 27.8 | 18.2 | 87% [慢 13%] | 57% [慢 43%] | 269 | 6.9% |
| B=8 S=1024 | 114.3 | 62.4 | 67.7 | 55% [慢 45%] | 59% [慢 41%] | 601 | 15.4% |
| B=32 S=1024 | 452.9 | 252.0 | 274.7 | 56% [慢 44%] | 61% [慢 39%] | 607 | 15.6% |
| B=1 S=2048 | 54.2 | 40.1 | 46.3 | 74% [慢 26%] | 85% [慢 15%] | 634 | 16.3% |
| B=4 S=2048 | 162.1 | 90.4 | 99.6 | 56% [慢 44%] | 61% [慢 39%] | 848 | 21.7% |
| B=16 S=2048 | 654.6 | 364.6 | 406.3 | 56% [慢 44%] | 62% [慢 38%] | 840 | 21.5% |
| B=1 S=4096 | 144.7 | 74.6 | 83.0 | 52% [慢 48%] | 57% [慢 43%] | 950 | 24.4% |
| B=4 S=4096 | 527.5 | 290.8 | 328.8 | 55% [慢 45%] | 62% [慢 38%] | 1042 | 26.7% |
| B=8 S=4096 | 1078 | 594.4 | 665.4 | 55% [慢 45%] | 62% [慢 38%] | 1020 | 26.2% |
| B=1 S=8192 | 482.9 | 262.4 | 293.8 | 54% [慢 46%] | 61% [慢 39%] | 1138 | 29.2% |
| B=2 S=8192 | 958.7 | 525.3 | 588.5 | 55% [慢 45%] | 61% [慢 39%] | 1147 | 29.4% |
| B=4 S=8192 | 1912 | 1064 | 1192 | 56% [慢 44%] | 62% [慢 38%] | 1150 | 29.5% |
| B=1 S=16384 | 1809 | 982.2 | 1119 | 54% [慢 46%] | 62% [慢 38%] | 1215 | 31.2% |
| B=2 S=16384 | 3634 | 1985 | 2252 | 55% [慢 45%] | 62% [慢 38%] | 1210 | 31.0% |
| B=1 S=32768 | 7054 | 3797 | 4359 | 54% [慢 46%] | 62% [慢 38%] | 1247 | 32.0% |

图例:每行 = 一个形状;`B=1 S=1024` = 批大小 B 为 1 条序列、每条序列长 S 为 1024 个 token(整条 prompt 一次处理),HQ=32、HKV=4、D=128 固定;三列耗时是**单次调用这个 attention 算子**的 GPU 时间(随机输入,不含模型其他层,不是整个模型 prefill 的耗时);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;有效算力 = 因果 attention 的 FLOP 数 ÷ 耗时;最后一列是它占本机实测 MFMA 上限的比例。

### 3.5 Attention · `attention_with_kvcache_blocksparse_prefill_fp8`(fp8,prefill 阶段,块稀疏)

**算子是什么:**`attention_with_kvcache_blocksparse_prefill_fp8`:fp8 prefill attention 加一个块掩码 `block_mask`(每个 (请求, head, Q 块, KV 块) 一个 0/1):只计算被标记的 KV 块,其余跳过,用来在长 prompt 上做稀疏 attention 以减少计算;不传掩码时等同稠密 fp8 prefill。STEM(§12)输出的是同形状约定的块级 0/1 掩码,两者是否直接配套,代码里没有明说。

无对应:AITER/FlyDSL 没有同一 128×128 块掩码约定的算子(掩码与量化约定不同),只给 roofline。B=1、128×128 块掩码、随机保留概率 keep(对角块恒保留);有效 TFLOPS 只计算活跃块;`dense` = 同一 kernel 族不加掩码(keep=1.0 时相当于 fp8 稠密 prefill)。

| S(序列长度,B=1) | keep(随机保留的块比例) | 活跃因果块占比 | hpc-ops 耗时 µs | 同一 kernel 不加掩码(keep=1)耗时 µs | 相对稠密 kernel 的性能(稠密耗时 ÷ 本行耗时 × 100) | 有效算力 TFLOPS(只计活跃块) | 占本机实测 fp8 上限 |
|---|---|---|---|---|---|---|---|
| 8192 | 1.0 | 1.000 | 359.3 | 331.7 | 92% [慢 8%] | 1530 | 39.2% |
| 8192 | 0.5 | 0.514 | 205.1 | 331.7 | 162% [快 62%] | 1356 | 34.8% |
| 8192 | 0.25 | 0.273 | 127.5 | 331.7 | 260% [快 160%] | 1126 | 28.9% |
| 8192 | 0.1 | 0.127 | 81.5 | 331.7 | 407% [快 307%] | 764 | 19.6% |
| 16384 | 1.0 | 1.000 | 1353 | 1250 | 92% [慢 8%] | 1625 | 41.7% |
| 16384 | 0.5 | 0.508 | 729.5 | 1250 | 171% [快 71%] | 1519 | 38.9% |
| 16384 | 0.25 | 0.261 | 410.5 | 1250 | 304% [快 204%] | 1369 | 35.1% |
| 16384 | 0.1 | 0.114 | 218.0 | 1250 | 573% [快 473%] | 1078 | 27.6% |
| 32768 | 1.0 | 1.000 | 5455 | 4955 | 91% [慢 9%] | 1612 | 41.3% |
| 32768 | 0.5 | 0.504 | 2836 | 4955 | 175% [快 75%] | 1557 | 39.9% |
| 32768 | 0.25 | 0.256 | 1509 | 4955 | 328% [快 228%] | 1474 | 37.8% |
| 32768 | 0.1 | 0.107 | 717.5 | 4955 | 691% [快 591%] | 1271 | 32.6% |

图例:每行 = 序列长度 S(B=1,单条序列)与保留概率 keep 的一个组合;耗时是**单次调用这个块稀疏 attention 算子**的 GPU 时间(µs,越小越好);第 6 列不是对 AITER/FlyDSL 的相对性能,而是对同一 hpc-ops kernel 不加掩码时的性能(>100% = 稀疏比稠密快)。

roofline:占 fp8 峰值 36% / 42% (12/12 行有效);keep=1 时已接近稠密 fp8 prefill attention 算子(约低 8%–11%);keep 越低,每个 program 的固定开销(加载 Q、写 O、调度,8K 约 47 µs、32K 约 200 µs)占比越高,仍低于稠密。

### 3.6 Attention · `attention_decode_bf16`(bf16,decode 阶段)

**算子是什么:**`attention_decode_bf16`:decode 阶段(自回归生成)的 attention。每个请求这一步只有 1+mtp 个新 query token(mtp = 本步一起验证的草稿 token 数,投机解码;mtp=0 即普通 decode),要对该请求缓存的全部 ctx 个历史 K/V(paged KV cache)做 attention。输入 q `[num_batch·(mtp+1), HQ, D]`、paged kcache/vcache、`block_ids`、`num_seq_kvcache`,输出与 q 同形状。Q 很短、K/V 很长,算术强度低,耗时基本由读 KV cache 的带宽决定(访存受限)。

对比:AITER `aiter.pa_fwd_asm`(汇编)与 `paged_attn.PagedAttention.forward_decode`(HIP),取每个形状更快者为"最快 AITER";FlyDSL 没有 bf16 decode。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| 最快 AITER(asm / HIP 取优) | 60 | 92% [慢 8%] | 111% [快 11%] / 95% [慢 5%] / 66% [慢 34%] (n=60) |
| AITER 汇编 `pa_fwd_asm` | 60 | 144% [快 44%] | 1283% [快 1183%] / 102% [快 2%] / 71% [慢 29%] (n=60) |
| AITER HIP `forward_decode` | 60 | 104% [快 4%] | 132% [快 32%] / 106% [快 6%] / 66% [慢 34%] (n=60) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline(访存受限,KV 带宽对 5.8 TB/s):80% / 106% (60/60 行有效);0 个形状 <10 µs 属延迟受限,不计入百分比。

| mtp(每请求一步多验几个草稿 token) | B(并发请求数) | ctx 个数 | 对最快 AITER 的相对性能:几何平均 | 对最快 AITER 的相对性能:最差 | 对 FlyDSL 的相对性能:几何平均 | 对 FlyDSL 的相对性能:最差 | KV 读带宽占 5.8 TB/s 的比例:中位 / 最高 | hpc-ops 单次耗时范围 µs |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 5 | 82% [慢 18%] | 79% [慢 21%] | - | - | 22% / 51% | 10–23 |
| 0 | 8 | 5 | 96% [慢 4%] | 92% [慢 8%] | - | - | 72% / 84% | 13–110 |
| 0 | 32 | 5 | 103% [快 3%] | 92% [慢 8%] | - | - | 86% / 94% | 32–392 |
| 0 | 64 | 5 | 96% [慢 4%] | 92% [慢 8%] | - | - | 93% / 100% | 55–739 |
| 0 | 128 | 5 | 102% [快 2%] | 99% [慢 1%] | - | - | 100% / 106% | 100–1397 |
| 0 | 256 | 5 | 99% [慢 1%] | 95% [慢 5%] | - | - | 101% / 104% | 199–2854 |
| 2 | 1 | 5 | 75% [慢 25%] | 66% [慢 34%] | - | - | 16% / 36% | 13–32 |
| 2 | 8 | 5 | 99% [慢 1%] | 90% [慢 10%] | - | - | 60% / 79% | 17–117 |
| 2 | 32 | 5 | 101% [快 1%] | 86% [慢 14%] | - | - | 80% / 90% | 38–409 |
| 2 | 64 | 5 | 84% [慢 16%] | 73% [慢 27%] | - | - | 80% / 89% | 68–1015 |
| 2 | 128 | 5 | 87% [慢 13%] | 74% [慢 26%] | - | - | 84% / 94% | 110–1940 |
| 2 | 256 | 5 | 81% [慢 19%] | 71% [慢 29%] | - | - | 76% / 91% | 209–3914 |

图例:每行汇总一组形状:mtp=0 即每个请求一步只算 1 个 query token,mtp=2 即 3 个(1 个正常 token + 2 个草稿 token);B = 同时解码的请求数;ctx = 每个请求已缓存的 KV 长度(token 数,2048–32768),'ctx 个数'是这一行汇总了几个不同的 ctx;耗时是**单次调用这个 attention decode 算子**(不是整步解码);最后两列为 KV 带宽占实测 HBM 读上限的比例和这些 ctx 上耗时的最小–最大;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

最差 3 个(形状 相对性能):mtp=2 B=1 ctx=16384 66% [慢 34%];mtp=2 B=1 ctx=8192 70% [慢 30%];mtp=2 B=256 ctx=32768 71% [慢 29%]。最好 3 个:mtp=2 B=8 ctx=32768 111% [快 11%];mtp=2 B=32 ctx=32768 111% [快 11%];mtp=2 B=32 ctx=16384 110% [快 10%]。(相对性能都是对最快 AITER 的 X)

### 3.7 Attention · `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale,KPERTENSOR)

**算子是什么:**`attention_decode_fp8`:与 bf16 decode 相同的计算,但 KV cache 以 fp8(e4m3)存储(读的字节减半),并带 scale;代码文档给的公式是 softmax(Q·Kᵀ·qscale·kscale/√D)·V·vscale,输出 bf16。本变体 K 只有一个 per-tensor scale。

对比:AITER `pa_fwd_asm`(fp8)/ `forward_decode`(fp8,HIP);FlyDSL `kernels.attention.pa_decode_fp8.pa_decode_ps_launch`。注意 AITER HIP fp8 的数值误差更大(相对误差约 0.13,其余约 0.027),其时间对应较低精度。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| 最快 AITER(asm / HIP 取优) | 60 | 94% [慢 6%] | 139% [快 39%] / 94% [慢 6%] / 60% [慢 40%] (n=60) |
| AITER 汇编 `pa_fwd_asm` | 60 | 138% [快 38%] | 1060% [快 960%] / 100% [持平] / 60% [慢 40%] (n=60) |
| AITER HIP `forward_decode` | 60 | 120% [快 20%] | 159% [快 59%] / 125% [快 25%] / 66% [慢 34%] (n=60) |
| FlyDSL | 60 | 97% [慢 3%] | 190% [快 90%] / 95% [慢 5%] / 67% [慢 33%] (n=60) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline(访存受限,KV 带宽对 5.8 TB/s):74% / 98% (58/60 行有效);含无效行的中位 73%(含延迟受限/小工作集行,仅供参考);2 个形状 <10 µs 属延迟受限,不计入百分比。

| mtp(每请求一步多验几个草稿 token) | B(并发请求数) | ctx 个数 | 对最快 AITER 的相对性能:几何平均 | 对最快 AITER 的相对性能:最差 | 对 FlyDSL 的相对性能:几何平均 | 对 FlyDSL 的相对性能:最差 | KV 读带宽占 5.8 TB/s 的比例:中位 / 最高 | hpc-ops 单次耗时范围 µs |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 5 | 87% [慢 13%] | 78% [慢 22%] | 150% [快 50%] | 111% [快 11%] | 19% / 32% | 9–18 |
| 0 | 8 | 5 | 114% [快 14%] | 99% [慢 1%] | 108% [快 8%] | 97% [慢 3%] | 60% / 76% | 11–61 |
| 0 | 32 | 5 | 103% [快 3%] | 91% [慢 9%] | 99% [慢 1%] | 95% [慢 5%] | 77% / 89% | 19–209 |
| 0 | 64 | 5 | 92% [慢 8%] | 86% [慢 14%] | 95% [慢 5%] | 91% [慢 9%] | 84% / 91% | 31–407 |
| 0 | 128 | 5 | 100% [持平] | 97% [慢 3%] | 99% [慢 1%] | 98% [慢 2%] | 94% / 98% | 56–759 |
| 0 | 256 | 5 | 97% [慢 3%] | 94% [慢 6%] | 95% [慢 5%] | 94% [慢 6%] | 91% / 96% | 111–1539 |
| 2 | 1 | 5 | 81% [慢 19%] | 66% [慢 34%] | 112% [快 12%] | 97% [慢 3%] | 9% / 21% | 11–28 |
| 2 | 8 | 5 | 106% [快 6%] | 84% [慢 16%] | 82% [慢 18%] | 71% [慢 29%] | 35% / 63% | 14–73 |
| 2 | 32 | 5 | 104% [快 4%] | 78% [慢 22%] | 79% [慢 21%] | 71% [慢 29%] | 62% / 75% | 32–247 |
| 2 | 64 | 5 | 76% [慢 24%] | 60% [慢 40%] | 80% [慢 20%] | 67% [慢 33%] | 69% / 77% | 51–481 |
| 2 | 128 | 5 | 85% [慢 15%] | 85% [慢 15%] | 88% [慢 12%] | 87% [慢 13%] | 75% / 82% | 71–903 |
| 2 | 256 | 5 | 91% [慢 9%] | 88% [慢 12%] | 93% [慢 7%] | 92% [慢 8%] | 82% / 89% | 136–1666 |

图例:每行汇总一组形状:mtp=0 即每个请求一步只算 1 个 query token,mtp=2 即 3 个(1 个正常 token + 2 个草稿 token);B = 同时解码的请求数;ctx = 每个请求已缓存的 KV 长度(token 数,2048–32768),'ctx 个数'是这一行汇总了几个不同的 ctx;耗时是**单次调用这个 attention decode 算子**(不是整步解码);最后两列为 KV 带宽占实测 HBM 读上限的比例和这些 ctx 上耗时的最小–最大;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

最差 3 个(形状 相对性能):mtp=2 B=64 ctx=2048 60% [慢 40%];mtp=2 B=1 ctx=16384 66% [慢 34%];mtp=2 B=1 ctx=32768 75% [慢 25%]。最好 3 个:mtp=2 B=8 ctx=32768 139% [快 39%];mtp=2 B=32 ctx=32768 129% [快 29%];mtp=0 B=8 ctx=16384 127% [快 27%]。(相对性能都是对最快 AITER 的 X)

### 3.8 Attention · `attention_decode_fp8`(fp8,decode 阶段,K per-token scale,KPERTOKEN)

**算子是什么:**`attention_decode_fp8`(同一个注册算子,K 按 token 量化):每个 token 有自己的 K scale,scale 与数据一起存放在 kcache 里(所以要多读一份 scale);其余同 fp8 per-tensor decode。

对比:FlyDSL `pa_decode_ps_launch(per_token_kv=True)` 为同约定;AITER 没有 per-token-K decode,表中"AITER"行是它的 per-tensor fp8 kernel(类比,**不同约定**:我们多读 per-token scale)。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| 最快 AITER(asm / HIP 取优) | 60 | 84% [慢 16%] | 119% [快 19%] / 84% [慢 16%] / 58% [慢 42%] (n=60) |
| AITER 汇编 `pa_fwd_asm` | 60 | 123% [快 23%] | 972% [快 872%] / 95% [慢 5%] / 58% [慢 42%] (n=60) |
| AITER HIP `forward_decode` | 60 | 107% [快 7%] | 140% [快 40%] / 114% [快 14%] / 58% [慢 42%] (n=60) |
| FlyDSL | 60 | 90% [慢 10%] | 160% [快 60%] / 88% [慢 12%] / 73% [慢 27%] (n=60) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline(访存受限,KV 带宽对 5.8 TB/s):60% / 95% (59/60 行有效);含无效行的中位 60%(含延迟受限/小工作集行,仅供参考);1 个形状 <10 µs 属延迟受限,不计入百分比。

| mtp(每请求一步多验几个草稿 token) | B(并发请求数) | ctx 个数 | 对最快 AITER 的相对性能:几何平均 | 对最快 AITER 的相对性能:最差 | 对 FlyDSL 的相对性能:几何平均 | 对 FlyDSL 的相对性能:最差 | KV 读带宽占 5.8 TB/s 的比例:中位 / 最高 | hpc-ops 单次耗时范围 µs |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 5 | 76% [慢 24%] | 67% [慢 33%] | 129% [快 29%] | 97% [慢 3%] | 14% / 28% | 10–20 |
| 0 | 8 | 5 | 103% [快 3%] | 86% [慢 14%] | 97% [慢 3%] | 89% [慢 11%] | 53% / 73% | 12–64 |
| 0 | 32 | 5 | 95% [慢 5%] | 81% [慢 19%] | 90% [慢 10%] | 86% [慢 14%] | 73% / 84% | 21–220 |
| 0 | 64 | 5 | 86% [慢 14%] | 76% [慢 24%] | 87% [慢 13%] | 83% [慢 17%] | 78% / 88% | 35–421 |
| 0 | 128 | 5 | 93% [慢 7%] | 89% [慢 11%] | 89% [慢 11%] | 88% [慢 12%] | 84% / 92% | 60–807 |
| 0 | 256 | 5 | 95% [慢 5%] | 91% [慢 9%] | 91% [慢 9%] | 90% [慢 10%] | 90% / 95% | 116–1566 |
| 2 | 1 | 5 | 70% [慢 30%] | 58% [慢 42%] | 99% [慢 1%] | 82% [慢 18%] | 7% / 19% | 14–31 |
| 2 | 8 | 5 | 100% [持平] | 84% [慢 16%] | 84% [慢 16%] | 76% [慢 24%] | 37% / 54% | 17–86 |
| 2 | 32 | 5 | 92% [慢 8%] | 80% [慢 20%] | 79% [慢 21%] | 76% [慢 24%] | 53% / 60% | 31–308 |
| 2 | 64 | 5 | 64% [慢 36%] | 58% [慢 42%] | 77% [慢 23%] | 73% [慢 27%] | 58% / 62% | 53–600 |
| 2 | 128 | 5 | 70% [慢 30%] | 69% [慢 31%] | 82% [慢 18%] | 80% [慢 20%] | 62% / 65% | 84–1137 |
| 2 | 256 | 5 | 72% [慢 28%] | 70% [慢 30%] | 84% [慢 16%] | 82% [慢 18%] | 64% / 68% | 161–2177 |

图例:每行汇总一组形状:mtp=0 即每个请求一步只算 1 个 query token,mtp=2 即 3 个(1 个正常 token + 2 个草稿 token);B = 同时解码的请求数;ctx = 每个请求已缓存的 KV 长度(token 数,2048–32768),'ctx 个数'是这一行汇总了几个不同的 ctx;耗时是**单次调用这个 attention decode 算子**(不是整步解码);最后两列为 KV 带宽占实测 HBM 读上限的比例和这些 ctx 上耗时的最小–最大;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

最差 3 个(形状 相对性能):mtp=2 B=64 ctx=2048 58% [慢 42%];mtp=2 B=1 ctx=16384 58% [慢 42%];mtp=2 B=64 ctx=4096 63% [慢 37%]。最好 3 个:mtp=0 B=8 ctx=32768 119% [快 19%];mtp=2 B=8 ctx=32768 119% [快 19%];mtp=0 B=8 ctx=16384 112% [快 12%]。(相对性能都是对最快 AITER 的 X)

## 4. GEMM 算子(代码 `src/group_gemm/amd/`、`src/gemm/amd/`)

**本节测的是什么:** GEMM = 矩阵乘 y = x·wᵀ,x 是 `[m, k]` 的激活(m 行 = 同时处理的 token 数),w 是 `[n, k]` 的权重,y 是 `[m, n]`。Transformer 每层里的 QKV 投影、输出投影、MLP 以及 MoE 的每个专家都是 GEMM,是 prefill 与 decode 里计算量最大的部分;m 大(prefill)时计算受限,m 小(decode)时被读权重的带宽限制。每一行是**单个 GEMM 算子一次调用**的 GPU 耗时(随机输入),**不是**整层或整个模型的延迟。fp8 GEMM 的输入是 8 位浮点(e4m3)加量化 scale,scale 的粒度(per-tensor / blockwise)见术语表。

roofline 模型(各 benchmark 脚本一致,`gemm_moe/common.py::roofline`):ideal 时间 = max(FLOPs ÷ 峰值, 字节 ÷ 5.8 TB/s),roofline % = ideal ÷ 实测时间;字节 = 权重 + 激活 + 输出(各自脚本的模型)。标 `*` 的百分比属于小工作集(<200 MB 且访存受限)或延迟受限(<10 µs)行,可能被 MALL 抬高或被启动开销支配,不作结论。

### 4.1 GEMM · `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM)

**算子是什么:**`group_gemm_blockwise_fp8` 取 G=1(只有一组),就是一个普通稠密 fp8 GEMM:x `[m, k]`、w `[n, k]` 为 fp8(e4m3),输出 y `[m, n]` 为 bf16;blockwise 量化 = 激活每行每 128 个 K 元素一个 fp32 scale、权重每 128×128 块一个 fp32 scale,累加时乘回。表中形状 `4096x7168 m=16` = N×K = 4096×7168、m = 16 行激活。

对比:AITER `gemm_a8w8_blockscale` 的 5 个后端取最快者:CK `gemm_a8w8_blockscale_bpreshuffle`、CK 非预混洗 `gemm_a8w8_blockscale`、汇编 `gemm_a8w8_blockscale_bpreshuffle_asm`、Triton `gemm_a8w8_blockscale_preshuffle`、以及 AITER 封装的 FlyDSL 后端 `gemm_a8w8_blockscale_flydsl`。**注意:**预混洗后端需要离线重排权重(计时里不含重排),我们读原始布局;所以"最快 AITER"常常是预混洗后端,对我们不利。约定相同:fp32 128×128 权重 scale、per-1×128 激活 scale。**冷权重** = 权重多份轮换跨约 1 GiB 以避开缓存;**热权重** = 同一份权重反复使用(缓存常驻)。N×K 取 4096×7168、7168×2048、2048×7168、1536×8192,m∈{1,16,32,64,128,256,1024,4096,8192}。

**冷权重**(n=36)

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| 最快 AITER 后端 | 36 | 119% [快 19%] | 415% [快 315%] / 100% [持平] / 71% [慢 29%] (n=36) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 302 / 2020 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 29% / 52% (27/36 行有效);含无效行的中位 31%(含延迟受限/小工作集行,仅供参考);受限类型 计算 12/访存 24;算术强度 2.0–3099.7 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 按权重形状 N×K | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|
| 4096x7168 | 9 | 123% [快 23%] / 75% [慢 25%] | 35% / 52% (8/9) |
| 7168x2048 | 9 | 90% [慢 10%] / 76% [慢 24%] | 30% / 43% (5/9) |
| 2048x7168 | 9 | 98% [慢 2%] / 74% [慢 26%] | 22% / 49% (7/9) |
| 1536x8192 | 9 | 185% [快 85%] / 71% [慢 29%] | 19% / 42% (7/9) |

图例:N×K = 权重矩阵的输出维×输入维;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

| 按 m 分档 | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|
| 小(≤16) | 8 | 181% [快 81%] / 97% [慢 3%] | 46% / 46% (1/8) |
| 中(17–512) | 16 | 124% [快 24%] / 76% [慢 24%] | 22% / 38% (14/16) |
| 大(≥1024) | 12 | 85% [慢 15%] / 71% [慢 29%] | 40% / 52% (12/12) |

图例:m = 激活行数(同时处理的 token 数),小 ≤16 / 中 17–512 / 大 ≥1024;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

最差 3 个(形状 相对性能):1536x8192 m=8192 71% [慢 29%];2048x7168 m=8192 74% [慢 26%];4096x7168 m=4096 75% [慢 25%]。最好 3 个:1536x8192 m=1 415% [快 315%];1536x8192 m=16 398% [快 298%];1536x8192 m=32 285% [快 185%]。

**热权重**(n=36)

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| 最快 AITER 后端 | 36 | 108% [快 8%] | 297% [快 197%] / 97% [慢 3%] / 67% [慢 33%] (n=36) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 328 / 2044 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 41% / 52% (12/36 行有效);含无效行的中位 36%(含延迟受限/小工作集行,仅供参考);受限类型 计算 12/访存 24;算术强度 2.0–3099.7 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 按权重形状 N×K | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|
| 4096x7168 | 9 | 134% [快 34%] / 74% [慢 26%] | 49% / 52% (3/9) |
| 7168x2048 | 9 | 77% [慢 23%] / 67% [慢 33%] | 43% / 43% (3/9) |
| 2048x7168 | 9 | 93% [慢 7%] / 74% [慢 26%] | 40% / 50% (3/9) |
| 1536x8192 | 9 | 141% [快 41%] / 71% [慢 29%] | 34% / 42% (3/9) |

图例:N×K = 权重矩阵的输出维×输入维;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

| 按 m 分档 | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|
| 小(≤16) | 8 | 140% [快 40%] / 67% [慢 33%] | 不给百分比 |
| 中(17–512) | 16 | 114% [快 14%] / 67% [慢 33%] | 不给百分比 |
| 大(≥1024) | 12 | 84% [慢 16%] / 71% [慢 29%] | 41% / 52% (12/12) |

图例:m = 激活行数(同时处理的 token 数),小 ≤16 / 中 17–512 / 大 ≥1024;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

最差 3 个(形状 相对性能):7168x2048 m=32 67% [慢 33%];7168x2048 m=16 67% [慢 33%];7168x2048 m=1 70% [慢 30%]。最好 3 个:4096x7168 m=1 297% [快 197%];4096x7168 m=16 245% [快 145%];1536x8192 m=64 213% [快 113%]。

### 4.2 GEMM · `group_gemm_pertensor_fp8` / `group_gemm_fp8`(分组 GEMM,per-tensor fp8)

**算子是什么:**分组 GEMM(grouped GEMM)= 把 G 个互相独立的矩阵乘一次 launch 做完:每组 g 有自己的权重 w[g] `[N, K]` 和自己的 token 数(`seqlens`),x `[total_seq, K]` 按组连续排列,输出 `[total_seq, N]` 为 bf16。MoE 里一个专家 = 一组,`m/grp` = 路由到该专家的 token 数。本变体 per-tensor:每组一个 fp8 scale(`y_scale`);`group_gemm_fp8` 是同一算子的旧入口名。

对比:FlyDSL `kernels.moe.moe_gemm_2stage` 的 stage1 / stage2(+reduce)(G=32 个专家、N×K=4096×7168 与 7168×2048,m/组=8–4096)。**不是严格 apples-to-apples:**FlyDSL 的 stage 同时做 gather / SiLU / reduce,而我们这里只测裸分组 GEMM;AITER 没有对应的分组 GEMM,故不比 AITER。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| FlyDSL | 10 | 134% [快 34%] | 164% [快 64%] / 149% [快 49%] / 99% [慢 1%] (n=10) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 1588 / 2443 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 65% / 102% (10/10 行有效);受限类型 计算 4/访存 6;算术强度 15.9–2606.5 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 形状 | hpc-ops 耗时 µs | FlyDSL 耗时 µs | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | roofline 利用率 | 受限类型 | 算术强度 AI(FLOP/B) | 标注 |
|---|---|---|---|---|---|---|---|---|
| G=32 stage1 4096x7168 m/grp=8 | 159.9 | 178.6 | 112% [快 12%] | 94 | 102% | 访存 | 15.9 | T=32 |
| G=32 stage1 4096x7168 m/grp=64 | 197.1 | 210.3 | 107% [快 7%] | 610 | 85% | 访存 | 123.9 | T=256 |
| G=32 stage1 4096x7168 m/grp=256 | 270.2 | 406.2 | 150% [快 50%] | 1780 | 68% | 访存 | 451.5 | T=1024 |
| G=32 stage1 4096x7168 m/grp=1024 | 823.4 | 1339 | 163% [快 63%] | 2337 | 60% | 计算 | 1333.6 | T=4096 |
| G=32 stage1 4096x7168 m/grp=4096 | 3151 | 5049 | 160% [快 60%] | 2443 | 63% | 计算 | 2606.5 | T=16384 |
| G=32 stage2 7168x2048 m/grp=8 | 86.3 | 85.2 | 99% [慢 1%] | 87 | 95% | 访存 | 15.9 | T=32 |
| G=32 stage2 7168x2048 m/grp=64 | 106.8 | 110.7 | 104% [快 4%] | 563 | 81% | 访存 | 119.5 | T=256 |
| G=32 stage2 7168x2048 m/grp=256 | 172.4 | 254.9 | 148% [快 48%] | 1395 | 60% | 访存 | 398.2 | T=1024 |
| G=32 stage2 7168x2048 m/grp=1024 | 513.1 | 839.2 | 164% [快 64%] | 1875 | 48% | 计算 | 955.7 | T=4096 |
| G=32 stage2 7168x2048 m/grp=4096 | 1983 | 3152 | 159% [快 59%] | 1941 | 50% | 计算 | 1470.4 | T=16384 |

图例:形状 `G=32 stage1 4096x7168 m/grp=8` = G=32 个专家(组)、MoE 的第 1 个 GEMM(stage1:gate_up 投影,stage2:down 投影)、权重 N×K=4096×7168、每组 8 个 token;耗时是单次调用这个算子的 GPU 时间(µs);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);受限类型 = 按算术强度判断该形状是计算受限还是访存受限(§0);标注列说明口径或小工作集/延迟受限。

### 4.3 GEMM · `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8)

**算子是什么:**分组 GEMM(grouped GEMM)= 把 G 个互相独立的矩阵乘一次 launch 做完:每组 g 有自己的权重 w[g] `[N, K]` 和自己的 token 数(`seqlens`),x `[total_seq, K]` 按组连续排列,输出 `[total_seq, N]` 为 bf16。MoE 里一个专家 = 一组,`m/grp` = 路由到该专家的 token 数。本变体 blockwise:激活每 128 个 K 元素、权重每 128×128 块一个 fp32 scale(`x_scale`/`w_scale`)。

对比:FlyDSL `kernels.moe.moe_gemm_2stage` 的 stage1 / stage2(+reduce)(G=32 个专家、N×K=4096×7168 与 7168×2048,m/组=8–4096)。**不是严格 apples-to-apples:**FlyDSL 的 stage 同时做 gather / SiLU / reduce,而我们这里只测裸分组 GEMM;AITER 没有对应的分组 GEMM,故不比 AITER。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| FlyDSL | 10 | 121% [快 21%] | 143% [快 43%] / 130% [快 30%] / 95% [慢 5%] (n=10) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 1449 / 1920 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 59% / 97% (10/10 行有效);受限类型 计算 4/访存 6;算术强度 15.9–2606.5 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 形状 | hpc-ops 耗时 µs | FlyDSL 耗时 µs | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | roofline 利用率 | 受限类型 | 算术强度 AI(FLOP/B) | 标注 |
|---|---|---|---|---|---|---|---|---|
| G=32 stage1 4096x7168 m/grp=8 | 167.6 | 178.6 | 107% [快 7%] | 90 | 97% | 访存 | 15.9 | T=32 |
| G=32 stage1 4096x7168 m/grp=64 | 201.9 | 210.3 | 104% [快 4%] | 596 | 83% | 访存 | 123.9 | T=256 |
| G=32 stage1 4096x7168 m/grp=256 | 303.7 | 406.2 | 134% [快 34%] | 1584 | 60% | 访存 | 451.5 | T=1024 |
| G=32 stage1 4096x7168 m/grp=1024 | 1002 | 1339 | 134% [快 34%] | 1920 | 49% | 计算 | 1333.6 | T=4096 |
| G=32 stage1 4096x7168 m/grp=4096 | 4025 | 5049 | 125% [快 25%] | 1912 | 49% | 计算 | 2606.5 | T=16384 |
| G=32 stage2 7168x2048 m/grp=8 | 89.4 | 85.2 | 95% [慢 5%] | 84 | 91% | 访存 | 15.9 | T=32 |
| G=32 stage2 7168x2048 m/grp=64 | 106.9 | 110.7 | 104% [快 4%] | 563 | 81% | 访存 | 119.5 | T=256 |
| G=32 stage2 7168x2048 m/grp=256 | 183.2 | 254.9 | 139% [快 39%] | 1313 | 57% | 访存 | 398.2 | T=1024 |
| G=32 stage2 7168x2048 m/grp=1024 | 588.0 | 839.2 | 143% [快 43%] | 1636 | 42% | 计算 | 955.7 | T=4096 |
| G=32 stage2 7168x2048 m/grp=4096 | 2309 | 3152 | 137% [快 37%] | 1667 | 43% | 计算 | 1470.4 | T=16384 |

图例:形状 `G=32 stage1 4096x7168 m/grp=8` = G=32 个专家(组)、MoE 的第 1 个 GEMM(stage1:gate_up 投影,stage2:down 投影)、权重 N×K=4096×7168、每组 8 个 token;耗时是单次调用这个算子的 GPU 时间(µs);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);受限类型 = 按算术强度判断该形状是计算受限还是访存受限(§0);标注列说明口径或小工作集/延迟受限。

### 4.4 分组 GEMM 扫描(仅 roofline,无对应)— `group_gemm_pertensor_fp8`、`group_gemm_blockwise_fp8`、`group_gemm_fp8`(旧入口)

**算子是什么:**与 §4.2 / §4.3 同一批分组 GEMM 算子(`group_gemm_pertensor_fp8`、`group_gemm_blockwise_fp8`,以及旧入口 `group_gemm_fp8`),换三组 (G, N, K) 扫描每组 token 数 `m/grp`;三种形状 G=8 N4096 K7168 / G=32 N2048 K7168 / G=64 N7168 K2048(G = 组数,N、K = 每组权重的输出/输入维),m/组=8–2048。无 AITER/FlyDSL 的同约定分组 GEMM,只给 roofline(没有相对性能)。

**per-tensor**(n=15):roofline:achieved 875 / 2460 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 67% / 102% (15/15 行有效);受限类型 计算 5/访存 10;算术强度 15.9–1977.4 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 按 (G, N×K) 形状 | 形状数 n | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|
| G=8 4096x7168 | 5 | 63% / 84% (5/5) |
| G=32 2048x7168 | 5 | 68% / 102% (5/5) |
| G=64 7168x2048 | 5 | 67% / 98% (5/5) |

图例:每行 = 一组 (G, N×K),其下的 n 个形状是不同的每组 token 数 m/grp;每行把上面形状表里属于该组的 n 个形状合并统计;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

**blockwise**(n=15):roofline:achieved 866 / 1981 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 62% / 98% (15/15 行有效);受限类型 计算 5/访存 10;算术强度 15.9–1977.4 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 按 (G, N×K) 形状 | 形状数 n | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|
| G=8 4096x7168 | 5 | 62% / 87% (5/5) |
| G=32 2048x7168 | 5 | 77% / 98% (5/5) |
| G=64 7168x2048 | 5 | 58% / 94% (5/5) |

图例:每行 = 一组 (G, N×K),其下的 n 个形状是不同的每组 token 数 m/grp;每行把上面形状表里属于该组的 n 个形状合并统计;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

**旧入口 `group_gemm_fp8`**(n=15):roofline:achieved 875 / 2459 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 67% / 102% (15/15 行有效);受限类型 计算 5/访存 10;算术强度 15.9–1977.4 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 按 (G, N×K) 形状 | 形状数 n | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|
| G=8 4096x7168 | 5 | 63% / 84% (5/5) |
| G=32 2048x7168 | 5 | 68% / 102% (5/5) |
| G=64 7168x2048 | 5 | 67% / 98% (5/5) |

图例:每行 = 一组 (G, N×K),其下的 n 个形状是不同的每组 token 数 m/grp;每行把上面形状表里属于该组的 n 个形状合并统计;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

### 4.5 GEMM · `gemm_bf16xfp32`(两次 bf16 GEMM 得到 fp32 级精度)

**算子是什么:**`gemm_bf16xfp32` 用两次 bf16 GEMM 近似一个 fp32 权重的 GEMM:y = x·(w_high + scale·w_low)ᵀ,x `[m, k]` bf16,w_high、w_low `[n, k]` bf16(w_high = fp32 权重舍入到 bf16,w_low = 舍入残差按 scale 放大后再取 bf16),输出 fp32 或 bf16。本文把它称为路由 GEMM(n=192、2048 的窄输出投影,需要 fp32 级精度);这一用途来自报告原有表述,代码文档只说它是 fp32 精度的 GEMM。形状 `n=192 K=4096 m=16` = 输出维 n、输入维 K、m 行激活。

对比:AITER `tuned_gemm.gemm_a16w16`、FlyDSL `kernels.gemm.gemm_a16w16_gfx950`(fp32 输出)。**不同口径:**我们用两次 bf16 GEMM(w_high + w_low)得到 fp32 级精度,参考只做一次 GEMM(权重被舍入到 bf16)。下表"对 AITER / FlyDSL 的相对性能 X"两列是对**单次**参考调用(对我们不利);"对 2× 参考"把参考时间乘 2 作等精度类比(推断,不是实测的同精度 kernel)。n∈{192,2048},K=4096。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER(单次) | 14 | 74% [慢 26%] | 146% [快 46%] / 71% [慢 29%] / 36% [慢 64%] (n=14) |
| FlyDSL(单次) | 14 | 75% [慢 25%] | 100% [持平] / 78% [慢 22%] / 50% [慢 50%] (n=14) |
| AITER ×2(类比) | 14 | 148% [快 48%] | 292% [快 192%] / 143% [快 43%] / 72% [慢 28%] (n=14) |
| FlyDSL ×2(类比) | 14 | 150% [快 50%] | 200% [快 100%] / 156% [快 56%] / 99% [慢 1%] (n=14) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 220 / 1097 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 47% / 60% (5/14 行有效);含无效行的中位 36%(含延迟受限/小工作集行,仅供参考);受限类型 计算 5/访存 9;算术强度 1.0–1927.5 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 形状 | hpc-ops 耗时 µs | AITER 耗时 µs (后端) | FlyDSL 耗时 µs | 对 AITER 的相对性能 X | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | roofline 利用率 | 受限类型 | 算术强度 AI(FLOP/B) | 标注 |
|---|---|---|---|---|---|---|---|---|---|---|
| n=192 K=4096 m=1 | 5.1 | 3.1 | 4.8 | 61% [慢 39%] | 95% [慢 5%] | 1 | 11%* | 访存 | 1.0 | 延迟受限 |
| n=192 K=4096 m=16 | 5.4 | 7.8 | 5.0 | 146% [快 46%] | 94% [慢 6%] | 9 | 11%* | 访存 | 15.3 | 延迟受限 |
| n=192 K=4096 m=64 | 6.0 | 7.6 | 6.0 | 127% [快 27%] | 100% [持平] | 33 | 11%* | 访存 | 54.1 | 延迟受限 |
| n=192 K=4096 m=256 | 8.0 | 7.6 | 6.6 | 94% [慢 6%] | 82% [慢 18%] | 100 | 12%* | 访存 | 148.0 | 延迟受限 |
| n=192 K=4096 m=1024 | 11.9 | 10.0 | 10.9 | 84% [慢 16%] | 91% [慢 9%] | 270 | 18%* | 访存 | 261.4 | 小工作集 |
| n=192 K=4096 m=4096 | 25.0 | 18.4 | 19.6 | 74% [慢 26%] | 78% [慢 22%] | 516 | 28% | 计算 | 323.4 |  |
| n=192 K=4096 m=32768 | 119.7 | 69.8 | 82.5 | 58% [慢 42%] | 69% [慢 31%] | 861 | 47% | 计算 | 347.4 |  |
| n=2048 K=4096 m=1 | 9.4 | 11.5 | 6.8 | 122% [快 22%] | 73% [慢 27%] | 4 | 61%* | 访存 | 1.0 | 延迟受限 |
| n=2048 K=4096 m=16 | 10.0 | 6.3 | 7.4 | 63% [慢 37%] | 74% [慢 26%] | 54 | 58%* | 访存 | 15.9 | 小工作集 |
| n=2048 K=4096 m=64 | 12.6 | 8.7 | 9.8 | 69% [慢 31%] | 78% [慢 22%] | 170 | 47%* | 访存 | 62.1 | 小工作集 |
| n=2048 K=4096 m=256 | 19.4 | 15.1 | 15.2 | 78% [慢 22%] | 78% [慢 22%] | 442 | 33%* | 访存 | 227.6 | 小工作集 |
| n=2048 K=4096 m=1024 | 47.5 | 28.0 | 28.4 | 59% [慢 41%] | 60% [慢 40%] | 724 | 39% | 计算 | 682.7 |  |
| n=2048 K=4096 m=4096 | 125.3 | 57.1 | 66.9 | 46% [慢 54%] | 53% [慢 47%] | 1097 | 60% | 计算 | 1365.3 |  |
| n=2048 K=4096 m=32768 | 1004 | 359.3 | 497.9 | 36% [慢 64%] | 50% [慢 50%] | 1096 | 60% | 计算 | 1927.5 |  |

图例:形状 `n=192 K=4096 m=16` = 权重输出维 n=192、输入维 K=4096、激活 m=16 行;耗时是单次调用这个算子的 GPU 时间(µs);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);受限类型 = 按算术强度判断该形状是计算受限还是访存受限(§0);标注列说明口径或小工作集/延迟受限。

### 4.6 GEMM · `gated_mla_gemm`(GEMM + sigmoid 门控)

**算子是什么:**`gated_mla_gemm` 在一个 kernel 里算 y = atten_output ⊙ sigmoid(x·weightᵀ):x `[m, k]`、weight `[n, k]`、atten_output `[m, n]`、输出 `[m, n]` 全是 bf16(GEMM、sigmoid、逐元素乘融合)。名称里的 MLA 通常指 multi-head latent attention,但代码文档只给了公式、没有说明门控放在模型的哪个位置,也没有解释 'MLA' 的含义(其 CUDA 文档还写着 'SM100 only')。形状 `N=16384 K=6144 m=64` = 输出维 N、输入维 K、m 行激活。

对比:AITER / FlyDSL 的 bf16 GEMM(`gemm_a16w16`)**再加** torch 的 sigmoid×mul(两个库都没有融合版);所以参考是"GEMM + 单独的门控 kernel",我们是融合 kernel。N=16384、K=6144。

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER+门控 | 6 | 90% [慢 10%] | 117% [快 17%] / 87% [慢 13%] / 78% [慢 22%] (n=6) |
| FlyDSL+门控 | 6 | 91% [慢 9%] | 105% [快 5%] / 91% [慢 9%] / 81% [慢 19%] (n=6) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 826 / 1017 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 55% / 80% (6/6 行有效);受限类型 计算 3/访存 3;算术强度 15.9–2234.2 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 形状 | hpc-ops 耗时 µs | AITER 耗时 µs (后端) | FlyDSL 耗时 µs | 对 AITER 的相对性能 X | 对 FlyDSL 的相对性能 X | 有效算力 TFLOPS | roofline 利用率 | 受限类型 | 算术强度 AI(FLOP/B) | 标注 |
|---|---|---|---|---|---|---|---|---|---|---|
| N=16384 K=6144 m=16 | 43.9 | 39.8 | 43.5 | 91% [慢 9%] | 99% [慢 1%] | 73 | 80% | 访存 | 15.9 |  |
| N=16384 K=6144 m=64 | 46.4 | 45.4 | 48.7 | 98% [慢 2%] | 105% [快 5%] | 278 | 77% | 访存 | 62.5 |  |
| N=16384 K=6144 m=256 | 77.8 | 90.7 | 80.0 | 117% [快 17%] | 103% [快 3%] | 662 | 49% | 访存 | 232.9 |  |
| N=16384 K=6144 m=1024 | 208.4 | 173.3 | 173.8 | 83% [慢 17%] | 83% [慢 17%] | 989 | 54% | 计算 | 733.6 |  |
| N=16384 K=6144 m=4096 | 811.0 | 654.0 | 659.5 | 81% [慢 19%] | 81% [慢 19%] | 1017 | 55% | 计算 | 1585.5 |  |
| N=16384 K=6144 m=16384 | 3304 | 2568 | 2661 | 78% [慢 22%] | 81% [慢 19%] | 998 | 54% | 计算 | 2234.2 |  |

图例:形状 `N=16384 K=6144 m=64` = 输出维 N、输入维 K、激活 m=64 行;耗时是单次调用这个算子的 GPU 时间(µs);相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);受限类型 = 按算术强度判断该形状是计算受限还是访存受限(§0);标注列说明口径或小工作集/延迟受限。

### 4.7 GEMM(辅助)· `reformat_x_scale`(blockwise 激活 scale 重排)

**算子是什么:**`reformat_x_scale` 不做乘法,只把 blockwise fp8 激活的 scale 张量转置、按 tile 的 m 补齐并紧凑排列,变成分组 GEMM 期望的布局(代码文档说明它面向 DeepEP 格式的输入;DeepEP 是专家并行的 all-to-all 通信库,这里只指其输入格式)。形状 `G=128 valid/grp=256 pad/grp=512 K=7168` = G 组、每组有效 256 行、补齐到 512 行、K=7168。

访存型小 kernel,AITER/FlyDSL 无对应,只给 roofline。


| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `reformat_x_scale` | 3 | 访存 3 | 2.05 TB/s | 不给百分比(全部 3 行为小工作集/延迟受限;参考:全部行中位 35%,可能被缓存抬高或被启动开销支配) | 3 | 3 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 5. MoE 算子(代码 `src/fuse_moe/amd/`)

**本节测的是什么:** MoE(mixture of experts,混合专家)层用来替换 Transformer 层里的 MLP:路由(router)为每个 token 选出 topk 个专家(本文 topk=8)及其权重,每个被选中的专家各自做一遍 gate_up 投影 → SwiGLU 激活 → down 投影,最后把 topk 个专家的输出按权重加起来。路由本身不在本节的算子里(它的 GEMM 是 §4.5 的 `gemm_bf16xfp32`、选专家是 topk 类算子)。每一行是**单个 MoE 算子一次调用**的 GPU 耗时(随机输入),**不是**整层或整个模型的延迟。E = 专家数,T = 本次调用的 token 数。

**`fuse_moe` 系列是什么:**一次调用做完一个 MoE 层的专家计算:输入 x(fp8,`[T, hidden]`)、`topk_ids` / `topk_scale`(每个 token 选中的专家编号与权重)、E 个专家的 gate_up 权重 `[2·I, H]` 与 down 权重 `[H, I]`;内部依次 gather(按专家把 token 分组)→ stage1(gate_up GEMM + SwiGLU,再量化回 fp8)→ stage2(down GEMM)→ reduce(按 `topk_scale` 加权求和),输出 `[T, hidden]` bf16。H = hidden 维 = 7168,I = intermediate 维 = 2048(本测试固定)。融合 MoE 为 gather → stage1(GEMM+SwiGLU)→ stage2(GEMM+reduce)。形状:E∈{32,128,256},T∈{1,2,4,8,16,32,64,256,1024,4096,16384}(top-8),FP8 权重,"冷权重"计时。**对比口径(不是严格 apples-to-apples):**AITER `fused_moe.fused_moe` 接受 bf16 输入并在内部量化,且 per-tensor 对应 `QuantType.per_Tensor`/`per_Token` 两种取优;blockwise 对应 `per_1x128`;FlyDSL 没有整套融合 MoE,参考值 = FlyDSL stage1 + stage2_reduce 的实测 + 排序、输入量化、stage1 输出量化的实测之和(**估算**,标为"FlyDSL 估算");**E=256 时 FlyDSL 发生访存故障,没有 FlyDSL 行**(E=128 可作代理)。
roofline 模型(`c3_ours_moe.py`):FLOPs = 2·T·topk·3·H·I;字节 = E_touched·3·H·I(FP8 权重)+ T·H + 2·T·H,其中 E_touched = E·(1−(1−topk/E)^T) 是随机路由下被命中专家数的**期望**;因此个别行的 roofline 略超过 100%(模型对被命中专家数的估计误差,或缓存辅助),不是物理上超过上限。

### 5.1 MoE · `fuse_moe` / `fuse_moe_pertensor_fp8`(per-tensor fp8)

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER | 33 | 110% [快 10%] | 152% [快 52%] / 107% [快 7%] / 89% [慢 11%] (n=33) |
| FlyDSL 估算 | 22 | 110% [快 10%] | 143% [快 43%] / 107% [快 7%] / 88% [慢 12%] (n=22) |
| 两者中更快者 | 33 | 107% [快 7%] | 143% [快 43%] / 103% [快 3%] / 88% [慢 12%] (n=33) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 28 / 1918 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 95% / 108% (33/33 行有效);受限类型 计算 4/访存 29;算术强度 2.0–6553.6 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 按专家数 E | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | 对 最快参考 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|---|
| E=32 | 11 | 113% [快 13%] / 89% [慢 11%] | 110% [快 10%] / 89% [慢 11%] | 88% / 96% (11/11) |
| E=128 | 11 | 113% [快 13%] / 91% [慢 9%] | 106% [快 6%] / 88% [慢 12%] | 98% / 108% (11/11) |
| E=256 | 11 | 105% [快 5%] / 94% [慢 6%] | 105% [快 5%] / 94% [慢 6%] | 96% / 107% (11/11) |

图例:E = 专家数;每个 E 下汇总 T = 1…16384 个 token 的 11 个形状;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

| 按 token 数 T 分档 | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | 对 最快参考 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|---|
| T 小(≤16) | 15 | 108% [快 8%] / 89% [慢 11%] | 104% [快 4%] / 89% [慢 11%] | 96% / 108% (15/15) |
| T 中(17–512) | 9 | 104% [快 4%] / 97% [慢 3%] | 100% [持平] / 96% [慢 4%] | 102% / 107% (9/9) |
| T 大(≥1024) | 9 | 122% [快 22%] / 91% [慢 9%] | 119% [快 19%] / 88% [慢 12%] | 47% / 84% (9/9) |

图例:T = 本次调用的 token 数,小 ≤16 / 中 17–512 / 大 ≥1024;每档汇总 E = 32/128/256 的形状;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

最差 3 个(形状 相对性能):E=128 T=1024 88% [慢 12%];E=32 T=4 89% [慢 11%];E=256 T=8 94% [慢 6%]。最好 3 个:E=128 T=16384 143% [快 43%];E=32 T=16384 140% [快 40%];E=32 T=4096 138% [快 38%]。(相对性能都是对 AITER 与 FlyDSL 估算中更快者的 X)

### 5.2 MoE · `fuse_moe_blockwise` / `fuse_moe_blockwise_fp8`(blockwise fp8)

| 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 |
|---|---|---|---|
| AITER | 33 | 105% [快 5%] | 201% [快 101%] / 98% [慢 2%] / 81% [慢 19%] (n=33) |
| FlyDSL 估算 | 22 | 96% [慢 4%] | 111% [快 11%] / 96% [慢 4%] / 73% [慢 27%] (n=22) |
| 两者中更快者 | 33 | 93% [慢 7%] | 174% [快 74%] / 93% [慢 7%] / 73% [慢 27%] (n=33) |

图例:每行 = hpc-ops 算子与一个参考算子的对比;n = 参与统计的形状数(该算子在本节测的、对这个参考有数据的形状个数);几何平均、最好、中位、最差都是这 n 个形状上的相对性能;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

roofline:achieved 28 / 1272 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 89% / 106% (33/33 行有效);受限类型 计算 4/访存 29;算术强度 2.0–6553.6 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 按专家数 E | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | 对 最快参考 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|---|
| E=32 | 11 | 110% [快 10%] / 81% [慢 19%] | 90% [慢 10%] / 81% [慢 19%] | 83% / 98% (11/11) |
| E=128 | 11 | 105% [快 5%] / 86% [慢 14%] | 91% [慢 9%] / 73% [慢 27%] | 91% / 105% (11/11) |
| E=256 | 11 | 100% [持平] / 82% [慢 18%] | 100% [持平] / 82% [慢 18%] | 94% / 106% (11/11) |

图例:E = 专家数;每个 E 下汇总 T = 1…16384 个 token 的 11 个形状;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

| 按 token 数 T 分档 | 形状数 n | 对 AITER 的相对性能:几何平均 / 最差 | 对 最快参考 的相对性能:几何平均 / 最差 | roofline 利用率:中位 / 最高(有效行数/总行数) |
|---|---|---|---|---|
| T 小(≤16) | 15 | 91% [慢 9%] / 81% [慢 19%] | 90% [慢 10%] / 81% [慢 19%] | 91% / 105% (15/15) |
| T 中(17–512) | 9 | 98% [慢 2%] / 84% [慢 16%] | 94% [慢 6%] / 84% [慢 16%] | 99% / 106% (9/9) |
| T 大(≥1024) | 9 | 143% [快 43%] / 96% [慢 4%] | 98% [慢 2%] / 73% [慢 27%] | 32% / 78% (9/9) |

图例:T = 本次调用的 token 数,小 ≤16 / 中 17–512 / 大 ≥1024;每档汇总 E = 32/128/256 的形状;每行把上面形状表里属于该组的 n 个形状合并统计;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**;括号里 a/b = 其中 a 行是有效 roofline 行、共 b 行(无效行的含义见 §0)。

最差 3 个(形状 相对性能):E=128 T=1024 73% [慢 27%];E=32 T=4 81% [慢 19%];E=256 T=16 82% [慢 18%]。最好 3 个:E=256 T=16384 174% [快 74%];E=256 T=4096 114% [快 14%];E=256 T=64 102% [快 2%]。(相对性能都是对 AITER 与 FlyDSL 估算中更快者的 X)

### 5.3 MoE · `fuse_moe_mxfp8`(MXFP8 / 打包 MXFP4 权重)

**算子是什么:**`fuse_moe_mxfp8` 是 §5 `fuse_moe` 的微缩放(microscaling,MX)版本:权重可以是 fp8 或打包的 fp4(两个值一个字节),每 32 个元素共用一个 8 位指数 scale(UE8M0,即只有指数、值为 2 的整数次幂),scale 按 FlashInfer 的 `layout_128x4` 排布;top-k reduce 融合在 down 投影的尾部(bf16 原子加,所以输出逐位不可复现)。

无对应:权重/scale 布局(FlashInfer `layout_128x4`)与 AITER、FlyDSL 的 mxfp 实现不同,无法同输入比较,只给 roofline。E=32。

roofline:achieved 466 / 1074 TFLOPS(中位 / 最高);占对应 MFMA 峰值或带宽峰值 39% / 86% (9/10 行有效);含无效行的中位 39%(含延迟受限/小工作集行,仅供参考);受限类型 计算 4/访存 6;算术强度 1.9–10450.9 FLOP/B(机器平衡点:fp8 672、bf16 317)。

| 形状 | hpc-ops 耗时 µs | 有效算力 TFLOPS | roofline 利用率 | 受限类型 | 算术强度 AI(FLOP/B) | 标注 |
|---|---|---|---|---|---|---|
| fp8 weights E=32 T=1 | 147.4 | 5 | 43% | 访存 | 1.9 | roofline only |
| fp8 weights E=32 T=32 | 289.8 | 78 | 86% | 访存 | 15.5 | roofline only |
| fp8 weights E=32 T=256 | 454.2 | 397 | 55% | 访存 | 123.6 | roofline only |
| fp8 weights E=32 T=4096 | 3067 | 941 | 24% | 计算 | 1871.3 | roofline only |
| fp8 weights E=32 T=16384 | 11522 | 1002 | 26% | 计算 | 6380.8 | roofline only |
| fp4 weights E=32 T=1 | 83.5 | 8 | 39%* | 访存 | 3.8 | 小工作集 roofline only |
| fp4 weights E=32 T=32 | 183.7 | 123 | 70% | 访存 | 30.1 | roofline only |
| fp4 weights E=32 T=256 | 337.7 | 534 | 39% | 访存 | 239.2 | roofline only |
| fp4 weights E=32 T=4096 | 2761 | 1046 | 27% | 计算 | 3445.5 | roofline only |
| fp4 weights E=32 T=16384 | 10745 | 1074 | 28% | 计算 | 10450.9 | roofline only |

图例:形状 `fp8 weights E=32 T=1` = fp8 权重、E=32 个专家、T=1 个 token(H=7168、I=2048、topk=8);耗时是单次调用这个算子的 GPU 时间(µs);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);受限类型 = 按算术强度判断该形状是计算受限还是访存受限(§0);标注列说明口径或小工作集/延迟受限。

### 5.4 MoE · `count_and_gather`(路由排序 + gather)

**算子是什么:**`count_and_gather` 是 MoE 的前处理:根据每个 token 选中的专家编号 `topk_ids` `[S, topk]`,统计每个专家分到多少 token(count)、把 token 按专家排序并把 fp8 激活行复制到按专家连续的新布局(gather),同时输出每个专家的 token 数与前缀和 `seqlens` / `cu_seqlens`、tile 信息等共 8 个张量,供分组 GEMM 使用。形状 `S=4096 K=8 E=256 H=7168` = S 个 token、每个 token 选 K=8 个专家、E=256 个专家、hidden 维 H=7168。

对比:AITER `moe_sorting_fwd`(CK,仅排序)、`moe_sorting_opus_fwd`、`fused_moe.moe_sorting` 默认后端(仅排序);`moe_sorting_fwd + torch index_select`(排序 + gather 的代理,**唯一口径对齐的一项**);FlyDSL `moe_sorting_flydsl`(仅排序)。我们的 kernel 同时做排序与 gather fp8 行,所以对"纯排序"参考不公平(对我们不利),只有带 gather 的代理是同口径。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `count_and_gather (sort+gather fp8 rows)` | aiter moe_sorting_fwd (CK, sort only) | 4 | 32% [慢 68%] | 139% [快 39%] / 40% [慢 60%] / 7% [慢 93%] | S=16384 K=8 E=256 H=7168 | S=1 K=8 E=256 H=7168 |
| `count_and_gather (sort+gather fp8 rows)` | aiter moe_sorting_opus_fwd (sort only) | 4 | 26% [慢 74%] | 150% [快 50%] / 39% [慢 61%] / 4% [慢 96%] | S=16384 K=8 E=256 H=7168 | S=1 K=8 E=256 H=7168 |
| `count_and_gather (sort+gather fp8 rows)` | aiter fused_moe.moe_sorting (default backend) | 4 | 26% [慢 74%] | 149% [快 49%] / 39% [慢 61%] / 4% [慢 96%] | S=16384 K=8 E=256 H=7168 | S=1 K=8 E=256 H=7168 |
| `count_and_gather (sort+gather fp8 rows)` | aiter moe_sorting_fwd + torch index_select (proxy) | 4 | 161% [快 61%] | 328% [快 228%] / 145% [快 45%] / 102% [快 2%] | S=4096 K=8 E=256 H=7168 | S=1 K=8 E=256 H=7168 |
| `count_and_gather (sort+gather fp8 rows)` | flydsl moe_sorting_flydsl (sort only) | 4 | 25% [慢 75%] | 67% [慢 33%] / 39% [慢 61%] / 7% [慢 93%] | S=16384 K=8 E=256 H=7168 | S=64 K=8 E=256 H=7168 |

图例:形状 `S=4096 K=8 E=256 H=7168` / `S=4096 K=8 H=7168` 的含义见上文;耗时是单次调用这个 MoE 算子的 GPU 时间;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `count_and_gather (sort+gather fp8 rows)` | 4 | 访存 4 | 1.91 TB/s | 60% / 62% (2/4 行有效);含无效行的中位 33%(含延迟受限/小工作集行,仅供参考) | 2 | 2 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

### 5.5 MoE · `reduce`(MoE 输出加权求和)

**算子是什么:**`reduce` 是 MoE 的收尾:每个 token 的 topk 个专家输出(`x`,按专家排序后的行,用 `topk_pos` 找回)乘各自的权重 `topk_scale` 后加起来,可再加上共享专家的输出 `shared_output`,得到 `[S, hidden]` bf16。形状 `S=4096 K=8 H=7168` = S 个 token、K 个专家、hidden 维 H。

对比:AITER `ops.moe_op.moe_sum`(identity 位置、score=1、无共享专家的最简口径,K=8 时 AITER 退化为 `torch.sum`)、FlyDSL `compile_moe_reduction`;随机 pos + score + shared 变体无对应。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `reduce (identity pos, score=1, no shared)` | aiter moe_sum | 5 | 120% [快 20%] | 159% [快 59%] / 134% [快 34%] / 88% [慢 12%] | S=4096 K=8 H=7168 | S=64 K=8 H=7168 |
| `reduce (identity pos, score=1, no shared)` | flydsl compile_moe_reduction | 5 | 93% [慢 7%] | 101% [快 1%] / 98% [慢 2%] / 80% [慢 20%] | S=64 K=8 H=7168 | S=16384 K=8 H=7168 |

图例:形状 `S=4096 K=8 E=256 H=7168` / `S=4096 K=8 H=7168` 的含义见上文;耗时是单次调用这个 MoE 算子的 GPU 时间;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `reduce (random pos + score + shared)` | 5 | 访存 5 | 4.90 TB/s | 85% / 89% (3/5 行有效);含无效行的中位 85%(含延迟受限/小工作集行,仅供参考) | 2 | 2 |
| `reduce (identity pos, score=1, no shared)` | 5 | 访存 5 | 5.01 TB/s | 87% / 120% (3/5 行有效);含无效行的中位 86%(含延迟受限/小工作集行,仅供参考) | 2 | 2 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 6. iHC · `fuse_ihc_pre` / `fuse_ihc_post` / `fuse_ihc_head` / `fuse_ihc_post_pre`(代码 `src/iHC/amd/iHC.py`)

**算子是什么:**iHC 是 hyper-connection 残差连接的一种(hpc-ops 代码文档写作 independent Hyper-Connections):把每个 token 的残差流从 1 路扩成 hc=4 路(`x [N, 4, D]`),每个子层(attention 或 MLP)前后各有一步小算子。`fuse_ihc_pre`:按 x 算出两组门控 H_pre、H_post(一个小 GEMM + RMS 归一 + sigmoid),用 H_pre 把 4 路合并成 1 路 `[N, D]` 交给子层(可顺带做 RMSNorm);`fuse_ihc_post`:把子层输出按 H_post 加回 4 路残差;`fuse_ihc_head`:把 4 路合并回单个 hidden state(通常用在模型末端,此用法为推断);`fuse_ihc_post_pre`:把上一个子层的 post 与下一个子层的 pre 融合成一个 kernel。这些算子每个子层都调用,是访存型小算子。表里的 B = 行数(代码文档叫 N,即该次调用的 token 数),H = hidden 维(代码文档叫 d / D),hc = 4 路。

对比:AITER `mhc_pre`(24 mixes,sinkhorn×20;head 用 hc_head 模式)、`mhc_post`(comb=identity)、`mhc_fused_post_pre`。同一类 hyper-connection 算法,**接口不同**(只能参考算法/性能);FlyDSL 无对应。形状:H∈{4096,6144}、N=批 token 数。访存受限的小 kernel。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `fuse_ihc_head` | aiter mhc_pre (hc_head mode, sinkhorn_repeat=0) | 6 | 124% [快 24%] | 153% [快 53%] / 123% [快 23%] / 107% [快 7%] | B=1 hc=4 H=4096 | B=4096 hc=4 H=4096 |
| `fuse_ihc_post` | aiter mhc_post (comb=identity) | 6 | 98% [慢 2%] | 105% [快 5%] / 98% [慢 2%] / 94% [慢 6%] | B=4096 hc=4 H=4096 | B=128 hc=4 H=4096 |
| `fuse_ihc_post_pre` | aiter mhc_fused_post_pre (24 mixes, sinkhorn x20) | 6 | 101% [快 1%] | 135% [快 35%] / 99% [慢 1%] / 84% [慢 16%] | B=4096 hc=4 H=6144 | B=1 hc=4 H=4096 |
| `fuse_ihc_pre` | aiter mhc_pre (24 mixes, sinkhorn x20) | 6 | 105% [快 5%] | 123% [快 23%] / 106% [快 6%] / 83% [慢 17%] | B=128 hc=4 H=4096 | B=1 hc=4 H=4096 |

图例:形状 `B=128 hc=4 H=4096` = 128 行(token)、4 路残差、hidden 维 4096;耗时是单次调用这个 iHC 算子的 GPU 时间;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `fuse_ihc_head` | 6 | 访存 6 | 3.18 TB/s | 58% / 59% (3/6 行有效);含无效行的中位 55%(含延迟受限/小工作集行,仅供参考) | 3 | 2 |
| `fuse_ihc_post` | 6 | 访存 6 | 5.55 TB/s | 99% / 102% (4/6 行有效);含无效行的中位 96%(含延迟受限/小工作集行,仅供参考) | 2 | 2 |
| `fuse_ihc_post_pre` | 6 | 访存 6 | 3.55 TB/s | 64% / 70% (4/6 行有效);含无效行的中位 61%(含延迟受限/小工作集行,仅供参考) | 2 | 1 |
| `fuse_ihc_pre` | 6 | 访存 6 | 2.52 TB/s | 47% / 50% (3/6 行有效);含无效行的中位 43%(含延迟受限/小工作集行,仅供参考) | 3 | 1 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 7. RoPE + KV 写入 · `rope_norm_store_kv` / `rope_norm_store_kv_fp8`(代码 `src/rope/amd/rope.py`)

**算子是什么:**RoPE(rotary position embedding,旋转位置编码)给 Q、K 按 token 位置做旋转,并可选对 Q/K 先做 RMSNorm;`rope_norm_store_kv` 把这些和"把 K、V 写进分页 KV cache"融合成一个 kernel,输出旋转后的 Q。它在每层 QKV 投影之后、attention 之前调用,prefill 模式(`is_prefill=True`,一次写很多 token)和 decode 模式(每请求写 1 个 token)共用。`rope_norm_store_kv_fp8` 额外把 Q 与写入 cache 的 K/V 量化成 fp8。注意这里测的只是这一个融合算子,**不是**整个位置编码阶段或整层。形状 `decode req=64 ctx=2048 rows=64 nq/nkv=64/8` = decode 模式、64 个请求、每请求已有 2048 个 KV token、共 64 行 Q、Q 头数/KV 头数 = 64/8;`prefill req=8 newtok=2048 rows=16384 ...` = prefill 模式、8 个请求、每请求 2048 个新 token、共 16384 行。

对比:AITER `fused_qk_norm_rope_cache_quant_shuffle`(norm→rope→写 cache,与 `policy 2` 同流程);FlyDSL `fused_rope_cache`(仅 rope、flash 布局,对 `policy 0`)。**两种变体要分开看:**默认 `clear_tail=True` 保持原语义(清零每个请求最后一个 KV 块的未用行),`clear_tail=False` 跳过清零(仅当没人读这些行时才可用;CUDA 侧尚未实现,会报错)。AITER 的 cache 布局为 shuffle 布局,与我们不同(各自原生布局)。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `rope_norm_store_kv (rope only, policy 0)` | flydsl fused_rope_cache (rope only, flash layout) | 8 | 181% [快 81%] | 358% [快 258%] / 210% [快 110%] / 67% [慢 33%] | decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 |
| `rope_norm_store_kv (norm->rope, policy 2)` | aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache) | 8 | 217% [快 117%] | 386% [快 286%] / 208% [快 108%] / 101% [快 1%] | decode req=256 ctx=2048 rows=256 nq/nkv=64/8 | prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 |
| `rope_norm_store_kv (rope only, policy 0, clear_tail=False)` | flydsl fused_rope_cache (rope only, flash layout) | 8 | 217% [快 117%] | 357% [快 257%] / 219% [快 119%] / 127% [快 27%] | decode req=64 ctx=2048 rows=64 nq/nkv=8/1 | prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 |
| `rope_norm_store_kv (norm->rope, policy 2, clear_tail=False)` | aiter fused_qk_norm_rope_cache_quant_shuffle (bf16 cache) | 8 | 259% [快 159%] | 384% [快 284%] / 256% [快 156%] / 170% [快 70%] | decode req=1 ctx=2048 rows=1 nq/nkv=64/8 | prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8 |
| `rope_norm_store_kv_fp8 (norm->rope, dyn q fp8)` | aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache) | 8 | 189% [快 89%] | 338% [快 238%] / 154% [快 54%] / 114% [快 14%] | decode req=64 ctx=2048 rows=64 nq/nkv=64/8 | prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 |
| `rope_norm_store_kv_fp8 (norm->rope, dyn q fp8, clear_tail=False)` | aiter fused_qk_norm_rope_cache_quant_shuffle (fp8 cache) | 8 | 210% [快 110%] | 338% [快 238%] / 180% [快 80%] / 148% [快 48%] | decode req=64 ctx=2048 rows=64 nq/nkv=64/8 | prefill req=8 newtok=512 rows=4096 nq/nkv=64/8 |

图例:形状见上文;耗时是单次调用这个 RoPE + KV 写入算子的 GPU 时间,不是整个位置编码阶段;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `rope_norm_store_kv (rope only, policy 0)` | 8 | 访存 8 | 2.73 TB/s | 108% / 108% (2/8 行有效);含无效行的中位 47%(含延迟受限/小工作集行,仅供参考) | 6 | 4 |
| `rope_norm_store_kv (norm->rope, policy 2)` | 8 | 访存 8 | 2.72 TB/s | 107% / 107% (2/8 行有效);含无效行的中位 47%(含延迟受限/小工作集行,仅供参考) | 6 | 4 |
| `rope_norm_store_kv (rope only, policy 0, clear_tail=False)` | 8 | 访存 8 | 3.72 TB/s | 108% / 108% (2/8 行有效);含无效行的中位 64%(含延迟受限/小工作集行,仅供参考) | 6 | 4 |
| `rope_norm_store_kv (norm->rope, policy 2, clear_tail=False)` | 8 | 访存 8 | 3.65 TB/s | 107% / 107% (2/8 行有效);含无效行的中位 63%(含延迟受限/小工作集行,仅供参考) | 6 | 4 |
| `rope_norm_store_kv_fp8 (norm->rope, dyn q fp8)` | 8 | 访存 8 | 1.42 TB/s | 70% / 71% (2/8 行有效);含无效行的中位 25%(含延迟受限/小工作集行,仅供参考) | 6 | 4 |
| `rope_norm_store_kv_fp8 (norm->rope, dyn q fp8, clear_tail=False)` | 8 | 访存 8 | 1.76 TB/s | 70% / 70% (2/8 行有效);含无效行的中位 30%(含延迟受限/小工作集行,仅供参考) | 6 | 4 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 8. 激活与量化 · `act_mul_and_quant` / `masked_act_mul_and_quant` / `masked_act_mul_and_blockwise_quant` / `scaled_fp8_quant`(代码 `src/activation/amd/act.py`)

**算子是什么:**MLP / MoE 专家里 gate_up GEMM 与 down GEMM 之间的一步:把 gate_up 投影的输出 `[rows, 2·C]` 切成 gate、up 两半,算 silu(gate)·up(SwiGLU 激活),乘 scale 并量化成 fp8,供下一个 fp8 GEMM 使用。`act_mul_and_quant`:整张量一个 scale(静态);`masked_act_mul_and_quant`:按专家分块、每个专家只处理 `num_per_expert` 个有效行、其余是填充(masked),配合分组 GEMM;`masked_act_mul_and_blockwise_quant`:同上但每 128 个元素一个动态 scale(blockwise);`scaled_fp8_quant`:不含激活,只把一个张量按一个 per-tensor scale 量化成 fp8。形状 `rows=4096 inter=4608` = 4096 行、intermediate 维 4608;`E=32 cap=1024 inter=4096 valid=32768 (full)` = 32 个专家、每专家容量 1024 行、intermediate 维 4096、有效行共 32768(full = 全满,partial = 部分填充);`rows=16384 H=4096` = 16384 行、hidden 维 4096。

对比:AITER `scaled_silu_and_mul`(静态 scale,同约定)、`silu_and_mul_quant`(per-128 动态量化,**约定不同**)、`static_per_tensor_quant`(同约定,逐位一致)、`dynamic_per_tensor_quant`(动态,**约定不同**)。masked 变体:AITER 没有 mask,"dense" 行是只处理有效行的稠密调用(对我们不利),"all padded rows" 行是 AITER 处理含填充行的全部行(对我们有利,AITER 需要处理填充)。FlyDSL 无对应(只有测试用 quant)。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `act_mul_and_quant` | aiter scaled_silu_and_mul | 4 | 100% [持平] | 102% [快 2%] / 100% [持平] / 96% [慢 4%] | rows=32768 inter=4608 | rows=4096 inter=4608 |
| `act_mul_and_quant` | aiter silu_and_mul_quant (per-128 dyn) | 4 | 150% [快 50%] | 155% [快 55%] / 151% [快 51%] / 142% [快 42%] | rows=1 inter=4608 | rows=32768 inter=4608 |
| `masked_act_mul_and_blockwise_quant` | aiter silu_and_mul_quant gs=128 (dense) | 3 | 101% [快 1%] | 108% [快 8%] / 98% [慢 2%] / 97% [慢 3%] | E=32 cap=336 inter=2048 valid=10752 (full) | E=32 cap=1024 inter=4096 valid=32768 (full) |
| `masked_act_mul_and_quant` | aiter scaled_silu_and_mul (all padded rows) | 3 | 136% [快 36%] | 139% [快 39%] / 137% [快 37%] / 133% [快 33%] | E=32 cap=336 inter=2048 valid=6780 (partial) | E=128 cap=128 inter=2048 valid=10517 (partial) |
| `masked_act_mul_and_quant` | aiter scaled_silu_and_mul (dense) | 3 | 104% [快 4%] | 105% [快 5%] / 105% [快 5%] / 104% [快 4%] | E=32 cap=336 inter=2048 valid=10752 (full) | E=32 cap=1024 inter=4096 valid=32768 (full) |
| `scaled_fp8_quant` | aiter static_per_tensor_quant | 5 | 103% [快 3%] | 106% [快 6%] / 104% [快 4%] / 100% [持平] | rows=16384 H=4096 | rows=65536 H=7168 |
| `scaled_fp8_quant` | aiter dynamic_per_tensor_quant | 5 | 439% [快 339%] | 794% [快 694%] / 421% [快 321%] / 300% [快 200%] | rows=1 H=7168 | rows=16384 H=4096 |

图例:形状见上文;耗时是单次调用这个激活/量化算子的 GPU 时间;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `act_mul_and_quant` | 4 | 访存 4 | 3.28 TB/s | 103% / 103% (1/4 行有效);含无效行的中位 57%(含延迟受限/小工作集行,仅供参考) | 3 | 2 |
| `masked_act_mul_and_blockwise_quant` | 6 | 访存 6 | 5.41 TB/s | 98% / 103% (2/6 行有效);含无效行的中位 93%(含延迟受限/小工作集行,仅供参考) | 4 | 0 |
| `masked_act_mul_and_quant` | 6 | 访存 6 | 5.85 TB/s | 106% / 113% (2/6 行有效);含无效行的中位 101%(含延迟受限/小工作集行,仅供参考) | 4 | 0 |
| `scaled_fp8_quant` | 5 | 访存 5 | 5.93 TB/s | 114% / 126% (2/5 行有效);含无效行的中位 102%(含延迟受限/小工作集行,仅供参考) | 3 | 2 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 9. 归一化 · `fused_rmsnorm_with_scale`(代码 `src/normalization/amd/norm.py`)

**算子是什么:**RMSNorm(均方根归一化)是每个子层输入前的归一化;`fused_rmsnorm_with_scale` 把它和"除以 scale 并量化成 fp8"融合,输出 fp8 供后面的 fp8 GEMM 使用(`is_moe=True` 时同时输出 fp32 与两份不同 scale 的 fp8)。形状 `H=4096 T=64` = hidden 维 4096、64 个 token。

对比:AITER `rmsnorm2d_fwd_opus`(bf16 输出,不量化)、`rmsnorm2d_fwd_with_dynamicquant_opus`(动态量化);FlyDSL `kernels.norm.rmsnorm_kernel.rmsnorm_fwd`(bf16 输出)。**输出类型不同:**我们写静态 scale 的 fp8(字节更少),参考写 bf16;`is_moe` 变体输出 fp32 + 2×fp8,无对应。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `fused_rmsnorm_with_scale (static fp8 out)` | aiter rmsnorm2d_fwd_opus (bf16 out) | 12 | 180% [快 80%] | 242% [快 142%] / 170% [快 70%] / 142% [快 42%] | H=7168 T=65536 | H=7168 T=64 |
| `fused_rmsnorm_with_scale (static fp8 out)` | aiter rmsnorm2d_fwd_with_dynamicquant_opus | 12 | 283% [快 183%] | 440% [快 340%] / 298% [快 198%] / 196% [快 96%] | H=7168 T=65536 | H=7168 T=64 |
| `fused_rmsnorm_with_scale (static fp8 out)` | flydsl rmsnorm_fwd (bf16 out) | 12 | 120% [快 20%] | 182% [快 82%] / 119% [快 19%] / 92% [慢 8%] | H=4096 T=1 | H=4096 T=4096 |

图例:形状 `H=4096 T=64` = hidden 维 4096、64 个 token;耗时是单次调用这个 RMSNorm 算子的 GPU 时间;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `fused_rmsnorm_with_scale (static fp8 out)` | 12 | 访存 12 | 3.19 TB/s | 104% / 105% (3/12 行有效);含无效行的中位 55%(含延迟受限/小工作集行,仅供参考) | 9 | 7 |
| `fused_rmsnorm_with_scale is_moe (fp32+2xfp8)` | 12 | 访存 12 | 3.62 TB/s | 113% / 119% (4/12 行有效);含无效行的中位 62%(含延迟受限/小工作集行,仅供参考) | 8 | 6 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 10. TopK · `topk`(AMD 侧注册名 `topk_filtered`,代码 `src/topk/amd/topk.py`)

**算子是什么:**`topk` 对每一行 logits(`[M, N]` fp32,每行有效长度 `ke[r]`)精确地选出最大的 k 个元素的下标(k=512 或 2048,下标无序)。常见用途是稀疏 attention 里为每个 query 选出得分最高的 k 个 KV 位置(这一用途为推断,代码文档只说它是精确 top-k)。形状 `M=64 N=131072 k=2048` = 64 行、每行长 131072、选 2048 个。

对比:AITER `ops.topk.top_k_per_row_prefill`、`ops.topk_select.topk_select`、`torch.topk(sorted=False)`。AMD 侧注册名为 `topk_filtered`(Python 包装 `hpc.topk`);形状:M 行 × N 列 logits,k∈{512,2048}。FlyDSL 无对应。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `topk (workspace)` | aiter topk_select | 9 | 66% [慢 34%] | 136% [快 36%] / 73% [慢 27%] / 32% [慢 68%] | M=1024 N=32768 k=2048 | M=64 N=32768 k=512 |
| `topk (workspace)` | aiter top_k_per_row_prefill | 9 | 72% [慢 28%] | 93% [慢 7%] / 73% [慢 27%] / 51% [慢 49%] | M=1024 N=32768 k=2048 | M=64 N=65536 k=2048 |
| `topk (workspace)` | torch.topk (sorted=False) | 9 | 436% [快 336%] | 546% [快 446%] / 469% [快 369%] / 312% [快 212%] | M=1024 N=32768 k=2048 | M=64 N=131072 k=512 |

图例:形状 `M=64 N=131072 k=2048` = 64 行、每行 131072 个 logits、选 k=2048 个;耗时是单次调用这个 topk 算子的 GPU 时间;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `topk (workspace)` | 9 | 访存 9 | 0.66 TB/s | 41% / 41% (1/9 行有效);含无效行的中位 11%(含延迟受限/小工作集行,仅供参考) | 8 | 0 |
| `topk (no workspace arg)` | 9 | 访存 9 | 0.71 TB/s | 41% / 41% (1/9 行有效);含无效行的中位 12%(含延迟受限/小工作集行,仅供参考) | 8 | 0 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 11. 采样 · `fused_sampler`(代码 `src/sampler/amd/sampler.py`)

**算子是什么:**采样器在模型最后一层之后,从 logits `[B, V]`(B 个请求、词表大小 V)为每个请求挑出下一个 token:依次可选做重复惩罚、temperature、softmax、top-k、top-p,最后用 Gumbel-max 技巧随机采样,输出 `[B, 1]` 的 token id。每个请求每生成一个 token 调用一次(decode 阶段)。只会从 logit 最高的 `max_topk`(32/64)个候选里采。形状 `B=64 V=120832 bfloat16` = 64 个请求、词表 120832、logits 为 bf16。

对比:AITER `ops.sample.random_sample`(temperature + Gumbel,同类)、`greedy_sample`(argmax 下限,**语义不同**,只是下限参考)、`softmax + top_k_top_p_sampling_from_probs`(管线类比,不同约定)。FlyDSL 无对应。vocab=120832。

| hpc-ops 的变体 | 对比对象(参考库的哪个算子) | 形状数 n | 对该参考的相对性能:几何平均 | 对该参考的相对性能:最好 / 中位 / 最差 | 最差的形状 | 最好的形状 |
|---|---|---|---|---|---|---|
| `fused_sampler temp-only (in-kernel RNG, full-vocab gumbel-max)` | aiter random_sample (in-kernel philox, temp) | 8 | 431% [快 331%] | 1181% [快 1081%] / 575% [快 475%] / 112% [快 12%] | B=256 V=120832 float32 | B=1 V=120832 float32 |
| `fused_sampler temp-only (in-kernel RNG, full-vocab gumbel-max)` | aiter greedy_sample (argmax floor) | 8 | 82% [慢 18%] | 218% [快 118%] / 97% [慢 3%] / 23% [慢 77%] | B=256 V=120832 bfloat16 | B=1 V=120832 float32 |
| `fused_sampler topk20+topp0.9 AFTER_TOPK` | torch.softmax + aiter top_k_top_p_sampling_from_probs | 4 | 506% [快 406%] | 1043% [快 943%] / 584% [快 484%] / 194% [快 94%] | B=256 V=120832 float32 | B=8 V=120832 float32 |

图例:形状 `B=64 V=120832 bfloat16` = 64 个请求、词表 120832、logits 数据类型;耗时是单次调用这个采样算子的 GPU 时间;每行 = 一个 hpc-ops 变体对一个参考算子;n = 参与统计的形状数;相对性能 X = 参考库同类算子耗时 ÷ hpc-ops 算子耗时 × 100,**越大越好**:X > 100% 表示 hpc-ops 更快,X < 100% 表示更慢,方括号里换算成快/慢多少;耗时单位 µs,**越小越好**。

| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `fused_sampler temp-only (in-kernel RNG, full-vocab gumbel-max)` | 8 | 访存 8 | 0.78 TB/s | 不给百分比(全部 8 行为小工作集/延迟受限;参考:全部行中位 13%,可能被缓存抬高或被启动开销支配) | 8 | 4 |
| `fused_sampler topk20 (max_topk=32)` | 4 | 访存 4 | 0.29 TB/s | 不给百分比(全部 4 行为小工作集/延迟受限;参考:全部行中位 5%,可能被缓存抬高或被启动开销支配) | 4 | 0 |
| `fused_sampler topk20+topp0.9 AFTER_TOPK` | 4 | 访存 4 | 0.29 TB/s | 不给百分比(全部 4 行为小工作集/延迟受限;参考:全部行中位 5%,可能被缓存抬高或被启动开销支配) | 4 | 0 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 12. STEM · `stem_oam_prep_paged_kv` / `stem_oam_prep_varlen_q` / `stem_oam_gemm` / `stem_tpd`(代码 `src/stem/amd/`)

**算子是什么:**STEM 在 hpc-ops 里是一条为稀疏 attention 生成**块掩码**的流水线(代码文档称 'Stem sparse mask generation';STEM 与 OAM 这两个缩写代码里没有展开,TPD 文档写作 top-k policy denoising):对 fp8 的 Q 和分页 K/V cache,先把 Q、K 按块(`stem_block_size`=128 个 token 一块、步长 `stem_stride`=16)整理成每块一个 flat 向量,并算每个 K 块的 V 偏置(`stem_oam_prep_*`),再用一个 GEMM 算每个 (Q 块, K 块) 的打分(`stem_oam_gemm`,带因果掩码),最后 `stem_tpd` 按预算选 top-k 块并强制保留开头块和对角附近的块,输出 uint8 的块掩码(1=计算,0=跳过)。`stem_paged_kv` 把这几步串成一个端到端调用。形状 `B=1 S=32768 HQ=32 HKV=4` = 1 个请求、序列长 32768 token、32 个 Q 头、4 个 KV 头;`Qb=Kb=1024` = Q 块数、K 块数都是 1024。

无对应:AITER 的 `qsa`/`msa_block_select`/`vsa_sparse_attention` 是不同的稀疏注意力算法,FlyDSL 无;只给 roofline(见 `hpcops_aiter_flydsl.md` 对照表,维护者内部笔记,不在仓库里)。


| hpc-ops 的变体 | 形状数 n | 受限类型(计算/访存:形状数) | 实际达到(中位,单位见该格) | roofline 利用率:中位 / 最高(有效行数/总行数) | 小工作集行数 | 延迟受限行数 |
|---|---|---|---|---|---|---|
| `stem_oam_gemm (causal)` | 3 | 计算 3 | 253.70 TFLOPS | 14% / 34% (3/3 行有效) | 0 | 0 |
| `stem_oam_prep_paged_kv` | 3 | 访存 3 | 2.49 TB/s | 不给百分比(全部 3 行为小工作集/延迟受限;参考:全部行中位 43%,可能被缓存抬高或被启动开销支配) | 3 | 0 |
| `stem_oam_prep_varlen_q` | 3 | 访存 3 | 3.57 TB/s | 62% / 63% (2/3 行有效);含无效行的中位 62%(含延迟受限/小工作集行,仅供参考) | 1 | 0 |
| `stem_paged_kv` | 3 | 访存 3 | 1.80 TB/s | 35% / 39% (2/3 行有效);含无效行的中位 31%(含延迟受限/小工作集行,仅供参考) | 1 | 0 |
| `stem_tpd` | 4 | 访存 4 | 1.12 TB/s | 不给百分比(全部 4 行为小工作集/延迟受限;参考:全部行中位 19%,可能被缓存抬高或被启动开销支配) | 4 | 1 |

图例:每行 = 一个 hpc-ops 变体在其全部 n 个形状上的 roofline 统计;'实际达到'是该变体的中位吞吐(TFLOPS 或 GB/s);roofline 利用率 = 理想耗时(按本机实测算力/带宽上限算出的下限)÷ 实测耗时,越大越接近硬件极限(定义与 `*` 的含义见 §0);小工作集 = 工作集 <200 MB 的访存受限行(可能被缓存服务),延迟受限 = 耗时 <10 µs 的行,这两类行不计入 roofline 百分比。

## 13. 多卡通信算子(未测)

**算子是什么:**多卡张量并行时,每层的输出要在各 GPU 间求和(all-reduce)。`fuse_allreduce_rmsnorm_high_throughput` / `fuse_allreduce_rmsnorm_low_latency` 把 all-reduce、残差加和后面的 RMSNorm 融合成一个 kernel,即 RMSNorm(Allreduce(x) + residual)(高吞吐版面向大 batch,低延迟版面向小 batch);`MulticastCommunicator` 管理它们用的多卡共享缓冲区。

`fuse_allreduce_rmsnorm_high_throughput`、`fuse_allreduce_rmsnorm_low_latency`、`MulticastCommunicator` 在 AMD 侧已注册(`src/communicator/amd/allreduce.py`、`entry.py`),但需要多进程/多卡,而本次测量按空闲门控只用单卡,单卡/受限环境下这些测试会挂起,**没有性能数据,也没有 roofline**。对照物:AITER `ops.custom_all_reduce` / `quick_all_reduce`、FlyDSL `kernels.comm.custom_all_reduce*`(都是 P2P/IPC 实现,没有 NVLink multicast),本次**未测**。

## 14. 汇总:我们在哪里更快、在哪里更慢、离 roofline 多远

### A. 我们领先的地方(按领先 case 占比从高到低;含局部领先)

占比 = 领先形状数 ÷ 总形状数(X ≥ 100.5%)。几何平均 < 100% 但有领先 case 的行是**局部领先**(见"领先条件")。

| 算子(注册名与变体) | 对哪个参考库 | 比参考库快的形状占比(n/N,N = 该算子测的形状总数) | 对参考库的相对性能:最好 case(形状) | 对参考库的相对性能:几何平均 | 快出现在哪些形状(维度取值) | 口径 / 防止过度解读 |
|---|---|---|---|---|---|---|
| `count_and_gather`(对 AITER 排序 + gather 代理)(§5.4) | AITER | 4/4(100%) | 328% [快 228%](S=1 K=8 E=256 H=7168) | 161% [快 61%] | 无明显集中(各形状都有领先 case) | 代理里含 3 个胶水 kernel(profiler);S=4096 我们自己的 gather 比 torch 慢约 9%;`fuse_moe` 不走这个 gather |
| `fuse_ihc_head`(§6) | AITER | 6/6(100%) | 153% [快 53%](B=4096 hc=4 H=4096) | 124% [快 24%] | 无明显集中(各形状都有领先 case) | 接口不同,类比 |
| `rope_norm_store_kv` 默认(clear_tail=True)(§7) | AITER | 8/8(100%) | 386% [快 286%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 217% [快 117%] | 无明显集中(各形状都有领先 case) | FlyDSL 仅 rope(对 policy 0) |
| `rope_norm_store_kv` clear_tail=False(§7) | AITER | 8/8(100%) | 384% [快 284%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 259% [快 159%] | 无明显集中(各形状都有领先 case) | 前提:无人读 KV 尾部 |
| `rope_norm_store_kv` clear_tail=False(§7) | FlyDSL | 8/8(100%) | 357% [快 257%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 217% [快 117%] | 无明显集中(各形状都有领先 case) | 前提:无人读 KV 尾部 |
| `rope_norm_store_kv_fp8` 默认(§7) | AITER | 8/8(100%) | 338% [快 238%](prefill req=8 newtok=512 rows=4096 nq/nkv=64/8) | 189% [快 89%] | 无明显集中(各形状都有领先 case) | 同约定 |
| `rope_norm_store_kv_fp8` clear_tail=False(§7) | AITER | 8/8(100%) | 338% [快 238%](prefill req=8 newtok=512 rows=4096 nq/nkv=64/8) | 210% [快 110%] | 无明显集中(各形状都有领先 case) | 前提:无人读 KV 尾部 |
| `act_mul_and_quant`(对 per-128 动态量化)(§8) | AITER | 4/4(100%) | 155% [快 55%](rows=32768 inter=4608) | 150% [快 50%] | 无明显集中(各形状都有领先 case) | 约定不同(AITER 做 per-128 动态量化) |
| `masked_act_mul_and_quant`(对 AITER 稠密)(§8) | AITER | 3/3(100%) | 105% [快 5%](E=32 cap=1024 inter=4096 valid=32768 (full)) | 104% [快 4%] | 无明显集中(各形状都有领先 case) | AITER 无 mask |
| `masked_act_mul_and_quant`(对 AITER 全部含填充行)(§8) | AITER | 3/3(100%) | 139% [快 39%](E=128 cap=128 inter=2048 valid=10517 (partial)) | 136% [快 36%] | 无明显集中(各形状都有领先 case) | AITER 需处理填充行,有利于我们 |
| `scaled_fp8_quant`(对 dynamic)(§8) | AITER | 5/5(100%) | 794% [快 694%](rows=16384 H=4096) | 439% [快 339%] | 无明显集中(各形状都有领先 case) | 约定不同(AITER 动态 scale) |
| `fused_rmsnorm_with_scale`(对 bf16 输出)(§9) | AITER | 12/12(100%) | 242% [快 142%](H=7168 T=64) | 180% [快 80%] | 无明显集中(各形状都有领先 case) | 输出类型不同(我们 fp8,字节更少) |
| `fused_rmsnorm_with_scale`(对动态量化)(§9) | AITER | 12/12(100%) | 440% [快 340%](H=7168 T=64) | 283% [快 183%] | 无明显集中(各形状都有领先 case) | 约定不同(AITER 动态量化) |
| `fused_sampler`(temperature,对 `random_sample`)(§11) | AITER | 8/8(100%) | 1181% [快 1081%](B=1 V=120832 float32) | 431% [快 331%] | 无明显集中(各形状都有领先 case) | B=1 的差距来自 AITER `random_sample` 是单 block 串行 kernel(grid=[1],51 µs),不是启动开销;B=256 持平(profiler 实测) |
| `fused_sampler`(topk+topp,对 softmax+`top_k_top_p`)(§11) | AITER | 4/4(100%) | 1043% [快 943%](B=8 V=120832 float32) | 506% [快 406%] | 无明显集中(各形状都有领先 case) | 管线类比,约定不同 |
| `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8)(§4.2) | FlyDSL | 9/10(90%) | 164% [快 64%](G=32 stage2 7168x2048 m/grp=1024) | 134% [快 34%] | 无明显集中(各形状都有领先 case) | FlyDSL stage 含额外工作(对我们有利的口径) |
| `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8)(§4.3) | FlyDSL | 9/10(90%) | 143% [快 43%](G=32 stage2 7168x2048 m/grp=1024) | 121% [快 21%] | 无明显集中(各形状都有领先 case) | FlyDSL stage 含额外工作(对我们有利的口径) |
| `fused_rmsnorm_with_scale`(对 bf16 输出)(§9) | FlyDSL | 10/12(83%) | 182% [快 82%](H=4096 T=4096) | 120% [快 20%] | 无明显集中(各形状都有领先 case) | 输出类型不同(我们 fp8,字节更少) |
| `scaled_fp8_quant`(对 static)(§8) | AITER | 4/5(80%) | 106% [快 6%](rows=65536 H=7168) | 103% [快 3%] | H∈{7168}(全部 {4096,7168});rows∈{1,64,4096,65536}(全部 {1,64,4096,16384,65536}) | 逐位一致 |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8)(§5.1) | FlyDSL | 17/22(77%) | 143% [快 43%](E=128 T=16384) | 110% [快 10%] | 无明显集中(各形状都有领先 case) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| `rope_norm_store_kv` 默认(clear_tail=True)(§7) | FlyDSL | 6/8(75%) | 358% [快 258%](prefill req=8 newtok=2048 rows=16384 nq/nkv=64/8) | 181% [快 81%] | req∈{1,4,8,64}(全部 {1,4,8,64,256});rows∈{1,64,4096,16384,32768}(全部 {1,64,256,4096,16384,32768}) | FlyDSL 仅 rope(对 policy 0) |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8)(§5.1) | AITER | 24/33(73%) | 152% [快 52%](E=128 T=16384) | 110% [快 10%] | 无明显集中(各形状都有领先 case) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| `fuse_ihc_pre`(§6) | AITER | 4/6(67%) | 123% [快 23%](B=1 hc=4 H=4096) | 105% [快 5%] | B∈{1,4096,16384}(全部 {1,128,4096,16384}) | 接口不同,类比 |
| `reduce`(§5.5) | AITER | 3/5(60%) | 159% [快 59%](S=64 K=8 H=7168) | 120% [快 20%] | S∈{1,64,4096}(全部 {1,64,4096,16384}) | K=8 时 AITER 退化为 torch.sum;K=4 S=4096 的领先落在 MALL 常驻的工作集上,K=8 大 S 比 torch.sum 慢约 11% |
| `fuse_ihc_post_pre`(§6) | AITER | 3/6(50%) | 135% [快 35%](B=1 hc=4 H=4096) | 101% [快 1%] | B∈{1,128,4096}(全部 {1,128,4096,16384});H∈{4096}(全部 {4096,6144}) | 接口不同,类比 |
| `act_mul_and_quant`(§8) | AITER | 2/4(50%) | 102% [快 2%](rows=4096 inter=4608) | 100% [持平] | rows∈{64,4096}(全部 {1,64,4096,32768}) | 同约定 |
| `fused_sampler`(temperature,对 `greedy_sample`)(§11) | AITER | 4/8(50%) | 218% [快 118%](B=1 V=120832 float32) | 82% [慢 18%] | B∈{1,8}(全部 {1,8,64,256}) | 语义不同:argmax 下限 |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重)(§4.1) | AITER | 17/36(47%) | 415% [快 315%](1536x8192 m=1) | 119% [快 19%] | m∈{1,16,32,64,128,256,1024}(全部 {1,16,32,64,128,256,1024,4096,8192}) | AITER 取 5 后端最快,含预混洗权重后端(对我们不利) |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重)(§4.1) | AITER | 16/36(44%) | 297% [快 197%](4096x7168 m=1) | 108% [快 8%] | m∈{1,16,32,64,128,256,1024}(全部 {1,16,32,64,128,256,1024,4096,8192}) | 同上 |
| `fuse_moe_blockwise`(§5.2) | FlyDSL | 8/22(36%) | 111% [快 11%](E=32 T=8) | 96% [慢 4%] | T∈{1,2,4,8,16,32}(全部 {1,2,4,8,16,32,64,256,1024,4096,16384}) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| `gated_mla_gemm`(§4.6) | FlyDSL | 2/6(33%) | 105% [快 5%](N=16384 K=6144 m=64) | 91% [慢 9%] | m∈{64,256}(全部 {16,64,256,1024,4096,16384}) | 参考 = GEMM + torch 门控;领先主要来自省掉参考的门控 kernel,对 AITER 单纯 GEMM 在 m≥1024 仍落后(m=1024 约 67%),只有 m=256 例外 |
| `masked_act_mul_and_blockwise_quant`(§8) | AITER | 1/3(33%) | 108% [快 8%](E=32 cap=1024 inter=4096 valid=32768 (full)) | 101% [快 1%] | E∈{32}(全部 {32,128});cap∈{1024}(全部 {128,336,1024});inter∈{4096}(全部 {2048,4096});valid∈{32768}(全部 {10752,16384,32768}) | 同约定 |
| `fuse_moe_blockwise`(§5.2) | AITER | 10/33(30%) | 201% [快 101%](E=128 T=16384) | 105% [快 5%] | T∈{8,64,256,1024,4096,16384}(全部 {1,2,4,8,16,32,64,256,1024,4096,16384}) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale)(§3.7) | AITER | 17/60(28%) | 139% [快 39%](mtp=2 B=8 ctx=32768) | 94% [慢 6%] | B∈{8,32,128}(全部 {1,8,32,64,128,256}) | AITER HIP fp8 精度较低;对 AITER 的最好 case 是对其 HIP 路径,同形状 FlyDSL 更快 |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale)(§3.7) | FlyDSL | 17/60(28%) | 190% [快 90%](mtp=0 B=1 ctx=16384) | 97% [慢 3%] | B∈{1,8,32,128}(全部 {1,8,32,64,128,256}) | AITER HIP fp8 精度较低;对 AITER 的最好 case 是对其 HIP 路径,同形状 FlyDSL 更快 |
| `attention_decode_bf16`(bf16,decode 阶段)(§3.6) | AITER | 16/60(27%) | 111% [快 11%](mtp=2 B=8 ctx=32768) | 92% [慢 8%] | B∈{8,32,128,256}(全部 {1,8,32,64,128,256});ctx∈{4096,8192,16384,32768}(全部 {2048,4096,8192,16384,32768}) | FlyDSL 无 bf16 decode |
| `gemm_bf16xfp32`(单次参考口径)(§4.5) | AITER | 3/14(21%) | 146% [快 46%](n=192 K=4096 m=16) | 74% [慢 26%] | m∈{1,16,64}(全部 {1,16,64,256,1024,4096,32768}) | 我们 2 次 GEMM 得 fp32 精度,参考 1 次;对 AITER 的 3 个领先是对其'没有调优配置'的兜底路径(hipBLASLt / skinny kernel) |
| `reduce`(§5.5) | FlyDSL | 1/5(20%) | 101% [快 1%](S=16384 K=8 H=7168) | 93% [慢 7%] | K∈{8}(全部 {4,8});S∈{16384}(全部 {1,64,4096,16384}) | K=8 时 AITER 退化为 torch.sum;K=4 S=4096 的领先落在 MALL 常驻的工作集上,K=8 大 S 比 torch.sum 慢约 11% |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale)(§3.8) | AITER | 10/60(17%) | 119% [快 19%](mtp=0 B=8 ctx=32768) | 84% [慢 16%] | B∈{8,32}(全部 {1,8,32,64,128,256});ctx∈{8192,16384,32768}(全部 {2048,4096,8192,16384,32768}) | AITER 行为 per-tensor 类比 |
| `gated_mla_gemm`(§4.6) | AITER | 1/6(17%) | 117% [快 17%](N=16384 K=6144 m=256) | 90% [慢 10%] | m∈{256}(全部 {16,64,256,1024,4096,16384}) | 参考 = GEMM + torch 门控;领先主要来自省掉参考的门控 kernel,对 AITER 单纯 GEMM 在 m≥1024 仍落后(m=1024 约 67%),只有 m=256 例外 |
| `count_and_gather`(对纯排序参考)(§5.4) | AITER | 2/12(17%) | 150% [快 50%](S=1 K=8 E=256 H=7168) | 27% [慢 73%] | S∈{1}(全部 {1,64,4096,16384}) | 口径不同:参考只排序,我们还做 gather(对我们不利) |
| `fuse_ihc_post`(§6) | AITER | 1/6(17%) | 105% [快 5%](B=128 hc=4 H=4096) | 98% [慢 2%] | B∈{128}(全部 {1,128,4096,16384});H∈{4096}(全部 {4096,6144}) | 接口不同,类比 |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V)(§3.1) | AITER | 2/15(13%) | 154% [快 54%](B=1 S=1024) | 91% [慢 9%] | B∈{1}(全部 {1,2,4,8,16,32});S∈{1024,2048}(全部 {1024,2048,4096,8192,16384,32768}) | 同约定 |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache)(§3.2) | AITER | 2/15(13%) | 141% [快 41%](B=1 S=1024) | 86% [慢 14%] | B∈{1}(全部 {1,2,4,8,16,32});S∈{1024,2048}(全部 {1024,2048,4096,8192,16384,32768}) | 参考非分页 |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale)(§3.3) | AITER | 2/15(13%) | 150% [快 50%](B=1 S=1024) | 85% [慢 15%] | B∈{1}(全部 {1,2,4,8,16,32});S∈{1024,2048}(全部 {1024,2048,4096,8192,16384,32768}) | 参考非分页 |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale)(§3.8) | FlyDSL | 7/60(12%) | 160% [快 60%](mtp=0 B=1 ctx=16384) | 90% [慢 10%] | B∈{1,8}(全部 {1,8,32,64,128,256});ctx∈{4096,8192,16384,32768}(全部 {2048,4096,8192,16384,32768}) | AITER 行为 per-tensor 类比 |
| `topk`(对 `topk_select`)(§10) | AITER | 1/9(11%) | 136% [快 36%](M=64 N=32768 k=512) | 66% [慢 34%] | M∈{64}(全部 {8,64,1024});N∈{32768}(全部 {16384,32768,65536,131072});k∈{512}(全部 {512,2048}) | 同约定 |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V)(§3.1) | FlyDSL | 1/15(7%) | 114% [快 14%](B=1 S=1024) | 91% [慢 9%] | B∈{1}(全部 {1,2,4,8,16,32});S∈{1024}(全部 {1024,2048,4096,8192,16384,32768}) | 同约定 |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache)(§3.2) | FlyDSL | 1/15(7%) | 104% [快 4%](B=1 S=1024) | 85% [慢 15%] | B∈{1}(全部 {1,2,4,8,16,32});S∈{1024}(全部 {1024,2048,4096,8192,16384,32768}) | 参考非分页 |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale)(§3.3) | FlyDSL | 1/15(7%) | 134% [快 34%](B=1 S=2048) | 92% [慢 8%] | B∈{1}(全部 {1,2,4,8,16,32});S∈{2048}(全部 {1024,2048,4096,8192,16384,32768}) | 参考非分页 |

图例:每行 = 一个 hpc-ops 算子对一个参考库(AITER 或 FlyDSL)的同类算子;相对性能 X 的定义见 §0(>100% = hpc-ops 更快,越大越好);'领先' = 单个形状上 X ≥ 100.5%;'快出现在哪些形状' 里 `B∈{1}(全部 {1,2,…})` 表示领先的形状都落在 B=1,括号内是该维度的全部取值。

**从未领先的(算子,参考):** `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) 对 AITER、`attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) 对 FlyDSL、`gemm_bf16xfp32`(单次参考口径) 对 FlyDSL、`count_and_gather`(对纯排序参考) 对 FlyDSL、`topk`(对 `top_k_per_row_prefill`) 对 AITER。

### B. 基本持平(几何平均在 ±5% 内,95%–105%)

| 算子(注册名与变体) | 对哪个参考库 | 对参考库的相对性能:几何平均 | 比参考库快的形状数 n/N | 对参考库的相对性能:最差 case(形状) | 口径 |
|---|---|---|---|---|---|
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale)(§3.7) | FlyDSL | 97% [慢 3%] | 17/60 | 67% [慢 33%](mtp=2 B=64 ctx=2048) | AITER HIP fp8 精度较低;对 AITER 的最好 case 是对其 HIP 路径,同形状 FlyDSL 更快 |
| `fuse_moe_blockwise`(§5.2) | AITER | 105% [快 5%] | 10/33 | 81% [慢 19%](E=32 T=4) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| `fuse_moe_blockwise`(§5.2) | FlyDSL | 96% [慢 4%] | 8/22 | 73% [慢 27%](E=128 T=1024) | FlyDSL 为估算(含 AITER 多出的排序与两次量化 kernel,扣掉后 T≤256 的领先大部分消失);E=256 无 FlyDSL |
| `fuse_ihc_pre`(§6) | AITER | 105% [快 5%] | 4/6 | 83% [慢 17%](B=128 hc=4 H=4096) | 接口不同,类比 |
| `fuse_ihc_post`(§6) | AITER | 98% [慢 2%] | 1/6 | 94% [慢 6%](B=4096 hc=4 H=4096) | 接口不同,类比 |
| `fuse_ihc_post_pre`(§6) | AITER | 101% [快 1%] | 3/6 | 84% [慢 16%](B=4096 hc=4 H=6144) | 接口不同,类比 |
| `act_mul_and_quant`(§8) | AITER | 100% [持平] | 2/4 | 96% [慢 4%](rows=32768 inter=4608) | 同约定 |
| `masked_act_mul_and_quant`(对 AITER 稠密)(§8) | AITER | 104% [快 4%] | 3/3 | 104% [快 4%](E=32 cap=336 inter=2048 valid=10752 (full)) | AITER 无 mask |
| `masked_act_mul_and_blockwise_quant`(§8) | AITER | 101% [快 1%] | 1/3 | 97% [慢 3%](E=32 cap=336 inter=2048 valid=10752 (full)) | 同约定 |
| `scaled_fp8_quant`(对 static)(§8) | AITER | 103% [快 3%] | 4/5 | 100% [持平](rows=16384 H=4096) | 逐位一致 |

图例:每行 = 一个 hpc-ops 算子对一个参考库;n/N = N 个形状中有 n 个 hpc-ops 更快;X 的定义同上。

### C. 我们落后的地方(几何平均 < 95%;保留最差 case 与原因)

| 算子(注册名与变体) | 对哪个参考库 | 对参考库的相对性能:几何平均 | 比参考库快的形状数 n/N | 对参考库的相对性能:最差 case(形状) | 原因 | 口径 |
|---|---|---|---|---|---|---|
| `count_and_gather`(对纯排序参考)(§5.4) | FlyDSL | 25% [慢 75%] | 0/4 | 7% [慢 93%](S=16384 K=8 E=256 H=7168) | 口径问题而非落后:参考只做排序,我们还做 gather | 口径不同:参考只排序,我们还做 gather(对我们不利) |
| `count_and_gather`(对纯排序参考)(§5.4) | AITER | 27% [慢 73%] | 2/12 | 4% [慢 96%](S=16384 K=8 E=256 H=7168) | 口径问题而非落后:参考只做排序,我们还做 gather | 口径不同:参考只排序,我们还做 gather(对我们不利) |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale)(§3.4) | AITER | 58% [慢 42%] | 0/15 | 52% [慢 48%](B=1 S=4096) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销(我们读 paged cache,参考读连续张量) | 对 per-tensor 参考,类比 |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale)(§3.4) | FlyDSL | 62% [慢 38%] | 0/15 | 57% [慢 43%](B=1 S=1024) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销(我们读 paged cache,参考读连续张量) | 对 per-tensor 参考,类比 |
| `topk`(对 `topk_select`)(§10) | AITER | 66% [慢 34%] | 1/9 | 32% [慢 68%](M=1024 N=32768 k=2048) | 缺 LDS 原子与显式 wave 扫描(status 第 27 节,推断) | 同约定 |
| `topk`(对 `top_k_per_row_prefill`)(§10) | AITER | 72% [慢 28%] | 0/9 | 51% [慢 49%](M=1024 N=32768 k=2048) | 缺 LDS 原子与显式 wave 扫描(status 第 27 节,推断) | FlyDSL 无对应 |
| `gemm_bf16xfp32`(单次参考口径)(§4.5) | AITER | 74% [慢 26%] | 3/14 | 36% [慢 64%](n=2048 K=4096 m=32768) | 我们做两次 GEMM 取 fp32 精度,参考一次;不是同口径 | 我们 2 次 GEMM 得 fp32 精度,参考 1 次;对 AITER 的 3 个领先是对其'没有调优配置'的兜底路径(hipBLASLt / skinny kernel) |
| `gemm_bf16xfp32`(单次参考口径)(§4.5) | FlyDSL | 75% [慢 25%] | 0/14 | 50% [慢 50%](n=2048 K=4096 m=32768) | 我们做两次 GEMM 取 fp32 精度,参考一次;不是同口径 | 我们 2 次 GEMM 得 fp32 精度,参考 1 次;对 AITER 的 3 个领先是对其'没有调优配置'的兜底路径(hipBLASLt / skinny kernel) |
| `fused_sampler`(temperature,对 `greedy_sample`)(§11) | AITER | 82% [慢 18%] | 4/8 | 23% [慢 77%](B=256 V=120832 bfloat16) | argmax 下限,语义不同,不是同类比较 | 语义不同:argmax 下限 |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale)(§3.8) | AITER | 84% [慢 16%] | 10/60 | 58% [慢 42%](mtp=2 B=64 ctx=2048) | mtp=2 与大 batch 需要 K/V 直入 MFMA 寄存器等更底层的控制(status 第 27 节,推断) | AITER 行为 per-tensor 类比 |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale)(§3.3) | AITER | 85% [慢 15%] | 2/15 | 77% [慢 23%](B=2 S=16384) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销(我们读 paged cache,参考读连续张量) | 参考非分页 |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache)(§3.2) | FlyDSL | 85% [慢 15%] | 1/15 | 79% [慢 21%](B=1 S=4096) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销(我们读 paged cache,参考读连续张量) | 参考非分页 |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache)(§3.2) | AITER | 86% [慢 14%] | 2/15 | 77% [慢 23%](B=1 S=4096) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销(我们读 paged cache,参考读连续张量) | 参考非分页 |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale)(§3.8) | FlyDSL | 90% [慢 10%] | 7/60 | 73% [慢 27%](mtp=2 B=64 ctx=2048) | mtp=2 与大 batch 需要 K/V 直入 MFMA 寄存器等更底层的控制(status 第 27 节,推断) | AITER 行为 per-tensor 类比 |
| `gated_mla_gemm`(§4.6) | AITER | 90% [慢 10%] | 1/6 | 78% [慢 22%](N=16384 K=6144 m=16384) | m≤256 已调优,m≥1024 仍落后 17%–22%(受限于该编译器能稳定构建的 tile / 调度) | 参考 = GEMM + torch 门控;领先主要来自省掉参考的门控 kernel,对 AITER 单纯 GEMM 在 m≥1024 仍落后(m=1024 约 67%),只有 m=256 例外 |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V)(§3.1) | FlyDSL | 91% [慢 9%] | 1/15 | 85% [慢 15%](B=1 S=4096) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销 | 同约定 |
| `gated_mla_gemm`(§4.6) | FlyDSL | 91% [慢 9%] | 2/6 | 81% [慢 19%](N=16384 K=6144 m=16384) | m≤256 已调优,m≥1024 仍落后 17%–22%(受限于该编译器能稳定构建的 tile / 调度) | 参考 = GEMM + torch 门控;领先主要来自省掉参考的门控 kernel,对 AITER 单纯 GEMM 在 m≥1024 仍落后(m=1024 约 67%),只有 m=256 例外 |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V)(§3.1) | AITER | 91% [慢 9%] | 2/15 | 83% [慢 17%](B=1 S=4096) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销 | 同约定 |
| `attention_decode_bf16`(bf16,decode 阶段)(§3.6) | AITER | 92% [慢 8%] | 16/60 | 66% [慢 34%](mtp=2 B=1 ctx=16384) | mtp=2 与大 batch 需要 K/V 直入 MFMA 寄存器等更底层的控制(status 第 27 节,推断) | FlyDSL 无 bf16 decode |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale)(§3.3) | FlyDSL | 92% [慢 8%] | 1/15 | 87% [慢 13%](B=2 S=8192) | Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理(status 第 28 节,推断);paged 另有分页开销(我们读 paged cache,参考读连续张量) | 参考非分页 |
| `reduce`(§5.5) | FlyDSL | 93% [慢 7%] | 1/5 | 80% [慢 20%](S=64 K=8 H=7168) | 小 S(S=64)落后,原因未分析 | K=8 时 AITER 退化为 torch.sum;K=4 S=4096 的领先落在 MALL 常驻的工作集上,K=8 大 S 比 torch.sum 慢约 11% |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale)(§3.7) | AITER | 94% [慢 6%] | 17/60 | 60% [慢 40%](mtp=2 B=64 ctx=2048) | mtp=2 与大 batch 需要 K/V 直入 MFMA 寄存器等更底层的控制(status 第 27 节,推断) | AITER HIP fp8 精度较低;对 AITER 的最好 case 是对其 HIP 路径,同形状 FlyDSL 更快 |

图例:每行 = 一个 hpc-ops 算子对一个参考库,几何平均 < 95% 即 hpc-ops 整体更慢;'原因'一栏带'(推断)'的是判断而不是实验结论。

几何平均掩盖分布:同一算子内部常常小形状更快、大形状更慢;分区间的领先计数见 §1 末尾的分维度表与 §1A。

### 已知缺口(用最新数据刷新;原因栏引用维护者内部笔记 `hpcops_status.md` 第 27/28 节(不在仓库里),标注"推断"的是未经实验证实的判断)

| 缺口(算子 / 形状范围) | 当前数据(相对性能均为对参考库的 X,>100% = hpc-ops 更快) |
|---|---|
| attention prefill 算子的大序列形状(S≥8192) | `attention_prefill_bf16` 对 AITER 的相对性能 84% [慢 16%] – 86% [慢 14%](几何平均 85% [慢 15%]);`attention_with_kvcache_prefill_bf16`(paged)对 AITER 78% [慢 22%] – 80% [慢 20%];`attention_with_kvcache_prefill_fp8`(K/V per-tensor)对 AITER 77% [慢 23%] – 79% [慢 21%];`attention_with_kvcache_prefill_fp8`(K per-token,全部形状)对 AITER per-tensor 算子的类比 52% [慢 48%] – 87% [慢 13%];roofline bf16 ≤ 62%、fp8 ≤ 46%。已知原因(status 第 28 节):Triton 路线缺 AITER 式三 cluster 调度与 masked 尾部处理,K 转置加载已合入,再抠估计 <5%(推断)。 |
| `attention_decode_bf16` 的 mtp=2 形状 | 对最快 AITER:mtp=0 几何平均 96% [慢 4%](最差 79% [慢 21%]),mtp=2 几何平均 87% [慢 13%](最差 66% [慢 34%])。mtp=2 最弱的是 B=1 与 B≥64(见 §3.6–§3.8 的 (mtp, B) 分组表);根因按 status 第 27 节是需要 K/V 直入 MFMA 寄存器等更底层的控制(推断)。 |
| `attention_decode_fp8`(K per-tensor) 的 mtp=2 形状 | 对最快 AITER:mtp=0 几何平均 99% [慢 1%](最差 78% [慢 22%]),mtp=2 几何平均 90% [慢 10%](最差 60% [慢 40%]);对 FlyDSL:mtp=0 106% [快 6%],mtp=2 89% [慢 11%](最差 67% [慢 33%])。 |
| `attention_decode_fp8`(K per-token) 的 mtp=2 形状 | 对最快 AITER:mtp=0 几何平均 91% [慢 9%](最差 67% [慢 33%]),mtp=2 几何平均 77% [慢 23%](最差 58% [慢 42%]);对 FlyDSL:mtp=0 96% [慢 4%],mtp=2 84% [慢 16%](最差 73% [慢 27%])。 |
| `group_gemm_blockwise_fp8`(G=1 稠密)大 m 形状 | 权重 4096×7168、m≥1024(冷权重)对最快 AITER 后端 75% [慢 25%] – 86% [慢 14%];roofline 中位 48%。AITER 最快后端为预混洗权重的 CK/汇编。 |
| `fuse_moe_blockwise` | 对两者中更快者几何平均 93% [慢 7%],最差 73% [慢 27%](E=128 T=1024);roofline 89% / 106% (33/33 行有效);T≥1024 的 roofline 中位 32%,同形状 per-tensor 为 47%(blockwise 大 T 比自家 per-tensor 离 roofline 更远,与 status 第 27 节一致)。 |
| `gated_mla_gemm` | 对 AITER+门控 78% [慢 22%] – 117% [快 17%],对 FlyDSL+门控 81% [慢 19%] – 105% [快 5%];roofline 55% / 80% (6/6 行有效)。m≤256 已调优(提交 `0ad1086`),m≥1024 仍落后。 |
| `topk` | 对 `top_k_per_row_prefill` 51% [慢 49%] – 93% [慢 7%]、对 `topk_select` 32% [慢 68%] – 136% [快 36%];M≤64 的行对两者最差 44% [慢 56%];全部形状最差 32% [慢 68%](M=1024 N=32768 k=2048,对 topk_select);带宽占比有效行 41% / 41% (1/9 行有效);含无效行的中位 11%(含延迟受限/小工作集行,仅供参考)。缺 LDS 原子与显式 wave 扫描(status 第 27 节,推断)。 |
| iHC(`fuse_ihc_*`)对 AITER `mhc_*` 慢于 95% 的形状 | fuse_ihc_pre B=128 hc=4 H=4096 83% [慢 17%];fuse_ihc_post_pre B=4096 hc=4 H=6144 84% [慢 16%];fuse_ihc_post_pre B=16384 hc=4 H=6144 90% [慢 10%];fuse_ihc_post B=4096 hc=4 H=4096 94% [慢 6%]。其中 H=6144 的 `fuse_ihc_post_pre` 最明显(接口不同,类比;status 第 27 节记录的 iHC H=6144 缺口只在 `post_pre` 上还能看到)。 |
| `gemm_bf16xfp32` | 单次参考口径 36% [慢 64%] – 146% [快 46%](对 AITER),但我们做两次 GEMM 取 fp32 精度;对 2×AITER 类比几何平均 148% [快 48%]。 |

图例:每行 = 一个 hpc-ops 算子在某个形状范围上落后(或值得注意)的情况,'当前数据'里的相对性能都是 hpc-ops 对参考库同类算子的 X(定义见 §0.3),括号里的'最差'= 该范围内最差的一个形状;带'(推断)'的原因是判断而不是实验结论。

### 离 roofline 的距离(有效行中位数,从远到近)

下表按离上限的距离从远到近排序;判断改进的优先级时还要看算子在推理中的体量(体量为推断,没有端到端测量):attention prefill 算子 / 分组 GEMM / MoE 体量最大;表尾的小 kernel(`reduce`、rmsnorm、`fuse_ihc_post` 等)已接近带宽上限,绝对耗时也小。

| 算子(注册名与变体) | 详情节 | roofline 利用率:中位 / 最高(有效行数) | 受限类型 |
|---|---|---|---|
| `stem_oam_gemm` | §12 | 14% / 34% (3) | 计算 3 |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K per-token scale) | §3.4 | 26% / 32% (15) | 计算 15 |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,冷权重) | §4.1 | 29% / 52% (27) | 计算 12/访存 24 |
| `attention_with_kvcache_blocksparse_prefill_fp8`(fp8,prefill 阶段,块稀疏) | §3.5 | 36% / 42% (12) | 计算 12 |
| `attention_with_kvcache_prefill_fp8`(fp8,prefill 阶段,K/V per-tensor scale) | §3.3 | 37% / 46% (15) | 计算 15 |
| `fuse_moe_mxfp8` | §5.3 | 39% / 86% (9) | 计算 4/访存 6 |
| `group_gemm_blockwise_fp8`(G=1 稠密 blockwise fp8 GEMM,热权重) | §4.1 | 41% / 52% (12) | 计算 12/访存 24 |
| `fuse_ihc_pre` | §6 | 47% / 50% (3) | 访存 6 |
| `gemm_bf16xfp32`(单次参考口径) | §4.5 | 47% / 60% (5) | 计算 5/访存 9 |
| `attention_with_kvcache_prefill_bf16`(bf16,prefill 阶段,paged KV cache) | §3.2 | 51% / 58% (15) | 计算 15 |
| `attention_prefill_bf16`(bf16,prefill 阶段,连续 Q/K/V) | §3.1 | 53% / 62% (15) | 计算 15 |
| `gated_mla_gemm` | §4.6 | 55% / 80% (6) | 计算 3/访存 3 |
| `fuse_ihc_head` | §6 | 58% / 59% (3) | 访存 6 |
| `group_gemm_blockwise_fp8`(分组 GEMM,blockwise fp8) | §4.3 | 59% / 97% (10) | 计算 4/访存 6 |
| `attention_decode_fp8`(fp8,decode 阶段,K per-token scale) | §3.8 | 60% / 95% (59) | 访存 60 |
| `group_gemm_blockwise_fp8`(分组 GEMM 扫描,只有 roofline) | §4.4 | 62% / 98% (15) | 计算 5/访存 10 |
| `fuse_ihc_post_pre` | §6 | 64% / 70% (4) | 访存 6 |
| `group_gemm_pertensor_fp8`(分组 GEMM,per-tensor fp8) | §4.2 | 65% / 102% (10) | 计算 4/访存 6 |
| `group_gemm_pertensor_fp8`(分组 GEMM 扫描,只有 roofline) | §4.4 | 67% / 102% (15) | 计算 5/访存 10 |
| `group_gemm_fp8`(旧入口) | §4.4 | 67% / 102% (15) | 计算 5/访存 10 |
| `attention_decode_fp8`(fp8,decode 阶段,K per-tensor scale) | §3.7 | 74% / 98% (58) | 访存 60 |
| `attention_decode_bf16`(bf16,decode 阶段) | §3.6 | 80% / 106% (60) | 访存 60 |
| `reduce` | §5.5 | 87% / 120% (3) | 访存 5 |
| `fuse_moe_blockwise` | §5.2 | 89% / 106% (33) | 计算 4/访存 29 |
| `fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) | §5.1 | 95% / 108% (33) | 计算 4/访存 29 |
| `fuse_ihc_post` | §6 | 99% / 102% (4) | 访存 6 |
| `fused_rmsnorm_with_scale`(对 bf16 输出) | §9 | 104% / 105% (3) | 访存 12 |
| `fused_rmsnorm_with_scale`(对动态量化) | §9 | 104% / 105% (3) | 访存 12 |

图例:每行 = 一个 hpc-ops 算子(变体);'roofline 利用率' = 理想耗时 ÷ 实测耗时(§0),只统计有效行,括号里是有效行数;受限类型 = 该算子的形状里计算受限/访存受限各有几个;表按中位数从小到大(离硬件上限从远到近)排列。

接近上限(中位 ≥ 75%):`attention_decode_bf16`(bf16,decode 阶段) 80%;`reduce` 87%;`fuse_moe_blockwise` 89%;`fuse_moe`(= `fuse_moe_pertensor_fp8`,per-tensor fp8) 95%;`fuse_ihc_post` 99%;`fused_rmsnorm_with_scale`(对 bf16 输出) 104%;`fused_rmsnorm_with_scale`(对动态量化) 104%。

## 15. 如何复现

(面向复现者与维护者:提交哈希、编译器补丁和命令行都在本节;只想读结果可跳过。)本节说明这些数字依赖哪些代码:hpc-ops 的哪些提交、FlagTree 的哪些 PR,以及逐步命令。benchmark 驱动脚本、空闲门控和本文的生成脚本都在 [`benchmark/amd/`](README.md)(见 §17):hpc-ops 取自仓库的 `build/lib.*`,AITER 与 FlyDSL 的源码目录用命令行参数 `--aiter-path`、`--flydsl-path` 传入,不写死任何本机路径。

### 15.1 hpc-ops 提交(分支 `amd_impl`,HEAD `34544d5`)

除 STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32` 四个算子(在含 `7453963`、`ffece37`、`0ad1086`、`0d7501b` 的树上重测;这四个提交只改 `oam.py`、`prefill_fp8.py`、`gemm.py` 三个文件)外,测量用的源码树就是 `34544d5`(树 id `f59ecc6ada20…`,与改写历史前的 `60d3d5a`、`8695ff9` **逐字节相同**:三者的 `git rev-parse <h>^{tree}` 一致,所以旧报告里的哈希指同一份代码;历史经 filter-branch 改写,**哈希与旧笔记不同**)。`origin/amd_impl` 的远端头已核对为 `34544d5`(`git ls-remote origin refs/heads/amd_impl`)。`build/lib.*/hpc` 下的 `hpc/*.py` 与 `src/*/amd/*.py` 与该树逐文件 `cmp` 一致。

| 提交 | 改了什么 | 影响的算子 / 数字(取自提交说明) |
|---|---|---|
| [`6c50159`](https://github.com/zhangnju/hpc-ops/commit/6c50159) | speed up act_mul_and_quant and fused_rmsnorm_with_scale:一维 grid、`.cg` 加载、512 宽单 wave tile(512 整除 4608/7168/12288,旧配置把 4608 补到 8192);masked 变体把 expert 作为 grid 坐标;rmsnorm H=5120 拆 4096+1024 | `act_mul_and_quant`、`masked_act_mul_and_quant`、`masked_act_mul_and_blockwise_quant`、`fused_rmsnorm_with_scale`;4096 行×inter 4608:24.3→17.5 µs,32768 行 196.8→126.2 µs(与 AITER `scaled_silu_and_mul` 持平);输出逐位一致 |
| [`fdb9e0e`](https://github.com/zhangnju/hpc-ops/commit/fdb9e0e) | rework the FP8 group GEMM paths (blockwise, UE8M0, small m):稠密小 m blockwise kernel(K≤2048 不用 split-K)、256×256 tile ms4、融合/pingpong 变体、WIDE_W(>2 GiB 权重单 kernel)、UE8M0 scaled-MFMA 路径,移除所有 `HPC_AMD_*` 环境开关 | `group_gemm_blockwise_fp8`、`group_gemm_pertensor_fp8`/`group_gemm_fp8`;冷权重 7168×2048 m≤64:15.7→7.3 µs;稠密小 m 对 AITER 的优势来自这里 |
| [`28c7237`](https://github.com/zhangnju/hpc-ops/commit/28c7237) | speed up the fused MoE routing, gather and decode paths:gather 按 8/4 字节字、每 lane 16 字节;大专家数用三 launch 稳定计数排序(与旧稳定排序逐位一致);stage1(gather+GEMM+SwiGLU)独立文件,T≤64 解码专用路径 | `count_and_gather`(S=16384,E=256,H=7168:620→286 µs)、`fuse_moe_pertensor_fp8`(E=256 T=1:179→70 µs,E=32 T=1:111→61 µs)、`fuse_moe_blockwise` 窄 stage1(T≤8) |
| [`ea1eeb4`](https://github.com/zhangnju/hpc-ops/commit/ea1eeb4) | speed up the prefill attention kernels:一维 tile-major grid(最重的因果 tile 先发)、跨 8 XCD 的 head 重映射、fp8 per-tensor 路径用异步拷贝(128×128 tile,4 warp,2 stage)、bf16 以 [D,BN] 转置指针加载 K | `attention_prefill_bf16`、`attention_with_kvcache_prefill_bf16/fp8`;bf16 1×8192 732→977 TF、1×32768 964→1130 TF(K 转置约占 4%);fp8 per-tensor B1 q8192 992→1475 TF;fp8 per-token 669→976 TF。**fp8 per-tensor 这部分依赖 FlagTree PR03**(见下) |
| [`903cd7a`](https://github.com/zhangnju/hpc-ops/commit/903cd7a) | speed up the decode attention kernels:split-KV combine 去掉串行依赖链、masked/unmasked 分段并剥离无掩码迭代、重调 `decode_plan`;fp8 per-token K 的慢来自 `waves_per_eu=4` 下的寄存器溢出,改规则并用小 fp32 MFMA 广播 scale | `attention_decode_bf16`、`attention_decode_fp8`;B=1 ctx=16K bf16 30.7→19.3 µs、fp8 28.6→18.5 µs;per-token B=64 kv=8192 358→151 µs |
| [`190ee67`](https://github.com/zhangnju/hpc-ops/commit/190ee67) | speed up topk (resident rows, float search, larger candidate pool):短行驻留寄存器的 resident kernel、float 空间阈值搜索(NaN/inf 行回退 key 空间)、候选池 128→512 行并切分高 launch | `topk`(M=1024 N=32768 k=2048:216→97 µs,N=131072:372→241 µs;M≤128 不变) |
| [`134ffa9`](https://github.com/zhangnju/hpc-ops/commit/134ffa9) | speed up rope_norm_store_kv and add an optional clear_tail:先跑 cache 尾部清零 program 并拆更多 program、fp8 split-K 标志在 rope kernel 内清零、行/norm 权重提前加载;新增可选 `clear_tail`(默认 True 保持语义) | `rope_norm_store_kv`、`rope_norm_store_kv_fp8`;decode req=64 (64/8 头) 8.6→4.5 µs;`clear_tail=False` req=1024 46.8→9.4 µs(CUDA 侧仅加 schema,False 会报错) |
| [`34544d5`](https://github.com/zhangnju/hpc-ops/commit/34544d5) | speed up the iHC kernels at hidden size 6144 and drop HPC_TRITON_USE_TLE:H=6144 用行组 head 路径与 `_pre_head_tiled_kernel`(4096+2048 无掩码 tile、4 warp);删除 `HPC_TRITON_USE_TLE` 环境变量 | `fuse_ihc_head`(H=6144 B=1024 37.7→26.9 µs,B=4096 136.7→74.0 µs)、`fuse_ihc_pre`、`fuse_ihc_post_pre`(H=6144 B=4096 347→205 µs) |
| [`a44cc6b`](https://github.com/zhangnju/hpc-ops/commit/a44cc6b) | style: format the Python sources with black:仅格式化(AST 不变) | 不改变性能(见 §0:提交前后同树逐字节相同) |
| [`7453963`](https://github.com/zhangnju/hpc-ops/commit/7453963) | speed up the OAM gemm and the q/kv prep kernels (STEM):完全在因果对角线上方的 tile 直接写 -inf 并跳过 K 循环;操作数下标钳位,K 循环无掩码加载;一维 grid + XCD 感知的 tile 顺序;按 64×64 tile 数选 tile 尺寸(64×64 / 64×128×128 / 128×128×64);prep_q、prep_kv 改用 [8,16,128] 三维加载直接求和(避免经 LDS 的布局转换归约) | `stem_oam_gemm`(B=1 S=32768 18.6→17.5 µs,B=4 S=16384 26.2→16.9 µs,S=131072 232→109 µs)、`stem_oam_prep_varlen_q`(减少 58%–62%)、`stem_oam_prep_paged_kv`(减少 24%–41%)、`stem_paged_kv`(减少 29%–53%);`stem_tpd` 未改;`qflat` 最多差 1 个 bf16 ulp,`kflat`/`vbias` 逐位一致 |
| [`ffece37`](https://github.com/zhangnju/hpc-ops/commit/ffece37) | compact the block mask and pipeline the block-sparse fp8 prefill:新增 `_active_cols` 小 kernel 把每行 128×128 掩码压成按序的活动 KV 列表;专用块稀疏 kernel 按计数循环先跑无掩码步再跑少数带掩码步并提前预取下一列;tile 沿用稠密 per-tensor(128 宽、异步拷贝、`waves_per_eu=2`);页号读取加可选的 `UNIFORM_PAGE`(BN 整除页大小时用标量);per-token K 用 64 宽 3 stage;稠密 kernel 去掉掩码参数 | `attention_with_kvcache_blocksparse_prefill_fp8`(两种变体):耗时减少 32%–71%(15 个形状),占 fp8 上限 20%–27% → 36%–42%(keep=1);per-token K 输出与之前逐位一致;稠密 fp8 prefill 同卡 A/B 无差别(±0.1%) |
| [`0ad1086`](https://github.com/zhangnju/hpc-ops/commit/0ad1086) | tune gated_mla_gemm tiles and drop the K mask on the fast path:按 m 分 4 档(≤128、≤256、≤512、>512)选 (BM, BN, BK, warps, stages, GROUP_M);BK 整除 K 时用无 K 掩码的 kernel,否则回退原带掩码 kernel;>512 档 GROUP_M 16→8 | `gated_mla_gemm`(N=16384 K=6144):m=16 51.6→45.6 µs、m=64 56.4→48.1 µs、m=256 105.7→78.4 µs、m≥1024 提升 0.5%–3.8%;数值与之前一致(相对 L2 误差 4 位有效数字不变) |
| [`0d7501b`](https://github.com/zhangnju/hpc-ops/commit/0d7501b) | tune the gemm_bf16xfp32 ROCm tile and split-K tables:`_bf16xfp32_config` 改为按 m 分档的两张表(窄 n≤512、宽 n>512),每行 (m 上界, BM, BN, BK, warps, split_k);大 m 用 256×128×64 8 warp,小 m 用更深的 split-K;删除未使用的 `_num_cus`;kernel 本体和数值不变 | `gemm_bf16xfp32`:14 个形状全部变快(耗时减少 0.4%–35%,n=2048 m=256 30.2→19.7 µs),对 AITER 单次参考几何平均 65% → 74%;相对 L2 误差约 2.5e-6 不变 |

图例:每行 = 一个 hpc-ops 提交(哈希链到 GitHub);'影响的算子 / 数字'里的耗时、TFLOPS 是提交说明里记录的**单个算子**优化前后的数字(形状见该格),不是模型级收益。

前 8 个性能提交加 1 个格式化提交都在 2026-12-16 的同一天,后 4 个(STEM、块稀疏 fp8 prefill、`gated_mla_gemm`、`gemm_bf16xfp32`)在 2026-12-18 摘进 `amd_impl`;此前 2026-12-10 还有 6 个小性能提交:[`f49bf54`](https://github.com/zhangnju/hpc-ops/commit/f49bf54)(topk gather 配置按 launch 宽度选择)、[`9ae10eb`](https://github.com/zhangnju/hpc-ops/commit/9ae10eb)(从设备检测 XCD 数)、[`c20a311`](https://github.com/zhangnju/hpc-ops/commit/c20a311)(小 MoE batch 单 kernel 路由)、[`9f55cad`](https://github.com/zhangnju/hpc-ops/commit/9f55cad)(分组 GEMM 权重分窗避开 >2 GB 慢路径)、[`7fa57d4`](https://github.com/zhangnju/hpc-ops/commit/7fa57d4)(分组 GEMM 激活/输出按 2 GB 分窗、XCD 均衡)、[`9712588`](https://github.com/zhangnju/hpc-ops/commit/9712588)(prefill 内因果 KV 循环拆分)。算子的功能提交(`feat(amd): add ...`)在更早的历史里,按算子见 `git log amd_impl -- src/<op>/amd`。各算子的"提速来自哪个提交"见上表最后一列;一个算子的最终数字是这些提交的累计结果。

### 15.2 FlagTree 编译器(上游 `flagos-ai/FlagTree` 的 `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057))

测量编译器 = 上游 `e9c0b247fe61a2e0b2b73692ee84d2c7c35dc72a`(2026-12-16 的 main)按顺序 cherry-pick PR01、PR03、PR08、PR09,本地分支 `repro-pr1-3-8-9`,头 `1beacc879`(12 个提交,无冲突),版本 `0.8.0+amd.git1beacc87`,`libtriton.so` md5 `c26f885e4a506aca6de1c4257d16ab71`,快照目录 `final_cmp/repro_pr1_3_8_9/compiler/triton`(测量时通过 `PYTHONPATH=…/compiler` 使用)。**不包含** PR02、PR04、PR05、PR06(PR05 已提交 #2051,但没参与本次测量)。**#1984、#1985、#2049 已合并进 FlagTree main**(合并提交 `92ffd056d`、`2f003bd86`、`b733a5c0d`),所以以后可以直接用包含这两个合并提交的 main,再 cherry-pick #2057;下面的步骤仍然有效(`pull/N/head` 仍可取)。含这两个合并提交的最新 main 与测量编译器是否逐位相同没有验证。

| # | PR(GitHub) | fork 分支 / 头提交 | 提交数 | 在测量编译器里? | hpc-ops 对它的依赖 | 没有它会怎样 |
|---|---|---|---|---|---|---|
| PR01 | [#1985](https://github.com/flagos-ai/FlagTree/pull/1985) **已合并**(2026-12-17,main 上的合并提交 `2f003bd86`)[BACKEND] AMD membar: fix the async-copy WAR hazard in the async-wait barrier filter | `zhangnju/FlagTree:pr1-amd-membar-async-copy-war` @ `fdcb1cf3a` | 3(`ef53e6b7e`、`eee58b2fe`、`fdcb1cf3a`;测量编译器里对应 cherry-pick 为 `5a8c2ca1b`、`5b6a34d40`、`3b28c4244`,patch-id 相同) | 是 | 正确性/稳定性:修复 `num_stages≥4` + async copy 的写后读竞争(`128,64,4,4`、`128,32,4,4` 原版 42%–100% 运行出错,PR01 后 0/320)。**hpc-ops 生产配置(`128,64,4,2`)不依赖它**,性能 ±0.4% 内。 | 原版上生产 kernel 仍正确且逐位可重复、全部 3133 个测试通过;只有把 prefill 改成 4 stage 会静默出错。注:`256,64,8,4` 在 PR01 后仍有约 4–8% 运行出错(PR01 不修这个,见 PR08) |
| PR03 | [#1984](https://github.com/flagos-ai/FlagTree/pull/1984) **已合并**(2026-12-17,main 上的合并提交 `92ffd056d`)[BACKEND] AMD: padded LDS layouts for CDNA4 async copy (fp8, small tiles) and shared padded layout for multi-dot loads | `zhangnju/FlagTree:pr3-amd-padded-layout-cdna4-async-copy` @ `3c198fd44` | 7(4 个上游移植 #9074 #9442 #9544 #11890 + 共享 padded 布局 + 来源注释 + S=2048 代价修复 `3c198fd44`) | 是 | **唯一对性能必需的一项**:fp8 per-tensor prefill、per-tensor / blockwise 分组 GEMM、`fuse_moe` 大 T、`gated_mla_gemm` m=16384 的数字依赖它(`ds_bpermute` 32→0,LDS 约 +1.5%)。`Utility.cpp` 与 `LowerLoops.cpp` 两处必须一起,缺后者(只有 `Utility.cpp`)时 blockwise 分组 GEMM 失去异步拷贝流水,只达到两处改动都有时的 19% [慢 81%](早先研究 G8 N4096 K7168 m2048:2740 µs 对 496 µs)。 | 见下表"不含 PR03"。正确性与确定性不受影响(原版全部测试通过)。含 S=2048 代价修复后 bf16 prefill 的编译产物与原版逐位相同(原 PR03 在 S=2048 慢 2.1%) |
| PR08 | [#2049](https://github.com/flagos-ai/FlagTree/pull/2049) **已合并**(2026-12-18,main 上的合并提交 `b733a5c0d`)[BACKEND] AMD BlockPingpong: make 8-warp chained-dot async waits cover both warp groups' copies | `zhangnju/FlagTree:pr8-amd-blockpingpong-8warp-async-wait` @ `05daa6e38` | 1(测量编译器里为 `05a720a79`,patch-id 相同;提交时单独基于 `e9c0b247f`,与 PR01 无文件依赖) | 是 | 正确性:修复 `256,64,8,4` 在 PR01 后残留的错误结果(120/640 → 0/640)。**非 hpc-ops 生产配置**,对生产性能无影响。 | 原版/仅 PR01 上 `256,64,8,x` 配置仍有错误结果;hpc-ops 不使用这些配置 |
| PR05 | [#2051](https://github.com/flagos-ai/FlagTree/pull/2051) [BACKEND] AMD BlockPingpong: port upstream correctness fixes (masked loads, LDS race, scaled dots, dot dominance, num_stages) | `zhangnju/FlagTree:pr5-amd-blockpingpong-correctness` @ `5137e797e` | 1(压成一个提交,树与原 6 个提交的末端 `174f67ce7` 逐字节相同:5 个上游移植 #8906 #9027 #11208 #10585 #11765 + 来源注释) | **否**(未包含在测量编译器里) | 正确性移植;生产 prefill 三个配置的 ISA 不变(CPU 编译验证),**未在 GPU 上计时**。 | 无已知影响(推断:生产 kernel 不走这些路径) |
| PR09 | [#2057](https://github.com/flagos-ai/FlagTree/pull/2057) [BACKEND] AMD range analysis: use the smallest lower bound for the loop trip count estimate | `zhangnju/FlagTree:pr9-amd-range-analysis-trip-count` @ `5010cd231`;测量编译器里为 `1beacc879`(patch-id `192a1d9b12f1`) | 1 | 是 | 改变 `128,64,4,2`(bf16 prefill 生产配置)的编译产物(ISA 在 56 个 kernel 里只有 3 个 prefill kernel 与基线不同;bf16 prefill 的 SGPR 溢出 21→16);修复 `256,64,8,2/3` 的确定性错误行(非生产配置) | A/B(A0=干净上游、A=PR01+PR03+PR08、B=再加 PR09,8 轮交替,对照噪声 ±0.3%):bf16 prefill 持平或快 0%–2.0%;kv-cache bf16 prefill 1×4096 慢 2.1%、1×2048 慢 0.5%、1×8192 起快 0.4%–0.6%;fp8 per-tensor prefill 1×4096–1×32768 慢 0.7%–1.1%、2×8192 快 2.5%;decode、分组 GEMM、per-token prefill 的 ISA 不变。此前相对旧基线的 1.3%–2.5% 偏慢在干净上游上复现不出来,推断来自旧基线编译器的差异(未重建旧基线验证) |

图例:每行 = 一个 FlagTree(Triton 编译器)补丁 PR;'在测量编译器里?'= 本文的数字是否用含它的编译器测的;'没有它会怎样'描述不含该补丁时的影响,性能数字都是单个算子的耗时比,不是模型级影响。

**PR09 已提交为 [#2057](https://github.com/flagos-ai/FlagTree/pull/2057),尚未合并。**补丁文件(同一提交,方便离线应用):[`benchmark/amd/data/patches/0001-AMD-RangeAnalysis-take-the-smallest-lower-bound-for-.patch`](data/patches/0001-AMD-RangeAnalysis-take-the-smallest-lower-bound-for-.patch),sha256 `e76917351afad69883ba52a8fab5645cb7da211f2daff4fc0909da5904f28617`(3 行改动 + lit 期望)。不打 PR09 时,PR01+PR03+PR08 的编译器与本报告数字的差别仅限于 `128,64,4,2` 的 prefill 编译产物,A/B 见上(最差慢 2.1%,出现在 kv-cache bf16 prefill 1×4096)。

**不含 PR03(上游原版)时的预期**(取自 `flagtree_prs/hw_validation/HW_VALIDATION.md` §5.2 与 `PR3_COST_FIX.md`,上游 main `310295e32` 上的 U 对 P3 实测;下表最后一列的相对性能 = 含 PR03 的耗时 ÷ 不含 PR03 的耗时 × 100,即不含 PR03 相对含 PR03 的性能):

| 算子与形状(attention 行的 1×8192×8192 = B×S×S 之类的测试配置,原始笔记里的写法) | 不含 PR03 耗时多 | 不含 PR03 相对含 PR03 的性能 |
|---|---|---|
| `attention_with_kvcache_prefill_fp8`(K/V per-tensor)1×8192×8192 | 16.4% | 86% [慢 14%] |
| `attention_with_kvcache_prefill_fp8`(K/V per-tensor)2×16384×16384 | 35.7% | 74% [慢 26%] |
| `attention_with_kvcache_prefill_fp8`(K/V per-tensor)4×1000×4000 | 35.3% | 74% [慢 26%] |
| `group_gemm_pertensor_fp8` G8 N4096 K7168 m/grp=2048 | 11.4% | 90% [慢 10%] |
| `group_gemm_pertensor_fp8` G32 N2048 K7168 m/grp=512 | 7.0% | 93% [慢 7%] |
| `group_gemm_pertensor_fp8` G64 N7168 K2048 m/grp=2048 | 5.9% | 94% [慢 6%] |
| `group_gemm_blockwise_fp8` G8 N4096 K7168 m/grp=2048 | 4.9% | 95% [慢 5%] |
| `group_gemm_blockwise_fp8` G32 N2048 K7168 m/grp=512 | 1.7% | 98% [慢 2%] |
| `group_gemm_blockwise_fp8` G64 N7168 K2048 m/grp=2048 | 3.8% | 96% [慢 4%] |
| `fuse_moe`(per-tensor)T=4096 | 2.3% | 98% [慢 2%] |

图例:每行 = 一个算子在一个形状上,分别用含 PR03 与不含 PR03 的编译器编译后的单次调用耗时之比;G = 组数、N×K = 每组权重形状、m/grp = 每组 token 数、T = token 数;'耗时多'越大表示没有 PR03 时越慢;这是算子级的耗时比,不是模型级的影响。

`attention_prefill_bf16`、`attention_with_kvcache_prefill_bf16`、`attention_with_kvcache_prefill_fp8`(K per-token)、`attention_decode_bf16` / `attention_decode_fp8`、`gemm_bf16xfp32`、`gated_mla_gemm`(m=16384 除外,约 2.6%)在原版上与本报告相差在约 ±1.5% 内;在含代价修复的 PR03 上 `attention_prefill_bf16` 的编译产物与原版逐位相同。即:**`attention_with_kvcache_prefill_fp8`(K/V per-tensor)、per-tensor/blockwise 分组 GEMM 与 `fuse_moe` 大 T 这些算子的数字在原版 FlagTree 上不可复现,需要 PR03**。

### 15.3 逐步命令

```bash
# 1) FlagTree:克隆上游并固定到 e9c0b247f,取 PR 头,按 PR01 → PR03 → PR08 的顺序 cherry-pick
git clone https://github.com/flagos-ai/FlagTree.git && cd FlagTree
git checkout -b repro-pr1-3-8-9 e9c0b247fe61a2e0b2b73692ee84d2c7c35dc72a
git fetch origin pull/1985/head:pr01 pull/1984/head:pr03 pull/2049/head:pr08
git cherry-pick $(git rev-list --reverse e9c0b247f..pr01)     # 3 个提交
git cherry-pick $(git rev-list --reverse e9c0b247f..pr03)     # 7 个提交
git cherry-pick $(git rev-list --reverse e9c0b247f..pr08)     # 1 个提交
git fetch origin pull/2057/head:pr09 && git cherry-pick $(git rev-list --reverse e9c0b247f..pr09)   # PR09 (#2057):也可 git fetch origin pull/2057/head;离线补丁见本仓库 benchmark/amd/data/patches/
# 2) 构建并确认导入的是这份 triton(ROCm 自带的 triton 会抢先被导入,必要时先卸载)
FLAGTREE_BACKEND=amd MAX_JOBS=96 pip install -e . --no-build-isolation -v
pip uninstall -y triton   # 仅当 site-packages 里残留 ROCm 官方 triton 时
python3 -c "import triton; print(triton.__file__, triton.__version__)"   # 应指向 FlagTree 源码目录,版本 3.6.0
# 3) hpc-ops(ROCm 后端只有 Python/Triton 源码,没有 .so)
git clone -b amd_impl https://github.com/zhangnju/hpc-ops.git && cd hpc-ops && git checkout 34544d5
make rocm                       # = HPC_BACKEND=rocm python3 setup.py build,生成 build/lib.*/hpc
python3 -m pytest -q $(ls tests/test_*.py | grep -v -E 'test_comm_amd|test_fuse_allreduce')   # 本机 3133 passed / 91 skipped(通信类需多进程,排除)
# 4) 重新跑三组 benchmark(用法、门控参数和输出格式见 benchmark/amd/README.md;rocm-smi 序号与 HIP 序号不一致,run_bench.py 按 PCI 总线号自动对应)
B=benchmark/amd; ARGS="--device 0 --out-dir bench_out --aiter-path <aiter-src> --flydsl-path <flydsl-src> --max-use 5"
for p in 1 2; do python3 $B/run_bench.py attention --pass $p $ARGS; done   # attention:prefill / blocksparse / decode,AITER 与 FlyDSL 同会话;两遍取最小值(第 1 遍先跑 reference 校验)
for p in 1 2 3; do python3 $B/run_bench.py gemm_moe --pass $p $ARGS; done  # GEMM / MoE:3 个 rep
for p in 1 2 3; do python3 $B/run_bench.py misc --pass $p $ARGS; done      # 杂项算子:3 遍
# 5) 重新生成本文与 CSV(不带 --raw-dir 时读本仓库自带的原始数据 benchmark/amd/data/raw,输出与本文一致)
python3 $B/report/gen_ops_perf_roofline.py --raw-dir bench_out --compare-csv $B/data/raw/compare_all.csv --catalog $B/data/raw/ops_catalog_34544d5.md --out /tmp/perf.md --csvdir /tmp/perf_csv
```

预期结果:本文所有"达到对方的 X%"在重跑后应落在 ±1% 的噪声带内(几何平均);单行(尤其 <10 µs 的小 kernel、topk、AITER 的 JIT 后端)可能波动 3–5%,以多遍最小值为准。AITER 首次调用每个算子会 JIT 编译(20 秒到 20 多分钟),缓存在 `~/.aiter/build`;计时前要等 JIT 结束。

### 15.4 AITER / FlyDSL 参考值怎么复现

- AITER:`<aiter-src>`,commit `300869ea28e54d093908bc405be1f13445f9fe15`,用 `--aiter-path <aiter-src>` 指定(或 `PYTHONPATH=<aiter-src>`);需额外安装 `psutil`、`tabulate`、`einops`。
- FlyDSL:源码 `<flydsl-src>`,commit `fb3664a827d080e073b252e5779abeaec278c30a`(工作树有无关未跟踪文件),用 `--flydsl-path <flydsl-src>` 指定(或 `PYTHONPATH=<flydsl-src>`),运行库为 PyPI wheel `flydsl==0.5.5`(预编译 MLIR 绑定,`pip install flydsl==0.5.5 --no-deps`)。
- torch `2.10.0+rocm7.2.4.lw.git3d3aa833`,Python `/opt/venv`。
- 对照函数逐个列在各节开头,调用方式见 `benchmark/amd/{attention,gemm_moe,misc}` 下的脚本:attention 的 `bench_prefill.py`、`bench_decode.py`;GEMM/MoE 的 `c1_dense.py`(稠密)、`c2_ggemm.py`、`c3_aiter_moe.py`、`c3_fly_moe.py`、`c3_fly_missing.py`、`c4_bf16.py`、`c5_mxfp8.py`;杂项的 `g_*.py`。
- 所有参考值与我们的数字在**同一会话、同一 GPU、同一计时方法、同输入**下重测(不复用旧数据)。

## 16. 可复现性与诚实说明

(本节与 §15、§17 面向要复现这些数字或维护这份报告的人;只想读结果的读者可跳过。)

**已端到端验证的:**
- 整合编译器(上游 `e9c0b247f` + [PR01 #1985](https://github.com/flagos-ai/FlagTree/pull/1985) + [PR03 #1984](https://github.com/flagos-ai/FlagTree/pull/1984) + [PR08 #2049](https://github.com/flagos-ai/FlagTree/pull/2049) + [PR09 #2057](https://github.com/flagos-ai/FlagTree/pull/2057))上重跑了 attention、GEMM/MoE、杂项三组全部 benchmark,并跑了完整测试(3133 passed / 91 skipped,与基线编译器相同),本文数字全部来自这次重跑。
- 每个 GitHub 永久链接的行号已对 `git show 34544d5:<path>` 逐个核对(必须落在 `def`/`class` 行);提交 `34544d5` 已确认在远端 `origin/amd_impl`。

**未验证 / 有限制的:**
- **PR09 已提交为 [#2057](https://github.com/flagos-ai/FlagTree/pull/2057),尚未合并;**A/B 结果见 §15.2;不打 PR09 的编译器(PR01+PR03+PR08)没有按本文所有 benchmark 重跑过。`attention_prefill_bf16` 算子在 B=1、S=4096–32768 的单次耗时比旧基线增加 1.3%–2.5%(相对旧基线的性能 98% [慢 2%] – 99% [慢 1%])在干净上游和不含 PR09 的编译器上复现不出来,推断来自旧基线编译器的差异(未重建旧基线验证)。
- PR05(#2051)不在测量编译器里;PR01/PR08 只影响非生产配置。
- 只测了一种 GPU(MI355X,gfx950);**gfx942 / gfx90a 未测**。只验证了 hpc-ops 自己的 kernel 与上述参考函数;hpc-ops 之外的 GEMM(用户自己的 Triton kernel)是否同样依赖 PR03 **未测**。
- 多卡通信算子(`fuse_allreduce_rmsnorm_*`、`MulticastCommunicator`)需要多进程,**本文没有测**,无性能与 roofline 数据(见 §13)。
- FlyDSL 在 `fuse_moe` E=256 发生访存故障,没有该行;`fuse_moe` 的 FlyDSL 值是各 stage 实测之和加估算(§5)。AITER 的 MoE 在内部量化 bf16 输入,我们吃已量化输入,口径不同。
- **非 apples-to-apples 的对比**(精度、量化粒度、布局或参考实现不同),已在各节标注:`attention_with_kvcache_prefill_bf16`(paged)对非分页参考;`attention_with_kvcache_prefill_fp8`(K per-token)对 per-tensor 参考;`gemm_bf16xfp32`(我们两次 GEMM 取 fp32 精度)、`gated_mla_gemm`(参考为 GEMM + torch 门控)、分组 GEMM 对 FlyDSL(其 stage 含 gather/SiLU/reduce);`count_and_gather`(我们含 gather,多数参考只排序)、`fused_rmsnorm_with_scale`(输出类型不同)、AITER 动态量化(约定不同)、iHC 对 AITER `mhc_*`(接口不同)、sampler 的 `greedy_sample`(argmax 下限)与 `top_k_top_p` 管线(类比)。AITER HIP fp8 decode 的数值误差较大(约 0.13 对约 0.027),其时间对应较低精度。
- rope 的 `clear_tail=False` 仅在没有人读 KV 尾部时才等价,CUDA 侧未实现;引用 `rope_norm_store_kv*` 算子的数字时必须区分默认(`True`)与 `False`。
- 噪声:attention 各用例两遍取最小,GEMM/MoE 三遍取最小,小 kernel(<10 µs)、topk 与 AITER JIT 后端可能波动 3–5%;表中只在表头/备注标出延迟受限与小工作集行,没有逐行 spread(逐行 spread 在原始 jsonl)。
- 带"(推断)"的内容(例如某缺口的原因、算子体量排序)是判断而不是实验结论。

## 17. 数据来源与重新生成

本文的数字由原始数据(attention、GEMM/MoE、杂项三组的 `jsonl`)汇编而成,取每个用例多遍运行的最小值。benchmark 驱动脚本、运行与空闲门控脚本、生成脚本和本次重跑的原始数据都在 [`benchmark/amd/`](README.md)(用法见 [`README.md`](README.md)):

| 内容 | 文件 |
|---|---|
| 逐行数据(完整 shape 列表,含相对性能、roofline、依赖标签) | [`benchmark/amd/data/attention.csv`](data/attention.csv)、[`gemm_moe.csv`](data/gemm_moe.csv)、[`misc.csv`](data/misc.csv) |
| 全部领先 case | [`benchmark/amd/data/ahead_cases.csv`](data/ahead_cases.csv) |
| PR09 补丁(已提交为 #2057) | [`benchmark/amd/data/patches/`](data/patches/) |
| 运行与空闲门控脚本 | [`benchmark/amd/run_bench.py`](run_bench.py)(`attention` / `gemm_moe` / `misc` 三组) |
| benchmark 驱动脚本 | [`attention/`](attention/)(`bench_prefill.py`、`bench_decode.py`、`bench_blocksparse.py`)、[`gemm_moe/`](gemm_moe/)(`c1_dense.py`、`c2_ggemm.py`、`c3_*.py`、`c4_bf16.py`、`c5_mxfp8.py`)、[`misc/`](misc/)(`g_*.py`) |
| 原始 jsonl 数据(本文数字的来源) | [`benchmark/amd/data/raw/`](data/raw/):`attention/pass{1,2}`、`gemm_moe/rep{1,2,3}`、`misc/results_post.jsonl`,另有新旧对比 `compare_all.csv`、`compare_hpc_flagged.md` 与算子清单 `ops_catalog_34544d5.md` |
| 本文生成脚本 | [`benchmark/amd/report/gen_ops_perf_roofline.py`](report/gen_ops_perf_roofline.py)(无自定义环境变量、无密钥;不跑 GPU) |

重新生成:`python3 benchmark/amd/report/gen_ops_perf_roofline.py --out <文件> --csvdir <目录>`,默认读 `data/raw`,生成的文本与本文逐字一致;`--raw-dir` 指向 `run_bench.py` 的 `--out-dir` 即可用新一轮数据刷新全文(`--compare-csv`、`--catalog` 仍指向 `data/raw` 里的文件)。脚本按"取最小"规则读原始数据,并对每个永久链接行号对 `--repo` 指定的仓库执行 `git show`。

脚注:公开峰值(约 5 PFLOPS fp8、约 8 TB/s)未验证;若按公开峰值折算,所有 roofline 百分比会更低,本文不做。

## 附录 A. 术语表

按主题分组;每条一两句话。读正文遇到不懂的词先查这里。

### A.1 推理流程与形状

- **算子(operator):** 一个可被 PyTorch 调用的计算单元,在 hpc-ops 里是 `torch.ops.hpc.<name>`(如 `attention_prefill_bf16`),AMD 后端中由 Python 入口加 Triton kernel 实现。本文每个数字对应一个算子的单次调用。
- **prefill(预填充):** 推理的第一阶段,一次并行处理整条 prompt 的所有 token 并写入 KV cache;计算量大,通常计算受限。
- **decode(解码):** 推理的第二阶段,每个请求每步只生成 1 个(或 1+mtp 个)新 token,Q 很短、要读已缓存的全部 K/V;通常访存受限。
- **mtp(multi-token prediction):** decode 的每一步里,每个请求一起验证的草稿(draft)token 数;mtp=0 即普通 decode(每请求 1 个 query token),mtp=2 即每请求 3 个 query token(1 个正常 + 2 个草稿,投机解码)。
- **KV cache:** 保存每个请求已处理 token 的 K、V,避免重复计算。**paged KV cache(分页 KV cache):** KV cache 切成固定大小的页(block);**页大小 / block_size** = 每页的 token 数(本文我们用 64,AITER decode 用 16,FlyDSL decode 用 1024);**block table(`block_ids`)** = 每个请求的页表,把逻辑块号映射到物理块号。`seqlens_kvcache` / `num_seq_kvcache` = 每个请求当前的 KV 长度。
- **attention:** Transformer 每层里 softmax(Q·Kᵀ/√D)·V 的那一步,让每个 query token 对它能看到的 K/V 做加权求和。**causal(因果)掩码:** 每个 token 只能看见它自己和更早的 token。**GQA(grouped-query attention):** 多个 query 头共用一个 KV 头;**HQ / HKV** = query 头数 / KV 头数(本文 HQ=32、HKV=4);**D** = 每个头的维度(head dim,本文 128);**注意 iHC 里的 D / H 指 hidden 维**。
- **B、S、ctx、m、n、k、E、T、G、topk:** 见 §0.6 形状符号表。
- **Transformer 层 / MLP:** 一个 Transformer 层 = attention 子层 + MLP(前馈)子层;MLP 做 gate_up 投影 → 激活 → down 投影。MoE 层用多个专家(各是一个小 MLP)替换 MLP。

### A.2 数据类型与量化

- **fp32 / bf16 / fp8:** 32 位浮点 / 16 位 bfloat16 / 8 位浮点(本文用 e4m3 格式,4 位指数 3 位尾数)。位数越少,读写字节越少、矩阵指令算力越高,精度越低。
- **量化与 scale:** 把高精度数 x 存成 fp8 时要附带一个缩放因子 scale,使 x ≈ fp8 × scale。scale 的**粒度**:**per-tensor** = 整张量一个 scale;**per-token** = 每个 token 一个(attention 的量化类型名里的 PERHEAD 表示再按 head 分别一个);**blockwise** = 每个小块一个(本文 GEMM:激活每行每 128 个 K 元素、权重每 128×128 块一个 fp32 scale)。**static** = scale 由调用者给定;**dynamic** = 由 kernel 根据数据算出。
- **UE8M0 / MXFP8 / MXFP4:** MX(微缩放)格式每 32 个元素共用一个 8 位无符号纯指数 scale(UE8M0,值为 2 的整数次幂);MXFP8 = fp8 数据 + 这种 scale,MXFP4 = 4 位浮点(e2m1)数据 + 这种 scale。
- **冷权重 / 热权重:** 见 §0.7。

### A.3 GEMM、MoE 与相关算子

- **GEMM(通用矩阵乘):** y[m, n] = x[m, k] · w[n, k]ᵀ,m = 激活行数(同时处理的 token 数),n = 输出维,k = 输入(归约)维。Transformer 里的线性层都是 GEMM。
- **grouped GEMM(分组 GEMM):** 一次 launch 做 G 个互相独立、各自有 token 数的 GEMM;MoE 里一个专家是一组。**`m/grp`** = 每组 token 数。
- **MoE(mixture of experts):** 用 E 个专家(小 MLP)替换 MLP,**路由(routing)** 为每个 token 选 topk 个专家并给权重;被选中专家的输出按权重加权求和。**gather:** 把 token 按所属专家重排成连续布局。**stage1 / stage2:** 融合 MoE 的两个 GEMM,stage1 = gate_up 投影(+ SwiGLU 激活),stage2 = down 投影(+ 加权求和 reduce)。
- **SwiGLU(silu(gate)·up):** MLP 的激活:把 gate_up 投影的输出对半切成 gate 与 up,算 silu(gate) × up。
- **split-K:** 把 GEMM 沿 K(归约)维切成几份交给不同线程块并行算,最后把部分和相加;在 m、n 小而 K 大时用来填满 GPU,代价是多一次求和。
- **tile(BM / BN / BK):** 一个线程块一次负责的输出块大小 BM×BN,沿 K 每次循环处理 BK;调优表里的 tile 配置决定性能。**warps(`num_warps`)** = 一个线程块里的线程束数(AMD 上一个 wave = 64 个线程);**stages(`num_stages`)** = 沿 K 的软件流水线级数(同时在飞的数据缓冲份数)。
- **`reduce`:** MoE 的收尾:把每个 token 的 topk 个专家输出按权重相加。**`count_and_gather`:** MoE 的前处理:统计每个专家的 token 数并把 token 按专家重排。
- **STEM:** hpc-ops 里生成稀疏 attention 块掩码的一组算子(`stem_*`);缩写代码里没有展开(TPD 在文档里写作 top-k policy denoising,OAM 未展开)。输出每个 (Q 块, KV 块) 的 0/1 选择掩码。见 §12。
- **iHC:** hyper-connection 残差连接的一种(代码文档写作 independent Hyper-Connections):把每个 token 的残差流扩成 hc=4 路,`fuse_ihc_pre` / `post` / `head` / `post_pre` 在子层前后做门控合并与加回。见 §6。
- **RoPE(rotary position embedding,旋转位置编码):** 按 token 位置对 Q、K 做旋转以编码位置。`rope_norm_store_kv` 把 RoPE、可选的 QK RMSNorm 和写 KV cache 融合。**`clear_tail`:** 写 KV cache 时是否把每个请求最后一个 KV 块里未用的行清零;`True`(默认,保持原语义)会多写这些零,`False` 跳过(只在没人读这些行时才等价)。
- **RMSNorm:** 均方根归一化,x / sqrt(mean(x²)+eps) × weight;`fused_rmsnorm_with_scale` 把它与除以 scale 并量化成 fp8 融合。
- **sampler(采样器):** 从 logits 里挑出下一个 token(temperature、top-k、top-p、Gumbel-max 随机采样);`fused_sampler`。**topk:** 对每行选出最大的 k 个元素的下标(`topk` / AMD 注册名 `topk_filtered`)。**top-p:** 累计概率超过 p 的最小候选集。
- **DeepEP:** 专家并行的 all-to-all 通信库;`reformat_x_scale` 的文档称其面向 DeepEP 格式的输入。

### A.4 AMD 硬件与性能概念

- **MI355X / gfx950 / CDNA4:** AMD Instinct 加速卡 / 其 GPU 架构代号 / 架构代。**CU:** 计算单元(MI355X 有 256 个)。**XCD:** 一个 GPU 由多个计算芯粒(XCD)组成(MI355X 为 8 个),线程块被轮流分到各 XCD,各 XCD 有自己的 L2 缓存,所以 kernel 常要按 XCD 重映射线程块以提高缓存命中。
- **HBM:** 显存(高带宽内存);**HIP:** AMD 的 CUDA 类 GPU 编程接口,**HIP graph** 即 CUDA graph 的对应物。
- **MFMA:** AMD 的矩阵乘加指令(matrix fused multiply-add),相当于 NVIDIA 的 tensor core 指令;**LDS(local data share):** 每个 CU 上由程序员管理的片上共享内存。
- **MALL / Infinity Cache:** GPU 上的最后一级片上缓存(AMD 称 Infinity Cache,又叫 MALL),容量数百 MB 量级(本文以 200 MB 作为'小工作集'阈值);工作集放得进去的访存测试会被它抬高带宽,所以不给 roofline 百分比。
- **roofline:** 一个算子的性能上限 = min(算力上限, 带宽 × 算术强度)。**算术强度(AI)** = FLOP ÷ 搬运字节;低于**机器平衡点**(算力上限 ÷ 带宽上限:fp8 约 672、bf16 约 317 FLOP/B)为**访存受限**(memory-bound,带宽是瓶颈),高于为**计算受限**(compute-bound,算力是瓶颈)。**TFLOPS / TB/s** = 每秒万亿次浮点运算 / 每秒万亿字节。
- **实测上限(measured ceilings):** 本文 roofline 用的不是公开规格峰值,而是在本机用微基准实测、Triton 可达的上限(fp8 MFMA ≈ 3.9 PFLOPS、bf16 MFMA ≈ 1.84 PFLOPS、HBM 读 ≈ 5.8 TB/s);公开峰值(约 5 PFLOPS fp8、约 8 TB/s)未经本机验证,真实 kernel 通常也达不到,所以不用。
- **launch overhead(启动开销):** 一个 kernel 从 CPU 提交到 GPU 开始执行的固定延迟(微秒量级);耗时 < 10 µs 的小 kernel 里它占主导,这类行记为'延迟受限'。**graph timing(graph 计时):** 把很多次调用录进一个 HIP graph 再整体回放,用总 GPU 时间 ÷ 调用次数得到单次耗时,去掉 CPU 侧提交开销、只量设备时间(kernel 之间的间隙仍计入)。

### A.5 软件栈与参考库

- **Triton:** 用 Python 写 GPU kernel 的编译器框架;hpc-ops 的 AMD kernel 用它写成。**FlagTree:** FlagOS 社区维护的 Triton 分支,带 AMD 后端补丁;本文用的是它的整合版(上游加 4 个 PR,§15.2)。**TLE:** FlagTree 在 Triton 上加的语言扩展(代码里是 `triton.experimental.tle`),采样算子的 TopP 扫描用到它;缩写全称仓库里没有写出。
- **AITER:** AMD 的高性能 AI 算子库(AI Tensor Engine for ROCm),含 CK、汇编、Triton、HIP 等后端,见 §0.2。**CK(Composable Kernel):** AMD 的 C++ 模板 kernel 库。**FlyDSL:** 用 Python 写 GPU kernel 的 DSL(Flexible layout Python DSL),见 §0.2。**JIT:** 即时编译,AITER 首次调用每个算子会编译(20 秒到 20 多分钟)。
- **hpc-ops:** 本仓库,LLM 推理算子库。**ROCm:** AMD 的 GPU 软件平台。

### A.6 统计与读表

- **相对性能 X、领先、n/N、几何平均、最好/中位/最差、roofline 利用率、`*`:** 见 §0.3–§0.4、§0.7。
- **case(用例):** 一个算子在一个形状上与一个参考库的一次对比。**有效行:** 不是延迟受限、也不是小工作集的行,只有它们进 roofline 统计。

