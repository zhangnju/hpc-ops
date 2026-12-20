# AMD (ROCm) Benchmarks

Benchmark drivers, idle-gated runner and report generator behind
[`operators_perf_roofline.md`](operators_perf_roofline.md): the ROCm/Triton operators of HPC-Ops on
an AMD Instinct MI355X (gfx950) against AITER and FlyDSL, with roofline numbers.

## Layout

```text
benchmark/amd/
  run_bench.py          idle-gated runner: one command per group (attention / gemm_moe / misc)
  benchenv.py           shared option handling, hpc/AITER/FlyDSL import, HIP -> rocm-smi GPU mapping
  attention/            bench_prefill.py, bench_decode.py, bench_blocksparse.py, common.py
  gemm_moe/             c1_dense.py, c2_ggemm.py, c3_*.py, c4_bf16.py, c5_mxfp8.py, gt.py, common.py
  misc/                 g_<family>.py (rmsnorm, act, moe, topk, sampler, rope, ihc, stem, reformat), lib.py
  report/               gen_ops_perf_roofline.py: raw data -> report text and CSV tables (no GPU)
  data/                 CSV tables of the report, FlagTree patch, and raw/ (the raw jsonl of the reported run)
  operators_perf_roofline.md   the report
```

## Requirements

- An MI355X (gfx950) and ROCm PyTorch (the report used torch `2.10.0+rocm7.2.4.lw.git3d3aa833`).
  `rocm-smi` must be on `PATH`; the runner polls it for the idle gate.
- HPC-Ops built for ROCm: `make rocm` in the repository root creates `build/lib.*/hpc`. The drivers
  find it there (the same lookup the tests use); `--hpc-path DIR` overrides it.
- The FlagTree compiler used for the reported numbers (upstream `e9c0b247f` + PR01 #1985 + PR03 #1984
  + PR08 #2049 + the PR09 patch in [`data/patches/`](data/patches/)); build and install steps are in
  section 15.2 and 15.3 of the report. Any Triton works for checking the drivers, but fp8 prefill,
  grouped GEMM and `fuse_moe` need PR03 to reproduce the reported numbers. If the compiler is a
  source tree that is not installed, pass it with `--compiler-path DIR` (put first on `PYTHONPATH`
  of the benchmark processes).
- AITER, commit `300869ea28e54d093908bc405be1f13445f9fe15` (source checkout; also needs `psutil`,
  `tabulate`, `einops`): `--aiter-path /path/to/aiter`. AITER JIT-compiles every operator on first
  use (20 s to 20+ min, cached in `~/.aiter/build`); run a case once before timing.
- FlyDSL, commit `fb3664a827d080e073b252e5779abeaec278c30a` (source checkout) plus
  `pip install flydsl==0.5.5 --no-deps`: `--flydsl-path /path/to/FlyDSL`.
- AITER and FlyDSL are only needed by the stages that use them. When one is missing or a path is
  wrong, the runner (before any measurement) and every driver stop with a message such as
  `error: --aiter-path /x does not contain an importable 'aiter' directory`. Instead of the path
  options, the packages may also be importable on the Python path.

The scripts read no custom environment variables. The runner **sets** `HIP_VISIBLE_DEVICES`,
`TRITON_CACHE_DIR` and `PYTHONPATH` for the benchmark processes it starts.

## Running

All groups go through `run_bench.py` (run from anywhere; paths below are relative to the repository
root). Common options: `--device` (HIP device index as torch sees it, default 0), `--out-dir`
(default `bench_out`), `--aiter-path`, `--flydsl-path`, `--hpc-path`, `--compiler-path`,
`--triton-cache` (default `<tmp>/hpc_amd_bench_triton`), `--python`. `--list` prints the stages,
`--dry-run` the commands, `--only 'glob,glob'` selects stages by name.

The report was produced with these (a pass or rep is one complete run of the group; the report takes
the per-case minimum over passes):

```bash
ARGS="--device 0 --out-dir bench_out --aiter-path /path/to/aiter --flydsl-path /path/to/FlyDSL --max-use 5"
for p in 1 2;   do python3 benchmark/amd/run_bench.py attention --pass $p $ARGS; done
for p in 1 2 3; do python3 benchmark/amd/run_bench.py gemm_moe  --pass $p $ARGS; done
for p in 1 2 3; do python3 benchmark/amd/run_bench.py misc      --pass $p $ARGS; done
```

- `attention`: prefill (hpc, hpc_kv, AITER, FlyDSL; bf16 and fp8), blocksparse fp8 prefill, decode
  (hpc, AITER asm/hip, FlyDSL; bf16, fp8 per-tensor, fp8 per-token K). Pass 1 first runs the
  reference checks of every driver (float64 attention reference; `--no-verify` / `--verify` change
  that). Timing: prefill uses `graph_timing.graph_bench(rep=100 ms)` (a CUDA graph whose call count follows the device time, not an eager estimate), median of 10 replays;
  decode puts R rotating KV copies (>= 1.5 GB, R <= 64) into one HIP graph and reports the median of
  20 replays divided by R.
- `gemm_moe`: dense blockwise GEMM (cold and warm weights), grouped GEMM, `gemm_bf16xfp32` /
  `gated_mla_gemm`, `fuse_moe` (hpc, AITER, FlyDSL stages), MXFP8 MoE. Timing: `graph_us` (HIP graph
  GPU time per call, `gemm_moe/gt.py`); "cold" weights rotate copies over about 1 GiB. Each driver
  checks accuracy against a float64 reference and writes it as a `check` row (or an `rel_l2_f64`
  field).
- `misc`: one driver per family (rmsnorm, act/quant, moe sorting/gather/reduce, topk, sampler, rope,
  iHC, stem, reformat). Timing: 30 warm-ups, then the minimum of 5 graph measurements
  (`misc/lib.py`); the drivers log `AGREE` lines comparing outputs with references.

A single case can be rerun for a quick check, for example:

```bash
python3 benchmark/amd/run_bench.py attention --no-verify --only 'prefill bf16 hpc' \
    --driver-args '--cases 4096:1' --idle-seconds 10 --out-dir /tmp/amd_bench
python3 benchmark/amd/gemm_moe/c2_ggemm.py 8 4096 7168 1 8 32
```

`--driver-args` is appended to every driver command (not to the reference checks). Drivers also
accept `--cases` (attention: `S:B` for prefill, `B:ctx:mtp` for decode) and `--match TEXT` (misc:
measure only rows whose `op case impl` contains TEXT); the case lists themselves are unchanged.
The gemm_moe drivers take their cases as positional arguments, see their docstrings.

## Idle gate

Numbers from a GPU that somebody else is using are useless, and the machine this was developed on is
shared, so every batch (one driver invocation) is gated by `run_bench.py`:

1. The GPU to poll is the one that matches `--device` by PCI bus id (HIP and rocm-smi indices
   differ; `python3 benchmark/amd/benchenv.py gpu-map` prints the table, `--smi-index` overrides).
2. Before a batch, the GPU utilisation must be at or below `--max-use` percent (default 3). For the
   first batch it must stay there for `--idle-seconds` (default 60); for later batches a good
   reading is enough unless `--batch-idle-seconds` is raised. Polling interval `--poll` (5 s); after
   `--idle-timeout` (3600 s) the batch runs anyway and is flagged.
3. For `attention`, a sampler watches `rocm-smi --showpids` during the batch: a process that was
   already on the GPU and uses CUs, or a second new process, marks the batch disturbed
   (`--pid-sampler` / `--no-pid-sampler` change the default).
4. After the driver exits, the runner waits `--cooldown` seconds (default 20) and reads the
   utilisation again (a second time after another cooldown if it is high). Above `--max-use`, or a
   sampler hit, means the batch is **discarded and re-run**; after `--retries` attempts (attention 3,
   gemm_moe 5, misc 2) the last attempt is kept and flagged `ACCEPTED_AFTER_n_DISTURBED_TRIES`.
5. The drivers additionally wait for an idle GPU between cases (`--max-use` is passed on to them).

The report's own gate was 5%, 20 s cooldown and no one-minute window; pass `--max-use 5` to match it.

## Output

Everything goes under `<out-dir>/<group>/`:

| Group | Files |
|---|---|
| `attention` | `pass<N>/*.jsonl` (`prefill_<mode>_<lib>.jsonl`, `decode_<mode>_<lib>.jsonl`, `blocksparse_fp8_hpc.jsonl`, `*_verify.jsonl` for the reference checks), `pass<N>/logs/`, `pass<N>/progress.txt`, `pass<N>/discards.txt` |
| `gemm_moe` | `rep<N>/<case family>.jsonl`, `rep<N>/logs/`, `rep<N>/progress.txt`, `rep<N>/discards.txt` |
| `misc` | `results_post.jsonl` (rows of accepted batches of all passes are appended), `logs/`, `progress.txt`, `discards.txt` |

One JSON object per line. Time fields: `us` (attention, misc) or `graph_us` / `eager_us` (gemm_moe), in
microseconds; the rows also carry the shape, TFLOPS or GB/s, roofline percentages and, for the
reference checks, `cos` / `rel_err` / `rel_l2_f64`. The gemm_moe drivers print to stdout, so the
files can contain non-JSON log lines from AITER/FlyDSL; only lines starting with `{` are data.

## Regenerating the report

`report/gen_ops_perf_roofline.py` runs no GPU code. It reads the raw data, takes the minimum over
passes, pairs hpc-ops with AITER/FlyDSL, computes the roofline columns, verifies every GitHub
permalink of the report with `git show` against `--repo`, and writes the report text and the CSV
tables:

```bash
python3 benchmark/amd/report/gen_ops_perf_roofline.py --out /tmp/perf.md --csvdir /tmp/perf_csv
diff /tmp/perf.md benchmark/amd/operators_perf_roofline.md        # no output
```

Without `--raw-dir` it reads [`data/raw/`](data/raw/), the raw data of the reported run
(`attention/pass{1,2}`, `gemm_moe/rep{1,2,3}`, `misc/results_post.jsonl`, plus the old-vs-new
`compare_all.csv` and the operator catalog the generator quotes); the output is then identical to
the report and the CSVs to [`data/`](data/). To regenerate from a new run, point `--raw-dir` at the
`--out-dir` of `run_bench.py`:

```bash
python3 benchmark/amd/report/gen_ops_perf_roofline.py --raw-dir bench_out \
    --compare-csv benchmark/amd/data/raw/compare_all.csv \
    --catalog benchmark/amd/data/raw/ops_catalog_34544d5.md --out /tmp/perf.md --csvdir /tmp/perf_csv
```

Expect the relative numbers of a rerun to agree with the report within about 1% (geometric mean);
single rows, in particular kernels below 10 us, topk and AITER's JIT backends, move by 3-5%.
Not included: the generator of the operator catalog and the compare script of the old-vs-new
tables; their outputs are in `data/raw/` and are only quoted.
