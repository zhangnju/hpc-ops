#!/usr/bin/env python3
"""Run one group of the AMD benchmark drivers with idle gating (MI355 / ROCm).

  python3 benchmark/amd/run_bench.py attention --pass 1 --verify --device 0 \\
      --aiter-path /path/to/aiter --flydsl-path /path/to/FlyDSL --out-dir bench_out
  python3 benchmark/amd/run_bench.py gemm_moe  --pass 1 ...      # also: --pass 2, --pass 3
  python3 benchmark/amd/run_bench.py misc      --pass 1 ...

Groups and what a "batch" is:
  attention  one driver invocation per (library, mode); verify runs first when --verify
  gemm_moe   one driver invocation per case family (names are listed by --list)
  misc       one driver (g_<family>.py) per operator family

Gating, per batch (all thresholds are options):
  1. wait until the GPU has been at or below --max-use percent (rocm-smi utilisation of the GPU that
     matches --device, matched by PCI bus id because HIP and rocm-smi numbering differ) for
     --idle-seconds (first batch) / --batch-idle-seconds (later batches; 0 = one good reading);
  2. run the driver; for groups with the foreign-process sampler on, watch rocm-smi for another process
     that uses CUs on this GPU while the batch runs;
  3. sleep --cooldown seconds after the driver exits and read the utilisation again (a second time after
     another cooldown if it is still high);
  4. a batch is DISCARDED and re-run when the sampler saw a foreign process or the utilisation after the
     cooldown is above --max-use; after --retries attempts the last attempt is kept and flagged in
     progress.txt.

Output goes under <out-dir>/<group>/: attention/pass<N>/*.jsonl, gemm_moe/rep<N>/<name>.jsonl,
misc/results_post.jsonl, plus logs/ and progress.txt next to them.  Nothing here reads custom
environment variables; HIP_VISIBLE_DEVICES, TRITON_CACHE_DIR and PYTHONPATH are SET for the children.
"""

import argparse
import fnmatch
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchenv  # noqa: E402

# ----------------------------------------------------------------------------- stage definitions
PREFILL = [
    ("bf16", "hpc"), ("bf16", "hpc_kv"), ("bf16", "aiter"), ("bf16", "flydsl"),
    ("fp8", "hpc_kv"), ("fp8", "aiter"), ("fp8", "flydsl"),
]  # fmt: skip
PREFILL_VERIFY = [
    ("hpc", "bf16"), ("hpc_kv", "bf16"), ("hpc_kv", "fp8"), ("aiter", "bf16"),
    ("flydsl", "bf16"), ("aiter", "fp8"), ("flydsl", "fp8"),
]  # fmt: skip
DECODE = [
    ("hpc", "bf16"), ("hpc", "fp8"), ("hpc", "fp8tok"), ("aiter_asm", "bf16"), ("aiter_asm", "fp8"),
    ("aiter_hip", "bf16"), ("aiter_hip", "fp8"), ("flydsl", "fp8"), ("flydsl", "fp8tok"),
]  # fmt: skip
TS = "1 2 4 8 16 32 64 256 1024 4096 16384".split()
DENSE_M = "1 16 32 64 128 256 1024 4096 8192".split()
MISC = ["rmsnorm", "act", "moe", "topk", "sampler", "rope", "ihc", "stem", "reformat"]
MISC_NEEDS = {
    "rmsnorm": {"hpc", "aiter", "flydsl"}, "act": {"hpc", "aiter"}, "moe": {"hpc", "aiter", "flydsl"},
    "topk": {"hpc", "aiter"}, "sampler": {"hpc", "aiter"}, "rope": {"hpc", "aiter", "flydsl"},
    "ihc": {"hpc", "aiter"}, "stem": {"hpc"}, "reformat": {"hpc"},
}  # fmt: skip


def lib_needs(lib):
    n = {"hpc"} if lib.startswith("hpc") else set()
    if lib.startswith("aiter"):
        n.add("aiter")
    if lib == "flydsl":
        n |= {"flydsl", "aiter"}
    return n


def stage(name, script, args, kind, needs, out=None):
    return dict(
        name=name, script=script, args=[str(a) for a in args], kind=kind, needs=set(needs), out=out
    )


def attention_stages(verify):
    st = []
    if verify:
        for lib, mode in PREFILL_VERIFY:
            st.append(
                stage(
                    f"verify prefill {mode} {lib}",
                    "bench_prefill.py",
                    [lib, mode, "verify"],
                    "verify",
                    lib_needs(lib),
                )
            )
        for lib, mode in DECODE:
            st.append(
                stage(
                    f"verify decode {mode} {lib}",
                    "bench_decode.py",
                    [lib, mode, "verify"],
                    "verify",
                    lib_needs(lib),
                )
            )
    for mode, lib in PREFILL:
        st.append(
            stage(
                f"prefill {mode} {lib}",
                "bench_prefill.py",
                [lib, mode],
                "attn",
                lib_needs(lib),
                f"prefill_{mode}_{lib}.jsonl",
            )
        )
    st.append(
        stage(
            "blocksparse", "bench_blocksparse.py", [], "attn", {"hpc"}, "blocksparse_fp8_hpc.jsonl"
        )
    )
    for lib, mode in DECODE:
        st.append(
            stage(
                f"decode {lib} {mode}",
                "bench_decode.py",
                [lib, mode],
                "attn",
                lib_needs(lib),
                f"decode_{mode}_{lib}.jsonl",
            )
        )
    return st


def gemm_stages():
    st = []

    def add(name, script, args, needs):
        st.append(stage(name, script, args, "stdout", needs, name + ".jsonl"))

    for n, k in (("4096", "7168"), ("7168", "2048"), ("2048", "7168"), ("1536", "8192")):
        add(f"dense_cold_{n}x{k}", "c1_dense.py", [n, k, *DENSE_M], {"hpc", "aiter"})
        add(f"dense_warm_{n}x{k}", "c1_dense.py", [n, k, *DENSE_M, "--warm"], {"hpc", "aiter"})
    add("c4_router", "c4_bf16.py", ["router"], {"hpc", "aiter", "flydsl"})
    add("c4_gated", "c4_bf16.py", ["gated"], {"hpc", "aiter", "flydsl"})
    add("c2_stage1", "c2_ggemm.py", [32, 4096, 7168, 0, 8, 64, 256, 1024, 4096], {"hpc"})
    add("c2_stage2", "c2_ggemm.py", [32, 7168, 2048, 0, 8, 64, 256, 1024, 4096], {"hpc"})
    add("c2_g8_4096x7168", "c2_ggemm.py", [8, 4096, 7168, 1, 8, 32, 128, 512, 2048], {"hpc"})
    add("c2_g32_2048x7168", "c2_ggemm.py", [32, 2048, 7168, 1, 8, 32, 128, 512, 2048], {"hpc"})
    add("c2_g64_7168x2048", "c2_ggemm.py", [64, 7168, 2048, 1, 8, 32, 128, 512, 2048], {"hpc"})
    add("c5_mxfp8", "c5_mxfp8.py", [1, 32, 256, 4096, 16384], {"hpc"})
    for e in (32, 128, 256):
        for md in ("pertensor", "blockwise"):
            add(f"c3_ours_{md}_E{e}", "c3_ours_moe.py", [md, e, *TS], {"hpc"})
    for e in (32, 128, 256):
        for md in ("per_tensor", "blockscale"):
            add(f"c3_aiter_{md}_E{e}", "c3_aiter_moe.py", [md, e, *TS], {"aiter"})
    add("c3_aiter_per_token_E32", "c3_aiter_moe.py", ["per_token", 32, *TS], {"aiter"})
    add("c3_fly_missing_E32", "c3_fly_missing.py", [32, *TS], {"aiter"})
    add("c3_fly_missing_E128", "c3_fly_missing.py", [128, *TS], {"aiter"})
    for e in (32, 128):
        for t in TS:
            add(f"c3_fly_E{e}_T{t}", "c3_fly_moe.py", [e, t], {"flydsl"})
    return st


def misc_stages():
    return [stage(f"g_{s}", f"g_{s}.py", [], "misc", MISC_NEEDS[s]) for s in MISC]


GROUPS = {
    # group: (run directory prefix, default attempts per batch, foreign-process sampler on by default)
    "attention": ("pass", 3, True),
    "gemm_moe": ("rep", 5, False),
    "misc": ("pass", 2, False),
}


# ----------------------------------------------------------------------------- foreign-process sampler
class Sampler(threading.Thread):
    """Detect other processes that use CUs on one GPU while a batch runs.

    rocm-smi reports host PIDs that do not map to our container PIDs, so "ours" is the FIRST pid that
    appears on the GPU after the sampler starts (one bench process).  Disturbed when (a) a pid that was
    already on the GPU before the batch shows CU occupancy > 0, or (b) a SECOND new pid appears with CU
    occupancy > 0."""

    def __init__(self, smi, period=2.0):
        super().__init__(daemon=True)
        self.smi, self.period, self.flags, self.stop_ev = str(smi), period, [], threading.Event()
        self.base = set(self.snap())
        self.ours = None

    def snap(self):
        o = subprocess.run(
            ["rocm-smi", "--showpidgpus"], capture_output=True, text=True
        ).stdout.splitlines()
        pids = set()
        for i, line in enumerate(o):
            m = re.match(r"PID (\d+) is using (\d+) DRM", line)
            if m and int(m.group(2)) and i + 1 < len(o) and self.smi in o[i + 1].split():
                pids.add(int(m.group(1)))
        cu = {}
        for pl in subprocess.run(
            ["rocm-smi", "--showpids"], capture_output=True, text=True
        ).stdout.splitlines():
            f = pl.split()
            if f and f[0].isdigit() and int(f[0]) in pids:
                cu[int(f[0])] = int(f[-1]) if f[-1].isdigit() else 0
        return cu

    def run(self):
        while not self.stop_ev.is_set():
            for p, c in self.snap().items():
                if p in self.base:
                    if c > 0:
                        self.flags.append(f"active pre-existing pid {p} cu={c}")
                elif self.ours is None:
                    self.ours = p
                elif p != self.ours and c > 0:
                    self.flags.append(f"2nd new pid {p} cu={c}")
            self.stop_ev.wait(self.period)

    def finish(self):
        self.stop_ev.set()
        self.join(timeout=30)
        return self.flags


# ----------------------------------------------------------------------------- the runner
class Runner:
    def __init__(self, a):
        self.a = a
        self.group = a.group
        self.sub, default_retries, default_sampler = GROUPS[a.group]
        self.retries = a.retries or default_retries
        self.use_sampler = default_sampler if a.pid_sampler is None else a.pid_sampler
        self.gdir = os.path.abspath(os.path.join(a.out_dir, a.group))
        self.rundir = (
            self.gdir if a.group == "misc" else os.path.join(self.gdir, f"{self.sub}{a.index}")
        )
        self.logdir = os.path.join(self.rundir, "logs")
        self.env = None
        self.smi = None
        self.first = True

    # -- logging
    def log(self, msg, fname="progress.txt"):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with open(os.path.join(self.rundir, fname), "a") as f:
            f.write(line + "\n")

    # -- environment of the children
    def setup(self):
        a = self.a
        os.makedirs(self.logdir, exist_ok=True)
        env = dict(os.environ)
        env.pop("HIP_VISIBLE_DEVICES", None)
        if a.smi_index is not None:
            self.smi = a.smi_index
        else:
            r = subprocess.run(
                [a.python, os.path.join(HERE, "benchenv.py"), "gpu-map", str(a.device)],
                capture_output=True, text=True, env=env,
            )  # fmt: skip
            if r.returncode != 0 or not r.stdout.strip().isdigit():
                sys.exit(
                    f"cannot map HIP device {a.device} to a rocm-smi index:\n{r.stdout}{r.stderr}"
                )
            self.smi = int(r.stdout.strip())
        env["HIP_VISIBLE_DEVICES"] = str(a.device)
        cache = a.triton_cache or os.path.join(tempfile.gettempdir(), "hpc_amd_bench_triton")
        env["TRITON_CACHE_DIR"] = os.path.join(cache, self.group)
        if a.compiler_path:
            env["PYTHONPATH"] = os.pathsep.join(
                [os.path.abspath(a.compiler_path)]
                + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
            )
        self.env = env
        self.log(
            f"group={self.group} index={a.index} HIP device {a.device} = rocm-smi GPU {self.smi}; "
            f"gate: use<={a.max_use}% idle {a.idle_seconds}s/{a.batch_idle_seconds}s cooldown {a.cooldown}s retries {self.retries}"
        )

    def common_args(self):
        a, out = self.a, []
        for opt, v in (
            ("--hpc-path", a.hpc_path),
            ("--aiter-path", a.aiter_path),
            ("--flydsl-path", a.flydsl_path),
        ):
            if v:
                out += [opt, os.path.abspath(v)]
        return out + ["--max-use", str(a.max_use)]

    def preflight(self, stages):
        need = set().union(*[s["needs"] for s in stages]) if stages else set()
        cmd = [
            self.a.python,
            os.path.join(HERE, "benchenv.py"),
            "check",
            "--need",
            ",".join(sorted(need)),
        ]
        r = subprocess.run(cmd + self.common_args(), env=self.env, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(r.stderr.strip() or r.stdout.strip() or "preflight failed")

    # -- gate
    def use(self):
        return benchenv.gpu_use(self.smi)

    def wait_idle(self, window):
        a = self.a
        deadline = time.time() + a.idle_timeout
        since = None
        while True:
            u, now = self.use(), time.time()
            if u is not None and u <= a.max_use:
                since = since or now
                if now - since >= window:
                    return True
            else:
                since = None
            if now > deadline:
                self.log(f"gate timeout: GPU still above {a.max_use}% (last {u}%)")
                return False
            time.sleep(a.poll)

    def exec_child(self, cmd, stdout_path, stderr_path=None):
        mode = "w"
        with open(stdout_path, mode) as so:
            se = open(stderr_path, "a") if stderr_path else subprocess.STDOUT
            p = subprocess.Popen(
                cmd, cwd=os.path.join(HERE, self.group), env=self.env, stdout=so, stderr=se
            )
            try:
                rc = p.wait()
            except BaseException:
                p.terminate()  # only our own child
                p.wait()
                raise
            finally:
                if stderr_path:
                    se.close()
        return rc

    def command(self, st):
        cmd = [self.a.python, st["script"], *st["args"], *self.common_args()]
        if st["kind"] != "verify":
            cmd += shlex.split(self.a.driver_args or "")
        if st["kind"] in ("attn", "verify"):
            cmd += ["--out-dir", self.rundir]
        return cmd

    def run_stage(self, st):
        a = self.a
        name = st["name"]
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        kind = st["kind"]
        if kind == "verify":  # correctness check, not timed: no gate
            rc = self.exec_child(self.command(st), os.path.join(self.logdir, f"run_{slug}.log"))
            self.log(f"{name} rc={rc}")
            return
        for attempt in range(1, self.retries + 1):
            window = a.idle_seconds if self.first else a.batch_idle_seconds
            self.first = False
            self.wait_idle(window)
            u0 = self.use()
            smp = Sampler(self.smi) if self.use_sampler else None
            if smp:
                smp.start()
            cmd = self.command(st)
            logf = os.path.join(self.logdir, f"run_{slug}.log")
            if kind == "attn":
                outp = os.path.join(self.rundir, st["out"])
                if os.path.exists(outp):
                    os.remove(outp)
                rc = self.exec_child(cmd, logf)
            elif kind == "stdout":
                outp = os.path.join(self.rundir, st["out"])
                open(logf, "w").write(f"attempt {attempt} use_before={u0}\n")
                rc = self.exec_child(cmd, outp, logf)
            else:  # misc: results go to a per-attempt file, appended to results_post.jsonl when accepted
                outp = os.path.join(self.rundir, f"{slug}.attempt.jsonl")
                if os.path.exists(outp):
                    os.remove(outp)
                rc = self.exec_child(cmd + ["--out-file", outp], logf)
            flags = smp.finish() if smp else []
            time.sleep(a.cooldown)
            u1 = self.use()
            if u1 is not None and u1 > a.max_use:
                time.sleep(a.cooldown)
                u1 = self.use()
            if u1 is not None and u1 > a.max_use:
                flags.append(f"use_after_cooldown={u1}")
            if rc != 0:
                self.log(f"{name} try{attempt} driver exit code {rc} (see {logf})")
            if flags and attempt < self.retries:
                self.log(
                    f"{name} try{attempt} DISTURBED ({'; '.join(flags[:3])}); discarded, re-running"
                )
                self.log(
                    f"DISCARD {name} attempt{attempt} ({'; '.join(flags[:3])})", "discards.txt"
                )
                continue
            if flags:
                self.log(
                    f"{name} ACCEPTED_AFTER_{self.retries}_DISTURBED_TRIES ({'; '.join(flags[:3])})"
                )
            else:
                self.log(f"{name} try{attempt} clean use_before={u0} use_after={u1}")
            break
        if kind == "misc" and os.path.exists(outp):
            with open(outp) as src, open(os.path.join(self.gdir, "results_post.jsonl"), "a") as dst:
                dst.write(src.read())
            os.remove(outp)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("group", choices=sorted(GROUPS))
    ap.add_argument(
        "--pass",
        "--rep",
        dest="index",
        type=int,
        default=1,
        help="pass (attention, misc) / rep (gemm_moe) number",
    )
    ap.add_argument(
        "--device", type=int, default=0, help="HIP device index (as torch.cuda sees it); default 0"
    )
    ap.add_argument(
        "--smi-index", type=int, help="rocm-smi index to poll (default: found by PCI bus id)"
    )
    ap.add_argument("--out-dir", default="bench_out")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument(
        "--hpc-path", help="directory containing the hpc package (default: <repo>/build/lib.*)"
    )
    ap.add_argument("--aiter-path", help="AITER source checkout")
    ap.add_argument("--flydsl-path", help="FlyDSL source checkout")
    ap.add_argument(
        "--compiler-path",
        help="directory put first on PYTHONPATH for the children (FlagTree/Triton checkout)",
    )
    ap.add_argument(
        "--triton-cache", help="TRITON_CACHE_DIR root (default: <tmp>/hpc_amd_bench_triton)"
    )
    ap.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="attention: run the reference checks first (default: only with --pass 1)",
    )
    ap.add_argument("--only", help="comma-separated glob patterns of stage names to run")
    ap.add_argument("--list", action="store_true", help="print the stage names and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    ap.add_argument(
        "--driver-args",
        help="extra arguments appended to every driver command, e.g. '--cases 4096:1'",
    )
    g = ap.add_argument_group("gate")
    g.add_argument(
        "--max-use",
        type=float,
        default=3.0,
        help="idle threshold, rocm-smi GPU use in percent (default 3)",
    )
    g.add_argument(
        "--idle-seconds",
        type=float,
        default=60.0,
        help="GPU must stay idle this long before the first batch (default 60)",
    )
    g.add_argument(
        "--batch-idle-seconds",
        type=float,
        default=0.0,
        help="idle window before each later batch (default 0: one good reading)",
    )
    g.add_argument(
        "--cooldown",
        type=float,
        default=20.0,
        help="seconds to wait after our own process exits (default 20)",
    )
    g.add_argument(
        "--poll", type=float, default=5.0, help="seconds between utilisation readings (default 5)"
    )
    g.add_argument(
        "--idle-timeout",
        type=float,
        default=3600.0,
        help="give up waiting for an idle GPU after this many seconds (the batch then runs and is flagged)",
    )
    g.add_argument(
        "--retries", type=int, help="attempts per batch (default: attention 3, gemm_moe 5, misc 2)"
    )
    g.add_argument(
        "--pid-sampler",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="watch for foreign GPU processes during a batch (default: attention only)",
    )
    a = ap.parse_args()
    if a.group == "attention":
        stages = attention_stages(a.verify if a.verify is not None else a.index == 1)
    elif a.group == "gemm_moe":
        stages = gemm_stages()
    else:
        stages = misc_stages()
    if a.only:
        pats = [p for p in a.only.split(",") if p]
        stages = [s for s in stages if any(fnmatch.fnmatch(s["name"], p) for p in pats)]
        if not stages:
            sys.exit(f"--only {a.only} matches no stage; see --list")
    if a.list:
        for s in stages:
            print(s["name"])
        return
    r = Runner(a)
    if a.dry_run:
        for s in stages:
            print(shlex.join(r.command(s)))
        return
    r.setup()
    r.preflight(stages)
    try:
        for s in stages:
            r.run_stage(s)
    except KeyboardInterrupt:
        r.log("interrupted")
        return 130
    r.log("done")
    with open(os.path.join(r.rundir, "done.flag"), "w") as f:
        f.write("done\n")


if __name__ == "__main__":
    sys.exit(main())
