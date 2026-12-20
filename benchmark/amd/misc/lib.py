"""Shared harness for the misc-operator drivers (MI355 / gfx950): one g_<group>.py per operator family.

Options (consumed from sys.argv, see benchenv.py): --out-file FILE (jsonl rows are appended there),
--hpc-path, --aiter-path, --flydsl-path, --max-use, --match TEXT (measure only matching rows).
The GPU is chosen by run_bench.py via HIP_VISIBLE_DEVICES (or by the caller)."""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchenv

_A = benchenv.init()
benchenv.hpc_module()  # puts the hpc build on sys.path; the g_*.py files then `import hpc`

import torch
import triton.testing as tt
from graph_timing import graph_bench

OUT = os.path.abspath(
    _A.out_file or os.path.join(_A.out_dir or "bench_out/misc", "results_post.jsonl")
)
HBM_READ = 5800.0  # GB/s measured read ceiling
HBM_COPY = 5500.0  # GB/s measured copy (r+w) ceiling
FP8 = torch.float8_e4m3fn
BF = torch.bfloat16
dev = "cuda"


def _open_out():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    return open(OUT, "a")


def log(*a):
    print(*a, flush=True)


def gpu_use():
    u = benchenv.gpu_use()
    return 0 if u is None else int(u)


CONTENDED = [False]


def wait_idle(limit=None, tries=600):
    """Return True when the GPU is <= limit% (default --max-use). After `tries` polls return False (shared GPU, flagged in the row)."""
    limit = _A.max_use if limit is None else limit
    for _ in range(tries):
        u = gpu_use()
        if u <= limit:
            return True
        time.sleep(2)
    log(f"GPU still busy after {tries} polls (last {u}%)")
    return False


def t_graph(fn):
    # warm clocks/caches, then take the min of 3 graph measurements (rejects interference spikes)
    for _ in range(30):
        fn()
    torch.cuda.synchronize()
    v = [graph_bench(fn, rep=50) for _ in range(5)]
    t_graph.last_spread = max(v) / min(v)
    return min(v) * 1e3


def t_prof(fn, iters=20):
    from torch.profiler import profile, ProfilerActivity

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot = sum(
        e.device_time_total
        for e in p.key_averages()
        if e.device_type == torch.autograd.DeviceType.CUDA
    )
    return tot / iters


def timeit(fn, prefer="graph"):
    fn()
    torch.cuda.synchronize()
    if prefer == "graph":
        try:
            return t_graph(fn), "graph"
        except Exception as e:  # noqa
            log(f"    graph failed ({type(e).__name__}: {str(e)[:60]}); profiler fallback")
            torch.cuda.synchronize()
    return t_prof(fn), "prof"


def emit(op, case, impl, us, nbytes, method, note="", ws=None):
    gbs = nbytes / (us * 1e-6) / 1e9 if nbytes else None
    r = dict(
        op=op,
        case=case,
        impl=impl,
        us=round(us, 3),
        bytes=nbytes,
        gbs=None if gbs is None else round(gbs, 1),
        pct_read=None if gbs is None else round(100 * gbs / HBM_READ, 1),
        pct_copy=None if gbs is None else round(100 * gbs / HBM_COPY, 1),
        method=method,
        note=note,
        small_ws=bool(nbytes and nbytes < 200e6),
    )
    with _open_out() as f:
        f.write(json.dumps(r) + "\n")
    log(
        f"{op:28s} {case:44s} {impl:34s} {us:9.2f}us "
        + (f"{gbs:7.0f}GB/s {100*gbs/HBM_COPY:5.1f}%copy" if gbs else "")
        + f" [{method}] {note}"
    )
    return r


def run(op, case, impl, fn, nbytes, note="", prefer="graph"):
    """Time fn; never raises (records failure to the log)."""
    if _A.match and _A.match not in f"{op} {case} {impl}":
        return None
    try:
        for attempt in range(4):  # discard + rerun disturbed measurements
            idle = wait_idle(tries=60)
            us, m = timeit(fn, prefer)
            sp = getattr(t_graph, "last_spread", 1.0) if m == "graph" else 1.0
            if idle and sp <= 1.2:
                break
            log(f"    disturbed (idle={idle}, spread={sp:.2f}), retry {attempt+1}")
        if not idle or sp > 1.2:
            note = (note + " [GPU shared with other jobs during run; min of 5]").strip()
        return emit(op, case, impl, us, nbytes, m, note)
    except Exception as e:  # noqa
        msg = f"{type(e).__name__}: {str(e)[:150]}".replace("\n", " ")
        log(f"FAIL {op} {case} {impl}: {msg}")
        with _open_out() as f:
            f.write(
                json.dumps(dict(op=op, case=case, impl=impl, us=None, note="FAILED " + msg)) + "\n"
            )
        return None


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())
