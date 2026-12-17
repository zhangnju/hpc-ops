"""Uniform timing for the ours / AITER / FlyDSL comparison (MI355).
Given a list of zero-arg callables `fs` that are called round-robin (different weight copies => cold caches):
  eager_us : triton.testing.do_bench of the round-robin call (includes host launch + Python overhead)
  graph_us : per-call GPU time of a CUDA-graph replay of N calls (no host overhead; kernel gaps included)
  prof_us  : sum of device-kernel durations per call under torch.profiler (no host overhead, no gaps);
             only measured with measure(..., prof=True), not used by the report
"""

import torch, triton.testing as tt
from torch.profiler import profile, ProfilerActivity


def _cycle(fs):
    i = [0]

    def f():
        fs[i[0] % len(fs)]()
        i[0] += 1

    return f


def eager_us(fs):
    for f in fs:
        f()
    torch.cuda.synchronize()
    return tt.do_bench(_cycle(fs), warmup=10, rep=50) * 1e3


def graph_us(fs, ncalls=None, replays=5):
    n = ncalls or max(len(fs), 20)
    n = (n + len(fs) - 1) // len(fs) * len(fs)
    for f in fs:
        f()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fs:
            f()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n):
            fs[i % len(fs)]()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = None
    for _ in range(3):
        a.record()
        for _ in range(replays):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        t = a.elapsed_time(b) * 1e3 / (replays * n)
        best = t if best is None else min(best, t)
    return best


def prof_us(fs, ncalls=None):
    n = ncalls or max(len(fs), 20)
    n = (n + len(fs) - 1) // len(fs) * len(fs)
    for f in fs:
        f()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for i in range(n):
            fs[i % len(fs)]()
        torch.cuda.synchronize()
    tot = sum(e.self_device_time_total for e in p.key_averages() if e.self_device_time_total)
    return tot / n


def measure(fs, tag="", prof=False):
    out = {}
    steps = [("eager", eager_us), ("graph", graph_us)] + ([("prof", prof_us)] if prof else [])
    for name, fn in steps:
        try:
            out[name] = fn(fs)
        except Exception as e:
            out[name] = float("nan")
            out[name + "_err"] = f"{type(e).__name__}: {str(e)[:80]}"
    return out
