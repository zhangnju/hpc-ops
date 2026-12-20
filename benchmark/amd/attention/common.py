"""Shared helpers: timing (CUDA graph, GPU time), float64 reference, metrics."""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchenv

benchenv.init()
import torch
import triton.testing as tt
from graph_timing import graph_bench

FP8 = torch.float8_e4m3fn
CEIL_BF16_TF = 1840.0  # measured bf16 MFMA ceiling on this machine
CEIL_FP8_TF = 3900.0  # measured fp8 MFMA ceiling
CEIL_HBM_TBS = 5.8  # measured HBM read ceiling


def use_hpc():
    return benchenv.hpc_module()


def bench_graph(fn, rep=100):
    """GPU time (ms) per call of fn: CUDA graph of n calls (n from the device time, see graph_timing.py), median of 10 replays."""
    return graph_bench(fn, rep=rep, n_retries=10)


def graph_time_rot(make_fn, kv_bytes, target_bytes=1.5e9, max_copies=64, reps=20):
    """Decode timing: CUDA graph over R rotating KV copies (defeats MALL/L2 reuse). Returns (us/launch, R)."""
    R = int(min(max_copies, max(1, -(-target_bytes // kv_bytes))))
    fns = [make_fn(i) for i in range(R)]
    for f in fns[:2]:
        f()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for f in fns:
            f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for f in fns:
            f()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / R)
    ts.sort()
    return ts[len(ts) // 2], R


def ref_attn_f64(q, k, v, causal=True, scale=None):
    """q [B,Sq,HQ,D], k/v [B,Sk,HKV,D] (any dtype, upcast to float64). bottom-right aligned causal. returns [B,Sq,HQ,D] f64."""
    B, Sq, HQ, D = q.shape
    Sk, HKV = k.shape[1], k.shape[2]
    g = HQ // HKV
    scale = scale or D**-0.5
    out = torch.empty(B, Sq, HQ, v.shape[-1], dtype=torch.float64, device=q.device)
    qi = torch.arange(Sq, device=q.device)[:, None] + (Sk - Sq)
    ki = torch.arange(Sk, device=q.device)[None, :]
    mask = ki <= qi if causal else None
    for b in range(B):
        for h in range(HKV):
            kk = k[b, :, h].double()
            vv = v[b, :, h].double()
            qq = q[b, :, h * g : (h + 1) * g].double().permute(1, 0, 2)  # g,Sq,D
            s = torch.matmul(qq, kk.T) * scale
            if mask is not None:
                s = s.masked_fill(~mask, float("-inf"))
            p = torch.softmax(s, -1)
            out[b, :, h * g : (h + 1) * g] = torch.matmul(p, vv).permute(1, 0, 2)
    return out


def metrics(out, ref):
    a = out.double().flatten()
    b = ref.double().flatten()
    cos = torch.dot(a, b) / (a.norm() * b.norm())
    rel = (a - b).norm() / b.norm()
    return dict(
        cos=float(cos),
        rel_err=float(rel),
        max_abs=float((a - b).abs().max()),
        finite=bool(torch.isfinite(a).all()),
    )


def emit(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def gpu_use_ok():
    """GPU utilisation (%) of the device this process runs on (0.0 when rocm-smi cannot be read)."""
    return benchenv.gpu_use() or 0.0
