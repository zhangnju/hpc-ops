"""CUDA-graph GPU timing shared by the attention and misc drivers.

triton.testing.do_bench_cudagraph picks the number of calls per graph from an *eager* time
estimate.  For a library whose eager call is dominated by host work (FlyDSL: ~100 ms per eager
call for a ~25 us kernel) that estimate gives one call per graph, so the graph-launch latency
(~10-13 us) is added to every measurement.  graph_bench estimates the per-call time from a
short graph instead, so the number of calls per graph depends on the device time only.
"""

import torch


def _capture(fn, n):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(n):
            fn()
    return graph


def _replay_ms(graph, retries):
    times = []
    for _ in range(retries):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    times.sort()
    return times[len(times) // 2]


def graph_bench(fn, rep=100, n_retries=10, min_calls=10, max_calls=20000):
    """Median GPU time (ms) per call of fn: a graph of n calls, n = rep ms / (device time per call)."""
    fn()
    torch.cuda.synchronize()
    probe = _capture(fn, min_calls)
    probe.replay()  # warm
    torch.cuda.synchronize()
    est_ms = _replay_ms(probe, 5) / min_calls
    del probe
    n = int(max(min_calls, min(max_calls, rep / est_ms)))
    graph = _capture(fn, n)
    graph.replay()
    torch.cuda.synchronize()
    return _replay_ms(graph, n_retries) / n
