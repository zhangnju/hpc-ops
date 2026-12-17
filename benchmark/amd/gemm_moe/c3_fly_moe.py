"""FlyDSL moe_gemm_2stage (FP8) stage1 / stage2(reduce) via its own bench driver, _time_launch replaced by graph GPU time (gt.py).
usage: c3_fly_moe.py E T [tile_m tile_n tile_k] --flydsl-path DIR [--aiter-path DIR]    (H=7168 I=2048 topk=8)
"""

import importlib.util
import os
import sys

from common import *

FLY = benchenv.flydsl_root()
sys.path.insert(0, FLY)
import torch
from gt import graph_us

spec = importlib.util.spec_from_file_location(
    "fly_moe_test", os.path.join(FLY, "tests", "kernels", "test_moe_gemm_2stage.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
E, T = int(sys.argv[1]), int(sys.argv[2])
tiles = [int(v) for v in sys.argv[3:6]] if len(sys.argv) >= 6 else [64, 64, 128]
orig = mod._time_launch
stages = iter(["stage1", "stage2_atomic", "stage2_reduce"])


def patched(compiled, args, *, num_warmup, num_iters):
    name = next(stages)
    f = lambda: compiled(*args[:-1], torch.cuda.current_stream())
    eager = orig(compiled, args, num_warmup=num_warmup, num_iters=num_iters)
    try:
        g = graph_us([f], ncalls=20)
    except Exception as e:
        g = float("nan")
        print("graph error", type(e).__name__, str(e)[:100], file=sys.stderr)
    emit(op="flydsl_" + name, E=E, T=T, tile=tiles, eager_us=eager, graph_us=g)
    return g if g == g else eager


mod._time_launch = patched
mod._bench_main(
    [
        "--in_dtype",
        "fp8",
        "-dim",
        "7168,2048",
        "-t",
        str(T),
        "-e",
        str(E),
        "-k",
        "8",
        "--tile_m",
        str(tiles[0]),
        "--tile_n",
        str(tiles[1]),
        "--tile_k",
        str(tiles[2]),
        "--num_warmup",
        "10",
        "--num_iters",
        "100",
    ]
)
