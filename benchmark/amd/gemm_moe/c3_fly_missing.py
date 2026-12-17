"""Cost of stages FlyDSL's 2-stage bench omits (AITER kernels, graph GPU time): moe_sorting(block 64), per-token fp8 quant of x and of stage-1 output. usage: c3_fly_missing.py E T... [--aiter-path DIR]"""

import sys
from common import *

benchenv.need_aiter()
import torch, aiter
from aiter import dtypes
from aiter.fused_moe import moe_sorting, fused_topk
from aiter.ops.quant import per_token_quant_hip
from gt import measure

E = int(sys.argv[1])
topk, H, I = 8, 7168, 2048
torch.manual_seed(0)
for T in [int(a) for a in sys.argv[2:]]:
    x = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
    score = torch.randn(T, E, dtype=torch.bfloat16, device="cuda")
    tw, ti = fused_topk(x, score, topk, True)
    o1 = torch.randn(T * topk, I, dtype=torch.bfloat16, device="cuda")
    fs = {
        "sort": lambda: moe_sorting(ti, tw, E, H, torch.bfloat16, 64),
        "quant_x": lambda: per_token_quant_hip(x, quant_dtype=dtypes.fp8),
        "quant_stage1_out": lambda: per_token_quant_hip(o1, quant_dtype=dtypes.fp8),
    }
    res = {}
    for k, f in fs.items():
        f()
        torch.cuda.synchronize()
        r = measure([f])
        res[k] = dict(eager_us=round(r["eager"], 1), graph_us=round(r["graph"], 1))
    emit(op="fly_missing", E=E, T=T, **res)
