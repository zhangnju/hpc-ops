"""Shared helpers: option handling, hpc-ops import path, ceilings, roofline model.
Drivers take --hpc-path / --aiter-path / --flydsl-path (see benchenv.py); the GPU is chosen by run_bench.py
(HIP_VISIBLE_DEVICES), or by the caller when a driver is run directly."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchenv

benchenv.init()
FP8_PEAK = 3.9e15  # measured fp8 MFMA ceiling on this machine (FLOP/s)
BF16_PEAK = 1.84e15  # measured bf16 MFMA ceiling
HBM_BW = 5.8e12  # measured HBM read ceiling (B/s)


def roofline(flops, bytes_, t_us, peak=FP8_PEAK):
    """returns dict: compute-floor us, bandwidth-floor us, ideal us (=max), roofline % (=ideal/measured), bound."""
    tc = flops / peak * 1e6
    tb = bytes_ / HBM_BW * 1e6
    ideal = max(tc, tb)
    return dict(
        t_comp_us=tc,
        t_bw_us=tb,
        ideal_us=ideal,
        roof_pct=100 * ideal / t_us,
        bound="compute" if tc >= tb else "memory",
        tf=flops / t_us / 1e6,
        tbs=bytes_ / t_us / 1e6,
    )


def use_hpc():
    return benchenv.hpc_module()


def emit(**row):
    print(json.dumps(row, default=float), flush=True)
