"""Shared environment handling for the AMD (ROCm) benchmark drivers.

Every driver imports this module (through its group's ``common.py`` / ``lib.py``).  Importing it
does not touch the GPU.  ``init()`` consumes the options below from ``sys.argv`` so that the
drivers keep their original positional arguments:

  --hpc-path DIR      directory that contains the ``hpc`` package (default: <repo>/build/lib.*)
  --aiter-path DIR    AITER source checkout (default: whatever ``import aiter`` finds)
  --flydsl-path DIR   FlyDSL source checkout (default: whatever ``import kernels`` finds)
  --out-dir DIR       where a driver that writes files puts them
  --out-file FILE     result file of the misc drivers
  --max-use PCT       a GPU counts as idle at or below this rocm-smi utilisation (default 5)
  --cases LIST        run only these cases, e.g. ``4096:1,8192:2`` (the tuple fields of CASES)
  --match TEXT        misc drivers: only measure rows whose "op case impl" contains TEXT

``python3 benchenv.py gpu-map [HIP_INDEX]`` prints the HIP-index -> rocm-smi-index table;
``python3 benchenv.py check --need hpc,aiter,flydsl [path options]`` verifies the requirements.
"""

import argparse
import glob
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARGS = None
_SMI = []


def parser():
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("--hpc-path")
    ap.add_argument("--aiter-path")
    ap.add_argument("--flydsl-path")
    ap.add_argument("--out-dir")
    ap.add_argument("--out-file")
    ap.add_argument("--max-use", type=float, default=5.0)
    ap.add_argument("--cases")
    ap.add_argument("--match")
    return ap


def init():
    """Parse and strip the shared options from sys.argv (idempotent); put the given paths on sys.path."""
    global ARGS
    if ARGS is not None:
        return ARGS
    ARGS, rest = parser().parse_known_args(sys.argv[1:])
    sys.argv[1:] = rest
    for p in (ARGS.aiter_path, ARGS.flydsl_path):
        if p:
            sys.path.insert(0, os.path.abspath(p))
    return ARGS


def die(msg):
    sys.stderr.write("error: " + msg + "\n")
    raise SystemExit(2)


def hpc_module():
    """Import and return the ``hpc`` package (build/lib.* of this checkout unless --hpc-path is given)."""
    a = init()
    if a.hpc_path:
        cand = [os.path.abspath(a.hpc_path)]
    else:
        cand = sorted(glob.glob(os.path.join(REPO, "build", "lib.*")))[:1]
    for c in cand:
        if not os.path.isdir(os.path.join(c, "hpc")):
            die(f"no 'hpc' package under {c}; build it first with `make rocm` (or pass --hpc-path)")
        sys.path.insert(0, c)
    if not cand and importlib.util.find_spec("hpc") is None:
        die(
            f"no build output found under {REPO}/build/lib.*; run `make rocm` in the repository "
            "root (or pass --hpc-path DIR)"
        )
    import hpc

    sys.stderr.write(f"hpc imported from {os.path.dirname(hpc.__file__)}\n")
    return hpc


def _need(what, pkg, path, url_hint):
    if path:
        if not os.path.isdir(os.path.join(os.path.abspath(path), pkg)):
            die(
                f"--{what}-path {path} does not contain an importable '{pkg}' directory ({url_hint})"
            )
    elif importlib.util.find_spec(pkg) is None:
        die(
            f"{what.upper()} is not available: pass --{what}-path /path/to/{what} ({url_hint}) "
            f"or install it so that `import {pkg}` works"
        )


def need_aiter():
    a = init()
    _need("aiter", "aiter", a.aiter_path, "AITER source checkout, commit 300869ea2")
    return a.aiter_path


def need_flydsl():
    """FlyDSL source checkout (provides ``kernels`` and ``tests.kernels``) plus the flydsl wheel."""
    a = init()
    _need("flydsl", "kernels", a.flydsl_path, "FlyDSL source checkout, commit fb3664a82")
    if importlib.util.find_spec("flydsl") is None:
        die("the 'flydsl' runtime is not installed: pip install flydsl==0.5.5 --no-deps")
    return a.flydsl_path


def flydsl_root():
    """Directory of the FlyDSL checkout (needed where a script loads a test file by path)."""
    a = init()
    need_flydsl()
    if a.flydsl_path:
        return os.path.abspath(a.flydsl_path)
    return os.path.dirname(
        os.path.dirname(importlib.util.find_spec("kernels").submodule_search_locations[0])
    )


def tests_dir():
    """The repository's tests/ directory (test helpers used for reference implementations)."""
    return os.path.join(REPO, "tests")


def out_dir(default_name):
    a = init()
    d = a.out_dir or os.path.join("bench_out", default_name)
    os.makedirs(d, exist_ok=True)
    return d


def filter_cases(cases):
    """Apply --cases to a list of case tuples (fields joined with ':')."""
    spec = init().cases
    if not spec:
        return cases
    want = {tuple(int(v) for v in item.split(":")) for item in spec.split(",") if item}
    out = [c for c in cases if tuple(c) in want]
    if not out:
        die(f"--cases {spec} matches none of the cases of this driver")
    return out


# ---------------------------------------------------------------- GPU index mapping and utilisation
def hip_to_smi():
    """{HIP device index: rocm-smi index}, matched by PCI bus id (the two numberings differ)."""
    import torch

    smi = {}
    out = subprocess.run(["rocm-smi", "--showbus"], capture_output=True, text=True).stdout
    for m in re.finditer(r"GPU\[(\d+)\].*PCI Bus: [0-9a-fA-F]+:([0-9a-fA-F]{2}):", out):
        smi[int(m.group(2), 16)] = int(m.group(1))
    return {
        i: smi[torch.cuda.get_device_properties(i).pci_bus_id]
        for i in range(torch.cuda.device_count())
    }


def smi_index():
    """rocm-smi index of the GPU this process runs on (device 0 after HIP_VISIBLE_DEVICES)."""
    if not _SMI:
        _SMI.append(hip_to_smi()[0])
    return _SMI[0]


def gpu_use(idx=None):
    """GPU utilisation in percent from rocm-smi, or None when it cannot be read."""
    idx = smi_index() if idx is None else idx
    out = subprocess.run(
        ["rocm-smi", "-d", str(idx), "--showuse"], capture_output=True, text=True
    ).stdout
    for line in out.splitlines():
        if "GPU use" in line:
            digits = re.findall(r"[0-9.]+", line.split(":")[-1])
            return float(digits[0]) if digits else 0.0
    return None


def wait_idle(limit=None, tries=600, poll=2.0):
    """Poll until the GPU is at or below ``limit`` percent; False when it is still busy after ``tries``."""
    limit = init().max_use if limit is None else limit
    u = None
    for _ in range(tries):
        u = gpu_use()
        if u is None or u <= limit:
            return True
        time.sleep(poll)
    sys.stderr.write(f"GPU still busy after {tries} polls (last {u}%)\n")
    return False


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "gpu-map":
        table = hip_to_smi()
        if len(sys.argv) > 2:
            print(table[int(sys.argv[2])])
        else:
            for h, s in table.items():
                print(f"HIP {h} -> rocm-smi {s}")
    elif len(sys.argv) >= 2 and sys.argv[1] == "check":
        ap = parser()
        ap.add_argument("--need", default="")
        ARGS = ap.parse_args(sys.argv[2:])
        for p in (ARGS.aiter_path, ARGS.flydsl_path):
            if p:
                sys.path.insert(0, os.path.abspath(p))
        need = [n for n in ARGS.need.split(",") if n]
        if "hpc" in need:
            hpc_module()
        if "aiter" in need:
            need_aiter()
        if "flydsl" in need:
            need_flydsl()
        print("requirements ok:", ",".join(need) or "(none)")
    else:
        print(__doc__)
