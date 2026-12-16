# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import importlib.metadata
import json

import torch

# tle is imported to check availability; the kernels import tle.language themselves.
# FlagTree (TLE) is optional: stock Triton >= 3.6 works, with slower fallbacks.
import triton

try:
    FLAGTREE_VERSION = importlib.metadata.version("flagtree")
except importlib.metadata.PackageNotFoundError:
    FLAGTREE_VERSION = None

from . import unsupported
from .activation import entry as activation
from .attention import entry as attention
from .fuse_moe import entry as moe
from .gemm import entry as gemm
from .communicator import allreduce as allreduce_ops
from .group_gemm import entry as group_gemm
from .iHC import entry as ihc
from .normalization import entry as normalization
from .rope import entry as rope
from .sampler import entry as sampler
from .stem import entry as stem
from .topk import entry as topk

try:
    from ..version import git_hash, version
except ImportError:
    git_hash, version = "unknown", "unknown"

_library = torch.library.Library("hpc", "FRAGMENT")


def register():
    for entry in (
        activation,
        attention,
        normalization,
        gemm,
        allreduce_ops,
        moe,
        group_gemm,
        ihc,
        rope,
        sampler,
        stem,
        topk,
        unsupported,
    ):
        entry.register(_library)
    _library.define("version() -> str")
    _library.impl("version", lambda: version, "CompositeExplicitAutograd")
    _library.define("built_json() -> str")
    metadata = json.dumps(
        {
            "version": version,
            "git-hash": git_hash,
            "backend": "rocm",
            "compiler": "flagtree" if FLAGTREE_VERSION else "triton",
            "flagtree": FLAGTREE_VERSION,
            "triton": triton.__version__,
        }
    )
    _library.impl("built_json", lambda: metadata, "CompositeExplicitAutograd")
