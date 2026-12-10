# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_tensor(tensor, reference, dtype, name, contiguous=True):
    require(
        tensor.is_cuda and tensor.device == reference.device,
        f"{name} must be on the same GPU as the input",
    )
    require(tensor.dtype == dtype, f"{name} has an unsupported dtype")
    if contiguous:
        require(tensor.is_contiguous(), f"{name} must be contiguous")


_tle_checked = set()


def require_tle_primitive(require_tle, primitive):
    """Call FlagTree's require_tle across API versions (0.7: backend, primitive; 0.8: primitive).

    The answer cannot change within a process and the check walks FlagTree's
    primitive table (~20us), so each primitive is verified once.
    """
    if primitive in _tle_checked:
        return
    try:
        require_tle("amd", primitive)
    except TypeError:
        require_tle(primitive)
    _tle_checked.add(primitive)


def check_bf16(tensor, reference, name):
    check_tensor(tensor, reference, torch.bfloat16, name)
