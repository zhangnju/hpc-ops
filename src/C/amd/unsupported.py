# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

SCHEMAS = ()

DEFERRED = {}


def _unimplemented(name, reason):
    def entry(*args, **kwargs):
        raise NotImplementedError(f"hpc::{name}: TODO(amd): {reason}")

    return entry


def register(library):
    for schema in SCHEMAS:
        library.define(schema)
        name = schema.split("(", 1)[0]
        entry = _unimplemented(name, DEFERRED[name])
        library.impl(name, entry, "CUDA")
