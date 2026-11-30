"""Evaluation routines.

Lazy exports let ``python -m shield_bench.eval.runner`` execute without
pre-importing that module as a side effect of loading this package.
"""
from __future__ import annotations

from importlib import import_module

__all__ = ["CONFIGS", "build_world", "run_single_incident", "run_memory_continual_study"]


def __getattr__(name):
    if name in __all__:
        return getattr(import_module(".runner", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
