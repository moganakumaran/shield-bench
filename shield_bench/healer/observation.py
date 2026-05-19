"""Observation layer — produces a State Bundle from a pipeline run.

The State Bundle is the canonical input to the Diagnosis layer.
It combines:
  - structured metrics (per-stage duration, row counts)
  - typed exception info (error_type, error_msg, error_stage)
  - data-quality probes (null rates, distributional moments)
  - lineage hints (which columns are present, which contracts ran)

The point is to be a *small*, *typed*, *low-latency* representation
that the diagnosis layer can consume without pulling raw logs.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import pandas as pd
import numpy as np


@dataclass
class StateBundle:
    success: bool
    total_ms: float

    # error info (None if success)
    error_stage: Optional[str] = None
    error_type: Optional[str] = None
    error_msg: Optional[str] = None

    # per-stage metrics
    stage_durations_ms: dict = field(default_factory=dict)
    stage_row_counts:   dict = field(default_factory=dict)  # name -> (in, out)

    # data probes (input df)
    n_records_in: int = 0
    columns_in: list = field(default_factory=list)
    dtype_summary: dict = field(default_factory=dict)
    null_rates: dict = field(default_factory=dict)
    numeric_stats: dict = field(default_factory=dict)

    # SLO breach signal
    slo_ms_budget: float = 200.0
    slo_breach: bool = False

    def to_dict(self):
        return asdict(self)


def build_state_bundle(df_in: pd.DataFrame, run, slo_ms_budget: float = 200.0) -> StateBundle:
    """Build a StateBundle from the input df and a PipelineRun."""
    bundle = StateBundle(
        success=run.success,
        total_ms=run.total_ms,
        error_stage=run.error_stage,
        error_type=run.error_type,
        error_msg=run.error_msg,
        slo_ms_budget=slo_ms_budget,
        slo_breach=(run.total_ms > slo_ms_budget),
    )

    for s in run.stages:
        bundle.stage_durations_ms[s.name] = round(s.duration_ms, 2)
        bundle.stage_row_counts[s.name] = (s.n_in, s.n_out)

    # data probes (cheap)
    if df_in is not None and len(df_in) > 0:
        bundle.n_records_in = len(df_in)
        bundle.columns_in = list(df_in.columns)
        bundle.dtype_summary = {c: str(df_in[c].dtype) for c in df_in.columns}
        bundle.null_rates = {
            c: float(df_in[c].isna().mean()) for c in df_in.columns
        }
        for c in df_in.columns:
            try:
                if pd.api.types.is_numeric_dtype(df_in[c]):
                    s = df_in[c]
                    bundle.numeric_stats[c] = {
                        "mean": float(s.mean()),
                        "std":  float(s.std()),
                        "min":  float(s.min()),
                        "max":  float(s.max()),
                    }
            except Exception:
                pass

    return bundle
