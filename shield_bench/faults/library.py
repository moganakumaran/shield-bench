"""Fault injection for SHIELD-Bench.

Each fault is a deterministic transformation of either:
  - the input DataFrame (data-plane faults),
  - the pipeline stage callable (control-plane faults),
  - or the ingest source (dependency faults).

A Fault has:
  - id          : unique slug
  - klass       : taxonomy class (matches Fig 3 in the paper)
  - risk        : LOW / MEDIUM / HIGH
  - apply(...)  : returns (df, ingest_override, stage_overrides) tuple
  - description : human-readable description for the diagnosis layer

This file defines 12 concrete faults across 8 classes. Each is
deterministic given a seed.
"""
from __future__ import annotations
import io
import random
from dataclasses import dataclass, field
from typing import Optional, Callable, Tuple
import numpy as np
import pandas as pd

from ..pipeline.pipeline import (
    DependencyOutageError, ResourceExhaustionError, TransformError,
    stage_ingest, stage_transform,
)


# ----------------------------------------------------------------
# Fault descriptor
# ----------------------------------------------------------------
@dataclass
class Fault:
    id: str
    klass: str            # one of the eight failure classes in Fig 3
    risk: str             # LOW | MEDIUM | HIGH
    description: str
    apply: Callable        # df, seed -> (df, ingest_override, stage_overrides)
    expected_failure_stage: str   # which stage we expect the fault to surface in


# ============================================================
# CLASS 1 — Schema drift
# ============================================================
def _schema_drift_renamed_col(df: pd.DataFrame, seed: int):
    """Upstream renames `passenger_count` -> `passengers`."""
    df = df.rename(columns={"passenger_count": "passengers"})
    return df, None, {}


def _schema_drift_type_change(df: pd.DataFrame, seed: int):
    """Upstream changes `trip_distance` from float to string with units."""
    df = df.copy()
    df["trip_distance"] = df["trip_distance"].astype(str) + " mi"
    return df, None, {}


# ============================================================
# CLASS 2 — Format corruption
# ============================================================
def _format_corruption_partial(df: pd.DataFrame, seed: int):
    """20% of rows have malformed pickup_ts."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    bad = rng.random(len(df)) < 0.20
    df.loc[bad, "pickup_ts"] = "NOT-A-DATE"
    return df, None, {}


def _format_corruption_encoding(df: pd.DataFrame, seed: int):
    """A column appears as bytes instead of str."""
    df = df.copy()
    df["payment_type"] = df["payment_type"].apply(lambda x: x.encode("utf-8"))
    return df, None, {}


# ============================================================
# CLASS 3 — Semantic / distributional drift
# ============================================================
def _semantic_drift_unit_change(df: pd.DataFrame, seed: int):
    """Upstream switches trip_distance from miles to kilometers (×1.609)."""
    df = df.copy()
    df["trip_distance"] = (df["trip_distance"] * 1.609).round(2)
    # fares stay the same -> downstream semantic-drift detection
    return df, None, {}


def _semantic_drift_null_spike(df: pd.DataFrame, seed: int):
    """30% of pickup_ts are now None — DQ contract should catch this."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    bad = rng.random(len(df)) < 0.30
    df.loc[bad, "pickup_ts"] = None
    return df, None, {}


# ============================================================
# CLASS 4 — Resource exhaustion
# ============================================================
def _resource_exhaustion_oom(df: pd.DataFrame, seed: int):
    """Force memory blow-up by patching transform with cartesian product."""
    def bad_transform(d):
        d = d.copy()
        # cross-join with itself on hour_of_day — explodes memory
        d["pickup_ts"] = pd.to_datetime(d["pickup_ts"])
        d["dropoff_ts"] = pd.to_datetime(d["dropoff_ts"])
        d["duration_min"] = (d["dropoff_ts"] - d["pickup_ts"]).dt.total_seconds() / 60.0
        d["avg_speed_mph"] = np.where(d["duration_min"] > 0,
                                       d["trip_distance"] / (d["duration_min"] / 60.0), 0.0)
        d["hour_of_day"] = d["pickup_ts"].dt.hour
        d["day_of_week"] = d["pickup_ts"].dt.dayofweek
        d["tip_pct"] = np.where(d["fare_amount"] > 0,
                                 d["tip_amount"] / d["fare_amount"], 0.0)
        # blow up memory: replicate every row 100x
        d = pd.concat([d] * 100, ignore_index=True)
        mem_mb = d.memory_usage(deep=True).sum() / (1024 * 1024)
        if mem_mb > 256:
            raise ResourceExhaustionError(
                f"transform output {mem_mb:.1f} MB exceeds budget 256.0 MB"
            )
        return d

    return df, None, {"transform": bad_transform}


# ============================================================
# CLASS 5 — Upstream dependency outage
# ============================================================
def _dependency_outage(df: pd.DataFrame, seed: int):
    """Source API is unreachable — ingest fails."""
    def bad_ingest(d):
        raise DependencyOutageError("upstream source API: connection refused (503)")
    return df, bad_ingest, {}


def _dependency_intermittent(df: pd.DataFrame, seed: int):
    """Source returns truncated payload (50% of records)."""
    rng = np.random.default_rng(seed)
    df = df.copy().sample(frac=0.5, random_state=seed).reset_index(drop=True)
    return df, None, {}


# ============================================================
# CLASS 6 — Transformation logic bug
# ============================================================
def _logic_bug_div_by_zero(df: pd.DataFrame, seed: int):
    """Set fare_amount=0 for some rows; existing transform handles it,
    but a buggy patched transform without the guard would crash."""
    def bad_transform(d):
        d = d.copy()
        d["pickup_ts"] = pd.to_datetime(d["pickup_ts"])
        d["dropoff_ts"] = pd.to_datetime(d["dropoff_ts"])
        d["duration_min"] = (d["dropoff_ts"] - d["pickup_ts"]).dt.total_seconds() / 60.0
        d["avg_speed_mph"] = np.where(d["duration_min"] > 0,
                                       d["trip_distance"] / (d["duration_min"] / 60.0), 0.0)
        d["hour_of_day"] = d["pickup_ts"].dt.hour
        d["day_of_week"] = d["pickup_ts"].dt.dayofweek
        # BUG: unsafe division by zero
        d["tip_pct"] = d["tip_amount"] / d["fare_amount"]
        if d["tip_pct"].isin([np.inf, -np.inf]).any() or d["tip_pct"].isna().any():
            raise TransformError("division-by-zero produced inf/nan in tip_pct")
        return d

    df = df.copy()
    rng = np.random.default_rng(seed)
    zero_mask = rng.random(len(df)) < 0.05
    df.loc[zero_mask, "fare_amount"] = 0.0
    df.loc[zero_mask, "tip_amount"] = 0.0
    df.loc[zero_mask, "total_amount"] = 0.5  # surcharge only

    return df, None, {"transform": bad_transform}


# ============================================================
# CLASS 7 — Cross-tenant contention (simulated as severe slowdown)
# ============================================================
def _cross_tenant_slowdown(df: pd.DataFrame, seed: int):
    """Aggregate stage slowed by 5x — surfaces as SLO breach, not crash."""
    import time as _t
    from ..pipeline.pipeline import stage_aggregate as _agg_orig

    def slow_aggregate(d):
        _t.sleep(0.25)   # 250ms artificial wait
        return _agg_orig(d)

    return df, None, {"aggregate": slow_aggregate}


# ============================================================
# CLASS 8 — Compositional failure (two faults at once)
# ============================================================
def _compositional_schema_plus_resource(df: pd.DataFrame, seed: int):
    """Schema drift AND resource pressure simultaneously."""
    df, _, ov_a = _schema_drift_renamed_col(df, seed)
    df, _, ov_b = _resource_exhaustion_oom(df, seed)
    merged = {**ov_a, **ov_b}
    return df, None, merged


# ============================================================
# REGISTRY
# ============================================================
FAULT_REGISTRY = [
    Fault("F01_schema_rename",   "Schema Drift",            "MEDIUM",
          "Upstream renamed column passenger_count -> passengers",
          _schema_drift_renamed_col, "validate"),

    Fault("F02_schema_type",     "Schema Drift",            "MEDIUM",
          "Upstream changed trip_distance type from float to string",
          _schema_drift_type_change, "validate"),

    Fault("F03_format_partial",  "Format Corruption",       "LOW",
          "20% of pickup_ts entries are malformed strings",
          _format_corruption_partial, "transform"),

    Fault("F04_format_encoding", "Format Corruption",       "LOW",
          "payment_type column arrives as bytes instead of str",
          _format_corruption_encoding, "validate"),

    Fault("F05_drift_units",     "Semantic Drift",          "HIGH",
          "Distance silently switched from miles to kilometers",
          _semantic_drift_unit_change, "(none — silent)"),

    Fault("F06_drift_nulls",     "Semantic Drift",          "HIGH",
          "Null rate on pickup_ts spikes to 30%",
          _semantic_drift_null_spike, "validate"),

    Fault("F07_resource_oom",    "Resource Exhaustion",     "LOW",
          "Memory blow-up in transform stage",
          _resource_exhaustion_oom, "transform"),

    Fault("F08_dep_outage",      "Dependency Outage",       "MEDIUM",
          "Upstream source API returns 503",
          _dependency_outage, "ingest"),

    Fault("F09_dep_partial",     "Dependency Outage",       "MEDIUM",
          "Upstream returns truncated batch (50% records)",
          _dependency_intermittent, "(none — silent)"),

    Fault("F10_logic_divzero",   "Logic Bug",               "HIGH",
          "Division by zero in tip_pct calculation",
          _logic_bug_div_by_zero, "transform"),

    Fault("F11_xtenant_slow",    "Cross-Tenant Contention", "MEDIUM",
          "Aggregate stage slowed by noisy neighbor",
          _cross_tenant_slowdown, "(none — SLO breach)"),

    Fault("F12_composite",       "Compositional",           "HIGH",
          "Schema drift + resource exhaustion simultaneously",
          _compositional_schema_plus_resource, "validate or transform"),
]


def get_fault(fault_id: str) -> Fault:
    for f in FAULT_REGISTRY:
        if f.id == fault_id:
            return f
    raise KeyError(fault_id)
