"""A five-stage data transformation pipeline.

The pipeline mirrors a real enterprise ETL with these stages:
   ingest -> validate -> transform -> aggregate -> materialize

Each stage runs as a pure function over a DataFrame so the harness
can replay/sandbox each stage in isolation. Stages raise typed
exceptions (PipelineError subclasses) so the diagnosis layer has
machine-readable failure signals.
"""
from __future__ import annotations
import time
import logging
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
import numpy as np

from .dataset import SCHEMA_V1, DQ_CONTRACTS_V1


log = logging.getLogger("pipeline")


# ---- Exception hierarchy (typed signals for the diagnosis layer) ----
class PipelineError(Exception):
    """Base for all pipeline-stage failures."""
    stage: str = "unknown"


class SchemaMismatchError(PipelineError):
    stage = "validate"


class DataQualityError(PipelineError):
    stage = "validate"


class TransformError(PipelineError):
    stage = "transform"


class ResourceExhaustionError(PipelineError):
    stage = "transform"


class DependencyOutageError(PipelineError):
    stage = "ingest"


@dataclass
class StageResult:
    name: str
    duration_ms: float
    n_in: int
    n_out: int
    error: Optional[str] = None
    error_type: Optional[str] = None


@dataclass
class PipelineRun:
    success: bool
    stages: list = field(default_factory=list)
    output: Optional[pd.DataFrame] = None
    error_stage: Optional[str] = None
    error_type: Optional[str] = None
    error_msg: Optional[str] = None
    total_ms: float = 0.0


# --------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------
def stage_ingest(df: pd.DataFrame) -> pd.DataFrame:
    """Identity stage — represents reading from upstream source.

    Faults that target the source/broker raise DependencyOutageError
    *before* this stage by short-circuiting the runner.
    """
    return df.copy()


def stage_validate(df: pd.DataFrame, schema: dict = None, dq_contracts: dict = None) -> pd.DataFrame:
    """Apply schema contract and data-quality contracts.

    Raises SchemaMismatchError or DataQualityError on contract violation.
    The output is the input restricted to the contracted columns.
    """
    schema = schema or SCHEMA_V1
    dq_contracts = dq_contracts or DQ_CONTRACTS_V1

    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise SchemaMismatchError(f"missing columns: {missing}")

    # type checks — coerce safely where possible
    for col, expected in schema.items():
        actual = str(df[col].dtype)
        if expected == "string" and actual not in ("object", "string", "str"):
            raise SchemaMismatchError(f"column {col} expected string, got {actual}")
        if expected == "int64" and "int" not in actual.lower():
            raise SchemaMismatchError(f"column {col} expected int, got {actual}")
        if expected == "float64" and "float" not in actual.lower():
            raise SchemaMismatchError(f"column {col} expected float, got {actual}")

    for name, predicate in dq_contracts.items():
        try:
            ok = predicate(df)
        except Exception as e:
            raise DataQualityError(f"contract {name} raised {type(e).__name__}: {e}")
        if not ok:
            raise DataQualityError(f"contract {name} failed")

    return df[list(schema.keys())].copy()


def stage_transform(df: pd.DataFrame, memory_budget_mb: float = 256.0) -> pd.DataFrame:
    """Derive analytic columns. Pure pandas.

    Memory budget is enforced naively (counted as DataFrame.memory_usage MB).
    A breach raises ResourceExhaustionError.
    """
    df = df.copy()
    df["pickup_ts"] = pd.to_datetime(df["pickup_ts"])
    df["dropoff_ts"] = pd.to_datetime(df["dropoff_ts"])
    df["duration_min"] = (df["dropoff_ts"] - df["pickup_ts"]).dt.total_seconds() / 60.0
    # speed (mph) with safe division
    df["avg_speed_mph"] = np.where(
        df["duration_min"] > 0,
        df["trip_distance"] / (df["duration_min"] / 60.0),
        0.0,
    )
    df["hour_of_day"] = df["pickup_ts"].dt.hour
    df["day_of_week"] = df["pickup_ts"].dt.dayofweek

    # tip percentage
    df["tip_pct"] = np.where(
        df["fare_amount"] > 0,
        df["tip_amount"] / df["fare_amount"],
        0.0,
    )

    # enforce memory budget
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    if mem_mb > memory_budget_mb:
        raise ResourceExhaustionError(
            f"transform output {mem_mb:.1f} MB exceeds budget {memory_budget_mb} MB"
        )

    return df


def stage_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Daily-zone aggregation — typical materialized-view target."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["pickup_ts"]).dt.date
    agg = (
        df.groupby(["date", "pu_zone"], as_index=False)
        .agg(
            n_trips=("trip_distance", "size"),
            mean_fare=("fare_amount", "mean"),
            mean_distance=("trip_distance", "mean"),
            mean_tip_pct=("tip_pct", "mean"),
            total_revenue=("total_amount", "sum"),
        )
    )
    return agg


def stage_materialize(df: pd.DataFrame) -> pd.DataFrame:
    """Round and finalize columns for warehouse storage."""
    df = df.copy()
    for col in ("mean_fare", "mean_distance", "mean_tip_pct", "total_revenue"):
        if col in df.columns:
            df[col] = df[col].round(2)
    return df


# --------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------
STAGES = [
    ("ingest",     stage_ingest),
    ("validate",   stage_validate),
    ("transform",  stage_transform),
    ("aggregate",  stage_aggregate),
    ("materialize", stage_materialize),
]


def run_pipeline(df_in: pd.DataFrame,
                 ingest_override=None,
                 stage_overrides: dict = None) -> PipelineRun:
    """Execute the pipeline.

    `ingest_override`: callable replacing stage_ingest (for dependency-outage faults).
    `stage_overrides`: dict mapping stage name -> callable replacement
                       (used by remediations to apply patches).
    """
    stage_overrides = stage_overrides or {}
    run = PipelineRun(success=False)
    t0 = time.perf_counter()

    df = df_in
    for name, fn in STAGES:
        # apply override if present
        if name == "ingest" and ingest_override is not None:
            fn = ingest_override
        if name in stage_overrides:
            fn = stage_overrides[name]

        t_s = time.perf_counter()
        n_in = len(df) if df is not None else 0
        try:
            df = fn(df)
            sr = StageResult(name=name,
                             duration_ms=(time.perf_counter() - t_s) * 1000,
                             n_in=n_in,
                             n_out=len(df) if df is not None else 0)
            run.stages.append(sr)
        except PipelineError as e:
            sr = StageResult(
                name=name,
                duration_ms=(time.perf_counter() - t_s) * 1000,
                n_in=n_in, n_out=0,
                error=str(e),
                error_type=type(e).__name__,
            )
            run.stages.append(sr)
            run.error_stage = name
            run.error_type = type(e).__name__
            run.error_msg = str(e)
            run.total_ms = (time.perf_counter() - t0) * 1000
            return run
        except Exception as e:  # noqa: BLE001
            sr = StageResult(
                name=name,
                duration_ms=(time.perf_counter() - t_s) * 1000,
                n_in=n_in, n_out=0,
                error=f"{type(e).__name__}: {e}",
                error_type=type(e).__name__,
            )
            run.stages.append(sr)
            run.error_stage = name
            run.error_type = type(e).__name__
            run.error_msg = str(e)
            run.total_ms = (time.perf_counter() - t0) * 1000
            return run

    run.success = True
    run.output = df
    run.total_ms = (time.perf_counter() - t0) * 1000
    return run
