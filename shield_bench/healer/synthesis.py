"""Synthesis layer — generate a concrete remediation candidate.

Each remediation is a tuple of:
  - id              : reproducible identifier
  - description     : human-readable description (for audit log + UI)
  - input_patch     : optional callable applied to df before re-running
  - stage_overrides : optional dict of {stage_name: callable}
  - ingest_override : optional callable
  - risk_class      : "LOW" | "MEDIUM" | "HIGH"

This is a typed action space, exactly as described in Section IV-C.

We implement 8 concrete remediations covering all suggested_remediation_id
values produced by the diagnoser. An LLM-based synthesis layer would
extend this set with one-shot LLM-generated patches; for the empirical
study we use a fixed library so the experiment is deterministic.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable
import pandas as pd
import numpy as np
import time

from .diagnosis import Diagnosis, Hypothesis


@dataclass
class Remediation:
    id: str
    description: str
    input_patch: Optional[Callable] = None
    stage_overrides: dict = field(default_factory=dict)
    ingest_override: Optional[Callable] = None
    risk_class: str = "LOW"

    def apply_to_inputs(self, df, ingest_orig, stage_overrides_orig):
        """Compose this remediation with whatever overrides the fault installed.
        Order matters: remediation wins where it conflicts."""
        df_out = self.input_patch(df) if self.input_patch is not None else df
        ing_out = self.ingest_override if self.ingest_override is not None else ingest_orig
        ov_out = dict(stage_overrides_orig)
        ov_out.update(self.stage_overrides)
        return df_out, ing_out, ov_out


# ============================================================
# Concrete remediations
# ============================================================
def _patch_alias_column(df: pd.DataFrame) -> pd.DataFrame:
    """R_ALIAS_COLUMN: map common renames back to canonical names."""
    df = df.copy()
    aliases = {
        "passengers": "passenger_count",
        "pass_count": "passenger_count",
        "num_passengers": "passenger_count",
        "distance": "trip_distance",
        "miles": "trip_distance",
    }
    df = df.rename(columns={c: aliases[c] for c in df.columns if c in aliases})
    return df


def _patch_coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """R_COERCE_TYPE: parse numeric strings, strip units."""
    df = df.copy()
    if "trip_distance" in df.columns and df["trip_distance"].dtype == object:
        df["trip_distance"] = (
            df["trip_distance"]
            .astype(str).str.replace(" mi", "", regex=False)
            .str.replace(" km", "", regex=False)
            .pipe(pd.to_numeric, errors="coerce")
        )
    return df


def _patch_quarantine_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """R_QUARANTINE_NULL: drop rows with null in critical column."""
    df = df.copy()
    if "pickup_ts" in df.columns:
        df = df[df["pickup_ts"].notna()].reset_index(drop=True)
    return df


def _patch_quarantine_malformed(df: pd.DataFrame) -> pd.DataFrame:
    """R_QUARANTINE: drop malformed timestamp rows."""
    df = df.copy()
    if "pickup_ts" in df.columns:
        parsed = pd.to_datetime(df["pickup_ts"], errors="coerce")
        df = df[parsed.notna()].reset_index(drop=True)
        df["pickup_ts"] = parsed[parsed.notna()].dt.strftime("%Y-%m-%dT%H:%M:%S").values
    return df


def _patch_decode_bytes(df: pd.DataFrame) -> pd.DataFrame:
    """R_QUARANTINE / generic: decode bytes columns to str."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object and len(df) > 0 and isinstance(df[c].iloc[0], bytes):
            df[c] = df[c].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
    return df


def _retry_ingest_with_backoff(d):
    """R_RETRY_BACKOFF: simulate a retry that succeeds on the second attempt."""
    # Time elapsed for the retry — represented as a 100ms wait
    time.sleep(0.05)
    return d


def _rollback_transform(d):
    """R_ROLLBACK_TRANSFORM: revert to known-good transform implementation."""
    from ..pipeline.pipeline import stage_transform as orig
    return orig(d)


def _reduce_batch_transform(d):
    """R_REDUCE_BATCH: chunked transform that respects memory budget."""
    from ..pipeline.pipeline import stage_transform as orig
    chunks = []
    chunk_size = 5000
    for start in range(0, len(d), chunk_size):
        chunks.append(orig(d.iloc[start:start + chunk_size].copy()))
    return pd.concat(chunks, ignore_index=True)


# ============================================================
# Registry
# ============================================================
REMEDIATION_REGISTRY = {
    "R_ALIAS_COLUMN": Remediation(
        id="R_ALIAS_COLUMN",
        description="Rename incoming columns to canonical schema names",
        input_patch=_patch_alias_column,
        risk_class="LOW",
    ),
    "R_COERCE_TYPE": Remediation(
        id="R_COERCE_TYPE",
        description="Coerce string-typed numeric columns back to float",
        input_patch=_patch_coerce_types,
        risk_class="MEDIUM",
    ),
    "R_QUARANTINE_NULL": Remediation(
        id="R_QUARANTINE_NULL",
        description="Drop rows with null in critical column pickup_ts",
        input_patch=_patch_quarantine_nulls,
        risk_class="LOW",
    ),
    "R_QUARANTINE": Remediation(
        id="R_QUARANTINE",
        description="Drop malformed rows (unparseable timestamps; decode bytes)",
        input_patch=lambda d: _patch_decode_bytes(_patch_quarantine_malformed(d)),
        risk_class="LOW",
    ),
    "R_EXTEND_VOCAB": Remediation(
        id="R_EXTEND_VOCAB",
        description="Extend allowed vendor vocabulary (relax DQ contract)",
        # No patch needed in this harness: contracts are static
        risk_class="MEDIUM",
    ),
    "R_RETRY_BACKOFF": Remediation(
        id="R_RETRY_BACKOFF",
        description="Retry upstream ingest with exponential backoff",
        ingest_override=_retry_ingest_with_backoff,
        risk_class="LOW",
    ),
    "R_ROLLBACK_TRANSFORM": Remediation(
        id="R_ROLLBACK_TRANSFORM",
        description="Rollback transform stage to last-known-good implementation",
        stage_overrides={"transform": _rollback_transform},
        risk_class="MEDIUM",
    ),
    "R_REDUCE_BATCH": Remediation(
        id="R_REDUCE_BATCH",
        description="Chunked transform to respect memory budget",
        stage_overrides={"transform": _reduce_batch_transform},
        risk_class="LOW",
    ),
    "R_REBASELINE_OR_ESCALATE": Remediation(
        id="R_REBASELINE_OR_ESCALATE",
        description="Re-baseline drift detection thresholds (HIGH-risk; escalate)",
        risk_class="HIGH",
    ),
    "R_THROTTLE": Remediation(
        id="R_THROTTLE",
        description="Throttle competing workloads / re-route traffic",
        risk_class="MEDIUM",
    ),
}


def synthesize(diagnosis: Diagnosis) -> Optional[Remediation]:
    """Synthesize a remediation for the top hypothesis."""
    top = diagnosis.top
    if top is None or top.suggested_remediation_id is None:
        return None
    return REMEDIATION_REGISTRY.get(top.suggested_remediation_id)
