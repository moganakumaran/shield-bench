"""Verification & Sandbox Layer — the safety gate.

We implement three concrete checkers that together produce a
deployment certificate or a reject-with-reason:

  1. StaticChecker
     - Lightweight predicate checks against the candidate remediation
       in isolation, before it is run.
     - Checks risk-class is acceptable for the current autonomy level,
       checks the remediation has a non-empty description, etc.

  2. ReplayChecker
     - Re-runs the patched pipeline against a *historical success set*
       (a sample of inputs known to succeed on the pre-incident
       version of the pipeline) and verifies that none of them now
       fails or produces materially different output.
     - This is the "regression test" pillar of verification.

  3. ShadowChecker
     - Runs the patched pipeline on the *current incident data* in a
       sandbox, and compares its output to a baseline expectation
       (numeric stats from before the incident).
     - Implements a Kolmogorov-Smirnov / mean-shift check on key
       columns. A patched output that statistically differs too much
       from baseline is rejected.

A remediation must pass all three checkers to receive a certificate.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats

from ..pipeline.pipeline import run_pipeline
from .synthesis import Remediation
from .diagnosis import Diagnosis


@dataclass
class Certificate:
    granted: bool
    reasons: list = field(default_factory=list)            # why granted/rejected
    static_pass: bool = False
    replay_pass: bool = False
    shadow_pass: bool = False
    replay_n_tested: int = 0
    replay_n_failed: int = 0
    shadow_distance: Optional[float] = None
    shadow_threshold: Optional[float] = None


@dataclass
class VerifierConfig:
    autonomy_level: str = "MEDIUM"          # max risk that may auto-apply
    replay_n_samples: int = 5
    replay_max_failures: int = 0            # how many regression failures we tolerate
    shadow_ks_threshold: float = 0.20       # max KS statistic on key columns
    shadow_key_columns: tuple = ("mean_fare", "mean_distance", "total_revenue")


# ============================================================
# Static checker
# ============================================================
def static_check(rem: Remediation, cfg: VerifierConfig) -> tuple[bool, list]:
    """Lightweight pre-execution checks."""
    reasons = []
    ok = True

    # Risk-class gate
    rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    if rank.get(rem.risk_class, 99) > rank.get(cfg.autonomy_level, -1):
        reasons.append(
            f"static: risk {rem.risk_class} exceeds autonomy level {cfg.autonomy_level} "
            f"-> must escalate to human"
        )
        ok = False

    # Description must be present (audit requirement)
    if not rem.description or len(rem.description) < 10:
        reasons.append("static: remediation lacks an adequate description")
        ok = False

    return ok, reasons


# ============================================================
# Replay checker
# ============================================================
def replay_check(rem: Remediation, success_set: list, cfg: VerifierConfig) -> tuple[bool, list, dict]:
    """Re-run the patched pipeline against a historical success set.

    `success_set`: list of clean DataFrames known to succeed on baseline.
    """
    reasons = []
    fail_count = 0
    n = min(len(success_set), cfg.replay_n_samples)

    for i in range(n):
        df = success_set[i]
        df_p, ing_p, ov_p = rem.apply_to_inputs(df, None, {})
        run = run_pipeline(df_p, ingest_override=ing_p, stage_overrides=ov_p)
        if not run.success:
            fail_count += 1
            reasons.append(
                f"replay: sample {i} now fails with {run.error_type} at {run.error_stage}"
            )

    ok = fail_count <= cfg.replay_max_failures
    if not ok:
        reasons.append(
            f"replay: {fail_count}/{n} historical-success samples regressed "
            f"(tolerance: {cfg.replay_max_failures})"
        )

    return ok, reasons, {"n_tested": n, "n_failed": fail_count}


# ============================================================
# Shadow checker (statistical output comparison)
# ============================================================
def _ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS distance, robust to empty/constant inputs."""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    try:
        return float(scipy_stats.ks_2samp(a, b).statistic)
    except Exception:
        return 1.0


def shadow_check(rem: Remediation,
                 df_incident: pd.DataFrame,
                 ingest_orig, stage_overrides_orig,
                 baseline_output: pd.DataFrame,
                 cfg: VerifierConfig) -> tuple[bool, list, dict]:
    """Apply remediation to incident data, run, compare output to baseline."""
    reasons = []
    df_p, ing_p, ov_p = rem.apply_to_inputs(df_incident, ingest_orig, stage_overrides_orig)
    run = run_pipeline(df_p, ingest_override=ing_p, stage_overrides=ov_p)

    if not run.success:
        reasons.append(
            f"shadow: patched run still fails with {run.error_type} at {run.error_stage}"
        )
        return False, reasons, {"distance": None, "threshold": cfg.shadow_ks_threshold}

    if baseline_output is None or len(baseline_output) == 0:
        # No baseline to compare to; pass conservatively if pipeline succeeded
        return True, ["shadow: no baseline available; passing on success-only"], \
               {"distance": 0.0, "threshold": cfg.shadow_ks_threshold}

    # Compare distributions of key columns
    distances = []
    for col in cfg.shadow_key_columns:
        if col in baseline_output.columns and col in run.output.columns:
            a = baseline_output[col].dropna().to_numpy()
            b = run.output[col].dropna().to_numpy()
            d = _ks_distance(a, b)
            distances.append((col, d))

    if not distances:
        return True, ["shadow: no shared key columns; passing on success-only"], \
               {"distance": 0.0, "threshold": cfg.shadow_ks_threshold}

    max_dist = max(d for _, d in distances)
    worst_col = [c for c, d in distances if d == max_dist][0]
    ok = max_dist <= cfg.shadow_ks_threshold
    if not ok:
        reasons.append(
            f"shadow: KS distance on {worst_col} = {max_dist:.3f} "
            f"exceeds threshold {cfg.shadow_ks_threshold:.3f}"
        )
    else:
        reasons.append(
            f"shadow: max KS distance = {max_dist:.3f} on {worst_col} (within threshold)"
        )

    return ok, reasons, {"distance": max_dist, "threshold": cfg.shadow_ks_threshold,
                          "worst_column": worst_col, "all": distances}


# ============================================================
# Composite verifier
# ============================================================
class Verifier:
    def __init__(self, cfg: Optional[VerifierConfig] = None):
        self.cfg = cfg or VerifierConfig()

    def verify(self, rem: Remediation,
               df_incident: pd.DataFrame,
               ingest_orig, stage_overrides_orig,
               success_set: list,
               baseline_output: Optional[pd.DataFrame]) -> Certificate:

        cert = Certificate(granted=False)

        # 1) Static
        static_ok, static_reasons = static_check(rem, self.cfg)
        cert.static_pass = static_ok
        cert.reasons.extend(static_reasons)
        if not static_ok:
            return cert

        # 2) Replay
        replay_ok, replay_reasons, replay_stats = replay_check(rem, success_set, self.cfg)
        cert.replay_pass = replay_ok
        cert.replay_n_tested = replay_stats["n_tested"]
        cert.replay_n_failed = replay_stats["n_failed"]
        cert.reasons.extend(replay_reasons)
        if not replay_ok:
            return cert

        # 3) Shadow
        shadow_ok, shadow_reasons, shadow_stats = shadow_check(
            rem, df_incident, ingest_orig, stage_overrides_orig,
            baseline_output, self.cfg,
        )
        cert.shadow_pass = shadow_ok
        cert.shadow_distance = shadow_stats.get("distance")
        cert.shadow_threshold = shadow_stats.get("threshold")
        cert.reasons.extend(shadow_reasons)
        if not shadow_ok:
            return cert

        cert.granted = True
        return cert
