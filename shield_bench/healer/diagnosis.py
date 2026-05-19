"""Diagnosis layer.

We implement TWO diagnosers:

1. RuleBasedDiagnoser
   - Uses typed exception info + data probes + baseline statistics
     to produce a ranked list of root-cause hypotheses.
   - Deterministic, fast, no LLM call. This is the *baseline* and
     also serves as the "Structured Pre-Filter" described in Section IV-B.

2. LLMDiagnoser (interface stub)
   - Documents the contract a real LLM agent would satisfy.
   - Returns the same Diagnosis object.

For the empirical study we *measure* the RuleBasedDiagnoser. The
paper claims about LLM diagnosis (RCACopilot 0.766, Flow-of-Action
64.01% etc.) come from published numbers; we do NOT re-measure them
here, and we are transparent about this in the results write-up.

The architectural claim being tested here is:
   "Even a low-cost rule-based diagnoser, when paired with
    verified, sandboxed remediation, can substantially improve
    pipeline reliability over no-remediation and over open-loop
    remediation."

This is testable with the code in this repository.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
import numpy as np

from .observation import StateBundle


@dataclass
class Hypothesis:
    fault_class: str            # one of the taxonomy classes
    confidence: float           # 0..1
    evidence: list = field(default_factory=list)
    suggested_action: str = ""
    suggested_remediation_id: Optional[str] = None


@dataclass
class Diagnosis:
    hypotheses: list = field(default_factory=list)   # ordered, highest-confidence first
    bundle: Optional[StateBundle] = None

    @property
    def top(self) -> Optional[Hypothesis]:
        return self.hypotheses[0] if self.hypotheses else None


# ============================================================
# RULE-BASED DIAGNOSER
# ============================================================
class RuleBasedDiagnoser:
    """Deterministic diagnoser using typed exception + data probes."""

    def __init__(self, baseline_stats: Optional[dict] = None):
        # baseline_stats: per-column expected numeric stats, used to
        # detect distributional drift when no exception fired.
        self.baseline_stats = baseline_stats or {}

    def diagnose(self, bundle: StateBundle) -> Diagnosis:
        hyps = []

        # ---- exception-driven hypotheses (high confidence) ----
        if bundle.error_type == "SchemaMismatchError":
            msg = (bundle.error_msg or "").lower()
            if "missing columns" in msg:
                hyps.append(Hypothesis(
                    fault_class="Schema Drift",
                    confidence=0.92,
                    evidence=[
                        f"validate raised SchemaMismatchError: {bundle.error_msg}",
                        f"input has columns: {bundle.columns_in}",
                    ],
                    suggested_action="add column alias to validate stage",
                    suggested_remediation_id="R_ALIAS_COLUMN",
                ))
            else:
                hyps.append(Hypothesis(
                    fault_class="Schema Drift",
                    confidence=0.88,
                    evidence=[f"validate raised: {bundle.error_msg}"],
                    suggested_action="coerce types or update schema contract",
                    suggested_remediation_id="R_COERCE_TYPE",
                ))

        elif bundle.error_type == "DataQualityError":
            msg = (bundle.error_msg or "").lower()
            # diagnose which contract failed
            if "no_null_pickup" in msg:
                hyps.append(Hypothesis(
                    fault_class="Semantic Drift",
                    confidence=0.85,
                    evidence=[f"DQ contract no_null_pickup failed",
                              f"null rate on pickup_ts: {bundle.null_rates.get('pickup_ts', 0):.2%}"],
                    suggested_action="quarantine null-pickup rows",
                    suggested_remediation_id="R_QUARANTINE_NULL",
                ))
            elif "vendor_known" in msg:
                hyps.append(Hypothesis(
                    fault_class="Schema Drift",
                    confidence=0.75,
                    evidence=[f"DQ contract vendor_known failed"],
                    suggested_action="extend allowed vendor set",
                    suggested_remediation_id="R_EXTEND_VOCAB",
                ))
            else:
                hyps.append(Hypothesis(
                    fault_class="Semantic Drift",
                    confidence=0.70,
                    evidence=[f"DQ contract failed: {bundle.error_msg}"],
                    suggested_action="quarantine offending records",
                    suggested_remediation_id="R_QUARANTINE",
                ))

        elif bundle.error_type == "ResourceExhaustionError":
            hyps.append(Hypothesis(
                fault_class="Resource Exhaustion",
                confidence=0.95,
                evidence=[f"transform memory: {bundle.error_msg}"],
                suggested_action="reduce batch size",
                suggested_remediation_id="R_REDUCE_BATCH",
            ))

        elif bundle.error_type == "DependencyOutageError":
            hyps.append(Hypothesis(
                fault_class="Dependency Outage",
                confidence=0.97,
                evidence=[f"ingest failed: {bundle.error_msg}"],
                suggested_action="retry with backoff; failover",
                suggested_remediation_id="R_RETRY_BACKOFF",
            ))

        elif bundle.error_type == "TransformError":
            hyps.append(Hypothesis(
                fault_class="Logic Bug",
                confidence=0.80,
                evidence=[f"transform raised: {bundle.error_msg}"],
                suggested_action="rollback transform to last-known-good",
                suggested_remediation_id="R_ROLLBACK_TRANSFORM",
            ))

        elif bundle.error_type == "ValueError":
            # generic — likely format corruption surfaced inside pandas
            hyps.append(Hypothesis(
                fault_class="Format Corruption",
                confidence=0.70,
                evidence=[f"unhandled exception in transform: {bundle.error_msg}"],
                suggested_action="quarantine malformed rows",
                suggested_remediation_id="R_QUARANTINE",
            ))

        # ---- silent-failure detection (no exception) ----
        if bundle.success and self.baseline_stats:
            for col, base in self.baseline_stats.items():
                if col not in bundle.numeric_stats:
                    continue
                cur = bundle.numeric_stats[col]
                # z-score on mean drift
                if base["std"] > 0:
                    z = abs(cur["mean"] - base["mean"]) / base["std"]
                    if z > 3:
                        hyps.append(Hypothesis(
                            fault_class="Semantic Drift",
                            confidence=min(0.9, 0.4 + 0.1 * z),
                            evidence=[
                                f"{col} mean drifted: baseline={base['mean']:.2f}±{base['std']:.2f}, "
                                f"observed={cur['mean']:.2f} (z={z:.1f})"
                            ],
                            suggested_action="investigate upstream unit/format change",
                            suggested_remediation_id="R_REBASELINE_OR_ESCALATE",
                        ))

        # ---- SLO breach (silent slowdown) ----
        if bundle.success and bundle.slo_breach:
            slow_stage = max(bundle.stage_durations_ms.items(), key=lambda x: x[1])
            hyps.append(Hypothesis(
                fault_class="Cross-Tenant Contention",
                confidence=0.65,
                evidence=[
                    f"SLO breach: total {bundle.total_ms:.0f}ms > budget {bundle.slo_ms_budget:.0f}ms",
                    f"slowest stage: {slow_stage[0]} = {slow_stage[1]:.0f}ms",
                ],
                suggested_action="throttle competing workloads; re-route",
                suggested_remediation_id="R_THROTTLE",
            ))

        # ---- silent record loss ----
        if bundle.success and "ingest" in bundle.stage_row_counts:
            n_ingested = bundle.stage_row_counts["ingest"][1]
            # heuristic: if we have a memory of expected size and it dropped a lot
            # (we'd compare to a moving average; here we just flag if dropoff)
            # Skipped in baseline because we don't track historical row counts in
            # this rule-based diagnoser — left as a real-LLM extension.
            pass

        # rank
        hyps.sort(key=lambda h: -h.confidence)
        return Diagnosis(hypotheses=hyps, bundle=bundle)


# ============================================================
# LLM DIAGNOSER STUB
# ============================================================
class LLMDiagnoser:
    """Interface stub for an LLM-based diagnoser.

    A production implementation would:
      1. Format the StateBundle into a structured prompt.
      2. Retrieve top-k similar past incidents from Incident Memory.
      3. Call an LLM (e.g., GPT-4 class) with the prompt + retrieved evidence.
      4. Parse the structured JSON output into Hypothesis objects.

    We deliberately do NOT call a real LLM here, because:
      - the sandbox in which this code runs has no LLM API access,
      - and because the empirical claim we are testing is about the
        verification/sandbox/memory layers, not the diagnosis layer.

    The published RCA accuracy numbers we cite in the paper come from
    other authors' work (RCACopilot, Flow-of-Action, RCAgent).
    """

    def diagnose(self, bundle: StateBundle) -> Diagnosis:
        raise NotImplementedError(
            "LLMDiagnoser is a stub; substitute a real LLM client to use."
        )


def compute_baseline_stats(df: pd.DataFrame) -> dict:
    """Compute per-column numeric stats on a known-clean dataframe."""
    out = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            out[c] = {
                "mean": float(df[c].mean()),
                "std":  float(df[c].std()),
                "min":  float(df[c].min()),
                "max":  float(df[c].max()),
            }
    return out
