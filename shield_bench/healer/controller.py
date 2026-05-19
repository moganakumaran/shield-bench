"""Action & Learning layer + the closed-loop Controller.

The Controller orchestrates the entire flow:
   observe -> diagnose -> synthesize -> verify -> act -> learn

Incident Memory stores past (state-bundle, diagnosis, remediation,
outcome) tuples and exposes a retrieval interface used by the
diagnosis layer in future incidents (in a real system; in the
empirical study we measure the *effect* of memory by enabling it
or disabling it).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import time
import pandas as pd

from ..pipeline.pipeline import run_pipeline
from .observation import build_state_bundle, StateBundle
from .diagnosis import RuleBasedDiagnoser, Diagnosis
from .synthesis import synthesize, Remediation
from .verification import Verifier, VerifierConfig, Certificate


# ============================================================
# Incident Memory
# ============================================================
@dataclass
class IncidentRecord:
    state_bundle: StateBundle
    diagnosis_summary: str
    remediation_id: Optional[str]
    certificate_granted: bool
    outcome_success: bool
    outcome_ms: float


class IncidentMemory:
    def __init__(self):
        self.records: list[IncidentRecord] = []
        self._pattern_index: dict = {}  # (error_type, error_stage) -> remediation_id

    def record(self, sb: StateBundle, diag: Diagnosis, rem: Optional[Remediation],
               cert: Certificate, outcome_success: bool, outcome_ms: float):
        diag_summary = ""
        if diag and diag.top:
            diag_summary = f"{diag.top.fault_class} (conf={diag.top.confidence:.2f})"
        rec = IncidentRecord(
            state_bundle=sb,
            diagnosis_summary=diag_summary,
            remediation_id=(rem.id if rem else None),
            certificate_granted=cert.granted if cert else False,
            outcome_success=outcome_success,
            outcome_ms=outcome_ms,
        )
        self.records.append(rec)

        # Update pattern index — only on successful, certified outcomes.
        if outcome_success and cert and cert.granted and rem:
            key = (sb.error_type or "OK", sb.error_stage or "OK")
            self._pattern_index[key] = rem.id

    def lookup(self, sb: StateBundle) -> Optional[str]:
        """Return a remediation_id that previously worked for this signature."""
        key = (sb.error_type or "OK", sb.error_stage or "OK")
        return self._pattern_index.get(key)


# ============================================================
# Controller
# ============================================================
@dataclass
class ControllerConfig:
    verify_enabled: bool = True
    shadow_enabled: bool = True
    memory_enabled: bool = True
    autonomy_level: str = "MEDIUM"
    max_remediation_attempts: int = 2  # circuit breaker
    slo_ms_budget: float = 200.0


@dataclass
class IncidentOutcome:
    fault_id: str
    initial_success: bool
    initial_error_type: Optional[str]
    initial_error_stage: Optional[str]

    diagnosed: bool
    diagnosis_top_class: Optional[str]
    diagnosis_confidence: float

    remediation_attempted: bool
    remediation_id: Optional[str]
    certificate_granted: bool
    certificate_reasons: list = field(default_factory=list)

    final_success: bool = False
    introduced_regression: bool = False
    escalated_to_human: bool = False

    mttd_ms: float = 0.0            # time-to-detect (= initial run time)
    mttr_ms: float = 0.0            # time-from-detect-to-remediated
    total_ms: float = 0.0           # MTTD + MTTR

    notes: str = ""


class Controller:
    def __init__(self, diagnoser: RuleBasedDiagnoser, verifier: Verifier,
                 memory: IncidentMemory, cfg: ControllerConfig):
        self.diagnoser = diagnoser
        self.verifier = verifier
        self.memory = memory
        self.cfg = cfg

    def handle_incident(self,
                        df_in: pd.DataFrame,
                        ingest_override,
                        stage_overrides,
                        fault_id: str,
                        success_set: list,
                        baseline_output: Optional[pd.DataFrame]) -> IncidentOutcome:
        """Run one full closed-loop cycle on a single fault-injected incident."""
        t_start = time.perf_counter()

        # ---- Step 1: run pipeline; observe ----
        run = run_pipeline(df_in, ingest_override=ingest_override,
                           stage_overrides=stage_overrides)
        sb = build_state_bundle(df_in, run, slo_ms_budget=self.cfg.slo_ms_budget)

        out = IncidentOutcome(
            fault_id=fault_id,
            initial_success=run.success and not sb.slo_breach,
            initial_error_type=run.error_type,
            initial_error_stage=run.error_stage,
            diagnosed=False,
            diagnosis_top_class=None,
            diagnosis_confidence=0.0,
            remediation_attempted=False,
            remediation_id=None,
            certificate_granted=False,
        )
        out.mttd_ms = run.total_ms

        # If incident did not actually fire, return early
        if out.initial_success:
            out.final_success = True
            out.total_ms = run.total_ms
            return out

        # ---- Step 2: diagnose ----
        diag = self.diagnoser.diagnose(sb)
        if diag.top:
            out.diagnosed = True
            out.diagnosis_top_class = diag.top.fault_class
            out.diagnosis_confidence = diag.top.confidence

        # ---- Step 3: synthesize remediation ----
        # Check memory first if enabled
        rem: Optional[Remediation] = None
        if self.cfg.memory_enabled:
            mem_id = self.memory.lookup(sb)
            if mem_id is not None:
                from .synthesis import REMEDIATION_REGISTRY
                rem = REMEDIATION_REGISTRY.get(mem_id)
                if rem:
                    out.notes += f"memory-hit:{mem_id};"

        if rem is None:
            rem = synthesize(diag)

        if rem is None:
            out.escalated_to_human = True
            out.notes += "no-remediation-synthesized;"
            out.total_ms = (time.perf_counter() - t_start) * 1000
            return out

        out.remediation_attempted = True
        out.remediation_id = rem.id

        # ---- Step 4: verify (conditionally — for ablation) ----
        t_remediate = time.perf_counter()
        cert: Optional[Certificate] = None
        if self.cfg.verify_enabled:
            # If shadow disabled, set a permissive shadow threshold
            verify_cfg = self.verifier.cfg
            if not self.cfg.shadow_enabled:
                # bypass shadow by making threshold very large
                verify_cfg.shadow_ks_threshold = 1.0
            cert = self.verifier.verify(
                rem, df_in, ingest_override, stage_overrides,
                success_set, baseline_output,
            )
            out.certificate_granted = cert.granted
            out.certificate_reasons = list(cert.reasons)

            if not cert.granted:
                # circuit-breaker: escalate after one rejection
                out.escalated_to_human = True
                out.mttr_ms = (time.perf_counter() - t_remediate) * 1000
                out.total_ms = (time.perf_counter() - t_start) * 1000
                # log into memory anyway
                if self.cfg.memory_enabled:
                    self.memory.record(sb, diag, rem, cert, False, out.total_ms)
                return out
        else:
            # No verifier — open-loop baseline
            out.certificate_granted = True
            out.certificate_reasons = ["no-verifier-open-loop"]
            cert = Certificate(granted=True, reasons=["no-verifier-open-loop"])

        # ---- Step 5: act (apply remediation, re-run) ----
        df_p, ing_p, ov_p = rem.apply_to_inputs(df_in, ingest_override, stage_overrides)
        run_after = run_pipeline(df_p, ingest_override=ing_p, stage_overrides=ov_p)
        out.mttr_ms = (time.perf_counter() - t_remediate) * 1000

        if run_after.success and run_after.total_ms <= self.cfg.slo_ms_budget * 2:
            out.final_success = True
        else:
            out.final_success = False
            out.notes += f"post-remediation-{('SLO_breach' if run_after.success else run_after.error_type)};"

        # Detect introduced regression: if after-success but output stats
        # are wildly different from baseline (shadow-style check applied
        # post-hoc as ground-truth-ish detection)
        if out.final_success and baseline_output is not None:
            from .verification import _ks_distance
            for col in ("mean_fare", "mean_distance", "total_revenue"):
                if col in baseline_output.columns and col in (run_after.output.columns if run_after.output is not None else []):
                    d = _ks_distance(
                        baseline_output[col].dropna().to_numpy(),
                        run_after.output[col].dropna().to_numpy(),
                    )
                    if d > 0.5:
                        out.introduced_regression = True
                        out.notes += f"regression-{col}-d={d:.2f};"
                        break

        out.total_ms = (time.perf_counter() - t_start) * 1000

        # ---- Step 6: learn ----
        if self.cfg.memory_enabled:
            self.memory.record(sb, diag, rem, cert,
                               out.final_success and not out.introduced_regression,
                               out.total_ms)

        return out
