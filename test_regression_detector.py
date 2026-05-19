"""Sanity test for the regression detector.

We construct a deliberately bad remediation that "fixes" the symptom
but corrupts the output (sets every fare to a constant), and verify
that:
  (a) OpenLoop_NoVerify accepts it and flags introduced_regression=True
  (b) ClosedLoop_Full rejects it before deployment via shadow-check
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from shield_bench.pipeline import generate, GeneratorConfig, run_pipeline
from shield_bench.faults import get_fault
from shield_bench.healer import (
    RuleBasedDiagnoser, Verifier, VerifierConfig, IncidentMemory,
    Controller, ControllerConfig, compute_baseline_stats,
    Remediation, REMEDIATION_REGISTRY,
)


def _bad_patch(d):
    """Schema fix that ALSO corrupts fare_amount."""
    d = d.copy()
    # the schema fix
    d = d.rename(columns={"passengers": "passenger_count"})
    # the corruption: zero out all fares
    if "fare_amount" in d.columns:
        d["fare_amount"] = 5.0  # everything is now $5
    return d


def main():
    print("=" * 70)
    print("REGRESSION-DETECTOR SANITY TEST")
    print("=" * 70)

    # Inject a deliberately bad remediation into the registry
    bad_rem = Remediation(
        id="R_BAD_PATCH",
        description="Schema alias + corrupts fare_amount (DELIBERATELY BAD)",
        input_patch=_bad_patch,
        risk_class="LOW",   # mis-classified as low risk
    )
    REMEDIATION_REGISTRY["R_BAD_PATCH"] = bad_rem

    # Build world
    df_train = generate(GeneratorConfig(n_records=20000, seed=42))
    baseline_run = run_pipeline(df_train)
    assert baseline_run.success
    baseline_output = baseline_run.output
    baseline_stats = compute_baseline_stats(df_train)
    success_set = [generate(GeneratorConfig(n_records=2000, seed=100 + i)) for i in range(5)]

    # Override the diagnoser to suggest R_BAD_PATCH for schema-rename faults
    class BadDiagnoser(RuleBasedDiagnoser):
        def diagnose(self, bundle):
            d = super().diagnose(bundle)
            if d.top and d.top.suggested_remediation_id == "R_ALIAS_COLUMN":
                d.top.suggested_remediation_id = "R_BAD_PATCH"
            return d

    f = get_fault("F01_schema_rename")
    df_inc = generate(GeneratorConfig(n_records=20000, seed=999))
    df_f, ing, ov = f.apply(df_inc, seed=999)

    # Test OpenLoop (no verifier) — should accept & deploy & detect regression
    print("\n[OpenLoop_NoVerify with bad remediation]")
    ctrl_ol = Controller(BadDiagnoser(baseline_stats=baseline_stats),
                         Verifier(VerifierConfig()),
                         IncidentMemory(),
                         ControllerConfig(verify_enabled=False, shadow_enabled=False,
                                          memory_enabled=False))
    out_ol = ctrl_ol.handle_incident(df_f, ing, ov, f.id, success_set, baseline_output)
    print(f"  remediation: {out_ol.remediation_id}")
    print(f"  certificate_granted: {out_ol.certificate_granted}")
    print(f"  final_success (post-apply, pipeline ran): {out_ol.final_success}")
    print(f"  introduced_regression (post-hoc detection): {out_ol.introduced_regression}")
    print(f"  notes: {out_ol.notes}")

    # Test ClosedLoop_Full — should reject via shadow check
    print("\n[ClosedLoop_Full with bad remediation]")
    ctrl_cl = Controller(BadDiagnoser(baseline_stats=baseline_stats),
                         Verifier(VerifierConfig()),
                         IncidentMemory(),
                         ControllerConfig(verify_enabled=True, shadow_enabled=True,
                                          memory_enabled=False))
    out_cl = ctrl_cl.handle_incident(df_f, ing, ov, f.id, success_set, baseline_output)
    print(f"  remediation: {out_cl.remediation_id}")
    print(f"  certificate_granted: {out_cl.certificate_granted}")
    print(f"  certificate_reasons:")
    for r in out_cl.certificate_reasons:
        print(f"    - {r}")
    print(f"  escalated_to_human: {out_cl.escalated_to_human}")

    print("\n[SUMMARY]")
    print(f"  Open-loop blindly deployed bad fix and detected regression POST-HOC: {out_ol.introduced_regression}")
    print(f"  Closed-loop rejected bad fix BEFORE deployment via shadow check: {not out_cl.certificate_granted}")


if __name__ == "__main__":
    main()
