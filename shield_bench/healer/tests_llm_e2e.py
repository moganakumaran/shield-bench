"""End-to-end smoke test: full benchmark loop with a mock LLM.

This test injects a MockLLMClient that returns valid JSON for every
StateBundle. We then run a tiny subset of the SHIELD-Bench harness
(2 configs x 3 faults x 1 seed = 6 incidents) end-to-end and verify:

  - the runner produces a results CSV with the expected schema,
  - LLM telemetry is written to llm_calls.csv,
  - every incident has a model name attached,
  - no fallback was used (a healthy LLM should never trigger fallback).

This is the integration counterpart to tests_llm_diagnoser.py: that file
tests the diagnoser in isolation; this one tests it in the full harness.

Run with:
    cd /home/claude/shield
    python3 -W ignore -m shield_bench.healer.tests_llm_e2e
"""
from __future__ import annotations
import csv
import json
import os
import sys
import tempfile

from .llm_diagnoser import LLMDiagnoserReal
from .tests_llm_diagnoser import MockLLMClient
from ..pipeline import generate, GeneratorConfig, run_pipeline
from ..faults import FAULT_REGISTRY, get_fault
from ..healer import (
    Verifier, VerifierConfig, IncidentMemory,
    Controller, ControllerConfig, compute_baseline_stats,
)
from ..eval.runner_llm import CONFIGS, run_single_incident


# ============================================================
# Build a "smart-enough" mock that returns sensible JSON for any bundle.
# ============================================================
def make_universal_mock() -> MockLLMClient:
    """A mock that returns 1000 copies of a Schema-Drift response.

    This is enough to drive the runner end-to-end. We don't try to make
    the mock "correct" — that's not the point of this smoke test. The
    point is that the harness *plumbing* is wired correctly: prompt
    construction, response parsing, telemetry, etc.
    """
    response = json.dumps({
        "hypotheses": [{
            "fault_class": "Schema Drift",
            "confidence": 0.85,
            "evidence": ["mock diagnosis for smoke test"],
            "suggested_action": "mock action",
            "suggested_remediation_id": "R_ALIAS_COLUMN",
        }]
    })
    return MockLLMClient([response] * 1000)


# ============================================================
# Build the smallest possible runnable subset of the benchmark.
# ============================================================
PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

results = []
def check(label, cond, detail=""):
    results.append((label, cond, detail))
    print(f"  {PASS if cond else FAIL}  {label}" + (f"  ({detail})" if detail else ""))


print("=" * 70)
print("End-to-end LLM-integration smoke test")
print("=" * 70)


# ---- World setup (matches eval/runner.py) ----
print("\n[1] Building world...")
df_train = generate(GeneratorConfig(n_records=20000, seed=42))
baseline_run = run_pipeline(df_train)
baseline_stats = compute_baseline_stats(df_train)
success_set = [generate(GeneratorConfig(n_records=2000, seed=42 * 100 + i)) for i in range(5)]
check("baseline pipeline succeeds", baseline_run.success)
check("baseline stats computed",
      len(baseline_stats) > 0,
      detail=f"{len(baseline_stats)} numeric columns")


# ---- Diagnoser with mock client ----
print("\n[2] Creating diagnoser with mock client and telemetry...")
with tempfile.TemporaryDirectory() as td:
    telemetry_path = os.path.join(td, "llm_calls.csv")
    diagnoser = LLMDiagnoserReal(
        client=make_universal_mock(),
        baseline_stats=baseline_stats,
        telemetry_path=telemetry_path,
    )
    check("diagnoser created", diagnoser is not None)

    # ---- Run a tiny subset of incidents end-to-end ----
    print("\n[3] Running 6 incidents (2 configs x 3 faults x 1 seed) end-to-end...")
    fault_subset = [f.id for f in FAULT_REGISTRY[:3]]
    config_subset = ["OpenLoop_NoVerify", "ClosedLoop_Full"]
    rows = []
    for cfg in config_subset:
        for fid in fault_subset:
            row = run_single_incident(
                cfg, fid, seed=1000,
                baseline_output=baseline_run.output,
                baseline_stats=baseline_stats,
                success_set=success_set,
                diagnoser=diagnoser,
            )
            rows.append(row)

    check("6 incidents executed", len(rows) == 6)
    check("every row has a config", all("config" in r for r in rows))
    check("every row has a fault_id", all("fault_id" in r for r in rows))
    check("every row has a diagnoser field", all("diagnoser" in r for r in rows))
    check("every healing row tagged with model name",
          all(r["diagnoser"] == "mock-model-1" for r in rows))
    check("OpenLoop_NoVerify rows attempt remediation",
          all(r["remediation_attempted"] for r in rows
              if r["config"] == "OpenLoop_NoVerify"))

    # ---- Verify telemetry was written ----
    print("\n[4] Verifying LLM telemetry CSV...")
    check("telemetry file created", os.path.exists(telemetry_path))
    with open(telemetry_path) as f:
        tele_rows = list(csv.DictReader(f))
    # 6 incidents x 2 configs that call the LLM = 6 LLM calls
    # (NoHealer wouldn't call but we only ran configs that heal)
    check("telemetry has 6 rows (one per healing incident)",
          len(tele_rows) == 6,
          detail=f"got {len(tele_rows)} rows")
    check("every telemetry row has model name",
          all(r["model"] == "mock-model-1" for r in tele_rows))
    check("no fallback in any row",
          all(r["used_fallback"] == "False" for r in tele_rows))
    check("every row has top_fault_class = Schema Drift",
          all(r["top_fault_class"] == "Schema Drift" for r in tele_rows))
    check("every row has top_remediation_id = R_ALIAS_COLUMN",
          all(r["top_remediation_id"] == "R_ALIAS_COLUMN" for r in tele_rows))

    # ---- Check that fallback path also works end-to-end ----
    print("\n[5] Verifying fallback path in full harness...")
    bad_client = MockLLMClient(["junk"] * 1000)  # always malformed
    fallback_telemetry = os.path.join(td, "llm_fallback_calls.csv")
    diag2 = LLMDiagnoserReal(
        client=bad_client,
        baseline_stats=baseline_stats,
        telemetry_path=fallback_telemetry,
        max_retries=1,
    )
    row = run_single_incident(
        "ClosedLoop_Full", fault_subset[0], seed=1000,
        baseline_output=baseline_run.output,
        baseline_stats=baseline_stats,
        success_set=success_set,
        diagnoser=diag2,
    )
    check("incident completed despite bad LLM",
          row is not None and "config" in row)
    with open(fallback_telemetry) as f:
        tele_fb = list(csv.DictReader(f))
    check("fallback telemetry row recorded",
          len(tele_fb) >= 1)
    check("used_fallback=True recorded",
          tele_fb[-1]["used_fallback"] == "True")


# ============================================================
# Summary
# ============================================================
n_pass = sum(1 for _, ok, _ in results if ok)
n_fail = len(results) - n_pass
print("\n" + "=" * 70)
print(f"  {n_pass}/{len(results)} checks passed")
print("=" * 70)
sys.exit(0 if n_fail == 0 else 1)
