"""SHIELD-Bench: Empirical study runner.

Runs the full closed-loop architecture and three ablated variants
against the 12-fault library, with N seeds per (config × fault) cell.

Configurations evaluated:
  1. NoHealer            — observe-only; manual handling assumed
  2. OpenLoop_NoVerify   — diagnose + synthesize + APPLY (no verification)
                           This is the baseline that mirrors current
                           industrial LLM-pipeline-healing practice.
  3. ClosedLoop_NoShadow — verification ON, shadow OFF
  4. ClosedLoop_NoMemory — verification ON, shadow ON, memory OFF
  5. ClosedLoop_Full     — full proposed system

For each cell we record:
  - initial_success, final_success, introduced_regression, escalated
  - mttd_ms, mttr_ms, total_ms
  - certificate decision and reasons

We additionally run an ADVERSARIAL study that simulates a
mis-targeted remediation (i.e., the diagnoser's top hypothesis
proposes a remediation that fixes the SYMPTOM but corrupts the
OUTPUT). This is the regime where verification is expected to
produce the most value, and it directly tests the central paper
claim.

Output: CSV of per-incident outcomes + JSON summary of aggregates.
"""
from __future__ import annotations
import argparse, json, csv, time, os
from dataclasses import asdict
import pandas as pd

from ..pipeline import generate, GeneratorConfig, run_pipeline
from ..faults import FAULT_REGISTRY, get_fault
from ..healer import (
    RuleBasedDiagnoser, Verifier, VerifierConfig, IncidentMemory,
    Controller, ControllerConfig, compute_baseline_stats,
)


CONFIGS = {
    "NoHealer":           {"healing": False},
    "OpenLoop_NoVerify":  {"healing": True,  "verify": False, "shadow": False, "memory": False},
    "ClosedLoop_NoShadow":{"healing": True,  "verify": True,  "shadow": False, "memory": False},
    "ClosedLoop_NoMemory":{"healing": True,  "verify": True,  "shadow": True,  "memory": False},
    "ClosedLoop_Full":    {"healing": True,  "verify": True,  "shadow": True,  "memory": True},
}


def build_world(seed: int):
    """Build the shared 'world' artifacts: baseline run, baseline stats, success set."""
    df_train = generate(GeneratorConfig(n_records=20000, seed=seed))
    baseline_run = run_pipeline(df_train)
    assert baseline_run.success, "baseline pipeline should succeed"
    baseline_stats = compute_baseline_stats(df_train)
    success_set = [generate(GeneratorConfig(n_records=2000, seed=seed * 100 + i)) for i in range(5)]
    return df_train, baseline_run.output, baseline_stats, success_set


def run_single_incident(config_name: str, fault_id: str, seed: int,
                        baseline_output, baseline_stats, success_set):
    """Execute one incident under one config and one seed."""
    cfg = CONFIGS[config_name]
    fault = get_fault(fault_id)
    df_inc = generate(GeneratorConfig(n_records=20000, seed=seed))
    df_f, ing, ov = fault.apply(df_inc, seed=seed)

    if not cfg["healing"]:
        # No healer: just run the pipeline once and observe
        run = run_pipeline(df_f, ingest_override=ing, stage_overrides=ov)
        return {
            "config": config_name,
            "fault_id": fault_id,
            "fault_class": fault.klass,
            "fault_risk": fault.risk,
            "seed": seed,
            "initial_success": run.success,
            "diagnosed": False,
            "diagnosis_top_class": None,
            "diagnosis_confidence": 0.0,
            "remediation_attempted": False,
            "remediation_id": None,
            "certificate_granted": False,
            "final_success": run.success,
            "introduced_regression": False,
            "escalated_to_human": (not run.success),
            "mttd_ms": run.total_ms,
            "mttr_ms": 0.0,
            "total_ms": run.total_ms,
            "notes": run.error_type or "",
        }

    # Build a closed-loop controller for this config
    diag = RuleBasedDiagnoser(baseline_stats=baseline_stats)
    ver = Verifier(VerifierConfig(autonomy_level="MEDIUM"))
    mem = IncidentMemory()
    ctrl = Controller(diag, ver, mem, ControllerConfig(
        verify_enabled=cfg["verify"],
        shadow_enabled=cfg["shadow"],
        memory_enabled=cfg["memory"],
        autonomy_level="MEDIUM",
    ))

    out = ctrl.handle_incident(df_f, ing, ov, fault_id, success_set, baseline_output)

    return {
        "config": config_name,
        "fault_id": fault_id,
        "fault_class": fault.klass,
        "fault_risk": fault.risk,
        "seed": seed,
        "initial_success": out.initial_success,
        "diagnosed": out.diagnosed,
        "diagnosis_top_class": out.diagnosis_top_class,
        "diagnosis_confidence": out.diagnosis_confidence,
        "remediation_attempted": out.remediation_attempted,
        "remediation_id": out.remediation_id,
        "certificate_granted": out.certificate_granted,
        "final_success": out.final_success,
        "introduced_regression": out.introduced_regression,
        "escalated_to_human": out.escalated_to_human,
        "mttd_ms": out.mttd_ms,
        "mttr_ms": out.mttr_ms,
        "total_ms": out.total_ms,
        "notes": out.notes,
    }


def run_memory_continual_study(seed: int, baseline_output, baseline_stats, success_set,
                                fault_ids: list, repeats: int = 10):
    """Special study for RQ4: does memory reduce per-incident cost over time?

    We replay the same incident type `repeats` times in a row and
    measure whether memory hit rate, MTTR, and final-success rate
    improve.
    """
    diag = RuleBasedDiagnoser(baseline_stats=baseline_stats)
    ver = Verifier(VerifierConfig(autonomy_level="MEDIUM"))
    mem = IncidentMemory()
    ctrl = Controller(diag, ver, mem, ControllerConfig(
        verify_enabled=True, shadow_enabled=True, memory_enabled=True,
        autonomy_level="MEDIUM",
    ))

    rows = []
    for r in range(repeats):
        for fid in fault_ids:
            fault = get_fault(fid)
            df_inc = generate(GeneratorConfig(n_records=20000, seed=seed * 1000 + r))
            df_f, ing, ov = fault.apply(df_inc, seed=seed * 1000 + r)
            out = ctrl.handle_incident(df_f, ing, ov, fid, success_set, baseline_output)
            rows.append({
                "round": r,
                "fault_id": fid,
                "memory_hit": ("memory-hit" in (out.notes or "")),
                "final_success": out.final_success,
                "mttr_ms": out.mttr_ms,
                "total_ms": out.total_ms,
            })
    return rows


def run_adversarial_study(seed: int, baseline_output, baseline_stats, success_set,
                          n_seeds: int = 5):
    """Adversarial study: a bad remediation is proposed for schema-rename faults.

    This stress-tests the value of verification. We compare:
       - OpenLoop_NoVerify : blindly deploys the bad fix → regressions
       - ClosedLoop_Full   : shadow check should catch it

    Returns list of result dicts.
    """
    from ..healer.synthesis import REMEDIATION_REGISTRY, Remediation
    from ..healer.diagnosis import RuleBasedDiagnoser as RBD

    def _bad_patch(d):
        d = d.copy()
        d = d.rename(columns={"passengers": "passenger_count"})
        if "fare_amount" in d.columns:
            d["fare_amount"] = 5.0  # corruption
        return d

    REMEDIATION_REGISTRY["R_BAD_PATCH"] = Remediation(
        id="R_BAD_PATCH",
        description="Schema alias + corrupts fare_amount (adversarial)",
        input_patch=_bad_patch,
        risk_class="LOW",
    )

    class BadDiagnoser(RBD):
        def diagnose(self, bundle):
            d = super().diagnose(bundle)
            if d.top and d.top.suggested_remediation_id == "R_ALIAS_COLUMN":
                d.top.suggested_remediation_id = "R_BAD_PATCH"
            return d

    rows = []
    for cfg_name in ("OpenLoop_NoVerify", "ClosedLoop_Full"):
        cfg = CONFIGS[cfg_name]
        for s in range(n_seeds):
            fault = get_fault("F01_schema_rename")
            df_inc = generate(GeneratorConfig(n_records=20000, seed=2000 + s))
            df_f, ing, ov = fault.apply(df_inc, seed=2000 + s)

            diag = BadDiagnoser(baseline_stats=baseline_stats)
            ver = Verifier(VerifierConfig(autonomy_level="MEDIUM"))
            mem = IncidentMemory()
            ctrl = Controller(diag, ver, mem, ControllerConfig(
                verify_enabled=cfg["verify"],
                shadow_enabled=cfg["shadow"],
                memory_enabled=cfg["memory"],
                autonomy_level="MEDIUM",
            ))

            out = ctrl.handle_incident(df_f, ing, ov, fault.id, success_set, baseline_output)

            rows.append({
                "config": cfg_name,
                "scenario": "adversarial_bad_remediation",
                "seed": 2000 + s,
                "remediation_id": out.remediation_id,
                "certificate_granted": out.certificate_granted,
                "final_success": out.final_success,
                "introduced_regression": out.introduced_regression,
                "escalated_to_human": out.escalated_to_human,
                "notes": out.notes,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--world_seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[shield-bench] building world (seed={args.world_seed})...")
    _, baseline_output, baseline_stats, success_set = build_world(args.world_seed)
    print(f"[shield-bench] world built: baseline output shape={baseline_output.shape}, "
          f"success set size={len(success_set)}")

    fault_ids = [f.id for f in FAULT_REGISTRY]
    all_rows = []
    t_start = time.perf_counter()

    n_total = len(CONFIGS) * len(fault_ids) * args.seeds
    n_done = 0
    print(f"[shield-bench] running {n_total} cells "
          f"({len(CONFIGS)} configs × {len(fault_ids)} faults × {args.seeds} seeds)")

    for config_name in CONFIGS:
        for fid in fault_ids:
            for s in range(args.seeds):
                row = run_single_incident(
                    config_name, fid, seed=1000 + s,
                    baseline_output=baseline_output,
                    baseline_stats=baseline_stats,
                    success_set=success_set,
                )
                all_rows.append(row)
                n_done += 1
        elapsed = time.perf_counter() - t_start
        print(f"  [{n_done}/{n_total}] {config_name} done   ({elapsed:.0f}s elapsed)")

    # Write CSV
    csv_path = os.path.join(args.out_dir, "incidents.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"[shield-bench] wrote {len(all_rows)} rows -> {csv_path}")

    # ------ Continual / memory study ------
    print("[shield-bench] running continual-memory study (RQ4)...")
    rep_rows = run_memory_continual_study(
        seed=args.world_seed,
        baseline_output=baseline_output,
        baseline_stats=baseline_stats,
        success_set=success_set,
        fault_ids=["F01_schema_rename", "F07_resource_oom", "F08_dep_outage", "F10_logic_divzero"],
        repeats=10,
    )
    rep_path = os.path.join(args.out_dir, "memory_study.csv")
    with open(rep_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rep_rows[0].keys())
        writer.writeheader()
        writer.writerows(rep_rows)
    print(f"[shield-bench] wrote {len(rep_rows)} rows -> {rep_path}")

    # ------ Adversarial study ------
    print("[shield-bench] running adversarial-remediation study (verifier value)...")
    adv_rows = run_adversarial_study(
        seed=args.world_seed,
        baseline_output=baseline_output,
        baseline_stats=baseline_stats,
        success_set=success_set,
        n_seeds=args.seeds,
    )
    adv_path = os.path.join(args.out_dir, "adversarial.csv")
    with open(adv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=adv_rows[0].keys())
        writer.writeheader()
        writer.writerows(adv_rows)
    print(f"[shield-bench] wrote {len(adv_rows)} rows -> {adv_path}")

    elapsed = time.perf_counter() - t_start
    print(f"[shield-bench] DONE in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
