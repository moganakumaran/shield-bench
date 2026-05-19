"""LLM-augmented evaluation runner for SHIELD-Bench.

This is a parallel runner to eval/runner.py. The rule-based runner remains
the reference reproducibility path (it has zero credential requirements,
runs in ~3 minutes, and produces the locked v4 results in the paper).

This runner additionally evaluates the same 300-incident protocol with
a real LLM in the Diagnosis layer, producing:

  results_llm/incidents.csv         — 300 rows (same schema as runner.py)
  results_llm/llm_calls.csv         — per-incident LLM telemetry
                                       (tokens, latency, cost, RF findings)
  results_llm/memory_study.csv      — continual-learning study
  results_llm/adversarial.csv       — adversarial-remediation study

USAGE
=====
Set credentials, then invoke:

  # Claude
  export ANTHROPIC_API_KEY=sk-ant-...
  export SHIELD_LLM_MODEL=claude-sonnet-4-5    # optional
  python -m shield_bench.eval.runner_llm --seeds 5 --out_dir results_llm

  # GPT-4o
  export OPENAI_API_KEY=sk-...
  export SHIELD_LLM_MODEL=gpt-4o
  python -m shield_bench.eval.runner_llm --seeds 5 --out_dir results_llm

  # Open-weights via OpenAI-compatible server (vLLM, Ollama, OpenRouter, ...)
  export OPENAI_COMPAT_BASE_URL=http://localhost:8000/v1
  export SHIELD_LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct
  python -m shield_bench.eval.runner_llm --seeds 5 --out_dir results_llm

For a fast end-to-end sanity check that hits the LLM only ~12 times:
  python -m shield_bench.eval.runner_llm --seeds 1 --out_dir results_llm \
         --configs ClosedLoop_Full

Cost estimate (full run, claude-sonnet-4-5, 300 incidents):
  ~300 calls x ~1500 input tok + ~250 output tok
  = 450k input tok @ $3/1M + 75k output tok @ $15/1M
  = $1.35 + $1.13 = ~$2.50 USD per full benchmark run.
With Haiku class or Llama 3.3 70B on Together, this drops to <$0.30.
"""
from __future__ import annotations
import argparse, csv, json, os, time
from dataclasses import asdict
from pathlib import Path

from ..pipeline import generate, GeneratorConfig, run_pipeline
from ..faults import FAULT_REGISTRY, get_fault
from ..healer import (
    Verifier, VerifierConfig, IncidentMemory,
    Controller, ControllerConfig, compute_baseline_stats,
    LLMDiagnoserReal,
)

CONFIGS = {
    "NoHealer":            {"healing": False},
    "OpenLoop_NoVerify":   {"healing": True,  "verify": False, "shadow": False, "memory": False},
    "ClosedLoop_NoShadow": {"healing": True,  "verify": True,  "shadow": False, "memory": False},
    "ClosedLoop_NoMemory": {"healing": True,  "verify": True,  "shadow": True,  "memory": False},
    "ClosedLoop_Full":     {"healing": True,  "verify": True,  "shadow": True,  "memory": True},
}


def build_world(seed: int):
    df_train = generate(GeneratorConfig(n_records=20000, seed=seed))
    baseline_run = run_pipeline(df_train)
    assert baseline_run.success, "baseline pipeline should succeed"
    baseline_stats = compute_baseline_stats(df_train)
    success_set = [generate(GeneratorConfig(n_records=2000, seed=seed * 100 + i)) for i in range(5)]
    return df_train, baseline_run.output, baseline_stats, success_set


def _build_diagnoser(baseline_stats, telemetry_path):
    """Construct the LLM diagnoser from environment credentials.

    Raises a clear error early if credentials are missing, rather than
    failing 300 times in a hot loop.
    """
    return LLMDiagnoserReal.from_env(
        baseline_stats=baseline_stats,
        telemetry_path=telemetry_path,
    )


def run_single_incident(config_name, fault_id, seed,
                        baseline_output, baseline_stats, success_set,
                        diagnoser):
    cfg = CONFIGS[config_name]
    fault = get_fault(fault_id)
    df_inc = generate(GeneratorConfig(n_records=20000, seed=seed))
    df_f, ing, ov = fault.apply(df_inc, seed=seed)

    if not cfg["healing"]:
        run = run_pipeline(df_f, ingest_override=ing, stage_overrides=ov)
        return {
            "config": config_name, "fault_id": fault_id,
            "fault_class": fault.klass, "fault_risk": fault.risk, "seed": seed,
            "initial_success": run.success, "diagnosed": False,
            "diagnosis_top_class": None, "diagnosis_confidence": 0.0,
            "remediation_attempted": False, "remediation_id": None,
            "certificate_granted": False, "final_success": run.success,
            "introduced_regression": False,
            "escalated_to_human": (not run.success),
            "mttd_ms": run.total_ms, "mttr_ms": 0.0,
            "total_ms": run.total_ms, "notes": run.error_type or "",
            "diagnoser": "none",
        }

    ver = Verifier(VerifierConfig(autonomy_level="MEDIUM"))
    mem = IncidentMemory()
    ctrl = Controller(diagnoser, ver, mem, ControllerConfig(
        verify_enabled=cfg["verify"], shadow_enabled=cfg["shadow"],
        memory_enabled=cfg["memory"], autonomy_level="MEDIUM",
    ))
    out = ctrl.handle_incident(df_f, ing, ov, fault_id, success_set, baseline_output)
    return {
        "config": config_name, "fault_id": fault_id,
        "fault_class": fault.klass, "fault_risk": fault.risk, "seed": seed,
        "initial_success": out.initial_success, "diagnosed": out.diagnosed,
        "diagnosis_top_class": out.diagnosis_top_class,
        "diagnosis_confidence": out.diagnosis_confidence,
        "remediation_attempted": out.remediation_attempted,
        "remediation_id": out.remediation_id,
        "certificate_granted": out.certificate_granted,
        "final_success": out.final_success,
        "introduced_regression": out.introduced_regression,
        "escalated_to_human": out.escalated_to_human,
        "mttd_ms": out.mttd_ms, "mttr_ms": out.mttr_ms,
        "total_ms": out.total_ms, "notes": out.notes,
        "diagnoser": diagnoser.client.model_name,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5,
                    help="number of seeds per (config, fault) cell")
    ap.add_argument("--out_dir", type=str, default="results_llm")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS.keys()))
    ap.add_argument("--faults", nargs="*", default=[f.id for f in FAULT_REGISTRY])
    ap.add_argument("--world_seed", type=int, default=42)
    ap.add_argument("--seed-offset", type=int, default=1000,
                    help="base offset for per-incident seed (matches runner.py)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    telemetry_path = str(out / "llm_calls.csv")

    print(f"[shield-bench-llm] output dir: {out}")
    print(f"[shield-bench-llm] telemetry:  {telemetry_path}")

    # World setup (deterministic; matches eval/runner.py)
    _, baseline_output, baseline_stats, success_set = build_world(seed=args.world_seed)

    # Construct LLM diagnoser ONCE. This also fast-fails on missing creds.
    diagnoser = _build_diagnoser(baseline_stats, telemetry_path=telemetry_path)
    base_url = getattr(diagnoser.client, "base_url", None)
    session_id = getattr(diagnoser.client, "session_id", None)
    print(f"[shield-bench-llm] LLM diagnoser ready: model={diagnoser.client.model_name}")
    if base_url:
        print(f"[shield-bench-llm]   base_url:           {base_url}")
    if session_id:
        print(f"[shield-bench-llm]   session_id:         {session_id}")

    rows = []
    t0 = time.time()
    total_cells = len(args.configs) * len(args.faults) * args.seeds
    i = 0
    for cfg_name in args.configs:
        for fid in args.faults:
            for s in range(args.seeds):
                i += 1
                row = run_single_incident(
                    cfg_name, fid, seed=args.seed_offset + s,
                    baseline_output=baseline_output,
                    baseline_stats=baseline_stats,
                    success_set=success_set,
                    diagnoser=diagnoser,
                )
                rows.append(row)
                if i % max(1, total_cells // 20) == 0 or i == total_cells:
                    elapsed = time.time() - t0
                    print(f"  [{i}/{total_cells}] {cfg_name}/{fid}/s{s}  ({elapsed:.0f}s)")

    incidents_csv = out / "incidents.csv"
    with open(incidents_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[shield-bench-llm] wrote {len(rows)} rows -> {incidents_csv}")

    # The memory and adversarial studies are intentionally NOT run here by
    # default; they are valuable but they also multiply LLM call cost.
    # Users can enable with the existing runner.py for the rule-based versions,
    # or extend this runner if needed.

    print(f"[shield-bench-llm] DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
