"""Aggregate results from the empirical study and produce summary tables."""
from __future__ import annotations
import argparse, json, os, sys
import pandas as pd
import numpy as np


def summarize_by_config(df: pd.DataFrame) -> pd.DataFrame:
    """One row per config with overall metrics."""
    rows = []
    for cfg, g in df.groupby("config"):
        # Only consider incidents that actually fired (initial_success=False)
        # OR that should have fired silently. We use n_incidents = all rows
        # since faults that pass silently are still incidents.
        n = len(g)
        n_resolved = g["final_success"].sum()
        n_regressions = g["introduced_regression"].sum()
        n_escalated = g["escalated_to_human"].sum()
        n_attempted = g["remediation_attempted"].sum()
        rows.append({
            "config": cfg,
            "n_incidents": n,
            "auto_resolution_rate": round(n_resolved / n, 3),
            "escalation_rate": round(n_escalated / n, 3),
            "regression_rate_per_1000": round(1000 * n_regressions / n, 1),
            "n_remediation_attempted": int(n_attempted),
            "mean_total_ms": round(g["total_ms"].mean(), 1),
            "median_total_ms": round(g["total_ms"].median(), 1),
            "mean_mttr_ms": round(g.loc[g["remediation_attempted"], "mttr_ms"].mean(), 1)
                              if n_attempted > 0 else 0.0,
        })
    out = pd.DataFrame(rows).set_index("config")
    config_order = ["NoHealer", "OpenLoop_NoVerify", "ClosedLoop_NoShadow",
                    "ClosedLoop_NoMemory", "ClosedLoop_Full"]
    out = out.reindex([c for c in config_order if c in out.index])
    return out


def summarize_by_config_and_fault_class(df: pd.DataFrame) -> pd.DataFrame:
    """Auto-resolution rate per (config, fault_class)."""
    pivot = df.groupby(["config", "fault_class"])["final_success"].mean().unstack(fill_value=np.nan)
    config_order = ["NoHealer", "OpenLoop_NoVerify", "ClosedLoop_NoShadow",
                    "ClosedLoop_NoMemory", "ClosedLoop_Full"]
    pivot = pivot.reindex([c for c in config_order if c in pivot.index])
    return pivot.round(3)


def summarize_diagnosis(df: pd.DataFrame) -> dict:
    """Accuracy of the rule-based diagnoser at correctly classifying the fault.

    Map fault classes to a normalized set for comparison.
    """
    # When initial_success is False AND diagnosed is True, did the
    # top hypothesis match the ground-truth fault class?
    # Compositional faults expect to be flagged as either Schema Drift OR Resource Exhaustion.
    correct = 0
    total = 0
    per_class = {}

    for _, row in df.iterrows():
        if not row["diagnosed"] or row["initial_success"]:
            continue
        true_class = row["fault_class"]
        pred_class = row["diagnosis_top_class"]

        # Generous mapping for the composite case
        ok = (true_class == pred_class) or (
            true_class == "Compositional" and pred_class in ("Schema Drift", "Resource Exhaustion")
        )
        total += 1
        if ok:
            correct += 1
        per_class.setdefault(true_class, [0, 0])
        per_class[true_class][1] += 1
        if ok:
            per_class[true_class][0] += 1

    return {
        "overall_accuracy": round(correct / total, 3) if total else 0.0,
        "n_incidents_diagnosed": total,
        "per_class": {k: {"acc": round(v[0]/v[1], 3), "n": v[1]} for k, v in per_class.items()},
    }


def verifier_decisions(df: pd.DataFrame) -> dict:
    """How often did the verifier reject candidates, and were the rejections
    justified (i.e., would the rejected remediation have caused a regression)?

    Since this is a *closed* harness with deterministic remediations, we can
    answer this counterfactually: for each (fault_id) where the verifier
    rejected, check whether the same remediation when forcibly applied
    (i.e., the OpenLoop_NoVerify config) caused a regression or post-fix
    failure.
    """
    cl = df[df["config"] == "ClosedLoop_Full"]
    ol = df[df["config"] == "OpenLoop_NoVerify"]

    n_rejections = (cl["remediation_attempted"] & ~cl["certificate_granted"]).sum()
    n_total = len(cl)

    # For verifier precision/recall we need ground truth on "would have caused harm".
    # We define: a remediation that, in the OpenLoop_NoVerify config on the same
    # (fault_id, seed), either fails to restore success OR introduces a regression
    # is "unsafe ground truth".
    cl_idx = cl.set_index(["fault_id", "seed"])
    ol_idx = ol.set_index(["fault_id", "seed"])
    common = cl_idx.index.intersection(ol_idx.index)

    tp = fp = fn = tn = 0
    for key in common:
        cl_row = cl_idx.loc[key]
        ol_row = ol_idx.loc[key]
        verifier_rejected = bool(cl_row["remediation_attempted"]) and not bool(cl_row["certificate_granted"])
        true_unsafe = (not bool(ol_row["final_success"])) or bool(ol_row["introduced_regression"])
        # Cases where remediation wasn't attempted at all (no diagnosis match) are skipped
        if not cl_row["remediation_attempted"] and not ol_row["remediation_attempted"]:
            continue
        if verifier_rejected and true_unsafe:
            tp += 1
        elif verifier_rejected and not true_unsafe:
            fp += 1
        elif not verifier_rejected and true_unsafe:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None

    return {
        "n_rejections": int(n_rejections),
        "n_total_full_config": int(n_total),
        "rejection_rate": round(n_rejections / n_total, 3) if n_total else 0.0,
        "ground_truth_eval": {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(precision, 3) if precision is not None else None,
            "recall":    round(recall, 3) if recall is not None else None,
        },
    }


def summarize_memory_study(df_mem: pd.DataFrame) -> pd.DataFrame:
    """Did memory hit rate, MTTR, and final-success rate improve over rounds?"""
    grouped = df_mem.groupby("round").agg(
        hit_rate=("memory_hit", "mean"),
        success_rate=("final_success", "mean"),
        mean_mttr_ms=("mttr_ms", "mean"),
    ).round(3)
    return grouped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="results")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.in_dir, "incidents.csv"))

    # The memory study is optional — only the rule-based runner produces it
    # by default. The LLM runner skips it to limit API cost.
    mem_path = os.path.join(args.in_dir, "memory_study.csv")
    df_mem = pd.read_csv(mem_path) if os.path.exists(mem_path) else None

    print("=" * 90)
    print("TABLE A: Aggregate metrics per configuration")
    print("=" * 90)
    summary = summarize_by_config(df)
    print(summary.to_string())
    summary.to_csv(os.path.join(args.in_dir, "summary_by_config.csv"))

    print()
    print("=" * 90)
    print("TABLE B: Auto-resolution rate per (config × fault_class)")
    print("=" * 90)
    pivot = summarize_by_config_and_fault_class(df)
    print(pivot.to_string())
    pivot.to_csv(os.path.join(args.in_dir, "auto_resolution_by_fault_class.csv"))

    print()
    print("=" * 90)
    print("TABLE C: Diagnoser accuracy (ClosedLoop_Full only, on incidents that fired)")
    print("=" * 90)
    cl_full = df[df["config"] == "ClosedLoop_Full"]
    diag_stats = summarize_diagnosis(cl_full)
    print(json.dumps(diag_stats, indent=2))

    print()
    print("=" * 90)
    print("TABLE D: Verifier decision quality (ClosedLoop_Full vs OpenLoop_NoVerify)")
    print("=" * 90)
    ver_stats = verifier_decisions(df)
    print(json.dumps(ver_stats, indent=2))

    mem_sum = None
    if df_mem is not None:
        print()
        print("=" * 90)
        print("TABLE E: Memory study — improvement over rounds (RQ4)")
        print("=" * 90)
        mem_sum = summarize_memory_study(df_mem)
        print(mem_sum.to_string())
        mem_sum.to_csv(os.path.join(args.in_dir, "memory_study_summary.csv"))
    else:
        print()
        print("[note] memory_study.csv not found — skipping TABLE E.")
        print("       (The LLM runner does not produce a memory study by default.)")

    # Write a master JSON for the paper
    master = {
        "summary_by_config": summary.reset_index().to_dict(orient="records"),
        "auto_resolution_by_fault_class": pivot.reset_index().to_dict(orient="records"),
        "diagnoser_accuracy": diag_stats,
        "verifier_decision_quality": ver_stats,
        "memory_study": (
            mem_sum.reset_index().to_dict(orient="records")
            if mem_sum is not None else None
        ),
        "n_total_incidents": int(len(df)),
        "n_total_memory_rounds": int(len(df_mem)) if df_mem is not None else 0,
    }
    with open(os.path.join(args.in_dir, "summary.json"), "w") as f:
        json.dump(master, f, indent=2)
    print()
    print(f"[done] master summary -> {args.in_dir}/summary.json")


if __name__ == "__main__":
    main()
