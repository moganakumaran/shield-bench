"""Validate offline SHIELD-Bench output completeness and internal consistency.

This is a structural and accounting check, *not* a proof of scientific validity.
In particular it cannot establish that safety behavior generalizes to production.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from ..faults import FAULT_REGISTRY
from .runner import CONFIGS


# Observed on CPython 3.12 with requirements-repro.txt, world seed 42,
# five incident seeds, and this 12-fault reference protocol. Outcome rates,
# unlike wall-clock timings, are suitable for exact reference comparison.
OFFLINE_REFERENCE_RATES = {
    "NoHealer": 0.333,
    "OpenLoop_NoVerify": 0.883,
    "ClosedLoop_NoShadow": 0.883,
    "ClosedLoop_NoMemory": 0.800,
    "ClosedLoop_Full": 0.800,
}


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"missing required result file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_bool(value: str, context: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"{context}: expected True or False, found {value!r}")
    return value == "True"


def validate_results(in_dir: Path, seeds: int, expect_reference: bool = False) -> dict:
    if seeds <= 0:
        raise ValueError("seeds must be positive")
    if expect_reference and seeds != 5:
        raise ValueError("offline reference rates require --seeds 5")

    incidents = _read_csv(in_dir / "incidents.csv")
    memory = _read_csv(in_dir / "memory_study.csv")
    adversarial = _read_csv(in_dir / "adversarial.csv")
    summary_path = in_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"missing required result file: {summary_path}")
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)

    fault_ids = [fault.id for fault in FAULT_REGISTRY]
    expected = {
        (config, fault_id, str(1000 + seed))
        for config in CONFIGS
        for fault_id in fault_ids
        for seed in range(seeds)
    }
    seen = Counter((r["config"], r["fault_id"], r["seed"]) for r in incidents)
    duplicates = [key for key, count in seen.items() if count != 1]
    if duplicates or set(seen) != expected:
        missing = expected - set(seen)
        extra = set(seen) - expected
        raise ValueError(
            f"incident grid mismatch: missing={len(missing)} extra={len(extra)} "
            f"duplicates={len(duplicates)}; examples={list(missing)[:2] + list(extra)[:2] + duplicates[:2]}"
        )

    for row in incidents:
        key = (row["config"], row["fault_id"], row["seed"])
        for col in ("initial_success", "final_success", "introduced_regression",
                    "remediation_attempted", "certificate_granted", "escalated_to_human"):
            _read_bool(row[col], f"{key} {col}")
        for col in ("mttd_ms", "mttr_ms", "total_ms"):
            value = float(row[col])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}: invalid non-negative duration {col}={value}")

    if len(memory) != 40:
        raise ValueError(f"expected 40 memory observations, found {len(memory)}")
    memory_keys = Counter((row["round"], row["fault_id"]) for row in memory)
    expected_memory = {
        (str(r), fault_id)
        for r in range(10)
        for fault_id in (
            "F01_schema_rename", "F07_resource_oom", "F08_dep_outage", "F10_logic_divzero"
        )
    }
    if set(memory_keys) != expected_memory or any(n != 1 for n in memory_keys.values()):
        raise ValueError("memory-study grid is incomplete or duplicated")

    expected_adv = {
        (config, str(2000 + seed))
        for config in ("OpenLoop_NoVerify", "ClosedLoop_Full")
        for seed in range(seeds)
    }
    adv_keys = Counter((row["config"], row["seed"]) for row in adversarial)
    if set(adv_keys) != expected_adv or any(n != 1 for n in adv_keys.values()):
        raise ValueError("adversarial-study grid is incomplete or duplicated")

    if summary.get("n_total_incidents") != len(incidents):
        raise ValueError("summary.json incident count disagrees with incidents.csv")
    if summary.get("n_total_memory_rounds") != len(memory):
        raise ValueError("summary.json memory count disagrees with memory_study.csv")

    config_rows = {row["config"]: row for row in summary["summary_by_config"]}
    if set(config_rows) != set(CONFIGS):
        raise ValueError("summary.json must contain all five configurations")
    for config in CONFIGS:
        subset = [r for r in incidents if r["config"] == config]
        reported = config_rows[config]
        actual_rate = round(sum(_read_bool(r["final_success"], "final_success")
                                for r in subset) / len(subset), 3)
        if reported["n_incidents"] != len(subset):
            raise ValueError(f"{config}: n_incidents disagrees with incidents.csv")
        if not math.isclose(reported["auto_resolution_rate"], actual_rate, abs_tol=1e-9):
            raise ValueError(f"{config}: auto-resolution disagrees with incidents.csv")
        if expect_reference and not math.isclose(
            actual_rate, OFFLINE_REFERENCE_RATES[config], abs_tol=1e-9
        ):
            raise ValueError(
                f"{config}: reference rate changed from "
                f"{OFFLINE_REFERENCE_RATES[config]} to {actual_rate}"
            )

    return {
        "incidents": len(incidents),
        "configs": len(CONFIGS),
        "faults": len(fault_ids),
        "seeds": seeds,
        "memory_observations": len(memory),
        "adversarial_observations": len(adversarial),
        "auto_resolution_rates": {
            config: config_rows[config]["auto_resolution_rate"] for config in CONFIGS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--expect-reference", action="store_true",
                        help="also compare 5-seed offline outcome rates to the audited snapshot")
    args = parser.parse_args()
    try:
        result = validate_results(args.in_dir, args.seeds, args.expect_reference)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.exit(status=1, message=f"[FAIL] SHIELD-Bench validation: {exc}\n")
    print("[PASS] SHIELD-Bench offline result structure and accounting")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
