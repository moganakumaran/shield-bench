# SHIELD-Bench reproducibility protocol

This protocol covers the **offline, rule-based reference study**. It is not a
replication of LLM-specific results in the accompanying IEEE TIC 2026 paper.
The LLM study has additional model, provider, prompt, and sampling variables.

## Environment

- Platform: CPython 3.12, CPU-only; no network or model credentials needed
  after package installation.
- The exact `numpy`, `pandas`, `scipy`, and `matplotlib` versions audited for
  this repository are in [`requirements-repro.txt`](requirements-repro.txt).
- Record `git rev-parse HEAD`, `python --version`, and
  `python -m pip freeze` with any replication report. Package versions and
  numerical libraries can affect outcomes; elapsed milliseconds depend on
  hardware load and should not be compared as deterministic numbers.
- For isolation, start from a fresh environment; do not overwrite the
  committed `results_llm/` example results.

## Full offline run

```bash
git clone https://github.com/moganakumaran/shield-bench.git
cd shield-bench
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-repro.txt
python -m pip install --no-deps -e .

# Self-tests: no API calls
python -m shield_bench.healer.tests_llm_diagnoser
python -m shield_bench.healer.tests_llm_e2e
python test_regression_detector.py

# Reference 5 x 12 x 5 study + memory and adversarial arms
python -m shield_bench.eval.runner --seeds 5 --world_seed 42 --out_dir results
python -m shield_bench.eval.analyze --in_dir results
python -m shield_bench.eval.validate --in_dir results --seeds 5 --expect-reference
python -m shield_bench.eval.figures --in_dir results --out_dir figures-reproduced
```

On Windows, activate the virtual environment with its platform-specific
command. `python -m shield_bench.eval.runner --seeds 1` is a useful quicker
smoke run, but it does not match the full published sampling design; follow it
with `analyze` and `validate --seeds 1`.

## Result accounting

| File | Expected observations with `--seeds 5` | Meaning |
| --- | ---: | --- |
| `results/incidents.csv` | 300 | 5 configurations x 12 fault IDs x 5 incident seeds (`1000`–`1004`) |
| `results/memory_study.csv` | 40 | 4 fault IDs x 10 repeat rounds |
| `results/adversarial.csv` | 10 | 2 configurations x 5 adversarial seeds (`2000`–`2004`) |
| `results/summary_by_config.csv` | 5 | Outcome rates and timing aggregates |
| `results/summary.json` | One object | Summaries, verifier decisions, diagnosis and memory study |
| `figures-reproduced/` | 4 figures | Figure generation from the offline run |

The validation command checks the expected incident grid, uniqueness,
booleans, nonnegative finite durations, memory/adversarial coverage, and
summary-to-CSV consistency. `--expect-reference` additionally checks the
five auto-resolution rates against the offline results measured with the
audited environment (see below). Passing these checks does **not** prove that
the remediations are safe on other datasets, that the implemented scenarios
match production fault frequencies, or that claimed effects are causal.

### Audited offline outcome rates

These results were obtained with Python 3.12, the versions in
`requirements-repro.txt`, world seed 42, and five incident seeds. **They are
rule-based reference results, not the LLM evaluation numbers in the paper or
the committed `results_llm/` directory.**

| Configuration | Final pipeline success among 60 simulated incidents |
| --- | ---: |
| `NoHealer` | 33.3% |
| `OpenLoop_NoVerify` | 88.3% |
| `ClosedLoop_NoShadow` | 88.3% |
| `ClosedLoop_NoMemory` | 80.0% |
| `ClosedLoop_Full` | 80.0% |

## Interpretation and limits

1. `NoHealer` is an observe-only baseline; `OpenLoop_NoVerify` applies a
   candidate without verification; the three `ClosedLoop_*` configurations
   vary shadow checking and incident memory. All five use the same synthetic
   12-fault library.
2. An `auto_resolution_rate` is the fraction of all simulated incidents
   whose final pipeline run succeeds, including cases initially successful.
   It is **not** a rate computed only on initially failed incidents.
3. The verifier precision/recall summary uses a particular counterfactual:
   whether the corresponding open-loop repair failed or regressed on the
   same `(fault_id, seed)`. This is not an independently labeled corpus of
   real-world remediation risks.
4. The adversarial study intentionally injects a mis-targeted patch. Its
   results are a *designed stress test*, not a production regression rate.
5. Run timings include clock noise; use outcome counts and per-cell CSV
   comparison for reproducibility, and separately benchmark performance.
6. The LLM runner can call external services, may cost money, and is not
   expected to be bitwise deterministic. To compare LLMs, log exact model
   identifiers, provider, model-access date, configuration, retry/fallback
   events, prompt and source revision, seeds where supported, and token costs.

## Reporting a discrepancy

Use the [independent-evaluation issue template](.github/ISSUE_TEMPLATE/independent-evaluation.yml)
and attach a public, sanitized output or a minimal script that reproduces the
observation. Include negative findings, false positives, and counterexamples
even when they contradict the paper. Do not upload API keys, private input
data, or raw enterprise incident logs.

## Associated research

Sivaraman, M. K. (2026). *Closed-Loop LLM-Driven Self-Healing for Enterprise
Data Pipelines*. IEEE Technology and Innovation Conference (TIC).
https://doi.org/10.1109/TIC68483.2026.11703022

When publishing a benchmark comparison, identify the exact Git commit SHA
and any changes to fault definitions, inputs, or test configuration.
