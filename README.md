# SHIELD-Bench: Reproducible Data-Pipeline Self-Healing Benchmark

This public repository contains the benchmark implementation and experimental
artifacts associated with Mogana Kumaran Sivaraman's IEEE TIC 2026 paper,
**["Closed-Loop LLM-Driven Self-Healing for Enterprise Data Pipelines"](https://doi.org/10.1109/TIC68483.2026.11703022)**.
It is designed for independent evaluation, including critical or negative
replication results.

**Start here:** [Reproducibility protocol](REPRODUCIBILITY.md) ·
[Independent evaluation guide](docs/INDEPENDENT_EVALUATION.md) ·
[Researcher outreach plan](docs/RESEARCHER_OUTREACH.md) ·
[Citation metadata](CITATION.cff) · [MIT license](LICENSE)

The offline reference runner does not call an LLM. The separately provided
LLM runner requires a model/provider and incurs usage costs. Report their
results separately: one should not represent deterministic rules as an LLM.

## What this harness does

It implements the full five-layer architecture from Section IV of the
paper end-to-end, in standard Python (no LLM API access required), and
runs a controlled comparison of the proposed Closed-Loop system against
three ablations and one observe-only baseline on a 12-fault library spanning the
eight failure classes from Figure 3.

The harness produces four result figures (Figs. 4-7 in the paper) and a
master JSON summary, all from real, seeded runs.

## Reference (rule-based) vs LLM-augmented runs

This harness ships with **two runners**, by design:

1. **`shield_bench.eval.runner`** — the offline reference evaluation. Zero
   credentials; seeded, rule-based diagnosis. It tests the closed-loop
   architecture, but **does not reproduce the LLM-specific measurements**
   reported in the paper.

2. **`shield_bench.eval.runner_llm`** — the same 300-incident protocol but
   with a real LLM driving the Diagnosis layer. Supports Anthropic Claude,
   OpenAI GPT, and any OpenAI-compatible inference server (vLLM, Ollama,
   OpenRouter, Together, Groq, etc.). Records per-incident telemetry
   (tokens, latency, USD cost, reasoning-failure findings) to a separate CSV.

The rule-based runner is the *reference* evaluation because its results are
fully reproducible offline by any third party. The LLM runner is an additive
extension; results depend on which model is used and on provider-specific
non-determinism.

## What this harness does NOT do by default

The rule-based runner does not call a real Large Language Model. This is an
honest choice with two consequences:

1. The LLM-specific failure modes documented in the paper (16-class taxonomy
   from [Riddell et al., FORGE 2026]) cannot be measured by the rule-based
   runner. The paper cites published numbers from RCACopilot (EuroSys'24),
   Flow-of-Action (WWW'25), and RCAgent for LLM diagnoser accuracy.
   The **LLM runner** (`runner_llm`) does measure LLM-specific failures via
   a built-in lightweight FORGE-2026 reasoning-failure annotator that
   detects RF-01 (fabricated evidence), RF-02 (metric interpretation), and
   RF-04 (temporal misordering); the rest of the 16 classes are left for
   manual annotation.
2. The Incident Memory layer's cost-reduction value is bounded by the
   cost of the synthesis layer it shortcuts. With a rule-based
   synthesizer the synthesis cost is microseconds, so memory hits do
   not measurably reduce MTTR. With an LLM-driven synthesizer (~1-5 seconds
   per call), memory hits would dominate the cost savings. We present
   the architectural effect in Fig. 7 and discuss this honestly.

The architectural claims that **can** be tested here, and **are** tested
here, are:

- (RQ2) Whether the verification layer catches unsafe remediations
  before deployment. **Tested in Fig. 6 + adversarial study.**
- (RQ3) Whether the shadow checker distinguishes regressions that
  the static and replay checkers miss. **Tested in adversarial study.**
- The structural claim that closed-loop with verification provides a
  predicate-bounded safety benefit within the tested fault and remediation
  space. **Evaluated in Fig. 6; not a universal safety guarantee.**
- The claim that compositional failures are harder than single-fault
  failures. **Demonstrated in Fig. 5 (Compositional column = 0.00).**

## Reproducing the rule-based results (reference path, no credentials)

```bash
# from the project root
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-repro.txt
python -m pip install --no-deps -e .
python -m shield_bench.eval.runner --seeds 5 --out_dir results
python -m shield_bench.eval.analyze --in_dir results
python -m shield_bench.eval.validate --in_dir results --seeds 5 --expect-reference
python -m shield_bench.eval.figures --in_dir results --out_dir figures-reproduced
```

The reference incident outcomes and fault parameters are seeded. Wall-clock
timings are machine-dependent. The pinned package versions above describe the
audited Python 3.12 reproduction environment; the exact environment used for
the original paper's LLM runs may differ. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for expected output files,
limitations, and independent checks.

## Running with a real LLM diagnoser (additive)

```bash
# 1) Pick a provider. Any of these works.

# Anthropic Claude:
export ANTHROPIC_API_KEY=sk-ant-...
export SHIELD_LLM_MODEL=claude-sonnet-4-5    # optional; default is sonnet-4-5
pip install anthropic

# Anthropic via proxy / gateway (e.g. dataexpert.io):
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_BASE_URL=https://www.dataexpert.io/api/v1/anthropic
export SHIELD_LLM_MODEL=claude-sonnet-4-5
# Some proxies require a per-request session identifier. The harness sends
# one automatically (auto-generated UUID), but you can pin it for
# reproducibility or quota tracking:
export SHIELD_LLM_SESSION_ID=my-experiment-2026-05-19    # optional
pip install anthropic

# OpenAI GPT-4 class:
export OPENAI_API_KEY=sk-...
export SHIELD_LLM_MODEL=gpt-4o
pip install openai

# OpenAI via proxy / gateway:
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://your-proxy.example.com/v1
export SHIELD_LLM_MODEL=gpt-4o

# Any OpenAI-compatible server (vLLM, Ollama, OpenRouter, Together, Groq):
export OPENAI_COMPAT_BASE_URL=http://localhost:8000/v1
export OPENAI_COMPAT_API_KEY=EMPTY
export SHIELD_LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct
pip install openai

# 2) Run the LLM-augmented benchmark.
python -m shield_bench.eval.runner_llm --seeds 5 --out_dir results_llm

# Output:
#   results_llm/incidents.csv     — 300 rows, same schema as runner.py
#                                    + "diagnoser" column = model name
#   results_llm/llm_calls.csv     — per-incident LLM telemetry:
#                                    tokens, latency, USD cost, RF findings
```

**LLM expenses vary** with provider, model, retries, and current pricing;
check your provider before running the full suite. The LLM runner is safe to interrupt: results are written incrementally
and the telemetry CSV records every call (including retries and
fallback events).

**Offline self-tests** (no credentials, runs in seconds):
```bash
python -m shield_bench.healer.tests_llm_diagnoser  # offline checks; optional provider SDK paths may skip
python -m shield_bench.healer.tests_llm_e2e        # 18 e2e tests
```

## Directory structure

```
shield_bench/
  pipeline/        # Synthetic NYC-taxi dataset + 5-stage ETL
    dataset.py     # data generation
    pipeline.py    # ingest/validate/transform/aggregate/materialize
  faults/          # 12 faults across the 8-class taxonomy
    library.py
  healer/          # the five architectural layers
    observation.py        # build StateBundle from a PipelineRun
    diagnosis.py          # RuleBasedDiagnoser + LLMDiagnoser stub
    llm_diagnoser.py      # LLMDiagnoserReal — drop-in LLM-backed diagnoser
                          # (multi-provider, JSON-mode, retry, fallback,
                          # cost/latency telemetry, RF annotator)
    synthesis.py          # 10 concrete remediations
    verification.py       # static + replay + shadow safety gate
    controller.py         # Incident Memory + closed-loop controller
    tests_llm_diagnoser.py# offline checks (mock client)
    tests_llm_e2e.py      # 18 end-to-end integration tests
  eval/
    runner.py      # reference: 5 configs × 12 faults × 5 seeds, rule-based
    runner_llm.py  # extension: same 300-incident protocol, LLM-backed
    analyze.py     # aggregates results into tables
    figures.py     # produces Figs. 4-7
test_regression_detector.py   # sanity-check the regression gate
```

## Key threats to validity (be honest)

1. **Synthetic data.** The dataset is generated from documented NYC-TLC
   distributional properties but is not real production data. Real
   workloads have correlations and edge cases this harness does not
   capture. The harness can be re-pointed at any DataFrame source.
2. **Rule-based vs LLM diagnosis.** The reference run cannot test LLM
   reasoning failures. The separate LLM runner supports real model calls,
   but results depend on provider versions, prompts, and model behavior.
3. **Closed remediation set.** Synthesis draws from a fixed library of
   10 remediations. A real LLM synthesizer would generate novel patches
   whose verification cost may be much higher (Repilot-style or
   sanitizer-based verification adds seconds-to-minutes per candidate).
4. **Sample size.** 5 seeds × 12 faults = 60 incidents per config.
   This is enough for direction-of-effect signals (which we report
   with 95% CI in Fig. 4) but not for tight effect-size estimates.
   Additional fault families, seeds, and independent datasets are needed.

## Installation and citation

The package supports Python ≥ 3.10; the audited offline protocol uses Python
3.12 and [`requirements-repro.txt`](requirements-repro.txt). The offline
benchmark needs `numpy`, `pandas`, `scipy`, and `matplotlib` but no GPU or API
credentials. Optional LLM provider dependencies are available using
`pip install -e '.[openai]'` or `pip install -e '.[anthropic]'`.

Please cite the **paper** when discussing the published approach, and include
the **SHIELD-Bench version and Git commit SHA** when using this software for a
comparison or replication. GitHub's "Cite this repository" button reads
[`CITATION.cff`](CITATION.cff). A citation is appropriate when the work is
actually used; it is never a condition of receiving help or filing an issue.

Contributions, reproductions, discrepancies, and well-documented negative
findings are welcome via [GitHub Issues](https://github.com/moganakumaran/shield-bench/issues).
