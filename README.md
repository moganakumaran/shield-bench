# SHIELD-Bench: Empirical Validation Harness

This repository contains the reference implementation and reproducible
empirical study for the research proposal **"Closed-Loop LLM-Driven
Self-Healing for Enterprise Data Pipelines."**

## What this harness does

It implements the full five-layer architecture from Section IV of the
paper end-to-end, in standard Python (no LLM API access required), and
runs a controlled comparison of the proposed Closed-Loop system against
three ablations and two baselines on a 12-fault library spanning the
eight failure classes from Figure 3.

The harness produces four result figures (Figs. 4-7 in the paper) and a
master JSON summary, all from real, seeded runs.

## Reference (rule-based) vs LLM-augmented runs

This harness ships with **two runners**, by design:

1. **`shield_bench.eval.runner`** — the reference rule-based evaluation. Zero
   credentials, ~3 minutes on a single CPU, fully deterministic. This is the
   evaluation reported in the paper.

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
  hard safety guarantee that open-loop deployment does not provide.
  **Demonstrated in Fig. 6.**
- The claim that compositional failures are harder than single-fault
  failures. **Demonstrated in Fig. 5 (Compositional column = 0.00).**

## Reproducing the rule-based results (reference path, no credentials)

```bash
# from the project root
python -m shield_bench.eval.runner --seeds 5 --out_dir results
python -m shield_bench.eval.analyze --in_dir results
python -m shield_bench.eval.figures --in_dir results --out_dir figures
```

Total runtime: ~3 minutes on a single CPU. All seeds, all fault
parameters, all verifier thresholds are deterministic and version-pinned.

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

**Cost estimate** for a full 300-incident run:

| Model | Approx total cost |
|---|---|
| claude-sonnet-4-5 | ~$2.50 |
| gpt-4o | ~$2.00 |
| claude-haiku-4-5 | ~$0.30 |
| gpt-4o-mini | ~$0.10 |
| open-weights via Together / Groq | $0.05 - $0.30 |

The LLM runner is safe to interrupt: results are written incrementally
and the telemetry CSV records every call (including retries and
fallback events).

**Offline self-tests** (no credentials, runs in seconds):
```bash
python -m shield_bench.healer.tests_llm_diagnoser  # 39 unit tests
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
    tests_llm_diagnoser.py# 39 offline unit tests (mock client)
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
2. **Rule-based diagnoser.** As noted, LLM-specific reasoning failures
   are not measured here. A planned extension swaps in a real LLM
   client behind the `LLMDiagnoser` interface.
3. **Closed remediation set.** Synthesis draws from a fixed library of
   10 remediations. A real LLM synthesizer would generate novel patches
   whose verification cost may be much higher (Repilot-style or
   sanitizer-based verification adds seconds-to-minutes per candidate).
4. **Sample size.** 5 seeds × 12 faults = 60 incidents per config.
   This is enough for direction-of-effect signals (which we report
   with 95% CI in Fig. 4) but not for tight effect-size estimates.
   Full-scale deployment of SHIELD-Bench is itself a Phase-2
   deliverable of the proposed work.

## Dependencies

- Python ≥ 3.10
- pandas
- numpy
- scipy
- matplotlib

That is the entire dependency footprint. No GPU, no LLM API.
