# Independent evaluation invitations

SHIELD-Bench is intended to be scrutinized. We welcome replications,
negative findings, alternative baselines, and carefully documented failures.
You are free to evaluate it **without permission or a promise to cite**.

## Three useful research tracks

### 1. Reproduce the offline reference experiment

Run the [offline protocol](../REPRODUCIBILITY.md) on a fresh environment.
Compare outcome counts for each `(config, fault_id, seed)` rather than just
the high-level average. Report any mismatch, including an environment and
minimal failing command.

**Useful outputs:** command transcript, environment snapshot, CSV diff,
reproduction issue or independently archived repository.

### 2. Stress-test the safety boundary

Try novel fault combinations, imperfect baselines, nonstationary data,
schema evolution, and harmful remediations outside the pre-defined library.
Predefine the conditions under which a remediation is labeled unsafe, and
report both missed regressions and false rejections. Evaluate what happens
when the verifier's baseline itself is wrong or unrepresentative.

**Useful outputs:** an additional fault generator, independently labeled
counterexamples, confusion matrices with denominators, and a comparison to
the original fixed fault library.

### 3. Compare LLM diagnosis with rule-based diagnosis

Use the separate `shield_bench.eval.runner_llm` runner. Predeclare exact
models, provider, dates, temperature where supported, retries, token budget,
prompt version, seeds, and fallback policy. Include a no-LLM and an
open-loop baseline; report accuracy, unsafe remediation attempts, latency,
cost, and refusal/escalation rates. Distinguish model failures from verifier
rejections and from deterministic pipeline faults.

**Useful outputs:** sanitized telemetry, independent error annotation,
uncertainty intervals, and total cost under a reproducible protocol.

## What makes a comparison compelling

- Public code and clear dataset access or a synthetic data generator
- Disclosed selection criteria and model versions
- Enough trials and confidence intervals for the reported effect size
- Both successful and failed cases, not only favorable examples
- A distinction between rule-based offline evidence and LLM-backed evidence
- An explicit statement of limitations and potential conflicts of interest

## Share your result

Open a [GitHub issue](https://github.com/moganakumaran/shield-bench/issues)
using **Independent replication or benchmark extension**. You may also
propose a pull request, publish your own benchmark comparison, or report a
counterexample. Contributions will be discussed on their methodological
merits, whether or not they corroborate the original findings.

If your resulting paper genuinely uses this benchmark or builds on the
published approach, the repository's [`CITATION.cff`](../CITATION.cff)
provides the bibliographic reference. Please include the repository commit
SHA so others can reproduce your version; citations should reflect actual
intellectual or software use.
