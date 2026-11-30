# Independent researcher outreach and release checklist

This file is a practical invitation plan, not a request for citations.
Contact researchers who genuinely study the benchmark's questions, offer
falsifiable tests, and welcome corrections and negative findings.

## Research audiences to approach

1. **AIOps and LLM-based root-cause analysis** groups: ask whether the
   diagnoser and verification layers change results relative to an
   unverified LLM diagnosis baseline.
2. **Data engineering and observability** researchers: ask them to extend
   the 12-fault generator with realistic drift, dependency failures, and
   noisy/incorrect observability baselines.
3. **Agent safety and software repair** groups: invite adversarial patches
   that pass one verification gate but fail another, including false
   positives and false negatives.
4. **Research-software reproducibility** practitioners: invite clean-room
   replication of the 300-incident reference study on an independent OS,
   environment, or dependency set.

Find researchers through relevant *published papers* and current public
project pages. Verify their research fit and contact channel individually.
Do not send bulk, generic, citation-seeking messages.

## Suggested first contact

**Subject: Independent benchmark evaluation invitation — SHIELD-Bench**

Hello [Name],

I am the author of SHIELD-Bench, a public benchmark accompanying my IEEE TIC
2026 paper on closed-loop self-healing for enterprise data pipelines.
It includes a synthetic 12-fault library, offline rule-based reference runs,
an optional LLM evaluation path, and a three-stage remediation verifier.

Your work on [specific paper or method] raises an interesting question about
[specific limitation or comparison]. I would value an independent evaluation,
especially one that tests whether the verifier holds up under [specific
counterexample or alternate baseline].

Repository: https://github.com/moganakumaran/shield-bench
Reproduction guide: https://github.com/moganakumaran/shield-bench/blob/main/REPRODUCIBILITY.md
Publication: https://doi.org/10.1109/TIC68483.2026.11703022

The protocol requires no API credentials for the offline reference study.
Critical, negative, or divergent results are equally welcome. There is no
requirement to cite the work to evaluate it or discuss a discrepancy. If you
do publish an extension using the benchmark, please specify the code version
and experiment changes so others can reproduce it.

Would testing [one narrow, well-specified hypothesis] fit your research
interests?

Best,
Mogana Kumaran Sivaraman

## Staged outreach

**Before inviting anyone:**

- Merge the reproducibility improvements and confirm a green GitHub Actions
  full-run check on `main`.
- Create an immutable GitHub version tag and GitHub Release for the audited
  commit. Include a concise changelog and checksum or archived source link.
- Optionally connect the GitHub repository to Zenodo, *then create a GitHub
  Release* to deposit a versioned snapshot and obtain a software DOI. A paper
  DOI is not a substitute for an archived software-version DOI. Verify
  licensing and repository metadata before enabling any third-party archive.
- Confirm public URLs and download instructions from a signed-out session.

**First outreach wave:** select about 5–8 well-matched research groups and
send individually tailored, non-promotional invitations with one falsifiable
research question per group. This is a suggested workload, not a guaranteed
response or citation target.

**Following 4–8 weeks:** respond substantively to independent issues,
publish fixes with changelogs, and keep adverse findings visible. Document
whether researchers reproduced results, extended the benchmark, or found
counterexamples. Do not count an invitation or a GitHub star as a citation.

## Evidence log for research impact

For future research or professional-impact reporting, preserve dated and
verifiable evidence: external GitHub issues/pull requests, public benchmark
comparisons, independent papers with actual use, published datasets, and DOI
records. Distinguish independent use from self-citation or collaborators'
work. Check the citing paper's bibliography and methodology; an automated
index count by itself does not establish meaningful influence.
