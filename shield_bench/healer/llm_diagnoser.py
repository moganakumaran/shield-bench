"""Real LLM-driven diagnoser for SHIELD-Bench.

This module is the production implementation of the LLMDiagnoser interface
declared (as a stub) in shield_bench.healer.diagnosis. It is deliberately
kept in a separate file so that:

  (1) the rest of the harness runs end-to-end with zero credentials
      (the stub raises NotImplementedError; importing this module does
      NOT require any API keys);

  (2) integration is a single-line change in the controller
      (or in eval/runner.py): replace
          diagnoser = RuleBasedDiagnoser(baseline_stats=...)
      with
          diagnoser = LLMDiagnoserReal.from_env(baseline_stats=...)

The implementation has four moving parts, in dependency order:

  - LLMClient (ABC) and three concrete clients:
      AnthropicClient  (Claude)
      OpenAIClient     (GPT-4o / GPT-4-class)
      OpenAICompatibleClient  (vLLM, OpenRouter, Ollama, etc.)

  - PromptBuilder: serializes a StateBundle into a deterministic
    prompt with a strict JSON response schema.

  - LLMDiagnoserReal: orchestrates prompt -> call -> parse -> validate,
    with retry-on-malformed and fallback-to-rule-based on hard failure.

  - ReasoningFailureAnnotator: runs the FORGE-2026 reasoning-failure
    taxonomy against each LLM response and records hits. This is
    itself a small empirical contribution; the results are written
    to an audit CSV alongside the standard benchmark output.

All telemetry (latency, token counts, cost-in-USD if priced, JSON-parse
retries, reasoning-failure hits, fallback events) is recorded per-call
to facilitate the cost-per-remediation metric required by Section VI.

The cost table is conservative and based on the most recent published
provider list prices known at writing; users should override via
LLMDiagnoserReal(price_overrides={"<model>": (in_per_1m, out_per_1m)}).
Costs are reported as USD per 1M input/output tokens.
"""
from __future__ import annotations

import abc
import csv
import dataclasses
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .diagnosis import Diagnosis, Hypothesis, RuleBasedDiagnoser
from .observation import StateBundle


# ============================================================
# Taxonomy and remediation universe (kept in sync with diagnosis.py
# and synthesis.py REMEDIATION_REGISTRY).
# ============================================================

TAXONOMY_CLASSES = [
    "Schema Drift",
    "Format Corruption",
    "Semantic Drift",
    "Resource Exhaustion",
    "Dependency Outage",
    "Logic Bug",
    "Cross-Tenant Contention",
    "Compositional",
]

REMEDIATION_IDS = [
    "R_ALIAS_COLUMN",
    "R_COERCE_TYPE",
    "R_QUARANTINE_NULL",
    "R_QUARANTINE",
    "R_EXTEND_VOCAB",
    "R_RETRY_BACKOFF",
    "R_ROLLBACK_TRANSFORM",
    "R_REDUCE_BATCH",
    "R_REBASELINE_OR_ESCALATE",
    "R_THROTTLE",
]


# ============================================================
# Provider pricing (USD per 1M tokens, list prices as of writing).
# Override at construction time via price_overrides=... .
# ============================================================
DEFAULT_PRICES_USD_PER_1M = {
    # Anthropic
    "claude-sonnet-4-5":   (3.00,  15.00),
    "claude-opus-4-5":     (15.00, 75.00),
    "claude-haiku-4-5":    (1.00,  5.00),
    # OpenAI — GPT-5.5 family (April 2026)
    "gpt-5.5":             (5.00,  30.00),
    "gpt-5.5-pro":         (30.00, 180.00),
    # OpenAI — GPT-5.4 family (recommended production tier)
    "gpt-5.4":             (2.50,  15.00),
    "gpt-5.4-mini":        (0.75,  4.50),
    "gpt-5.4-nano":        (0.20,  1.25),
    # OpenAI — older still-supported tiers
    "gpt-4o":              (2.50,  10.00),
    "gpt-4o-mini":         (0.15,  0.60),
    "gpt-4.1":             (2.00,  8.00),
    "gpt-4.1-nano":        (0.10,  0.40),
    # Open-weights (typical inference-API pricing; varies)
    "llama-3.3-70b":       (0.60,  0.60),
    "qwen2.5-72b":         (0.40,  0.40),
    "deepseek-v3":         (0.27,  1.10),
}


# ============================================================
# LLM CLIENT INTERFACE
# ============================================================
@dataclass
class LLMResponse:
    """Raw response from an LLM client. JSON-string body + metadata."""
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = ""
    raw: Any = None  # provider-specific full response, for debugging


class LLMClient(abc.ABC):
    """Abstract interface for an LLM provider client."""

    @abc.abstractmethod
    def complete_json(self, system: str, user: str, *, max_tokens: int = 1024,
                      temperature: float = 0.0, seed: Optional[int] = 42) -> LLMResponse:
        """Issue a completion expected to return strict JSON.

        Implementations should:
          - request JSON-mode if the provider supports it,
          - set temperature=0 by default for reproducibility,
          - pass seed where the provider supports it,
          - return the raw text response unchanged (caller parses).
        """
        ...

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        ...


# ============================================================
# Concrete clients. Each guards its provider SDK import so that
# the module imports fine without all SDKs installed.
# ============================================================
class AnthropicClient(LLMClient):
    """Anthropic Claude client. Requires `pip install anthropic` and
    ANTHROPIC_API_KEY in env.

    Supports proxy / gateway endpoints via:
      - constructor arg `base_url=...`, or
      - env var `ANTHROPIC_BASE_URL=https://...` (also read natively by the SDK).
    Precedence: explicit arg > env var > SDK default (https://api.anthropic.com).

    Supports proxy session-identification requirements via:
      - constructor arg `session_id=...` (recommended for reproducibility), or
      - env var `SHIELD_LLM_SESSION_ID=...`.
    When set, the session_id is sent as the `metadata.user_id` field in
    the request body AND as `x-session-id` / `x-correlation-id` HTTP headers,
    covering the three identifier conventions documented by common proxy
    gateways (e.g. dataexpert.io). If unset, a stable per-process UUID is
    used so that gateways requiring an identifier still accept the request.

    Extra HTTP headers can be added via constructor arg `extra_headers=...`
    for proxies that require additional authentication or routing headers.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        session_id: Optional[str] = None,
        extra_headers: Optional[dict] = None,
    ):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "anthropic SDK not installed. Run: pip install anthropic"
            ) from e
        import anthropic
        import uuid
        # Resolve base_url: constructor arg wins; otherwise env var; otherwise None
        # (and the SDK uses its built-in default).
        resolved_base_url = base_url or os.environ.get("ANTHROPIC_BASE_URL")
        kwargs = {"api_key": api_key or os.environ.get("ANTHROPIC_API_KEY")}
        if resolved_base_url:
            kwargs["base_url"] = resolved_base_url
        self._client = anthropic.Anthropic(**kwargs)
        self._model = model
        self._base_url = resolved_base_url
        # Session identifier: explicit arg > env var > per-process UUID.
        # Per-process UUID means all calls in one run share an ID, which is
        # what proxies typically want for rate-limiting / quota purposes.
        self._session_id = (
            session_id
            or os.environ.get("SHIELD_LLM_SESSION_ID")
            or f"shield-bench-{uuid.uuid4().hex[:12]}"
        )
        self._extra_headers = dict(extra_headers) if extra_headers else {}

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def base_url(self) -> Optional[str]:
        return self._base_url

    @property
    def session_id(self) -> str:
        return self._session_id

    def complete_json(self, system: str, user: str, *, max_tokens: int = 1024,
                      temperature: float = 0.0, seed: Optional[int] = 42) -> LLMResponse:
        t0 = time.time()
        # Build session-identification headers. Many proxies (e.g. dataexpert.io)
        # require ONE of: x-session-id header, x-correlation-id header,
        # metadata.user_id body field, or "user" body field. We supply the
        # first three (the SDK builds its own headers from our kwargs):
        extra_headers = {
            "x-session-id": self._session_id,
            "x-correlation-id": self._session_id,
        }
        extra_headers.update(self._extra_headers)

        # Anthropic does not currently accept a seed parameter; temperature=0
        # gives near-deterministic outputs.
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
            metadata={"user_id": self._session_id},  # body-level identifier
            extra_headers=extra_headers,             # header-level identifiers
        )
        latency_ms = (time.time() - t0) * 1000.0
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        )
        return LLMResponse(
            text=text,
            model=self._model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency_ms,
            finish_reason=str(getattr(resp, "stop_reason", "")),
            raw=resp,
        )


class OpenAIClient(LLMClient):
    """OpenAI GPT client. Requires `pip install openai` and
    OPENAI_API_KEY in env. Uses JSON-mode (response_format).

    Supports proxy / gateway endpoints via:
      - constructor arg `base_url=...`, or
      - env var `OPENAI_BASE_URL=https://...` (also read natively by the SDK).
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        try:
            import openai  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "openai SDK not installed. Run: pip install openai"
            ) from e
        from openai import OpenAI
        resolved_base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        kwargs = {"api_key": api_key or os.environ.get("OPENAI_API_KEY")}
        if resolved_base_url:
            kwargs["base_url"] = resolved_base_url
        self._client = OpenAI(**kwargs)
        self._model = model
        self._base_url = resolved_base_url

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def base_url(self) -> Optional[str]:
        return self._base_url

    def complete_json(self, system: str, user: str, *, max_tokens: int = 1024,
                      temperature: float = 0.0, seed: Optional[int] = 42) -> LLMResponse:
        t0 = time.time()
        # Build kwargs, choosing the right token-limit parameter name.
        # OpenAI deprecated `max_tokens` in favor of `max_completion_tokens` in
        # Sept 2024. The old name still works for chat-family models but is
        # required to be replaced for the GPT-5 family (gpt-5, gpt-5.4, gpt-5.5).
        kwargs = {
            "model": self._model,
            "temperature": temperature,
            "seed": seed,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        model_lower = self._model.lower()
        if model_lower.startswith(("gpt-5", "o1", "o3", "o4")):
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens

        try:
            resp = self._client.chat.completions.create(**kwargs)
        except TypeError as e:
            # Defensive: if the SDK rejects an unknown parameter for a future
            # model, drop optional params and retry with just the essentials.
            kwargs.pop("seed", None)
            resp = self._client.chat.completions.create(**kwargs)

        latency_ms = (time.time() - t0) * 1000.0
        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            model=self._model,
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason or "",
            raw=resp,
        )


class OpenAICompatibleClient(OpenAIClient):
    """Works for any OpenAI-compatible inference server: vLLM, Ollama,
    OpenRouter, Together, Groq, etc. Requires base_url; api_key may
    be empty for local servers."""

    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY"):
        try:
            from openai import OpenAI  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "openai SDK not installed. Run: pip install openai"
            ) from e
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model


# ============================================================
# PROMPT BUILDING
# ============================================================
SYSTEM_PROMPT = """\
You are a senior data reliability engineer diagnosing a failed enterprise \
data pipeline. You will be given a structured StateBundle describing the \
pipeline run, including typed exception information, per-stage metrics, \
data-quality probes, and distributional statistics.

Your job is to produce a ranked list of root-cause hypotheses. Each \
hypothesis must:
  (a) name a fault_class from the fixed taxonomy provided,
  (b) name a suggested_remediation_id from the fixed remediation set provided,
  (c) cite evidence that is *literally present* in the StateBundle (do not \
invent metrics, columns, or values that are not shown to you),
  (d) report a calibrated confidence in [0.0, 1.0].

You must respond with a single JSON object matching the schema below. \
Do not include any text outside the JSON object. Do not use markdown code \
fences.

Response schema:
{
  "hypotheses": [
    {
      "fault_class": "<one of taxonomy>",
      "confidence": <float in [0,1]>,
      "evidence": ["<short citation 1>", "<short citation 2>", ...],
      "suggested_action": "<one-line natural-language action>",
      "suggested_remediation_id": "<one of REMEDIATION_IDS>"
    },
    ...
  ]
}

Ranking: order hypotheses by confidence descending. Return at least one \
hypothesis. If the evidence supports multiple causes (compositional \
failures), return multiple hypotheses.
"""


class PromptBuilder:
    """Serializes a StateBundle into a strict-JSON-mode prompt."""

    def __init__(self):
        self.taxonomy = TAXONOMY_CLASSES
        self.remediations = REMEDIATION_IDS

    def build(self, bundle: StateBundle, baseline_stats: Optional[dict] = None,
              memory_hits: Optional[list] = None) -> tuple[str, str]:
        """Return (system_prompt, user_prompt) ready to send to an LLM."""
        system = SYSTEM_PROMPT + "\n\n"
        system += f"Taxonomy classes (use exactly these strings):\n  {self.taxonomy}\n\n"
        system += f"Remediation IDs (use exactly these strings):\n  {self.remediations}\n"

        user_parts = ["## StateBundle\n"]
        user_parts.append(self._bundle_section(bundle))

        if baseline_stats:
            user_parts.append("\n## Baseline distributional statistics (clean reference run)\n")
            user_parts.append(self._baseline_section(baseline_stats))

        if memory_hits:
            user_parts.append("\n## Past incidents with similar signatures (Incident Memory)\n")
            user_parts.append(self._memory_section(memory_hits))

        user_parts.append("\n## Required output\n")
        user_parts.append(
            "Return a JSON object with the schema in the system prompt. "
            "Use ONLY the taxonomy classes and remediation IDs listed above. "
            "Do not include any text outside the JSON object."
        )
        return system, "\n".join(user_parts)

    def _bundle_section(self, b: StateBundle) -> str:
        lines = []
        lines.append(f"  success:        {b.success}")
        lines.append(f"  total_ms:       {b.total_ms:.1f}")
        lines.append(f"  slo_ms_budget:  {b.slo_ms_budget:.1f}")
        lines.append(f"  slo_breach:     {b.slo_breach}")
        if not b.success:
            lines.append("")
            lines.append("  ## Exception (raised in pipeline)")
            lines.append(f"    error_stage: {b.error_stage}")
            lines.append(f"    error_type:  {b.error_type}")
            lines.append(f"    error_msg:   {b.error_msg!r}")
        lines.append("")
        lines.append("  ## Per-stage durations (ms)")
        for k, v in b.stage_durations_ms.items():
            lines.append(f"    {k:15s} {v:>8.2f}")
        lines.append("")
        lines.append("  ## Per-stage row counts (in -> out)")
        for k, (nin, nout) in b.stage_row_counts.items():
            lines.append(f"    {k:15s} {nin:>6} -> {nout:>6}")
        lines.append("")
        lines.append(f"  ## Input data (n={b.n_records_in})")
        lines.append(f"    columns: {b.columns_in}")
        if b.null_rates:
            lines.append("    null_rates:")
            for c, r in b.null_rates.items():
                if r > 0:
                    lines.append(f"      {c}: {r:.2%}")
        if b.numeric_stats:
            lines.append("    numeric_stats:")
            for c, st in b.numeric_stats.items():
                lines.append(
                    f"      {c}: mean={st['mean']:.3f} std={st['std']:.3f} "
                    f"min={st['min']:.3f} max={st['max']:.3f}"
                )
        return "\n".join(lines)

    def _baseline_section(self, baseline_stats: dict) -> str:
        lines = []
        for c, st in baseline_stats.items():
            lines.append(
                f"  {c}: mean={st['mean']:.3f} std={st['std']:.3f} "
                f"min={st['min']:.3f} max={st['max']:.3f}"
            )
        return "\n".join(lines)

    def _memory_section(self, memory_hits: list) -> str:
        """memory_hits: list of dicts with keys: signature, remediation_id, outcome."""
        lines = []
        for i, hit in enumerate(memory_hits[:5]):
            lines.append(
                f"  [{i}] signature={hit.get('signature')!r} "
                f"prior_remediation={hit.get('remediation_id')} "
                f"prior_outcome={hit.get('outcome')}"
            )
        return "\n".join(lines)


# ============================================================
# RESPONSE PARSING
# ============================================================
class LLMResponseParseError(Exception):
    pass


def _strip_code_fences(s: str) -> str:
    """LLMs occasionally wrap JSON in ```json fences despite instructions."""
    s = s.strip()
    m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", s, re.DOTALL)
    return m.group(1).strip() if m else s


def _coerce_to_diagnosis(payload: dict, bundle: StateBundle) -> Diagnosis:
    """Validate the parsed JSON and turn it into a Diagnosis."""
    if not isinstance(payload, dict) or "hypotheses" not in payload:
        raise LLMResponseParseError("missing 'hypotheses' key")
    raw_hyps = payload["hypotheses"]
    if not isinstance(raw_hyps, list) or not raw_hyps:
        raise LLMResponseParseError("'hypotheses' must be a non-empty list")

    coerced = []
    for i, h in enumerate(raw_hyps):
        if not isinstance(h, dict):
            raise LLMResponseParseError(f"hypothesis[{i}] is not an object")
        fc = h.get("fault_class")
        if fc not in TAXONOMY_CLASSES:
            raise LLMResponseParseError(
                f"hypothesis[{i}].fault_class={fc!r} not in TAXONOMY_CLASSES"
            )
        rid = h.get("suggested_remediation_id")
        # Allow None / null only for the Compositional class (no single-fix exists)
        if rid is not None and rid not in REMEDIATION_IDS:
            raise LLMResponseParseError(
                f"hypothesis[{i}].suggested_remediation_id={rid!r} not in REMEDIATION_IDS"
            )
        try:
            conf = float(h.get("confidence", 0.0))
        except (TypeError, ValueError):
            raise LLMResponseParseError(f"hypothesis[{i}].confidence not a float")
        conf = max(0.0, min(1.0, conf))
        evidence = h.get("evidence", []) or []
        if not isinstance(evidence, list):
            raise LLMResponseParseError(f"hypothesis[{i}].evidence not a list")
        action = h.get("suggested_action", "") or ""
        coerced.append(Hypothesis(
            fault_class=fc,
            confidence=conf,
            evidence=[str(e) for e in evidence],
            suggested_action=str(action),
            suggested_remediation_id=rid,
        ))
    # Stable sort by confidence descending; preserves LLM order on ties
    coerced.sort(key=lambda h: -h.confidence)
    return Diagnosis(hypotheses=coerced, bundle=bundle)


# ============================================================
# REASONING-FAILURE ANNOTATOR (FORGE-2026 lightweight subset)
# ============================================================
@dataclass
class RFFinding:
    rf_code: str       # e.g. "RF-01"
    rf_name: str       # human-readable
    hypothesis_idx: int
    detail: str


class ReasoningFailureAnnotator:
    """Detects a subset of the FORGE-2026 reasoning-failure taxonomy by
    inspecting the parsed Diagnosis against the StateBundle.

    Currently implemented (lightweight, deterministic):
      RF-01 Fabricated evidence    — evidence cites a column/metric not in bundle
      RF-02 Metric interpretation  — evidence claims drift/breach inconsistent with numbers
      RF-04 Temporal misordering   — evidence claims a downstream stage caused upstream failure

    Returns a list of RFFinding. Empty list = no detected failures.
    The detector is conservative; false negatives are expected.
    """

    def annotate(self, diagnosis: Diagnosis, bundle: StateBundle) -> list[RFFinding]:
        findings: list[RFFinding] = []
        if diagnosis is None or bundle is None:
            return findings

        known_cols = set(bundle.columns_in or [])
        known_metrics = set(bundle.numeric_stats.keys())
        stage_order = list(bundle.stage_durations_ms.keys())  # ingest -> ... -> materialize
        stage_pos = {s: i for i, s in enumerate(stage_order)}

        for idx, h in enumerate(diagnosis.hypotheses):
            for ev in h.evidence:
                ev_low = ev.lower()

                # ---- RF-01: fabricated evidence (column not in bundle) ----
                # Look for backtick or quoted column names that aren't real.
                for tok in re.findall(r"\b([a-z_][a-z0-9_]{2,})\b", ev_low):
                    if tok in {"mean", "std", "min", "max", "null", "rate",
                               "rates", "stage", "stages", "exception", "error",
                               "msg", "type", "row", "rows", "column", "columns",
                               "ms", "budget", "breach", "slo", "drift", "value",
                               "values", "total", "success", "the", "this", "that",
                               "with", "from", "into", "for", "and", "but"}:
                        continue
                    # If it looks like a column name and isn't in the bundle:
                    if tok in {"fare_amount", "pickup_ts", "dropoff_ts", "vendor",
                               "trip_distance", "tip_amount", "passenger_count",
                               "payment_type", "amount", "distance"}:
                        if tok not in known_cols and tok not in known_metrics:
                            findings.append(RFFinding(
                                rf_code="RF-01",
                                rf_name="Fabricated evidence",
                                hypothesis_idx=idx,
                                detail=f"evidence cites column {tok!r} not in StateBundle",
                            ))
                            break  # one finding per evidence string

                # ---- RF-02: metric-interpretation error ----
                # "exceeds budget" / "above budget" claim when slo_breach is False
                if any(kw in ev_low for kw in ("exceeds budget", "above budget",
                                                "over budget", "breached slo",
                                                "slo violation")):
                    if not bundle.slo_breach:
                        findings.append(RFFinding(
                            rf_code="RF-02",
                            rf_name="Metric interpretation error",
                            hypothesis_idx=idx,
                            detail="claims SLO/budget breach but slo_breach=False",
                        ))

                # ---- RF-04: temporal misordering ----
                # Evidence blames a stage that ran *after* the error stage.
                if bundle.error_stage and bundle.error_stage in stage_pos:
                    err_pos = stage_pos[bundle.error_stage]
                    for cand_stage in stage_order:
                        if cand_stage in ev_low and cand_stage != bundle.error_stage:
                            if stage_pos[cand_stage] > err_pos and \
                                    any(kw in ev_low for kw in
                                        (" caused ", " led to ", " resulted in ",
                                         " triggered ", " produced ")):
                                findings.append(RFFinding(
                                    rf_code="RF-04",
                                    rf_name="Temporal misordering",
                                    hypothesis_idx=idx,
                                    detail=(
                                        f"blames downstream stage {cand_stage!r} for "
                                        f"failure in {bundle.error_stage!r}"
                                    ),
                                ))
                                break
        return findings


# ============================================================
# TELEMETRY
# ============================================================
@dataclass
class DiagnoserCallRecord:
    incident_id: str
    model: str
    success: bool                 # did we get a valid Diagnosis back?
    used_fallback: bool           # did we fall back to rule-based?
    json_parse_retries: int
    input_tokens: int
    output_tokens: int
    latency_ms: float
    usd_cost: float
    rf_findings: int              # number of reasoning-failure findings
    rf_codes: str                 # comma-separated codes, e.g. "RF-01,RF-04"
    top_fault_class: str
    top_remediation_id: str
    top_confidence: float
    error: str                    # empty on success


# ============================================================
# THE LLMDiagnoser (real implementation)
# ============================================================
class LLMDiagnoserReal:
    """Drop-in replacement for RuleBasedDiagnoser, backed by a real LLM.

    Usage (most common path):
        diagnoser = LLMDiagnoserReal.from_env(baseline_stats=baseline)
        # ANTHROPIC_API_KEY / OPENAI_API_KEY / OPENAI_COMPAT_* picked up

    Or fully explicit:
        diagnoser = LLMDiagnoserReal(
            client=AnthropicClient(model="claude-sonnet-4-5"),
            baseline_stats=baseline,
            telemetry_path="results/llm_calls.csv",
            fallback=RuleBasedDiagnoser(baseline_stats=baseline),
        )

    Semantics:
      - On a malformed JSON response, retry up to `max_retries` (default 2)
        with a follow-up corrective prompt; on continued failure, fall back
        to `fallback` and record `used_fallback=True`.
      - Telemetry is appended to `telemetry_path` if provided (one row per
        incident).
      - The diagnoser never raises during `diagnose()`; failures degrade
        to fallback so a 300-incident benchmark run completes even if a
        small fraction of LLM calls misbehave.
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        baseline_stats: Optional[dict] = None,
        memory_lookup=None,            # callable(StateBundle) -> list[dict] or None
        fallback: Optional[Any] = None,
        telemetry_path: Optional[str] = None,
        max_retries: int = 2,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        seed: Optional[int] = 42,
        price_overrides: Optional[dict] = None,
    ):
        self.client = client
        self.baseline_stats = baseline_stats or {}
        self.memory_lookup = memory_lookup
        self.fallback = fallback or RuleBasedDiagnoser(baseline_stats=baseline_stats)
        self.telemetry_path = telemetry_path
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.prompt_builder = PromptBuilder()
        self.rf_annotator = ReasoningFailureAnnotator()
        self.prices = dict(DEFAULT_PRICES_USD_PER_1M)
        if price_overrides:
            self.prices.update(price_overrides)
        self._incident_counter = 0

    # -----------------------------------------------------------
    # Factory: pick a client from environment variables.
    # -----------------------------------------------------------
    @classmethod
    def from_env(cls, **kwargs) -> "LLMDiagnoserReal":
        """Construct from env vars. Priority order:

          1) SHIELD_LLM_PROVIDER=anthropic | openai | openai_compat
             with SHIELD_LLM_MODEL=<model_id> (and base_url for compat).
          2) Auto-detect: ANTHROPIC_API_KEY -> Anthropic;
             else OPENAI_API_KEY -> OpenAI;
             else OPENAI_COMPAT_BASE_URL -> OpenAI-compatible.

        Proxy / gateway endpoints:
          - ANTHROPIC_BASE_URL  -> forwarded to AnthropicClient.
          - OPENAI_BASE_URL     -> forwarded to OpenAIClient.
        Both are read automatically; no extra config needed.

        Raises RuntimeError with a clear message if no client can be built.
        """
        provider = os.environ.get("SHIELD_LLM_PROVIDER")
        model = os.environ.get("SHIELD_LLM_MODEL")

        if provider == "anthropic":
            client = AnthropicClient(model=model or "claude-sonnet-4-5")
        elif provider == "openai":
            client = OpenAIClient(model=model or "gpt-5.4-mini")
        elif provider == "openai_compat":
            base_url = os.environ.get("OPENAI_COMPAT_BASE_URL")
            if not base_url:
                raise RuntimeError(
                    "SHIELD_LLM_PROVIDER=openai_compat requires OPENAI_COMPAT_BASE_URL"
                )
            client = OpenAICompatibleClient(
                model=model or "local-model",
                base_url=base_url,
                api_key=os.environ.get("OPENAI_COMPAT_API_KEY", "EMPTY"),
            )
        elif os.environ.get("ANTHROPIC_API_KEY"):
            client = AnthropicClient(model=model or "claude-sonnet-4-5")
        elif os.environ.get("OPENAI_API_KEY"):
            client = OpenAIClient(model=model or "gpt-5.4-mini")
        elif os.environ.get("OPENAI_COMPAT_BASE_URL"):
            client = OpenAICompatibleClient(
                model=model or "local-model",
                base_url=os.environ["OPENAI_COMPAT_BASE_URL"],
                api_key=os.environ.get("OPENAI_COMPAT_API_KEY", "EMPTY"),
            )
        else:
            raise RuntimeError(
                "No LLM credentials found. Set one of:\n"
                "  ANTHROPIC_API_KEY=sk-ant-...           (Claude)\n"
                "  OPENAI_API_KEY=sk-...                  (GPT-4 class)\n"
                "  OPENAI_COMPAT_BASE_URL=http://...      (vLLM/Ollama/etc.)\n"
                "Optionally also:\n"
                "  SHIELD_LLM_MODEL=<model_id>\n"
                "  ANTHROPIC_BASE_URL=https://...         (proxy / gateway)\n"
                "  OPENAI_BASE_URL=https://...            (proxy / gateway)"
            )
        return cls(client=client, **kwargs)

    # -----------------------------------------------------------
    # Main entry: diagnose a StateBundle.
    # -----------------------------------------------------------
    def diagnose(self, bundle: StateBundle) -> Diagnosis:
        self._incident_counter += 1
        incident_id = f"incident_{self._incident_counter:05d}"
        memory_hits = self.memory_lookup(bundle) if self.memory_lookup else None
        system, user = self.prompt_builder.build(
            bundle, baseline_stats=self.baseline_stats, memory_hits=memory_hits,
        )

        # ---- call + retry loop ----
        last_error = ""
        total_input_tokens = 0
        total_output_tokens = 0
        total_latency_ms = 0.0
        diagnosis: Optional[Diagnosis] = None

        attempt_user = user
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.complete_json(
                    system=system, user=attempt_user,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    seed=self.seed,
                )
                total_input_tokens += resp.input_tokens
                total_output_tokens += resp.output_tokens
                total_latency_ms += resp.latency_ms
                payload = json.loads(_strip_code_fences(resp.text))
                diagnosis = _coerce_to_diagnosis(payload, bundle)
                last_error = ""
                break
            except (json.JSONDecodeError, LLMResponseParseError) as e:
                last_error = f"{type(e).__name__}: {e}"
                # Corrective re-prompt:
                attempt_user = (
                    user
                    + "\n\n## Correction\n"
                    + "Your previous response could not be parsed: "
                    + str(e) + "\n"
                    + "Return ONLY a JSON object matching the schema. "
                    + "No prose, no code fences."
                )
            except Exception as e:
                # network error, rate limit, provider 5xx, etc.
                last_error = f"{type(e).__name__}: {e}"
                break  # don't retry on provider errors

        used_fallback = diagnosis is None
        if used_fallback:
            diagnosis = self.fallback.diagnose(bundle)

        # ---- reasoning-failure annotation ----
        rf_findings = self.rf_annotator.annotate(diagnosis, bundle)

        # ---- telemetry ----
        usd = self._compute_cost(total_input_tokens, total_output_tokens)
        top = diagnosis.top
        record = DiagnoserCallRecord(
            incident_id=incident_id,
            model=self.client.model_name,
            success=not used_fallback,
            used_fallback=used_fallback,
            json_parse_retries=max(0, attempt),
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            latency_ms=total_latency_ms,
            usd_cost=usd,
            rf_findings=len(rf_findings),
            rf_codes=",".join(sorted({f.rf_code for f in rf_findings})),
            top_fault_class=(top.fault_class if top else ""),
            top_remediation_id=(top.suggested_remediation_id or "") if top else "",
            top_confidence=(top.confidence if top else 0.0),
            error=last_error if used_fallback else "",
        )
        if self.telemetry_path:
            self._append_telemetry(record)

        # Attach findings to diagnosis for downstream code that wants them
        # (controller does not consume this; analyze.py can join on incident_id).
        diagnosis._rf_findings = rf_findings  # type: ignore[attr-defined]
        diagnosis._call_record = record       # type: ignore[attr-defined]
        return diagnosis

    # -----------------------------------------------------------
    def _compute_cost(self, in_tok: int, out_tok: int) -> float:
        model = self.client.model_name
        # try exact match, then prefix match (e.g. "gpt-4o-2024-11-20")
        key = model
        if key not in self.prices:
            for known in self.prices:
                if model.startswith(known):
                    key = known
                    break
        if key not in self.prices:
            return 0.0
        in_price, out_price = self.prices[key]
        return (in_tok / 1_000_000.0) * in_price + (out_tok / 1_000_000.0) * out_price

    def _append_telemetry(self, rec: DiagnoserCallRecord) -> None:
        path = Path(self.telemetry_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(list(dataclasses.asdict(rec).keys()))
            w.writerow([getattr(rec, k) for k in dataclasses.asdict(rec).keys()])
