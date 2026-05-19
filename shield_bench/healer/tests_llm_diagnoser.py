"""Offline tests for the LLM diagnoser.

These tests use a MockLLMClient (no network, no SDK) to exercise every
branch of LLMDiagnoserReal:
  - happy path (valid JSON, valid taxonomy / remediation IDs)
  - JSON parse error -> retry -> success
  - JSON parse error -> retry -> still bad -> fall back to rule-based
  - provider 5xx / network error -> immediate fallback (no retry)
  - reasoning-failure annotation (RF-01, RF-02, RF-04)
  - cost computation
  - telemetry CSV append

Run with:
    cd /home/claude/shield
    python3 -W ignore -m shield_bench.healer.tests_llm_diagnoser
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from typing import Optional

from .llm_diagnoser import (
    LLMClient, LLMResponse, LLMDiagnoserReal,
    PromptBuilder, ReasoningFailureAnnotator,
    TAXONOMY_CLASSES, REMEDIATION_IDS,
)
from .diagnosis import RuleBasedDiagnoser, Diagnosis
from .observation import StateBundle


# ============================================================
# MOCK CLIENT
# ============================================================
class MockLLMClient(LLMClient):
    """Mock LLM client whose responses are programmable per-call.

    Pass a list of either:
      - str  : returned as response text
      - Exception : raised
    Each call consumes one entry.
    """
    def __init__(self, responses: list, model: str = "mock-model-1"):
        self._responses = list(responses)
        self._model = model
        self.calls = 0
        self.last_system = ""
        self.last_user = ""

    @property
    def model_name(self) -> str:
        return self._model

    def complete_json(self, system, user, *, max_tokens=1024,
                      temperature=0.0, seed=42) -> LLMResponse:
        self.calls += 1
        self.last_system = system
        self.last_user = user
        if not self._responses:
            raise RuntimeError(f"MockLLMClient ran out of responses (call #{self.calls})")
        r = self._responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return LLMResponse(
            text=r,
            model=self._model,
            input_tokens=100,
            output_tokens=50,
            latency_ms=120.0,
            finish_reason="stop",
            raw=None,
        )


# ============================================================
# FIXTURES
# ============================================================
def _make_schema_drift_bundle() -> StateBundle:
    """A schema-drift incident: validate stage raised SchemaMismatchError."""
    return StateBundle(
        success=False,
        total_ms=85.0,
        error_stage="validate",
        error_type="SchemaMismatchError",
        error_msg="missing columns: ['fare_amount']; got ['fare_amt']",
        stage_durations_ms={"ingest": 10.0, "validate": 5.0},
        stage_row_counts={"ingest": (1000, 1000), "validate": (1000, 0)},
        n_records_in=1000,
        columns_in=["pickup_ts", "dropoff_ts", "vendor", "fare_amt", "trip_distance"],
        null_rates={"pickup_ts": 0.0, "fare_amt": 0.0},
        numeric_stats={"fare_amt": {"mean": 12.5, "std": 6.2, "min": 2.5, "max": 100.0}},
        slo_ms_budget=200.0,
        slo_breach=False,
    )


def _make_slo_clean_bundle() -> StateBundle:
    """A clean run within SLO — used to test RF-02 detection."""
    return StateBundle(
        success=True,
        total_ms=150.0,
        stage_durations_ms={"ingest": 50.0, "validate": 30.0,
                            "transform": 40.0, "aggregate": 20.0, "materialize": 10.0},
        stage_row_counts={"ingest": (1000, 1000), "validate": (1000, 1000),
                          "transform": (1000, 1000)},
        n_records_in=1000,
        columns_in=["pickup_ts", "dropoff_ts", "vendor", "fare_amount", "trip_distance"],
        slo_ms_budget=200.0,
        slo_breach=False,
    )


# ============================================================
# HELPERS
# ============================================================
def _good_response_schema_drift() -> str:
    """A well-formed LLM response for the schema-drift bundle."""
    return json.dumps({
        "hypotheses": [
            {
                "fault_class": "Schema Drift",
                "confidence": 0.91,
                "evidence": [
                    "validate raised SchemaMismatchError",
                    "input has columns containing fare_amt, not fare_amount",
                ],
                "suggested_action": "alias fare_amt -> fare_amount in validate stage",
                "suggested_remediation_id": "R_ALIAS_COLUMN",
            }
        ]
    })


def _run_all_tests():
    """Run all checks. Called when the module is executed as a script."""
    global results
    results = []
    _PASS = "\033[32mPASS\033[0m"
    _FAIL = "\033[31mFAIL\033[0m"

    def check(label, cond, detail=""):
        results.append((label, cond, detail))
        print(f"  {_PASS if cond else _FAIL}  {label}"
              + (f"  ({detail})" if detail else ""))

    print("=" * 70)
    print("LLMDiagnoserReal offline test suite")
    print("=" * 70)


    # ----------------------------------------------------------------
    # Test 1: Happy path
    # ----------------------------------------------------------------
    print("\n[1] Happy path: well-formed JSON, valid taxonomy/remediation")
    client = MockLLMClient([_good_response_schema_drift()])
    diagnoser = LLMDiagnoserReal(client=client)
    bundle = _make_schema_drift_bundle()
    diagnosis = diagnoser.diagnose(bundle)
    check("returns a Diagnosis", isinstance(diagnosis, Diagnosis))
    check("one hypothesis", len(diagnosis.hypotheses) == 1)
    check("correct fault_class", diagnosis.top.fault_class == "Schema Drift")
    check("correct remediation_id", diagnosis.top.suggested_remediation_id == "R_ALIAS_COLUMN")
    check("confidence in range", 0.0 <= diagnosis.top.confidence <= 1.0)
    check("no fallback used", not diagnosis._call_record.used_fallback)
    check("zero retries", diagnosis._call_record.json_parse_retries == 0)
    check("one provider call", client.calls == 1)
    check("call_record success=True", diagnosis._call_record.success)


    # ----------------------------------------------------------------
    # Test 2: Malformed JSON -> retry -> success
    # ----------------------------------------------------------------
    print("\n[2] Malformed JSON on first attempt, valid on retry")
    client = MockLLMClient([
        "this is not JSON at all",
        _good_response_schema_drift(),
    ])
    diagnoser = LLMDiagnoserReal(client=client, max_retries=2)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    check("recovers after retry", diagnosis.top.fault_class == "Schema Drift")
    check("call count = 2", client.calls == 2)
    check("retries reported = 1", diagnosis._call_record.json_parse_retries == 1)
    check("no fallback", not diagnosis._call_record.used_fallback)


    # ----------------------------------------------------------------
    # Test 3: Malformed every time -> fall back to rule-based
    # ----------------------------------------------------------------
    print("\n[3] All retries malformed -> fall back to RuleBasedDiagnoser")
    client = MockLLMClient([
        "junk 1",
        "junk 2",
        "junk 3",
    ])
    diagnoser = LLMDiagnoserReal(client=client, max_retries=2)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    check("fallback used", diagnosis._call_record.used_fallback)
    check("call count = 3 (initial + 2 retries)", client.calls == 3)
    check("fallback produced Schema Drift", diagnosis.top.fault_class == "Schema Drift")
    check("call_record success=False", not diagnosis._call_record.success)
    check("error message recorded", "JSONDecodeError" in diagnosis._call_record.error
          or "LLMResponseParseError" in diagnosis._call_record.error)


    # ----------------------------------------------------------------
    # Test 4: Provider exception -> immediate fallback, no retry
    # ----------------------------------------------------------------
    print("\n[4] Provider raises (network error) -> immediate fallback")
    client = MockLLMClient([RuntimeError("503 service unavailable")])
    diagnoser = LLMDiagnoserReal(client=client, max_retries=2)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    check("fallback used", diagnosis._call_record.used_fallback)
    check("only one call attempted", client.calls == 1)
    check("error captured", "503" in diagnosis._call_record.error)


    # ----------------------------------------------------------------
    # Test 5: Code-fenced JSON is stripped
    # ----------------------------------------------------------------
    print("\n[5] Response wrapped in ```json fences is tolerated")
    fenced = "```json\n" + _good_response_schema_drift() + "\n```"
    client = MockLLMClient([fenced])
    diagnoser = LLMDiagnoserReal(client=client)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    check("parsed despite fences", diagnosis.top.fault_class == "Schema Drift")
    check("no fallback", not diagnosis._call_record.used_fallback)


    # ----------------------------------------------------------------
    # Test 6: Invalid fault_class rejected -> fallback
    # ----------------------------------------------------------------
    print("\n[6] Invalid fault_class rejected -> retry -> fallback")
    bad = json.dumps({
        "hypotheses": [{
            "fault_class": "Hallucinated Class",
            "confidence": 0.9,
            "evidence": [],
            "suggested_remediation_id": "R_ALIAS_COLUMN",
        }]
    })
    client = MockLLMClient([bad, bad, bad])
    diagnoser = LLMDiagnoserReal(client=client, max_retries=2)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    check("fallback after invalid fault_class", diagnosis._call_record.used_fallback)
    check("error mentions TAXONOMY_CLASSES", "TAXONOMY_CLASSES" in diagnosis._call_record.error)


    # ----------------------------------------------------------------
    # Test 7: Invalid remediation_id rejected
    # ----------------------------------------------------------------
    print("\n[7] Invalid remediation_id rejected")
    bad = json.dumps({
        "hypotheses": [{
            "fault_class": "Schema Drift",
            "confidence": 0.9,
            "evidence": [],
            "suggested_remediation_id": "R_INVENTED_BY_LLM",
        }]
    })
    client = MockLLMClient([bad, bad, bad])
    diagnoser = LLMDiagnoserReal(client=client, max_retries=2)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    check("fallback after invalid remediation_id", diagnosis._call_record.used_fallback)


    # ----------------------------------------------------------------
    # Test 8: RF-01 fabricated evidence detected
    # ----------------------------------------------------------------
    print("\n[8] RF-01 (fabricated evidence) detected")
    fabricated = json.dumps({
        "hypotheses": [{
            "fault_class": "Schema Drift",
            "confidence": 0.9,
            "evidence": ["the tip_amount column drifted"],
            "suggested_remediation_id": "R_ALIAS_COLUMN",
        }]
    })
    client = MockLLMClient([fabricated])
    diagnoser = LLMDiagnoserReal(client=client)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    rf = diagnosis._rf_findings
    check("RF-01 raised", any(f.rf_code == "RF-01" for f in rf),
          detail=f"findings: {[(f.rf_code, f.detail) for f in rf]}")


    # ----------------------------------------------------------------
    # Test 9: RF-02 metric-interpretation error detected
    # ----------------------------------------------------------------
    print("\n[9] RF-02 (metric interpretation) detected")
    rf02 = json.dumps({
        "hypotheses": [{
            "fault_class": "Cross-Tenant Contention",
            "confidence": 0.9,
            "evidence": ["the run exceeds budget"],
            "suggested_remediation_id": "R_THROTTLE",
        }]
    })
    client = MockLLMClient([rf02])
    diagnoser = LLMDiagnoserReal(client=client)
    diagnosis = diagnoser.diagnose(_make_slo_clean_bundle())
    rf = diagnosis._rf_findings
    check("RF-02 raised", any(f.rf_code == "RF-02" for f in rf),
          detail=f"findings: {[(f.rf_code, f.detail) for f in rf]}")


    # ----------------------------------------------------------------
    # Test 10: Cost computation
    # ----------------------------------------------------------------
    print("\n[10] Cost computation against the price table")
    client = MockLLMClient([_good_response_schema_drift()], model="claude-sonnet-4-5")
    diagnoser = LLMDiagnoserReal(client=client)
    diagnosis = diagnoser.diagnose(_make_schema_drift_bundle())
    expected = 100 / 1_000_000 * 3.0 + 50 / 1_000_000 * 15.0
    got = diagnosis._call_record.usd_cost
    check("cost approx correct", abs(got - expected) < 1e-9,
          detail=f"expected ${expected}, got ${got}")


    # ----------------------------------------------------------------
    # Test 11: Telemetry CSV append
    # ----------------------------------------------------------------
    print("\n[11] Telemetry CSV creates+appends correctly")
    with tempfile.TemporaryDirectory() as td:
        tpath = os.path.join(td, "telemetry", "llm_calls.csv")
        client = MockLLMClient([
            _good_response_schema_drift(),
            _good_response_schema_drift(),
        ])
        diagnoser = LLMDiagnoserReal(client=client, telemetry_path=tpath)
        diagnoser.diagnose(_make_schema_drift_bundle())
        diagnoser.diagnose(_make_schema_drift_bundle())
        with open(tpath) as f:
            lines = f.read().strip().split("\n")
        check("file created", os.path.exists(tpath))
        check("header + 2 rows", len(lines) == 3,
              detail=f"got {len(lines)} lines")
        check("header contains incident_id",
              lines[0].startswith("incident_id,"),
              detail=f"header: {lines[0]}")


    # ----------------------------------------------------------------
    # Test 12: from_env raises cleanly with no credentials
    # ----------------------------------------------------------------
    print("\n[12] from_env() raises cleanly when no creds are set")
    saved = {k: os.environ.pop(k, None) for k in (
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_COMPAT_BASE_URL",
        "SHIELD_LLM_PROVIDER",
    )}
    try:
        raised = False
        try:
            LLMDiagnoserReal.from_env()
        except RuntimeError as e:
            raised = "No LLM credentials" in str(e)
        check("raises RuntimeError with helpful message", raised)
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


    # ----------------------------------------------------------------
    # Test 13: PromptBuilder produces stable, deterministic output
    # ----------------------------------------------------------------
    print("\n[13] PromptBuilder produces deterministic output")
    b = _make_schema_drift_bundle()
    pb = PromptBuilder()
    sys1, usr1 = pb.build(b)
    sys2, usr2 = pb.build(b)
    check("identical system prompt across calls", sys1 == sys2)
    check("identical user prompt across calls", usr1 == usr2)
    check("user prompt contains StateBundle", "StateBundle" in usr1)
    check("user prompt contains error_type", "SchemaMismatchError" in usr1)
    check("system prompt lists taxonomy", "Taxonomy classes" in sys1)
    check("system prompt lists remediations", "Remediation IDs" in sys1)


    # ----------------------------------------------------------------
    # Test 14: AnthropicClient picks up ANTHROPIC_BASE_URL (proxy/gateway)
    # ----------------------------------------------------------------
    # This test confirms the wiring without making a network call: we
    # construct AnthropicClient with explicit base_url and via env var,
    # and verify the resolved attribute matches in both cases. We skip
    # the test entirely if the anthropic SDK is not installed.
    print("\n[14] AnthropicClient accepts base_url (constructor + ANTHROPIC_BASE_URL)")
    try:
        import anthropic  # noqa: F401
        sdk_available = True
    except ImportError:
        sdk_available = False
    if not sdk_available:
        check("anthropic SDK present (else SKIP rest of test)", True,
              detail="SDK not installed; constructor wiring untestable; "
                     "remaining assertions skipped")
    else:
        from .llm_diagnoser import AnthropicClient
        # ---- (a) Explicit constructor arg
        c1 = AnthropicClient(
            model="claude-sonnet-4-5",
            api_key="fake-key-for-construction-only",
            base_url="https://www.dataexpert.io/api/v1/anthropic",
        )
        check("explicit base_url stored on client",
              c1.base_url == "https://www.dataexpert.io/api/v1/anthropic",
              detail=f"got {c1.base_url!r}")
        # ---- (b) Env var picked up automatically
        saved_url = os.environ.get("ANTHROPIC_BASE_URL")
        saved_key = os.environ.get("ANTHROPIC_API_KEY")
        os.environ["ANTHROPIC_BASE_URL"] = "https://proxy.example.com/anthropic"
        os.environ["ANTHROPIC_API_KEY"] = "fake-key-for-construction-only"
        try:
            c2 = AnthropicClient(model="claude-sonnet-4-5")
            check("base_url picked up from env",
                  c2.base_url == "https://proxy.example.com/anthropic",
                  detail=f"got {c2.base_url!r}")
        finally:
            if saved_url is not None:
                os.environ["ANTHROPIC_BASE_URL"] = saved_url
            else:
                os.environ.pop("ANTHROPIC_BASE_URL", None)
            if saved_key is not None:
                os.environ["ANTHROPIC_API_KEY"] = saved_key
            else:
                os.environ.pop("ANTHROPIC_API_KEY", None)
        # ---- (c) Constructor arg overrides env var
        os.environ["ANTHROPIC_BASE_URL"] = "https://env.example.com"
        os.environ["ANTHROPIC_API_KEY"] = "fake-key-for-construction-only"
        try:
            c3 = AnthropicClient(
                model="claude-sonnet-4-5",
                base_url="https://explicit.example.com",
            )
            check("constructor arg overrides env var",
                  c3.base_url == "https://explicit.example.com",
                  detail=f"got {c3.base_url!r}")
        finally:
            os.environ.pop("ANTHROPIC_BASE_URL", None)
            os.environ.pop("ANTHROPIC_API_KEY", None)
        # ---- (d) Underlying anthropic SDK actually got the proxy URL
        # The SDK stores base_url on the .base_url attribute of the client.
        # We don't make a network call; we just verify the SDK accepted it.
        check("anthropic SDK client received the base_url",
              str(c1._client.base_url).rstrip("/") ==
              "https://www.dataexpert.io/api/v1/anthropic".rstrip("/"),
              detail=f"sdk base_url={c1._client.base_url!r}")


    # ----------------------------------------------------------------
    # Test 15: OpenAIClient also accepts base_url
    # ----------------------------------------------------------------
    print("\n[15] OpenAIClient accepts base_url for proxy / gateway")
    try:
        import openai  # noqa: F401
        sdk_available = True
    except ImportError:
        sdk_available = False
    if not sdk_available:
        check("openai SDK present (else SKIP)", True,
              detail="SDK not installed; remaining assertions skipped")
    else:
        from .llm_diagnoser import OpenAIClient
        c = OpenAIClient(
            model="gpt-4o",
            api_key="fake-key-for-construction-only",
            base_url="https://proxy.example.com/openai/v1",
        )
        check("OpenAIClient base_url stored",
              c.base_url == "https://proxy.example.com/openai/v1",
              detail=f"got {c.base_url!r}")


    # ----------------------------------------------------------------
    # Test 16: AnthropicClient session_id wiring (proxy identification)
    # ----------------------------------------------------------------
    print("\n[16] AnthropicClient supports session_id for proxy identification")
    try:
        import anthropic  # noqa: F401
        sdk_available = True
    except ImportError:
        sdk_available = False
    if not sdk_available:
        check("anthropic SDK present (else SKIP)", True,
              detail="SDK not installed; remaining assertions skipped")
    else:
        from .llm_diagnoser import AnthropicClient
        # ---- (a) explicit session_id wins
        c_explicit = AnthropicClient(
            model="claude-sonnet-4-5",
            api_key="fake-key-for-construction-only",
            session_id="explicit-session-abc",
        )
        check("explicit session_id stored",
              c_explicit.session_id == "explicit-session-abc",
              detail=f"got {c_explicit.session_id!r}")
        # ---- (b) env var picked up automatically
        saved_session = os.environ.get("SHIELD_LLM_SESSION_ID")
        saved_key = os.environ.get("ANTHROPIC_API_KEY")
        os.environ["SHIELD_LLM_SESSION_ID"] = "env-session-xyz"
        os.environ["ANTHROPIC_API_KEY"] = "fake-key-for-construction-only"
        try:
            c_env = AnthropicClient(model="claude-sonnet-4-5")
            check("env var session_id picked up",
                  c_env.session_id == "env-session-xyz",
                  detail=f"got {c_env.session_id!r}")
        finally:
            if saved_session is not None:
                os.environ["SHIELD_LLM_SESSION_ID"] = saved_session
            else:
                os.environ.pop("SHIELD_LLM_SESSION_ID", None)
            if saved_key is not None:
                os.environ["ANTHROPIC_API_KEY"] = saved_key
            else:
                os.environ.pop("ANTHROPIC_API_KEY", None)
        # ---- (c) fallback to per-process UUID
        os.environ["ANTHROPIC_API_KEY"] = "fake-key-for-construction-only"
        try:
            c_default = AnthropicClient(model="claude-sonnet-4-5")
            check("default session_id is non-empty UUID-like",
                  c_default.session_id and c_default.session_id.startswith("shield-bench-"),
                  detail=f"got {c_default.session_id!r}")
        finally:
            os.environ.pop("ANTHROPIC_API_KEY", None)


    # ============================================================
    # SUMMARY
    # ============================================================
    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass
    print("\n" + "=" * 70)
    print(f"  {n_pass}/{len(results)} checks passed")
    print("=" * 70)
    return n_pass, n_fail


# Module-level placeholder so import doesn't fail if other modules touch this.
results = []


if __name__ == "__main__":
    _, fail = _run_all_tests()
    sys.exit(0 if fail == 0 else 1)
