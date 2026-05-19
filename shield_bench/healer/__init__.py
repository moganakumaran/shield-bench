from .observation import StateBundle, build_state_bundle
from .diagnosis import (
    RuleBasedDiagnoser, LLMDiagnoser, Diagnosis, Hypothesis,
    compute_baseline_stats,
)
from .synthesis import Remediation, synthesize, REMEDIATION_REGISTRY
from .verification import Verifier, VerifierConfig, Certificate
from .controller import (
    Controller, ControllerConfig, IncidentMemory, IncidentOutcome,
)
# Real LLM diagnoser is safe to import here — the module itself does NOT
# call any provider SDK at import time; SDK imports are deferred to client
# __init__ methods. The harness still runs end-to-end with zero credentials.
from .llm_diagnoser import (
    LLMDiagnoserReal, LLMClient,
    AnthropicClient, OpenAIClient, OpenAICompatibleClient,
    PromptBuilder, ReasoningFailureAnnotator, RFFinding,
    DiagnoserCallRecord, LLMResponse,
    TAXONOMY_CLASSES, REMEDIATION_IDS,
)

__all__ = [
    "StateBundle", "build_state_bundle",
    "RuleBasedDiagnoser", "LLMDiagnoser", "Diagnosis", "Hypothesis",
    "compute_baseline_stats",
    "Remediation", "synthesize", "REMEDIATION_REGISTRY",
    "Verifier", "VerifierConfig", "Certificate",
    "Controller", "ControllerConfig", "IncidentMemory", "IncidentOutcome",
    # llm_diagnoser
    "LLMDiagnoserReal", "LLMClient",
    "AnthropicClient", "OpenAIClient", "OpenAICompatibleClient",
    "PromptBuilder", "ReasoningFailureAnnotator", "RFFinding",
    "DiagnoserCallRecord", "LLMResponse",
    "TAXONOMY_CLASSES", "REMEDIATION_IDS",
]
