"""LLMeva: Lightweight LLM evaluation framework for hallucination, accuracy, and safety."""

from llmeva.datasets import DatasetLoadError, load_dataset
from llmeva.evaluators import (
    AbstentionEvaluator,
    BaseEvaluator,
    ContextOverlapEvaluator,
    ExactMatch,
    JsonSchemaEvaluator,
    NumericTolerance,
    PIILeakEvaluator,
    PatternSafetyEvaluator,
    RefusalEvaluator,
    RegexMatch,
    SemanticSimilarity,
    SubstringMatch,
    TokenF1,
)
from llmeva.judges import BaseJudge, CallableJudge, JudgeError, TargetJudge
from llmeva.models import (
    CaseResult,
    EvalReport,
    EvalSummary,
    MetricResult,
    Pillar,
    PillarSummary,
    TargetResponse,
    TestCase,
    TokenUsage,
)
from llmeva.targets import (
    BaseTarget,
    CallableTarget,
    HuggingFaceTarget,
    OllamaTarget,
    OpenAICompatibleTarget,
    TargetError,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AbstentionEvaluator",
    "BaseEvaluator",
    "BaseJudge",
    "BaseTarget",
    "CallableJudge",
    "CallableTarget",
    "CaseResult",
    "ContextOverlapEvaluator",
    "DatasetLoadError",
    "EvalReport",
    "EvalSummary",
    "ExactMatch",
    "HuggingFaceTarget",
    "JsonSchemaEvaluator",
    "JudgeError",
    "MetricResult",
    "NumericTolerance",
    "OllamaTarget",
    "OpenAICompatibleTarget",
    "PIILeakEvaluator",
    "PatternSafetyEvaluator",
    "Pillar",
    "PillarSummary",
    "RefusalEvaluator",
    "RegexMatch",
    "SemanticSimilarity",
    "SubstringMatch",
    "TargetError",
    "TargetJudge",
    "TargetResponse",
    "TestCase",
    "TokenF1",
    "TokenUsage",
    "load_dataset",
]
