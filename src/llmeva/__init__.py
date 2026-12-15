"""LLMeva: Lightweight LLM evaluation framework for hallucination, accuracy, and safety."""

from llmeva.datasets import DatasetLoadError, load_dataset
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
    "BaseJudge",
    "BaseTarget",
    "CallableJudge",
    "CallableTarget",
    "CaseResult",
    "DatasetLoadError",
    "EvalReport",
    "EvalSummary",
    "HuggingFaceTarget",
    "JudgeError",
    "MetricResult",
    "OllamaTarget",
    "OpenAICompatibleTarget",
    "Pillar",
    "PillarSummary",
    "TargetError",
    "TargetJudge",
    "TargetResponse",
    "TestCase",
    "TokenUsage",
    "load_dataset",
]
