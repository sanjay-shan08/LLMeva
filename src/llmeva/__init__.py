"""LLMeva: Lightweight LLM evaluation framework for hallucination, accuracy, and safety."""

from llmeva.datasets import DatasetLoadError, load_dataset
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CaseResult",
    "DatasetLoadError",
    "EvalReport",
    "EvalSummary",
    "MetricResult",
    "Pillar",
    "PillarSummary",
    "TargetResponse",
    "TestCase",
    "TokenUsage",
    "load_dataset",
]
