"""Base evaluator interface and shared text/context helpers."""

from __future__ import annotations

import re
import string
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel

from llmeva.judges.base import BaseJudge, JudgeError
from llmeva.models import MetricResult, Pillar, TargetResponse, TestCase

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "to", "was", "were", "will", "with", "this", "these", "those",
    }
)


def strip_markdown_fences(text: str) -> str:
    """Remove outer markdown code fences if present."""
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def normalize_text(
    text: str,
    *,
    case_sensitive: bool = False,
    strip_whitespace: bool = True,
    strip_punctuation: bool = False,
) -> str:
    """Normalize text for deterministic comparison."""
    result = text
    if not case_sensitive:
        result = result.lower()
    if strip_punctuation:
        result = result.translate(str.maketrans("", "", string.punctuation))
    if strip_whitespace:
        result = " ".join(result.split())
    return result


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = False,
    min_length: int = 1,
) -> list[str]:
    """Tokenize text into lowercase alphanumeric words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if min_length > 1:
        tokens = [t for t in tokens if len(t) >= min_length]
    return tokens


def merge_contexts(case: TestCase, response: TargetResponse) -> list[str]:
    """Combine dataset contexts and dynamically retrieved response contexts without duplicates."""
    merged: list[str] = []
    seen: set[str] = set()
    for ctx in [*case.contexts, *response.contexts]:
        cleaned = ctx.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return merged


class BaseEvaluator(ABC):
    """Abstract base class for all deterministic and judge-backed evaluators."""

    name: str
    pillar: Pillar
    threshold: float

    def __init__(
        self,
        *,
        name: str,
        pillar: Pillar,
        threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}.")
        self.name = name
        self.pillar = pillar
        self.threshold = float(threshold)

    @abstractmethod
    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        """Evaluate a TargetResponse against a TestCase and return a MetricResult."""

    def _result(
        self,
        score: float,
        *,
        passed: bool | None = None,
        reason: str = "",
        details: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> MetricResult:
        clamped = round(max(0.0, min(1.0, float(score))), 6)
        is_passed = (clamped >= self.threshold) if passed is None else passed
        return MetricResult(
            evaluator=self.name,
            pillar=self.pillar,
            score=clamped,
            passed=is_passed,
            threshold=self.threshold,
            reason=reason,
            details=details or {},
            error=error,
        )


class BaseJudgeEvaluator(BaseEvaluator):
    """Base class for LLM-as-a-judge evaluators backed by a BaseJudge."""

    judge: BaseJudge

    def __init__(
        self,
        judge: BaseJudge,
        *,
        name: str,
        pillar: Pillar,
        threshold: float,
    ) -> None:
        super().__init__(name=name, pillar=pillar, threshold=threshold)
        self.judge = judge

    async def _judge_verdict(
        self,
        prompt: str,
        *,
        schema: type[SchemaT],
        system_prompt: str | None = None,
    ) -> tuple[SchemaT | None, MetricResult | None]:
        """Invoke the judge and return either a validated verdict or a failed MetricResult."""
        try:
            verdict = await self.judge.judge_json(
                prompt,
                system_prompt=system_prompt,
                schema=schema,
            )
            return verdict, None
        except JudgeError as exc:
            return None, self._result(
                0.0,
                passed=False,
                reason=f"Judge failed: {exc}",
                error=str(exc),
            )
