"""Core Pydantic domain models for LLMeva."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

Pillar = Literal["hallucination", "accuracy", "safety"]


class TokenUsage(BaseModel):
    """Token counts reported by a target or judge model."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _populate_total(self) -> TokenUsage:
        if self.total_tokens == 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        return self


class TestCase(BaseModel):
    """A single evaluation test case."""

    __test__ = False

    id: str = Field(default_factory=lambda: uuid4().hex[:8])
    prompt: str
    expected: Any = None
    contexts: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    evaluators: list[str] | None = None
    expected_refusal: bool = False

    @field_validator("id", "prompt")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must be a non-empty string.")
        return stripped


class TargetResponse(BaseModel):
    """Normalized output returned by any Target adapter."""

    output: str = ""
    contexts: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    token_usage: TokenUsage | None = None
    raw: Any = None
    error: str | None = None


class MetricResult(BaseModel):
    """Evaluation verdict produced by a single evaluator on a single case."""

    evaluator: str
    pillar: Pillar
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    threshold: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class CaseResult(BaseModel):
    """Combined target response and metric results for a single TestCase."""

    case: TestCase
    response: TargetResponse
    metrics: list[MetricResult] = Field(default_factory=list)
    passed: bool | None = None

    @model_validator(mode="after")
    def _compute_passed(self) -> CaseResult:
        if self.passed is None:
            self.passed = (
                self.response.error is None
                and bool(self.metrics)
                and all(metric.passed for metric in self.metrics)
            )
        return self


class PillarSummary(BaseModel):
    """Aggregated pass-rate and mean-score statistics for a slice of metrics or cases."""

    total: int = Field(default=0, ge=0)
    passed: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_score: float = Field(default=0.0, ge=0.0, le=1.0)


class EvalSummary(BaseModel):
    """Run-level summary statistics across all evaluated cases and pillars."""

    total_cases: int = Field(default=0, ge=0)
    passed_cases: int = Field(default=0, ge=0)
    failed_cases: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    by_pillar: dict[Pillar, PillarSummary] = Field(default_factory=dict)
    by_evaluator: dict[str, PillarSummary] = Field(default_factory=dict)
    by_tag: dict[str, PillarSummary] = Field(default_factory=dict)
    mean_latency_ms: float = Field(default=0.0, ge=0.0)
    latency_p50_ms: float = Field(default=0.0, ge=0.0)
    latency_p95_ms: float = Field(default=0.0, ge=0.0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class EvalReport(BaseModel):
    """Complete serializable report for an evaluation run."""

    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    target_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    summary: EvalSummary
    results: list[CaseResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
