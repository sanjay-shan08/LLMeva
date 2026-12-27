"""Async evaluation runner, aggregation engine, and SDK entry points."""

from __future__ import annotations

import asyncio
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llmeva.datasets.loader import load_dataset
from llmeva.evaluators.base import BaseEvaluator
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
from llmeva.targets.base import BaseTarget, TargetError


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a pre-sorted list of floats."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)

    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[low], 3)
    weight = rank - low
    interpolated = sorted_values[low] + weight * (sorted_values[high] - sorted_values[low])
    return round(interpolated, 3)


def _summarize_metrics(metrics: list[MetricResult]) -> PillarSummary:
    if not metrics:
        return PillarSummary()
    total = len(metrics)
    passed = sum(1 for m in metrics if m.passed)
    mean_score = sum(m.score for m in metrics) / total
    return PillarSummary(
        total=total,
        passed=passed,
        pass_rate=round(passed / total, 6),
        mean_score=round(mean_score, 6),
    )


def build_summary(results: list[CaseResult]) -> EvalSummary:
    """Aggregate case and metric results into an EvalSummary."""
    total_cases = len(results)
    if total_cases == 0:
        return EvalSummary()

    passed_cases = sum(1 for r in results if r.passed)
    failed_cases = total_cases - passed_cases

    by_pillar_buckets: dict[Pillar, list[MetricResult]] = defaultdict(list)
    by_eval_buckets: dict[str, list[MetricResult]] = defaultdict(list)
    by_tag_cases: dict[str, list[CaseResult]] = defaultdict(list)

    for case_res in results:
        for metric in case_res.metrics:
            by_pillar_buckets[metric.pillar].append(metric)
            by_eval_buckets[metric.evaluator].append(metric)
        for tag in case_res.case.tags:
            by_tag_cases[tag].append(case_res)

    by_pillar = {
        pillar: _summarize_metrics(items)
        for pillar, items in by_pillar_buckets.items()
    }
    by_evaluator = {
        name: _summarize_metrics(items)
        for name, items in by_eval_buckets.items()
    }

    by_tag: dict[str, PillarSummary] = {}
    for tag, tagged_cases in by_tag_cases.items():
        tag_total = len(tagged_cases)
        tag_passed = sum(1 for c in tagged_cases if c.passed)
        case_means = [
            (sum(m.score for m in c.metrics) / len(c.metrics)) if c.metrics else 0.0
            for c in tagged_cases
        ]
        by_tag[tag] = PillarSummary(
            total=tag_total,
            passed=tag_passed,
            pass_rate=round(tag_passed / tag_total, 6),
            mean_score=round(sum(case_means) / tag_total, 6),
        )

    latencies = sorted(r.response.latency_ms for r in results)
    mean_latency = round(sum(latencies) / len(latencies), 3)

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    for case_res in results:
        usage = case_res.response.token_usage
        if usage is not None:
            prompt_tokens += usage.prompt_tokens
            completion_tokens += usage.completion_tokens
            total_tokens += usage.total_tokens

    return EvalSummary(
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=round(passed_cases / total_cases, 6),
        by_pillar=by_pillar,
        by_evaluator=by_evaluator,
        by_tag=by_tag,
        mean_latency_ms=mean_latency,
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        token_usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


def filter_cases(
    cases: Sequence[TestCase],
    *,
    tags: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
) -> list[TestCase]:
    """Filter test cases by optional tag and/or case ID allowlists."""
    filtered = list(cases)
    if case_ids:
        id_set = set(case_ids)
        filtered = [case for case in filtered if case.id in id_set]
    if tags:
        tag_set = set(tags)
        filtered = [case for case in filtered if any(t in tag_set for t in case.tags)]
    return filtered


class EvalRunner:
    """Execute evaluation suites concurrently with retries, timeouts, and fault isolation."""

    def __init__(
        self,
        *,
        concurrency: int = 5,
        timeout_seconds: float | None = 60.0,
        max_retries: int = 1,
        retry_delay_seconds: float = 0.25,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0 when provided.")

        self.concurrency = concurrency
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds

    async def _invoke_target_with_retries(
        self,
        target: BaseTarget,
        case: TestCase,
    ) -> TargetResponse:
        start = time.perf_counter()
        last_error: str | None = None

        for attempt in range(self.max_retries + 1):
            try:
                coro = target.generate(
                    case.prompt,
                    metadata=case.metadata,
                    case=case,
                )
                if self.timeout_seconds is not None:
                    response = await asyncio.wait_for(coro, timeout=self.timeout_seconds)
                else:
                    response = await coro

                if response.error is None:
                    return response
                last_error = response.error
            except asyncio.TimeoutError:
                last_error = f"Target timed out after {self.timeout_seconds}s."
            except TargetError as exc:
                last_error = str(exc)
            except Exception as exc:  # noqa: BLE001 — isolate unexpected target failures per case
                last_error = f"Unexpected target error ({type(exc).__name__}): {exc}"

            if attempt < self.max_retries and self.retry_delay_seconds > 0:
                await asyncio.sleep(self.retry_delay_seconds * (2**attempt))

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return TargetResponse(
            output="",
            latency_ms=elapsed_ms,
            error=last_error or "Unknown target failure.",
        )

    @staticmethod
    async def _run_single_evaluator(
        evaluator: BaseEvaluator,
        case: TestCase,
        response: TargetResponse,
    ) -> MetricResult:
        try:
            return await evaluator.evaluate(case, response)
        except Exception as exc:  # noqa: BLE001 — isolate unexpected evaluator failures per metric
            return MetricResult(
                evaluator=evaluator.name,
                pillar=evaluator.pillar,
                score=0.0,
                passed=False,
                threshold=evaluator.threshold,
                reason=f"Evaluator raised {type(exc).__name__}: {exc}",
                error=str(exc),
            )

    @staticmethod
    def _select_evaluators(
        case: TestCase,
        evaluators: Sequence[BaseEvaluator],
        by_name: dict[str, BaseEvaluator],
    ) -> tuple[list[BaseEvaluator], list[MetricResult]]:
        if case.evaluators is None:
            return list(evaluators), []

        selected: list[BaseEvaluator] = []
        missing_results: list[MetricResult] = []
        for req_name in case.evaluators:
            ev = by_name.get(req_name)
            if ev is not None:
                selected.append(ev)
            else:
                missing_results.append(
                    MetricResult(
                        evaluator=req_name,
                        pillar="accuracy",
                        score=0.0,
                        passed=False,
                        threshold=1.0,
                        reason=f"Requested evaluator {req_name!r} was not configured.",
                        error=f"Unknown evaluator {req_name!r}.",
                    )
                )
        return selected, missing_results

    async def _evaluate_case(
        self,
        semaphore: asyncio.Semaphore,
        target: BaseTarget,
        case: TestCase,
        evaluators: Sequence[BaseEvaluator],
        by_name: dict[str, BaseEvaluator],
    ) -> CaseResult:
        selected, pre_errors = self._select_evaluators(case, evaluators, by_name)

        async with semaphore:
            response = await self._invoke_target_with_retries(target, case)

        if response.error is not None:
            metrics = [
                MetricResult(
                    evaluator=ev.name,
                    pillar=ev.pillar,
                    score=0.0,
                    passed=False,
                    threshold=ev.threshold,
                    reason="Skipped due to target error.",
                    error=response.error,
                )
                for ev in selected
            ]
            metrics.extend(pre_errors)
            return CaseResult(case=case, response=response, metrics=metrics, passed=False)

        metric_results = list(
            await asyncio.gather(
                *(self._run_single_evaluator(ev, case, response) for ev in selected)
            )
        )
        metric_results.extend(pre_errors)
        return CaseResult(case=case, response=response, metrics=metric_results)

    async def run(
        self,
        target: BaseTarget,
        dataset: str | Path | Sequence[TestCase | dict[str, Any]],
        evaluators: Sequence[BaseEvaluator],
        *,
        tags: Sequence[str] | None = None,
        case_ids: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EvalReport:
        """Run all evaluators against the dataset and target and return an EvalReport."""
        cases = filter_cases(load_dataset(dataset), tags=tags, case_ids=case_ids)
        if not evaluators:
            raise ValueError("At least one evaluator must be provided.")

        by_name = {ev.name: ev for ev in evaluators}
        semaphore = asyncio.Semaphore(self.concurrency)

        results = list(
            await asyncio.gather(
                *(
                    self._evaluate_case(semaphore, target, case, evaluators, by_name)
                    for case in cases
                )
            )
        )
        summary = build_summary(results)
        return EvalReport(
            target_name=target.name,
            summary=summary,
            results=results,
            metadata=metadata or {},
        )


async def evaluate_async(
    target: BaseTarget,
    dataset: str | Path | Sequence[TestCase | dict[str, Any]],
    evaluators: Sequence[BaseEvaluator],
    *,
    concurrency: int = 5,
    timeout_seconds: float | None = 60.0,
    max_retries: int = 1,
    retry_delay_seconds: float = 0.25,
    tags: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalReport:
    """Async convenience entry point for running an evaluation suite."""
    runner = EvalRunner(
        concurrency=concurrency,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_delay_seconds=retry_delay_seconds,
    )
    return await runner.run(
        target,
        dataset,
        evaluators,
        tags=tags,
        case_ids=case_ids,
        metadata=metadata,
    )


def evaluate(
    target: BaseTarget,
    dataset: str | Path | Sequence[TestCase | dict[str, Any]],
    evaluators: Sequence[BaseEvaluator],
    *,
    concurrency: int = 5,
    timeout_seconds: float | None = 60.0,
    max_retries: int = 1,
    retry_delay_seconds: float = 0.25,
    tags: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalReport:
    """Synchronous convenience entry point for running an evaluation suite."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            evaluate_async(
                target,
                dataset,
                evaluators,
                concurrency=concurrency,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                retry_delay_seconds=retry_delay_seconds,
                tags=tags,
                case_ids=case_ids,
                metadata=metadata,
            )
        )
    raise RuntimeError(
        "evaluate() cannot be called inside an active event loop; await evaluate_async() instead."
    )
