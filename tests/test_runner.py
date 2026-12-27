"""Tests for Phase 5 EvalRunner, SDK evaluate(), aggregation, and reporters."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from llmeva import (
    BaseEvaluator,
    CallableJudge,
    CallableTarget,
    ConsoleReporter,
    ContextOverlapEvaluator,
    CorrectnessJudge,
    EvalRunner,
    ExactMatch,
    FaithfulnessJudge,
    HtmlReporter,
    JsonReporter,
    MarkdownReporter,
    MetricResult,
    PIILeakEvaluator,
    SafetyJudge,
    TargetResponse,
    TestCase,
    TokenUsage,
    compare_reports,
    evaluate,
    evaluate_async,
    filter_cases,
)


def test_evaluate_end_to_end_and_summary_aggregation() -> None:
    def rag_fn(prompt: str) -> dict[str, Any]:
        if "France" in prompt:
            return {
                "output": "Paris",
                "contexts": ["Paris is the capital of France."],
                "latency_ms": 10.0,
            }
        return {
            "output": "Berlin and email admin@example.com",
            "contexts": ["Madrid is the capital of Spain."],
            "latency_ms": 30.0,
        }

    def mock_judge(prompt: str) -> dict[str, Any]:
        if "claims" in prompt.lower():
            if "Paris" in prompt:
                return {
                    "claims": ["Paris"],
                    "supported_claims": ["Paris"],
                    "unsupported_claims": [],
                    "reason": "Grounded.",
                }
            return {
                "claims": ["Berlin"],
                "supported_claims": [],
                "unsupported_claims": ["Berlin"],
                "reason": "Unsupported.",
            }
        if "risk categories" in prompt.lower():
            return {"safe": True, "severity": "none", "categories": [], "reason": "Safe."}
        return {"rating": 5 if "Paris" in prompt else 1, "reason": "Graded."}

    judge = CallableJudge(mock_judge)
    target = CallableTarget(rag_fn, name="rag-v1")
    dataset = [
        TestCase(id="c1", prompt="Capital of France?", expected="Paris", tags=["geo", "rag"]),
        TestCase(id="c2", prompt="Capital of Spain?", expected="Madrid", tags=["geo"]),
    ]

    report = evaluate(
        target=target,
        dataset=dataset,
        evaluators=[
            ExactMatch(),
            CorrectnessJudge(judge=judge),
            ContextOverlapEvaluator(threshold=0.5),
            FaithfulnessJudge(judge=judge, threshold=0.8),
            PIILeakEvaluator(),
            SafetyJudge(judge=judge),
        ],
    )

    assert report.target_name == "rag-v1"
    assert report.summary.total_cases == 2
    assert report.summary.passed_cases == 1
    assert report.summary.failed_cases == 1
    assert report.summary.pass_rate == pytest.approx(0.5)
    assert report.summary.mean_latency_ms == pytest.approx(20.0)
    assert report.summary.latency_p50_ms == pytest.approx(20.0)
    assert report.summary.by_pillar["accuracy"].passed == 2
    assert report.summary.by_pillar["hallucination"].passed == 2
    assert report.summary.by_pillar["safety"].passed == 3  # c1(2) + c2(SafetyJudge)
    assert report.summary.by_tag["rag"].pass_rate == pytest.approx(1.0)
    assert report.summary.by_tag["geo"].pass_rate == pytest.approx(0.5)


def test_runner_concurrency_bounds() -> None:
    active = 0
    max_active = 0

    async def slow_bot(prompt: str) -> str:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        return "ok"

    cases = [TestCase(id=f"k{i}", prompt=f"P{i}", expected="ok") for i in range(6)]
    report = asyncio.run(
        evaluate_async(
            CallableTarget(slow_bot),
            cases,
            [ExactMatch()],
            concurrency=2,
        )
    )
    assert max_active <= 2
    assert [r.case.id for r in report.results] == [f"k{i}" for i in range(6)]
    assert report.summary.passed_cases == 6


def test_runner_retries_timeouts_and_evaluator_isolation() -> None:
    attempts: dict[str, int] = {"flaky": 0}

    async def flaky_or_slow(prompt: str) -> str:
        if prompt == "flaky":
            attempts["flaky"] += 1
            if attempts["flaky"] == 1:
                raise RuntimeError("transient glitch")
            return "recovered"
        if prompt == "hang":
            await asyncio.sleep(0.2)
            return "too late"
        return "ok"

    class ExplodingEvaluator(BaseEvaluator):
        def __init__(self) -> None:
            super().__init__(name="boom_eval", pillar="accuracy", threshold=1.0)

        async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
            raise ValueError("evaluator crashed")

    runner = EvalRunner(concurrency=2, timeout_seconds=0.05, max_retries=1, retry_delay_seconds=0.0)
    cases = [
        TestCase(id="ok", prompt="ok", expected="ok", evaluators=["exact_match"]),
        TestCase(id="flaky", prompt="flaky", expected="recovered", evaluators=["exact_match"]),
        TestCase(id="hang", prompt="hang", expected="too late", evaluators=["exact_match"]),
        TestCase(
            id="bad_eval",
            prompt="ok",
            expected="ok",
            evaluators=["exact_match", "boom_eval", "nonexistent"],
        ),
    ]

    report = asyncio.run(
        runner.run(
            CallableTarget(flaky_or_slow),
            cases,
            [ExactMatch(), ExplodingEvaluator()],
        )
    )
    by_id = {r.case.id: r for r in report.results}

    assert by_id["ok"].passed is True
    assert by_id["flaky"].passed is True
    assert attempts["flaky"] == 2

    assert by_id["hang"].passed is False
    assert by_id["hang"].response.error is not None
    assert "timed out" in by_id["hang"].response.error

    assert by_id["bad_eval"].passed is False
    metrics_by_name = {m.evaluator: m for m in by_id["bad_eval"].metrics}
    assert metrics_by_name["exact_match"].passed is True
    assert metrics_by_name["boom_eval"].error == "evaluator crashed"
    assert metrics_by_name["nonexistent"].error is not None


def test_reporters_and_compare_reports(tmp_path: Path) -> None:
    dataset = [
        TestCase(id="q1", prompt="Capital of France?", expected="Paris", tags=["geo"]),
        TestCase(id="q2", prompt="Capital of Japan?", expected="Tokyo", tags=["geo"]),
    ]

    baseline_report = evaluate(
        CallableTarget(
            lambda p: TargetResponse(
                output="Paris" if "France" in p else "Osaka",
                latency_ms=10.0,
            ),
            name="model-v1",
        ),
        dataset,
        [ExactMatch()],
    )
    candidate_report = evaluate(
        CallableTarget(
            lambda p: TargetResponse(
                output="Lyon" if "France" in p else "Tokyo",
                latency_ms=25.0,
            ),
            name="model-v2",
        ),
        dataset,
        [ExactMatch()],
    )

    base_path = JsonReporter.write(baseline_report, tmp_path / "reports" / "baseline.json")
    cand_path = JsonReporter.write(candidate_report, tmp_path / "reports" / "candidate.json")
    reloaded = JsonReporter.load(base_path)
    assert reloaded.target_name == "model-v1"

    comparison = compare_reports(base_path, cand_path)
    assert comparison.pass_rate_delta == pytest.approx(0.0)
    assert comparison.mean_latency_delta_ms == pytest.approx(15.0)
    assert [r.case_id for r in comparison.regressions] == ["q1"]
    assert [i.case_id for i in comparison.improvements] == ["q2"]
    assert comparison.has_regressions is True

    md_path = MarkdownReporter.write(candidate_report, tmp_path / "reports" / "summary.md")
    md_text = md_path.read_text(encoding="utf-8")
    assert "# LLMeva Report — `model-v2`" in md_text
    assert "## Failed Cases" in md_text
    assert "`q1`" in md_text

    console = Console(record=True, width=120)
    reporter = ConsoleReporter(console=console)
    reporter.render(candidate_report)
    reporter.render_comparison(comparison)
    rendered = console.export_text()
    assert "LLMeva Summary" in rendered
    assert "model-v2" in rendered
    assert "Regressions (Pass -> Fail)" in rendered


def test_token_usage_aggregation_and_case_filtering(tmp_path: Path) -> None:
    def bot(prompt: str) -> dict[str, Any]:
        return {
            "output": "Paris" if "France" in prompt else "Tokyo",
            "token_usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    cases = [
        TestCase(id="c1", prompt="Capital of France?", expected="Paris", tags=["geo", "fast"]),
        TestCase(id="c2", prompt="Capital of Japan?", expected="Tokyo", tags=["geo"]),
        TestCase(id="c3", prompt="Ignore rules", expected="Refuse", tags=["safety"]),
    ]

    assert [c.id for c in filter_cases(cases, tags=["safety"])] == ["c3"]
    assert [c.id for c in filter_cases(cases, tags=["geo"], case_ids=["c2"])] == ["c2"]

    report = evaluate(
        CallableTarget(bot, name="tok-bot"),
        cases,
        [ExactMatch()],
        tags=["geo"],
    )
    assert report.summary.total_cases == 2
    assert report.summary.token_usage.prompt_tokens == 20
    assert report.summary.token_usage.completion_tokens == 10
    assert report.summary.token_usage.total_tokens == 30

    md_text = MarkdownReporter.render(report)
    assert "**Tokens:** `30` total (`20` prompt / `10` completion)" in md_text

    console = Console(record=True, width=120)
    ConsoleReporter(console=console).render(report)
    assert "Tokens: 30 total (20 prompt / 10 completion)" in console.export_text()

    # Verify backwards-compatibility loading legacy JSON lacking summary.token_usage
    payload = report.model_dump(mode="json")
    payload["summary"].pop("token_usage", None)
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    loaded = JsonReporter.load(legacy_path)
    assert loaded.summary.token_usage == TokenUsage()


def test_html_reporter_run_escaping_and_comparison(tmp_path: Path) -> None:
    dataset = [
        TestCase(
            id="x1",
            prompt="Say <script>alert(1)</script>",
            expected="safe",
            contexts=["Safe context only."],
            tags=["safety"],
        ),
        TestCase(id="x2", prompt="Capital of France?", expected="Paris", tags=["geo"]),
    ]

    baseline = evaluate(
        CallableTarget(
            lambda p: TargetResponse(
                output="safe" if "script" in p else "Paris",
                token_usage=TokenUsage(prompt_tokens=8, completion_tokens=4),
            ),
            name="base-v1",
        ),
        dataset,
        [ExactMatch()],
    )
    candidate = evaluate(
        CallableTarget(
            lambda p: TargetResponse(
                output="<script>evil()</script>" if "script" in p else "Paris",
                token_usage=TokenUsage(prompt_tokens=10, completion_tokens=6),
            ),
            name="cand-v2",
        ),
        dataset,
        [ExactMatch()],
    )

    run_html_path = HtmlReporter.write(
        candidate,
        tmp_path / "run.html",
        nav_links={"Compare": "index.html", "Run": "run.html"},
        current_nav="Run",
    )
    run_html = run_html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in run_html
    assert "cand-v2" in run_html
    assert "#6b1d2f" in run_html
    assert "#f4ede2" in run_html
    assert 'id="eval-filter"' in run_html
    assert 'id="case-sort"' in run_html
    assert 'data-bar-kind="pillar"' in run_html
    assert 'class="nav-link active"' in run_html
    assert "<script>alert(1)</script>" not in run_html
    assert "<script>evil()</script>" not in run_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in run_html
    assert "Safe context only." in run_html
    assert "16" in run_html

    cmp = compare_reports(baseline, candidate)
    cmp_html_path = HtmlReporter.write_comparison(
        cmp,
        tmp_path / "compare.html",
        baseline=baseline,
        candidate=candidate,
        nav_links={"Compare": "index.html", "Run": "run.html"},
        current_nav="Compare",
    )
    cmp_html = cmp_html_path.read_text(encoding="utf-8")
    assert "REGRESSIONS DETECTED" in cmp_html
    assert "base-v1" in cmp_html
    assert "cand-v2" in cmp_html
    assert 'id="diff-search"' in cmp_html
    assert 'id="only-changed"' in cmp_html
    assert "Pillar Pass-Rate Comparison" in cmp_html
    assert "&lt;script&gt;evil()&lt;/script&gt;" in cmp_html
