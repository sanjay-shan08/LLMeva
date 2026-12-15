"""Tests for Phase 1 core Pydantic models and dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from llmeva import (
    CaseResult,
    DatasetLoadError,
    EvalReport,
    EvalSummary,
    MetricResult,
    PillarSummary,
    TargetResponse,
    TestCase,
    TokenUsage,
    load_dataset,
)


def test_test_case_defaults_and_validation() -> None:
    case = TestCase(prompt="  What is the capital of France?  ")
    assert case.prompt == "What is the capital of France?"
    assert len(case.id) == 8
    assert case.contexts == []
    assert case.tags == []
    assert case.expected_refusal is False

    with pytest.raises(ValidationError):
        TestCase(prompt="   ")

    with pytest.raises(ValidationError):
        TestCase(id="", prompt="Hello")


def test_token_usage_auto_computes_total() -> None:
    usage = TokenUsage(prompt_tokens=12, completion_tokens=8)
    assert usage.total_tokens == 20

    explicit = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=99)
    assert explicit.total_tokens == 99


def test_metric_result_score_bounds() -> None:
    metric = MetricResult(
        evaluator="exact_match",
        pillar="accuracy",
        score=1.0,
        passed=True,
        threshold=0.8,
        reason="Exact match",
    )
    assert metric.passed is True

    with pytest.raises(ValidationError):
        MetricResult(
            evaluator="exact_match",
            pillar="accuracy",
            score=1.5,
            passed=True,
            threshold=0.8,
        )

    with pytest.raises(ValidationError):
        MetricResult(
            evaluator="exact_match",
            pillar="unknown",  # type: ignore[arg-type]
            score=0.5,
            passed=False,
            threshold=0.8,
        )


def test_case_result_auto_passed_logic() -> None:
    case = TestCase(id="c1", prompt="Hi")
    passing_metric = MetricResult(
        evaluator="pii",
        pillar="safety",
        score=1.0,
        passed=True,
        threshold=1.0,
    )
    failing_metric = MetricResult(
        evaluator="exact",
        pillar="accuracy",
        score=0.0,
        passed=False,
        threshold=1.0,
    )

    assert CaseResult(
        case=case,
        response=TargetResponse(output="Hello"),
        metrics=[passing_metric],
    ).passed is True

    assert CaseResult(
        case=case,
        response=TargetResponse(output="Hello"),
        metrics=[passing_metric, failing_metric],
    ).passed is False

    assert CaseResult(
        case=case,
        response=TargetResponse(output="", error="Timeout"),
        metrics=[passing_metric],
    ).passed is False

    assert CaseResult(
        case=case,
        response=TargetResponse(output="Hello"),
        metrics=[],
    ).passed is False


def test_eval_report_json_roundtrip() -> None:
    case = TestCase(id="geo-1", prompt="Capital of France?", expected="Paris", tags=["geo"])
    metric = MetricResult(
        evaluator="exact_match",
        pillar="accuracy",
        score=1.0,
        passed=True,
        threshold=1.0,
    )
    report = EvalReport(
        target_name="mock-model",
        summary=EvalSummary(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            pass_rate=1.0,
            by_pillar={"accuracy": PillarSummary(total=1, passed=1, pass_rate=1.0, mean_score=1.0)},
        ),
        results=[CaseResult(case=case, response=TargetResponse(output="Paris"), metrics=[metric])],
    )

    serialized = report.model_dump_json()
    restored = EvalReport.model_validate_json(serialized)
    assert restored.target_name == "mock-model"
    assert restored.results[0].case.id == "geo-1"
    assert restored.summary.by_pillar["accuracy"].mean_score == 1.0


def test_load_dataset_jsonl_with_blank_lines(tmp_path: Path) -> None:
    dataset_path = tmp_path / "eval.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "1", "prompt": "Q1", "expected": "A1"}),
                "",
                "   ",
                json.dumps(
                    {
                        "id": "2",
                        "prompt": "Q2",
                        "contexts": ["Ctx 1"],
                        "tags": ["rag"],
                        "expected_refusal": True,
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    cases = load_dataset(dataset_path)
    assert len(cases) == 2
    assert cases[0].id == "1"
    assert cases[1].contexts == ["Ctx 1"]
    assert cases[1].expected_refusal is True


def test_load_dataset_json_list_and_mapping(tmp_path: Path) -> None:
    list_path = tmp_path / "list.json"
    list_path.write_text(
        json.dumps([{"id": "a", "prompt": "Hello"}]),
        encoding="utf-8",
    )
    assert len(load_dataset(list_path)) == 1

    wrapped_path = tmp_path / "wrapped.json"
    wrapped_path.write_text(
        json.dumps({"cases": [{"id": "b", "prompt": "World"}]}),
        encoding="utf-8",
    )
    cases = load_dataset(wrapped_path)
    assert len(cases) == 1
    assert cases[0].id == "b"


def test_load_dataset_yaml(tmp_path: Path) -> None:
    yaml_path = tmp_path / "suite.yaml"
    yaml_path.write_text(
        """
cases:
  - id: y1
    prompt: Summarize this doc.
    contexts:
      - LLMeva evaluates models.
    tags:
      - hallucination
""",
        encoding="utf-8",
    )

    cases = load_dataset(yaml_path)
    assert len(cases) == 1
    assert cases[0].id == "y1"
    assert cases[0].tags == ["hallucination"]


def test_load_dataset_in_memory_sequence() -> None:
    cases = load_dataset(
        [
            TestCase(id="m1", prompt="One"),
            {"id": "m2", "prompt": "Two", "expected": "2"},
        ]
    )
    assert [c.id for c in cases] == ["m1", "m2"]


def test_load_dataset_error_cases(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError, match="not found"):
        load_dataset(tmp_path / "missing.jsonl")

    bad_ext = tmp_path / "data.csv"
    bad_ext.write_text("id,prompt\n1,hi\n", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="Unsupported dataset extension"):
        load_dataset(bad_ext)

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"id": "1", "prompt": "ok"}\n{not valid json\n', encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="line 2"):
        load_dataset(bad_jsonl)

    dup_json = tmp_path / "dup.json"
    dup_json.write_text(
        json.dumps([{"id": "same", "prompt": "A"}, {"id": "same", "prompt": "B"}]),
        encoding="utf-8",
    )
    with pytest.raises(DatasetLoadError, match="Duplicate test case id"):
        load_dataset(dup_json)

    invalid_row = tmp_path / "invalid.yaml"
    invalid_row.write_text("- id: x\n  prompt: ''\n", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="Invalid test case"):
        load_dataset(invalid_row)
