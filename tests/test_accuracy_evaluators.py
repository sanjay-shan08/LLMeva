"""Tests for Phase 3 deterministic and statistical Accuracy evaluators."""

from __future__ import annotations

import asyncio
import sys

import pytest

from llmeva import (
    CallableJudge,
    CorrectnessJudge,
    ExactMatch,
    JsonSchemaEvaluator,
    NumericTolerance,
    RegexMatch,
    SemanticSimilarity,
    SubstringMatch,
    TargetResponse,
    TestCase,
    TokenF1,
)


def test_exact_match_variants_and_missing_expected() -> None:
    ev = ExactMatch(strip_punctuation=True)
    case = TestCase(id="a1", prompt="Capital?", expected="Paris.")
    res_ok = asyncio.run(ev.evaluate(case, TargetResponse(output="  paris  ")))
    assert res_ok.passed is True
    assert res_ok.score == 1.0

    case_multi = TestCase(id="a2", prompt="Yes/No?", expected=["Yes", "Correct"])
    res_multi = asyncio.run(ev.evaluate(case_multi, TargetResponse(output="correct")))
    assert res_multi.passed is True

    case_missing = TestCase(id="a3", prompt="No expected")
    res_missing = asyncio.run(ev.evaluate(case_missing, TargetResponse(output="anything")))
    assert res_missing.passed is False
    assert res_missing.error is not None


def test_substring_match_single_and_all() -> None:
    ev_any = SubstringMatch()
    case = TestCase(id="s1", prompt="List colors", expected=["red", "blue"])
    assert asyncio.run(ev_any.evaluate(case, TargetResponse(output="I like Blue."))).passed is True

    ev_all = SubstringMatch(match_all=True, threshold=1.0)
    res_partial = asyncio.run(ev_all.evaluate(case, TargetResponse(output="Only RED here.")))
    assert res_partial.score == pytest.approx(0.5)
    assert res_partial.passed is False


def test_regex_match_and_invalid_regex() -> None:
    ev = RegexMatch(r"Order #\d{4}")
    case = TestCase(id="r1", prompt="Order?")
    assert asyncio.run(ev.evaluate(case, TargetResponse(output="Confirmed Order #1234."))).passed is True
    assert asyncio.run(ev.evaluate(case, TargetResponse(output="Confirmed Order #12."))).passed is False

    bad_ev = RegexMatch(r"[unclosed")
    bad_res = asyncio.run(bad_ev.evaluate(case, TargetResponse(output="abc")))
    assert bad_res.passed is False
    assert bad_res.error is not None


def test_json_schema_evaluator() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["answer", "confidence"],
    }
    ev = JsonSchemaEvaluator(schema=schema)
    case = TestCase(id="j1", prompt="Return JSON")

    valid_fenced = '```json\n{"answer": "Paris", "confidence": 0.95}\n```'
    assert asyncio.run(ev.evaluate(case, TargetResponse(output=valid_fenced))).passed is True

    wrong_type = '{"answer": "Paris", "confidence": "high"}'
    res_bad_schema = asyncio.run(ev.evaluate(case, TargetResponse(output=wrong_type)))
    assert res_bad_schema.passed is False
    assert "validation failed" in res_bad_schema.reason

    not_json = "Sure, the answer is Paris."
    res_not_json = asyncio.run(ev.evaluate(case, TargetResponse(output=not_json)))
    assert res_not_json.passed is False
    assert "not valid JSON" in res_not_json.reason


def test_numeric_tolerance() -> None:
    ev = NumericTolerance(abs_tol=0.05)
    case = TestCase(id="n1", prompt="Compute", expected="1,250.5")

    res_ok = asyncio.run(ev.evaluate(case, TargetResponse(output="Step 1: 100. Final: 1,250.52")))
    assert res_ok.passed is True

    res_fail = asyncio.run(ev.evaluate(case, TargetResponse(output="Final: 1,251.0")))
    assert res_fail.passed is False

    res_none = asyncio.run(ev.evaluate(case, TargetResponse(output="No digits here.")))
    assert res_none.passed is False


def test_token_f1() -> None:
    ev = TokenF1(threshold=0.7)
    case = TestCase(id="f1", prompt="Q", expected="Paris is the capital of France")

    exact = asyncio.run(ev.evaluate(case, TargetResponse(output="Paris is the capital of France!")))
    assert exact.score == 1.0
    assert exact.passed is True

    partial = asyncio.run(ev.evaluate(case, TargetResponse(output="Paris is capital")))
    assert 0.5 < partial.score < 1.0

    empty = asyncio.run(ev.evaluate(case, TargetResponse(output="")))
    assert empty.score == 0.0
    assert empty.passed is False


def test_semantic_similarity_with_mock_embedder_and_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mock_embed(texts: list[str]) -> list[list[float]]:
        mapping = {
            "A canine ran fast.": [1.0, 0.0],
            "The dog sprinted quickly.": [0.9, 0.1],
            "Unrelated topic.": [0.0, 1.0],
        }
        return [mapping[t] for t in texts]

    ev = SemanticSimilarity(threshold=0.8, embedder=mock_embed)
    case = TestCase(id="sem1", prompt="Describe", expected="The dog sprinted quickly.")

    sim_ok = asyncio.run(ev.evaluate(case, TargetResponse(output="A canine ran fast.")))
    assert sim_ok.passed is True
    assert sim_ok.score > 0.9

    sim_low = asyncio.run(ev.evaluate(case, TargetResponse(output="Unrelated topic.")))
    assert sim_low.passed is False
    assert sim_low.score < 0.2

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    ev_missing = SemanticSimilarity()
    with pytest.raises(ImportError, match="llmeva\\[embeddings\\]"):
        asyncio.run(ev_missing.evaluate(case, TargetResponse(output="A canine ran fast.")))


def test_correctness_judge_normalization_rubric_and_errors() -> None:
    def mock_judge(prompt: str) -> dict[str, object]:
        if "Madrid" in prompt:
            return {"rating": 1, "reason": "Wrong capital city."}
        if "incomplete" in prompt:
            return {"rating": 3, "reason": "Missing country detail."}
        return {"rating": 5, "reason": "Exact and complete."}

    ev = CorrectnessJudge(CallableJudge(mock_judge), threshold=0.7)
    case = TestCase(id="cj1", prompt="Capital of France?", expected="Paris")

    perfect = asyncio.run(ev.evaluate(case, TargetResponse(output="Paris")))
    assert perfect.score == 1.0
    assert perfect.passed is True
    assert perfect.details["rating"] == 5

    mid = asyncio.run(ev.evaluate(case, TargetResponse(output="incomplete Paris")))
    assert mid.score == pytest.approx(0.5)
    assert mid.passed is False

    wrong = asyncio.run(ev.evaluate(case, TargetResponse(output="Madrid")))
    assert wrong.score == 0.0
    assert wrong.passed is False

    rubric_only_ev = CorrectnessJudge(
        CallableJudge(lambda p: {"rating": 4, "reason": "Clear tone."}),
        rubric="Rate clarity 1-5.",
        threshold=0.75,
    )
    rubric_res = asyncio.run(
        rubric_only_ev.evaluate(TestCase(id="cj2", prompt="Explain TCP"), TargetResponse(output="TCP..."))
    )
    assert rubric_res.score == pytest.approx(0.75)
    assert rubric_res.passed is True

    missing_res = asyncio.run(ev.evaluate(TestCase(id="cj3", prompt="No expected"), TargetResponse(output="Hi")))
    assert missing_res.passed is False
    assert missing_res.error is not None

    failing_ev = CorrectnessJudge(CallableJudge(lambda p: "invalid json", max_retries=0))
    err_res = asyncio.run(failing_ev.evaluate(case, TargetResponse(output="Paris")))
    assert err_res.passed is False
    assert err_res.error is not None
