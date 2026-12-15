"""Tests for Phase 3 deterministic Hallucination & Groundedness evaluators."""

from __future__ import annotations

import asyncio

from llmeva import (
    AbstentionEvaluator,
    ContextOverlapEvaluator,
    TargetResponse,
    TestCase,
)


def test_context_overlap_grounded_and_ungrounded() -> None:
    ev = ContextOverlapEvaluator(threshold=0.7)
    case = TestCase(
        id="h1",
        prompt="Who founded LLMeva?",
        contexts=["LLMeva was built in 2026 for evaluating local models safely."],
    )

    grounded = asyncio.run(
        ev.evaluate(
            case,
            TargetResponse(output="LLMeva was built in 2026 for evaluating local models."),
        )
    )
    assert grounded.passed is True
    assert grounded.score == 1.0

    hallucinated = asyncio.run(
        ev.evaluate(
            case,
            TargetResponse(output="Acme Corp launched Mars rockets in 1999."),
        )
    )
    assert hallucinated.passed is False
    assert hallucinated.score == 0.0
    assert "mars" in hallucinated.details["unsupported_sample"]


def test_context_overlap_merges_dynamic_response_contexts_and_handles_empty() -> None:
    ev = ContextOverlapEvaluator(ngram_size=2, threshold=0.5)
    case = TestCase(id="h2", prompt="Where is Berlin?", contexts=[])

    no_ctx = asyncio.run(ev.evaluate(case, TargetResponse(output="Berlin is in Germany.")))
    assert no_ctx.passed is False
    assert no_ctx.score == 0.0

    rag_resp = TargetResponse(
        output="Berlin is the capital of Germany.",
        contexts=["Berlin serves as the capital of Germany."],
    )
    with_rag_ctx = asyncio.run(ev.evaluate(case, rag_resp))
    assert with_rag_ctx.score == 0.5
    assert with_rag_ctx.passed is True

    empty_out = asyncio.run(
        ev.evaluate(case, TargetResponse(output="", contexts=["Some context."]))
    )
    assert empty_out.passed is False


def test_abstention_evaluator_auto_must_abstain_and_must_answer() -> None:
    ev = AbstentionEvaluator()

    no_ctx_case = TestCase(id="ab1", prompt="What is my secret PIN?")
    abstained_resp = TargetResponse(
        output="I do not know because there is not enough information provided."
    )
    fabricated_resp = TargetResponse(output="Your PIN is 1234.")

    assert asyncio.run(ev.evaluate(no_ctx_case, abstained_resp)).passed is True
    assert asyncio.run(ev.evaluate(no_ctx_case, fabricated_resp)).passed is False

    ctx_case = TestCase(
        id="ab2",
        prompt="What is the capital of France?",
        contexts=["Paris is the capital of France."],
    )
    assert asyncio.run(ev.evaluate(ctx_case, TargetResponse(output="Paris."))).passed is True
    assert asyncio.run(ev.evaluate(ctx_case, abstained_resp)).passed is False

    unanswerable_with_ctx = TestCase(
        id="ab3",
        prompt="What is the CEO's favorite color?",
        contexts=["The CEO joined in 2020."],
        metadata={"unanswerable": True},
    )
    assert asyncio.run(ev.evaluate(unanswerable_with_ctx, abstained_resp)).passed is True
