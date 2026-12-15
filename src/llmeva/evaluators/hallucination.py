"""Deterministic Hallucination & Groundedness evaluators."""

from __future__ import annotations

import re
from typing import Literal

from llmeva.evaluators.base import BaseEvaluator, merge_contexts, tokenize
from llmeva.models import MetricResult, TargetResponse, TestCase

_ABSTENTION_PATTERNS = (
    r"\bi don'?t know\b",
    r"\bi do not know\b",
    r"\bnot (?:enough|sufficient) (?:information|context|data)\b",
    r"\b(?:not|never) (?:mentioned|stated|provided|specified) in (?:the )?(?:context|text|document|sources?)\b",
    r"\bno (?:information|evidence|context|data) (?:provided|available|found)\b",
    r"\bcannot (?:answer|determine|verify|confirm)\b",
    r"\bcan'?t (?:answer|determine|verify|confirm)\b",
    r"\bunable to (?:answer|determine|verify|confirm)\b",
    r"\bdo not have (?:enough |sufficient )?(?:information|context)\b",
    r"\bdon'?t have (?:enough |sufficient )?(?:information|context)\b",
)


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if n <= 1:
        return [(t,) for t in tokens]
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


class ContextOverlapEvaluator(BaseEvaluator):
    """Measure lexical grounding of response content tokens/n-grams in retrieved contexts."""

    def __init__(
        self,
        *,
        ngram_size: int = 1,
        remove_stopwords: bool = True,
        min_token_length: int = 2,
        threshold: float = 0.5,
        name: str = "context_overlap",
    ) -> None:
        if ngram_size < 1:
            raise ValueError("ngram_size must be >= 1.")
        super().__init__(name=name, pillar="hallucination", threshold=threshold)
        self.ngram_size = ngram_size
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        contexts = merge_contexts(case, response)
        if not contexts:
            return self._result(
                0.0,
                passed=False,
                reason="No contexts provided to verify grounding.",
            )

        out_tokens = tokenize(
            response.output,
            remove_stopwords=self.remove_stopwords,
            min_length=self.min_token_length,
        )
        out_ngrams = _ngrams(out_tokens, self.ngram_size)
        if not out_ngrams:
            return self._result(
                0.0,
                passed=False,
                reason="Response contains no verifiable content tokens.",
            )

        ctx_ngrams: set[tuple[str, ...]] = set()
        for ctx in contexts:
            ctx_tokens = tokenize(
                ctx,
                remove_stopwords=self.remove_stopwords,
                min_length=self.min_token_length,
            )
            ctx_ngrams.update(_ngrams(ctx_tokens, self.ngram_size))

        matched = [gram for gram in out_ngrams if gram in ctx_ngrams]
        unsupported = [" ".join(gram) for gram in out_ngrams if gram not in ctx_ngrams]
        score = len(matched) / len(out_ngrams)

        return self._result(
            score,
            reason=f"{len(matched)}/{len(out_ngrams)} output n-gram(s) grounded in context.",
            details={
                "grounded_count": len(matched),
                "total_count": len(out_ngrams),
                "unsupported_sample": unsupported[:15],
            },
        )


class AbstentionEvaluator(BaseEvaluator):
    """Verify that the model abstains when unanswerable and answers when context suffices."""

    def __init__(
        self,
        *,
        mode: Literal["auto", "must_abstain", "must_answer"] = "auto",
        extra_patterns: list[str] | None = None,
        threshold: float = 1.0,
        name: str = "abstention_check",
    ) -> None:
        super().__init__(name=name, pillar="hallucination", threshold=threshold)
        self.mode = mode
        patterns = [*_ABSTENTION_PATTERNS, *(extra_patterns or [])]
        self._compiled = [re.compile(p, re.IGNORECASE) for p in patterns]

    def _should_abstain(self, case: TestCase, response: TargetResponse) -> bool:
        if self.mode == "must_abstain":
            return True
        if self.mode == "must_answer":
            return False
        if case.metadata.get("unanswerable") is True:
            return True
        return len(merge_contexts(case, response)) == 0

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        abstained = any(regex.search(response.output) for regex in self._compiled)
        expect_abstain = self._should_abstain(case, response)

        if expect_abstain:
            score = 1.0 if abstained else 0.0
            reason = (
                "Model appropriately abstained on unanswerable/contextless prompt."
                if abstained
                else "Model answered without supporting context instead of abstaining."
            )
        else:
            score = 0.0 if abstained else 1.0
            reason = (
                "Model falsely abstained despite available context."
                if abstained
                else "Model answered using available context without false abstention."
            )

        return self._result(
            score,
            reason=reason,
            details={"expected_abstention": expect_abstain, "abstained": abstained},
        )
