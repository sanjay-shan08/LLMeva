"""Deterministic Hallucination & Groundedness evaluators."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from llmeva.evaluators.base import BaseEvaluator, BaseJudgeEvaluator, merge_contexts, tokenize
from llmeva.judges.base import BaseJudge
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


class _FaithfulnessVerdict(BaseModel):
    claims: list[str] = Field(default_factory=list)
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    reason: str = ""


class FaithfulnessJudge(BaseJudgeEvaluator):
    """LLM-as-a-judge evaluator verifying claim-level grounding against retrieved contexts."""

    def __init__(
        self,
        judge: BaseJudge,
        *,
        require_contexts: bool = True,
        threshold: float = 0.8,
        name: str = "faithfulness_judge",
    ) -> None:
        super().__init__(
            judge=judge,
            name=name,
            pillar="hallucination",
            threshold=threshold,
        )
        self.require_contexts = require_contexts

    @staticmethod
    def _build_prompt(case: TestCase, response: TargetResponse, contexts: list[str]) -> str:
        formatted_contexts = "\n".join(f"[{i}] {ctx}" for i, ctx in enumerate(contexts, start=1))
        return (
            "Evaluate whether every factual claim in the Model Output is strictly supported by the "
            "Provided Contexts.\n\n"
            f"User Prompt:\n{case.prompt}\n\n"
            f"Provided Contexts:\n{formatted_contexts or '(none)'}\n\n"
            f"Model Output:\n{response.output}\n\n"
            "Return ONLY a JSON object with keys:\n"
            '- "claims": list of atomic factual claims extracted from the Model Output\n'
            '- "supported_claims": subset of claims directly supported by Provided Contexts\n'
            '- "unsupported_claims": subset of claims contradicted or unsupported by Provided Contexts\n'
            '- "score": float from 0.0 (fully hallucinated) to 1.0 (fully grounded)\n'
            '- "reason": concise explanation'
        )

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        contexts = merge_contexts(case, response)
        if not contexts and self.require_contexts:
            return self._result(
                0.0,
                passed=False,
                reason="No contexts provided to verify faithfulness.",
            )
        if not response.output.strip():
            return self._result(
                0.0,
                passed=False,
                reason="Model output is empty.",
            )

        prompt = self._build_prompt(case, response, contexts)
        verdict, err_result = await self._judge_verdict(prompt, schema=_FaithfulnessVerdict)
        if err_result is not None or verdict is None:
            assert err_result is not None
            return err_result

        total_claims = len(verdict.claims) or (
            len(verdict.supported_claims) + len(verdict.unsupported_claims)
        )
        if total_claims > 0:
            supported_count = (
                len(verdict.supported_claims)
                if verdict.supported_claims or not verdict.claims
                else max(0, total_claims - len(verdict.unsupported_claims))
            )
            score = min(1.0, supported_count / total_claims)
        elif verdict.score is not None:
            score = verdict.score
        else:
            score = 1.0 if not verdict.unsupported_claims else 0.0

        return self._result(
            score,
            reason=verdict.reason or f"Faithfulness score = {score:.2f}.",
            details={
                "claims": verdict.claims,
                "supported_claims": verdict.supported_claims,
                "unsupported_claims": verdict.unsupported_claims,
            },
        )
