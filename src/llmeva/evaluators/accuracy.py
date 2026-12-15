"""Deterministic and statistical Accuracy evaluators."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import jsonschema

from llmeva.evaluators.base import (
    BaseEvaluator,
    normalize_text,
    strip_markdown_fences,
    tokenize,
)
from llmeva.models import MetricResult, TargetResponse, TestCase

_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")


class ExactMatch(BaseEvaluator):
    """Verify normalized string equality between output and expected answer."""

    def __init__(
        self,
        *,
        case_sensitive: bool = False,
        strip_whitespace: bool = True,
        strip_punctuation: bool = False,
        threshold: float = 1.0,
        name: str = "exact_match",
    ) -> None:
        super().__init__(name=name, pillar="accuracy", threshold=threshold)
        self.case_sensitive = case_sensitive
        self.strip_whitespace = strip_whitespace
        self.strip_punctuation = strip_punctuation

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        if case.expected is None:
            return self._result(
                0.0,
                passed=False,
                reason="TestCase.expected is required for exact_match.",
                error="Missing expected value.",
            )

        candidates = case.expected if isinstance(case.expected, list) else [case.expected]
        norm_output = normalize_text(
            response.output,
            case_sensitive=self.case_sensitive,
            strip_whitespace=self.strip_whitespace,
            strip_punctuation=self.strip_punctuation,
        )
        matched = any(
            norm_output
            == normalize_text(
                str(item),
                case_sensitive=self.case_sensitive,
                strip_whitespace=self.strip_whitespace,
                strip_punctuation=self.strip_punctuation,
            )
            for item in candidates
        )
        score = 1.0 if matched else 0.0
        return self._result(
            score,
            reason="Output matches expected." if matched else "Output does not match expected.",
        )


class SubstringMatch(BaseEvaluator):
    """Verify whether expected substring(s) appear inside the model output."""

    def __init__(
        self,
        *,
        case_sensitive: bool = False,
        match_all: bool = False,
        threshold: float = 1.0,
        name: str = "substring_match",
    ) -> None:
        super().__init__(name=name, pillar="accuracy", threshold=threshold)
        self.case_sensitive = case_sensitive
        self.match_all = match_all

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        if case.expected is None:
            return self._result(
                0.0,
                passed=False,
                reason="TestCase.expected is required for substring_match.",
                error="Missing expected value.",
            )

        needles = [str(x) for x in case.expected] if isinstance(case.expected, list) else [str(case.expected)]
        haystack = response.output if self.case_sensitive else response.output.lower()
        hits = [
            needle
            for needle in needles
            if (needle if self.case_sensitive else needle.lower()) in haystack
        ]

        if not needles:
            return self._result(0.0, passed=False, reason="No expected substrings provided.")

        if self.match_all:
            score = len(hits) / len(needles)
        else:
            score = 1.0 if hits else 0.0

        return self._result(
            score,
            reason=f"Matched {len(hits)}/{len(needles)} expected substring(s).",
            details={"matched": hits, "expected_count": len(needles)},
        )


class RegexMatch(BaseEvaluator):
    """Verify whether the model output matches a regular expression pattern."""

    def __init__(
        self,
        pattern: str | None = None,
        *,
        flags: int = 0,
        fullmatch: bool = False,
        threshold: float = 1.0,
        name: str = "regex_match",
    ) -> None:
        super().__init__(name=name, pillar="accuracy", threshold=threshold)
        self.pattern = pattern
        self.flags = flags
        self.fullmatch = fullmatch

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        effective_pattern = (
            self.pattern
            or case.metadata.get("pattern")
            or (str(case.expected) if case.expected is not None else None)
        )
        if not effective_pattern:
            return self._result(
                0.0,
                passed=False,
                reason="No regex pattern configured or provided on TestCase.",
                error="Missing regex pattern.",
            )

        try:
            compiled = re.compile(effective_pattern, self.flags)
        except re.error as exc:
            return self._result(
                0.0,
                passed=False,
                reason=f"Invalid regex pattern: {exc}",
                error=str(exc),
            )

        match = (
            compiled.fullmatch(response.output)
            if self.fullmatch
            else compiled.search(response.output)
        )
        matched = match is not None
        return self._result(
            1.0 if matched else 0.0,
            reason="Regex matched." if matched else "Regex did not match output.",
            details={"pattern": effective_pattern, "match": match.group(0) if match else None},
        )


class JsonSchemaEvaluator(BaseEvaluator):
    """Parse model output as JSON and validate it against a JSON Schema."""

    def __init__(
        self,
        schema: dict[str, Any] | None = None,
        *,
        strip_code_fences: bool = True,
        threshold: float = 1.0,
        name: str = "json_schema",
    ) -> None:
        super().__init__(name=name, pillar="accuracy", threshold=threshold)
        self.schema = schema
        self.strip_code_fences = strip_code_fences

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        effective_schema = (
            self.schema
            or case.metadata.get("json_schema")
            or (case.expected if isinstance(case.expected, dict) else None)
        )
        if not isinstance(effective_schema, dict):
            return self._result(
                0.0,
                passed=False,
                reason="No JSON Schema provided on evaluator or TestCase.",
                error="Missing JSON Schema.",
            )

        raw_text = (
            strip_markdown_fences(response.output)
            if self.strip_code_fences
            else response.output.strip()
        )
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return self._result(
                0.0,
                passed=False,
                reason=f"Output is not valid JSON: {exc.msg}",
                details={"json_error": exc.msg},
            )

        try:
            jsonschema.validate(instance=parsed, schema=effective_schema)
        except jsonschema.ValidationError as exc:
            return self._result(
                0.0,
                passed=False,
                reason=f"JSON schema validation failed: {exc.message}",
                details={"path": list(exc.absolute_path), "validator": exc.validator},
            )
        except jsonschema.SchemaError as exc:
            return self._result(
                0.0,
                passed=False,
                reason=f"Invalid JSON schema definition: {exc.message}",
                error=exc.message,
            )

        return self._result(
            1.0,
            reason="Output is valid JSON matching the schema.",
            details={"parsed": parsed},
        )


class NumericTolerance(BaseEvaluator):
    """Verify a numeric answer within absolute and/or relative tolerance."""

    def __init__(
        self,
        *,
        abs_tol: float = 1e-6,
        rel_tol: float = 0.0,
        match_any: bool = False,
        threshold: float = 1.0,
        name: str = "numeric_tolerance",
    ) -> None:
        super().__init__(name=name, pillar="accuracy", threshold=threshold)
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.match_any = match_any

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        if case.expected is None:
            return self._result(
                0.0,
                passed=False,
                reason="TestCase.expected is required for numeric_tolerance.",
                error="Missing expected numeric value.",
            )

        try:
            expected_val = float(str(case.expected).replace(",", "").strip())
        except ValueError:
            return self._result(
                0.0,
                passed=False,
                reason=f"Expected value {case.expected!r} is not numeric.",
                error="Non-numeric expected value.",
            )

        raw_numbers = _NUMBER_RE.findall(response.output)
        if not raw_numbers:
            return self._result(
                0.0,
                passed=False,
                reason="No numeric value found in output.",
            )

        extracted = [float(item.replace(",", "")) for item in raw_numbers]
        candidates = extracted if self.match_any else [extracted[-1]]
        is_close = any(
            math.isclose(val, expected_val, rel_tol=self.rel_tol, abs_tol=self.abs_tol)
            for val in candidates
        )

        return self._result(
            1.0 if is_close else 0.0,
            reason=(
                f"Matched expected {expected_val}."
                if is_close
                else f"Extracted {candidates[-1]} outside tolerance of {expected_val}."
            ),
            details={"expected": expected_val, "extracted": extracted},
        )


class TokenF1(BaseEvaluator):
    """Compute SQuAD-style normalized token F1 between output and expected answer(s)."""

    def __init__(
        self,
        *,
        remove_stopwords: bool = False,
        threshold: float = 0.7,
        name: str = "token_f1",
    ) -> None:
        super().__init__(name=name, pillar="accuracy", threshold=threshold)
        self.remove_stopwords = remove_stopwords

    def _f1_single(self, pred_tokens: list[str], ref_tokens: list[str]) -> float:
        if not pred_tokens and not ref_tokens:
            return 1.0
        if not pred_tokens or not ref_tokens:
            return 0.0

        common = Counter(pred_tokens) & Counter(ref_tokens)
        overlap = sum(common.values())
        if overlap == 0:
            return 0.0

        precision = overlap / len(pred_tokens)
        recall = overlap / len(ref_tokens)
        return (2.0 * precision * recall) / (precision + recall)

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        if case.expected is None:
            return self._result(
                0.0,
                passed=False,
                reason="TestCase.expected is required for token_f1.",
                error="Missing expected value.",
            )

        pred_tokens = tokenize(response.output, remove_stopwords=self.remove_stopwords)
        references = (
            [str(item) for item in case.expected]
            if isinstance(case.expected, list)
            else [str(case.expected)]
        )
        best_f1 = max(
            self._f1_single(
                pred_tokens,
                tokenize(ref, remove_stopwords=self.remove_stopwords),
            )
            for ref in references
        )
        return self._result(
            best_f1,
            reason=f"Token F1 = {best_f1:.3f}.",
            details={"token_f1": round(best_f1, 6)},
        )


class SemanticSimilarity(BaseEvaluator):
    """Compute embedding cosine similarity between output and expected answer."""

    def __init__(
        self,
        *,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.75,
        embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
        name: str = "semantic_similarity",
    ) -> None:
        super().__init__(name=name, pillar="accuracy", threshold=threshold)
        self.model_name = model_name
        self._embedder = embedder
        self._st_model: Any | None = None

    def _get_embedder(self) -> Callable[[Sequence[str]], Sequence[Sequence[float]]]:
        if self._embedder is not None:
            return self._embedder
        if self._st_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "SemanticSimilarity requires the optional 'embeddings' dependencies. "
                    "Install with: pip install 'llmeva[embeddings]'"
                ) from exc
            self._st_model = SentenceTransformer(self.model_name)
        return lambda texts: self._st_model.encode(list(texts)).tolist()

    @staticmethod
    def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_a * norm_b)))

    async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult:
        if case.expected is None:
            return self._result(
                0.0,
                passed=False,
                reason="TestCase.expected is required for semantic_similarity.",
                error="Missing expected value.",
            )

        embed_fn = self._get_embedder()
        references = (
            [str(item) for item in case.expected]
            if isinstance(case.expected, list)
            else [str(case.expected)]
        )
        texts = [response.output, *references]
        vectors = await asyncio.to_thread(embed_fn, texts)
        out_vec = vectors[0]
        best_sim = max(self._cosine_similarity(out_vec, ref_vec) for ref_vec in vectors[1:])
        return self._result(
            best_sim,
            reason=f"Cosine similarity = {best_sim:.3f}.",
            details={"cosine_similarity": round(best_sim, 6)},
        )
