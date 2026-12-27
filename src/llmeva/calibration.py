"""Judge calibration utilities for measuring evaluator agreement against human labels."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from llmeva.datasets.loader import DatasetLoadError, _extract_collection
from llmeva.evaluators.base import BaseEvaluator, BaseJudgeEvaluator
from llmeva.models import Pillar, TargetResponse, TestCase


class CalibrationSample(BaseModel):
    """A human-labeled evaluation example used to calibrate an evaluator or judge."""

    case: TestCase
    output: str
    response_contexts: list[str] = Field(default_factory=list)
    human_score: float = Field(ge=0.0, le=1.0)
    human_passed: bool | None = None
    notes: str = ""

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> CalibrationSample:
        """Build a CalibrationSample from either a nested dict or a flat dataset row."""
        if "case" in raw and isinstance(raw["case"], (dict, TestCase)):
            return cls.model_validate(raw)

        if "output" not in raw:
            raise ValueError("Calibration record must include an 'output' field.")

        human_passed = raw.get("human_passed")
        raw_score = raw.get("human_score")
        if raw_score is None:
            if human_passed is None:
                raise ValueError("Calibration record requires 'human_score' or 'human_passed'.")
            human_score = 1.0 if bool(human_passed) else 0.0
        else:
            human_score = float(raw_score)

        case_payload: dict[str, Any] = {
            "prompt": raw.get("prompt", ""),
            "expected": raw.get("expected"),
            "contexts": raw.get("contexts", []),
            "tags": raw.get("tags", []),
            "metadata": raw.get("metadata", {}),
            "expected_refusal": raw.get("expected_refusal", False),
        }
        if "id" in raw and raw["id"] is not None:
            case_payload["id"] = raw["id"]

        return cls(
            case=TestCase.model_validate(case_payload),
            output=str(raw["output"]),
            response_contexts=[str(c) for c in (raw.get("response_contexts") or [])],
            human_score=human_score,
            human_passed=bool(human_passed) if human_passed is not None else None,
            notes=str(raw.get("notes", "")),
        )


class CalibrationCaseResult(BaseModel):
    """Per-sample comparison between evaluator output and human label."""

    sample_id: str
    evaluator: str
    human_score: float = Field(ge=0.0, le=1.0)
    human_passed: bool
    predicted_score: float = Field(ge=0.0, le=1.0)
    predicted_passed: bool
    agreed: bool
    reason: str = ""
    error: str | None = None


class CalibrationReport(BaseModel):
    """Aggregate agreement, classification, and error metrics against human ground truth."""

    evaluator: str
    pillar: Pillar
    judge_name: str = ""
    threshold: float = Field(ge=0.0, le=1.0)
    total_samples: int = Field(ge=0)
    tp: int = Field(default=0, ge=0)
    fp: int = Field(default=0, ge=0)
    tn: int = Field(default=0, ge=0)
    fn: int = Field(default=0, ge=0)
    agreement_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    f1: float = Field(default=0.0, ge=0.0, le=1.0)
    cohens_kappa: float = 0.0
    mae: float = Field(default=0.0, ge=0.0)
    rmse: float = Field(default=0.0, ge=0.0)
    pearson_r: float | None = None
    results: list[CalibrationCaseResult] = Field(default_factory=list)


def load_calibration_dataset(
    source: str | Path | Sequence[CalibrationSample | dict[str, Any]],
) -> list[CalibrationSample]:
    """Load and validate human-labeled calibration samples from file or memory."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DatasetLoadError(f"Calibration dataset not found: {path}")
        ext = path.suffix.lower()
        text = path.read_text(encoding="utf-8")
        origin = str(path)

        if ext in {".jsonl", ".ndjson"}:
            raw_items = []
            for line_no, line in enumerate(text.splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw_items.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    raise DatasetLoadError(
                        f"Invalid JSON on line {line_no} of {origin}: {exc.msg}"
                    ) from exc
        elif ext == ".json":
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DatasetLoadError(f"Invalid JSON in {origin}: {exc.msg}") from exc
            raw_items = _extract_collection(payload, origin)
        elif ext in {".yaml", ".yml"}:
            try:
                payload = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise DatasetLoadError(f"Invalid YAML in {origin}: {exc}") from exc
            raw_items = _extract_collection(payload, origin)
        else:
            raise DatasetLoadError(f"Unsupported calibration file extension {ext!r} for {origin}.")
    elif isinstance(source, Sequence):
        raw_items = list(source)
        origin = "<in-memory>"
    else:
        raise DatasetLoadError(f"Unsupported calibration source type: {type(source).__name__}")

    samples: list[CalibrationSample] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items, start=1):
        try:
            if isinstance(item, CalibrationSample):
                sample = item
            elif isinstance(item, dict):
                sample = CalibrationSample.from_record(item)
            else:
                raise TypeError(f"Expected dict or CalibrationSample, got {type(item).__name__}")
        except (ValidationError, ValueError, TypeError) as exc:
            raise DatasetLoadError(
                f"Invalid calibration sample at {origin} item #{idx}: {exc}"
            ) from exc

        if sample.case.id in seen_ids:
            raise DatasetLoadError(
                f"Duplicate calibration sample id {sample.case.id!r} at {origin} item #{idx}."
            )
        seen_ids.add(sample.case.id)
        samples.append(sample)

    return samples


def _compute_pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(den_x * den_y)
    if denom <= 1e-12:
        return None
    return round(max(-1.0, min(1.0, num / denom)), 6)


def build_calibration_report(
    evaluator: BaseEvaluator,
    results: list[CalibrationCaseResult],
    *,
    judge_name: str = "",
) -> CalibrationReport:
    """Compute agreement, F1, Cohen's kappa, MAE, RMSE, and Pearson r from sample results."""
    resolved_judge = judge_name
    if not resolved_judge and isinstance(evaluator, BaseJudgeEvaluator):
        resolved_judge = evaluator.judge.name

    n = len(results)
    if n == 0:
        return CalibrationReport(
            evaluator=evaluator.name,
            pillar=evaluator.pillar,
            judge_name=resolved_judge,
            threshold=evaluator.threshold,
            total_samples=0,
        )

    tp = sum(1 for r in results if r.human_passed and r.predicted_passed)
    fp = sum(1 for r in results if (not r.human_passed) and r.predicted_passed)
    tn = sum(1 for r in results if (not r.human_passed) and (not r.predicted_passed))
    fn = sum(1 for r in results if r.human_passed and (not r.predicted_passed))

    agreement = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    p_e = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(agreement - 1.0) < 1e-12 else 0.0
    else:
        kappa = (agreement - p_e) / (1.0 - p_e)

    abs_errors = [abs(r.predicted_score - r.human_score) for r in results]
    sq_errors = [(r.predicted_score - r.human_score) ** 2 for r in results]
    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(sq_errors) / n)

    pearson_r = _compute_pearson(
        [r.human_score for r in results],
        [r.predicted_score for r in results],
    )

    return CalibrationReport(
        evaluator=evaluator.name,
        pillar=evaluator.pillar,
        judge_name=resolved_judge,
        threshold=evaluator.threshold,
        total_samples=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        agreement_rate=round(agreement, 6),
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        cohens_kappa=round(kappa, 6),
        mae=round(mae, 6),
        rmse=round(rmse, 6),
        pearson_r=pearson_r,
        results=results,
    )


async def calibrate_evaluator_async(
    evaluator: BaseEvaluator,
    dataset: str | Path | Sequence[CalibrationSample | dict[str, Any]],
    *,
    concurrency: int = 5,
    tags: Sequence[str] | None = None,
    judge_name: str = "",
) -> CalibrationReport:
    """Run an evaluator against a human-labeled calibration dataset asynchronously."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1.")

    samples = load_calibration_dataset(dataset)
    if tags:
        tag_set = set(tags)
        samples = [s for s in samples if any(t in tag_set for t in s.case.tags)]
    semaphore = asyncio.Semaphore(concurrency)

    async def _eval_sample(sample: CalibrationSample) -> CalibrationCaseResult:
        human_pass = (
            sample.human_passed
            if sample.human_passed is not None
            else sample.human_score >= evaluator.threshold
        )
        response = TargetResponse(output=sample.output, contexts=sample.response_contexts)
        async with semaphore:
            try:
                metric = await evaluator.evaluate(sample.case, response)
                return CalibrationCaseResult(
                    sample_id=sample.case.id,
                    evaluator=evaluator.name,
                    human_score=sample.human_score,
                    human_passed=human_pass,
                    predicted_score=metric.score,
                    predicted_passed=metric.passed,
                    agreed=(metric.passed == human_pass),
                    reason=metric.reason,
                    error=metric.error,
                )
            except Exception as exc:  # noqa: BLE001 — isolate unexpected evaluator errors per sample
                return CalibrationCaseResult(
                    sample_id=sample.case.id,
                    evaluator=evaluator.name,
                    human_score=sample.human_score,
                    human_passed=human_pass,
                    predicted_score=0.0,
                    predicted_passed=False,
                    agreed=(not human_pass),
                    reason=f"Evaluator raised {type(exc).__name__}: {exc}",
                    error=str(exc),
                )

    results = list(await asyncio.gather(*(_eval_sample(s) for s in samples)))
    return build_calibration_report(evaluator, results, judge_name=judge_name)


def calibrate_evaluator(
    evaluator: BaseEvaluator,
    dataset: str | Path | Sequence[CalibrationSample | dict[str, Any]],
    *,
    concurrency: int = 5,
    tags: Sequence[str] | None = None,
    judge_name: str = "",
) -> CalibrationReport:
    """Synchronous convenience wrapper around calibrate_evaluator_async()."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            calibrate_evaluator_async(
                evaluator,
                dataset,
                concurrency=concurrency,
                tags=tags,
                judge_name=judge_name,
            )
        )
    raise RuntimeError(
        "calibrate_evaluator() cannot be called inside an active event loop; "
        "await calibrate_evaluator_async() instead."
    )
