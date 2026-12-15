"""Dataset loading and validation utilities."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from llmeva.models import TestCase

SUPPORTED_EXTENSIONS = {".jsonl", ".ndjson", ".json", ".yaml", ".yml"}


class DatasetLoadError(Exception):
    """Raised when an evaluation dataset cannot be read or fails validation."""


def _validate_cases(raw_items: Sequence[Any], origin: str) -> list[TestCase]:
    """Validate raw dictionaries or TestCase objects and enforce unique IDs."""
    cases: list[TestCase] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(raw_items, start=1):
        try:
            case = item if isinstance(item, TestCase) else TestCase.model_validate(item)
        except ValidationError as exc:
            raise DatasetLoadError(
                f"Invalid test case at {origin} item #{index}: {exc}"
            ) from exc

        if case.id in seen_ids:
            raise DatasetLoadError(
                f"Duplicate test case id {case.id!r} found at {origin} item #{index}."
            )
        seen_ids.add(case.id)
        cases.append(case)

    return cases


def _extract_collection(payload: Any, origin: str) -> list[Any]:
    """Extract a list of raw test-case records from a parsed JSON or YAML payload."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("cases", "dataset", "items"):
            if key in payload:
                value = payload[key]
                if not isinstance(value, list):
                    raise DatasetLoadError(
                        f"Expected '{key}' to be a list in {origin}, got {type(value).__name__}."
                    )
                return value
    raise DatasetLoadError(
        f"Unsupported dataset structure in {origin}: expected a list of cases or a mapping with 'cases'."
    )


def _load_jsonl(path: Path) -> list[TestCase]:
    """Read a JSONL/NDJSON file into validated TestCase instances."""
    cases: list[TestCase] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw_obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetLoadError(
                    f"Malformed JSON in {path} line {line_no}: {exc.msg}"
                ) from exc

            try:
                case = TestCase.model_validate(raw_obj)
            except ValidationError as exc:
                raise DatasetLoadError(
                    f"Invalid test case in {path} line {line_no}: {exc}"
                ) from exc

            if case.id in seen_ids:
                raise DatasetLoadError(
                    f"Duplicate test case id {case.id!r} in {path} line {line_no}."
                )
            seen_ids.add(case.id)
            cases.append(case)

    return cases


def load_dataset(
    source: str | Path | Sequence[TestCase | dict[str, Any]],
) -> list[TestCase]:
    """Load and validate evaluation test cases from a file path or Python sequence.

    Supported file formats: `.jsonl`, `.ndjson`, `.json`, `.yaml`, `.yml`.
    """
    if not isinstance(source, (str, Path)):
        if not isinstance(source, Sequence):
            raise DatasetLoadError(
                f"Dataset source must be a file path or sequence, got {type(source).__name__}."
            )
        return _validate_cases(source, origin="in-memory sequence")

    path = Path(source)
    if not path.exists():
        raise DatasetLoadError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise DatasetLoadError(f"Dataset path is not a file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DatasetLoadError(
            f"Unsupported dataset extension {suffix!r} for {path}. Supported: {supported}"
        )

    if suffix in {".jsonl", ".ndjson"}:
        return _load_jsonl(path)

    content = path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(f"Malformed JSON in {path}: {exc.msg}") from exc
    else:
        try:
            payload = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise DatasetLoadError(f"Malformed YAML in {path}: {exc}") from exc

    raw_items = _extract_collection(payload, origin=str(path))
    return _validate_cases(raw_items, origin=str(path))
