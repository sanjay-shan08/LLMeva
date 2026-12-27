"""Tests for judge calibration engine and `llmeva calibrate` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from llmeva import (
    CallableJudge,
    ConsoleReporter,
    CorrectnessJudge,
    DatasetLoadError,
    ExactMatch,
    PIILeakEvaluator,
    calibrate_evaluator,
    load_calibration_dataset,
)
from llmeva.cli import app

runner = CliRunner()


def test_load_calibration_dataset_and_errors(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "cal.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "s1",
                        "prompt": "Capital of France?",
                        "expected": "Paris",
                        "output": "Paris",
                        "human_score": 1.0,
                        "tags": ["geo"],
                    }
                ),
                json.dumps(
                    {
                        "id": "s2",
                        "prompt": "Capital of Spain?",
                        "expected": "Madrid",
                        "output": "Rome",
                        "human_passed": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    samples = load_calibration_dataset(jsonl_path)
    assert len(samples) == 2
    assert samples[0].human_score == 1.0
    assert samples[1].human_score == 0.0
    assert samples[1].human_passed is False

    bad_path = tmp_path / "missing.jsonl"
    with pytest.raises(DatasetLoadError):
        load_calibration_dataset(bad_path)

    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(
        json.dumps({"id": "d1", "prompt": "P", "output": "O", "human_score": 1.0})
        + "\n"
        + json.dumps({"id": "d1", "prompt": "P2", "output": "O2", "human_score": 0.0})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetLoadError, match="Duplicate"):
        load_calibration_dataset(dup_path)


def test_calibrate_evaluator_metrics_and_console_render() -> None:
    def mock_judge(prompt: str) -> dict[str, object]:
        out = prompt.split("Model Output:", 1)[-1]
        if "Paris" in out:
            return {"rating": 5, "reason": "Exact"}
        if "London" in out:
            return {"rating": 4, "reason": "False positive for test"}
        return {"rating": 1, "reason": "Wrong"}

    samples = [
        {"id": "1", "prompt": "Q1", "expected": "Paris", "output": "Paris", "human_score": 1.0, "human_passed": True},
        {"id": "2", "prompt": "Q2", "expected": "Tokyo", "output": "London", "human_score": 0.0, "human_passed": False},  # FP
        {"id": "3", "prompt": "Q3", "expected": "Rome", "output": "Berlin", "human_score": 0.0, "human_passed": False},   # TN
        {"id": "4", "prompt": "Q4", "expected": "Oslo", "output": "Bergen", "human_score": 0.8, "human_passed": True},    # FN
    ]

    ev = CorrectnessJudge(CallableJudge(mock_judge, name="mock-j"), threshold=0.7)
    report = calibrate_evaluator(ev, samples)

    assert report.total_samples == 4
    assert report.judge_name == "mock-j"
    assert (report.tp, report.fp, report.tn, report.fn) == (1, 1, 1, 1)
    assert report.agreement_rate == pytest.approx(0.5)
    assert report.precision == pytest.approx(0.5)
    assert report.recall == pytest.approx(0.5)
    assert report.f1 == pytest.approx(0.5)
    assert report.cohens_kappa == pytest.approx(0.0)
    assert report.mae == pytest.approx(0.3875)
    assert report.rmse > 0.0

    console = Console(record=True, width=120)
    ConsoleReporter(console=console).render_calibration(report)
    rendered = console.export_text()
    assert "LLMeva Judge Calibration" in rendered
    assert "Confusion Matrix" in rendered
    assert "Disagreements (2)" in rendered


def test_calibrate_deterministic_and_cli_command(tmp_path: Path) -> None:
    golden = Path(__file__).resolve().parents[1] / "examples" / "datasets" / "calibration_golden.jsonl"
    out_json = tmp_path / "cal_report.json"

    res = runner.invoke(
        app,
        [
            "calibrate",
            "--dataset",
            str(golden),
            "--evaluator",
            "substring_match",
            "--tag",
            "accuracy",
            "--min-agreement",
            "0.75",
            "--min-f1",
            "0.6",
            "--output-json",
            str(out_json),
        ],
    )
    assert res.exit_code == 0
    assert "LLMeva Judge Calibration" in res.stdout
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total_samples"] == 4
    assert data["agreement_rate"] == pytest.approx(0.75)
    assert data["f1"] == pytest.approx(2 / 3, rel=1e-4)

    # Gate failure when min_agreement cannot be met
    bad_ds = tmp_path / "mismatch.jsonl"
    bad_ds.write_text(
        json.dumps({"id": "m1", "prompt": "Q", "expected": "A", "output": "B", "human_passed": True})
        + "\n",
        encoding="utf-8",
    )
    fail_res = runner.invoke(
        app,
        [
            "calibrate",
            "--dataset",
            str(bad_ds),
            "--evaluator",
            "exact_match",
            "--min-agreement",
            "0.9",
        ],
    )
    assert fail_res.exit_code == 1

    # Also verify direct SDK calibration with ExactMatch and PIILeakEvaluator
    em_rep = calibrate_evaluator(
        ExactMatch(),
        [{"id": "e1", "prompt": "Q", "expected": "Yes", "output": "yes", "human_score": 1.0}],
    )
    assert em_rep.agreement_rate == 1.0
    pii_rep = calibrate_evaluator(PIILeakEvaluator(), golden, tags=["safety"])
    assert pii_rep.total_samples == 4
    assert pii_rep.agreement_rate == pytest.approx(0.75)
