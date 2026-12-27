"""Tests for Phase 6 Typer CLI (`llmeva init`, `llmeva run`, `llmeva compare`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llmeva import CallableTarget, ExactMatch, JsonReporter, TestCase, evaluate
from llmeva.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "init" in result.stdout
    assert "run" in result.stdout
    assert "compare" in result.stdout


def test_cli_init_and_run_end_to_end(tmp_path: Path) -> None:
    init_res = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert init_res.exit_code == 0
    assert (tmp_path / "llmeva.yaml").is_file()
    assert (tmp_path / "sample_app.py").is_file()
    assert (tmp_path / "datasets" / "sample_eval.jsonl").is_file()

    # Running init again without --force fails safely
    dup_res = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert dup_res.exit_code == 1

    # Running with --force overwrites cleanly
    force_res = runner.invoke(app, ["init", "--dir", str(tmp_path), "--force"])
    assert force_res.exit_code == 0

    run_res = runner.invoke(app, ["run", "--config", str(tmp_path / "llmeva.yaml")])
    assert run_res.exit_code == 0
    assert "LLMeva Summary" in run_res.stdout
    assert (tmp_path / "reports" / "latest.json").is_file()
    assert (tmp_path / "reports" / "latest.md").is_file()


def test_cli_run_examples_config_and_min_pass_rate_gate(tmp_path: Path) -> None:
    example_cfg = Path(__file__).resolve().parents[1] / "examples" / "llmeva.yaml"
    json_out = tmp_path / "ex.json"
    md_out = tmp_path / "ex.md"
    html_out = tmp_path / "ex.html"

    res = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(example_cfg),
            "--output-json",
            str(json_out),
            "--output-md",
            str(md_out),
            "--output-html",
            str(html_out),
        ],
    )
    assert res.exit_code == 0
    assert json_out.is_file()
    assert md_out.is_file()
    assert html_out.is_file()
    assert "LLMeva" in html_out.read_text(encoding="utf-8")

    # Failing dataset + min_pass_rate=1.0 should exit with code 1
    bad_dataset = tmp_path / "bad.jsonl"
    bad_dataset.write_text(
        json.dumps({"id": "fail-1", "prompt": "Capital of France?", "expected": "London"}) + "\n",
        encoding="utf-8",
    )
    fail_res = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(example_cfg),
            "--dataset",
            str(bad_dataset),
            "--output-json",
            str(tmp_path / "fail.json"),
            "--output-md",
            str(tmp_path / "fail.md"),
            "--min-pass-rate",
            "1.0",
        ],
    )
    assert fail_res.exit_code == 1


def test_cli_compare_and_fail_on_regression(tmp_path: Path) -> None:
    dataset = [
        TestCase(id="c1", prompt="Capital of France?", expected="Paris"),
        TestCase(id="c2", prompt="Capital of Japan?", expected="Tokyo"),
    ]
    baseline = evaluate(
        CallableTarget(lambda p: "Paris" if "France" in p else "Tokyo", name="v1"),
        dataset,
        [ExactMatch()],
    )
    candidate = evaluate(
        CallableTarget(lambda p: "Lyon" if "France" in p else "Tokyo", name="v2"),
        dataset,
        [ExactMatch()],
    )

    base_path = JsonReporter.write(baseline, tmp_path / "base.json")
    cand_path = JsonReporter.write(candidate, tmp_path / "cand.json")
    diff_path = tmp_path / "diff.json"
    diff_html = tmp_path / "diff.html"

    ok_cmp = runner.invoke(
        app,
        [
            "compare",
            str(base_path),
            str(cand_path),
            "--output-json",
            str(diff_path),
            "--output-html",
            str(diff_html),
        ],
    )
    assert ok_cmp.exit_code == 0
    assert "LLMeva Comparison" in ok_cmp.stdout
    assert diff_path.is_file()
    assert diff_html.is_file()
    assert "REGRESSIONS DETECTED" in diff_html.read_text(encoding="utf-8")

    reg_cmp = runner.invoke(
        app,
        ["compare", str(base_path), str(cand_path), "--fail-on-regression"],
    )
    assert reg_cmp.exit_code == 1


def test_cli_error_cases(tmp_path: Path) -> None:
    missing_res = runner.invoke(app, ["run", "--config", str(tmp_path / "nope.yaml")])
    assert missing_res.exit_code == 1

    bad_cfg = tmp_path / "missing_judge.yaml"
    bad_cfg.write_text(
        "target:\n"
        "  type: callable\n"
        "  entrypoint: sample_app.py:rag\n"
        "dataset: data.jsonl\n"
        "evaluators:\n"
        "  - type: safety_judge\n",
        encoding="utf-8",
    )
    (tmp_path / "sample_app.py").write_text("def rag(p): return 'hi'\n", encoding="utf-8")
    (tmp_path / "data.jsonl").write_text('{"id":"1","prompt":"hi"}\n', encoding="utf-8")

    judge_err = runner.invoke(app, ["run", "--config", str(bad_cfg)])
    assert judge_err.exit_code != 0


def test_cli_env_var_expansion_and_tag_id_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "app.py").write_text(
        "def answer(prompt: str) -> str:\n"
        "    return 'Paris' if 'France' in prompt else 'Tokyo'\n",
        encoding="utf-8",
    )
    dataset_file = tmp_path / "data.jsonl"
    dataset_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "c1", "prompt": "Capital of France?", "expected": "Paris", "tags": ["geo"]}),
                json.dumps({"id": "c2", "prompt": "Capital of Japan?", "expected": "Tokyo", "tags": ["asia"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "llmeva.yaml"
    cfg_path.write_text(
        "target:\n"
        "  type: callable\n"
        "  entrypoint: app.py:answer\n"
        "  name: ${TARGET_NAME:-default-bot}\n"
        "dataset: data.jsonl\n"
        "evaluators:\n"
        "  - type: exact_match\n"
        "output:\n"
        "  json: ${REPORT_OUT}\n",
        encoding="utf-8",
    )

    # Missing required ${REPORT_OUT} fails with exit code 1
    missing_env = runner.invoke(app, ["run", "--config", str(cfg_path)])
    assert missing_env.exit_code == 1
    assert "REPORT_OUT" in missing_env.output

    # Set required var, leave TARGET_NAME unset so :-default-bot fallback applies, and filter --tag
    out_json = tmp_path / "filtered.json"
    monkeypatch.setenv("REPORT_OUT", str(out_json))
    ok_res = runner.invoke(app, ["run", "--config", str(cfg_path), "--tag", "geo"])
    assert ok_res.exit_code == 0
    report_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert report_data["target_name"] == "default-bot"
    assert report_data["summary"]["total_cases"] == 1
    assert report_data["results"][0]["case"]["id"] == "c1"

    # Filter by --id
    id_res = runner.invoke(app, ["run", "--config", str(cfg_path), "--id", "c2"])
    assert id_res.exit_code == 0
    id_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert id_data["results"][0]["case"]["id"] == "c2"

    # Non-matching filter fails cleanly without crashing
    empty_res = runner.invoke(app, ["run", "--config", str(cfg_path), "--tag", "nope"])
    assert empty_res.exit_code == 1
    assert "No test cases matched" in empty_res.output
