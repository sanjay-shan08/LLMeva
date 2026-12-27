"""Markdown report generator for sharing evaluation results."""

from __future__ import annotations

from pathlib import Path

from llmeva.models import EvalReport


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


class MarkdownReporter:
    """Render an EvalReport as GitHub-flavored Markdown."""

    @staticmethod
    def render(report: EvalReport, *, include_failures: bool = True) -> str:
        s = report.summary
        lines: list[str] = [
            f"# LLMeva Report — `{report.target_name}`",
            "",
            f"- **Run ID:** `{report.run_id}`",
            f"- **Created:** {report.created_at.isoformat()}",
            f"- **Pass Rate:** **{s.pass_rate * 100:.1f}%** ({s.passed_cases}/{s.total_cases} cases)",
            f"- **Latency (ms):** mean `{s.mean_latency_ms:.1f}` | p50 `{s.latency_p50_ms:.1f}` | p95 `{s.latency_p95_ms:.1f}`",
        ]
        if s.token_usage.total_tokens > 0:
            tu = s.token_usage
            lines.append(
                f"- **Tokens:** `{tu.total_tokens:,}` total "
                f"(`{tu.prompt_tokens:,}` prompt / `{tu.completion_tokens:,}` completion)"
            )
        lines.append("")

        if s.by_pillar:
            lines.extend(
                [
                    "## By Pillar",
                    "",
                    "| Pillar | Passed | Total | Pass Rate | Mean Score |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for pillar, stats in s.by_pillar.items():
                lines.append(
                    f"| {pillar} | {stats.passed} | {stats.total} | "
                    f"{stats.pass_rate * 100:.1f}% | {stats.mean_score:.3f} |"
                )
            lines.append("")

        if s.by_evaluator:
            lines.extend(
                [
                    "## By Evaluator",
                    "",
                    "| Evaluator | Passed | Total | Pass Rate | Mean Score |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for name, stats in s.by_evaluator.items():
                lines.append(
                    f"| `{name}` | {stats.passed} | {stats.total} | "
                    f"{stats.pass_rate * 100:.1f}% | {stats.mean_score:.3f} |"
                )
            lines.append("")

        if s.by_tag:
            lines.extend(
                [
                    "## By Tag",
                    "",
                    "| Tag | Passed | Total | Pass Rate | Mean Score |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for tag, stats in sorted(s.by_tag.items()):
                lines.append(
                    f"| `{tag}` | {stats.passed} | {stats.total} | "
                    f"{stats.pass_rate * 100:.1f}% | {stats.mean_score:.3f} |"
                )
            lines.append("")

        failed = [res for res in report.results if not res.passed]
        if include_failures and failed:
            lines.extend(["## Failed Cases", ""])
            for res in failed:
                lines.append(f"### `{res.case.id}` — {_escape_cell(res.case.prompt[:100])}")
                if res.response.error:
                    lines.append(f"- **Target Error:** {_escape_cell(res.response.error)}")
                for m in res.metrics:
                    if not m.passed:
                        lines.append(
                            f"- **`{m.evaluator}`** ({m.pillar}): score `{m.score:.3f}` "
                            f"(threshold `{m.threshold:.3f}`) — {_escape_cell(m.reason)}"
                        )
                lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    @staticmethod
    def write(
        report: EvalReport,
        path: str | Path,
        *,
        include_failures: bool = True,
    ) -> Path:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            MarkdownReporter.render(report, include_failures=include_failures),
            encoding="utf-8",
        )
        return target_path
