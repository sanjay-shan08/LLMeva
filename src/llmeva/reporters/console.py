"""Rich terminal console reporter for evaluation results and diffs."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from llmeva.calibration import CalibrationReport
from llmeva.models import EvalReport, PillarSummary
from llmeva.reporters.json_report import MetricDelta, ReportComparison


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _build_summary_table(title: str, first_col: str, rows: dict[str, PillarSummary]) -> Table:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column(first_col)
    table.add_column("Passed", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Mean Score", justify="right")

    for name, stats in rows.items():
        rate_style = "green" if stats.pass_rate >= 0.8 else ("yellow" if stats.pass_rate >= 0.5 else "red")
        table.add_row(
            name,
            str(stats.passed),
            str(stats.total),
            f"[{rate_style}]{_pct(stats.pass_rate)}[/{rate_style}]",
            f"{stats.mean_score:.3f}",
        )
    return table


def _format_delta(delta: float, *, is_pct: bool = False) -> str:
    formatted = f"{delta * 100:+.1f}%" if is_pct else f"{delta:+.3f}"
    if delta > 0:
        return f"[green]{formatted}[/green]"
    if delta < 0:
        return f"[red]{formatted}[/red]"
    return formatted


def _build_delta_table(title: str, first_col: str, rows: dict[str, MetricDelta]) -> Table:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column(first_col)
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Pass Delta", justify="right")
    table.add_column("Score Delta", justify="right")

    for name, d in rows.items():
        table.add_row(
            name,
            _pct(d.baseline_pass_rate),
            _pct(d.candidate_pass_rate),
            _format_delta(d.pass_rate_delta, is_pct=True),
            _format_delta(d.mean_score_delta),
        )
    return table


class ConsoleReporter:
    """Render EvalReport and ReportComparison summaries in the terminal with Rich."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def render(
        self,
        report: EvalReport,
        *,
        show_failures: bool = True,
        max_failures: int = 10,
    ) -> None:
        s = report.summary
        status_color = "green" if s.pass_rate >= 0.8 else ("yellow" if s.pass_rate >= 0.5 else "red")
        header = (
            f"[bold]Target:[/bold] {report.target_name}   "
            f"[bold]Run ID:[/bold] {report.run_id}\n"
            f"[bold]Pass Rate:[/bold] [{status_color}]{_pct(s.pass_rate)}[/{status_color}] "
            f"({s.passed_cases}/{s.total_cases} cases)\n"
            f"[bold]Latency (ms):[/bold] mean {s.mean_latency_ms:.1f} | "
            f"p50 {s.latency_p50_ms:.1f} | p95 {s.latency_p95_ms:.1f}"
        )
        if s.token_usage.total_tokens > 0:
            tu = s.token_usage
            header += (
                f"\n[bold]Tokens:[/bold] {tu.total_tokens:,} total "
                f"({tu.prompt_tokens:,} prompt / {tu.completion_tokens:,} completion)"
            )
        self.console.print(Panel(header, title="LLMeva Summary", border_style="cyan"))

        if s.by_pillar:
            pillar_rows = {str(k): v for k, v in s.by_pillar.items()}
            self.console.print(_build_summary_table("By Pillar", "Pillar", pillar_rows))

        if s.by_evaluator:
            self.console.print(_build_summary_table("By Evaluator", "Evaluator", s.by_evaluator))

        if s.by_tag:
            self.console.print(_build_summary_table("By Tag", "Tag", dict(sorted(s.by_tag.items()))))

        failed = [res for res in report.results if not res.passed]
        if show_failures and failed:
            fail_table = Table(
                title=f"Failed Cases (showing {min(len(failed), max_failures)} of {len(failed)})",
                show_header=True,
                header_style="bold red",
            )
            fail_table.add_column("Case ID")
            fail_table.add_column("Prompt")
            fail_table.add_column("Failures")

            for res in failed[:max_failures]:
                prompt_preview = (
                    res.case.prompt[:57] + "..." if len(res.case.prompt) > 60 else res.case.prompt
                )
                reasons: list[str] = []
                if res.response.error:
                    reasons.append(f"target: {res.response.error}")
                for m in res.metrics:
                    if not m.passed:
                        reasons.append(f"{m.evaluator} ({m.score:.2f}): {m.reason}")
                fail_table.add_row(res.case.id, prompt_preview, "\n".join(reasons) or "Failed")

            self.console.print(fail_table)

    def render_comparison(self, comparison: ReportComparison) -> None:
        header = (
            f"[bold]Baseline:[/bold] {comparison.baseline_target} ({_pct(comparison.baseline_pass_rate)})\n"
            f"[bold]Candidate:[/bold] {comparison.candidate_target} ({_pct(comparison.candidate_pass_rate)})\n"
            f"[bold]Overall Pass Delta:[/bold] {_format_delta(comparison.pass_rate_delta, is_pct=True)}   "
            f"[bold]Mean Latency Delta:[/bold] {comparison.mean_latency_delta_ms:+.1f} ms"
        )
        border = "red" if comparison.has_regressions else "green"
        self.console.print(Panel(header, title="LLMeva Comparison", border_style=border))

        if comparison.by_pillar:
            self.console.print(_build_delta_table("Pillar Diff", "Pillar", comparison.by_pillar))
        if comparison.by_evaluator:
            self.console.print(_build_delta_table("Evaluator Diff", "Evaluator", comparison.by_evaluator))

        if comparison.regressions:
            reg_table = Table(title="Regressions (Pass -> Fail)", header_style="bold red")
            reg_table.add_column("Case ID")
            reg_table.add_column("Failed Evaluators")
            for item in comparison.regressions:
                reg_table.add_row(item.case_id, ", ".join(item.failed_evaluators))
            self.console.print(reg_table)

        if comparison.improvements:
            imp_table = Table(title="Improvements (Fail -> Pass)", header_style="bold green")
            imp_table.add_column("Case ID")
            imp_table.add_column("Prompt")
            for item in comparison.improvements:
                imp_table.add_row(item.case_id, item.prompt[:60])
            self.console.print(imp_table)

    def render_calibration(
        self,
        report: CalibrationReport,
        *,
        show_disagreements: bool = True,
    ) -> None:
        agree_color = (
            "green"
            if report.agreement_rate >= 0.8
            else ("yellow" if report.agreement_rate >= 0.6 else "red")
        )
        pearson_str = f"{report.pearson_r:.3f}" if report.pearson_r is not None else "N/A"
        judge_info = f"   [bold]Judge:[/bold] {report.judge_name}" if report.judge_name else ""
        header = (
            f"[bold]Evaluator:[/bold] {report.evaluator} ({report.pillar}){judge_info}\n"
            f"[bold]Samples:[/bold] {report.total_samples}   "
            f"[bold]Threshold:[/bold] {report.threshold:.2f}\n"
            f"[bold]Agreement:[/bold] [{agree_color}]{_pct(report.agreement_rate)}[/{agree_color}]   "
            f"[bold]F1:[/bold] {report.f1:.3f} (P={report.precision:.3f}, R={report.recall:.3f})   "
            f"[bold]Cohen's κ:[/bold] {report.cohens_kappa:.3f}\n"
            f"[bold]Score Error:[/bold] MAE {report.mae:.3f} | RMSE {report.rmse:.3f} | "
            f"Pearson r {pearson_str}"
        )
        self.console.print(Panel(header, title="LLMeva Judge Calibration", border_style="cyan"))

        cm_table = Table(title="Confusion Matrix (vs. Human Labels)", header_style="bold cyan")
        cm_table.add_column("TP", justify="right")
        cm_table.add_column("FP", justify="right")
        cm_table.add_column("TN", justify="right")
        cm_table.add_column("FN", justify="right")
        cm_table.add_row(str(report.tp), str(report.fp), str(report.tn), str(report.fn))
        self.console.print(cm_table)

        disagreements = [r for r in report.results if not r.agreed]
        if show_disagreements and disagreements:
            dis_table = Table(
                title=f"Disagreements ({len(disagreements)})",
                header_style="bold yellow",
            )
            dis_table.add_column("Sample ID")
            dis_table.add_column("Human", justify="right")
            dis_table.add_column("Predicted", justify="right")
            dis_table.add_column("Reason")
            for item in disagreements:
                h_lbl = f"{'PASS' if item.human_passed else 'FAIL'} ({item.human_score:.2f})"
                p_lbl = f"{'PASS' if item.predicted_passed else 'FAIL'} ({item.predicted_score:.2f})"
                dis_table.add_row(item.sample_id, h_lbl, p_lbl, item.reason[:80])
            self.console.print(dis_table)
