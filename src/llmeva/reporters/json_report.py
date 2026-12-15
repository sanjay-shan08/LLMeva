"""JSON report serialization, loading, and regression comparison."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from llmeva.models import EvalReport, PillarSummary


class MetricDelta(BaseModel):
    """Pass-rate and mean-score comparison for a single pillar or evaluator."""

    baseline_pass_rate: float = 0.0
    candidate_pass_rate: float = 0.0
    pass_rate_delta: float = 0.0
    baseline_mean_score: float = 0.0
    candidate_mean_score: float = 0.0
    mean_score_delta: float = 0.0


class CaseTransition(BaseModel):
    """A test case whose pass/fail outcome flipped between baseline and candidate."""

    case_id: str
    prompt: str
    baseline_passed: bool
    candidate_passed: bool
    failed_evaluators: list[str] = Field(default_factory=list)


class ReportComparison(BaseModel):
    """Structured regression and latency diff between two EvalReport runs."""

    baseline_target: str
    candidate_target: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    mean_latency_delta_ms: float
    latency_p95_delta_ms: float
    by_pillar: dict[str, MetricDelta] = Field(default_factory=dict)
    by_evaluator: dict[str, MetricDelta] = Field(default_factory=dict)
    regressions: list[CaseTransition] = Field(default_factory=list)
    improvements: list[CaseTransition] = Field(default_factory=list)
    has_regressions: bool = False


def _compute_deltas(
    baseline_map: dict[str, PillarSummary],
    candidate_map: dict[str, PillarSummary],
) -> dict[str, MetricDelta]:
    keys = sorted(set(baseline_map) | set(candidate_map))
    deltas: dict[str, MetricDelta] = {}
    for key in keys:
        base = baseline_map.get(key, PillarSummary())
        cand = candidate_map.get(key, PillarSummary())
        deltas[key] = MetricDelta(
            baseline_pass_rate=base.pass_rate,
            candidate_pass_rate=cand.pass_rate,
            pass_rate_delta=round(cand.pass_rate - base.pass_rate, 6),
            baseline_mean_score=base.mean_score,
            candidate_mean_score=cand.mean_score,
            mean_score_delta=round(cand.mean_score - base.mean_score, 6),
        )
    return deltas


class JsonReporter:
    """Serialize and load EvalReport artifacts as JSON."""

    @staticmethod
    def to_json(report: EvalReport, *, indent: int = 2) -> str:
        return report.model_dump_json(indent=indent)

    @staticmethod
    def write(report: EvalReport, path: str | Path, *, indent: int = 2) -> Path:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(JsonReporter.to_json(report, indent=indent), encoding="utf-8")
        return target_path

    @staticmethod
    def load(path: str | Path) -> EvalReport:
        source_path = Path(path)
        return EvalReport.model_validate_json(source_path.read_text(encoding="utf-8"))


def _resolve_report(report_or_path: EvalReport | str | Path) -> EvalReport:
    if isinstance(report_or_path, EvalReport):
        return report_or_path
    return JsonReporter.load(report_or_path)


def compare_reports(
    baseline: EvalReport | str | Path,
    candidate: EvalReport | str | Path,
) -> ReportComparison:
    """Compare a candidate EvalReport against a baseline to detect regressions."""
    base_rep = _resolve_report(baseline)
    cand_rep = _resolve_report(candidate)

    base_by_id = {res.case.id: res for res in base_rep.results}
    cand_by_id = {res.case.id: res for res in cand_rep.results}

    regressions: list[CaseTransition] = []
    improvements: list[CaseTransition] = []

    for case_id in sorted(set(base_by_id) & set(cand_by_id)):
        base_case = base_by_id[case_id]
        cand_case = cand_by_id[case_id]
        base_ok = bool(base_case.passed)
        cand_ok = bool(cand_case.passed)
        if base_ok and not cand_ok:
            regressions.append(
                CaseTransition(
                    case_id=case_id,
                    prompt=cand_case.case.prompt,
                    baseline_passed=True,
                    candidate_passed=False,
                    failed_evaluators=[m.evaluator for m in cand_case.metrics if not m.passed],
                )
            )
        elif not base_ok and cand_ok:
            improvements.append(
                CaseTransition(
                    case_id=case_id,
                    prompt=cand_case.case.prompt,
                    baseline_passed=False,
                    candidate_passed=True,
                )
            )

    pass_rate_delta = round(cand_rep.summary.pass_rate - base_rep.summary.pass_rate, 6)
    base_pillars = {str(k): v for k, v in base_rep.summary.by_pillar.items()}
    cand_pillars = {str(k): v for k, v in cand_rep.summary.by_pillar.items()}

    return ReportComparison(
        baseline_target=base_rep.target_name,
        candidate_target=cand_rep.target_name,
        baseline_pass_rate=base_rep.summary.pass_rate,
        candidate_pass_rate=cand_rep.summary.pass_rate,
        pass_rate_delta=pass_rate_delta,
        mean_latency_delta_ms=round(
            cand_rep.summary.mean_latency_ms - base_rep.summary.mean_latency_ms, 3
        ),
        latency_p95_delta_ms=round(
            cand_rep.summary.latency_p95_ms - base_rep.summary.latency_p95_ms, 3
        ),
        by_pillar=_compute_deltas(base_pillars, cand_pillars),
        by_evaluator=_compute_deltas(
            base_rep.summary.by_evaluator, cand_rep.summary.by_evaluator
        ),
        regressions=regressions,
        improvements=improvements,
        has_regressions=bool(regressions) or pass_rate_delta < 0.0,
    )
