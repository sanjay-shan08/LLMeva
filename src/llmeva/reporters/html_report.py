"""Self-contained interactive HTML report generator for LLMeva."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from llmeva.models import CaseResult, EvalReport, MetricResult, PillarSummary
from llmeva.reporters.json_report import MetricDelta, ReportComparison


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _tone(rate: float) -> str:
    if rate >= 0.8:
        return "good"
    if rate >= 0.5:
        return "warn"
    return "bad"


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _fmt_delta(value: float, *, is_pct: bool = False) -> tuple[str, str]:
    text = f"{value * 100:+.1f}%" if is_pct else f"{value:+.3f}"
    if value > 0:
        return text, "good"
    if value < 0:
        return text, "bad"
    return text, "neutral"


def _base_css() -> str:
    return """
:root {
  --bg: #0b1020;
  --surface: #121a2f;
  --surface-2: #192340;
  --border: #273457;
  --text: #e6ecf8;
  --muted: #93a4c7;
  --accent: #60a5fa;
  --good: #22c55e;
  --good-bg: rgba(34, 197, 94, 0.14);
  --warn: #f59e0b;
  --warn-bg: rgba(245, 158, 11, 0.14);
  --bad: #ef4444;
  --bad-bg: rgba(239, 68, 68, 0.14);
  --neutral-bg: rgba(148, 163, 184, 0.14);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}
.container { max-width: 1220px; margin: 0 auto; padding: 28px 20px 56px; }
header.topbar {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 16px; margin-bottom: 24px; padding-bottom: 18px; border-bottom: 1px solid var(--border);
}
.brand { display: flex; align-items: center; gap: 12px; }
.logo {
  background: linear-gradient(135deg, #3b82f6, #8b5cf6);
  color: #fff; font-weight: 800; font-size: 14px; letter-spacing: 0.06em;
  padding: 6px 10px; border-radius: 8px;
}
h1 { margin: 0; font-size: 22px; font-weight: 700; }
.meta { color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 14px; }
.meta code {
  background: var(--surface); border: 1px solid var(--border); padding: 2px 7px;
  border-radius: 6px; color: var(--text); font-size: 12px;
}
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px; margin-bottom: 24px;
}
.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 16px 18px;
}
.kpi-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi-val { font-size: 28px; font-weight: 700; margin-top: 6px; }
.kpi-sub { color: var(--muted); font-size: 12px; margin-top: 4px; }
.kpi-ring { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.good { color: var(--good); }
.warn { color: var(--warn); }
.bad { color: var(--bad); }
.neutral { color: var(--muted); }
.section-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 16px; margin-bottom: 28px;
}
.section-title { margin: 0 0 12px; font-size: 15px; font-weight: 600; color: var(--text); }
.bar-row { margin-bottom: 12px; }
.bar-row:last-child { margin-bottom: 0; }
.bar-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; gap: 8px; }
.bar-track { height: 8px; background: var(--surface-2); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.bar-fill.good { background: var(--good); }
.bar-fill.warn { background: var(--warn); }
.bar-fill.bad { background: var(--bad); }
.toolbar {
  display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
  margin-bottom: 14px;
}
.filter-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
button.pill-btn {
  background: var(--surface); color: var(--muted); border: 1px solid var(--border);
  padding: 6px 12px; border-radius: 999px; cursor: pointer; font-size: 13px; font-weight: 500;
}
button.pill-btn.active {
  background: var(--accent); color: #081022; border-color: var(--accent); font-weight: 600;
}
input.search, select.select {
  background: var(--surface); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 7px 11px; font-size: 13px;
}
input.search { min-width: 240px; }
.case-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 10px; margin-bottom: 10px; overflow: hidden;
}
.case-card > summary {
  list-style: none; cursor: pointer; padding: 12px 16px;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
}
.case-card > summary::-webkit-details-marker { display: none; }
.case-card > summary:hover { background: var(--surface-2); }
.case-left { display: flex; align-items: center; gap: 10px; min-width: 0; flex: 1; }
.case-prompt {
  font-size: 14px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.case-right { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.badge {
  display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 600;
  padding: 2px 8px; border-radius: 999px; border: 1px solid transparent;
}
.badge.good { background: var(--good-bg); color: var(--good); border-color: rgba(34,197,94,0.3); }
.badge.warn { background: var(--warn-bg); color: var(--warn); border-color: rgba(245,158,11,0.3); }
.badge.bad { background: var(--bad-bg); color: var(--bad); border-color: rgba(239,68,68,0.3); }
.badge.neutral { background: var(--neutral-bg); color: var(--muted); border-color: var(--border); }
.case-body {
  padding: 14px 16px 16px; border-top: 1px solid var(--border); background: #0e1528;
  display: grid; gap: 12px;
}
.block-label {
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted);
  margin-bottom: 4px;
}
pre.codebox {
  margin: 0; background: var(--surface); border: 1px solid var(--border);
  padding: 10px 12px; border-radius: 8px; font-size: 12.5px; white-space: pre-wrap;
  word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td {
  text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top;
}
th { color: var(--muted); font-size: 12px; font-weight: 600; text-transform: uppercase; }
td.num, th.num { text-align: right; }
.hidden { display: none !important; }
.empty-msg { color: var(--muted); text-align: center; padding: 24px; font-size: 14px; }
"""


def _render_ring_svg(pass_rate: float) -> str:
    tone = _tone(pass_rate)
    color = {"good": "#22c55e", "warn": "#f59e0b", "bad": "#ef4444"}[tone]
    radius = 24
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - max(0.0, min(1.0, pass_rate)))
    return (
        f'<svg width="60" height="60" viewBox="0 0 60 60" aria-hidden="true">'
        f'<circle cx="30" cy="30" r="{radius}" fill="none" stroke="#192340" stroke-width="6"/>'
        f'<circle cx="30" cy="30" r="{radius}" fill="none" stroke="{color}" stroke-width="6" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{offset:.2f}" transform="rotate(-90 30 30)"/>'
        f"</svg>"
    )


def _render_breakdown_card(title: str, rows: dict[str, PillarSummary]) -> str:
    if not rows:
        return ""
    items: list[str] = []
    for name, stats in rows.items():
        tone = _tone(stats.pass_rate)
        pct = _fmt_pct(stats.pass_rate)
        width = max(0.0, min(100.0, stats.pass_rate * 100.0))
        items.append(
            '<div class="bar-row">'
            '<div class="bar-head">'
            f"<span><strong>{_esc(name)}</strong></span>"
            f'<span class="muted">{stats.passed}/{stats.total} · '
            f'<span class="{tone}">{pct}</span> · mean {stats.mean_score:.3f}</span>'
            "</div>"
            '<div class="bar-track">'
            f'<div class="bar-fill {tone}" style="width:{width:.1f}%"></div>'
            "</div>"
            "</div>"
        )
    return (
        f'<div class="card"><h2 class="section-title">{_esc(title)}</h2>'
        + "".join(items)
        + "</div>"
    )


def _render_metric_row(metric: MetricResult) -> str:
    tone = "good" if metric.passed else "bad"
    label = "PASS" if metric.passed else "FAIL"
    details_html = ""
    if metric.details:
        formatted = json.dumps(metric.details, indent=2, ensure_ascii=False)
        details_html = f'<pre class="codebox" style="margin-top:6px;">{_esc(formatted)}</pre>'
    reason_text = metric.reason or (metric.error or "")
    return (
        "<tr>"
        f"<td><code>{_esc(metric.evaluator)}</code></td>"
        f"<td>{_esc(metric.pillar)}</td>"
        f'<td class="num">{metric.score:.3f} <span class="muted">/ {metric.threshold:.2f}</span></td>'
        f'<td><span class="badge {tone}">{label}</span></td>'
        f"<td>{_esc(reason_text)}{details_html}</td>"
        "</tr>"
    )


def _render_case_card(case_res: CaseResult) -> str:
    case = case_res.case
    resp = case_res.response
    status = "passed" if case_res.passed else "failed"
    status_tone = "good" if case_res.passed else "bad"
    status_label = "PASS" if case_res.passed else "FAIL"
    pillars = sorted({m.pillar for m in case_res.metrics})

    tag_pills = "".join(f'<span class="badge neutral">{_esc(t)}</span>' for t in case.tags)
    metric_pills = "".join(
        f'<span class="badge {"good" if m.passed else "bad"}">'
        f"{_esc(m.evaluator)} {m.score:.2f}</span>"
        for m in case_res.metrics
    )

    merged_contexts: list[str] = []
    seen_ctx: set[str] = set()
    for ctx in [*case.contexts, *resp.contexts]:
        if ctx not in seen_ctx:
            seen_ctx.add(ctx)
            merged_contexts.append(ctx)

    expected_html = ""
    if case.expected is not None:
        exp_str = (
            json.dumps(case.expected, indent=2, ensure_ascii=False)
            if isinstance(case.expected, (dict, list))
            else str(case.expected)
        )
        expected_html = (
            '<div><div class="block-label">Expected</div>'
            f'<pre class="codebox">{_esc(exp_str)}</pre></div>'
        )

    contexts_html = ""
    if merged_contexts:
        ctx_text = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(merged_contexts, start=1))
        contexts_html = (
            '<div><div class="block-label">Retrieved / Provided Contexts</div>'
            f'<pre class="codebox">{_esc(ctx_text)}</pre></div>'
        )

    error_html = ""
    if resp.error:
        error_html = (
            '<div><div class="block-label">Target Error</div>'
            f'<pre class="codebox bad">{_esc(resp.error)}</pre></div>'
        )

    metrics_table = ""
    if case_res.metrics:
        rows = "".join(_render_metric_row(m) for m in case_res.metrics)
        metrics_table = (
            '<div><div class="block-label">Evaluator Verdicts</div>'
            "<table><thead><tr>"
            "<th>Evaluator</th><th>Pillar</th><th class=\"num\">Score / Threshold</th>"
            "<th>Status</th><th>Reason &amp; Details</th>"
            f"</tr></thead><tbody>{rows}</tbody></table></div>"
        )

    search_blob = " ".join(
        [case.id, case.prompt, resp.output, *case.tags, *pillars]
    ).lower()
    open_attr = " open" if not case_res.passed else ""

    return (
        f'<details class="case-card"{open_attr} '
        f'data-status="{status}" '
        f'data-pillars="{_esc(",".join(pillars))}" '
        f'data-search="{_esc(search_blob)}">'
        "<summary>"
        '<div class="case-left">'
        f'<span class="badge {status_tone}">{status_label}</span>'
        f'<span class="badge neutral">{_esc(case.id)}</span>'
        f'<span class="case-prompt">{_esc(case.prompt)}</span>'
        "</div>"
        '<div class="case-right">'
        f"{tag_pills}{metric_pills}"
        f'<span class="badge neutral">{resp.latency_ms:.1f} ms</span>'
        "</div>"
        "</summary>"
        '<div class="case-body">'
        f'<div><div class="block-label">Prompt</div><pre class="codebox">{_esc(case.prompt)}</pre></div>'
        f'<div><div class="block-label">Model Output</div><pre class="codebox">{_esc(resp.output or "(empty)")}</pre></div>'
        f"{error_html}{expected_html}{contexts_html}{metrics_table}"
        "</div>"
        "</details>"
    )


def _render_delta_table(title: str, first_col: str, rows: dict[str, MetricDelta]) -> str:
    if not rows:
        return ""
    body_rows: list[str] = []
    for name, d in rows.items():
        pass_txt, pass_tone = _fmt_delta(d.pass_rate_delta, is_pct=True)
        score_txt, score_tone = _fmt_delta(d.mean_score_delta)
        body_rows.append(
            "<tr>"
            f"<td><code>{_esc(name)}</code></td>"
            f'<td class="num">{_fmt_pct(d.baseline_pass_rate)}</td>'
            f'<td class="num">{_fmt_pct(d.candidate_pass_rate)}</td>'
            f'<td class="num"><span class="badge {pass_tone}">{pass_txt}</span></td>'
            f'<td class="num"><span class="badge {score_tone}">{score_txt}</span></td>'
            "</tr>"
        )
    return (
        f'<div class="card"><h2 class="section-title">{_esc(title)}</h2>'
        "<table><thead><tr>"
        f'<th>{_esc(first_col)}</th><th class="num">Baseline</th>'
        '<th class="num">Candidate</th><th class="num">Pass Δ</th><th class="num">Score Δ</th>'
        f"</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"
    )


class HtmlReporter:
    """Render self-contained interactive HTML reports for runs and comparisons."""

    @staticmethod
    def render(report: EvalReport) -> str:
        s = report.summary
        tone = _tone(s.pass_rate)
        tu = s.token_usage
        tokens_val = f"{tu.total_tokens:,}" if tu.total_tokens > 0 else "N/A"
        tokens_sub = (
            f"{tu.prompt_tokens:,} prompt / {tu.completion_tokens:,} completion"
            if tu.total_tokens > 0
            else "No token usage reported"
        )

        pillars_sorted = {str(k): v for k, v in sorted(s.by_pillar.items())}
        pillar_options = "".join(
            f'<option value="{_esc(p)}">{_esc(p)}</option>' for p in pillars_sorted
        )
        breakdowns = (
            _render_breakdown_card("By Pillar", pillars_sorted)
            + _render_breakdown_card("By Evaluator", s.by_evaluator)
            + _render_breakdown_card("By Tag", dict(sorted(s.by_tag.items())))
        )
        case_cards = "".join(_render_case_card(r) for r in report.results)

        script = """
(function () {
  var activeStatus = "all";
  var buttons = document.querySelectorAll("[data-filter-status]");
  var pillarSelect = document.getElementById("pillar-filter");
  var searchInput = document.getElementById("case-search");
  var countEl = document.getElementById("visible-count");
  var emptyEl = document.getElementById("empty-cases");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".case-card"));

  function applyFilters() {
    var pillar = pillarSelect ? pillarSelect.value : "all";
    var query = (searchInput ? searchInput.value : "").trim().toLowerCase();
    var shown = 0;
    cards.forEach(function (card) {
      var st = card.getAttribute("data-status");
      var ps = (card.getAttribute("data-pillars") || "").split(",");
      var text = card.getAttribute("data-search") || "";
      var okStatus = activeStatus === "all" || st === activeStatus;
      var okPillar = pillar === "all" || ps.indexOf(pillar) !== -1;
      var okQuery = !query || text.indexOf(query) !== -1;
      var visible = okStatus && okPillar && okQuery;
      card.classList.toggle("hidden", !visible);
      if (visible) shown += 1;
    });
    if (countEl) countEl.textContent = "Showing " + shown + " of " + cards.length + " cases";
    if (emptyEl) emptyEl.classList.toggle("hidden", shown > 0);
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeStatus = btn.getAttribute("data-filter-status");
      buttons.forEach(function (b) { b.classList.toggle("active", b === btn); });
      applyFilters();
    });
  });
  if (pillarSelect) pillarSelect.addEventListener("change", applyFilters);
  if (searchInput) searchInput.addEventListener("input", applyFilters);
  applyFilters();
})();
"""

        return (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            '<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>LLMeva Report — {_esc(report.target_name)}</title>\n"
            f"<style>{_base_css()}</style>\n</head>\n<body>\n"
            '<div class="container">\n'
            '<header class="topbar">\n'
            '<div class="brand"><span class="logo">LLMeva</span>'
            f"<h1>{_esc(report.target_name)}</h1></div>\n"
            '<div class="meta">'
            f"<span>Run ID: <code>{_esc(report.run_id)}</code></span>"
            f"<span>Created: <code>{_esc(report.created_at.strftime('%Y-%m-%d %H:%M:%S UTC'))}</code></span>"
            "</div>\n</header>\n"
            '<section class="kpi-grid">\n'
            '<div class="card kpi-ring">'
            f'<div><div class="kpi-label">Pass Rate</div>'
            f'<div class="kpi-val {tone}">{_fmt_pct(s.pass_rate)}</div>'
            f'<div class="kpi-sub">{s.passed_cases} / {s.total_cases} cases passed</div></div>'
            f"{_render_ring_svg(s.pass_rate)}</div>\n"
            '<div class="card"><div class="kpi-label">Failed Cases</div>'
            f'<div class="kpi-val {"good" if s.failed_cases == 0 else "bad"}">{s.failed_cases}</div>'
            f'<div class="kpi-sub">Total evaluated: {s.total_cases}</div></div>\n'
            '<div class="card"><div class="kpi-label">Latency (ms)</div>'
            f'<div class="kpi-val">{s.mean_latency_ms:.1f}</div>'
            f'<div class="kpi-sub">p50 {s.latency_p50_ms:.1f} ms · p95 {s.latency_p95_ms:.1f} ms</div></div>\n'
            '<div class="card"><div class="kpi-label">Token Usage</div>'
            f'<div class="kpi-val">{tokens_val}</div>'
            f'<div class="kpi-sub">{tokens_sub}</div></div>\n'
            "</section>\n"
            f'<section class="section-grid">{breakdowns}</section>\n'
            "<section>\n"
            '<div class="toolbar">\n'
            '<div class="filter-group">'
            '<button class="pill-btn active" data-filter-status="all">All</button>'
            '<button class="pill-btn" data-filter-status="failed">Failed</button>'
            '<button class="pill-btn" data-filter-status="passed">Passed</button>'
            '<select id="pillar-filter" class="select">'
            '<option value="all">All Pillars</option>'
            f"{pillar_options}</select>"
            '<input id="case-search" class="search" type="search" '
            'placeholder="Filter by case ID, prompt, output, tag...">\n'
            "</div>\n"
            '<div id="visible-count" class="meta"></div>\n'
            "</div>\n"
            f"{case_cards}"
            '<div id="empty-cases" class="empty-msg hidden">No cases match the current filter.</div>'
            "</section>\n"
            "</div>\n"
            f"<script>{script}</script>\n"
            "</body>\n</html>\n"
        )

    @staticmethod
    def write(report: EvalReport, path: str | Path) -> Path:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(HtmlReporter.render(report), encoding="utf-8")
        return target_path

    @staticmethod
    def render_comparison(
        comparison: ReportComparison,
        *,
        baseline: EvalReport | None = None,
        candidate: EvalReport | None = None,
    ) -> str:
        pass_txt, pass_tone = _fmt_delta(comparison.pass_rate_delta, is_pct=True)
        lat_sign = f"{comparison.mean_latency_delta_ms:+.1f} ms"
        p95_sign = f"{comparison.latency_p95_delta_ms:+.1f} ms"
        status_label = "REGRESSIONS DETECTED" if comparison.has_regressions else "NO REGRESSIONS"
        status_tone = "bad" if comparison.has_regressions else "good"

        base_cases = {r.case.id: r for r in baseline.results} if baseline else {}
        cand_cases = {r.case.id: r for r in candidate.results} if candidate else {}

        def _transition_cards(items: list[Any], *, is_regression: bool) -> str:
            if not items:
                return '<div class="empty-msg">None</div>'
            cards: list[str] = []
            tone = "bad" if is_regression else "good"
            for item in items:
                eval_pills = "".join(
                    f'<span class="badge bad">{_esc(e)}</span>'
                    for e in item.failed_evaluators
                )
                extra = ""
                b_res = base_cases.get(item.case_id)
                c_res = cand_cases.get(item.case_id)
                if b_res and c_res:
                    extra = (
                        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px;">'
                        f'<div><div class="block-label">Baseline Output</div>'
                        f'<pre class="codebox">{_esc(b_res.response.output)}</pre></div>'
                        f'<div><div class="block-label">Candidate Output</div>'
                        f'<pre class="codebox">{_esc(c_res.response.output)}</pre></div>'
                        "</div>"
                    )
                cards.append(
                    '<div class="card" style="margin-bottom:10px;">'
                    '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">'
                    f'<div><span class="badge {tone}">{_esc(item.case_id)}</span> '
                    f"<strong>{_esc(item.prompt)}</strong></div>"
                    f"<div>{eval_pills}</div>"
                    "</div>"
                    f"{extra}</div>"
                )
            return "".join(cards)

        diff_tables = (
            _render_delta_table("Pillar Diff", "Pillar", comparison.by_pillar)
            + _render_delta_table("Evaluator Diff", "Evaluator", comparison.by_evaluator)
        )

        return (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            '<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>LLMeva Comparison — {_esc(comparison.baseline_target)} vs "
            f"{_esc(comparison.candidate_target)}</title>\n"
            f"<style>{_base_css()}</style>\n</head>\n<body>\n"
            '<div class="container">\n'
            '<header class="topbar">\n'
            '<div class="brand"><span class="logo">LLMeva</span>'
            f"<h1>{_esc(comparison.baseline_target)} → {_esc(comparison.candidate_target)}</h1></div>\n"
            f'<div><span class="badge {status_tone}">{status_label}</span></div>\n'
            "</header>\n"
            '<section class="kpi-grid">\n'
            '<div class="card"><div class="kpi-label">Baseline Pass Rate</div>'
            f'<div class="kpi-val">{_fmt_pct(comparison.baseline_pass_rate)}</div>'
            f'<div class="kpi-sub">{_esc(comparison.baseline_target)}</div></div>\n'
            '<div class="card"><div class="kpi-label">Candidate Pass Rate</div>'
            f'<div class="kpi-val">{_fmt_pct(comparison.candidate_pass_rate)}</div>'
            f'<div class="kpi-sub">{_esc(comparison.candidate_target)}</div></div>\n'
            '<div class="card"><div class="kpi-label">Pass Rate Delta</div>'
            f'<div class="kpi-val {pass_tone}">{pass_txt}</div>'
            f'<div class="kpi-sub">Regressions: {len(comparison.regressions)} · '
            f'Improvements: {len(comparison.improvements)}</div></div>\n'
            '<div class="card"><div class="kpi-label">Mean Latency Delta</div>'
            f'<div class="kpi-val">{lat_sign}</div>'
            f'<div class="kpi-sub">p95 delta: {p95_sign}</div></div>\n'
            "</section>\n"
            f'<section class="section-grid">{diff_tables}</section>\n'
            '<section style="margin-bottom:24px;">'
            '<h2 class="section-title">Regressions (Pass → Fail)</h2>'
            f"{_transition_cards(comparison.regressions, is_regression=True)}"
            "</section>\n"
            "<section>"
            '<h2 class="section-title">Improvements (Fail → Pass)</h2>'
            f"{_transition_cards(comparison.improvements, is_regression=False)}"
            "</section>\n"
            "</div>\n</body>\n</html>\n"
        )

    @staticmethod
    def write_comparison(
        comparison: ReportComparison,
        path: str | Path,
        *,
        baseline: EvalReport | None = None,
        candidate: EvalReport | None = None,
    ) -> Path:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            HtmlReporter.render_comparison(comparison, baseline=baseline, candidate=candidate),
            encoding="utf-8",
        )
        return target_path
