"""Self-contained interactive Claymorphism HTML report generator for LLMeva."""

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
  --bg: #f4ede2;
  --bg-accent: #ebdfd0;
  --clay: #fbf6ee;
  --clay-soft: #f2e8d9;
  --clay-deep: #e6d7c3;
  --border: rgba(114, 47, 55, 0.14);
  --maroon: #6b1d2f;
  --maroon-dark: #4b111f;
  --maroon-light: #8e3246;
  --maroon-tint: rgba(107, 29, 47, 0.10);
  --text: #2e191e;
  --muted: #6e555a;
  --good: #1f6f50;
  --good-bg: rgba(31, 111, 80, 0.13);
  --warn: #a15c07;
  --warn-bg: rgba(161, 92, 7, 0.14);
  --bad: #9e1b32;
  --bad-bg: rgba(158, 27, 50, 0.14);
  --neutral-bg: rgba(110, 85, 90, 0.12);
  --clay-shadow:
    10px 14px 28px rgba(84, 34, 44, 0.11),
    -4px -4px 14px rgba(255, 255, 255, 0.80),
    inset 2px 3px 6px rgba(255, 255, 255, 0.90),
    inset -3px -5px 12px rgba(186, 165, 140, 0.28);
  --clay-shadow-sm:
    5px 7px 15px rgba(84, 34, 44, 0.10),
    -2px -2px 8px rgba(255, 255, 255, 0.78),
    inset 1px 2px 4px rgba(255, 255, 255, 0.88),
    inset -2px -3px 7px rgba(186, 165, 140, 0.24);
  --clay-inset:
    inset 3px 4px 8px rgba(150, 126, 102, 0.24),
    inset -2px -3px 6px rgba(255, 255, 255, 0.85);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
  background:
    radial-gradient(circle at 12% 8%, rgba(107, 29, 47, 0.08), transparent 36%),
    radial-gradient(circle at 88% 14%, rgba(180, 130, 96, 0.14), transparent 38%),
    linear-gradient(160deg, var(--bg) 0%, var(--bg-accent) 100%);
  color: var(--text);
  line-height: 1.55;
  min-height: 100vh;
}
.container { max-width: 1240px; margin: 0 auto; padding: 28px 20px 64px; }
.clay {
  background: linear-gradient(145deg, var(--clay), var(--clay-soft));
  border: 1px solid var(--border);
  border-radius: 24px;
  box-shadow: var(--clay-shadow);
}
header.topbar {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 16px; margin-bottom: 24px; padding: 18px 24px;
}
.brand { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.logo {
  background: linear-gradient(145deg, var(--maroon-light), var(--maroon-dark));
  color: #fdf7ef; font-weight: 800; font-size: 14px; letter-spacing: 0.06em;
  padding: 9px 15px; border-radius: 16px;
  box-shadow:
    5px 7px 14px rgba(75, 17, 31, 0.28),
    inset 1px 2px 4px rgba(255, 220, 225, 0.35),
    inset -2px -3px 6px rgba(45, 7, 16, 0.45);
}
h1 { margin: 0; font-size: 22px; font-weight: 800; color: var(--maroon-dark); letter-spacing: -0.01em; }
.header-right { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }
.nav-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.nav-link {
  text-decoration: none; color: var(--maroon); font-size: 13px; font-weight: 700;
  padding: 7px 14px; border-radius: 999px;
  background: linear-gradient(145deg, var(--clay), var(--clay-soft));
  border: 1px solid var(--border);
  box-shadow: var(--clay-shadow-sm);
  transition: transform 0.15s ease, background 0.15s ease;
}
.nav-link:hover { transform: translateY(-1px); }
.nav-link.active {
  background: linear-gradient(145deg, var(--maroon-light), var(--maroon));
  color: #fdf7ef; border-color: transparent;
}
.meta { color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.meta code {
  background: var(--clay-soft); border: 1px solid var(--border); padding: 3px 9px;
  border-radius: 10px; color: var(--maroon-dark); font-size: 12px; box-shadow: var(--clay-inset);
}
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
  gap: 18px; margin-bottom: 24px;
}
.card {
  min-width: 0;
  background: linear-gradient(145deg, var(--clay), var(--clay-soft));
  border: 1px solid var(--border);
  border-radius: 24px; padding: 18px 20px;
  box-shadow: var(--clay-shadow);
  transition: transform 0.18s ease;
}
.card:hover { transform: translateY(-2px); }
.kpi-label {
  color: var(--muted); font-size: 11.5px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.06em;
}
.kpi-val { font-size: 30px; font-weight: 800; margin-top: 6px; color: var(--maroon-dark); }
.kpi-sub { color: var(--muted); font-size: 12.5px; margin-top: 4px; }
.kpi-ring { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.good { color: var(--good); }
.warn { color: var(--warn); }
.bad { color: var(--bad); }
.neutral { color: var(--muted); }
.section-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 18px; margin-bottom: 26px;
}
.section-title {
  margin: 0 0 14px; font-size: 15px; font-weight: 800; color: var(--maroon-dark);
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
.section-hint { font-size: 11px; font-weight: 600; color: var(--muted); }
.bar-row {
  margin-bottom: 10px; padding: 8px 10px; border-radius: 14px;
  transition: background 0.15s ease, transform 0.15s ease;
}
.bar-row.clickable { cursor: pointer; }
.bar-row.clickable:hover { background: rgba(107, 29, 47, 0.06); transform: translateX(2px); }
.bar-row.active-filter {
  background: var(--maroon-tint);
  box-shadow: var(--clay-inset);
}
.bar-row:last-child { margin-bottom: 0; }
.bar-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; gap: 8px; }
.bar-track {
  height: 11px; background: var(--clay-deep); border-radius: 999px; overflow: hidden;
  box-shadow: var(--clay-inset);
}
.bar-fill { height: 100%; border-radius: 999px; transition: width 0.4s ease; }
.bar-fill.good { background: linear-gradient(90deg, #2b8a64, #1f6f50); }
.bar-fill.warn { background: linear-gradient(90deg, #d98218, #a15c07); }
.bar-fill.bad { background: linear-gradient(90deg, #c72c48, #8d152b); }
.toolbar {
  display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
  margin-bottom: 16px; padding: 14px 18px;
}
.filter-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
button.pill-btn {
  background: linear-gradient(145deg, var(--clay), var(--clay-soft));
  color: var(--maroon-dark); border: 1px solid var(--border);
  padding: 7px 14px; border-radius: 999px; cursor: pointer; font-size: 13px; font-weight: 700;
  box-shadow: var(--clay-shadow-sm);
  transition: transform 0.14s ease, box-shadow 0.14s ease;
}
button.pill-btn:hover { transform: translateY(-1px); }
button.pill-btn.active {
  background: linear-gradient(145deg, var(--maroon-light), var(--maroon-dark));
  color: #fdf7ef; border-color: transparent;
  box-shadow:
    4px 6px 12px rgba(75, 17, 31, 0.28),
    inset 1px 2px 3px rgba(255, 220, 225, 0.30);
}
button.action-btn {
  background: var(--clay-soft); color: var(--maroon); border: 1px solid var(--border);
  padding: 6px 12px; border-radius: 12px; cursor: pointer; font-size: 12px; font-weight: 700;
  box-shadow: var(--clay-shadow-sm);
}
button.action-btn:hover { background: var(--clay); }
input.search, select.select {
  background: var(--clay); color: var(--text); border: 1px solid var(--border);
  border-radius: 14px; padding: 8px 13px; font-size: 13px;
  box-shadow: var(--clay-inset);
}
input.search { min-width: 230px; }
input.search:focus, select.select:focus { outline: 2px solid var(--maroon-light); }
.case-card {
  background: linear-gradient(145deg, var(--clay), var(--clay-soft));
  border: 1px solid var(--border);
  border-radius: 20px; margin-bottom: 12px; overflow: hidden;
  box-shadow: var(--clay-shadow-sm);
}
.case-card > summary {
  list-style: none; cursor: pointer; padding: 14px 18px;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
}
.case-card > summary::-webkit-details-marker { display: none; }
.case-card > summary:hover { background: rgba(107, 29, 47, 0.04); }
.case-left { display: flex; align-items: center; gap: 10px; min-width: 0; flex: 1; }
.case-prompt {
  font-size: 14px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.case-right { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.badge {
  display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 700;
  padding: 3px 10px; border-radius: 999px; border: 1px solid transparent;
  white-space: nowrap; flex-shrink: 0;
}
.badge.good { background: var(--good-bg); color: var(--good); border-color: rgba(31, 111, 80, 0.25); }
.badge.warn { background: var(--warn-bg); color: var(--warn); border-color: rgba(161, 92, 7, 0.28); }
.badge.bad { background: var(--bad-bg); color: var(--bad); border-color: rgba(158, 27, 50, 0.28); }
.badge.neutral { background: var(--neutral-bg); color: var(--muted); border-color: var(--border); }
.badge.maroon { background: var(--maroon-tint); color: var(--maroon); border-color: rgba(107, 29, 47, 0.22); }
.case-body {
  padding: 16px 18px 18px; border-top: 1px solid var(--border);
  background: rgba(235, 223, 208, 0.45);
  display: grid; gap: 14px;
}
.block-head {
  display: flex; align-items: center; justify-content: space-between; margin-bottom: 5px;
}
.block-label {
  font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--maroon); margin-bottom: 5px;
}
.block-head .block-label { margin-bottom: 0; }
button.copy-btn {
  background: var(--clay); color: var(--maroon); border: 1px solid var(--border);
  border-radius: 9px; padding: 2px 8px; font-size: 11px; font-weight: 700; cursor: pointer;
}
pre.codebox {
  margin: 0; background: var(--clay); border: 1px solid var(--border);
  padding: 11px 13px; border-radius: 14px; font-size: 12.5px; white-space: pre-wrap;
  word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  box-shadow: var(--clay-inset);
}
.table-wrap { width: 100%; overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td {
  text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top;
}
th { color: var(--maroon); font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; }
td.num, th.num { text-align: right; }
.hidden { display: none !important; }
.empty-msg { color: var(--muted); text-align: center; padding: 24px; font-size: 14px; }
.chart-wrap { width: 100%; overflow-x: auto; }
.tooltip-box {
  position: fixed; pointer-events: none; z-index: 9999;
  background: var(--maroon-dark); color: #fdf7ef; padding: 7px 11px;
  border-radius: 12px; font-size: 12px; font-weight: 600;
  box-shadow: 0 8px 20px rgba(45, 7, 16, 0.25); opacity: 0; transition: opacity 0.12s ease;
}
.diff-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 10px; }
"""


def _render_nav(nav_links: dict[str, str] | None, current_label: str | None = None) -> str:
    if not nav_links:
        return ""
    pills = "".join(
        f'<a class="nav-link{" active" if label == current_label else ""}" '
        f'href="{_esc(href)}">{_esc(label)}</a>'
        for label, href in nav_links.items()
    )
    return f'<nav class="nav-pills" aria-label="Report views">{pills}</nav>'


def _render_ring_svg(pass_rate: float) -> str:
    tone = _tone(pass_rate)
    color = {"good": "#1f6f50", "warn": "#a15c07", "bad": "#9e1b32"}[tone]
    radius = 25
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - max(0.0, min(1.0, pass_rate)))
    return (
        f'<svg width="64" height="64" viewBox="0 0 64 64" aria-hidden="true">'
        f'<circle cx="32" cy="32" r="{radius}" fill="none" stroke="#e2d2be" stroke-width="7"/>'
        f'<circle cx="32" cy="32" r="{radius}" fill="none" stroke="{color}" stroke-width="7" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{offset:.2f}" transform="rotate(-90 32 32)"/>'
        f"</svg>"
    )


def _render_breakdown_card(
    title: str,
    rows: dict[str, PillarSummary],
    *,
    filter_kind: str,
) -> str:
    if not rows:
        return ""
    items: list[str] = []
    for name, stats in rows.items():
        tone = _tone(stats.pass_rate)
        pct = _fmt_pct(stats.pass_rate)
        width = max(0.0, min(100.0, stats.pass_rate * 100.0))
        tip = f"{name}: {stats.passed}/{stats.total} passed ({pct}), mean score {stats.mean_score:.3f}"
        items.append(
            f'<div class="bar-row clickable" data-bar-kind="{_esc(filter_kind)}" '
            f'data-bar-value="{_esc(name)}" data-tip="{_esc(tip)}" tabindex="0" role="button">'
            '<div class="bar-head">'
            f"<span><strong>{_esc(name)}</strong></span>"
            f'<span class="muted">{stats.passed}/{stats.total} · '
            f'<span class="{tone}"><strong>{pct}</strong></span> · mean {stats.mean_score:.3f}</span>'
            "</div>"
            '<div class="bar-track">'
            f'<div class="bar-fill {tone}" style="width:{width:.1f}%"></div>'
            "</div>"
            "</div>"
        )
    return (
        f'<div class="card"><h2 class="section-title">{_esc(title)}'
        '<span class="section-hint">Click row to filter</span></h2>'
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
        f"<td><span class=\"badge maroon\">{_esc(metric.pillar)}</span></td>"
        f'<td class="num">{metric.score:.3f} <span class="muted">/ {metric.threshold:.2f}</span></td>'
        f'<td><span class="badge {tone}">{label}</span></td>'
        f"<td>{_esc(reason_text)}{details_html}</td>"
        "</tr>"
    )


def _render_case_card(case_res: CaseResult, *, index: int) -> str:
    case = case_res.case
    resp = case_res.response
    status = "passed" if case_res.passed else "failed"
    status_tone = "good" if case_res.passed else "bad"
    status_label = "PASS" if case_res.passed else "FAIL"
    pillars = sorted({m.pillar for m in case_res.metrics})
    eval_names = sorted({m.evaluator for m in case_res.metrics})
    mean_score = (
        sum(m.score for m in case_res.metrics) / len(case_res.metrics)
        if case_res.metrics
        else 0.0
    )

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
            '<div class="table-wrap"><table><thead><tr>'
            '<th>Evaluator</th><th>Pillar</th><th class="num">Score / Threshold</th>'
            "<th>Status</th><th>Reason &amp; Details</th>"
            f"</tr></thead><tbody>{rows}</tbody></table></div></div>"
        )

    search_blob = " ".join(
        [case.id, case.prompt, resp.output, *case.tags, *pillars, *eval_names]
    ).lower()
    open_attr = " open" if not case_res.passed else ""

    return (
        f'<details class="case-card"{open_attr} '
        f'data-index="{index}" '
        f'data-id="{_esc(case.id)}" '
        f'data-status="{status}" '
        f'data-score="{mean_score:.6f}" '
        f'data-latency="{resp.latency_ms:.3f}" '
        f'data-pillars="{_esc(",".join(pillars))}" '
        f'data-evaluators="{_esc(",".join(eval_names))}" '
        f'data-tags="{_esc(",".join(case.tags))}" '
        f'data-search="{_esc(search_blob)}">'
        "<summary>"
        '<div class="case-left">'
        f'<span class="badge {status_tone}">{status_label}</span>'
        f'<span class="badge maroon">{_esc(case.id)}</span>'
        f'<span class="case-prompt">{_esc(case.prompt)}</span>'
        "</div>"
        '<div class="case-right">'
        f"{tag_pills}{metric_pills}"
        f'<span class="badge neutral">{resp.latency_ms:.1f} ms</span>'
        "</div>"
        "</summary>"
        '<div class="case-body">'
        '<div><div class="block-head"><span class="block-label">Prompt</span>'
        '<button type="button" class="copy-btn" data-copy-target="next">Copy</button></div>'
        f'<pre class="codebox">{_esc(case.prompt)}</pre></div>'
        '<div><div class="block-head"><span class="block-label">Model Output</span>'
        '<button type="button" class="copy-btn" data-copy-target="next">Copy</button></div>'
        f'<pre class="codebox">{_esc(resp.output or "(empty)")}</pre></div>'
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
        changed = "true" if (abs(d.pass_rate_delta) > 1e-9 or abs(d.mean_score_delta) > 1e-9) else "false"
        body_rows.append(
            f'<tr data-changed="{changed}">'
            f"<td><code>{_esc(name)}</code></td>"
            f'<td class="num">{_fmt_pct(d.baseline_pass_rate)}</td>'
            f'<td class="num">{_fmt_pct(d.candidate_pass_rate)}</td>'
            f'<td class="num"><span class="badge {pass_tone}">{pass_txt}</span></td>'
            f'<td class="num"><span class="badge {score_tone}">{score_txt}</span></td>'
            "</tr>"
        )
    return (
        f'<div class="card"><h2 class="section-title">{_esc(title)}</h2>'
        '<div class="table-wrap"><table><thead><tr>'
        f'<th>{_esc(first_col)}</th><th class="num">Baseline</th>'
        '<th class="num">Candidate</th><th class="num">Pass Δ</th><th class="num">Score Δ</th>'
        f"</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div></div>"
    )


def _render_comparison_chart(by_pillar: dict[str, MetricDelta]) -> str:
    if not by_pillar:
        return ""
    names = list(by_pillar.keys())
    col_w = 180
    chart_h = 185
    pad_l = 44
    pad_t = 18
    plot_h = 125
    svg_w = max(420, pad_l + len(names) * col_w + 24)
    bars: list[str] = []
    for idx, name in enumerate(names):
        d = by_pillar[name]
        x0 = pad_l + idx * col_w + 26
        bh = max(4.0, d.baseline_pass_rate * plot_h)
        ch = max(4.0, d.candidate_pass_rate * plot_h)
        by = pad_t + plot_h - bh
        cy = pad_t + plot_h - ch
        b_tip = f"{name} Baseline: {_fmt_pct(d.baseline_pass_rate)}"
        c_tip = f"{name} Candidate: {_fmt_pct(d.candidate_pass_rate)}"
        bars.append(
            f'<rect x="{x0}" y="{by:.1f}" width="38" height="{bh:.1f}" rx="8" '
            f'fill="#cbb69d" stroke="#8c7265" stroke-width="1" '
            f'data-tip="{_esc(b_tip)}"/>'
            f'<text x="{x0 + 19}" y="{by - 5:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="700" fill="#6e555a">{_fmt_pct(d.baseline_pass_rate)}</text>'
            f'<rect x="{x0 + 48}" y="{cy:.1f}" width="38" height="{ch:.1f}" rx="8" '
            f'fill="#6b1d2f" stroke="#4b111f" stroke-width="1" '
            f'data-tip="{_esc(c_tip)}"/>'
            f'<text x="{x0 + 67}" y="{cy - 5:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="700" fill="#4b111f">{_fmt_pct(d.candidate_pass_rate)}</text>'
            f'<text x="{x0 + 43}" y="{pad_t + plot_h + 20}" text-anchor="middle" '
            f'font-size="12" font-weight="700" fill="#2e191e">{_esc(name)}</text>'
        )
    return (
        '<div class="card" style="margin-bottom:24px;">'
        '<h2 class="section-title">Pillar Pass-Rate Comparison '
        '<span class="section-hint">Tan = Baseline · Maroon = Candidate</span></h2>'
        '<div class="chart-wrap">'
        f'<svg width="{svg_w}" height="{chart_h}" viewBox="0 0 {svg_w} {chart_h}" role="img" '
        'aria-label="Baseline vs Candidate Pillar Pass Rates">'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{svg_w - 16}" y2="{pad_t + plot_h}" '
        'stroke="rgba(114,47,55,0.25)" stroke-width="1.5"/>'
        f"{''.join(bars)}</svg></div></div>"
    )


class HtmlReporter:
    """Render self-contained interactive Claymorphism HTML reports for runs and comparisons."""

    @staticmethod
    def render(
        report: EvalReport,
        *,
        nav_links: dict[str, str] | None = None,
        current_nav: str | None = None,
    ) -> str:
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
        evals_sorted = dict(sorted(s.by_evaluator.items()))
        tags_sorted = dict(sorted(s.by_tag.items()))

        pillar_options = "".join(
            f'<option value="{_esc(p)}">{_esc(p)}</option>' for p in pillars_sorted
        )
        eval_options = "".join(
            f'<option value="{_esc(e)}">{_esc(e)}</option>' for e in evals_sorted
        )

        breakdowns = (
            _render_breakdown_card("By Pillar", pillars_sorted, filter_kind="pillar")
            + _render_breakdown_card("By Evaluator", evals_sorted, filter_kind="evaluator")
            + _render_breakdown_card("By Tag", tags_sorted, filter_kind="tag")
        )
        case_cards = "".join(
            _render_case_card(r, index=idx) for idx, r in enumerate(report.results)
        )

        script = """
(function () {
  var activeStatus = "all";
  var activeTag = "";
  var buttons = document.querySelectorAll("[data-filter-status]");
  var pillarSelect = document.getElementById("pillar-filter");
  var evalSelect = document.getElementById("eval-filter");
  var sortSelect = document.getElementById("case-sort");
  var searchInput = document.getElementById("case-search");
  var countEl = document.getElementById("visible-count");
  var emptyEl = document.getElementById("empty-cases");
  var container = document.getElementById("cases-container");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".case-card"));
  var barRows = Array.prototype.slice.call(document.querySelectorAll(".bar-row.clickable"));
  var tooltip = document.getElementById("llmeva-tooltip");

  function syncBarHighlights() {
    var pVal = pillarSelect ? pillarSelect.value : "all";
    var eVal = evalSelect ? evalSelect.value : "all";
    barRows.forEach(function (row) {
      var kind = row.getAttribute("data-bar-kind");
      var val = row.getAttribute("data-bar-value");
      var active =
        (kind === "pillar" && val === pVal) ||
        (kind === "evaluator" && val === eVal) ||
        (kind === "tag" && val === activeTag);
      row.classList.toggle("active-filter", active);
    });
  }

  function applySort() {
    if (!container || !sortSelect) return;
    var mode = sortSelect.value;
    cards.sort(function (a, b) {
      if (mode === "score-asc") {
        return parseFloat(a.getAttribute("data-score")) - parseFloat(b.getAttribute("data-score"));
      }
      if (mode === "latency-desc") {
        return parseFloat(b.getAttribute("data-latency")) - parseFloat(a.getAttribute("data-latency"));
      }
      if (mode === "id-asc") {
        return (a.getAttribute("data-id") || "").localeCompare(b.getAttribute("data-id") || "");
      }
      return parseInt(a.getAttribute("data-index"), 10) - parseInt(b.getAttribute("data-index"), 10);
    });
    cards.forEach(function (c) { container.appendChild(c); });
  }

  function applyFilters() {
    var pillar = pillarSelect ? pillarSelect.value : "all";
    var ev = evalSelect ? evalSelect.value : "all";
    var query = (searchInput ? searchInput.value : "").trim().toLowerCase();
    var shown = 0;
    cards.forEach(function (card) {
      var st = card.getAttribute("data-status");
      var ps = (card.getAttribute("data-pillars") || "").split(",");
      var evs = (card.getAttribute("data-evaluators") || "").split(",");
      var tags = (card.getAttribute("data-tags") || "").split(",");
      var text = card.getAttribute("data-search") || "";
      var okStatus = activeStatus === "all" || st === activeStatus;
      var okPillar = pillar === "all" || ps.indexOf(pillar) !== -1;
      var okEval = ev === "all" || evs.indexOf(ev) !== -1;
      var okTag = !activeTag || tags.indexOf(activeTag) !== -1;
      var okQuery = !query || text.indexOf(query) !== -1;
      var visible = okStatus && okPillar && okEval && okTag && okQuery;
      card.classList.toggle("hidden", !visible);
      if (visible) shown += 1;
    });
    var tagNote = activeTag ? " · Tag: " + activeTag : "";
    if (countEl) countEl.textContent = "Showing " + shown + " of " + cards.length + " cases" + tagNote;
    if (emptyEl) emptyEl.classList.toggle("hidden", shown > 0);
    syncBarHighlights();
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeStatus = btn.getAttribute("data-filter-status");
      buttons.forEach(function (b) { b.classList.toggle("active", b === btn); });
      applyFilters();
    });
  });

  barRows.forEach(function (row) {
    function toggleRow() {
      var kind = row.getAttribute("data-bar-kind");
      var val = row.getAttribute("data-bar-value");
      if (kind === "pillar" && pillarSelect) {
        pillarSelect.value = pillarSelect.value === val ? "all" : val;
      } else if (kind === "evaluator" && evalSelect) {
        evalSelect.value = evalSelect.value === val ? "all" : val;
      } else if (kind === "tag") {
        activeTag = activeTag === val ? "" : val;
      }
      applyFilters();
    }
    row.addEventListener("click", toggleRow);
    row.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleRow(); }
    });
  });

  var resetBtn = document.getElementById("reset-filters");
  if (resetBtn) {
    resetBtn.addEventListener("click", function () {
      activeStatus = "all";
      activeTag = "";
      buttons.forEach(function (b) { b.classList.toggle("active", b.getAttribute("data-filter-status") === "all"); });
      if (pillarSelect) pillarSelect.value = "all";
      if (evalSelect) evalSelect.value = "all";
      if (sortSelect) sortSelect.value = "order";
      if (searchInput) searchInput.value = "";
      applySort();
      applyFilters();
    });
  }

  var expandAllBtn = document.getElementById("expand-all");
  var collapseAllBtn = document.getElementById("collapse-all");
  if (expandAllBtn) {
    expandAllBtn.addEventListener("click", function () {
      cards.forEach(function (c) { if (!c.classList.contains("hidden")) c.open = true; });
    });
  }
  if (collapseAllBtn) {
    collapseAllBtn.addEventListener("click", function () {
      cards.forEach(function (c) { c.open = false; });
    });
  }

  document.querySelectorAll("[data-copy-target='next']").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var pre = btn.parentElement && btn.parentElement.nextElementSibling;
      if (!pre || !navigator.clipboard) return;
      navigator.clipboard.writeText(pre.textContent || "").then(function () {
        var orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(function () { btn.textContent = orig; }, 1100);
      });
    });
  });

  document.querySelectorAll("[data-tip]").forEach(function (el) {
    el.addEventListener("mousemove", function (e) {
      if (!tooltip) return;
      tooltip.textContent = el.getAttribute("data-tip") || "";
      tooltip.style.left = (e.clientX + 12) + "px";
      tooltip.style.top = (e.clientY + 12) + "px";
      tooltip.style.opacity = "1";
    });
    el.addEventListener("mouseleave", function () {
      if (tooltip) tooltip.style.opacity = "0";
    });
  });

  if (pillarSelect) pillarSelect.addEventListener("change", applyFilters);
  if (evalSelect) evalSelect.addEventListener("change", applyFilters);
  if (sortSelect) sortSelect.addEventListener("change", function () { applySort(); applyFilters(); });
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
            '<header class="topbar clay">\n'
            '<div class="brand"><span class="logo">LLMeva</span>'
            f"<h1>{_esc(report.target_name)}</h1></div>\n"
            '<div class="header-right">'
            f"{_render_nav(nav_links, current_nav)}"
            '<div class="meta">'
            f"<span>Run ID: <code>{_esc(report.run_id)}</code></span>"
            f"<span>Created: <code>{_esc(report.created_at.strftime('%Y-%m-%d %H:%M:%S UTC'))}</code></span>"
            "</div></div>\n</header>\n"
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
            '<div class="toolbar clay">\n'
            '<div class="filter-group">'
            '<button type="button" class="pill-btn active" data-filter-status="all">All</button>'
            '<button type="button" class="pill-btn" data-filter-status="failed">Failed</button>'
            '<button type="button" class="pill-btn" data-filter-status="passed">Passed</button>'
            '<select id="pillar-filter" class="select" aria-label="Filter by pillar">'
            '<option value="all">All Pillars</option>'
            f"{pillar_options}</select>"
            '<select id="eval-filter" class="select" aria-label="Filter by evaluator">'
            '<option value="all">All Evaluators</option>'
            f"{eval_options}</select>"
            '<select id="case-sort" class="select" aria-label="Sort cases">'
            '<option value="order">Sort: Suite Order</option>'
            '<option value="score-asc">Sort: Score (Low → High)</option>'
            '<option value="latency-desc">Sort: Latency (High → Low)</option>'
            '<option value="id-asc">Sort: Case ID</option>'
            "</select>"
            '<input id="case-search" class="search" type="search" '
            'placeholder="Search ID, prompt, output, tag...">\n'
            "</div>\n"
            '<div class="filter-group">'
            '<button type="button" id="expand-all" class="action-btn">Expand All</button>'
            '<button type="button" id="collapse-all" class="action-btn">Collapse All</button>'
            '<button type="button" id="reset-filters" class="action-btn">Reset</button>'
            '<div id="visible-count" class="meta"></div>'
            "</div>\n"
            "</div>\n"
            f'<div id="cases-container">{case_cards}</div>'
            '<div id="empty-cases" class="empty-msg hidden">No cases match the current filter.</div>'
            "</section>\n"
            "</div>\n"
            '<div id="llmeva-tooltip" class="tooltip-box" role="status"></div>\n'
            f"<script>{script}</script>\n"
            "</body>\n</html>\n"
        )

    @staticmethod
    def write(
        report: EvalReport,
        path: str | Path,
        *,
        nav_links: dict[str, str] | None = None,
        current_nav: str | None = None,
    ) -> Path:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            HtmlReporter.render(report, nav_links=nav_links, current_nav=current_nav),
            encoding="utf-8",
        )
        return target_path

    @staticmethod
    def render_comparison(
        comparison: ReportComparison,
        *,
        baseline: EvalReport | None = None,
        candidate: EvalReport | None = None,
        nav_links: dict[str, str] | None = None,
        current_nav: str | None = None,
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
                return ""
            cards: list[str] = []
            kind = "regression" if is_regression else "improvement"
            tone = "bad" if is_regression else "good"
            kind_label = "REGRESSION" if is_regression else "IMPROVED"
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
                        '<div class="diff-grid">'
                        f'<div><div class="block-label">Baseline Output ({_esc(comparison.baseline_target)})</div>'
                        f'<pre class="codebox">{_esc(b_res.response.output)}</pre></div>'
                        f'<div><div class="block-label">Candidate Output ({_esc(comparison.candidate_target)})</div>'
                        f'<pre class="codebox">{_esc(c_res.response.output)}</pre></div>'
                        "</div>"
                    )
                search_txt = f"{item.case_id} {item.prompt} {' '.join(item.failed_evaluators)}".lower()
                cards.append(
                    f'<details class="case-card transition-card" open '
                    f'data-kind="{kind}" data-search="{_esc(search_txt)}">'
                    "<summary>"
                    '<div class="case-left">'
                    f'<span class="badge {tone}">{kind_label}</span>'
                    f'<span class="badge maroon">{_esc(item.case_id)}</span>'
                    f'<span class="case-prompt">{_esc(item.prompt)}</span>'
                    "</div>"
                    f'<div class="case-right">{eval_pills}</div>'
                    "</summary>"
                    f'<div class="case-body">{extra or "<div>No output diff recorded.</div>"}</div>'
                    "</details>"
                )
            return "".join(cards)

        diff_tables = (
            _render_delta_table("Pillar Diff", "Pillar", comparison.by_pillar)
            + _render_delta_table("Evaluator Diff", "Evaluator", comparison.by_evaluator)
        )
        chart_html = _render_comparison_chart(comparison.by_pillar)
        reg_cards = _transition_cards(comparison.regressions, is_regression=True)
        imp_cards = _transition_cards(comparison.improvements, is_regression=False)

        script = """
(function () {
  var activeKind = "all";
  var btns = document.querySelectorAll("[data-diff-kind]");
  var search = document.getElementById("diff-search");
  var onlyChanged = document.getElementById("only-changed");
  var countEl = document.getElementById("diff-count");
  var emptyEl = document.getElementById("empty-diffs");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".transition-card"));
  var tooltip = document.getElementById("llmeva-tooltip");

  function applyDiffFilters() {
    var q = (search ? search.value : "").trim().toLowerCase();
    var shown = 0;
    cards.forEach(function (card) {
      var k = card.getAttribute("data-kind");
      var text = card.getAttribute("data-search") || "";
      var okKind = activeKind === "all" || k === activeKind;
      var okQ = !q || text.indexOf(q) !== -1;
      var visible = okKind && okQ;
      card.classList.toggle("hidden", !visible);
      if (visible) shown += 1;
    });
    if (countEl) countEl.textContent = "Showing " + shown + " of " + cards.length + " flipped cases";
    if (emptyEl) emptyEl.classList.toggle("hidden", shown > 0);
  }

  btns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeKind = btn.getAttribute("data-diff-kind");
      btns.forEach(function (b) { b.classList.toggle("active", b === btn); });
      applyDiffFilters();
    });
  });

  if (onlyChanged) {
    onlyChanged.addEventListener("change", function () {
      document.querySelectorAll("tr[data-changed='false']").forEach(function (row) {
        row.classList.toggle("hidden", onlyChanged.checked);
      });
    });
  }

  var expandBtn = document.getElementById("diff-expand-all");
  var collapseBtn = document.getElementById("diff-collapse-all");
  if (expandBtn) expandBtn.addEventListener("click", function () { cards.forEach(function (c) { c.open = true; }); });
  if (collapseBtn) collapseBtn.addEventListener("click", function () { cards.forEach(function (c) { c.open = false; }); });

  document.querySelectorAll("[data-tip]").forEach(function (el) {
    el.addEventListener("mousemove", function (e) {
      if (!tooltip) return;
      tooltip.textContent = el.getAttribute("data-tip") || "";
      tooltip.style.left = (e.clientX + 12) + "px";
      tooltip.style.top = (e.clientY + 12) + "px";
      tooltip.style.opacity = "1";
    });
    el.addEventListener("mouseleave", function () {
      if (tooltip) tooltip.style.opacity = "0";
    });
  });

  if (search) search.addEventListener("input", applyDiffFilters);
  applyDiffFilters();
})();
"""

        return (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            '<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>LLMeva Comparison — {_esc(comparison.baseline_target)} vs "
            f"{_esc(comparison.candidate_target)}</title>\n"
            f"<style>{_base_css()}</style>\n</head>\n<body>\n"
            '<div class="container">\n'
            '<header class="topbar clay">\n'
            '<div class="brand"><span class="logo">LLMeva</span>'
            f"<h1>{_esc(comparison.baseline_target)} → {_esc(comparison.candidate_target)}</h1></div>\n"
            '<div class="header-right">'
            f"{_render_nav(nav_links, current_nav)}"
            f'<span class="badge {status_tone}">{status_label}</span>'
            "</div>\n</header>\n"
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
            f"{chart_html}"
            '<div style="display:flex;justify-content:flex-end;margin-bottom:10px;">'
            '<label class="meta" style="cursor:pointer;">'
            '<input type="checkbox" id="only-changed"> Hide unchanged rows in diff tables'
            "</label></div>\n"
            f'<section class="section-grid">{diff_tables}</section>\n'
            "<section>\n"
            '<div class="toolbar clay">\n'
            '<div class="filter-group">'
            '<button type="button" class="pill-btn active" data-diff-kind="all">'
            f'All Flipped ({len(comparison.regressions) + len(comparison.improvements)})</button>'
            '<button type="button" class="pill-btn" data-diff-kind="regression">'
            f'Regressions ({len(comparison.regressions)})</button>'
            '<button type="button" class="pill-btn" data-diff-kind="improvement">'
            f'Improvements ({len(comparison.improvements)})</button>'
            '<input id="diff-search" class="search" type="search" '
            'placeholder="Filter flipped cases...">\n'
            "</div>\n"
            '<div class="filter-group">'
            '<button type="button" id="diff-expand-all" class="action-btn">Expand All</button>'
            '<button type="button" id="diff-collapse-all" class="action-btn">Collapse All</button>'
            '<div id="diff-count" class="meta"></div>'
            "</div>\n"
            "</div>\n"
            f"{reg_cards}{imp_cards}"
            '<div id="empty-diffs" class="empty-msg hidden">No flipped cases match this filter.</div>'
            "</section>\n"
            "</div>\n"
            '<div id="llmeva-tooltip" class="tooltip-box" role="status"></div>\n'
            f"<script>{script}</script>\n"
            "</body>\n</html>\n"
        )

    @staticmethod
    def write_comparison(
        comparison: ReportComparison,
        path: str | Path,
        *,
        baseline: EvalReport | None = None,
        candidate: EvalReport | None = None,
        nav_links: dict[str, str] | None = None,
        current_nav: str | None = None,
    ) -> Path:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            HtmlReporter.render_comparison(
                comparison,
                baseline=baseline,
                candidate=candidate,
                nav_links=nav_links,
                current_nav=current_nav,
            ),
            encoding="utf-8",
        )
        return target_path
