"""Self-contained offline HTML executive simulation report generator (zero external assets)."""

from __future__ import annotations

import html

from driftguard.simulator.shadow_replay import SimulationReport, SimulationVerdict


def render_simulation_html(report: SimulationReport, *, title: str = "DriftGuard Simulation Report") -> str:
    """Render a standalone offline HTML report with inline CSS and SVG Lock Gantt visualization."""
    verdict_color = (
        "#22c55e"
        if report.verdict == SimulationVerdict.APPROVED
        else ("#f59e0b" if report.verdict == SimulationVerdict.APPROVED_WITH_WARNINGS else "#ef4444")
    )
    integ = report.metrics.integrity
    lock_svg = _render_lock_gantt_svg(report)
    findings_html = _render_findings_html(report)
    mismatches_html = _render_mismatches_html(report)
    ec_sql = (
        html.escape(report.expand_contract_plan.to_sql())
        if report.expand_contract_plan and not report.expand_contract_plan.is_already_safe
        else "-- Migration does not require Expand-and-Contract decomposition."
    )
    rollback_sql = html.escape(report.remediation_plan.rollback_sql if report.remediation_plan else "-- None")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #0b0f17; color: #e2e8f0; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #263147; padding-bottom: 14px; margin-bottom: 18px; }}
    .badge {{ padding: 6px 14px; border-radius: 999px; font-weight: 700; background: {verdict_color}22; color: {verdict_color}; border: 1px solid {verdict_color}; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
    .kpi {{ background: #131b2b; border: 1px solid #263147; border-radius: 8px; padding: 12px; }}
    .kpi .lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; }}
    .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .card {{ background: #131b2b; border: 1px solid #263147; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
    h2 {{ margin: 0 0 10px; font-size: 15px; color: #38bdf8; }}
    pre {{ background: #090d14; border: 1px solid #263147; padding: 12px; border-radius: 7px; overflow-x: auto; font-size: 12px; color: #cfe4ff; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #263147; }}
    th {{ color: #94a3b8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1 style="margin:0;font-size:20px;">{html.escape(title)}</h1>
        <div style="color:#94a3b8;font-size:12px;">Baseline: {html.escape(report.baseline_fingerprint[:16])} &rarr; Migrated: {html.escape(report.migrated_fingerprint[:16])}</div>
      </div>
      <div class="badge">{html.escape(report.verdict.value.upper())}</div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="lbl">Risk Score</div><div class="val">{report.risk_score:.1f} / 100</div></div>
      <div class="kpi"><div class="lbl">Data Parity</div><div class="val">{integ.parity_ratio:.1%}</div></div>
      <div class="kpi"><div class="lbl">Integrity Anomalies</div><div class="val">{integ.total_anomalies}</div></div>
      <div class="kpi"><div class="lbl">Max DDL Lock</div><div class="val">{report.metrics.max_single_lock_ms():.1f} ms</div></div>
      <div class="kpi"><div class="lbl">Rollback Verified</div><div class="val">{"YES" if report.metrics.rollback_verified else "NO"}</div></div>
    </div>

    <div class="card">
      <h2>Data-Loss, Lock &amp; Compatibility Findings</h2>
      {findings_html}
    </div>

    <div class="card">
      <h2>DDL Lock Timeline Gantt</h2>
      {lock_svg}
    </div>

    <div class="card">
      <h2>Shadow Query Replay Mismatches ({len(report.query_mismatches)})</h2>
      {mismatches_html}
    </div>

    <div class="card">
      <h2>4-Phase Expand-and-Contract Runbook</h2>
      <pre>{ec_sql}</pre>
    </div>

    <div class="card">
      <h2>Synthesized Rollback SQL</h2>
      <pre>{rollback_sql}</pre>
    </div>
  </div>
</body>
</html>
"""


def _render_lock_gantt_svg(report: SimulationReport) -> str:
    events = report.metrics.lock_events
    if not events:
        return "<p style='color:#94a3b8;'>No DDL lock events recorded.</p>"
    max_t = max(10.0, max(e.end_ms for e in events))
    width = 880
    height = max(70, len(events) * 32 + 24)
    bars: list[str] = []
    for i, ev in enumerate(events):
        x = 200.0 + (ev.start_ms / max_t) * (width - 260.0)
        w = max(6.0, (ev.duration_ms / max_t) * (width - 260.0))
        y = 12 + i * 32
        fill = "#ef4444" if "ACCESS EXCLUSIVE" in ev.lock_mode else ("#22c55e" if "SHARE UPDATE" in ev.lock_mode else "#f59e0b")
        bars.append(
            f'<text x="8" y="{y + 15}" fill="#cbd5e1" font-size="11">{html.escape(ev.sql_preview[:26])}</text>'
            f'<rect x="{x:.1f}" y="{y + 3}" width="{w:.1f}" height="18" rx="4" fill="{fill}" />'
            f'<text x="{x + w + 6:.1f}" y="{y + 15}" fill="#94a3b8" font-size="10">{ev.duration_ms:.1f}ms ({html.escape(ev.lock_mode)})</text>'
        )
    return f'<svg width="100%" viewBox="0 0 {width} {height}">{"".join(bars)}</svg>'


def _render_findings_html(report: SimulationReport) -> str:
    rows: list[str] = []
    if report.data_loss_report:
        for f in report.data_loss_report.findings:
            rows.append(
                f"<tr><td>{html.escape(f.severity.value.upper())}</td><td>{html.escape(f.rule_id)}</td>"
                f"<td>{html.escape(f.table_name)}</td><td>{html.escape(f.title)}: {html.escape(f.detail)}</td></tr>"
            )
    if report.compat_report:
        for v in report.compat_report.violations:
            rows.append(
                f"<tr><td>{html.escape(v.severity.value.upper())}</td><td>{html.escape(v.rule_id)}</td>"
                f"<td>{html.escape(v.table_name)}</td><td>[{html.escape(v.direction)}] {html.escape(v.reason)}</td></tr>"
            )
    if not rows:
        return "<p style='color:#22c55e;'>No static data-loss or compatibility issues detected.</p>"
    return (
        "<table><thead><tr><th>Severity</th><th>Rule</th><th>Object</th><th>Description</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _render_mismatches_html(report: SimulationReport) -> str:
    if not report.query_mismatches:
        return "<p style='color:#22c55e;'>All replayed queries passed parity checks.</p>"
    rows = [
        f"<tr><td>{html.escape(m.app_version)}</td><td><code>{html.escape(m.sql_preview)}</code></td>"
        f"<td>{html.escape(m.migrated_error or m.result_drift_detail or '')}</td></tr>"
        for m in report.query_mismatches[:25]
    ]
    return (
        "<table><thead><tr><th>App</th><th>Query</th><th>Mismatch / Error</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
