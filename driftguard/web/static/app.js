// DriftGuard Offline Studio Frontend (Zero External Dependencies)
const state = { scenarios: [], lastSim: null };

const el = (id) => document.getElementById(id);

async function apiPost(endpoint, payload) {
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "API request failed");
  return data;
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function verdictTone(verdict) {
  if (verdict === "approved") return "ok";
  if (verdict === "approved_with_warnings") return "warn";
  return "bad";
}

function bindTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el("tab-" + btn.dataset.tab).classList.add("active");
    });
  });
}

async function loadScenarios() {
  const res = await fetch("/api/scenarios");
  const data = await res.json();
  state.scenarios = data.scenarios || [];
  const sel = el("scenarioSelect");
  sel.innerHTML = "";
  state.scenarios.forEach((sc, idx) => {
    const opt = document.createElement("option");
    opt.value = sc.scenario_id;
    opt.textContent = `${sc.title} (${sc.dialect})`;
    if (idx === 0) opt.selected = true;
    sel.appendChild(opt);
  });
  if (state.scenarios.length > 0) applyScenario(state.scenarios[0]);
}

function applyScenario(sc) {
  el("dialectSelect").value = sc.dialect;
  el("baselineSql").value = sc.baseline_sql;
  el("migrationSql").value = sc.migration_sql;
  el("v1Queries").value = (sc.v1_queries || []).join("\n");
  el("planQueryInput").value = (sc.v1_queries && sc.v1_queries[0]) || "";
  el("baselineBadge").textContent = sc.category;
}

async function runSimulation() {
  const btn = el("runSimBtn");
  btn.disabled = true;
  btn.textContent = "Simulating...";
  try {
    const sc = state.scenarios.find((s) => s.scenario_id === el("scenarioSelect").value);
    const payload = {
      dialect: el("dialectSelect").value,
      profile: el("profileSelect").value,
      strict_types: el("strictTypesToggle").checked,
      baseline_sql: el("baselineSql").value,
      migration_sql: el("migrationSql").value,
      v1_queries: el("v1Queries").value,
      v2_queries: sc ? sc.v2_queries : null,
      row_counts: sc ? sc.row_counts : {},
      rows: Number(el("synthRowsInput").value) || 35,
      seed: Number(el("seedInput").value) || 42,
    };
    const report = await apiPost("/api/simulate", payload);
    state.lastSim = report;
    renderSimulation(report);
    await explainSingleQuery();
    await parseAndTranspile();
  } catch (err) {
    alert("Simulation error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Shadow Simulation";
  }
}

function renderSimulation(rep) {
  const tone = verdictTone(rep.verdict);
  const integ = rep.metrics.integrity;
  el("overviewKpis").innerHTML = `
    <div class="kpi ${tone}"><div class="label">Verdict</div><div class="value">${escapeHtml(rep.verdict.toUpperCase())}</div></div>
    <div class="kpi ${rep.risk_score > 50 ? "bad" : rep.risk_score > 15 ? "warn" : "ok"}">
      <div class="label">Risk Score</div><div class="value">${rep.risk_score} / 100</div>
    </div>
    <div class="kpi ${integ.total_anomalies > 0 ? "bad" : "ok"}">
      <div class="label">Data Integrity Parity</div><div class="value">${(integ.parity_ratio * 100).toFixed(1)}%</div>
    </div>
    <div class="kpi ${rep.metrics.rollback_verified ? "ok" : "warn"}">
      <div class="label">Rollback Verified</div><div class="value">${rep.metrics.rollback_verified ? "YES" : "NO"}</div>
    </div>
    <div class="kpi">
      <div class="label">Sim Wall Time</div><div class="value">${rep.metrics.wall_time_ms} ms</div>
    </div>
  `;

  const dl = rep.data_loss_report ? rep.data_loss_report.findings : [];
  el("dataLossList").innerHTML = dl.length
    ? dl.map((f) => `
        <div class="finding-item ${escapeHtml(f.severity)}">
          <div class="finding-title">[${escapeHtml(f.rule_id)}] ${escapeHtml(f.title)} (${escapeHtml(f.table_name)})</div>
          <div class="finding-meta">${escapeHtml(f.detail)}</div>
        </div>`).join("")
    : `<div class="finding-item info"><div class="finding-title">Zero static data-loss risks found.</div></div>`;

  const viols = rep.compat_report ? rep.compat_report.violations : [];
  const checks = rep.remediation_plan ? rep.remediation_plan.checklist : [];
  el("compatList").innerHTML = [
    ...viols.map((v) => `
      <div class="finding-item critical">
        <div class="finding-title">[${escapeHtml(v.direction)} ${escapeHtml(v.rule_id)}] ${escapeHtml(v.table_name)}</div>
        <div class="finding-meta">${escapeHtml(v.reason)}</div>
      </div>`),
    ...checks.map((c) => `
      <div class="finding-item warn">
        <div class="finding-title">Remediation</div>
        <div class="finding-meta">${escapeHtml(c)}</div>
      </div>`),
  ].join("") || `<div class="finding-item info"><div class="finding-title">Rolling N-1 &amp; N+1 compatibility verified.</div></div>`;

  el("rollbackSqlBox").textContent =
    (rep.remediation_plan ? rep.remediation_plan.rollback_sql : "") +
    "\n\n-- Pre-flight Assertions:\n" +
    ((rep.remediation_plan && rep.remediation_plan.preflight_assertions_sql) || []).join("\n");

  // Parity tab
  el("parityKpis").innerHTML = `
    <div class="kpi"><div class="label">Baseline Rows</div><div class="value">${integ.rows_baseline}</div></div>
    <div class="kpi ${integ.truncated_cells > 0 ? "bad" : "ok"}"><div class="label">Truncated Cells</div><div class="value">${integ.truncated_cells}</div></div>
    <div class="kpi ${integ.precision_lost_cells > 0 ? "bad" : "ok"}"><div class="label">Precision Lost</div><div class="value">${integ.precision_lost_cells}</div></div>
    <div class="kpi ${integ.timezone_stripped_cells > 0 ? "warn" : "ok"}"><div class="label">TZ Stripped</div><div class="value">${integ.timezone_stripped_cells}</div></div>
    <div class="kpi ${integ.dropped_columns_cells > 0 ? "bad" : "ok"}"><div class="label">Dropped Cells</div><div class="value">${integ.dropped_columns_cells}</div></div>
  `;

  const mm = rep.query_mismatches || [];
  el("mismatchTable").innerHTML = mm.length
    ? `<table class="data-table"><thead><tr><th>App</th><th>Query</th><th>Error / Drift</th></tr></thead><tbody>` +
      mm.map((m) => `<tr><td>${escapeHtml(m.app_version)}</td><td><code>${escapeHtml(m.sql_preview)}</code></td><td>${escapeHtml(m.migrated_error || m.result_drift_detail)}</td></tr>`).join("") +
      `</tbody></table>`
    : `<p style="color:var(--ok)">All replayed shadow queries matched baseline output cleanly.</p>`;

  el("integrityDetailBox").textContent = JSON.stringify(
    { integrity: integ, sqlite_shadow: rep.sqlite_shadow, schema_diff: rep.schema_diff },
    null,
    2
  );

  // Plan Regressions
  const regs = rep.plan_regressions ? rep.plan_regressions.regressions : [];
  const recs = rep.plan_regressions ? rep.plan_regressions.recommendations : [];
  el("regressionList").innerHTML = [
    ...regs.map((r) => `
      <div class="finding-item ${escapeHtml(r.severity)}">
        <div class="finding-title">Cost Regression ${r.cost_ratio}x: ${escapeHtml(r.query_preview)}</div>
        <div class="finding-meta">${escapeHtml(r.reason)}</div>
      </div>`),
    ...recs.map((rc) => `
      <div class="finding-item info">
        <div class="finding-title">Index Advisor (~${rc.estimated_speedup}x speedup)</div>
        <div class="finding-meta"><code>${escapeHtml(rc.create_index_sql)}</code></div>
      </div>`),
  ].join("") || `<p style="color:var(--muted)">No plan regressions detected.</p>`;

  // Locks tab
  renderLocks(rep);

  // Expand-Contract tab
  if (rep.expand_contract_plan) {
    const lines = [];
    (rep.expand_contract_plan.phases || []).forEach((ph) => {
      if (ph.statements_sql && ph.statements_sql.length) {
        lines.push(`-- === Phase ${ph.phase_number}: ${ph.phase_name} (${ph.summary}) ===`);
        lines.push(...ph.statements_sql, "");
      }
    });
    el("expandContractBox").textContent = lines.join("\n") || "-- Migration is already zero-downtime safe.";
  }
}

function renderLocks(rep) {
  const lk = rep.lock_report || { assessments: [], total_exclusive_lock_ms: 0, max_single_lock_ms: 0, total_blocked_queries_est: 0 };
  el("lockKpis").innerHTML = `
    <div class="kpi ${lk.sla_breached ? "bad" : "ok"}"><div class="label">SLA Breached</div><div class="value">${lk.sla_breached ? "YES" : "NO"}</div></div>
    <div class="kpi"><div class="label">Max Single Lock</div><div class="value">${lk.max_single_lock_ms} ms</div></div>
    <div class="kpi"><div class="label">Total Exclusive</div><div class="value">${lk.total_exclusive_lock_ms} ms</div></div>
    <div class="kpi ${lk.total_blocked_queries_est > 0 ? "warn" : "ok"}"><div class="label">Blocked QPS Est.</div><div class="value">${lk.total_blocked_queries_est}</div></div>
  `;

  const evs = rep.metrics.lock_events || [];
  const totalT = Math.max(10, evs.reduce((acc, e) => Math.max(acc, e.end_ms), 0));
  const svgW = 760;
  const rowH = 34;
  const svgH = Math.max(80, evs.length * rowH + 30);
  const bars = evs.map((e, i) => {
    const x = 180 + (e.start_ms / totalT) * (svgW - 210);
    const w = Math.max(6, (e.duration_ms / totalT) * (svgW - 210));
    const y = 14 + i * rowH;
    const color = e.lock_mode.includes("ACCESS EXCLUSIVE") ? "#ef4444" : e.lock_mode.includes("SHARE UPDATE") ? "#22c55e" : "#f59e0b";
    return `
      <text x="8" y="${y + 16}" fill="#cbd5e1" font-size="11">${escapeHtml(e.sql_preview.slice(0, 24))}</text>
      <rect x="${x}" y="${y + 4}" width="${w}" height="18" rx="4" fill="${color}" />
      <text x="${x + w + 6}" y="${y + 16}" fill="#94a3b8" font-size="10">${e.duration_ms}ms (${escapeHtml(e.lock_mode)})</text>
    `;
  }).join("");
  el("lockSvgContainer").innerHTML = `<svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}">${bars}</svg>`;

  el("lockTable").innerHTML = lk.assessments.length
    ? `<table class="data-table"><thead><tr><th>Table</th><th>Lock Mode</th><th>Alg</th><th>Rewrite</th><th>Duration</th><th>Blocked R/W</th></tr></thead><tbody>` +
      lk.assessments.map((a) => `<tr><td>${escapeHtml(a.table_name)}</td><td>${escapeHtml(a.lock_mode)}</td><td>${escapeHtml(a.dialect_algorithm)}</td><td>${a.requires_table_rewrite ? "YES" : "no"}</td><td>${a.estimated_duration_ms} ms</td><td>${a.blocked_readers_est}/${a.blocked_writers_est}</td></tr>`).join("") +
      `</tbody></table>`
    : `<p style="color:var(--muted)">No lock events.</p>`;
}

async function explainSingleQuery() {
  const q = el("planQueryInput").value.trim();
  if (!q) return;
  try {
    const res = await apiPost("/api/plan", {
      dialect: el("dialectSelect").value,
      baseline_sql: el("baselineSql").value,
      query_sql: q,
      assumed_rows: 100000,
    });
    el("explainTextBox").textContent = res.explain || "";
    renderPlanSvg(res.tree);
  } catch (err) {
    el("explainTextBox").textContent = "Plan error: " + err.message;
  }
}

function renderPlanSvg(root) {
  if (!root) return;
  const nodes = [];
  const edges = [];
  function layout(node, depth, xMin, xMax) {
    const x = (xMin + xMax) / 2;
    const y = 36 + depth * 74;
    const id = nodes.length;
    nodes.push({ id, x, y, op: node.op, rows: node.cost ? node.cost.estimated_rows : 0, cost: node.cost ? node.cost.total_cost : 0 });
    const ch = node.children || [];
    const span = (xMax - xMin) / Math.max(1, ch.length);
    ch.forEach((c, i) => {
      const cid = layout(c, depth + 1, xMin + i * span, xMin + (i + 1) * span);
      edges.push({ from: nodes[id], to: nodes[cid] });
    });
    return id;
  }
  const svgW = 760;
  layout(root, 0, 20, svgW - 20);
  const maxD = Math.max(...nodes.map((n) => n.y)) + 50;
  const edgeSvg = edges.map((e) => `<line x1="${e.from.x}" y1="${e.from.y + 18}" x2="${e.to.x}" y2="${e.to.y - 18}" stroke="#334155" stroke-width="2" />`).join("");
  const nodeSvg = nodes.map((n) => `
    <g transform="translate(${n.x}, ${n.y})">
      <rect x="-78" y="-20" width="156" height="40" rx="7" fill="#1e293b" stroke="#38bdf8" stroke-width="1.2" />
      <text x="0" y="-3" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="600">${escapeHtml(n.op)}</text>
      <text x="0" y="12" text-anchor="middle" fill="#94a3b8" font-size="10">cost=${n.cost} rows=${n.rows}</text>
    </g>`).join("");
  el("planSvgContainer").innerHTML = `<svg width="${svgW}" height="${Math.max(150, maxD)}" viewBox="0 0 ${svgW} ${Math.max(150, maxD)}">${edgeSvg}${nodeSvg}</svg>`;
}

async function parseAndTranspile() {
  const sql = el("migrationSql").value || el("baselineSql").value;
  try {
    const parsed = await apiPost("/api/parse", { dialect: el("dialectSelect").value, sql });
    el("astJsonBox").textContent = JSON.stringify(parsed.statements, null, 2);
    const tr = await apiPost("/api/transpile", {
      source_dialect: el("dialectSelect").value,
      target_dialect: el("transpileTarget").value,
      sql,
    });
    el("transpiledSqlBox").textContent = tr.sql + (tr.warnings.length ? `\n\n-- Warnings:\n-- ${tr.warnings.join("\n-- ")}` : "");
  } catch (err) {
    el("astJsonBox").textContent = err.message;
  }
}

async function generateSynthPreview() {
  try {
    const res = await apiPost("/api/synth", {
      dialect: el("dialectSelect").value,
      baseline_sql: el("baselineSql").value,
      rows: Number(el("synthRowsInput").value) || 20,
      seed: Number(el("seedInput").value) || 42,
      workload_queries: 10,
    });
    el("synthSummaryBox").innerHTML = Object.entries(res.summary.table_counts || {})
      .map(([t, cnt]) => `<div class="finding-item info"><div class="finding-title">${escapeHtml(t)}: ${cnt} synthetic rows generated</div></div>`)
      .join("");
    el("synthSqlBox").textContent = res.inserts_sql || "";
  } catch (err) {
    el("synthSqlBox").textContent = "Synthetic gen error: " + err.message;
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  bindTabs();
  el("scenarioSelect").addEventListener("change", () => {
    const sc = state.scenarios.find((s) => s.scenario_id === el("scenarioSelect").value);
    if (sc) applyScenario(sc);
  });
  el("runSimBtn").addEventListener("click", runSimulation);
  el("planSingleBtn").addEventListener("click", explainSingleQuery);
  el("parseAstBtn").addEventListener("click", parseAndTranspile);
  el("transpileTarget").addEventListener("change", parseAndTranspile);
  el("genSynthBtn").addEventListener("click", generateSynthPreview);
  el("expandBtn").addEventListener("click", async () => {
    await runSimulation();
    document.querySelector('.tab[data-tab="expand"]').click();
  });

  await loadScenarios();
  await runSimulation();
});
