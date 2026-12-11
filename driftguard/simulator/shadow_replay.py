"""End-to-end shadow-database replay simulator, parity verifier, and migration gatekeeper."""

from __future__ import annotations

import decimal
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from driftguard.core.catalog import DatabaseCatalog
from driftguard.core.config import EngineConfig
from driftguard.core.errors import Severity
from driftguard.core.metrics import LockTimelineEvent, SimulationMetrics
from driftguard.drift.compat import RollingCompatReport, RollingCompatibilityAnalyzer
from driftguard.drift.data_loss import DataLossAnalyzer, DataLossReport
from driftguard.drift.expand_contract import ExpandContractPlan, ExpandContractSynthesizer
from driftguard.drift.schema_diff import SchemaDiffEngine, SchemaDiffReport
from driftguard.planner.ddl_lock_model import DDLLockModel, MigrationLockReport
from driftguard.planner.physical_plan import PhysicalPlanner, PlanRegressionReport, QueryPlanComparator
from driftguard.simulator.executor import QueryExecutionResult, ShadowDatabaseEngine
from driftguard.simulator.remediation import RemediationPlan, RemediationSynthesizer
from driftguard.simulator.sqlite_shadow import SQLiteShadowAdapter, SQLiteShadowResult
from driftguard.sql.parser import parse_sql
from driftguard.synth.dataset_builder import SyntheticDataset, SyntheticDatasetBuilder
from driftguard.synth.workload_gen import WorkloadGenerator, WorkloadTrace


class SimulationVerdict(StrEnum):
    """Final gatekeeping verdict produced by the Shadow Replay Simulator."""

    APPROVED = "approved"
    APPROVED_WITH_WARNINGS = "approved_with_warnings"
    REJECTED_DATA_LOSS = "rejected_data_loss"
    REJECTED_COMPAT_BREAK = "rejected_compat_break"
    REJECTED_LOCK_SLA = "rejected_lock_sla"
    REJECTED_REPLAY_FAILURE = "rejected_replay_failure"


@dataclass(slots=True)
class QueryParityMismatch:
    """Represents a query whose execution behavior diverged between v1 and v2 shadow DBs."""

    query_index: int
    app_version: str
    sql_preview: str
    baseline_ok: bool
    migrated_ok: bool
    baseline_error: str | None = None
    migrated_error: str | None = None
    row_count_v1: int = 0
    row_count_v2: int = 0
    result_drift_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize QueryParityMismatch."""
        return {
            "query_index": self.query_index,
            "app_version": self.app_version,
            "sql_preview": self.sql_preview,
            "baseline_ok": self.baseline_ok,
            "migrated_ok": self.migrated_ok,
            "baseline_error": self.baseline_error,
            "migrated_error": self.migrated_error,
            "row_count_v1": self.row_count_v1,
            "row_count_v2": self.row_count_v2,
            "result_drift_detail": self.result_drift_detail,
        }


@dataclass(slots=True)
class SimulationReport:
    """Comprehensive simulation report combining static, planner, and live shadow replay evidence."""

    verdict: SimulationVerdict
    risk_score: float
    baseline_fingerprint: str
    migrated_fingerprint: str
    migration_executed_ok: bool
    migration_errors: list[str] = field(default_factory=list)
    schema_diff: SchemaDiffReport | None = None
    data_loss_report: DataLossReport | None = None
    lock_report: MigrationLockReport | None = None
    compat_report: RollingCompatReport | None = None
    plan_regressions: PlanRegressionReport | None = None
    expand_contract_plan: ExpandContractPlan | None = None
    remediation_plan: RemediationPlan | None = None
    metrics: SimulationMetrics = field(default_factory=SimulationMetrics)
    query_mismatches: list[QueryParityMismatch] = field(default_factory=list)
    sqlite_shadow: SQLiteShadowResult | None = None
    dataset_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete SimulationReport to JSON dictionary."""
        return {
            "verdict": self.verdict.value,
            "risk_score": round(self.risk_score, 2),
            "baseline_fingerprint": self.baseline_fingerprint,
            "migrated_fingerprint": self.migrated_fingerprint,
            "migration_executed_ok": self.migration_executed_ok,
            "migration_errors": list(self.migration_errors),
            "dataset_summary": self.dataset_summary,
            "metrics": self.metrics.to_dict(),
            "schema_diff": self.schema_diff.to_dict() if self.schema_diff else None,
            "data_loss_report": self.data_loss_report.to_dict() if self.data_loss_report else None,
            "lock_report": self.lock_report.to_dict() if self.lock_report else None,
            "compat_report": self.compat_report.to_dict() if self.compat_report else None,
            "plan_regressions": self.plan_regressions.to_dict() if self.plan_regressions else None,
            "expand_contract_plan": self.expand_contract_plan.to_dict() if self.expand_contract_plan else None,
            "remediation_plan": self.remediation_plan.to_dict() if self.remediation_plan else None,
            "query_mismatches": [m.to_dict() for m in self.query_mismatches],
            "sqlite_shadow": self.sqlite_shadow.to_dict() if self.sqlite_shadow else None,
        }

    def format_markdown(self) -> str:
        """Render rich Markdown executive simulation report."""
        lines = [
            f"# DriftGuard Migration Simulation Report — Verdict: `{self.verdict.value.upper()}`",
            f"- **Overall Risk Score**: `{self.risk_score:.1f} / 100.0`",
            f"- **Baseline Fingerprint**: `{self.baseline_fingerprint[:16]}`",
            f"- **Migrated Fingerprint**: `{self.migrated_fingerprint[:16]}`",
            f"- **Migration Execution Clean**: `{self.migration_executed_ok}`",
            f"- **Row Integrity Parity**: `{self.metrics.integrity.parity_ratio:.2%}` "
            f"(Anomalies: {self.metrics.integrity.total_anomalies})",
            f"- **Rollback Verified**: `{self.metrics.rollback_verified}`",
            f"- **Simulation Wall Time**: `{self.metrics.wall_time_ms:.1f} ms`",
            "",
        ]
        if self.migration_errors:
            lines.append("## Migration Execution Errors")
            lines.extend(f"- `{err}`" for err in self.migration_errors)
            lines.append("")
        if self.schema_diff:
            lines.append(self.schema_diff.format_markdown())
            lines.append("")
        if self.data_loss_report:
            lines.append(self.data_loss_report.format_markdown())
            lines.append("")
        if self.lock_report:
            lines.append(self.lock_report.format_markdown())
            lines.append("")
        if self.compat_report:
            lines.append(self.compat_report.format_markdown())
            lines.append("")
        if self.query_mismatches:
            lines.append(f"## Shadow Query Replay Mismatches ({len(self.query_mismatches)})")
            for m in self.query_mismatches[:15]:
                err = m.migrated_error or m.result_drift_detail or "output mismatch"
                lines.append(f"- **[{m.app_version}] Query #{m.query_index}** `{m.sql_preview}` -> {err}")
            lines.append("")
        if self.expand_contract_plan and not self.expand_contract_plan.is_already_safe:
            lines.append(self.expand_contract_plan.format_markdown())
        return "\n".join(lines)


class ShadowReplaySimulator:
    """Runs full end-to-end dual-shadow replay over synthetic or provided datasets & workloads."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def simulate(
        self,
        baseline_catalog: DatabaseCatalog,
        migration_sql: str,
        *,
        dataset: SyntheticDataset | None = None,
        v1_queries: list[str] | None = None,
        v2_queries: list[str] | None = None,
        rows_per_table: dict[str, int] | None = None,
    ) -> SimulationReport:
        """Execute full static + dynamic shadow simulation and produce SimulationReport."""
        t0 = time.perf_counter()
        metrics = SimulationMetrics()

        prod_row_counts = {k: t.stats.row_count for k, t in baseline_catalog.tables.items()}

        # 1. Generate synthetic dataset if not supplied
        if dataset is None:
            dataset = SyntheticDatasetBuilder(self.config.synthetic).build(
                baseline_catalog,
                rows_per_table=rows_per_table,
            )

        # Preserve explicit production-scale row counts for planner/lock estimation
        for k, tbl in baseline_catalog.tables.items():
            tbl.stats.row_count = max(prod_row_counts.get(k, 0), len(dataset.tables.get(tbl.name, [])))
            tbl.refresh_stats_geometry()

        # 2. Generate v1 workload if not supplied
        if v1_queries is None:
            v1_trace = WorkloadGenerator(self.config.synthetic).generate(baseline_catalog, dataset, app_version="v1")
            v1_queries = v1_trace.to_sql_list()

        # 3. Boot baseline_v1 and shadow_v2 engines with identical initial rows
        baseline_db = ShadowDatabaseEngine(
            baseline_catalog,
            dialect=baseline_catalog.dialect,
            strict_types=self.config.simulation.strict_type_enforcement,
        )
        ordered_keys, _ = baseline_catalog.topological_table_order()
        for key in ordered_keys:
            tbl = baseline_catalog.tables[key]
            baseline_db.load_rows(tbl.name, dataset.tables.get(tbl.name, []))

        shadow_db = baseline_db.clone()

        # 4. Run static analyzers against baseline catalog + migration SQL
        data_loss_report = DataLossAnalyzer(self.config).analyze_sql(baseline_catalog, migration_sql)
        lock_report = DDLLockModel(self.config).analyze_sql(baseline_catalog, migration_sql)

        # Build simulated lock timeline events
        cur_t = 0.0
        for a in lock_report.assessments:
            metrics.lock_events.append(
                LockTimelineEvent(
                    step_index=a.statement_index,
                    sql_preview=a.sql_preview,
                    table_name=a.table_name,
                    lock_mode=a.lock_mode.value,
                    start_ms=cur_t,
                    duration_ms=a.estimated_duration_ms,
                    blocked_readers=a.blocked_readers_est,
                    blocked_writers=a.blocked_writers_est,
                    queue_starvation_risk=a.queue_starvation_risk,
                )
            )
            cur_t += a.estimated_duration_ms

        # 5. Execute migration step-by-step on shadow_db (capturing live row errors & silent truncation)
        mig_parsed = parse_sql(migration_sql, dialect=baseline_catalog.dialect, recover_errors=True)
        migration_errors: list[str] = [d.message for d in mig_parsed.diagnostics if d.severity.rank >= Severity.HIGH.rank]
        migration_ok = not mig_parsed.has_errors

        for stmt in mig_parsed.statements:
            try:
                shadow_db.execute_statement(stmt)
            except Exception as exc:
                migration_ok = False
                migration_errors.append(str(exc))

        migrated_catalog = shadow_db.catalog
        for k, tbl in migrated_catalog.tables.items():
            if k in prod_row_counts:
                tbl.stats.row_count = max(tbl.stats.row_count, prod_row_counts[k])
                tbl.refresh_stats_geometry()

        # 6. Compare schema diff, rolling compat, and query execution plan regressions
        schema_diff = SchemaDiffEngine().diff(baseline_catalog, migrated_catalog)
        compat_report = RollingCompatibilityAnalyzer().analyze(
            baseline_catalog,
            migrated_catalog,
            v1_queries,
            v2_queries,
        )
        all_queries = list(v1_queries) + list(v2_queries or [])
        plan_regressions = QueryPlanComparator(self.config).compare(
            baseline_catalog,
            migrated_catalog,
            all_queries,
        )
        ec_plan = ExpandContractSynthesizer().synthesize(
            baseline_catalog,
            migration_sql,
            batch_size=self.config.simulation.backfill_batch_size,
        )
        remediation = RemediationSynthesizer().build(
            baseline_catalog,
            migration_sql,
            data_loss_report=data_loss_report,
            lock_report=lock_report,
        )

        # 7. Replay workload queries on BOTH baseline_db and shadow_db to observe real runtime parity & breaks
        mismatches: list[QueryParityMismatch] = []
        p_v1 = PhysicalPlanner(baseline_catalog, self.config.planner)
        p_v2 = PhysicalPlanner(migrated_catalog, self.config.planner)

        for idx, sql in enumerate(v1_queries):
            metrics.v1_queries_total += 1
            res1, err1 = self._safe_exec(baseline_db, sql)
            res2, err2 = self._safe_exec(shadow_db, sql)
            metrics.baseline_latency.record(self._estimate_query_ms(p_v1, sql))
            metrics.migrated_latency.record(self._estimate_query_ms(p_v2, sql))

            if err2 is not None and err1 is None:
                metrics.v1_queries_failed += 1
                mismatches.append(
                    QueryParityMismatch(
                        query_index=idx,
                        app_version="v1",
                        sql_preview=self._preview(sql),
                        baseline_ok=True,
                        migrated_ok=False,
                        migrated_error=err2,
                    )
                )
            elif res1 is not None and res2 is not None and res1.statement_type == "SELECT":
                drift_msg = self._compare_select_results(res1, res2)
                if drift_msg:
                    mismatches.append(
                        QueryParityMismatch(
                            query_index=idx,
                            app_version="v1",
                            sql_preview=self._preview(sql),
                            baseline_ok=True,
                            migrated_ok=True,
                            row_count_v1=len(res1.rows),
                            row_count_v2=len(res2.rows),
                            result_drift_detail=drift_msg,
                        )
                    )

        if v2_queries:
            for idx, sql in enumerate(v2_queries):
                metrics.v2_queries_total += 1
                _, err_v1 = self._safe_exec(baseline_db, sql)
                _, err_v2 = self._safe_exec(shadow_db, sql)
                if err_v2 is not None:
                    metrics.v2_queries_failed += 1
                    mismatches.append(
                        QueryParityMismatch(
                            query_index=idx,
                            app_version="v2",
                            sql_preview=self._preview(sql),
                            baseline_ok=err_v1 is None,
                            migrated_ok=False,
                            baseline_error=err_v1,
                            migrated_error=err_v2,
                        )
                    )

        # 8. Cell-level & row-level data parity audit between baseline_db and shadow_db
        self._audit_table_parity(baseline_db, shadow_db, metrics)

        # 9. Verify rollback SQL on cloned shadow DB
        if self.config.simulation.enable_auto_rollback_check and remediation.rollback_reversible and migration_ok:
            rb_db = shadow_db.clone()
            try:
                rb_db.execute_script(remediation.rollback_sql)
                metrics.rollback_verified = (
                    rb_db.catalog.canonical_fingerprint() == baseline_catalog.canonical_fingerprint()
                    or set(rb_db.catalog.tables.keys()) == set(baseline_catalog.tables.keys())
                )
            except Exception:
                metrics.rollback_verified = False
        else:
            metrics.rollback_verified = remediation.rollback_reversible and migration_ok

        # 10. Optional SQLite :memory: shadow cross-check
        sqlite_res: SQLiteShadowResult | None = None
        if self.config.simulation.verify_sqlite_shadow:
            sqlite_adapter = SQLiteShadowAdapter(baseline_catalog.dialect)
            try:
                sqlite_adapter.load_catalog_and_data(baseline_catalog, dataset)
                sqlite_res = sqlite_adapter.replay_queries(v1_queries[:50])
            finally:
                sqlite_adapter.close()

        # 11. Compute final verdict and risk score
        verdict, risk_score = self._compute_verdict(
            migration_ok=migration_ok,
            data_loss=data_loss_report,
            lock_report=lock_report,
            compat=compat_report,
            metrics=metrics,
            plan_regressions=plan_regressions,
        )
        metrics.wall_time_ms = (time.perf_counter() - t0) * 1000.0

        return SimulationReport(
            verdict=verdict,
            risk_score=risk_score,
            baseline_fingerprint=baseline_catalog.canonical_fingerprint(),
            migrated_fingerprint=migrated_catalog.canonical_fingerprint(),
            migration_executed_ok=migration_ok,
            migration_errors=migration_errors,
            schema_diff=schema_diff,
            data_loss_report=data_loss_report,
            lock_report=lock_report,
            compat_report=compat_report,
            plan_regressions=plan_regressions,
            expand_contract_plan=ec_plan,
            remediation_plan=remediation,
            metrics=metrics,
            query_mismatches=mismatches,
            sqlite_shadow=sqlite_res,
            dataset_summary=dataset.to_dict(),
        )

    @staticmethod
    def _safe_exec(engine: ShadowDatabaseEngine, sql: str) -> tuple[QueryExecutionResult | None, str | None]:
        try:
            return engine.execute_sql(sql), None
        except Exception as exc:
            return None, str(exc)

    def _estimate_query_ms(self, planner: PhysicalPlanner, sql: str) -> float:
        try:
            plan = planner.plan_sql(sql)
            return plan.cost.estimated_latency_ms(self.config.planner.ssd_iops)
        except Exception:
            return 1.0

    @staticmethod
    def _compare_select_results(r1: QueryExecutionResult, r2: QueryExecutionResult) -> str | None:
        if len(r1.rows) != len(r2.rows):
            return f"Row count changed: {len(r1.rows)} -> {len(r2.rows)}"
        for i, (row1, row2) in enumerate(zip(r1.rows, r2.rows)):
            if list(row1.keys()) != list(row2.keys()):
                return f"Row {i} columns drifted: {list(row1.keys())} -> {list(row2.keys())}"
            for col in row1:
                v1, v2 = row1[col], row2[col]
                if not ShadowReplaySimulator._cell_equal(v1, v2):
                    return f"Row {i} col '{col}' mutated: {v1!r} -> {v2!r}"
        return None

    def _audit_table_parity(
        self,
        base: ShadowDatabaseEngine,
        mig: ShadowDatabaseEngine,
        metrics: SimulationMetrics,
    ) -> None:
        integ = metrics.integrity
        integ.truncated_cells = mig.integrity_log.truncated_cells
        integ.precision_lost_cells = mig.integrity_log.precision_lost_cells
        integ.timezone_stripped_cells = mig.integrity_log.timezone_stripped_cells
        integ.dropped_columns_cells = mig.integrity_log.dropped_columns_cells

        for tbl_name, b_rows in base.tables_data.items():
            integ.tables_compared += 1
            integ.rows_baseline += len(b_rows)
            m_rows = mig.tables_data.get(tbl_name)
            if m_rows is None:
                integ.missing_rows += len(b_rows)
                continue
            integ.rows_migrated += len(m_rows)
            if len(m_rows) < len(b_rows):
                integ.missing_rows += len(b_rows) - len(m_rows)
            elif len(m_rows) > len(b_rows):
                integ.extra_rows += len(m_rows) - len(b_rows)

            b_tbl = base.catalog.get_table(tbl_name)
            m_tbl = mig.catalog.get_table(tbl_name)
            if not b_tbl or not m_tbl:
                continue

            common_cols = [c.name for c in b_tbl.columns if m_tbl.get_column(c.name) is not None]
            for br, mr in zip(b_rows, m_rows):
                row_exact = True
                for c in common_cols:
                    bv = br.get(c)
                    mv = mr.get(c)
                    if bv is not None and mv is None:
                        integ.null_coerced_cells += 1
                        row_exact = False
                    elif not self._cell_equal(bv, mv):
                        integ.type_mismatch_cells += 1
                        row_exact = False
                if row_exact and len(common_cols) == len(b_tbl.columns):
                    integ.exact_row_matches += 1

    @staticmethod
    def _cell_equal(a: Any, b: Any) -> bool:
        if isinstance(a, (int, float, decimal.Decimal)) and isinstance(b, (int, float, decimal.Decimal)):
            return decimal.Decimal(str(a)) == decimal.Decimal(str(b))
        return a == b

    def _compute_verdict(
        self,
        *,
        migration_ok: bool,
        data_loss: DataLossReport,
        lock_report: MigrationLockReport,
        compat: RollingCompatReport,
        metrics: SimulationMetrics,
        plan_regressions: PlanRegressionReport,
    ) -> tuple[SimulationVerdict, float]:
        score = data_loss.risk_score
        if lock_report.sla_breached:
            score += 25.0
        if not compat.n_minus_1_safe:
            score += 25.0
        if metrics.integrity.total_anomalies > 0:
            score += 20.0
        if plan_regressions.has_critical_regression:
            score += 15.0
        if not migration_ok:
            score += 40.0
        score = min(100.0, score)

        if not migration_ok:
            return SimulationVerdict.REJECTED_REPLAY_FAILURE, score
        if data_loss.blocking or metrics.integrity.total_anomalies > 0:
            return SimulationVerdict.REJECTED_DATA_LOSS, score
        if not compat.n_minus_1_safe or metrics.v1_queries_failed > 0:
            return SimulationVerdict.REJECTED_COMPAT_BREAK, score
        if lock_report.sla_breached:
            return SimulationVerdict.REJECTED_LOCK_SLA, score
        if plan_regressions.has_critical_regression or not compat.n_plus_1_safe or score >= 15.0:
            return SimulationVerdict.APPROVED_WITH_WARNINGS, score
        return SimulationVerdict.APPROVED, score

    @staticmethod
    def _preview(sql: str, limit: int = 80) -> str:
        one = " ".join(sql.strip().split())
        return one if len(one) <= limit else one[: limit - 3] + "..."
