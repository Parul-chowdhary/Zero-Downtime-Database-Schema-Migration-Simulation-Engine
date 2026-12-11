"""Static and catalog-aware data-loss risk analyzer for SQL migrations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import DatabaseCatalog
from driftguard.core.config import DataLossPolicy, EngineConfig
from driftguard.core.errors import Severity
from driftguard.core.types import CastSafety, evaluate_type_transition, parse_type_spec
from driftguard.sql.ast_nodes import (
    AddColumnAction,
    AddConstraintAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    AlterTypeStmt,
    ChangeColumnAction,
    DeleteStmt,
    DropColumnAction,
    DropTableStmt,
    ModifyColumnAction,
    RenameColumnAction,
    RenameTableAction,
    SetNotNullAction,
    Statement,
    TruncateStmt,
    UpdateStmt,
)
from driftguard.sql.catalog_applier import CatalogApplier
from driftguard.sql.parser import parse_sql


@dataclass(slots=True)
class DataLossFinding:
    """Single data-loss or destructive-migration finding."""

    rule_id: str
    category: str
    severity: Severity
    statement_index: int
    table_name: str
    title: str
    detail: str
    column_name: str | None = None
    affected_rows_estimate: int = 0
    edge_cases: tuple[str, ...] = ()
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to dictionary."""
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity.value,
            "statement_index": self.statement_index,
            "table_name": self.table_name,
            "column_name": self.column_name,
            "title": self.title,
            "detail": self.detail,
            "affected_rows_estimate": self.affected_rows_estimate,
            "edge_cases": list(self.edge_cases),
            "remediation": self.remediation,
        }


@dataclass(slots=True)
class DataLossReport:
    """Aggregated data-loss audit over a migration script."""

    findings: list[DataLossFinding] = field(default_factory=list)
    risk_score: float = 0.0
    blocking: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize full DataLossReport."""
        return {
            "risk_score": round(self.risk_score, 2),
            "blocking": self.blocking,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }

    def format_markdown(self) -> str:
        """Render DataLossReport as readable Markdown."""
        lines = [
            f"## Data-Loss Risk Analysis (Score: {self.risk_score:.1f}/100, Blocking: {self.blocking})",
            "",
        ]
        if not self.findings:
            lines.append("No data-loss risks detected.")
            return "\n".join(lines)
        for f in self.findings:
            loc = f"{f.table_name}.{f.column_name}" if f.column_name else f.table_name
            lines.append(f"- **[{f.severity.value.upper()}] {f.rule_id} (`{loc}`)**: {f.title} — {f.detail}")
            if f.remediation:
                lines.append(f"  - *Remediation*: {f.remediation}")
        return "\n".join(lines)


class DataLossAnalyzer:
    """Evaluates migration statements step-by-step against catalog state to detect data loss."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.policy: DataLossPolicy = self.config.data_loss_policy

    def analyze_sql(self, baseline: DatabaseCatalog, migration_sql: str) -> DataLossReport:
        """Parse migration SQL and inspect every statement sequentially."""
        parsed = parse_sql(migration_sql, dialect=baseline.dialect, recover_errors=True)
        return self.analyze_statements(baseline, parsed.statements)

    def analyze_statements(self, baseline: DatabaseCatalog, statements: list[Statement]) -> DataLossReport:
        """Analyze parsed AST statements while progressively advancing a cloned catalog."""
        working = baseline.clone()
        applier = CatalogApplier(working)
        findings: list[DataLossFinding] = []

        for idx, stmt in enumerate(statements):
            self._inspect_statement(working, stmt, idx, findings)
            try:
                applier.apply_statement(stmt)
            except Exception:
                # Continue analyzing subsequent statements even if an earlier DDL referenced an external table
                pass

        weights = {
            Severity.INFO: 0.0,
            Severity.LOW: 5.0,
            Severity.MEDIUM: 15.0,
            Severity.HIGH: 30.0,
            Severity.CRITICAL: 50.0,
            Severity.FATAL: 75.0,
        }
        score = min(100.0, sum(weights.get(f.severity, 10.0) for f in findings))
        blocking = any(f.severity.rank >= Severity.HIGH.rank and f.rule_id != "DL008" for f in findings)
        return DataLossReport(findings=findings, risk_score=score, blocking=blocking)

    def _inspect_statement(
        self,
        catalog: DatabaseCatalog,
        stmt: Statement,
        idx: int,
        findings: list[DataLossFinding],
    ) -> None:
        if isinstance(stmt, DropTableStmt):
            for t in stmt.tables:
                tbl = catalog.get_table(t.name, t.schema)
                rows = tbl.stats.row_count if tbl else 0
                refs = catalog.referencing_foreign_keys(t.name)
                dep_views = catalog.dependent_views_for_table(t.name)
                sev = Severity.INFO if self.policy.allow_drop_table else Severity.CRITICAL
                extra = ""
                if refs:
                    extra += f" Referenced by FKs from {[r[0].name for r in refs]}."
                if dep_views:
                    extra += f" Breaks views {[v.name for v in dep_views]}."
                findings.append(
                    DataLossFinding(
                        rule_id="DL001",
                        category="destructive_drop",
                        severity=sev,
                        statement_index=idx,
                        table_name=t.name,
                        title="Destructive DROP TABLE",
                        detail=f"Dropping '{t.name}' permanently destroys ~{rows} rows.{extra}",
                        affected_rows_estimate=rows,
                        remediation="Archive table, verify zero live queries, and defer DROP to Contract phase.",
                    )
                )
            return

        if isinstance(stmt, TruncateStmt):
            for t in stmt.tables:
                tbl = catalog.get_table(t.name, t.schema)
                rows = tbl.stats.row_count if tbl else 0
                sev = Severity.INFO if self.policy.allow_truncate else Severity.CRITICAL
                findings.append(
                    DataLossFinding(
                        rule_id="DL001",
                        category="destructive_truncate",
                        severity=sev,
                        statement_index=idx,
                        table_name=t.name,
                        title="Unconditional TRUNCATE TABLE",
                        detail=f"TRUNCATE deletes all ~{rows} rows in '{t.name}' without WHERE filter.",
                        affected_rows_estimate=rows,
                        remediation="Use scoped batched DELETE or snapshot table before truncating.",
                    )
                )
            return

        if isinstance(stmt, DeleteStmt) and stmt.where_expr is None:
            tbl = catalog.get_table(stmt.table.name, stmt.table.schema)
            rows = tbl.stats.row_count if tbl else 0
            findings.append(
                DataLossFinding(
                    rule_id="DL006",
                    category="unbounded_dml",
                    severity=Severity.CRITICAL,
                    statement_index=idx,
                    table_name=stmt.table.name,
                    title="Unbounded DELETE without WHERE",
                    detail=f"DELETE FROM '{stmt.table.name}' lacks a WHERE predicate and wipes all ~{rows} rows.",
                    affected_rows_estimate=rows,
                    remediation="Add explicit WHERE filter or batch bounds.",
                )
            )
            return

        if isinstance(stmt, UpdateStmt) and stmt.where_expr is None:
            tbl = catalog.get_table(stmt.table.name, stmt.table.schema)
            rows = tbl.stats.row_count if tbl else 0
            findings.append(
                DataLossFinding(
                    rule_id="DL006",
                    category="unbounded_dml",
                    severity=Severity.HIGH,
                    statement_index=idx,
                    table_name=stmt.table.name,
                    title="Unbounded full-table UPDATE without WHERE",
                    detail=f"Backfill UPDATE on '{stmt.table.name}' overwrites all ~{rows} rows in a single transaction.",
                    affected_rows_estimate=rows,
                    remediation="Chunk backfill updates by primary key range (e.g. 5,000 rows per batch).",
                )
            )
            return

        if isinstance(stmt, AlterTypeStmt) and stmt.rename_from:
            findings.append(
                DataLossFinding(
                    rule_id="DL009",
                    category="enum_drift",
                    severity=Severity.HIGH,
                    statement_index=idx,
                    table_name=stmt.name.name,
                    title="ENUM value rename breaks existing app literals",
                    detail=f"Renaming enum member '{stmt.rename_from}' -> '{stmt.rename_to}' breaks v1 queries reading/writing old label.",
                    remediation="Add new enum value first, dual-map in app code, backfill, then deprecate old value.",
                )
            )
            return

        if isinstance(stmt, AlterTableStmt):
            tbl = catalog.get_table(stmt.table.name, stmt.table.schema)
            rows = tbl.stats.row_count if tbl else 0
            for act in stmt.actions:
                self._inspect_alter_action(catalog, stmt.table.name, tbl, rows, act, idx, findings)

    def _inspect_alter_action(
        self,
        catalog: DatabaseCatalog,
        table_name: str,
        tbl: Any,
        rows: int,
        act: Any,
        idx: int,
        findings: list[DataLossFinding],
    ) -> None:
        if isinstance(act, DropColumnAction):
            sev = Severity.INFO if self.policy.allow_drop_column else Severity.CRITICAL
            dep_views = [v.name for v in catalog.dependent_views_for_table(table_name)]
            extra = f" Dependent views: {dep_views}." if dep_views else ""
            findings.append(
                DataLossFinding(
                    rule_id="DL001",
                    category="drop_column",
                    severity=sev,
                    statement_index=idx,
                    table_name=table_name,
                    column_name=act.column_name,
                    title="Destructive DROP COLUMN",
                    detail=f"Dropping column '{table_name}.{act.column_name}' irreversibly discards data across ~{rows} rows.{extra}",
                    affected_rows_estimate=rows,
                    remediation="Remove column references in app code first, run shadow replay, then drop in Contract phase.",
                )
            )
            return

        if isinstance(act, AlterColumnTypeAction):
            if tbl is None:
                return
            col = tbl.get_column(act.column_name)
            if col is None:
                return
            dst_type = act.data_type or parse_type_spec(act.data_type_raw, catalog.dialect)
            compat = evaluate_type_transition(col.data_type, dst_type, catalog.dialect)
            if compat.data_loss_risk:
                rule_id = "DL007" if compat.safety in {CastSafety.ENCODING_LOSS, CastSafety.TIMEZONE_LOSS} else "DL002"
                allow = (
                    (compat.safety == CastSafety.ENCODING_LOSS and self.policy.allow_encoding_downgrade)
                    or (compat.safety == CastSafety.TIMEZONE_LOSS and self.policy.allow_timezone_strip)
                    or (
                        compat.safety in {CastSafety.PRECISION_LOSS, CastSafety.TRUNCATION_RISK, CastSafety.RANGE_OVERFLOW_RISK}
                        and self.policy.allow_narrowing_cast
                    )
                )
                sev = Severity.LOW if allow else Severity.CRITICAL
                findings.append(
                    DataLossFinding(
                        rule_id=rule_id,
                        category=compat.safety.value,
                        severity=sev,
                        statement_index=idx,
                        table_name=table_name,
                        column_name=act.column_name,
                        title=f"Lossy type conversion ({compat.safety.value})",
                        detail=compat.summary,
                        affected_rows_estimate=rows,
                        edge_cases=compat.edge_cases,
                        remediation="Use shadow column + batched validated backfill + parity verification.",
                    )
                )
            return

        if isinstance(act, (ModifyColumnAction, ChangeColumnAction)):
            if tbl is None:
                return
            old_col_name = act.old_name if isinstance(act, ChangeColumnAction) else act.column.name
            col = tbl.get_column(old_col_name)
            if col is not None:
                dst_type = act.column.data_type or parse_type_spec(act.column.data_type_raw, catalog.dialect)
                compat = evaluate_type_transition(col.data_type, dst_type, catalog.dialect)
                if compat.data_loss_risk:
                    findings.append(
                        DataLossFinding(
                            rule_id="DL002",
                            category=compat.safety.value,
                            severity=Severity.CRITICAL,
                            statement_index=idx,
                            table_name=table_name,
                            column_name=old_col_name,
                            title="Lossy MySQL MODIFY/CHANGE COLUMN",
                            detail=compat.summary,
                            affected_rows_estimate=rows,
                            edge_cases=compat.edge_cases,
                            remediation="Create shadow column, backfill safely, and verify row parity before swap.",
                        )
                    )
            if isinstance(act, ChangeColumnAction) and act.old_name.lower() != act.column.name.lower():
                findings.append(
                    DataLossFinding(
                        rule_id="DL008",
                        category="column_rename",
                        severity=Severity.HIGH,
                        statement_index=idx,
                        table_name=table_name,
                        column_name=act.old_name,
                        title="Direct column rename breaks rolling deployments",
                        detail=f"Renaming '{act.old_name}' -> '{act.column.name}' breaks in-flight v1 queries.",
                        remediation="Use Expand-and-Contract dual-write column instead of direct rename.",
                    )
                )
            return

        if isinstance(act, SetNotNullAction):
            if tbl is not None:
                col = tbl.get_column(act.column_name)
                null_frac = tbl.stats.column_stats[col.name].null_frac if (col and col.name in tbl.stats.column_stats) else 0.0
                est_nulls = int(rows * null_frac)
                findings.append(
                    DataLossFinding(
                        rule_id="DL003",
                        category="nullability_tightening",
                        severity=Severity.HIGH,
                        statement_index=idx,
                        table_name=table_name,
                        column_name=act.column_name,
                        title="Synchronous SET NOT NULL check risk",
                        detail=(
                            f"Setting NOT NULL on '{table_name}.{act.column_name}' fails if any existing NULL rows exist "
                            f"(estimated NULL rows: {est_nulls}) and acquires ACCESS EXCLUSIVE full-table scan."
                        ),
                        affected_rows_estimate=est_nulls or rows,
                        remediation="Add CHECK (col IS NOT NULL) NOT VALID, backfill NULLs in batches, then VALIDATE CONSTRAINT.",
                    )
                )
            return

        if isinstance(act, AddColumnAction):
            has_not_null = any(c.kind == "NOT_NULL" for c in act.column.constraints)
            has_default = any(c.kind == "DEFAULT" for c in act.column.constraints)
            if has_not_null and not has_default and not act.column.identity and not act.column.auto_increment:
                sev = Severity.HIGH if self.policy.require_default_for_not_null else Severity.MEDIUM
                findings.append(
                    DataLossFinding(
                        rule_id="DL003",
                        category="not_null_without_default",
                        severity=sev,
                        statement_index=idx,
                        table_name=table_name,
                        column_name=act.column.name,
                        title="ADD COLUMN NOT NULL without DEFAULT",
                        detail=f"Adding non-nullable '{act.column.name}' without DEFAULT fails on populated table '{table_name}' (~{rows} rows) and breaks v1 INSERTs.",
                        affected_rows_estimate=rows,
                        remediation="Add column as nullable first, backfill, then apply validated NOT NULL constraint.",
                    )
                )
            return

        if isinstance(act, AddConstraintAction):
            con = act.constraint
            if con.kind == "UNIQUE" and not con.not_valid:
                findings.append(
                    DataLossFinding(
                        rule_id="DL004",
                        category="unique_constraint_risk",
                        severity=Severity.MEDIUM,
                        statement_index=idx,
                        table_name=table_name,
                        column_name=",".join(con.columns),
                        title="Adding UNIQUE constraint without duplicate verification",
                        detail=f"UNIQUE ({', '.join(con.columns)}) fails if duplicate keys exist and blocks concurrent writes during index build.",
                        affected_rows_estimate=rows,
                        remediation="Build UNIQUE INDEX CONCURRENTLY first, then attach constraint USING INDEX.",
                    )
                )
            elif con.kind in {"CHECK", "FOREIGN_KEY"} and not con.not_valid:
                findings.append(
                    DataLossFinding(
                        rule_id="DL005",
                        category="constraint_validation",
                        severity=Severity.HIGH,
                        statement_index=idx,
                        table_name=table_name,
                        column_name=",".join(con.columns),
                        title=f"Validating {con.kind} constraint synchronously",
                        detail=f"Adding validated {con.kind} on '{table_name}' scans ~{rows} rows under lock and aborts on orphan/invalid rows.",
                        affected_rows_estimate=rows,
                        remediation="Use NOT VALID first, clean up rows, then run VALIDATE CONSTRAINT.",
                    )
                )
            return

        if isinstance(act, RenameColumnAction):
            findings.append(
                DataLossFinding(
                    rule_id="DL008",
                    category="breaking_rename",
                    severity=Severity.HIGH,
                    statement_index=idx,
                    table_name=table_name,
                    column_name=act.old_name,
                    title="Direct column rename breaks v1 queries and views",
                    detail=f"Renaming '{table_name}.{act.old_name}' -> '{act.new_name}' causes immediate column-not-found errors during rolling deploy.",
                    remediation="Use Expand-and-Contract dual-write column + trigger instead.",
                )
            )
        elif isinstance(act, RenameTableAction):
            findings.append(
                DataLossFinding(
                    rule_id="DL008",
                    category="breaking_rename",
                    severity=Severity.HIGH,
                    statement_index=idx,
                    table_name=table_name,
                    title="Direct table rename breaks v1 queries",
                    detail=f"Renaming table '{table_name}' -> '{act.new_name.name}' breaks all active queries targeting '{table_name}'.",
                    remediation="Create compatibility VIEW with old table name or use dual-write shadow table.",
                )
            )
