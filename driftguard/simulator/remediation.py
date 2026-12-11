"""Automatic rollback script, pre-flight assertion guard, and remediation runbook generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import DatabaseCatalog
from driftguard.core.types import Dialect, render_type_for_dialect
from driftguard.drift.data_loss import DataLossReport
from driftguard.planner.ddl_lock_model import MigrationLockReport
from driftguard.sql.ast_nodes import (
    AddColumnAction,
    AddConstraintAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    CreateIndexStmt,
    CreateTableStmt,
    DropColumnAction,
    DropIndexStmt,
    DropNotNullAction,
    DropTableStmt,
    ModifyColumnAction,
    RenameColumnAction,
    RenameTableAction,
    SetNotNullAction,
    Statement,
)
from driftguard.sql.dialects import quote_identifier
from driftguard.sql.parser import parse_sql


@dataclass(slots=True)
class RemediationPlan:
    """Generated rollback script, pre-flight data validation checks, and remediation checklist."""

    dialect: Dialect
    rollback_sql: str
    rollback_reversible: bool
    irreversible_reasons: list[str] = field(default_factory=list)
    preflight_assertions_sql: list[str] = field(default_factory=list)
    checklist: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize RemediationPlan."""
        return {
            "dialect": self.dialect.value,
            "rollback_reversible": self.rollback_reversible,
            "rollback_sql": self.rollback_sql,
            "irreversible_reasons": list(self.irreversible_reasons),
            "preflight_assertions_sql": list(self.preflight_assertions_sql),
            "checklist": list(self.checklist),
        }


class RemediationSynthesizer:
    """Synthesizes inverse rollback DDL and pre-migration validation assertions."""

    def build(
        self,
        baseline: DatabaseCatalog,
        migration_sql: str,
        *,
        data_loss_report: DataLossReport | None = None,
        lock_report: MigrationLockReport | None = None,
    ) -> RemediationPlan:
        """Build rollback SQL, preflight assertion queries, and remediation steps."""
        dialect = baseline.dialect
        parsed = parse_sql(migration_sql, dialect=dialect, recover_errors=True)
        rollback_stmts: list[str] = []
        irreversible: list[str] = []
        preflight: list[str] = []
        checklist: list[str] = []

        if lock_report and not lock_report.has_lock_timeout_set:
            if dialect == Dialect.POSTGRESQL:
                preflight.append("SET lock_timeout = '2000ms';")
                preflight.append("SET statement_timeout = '30000ms';")
                checklist.append("Configure SET lock_timeout = '2000ms' to prevent queue starvation under load.")
            elif dialect == Dialect.MYSQL:
                preflight.append("SET SESSION lock_wait_timeout = 2;")
                checklist.append("Configure lock_wait_timeout = 2s before executing DDL.")

        # Build inverse statements in reverse chronological order
        for stmt in reversed(parsed.statements):
            inv, irrev = self._invert_statement(baseline, stmt, dialect)
            rollback_stmts.extend(inv)
            irreversible.extend(irrev)

        # Build pre-flight assertions for risky statements
        for stmt in parsed.statements:
            preflight.extend(self._preflight_checks_for_stmt(baseline, stmt, dialect))

        if data_loss_report:
            for f in data_loss_report.findings:
                if f.remediation and f.remediation not in checklist:
                    checklist.append(f"[{f.rule_id}] {f.remediation}")

        if lock_report:
            for a in lock_report.assessments:
                if a.remediation and a.remediation not in checklist:
                    checklist.append(f"[LOCK] {a.remediation}")

        return RemediationPlan(
            dialect=dialect,
            rollback_sql="\n".join(rollback_stmts) if rollback_stmts else "-- No reversible DDL statements",
            rollback_reversible=len(irreversible) == 0,
            irreversible_reasons=irreversible,
            preflight_assertions_sql=preflight,
            checklist=checklist,
        )

    def _invert_statement(
        self,
        baseline: DatabaseCatalog,
        stmt: Statement,
        dialect: Dialect,
    ) -> tuple[list[str], list[str]]:
        q = lambda s: quote_identifier(s, dialect)
        inv: list[str] = []
        irrev: list[str] = []

        if isinstance(stmt, CreateTableStmt):
            inv.append(f"DROP TABLE IF EXISTS {q(stmt.table.name)};")
            return inv, irrev

        if isinstance(stmt, CreateIndexStmt):
            conc = "CONCURRENTLY " if dialect == Dialect.POSTGRESQL else ""
            on_t = f" ON {q(stmt.table.name)}" if dialect == Dialect.MYSQL else ""
            inv.append(f"DROP INDEX {conc}IF EXISTS {q(stmt.index_name)}{on_t};")
            return inv, irrev

        if isinstance(stmt, DropIndexStmt):
            found = baseline.find_index(stmt.index_name)
            if found:
                tbl, idx = found
                cols = ", ".join(c.expr for c in idx.columns)
                uk = "UNIQUE " if idx.unique else ""
                inv.append(f"CREATE {uk}INDEX {q(idx.name)} ON {q(tbl.name)} ({cols});")
            else:
                irrev.append(f"Dropped index '{stmt.index_name}' definition not found in baseline catalog.")
            return inv, irrev

        if isinstance(stmt, DropTableStmt):
            for t in stmt.tables:
                irrev.append(f"DROP TABLE '{t.name}' cannot restore deleted rows without backup/snapshot.")
            return inv, irrev

        if isinstance(stmt, AlterTableStmt):
            tname = stmt.table.name
            tbl = baseline.get_table(tname, stmt.table.schema)
            for act in reversed(stmt.actions):
                if isinstance(act, AddColumnAction):
                    inv.append(f"ALTER TABLE {q(tname)} DROP COLUMN IF EXISTS {q(act.column.name)};")
                elif isinstance(act, DropColumnAction):
                    irrev.append(f"DROP COLUMN '{tname}.{act.column_name}' irreversibly discards cell values.")
                elif isinstance(act, RenameColumnAction):
                    inv.append(f"ALTER TABLE {q(tname)} RENAME COLUMN {q(act.new_name)} TO {q(act.old_name)};")
                elif isinstance(act, RenameTableAction):
                    inv.append(f"ALTER TABLE {q(act.new_name.name)} RENAME TO {q(tname)};")
                elif isinstance(act, SetNotNullAction):
                    inv.append(f"ALTER TABLE {q(tname)} ALTER COLUMN {q(act.column_name)} DROP NOT NULL;")
                elif isinstance(act, DropNotNullAction):
                    inv.append(f"ALTER TABLE {q(tname)} ALTER COLUMN {q(act.column_name)} SET NOT NULL;")
                elif isinstance(act, AddConstraintAction):
                    cname = act.constraint.name or f"con_{tname}"
                    inv.append(f"ALTER TABLE {q(tname)} DROP CONSTRAINT IF EXISTS {q(cname)};")
                elif isinstance(act, (AlterColumnTypeAction, ModifyColumnAction)):
                    cname = act.column.name if isinstance(act, ModifyColumnAction) else act.column_name
                    orig = tbl.get_column(cname) if tbl else None
                    if orig:
                        tsql = render_type_for_dialect(orig.data_type, dialect)
                        if dialect == Dialect.MYSQL:
                            inv.append(f"ALTER TABLE {q(tname)} MODIFY COLUMN {q(cname)} {tsql};")
                        else:
                            inv.append(f"ALTER TABLE {q(tname)} ALTER COLUMN {q(cname)} TYPE {tsql};")
                    else:
                        irrev.append(f"Original column type for '{tname}.{cname}' unknown.")
            return inv, irrev

        return inv, irrev

    def _preflight_checks_for_stmt(
        self,
        baseline: DatabaseCatalog,
        stmt: Statement,
        dialect: Dialect,
    ) -> list[str]:
        q = lambda s: quote_identifier(s, dialect)
        checks: list[str] = []
        if not isinstance(stmt, AlterTableStmt):
            return checks
        tname = stmt.table.name
        tbl = baseline.get_table(tname, stmt.table.schema)
        for act in stmt.actions:
            if isinstance(act, SetNotNullAction):
                checks.append(
                    f"SELECT COUNT(*) AS null_violations FROM {q(tname)} WHERE {q(act.column_name)} IS NULL;"
                )
            elif isinstance(act, AlterColumnTypeAction) and tbl:
                col = tbl.get_column(act.column_name)
                if col and col.data_type.category.value == "string":
                    from driftguard.core.types import parse_type_spec

                    dst = parse_type_spec(act.data_type_raw, dialect)
                    if dst.length is not None:
                        checks.append(
                            f"SELECT COUNT(*) AS truncation_violations FROM {q(tname)} "
                            f"WHERE LENGTH({q(act.column_name)}) > {dst.length};"
                        )
            elif isinstance(act, AddConstraintAction) and act.constraint.kind == "UNIQUE" and act.constraint.columns:
                cols = ", ".join(q(c) for c in act.constraint.columns)
                checks.append(
                    f"SELECT {cols}, COUNT(*) AS dup_cnt FROM {q(tname)} GROUP BY {cols} HAVING COUNT(*) > 1;"
                )
        return checks
