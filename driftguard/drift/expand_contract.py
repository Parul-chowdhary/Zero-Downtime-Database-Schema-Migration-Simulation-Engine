"""Automatic 4-phase Expand-and-Contract zero-downtime migration synthesizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import DatabaseCatalog
from driftguard.core.types import Dialect, evaluate_type_transition, parse_type_spec, render_type_for_dialect
from driftguard.sql.ast_nodes import (
    AddColumnAction,
    AddConstraintAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    ChangeColumnAction,
    CreateIndexStmt,
    DropColumnAction,
    DropTableStmt,
    ModifyColumnAction,
    RenameColumnAction,
    RenameTableAction,
    SetNotNullAction,
    Statement,
)
from driftguard.sql.catalog_applier import CatalogApplier
from driftguard.sql.dialects import quote_identifier
from driftguard.sql.parser import parse_sql
from driftguard.sql.printer import format_sql


@dataclass(slots=True)
class ExpandContractPhase:
    """Single safe deployment phase in an Expand-and-Contract migration plan."""

    phase_number: int
    phase_name: str  # EXPAND | BACKFILL | SWITCH | CONTRACT
    summary: str
    statements_sql: list[str] = field(default_factory=list)
    safety_notes: list[str] = field(default_factory=list)
    requires_app_deploy_after: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize phase to dictionary."""
        return {
            "phase_number": self.phase_number,
            "phase_name": self.phase_name,
            "summary": self.summary,
            "statements_sql": list(self.statements_sql),
            "safety_notes": list(self.safety_notes),
            "requires_app_deploy_after": self.requires_app_deploy_after,
        }


@dataclass(slots=True)
class ExpandContractPlan:
    """Complete 4-phase zero-downtime migration decomposition."""

    dialect: Dialect
    original_sql: str
    phases: list[ExpandContractPhase] = field(default_factory=list)
    transformations_applied: list[str] = field(default_factory=list)

    @property
    def is_already_safe(self) -> bool:
        """Return True if no destructive/blocking rewrites needed decomposition."""
        return len(self.transformations_applied) == 0

    def to_sql(self) -> str:
        """Render complete commented multi-phase SQL runbook."""
        chunks: list[str] = []
        for ph in self.phases:
            if not ph.statements_sql:
                continue
            chunks.append(f"-- === Phase {ph.phase_number}: {ph.phase_name} ({ph.summary}) ===")
            for note in ph.safety_notes:
                chunks.append(f"-- NOTE: {note}")
            chunks.extend(ph.statements_sql)
            chunks.append("")
        return "\n".join(chunks).strip()

    def to_dict(self) -> dict[str, Any]:
        """Serialize plan to JSON dictionary."""
        return {
            "dialect": self.dialect.value,
            "is_already_safe": self.is_already_safe,
            "transformations_applied": list(self.transformations_applied),
            "phases": [p.to_dict() for p in self.phases],
        }

    def format_markdown(self) -> str:
        """Render human-readable Expand-and-Contract execution runbook."""
        lines = [
            f"## Zero-Downtime Expand-and-Contract Plan ({self.dialect.value})",
            f"- Transformations applied: {len(self.transformations_applied)}",
            "",
        ]
        for ph in self.phases:
            if not ph.statements_sql:
                continue
            lines.append(f"### Phase {ph.phase_number}: {ph.phase_name}")
            lines.append(f"{ph.summary}")
            lines.append("```sql")
            lines.extend(ph.statements_sql)
            lines.append("```")
            for n in ph.safety_notes:
                lines.append(f"- *{n}*")
            lines.append("")
        return "\n".join(lines)


class ExpandContractSynthesizer:
    """Rewrites blocking or breaking migrations into 4-phase zero-downtime plans."""

    def synthesize(
        self,
        baseline: DatabaseCatalog,
        migration_sql: str,
        *,
        batch_size: int = 5000,
    ) -> ExpandContractPlan:
        """Decompose unsafe DDL statements into Expand, Backfill, Switch, and Contract phases."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        dialect = baseline.dialect
        parsed = parse_sql(migration_sql, dialect=dialect, recover_errors=True)
        working = baseline.clone()
        applier = CatalogApplier(working)

        expand = ExpandContractPhase(
            phase_number=1,
            phase_name="EXPAND",
            summary="Additive-only schema changes, dual-write sync triggers, and concurrent indexes",
            requires_app_deploy_after=True,
        )
        backfill = ExpandContractPhase(
            phase_number=2,
            phase_name="BACKFILL",
            summary="Chunked background data backfill with bounded batch size and throttling",
        )
        switch = ExpandContractPhase(
            phase_number=3,
            phase_name="SWITCH",
            summary="Validate constraints, verify row-level parity, and cut over application reads/writes",
            requires_app_deploy_after=True,
        )
        contract = ExpandContractPhase(
            phase_number=4,
            phase_name="CONTRACT",
            summary="Remove dual-write triggers and legacy columns/tables after v1 drain",
        )
        transforms: list[str] = []

        for stmt in parsed.statements:
            self._transform_statement(
                working,
                stmt,
                dialect,
                batch_size,
                expand,
                backfill,
                switch,
                contract,
                transforms,
            )
            try:
                applier.apply_statement(stmt)
            except Exception:
                pass

        return ExpandContractPlan(
            dialect=dialect,
            original_sql=migration_sql,
            phases=[expand, backfill, switch, contract],
            transformations_applied=transforms,
        )

    def _transform_statement(
        self,
        catalog: DatabaseCatalog,
        stmt: Statement,
        dialect: Dialect,
        batch_size: int,
        expand: ExpandContractPhase,
        backfill: ExpandContractPhase,
        switch: ExpandContractPhase,
        contract: ExpandContractPhase,
        transforms: list[str],
    ) -> None:
        q = lambda s: quote_identifier(s, dialect)

        if isinstance(stmt, CreateIndexStmt):
            if dialect == Dialect.POSTGRESQL and not stmt.concurrently:
                stmt_copy = CreateIndexStmt(
                    index_name=stmt.index_name,
                    table=stmt.table,
                    columns=stmt.columns,
                    unique=stmt.unique,
                    if_not_exists=stmt.if_not_exists,
                    concurrently=True,
                    using_method=stmt.using_method,
                    where_clause=stmt.where_clause,
                    include_columns=stmt.include_columns,
                )
                expand.statements_sql.append(format_sql(stmt_copy, dialect, pretty=False) + ";")
                expand.safety_notes.append(f"Converted CREATE INDEX '{stmt.index_name}' to CONCURRENTLY (avoids write lock).")
                transforms.append(f"CREATE INDEX {stmt.index_name} -> CONCURRENTLY")
            elif dialect == Dialect.MYSQL and stmt.algorithm != "INPLACE":
                sql = format_sql(stmt, dialect, pretty=False) + " ALGORITHM=INPLACE LOCK=NONE;"
                expand.statements_sql.append(sql)
                expand.safety_notes.append(f"Added ALGORITHM=INPLACE LOCK=NONE to index '{stmt.index_name}'.")
                transforms.append(f"CREATE INDEX {stmt.index_name} -> ALGORITHM=INPLACE")
            else:
                expand.statements_sql.append(format_sql(stmt, dialect, pretty=False) + ";")
            return

        if isinstance(stmt, DropTableStmt):
            for t in stmt.tables:
                contract.statements_sql.append(f"DROP TABLE IF EXISTS {q(t.name)};")
                contract.safety_notes.append(f"Deferred DROP TABLE '{t.name}' to Phase 4 (Contract).")
                transforms.append(f"DROP TABLE {t.name} -> deferred to Contract phase")
            return

        if isinstance(stmt, AlterTableStmt):
            tbl_name = stmt.table.name
            tbl = catalog.get_table(tbl_name, stmt.table.schema)
            pk_cols = tbl.primary_key_columns() if tbl else ("id",)
            pk_col = pk_cols[0] if pk_cols else "id"

            for act in stmt.actions:
                if isinstance(act, RenameColumnAction):
                    self._rewrite_column_rename(
                        tbl, tbl_name, act.old_name, act.new_name, pk_col, dialect, batch_size,
                        expand, backfill, switch, contract, transforms
                    )
                elif isinstance(act, AlterColumnTypeAction):
                    self._rewrite_column_type_change(
                        tbl, tbl_name, act.column_name, act.data_type_raw, pk_col, dialect, batch_size,
                        expand, backfill, switch, contract, transforms
                    )
                elif isinstance(act, ModifyColumnAction):
                    self._rewrite_column_type_change(
                        tbl, tbl_name, act.column.name, act.column.data_type_raw, pk_col, dialect, batch_size,
                        expand, backfill, switch, contract, transforms
                    )
                elif isinstance(act, ChangeColumnAction):
                    if act.old_name.lower() != act.column.name.lower():
                        self._rewrite_column_rename(
                            tbl, tbl_name, act.old_name, act.column.name, pk_col, dialect, batch_size,
                            expand, backfill, switch, contract, transforms
                        )
                    else:
                        self._rewrite_column_type_change(
                            tbl, tbl_name, act.column.name, act.column.data_type_raw, pk_col, dialect, batch_size,
                            expand, backfill, switch, contract, transforms
                        )
                elif isinstance(act, SetNotNullAction):
                    chk_name = f"chk_{tbl_name}_{act.column_name}_not_null"
                    if dialect == Dialect.POSTGRESQL:
                        expand.statements_sql.append(
                            f"ALTER TABLE {q(tbl_name)} ADD CONSTRAINT {q(chk_name)} "
                            f"CHECK ({q(act.column_name)} IS NOT NULL) NOT VALID;"
                        )
                        backfill.statements_sql.append(
                            f"-- Backfill NULLs in '{tbl_name}.{act.column_name}' in batches of {batch_size} "
                            f"WHERE {q(act.column_name)} IS NULL"
                        )
                        switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} VALIDATE CONSTRAINT {q(chk_name)};")
                        switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} ALTER COLUMN {q(act.column_name)} SET NOT NULL;")
                        contract.statements_sql.append(f"ALTER TABLE {q(tbl_name)} DROP CONSTRAINT IF EXISTS {q(chk_name)};")
                        transforms.append(f"SET NOT NULL {tbl_name}.{act.column_name} -> NOT VALID CHECK + VALIDATE")
                    else:
                        expand.statements_sql.append(
                            f"-- Ensure zero NULLs exist in '{tbl_name}.{act.column_name}' before tightening constraint"
                        )
                        switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} ALTER COLUMN {q(act.column_name)} SET NOT NULL;")
                        transforms.append(f"SET NOT NULL {tbl_name}.{act.column_name} -> staged switch")
                elif isinstance(act, AddColumnAction):
                    has_nn = any(c.kind == "NOT_NULL" for c in act.column.constraints)
                    has_def = any(c.kind == "DEFAULT" for c in act.column.constraints)
                    if has_nn and not has_def:
                        type_sql = render_type_for_dialect(
                            act.column.data_type or parse_type_spec(act.column.data_type_raw, dialect), dialect
                        )
                        expand.statements_sql.append(
                            f"ALTER TABLE {q(tbl_name)} ADD COLUMN {q(act.column.name)} {type_sql};"
                        )
                        backfill.statements_sql.append(
                            f"-- Backfill '{tbl_name}.{act.column.name}' in batches of {batch_size}"
                        )
                        if dialect == Dialect.POSTGRESQL:
                            chk = f"chk_{tbl_name}_{act.column.name}_nn"
                            switch.statements_sql.append(
                                f"ALTER TABLE {q(tbl_name)} ADD CONSTRAINT {q(chk)} CHECK ({q(act.column.name)} IS NOT NULL) NOT VALID;"
                            )
                            switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} VALIDATE CONSTRAINT {q(chk)};")
                            switch.statements_sql.append(
                                f"ALTER TABLE {q(tbl_name)} ALTER COLUMN {q(act.column.name)} SET NOT NULL;"
                            )
                            contract.statements_sql.append(f"ALTER TABLE {q(tbl_name)} DROP CONSTRAINT IF EXISTS {q(chk)};")
                        transforms.append(f"ADD COLUMN {act.column.name} NOT NULL -> nullable Expand + backfill + Switch")
                    else:
                        expand.statements_sql.append(
                            f"ALTER TABLE {q(tbl_name)} ADD COLUMN {q(act.column.name)} "
                            f"{render_type_for_dialect(act.column.data_type or parse_type_spec(act.column.data_type_raw, dialect), dialect)};"
                        )
                elif isinstance(act, AddConstraintAction) and act.constraint.kind in {"FOREIGN_KEY", "CHECK"} and not act.constraint.not_valid:
                    if dialect == Dialect.POSTGRESQL:
                        con_sql = format_sql(
                            AlterTableStmt(table=stmt.table, actions=[act]),
                            dialect,
                            pretty=False,
                        ) + " NOT VALID;"
                        expand.statements_sql.append(con_sql)
                        cname = act.constraint.name or f"con_{tbl_name}"
                        switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} VALIDATE CONSTRAINT {q(cname)};")
                        transforms.append(f"ADD CONSTRAINT {cname} -> NOT VALID + VALIDATE")
                    else:
                        switch.statements_sql.append(
                            format_sql(AlterTableStmt(table=stmt.table, actions=[act]), dialect, pretty=False) + ";"
                        )
                elif isinstance(act, DropColumnAction):
                    contract.statements_sql.append(
                        f"ALTER TABLE {q(tbl_name)} DROP COLUMN IF EXISTS {q(act.column_name)};"
                    )
                    contract.safety_notes.append(
                        f"Deferred DROP COLUMN '{tbl_name}.{act.column_name}' to Contract phase."
                    )
                    transforms.append(f"DROP COLUMN {tbl_name}.{act.column_name} -> deferred to Contract phase")
                else:
                    expand.statements_sql.append(
                        format_sql(AlterTableStmt(table=stmt.table, actions=[act]), dialect, pretty=False) + ";"
                    )
            return

        expand.statements_sql.append(format_sql(stmt, dialect, pretty=False) + ";")

    def _rewrite_column_rename(
        self,
        tbl: Any,
        tbl_name: str,
        old_name: str,
        new_name: str,
        pk_col: str,
        dialect: Dialect,
        batch_size: int,
        expand: ExpandContractPhase,
        backfill: ExpandContractPhase,
        switch: ExpandContractPhase,
        contract: ExpandContractPhase,
        transforms: list[str],
    ) -> None:
        q = lambda s: quote_identifier(s, dialect)
        col = tbl.get_column(old_name) if tbl else None
        col_type_sql = render_type_for_dialect(col.data_type, dialect) if col else "TEXT"
        trig_name = f"trg_sync_{tbl_name}_{old_name}_to_{new_name}"

        expand.statements_sql.append(f"ALTER TABLE {q(tbl_name)} ADD COLUMN {q(new_name)} {col_type_sql};")
        expand.statements_sql.append(
            f"CREATE TRIGGER {q(trig_name)} BEFORE INSERT OR UPDATE ON {q(tbl_name)} "
            f"FOR EACH ROW BEGIN SET NEW.{q(new_name)} = COALESCE(NEW.{q(new_name)}, NEW.{q(old_name)}); "
            f"SET NEW.{q(old_name)} = COALESCE(NEW.{q(old_name)}, NEW.{q(new_name)}); END;"
        )
        expand.safety_notes.append(
            f"Added dual-write column '{new_name}' and bidirectional sync trigger '{trig_name}'."
        )
        backfill.statements_sql.append(
            f"UPDATE {q(tbl_name)} SET {q(new_name)} = {q(old_name)} "
            f"WHERE {q(new_name)} IS NULL AND {q(pk_col)} BETWEEN :batch_start AND :batch_start + {batch_size};"
        )
        if col and not col.nullable and dialect == Dialect.POSTGRESQL:
            chk = f"chk_{tbl_name}_{new_name}_nn"
            switch.statements_sql.append(
                f"ALTER TABLE {q(tbl_name)} ADD CONSTRAINT {q(chk)} CHECK ({q(new_name)} IS NOT NULL) NOT VALID;"
            )
            switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} VALIDATE CONSTRAINT {q(chk)};")
            switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} ALTER COLUMN {q(new_name)} SET NOT NULL;")
        contract.statements_sql.append(f"DROP TRIGGER IF EXISTS {q(trig_name)} ON {q(tbl_name)};")
        contract.statements_sql.append(f"ALTER TABLE {q(tbl_name)} DROP COLUMN IF EXISTS {q(old_name)};")
        transforms.append(f"RENAME COLUMN {tbl_name}.{old_name} -> {new_name} (4-phase dual-write)")

    def _rewrite_column_type_change(
        self,
        tbl: Any,
        tbl_name: str,
        col_name: str,
        new_type_raw: str,
        pk_col: str,
        dialect: Dialect,
        batch_size: int,
        expand: ExpandContractPhase,
        backfill: ExpandContractPhase,
        switch: ExpandContractPhase,
        contract: ExpandContractPhase,
        transforms: list[str],
    ) -> None:
        q = lambda s: quote_identifier(s, dialect)
        col = tbl.get_column(col_name) if tbl else None
        dst_type = parse_type_spec(new_type_raw, dialect)
        if col is not None:
            compat = evaluate_type_transition(col.data_type, dst_type, dialect)
            if not compat.data_loss_risk and not compat.requires_table_rewrite:
                # Safe metadata-only change (e.g. PG VARCHAR(50) -> VARCHAR(100))
                expand.statements_sql.append(
                    f"ALTER TABLE {q(tbl_name)} ALTER COLUMN {q(col_name)} TYPE {render_type_for_dialect(dst_type, dialect)};"
                )
                return

        shadow_col = f"{col_name}_v2"
        legacy_col = f"{col_name}_legacy"
        trig_name = f"trg_cast_{tbl_name}_{col_name}"
        type_sql = render_type_for_dialect(dst_type, dialect)

        expand.statements_sql.append(f"ALTER TABLE {q(tbl_name)} ADD COLUMN {q(shadow_col)} {type_sql};")
        expand.statements_sql.append(
            f"CREATE TRIGGER {q(trig_name)} BEFORE INSERT OR UPDATE ON {q(tbl_name)} "
            f"FOR EACH ROW BEGIN SET NEW.{q(shadow_col)} = CAST(NEW.{q(col_name)} AS {type_sql}); END;"
        )
        expand.safety_notes.append(
            f"Replaced blocking/lossy ALTER COLUMN TYPE on '{tbl_name}.{col_name}' with shadow column '{shadow_col}'."
        )
        backfill.statements_sql.append(
            f"UPDATE {q(tbl_name)} SET {q(shadow_col)} = CAST({q(col_name)} AS {type_sql}) "
            f"WHERE {q(shadow_col)} IS NULL AND {q(pk_col)} BETWEEN :batch_start AND :batch_start + {batch_size};"
        )
        switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} RENAME COLUMN {q(col_name)} TO {q(legacy_col)};")
        switch.statements_sql.append(f"ALTER TABLE {q(tbl_name)} RENAME COLUMN {q(shadow_col)} TO {q(col_name)};")
        contract.statements_sql.append(f"DROP TRIGGER IF EXISTS {q(trig_name)} ON {q(tbl_name)};")
        contract.statements_sql.append(f"ALTER TABLE {q(tbl_name)} DROP COLUMN IF EXISTS {q(legacy_col)};")
        transforms.append(f"ALTER TYPE {tbl_name}.{col_name} -> {type_sql} (shadow column + backfill)")
