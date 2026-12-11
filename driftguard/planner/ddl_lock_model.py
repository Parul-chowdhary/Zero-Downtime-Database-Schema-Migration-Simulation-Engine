"""Dialect-specific DDL lock acquisition, table-rewrite, and lock-queue starvation simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from driftguard.core.catalog import DatabaseCatalog, TableDef
from driftguard.core.config import EngineConfig
from driftguard.core.errors import Severity
from driftguard.core.types import Dialect, evaluate_type_transition, parse_type_spec
from driftguard.sql.ast_nodes import (
    AddColumnAction,
    AddConstraintAction,
    AddIndexAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    ChangeColumnAction,
    CreateIndexStmt,
    CreateTableStmt,
    DropColumnAction,
    DropConstraintAction,
    DropIndexAction,
    DropIndexStmt,
    DropTableStmt,
    LockTableStmt,
    ModifyColumnAction,
    RenameColumnAction,
    RenameTableAction,
    SetNotNullAction,
    SetStmt,
    Statement,
    TruncateStmt,
    ValidateConstraintAction,
)
from driftguard.sql.catalog_applier import CatalogApplier
from driftguard.sql.parser import parse_sql


class LockStrength(StrEnum):
    """Normalized lock strength taxonomy across RDBMS engines."""

    NONE = "NONE"
    METADATA_ONLY = "METADATA_ONLY"
    SHARE_UPDATE_EXCLUSIVE = "SHARE UPDATE EXCLUSIVE"
    SHARE = "SHARE"
    SHARE_ROW_EXCLUSIVE = "SHARE ROW EXCLUSIVE"
    EXCLUSIVE = "EXCLUSIVE"
    ACCESS_EXCLUSIVE = "ACCESS EXCLUSIVE"

    @property
    def blocks_reads(self) -> bool:
        """Return True if this lock blocks concurrent SELECT queries."""
        return self == LockStrength.ACCESS_EXCLUSIVE

    @property
    def blocks_writes(self) -> bool:
        """Return True if this lock blocks concurrent INSERT/UPDATE/DELETE DML."""
        return self in {
            LockStrength.SHARE,
            LockStrength.SHARE_ROW_EXCLUSIVE,
            LockStrength.EXCLUSIVE,
            LockStrength.ACCESS_EXCLUSIVE,
        }


@dataclass(slots=True)
class DDLLockAssessment:
    """Estimated lock footprint, rewrite overhead, and QPS impact for one DDL statement."""

    statement_index: int
    sql_preview: str
    table_name: str
    lock_mode: LockStrength
    dialect_algorithm: str
    requires_table_rewrite: bool
    estimated_duration_ms: float
    blocks_reads: bool
    blocks_writes: bool
    blocked_readers_est: int
    blocked_writers_est: int
    queue_starvation_risk: bool
    severity: Severity
    reason: str
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize DDLLockAssessment."""
        return {
            "statement_index": self.statement_index,
            "sql_preview": self.sql_preview,
            "table_name": self.table_name,
            "lock_mode": self.lock_mode.value,
            "dialect_algorithm": self.dialect_algorithm,
            "requires_table_rewrite": self.requires_table_rewrite,
            "estimated_duration_ms": round(self.estimated_duration_ms, 2),
            "blocks_reads": self.blocks_reads,
            "blocks_writes": self.blocks_writes,
            "blocked_readers_est": self.blocked_readers_est,
            "blocked_writers_est": self.blocked_writers_est,
            "queue_starvation_risk": self.queue_starvation_risk,
            "severity": self.severity.value,
            "reason": self.reason,
            "remediation": self.remediation,
        }


@dataclass(slots=True)
class MigrationLockReport:
    """Aggregated lock-contention and zero-downtime SLA audit across a migration script."""

    dialect: Dialect
    assessments: list[DDLLockAssessment] = field(default_factory=list)
    total_exclusive_lock_ms: float = 0.0
    max_single_lock_ms: float = 0.0
    total_blocked_queries_est: int = 0
    has_lock_timeout_set: bool = False
    sla_breached: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize MigrationLockReport."""
        return {
            "dialect": self.dialect.value,
            "total_exclusive_lock_ms": round(self.total_exclusive_lock_ms, 2),
            "max_single_lock_ms": round(self.max_single_lock_ms, 2),
            "total_blocked_queries_est": self.total_blocked_queries_est,
            "has_lock_timeout_set": self.has_lock_timeout_set,
            "sla_breached": self.sla_breached,
            "assessments": [a.to_dict() for a in self.assessments],
        }

    def format_markdown(self) -> str:
        """Render lock and rewrite risk summary as Markdown."""
        lines = [
            f"## DDL Lock & Table-Rewrite Analysis ({self.dialect.value})",
            f"- Max Single Lock Hold: `{self.max_single_lock_ms:.1f} ms`",
            f"- Total Exclusive Lock Hold: `{self.total_exclusive_lock_ms:.1f} ms`",
            f"- Estimated Blocked Queries: `{self.total_blocked_queries_est}`",
            f"- `lock_timeout` Configured: `{self.has_lock_timeout_set}`",
            f"- Zero-Downtime SLA Breached: `{self.sla_breached}`",
            "",
        ]
        for a in self.assessments:
            lines.append(
                f"- **[{a.severity.value.upper()}] Step {a.statement_index} (`{a.table_name}`)** "
                f"{a.lock_mode.value} ({a.dialect_algorithm}, ~{a.estimated_duration_ms:.1f} ms): {a.reason}"
            )
        return "\n".join(lines)


class DDLLockModel:
    """Estimates dialect-accurate DDL locks, table-rewrite latencies, and lock-queue pileups."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def analyze_sql(self, baseline: DatabaseCatalog, migration_sql: str) -> MigrationLockReport:
        """Parse migration SQL and assess lock/rewrite risk for every statement."""
        parsed = parse_sql(migration_sql, dialect=baseline.dialect, recover_errors=True)
        return self.analyze_statements(baseline, parsed.statements, raw_sql=migration_sql)

    def analyze_statements(
        self,
        baseline: DatabaseCatalog,
        statements: list[Statement],
        *,
        raw_sql: str = "",
    ) -> MigrationLockReport:
        """Evaluate DDL statements sequentially against evolving catalog statistics."""
        working = baseline.clone()
        applier = CatalogApplier(working)
        assessments: list[DDLLockAssessment] = []
        has_lock_timeout = False

        for idx, stmt in enumerate(statements):
            if isinstance(stmt, SetStmt) and "lock_timeout" in stmt.name.lower():
                has_lock_timeout = True
                continue
            assessed = self._assess_statement(working, stmt, idx, has_lock_timeout)
            assessments.extend(assessed)
            try:
                applier.apply_statement(stmt)
            except Exception:
                pass

        total_excl = sum(a.estimated_duration_ms for a in assessments if a.lock_mode == LockStrength.ACCESS_EXCLUSIVE)
        max_lock = max((a.estimated_duration_ms for a in assessments), default=0.0)
        total_blocked = sum(a.blocked_readers_est + a.blocked_writers_est for a in assessments)
        sla_breached = any(a.severity.rank >= Severity.HIGH.rank for a in assessments)

        return MigrationLockReport(
            dialect=baseline.dialect,
            assessments=assessments,
            total_exclusive_lock_ms=total_excl,
            max_single_lock_ms=max_lock,
            total_blocked_queries_est=total_blocked,
            has_lock_timeout_set=has_lock_timeout,
            sla_breached=sla_breached,
        )

    def _assess_statement(
        self,
        catalog: DatabaseCatalog,
        stmt: Statement,
        idx: int,
        has_lock_timeout: bool,
    ) -> list[DDLLockAssessment]:
        dialect = catalog.dialect
        qps = self.config.simulation.simulated_qps
        read_frac = self.config.synthetic.read_write_ratio
        write_frac = 1.0 - read_frac

        if isinstance(stmt, CreateTableStmt):
            return [
                DDLLockAssessment(
                    statement_index=idx,
                    sql_preview=f"CREATE TABLE {stmt.table.name}",
                    table_name=stmt.table.name,
                    lock_mode=LockStrength.METADATA_ONLY,
                    dialect_algorithm="INSTANT",
                    requires_table_rewrite=False,
                    estimated_duration_ms=2.5,
                    blocks_reads=False,
                    blocks_writes=False,
                    blocked_readers_est=0,
                    blocked_writers_est=0,
                    queue_starvation_risk=False,
                    severity=Severity.INFO,
                    reason="Creating a brand-new table introduces zero contention on existing tables.",
                )
            ]

        if isinstance(stmt, CreateIndexStmt):
            tbl = catalog.get_table(stmt.table.name, stmt.table.schema)
            rows = tbl.stats.row_count if tbl else 1000
            build_ms = self._estimate_index_build_ms(rows, tbl)
            if (dialect == Dialect.POSTGRESQL and stmt.concurrently) or (
                dialect == Dialect.MYSQL and stmt.algorithm == "INPLACE" and stmt.lock_mode == "NONE"
            ) or (dialect in {Dialect.MSSQL, Dialect.ORACLE} and stmt.algorithm == "ONLINE"):
                return [
                    DDLLockAssessment(
                        statement_index=idx,
                        sql_preview=f"CREATE INDEX {stmt.index_name}",
                        table_name=stmt.table.name,
                        lock_mode=LockStrength.SHARE_UPDATE_EXCLUSIVE,
                        dialect_algorithm="CONCURRENTLY / ONLINE",
                        requires_table_rewrite=False,
                        estimated_duration_ms=build_ms * 1.4,
                        blocks_reads=False,
                        blocks_writes=False,
                        blocked_readers_est=0,
                        blocked_writers_est=0,
                        queue_starvation_risk=False,
                        severity=Severity.INFO,
                        reason=f"Online index build scans ~{rows} rows without blocking concurrent reads or writes.",
                    )
                ]
            lock = LockStrength.ACCESS_EXCLUSIVE if dialect == Dialect.SQLITE else LockStrength.SHARE
            blocked_w = int((build_ms / 1000.0) * qps * write_frac)
            blocked_r = int((build_ms / 1000.0) * qps * read_frac) if lock.blocks_reads else 0
            if dialect == Dialect.SQLITE:
                breach = build_ms > self.config.lock_policy.max_exclusive_lock_ms
                sev = Severity.HIGH if breach else (Severity.MEDIUM if build_ms > 50.0 else Severity.INFO)
                rem = None
            else:
                breach = build_ms > self.config.lock_policy.max_share_lock_ms or self.config.lock_policy.require_concurrent_index
                sev = Severity.HIGH if breach else Severity.MEDIUM
                rem = "Use CREATE INDEX CONCURRENTLY (PostgreSQL) or ALGORITHM=INPLACE, LOCK=NONE (MySQL)."
            return [
                DDLLockAssessment(
                    statement_index=idx,
                    sql_preview=f"CREATE INDEX {stmt.index_name}",
                    table_name=stmt.table.name,
                    lock_mode=lock,
                    dialect_algorithm="SQLITE_INDEX_BUILD" if dialect == Dialect.SQLITE else "BLOCKING_BUILD",
                    requires_table_rewrite=False,
                    estimated_duration_ms=build_ms,
                    blocks_reads=lock.blocks_reads,
                    blocks_writes=lock.blocks_writes,
                    blocked_readers_est=blocked_r,
                    blocked_writers_est=blocked_w,
                    queue_starvation_risk=False,
                    severity=sev,
                    reason=f"Synchronous index build holds {lock.value} for ~{build_ms:.1f} ms across {rows} rows, blocking ~{blocked_w} writes.",
                    remediation=rem,
                )
            ]

        if isinstance(stmt, DropTableStmt):
            out: list[DDLLockAssessment] = []
            for t in stmt.tables:
                out.append(
                    DDLLockAssessment(
                        statement_index=idx,
                        sql_preview=f"DROP TABLE {t.name}",
                        table_name=t.name,
                        lock_mode=LockStrength.ACCESS_EXCLUSIVE,
                        dialect_algorithm="EXCLUSIVE",
                        requires_table_rewrite=False,
                        estimated_duration_ms=15.0,
                        blocks_reads=True,
                        blocks_writes=True,
                        blocked_readers_est=int(0.015 * qps * read_frac),
                        blocked_writers_est=int(0.015 * qps * write_frac),
                        queue_starvation_risk=not has_lock_timeout,
                        severity=Severity.HIGH,
                        reason=f"DROP TABLE acquires ACCESS EXCLUSIVE lock on '{t.name}'.",
                        remediation="Ensure zero active references and configure SET lock_timeout before DROP.",
                    )
                )
            return out

        if isinstance(stmt, TruncateStmt):
            out = []
            for t in stmt.tables:
                out.append(
                    DDLLockAssessment(
                        statement_index=idx,
                        sql_preview=f"TRUNCATE TABLE {t.name}",
                        table_name=t.name,
                        lock_mode=LockStrength.ACCESS_EXCLUSIVE,
                        dialect_algorithm="EXCLUSIVE",
                        requires_table_rewrite=False,
                        estimated_duration_ms=25.0,
                        blocks_reads=True,
                        blocks_writes=True,
                        blocked_readers_est=int(0.025 * qps * read_frac),
                        blocked_writers_est=int(0.025 * qps * write_frac),
                        queue_starvation_risk=True,
                        severity=Severity.HIGH,
                        reason=f"TRUNCATE acquires ACCESS EXCLUSIVE lock blocking all reads and writes on '{t.name}'.",
                    )
                )
            return out

        if isinstance(stmt, LockTableStmt):
            return [
                DDLLockAssessment(
                    statement_index=idx,
                    sql_preview=f"LOCK TABLE {','.join(t.name for t in stmt.tables)}",
                    table_name=stmt.tables[0].name if stmt.tables else "",
                    lock_mode=LockStrength.ACCESS_EXCLUSIVE,
                    dialect_algorithm="EXPLICIT_LOCK",
                    requires_table_rewrite=False,
                    estimated_duration_ms=100.0,
                    blocks_reads=True,
                    blocks_writes=True,
                    blocked_readers_est=int(0.1 * qps * read_frac),
                    blocked_writers_est=int(0.1 * qps * write_frac),
                    queue_starvation_risk=True,
                    severity=Severity.HIGH,
                    reason=f"Explicit LOCK TABLE ({stmt.mode}) stalls concurrent traffic.",
                )
            ]

        if isinstance(stmt, DropIndexStmt):
            tbl_name = stmt.table.name if stmt.table else None
            if tbl_name is None:
                found = catalog.find_index(stmt.index_name)
                tbl_name = found[0].name if found else "<unknown>"
            return [
                DDLLockAssessment(
                    statement_index=idx,
                    sql_preview=f"DROP INDEX {stmt.index_name}",
                    table_name=tbl_name,
                    lock_mode=LockStrength.SHARE_UPDATE_EXCLUSIVE if stmt.concurrently else LockStrength.ACCESS_EXCLUSIVE,
                    dialect_algorithm="CONCURRENTLY" if stmt.concurrently else "BLOCKING",
                    requires_table_rewrite=False,
                    estimated_duration_ms=8.0,
                    blocks_reads=not stmt.concurrently,
                    blocks_writes=not stmt.concurrently,
                    blocked_readers_est=0 if stmt.concurrently else int(0.008 * qps * read_frac),
                    blocked_writers_est=0 if stmt.concurrently else int(0.008 * qps * write_frac),
                    queue_starvation_risk=False,
                    severity=Severity.INFO if stmt.concurrently else Severity.MEDIUM,
                    reason="DROP INDEX metadata update." if stmt.concurrently else "DROP INDEX without CONCURRENTLY takes ACCESS EXCLUSIVE.",
                )
            ]

        if isinstance(stmt, AlterTableStmt):
            tbl = catalog.get_table(stmt.table.name, stmt.table.schema)
            return [self._assess_alter_action(catalog, stmt, tbl, act, idx, has_lock_timeout) for act in stmt.actions]

        return []

    def _assess_alter_action(
        self,
        catalog: DatabaseCatalog,
        stmt: AlterTableStmt,
        tbl: TableDef | None,
        act: Any,
        idx: int,
        has_lock_timeout: bool,
    ) -> DDLLockAssessment:
        dialect = catalog.dialect
        rows = tbl.stats.row_count if tbl else 1000
        qps = self.config.simulation.simulated_qps
        read_frac = self.config.synthetic.read_write_ratio
        write_frac = 1.0 - read_frac

        rewrite = False
        duration_ms = 5.0
        lock = LockStrength.ACCESS_EXCLUSIVE
        alg = "METADATA_ONLY"
        reason = "Metadata-only ALTER TABLE operation."
        remediation: str | None = None

        if isinstance(act, AddColumnAction):
            has_non_const_default = False
            for c in act.column.constraints:
                if c.kind == "DEFAULT" and c.expr is not None:
                    # Volatile defaults like random() or clock_timestamp() rewrite in older engines
                    if any(fn in str(c.expr).lower() for fn in ("random", "uuid_generate")):
                        has_non_const_default = True
            if dialect == Dialect.MYSQL and stmt.algorithm in {"INSTANT", "INPLACE"}:
                lock = LockStrength.METADATA_ONLY
                alg = stmt.algorithm
                duration_ms = 4.0
            elif has_non_const_default and dialect != Dialect.SQLITE:
                rewrite = True
                duration_ms = self._estimate_table_rewrite_ms(rows, tbl)
                alg = "COPY_REWRITE"
                reason = f"Volatile DEFAULT on ADD COLUMN '{act.column.name}' triggers full table rewrite."
            else:
                duration_ms = 5.0
                alg = "FAST_DEFAULT"
                reason = f"ADD COLUMN '{act.column.name}' is metadata-only under brief ACCESS EXCLUSIVE lock."

        elif isinstance(act, (AlterColumnTypeAction, ModifyColumnAction, ChangeColumnAction)):
            col_name = act.old_name if isinstance(act, ChangeColumnAction) else (
                act.column.name if isinstance(act, ModifyColumnAction) else act.column_name
            )
            dst_raw = act.column.data_type_raw if isinstance(act, (ModifyColumnAction, ChangeColumnAction)) else act.data_type_raw
            col = tbl.get_column(col_name) if tbl else None
            if col is not None:
                compat = evaluate_type_transition(col.data_type, parse_type_spec(dst_raw, dialect), dialect)
                rewrite = compat.requires_table_rewrite
                alg = "COPY_REWRITE" if rewrite else "INPLACE_METADATA"
                duration_ms = self._estimate_table_rewrite_ms(rows, tbl) if rewrite else 6.0
                reason = compat.rewrite_reason
            else:
                rewrite = True
                alg = "COPY_REWRITE"
                duration_ms = self._estimate_table_rewrite_ms(rows, tbl)
                reason = f"Altering column '{col_name}' type rewrites table pages."
            if rewrite:
                remediation = "Use Expand-and-Contract shadow column + dual-write trigger + batched backfill."

        elif isinstance(act, SetNotNullAction):
            # Full table scan under ACCESS EXCLUSIVE unless validated CHECK exists
            duration_ms = self._estimate_table_scan_ms(rows, tbl)
            alg = "FULL_SCAN_LOCK"
            reason = f"SET NOT NULL on '{stmt.table.name}.{act.column_name}' scans ~{rows} rows under ACCESS EXCLUSIVE."
            remediation = "Add CHECK (col IS NOT NULL) NOT VALID, VALIDATE CONSTRAINT (SHARE UPDATE EXCLUSIVE), then SET NOT NULL."

        elif isinstance(act, AddConstraintAction):
            if act.constraint.not_valid and dialect == Dialect.POSTGRESQL:
                lock = LockStrength.SHARE_ROW_EXCLUSIVE
                duration_ms = 8.0
                alg = "NOT_VALID"
                reason = "Adding NOT VALID constraint skips existing row scan (brief lock)."
            else:
                duration_ms = self._estimate_table_scan_ms(rows, tbl)
                alg = "FULL_SCAN_LOCK"
                reason = f"Adding validated {act.constraint.kind} scans ~{rows} rows under blocking lock."
                remediation = "Add constraint with NOT VALID first, then run VALIDATE CONSTRAINT."

        elif isinstance(act, ValidateConstraintAction):
            lock = LockStrength.SHARE_UPDATE_EXCLUSIVE
            duration_ms = self._estimate_table_scan_ms(rows, tbl) * 1.1
            alg = "CONCURRENT_SCAN"
            reason = f"VALIDATE CONSTRAINT scans '{stmt.table.name}' under SHARE UPDATE EXCLUSIVE (concurrent reads/writes allowed)."

        elif isinstance(act, (DropColumnAction, RenameColumnAction, RenameTableAction)):
            duration_ms = 6.0
            alg = "METADATA_ONLY"
            reason = "Catalog metadata update under brief ACCESS EXCLUSIVE lock (high queue starvation risk under heavy QPS without lock_timeout)."

        elif isinstance(act, AddIndexAction):
            lock = LockStrength.SHARE
            duration_ms = self._estimate_index_build_ms(rows, tbl)
            alg = stmt.algorithm or "INPLACE"
            reason = f"ALTER TABLE ADD INDEX scans ~{rows} rows."

        elif isinstance(act, DropConstraintAction):
            duration_ms = 5.0
            reason = f"Dropping constraint '{act.constraint_name}'."

        elif isinstance(act, DropIndexAction):
            duration_ms = 5.0
            reason = f"Dropping index '{act.index_name}'."

        blocked_r = int((duration_ms / 1000.0) * qps * read_frac) if lock.blocks_reads else 0
        blocked_w = int((duration_ms / 1000.0) * qps * write_frac) if lock.blocks_writes else 0
        starvation = (
            lock == LockStrength.ACCESS_EXCLUSIVE
            and not has_lock_timeout
            and qps >= self.config.lock_policy.background_qps_threshold
        )

        if rewrite and rows >= self.config.lock_policy.max_rewrite_rows_blocking:
            sev = Severity.CRITICAL
        elif lock == LockStrength.ACCESS_EXCLUSIVE and duration_ms > self.config.lock_policy.max_exclusive_lock_ms:
            sev = Severity.HIGH
        elif lock == LockStrength.SHARE and duration_ms > self.config.lock_policy.max_share_lock_ms:
            sev = Severity.HIGH
        elif starvation:
            sev = Severity.MEDIUM
        else:
            sev = Severity.INFO

        return DDLLockAssessment(
            statement_index=idx,
            sql_preview=f"ALTER TABLE {stmt.table.name}",
            table_name=stmt.table.name,
            lock_mode=lock,
            dialect_algorithm=alg,
            requires_table_rewrite=rewrite,
            estimated_duration_ms=duration_ms,
            blocks_reads=lock.blocks_reads,
            blocks_writes=lock.blocks_writes,
            blocked_readers_est=blocked_r,
            blocked_writers_est=blocked_w,
            queue_starvation_risk=starvation,
            severity=sev,
            reason=reason,
            remediation=remediation,
        )

    def _estimate_table_rewrite_ms(self, rows: int, tbl: TableDef | None) -> float:
        pages = tbl.stats.estimate_pages(self.config.planner.page_size_bytes) if tbl else max(1, rows // 80)
        idx_count = len(tbl.indexes) if tbl else 1
        iops = max(500, self.config.planner.ssd_iops)
        # Reading + writing heap pages + rebuilding B-tree indexes
        io_ms = ((pages * 2.5) + (pages * idx_count * 0.6)) * (1000.0 / iops)
        cpu_ms = rows * 0.004
        return max(5.0, io_ms + cpu_ms)

    def _estimate_table_scan_ms(self, rows: int, tbl: TableDef | None) -> float:
        pages = tbl.stats.estimate_pages(self.config.planner.page_size_bytes) if tbl else max(1, rows // 80)
        iops = max(500, self.config.planner.ssd_iops)
        return max(3.0, pages * (1000.0 / iops) + rows * 0.0015)

    def _estimate_index_build_ms(self, rows: int, tbl: TableDef | None) -> float:
        import math

        pages = tbl.stats.estimate_pages(self.config.planner.page_size_bytes) if tbl else max(1, rows // 80)
        iops = max(500, self.config.planner.ssd_iops)
        sort_ops = rows * math.log2(max(2, rows)) * 0.0005
        return max(4.0, (pages * 1.5) * (1000.0 / iops) + sort_ops)
