"""Rolling-deployment (N-1 and N+1) SQL query backward/forward compatibility analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import DatabaseCatalog, TableDef
from driftguard.core.errors import Severity
from driftguard.sql.ast_nodes import (
    DeleteStmt,
    IdentifierExpr,
    InsertStmt,
    NamedTableRef,
    SelectStmt,
    StarExpr,
    Statement,
    UpdateStmt,
)
from driftguard.sql.parser import parse_sql


@dataclass(slots=True)
class CompatViolation:
    """Compatibility break detected for an application query against target schema."""

    direction: str  # N_MINUS_1 (v1 query vs v2 schema) | N_PLUS_1 (v2 query vs v1 schema)
    rule_id: str
    severity: Severity
    query_index: int
    query_preview: str
    table_name: str
    column_name: str | None
    reason: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize violation to JSON dictionary."""
        return {
            "direction": self.direction,
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "query_index": self.query_index,
            "query_preview": self.query_preview,
            "table_name": self.table_name,
            "column_name": self.column_name,
            "reason": self.reason,
            "remediation": self.remediation,
        }


@dataclass(slots=True)
class RollingCompatReport:
    """Summary of N-1 and N+1 application-schema compatibility verification."""

    n_minus_1_safe: bool
    n_plus_1_safe: bool
    zero_downtime_deployable: bool
    queries_checked: int
    violations: list[CompatViolation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize RollingCompatReport."""
        return {
            "n_minus_1_safe": self.n_minus_1_safe,
            "n_plus_1_safe": self.n_plus_1_safe,
            "zero_downtime_deployable": self.zero_downtime_deployable,
            "queries_checked": self.queries_checked,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
        }

    def format_markdown(self) -> str:
        """Render rolling compatibility report as Markdown."""
        lines = [
            "## Rolling Deployment Compatibility Report",
            f"- N-1 Safe (v1 app vs v2 schema): `{self.n_minus_1_safe}`",
            f"- N+1 Safe (v2 app vs v1 schema): `{self.n_plus_1_safe}`",
            f"- Zero-Downtime Safe: `{self.zero_downtime_deployable}`",
            f"- Queries Checked: {self.queries_checked}",
            "",
        ]
        for v in self.violations:
            col = f".{v.column_name}" if v.column_name else ""
            lines.append(
                f"- **[{v.direction}] {v.rule_id} (`{v.table_name}{col}`)**: {v.reason} — *{v.remediation}*"
            )
        return "\n".join(lines)


class RollingCompatibilityAnalyzer:
    """Checks application SQL query corpora against baseline (v1) and migrated (v2) catalogs."""

    def analyze(
        self,
        v1_catalog: DatabaseCatalog,
        v2_catalog: DatabaseCatalog,
        v1_queries: list[str],
        v2_queries: list[str] | None = None,
    ) -> RollingCompatReport:
        """Verify v1 queries against v2 schema (N-1) and optional v2 queries against v1 schema (N+1)."""
        violations: list[CompatViolation] = []
        total_checked = 0

        for idx, sql in enumerate(v1_queries):
            total_checked += 1
            parsed = parse_sql(sql, dialect=v1_catalog.dialect, recover_errors=True)
            for stmt in parsed.statements:
                self._check_stmt_against_catalog(
                    stmt=stmt,
                    sql_preview=self._preview(sql),
                    query_index=idx,
                    target_catalog=v2_catalog,
                    other_catalog=v1_catalog,
                    direction="N_MINUS_1",
                    violations=violations,
                )

        if v2_queries:
            for idx, sql in enumerate(v2_queries):
                total_checked += 1
                parsed = parse_sql(sql, dialect=v2_catalog.dialect, recover_errors=True)
                for stmt in parsed.statements:
                    self._check_stmt_against_catalog(
                        stmt=stmt,
                        sql_preview=self._preview(sql),
                        query_index=idx,
                        target_catalog=v1_catalog,
                        other_catalog=v2_catalog,
                        direction="N_PLUS_1",
                        violations=violations,
                    )

        n_minus_1_safe = not any(
            v.direction == "N_MINUS_1" and v.severity.rank >= Severity.HIGH.rank for v in violations
        )
        n_plus_1_safe = not any(
            v.direction == "N_PLUS_1" and v.severity.rank >= Severity.HIGH.rank for v in violations
        )
        return RollingCompatReport(
            n_minus_1_safe=n_minus_1_safe,
            n_plus_1_safe=n_plus_1_safe,
            zero_downtime_deployable=n_minus_1_safe and n_plus_1_safe,
            queries_checked=total_checked,
            violations=violations,
        )

    def _check_stmt_against_catalog(
        self,
        *,
        stmt: Statement,
        sql_preview: str,
        query_index: int,
        target_catalog: DatabaseCatalog,
        other_catalog: DatabaseCatalog,
        direction: str,
        violations: list[CompatViolation],
    ) -> None:
        if isinstance(stmt, SelectStmt):
            self._check_select(stmt, sql_preview, query_index, target_catalog, other_catalog, direction, violations)
        elif isinstance(stmt, InsertStmt):
            self._check_insert(stmt, sql_preview, query_index, target_catalog, direction, violations)
        elif isinstance(stmt, UpdateStmt):
            self._check_update(stmt, sql_preview, query_index, target_catalog, direction, violations)
        elif isinstance(stmt, DeleteStmt):
            self._check_delete(stmt, sql_preview, query_index, target_catalog, direction, violations)

    def _check_select(
        self,
        stmt: SelectStmt,
        sql_preview: str,
        idx: int,
        target_catalog: DatabaseCatalog,
        other_catalog: DatabaseCatalog,
        direction: str,
        violations: list[CompatViolation],
    ) -> None:
        cte_names = {c.name.lower() for c in stmt.ctes}
        alias_map: dict[str, TableDef] = {}
        referenced_tables: list[TableDef] = []

        for node in stmt.walk():
            if isinstance(node, NamedTableRef):
                if node.name.lower() in cte_names:
                    continue
                tbl = target_catalog.get_table(node.name, node.schema)
                if tbl is None:
                    # Allow views
                    if target_catalog.get_view(node.name, node.schema) is not None:
                        continue
                    violations.append(
                        CompatViolation(
                            direction=direction,
                            rule_id="CMP001",
                            severity=Severity.CRITICAL,
                            query_index=idx,
                            query_preview=sql_preview,
                            table_name=node.name,
                            column_name=None,
                            reason=f"Referenced table '{node.name}' does not exist in target schema.",
                            remediation="Maintain compatibility VIEW or deploy schema expansion before app rollout.",
                        )
                    )
                    continue
                alias_map[node.effective_alias.lower()] = tbl
                alias_map[node.name.lower()] = tbl
                referenced_tables.append(tbl)

        # Check SELECT * positional shape instability
        has_star = any(isinstance(item.expr, StarExpr) for item in stmt.items)
        if has_star and referenced_tables:
            for tbl in referenced_tables:
                other_tbl = other_catalog.get_table(tbl.name, tbl.schema)
                if other_tbl and [c.name.lower() for c in other_tbl.columns] != [c.name.lower() for c in tbl.columns]:
                    violations.append(
                        CompatViolation(
                            direction=direction,
                            rule_id="CMP002",
                            severity=Severity.MEDIUM,
                            query_index=idx,
                            query_preview=sql_preview,
                            table_name=tbl.name,
                            column_name="*",
                            reason=f"SELECT * on '{tbl.name}' returns altered column tuple across schema versions.",
                            remediation="Replace SELECT * with explicit column projections.",
                        )
                    )

        self._check_column_identifiers(stmt, alias_map, referenced_tables, sql_preview, idx, direction, violations)

    def _check_insert(
        self,
        stmt: InsertStmt,
        sql_preview: str,
        idx: int,
        target_catalog: DatabaseCatalog,
        direction: str,
        violations: list[CompatViolation],
    ) -> None:
        tbl = target_catalog.get_table(stmt.table.name, stmt.table.schema)
        if tbl is None:
            violations.append(
                CompatViolation(
                    direction=direction,
                    rule_id="CMP001",
                    severity=Severity.CRITICAL,
                    query_index=idx,
                    query_preview=sql_preview,
                    table_name=stmt.table.name,
                    column_name=None,
                    reason=f"INSERT target table '{stmt.table.name}' missing in target schema.",
                    remediation="Ensure table exists in both N-1 and N+1 phases.",
                )
            )
            return

        if not stmt.columns and not stmt.default_values:
            # Positional INSERT INTO tbl VALUES (...)
            if stmt.values_rows:
                provided = len(stmt.values_rows[0])
                if provided != len(tbl.columns):
                    violations.append(
                        CompatViolation(
                            direction=direction,
                            rule_id="CMP003",
                            severity=Severity.CRITICAL,
                            query_index=idx,
                            query_preview=sql_preview,
                            table_name=tbl.name,
                            column_name=None,
                            reason=f"Positional INSERT provides {provided} values, but '{tbl.name}' has {len(tbl.columns)} columns.",
                            remediation="Always specify explicit column names in INSERT statements.",
                        )
                    )
            return

        # Explicit column list checks
        provided_cols = {c.lower() for c in stmt.columns}
        for col_name in stmt.columns:
            if tbl.get_column(col_name) is None:
                violations.append(
                    CompatViolation(
                        direction=direction,
                        rule_id="CMP004",
                        severity=Severity.CRITICAL,
                        query_index=idx,
                        query_preview=sql_preview,
                        table_name=tbl.name,
                        column_name=col_name,
                        reason=f"INSERT writes column '{col_name}' which does not exist on '{tbl.name}'.",
                        remediation="Keep legacy column via dual-write trigger during rolling rollout.",
                    )
                )

        # Check newly-required NOT NULL columns without DEFAULT/identity omitted by INSERT
        for col in tbl.columns:
            if (
                not col.nullable
                and col.default_expr is None
                and not col.identity
                and not col.auto_increment
                and col.generated_expr is None
                and col.name.lower() not in provided_cols
            ):
                violations.append(
                    CompatViolation(
                        direction=direction,
                        rule_id="CMP005",
                        severity=Severity.CRITICAL,
                        query_index=idx,
                        query_preview=sql_preview,
                        table_name=tbl.name,
                        column_name=col.name,
                        reason=f"INSERT omits required NOT NULL column '{tbl.name}.{col.name}' lacking a DEFAULT.",
                        remediation="Make new column NULLable during Expand phase or supply a DEFAULT/trigger.",
                    )
                )

    def _check_update(
        self,
        stmt: UpdateStmt,
        sql_preview: str,
        idx: int,
        target_catalog: DatabaseCatalog,
        direction: str,
        violations: list[CompatViolation],
    ) -> None:
        tbl = target_catalog.get_table(stmt.table.name, stmt.table.schema)
        if tbl is None:
            violations.append(
                CompatViolation(
                    direction=direction,
                    rule_id="CMP001",
                    severity=Severity.CRITICAL,
                    query_index=idx,
                    query_preview=sql_preview,
                    table_name=stmt.table.name,
                    column_name=None,
                    reason=f"UPDATE target '{stmt.table.name}' missing in target schema.",
                    remediation="Preserve table/view during transition.",
                )
            )
            return
        for assign in stmt.assignments:
            if tbl.get_column(assign.column) is None:
                violations.append(
                    CompatViolation(
                        direction=direction,
                        rule_id="CMP004",
                        severity=Severity.CRITICAL,
                        query_index=idx,
                        query_preview=sql_preview,
                        table_name=tbl.name,
                        column_name=assign.column,
                        reason=f"UPDATE sets missing column '{tbl.name}.{assign.column}'.",
                        remediation="Retain column during Expand-and-Contract transition.",
                    )
                )
        alias_map = {stmt.table.effective_alias.lower(): tbl, tbl.name.lower(): tbl}
        self._check_column_identifiers(stmt, alias_map, [tbl], sql_preview, idx, direction, violations)

    def _check_delete(
        self,
        stmt: DeleteStmt,
        sql_preview: str,
        idx: int,
        target_catalog: DatabaseCatalog,
        direction: str,
        violations: list[CompatViolation],
    ) -> None:
        tbl = target_catalog.get_table(stmt.table.name, stmt.table.schema)
        if tbl is None:
            violations.append(
                CompatViolation(
                    direction=direction,
                    rule_id="CMP001",
                    severity=Severity.CRITICAL,
                    query_index=idx,
                    query_preview=sql_preview,
                    table_name=stmt.table.name,
                    column_name=None,
                    reason=f"DELETE target '{stmt.table.name}' missing in target schema.",
                    remediation="Defer DROP TABLE to Contract phase.",
                )
            )
            return
        alias_map = {stmt.table.effective_alias.lower(): tbl, tbl.name.lower(): tbl}
        self._check_column_identifiers(stmt, alias_map, [tbl], sql_preview, idx, direction, violations)

    def _check_column_identifiers(
        self,
        stmt: Statement,
        alias_map: dict[str, TableDef],
        referenced_tables: list[TableDef],
        sql_preview: str,
        idx: int,
        direction: str,
        violations: list[CompatViolation],
    ) -> None:
        if not referenced_tables:
            return
        # Collect projected aliases so ORDER BY alias doesn't false-positive
        select_aliases: set[str] = set()
        if isinstance(stmt, SelectStmt):
            for item in stmt.items:
                if item.alias:
                    select_aliases.add(item.alias.lower())

        seen_errors: set[tuple[str, str]] = set()
        for node in stmt.walk():
            if not isinstance(node, IdentifierExpr):
                continue
            col_name = node.name
            if col_name.lower() in select_aliases and node.qualifier is None:
                continue
            if node.qualifier:
                qual = node.qualifier.lower()
                if qual in alias_map:
                    tbl = alias_map[qual]
                    if tbl.get_column(col_name) is None and (tbl.name, col_name.lower()) not in seen_errors:
                        seen_errors.add((tbl.name, col_name.lower()))
                        violations.append(
                            CompatViolation(
                                direction=direction,
                                rule_id="CMP004",
                                severity=Severity.CRITICAL,
                                query_index=idx,
                                query_preview=sql_preview,
                                table_name=tbl.name,
                                column_name=col_name,
                                reason=f"Query references '{tbl.name}.{col_name}' which is absent in target schema.",
                                remediation="Use Expand-and-Contract dual-write column during rollout.",
                            )
                        )
            else:
                # Unqualified identifier: verify at least one referenced table contains it
                if not any(t.get_column(col_name) is not None for t in referenced_tables):
                    primary_tbl = referenced_tables[0]
                    if (primary_tbl.name, col_name.lower()) not in seen_errors:
                        seen_errors.add((primary_tbl.name, col_name.lower()))
                        violations.append(
                            CompatViolation(
                                direction=direction,
                                rule_id="CMP004",
                                severity=Severity.CRITICAL,
                                query_index=idx,
                                query_preview=sql_preview,
                                table_name=primary_tbl.name,
                                column_name=col_name,
                                reason=f"Query references column '{col_name}' missing from { [t.name for t in referenced_tables] }.",
                                remediation="Retain column or provide compatibility view until all query callers migrate.",
                            )
                        )

    @staticmethod
    def _preview(sql: str, limit: int = 80) -> str:
        one_line = " ".join(sql.strip().split())
        return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."
