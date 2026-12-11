"""Self-contained pure-Python relational SQL execution engine with strict type enforcement."""

from __future__ import annotations

import copy
import datetime
import decimal
import re
from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import (
    ColumnDef,
    ConstraintKind,
    DatabaseCatalog,
    ReferentialAction,
    TableDef,
)
from driftguard.core.errors import (
    ConstraintViolationError,
    ReplayError,
    SemanticError,
    TransactionAbortedError,
)
from driftguard.core.metrics import DataIntegrityMetrics
from driftguard.core.types import Dialect, TypeCategory, coerce_and_validate_value, parse_type_spec
from driftguard.sql.ast_nodes import (
    AddColumnAction,
    AddConstraintAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    BeginStmt,
    BetweenExpr,
    BinaryOpExpr,
    CaseExpr,
    CastExpr,
    ChangeColumnAction,
    CommitStmt,
    CreateIndexStmt,
    CreateTableStmt,
    CreateTypeStmt,
    CreateViewStmt,
    DeleteStmt,
    DropColumnAction,
    DropConstraintAction,
    DropIndexStmt,
    DropTableStmt,
    DropViewStmt,
    ExistsExpr,
    Expr,
    FunctionCallExpr,
    IdentifierExpr,
    InExpr,
    InsertStmt,
    IsExpr,
    JoinTableRef,
    LikeExpr,
    LiteralExpr,
    ModifyColumnAction,
    NamedTableRef,
    OrderByItem,
    RenameColumnAction,
    RenameTableAction,
    RollbackStmt,
    SavepointStmt,
    SelectItem,
    SelectStmt,
    SetDefaultAction,
    SetNotNullAction,
    SetStmt,
    StarExpr,
    Statement,
    SubqueryExpr,
    SubqueryTableRef,
    TableRef,
    TruncateStmt,
    UnaryOpExpr,
    UpdateStmt,
    ValidateConstraintAction,
)
from driftguard.sql.catalog_applier import CatalogApplier
from driftguard.sql.parser import parse_sql


@dataclass(slots=True)
class QueryExecutionResult:
    """Result returned by executing one SQL statement in ShadowDatabaseEngine."""

    statement_type: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    rows_affected: int = 0
    truncated_cells: int = 0
    precision_lost_cells: int = 0
    timezone_stripped_cells: int = 0
    dropped_cells: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _TxSnapshot:
    catalog: DatabaseCatalog
    tables_data: dict[str, list[dict[str, Any]]]
    seq_counters: dict[str, int]
    savepoints: dict[str, tuple[DatabaseCatalog, dict[str, list[dict[str, Any]]], dict[str, int]]] = field(
        default_factory=dict
    )


class ShadowDatabaseEngine:
    """In-memory relational SQL execution engine enforcing multi-dialect types & constraints."""

    def __init__(
        self,
        catalog: DatabaseCatalog | None = None,
        *,
        dialect: Dialect = Dialect.POSTGRESQL,
        strict_types: bool = True,
    ) -> None:
        self.catalog = catalog.clone() if catalog else DatabaseCatalog(name="shadow", dialect=dialect)
        self.strict_types = strict_types
        self.tables_data: dict[str, list[dict[str, Any]]] = {
            tbl.name.lower(): [] for tbl in self.catalog.tables.values()
        }
        self._seq_counters: dict[str, int] = {}
        self._active_tx: _TxSnapshot | None = None
        self.integrity_log = DataIntegrityMetrics()

    def clone(self) -> ShadowDatabaseEngine:
        """Create an isolated deep copy of this shadow engine (catalog + live rows)."""
        cloned = ShadowDatabaseEngine(self.catalog.clone(), dialect=self.catalog.dialect, strict_types=self.strict_types)
        cloned.tables_data = copy.deepcopy(self.tables_data)
        cloned._seq_counters = dict(self._seq_counters)
        cloned.integrity_log = copy.deepcopy(self.integrity_log)
        return cloned

    def load_rows(self, table_name: str, rows: list[dict[str, Any]]) -> None:
        """Bulk load rows into a table while synchronizing auto-increment counters."""
        tbl = self.catalog.require_table(table_name)
        key = tbl.name.lower()
        loaded: list[dict[str, Any]] = []
        for r in rows:
            coerced = self._coerce_and_fill_row(tbl, dict(r), is_insert=True)
            loaded.append(coerced)
        self._validate_all_table_constraints(tbl, loaded)
        self.tables_data[key] = loaded
        tbl.stats.row_count = len(loaded)
        tbl.refresh_stats_geometry()

    def get_rows(self, table_name: str) -> list[dict[str, Any]]:
        """Return shallow copy of rows for table_name."""
        return list(self.tables_data.get(table_name.lower(), []))

    def execute_script(self, sql: str) -> list[QueryExecutionResult]:
        """Parse and execute all statements in a SQL script."""
        parsed = parse_sql(sql, dialect=self.catalog.dialect, recover_errors=False)
        return [self.execute_statement(stmt) for stmt in parsed.statements]

    def execute_sql(self, sql: str) -> QueryExecutionResult:
        """Parse and execute a single SQL statement."""
        results = self.execute_script(sql)
        return results[-1] if results else QueryExecutionResult(statement_type="NOOP")

    def execute_statement(self, stmt: Statement) -> QueryExecutionResult:
        """Execute a single parsed AST Statement against live shadow state."""
        if isinstance(stmt, BeginStmt):
            self._active_tx = _TxSnapshot(
                catalog=self.catalog.clone(),
                tables_data=copy.deepcopy(self.tables_data),
                seq_counters=dict(self._seq_counters),
            )
            return QueryExecutionResult(statement_type="BEGIN")

        if isinstance(stmt, CommitStmt):
            self._active_tx = None
            return QueryExecutionResult(statement_type="COMMIT")

        if isinstance(stmt, SavepointStmt):
            if self._active_tx is None:
                raise TransactionAbortedError("SAVEPOINT requires an active transaction")
            self._active_tx.savepoints[stmt.name.lower()] = (
                self.catalog.clone(),
                copy.deepcopy(self.tables_data),
                dict(self._seq_counters),
            )
            return QueryExecutionResult(statement_type="SAVEPOINT")

        if isinstance(stmt, RollbackStmt):
            if self._active_tx is None:
                return QueryExecutionResult(statement_type="ROLLBACK")
            if stmt.savepoint and stmt.savepoint.lower() in self._active_tx.savepoints:
                cat, data, seqs = self._active_tx.savepoints[stmt.savepoint.lower()]
                self.catalog = cat.clone()
                self.tables_data = copy.deepcopy(data)
                self._seq_counters = dict(seqs)
            else:
                self.catalog = self._active_tx.catalog.clone()
                self.tables_data = copy.deepcopy(self._active_tx.tables_data)
                self._seq_counters = dict(self._active_tx.seq_counters)
                self._active_tx = None
            return QueryExecutionResult(statement_type="ROLLBACK")

        if isinstance(stmt, SetStmt):
            return QueryExecutionResult(statement_type="SET")

        if isinstance(stmt, SelectStmt):
            return self._exec_select(stmt)
        if isinstance(stmt, InsertStmt):
            return self._exec_insert(stmt)
        if isinstance(stmt, UpdateStmt):
            return self._exec_update(stmt)
        if isinstance(stmt, DeleteStmt):
            return self._exec_delete(stmt)

        return self._exec_ddl(stmt)

    # ------------------------------------------------------------------
    # DDL Execution on Live Rows
    # ------------------------------------------------------------------

    def _exec_ddl(self, stmt: Statement) -> QueryExecutionResult:
        res = QueryExecutionResult(statement_type=stmt.node_type)

        if isinstance(stmt, CreateTableStmt):
            if stmt.as_select is not None:
                sel_res = self._exec_select(stmt.as_select)
                CatalogApplier(self.catalog).apply_statement(stmt)
                self.tables_data[stmt.table.name.lower()] = list(sel_res.rows)
                res.rows_affected = len(sel_res.rows)
                return res
            CatalogApplier(self.catalog).apply_statement(stmt)
            self.tables_data.setdefault(stmt.table.name.lower(), [])
            return res

        if isinstance(stmt, DropTableStmt):
            for t in stmt.tables:
                tbl = self.catalog.get_table(t.name, t.schema)
                if tbl is None:
                    if not stmt.if_exists:
                        raise SemanticError(f"Table '{t.name}' does not exist")
                    continue
                if not stmt.cascade and self.catalog.referencing_foreign_keys(t.name):
                    raise ConstraintViolationError(
                        f"Cannot drop table '{t.name}': referenced by foreign keys without CASCADE"
                    )
                dropped_rows = self.tables_data.pop(tbl.name.lower(), [])
                dropped_cells = len(dropped_rows) * max(1, len(tbl.columns))
                res.dropped_cells += dropped_cells
                res.rows_affected += len(dropped_rows)
                self.integrity_log.dropped_columns_cells += dropped_cells
            CatalogApplier(self.catalog).apply_statement(stmt)
            return res

        if isinstance(stmt, TruncateStmt):
            for t in stmt.tables:
                tbl = self.catalog.require_table(t.name, t.schema)
                existing = self.tables_data.get(tbl.name.lower(), [])
                res.rows_affected += len(existing)
                res.dropped_cells += len(existing) * max(1, len(tbl.columns))
                self.integrity_log.dropped_columns_cells += len(existing) * max(1, len(tbl.columns))
                self.tables_data[tbl.name.lower()] = []
                tbl.stats.row_count = 0
            return res

        if isinstance(stmt, AlterTableStmt):
            tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
            if tbl is None:
                if stmt.if_exists:
                    return res
                raise SemanticError(f"Table '{stmt.table.name}' does not exist")

            tkey = tbl.name.lower()
            rows = self.tables_data.setdefault(tkey, [])

            for act in stmt.actions:
                if isinstance(act, AddColumnAction):
                    if act.if_not_exists and tbl.get_column(act.column.name) is not None:
                        continue
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))
                    new_col = tbl.require_column(act.column.name)
                    if not new_col.nullable and new_col.default_expr is None and not new_col.identity and not new_col.auto_increment and rows:
                        raise ConstraintViolationError(
                            f"Cannot add NOT NULL column '{new_col.name}' without DEFAULT to non-empty table '{tbl.name}'"
                        )
                    def_val = self._eval_default(new_col.default_expr) if new_col.default_expr else None
                    for r in rows:
                        if new_col.identity or new_col.auto_increment:
                            r[new_col.name] = self._next_seq(tbl.name, new_col.name)
                        else:
                            r[new_col.name] = def_val

                elif isinstance(act, DropColumnAction):
                    col = tbl.get_column(act.column_name)
                    if col is None:
                        if act.if_exists:
                            continue
                        raise SemanticError(f"Column '{act.column_name}' does not exist on '{tbl.name}'")
                    non_null_count = sum(1 for r in rows if r.get(col.name) is not None)
                    res.dropped_cells += non_null_count
                    self.integrity_log.dropped_columns_cells += non_null_count
                    for r in rows:
                        r.pop(col.name, None)
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))

                elif isinstance(act, RenameColumnAction):
                    old_col = tbl.require_column(act.old_name)
                    old_key = old_col.name
                    for r in rows:
                        if old_key in r:
                            r[act.new_name] = r.pop(old_key)
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))

                elif isinstance(act, RenameTableAction):
                    old_rows = self.tables_data.pop(tkey, [])
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))
                    tkey = act.new_name.name.lower()
                    self.tables_data[tkey] = old_rows

                elif isinstance(act, (AlterColumnTypeAction, ModifyColumnAction, ChangeColumnAction)):
                    old_name = (
                        act.old_name
                        if isinstance(act, ChangeColumnAction)
                        else (act.column.name if isinstance(act, ModifyColumnAction) else act.column_name)
                    )
                    new_name = act.column.name if isinstance(act, ChangeColumnAction) else old_name
                    dst_raw = (
                        act.column.data_type_raw
                        if isinstance(act, (ModifyColumnAction, ChangeColumnAction))
                        else act.data_type_raw
                    )
                    dst_type = parse_type_spec(dst_raw, self.catalog.dialect)
                    col = tbl.require_column(old_name)
                    using_expr = act.using_expr if isinstance(act, AlterColumnTypeAction) else None

                    for r in rows:
                        raw_val = r.pop(col.name, None)
                        if using_expr is not None:
                            raw_val = self._eval_expr(using_expr, {k.lower(): v for k, v in r.items()} | {col.name.lower(): raw_val})
                        coerced = coerce_and_validate_value(raw_val, dst_type, strict=self.strict_types)
                        if not coerced.valid:
                            raise ConstraintViolationError(
                                f"ALTER COLUMN '{tbl.name}.{col.name}' -> {dst_type.canonical_sql()} failed on value {raw_val!r}: {coerced.error_reason}"
                            )
                        if coerced.truncated:
                            res.truncated_cells += 1
                            self.integrity_log.truncated_cells += 1
                        if coerced.precision_lost:
                            res.precision_lost_cells += 1
                            self.integrity_log.precision_lost_cells += 1
                        if coerced.timezone_stripped:
                            res.timezone_stripped_cells += 1
                            self.integrity_log.timezone_stripped_cells += 1
                        r[new_name] = coerced.value

                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))

                elif isinstance(act, SetNotNullAction):
                    col = tbl.require_column(act.column_name)
                    null_rows = sum(1 for r in rows if r.get(col.name) is None)
                    if null_rows > 0:
                        raise ConstraintViolationError(
                            f"SET NOT NULL on '{tbl.name}.{col.name}' violated by {null_rows} NULL rows"
                        )
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))

                elif isinstance(act, AddConstraintAction):
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))
                    if not act.constraint.not_valid:
                        self._validate_all_table_constraints(tbl, rows)

                elif isinstance(act, ValidateConstraintAction):
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))
                    self._validate_all_table_constraints(tbl, rows)

                else:
                    CatalogApplier(self.catalog).apply_statement(AlterTableStmt(table=stmt.table, actions=[act]))

            tbl.stats.row_count = len(rows)
            tbl.refresh_stats_geometry()
            return res

        if isinstance(
            stmt,
            (CreateIndexStmt, DropIndexStmt, CreateViewStmt, DropViewStmt, CreateTypeStmt, SetDefaultAction),
        ):
            CatalogApplier(self.catalog).apply_statement(stmt)
            return res

        CatalogApplier(self.catalog).apply_statement(stmt)
        return res

    # ------------------------------------------------------------------
    # DML Execution (SELECT, INSERT, UPDATE, DELETE)
    # ------------------------------------------------------------------

    def _exec_select(self, stmt: SelectStmt, outer_ctx: dict[str, Any] | None = None) -> QueryExecutionResult:
        cte_env: dict[str, list[dict[str, Any]]] = {}
        for cte in stmt.ctes:
            if isinstance(cte.query, SelectStmt):
                cte_res = self._exec_select(cte.query, outer_ctx)
                cte_rows = cte_res.rows
                if cte.columns:
                    remapped: list[dict[str, Any]] = []
                    for row in cte_rows:
                        vals = list(row.values())
                        remapped.append({c: vals[i] if i < len(vals) else None for i, c in enumerate(cte.columns)})
                    cte_rows = remapped
                cte_env[cte.name.lower()] = cte_rows

        rows_with_ctx = self._eval_from_clause(stmt.from_clause, cte_env, outer_ctx)

        if stmt.where_expr is not None:
            rows_with_ctx = [
                ctx for ctx in rows_with_ctx
                if self._truthy(self._eval_expr(stmt.where_expr, ctx))
            ]

        agg_funcs = self._collect_aggregates(stmt.items, stmt.having_expr)
        if stmt.group_by or agg_funcs:
            projected = self._eval_grouped(stmt, rows_with_ctx)
        else:
            projected = self._eval_projections(stmt.items, rows_with_ctx)

        if stmt.distinct:
            seen: set[str] = set()
            deduped: list[dict[str, Any]] = []
            for row in projected:
                key = repr(tuple(row.items()))
                if key not in seen:
                    seen.add(key)
                    deduped.append(row)
            projected = deduped

        if stmt.set_op and stmt.set_right is not None:
            rhs_res = self._exec_select(stmt.set_right, outer_ctx)
            projected = self._apply_set_op(projected, rhs_res.rows, stmt.set_op, stmt.set_all)

        if stmt.order_by:
            if not stmt.distinct and not stmt.set_op and not (stmt.group_by or agg_funcs) and len(projected) == len(rows_with_ctx):
                projected = self._apply_order_by(projected, stmt.order_by, extra_ctxs=rows_with_ctx)
            else:
                projected = self._apply_order_by(projected, stmt.order_by)

        offset = int(self._eval_expr(stmt.offset_expr, {}) or 0) if stmt.offset_expr else 0
        limit_expr = stmt.limit_expr or stmt.top_count
        limit = int(self._eval_expr(limit_expr, {}) or len(projected)) if limit_expr else None
        if offset > 0:
            projected = projected[offset:]
        if limit is not None:
            projected = projected[: max(0, limit)]

        cols = list(projected[0].keys()) if projected else self._infer_select_columns(stmt)
        return QueryExecutionResult(statement_type="SELECT", columns=cols, rows=projected, rows_affected=len(projected))

    def _eval_from_clause(
        self,
        from_refs: list[TableRef],
        cte_env: dict[str, list[dict[str, Any]]],
        outer_ctx: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if not from_refs:
            return [dict(outer_ctx or {})]

        current = self._materialize_table_ref(from_refs[0], cte_env, outer_ctx)
        for ref in from_refs[1:]:
            rhs = self._materialize_table_ref(ref, cte_env, outer_ctx)
            current = [l | r for l in current for r in rhs]
        return current

    def _materialize_table_ref(
        self,
        ref: TableRef,
        cte_env: dict[str, list[dict[str, Any]]],
        outer_ctx: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if isinstance(ref, NamedTableRef):
            name_lo = ref.name.lower()
            alias_lo = ref.effective_alias.lower()
            if name_lo in cte_env:
                raw_rows = cte_env[name_lo]
            else:
                view = self.catalog.get_view(ref.name, ref.schema)
                if view is not None:
                    v_res = self._exec_select(parse_sql(view.query_sql, dialect=self.catalog.dialect).statements[0], outer_ctx)  # type: ignore[arg-type]
                    raw_rows = v_res.rows
                else:
                    tbl = self.catalog.get_table(ref.name, ref.schema)
                    if tbl is None:
                        raise SemanticError(f"Table or view '{ref.full_name}' does not exist")
                    raw_rows = self.tables_data.get(tbl.name.lower(), [])
            out: list[dict[str, Any]] = []
            for r in raw_rows:
                ctx = dict(outer_ctx or {})
                ctx["__plain__"] = dict(r)
                for k, v in r.items():
                    ctx[k.lower()] = v
                    ctx[f"{alias_lo}.{k.lower()}"] = v
                    ctx[f"{name_lo}.{k.lower()}"] = v
                ctx[f"__row_{alias_lo}__"] = r
                out.append(ctx)
            return out

        if isinstance(ref, SubqueryTableRef):
            sub_res = self._exec_select(ref.query, outer_ctx)
            alias_lo = (ref.alias or "sub").lower()
            out = []
            for r in sub_res.rows:
                ctx = dict(outer_ctx or {})
                ctx["__plain__"] = dict(r)
                for k, v in r.items():
                    ctx[k.lower()] = v
                    ctx[f"{alias_lo}.{k.lower()}"] = v
                ctx[f"__row_{alias_lo}__"] = r
                out.append(ctx)
            return out

        if isinstance(ref, JoinTableRef):
            left_rows = self._materialize_table_ref(ref.left, cte_env, outer_ctx)
            right_rows = self._materialize_table_ref(ref.right, cte_env, outer_ctx)
            if ref.join_type == "CROSS":
                return [self._merge_ctx(l, r) for l in left_rows for r in right_rows]
            left_null_pad = self._null_pad_ctx(ref.left, left_rows)
            right_null_pad = self._null_pad_ctx(ref.right, right_rows)
            joined: list[dict[str, Any]] = []
            matched_right: set[int] = set()
            for l in left_rows:
                l_matched = False
                for r_idx, r in enumerate(right_rows):
                    merged = self._merge_ctx(l, r)
                    if ref.on_expr is None or self._truthy(self._eval_expr(ref.on_expr, merged)):
                        joined.append(merged)
                        l_matched = True
                        matched_right.add(r_idx)
                if not l_matched and ref.join_type in {"LEFT", "FULL"}:
                    joined.append(self._merge_ctx(l, right_null_pad, preserve_existing=True))
            if ref.join_type in {"RIGHT", "FULL"}:
                for r_idx, r in enumerate(right_rows):
                    if r_idx not in matched_right:
                        joined.append(self._merge_ctx(left_null_pad, r))
            return joined

        return []

    def _null_pad_ctx(self, ref: TableRef, sample_rows: list[dict[str, Any]]) -> dict[str, Any]:
        pad: dict[str, Any] = {"__plain__": {}}
        if sample_rows:
            for k in sample_rows[0]:
                if k == "__plain__":
                    pad["__plain__"] = {pk: None for pk in sample_rows[0]["__plain__"]}
                elif k.startswith("__row_"):
                    pad[k] = {}
                else:
                    pad[k] = None
            return pad
        if isinstance(ref, NamedTableRef):
            tbl = self.catalog.get_table(ref.name, ref.schema)
            if tbl is not None:
                al = ref.effective_alias.lower()
                nm = ref.name.lower()
                for col in tbl.columns:
                    cl = col.name.lower()
                    pad[cl] = None
                    pad[f"{al}.{cl}"] = None
                    pad[f"{nm}.{cl}"] = None
                    pad["__plain__"][col.name] = None
        return pad

    @staticmethod
    def _merge_ctx(l: dict[str, Any], r: dict[str, Any], *, preserve_existing: bool = False) -> dict[str, Any]:
        merged = dict(l)
        plain_l = dict(l.get("__plain__", {}))
        plain_r = dict(r.get("__plain__", {}))
        for k, v in r.items():
            if k == "__plain__":
                continue
            if preserve_existing and k in merged:
                continue
            merged[k] = v
        merged["__plain__"] = (plain_r | plain_l) if preserve_existing else (plain_l | plain_r)
        return merged

    def _eval_projections(self, items: list[SelectItem], rows_with_ctx: list[dict[str, Any]]) -> list[dict[str, Any]]:
        has_window = any(isinstance(n, FunctionCallExpr) and n.over is not None for item in items for n in item.expr.walk())
        win_vals: dict[int, list[Any]] = {}
        if has_window:
            win_vals = self._compute_windows(items, rows_with_ctx)

        projected: list[dict[str, Any]] = []
        for row_idx, ctx in enumerate(rows_with_ctx):
            out: dict[str, Any] = {}
            for item_idx, item in enumerate(items):
                if isinstance(item.expr, StarExpr):
                    if item.expr.qualifier:
                        sub = ctx.get(f"__row_{item.expr.qualifier.lower()}__", {})
                        out.update(sub)
                    else:
                        out.update(ctx.get("__plain__", {}))
                elif isinstance(item.expr, FunctionCallExpr) and item.expr.over is not None:
                    col_name = item.alias or item.expr.name.lower()
                    out[col_name] = win_vals[item_idx][row_idx]
                else:
                    col_name = item.alias or self._default_item_name(item, item_idx)
                    out[col_name] = self._eval_expr(item.expr, ctx)
            projected.append(out)
        return projected

    def _compute_windows(self, items: list[SelectItem], rows_with_ctx: list[dict[str, Any]]) -> dict[int, list[Any]]:
        results: dict[int, list[Any]] = {}
        for idx, item in enumerate(items):
            if not (isinstance(item.expr, FunctionCallExpr) and item.expr.over is not None):
                continue
            over = item.expr.over
            fname = item.expr.name.upper()
            vals = [None] * len(rows_with_ctx)
            # Group row indices by partition_by
            partitions: dict[tuple[Any, ...], list[int]] = {}
            for r_i, ctx in enumerate(rows_with_ctx):
                pkey = tuple(self._eval_expr(p, ctx) for p in over.partition_by)
                partitions.setdefault(pkey, []).append(r_i)

            for part_indices in partitions.values():
                if over.order_by:
                    part_indices.sort(
                        key=lambda i: tuple(
                            self._sort_key_val(self._eval_expr(o.expr, rows_with_ctx[i]))
                            for o in over.order_by
                        ),
                        reverse=over.order_by[0].direction.upper() == "DESC",
                    )
                for rank_pos, orig_idx in enumerate(part_indices, start=1):
                    if fname == "ROW_NUMBER":
                        vals[orig_idx] = rank_pos
                    elif fname in {"RANK", "DENSE_RANK"}:
                        vals[orig_idx] = rank_pos
                    elif fname == "COUNT":
                        vals[orig_idx] = len(part_indices)
                    elif fname == "SUM" and item.expr.args:
                        vals[orig_idx] = sum(self._eval_expr(item.expr.args[0], rows_with_ctx[j]) or 0 for j in part_indices)
            results[idx] = vals
        return results

    def _eval_grouped(self, stmt: SelectStmt, rows_with_ctx: list[dict[str, Any]]) -> list[dict[str, Any]]:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        if not stmt.group_by:
            groups[()] = rows_with_ctx
        else:
            for ctx in rows_with_ctx:
                gkey = tuple(self._eval_expr(g, ctx) for g in stmt.group_by)
                groups.setdefault(gkey, []).append(ctx)

        if not rows_with_ctx and not stmt.group_by:
            groups[()] = []

        projected: list[dict[str, Any]] = []
        for grp_rows in groups.values():
            rep_ctx = grp_rows[0] if grp_rows else {}
            if stmt.having_expr is not None:
                hv = self._eval_expr(stmt.having_expr, rep_ctx, group_rows=grp_rows)
                if not self._truthy(hv):
                    continue
            out: dict[str, Any] = {}
            for item_idx, item in enumerate(stmt.items):
                col_name = item.alias or self._default_item_name(item, item_idx)
                out[col_name] = self._eval_expr(item.expr, rep_ctx, group_rows=grp_rows)
            projected.append(out)
        return projected

    def _exec_insert(self, stmt: InsertStmt) -> QueryExecutionResult:
        tbl = self.catalog.require_table(stmt.table.name, stmt.table.schema)
        tkey = tbl.name.lower()
        existing = self.tables_data.setdefault(tkey, [])

        raw_rows: list[dict[str, Any]] = []
        if stmt.default_values:
            raw_rows.append({})
        elif stmt.select_query is not None:
            sel = self._exec_select(stmt.select_query)
            target_cols = stmt.columns or [c.name for c in tbl.columns]
            for srow in sel.rows:
                vals = list(srow.values())
                raw_rows.append({c: vals[i] if i < len(vals) else None for i, c in enumerate(target_cols)})
        else:
            target_cols = stmt.columns or [c.name for c in tbl.columns]
            for expr_row in stmt.values_rows:
                if not stmt.columns and len(expr_row) != len(tbl.columns):
                    raise SemanticError(
                        f"Positional INSERT supplies {len(expr_row)} values for table '{tbl.name}' with {len(tbl.columns)} columns"
                    )
                if len(expr_row) != len(target_cols):
                    raise SemanticError(
                        f"INSERT column count ({len(target_cols)}) does not match VALUES count ({len(expr_row)})"
                    )
                row_dict: dict[str, Any] = {}
                for cname, val_expr in zip(target_cols, expr_row):
                    if isinstance(val_expr, LiteralExpr) and val_expr.literal_kind == "default":
                        continue
                    row_dict[cname] = self._eval_expr(val_expr, {})
                raw_rows.append(row_dict)

        inserted: list[dict[str, Any]] = []
        res = QueryExecutionResult(statement_type="INSERT")
        for r in raw_rows:
            try:
                final_row = self._coerce_and_fill_row(tbl, r, is_insert=True, stats_out=res)
                conflict = self._find_unique_conflict(tbl, existing, final_row)
                if conflict is not None:
                    if stmt.ignore or (stmt.on_conflict and stmt.on_conflict.do_nothing):
                        continue
                    if stmt.on_conflict and not stmt.on_conflict.do_nothing:
                        ctx = self._row_ctx(tbl.name, conflict)
                        for assign in stmt.on_conflict.assignments:
                            conflict[assign.column] = self._eval_expr(assign.value, ctx)
                        inserted.append(dict(conflict))
                        res.rows_affected += 1
                        continue
                    if stmt.on_duplicate_update:
                        ctx = self._row_ctx(tbl.name, conflict)
                        for assign in stmt.on_duplicate_update:
                            conflict[assign.column] = self._eval_expr(assign.value, ctx)
                        inserted.append(dict(conflict))
                        res.rows_affected += 1
                        continue
                    raise ConstraintViolationError(f"Duplicate key violates UNIQUE/PRIMARY KEY on '{tbl.name}'")

                self._validate_row_constraints(tbl, final_row)
                existing.append(final_row)
                inserted.append(final_row)
                res.rows_affected += 1
            except ConstraintViolationError:
                if stmt.ignore:
                    continue
                raise

        tbl.stats.row_count = len(existing)
        if stmt.returning:
            ctxs = [self._row_ctx(tbl.name, r) for r in inserted]
            res.rows = self._eval_projections(stmt.returning, ctxs)
        return res

    def _exec_update(self, stmt: UpdateStmt) -> QueryExecutionResult:
        tbl = self.catalog.require_table(stmt.table.name, stmt.table.schema)
        rows = self.tables_data.get(tbl.name.lower(), [])
        updated_rows: list[dict[str, Any]] = []
        res = QueryExecutionResult(statement_type="UPDATE")

        for r in rows:
            ctx = self._row_ctx(stmt.table.effective_alias, r, tbl.name)
            if stmt.where_expr is not None and not self._truthy(self._eval_expr(stmt.where_expr, ctx)):
                continue
            candidate = dict(r)
            for assign in stmt.assignments:
                col = tbl.get_column(assign.column)
                if col is None:
                    raise SemanticError(f"Column '{assign.column}' does not exist on '{tbl.name}'")
                val = self._eval_expr(assign.value, ctx)
                coerced = coerce_and_validate_value(val, col.data_type, strict=self.strict_types)
                if not coerced.valid:
                    raise ConstraintViolationError(f"UPDATE value invalid for '{tbl.name}.{col.name}': {coerced.error_reason}")
                if coerced.truncated:
                    res.truncated_cells += 1
                    self.integrity_log.truncated_cells += 1
                if coerced.precision_lost:
                    res.precision_lost_cells += 1
                    self.integrity_log.precision_lost_cells += 1
                candidate[col.name] = coerced.value
            self._validate_row_constraints(tbl, candidate)
            r.update(candidate)
            updated_rows.append(dict(r))
            res.rows_affected += 1

        if stmt.returning:
            res.rows = self._eval_projections(stmt.returning, [self._row_ctx(tbl.name, r) for r in updated_rows])
        return res

    def _exec_delete(self, stmt: DeleteStmt) -> QueryExecutionResult:
        tbl = self.catalog.require_table(stmt.table.name, stmt.table.schema)
        tkey = tbl.name.lower()
        rows = self.tables_data.get(tkey, [])
        kept: list[dict[str, Any]] = []
        deleted: list[dict[str, Any]] = []

        for r in rows:
            ctx = self._row_ctx(stmt.table.effective_alias, r, tbl.name)
            if stmt.where_expr is None or self._truthy(self._eval_expr(stmt.where_expr, ctx)):
                self._enforce_fk_on_delete(tbl, r)
                deleted.append(r)
            else:
                kept.append(r)

        self.tables_data[tkey] = kept
        tbl.stats.row_count = len(kept)
        res = QueryExecutionResult(statement_type="DELETE", rows_affected=len(deleted))
        if stmt.returning:
            res.rows = self._eval_projections(stmt.returning, [self._row_ctx(tbl.name, r) for r in deleted])
        return res

    # ------------------------------------------------------------------
    # Constraint & Expression Helpers
    # ------------------------------------------------------------------

    def _coerce_and_fill_row(
        self,
        tbl: TableDef,
        row: dict[str, Any],
        *,
        is_insert: bool,
        stats_out: QueryExecutionResult | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        # Verify no unknown columns in row
        col_map = {c.name.lower(): c for c in tbl.columns}
        for k in row:
            if k.lower() not in col_map:
                raise SemanticError(f"Column '{k}' does not exist on table '{tbl.name}'")

        for col in tbl.columns:
            # Case-insensitive fetch
            val = row.get(col.name)
            if col.name not in row:
                for rk, rv in row.items():
                    if rk.lower() == col.name.lower():
                        val = rv
                        break

            if val is None and (col.name not in row) and is_insert:
                if col.auto_increment or col.identity:
                    val = self._next_seq(tbl.name, col.name)
                elif col.default_expr is not None:
                    val = self._eval_default(col.default_expr)

            if val is None and not col.nullable:
                raise ConstraintViolationError(f"NULL value violates NOT NULL constraint on '{tbl.name}.{col.name}'")

            coerced = coerce_and_validate_value(val, col.data_type, strict=self.strict_types)
            if not coerced.valid:
                raise ConstraintViolationError(f"Invalid value for '{tbl.name}.{col.name}': {coerced.error_reason}")
            if stats_out is not None:
                if coerced.truncated:
                    stats_out.truncated_cells += 1
                    self.integrity_log.truncated_cells += 1
                if coerced.precision_lost:
                    stats_out.precision_lost_cells += 1
                    self.integrity_log.precision_lost_cells += 1
                if coerced.timezone_stripped:
                    stats_out.timezone_stripped_cells += 1
                    self.integrity_log.timezone_stripped_cells += 1
            out[col.name] = coerced.value

            if col.data_type.category == TypeCategory.INTEGER and isinstance(coerced.value, int):
                seq_k = f"{tbl.name.lower()}.{col.name.lower()}"
                if coerced.value >= self._seq_counters.get(seq_k, 1):
                    self._seq_counters[seq_k] = coerced.value + 1

        return out

    def _validate_row_constraints(self, tbl: TableDef, row: dict[str, Any]) -> None:
        for col in tbl.columns:
            if not col.nullable and row.get(col.name) is None:
                raise ConstraintViolationError(f"NOT NULL violated on '{tbl.name}.{col.name}'")

        for con in tbl.constraints:
            if not con.validated or not con.enabled:
                continue
            if con.kind == ConstraintKind.CHECK and con.check_expr:
                expr = parse_sql(f"SELECT 1 WHERE {con.check_expr}", dialect=self.catalog.dialect).statements[0].where_expr  # type: ignore[union-attr]
                if expr is not None and self._eval_expr(expr, self._row_ctx(tbl.name, row)) is False:
                    raise ConstraintViolationError(f"CHECK constraint '{con.name}' violated on '{tbl.name}'")
            elif con.kind == ConstraintKind.FOREIGN_KEY and con.ref_table:
                parent = self.catalog.get_table(con.ref_table, con.ref_schema)
                if parent is None:
                    continue
                fk_vals = tuple(row.get(c) for c in con.columns)
                if any(v is None for v in fk_vals):
                    continue
                parent_rows = self.tables_data.get(parent.name.lower(), [])
                ref_cols = con.ref_columns or parent.primary_key_columns() or con.columns
                if not any(tuple(pr.get(rc) for rc in ref_cols) == fk_vals for pr in parent_rows):
                    raise ConstraintViolationError(
                        f"FOREIGN KEY '{con.name}' on '{tbl.name}' references missing parent {fk_vals} in '{parent.name}'"
                    )

    def _validate_all_table_constraints(self, tbl: TableDef, rows: list[dict[str, Any]]) -> None:
        unique_seen: list[tuple[str, tuple[str, ...], set[tuple[Any, ...]]]] = [
            (c.name, c.columns, set()) for c in tbl.unique_constraints() if c.columns and c.validated
        ]
        for r in rows:
            self._validate_row_constraints(tbl, r)
            for cname, cols, seen in unique_seen:
                tup = tuple(r.get(c) for c in cols)
                if any(v is None for v in tup):
                    continue
                if tup in seen:
                    raise ConstraintViolationError(f"Constraint '{cname}' violated by duplicate key {tup} on '{tbl.name}'")
                seen.add(tup)

    def _find_unique_conflict(
        self,
        tbl: TableDef,
        existing: list[dict[str, Any]],
        new_row: dict[str, Any],
    ) -> dict[str, Any] | None:
        for con in tbl.unique_constraints():
            if not con.columns:
                continue
            tup = tuple(new_row.get(c) for c in con.columns)
            if any(v is None for v in tup):
                continue
            for ex in existing:
                if tuple(ex.get(c) for c in con.columns) == tup:
                    return ex
        return None

    def _enforce_fk_on_delete(self, parent_tbl: TableDef, parent_row: dict[str, Any]) -> None:
        for child_tbl, fk in self.catalog.referencing_foreign_keys(parent_tbl.name):
            ref_cols = fk.ref_columns or parent_tbl.primary_key_columns() or fk.columns
            p_tup = tuple(parent_row.get(rc) for rc in ref_cols)
            c_rows = self.tables_data.get(child_tbl.name.lower(), [])
            matching = [cr for cr in c_rows if tuple(cr.get(cc) for cc in fk.columns) == p_tup]
            if not matching:
                continue
            if fk.on_delete == ReferentialAction.CASCADE:
                self.tables_data[child_tbl.name.lower()] = [
                    cr for cr in c_rows if tuple(cr.get(cc) for cc in fk.columns) != p_tup
                ]
            elif fk.on_delete == ReferentialAction.SET_NULL:
                for cr in matching:
                    for cc in fk.columns:
                        cr[cc] = None
            else:
                raise ConstraintViolationError(
                    f"DELETE on '{parent_tbl.name}' blocked by FK '{fk.name}' from '{child_tbl.name}'"
                )

    def _next_seq(self, table_name: str, col_name: str) -> int:
        key = f"{table_name.lower()}.{col_name.lower()}"
        val = self._seq_counters.get(key, 1)
        self._seq_counters[key] = val + 1
        return val

    def _eval_default(self, default_sql: str) -> Any:
        norm = default_sql.strip().upper()
        if "CURRENT_TIMESTAMP" in norm or "NOW()" in norm:
            return datetime.datetime.now(datetime.timezone.utc).isoformat()
        if "CURRENT_DATE" in norm:
            return datetime.date.today().isoformat()
        try:
            expr = parse_sql(f"SELECT {default_sql}", dialect=self.catalog.dialect).statements[0].items[0].expr  # type: ignore[union-attr]
            return self._eval_expr(expr, {})
        except Exception:
            return default_sql.strip("'\"")

    @staticmethod
    def _row_ctx(alias: str, row: dict[str, Any], table_name: str | None = None) -> dict[str, Any]:
        ctx: dict[str, Any] = {"__plain__": dict(row), f"__row_{alias.lower()}__": row}
        for k, v in row.items():
            kl = k.lower()
            ctx[kl] = v
            ctx[f"{alias.lower()}.{kl}"] = v
            if table_name:
                ctx[f"{table_name.lower()}.{kl}"] = v
        return ctx

    def _eval_expr(
        self,
        expr: Expr | None,
        ctx: dict[str, Any],
        *,
        group_rows: list[dict[str, Any]] | None = None,
    ) -> Any:
        if expr is None:
            return None
        if isinstance(expr, LiteralExpr):
            return None if expr.literal_kind == "null" else expr.value

        if isinstance(expr, IdentifierExpr):
            if expr.qualifier:
                qkey = f"{expr.qualifier.lower()}.{expr.name.lower()}"
                if qkey in ctx:
                    return ctx[qkey]
                raise SemanticError(f"Unknown qualified column '{expr.full_name}'")
            key = expr.name.lower()
            if key in ctx:
                return ctx[key]
            raise SemanticError(f"Column '{expr.name}' does not exist in query scope")

        if isinstance(expr, UnaryOpExpr):
            v = self._eval_expr(expr.operand, ctx, group_rows=group_rows)
            if expr.op == "NOT":
                return None if v is None else (not bool(v))
            if v is None:
                return None
            return -v if expr.op == "-" else (+v if expr.op == "+" else ~int(v))

        if isinstance(expr, IsExpr):
            v = self._eval_expr(expr.expr, ctx, group_rows=group_rows)
            if expr.target == "NULL":
                res = v is None
            elif expr.target == "TRUE":
                res = v is True
            elif expr.target == "FALSE":
                res = v is False
            elif expr.target == "DISTINCT_FROM" and expr.distinct_rhs is not None:
                res = v != self._eval_expr(expr.distinct_rhs, ctx, group_rows=group_rows)
            else:
                res = False
            return (not res) if expr.negated else res

        if isinstance(expr, BetweenExpr):
            v = self._eval_expr(expr.expr, ctx, group_rows=group_rows)
            lo = self._eval_expr(expr.low, ctx, group_rows=group_rows)
            hi = self._eval_expr(expr.high, ctx, group_rows=group_rows)
            if v is None or lo is None or hi is None:
                return None
            res = self._cmp(v, lo) >= 0 and self._cmp(v, hi) <= 0
            return (not res) if expr.negated else res

        if isinstance(expr, InExpr):
            v = self._eval_expr(expr.expr, ctx, group_rows=group_rows)
            if v is None:
                return None
            if expr.subquery is not None:
                sub = self._exec_select(expr.subquery, ctx)
                candidates = [next(iter(r.values())) for r in sub.rows if r]
            else:
                candidates = [self._eval_expr(x, ctx, group_rows=group_rows) for x in expr.values]
            res = any(self._eq(v, c) for c in candidates)
            return (not res) if expr.negated else res

        if isinstance(expr, LikeExpr):
            v = self._eval_expr(expr.expr, ctx, group_rows=group_rows)
            pat = self._eval_expr(expr.pattern, ctx, group_rows=group_rows)
            if v is None or pat is None:
                return None
            flags = re.IGNORECASE if expr.operator == "ILIKE" else 0
            rx = "^" + re.escape(str(pat)).replace(r"\%", ".*").replace(r"\_", ".") + "$"
            res = bool(re.match(rx, str(v), flags))
            return (not res) if expr.negated else res

        if isinstance(expr, CaseExpr):
            op_val = self._eval_expr(expr.operand, ctx, group_rows=group_rows) if expr.operand else None
            for w in expr.whens:
                c_val = self._eval_expr(w.condition, ctx, group_rows=group_rows)
                matched = self._eq(op_val, c_val) if expr.operand is not None else self._truthy(c_val)
                if matched:
                    return self._eval_expr(w.result, ctx, group_rows=group_rows)
            return self._eval_expr(expr.else_expr, ctx, group_rows=group_rows) if expr.else_expr else None

        if isinstance(expr, CastExpr):
            v = self._eval_expr(expr.expr, ctx, group_rows=group_rows)
            dtype = expr.data_type or parse_type_spec(expr.type_raw, self.catalog.dialect)
            coerced = coerce_and_validate_value(v, dtype, strict=not expr.try_cast and self.strict_types)
            if not coerced.valid:
                if expr.try_cast:
                    return None
                raise ConstraintViolationError(f"CAST({v!r} AS {dtype.canonical_sql()}) failed: {coerced.error_reason}")
            return coerced.value

        if isinstance(expr, SubqueryExpr):
            sub = self._exec_select(expr.query, ctx)
            return next(iter(sub.rows[0].values())) if sub.rows and sub.rows[0] else None

        if isinstance(expr, ExistsExpr):
            sub = self._exec_select(expr.query, ctx)
            has = len(sub.rows) > 0
            return (not has) if expr.negated else has

        if isinstance(expr, BinaryOpExpr):
            if expr.op == "AND":
                l = self._eval_expr(expr.left, ctx, group_rows=group_rows)
                if l is False:
                    return False
                r = self._eval_expr(expr.right, ctx, group_rows=group_rows)
                if r is False:
                    return False
                return None if (l is None or r is None) else True
            if expr.op == "OR":
                l = self._eval_expr(expr.left, ctx, group_rows=group_rows)
                if l is True:
                    return True
                r = self._eval_expr(expr.right, ctx, group_rows=group_rows)
                if r is True:
                    return True
                return None if (l is None or r is None) else False

            l = self._eval_expr(expr.left, ctx, group_rows=group_rows)
            r = self._eval_expr(expr.right, ctx, group_rows=group_rows)
            if l is None or r is None:
                return None
            if expr.op == "=":
                return self._eq(l, r)
            if expr.op in {"!=", "<>"}:
                return not self._eq(l, r)
            if expr.op == "<":
                return self._cmp(l, r) < 0
            if expr.op == "<=":
                return self._cmp(l, r) <= 0
            if expr.op == ">":
                return self._cmp(l, r) > 0
            if expr.op == ">=":
                return self._cmp(l, r) >= 0
            if expr.op == "+":
                return l + r
            if expr.op == "-":
                return l - r
            if expr.op == "*":
                return l * r
            if expr.op == "/":
                return l / r if r != 0 else None
            if expr.op == "%":
                return l % r if r != 0 else None
            if expr.op == "||":
                return f"{l}{r}"
            if expr.op in {"->", "->>"} and isinstance(l, dict):
                return l.get(str(r))

        if isinstance(expr, FunctionCallExpr):
            return self._eval_function(expr, ctx, group_rows=group_rows)

        return None

    def _eval_function(
        self,
        fn: FunctionCallExpr,
        ctx: dict[str, Any],
        *,
        group_rows: list[dict[str, Any]] | None,
    ) -> Any:
        name = fn.name.upper()
        if name in {"COUNT", "SUM", "AVG", "MIN", "MAX"} and group_rows is not None:
            if name == "COUNT":
                if fn.args and isinstance(fn.args[0], StarExpr):
                    return len(group_rows)
                vals = [self._eval_expr(fn.args[0], r) for r in group_rows if fn.args]
                non_null = [v for v in vals if v is not None]
                return len(set(non_null) if fn.distinct else non_null)
            vals = [self._eval_expr(fn.args[0], r) for r in group_rows if fn.args]
            non_null = [v for v in vals if v is not None]
            if not non_null:
                return None
            if fn.distinct:
                non_null = list(dict.fromkeys(non_null))
            if name == "SUM":
                return sum(non_null)
            if name == "AVG":
                return sum(non_null) / len(non_null)
            if name == "MIN":
                return min(non_null)
            if name == "MAX":
                return max(non_null)

        args = [self._eval_expr(a, ctx, group_rows=group_rows) for a in fn.args]
        if name == "COALESCE":
            return next((a for a in args if a is not None), None)
        if name == "NULLIF" and len(args) >= 2:
            return None if self._eq(args[0], args[1]) else args[0]
        if name == "LOWER" and args and args[0] is not None:
            return str(args[0]).lower()
        if name == "UPPER" and args and args[0] is not None:
            return str(args[0]).upper()
        if name in {"LENGTH", "CHAR_LENGTH"} and args and args[0] is not None:
            return len(str(args[0]))
        if name == "ABS" and args and args[0] is not None:
            return abs(args[0])
        if name in {"CURRENT_TIMESTAMP", "NOW"}:
            return datetime.datetime.now(datetime.timezone.utc).isoformat()
        if name == "CURRENT_DATE":
            return datetime.date.today().isoformat()
        if name == "CONCAT":
            return "".join("" if a is None else str(a) for a in args)
        return None

    def _apply_set_op(
        self,
        left: list[dict[str, Any]],
        right: list[dict[str, Any]],
        op: str,
        all_flag: bool,
    ) -> list[dict[str, Any]]:
        key_fn = lambda r: tuple(r.values())
        if op == "UNION":
            combined = left + right
            if all_flag:
                return combined
            seen: set[tuple[Any, ...]] = set()
            out = []
            for r in combined:
                k = key_fn(r)
                if k not in seen:
                    seen.add(k)
                    out.append(r)
            return out
        right_keys = {key_fn(r) for r in right}
        if op == "INTERSECT":
            return [r for r in left if key_fn(r) in right_keys]
        if op == "EXCEPT":
            return [r for r in left if key_fn(r) not in right_keys]
        return left

    def _apply_order_by(
        self,
        rows: list[dict[str, Any]],
        order_by: list[OrderByItem],
        *,
        extra_ctxs: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        paired = [(row, extra_ctxs[i] if extra_ctxs else {}) for i, row in enumerate(rows)]
        for item in reversed(order_by):
            desc = item.direction.upper() == "DESC"

            def _key(entry: tuple[dict[str, Any], dict[str, Any]], ob=item) -> tuple[int, Any]:
                row, raw_ctx = entry
                ctx = dict(raw_ctx)
                for k, v in row.items():
                    ctx[k.lower()] = v
                val = self._eval_expr(ob.expr, ctx)
                if val is None:
                    return (1, "")
                return (0, self._sort_key_val(val))

            paired.sort(key=_key, reverse=desc)
        return [r for r, _ in paired]

    @staticmethod
    def _sort_key_val(val: Any) -> Any:
        if isinstance(val, (int, float, decimal.Decimal)):
            return float(val)
        return str(val)

    @staticmethod
    def _truthy(val: Any) -> bool:
        return bool(val) and val is not None

    @staticmethod
    def _eq(a: Any, b: Any) -> bool:
        if isinstance(a, (int, float, decimal.Decimal)) and isinstance(b, (int, float, decimal.Decimal)):
            return decimal.Decimal(str(a)) == decimal.Decimal(str(b))
        return a == b

    @staticmethod
    def _cmp(a: Any, b: Any) -> int:
        if isinstance(a, (int, float, decimal.Decimal)) and isinstance(b, (int, float, decimal.Decimal)):
            da, db = decimal.Decimal(str(a)), decimal.Decimal(str(b))
            return -1 if da < db else (1 if da > db else 0)
        sa, sb = str(a), str(b)
        return -1 if sa < sb else (1 if sa > sb else 0)

    @staticmethod
    def _collect_aggregates(items: list[SelectItem], having: Expr | None) -> list[FunctionCallExpr]:
        agg_names = {"COUNT", "SUM", "AVG", "MIN", "MAX"}
        found: list[FunctionCallExpr] = []
        for item in items:
            for n in item.expr.walk():
                if isinstance(n, FunctionCallExpr) and n.name.upper() in agg_names and n.over is None:
                    found.append(n)
        if having is not None:
            for n in having.walk():
                if isinstance(n, FunctionCallExpr) and n.name.upper() in agg_names and n.over is None:
                    found.append(n)
        return found

    @staticmethod
    def _default_item_name(item: SelectItem, idx: int) -> str:
        if isinstance(item.expr, IdentifierExpr):
            return item.expr.name
        if isinstance(item.expr, FunctionCallExpr):
            return item.expr.name.lower()
        return f"col_{idx}"

    @staticmethod
    def _infer_select_columns(stmt: SelectStmt) -> list[str]:
        cols: list[str] = []
        for idx, item in enumerate(stmt.items):
            if item.alias:
                cols.append(item.alias)
            elif isinstance(item.expr, IdentifierExpr):
                cols.append(item.expr.name)
            else:
                cols.append(f"col_{idx}")
        return cols
