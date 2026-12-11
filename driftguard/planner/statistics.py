"""Catalog statistics collector and predicate/join selectivity estimator."""

from __future__ import annotations

import math
from typing import Any

from driftguard.core.catalog import ColumnDef, ColumnStats, DatabaseCatalog, TableDef
from driftguard.core.types import TypeCategory
from driftguard.sql.ast_nodes import (
    BetweenExpr,
    BinaryOpExpr,
    Expr,
    IdentifierExpr,
    InExpr,
    IsExpr,
    LikeExpr,
    LiteralExpr,
    UnaryOpExpr,
)


class StatisticsCollector:
    """Computes or synthesizes TableStats and ColumnStats from row samples or column metadata."""

    def ensure_table_stats(self, table: TableDef, rows: list[dict[str, Any]] | None = None) -> None:
        """Populate accurate TableStats and ColumnStats on TableDef."""
        if rows is not None:
            self._collect_from_rows(table, rows)
            return

        # Fill missing column stats heuristically from column definitions & row_count
        rc = max(1, table.stats.row_count)
        table.stats.avg_row_bytes = max(8, table.estimate_row_bytes())
        table.stats.page_count = table.stats.estimate_pages()
        for col in table.columns:
            if col.name not in table.stats.column_stats:
                table.stats.column_stats[col.name] = self._default_column_stats(table, col, rc)

    def _collect_from_rows(self, table: TableDef, rows: list[dict[str, Any]]) -> None:
        n = len(rows)
        table.stats.row_count = n
        table.stats.avg_row_bytes = max(8, table.estimate_row_bytes())
        table.stats.page_count = table.stats.estimate_pages()
        if n == 0:
            for col in table.columns:
                table.stats.column_stats[col.name] = ColumnStats(ndv=0.0, null_frac=0.0, avg_width=col.estimate_width_bytes())
            return

        for col in table.columns:
            vals = [r.get(col.name) for r in rows]
            nulls = sum(1 for v in vals if v is None)
            non_nulls = [v for v in vals if v is not None]
            null_frac = nulls / n

            freq: dict[str, tuple[Any, int]] = {}
            for v in non_nulls:
                k = repr(v)
                if k in freq:
                    freq[k] = (v, freq[k][1] + 1)
                else:
                    freq[k] = (v, 1)

            ndv = float(len(freq))
            sorted_freq = sorted(freq.values(), key=lambda p: p[1], reverse=True)
            mcv = [(v, count / n) for v, count in sorted_freq[:10] if count > 1]

            min_val = None
            max_val = None
            histogram: list[Any] = []
            comparable = [v for v in non_nulls if isinstance(v, (int, float, str))]
            if comparable:
                try:
                    ordered = sorted(comparable)
                    min_val = ordered[0]
                    max_val = ordered[-1]
                    buckets = min(10, len(ordered))
                    if buckets >= 2:
                        step = max(1, (len(ordered) - 1) // buckets)
                        histogram = [ordered[i] for i in range(0, len(ordered), step)][: buckets + 1]
                        if histogram[-1] != ordered[-1]:
                            histogram.append(ordered[-1])
                except TypeError:
                    pass

            avg_w = (
                int(sum(len(str(v)) for v in non_nulls[:200]) / max(1, min(200, len(non_nulls))))
                if non_nulls
                else col.estimate_width_bytes()
            )
            table.stats.column_stats[col.name] = ColumnStats(
                ndv=max(1.0, ndv) if non_nulls else 0.0,
                null_frac=null_frac,
                avg_width=max(1, avg_w),
                min_val=min_val,
                max_val=max_val,
                mcv=mcv,
                histogram_bounds=histogram,
            )

    @staticmethod
    def _default_column_stats(table: TableDef, col: ColumnDef, row_count: int) -> ColumnStats:
        is_unique = table.has_unique_index_on((col.name,))
        if is_unique:
            ndv = float(row_count)
        elif col.data_type.category == TypeCategory.BOOLEAN:
            ndv = 2.0
        elif col.data_type.category == TypeCategory.ENUM and col.data_type.enum_values:
            ndv = float(len(col.data_type.enum_values))
        else:
            ndv = float(min(row_count, max(10, int(math.sqrt(row_count) * 2))))

        return ColumnStats(
            ndv=ndv,
            null_frac=0.0 if not col.nullable else 0.05,
            avg_width=col.estimate_width_bytes(),
        )


class SelectivityEstimator:
    """Estimates predicate and join selectivity using histograms, MCVs, and NDV."""

    def estimate_filter(
        self,
        expr: Expr | None,
        table: TableDef | None,
        alias_map: dict[str, TableDef] | None = None,
    ) -> float:
        """Return estimated fraction of rows in [0.0001, 1.0] passing `expr`."""
        if expr is None:
            return 1.0
        sel = self._eval_selectivity(expr, table, alias_map or {})
        return max(0.0001, min(1.0, sel))

    def estimate_join_selectivity(
        self,
        left_tables: list[TableDef],
        right_tables: list[TableDef],
        on_expr: Expr | None,
    ) -> float:
        """Estimate join selectivity for equi-joins or general join predicates."""
        if on_expr is None:
            return 1.0
        if isinstance(on_expr, BinaryOpExpr):
            if on_expr.op == "AND":
                s1 = self.estimate_join_selectivity(left_tables, right_tables, on_expr.left)
                s2 = self.estimate_join_selectivity(left_tables, right_tables, on_expr.right)
                return max(0.00001, s1 * s2)
            if on_expr.op == "=" and isinstance(on_expr.left, IdentifierExpr) and isinstance(on_expr.right, IdentifierExpr):
                ndv_l = self._lookup_ndv_any(on_expr.left.name, left_tables + right_tables)
                ndv_r = self._lookup_ndv_any(on_expr.right.name, left_tables + right_tables)
                denom = max(ndv_l, ndv_r, 1.0)
                return max(0.00001, min(1.0, 1.0 / denom))
        all_tbls = left_tables + right_tables
        primary = all_tbls[0] if all_tbls else None
        alias_map = {t.name.lower(): t for t in all_tbls}
        return self.estimate_filter(on_expr, primary, alias_map)

    def _eval_selectivity(self, expr: Expr, table: TableDef | None, alias_map: dict[str, TableDef]) -> float:
        if isinstance(expr, LiteralExpr):
            if expr.literal_kind == "bool":
                return 1.0 if expr.value else 0.0
            if expr.literal_kind == "null":
                return 0.0
            return 1.0

        if isinstance(expr, UnaryOpExpr) and expr.op == "NOT":
            return max(0.0001, 1.0 - self._eval_selectivity(expr.operand, table, alias_map))

        if isinstance(expr, BinaryOpExpr):
            if expr.op == "AND":
                s1 = self._eval_selectivity(expr.left, table, alias_map)
                s2 = self._eval_selectivity(expr.right, table, alias_map)
                # Exponential selectivity backoff avoids severe under-estimation on correlated cols
                ordered = sorted([s1, s2])
                return ordered[0] * math.sqrt(ordered[1])
            if expr.op == "OR":
                s1 = self._eval_selectivity(expr.left, table, alias_map)
                s2 = self._eval_selectivity(expr.right, table, alias_map)
                return min(1.0, s1 + s2 - s1 * s2)
            return self._eval_comparison(expr, table, alias_map)

        if isinstance(expr, IsExpr):
            col_stats = self._resolve_col_stats(expr.expr, table, alias_map)
            nf = col_stats.null_frac if col_stats else 0.05
            if expr.target == "NULL":
                return (1.0 - nf) if expr.negated else max(0.001, nf)
            return 0.5

        if isinstance(expr, BetweenExpr):
            col_stats = self._resolve_col_stats(expr.expr, table, alias_map)
            frac = self._range_fraction(col_stats, expr.low, expr.high)
            return (1.0 - frac) if expr.negated else frac

        if isinstance(expr, InExpr):
            k = max(1, len(expr.values)) if expr.values else 10
            col_stats = self._resolve_col_stats(expr.expr, table, alias_map)
            ndv = col_stats.ndv if col_stats and col_stats.ndv > 0 else 100.0
            raw = min(0.8, k / ndv)
            return (1.0 - raw) if expr.negated else raw

        if isinstance(expr, LikeExpr):
            if isinstance(expr.pattern, LiteralExpr) and isinstance(expr.pattern.value, str):
                pat = expr.pattern.value
                if not pat.startswith("%") and not pat.startswith("_"):
                    sel = 0.05  # Anchored prefix LIKE can use B-tree range scan
                else:
                    sel = 0.25
            else:
                sel = 0.20
            return (1.0 - sel) if expr.negated else sel

        return 0.25

    def _eval_comparison(self, expr: BinaryOpExpr, table: TableDef | None, alias_map: dict[str, TableDef]) -> float:
        col_ident: IdentifierExpr | None = None
        lit: LiteralExpr | None = None
        if isinstance(expr.left, IdentifierExpr) and isinstance(expr.right, LiteralExpr):
            col_ident, lit = expr.left, expr.right
        elif isinstance(expr.right, IdentifierExpr) and isinstance(expr.left, LiteralExpr):
            col_ident, lit = expr.right, expr.left

        if col_ident is None:
            return 0.1 if expr.op == "=" else 0.33

        stats = self._resolve_col_stats(col_ident, table, alias_map)
        non_null = 1.0 - (stats.null_frac if stats else 0.05)

        if expr.op in {"=", "!=", "<>"}:
            if stats and lit is not None:
                for val, freq in stats.mcv:
                    if val == lit.value:
                        eq_sel = freq
                        return (non_null - eq_sel) if expr.op in {"!=", "<>"} else eq_sel
                ndv = max(1.0, stats.ndv)
                eq_sel = non_null / ndv
            else:
                eq_sel = 0.01
            return max(0.0001, non_null - eq_sel) if expr.op in {"!=", "<>"} else eq_sel

        if expr.op in {"<", "<=", ">", ">="}:
            if stats and lit is not None and stats.min_val is not None and stats.max_val is not None:
                frac = self._histogram_fraction(stats, lit.value, expr.op)
                return max(0.001, non_null * frac)
            return 0.33 * non_null

        return 0.25

    @staticmethod
    def _range_fraction(stats: ColumnStats | None, low: Expr, high: Expr) -> float:
        if (
            stats
            and isinstance(low, LiteralExpr)
            and isinstance(high, LiteralExpr)
            and isinstance(low.value, (int, float))
            and isinstance(high.value, (int, float))
            and isinstance(stats.min_val, (int, float))
            and isinstance(stats.max_val, (int, float))
            and stats.max_val > stats.min_val
        ):
            span = stats.max_val - stats.min_val
            lo = max(stats.min_val, min(stats.max_val, low.value))
            hi = max(stats.min_val, min(stats.max_val, high.value))
            if hi <= lo:
                return 0.005
            return max(0.005, min(1.0, (hi - lo) / span))
        return 0.15

    @staticmethod
    def _histogram_fraction(stats: ColumnStats, val: Any, op: str) -> float:
        if isinstance(val, (int, float)) and isinstance(stats.min_val, (int, float)) and isinstance(stats.max_val, (int, float)):
            span = stats.max_val - stats.min_val
            if span <= 0:
                return 0.5
            pos = max(0.0, min(1.0, (val - stats.min_val) / span))
            return pos if op in {"<", "<="} else (1.0 - pos)
        return 0.33

    @staticmethod
    def _resolve_col_stats(expr: Expr, default_table: TableDef | None, alias_map: dict[str, TableDef]) -> ColumnStats | None:
        if not isinstance(expr, IdentifierExpr):
            return None
        tbl = default_table
        if expr.qualifier and expr.qualifier.lower() in alias_map:
            tbl = alias_map[expr.qualifier.lower()]
        if tbl is None:
            return None
        col = tbl.get_column(expr.name)
        if col is None:
            return None
        return tbl.stats.column_stats.get(col.name)

    @staticmethod
    def _lookup_ndv_any(col_name: str, tables: list[TableDef]) -> float:
        for t in tables:
            col = t.get_column(col_name)
            if col and col.name in t.stats.column_stats:
                return max(1.0, t.stats.column_stats[col.name].ndv)
        return 100.0


def split_conjuncts(expr: Expr | None) -> list[Expr]:
    """Flatten top-level AND trees into a list of conjunctive predicates."""
    if expr is None:
        return []
    if isinstance(expr, BinaryOpExpr) and expr.op == "AND":
        return split_conjuncts(expr.left) + split_conjuncts(expr.right)
    return [expr]


def extract_referenced_columns(expr: Expr | None) -> set[tuple[str | None, str]]:
    """Return set of (qualifier, column_name) references inside an expression."""
    if expr is None:
        return set()
    refs: set[tuple[str | None, str]] = set()
    for node in expr.walk():
        if isinstance(node, IdentifierExpr):
            refs.add((node.qualifier.lower() if node.qualifier else None, node.name.lower()))
    return refs


def ensure_catalog_stats(catalog: DatabaseCatalog) -> None:
    """Ensure every table in the catalog has populated statistics."""
    collector = StatisticsCollector()
    for tbl in catalog.tables.values():
        collector.ensure_table_stats(tbl)
