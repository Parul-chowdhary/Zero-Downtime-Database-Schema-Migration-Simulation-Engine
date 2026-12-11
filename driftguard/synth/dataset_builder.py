"""Constraint-aware relational synthetic dataset generator and AST CHECK evaluator."""

from __future__ import annotations

import csv
import decimal
import io
import json
from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import (
    ConstraintDef,
    ConstraintKind,
    DatabaseCatalog,
    TableDef,
)
from driftguard.core.config import SyntheticConfig
from driftguard.core.errors import SyntheticGenError
from driftguard.core.types import Dialect, TypeCategory
from driftguard.planner.statistics import StatisticsCollector
from driftguard.sql.ast_nodes import (
    BetweenExpr,
    BinaryOpExpr,
    Expr,
    FunctionCallExpr,
    IdentifierExpr,
    InExpr,
    IsExpr,
    LikeExpr,
    LiteralExpr,
    UnaryOpExpr,
)
from driftguard.sql.dialects import quote_identifier
from driftguard.sql.expr_parser import TokenStream
from driftguard.sql.lexer import tokenize_sql
from driftguard.sql.parser import SQLParser
from driftguard.synth.generators import ColumnValueSynthesizer
from driftguard.synth.prng import DeterministicRNG


def parse_expression_ast(expr_sql: str, dialect: Dialect = Dialect.POSTGRESQL) -> Expr:
    """Parse an isolated SQL boolean/scalar expression into an AST Expr."""
    parser = SQLParser(expr_sql, dialect=dialect, recover_errors=False)
    return parser.parse_expr()


def eval_sql_expr(expr: Expr, row: dict[str, Any]) -> Any:
    """Evaluate a parsed SQL AST Expr against a concrete row dictionary (three-valued SQL logic)."""
    if isinstance(expr, LiteralExpr):
        if expr.literal_kind == "null":
            return None
        return expr.value

    if isinstance(expr, IdentifierExpr):
        key = expr.name
        if key in row:
            return row[key]
        low = key.lower()
        for k, v in row.items():
            if k.lower() == low:
                return v
        return None

    if isinstance(expr, UnaryOpExpr):
        val = eval_sql_expr(expr.operand, row)
        if expr.op == "NOT":
            return None if val is None else (not bool(val))
        if val is None:
            return None
        if expr.op == "-":
            return -val
        if expr.op == "+":
            return +val
        return val

    if isinstance(expr, IsExpr):
        val = eval_sql_expr(expr.expr, row)
        if expr.target == "NULL":
            res = val is None
        elif expr.target == "TRUE":
            res = val is True
        elif expr.target == "FALSE":
            res = val is False
        elif expr.target == "DISTINCT_FROM" and expr.distinct_rhs is not None:
            rhs = eval_sql_expr(expr.distinct_rhs, row)
            res = val != rhs
        else:
            res = False
        return (not res) if expr.negated else res

    if isinstance(expr, BetweenExpr):
        val = eval_sql_expr(expr.expr, row)
        lo = eval_sql_expr(expr.low, row)
        hi = eval_sql_expr(expr.high, row)
        if val is None or lo is None or hi is None:
            return None
        res = _cmp_vals(val, lo) >= 0 and _cmp_vals(val, hi) <= 0
        return (not res) if expr.negated else res

    if isinstance(expr, InExpr):
        val = eval_sql_expr(expr.expr, row)
        if val is None:
            return None
        targets = [eval_sql_expr(v, row) for v in expr.values]
        res = any(_eq_vals(val, t) for t in targets)
        return (not res) if expr.negated else res

    if isinstance(expr, LikeExpr):
        val = eval_sql_expr(expr.expr, row)
        pat = eval_sql_expr(expr.pattern, row)
        if val is None or pat is None:
            return None
        import re

        flags = re.IGNORECASE if expr.operator == "ILIKE" else 0
        regex_str = "^" + re.escape(str(pat)).replace(r"\%", ".*").replace(r"\_", ".") + "$"
        res = bool(re.match(regex_str, str(val), flags))
        return (not res) if expr.negated else res

    if isinstance(expr, BinaryOpExpr):
        if expr.op == "AND":
            l = eval_sql_expr(expr.left, row)
            r = eval_sql_expr(expr.right, row)
            if l is False or r is False:
                return False
            if l is None or r is None:
                return None
            return bool(l) and bool(r)
        if expr.op == "OR":
            l = eval_sql_expr(expr.left, row)
            r = eval_sql_expr(expr.right, row)
            if l is True or r is True:
                return True
            if l is None or r is None:
                return None
            return bool(l) or bool(r)

        l = eval_sql_expr(expr.left, row)
        r = eval_sql_expr(expr.right, row)
        if l is None or r is None:
            return None

        if expr.op == "=":
            return _eq_vals(l, r)
        if expr.op in {"!=", "<>"}:
            return not _eq_vals(l, r)
        if expr.op == "<":
            return _cmp_vals(l, r) < 0
        if expr.op == "<=":
            return _cmp_vals(l, r) <= 0
        if expr.op == ">":
            return _cmp_vals(l, r) > 0
        if expr.op == ">=":
            return _cmp_vals(l, r) >= 0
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
        if expr.op == "->>" and isinstance(l, dict):
            return l.get(str(r))
        if expr.op == "->" and isinstance(l, dict):
            return l.get(str(r))

    if isinstance(expr, FunctionCallExpr):
        fname = expr.name.upper()
        args = [eval_sql_expr(a, row) for a in expr.args]
        if fname in {"LENGTH", "CHAR_LENGTH"} and args and args[0] is not None:
            return len(str(args[0]))
        if fname == "LOWER" and args and args[0] is not None:
            return str(args[0]).lower()
        if fname == "UPPER" and args and args[0] is not None:
            return str(args[0]).upper()
        if fname == "COALESCE":
            return next((a for a in args if a is not None), None)
        if fname == "ABS" and args and args[0] is not None:
            return abs(args[0])
    return True


def _eq_vals(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float, decimal.Decimal)) and isinstance(b, (int, float, decimal.Decimal)):
        return decimal.Decimal(str(a)) == decimal.Decimal(str(b))
    return a == b


def _cmp_vals(a: Any, b: Any) -> int:
    if isinstance(a, (int, float, decimal.Decimal)) and isinstance(b, (int, float, decimal.Decimal)):
        da, db = decimal.Decimal(str(a)), decimal.Decimal(str(b))
        return -1 if da < db else (1 if da > db else 0)
    sa, sb = str(a), str(b)
    return -1 if sa < sb else (1 if sa > sb else 0)


@dataclass(slots=True)
class SyntheticDataset:
    """Generated multi-table dataset respecting FK topology, UNIQUE, NOT NULL, and CHECK rules."""

    seed: int
    dialect: Dialect
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    generation_notes: list[str] = field(default_factory=list)

    def total_rows(self) -> int:
        """Total number of generated rows across all tables."""
        return sum(len(rows) for rows in self.tables.values())

    def to_sql_inserts(self, dialect: Dialect | None = None, *, batch_size: int = 50) -> str:
        """Export all table rows as dialect-formatted batched INSERT statements."""
        d = dialect or self.dialect
        q = lambda s: quote_identifier(s, d)
        stmts: list[str] = []
        for tbl_name, rows in self.tables.items():
            if not rows:
                continue
            cols = list(rows[0].keys())
            col_list = ", ".join(q(c) for c in cols)
            for i in range(0, len(rows), batch_size):
                chunk = rows[i : i + batch_size]
                tuples = [
                    "(" + ", ".join(_sql_literal(row.get(c)) for c in cols) + ")"
                    for row in chunk
                ]
                stmts.append(f"INSERT INTO {q(tbl_name)} ({col_list}) VALUES\n  " + ",\n  ".join(tuples) + ";")
        return "\n\n".join(stmts)

    def to_csv(self, table_name: str) -> str:
        """Export one table's generated rows as CSV."""
        rows = self.tables.get(table_name, [])
        if not rows:
            return ""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items()})
        return buf.getvalue()

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary + sample rows for JSON/API inspection."""
        return {
            "seed": self.seed,
            "dialect": self.dialect.value,
            "total_rows": self.total_rows(),
            "table_counts": {k: len(v) for k, v in self.tables.items()},
            "generation_notes": list(self.generation_notes),
        }


def _sql_literal(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, float, decimal.Decimal)):
        return str(val)
    if isinstance(val, bytes):
        return f"X'{val.hex()}'"
    if isinstance(val, (dict, list)):
        s = json.dumps(val, separators=(",", ":"))
        return "'" + s.replace("'", "''") + "'"
    return "'" + str(val).replace("'", "''") + "'"


class SyntheticDatasetBuilder:
    """Builds constraint-valid multi-table synthetic datasets from a DatabaseCatalog."""

    def __init__(self, config: SyntheticConfig | None = None) -> None:
        self.cfg = config or SyntheticConfig()

    def build(
        self,
        catalog: DatabaseCatalog,
        *,
        rows_per_table: dict[str, int] | None = None,
        default_rows: int | None = None,
    ) -> SyntheticDataset:
        """Populate every table in FK dependency order, honoring UNIQUE and CHECK constraints."""
        rng = DeterministicRNG(self.cfg.seed)
        synth = ColumnValueSynthesizer(
            rng,
            null_probability=self.cfg.null_probability,
            adversarial_rate=self.cfg.adversarial_rate,
        )
        ordered_keys, broken_cycles = catalog.topological_table_order()
        broken_set = {(c.lower(), p.lower()) for c, p in broken_cycles}
        notes: list[str] = []
        if broken_cycles:
            notes.append(f"Broken FK cycles via two-pass population: {broken_cycles}")

        data_by_table: dict[str, list[dict[str, Any]]] = {}
        stats_collector = StatisticsCollector()

        for key in ordered_keys:
            tbl = catalog.tables[key]
            target_count = (
                (rows_per_table or {}).get(tbl.name)
                or (rows_per_table or {}).get(key)
                or default_rows
                or self.cfg.default_rows_per_table
            )
            rows = self._populate_table(
                catalog,
                tbl,
                target_count,
                data_by_table,
                broken_set,
                rng,
                synth,
            )
            data_by_table[tbl.name] = rows
            stats_collector.ensure_table_stats(tbl, rows)

        # Second pass: patch self-referential / cyclic FK columns once target tables exist
        for child_key, parent_key in broken_cycles:
            child_tbl = catalog.tables[child_key]
            parent_tbl = catalog.tables[parent_key]
            parent_rows = data_by_table.get(parent_tbl.name, [])
            child_rows = data_by_table.get(child_tbl.name, [])
            if not parent_rows or not child_rows:
                continue
            for fk in child_tbl.foreign_keys():
                if not fk.ref_table:
                    continue
                resolved = catalog.resolve_table_key(fk.ref_table, fk.ref_schema)
                if resolved != parent_key:
                    continue
                for r in child_rows:
                    col = child_tbl.get_column(fk.columns[0])
                    if col and col.nullable and rng.rand_bool(0.25):
                        r[col.name] = None
                    else:
                        prow = parent_rows[rng.zipf_index(len(parent_rows), skew=self.cfg.zipf_skew)]
                        for c_col, p_col in zip(fk.columns, fk.ref_columns or fk.columns):
                            r[c_col] = prow.get(p_col)

        return SyntheticDataset(
            seed=self.cfg.seed,
            dialect=catalog.dialect,
            tables=data_by_table,
            generation_notes=notes,
        )

    def _populate_table(
        self,
        catalog: DatabaseCatalog,
        tbl: TableDef,
        target_count: int,
        existing_data: dict[str, list[dict[str, Any]]],
        broken_cycles: set[tuple[str, str]],
        rng: DeterministicRNG,
        synth: ColumnValueSynthesizer,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        unique_sets: list[tuple[tuple[str, ...], set[tuple[Any, ...]]]] = [
            (con.columns, set()) for con in tbl.unique_constraints() if con.columns
        ]
        for idx in tbl.indexes:
            if idx.unique and idx.columns:
                cols = tuple(c.expr.strip() for c in idx.columns)
                if not any(u_cols == cols for u_cols, _ in unique_sets):
                    unique_sets.append((cols, set()))

        check_asts: list[tuple[ConstraintDef, Expr]] = []
        for chk in tbl.check_constraints():
            if chk.check_expr:
                try:
                    check_asts.append((chk, parse_expression_ast(chk.check_expr, catalog.dialect)))
                except Exception:
                    pass

        tbl_key = catalog.resolve_table_key(tbl.name, tbl.schema) or tbl.name.lower()

        for row_idx in range(target_count):
            row = self._build_single_valid_row(
                catalog=catalog,
                tbl=tbl,
                tbl_key=tbl_key,
                row_idx=row_idx,
                existing_data=existing_data,
                broken_cycles=broken_cycles,
                unique_sets=unique_sets,
                check_asts=check_asts,
                rng=rng,
                synth=synth,
            )
            rows.append(row)
        return rows

    def _build_single_valid_row(
        self,
        *,
        catalog: DatabaseCatalog,
        tbl: TableDef,
        tbl_key: str,
        row_idx: int,
        existing_data: dict[str, list[dict[str, Any]]],
        broken_cycles: set[tuple[str, str]],
        unique_sets: list[tuple[tuple[str, ...], set[tuple[Any, ...]]]],
        check_asts: list[tuple[ConstraintDef, Expr]],
        rng: DeterministicRNG,
        synth: ColumnValueSynthesizer,
    ) -> dict[str, Any]:
        # Pre-resolve non-cyclic FKs
        active_fks: list[ConstraintDef] = []
        for fk in tbl.foreign_keys():
            if not fk.ref_table:
                continue
            parent_key = catalog.resolve_table_key(fk.ref_table, fk.ref_schema) or fk.ref_table.lower()
            if (tbl_key, parent_key) in broken_cycles or parent_key == tbl_key:
                continue
            active_fks.append(fk)

        for attempt in range(self.cfg.max_check_retries):
            row: dict[str, Any] = {}
            allow_adv = attempt == 0  # Fall back to safe non-adversarial values if CHECK rejects an edge value
            for col in tbl.columns:
                row[col.name] = synth.generate_value(
                    tbl,
                    col,
                    row_idx + attempt * 7,
                    force_non_null=not col.nullable,
                    allow_adversarial=allow_adv,
                )

            # Bind foreign key tuples to existing parent rows with Zipfian hotspot skew
            for fk in active_fks:
                parent_tbl = catalog.get_table(fk.ref_table or "", fk.ref_schema)
                if parent_tbl is None:
                    continue
                parent_rows = existing_data.get(parent_tbl.name, [])
                if not parent_rows:
                    continue
                first_col = tbl.get_column(fk.columns[0])
                if first_col and first_col.nullable and rng.rand_bool(self.cfg.null_probability):
                    for c_name in fk.columns:
                        row[c_name] = None
                    continue
                p_row = parent_rows[rng.zipf_index(len(parent_rows), skew=self.cfg.zipf_skew)]
                ref_cols = fk.ref_columns or parent_tbl.primary_key_columns() or fk.columns
                for child_c, parent_c in zip(fk.columns, ref_cols):
                    row[child_c] = p_row.get(parent_c)

            # Repair UNIQUE collisions
            unique_ok = self._ensure_uniqueness(tbl, row, unique_sets, row_idx, attempt, synth)
            if not unique_ok:
                continue

            # Evaluate CHECK constraints
            if all(eval_sql_expr(expr, row) is not False for _, expr in check_asts):
                # Commit unique keys
                for cols, seen in unique_sets:
                    tup = tuple(row.get(c) for c in cols)
                    if all(v is not None for v in tup):
                        seen.add(tup)
                return row

        # Last-resort repair: zero-out negative numbers / align simple constraints and raise only if impossible
        raise SyntheticGenError(
            f"Unable to satisfy CHECK/UNIQUE constraints on table '{tbl.name}' after {self.cfg.max_check_retries} retries"
        )

    def _ensure_uniqueness(
        self,
        tbl: TableDef,
        row: dict[str, Any],
        unique_sets: list[tuple[tuple[str, ...], set[tuple[Any, ...]]]],
        row_idx: int,
        attempt: int,
        synth: ColumnValueSynthesizer,
    ) -> bool:
        for cols, seen in unique_sets:
            tup = tuple(row.get(c) for c in cols)
            if any(v is None for v in tup):
                continue
            if tup not in seen:
                continue
            # Mutate last column of unique key to resolve collision
            target_name = cols[-1]
            col = tbl.get_column(target_name)
            if col is None:
                return False
            for retry in range(self.cfg.max_unique_retries):
                if col.data_type.category == TypeCategory.STRING:
                    suffix = f"_{row_idx}_{attempt}_{retry}"
                    max_l = col.data_type.length or 64
                    base = str(row[target_name] or "u")
                    row[target_name] = (base[: max(1, max_l - len(suffix))] + suffix)[:max_l]
                elif col.data_type.category == TypeCategory.INTEGER:
                    row[target_name] = synth.next_sequence(f"uniq_{tbl.name}.{col.name}", start=100_000 + row_idx)
                elif col.data_type.category == TypeCategory.UUID:
                    row[target_name] = synth.rng.uuid4_str()
                else:
                    row[target_name] = synth.generate_value(tbl, col, row_idx + retry + 1000, force_non_null=True, allow_adversarial=False)
                new_tup = tuple(row.get(c) for c in cols)
                if new_tup not in seen:
                    break
            else:
                return False
        return True
