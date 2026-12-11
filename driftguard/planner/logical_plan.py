"""Relational algebra logical plan IR, AST-to-logical builder, and rule-based optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from driftguard.core.catalog import DatabaseCatalog, TableDef
from driftguard.sql.ast_nodes import (
    BinaryOpExpr,
    DeleteStmt,
    Expr,
    FunctionCallExpr,
    InsertStmt,
    JoinTableRef,
    LiteralExpr,
    NamedTableRef,
    OrderByItem,
    SelectItem,
    SelectStmt,
    Statement,
    SubqueryTableRef,
    TableRef,
    UnaryOpExpr,
    UpdateStmt,
)
from driftguard.sql.printer import format_sql


@dataclass(slots=True)
class LogicalOp:
    """Base node in the relational algebra logical plan tree."""

    estimated_rows: float = 0.0

    @property
    def op_name(self) -> str:
        """Operator name for EXPLAIN output."""
        return type(self).__name__

    def children(self) -> Iterator[LogicalOp]:
        """Yield child LogicalOp nodes."""
        return iter(())

    def pretty(self, indent: int = 0) -> str:
        """Render indented relational algebra tree."""
        pad = "  " * indent
        lines = [f"{pad}{self._label()} (est_rows={self.estimated_rows:.1f})"]
        for ch in self.children():
            lines.append(ch.pretty(indent + 1))
        return "\n".join(lines)

    def _label(self) -> str:
        return self.op_name

    def to_dict(self) -> dict[str, Any]:
        """Serialize logical operator tree to dictionary."""
        return {
            "op": self.op_name,
            "label": self._label(),
            "estimated_rows": round(self.estimated_rows, 2),
            "children": [c.to_dict() for c in self.children()],
        }


@dataclass(slots=True)
class LogicalScan(LogicalOp):
    """Base table scan with optional pushed-down filter and column pruning."""

    table_name: str = ""
    alias: str = ""
    table_def: TableDef | None = None
    predicates: list[Expr] = field(default_factory=list)
    required_columns: list[str] = field(default_factory=list)

    def _label(self) -> str:
        preds = f" filter=[{len(self.predicates)}]" if self.predicates else ""
        return f"LogicalScan({self.table_name} AS {self.alias}{preds})"


@dataclass(slots=True)
class LogicalFilter(LogicalOp):
    """Relational selection sigma_p(child)."""

    child: LogicalOp = field(default_factory=LogicalOp)
    predicate: Expr = field(default_factory=lambda: LiteralExpr(value=True, literal_kind="bool"))

    def children(self) -> Iterator[LogicalOp]:
        yield self.child

    def _label(self) -> str:
        return f"LogicalFilter({format_sql(self.predicate, pretty=False)})"


@dataclass(slots=True)
class LogicalProject(LogicalOp):
    """Relational projection pi_items(child)."""

    child: LogicalOp = field(default_factory=LogicalOp)
    items: list[SelectItem] = field(default_factory=list)

    def children(self) -> Iterator[LogicalOp]:
        yield self.child

    def _label(self) -> str:
        return f"LogicalProject({len(self.items)} cols)"


@dataclass(slots=True)
class LogicalJoin(LogicalOp):
    """Relational join left |><| right."""

    left: LogicalOp = field(default_factory=LogicalOp)
    right: LogicalOp = field(default_factory=LogicalOp)
    join_type: str = "INNER"
    on_expr: Expr | None = None

    def children(self) -> Iterator[LogicalOp]:
        yield self.left
        yield self.right

    def _label(self) -> str:
        cond = f" ON {format_sql(self.on_expr, pretty=False)}" if self.on_expr else ""
        return f"LogicalJoin[{self.join_type}]{cond}"


@dataclass(slots=True)
class LogicalAggregate(LogicalOp):
    """Grouping and aggregation gamma_G,agg(child)."""

    child: LogicalOp = field(default_factory=LogicalOp)
    group_by: list[Expr] = field(default_factory=list)
    aggregates: list[FunctionCallExpr] = field(default_factory=list)
    having_expr: Expr | None = None

    def children(self) -> Iterator[LogicalOp]:
        yield self.child

    def _label(self) -> str:
        return f"LogicalAggregate(groups={len(self.group_by)}, aggs={len(self.aggregates)})"


@dataclass(slots=True)
class LogicalWindow(LogicalOp):
    """Window function evaluation over partitioned/ordered streams."""

    child: LogicalOp = field(default_factory=LogicalOp)
    window_funcs: list[FunctionCallExpr] = field(default_factory=list)

    def children(self) -> Iterator[LogicalOp]:
        yield self.child

    def _label(self) -> str:
        return f"LogicalWindow({len(self.window_funcs)} funcs)"


@dataclass(slots=True)
class LogicalDistinct(LogicalOp):
    """Duplicate elimination."""

    child: LogicalOp = field(default_factory=LogicalOp)
    distinct_on: list[Expr] = field(default_factory=list)

    def children(self) -> Iterator[LogicalOp]:
        yield self.child


@dataclass(slots=True)
class LogicalSort(LogicalOp):
    """Ordering operator tau_order(child)."""

    child: LogicalOp = field(default_factory=LogicalOp)
    order_by: list[OrderByItem] = field(default_factory=list)

    def children(self) -> Iterator[LogicalOp]:
        yield self.child

    def _label(self) -> str:
        return f"LogicalSort({len(self.order_by)} keys)"


@dataclass(slots=True)
class LogicalLimit(LogicalOp):
    """Limit / Offset operator."""

    child: LogicalOp = field(default_factory=LogicalOp)
    limit: int | None = None
    offset: int = 0

    def children(self) -> Iterator[LogicalOp]:
        yield self.child

    def _label(self) -> str:
        return f"LogicalLimit(limit={self.limit}, offset={self.offset})"


@dataclass(slots=True)
class LogicalSetOp(LogicalOp):
    """Set operation UNION / INTERSECT / EXCEPT."""

    left: LogicalOp = field(default_factory=LogicalOp)
    right: LogicalOp = field(default_factory=LogicalOp)
    op: str = "UNION"
    all_flag: bool = False

    def children(self) -> Iterator[LogicalOp]:
        yield self.left
        yield self.right


@dataclass(slots=True)
class LogicalModify(LogicalOp):
    """DML write operator (INSERT, UPDATE, DELETE)."""

    table_name: str = ""
    table_def: TableDef | None = None
    operation: str = "INSERT"
    child: LogicalOp | None = None

    def children(self) -> Iterator[LogicalOp]:
        if self.child is not None:
            yield self.child

    def _label(self) -> str:
        return f"LogicalModify[{self.operation}]({self.table_name})"


class LogicalPlanBuilder:
    """Translates parsed SQL AST statements into optimized relational algebra plans."""

    def __init__(self, catalog: DatabaseCatalog) -> None:
        self.catalog = catalog

    def build(self, stmt: Statement) -> LogicalOp:
        """Build and optimize a logical plan for SELECT/INSERT/UPDATE/DELETE."""
        if isinstance(stmt, SelectStmt):
            raw = self._build_select(stmt)
            return self._optimize(raw)
        if isinstance(stmt, InsertStmt):
            tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
            child = self._build_select(stmt.select_query) if stmt.select_query else None
            rows = child.estimated_rows if child else float(max(1, len(stmt.values_rows)))
            return LogicalModify(table_name=stmt.table.name, table_def=tbl, operation="INSERT", child=child, estimated_rows=rows)
        if isinstance(stmt, UpdateStmt):
            tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
            scan: LogicalOp = LogicalScan(
                table_name=stmt.table.name,
                alias=stmt.table.effective_alias,
                table_def=tbl,
                estimated_rows=float(tbl.stats.row_count if tbl else 1000),
            )
            if stmt.where_expr is not None:
                scan = LogicalFilter(child=scan, predicate=stmt.where_expr, estimated_rows=scan.estimated_rows * 0.2)
            scan = self._optimize(scan)
            return LogicalModify(table_name=stmt.table.name, table_def=tbl, operation="UPDATE", child=scan, estimated_rows=scan.estimated_rows)
        if isinstance(stmt, DeleteStmt):
            tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
            scan = LogicalScan(
                table_name=stmt.table.name,
                alias=stmt.table.effective_alias,
                table_def=tbl,
                estimated_rows=float(tbl.stats.row_count if tbl else 1000),
            )
            if stmt.where_expr is not None:
                scan = LogicalFilter(child=scan, predicate=stmt.where_expr, estimated_rows=scan.estimated_rows * 0.2)
            scan = self._optimize(scan)
            return LogicalModify(table_name=stmt.table.name, table_def=tbl, operation="DELETE", child=scan, estimated_rows=scan.estimated_rows)
        return LogicalOp(estimated_rows=1.0)

    def _build_select(self, stmt: SelectStmt) -> LogicalOp:
        if stmt.from_clause:
            plan = self._build_from_ref(stmt.from_clause[0])
            for extra_ref in stmt.from_clause[1:]:
                rhs = self._build_from_ref(extra_ref)
                plan = LogicalJoin(
                    left=plan,
                    right=rhs,
                    join_type="CROSS",
                    estimated_rows=plan.estimated_rows * rhs.estimated_rows,
                )
        else:
            plan = LogicalScan(table_name="<dual>", alias="dual", estimated_rows=1.0)

        if stmt.where_expr is not None:
            plan = LogicalFilter(child=plan, predicate=stmt.where_expr, estimated_rows=max(1.0, plan.estimated_rows * 0.25))

        agg_funcs = self._find_aggregates(stmt.items, stmt.having_expr)
        if stmt.group_by or agg_funcs:
            est_groups = 1.0 if not stmt.group_by else max(1.0, plan.estimated_rows * 0.15)
            plan = LogicalAggregate(
                child=plan,
                group_by=stmt.group_by,
                aggregates=agg_funcs,
                having_expr=stmt.having_expr,
                estimated_rows=est_groups,
            )

        win_funcs = self._find_windows(stmt.items)
        if win_funcs:
            plan = LogicalWindow(child=plan, window_funcs=win_funcs, estimated_rows=plan.estimated_rows)

        plan = LogicalProject(child=plan, items=stmt.items, estimated_rows=plan.estimated_rows)

        if stmt.distinct:
            plan = LogicalDistinct(child=plan, distinct_on=stmt.distinct_on, estimated_rows=max(1.0, plan.estimated_rows * 0.6))

        if stmt.set_op and stmt.set_right:
            rhs_plan = self._build_select(stmt.set_right)
            plan = LogicalSetOp(
                left=plan,
                right=rhs_plan,
                op=stmt.set_op,
                all_flag=stmt.set_all,
                estimated_rows=plan.estimated_rows + rhs_plan.estimated_rows,
            )

        if stmt.order_by:
            plan = LogicalSort(child=plan, order_by=stmt.order_by, estimated_rows=plan.estimated_rows)

        lim = self._extract_int_literal(stmt.limit_expr or stmt.top_count)
        off = self._extract_int_literal(stmt.offset_expr) or 0
        if lim is not None or off > 0:
            est = float(min(plan.estimated_rows, lim)) if lim is not None else max(1.0, plan.estimated_rows - off)
            plan = LogicalLimit(child=plan, limit=lim, offset=off, estimated_rows=est)

        return plan

    def _build_from_ref(self, ref: TableRef) -> LogicalOp:
        if isinstance(ref, NamedTableRef):
            tbl = self.catalog.get_table(ref.name, ref.schema)
            rows = float(tbl.stats.row_count if tbl else 1000)
            return LogicalScan(
                table_name=ref.name,
                alias=ref.effective_alias,
                table_def=tbl,
                estimated_rows=rows,
            )
        if isinstance(ref, SubqueryTableRef):
            return self._build_select(ref.query)
        if isinstance(ref, JoinTableRef):
            left = self._build_from_ref(ref.left)
            right = self._build_from_ref(ref.right)
            if ref.join_type == "CROSS":
                est = left.estimated_rows * right.estimated_rows
            elif ref.join_type in {"LEFT", "FULL"}:
                est = max(left.estimated_rows, (left.estimated_rows * right.estimated_rows) * 0.01)
            else:
                est = max(1.0, min(left.estimated_rows, right.estimated_rows))
            return LogicalJoin(
                left=left,
                right=right,
                join_type=ref.join_type,
                on_expr=ref.on_expr,
                estimated_rows=est,
            )
        return LogicalOp(estimated_rows=1.0)

    def _optimize(self, node: LogicalOp) -> LogicalOp:
        """Apply predicate pushdown and constant folding rules recursively."""
        if isinstance(node, LogicalFilter):
            folded = self._fold_constants(node.predicate)
            child = self._optimize(node.child)
            # Push filter down into LogicalScan
            if isinstance(child, LogicalScan):
                conjuncts = self._split_and(folded)
                child.predicates.extend(conjuncts)
                return child
            # Push filter predicates down through INNER JOIN to matching branch
            if isinstance(child, LogicalJoin) and child.join_type == "INNER":
                left_aliases = self._collect_aliases(child.left)
                right_aliases = self._collect_aliases(child.right)
                remaining: list[Expr] = []
                for pred in self._split_and(folded):
                    quals = self._pred_qualifiers(pred)
                    if quals and quals.issubset(left_aliases):
                        child.left = self._optimize(LogicalFilter(child=child.left, predicate=pred, estimated_rows=child.left.estimated_rows))
                    elif quals and quals.issubset(right_aliases):
                        child.right = self._optimize(LogicalFilter(child=child.right, predicate=pred, estimated_rows=child.right.estimated_rows))
                    else:
                        remaining.append(pred)
                if not remaining:
                    return child
                combined = remaining[0]
                for r in remaining[1:]:
                    combined = BinaryOpExpr(op="AND", left=combined, right=r)
                return LogicalFilter(child=child, predicate=combined, estimated_rows=node.estimated_rows)
            return LogicalFilter(child=child, predicate=folded, estimated_rows=node.estimated_rows)

        if isinstance(node, LogicalProject):
            node.child = self._optimize(node.child)
        elif isinstance(node, LogicalAggregate):
            node.child = self._optimize(node.child)
        elif isinstance(node, LogicalWindow):
            node.child = self._optimize(node.child)
        elif isinstance(node, LogicalDistinct):
            node.child = self._optimize(node.child)
        elif isinstance(node, LogicalSort):
            node.child = self._optimize(node.child)
        elif isinstance(node, LogicalLimit):
            node.child = self._optimize(node.child)
        elif isinstance(node, LogicalJoin):
            node.left = self._optimize(node.left)
            node.right = self._optimize(node.right)
        elif isinstance(node, LogicalSetOp):
            node.left = self._optimize(node.left)
            node.right = self._optimize(node.right)
        return node

    def _fold_constants(self, expr: Expr) -> Expr:
        if isinstance(expr, BinaryOpExpr):
            l = self._fold_constants(expr.left)
            r = self._fold_constants(expr.right)
            if isinstance(l, LiteralExpr) and isinstance(r, LiteralExpr):
                if isinstance(l.value, (int, float)) and isinstance(r.value, (int, float)):
                    if expr.op == "+":
                        return LiteralExpr(value=l.value + r.value, literal_kind=l.literal_kind)
                    if expr.op == "-":
                        return LiteralExpr(value=l.value - r.value, literal_kind=l.literal_kind)
                    if expr.op == "*":
                        return LiteralExpr(value=l.value * r.value, literal_kind=l.literal_kind)
            return BinaryOpExpr(op=expr.op, left=l, right=r, span=expr.span)
        if isinstance(expr, UnaryOpExpr):
            inner = self._fold_constants(expr.operand)
            if expr.op == "-" and isinstance(inner, LiteralExpr) and isinstance(inner.value, (int, float)):
                return LiteralExpr(value=-inner.value, literal_kind=inner.literal_kind)
            return UnaryOpExpr(op=expr.op, operand=inner, span=expr.span)
        return expr

    @staticmethod
    def _split_and(expr: Expr) -> list[Expr]:
        if isinstance(expr, BinaryOpExpr) and expr.op == "AND":
            return LogicalPlanBuilder._split_and(expr.left) + LogicalPlanBuilder._split_and(expr.right)
        return [expr]

    @staticmethod
    def _collect_aliases(op: LogicalOp) -> set[str]:
        aliases: set[str] = set()
        if isinstance(op, LogicalScan):
            aliases.add(op.alias.lower())
            aliases.add(op.table_name.lower())
        for ch in op.children():
            aliases.update(LogicalPlanBuilder._collect_aliases(ch))
        return aliases

    @staticmethod
    def _pred_qualifiers(expr: Expr) -> set[str]:
        from driftguard.sql.ast_nodes import IdentifierExpr

        quals: set[str] = set()
        for n in expr.walk():
            if isinstance(n, IdentifierExpr) and n.qualifier:
                quals.add(n.qualifier.lower())
        return quals

    @staticmethod
    def _find_aggregates(items: list[SelectItem], having: Expr | None) -> list[FunctionCallExpr]:
        agg_names = {"COUNT", "SUM", "AVG", "MIN", "MAX", "STRING_AGG", "ARRAY_AGG", "JSON_AGG"}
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
    def _find_windows(items: list[SelectItem]) -> list[FunctionCallExpr]:
        found: list[FunctionCallExpr] = []
        for item in items:
            for n in item.expr.walk():
                if isinstance(n, FunctionCallExpr) and n.over is not None:
                    found.append(n)
        return found

    @staticmethod
    def _extract_int_literal(expr: Expr | None) -> int | None:
        if isinstance(expr, LiteralExpr) and isinstance(expr.value, int):
            return expr.value
        return None
