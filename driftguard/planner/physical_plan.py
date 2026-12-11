"""Cost-based physical query execution planner, EXPLAIN formatter, index advisor, and regression detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from driftguard.core.catalog import DatabaseCatalog, IndexDef, TableDef
from driftguard.core.config import EngineConfig, PlannerConfig
from driftguard.core.errors import Severity
from driftguard.core.types import Dialect
from driftguard.planner.cost_model import CostModel, PlanCost
from driftguard.planner.logical_plan import (
    LogicalAggregate,
    LogicalDistinct,
    LogicalFilter,
    LogicalJoin,
    LogicalLimit,
    LogicalModify,
    LogicalOp,
    LogicalPlanBuilder,
    LogicalProject,
    LogicalScan,
    LogicalSetOp,
    LogicalSort,
    LogicalWindow,
)
from driftguard.planner.statistics import (
    SelectivityEstimator,
    ensure_catalog_stats,
    extract_referenced_columns,
)
from driftguard.sql.ast_nodes import (
    BetweenExpr,
    BinaryOpExpr,
    Expr,
    IdentifierExpr,
    InExpr,
    IsExpr,
    LikeExpr,
    LiteralExpr,
    OrderByItem,
    SelectItem,
    Statement,
)
from driftguard.sql.parser import parse_sql
from driftguard.sql.printer import format_sql


@dataclass(slots=True)
class PhysicalOp:
    """Base node in a costed physical query execution plan."""

    cost: PlanCost = field(default_factory=lambda: PlanCost(0.0, 1.0, 1.0, 32))

    @property
    def op_name(self) -> str:
        """Physical operator name for EXPLAIN."""
        return type(self).__name__.removesuffix("Op")

    def children(self) -> Iterator[PhysicalOp]:
        """Yield child physical operators."""
        return iter(())

    def walk(self) -> Iterator[PhysicalOp]:
        """Pre-order traversal of physical plan subtree."""
        yield self
        for ch in self.children():
            yield from ch.walk()

    def _detail(self) -> str:
        return ""

    def explain(self, indent: int = 0) -> str:
        """Render PostgreSQL-style EXPLAIN plan with costs, rows, width, and I/O."""
        pad = "  " * indent
        prefix = f"{pad}-> " if indent > 0 else ""
        det = self._detail()
        det_str = f" {det}" if det else ""
        line = (
            f"{prefix}{self.op_name}{det_str}  "
            f"(cost={self.cost.startup_cost:.2f}..{self.cost.total_cost:.2f} "
            f"rows={max(1, round(self.cost.estimated_rows))} width={self.cost.row_width_bytes})"
        )
        lines = [line]
        for ch in self.children():
            lines.append(ch.explain(indent + 1))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize physical operator tree to JSON dictionary."""
        return {
            "op": self.op_name,
            "detail": self._detail(),
            "cost": self.cost.to_dict(),
            "children": [c.to_dict() for c in self.children()],
        }


@dataclass(slots=True)
class SeqScanOp(PhysicalOp):
    """Sequential heap scan operator."""

    table_name: str = ""
    alias: str = ""
    predicates: list[Expr] = field(default_factory=list)

    def _detail(self) -> str:
        fstr = (
            f" [Filter: {' AND '.join(format_sql(p, pretty=False) for p in self.predicates)}]"
            if self.predicates
            else ""
        )
        return f"on {self.table_name} ({self.alias}){fstr}"


@dataclass(slots=True)
class IndexScanOp(PhysicalOp):
    """B-tree/Hash index scan or covering index-only scan."""

    table_name: str = ""
    alias: str = ""
    index_name: str = ""
    index_only: bool = False
    key_conds: list[Expr] = field(default_factory=list)
    residual_preds: list[Expr] = field(default_factory=list)

    @property
    def op_name(self) -> str:
        return "IndexOnlyScan" if self.index_only else "IndexScan"

    def _detail(self) -> str:
        cond = f" [Cond: {' AND '.join(format_sql(c, pretty=False) for c in self.key_conds)}]" if self.key_conds else ""
        res = (
            f" [Filter: {' AND '.join(format_sql(r, pretty=False) for r in self.residual_preds)}]"
            if self.residual_preds
            else ""
        )
        return f"using {self.index_name} on {self.table_name}{cond}{res}"


@dataclass(slots=True)
class BitmapIndexScanOp(PhysicalOp):
    """Bitmap union/intersection over multiple index scans followed by heap recheck."""

    table_name: str = ""
    index_names: list[str] = field(default_factory=list)
    predicates: list[Expr] = field(default_factory=list)

    def _detail(self) -> str:
        return f"on {self.table_name} using [{', '.join(self.index_names)}]"


@dataclass(slots=True)
class FilterOp(PhysicalOp):
    """Standalone post-filter operator."""

    child: PhysicalOp = field(default_factory=PhysicalOp)
    predicate: Expr | None = None

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child

    def _detail(self) -> str:
        return f"({format_sql(self.predicate, pretty=False)})" if self.predicate else ""


@dataclass(slots=True)
class ProjectOp(PhysicalOp):
    """Projection evaluation."""

    child: PhysicalOp = field(default_factory=PhysicalOp)
    items: list[SelectItem] = field(default_factory=list)

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child

    def _detail(self) -> str:
        return f"({len(self.items)} expressions)"


@dataclass(slots=True)
class NestedLoopJoinOp(PhysicalOp):
    """Nested-loop join (outer drives inner)."""

    left: PhysicalOp = field(default_factory=PhysicalOp)
    right: PhysicalOp = field(default_factory=PhysicalOp)
    join_type: str = "INNER"
    on_expr: Expr | None = None

    def children(self) -> Iterator[PhysicalOp]:
        yield self.left
        yield self.right

    def _detail(self) -> str:
        return f"[{self.join_type}]" + (f" ({format_sql(self.on_expr, pretty=False)})" if self.on_expr else "")


@dataclass(slots=True)
class HashJoinOp(PhysicalOp):
    """In-memory or Grace hash join (right/build hashed, left/probe streamed)."""

    left: PhysicalOp = field(default_factory=PhysicalOp)
    right: PhysicalOp = field(default_factory=PhysicalOp)
    join_type: str = "INNER"
    hash_cond: Expr | None = None

    def children(self) -> Iterator[PhysicalOp]:
        yield self.left
        yield self.right

    def _detail(self) -> str:
        return f"[{self.join_type}]" + (f" (Hash Cond: {format_sql(self.hash_cond, pretty=False)})" if self.hash_cond else "")


@dataclass(slots=True)
class MergeJoinOp(PhysicalOp):
    """Sort-merge join for pre-ordered or large sorted inputs."""

    left: PhysicalOp = field(default_factory=PhysicalOp)
    right: PhysicalOp = field(default_factory=PhysicalOp)
    join_type: str = "INNER"
    merge_cond: Expr | None = None

    def children(self) -> Iterator[PhysicalOp]:
        yield self.left
        yield self.right

    def _detail(self) -> str:
        return f"[{self.join_type}]" + (f" (Merge Cond: {format_sql(self.merge_cond, pretty=False)})" if self.merge_cond else "")


@dataclass(slots=True)
class HashAggregateOp(PhysicalOp):
    """Hash-based grouping and aggregation."""

    child: PhysicalOp = field(default_factory=PhysicalOp)
    group_keys: int = 0

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child

    def _detail(self) -> str:
        return f"(keys={self.group_keys})"


@dataclass(slots=True)
class ExternalSortOp(PhysicalOp):
    """Quicksort / external merge sort."""

    child: PhysicalOp = field(default_factory=PhysicalOp)
    order_by: list[OrderByItem] = field(default_factory=list)

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child

    def _detail(self) -> str:
        keys = ", ".join(format_sql(o.expr, pretty=False) + " " + o.direction for o in self.order_by)
        return f"(keys=[{keys}])"


@dataclass(slots=True)
class TopNHeapSortOp(PhysicalOp):
    """Bounded heap sort optimization when ORDER BY is paired with small LIMIT."""

    child: PhysicalOp = field(default_factory=PhysicalOp)
    top_n: int = 10
    order_by: list[OrderByItem] = field(default_factory=list)

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child

    def _detail(self) -> str:
        return f"(top_n={self.top_n})"


@dataclass(slots=True)
class LimitOp(PhysicalOp):
    """Tuple limit / offset operator."""

    child: PhysicalOp = field(default_factory=PhysicalOp)
    limit: int | None = None
    offset: int = 0

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child

    def _detail(self) -> str:
        return f"(limit={self.limit}, offset={self.offset})"


@dataclass(slots=True)
class DistinctOp(PhysicalOp):
    """Hash/Sort duplicate elimination."""

    child: PhysicalOp = field(default_factory=PhysicalOp)

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child


@dataclass(slots=True)
class WindowOp(PhysicalOp):
    """Window function partition/frame executor."""

    child: PhysicalOp = field(default_factory=PhysicalOp)
    func_count: int = 1

    def children(self) -> Iterator[PhysicalOp]:
        yield self.child


@dataclass(slots=True)
class SetOpExecOp(PhysicalOp):
    """UNION / INTERSECT / EXCEPT physical execution."""

    left: PhysicalOp = field(default_factory=PhysicalOp)
    right: PhysicalOp = field(default_factory=PhysicalOp)
    op: str = "UNION"
    all_flag: bool = False

    def children(self) -> Iterator[PhysicalOp]:
        yield self.left
        yield self.right

    def _detail(self) -> str:
        return f"{self.op}{' ALL' if self.all_flag else ''}"


@dataclass(slots=True)
class ModifyTableOp(PhysicalOp):
    """Physical INSERT / UPDATE / DELETE sink."""

    table_name: str = ""
    operation: str = "INSERT"
    child: PhysicalOp | None = None

    def children(self) -> Iterator[PhysicalOp]:
        if self.child is not None:
            yield self.child

    def _detail(self) -> str:
        return f"[{self.operation}] on {self.table_name}"


@dataclass(slots=True)
class IndexRecommendation:
    """Actionable index recommendation from query workload analysis."""

    table_name: str
    columns: tuple[str, ...]
    reason: str
    estimated_speedup: float
    create_index_sql: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation."""
        return {
            "table_name": self.table_name,
            "columns": list(self.columns),
            "reason": self.reason,
            "estimated_speedup": round(self.estimated_speedup, 2),
            "create_index_sql": self.create_index_sql,
        }


@dataclass(slots=True)
class PlanRegressionFinding:
    """Detected query execution plan regression between baseline and migrated catalogs."""

    query_index: int
    query_preview: str
    severity: Severity
    baseline_cost: float
    migrated_cost: float
    cost_ratio: float
    baseline_scan_ops: list[str]
    migrated_scan_ops: list[str]
    reason: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize regression finding."""
        return {
            "query_index": self.query_index,
            "query_preview": self.query_preview,
            "severity": self.severity.value,
            "baseline_cost": round(self.baseline_cost, 2),
            "migrated_cost": round(self.migrated_cost, 2),
            "cost_ratio": round(self.cost_ratio, 2),
            "baseline_scan_ops": self.baseline_scan_ops,
            "migrated_scan_ops": self.migrated_scan_ops,
            "reason": self.reason,
            "remediation": self.remediation,
        }


@dataclass(slots=True)
class PlanRegressionReport:
    """Summary of query plan comparison before vs after migration."""

    queries_analyzed: int
    regressions: list[PlanRegressionFinding] = field(default_factory=list)
    recommendations: list[IndexRecommendation] = field(default_factory=list)

    @property
    def has_critical_regression(self) -> bool:
        """Return True if any query experiences a critical plan regression."""
        return any(r.severity.rank >= Severity.HIGH.rank for r in self.regressions)

    def to_dict(self) -> dict[str, Any]:
        """Serialize PlanRegressionReport."""
        return {
            "queries_analyzed": self.queries_analyzed,
            "has_critical_regression": self.has_critical_regression,
            "regressions": [r.to_dict() for r in self.regressions],
            "recommendations": [rec.to_dict() for rec in self.recommendations],
        }


class PhysicalPlanner:
    """Cost-based physical query optimizer selecting access paths, join algorithms, and TopN sorts."""

    def __init__(self, catalog: DatabaseCatalog, config: PlannerConfig | None = None) -> None:
        self.catalog = catalog
        self.cfg = config or PlannerConfig()
        self.cost_model = CostModel(self.cfg)
        self.selectivity = SelectivityEstimator()
        ensure_catalog_stats(self.catalog)

    def plan_sql(self, sql: str) -> PhysicalOp:
        """Parse a single SQL query and generate its lowest-cost physical execution plan."""
        parsed = parse_sql(sql, dialect=self.catalog.dialect, recover_errors=False)
        if not parsed.statements:
            return PhysicalOp()
        return self.plan_statement(parsed.statements[0])

    def plan_statement(self, stmt: Statement) -> PhysicalOp:
        """Lower AST statement to logical IR and optimize into a physical operator tree."""
        logical = LogicalPlanBuilder(self.catalog).build(stmt)
        return self._plan_node(logical)

    def _plan_node(self, op: LogicalOp, *, required_proj_cols: set[str] | None = None) -> PhysicalOp:
        if isinstance(op, LogicalScan):
            return self._choose_best_scan(op, required_proj_cols)

        if isinstance(op, LogicalFilter):
            child = self._plan_node(op.child, required_proj_cols=required_proj_cols)
            sel = self.selectivity.estimate_filter(op.predicate, None)
            c = PlanCost(
                startup_cost=child.cost.startup_cost,
                total_cost=child.cost.total_cost + child.cost.estimated_rows * self.cfg.cpu_operator_cost,
                estimated_rows=max(1.0, child.cost.estimated_rows * sel),
                row_width_bytes=child.cost.row_width_bytes,
                io_pages=child.cost.io_pages,
                cpu_ops=child.cost.cpu_ops + child.cost.estimated_rows,
            )
            return FilterOp(child=child, predicate=op.predicate, cost=c)

        if isinstance(op, LogicalProject):
            proj_cols = set()
            for item in op.items:
                for _, col_n in extract_referenced_columns(item.expr):
                    proj_cols.add(col_n)
            child = self._plan_node(op.child, required_proj_cols=proj_cols if proj_cols else None)
            width = max(8, min(child.cost.row_width_bytes, len(op.items) * 12)) if op.items else child.cost.row_width_bytes
            c = PlanCost(
                startup_cost=child.cost.startup_cost,
                total_cost=child.cost.total_cost + child.cost.estimated_rows * self.cfg.cpu_operator_cost * 0.25,
                estimated_rows=child.cost.estimated_rows,
                row_width_bytes=width,
                io_pages=child.cost.io_pages,
                cpu_ops=child.cost.cpu_ops,
            )
            return ProjectOp(child=child, items=op.items, cost=c)

        if isinstance(op, LogicalJoin):
            return self._choose_best_join(op)

        if isinstance(op, LogicalAggregate):
            child = self._plan_node(op.child)
            est_groups = 1.0 if not op.group_by else max(1.0, min(child.cost.estimated_rows, child.cost.estimated_rows * 0.2))
            c = self.cost_model.aggregate_cost(child.cost, est_groups, hash_agg=True)
            return HashAggregateOp(child=child, group_keys=len(op.group_by), cost=c)

        if isinstance(op, LogicalWindow):
            child = self._plan_node(op.child)
            sort_c = self.cost_model.sort_cost(child.cost)
            c = PlanCost(
                startup_cost=sort_c.total_cost,
                total_cost=sort_c.total_cost + child.cost.estimated_rows * self.cfg.cpu_operator_cost,
                estimated_rows=child.cost.estimated_rows,
                row_width_bytes=child.cost.row_width_bytes,
                io_pages=sort_c.io_pages,
                cpu_ops=sort_c.cpu_ops,
            )
            return WindowOp(child=child, func_count=len(op.window_funcs), cost=c)

        if isinstance(op, LogicalDistinct):
            child = self._plan_node(op.child)
            c = self.cost_model.aggregate_cost(child.cost, max(1.0, child.cost.estimated_rows * 0.6))
            return DistinctOp(child=child, cost=c)

        if isinstance(op, LogicalLimit):
            # Fuse Limit + Sort into TopNHeapSort when limit is small
            if isinstance(op.child, LogicalSort) and op.limit is not None:
                sort_child = self._plan_node(op.child.child)
                effective_n = op.limit + op.offset
                c = self.cost_model.sort_cost(sort_child.cost, top_n=effective_n)
                c = PlanCost(
                    startup_cost=c.startup_cost,
                    total_cost=c.total_cost,
                    estimated_rows=float(min(sort_child.cost.estimated_rows, op.limit)),
                    row_width_bytes=c.row_width_bytes,
                    io_pages=c.io_pages,
                    cpu_ops=c.cpu_ops,
                )
                return TopNHeapSortOp(child=sort_child, top_n=effective_n, order_by=op.child.order_by, cost=c)

            child = self._plan_node(op.child)
            frac = min(1.0, float((op.limit or 100) + op.offset) / max(1.0, child.cost.estimated_rows))
            # Pipelined operators (like SeqScan/IndexScan) scale linearly with LIMIT fraction
            total = child.cost.startup_cost + (child.cost.total_cost - child.cost.startup_cost) * frac
            est_rows = float(min(child.cost.estimated_rows, op.limit)) if op.limit is not None else child.cost.estimated_rows
            c = PlanCost(
                startup_cost=child.cost.startup_cost,
                total_cost=total,
                estimated_rows=max(1.0, est_rows),
                row_width_bytes=child.cost.row_width_bytes,
                io_pages=child.cost.io_pages * frac,
                cpu_ops=child.cost.cpu_ops * frac,
            )
            return LimitOp(child=child, limit=op.limit, offset=op.offset, cost=c)

        if isinstance(op, LogicalSort):
            child = self._plan_node(op.child)
            # Check if child is already ordered by leading index scan
            if isinstance(child, IndexScanOp) and self._sort_satisfied_by_index(op.order_by, child):
                return child
            c = self.cost_model.sort_cost(child.cost)
            return ExternalSortOp(child=child, order_by=op.order_by, cost=c)

        if isinstance(op, LogicalSetOp):
            l_p = self._plan_node(op.left)
            r_p = self._plan_node(op.right)
            c = PlanCost(
                startup_cost=0.0,
                total_cost=l_p.cost.total_cost + r_p.cost.total_cost,
                estimated_rows=l_p.cost.estimated_rows + r_p.cost.estimated_rows,
                row_width_bytes=max(l_p.cost.row_width_bytes, r_p.cost.row_width_bytes),
                io_pages=l_p.cost.io_pages + r_p.cost.io_pages,
            )
            return SetOpExecOp(left=l_p, right=r_p, op=op.op, all_flag=op.all_flag, cost=c)

        if isinstance(op, LogicalModify):
            child = self._plan_node(op.child) if op.child else None
            base_cost = child.cost if child else PlanCost(0.0, 1.0, op.estimated_rows, 64)
            idx_cnt = len(op.table_def.indexes) if op.table_def else 0
            write_penalty = base_cost.estimated_rows * (1 + idx_cnt) * self.cfg.cpu_index_tuple_cost
            c = PlanCost(
                startup_cost=base_cost.startup_cost,
                total_cost=base_cost.total_cost + write_penalty,
                estimated_rows=base_cost.estimated_rows,
                row_width_bytes=base_cost.row_width_bytes,
                io_pages=base_cost.io_pages + max(1.0, base_cost.estimated_rows * 0.05),
            )
            return ModifyTableOp(table_name=op.table_name, operation=op.operation, child=child, cost=c)

        return PhysicalOp()

    def _choose_best_scan(
        self,
        scan: LogicalScan,
        required_proj_cols: set[str] | None,
    ) -> PhysicalOp:
        tbl = scan.table_def
        preds = scan.predicates
        if tbl is None:
            c = self.cost_model.seq_scan_cost(None, 1.0, len(preds))
            return SeqScanOp(table_name=scan.table_name, alias=scan.alias, predicates=preds, cost=c)

        # Compute combined selectivity for sequential scan candidate
        combined_sel = 1.0
        for p in preds:
            combined_sel *= self.selectivity.estimate_filter(p, tbl, {scan.alias.lower(): tbl})
        combined_sel = max(0.0001, min(1.0, combined_sel))

        best: PhysicalOp = SeqScanOp(
            table_name=scan.table_name,
            alias=scan.alias,
            predicates=preds,
            cost=self.cost_model.seq_scan_cost(tbl, combined_sel, len(preds)),
        )

        if not preds:
            return best

        # Enumerate usable indexes (including implicit PK index!)
        candidates = self._candidate_indexes(tbl)
        used_indexes: list[tuple[IndexDef, float]] = []

        for idx in candidates:
            if not idx.valid:
                continue
            key_preds, residual = self._partition_predicates_for_index(idx, preds)
            if not key_preds:
                continue

            key_sel = 1.0
            for kp in key_preds:
                key_sel *= self.selectivity.estimate_filter(kp, tbl, {scan.alias.lower(): tbl})
            key_sel = max(0.0001, min(1.0, key_sel))
            used_indexes.append((idx, key_sel))

            # Check whether index covers all projected and residual columns (Index-Only Scan)
            index_cols_set = set(idx.column_names()) | {c.lower() for c in idx.include_columns}
            needed_cols: set[str] = set(required_proj_cols or set())
            for rp in residual:
                for _, cname in extract_referenced_columns(rp):
                    needed_cols.add(cname)
            index_only = bool(needed_cols) and needed_cols.issubset(index_cols_set)

            idx_cost = self.cost_model.index_scan_cost(
                tbl,
                idx,
                key_sel,
                index_only=index_only,
                residual_predicates=len(residual),
            )
            # Final output rows still obey full combined selectivity
            final_cost = PlanCost(
                startup_cost=idx_cost.startup_cost,
                total_cost=idx_cost.total_cost,
                estimated_rows=max(1.0, tbl.stats.row_count * combined_sel),
                row_width_bytes=idx_cost.row_width_bytes,
                io_pages=idx_cost.io_pages,
                cpu_ops=idx_cost.cpu_ops,
            )
            if final_cost.total_cost < best.cost.total_cost:
                best = IndexScanOp(
                    table_name=scan.table_name,
                    alias=scan.alias,
                    index_name=idx.name,
                    index_only=index_only,
                    key_conds=key_preds,
                    residual_preds=residual,
                    cost=final_cost,
                )

        # Consider BitmapIndexScan when 2+ indexes match distinct predicates
        if len(used_indexes) >= 2:
            bmp_sel = max(0.0001, combined_sel)
            bmp_cost = PlanCost(
                startup_cost=sum(self.cost_model.index_scan_cost(tbl, idx, s, index_only=True).total_cost for idx, s in used_indexes[:2]),
                total_cost=(
                    sum(self.cost_model.index_scan_cost(tbl, idx, s, index_only=True).total_cost for idx, s in used_indexes[:2])
                    + max(1.0, tbl.stats.estimate_pages() * bmp_sel) * self.cfg.random_page_cost * 0.7
                ),
                estimated_rows=max(1.0, tbl.stats.row_count * bmp_sel),
                row_width_bytes=tbl.stats.avg_row_bytes,
            )
            if bmp_cost.total_cost < best.cost.total_cost:
                best = BitmapIndexScanOp(
                    table_name=scan.table_name,
                    index_names=[idx.name for idx, _ in used_indexes[:2]],
                    predicates=preds,
                    cost=bmp_cost,
                )

        return best

    def _choose_best_join(self, join: LogicalJoin) -> PhysicalOp:
        left_p = self._plan_node(join.left)
        right_p = self._plan_node(join.right)
        left_tbls = self._collect_tables(join.left)
        right_tbls = self._collect_tables(join.right)
        join_sel = self.selectivity.estimate_join_selectivity(left_tbls, right_tbls, join.on_expr)

        candidates: list[PhysicalOp] = []

        # 1. Nested Loop Join
        nl_cost = self.cost_model.nested_loop_join_cost(left_p.cost, right_p.cost, join_sel)
        candidates.append(NestedLoopJoinOp(left=left_p, right=right_p, join_type=join.join_type, on_expr=join.on_expr, cost=nl_cost))
        if join.join_type == "INNER":
            nl_swap = self.cost_model.nested_loop_join_cost(right_p.cost, left_p.cost, join_sel)
            candidates.append(NestedLoopJoinOp(left=right_p, right=left_p, join_type="INNER", on_expr=join.on_expr, cost=nl_swap))

        # 2. Hash Join (valid when equi-join condition exists and not CROSS)
        if join.join_type != "CROSS" and self._is_equi_join(join.on_expr):
            # Build hash table on smaller input when INNER
            if join.join_type == "INNER" and left_p.cost.estimated_rows < right_p.cost.estimated_rows:
                build_p, probe_p = left_p, right_p
            else:
                build_p, probe_p = right_p, left_p
            hj_cost = self.cost_model.hash_join_cost(build_p.cost, probe_p.cost, join_sel)
            candidates.append(HashJoinOp(left=probe_p, right=build_p, join_type=join.join_type, hash_cond=join.on_expr, cost=hj_cost))

            # 3. Merge Join
            l_sorted = isinstance(left_p, (IndexScanOp, ExternalSortOp))
            r_sorted = isinstance(right_p, (IndexScanOp, ExternalSortOp))
            mj_cost = self.cost_model.merge_join_cost(
                left_p.cost,
                right_p.cost,
                join_sel,
                left_sorted=l_sorted,
                right_sorted=r_sorted,
            )
            candidates.append(MergeJoinOp(left=left_p, right=right_p, join_type=join.join_type, merge_cond=join.on_expr, cost=mj_cost))

        return min(candidates, key=lambda op: op.cost.total_cost)

    @staticmethod
    def _candidate_indexes(tbl: TableDef) -> list[IndexDef]:
        from driftguard.core.catalog import IndexColumn

        idxs = list(tbl.indexes)
        pk_cols = tbl.primary_key_columns()
        if pk_cols and not any(i.column_names() == tuple(c.lower() for c in pk_cols) for i in idxs):
            idxs.append(
                IndexDef(
                    name=f"{tbl.name}_pkey",
                    table_name=tbl.name,
                    columns=tuple(IndexColumn(expr=c) for c in pk_cols),
                    unique=True,
                )
            )
        return idxs

    @staticmethod
    def _partition_predicates_for_index(idx: IndexDef, preds: list[Expr]) -> tuple[list[Expr], list[Expr]]:
        if not idx.columns:
            return [], preds
        lead_col = idx.columns[0].expr.strip().lower()
        idx_cols = set(idx.column_names())
        key_preds: list[Expr] = []
        residual: list[Expr] = []
        has_leading = False

        for p in preds:
            col = PhysicalPlanner._extract_indexable_column(p)
            if col and col in idx_cols:
                if col == lead_col:
                    has_leading = True
                key_preds.append(p)
            else:
                residual.append(p)
        if not has_leading:
            return [], preds
        return key_preds, residual

    @staticmethod
    def _extract_indexable_column(expr: Expr) -> str | None:
        if isinstance(expr, BinaryOpExpr) and expr.op in {"=", "<", "<=", ">", ">="}:
            if isinstance(expr.left, IdentifierExpr) and isinstance(expr.right, LiteralExpr):
                return expr.left.name.lower()
            if isinstance(expr.right, IdentifierExpr) and isinstance(expr.left, LiteralExpr):
                return expr.right.name.lower()
        if isinstance(expr, BetweenExpr) and isinstance(expr.expr, IdentifierExpr):
            return expr.expr.name.lower()
        if isinstance(expr, InExpr) and not expr.negated and isinstance(expr.expr, IdentifierExpr):
            return expr.expr.name.lower()
        if isinstance(expr, IsExpr) and expr.target == "NULL" and not expr.negated and isinstance(expr.expr, IdentifierExpr):
            return expr.expr.name.lower()
        if (
            isinstance(expr, LikeExpr)
            and not expr.negated
            and isinstance(expr.expr, IdentifierExpr)
            and isinstance(expr.pattern, LiteralExpr)
            and isinstance(expr.pattern.value, str)
            and not expr.pattern.value.startswith("%")
        ):
            return expr.expr.name.lower()
        return None

    @staticmethod
    def _is_equi_join(expr: Expr | None) -> bool:
        if expr is None:
            return False
        for node in expr.walk():
            if isinstance(node, BinaryOpExpr) and node.op == "=":
                if isinstance(node.left, IdentifierExpr) and isinstance(node.right, IdentifierExpr):
                    return True
        return False

    @staticmethod
    def _collect_tables(op: LogicalOp) -> list[TableDef]:
        tbls: list[TableDef] = []
        if isinstance(op, LogicalScan) and op.table_def is not None:
            tbls.append(op.table_def)
        for ch in op.children():
            tbls.extend(PhysicalPlanner._collect_tables(ch))
        return tbls

    def _sort_satisfied_by_index(self, order_by: list[OrderByItem], scan: IndexScanOp) -> bool:
        tbl = self.catalog.get_table(scan.table_name)
        if tbl is None:
            return False
        idx = next((i for i in self._candidate_indexes(tbl) if i.name == scan.index_name), None)
        if idx is None or len(order_by) > len(idx.columns):
            return False
        for oitem, icol in zip(order_by, idx.columns):
            if not isinstance(oitem.expr, IdentifierExpr):
                return False
            if oitem.expr.name.lower() != icol.expr.strip().lower():
                return False
            if oitem.direction.upper() != icol.direction.upper():
                return False
        return True

    def recommend_indexes(self, queries: list[str]) -> list[IndexRecommendation]:
        """Analyze queries for expensive SeqScans and recommend missing B-tree indexes."""
        recs: list[IndexRecommendation] = []
        seen_keys: set[tuple[str, tuple[str, ...]]] = set()

        for sql in queries:
            try:
                plan = self.plan_sql(sql)
            except Exception:
                continue
            for node in plan.walk():
                if not isinstance(node, SeqScanOp) or not node.predicates:
                    continue
                tbl = self.catalog.get_table(node.table_name)
                if tbl is None or tbl.stats.row_count < 100:
                    continue
                cols: list[str] = []
                for p in node.predicates:
                    c = self._extract_indexable_column(p)
                    if c and c not in cols:
                        cols.append(c)
                if not cols:
                    continue
                key = (tbl.name.lower(), tuple(cols))
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                # Estimate speedup with hypothetical index
                hyp_idx_cost = self.cost_model.index_scan_cost(
                    tbl,
                    IndexDef(name="hyp_idx", table_name=tbl.name, columns=()),
                    selectivity=max(0.001, node.cost.estimated_rows / max(1, tbl.stats.row_count)),
                )
                speedup = node.cost.total_cost / max(0.1, hyp_idx_cost.total_cost)
                if speedup >= 2.0:
                    idx_name = f"idx_{tbl.name}_{'_'.join(cols)}"
                    conc = " CONCURRENTLY" if self.catalog.dialect == Dialect.POSTGRESQL else ""
                    recs.append(
                        IndexRecommendation(
                            table_name=tbl.name,
                            columns=tuple(cols),
                            reason=f"SeqScan on '{tbl.name}' (~{tbl.stats.row_count} rows) filtering on {cols}.",
                            estimated_speedup=speedup,
                            create_index_sql=f"CREATE INDEX{conc} {idx_name} ON {tbl.name} ({', '.join(cols)});",
                        )
                    )
        return recs


class QueryPlanComparator:
    """Detects execution plan regressions when migrating from v1_catalog to v2_catalog."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def compare(
        self,
        v1_catalog: DatabaseCatalog,
        v2_catalog: DatabaseCatalog,
        queries: list[str],
    ) -> PlanRegressionReport:
        """Plan each query on v1 and v2 catalogs and surface regressions and index advice."""
        p1 = PhysicalPlanner(v1_catalog, self.config.planner)
        p2 = PhysicalPlanner(v2_catalog, self.config.planner)
        regressions: list[PlanRegressionFinding] = []

        for idx, sql in enumerate(queries):
            preview = " ".join(sql.strip().split())[:80]
            try:
                plan1 = p1.plan_sql(sql)
                plan2 = p2.plan_sql(sql)
            except Exception:
                continue

            c1 = max(0.01, plan1.cost.total_cost)
            c2 = max(0.01, plan2.cost.total_cost)
            ratio = c2 / c1
            scans1 = [f"{n.op_name}({getattr(n, 'table_name', '')})" for n in plan1.walk() if isinstance(n, (SeqScanOp, IndexScanOp, BitmapIndexScanOp))]
            scans2 = [f"{n.op_name}({getattr(n, 'table_name', '')})" for n in plan2.walk() if isinstance(n, (SeqScanOp, IndexScanOp, BitmapIndexScanOp))]

            downgraded_scan = any("Index" in s for s in scans1) and any("SeqScan" in s for s in scans2)
            if ratio >= self.config.planner.regression_cost_ratio_warn or downgraded_scan:
                sev = (
                    Severity.CRITICAL
                    if ratio >= self.config.planner.regression_cost_ratio_critical or downgraded_scan
                    else Severity.MEDIUM
                )
                regressions.append(
                    PlanRegressionFinding(
                        query_index=idx,
                        query_preview=preview,
                        severity=sev,
                        baseline_cost=c1,
                        migrated_cost=c2,
                        cost_ratio=ratio,
                        baseline_scan_ops=scans1,
                        migrated_scan_ops=scans2,
                        reason=(
                            f"Execution plan regressed ({ratio:.1f}x cost increase): {scans1} -> {scans2}."
                        ),
                        remediation="Preserve or create an equivalent index concurrently before dropping/altering indexed columns.",
                    )
                )

        recs = p2.recommend_indexes(queries)
        return PlanRegressionReport(
            queries_analyzed=len(queries),
            regressions=regressions,
            recommendations=recs,
        )
