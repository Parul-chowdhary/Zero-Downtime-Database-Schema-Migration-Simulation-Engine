"""CPU, I/O, buffer-cache, and memory-spill cost model for physical query plans."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from driftguard.core.catalog import IndexDef, TableDef
from driftguard.core.config import PlannerConfig


@dataclass(frozen=True, slots=True)
class PlanCost:
    """Detailed resource cost estimate attached to each physical operator."""

    startup_cost: float
    total_cost: float
    estimated_rows: float
    row_width_bytes: int
    io_pages: float = 0.0
    cpu_ops: float = 0.0
    memory_kb: float = 0.0
    spill_pages: float = 0.0

    def estimated_latency_ms(self, ssd_iops: int = 5000) -> float:
        """Convert abstract optimizer cost units into approximate wall-clock ms."""
        io_ms = (self.io_pages + self.spill_pages * 2.0) * (1000.0 / max(100, ssd_iops))
        cpu_ms = self.cpu_ops * 0.0005
        return max(0.05, io_ms + cpu_ms)

    def to_dict(self) -> dict[str, Any]:
        """Serialize PlanCost to JSON dictionary."""
        return {
            "startup_cost": round(self.startup_cost, 2),
            "total_cost": round(self.total_cost, 2),
            "estimated_rows": round(self.estimated_rows, 2),
            "row_width_bytes": self.row_width_bytes,
            "io_pages": round(self.io_pages, 2),
            "memory_kb": round(self.memory_kb, 2),
            "spill_pages": round(self.spill_pages, 2),
        }


class CostModel:
    """Calibrated relational optimizer cost equations."""

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self.cfg = config or PlannerConfig()

    def seq_scan_cost(self, table: TableDef | None, selectivity: float, num_predicates: int = 0) -> PlanCost:
        """Cost of scanning all heap pages sequentially and evaluating filters."""
        rows = float(table.stats.row_count if table else 1000)
        pages = float(table.stats.estimate_pages(self.cfg.page_size_bytes) if table else 15)
        width = table.stats.avg_row_bytes if table else 64
        out_rows = max(1.0, rows * selectivity)

        io_cost = pages * self.cfg.seq_page_cost
        cpu_cost = rows * (self.cfg.cpu_tuple_cost + num_predicates * self.cfg.cpu_operator_cost)
        return PlanCost(
            startup_cost=0.0,
            total_cost=io_cost + cpu_cost,
            estimated_rows=out_rows,
            row_width_bytes=width,
            io_pages=pages,
            cpu_ops=rows * (1 + num_predicates),
        )

    def index_scan_cost(
        self,
        table: TableDef,
        index: IndexDef,
        selectivity: float,
        *,
        index_only: bool = False,
        residual_predicates: int = 0,
    ) -> PlanCost:
        """Cost of B-tree/Hash traversal + index entries + optional heap random page fetches."""
        rows = max(1.0, float(table.stats.row_count))
        heap_pages = max(1.0, float(table.stats.estimate_pages(self.cfg.page_size_bytes)))
        matched_rows = max(1.0, rows * selectivity)

        tree_height = max(1, math.ceil(math.log(max(2.0, rows), 128.0)))
        startup = float(tree_height) * self.cfg.random_page_cost * 0.5
        idx_leaf_pages = max(1.0, matched_rows / 250.0)

        # Mackert-Lohman / correlation-adjusted heap page estimation
        corr = 0.0
        if index.columns:
            col0 = index.columns[0].expr.strip()
            if col0 in table.stats.column_stats:
                corr = abs(table.stats.column_stats[col0].correlation)

        if index_only:
            heap_fetches = 0.0
        else:
            # Uncorrelated random fetches capped by heap_pages; high correlation behaves linearly
            rand_pages = heap_pages * (1.0 - math.exp(-matched_rows / max(1.0, heap_pages)))
            seq_pages = max(1.0, heap_pages * selectivity)
            heap_fetches = corr * seq_pages + (1.0 - corr) * rand_pages

        io_pages = float(tree_height) + idx_leaf_pages + heap_fetches
        io_cost = (idx_leaf_pages * self.cfg.seq_page_cost) + (heap_fetches * self.cfg.random_page_cost)
        cpu_cost = matched_rows * (
            self.cfg.cpu_index_tuple_cost
            + (0.0 if index_only else self.cfg.cpu_tuple_cost)
            + residual_predicates * self.cfg.cpu_operator_cost
        )
        return PlanCost(
            startup_cost=startup,
            total_cost=startup + io_cost + cpu_cost,
            estimated_rows=matched_rows,
            row_width_bytes=table.stats.avg_row_bytes,
            io_pages=io_pages,
            cpu_ops=matched_rows * (1 + residual_predicates),
        )

    def nested_loop_join_cost(self, outer: PlanCost, inner: PlanCost, join_selectivity: float) -> PlanCost:
        """Cost of nested-loop join (outer drives inner per row)."""
        out_rows = max(1.0, outer.estimated_rows * inner.estimated_rows * join_selectivity)
        startup = outer.startup_cost + inner.startup_cost
        # Inner rescans benefit from buffer cache reuse after first pass
        cache_hit = min(0.95, self.cfg.effective_cache_pages / max(1.0, inner.io_pages))
        inner_per_row = inner.total_cost * (1.0 - cache_hit * 0.8)
        total = outer.total_cost + outer.estimated_rows * inner_per_row + out_rows * self.cfg.cpu_operator_cost
        return PlanCost(
            startup_cost=startup,
            total_cost=total,
            estimated_rows=out_rows,
            row_width_bytes=outer.row_width_bytes + inner.row_width_bytes,
            io_pages=outer.io_pages + inner.io_pages * max(1.0, outer.estimated_rows * (1.0 - cache_hit)),
            cpu_ops=outer.cpu_ops + outer.estimated_rows * inner.estimated_rows,
        )

    def hash_join_cost(self, build: PlanCost, probe: PlanCost, join_selectivity: float) -> PlanCost:
        """Cost of Grace/in-memory HashJoin (builds hash table on smaller side)."""
        out_rows = max(1.0, build.estimated_rows * probe.estimated_rows * join_selectivity)
        build_kb = (build.estimated_rows * max(16, build.row_width_bytes)) / 1024.0
        spill_pages = 0.0
        spill_penalty = 0.0
        if build_kb > self.cfg.work_mem_kb:
            spill_pages = ((build_kb - self.cfg.work_mem_kb) * 1024.0) / self.cfg.page_size_bytes
            spill_penalty = spill_pages * self.cfg.seq_page_cost * 2.0

        startup = build.total_cost + build.estimated_rows * self.cfg.cpu_operator_cost + spill_penalty
        total = startup + probe.total_cost + (probe.estimated_rows + out_rows) * self.cfg.cpu_tuple_cost
        return PlanCost(
            startup_cost=startup,
            total_cost=total,
            estimated_rows=out_rows,
            row_width_bytes=build.row_width_bytes + probe.row_width_bytes,
            io_pages=build.io_pages + probe.io_pages,
            cpu_ops=build.cpu_ops + probe.cpu_ops + build.estimated_rows + probe.estimated_rows,
            memory_kb=min(float(self.cfg.work_mem_kb), build_kb),
            spill_pages=spill_pages,
        )

    def merge_join_cost(
        self,
        left: PlanCost,
        right: PlanCost,
        join_selectivity: float,
        *,
        left_sorted: bool = False,
        right_sorted: bool = False,
    ) -> PlanCost:
        """Cost of Sort-Merge Join including sort penalties for unsorted inputs."""
        l_sort = PlanCost(0.0, 0.0, left.estimated_rows, left.row_width_bytes) if left_sorted else self.sort_cost(left)
        r_sort = PlanCost(0.0, 0.0, right.estimated_rows, right.row_width_bytes) if right_sorted else self.sort_cost(right)
        out_rows = max(1.0, left.estimated_rows * right.estimated_rows * join_selectivity)
        startup = left.startup_cost + right.startup_cost + l_sort.total_cost + r_sort.total_cost
        total = startup + (left.estimated_rows + right.estimated_rows + out_rows) * self.cfg.cpu_tuple_cost
        return PlanCost(
            startup_cost=startup,
            total_cost=total,
            estimated_rows=out_rows,
            row_width_bytes=left.row_width_bytes + right.row_width_bytes,
            io_pages=left.io_pages + right.io_pages + l_sort.spill_pages + r_sort.spill_pages,
            cpu_ops=left.cpu_ops + right.cpu_ops + left.estimated_rows + right.estimated_rows,
            memory_kb=l_sort.memory_kb + r_sort.memory_kb,
            spill_pages=l_sort.spill_pages + r_sort.spill_pages,
        )

    def sort_cost(self, child: PlanCost, *, top_n: int | None = None) -> PlanCost:
        """Cost of in-memory QuickSort/TopN-Heap or external merge sort on disk spill."""
        n = max(1.0, child.estimated_rows)
        mem_kb = (n * max(16, child.row_width_bytes)) / 1024.0
        if top_n is not None and top_n < n:
            cmp_ops = n * math.log2(max(2.0, float(top_n)))
            spill_pages = 0.0
            io_extra = 0.0
        else:
            cmp_ops = n * math.log2(max(2.0, n))
            spill_pages = 0.0
            io_extra = 0.0
            if mem_kb > self.cfg.work_mem_kb:
                spill_pages = (mem_kb * 1024.0) / self.cfg.page_size_bytes * 2.0
                io_extra = spill_pages * self.cfg.seq_page_cost

        sort_cpu = cmp_ops * self.cfg.cpu_operator_cost
        startup = child.total_cost + sort_cpu + io_extra
        total = startup + (top_n or n) * self.cfg.cpu_tuple_cost
        return PlanCost(
            startup_cost=startup,
            total_cost=total,
            estimated_rows=float(min(n, top_n)) if top_n else n,
            row_width_bytes=child.row_width_bytes,
            io_pages=child.io_pages + spill_pages,
            cpu_ops=child.cpu_ops + cmp_ops,
            memory_kb=min(float(self.cfg.work_mem_kb), mem_kb),
            spill_pages=spill_pages,
        )

    def aggregate_cost(self, child: PlanCost, num_groups: float, *, hash_agg: bool = True) -> PlanCost:
        """Cost of HashAggregate or Sort/GroupAggregate."""
        startup = child.total_cost + child.estimated_rows * self.cfg.cpu_operator_cost
        if not hash_agg:
            sorted_c = self.sort_cost(child)
            startup = sorted_c.total_cost
        total = startup + num_groups * self.cfg.cpu_tuple_cost
        return PlanCost(
            startup_cost=startup,
            total_cost=total,
            estimated_rows=max(1.0, num_groups),
            row_width_bytes=child.row_width_bytes,
            io_pages=child.io_pages,
            cpu_ops=child.cpu_ops + child.estimated_rows,
            memory_kb=min(float(self.cfg.work_mem_kb), num_groups * 64.0 / 1024.0),
        )
