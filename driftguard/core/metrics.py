"""Telemetry, latency percentile tracking, lock timelines, and integrity metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


class LatencyTracker:
    """Computes exact summary statistics and quantiles over latency samples (ms)."""

    def __init__(self) -> None:
        self._samples: list[float] = []

    def record(self, value_ms: float) -> None:
        """Record a non-negative latency observation in milliseconds."""
        self._samples.append(max(0.0, float(value_ms)))

    def extend(self, values_ms: list[float]) -> None:
        """Record multiple latency observations."""
        for v in values_ms:
            self.record(v)

    @property
    def count(self) -> int:
        """Number of recorded observations."""
        return len(self._samples)

    def percentile(self, p: float) -> float:
        """Return interpolated percentile p in [0, 100]."""
        if not self._samples:
            return 0.0
        ordered = sorted(self._samples)
        if len(ordered) == 1:
            return ordered[0]
        rank = (max(0.0, min(100.0, p)) / 100.0) * (len(ordered) - 1)
        lo = int(math.floor(rank))
        hi = int(math.ceil(rank))
        if lo == hi:
            return ordered[lo]
        frac = rank - lo
        return ordered[lo] * (1.0 - frac) + ordered[hi] * frac

    def mean(self) -> float:
        """Arithmetic mean latency."""
        return sum(self._samples) / len(self._samples) if self._samples else 0.0

    def stddev(self) -> float:
        """Population standard deviation."""
        if len(self._samples) < 2:
            return 0.0
        m = self.mean()
        var = sum((x - m) ** 2 for x in self._samples) / len(self._samples)
        return math.sqrt(var)

    def summary(self) -> dict[str, float | int]:
        """Return compact percentile summary dictionary."""
        return {
            "count": self.count,
            "min_ms": round(min(self._samples), 4) if self._samples else 0.0,
            "mean_ms": round(self.mean(), 4),
            "p50_ms": round(self.percentile(50.0), 4),
            "p90_ms": round(self.percentile(90.0), 4),
            "p95_ms": round(self.percentile(95.0), 4),
            "p99_ms": round(self.percentile(99.0), 4),
            "max_ms": round(max(self._samples), 4) if self._samples else 0.0,
            "stddev_ms": round(self.stddev(), 4),
        }


@dataclass(slots=True)
class LockTimelineEvent:
    """Represents a lock acquisition or wait window during shadow simulation."""

    step_index: int
    sql_preview: str
    table_name: str
    lock_mode: str
    start_ms: float
    duration_ms: float
    blocked_readers: int = 0
    blocked_writers: int = 0
    queue_starvation_risk: bool = False

    @property
    def end_ms(self) -> float:
        """End timestamp in simulated timeline."""
        return self.start_ms + self.duration_ms

    def to_dict(self) -> dict[str, Any]:
        """Serialize lock timeline event."""
        return {
            "step_index": self.step_index,
            "sql_preview": self.sql_preview,
            "table_name": self.table_name,
            "lock_mode": self.lock_mode,
            "start_ms": round(self.start_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "end_ms": round(self.end_ms, 2),
            "blocked_readers": self.blocked_readers,
            "blocked_writers": self.blocked_writers,
            "queue_starvation_risk": self.queue_starvation_risk,
        }


@dataclass(slots=True)
class DataIntegrityMetrics:
    """Counters tracking cell-level and row-level data fidelity across shadow replay."""

    tables_compared: int = 0
    rows_baseline: int = 0
    rows_migrated: int = 0
    exact_row_matches: int = 0
    missing_rows: int = 0
    extra_rows: int = 0
    truncated_cells: int = 0
    precision_lost_cells: int = 0
    timezone_stripped_cells: int = 0
    null_coerced_cells: int = 0
    type_mismatch_cells: int = 0
    dropped_columns_cells: int = 0

    @property
    def total_anomalies(self) -> int:
        """Aggregate count of data integrity anomalies."""
        return (
            self.missing_rows
            + self.truncated_cells
            + self.precision_lost_cells
            + self.timezone_stripped_cells
            + self.null_coerced_cells
            + self.type_mismatch_cells
            + self.dropped_columns_cells
        )

    @property
    def parity_ratio(self) -> float:
        """Fraction of baseline rows preserved without missing/corrupted rows."""
        if self.rows_baseline == 0:
            return 1.0
        return max(0.0, min(1.0, self.exact_row_matches / self.rows_baseline))

    def to_dict(self) -> dict[str, Any]:
        """Serialize DataIntegrityMetrics."""
        return {
            "tables_compared": self.tables_compared,
            "rows_baseline": self.rows_baseline,
            "rows_migrated": self.rows_migrated,
            "exact_row_matches": self.exact_row_matches,
            "missing_rows": self.missing_rows,
            "extra_rows": self.extra_rows,
            "truncated_cells": self.truncated_cells,
            "precision_lost_cells": self.precision_lost_cells,
            "timezone_stripped_cells": self.timezone_stripped_cells,
            "null_coerced_cells": self.null_coerced_cells,
            "type_mismatch_cells": self.type_mismatch_cells,
            "dropped_columns_cells": self.dropped_columns_cells,
            "total_anomalies": self.total_anomalies,
            "parity_ratio": round(self.parity_ratio, 6),
        }


@dataclass(slots=True)
class SimulationMetrics:
    """Comprehensive execution telemetry for a full simulation run."""

    baseline_latency: LatencyTracker = field(default_factory=LatencyTracker)
    migrated_latency: LatencyTracker = field(default_factory=LatencyTracker)
    lock_events: list[LockTimelineEvent] = field(default_factory=list)
    integrity: DataIntegrityMetrics = field(default_factory=DataIntegrityMetrics)
    v1_queries_total: int = 0
    v1_queries_failed: int = 0
    v2_queries_total: int = 0
    v2_queries_failed: int = 0
    rollback_verified: bool = False
    wall_time_ms: float = 0.0

    def total_blocked_queries(self) -> int:
        """Sum of readers and writers blocked across lock events."""
        return sum(e.blocked_readers + e.blocked_writers for e in self.lock_events)

    def max_single_lock_ms(self) -> float:
        """Longest individual lock hold time in simulated timeline."""
        if not self.lock_events:
            return 0.0
        return max(e.duration_ms for e in self.lock_events)

    def to_dict(self) -> dict[str, Any]:
        """Serialize simulation metrics."""
        return {
            "baseline_latency": self.baseline_latency.summary(),
            "migrated_latency": self.migrated_latency.summary(),
            "lock_events": [e.to_dict() for e in self.lock_events],
            "total_blocked_queries": self.total_blocked_queries(),
            "max_single_lock_ms": round(self.max_single_lock_ms(), 2),
            "integrity": self.integrity.to_dict(),
            "v1_queries_total": self.v1_queries_total,
            "v1_queries_failed": self.v1_queries_failed,
            "v2_queries_total": self.v2_queries_total,
            "v2_queries_failed": self.v2_queries_failed,
            "rollback_verified": self.rollback_verified,
            "wall_time_ms": round(self.wall_time_ms, 2),
        }
