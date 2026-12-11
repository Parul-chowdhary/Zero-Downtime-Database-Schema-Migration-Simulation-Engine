"""Tests for cost-based query planner, index advisor, regression detector, and DDL lock model."""

from __future__ import annotations

from driftguard.core.config import EngineConfig, SafetyProfile
from driftguard.core.types import Dialect
from driftguard.planner import (
    DDLLockModel,
    HashJoinOp,
    IndexScanOp,
    LockStrength,
    PhysicalPlanner,
    QueryPlanComparator,
    SeqScanOp,
    TopNHeapSortOp,
)
from driftguard.sql import CatalogApplier, build_catalog_from_sql


def _sample_catalog():
    sql = """
    CREATE TABLE customers (
        id BIGINT PRIMARY KEY,
        email VARCHAR(255) NOT NULL,
        region VARCHAR(32) NOT NULL
    );
    CREATE TABLE orders (
        id BIGINT PRIMARY KEY,
        customer_id BIGINT NOT NULL REFERENCES customers(id),
        status VARCHAR(32) NOT NULL,
        total DECIMAL(12,2) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL
    );
    CREATE INDEX idx_orders_cust_status ON orders (customer_id, status) INCLUDE (total);
    CREATE INDEX idx_orders_created ON orders (created_at DESC);
    """
    cat = build_catalog_from_sql(sql, Dialect.POSTGRESQL)
    cat.require_table("customers").stats.row_count = 50_000
    cat.require_table("orders").stats.row_count = 1_000_000
    return cat


def test_planner_index_only_scan_hash_join_and_topn() -> None:
    cat = _sample_catalog()
    planner = PhysicalPlanner(cat)

    # Covering index-only scan via INCLUDE (total)
    p1 = planner.plan_sql("SELECT customer_id, total FROM orders WHERE customer_id = 42 AND status = 'paid';")
    scans = [n for n in p1.walk() if isinstance(n, IndexScanOp)]
    assert scans
    assert scans[0].index_only is True
    assert "IndexOnlyScan" in p1.explain()

    # Join selection (HashJoin on large join)
    p2 = planner.plan_sql(
        "SELECT c.email, o.total FROM customers c INNER JOIN orders o ON c.id = o.customer_id WHERE c.region = 'us-east';"
    )
    assert any(isinstance(n, HashJoinOp) for n in p2.walk())

    # Top-N Heap Sort optimization
    p3 = planner.plan_sql("SELECT id, total FROM orders ORDER BY total DESC LIMIT 10;")
    assert any(isinstance(n, TopNHeapSortOp) for n in p3.walk())


def test_plan_regression_detector_and_index_advisor() -> None:
    v1 = _sample_catalog()
    v2 = v1.clone()
    CatalogApplier(v2).apply_sql("DROP INDEX idx_orders_cust_status;")

    queries = [
        "SELECT total FROM orders WHERE customer_id = 77 AND status = 'paid';",
        "SELECT id FROM orders WHERE status = 'pending';",
    ]
    report = QueryPlanComparator().compare(v1, v2, queries)
    assert report.has_critical_regression
    assert len(report.regressions) >= 1
    assert "SeqScan" in str(report.regressions[0].migrated_scan_ops)
    assert len(report.recommendations) >= 1
    assert any("CREATE INDEX" in r.create_index_sql for r in report.recommendations)


def test_ddl_lock_and_rewrite_estimation() -> None:
    cat = _sample_catalog()
    cfg = EngineConfig.for_profile(SafetyProfile.PRODUCTION, dialect=Dialect.POSTGRESQL)
    lock_model = DDLLockModel(cfg)

    unsafe_mig = """
    CREATE INDEX idx_orders_status ON orders (status);
    ALTER TABLE orders ALTER COLUMN total TYPE DECIMAL(18,4);
    """
    rep = lock_model.analyze_sql(cat, unsafe_mig)
    assert rep.sla_breached
    assert rep.max_single_lock_ms > 250.0
    assert rep.total_blocked_queries_est > 0
    assert any(a.requires_table_rewrite for a in rep.assessments)
    assert any(a.lock_mode == LockStrength.ACCESS_EXCLUSIVE for a in rep.assessments)

    safe_mig = """
    SET lock_timeout = '2s';
    CREATE INDEX CONCURRENTLY idx_orders_status ON orders (status);
    ALTER TABLE orders ADD COLUMN notes TEXT;
    """
    rep_safe = lock_model.analyze_sql(cat, safe_mig)
    assert not rep_safe.sla_breached
    assert rep_safe.has_lock_timeout_set
