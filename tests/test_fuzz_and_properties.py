"""Property-based, fuzz, and relational execution correctness tests."""

from __future__ import annotations

import decimal

from driftguard.core.config import EngineConfig, SafetyProfile
from driftguard.core.errors import ConstraintViolationError
from driftguard.core.types import Dialect
from driftguard.planner import (
    ExternalSortOp,
    HashJoinOp,
    IndexScanOp,
    NestedLoopJoinOp,
    PhysicalPlanner,
    SeqScanOp,
    TopNHeapSortOp,
)
from driftguard.simulator import ShadowDatabaseEngine, ShadowReplaySimulator, SimulationVerdict
from driftguard.sql import build_catalog_from_sql, parse_sql
from driftguard.synth import DeterministicRNG, SyntheticDatasetBuilder, WorkloadGenerator
from driftguard.synth.prng import DeterministicRNG as RNG


def test_shadow_engine_outer_joins_aggregates_windows_and_set_ops() -> None:
    schema = """
    CREATE TABLE departments (
        id INT PRIMARY KEY,
        name VARCHAR(40) NOT NULL
    );
    CREATE TABLE employees (
        id INT PRIMARY KEY,
        dept_id INT REFERENCES departments(id) ON DELETE SET NULL,
        salary DECIMAL(10,2) NOT NULL,
        role VARCHAR(32) NOT NULL
    );
    """
    cat = build_catalog_from_sql(schema, Dialect.POSTGRESQL)
    db = ShadowDatabaseEngine(cat, strict_types=True)
    db.execute_script(
        """
        INSERT INTO departments (id, name) VALUES (1, 'Engineering'), (2, 'Finance'), (3, 'EmptyDept');
        INSERT INTO employees (id, dept_id, salary, role) VALUES
            (10, 1, 150000.00, 'staff'),
            (11, 1, 120000.00, 'senior'),
            (12, 2, 110000.00, 'analyst');
        """
    )

    # LEFT JOIN preserves EmptyDept
    lj = db.execute_sql(
        "SELECT d.name, e.id FROM departments d LEFT JOIN employees e ON d.id = e.dept_id ORDER BY d.id;"
    )
    assert len(lj.rows) == 4
    assert any(r["name"] == "EmptyDept" and r["id"] is None for r in lj.rows)

    # GROUP BY + HAVING + aggregates
    agg = db.execute_sql(
        "SELECT dept_id, COUNT(*) AS cnt, SUM(salary) AS total_sal "
        "FROM employees GROUP BY dept_id HAVING SUM(salary) > 150000;"
    )
    assert len(agg.rows) == 1
    assert agg.rows[0]["dept_id"] == 1
    assert agg.rows[0]["cnt"] == 2
    assert agg.rows[0]["total_sal"] == decimal.Decimal("270000.00")

    # Window ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC)
    win = db.execute_sql(
        "SELECT id, dept_id, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rn FROM employees;"
    )
    eng_ranks = {r["id"]: r["rn"] for r in win.rows if r["dept_id"] == 1}
    assert eng_ranks == {10: 1, 11: 2}

    # UNION / INTERSECT / EXCEPT
    u = db.execute_sql("SELECT id FROM departments UNION SELECT dept_id FROM employees;")
    assert len(u.rows) == 3

    # ON DELETE SET NULL referential action
    db.execute_sql("DELETE FROM departments WHERE id = 2;")
    emp12 = db.execute_sql("SELECT dept_id FROM employees WHERE id = 12;")
    assert emp12.rows[0]["dept_id"] is None

    # ON CONFLICT DO UPDATE upsert
    db.execute_sql(
        "INSERT INTO departments (id, name) VALUES (1, 'EngV2') ON CONFLICT (id) DO UPDATE SET name = 'EngV2';"
    )
    d1 = db.execute_sql("SELECT name FROM departments WHERE id = 1;")
    assert d1.rows[0]["name"] == "EngV2"


def test_shadow_engine_check_and_fk_restrict_enforcement() -> None:
    schema = """
    CREATE TABLE wallets (id INT PRIMARY KEY, balance DECIMAL(10,2) NOT NULL CHECK (balance >= 0));
    CREATE TABLE transfers (id INT PRIMARY KEY, wallet_id INT NOT NULL REFERENCES wallets(id) ON DELETE RESTRICT);
    """
    cat = build_catalog_from_sql(schema, Dialect.POSTGRESQL)
    db = ShadowDatabaseEngine(cat, strict_types=True)
    db.execute_sql("INSERT INTO wallets (id, balance) VALUES (1, 100.00);")
    db.execute_sql("INSERT INTO transfers (id, wallet_id) VALUES (5, 1);")

    # Violating CHECK raises ConstraintViolationError
    try:
        db.execute_sql("UPDATE wallets SET balance = -10.00 WHERE id = 1;")
        assert False, "Expected ConstraintViolationError on negative CHECK"
    except ConstraintViolationError:
        pass

    # Violating FK RESTRICT on parent DELETE raises ConstraintViolationError
    try:
        db.execute_sql("DELETE FROM wallets WHERE id = 1;")
        assert False, "Expected ConstraintViolationError on FK RESTRICT"
    except ConstraintViolationError:
        pass


def test_planner_cost_monotonicity_and_join_selection() -> None:
    sql = """
    CREATE TABLE small_dim (id INT PRIMARY KEY, label VARCHAR(32));
    CREATE TABLE large_fact (id BIGINT PRIMARY KEY, dim_id INT NOT NULL, amount DECIMAL(10,2), ts INT);
    CREATE INDEX idx_fact_dim ON large_fact (dim_id);
    """
    cat = build_catalog_from_sql(sql, Dialect.POSTGRESQL)
    cat.require_table("small_dim").stats.row_count = 500
    cat.require_table("large_fact").stats.row_count = 500_000
    planner = PhysicalPlanner(cat)

    # Selective indexed lookup chooses IndexScan over SeqScan
    p_idx = planner.plan_sql("SELECT id, amount FROM large_fact WHERE dim_id = 12;")
    assert any(isinstance(n, IndexScanOp) for n in p_idx.walk())

    # Unindexed full filter falls back to SeqScan with higher cost
    p_seq = planner.plan_sql("SELECT id, amount FROM large_fact WHERE ts = 99;")
    assert any(isinstance(n, SeqScanOp) for n in p_seq.walk())
    assert p_seq.cost.total_cost > p_idx.cost.total_cost

    # TopN heap sort is strictly cheaper than unbounded full sort
    p_topn = planner.plan_sql("SELECT id, amount FROM large_fact ORDER BY ts DESC LIMIT 10;")
    p_full = planner.plan_sql("SELECT id, amount FROM large_fact ORDER BY ts DESC;")
    assert any(isinstance(n, TopNHeapSortOp) for n in p_topn.walk())
    assert any(isinstance(n, ExternalSortOp) for n in p_full.walk())
    assert p_topn.cost.total_cost < p_full.cost.total_cost

    # Large equi-join prefers HashJoin over NestedLoopJoin when join size is substantial
    cat.require_table("small_dim").stats.row_count = 10_000
    p_join = planner.plan_sql(
        "SELECT s.label, f.amount FROM small_dim s INNER JOIN large_fact f ON s.id = f.dim_id;"
    )
    assert any(isinstance(n, HashJoinOp) for n in p_join.walk())
    assert not any(isinstance(n, NestedLoopJoinOp) for n in p_join.walk())


def test_zipfian_skew_property_and_multi_seed_fuzz_replay() -> None:
    rng = RNG(2026)
    samples = [rng.zipf_index(100, skew=1.3) for _ in range(2000)]
    head_count = sum(1 for x in samples if x < 10)
    tail_count = sum(1 for x in samples if x >= 90)
    assert head_count > tail_count * 5  # Power-law head strongly dominates tail

    # Fuzz deterministic seeds across a multi-table schema with safe migration
    schema = """
    CREATE TABLE orgs (id INT PRIMARY KEY, slug VARCHAR(40) NOT NULL UNIQUE);
    CREATE TABLE projects (
        id INT PRIMARY KEY,
        org_id INT NOT NULL REFERENCES orgs(id),
        budget DECIMAL(12,2) NOT NULL CHECK (budget >= 0),
        state VARCHAR(24) NOT NULL
    );
    CREATE INDEX idx_proj_org ON projects (org_id);
    """
    cat = build_catalog_from_sql(schema, Dialect.POSTGRESQL)
    for seed in (1, 17, 42, 99):
        cfg = EngineConfig.for_profile(SafetyProfile.PRODUCTION, dialect=Dialect.POSTGRESQL)
        cfg.synthetic.seed = seed
        cfg.synthetic.default_rows_per_table = 20
        cfg.synthetic.workload_queries = 25

        ds = SyntheticDatasetBuilder(cfg.synthetic).build(cat)
        trace = WorkloadGenerator(cfg.synthetic).generate(cat, ds)
        assert len(ds.tables["orgs"]) == 20
        assert len(ds.tables["projects"]) == 20
        for q in trace.queries:
            assert not parse_sql(q.sql, Dialect.POSTGRESQL, recover_errors=False).has_errors

        rep = ShadowReplaySimulator(cfg).simulate(
            cat,
            "SET lock_timeout = '2s'; ALTER TABLE projects ADD COLUMN description TEXT;",
            dataset=ds,
            v1_queries=trace.to_sql_list(),
        )
        assert rep.verdict == SimulationVerdict.APPROVED
        assert rep.metrics.integrity.total_anomalies == 0
        assert rep.metrics.rollback_verified is True
