"""Tests for deterministic PRNG, regex generator, FK/CHECK/UNIQUE dataset synthesis, and workloads."""

from __future__ import annotations

from driftguard.core.config import SyntheticConfig
from driftguard.core.types import Dialect
from driftguard.sql import build_catalog_from_sql, parse_sql
from driftguard.synth import (
    DeterministicRNG,
    MiniRegexGenerator,
    SyntheticDatasetBuilder,
    WorkloadGenerator,
    eval_sql_expr,
    parse_expression_ast,
)


def test_deterministic_prng_and_regex_generator() -> None:
    r1 = DeterministicRNG(seed=99)
    r2 = DeterministicRNG(seed=99)
    assert [r1.randint(1, 1000) for _ in range(25)] == [r2.randint(1, 1000) for _ in range(25)]
    assert [r1.zipf_index(100, skew=1.2) for _ in range(20)] == [r2.zipf_index(100, skew=1.2) for _ in range(20)]

    code = MiniRegexGenerator.generate(r"[A-Z]{3}-\d{4}", DeterministicRNG(7))
    assert len(code) == 8
    assert code[:3].isalpha() and code[3] == "-" and code[4:].isdigit()


def test_constraint_aware_synthetic_dataset_and_workload() -> None:
    sql = """
    CREATE TABLE departments (
        id INT PRIMARY KEY,
        code VARCHAR(16) NOT NULL UNIQUE,
        manager_id INT REFERENCES departments(id)
    );
    CREATE TABLE employees (
        id INT PRIMARY KEY,
        dept_id INT NOT NULL REFERENCES departments(id),
        email VARCHAR(120) NOT NULL UNIQUE,
        salary DECIMAL(10,2) NOT NULL CHECK (salary >= 0),
        status VARCHAR(20) NOT NULL
    );
    """
    cat = build_catalog_from_sql(sql, Dialect.POSTGRESQL)
    cfg = SyntheticConfig(seed=42, default_rows_per_table=30, adversarial_rate=0.15, workload_queries=40)
    ds = SyntheticDatasetBuilder(cfg).build(cat)

    depts = ds.tables["departments"]
    emps = ds.tables["employees"]
    assert len(depts) == 30
    assert len(emps) == 30

    dept_ids = {r["id"] for r in depts}
    assert len({r["code"] for r in depts}) == 30
    assert len({r["email"] for r in emps}) == 30

    chk_expr = parse_expression_ast("salary >= 0", Dialect.POSTGRESQL)
    for erow in emps:
        assert erow["dept_id"] in dept_ids
        assert eval_sql_expr(chk_expr, erow) is True

    # Self-FK must reference valid department ID or NULL
    for drow in depts:
        assert drow["manager_id"] is None or drow["manager_id"] in dept_ids

    sql_dump = ds.to_sql_inserts()
    assert "INSERT INTO departments" in sql_dump
    assert "INSERT INTO employees" in sql_dump

    trace = WorkloadGenerator(cfg).generate(cat, ds)
    assert len(trace.queries) == 40
    assert len(trace.read_queries) > 0
    assert len(trace.write_queries) > 0
    for wq in trace.queries:
        res = parse_sql(wq.sql, Dialect.POSTGRESQL, recover_errors=False)
        assert len(res.statements) == 1
