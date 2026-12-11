"""Tests for transactional ShadowDatabaseEngine, SQLite shadow adapter, chaos injector, and ShadowReplaySimulator."""

from __future__ import annotations

from driftguard.core.config import EngineConfig, SafetyProfile
from driftguard.core.types import Dialect
from driftguard.simulator import (
    DriftChaosInjector,
    ShadowDatabaseEngine,
    ShadowReplaySimulator,
    SimulationVerdict,
)
from driftguard.sql import build_catalog_from_sql


def test_shadow_executor_transactions_joins_and_strict_types() -> None:
    schema = """
    CREATE TABLE users (
        id INT PRIMARY KEY,
        name VARCHAR(20) NOT NULL
    );
    CREATE TABLE orders (
        id INT PRIMARY KEY,
        user_id INT NOT NULL REFERENCES users(id),
        amount DECIMAL(10,2) NOT NULL CHECK (amount >= 0)
    );
    """
    cat = build_catalog_from_sql(schema, Dialect.POSTGRESQL)
    db = ShadowDatabaseEngine(cat, strict_types=True)
    db.execute_script(
        """
        INSERT INTO users (id, name) VALUES (1, 'Alice'), (2, 'Bob');
        BEGIN;
        INSERT INTO orders (id, user_id, amount) VALUES (10, 1, 99.50);
        SAVEPOINT sp1;
        INSERT INTO orders (id, user_id, amount) VALUES (11, 2, 12.25);
        ROLLBACK TO SAVEPOINT sp1;
        COMMIT;
        """
    )
    res = db.execute_sql(
        "SELECT u.name, o.amount FROM users u INNER JOIN orders o ON u.id = o.user_id ORDER BY o.id;"
    )
    assert len(res.rows) == 1
    assert res.rows[0]["name"] == "Alice"


def test_shadow_replay_detects_silent_data_loss_and_approves_safe_migration() -> None:
    schema = """
    CREATE TABLE ledger (
        id BIGINT PRIMARY KEY,
        account_code VARCHAR(32) NOT NULL,
        amount DECIMAL(18,4) NOT NULL,
        memo VARCHAR(200),
        created_at TIMESTAMPTZ NOT NULL
    );
    CREATE INDEX idx_ledger_acct ON ledger (account_code);
    """
    cat = build_catalog_from_sql(schema, Dialect.POSTGRESQL)
    cat.require_table("ledger").stats.row_count = 100_000

    # Unsafe migration: truncates DECIMAL(18,4) -> DECIMAL(10,2), drops memo, strips TZ
    unsafe_mig = """
    ALTER TABLE ledger ALTER COLUMN amount TYPE DECIMAL(10,2);
    ALTER TABLE ledger DROP COLUMN memo;
    ALTER TABLE ledger ALTER COLUMN created_at TYPE TIMESTAMP;
    """
    cfg = EngineConfig.for_profile(SafetyProfile.PRODUCTION, dialect=Dialect.POSTGRESQL)
    cfg.synthetic.default_rows_per_table = 25
    cfg.synthetic.workload_queries = 20
    cfg.simulation.strict_type_enforcement = False  # Observe silent truncation/precision loss

    report = ShadowReplaySimulator(cfg).simulate(cat, unsafe_mig)
    assert report.verdict in {SimulationVerdict.REJECTED_DATA_LOSS, SimulationVerdict.REJECTED_REPLAY_FAILURE}
    assert report.metrics.integrity.dropped_columns_cells > 0 or report.metrics.integrity.precision_lost_cells > 0
    assert report.expand_contract_plan is not None
    assert not report.expand_contract_plan.is_already_safe
    assert report.sqlite_shadow is not None

    # Safe additive migration with lock_timeout and CONCURRENTLY index
    safe_mig = """
    SET lock_timeout = '2s';
    ALTER TABLE ledger ADD COLUMN trace_id VARCHAR(64);
    CREATE INDEX CONCURRENTLY idx_ledger_trace ON ledger (trace_id);
    """
    safe_report = ShadowReplaySimulator(cfg).simulate(cat, safe_mig)
    assert safe_report.verdict == SimulationVerdict.APPROVED
    assert safe_report.metrics.rollback_verified is True
    assert safe_report.metrics.integrity.total_anomalies == 0


def test_chaos_drift_injector() -> None:
    cat = build_catalog_from_sql("CREATE TABLE items (id INT PRIMARY KEY, label VARCHAR(40));", Dialect.POSTGRESQL)
    injector = DriftChaosInjector(seed=7)
    drifted, records = injector.inject_manual_hotfix_drift(cat)
    assert len(records) == 2
    assert drifted.require_table("items").get_column("manual_hotfix_flag") is not None
