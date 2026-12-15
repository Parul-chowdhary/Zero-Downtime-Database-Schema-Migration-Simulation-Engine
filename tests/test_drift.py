"""Tests for schema diff, drift detection, data-loss analysis, rolling compat, and expand-contract."""

from __future__ import annotations

import pytest

from driftguard.core.types import Dialect
from driftguard.drift import (
    DataLossAnalyzer,
    DiffKind,
    ExpandContractSynthesizer,
    RollingCompatibilityAnalyzer,
    SchemaDiffEngine,
    detect_schema_drift,
)
from driftguard.sql import build_catalog_from_sql


def test_schema_diff_and_drift_detection() -> None:
    v1_sql = """
    CREATE TABLE customers (
        id BIGINT PRIMARY KEY,
        full_name VARCHAR(120) NOT NULL,
        legacy_code VARCHAR(20),
        balance DECIMAL(14,4) NOT NULL
    );
    CREATE INDEX idx_cust_name ON customers (full_name);
    """
    v2_sql = """
    CREATE TABLE customers (
        id BIGINT PRIMARY KEY,
        display_name VARCHAR(120) NOT NULL,
        balance DECIMAL(10,2) NOT NULL,
        tier VARCHAR(32) NOT NULL
    );
    """
    c1 = build_catalog_from_sql(v1_sql, Dialect.POSTGRESQL, name="v1")
    c2 = build_catalog_from_sql(v2_sql, Dialect.POSTGRESQL, name="v2")
    c1.require_table("customers").stats.row_count = 150_000

    diff = SchemaDiffEngine().diff(c1, c2)
    kinds = {e.kind for e in diff.entries}
    assert DiffKind.COLUMN_RENAMED_SUSPECTED in kinds
    assert DiffKind.COLUMN_DROPPED in kinds
    assert DiffKind.COLUMN_RETYPED in kinds
    assert DiffKind.INDEX_DROPPED in kinds
    assert diff.has_data_loss_risk
    assert diff.has_breaking_changes

    # Drift check: expected vs manually modified live schema
    live_sql = v2_sql + "\nCREATE INDEX idx_hotfix_tier ON customers (tier);"
    c_live = build_catalog_from_sql(live_sql, Dialect.POSTGRESQL, name="live")
    drift = detect_schema_drift(c2, c_live)
    assert drift.is_drift_check
    assert any(e.kind == DiffKind.INDEX_ADDED and "idx_hotfix_tier" in e.object_name for e in drift.entries)


def test_data_loss_analyzer_catches_narrowing_drops_and_unbounded_dml() -> None:
    base = build_catalog_from_sql(
        """
        CREATE TABLE payments (
            id BIGINT PRIMARY KEY,
            amount DECIMAL(18,4) NOT NULL,
            note VARCHAR(500),
            created_at TIMESTAMPTZ NOT NULL
        );
        """,
        Dialect.POSTGRESQL,
    )
    base.require_table("payments").stats.row_count = 200_000

    migration = """
    ALTER TABLE payments ALTER COLUMN amount TYPE DECIMAL(8,2);
    ALTER TABLE payments ALTER COLUMN created_at TYPE TIMESTAMP;
    ALTER TABLE payments ALTER COLUMN note SET NOT NULL;
    UPDATE payments SET note = 'x';
    ALTER TABLE payments DROP COLUMN note;
    """
    report = DataLossAnalyzer().analyze_sql(base, migration)
    assert report.blocking
    rule_ids = {f.rule_id for f in report.findings}
    assert "DL001" in rule_ids  # DROP COLUMN
    assert "DL002" in rule_ids  # DECIMAL narrowing
    assert "DL003" in rule_ids  # SET NOT NULL
    assert "DL006" in rule_ids  # unbounded UPDATE
    assert "DL007" in rule_ids  # TIMESTAMPTZ -> TIMESTAMP


def test_rolling_compat_and_expand_contract_synthesis() -> None:
    v1 = build_catalog_from_sql(
        """
        CREATE TABLE accounts (
            id BIGINT PRIMARY KEY,
            user_email VARCHAR(255) NOT NULL,
            status VARCHAR(32)
        );
        """,
        Dialect.POSTGRESQL,
    )
    mig = """
    ALTER TABLE accounts RENAME COLUMN user_email TO email;
    ALTER TABLE accounts ADD COLUMN tenant_id BIGINT NOT NULL;
    CREATE INDEX idx_acc_status ON accounts (status);
    """
    from driftguard.sql import CatalogApplier

    v2 = v1.clone()
    CatalogApplier(v2).apply_sql(mig)

    v1_queries = [
        "SELECT id, user_email FROM accounts WHERE status = 'active';",
        "INSERT INTO accounts VALUES (1, 'a@b.com', 'active');",
        "INSERT INTO accounts (id, user_email, status) VALUES (2, 'b@b.com', 'active');",
    ]
    v2_queries = [
        "SELECT id, email, tenant_id FROM accounts WHERE tenant_id = 9;",
    ]
    compat = RollingCompatibilityAnalyzer().analyze(v1, v2, v1_queries, v2_queries)
    assert not compat.n_minus_1_safe
    assert not compat.n_plus_1_safe
    assert not compat.zero_downtime_deployable
    rule_ids = {v.rule_id for v in compat.violations}
    assert {"CMP003", "CMP004", "CMP005"}.issubset(rule_ids)

    ec = ExpandContractSynthesizer().synthesize(v1, mig, batch_size=2000)
    assert not ec.is_already_safe
    sql_out = ec.to_sql()
    assert "CONCURRENTLY" in sql_out
    assert "CREATE TRIGGER" in sql_out
    assert "Phase 4: CONTRACT" in sql_out


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_expand_contract_rejects_invalid_batch_size(batch_size: object) -> None:
    baseline = build_catalog_from_sql(
        "CREATE TABLE items (id BIGINT PRIMARY KEY);",
        Dialect.POSTGRESQL,
    )

    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        ExpandContractSynthesizer().synthesize(
            baseline,
            "ALTER TABLE items ADD COLUMN label TEXT;",
            batch_size=batch_size,
        )
