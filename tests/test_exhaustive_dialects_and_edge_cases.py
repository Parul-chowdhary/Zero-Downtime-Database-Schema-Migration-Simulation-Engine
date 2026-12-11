"""Exhaustive multi-dialect AST, transpiler, type lattice, ledger, and HTML report tests."""

from __future__ import annotations

import decimal
import pytest

from driftguard.cli.html_report import render_simulation_html
from driftguard.cli.main import main as cli_main
from driftguard.core.types import (
    CastSafety,
    Dialect,
    coerce_and_validate_value,
    evaluate_type_transition,
    parse_type_spec,
    render_type_for_dialect,
)
from driftguard.drift import MigrationLedger
from driftguard.scenarios import run_scenario
from driftguard.sql import (
    AlterTableStmt,
    CreateTriggerStmt,
    CreateViewStmt,
    MergeStmt,
    SelectStmt,
    build_catalog_from_sql,
    format_sql,
    parse_sql,
    transpile_sql,
)


@pytest.mark.parametrize(
    ("dialect", "ddl"),
    [
        (
            Dialect.POSTGRESQL,
            """
            CREATE SCHEMA IF NOT EXISTS billing;
            CREATE SEQUENCE billing.inv_seq START WITH 100 INCREMENT BY 5;
            CREATE TABLE billing.invoices (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                acct_id BIGINT NOT NULL,
                total NUMERIC(16,4) NOT NULL,
                tags TEXT[],
                meta JSONB DEFAULT '{}'::JSONB,
                issued_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) PARTITION BY RANGE (issued_at);
            """,
        ),
        (
            Dialect.MYSQL,
            """
            CREATE TABLE `audit_log` (
                `id` BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
                `actor` VARCHAR(80) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                `payload` LONGTEXT,
                `updated_at` DATETIME NOT NULL ON UPDATE CURRENT_TIMESTAMP,
                FULLTEXT KEY `ft_payload` (`payload`)
            ) ENGINE=InnoDB CHARSET=utf8mb4;
            """,
        ),
        (
            Dialect.SQLITE,
            """
            CREATE TABLE kv_store (
                k TEXT PRIMARY KEY,
                v BLOB NOT NULL,
                ver INTEGER NOT NULL DEFAULT 1
            ) WITHOUT ROWID, STRICT;
            """,
        ),
        (
            Dialect.MSSQL,
            """
            CREATE TABLE [dbo].[Ledger] (
                [EntryId] UNIQUEIDENTIFIER PRIMARY KEY,
                [Amount] DECIMAL(18,2) NOT NULL,
                [Memo] NVARCHAR(MAX)
            );
            """,
        ),
        (
            Dialect.ORACLE,
            """
            CREATE TABLE LEDGER_ACCOUNTS (
                ID NUMBER(19) PRIMARY KEY,
                CODE VARCHAR2(32) NOT NULL UNIQUE,
                BALANCE NUMBER(16,2) NOT NULL
            );
            ALTER TABLE LEDGER_ACCOUNTS ADD (STATUS VARCHAR2(16), NOTES CLOB);
            """,
        ),
    ],
)
def test_all_five_dialects_ddl_catalog_materialization(dialect: Dialect, ddl: str) -> None:
    cat = build_catalog_from_sql(ddl, dialect)
    assert len(cat.tables) == 1
    tbl = cat.list_tables()[0]
    assert len(tbl.columns) >= 3
    fp = cat.canonical_fingerprint()
    assert len(fp) == 64


def test_complex_dml_expressions_windows_cte_merge_and_triggers() -> None:
    sql = """
    WITH RECURSIVE tree AS (
        SELECT id, parent_id, 1 AS depth FROM nodes WHERE parent_id IS NULL
        UNION ALL
        SELECT n.id, n.parent_id, t.depth + 1 FROM nodes n INNER JOIN tree t ON n.parent_id = t.id
    )
    SELECT id,
           CASE WHEN depth = 1 THEN 'root' ELSE 'leaf' END AS kind,
           SUM(depth) OVER (PARTITION BY parent_id ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum,
           COALESCE(NULLIF(depth, 0), 1) AS safe_depth
    FROM tree
    WHERE id BETWEEN 1 AND 500
      AND id IN (SELECT id FROM active_nodes)
      AND EXISTS (SELECT 1 FROM flags f WHERE f.node_id = tree.id)
    QUALIFY running_sum > 0
    ORDER BY id ASC NULLS LAST
    LIMIT 25 OFFSET 5;

    MERGE INTO target_tbl t USING src_tbl s ON t.id = s.id
    WHEN MATCHED AND s.deleted = TRUE THEN DELETE
    WHEN MATCHED THEN UPDATE SET val = s.val
    WHEN NOT MATCHED THEN INSERT (id, val) VALUES (s.id, s.val);

    CREATE VIEW active_summary AS SELECT id, val FROM target_tbl WHERE val > 0;
    CREATE TRIGGER trg_audit AFTER INSERT OR UPDATE ON target_tbl FOR EACH ROW BEGIN UPDATE stats SET cnt = cnt + 1; END;
    """
    res = parse_sql(sql, Dialect.POSTGRESQL, recover_errors=False)
    assert len(res.statements) == 4
    assert isinstance(res.statements[0], SelectStmt)
    assert res.statements[0].recursive is True
    assert res.statements[0].qualify_expr is not None
    assert isinstance(res.statements[1], MergeStmt)
    assert len(res.statements[1].when_clauses) == 3
    assert isinstance(res.statements[2], CreateViewStmt)
    assert isinstance(res.statements[3], CreateTriggerStmt)

    # Round-trip print and re-parse
    for stmt in res.statements:
        printed = format_sql(stmt, Dialect.POSTGRESQL, pretty=False)
        reparsed = parse_sql(printed, Dialect.POSTGRESQL, recover_errors=False)
        assert len(reparsed.statements) == 1


def test_mysql_conditional_comments_and_alter_variants() -> None:
    sql = """
    CREATE TABLE `orders` (`id` INT PRIMARY KEY, `code` VARCHAR(20));
    /*!50000 ALTER TABLE `orders` ADD COLUMN `note` VARCHAR(100) AFTER `code` */;
    ALTER TABLE `orders` RENAME COLUMN `note` TO `memo`, DROP COLUMN `code`;
    """
    res = parse_sql(sql, Dialect.MYSQL, recover_errors=False)
    assert len(res.statements) == 3
    assert isinstance(res.statements[1], AlterTableStmt)
    cat = build_catalog_from_sql(sql, Dialect.MYSQL)
    tbl = cat.require_table("orders")
    assert tbl.get_column("memo") is not None
    assert tbl.get_column("code") is None


@pytest.mark.parametrize(
    ("src", "dst", "expected_safety", "expect_loss"),
    [
        ("SMALLINT", "BIGINT", CastSafety.WIDENING_LOSSLESS, False),
        ("BIGINT", "SMALLINT", CastSafety.RANGE_OVERFLOW_RISK, True),
        ("DOUBLE PRECISION", "REAL", CastSafety.PRECISION_LOSS, True),
        ("DECIMAL(12,4)", "DECIMAL(16,6)", CastSafety.WIDENING_LOSSLESS, False),
        ("DECIMAL(12,4)", "DECIMAL(12,2)", CastSafety.PRECISION_LOSS, True),
        ("VARCHAR(32)", "TEXT", CastSafety.WIDENING_LOSSLESS, False),
        ("TEXT", "VARCHAR(32)", CastSafety.TRUNCATION_RISK, True),
        ("DATE", "TIMESTAMP", CastSafety.WIDENING_LOSSLESS, False),
        ("TIMESTAMP", "DATE", CastSafety.TRUNCATION_RISK, True),
        ("JSONB", "VARCHAR(50)", CastSafety.TRUNCATION_RISK, True),
        ("UUID", "INTEGER", CastSafety.INCOMPATIBLE, True),
    ],
)
def test_exhaustive_type_transition_lattice(
    src: str,
    dst: str,
    expected_safety: CastSafety,
    expect_loss: bool,
) -> None:
    t_src = parse_type_spec(src, Dialect.POSTGRESQL)
    t_dst = parse_type_spec(dst, Dialect.POSTGRESQL)
    res = evaluate_type_transition(t_src, t_dst, Dialect.POSTGRESQL)
    assert res.safety == expected_safety
    assert res.data_loss_risk is expect_loss


def test_cross_dialect_type_and_sql_transpilation_matrix() -> None:
    src_sql = "CREATE TABLE events (id BIGSERIAL PRIMARY KEY, payload JSONB, amount NUMERIC(14,2), active BOOLEAN);"
    for target in (Dialect.MYSQL, Dialect.SQLITE, Dialect.MSSQL, Dialect.ORACLE):
        tr = transpile_sql(src_sql, Dialect.POSTGRESQL, target)
        assert "CREATE TABLE" in tr.sql
        reparsed = parse_sql(tr.sql, target, recover_errors=False)
        assert len(reparsed.statements) == 1

    # Verify integer & enum coercion edge cases
    tiny = parse_type_spec("TINYINT", Dialect.MYSQL)
    assert not coerce_and_validate_value(300, tiny, strict=True).valid
    assert coerce_and_validate_value(300, tiny, strict=False).value == 127

    enum_t = parse_type_spec("ENUM('open','closed')", Dialect.MYSQL)
    assert coerce_and_validate_value("open", enum_t, strict=True).valid
    assert not coerce_and_validate_value("invalid", enum_t, strict=True).valid
    assert render_type_for_dialect(parse_type_spec("UUID", Dialect.POSTGRESQL), Dialect.MSSQL) == "UNIQUEIDENTIFIER"


def test_migration_ledger_checksum_tamper_and_html_report(tmp_path) -> None:
    ledger = MigrationLedger(dialect=Dialect.POSTGRESQL, name="prod")
    v1_sql = "CREATE TABLE users (id BIGINT PRIMARY KEY, email VARCHAR(120) NOT NULL);"
    v2_sql = "ALTER TABLE users ADD COLUMN role VARCHAR(32) DEFAULT 'member';"
    ledger.apply_revision("0001_init", v1_sql, description="Initial users table")
    ledger.apply_revision("0002_role", v2_sql, description="Add role column")

    ledger_file = tmp_path / "ledger.json"
    ledger.save(ledger_file)
    reloaded = MigrationLedger.load(ledger_file)
    assert len(reloaded.revisions) == 2

    # Tampered v1 script triggers checksum drift!
    audit_tamper = reloaded.audit_against_live_sql(
        v1_sql + "\n" + v2_sql,
        scripts_by_revision={"0001_init": v1_sql + " -- edited", "0002_role": v2_sql},
    )
    assert not audit_tamper.is_clean
    assert len(audit_tamper.checksum_mismatches) == 1

    # Rogue live column triggers live drift report!
    audit_live = reloaded.audit_against_live_sql(
        "CREATE TABLE users (id BIGINT PRIMARY KEY, email VARCHAR(120) NOT NULL, role VARCHAR(32) DEFAULT 'member', rogue_col INT);",
        scripts_by_revision={"0001_init": v1_sql, "0002_role": v2_sql},
    )
    assert not audit_live.is_clean
    assert audit_live.live_drift_report is not None
    assert audit_live.live_drift_report.has_changes

    # Verify CLI ledger subcommand + HTML report export
    rev_file = tmp_path / "0001.sql"
    rev_file.write_text(v1_sql, encoding="utf-8")
    cli_ledger = tmp_path / "cli_ledger.json"
    assert cli_main(["ledger", str(cli_ledger), "--record", str(rev_file), "--rev", "v1"]) == 0
    assert cli_main(["ledger", str(cli_ledger), "--audit-live", str(rev_file)]) == 0

    sc_res = run_scenario("fintech-ledger-precision")
    html_out = render_simulation_html(sc_res.simulation)
    assert "DriftGuard Simulation Report" in html_out
    assert "<svg" in html_out
    assert "https://" not in html_out
