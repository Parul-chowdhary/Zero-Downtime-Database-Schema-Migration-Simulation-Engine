"""Tests for multi-dialect SQL lexer, AST parser, transpiler, and catalog applier."""

from __future__ import annotations

from driftguard.core.types import Dialect
from driftguard.sql import (
    AlterTableStmt,
    CreateIndexStmt,
    CreateTableStmt,
    InsertStmt,
    SelectStmt,
    build_catalog_from_sql,
    format_sql,
    parse_sql,
    tokenize_sql,
    transpile_sql,
)


def test_postgresql_ddl_and_dml_parsing() -> None:
    sql = """
    CREATE TYPE order_status AS ENUM ('pending', 'paid', 'shipped');
    CREATE TABLE orders (
        id BIGSERIAL PRIMARY KEY,
        customer_id INT NOT NULL,
        amount DECIMAL(18,4) NOT NULL DEFAULT 0.00,
        status order_status NOT NULL DEFAULT 'pending',
        payload JSONB,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX CONCURRENTLY idx_orders_cust
        ON orders (customer_id, created_at DESC)
        INCLUDE (amount)
        WHERE status <> 'shipped';
    WITH recent AS (
        SELECT id, customer_id, amount,
               ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY created_at DESC) AS rn
        FROM orders
        WHERE payload->>'tier' = 'gold' AND amount > 100
    )
    SELECT id, customer_id, amount::TEXT FROM recent WHERE rn = 1;
    """
    res = parse_sql(sql, Dialect.POSTGRESQL, recover_errors=False)
    assert not res.has_errors
    assert len(res.statements) == 4
    assert isinstance(res.statements[1], CreateTableStmt)
    assert isinstance(res.statements[2], CreateIndexStmt)
    assert res.statements[2].concurrently is True
    assert isinstance(res.statements[3], SelectStmt)
    assert len(res.statements[3].ctes) == 1

    cat = build_catalog_from_sql(sql, Dialect.POSTGRESQL)
    orders = cat.require_table("orders")
    assert orders.require_column("amount").data_type.precision == 18
    assert orders.require_column("status").data_type.enum_values == ("pending", "paid", "shipped")
    assert len(orders.indexes) == 1
    assert orders.indexes[0].include_columns == ("amount",)


def test_mysql_dialect_quoting_alter_and_upsert() -> None:
    sql = """
    CREATE TABLE `users` (
        `id` BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        `email` VARCHAR(255) NOT NULL,
        `bio` TEXT,
        UNIQUE KEY `uq_email` (`email`)
    ) ENGINE=InnoDB CHARSET=utf8mb4;
    ALTER TABLE `users`
        ALGORITHM=INPLACE,
        LOCK=NONE,
        MODIFY COLUMN `email` VARCHAR(320) NOT NULL;
    INSERT INTO `users` (`email`, `bio`) VALUES ('a@b.com', 'hi')
        ON DUPLICATE KEY UPDATE `bio` = 'updated';
    """
    cat = build_catalog_from_sql(sql, Dialect.MYSQL)
    tbl = cat.require_table("users")
    assert tbl.require_column("email").data_type.length == 320
    assert tbl.engine == "InnoDB"

    parsed = parse_sql(sql, Dialect.MYSQL, recover_errors=False)
    assert isinstance(parsed.statements[1], AlterTableStmt)
    assert parsed.statements[1].algorithm == "INPLACE"
    assert isinstance(parsed.statements[2], InsertStmt)
    assert len(parsed.statements[2].on_duplicate_update) == 1


def test_mssql_brackets_go_batch_and_top() -> None:
    sql = """
    CREATE TABLE [dbo].[Events] (
        [Id] INT IDENTITY(1,1) PRIMARY KEY,
        [Payload] NVARCHAR(MAX) NOT NULL
    );
    GO
    SELECT TOP (10) [Id], [Payload]
    FROM [dbo].[Events] WITH (NOLOCK)
    WHERE [Id] >= 5
    ORDER BY [Id] DESC;
    """
    res = parse_sql(sql, Dialect.MSSQL, recover_errors=False)
    assert len(res.statements) == 2
    assert isinstance(res.statements[1], SelectStmt)
    assert res.statements[1].top_count is not None

    cat = build_catalog_from_sql(sql, Dialect.MSSQL)
    ev = cat.require_table("Events", schema="dbo")
    assert ev.require_column("Id").identity is True


def test_oracle_and_sqlite_dialects_and_transpile() -> None:
    ora_sql = """
    CREATE TABLE ACCOUNTS (
        ID NUMBER(19) PRIMARY KEY,
        BALANCE NUMBER(14,2) NOT NULL,
        CODE VARCHAR2(32) NOT NULL
    );
    ALTER TABLE ACCOUNTS ADD CONSTRAINT CHK_BAL CHECK (BALANCE >= 0) NOVALIDATE;
    """
    cat = build_catalog_from_sql(ora_sql, Dialect.ORACLE)
    acc = cat.require_table("ACCOUNTS")
    assert acc.require_column("BALANCE").data_type.precision == 14
    assert acc.get_constraint("CHK_BAL").validated is False

    tr = transpile_sql(
        "SELECT id, payload::TEXT FROM orders WHERE status ILIKE '%paid%' LIMIT 5;",
        Dialect.POSTGRESQL,
        Dialect.SQLITE,
    )
    assert "CAST" in tr.sql
    assert "ILIKE" not in tr.sql

    # Verify PostgreSQL dollar-quoted strings and statement error recovery
    toks = tokenize_sql("SELECT $$hello 'world'$$;", Dialect.POSTGRESQL)
    assert any(t.value == "hello 'world'" for t in toks)

    broken = parse_sql("CREATE TABLE good (id INT); SELECT FROM WHERE; CREATE TABLE good2 (id INT);", Dialect.POSTGRESQL)
    assert broken.has_errors
    assert len(broken.statements) == 3
    assert "CREATE TABLE" in format_sql(broken.statements[0], Dialect.POSTGRESQL, pretty=False)
