"""Tests for driftguard.core: types, catalog, config, errors, and metrics."""

from __future__ import annotations

import decimal

from driftguard.core import (
    CastSafety,
    ColumnDef,
    ConstraintDef,
    ConstraintKind,
    DatabaseCatalog,
    Dialect,
    EngineConfig,
    LatencyTracker,
    SafetyProfile,
    SourceSpan,
    TableDef,
    coerce_and_validate_value,
    evaluate_type_transition,
    parse_type_spec,
    render_type_for_dialect,
)


def test_type_parsing_and_dialect_rendering() -> None:
    dec = parse_type_spec("DECIMAL(18, 4)", Dialect.POSTGRESQL)
    assert dec.precision == 18
    assert dec.scale == 4
    assert render_type_for_dialect(dec, Dialect.ORACLE) == "NUMBER(18,4)"

    arr = parse_type_spec("INT[]", Dialect.POSTGRESQL)
    assert arr.element_type is not None
    assert render_type_for_dialect(arr, Dialect.POSTGRESQL) == "INT[]"
    assert render_type_for_dialect(arr, Dialect.MYSQL) == "JSON"


def test_type_transition_data_loss_and_rewrites() -> None:
    v50 = parse_type_spec("VARCHAR(50)", Dialect.POSTGRESQL)
    v100 = parse_type_spec("VARCHAR(100)", Dialect.POSTGRESQL)
    res_pg = evaluate_type_transition(v50, v100, Dialect.POSTGRESQL)
    assert not res_pg.data_loss_risk
    assert not res_pg.requires_table_rewrite

    # MySQL InnoDB 1-byte -> 2-byte length prefix crossing at 255 bytes (64 * 4 = 256 in utf8mb4)
    my50 = parse_type_spec("VARCHAR(50)", Dialect.MYSQL, charset="utf8mb4")
    my100 = parse_type_spec("VARCHAR(100)", Dialect.MYSQL, charset="utf8mb4")
    res_my = evaluate_type_transition(my50, my100, Dialect.MYSQL)
    assert not res_my.data_loss_risk
    assert res_my.requires_table_rewrite

    narrow = evaluate_type_transition(v100, v50, Dialect.POSTGRESQL)
    assert narrow.safety == CastSafety.TRUNCATION_RISK
    assert narrow.data_loss_risk

    tz = parse_type_spec("TIMESTAMPTZ", Dialect.POSTGRESQL)
    naive = parse_type_spec("TIMESTAMP", Dialect.POSTGRESQL)
    tz_res = evaluate_type_transition(tz, naive, Dialect.POSTGRESQL)
    assert tz_res.safety == CastSafety.TIMEZONE_LOSS
    assert tz_res.data_loss_risk


def test_strict_and_permissive_value_coercion() -> None:
    dec = parse_type_spec("DECIMAL(8,2)", Dialect.POSTGRESQL)
    ok = coerce_and_validate_value("123.456", dec, strict=True)
    assert ok.valid
    assert ok.precision_lost
    assert ok.value == decimal.Decimal("123.46")

    ovf = coerce_and_validate_value("99999999.99", dec, strict=True)
    assert not ovf.valid
    assert ovf.overflow

    v5 = parse_type_spec("VARCHAR(5)", Dialect.POSTGRESQL)
    trunc_err = coerce_and_validate_value("hello world", v5, strict=True)
    assert not trunc_err.valid
    trunc_warn = coerce_and_validate_value("hello world", v5, strict=False)
    assert trunc_warn.valid and trunc_warn.truncated and trunc_warn.value == "hello"


def test_catalog_topological_order_and_fingerprint() -> None:
    cat = DatabaseCatalog(name="test", dialect=Dialect.POSTGRESQL)
    users = TableDef(
        name="users",
        columns=[ColumnDef(name="id", data_type=parse_type_spec("BIGINT"), nullable=False)],
        constraints=[ConstraintDef(name="pk_users", kind=ConstraintKind.PRIMARY_KEY, columns=("id",))],
    )
    orders = TableDef(
        name="orders",
        columns=[
            ColumnDef(name="id", data_type=parse_type_spec("BIGINT"), nullable=False),
            ColumnDef(name="user_id", data_type=parse_type_spec("BIGINT"), nullable=False),
        ],
        constraints=[
            ConstraintDef(name="pk_orders", kind=ConstraintKind.PRIMARY_KEY, columns=("id",)),
            ConstraintDef(
                name="fk_orders_user",
                kind=ConstraintKind.FOREIGN_KEY,
                columns=("user_id",),
                ref_table="users",
                ref_columns=("id",),
            ),
        ],
    )
    # Add child first to ensure topological sort puts users before orders
    cat.add_table(orders)
    cat.add_table(users)
    order, cycles = cat.topological_table_order()
    assert not cycles
    assert order.index("public.users") < order.index("public.orders")

    fp1 = cat.canonical_fingerprint()
    cloned = cat.clone()
    assert cloned.canonical_fingerprint() == fp1
    cloned.require_table("orders").columns.append(
        ColumnDef(name="note", data_type=parse_type_spec("TEXT"))
    )
    assert cloned.canonical_fingerprint() != fp1


def test_config_profiles_metrics_and_spans() -> None:
    strict_cfg = EngineConfig.for_profile(SafetyProfile.STRICT, dialect="mysql")
    assert strict_cfg.dialect == Dialect.MYSQL
    assert strict_cfg.lock_policy.max_exclusive_lock_ms == 50.0

    tracker = LatencyTracker()
    tracker.extend([10.0, 20.0, 30.0, 40.0, 50.0])
    assert tracker.percentile(50) == 30.0
    assert tracker.summary()["max_ms"] == 50.0

    span = SourceSpan(line=2, column=8, offset=15, length=6, source_text="SELECT 1;\nSELECT bad_col FROM t;")
    snippet = span.format_snippet()
    assert "bad_col" in snippet
    assert "^" in snippet
