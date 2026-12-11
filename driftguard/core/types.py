"""Cross-dialect SQL type system, compatibility lattice, and value validation.

Provides normalized representation of SQL column types across PostgreSQL, MySQL,
SQLite, MSSQL, and Oracle, evaluates schema transitions for data-loss and
table-rewrite risks, and enforces strict runtime value coercion/validation.
"""

from __future__ import annotations

import datetime
import decimal
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Dialect(StrEnum):
    """Supported SQL database dialects."""

    POSTGRESQL = "postgresql"
    MYSQL = "mysql"
    SQLITE = "sqlite"
    MSSQL = "mssql"
    ORACLE = "oracle"

    @classmethod
    def parse(cls, value: str) -> Dialect:
        """Normalize common dialect aliases to canonical Dialect enum."""
        norm = value.strip().lower()
        aliases = {
            "pg": cls.POSTGRESQL,
            "postgres": cls.POSTGRESQL,
            "postgresql": cls.POSTGRESQL,
            "mysql": cls.MYSQL,
            "mariadb": cls.MYSQL,
            "sqlite": cls.SQLITE,
            "sqlite3": cls.SQLITE,
            "mssql": cls.MSSQL,
            "tsql": cls.MSSQL,
            "sqlserver": cls.MSSQL,
            "oracle": cls.ORACLE,
            "oracledb": cls.ORACLE,
            "plsql": cls.ORACLE,
        }
        if norm in aliases:
            return aliases[norm]
        raise ValueError(f"Unsupported SQL dialect: {value!r}")


class TypeCategory(StrEnum):
    """Canonical semantic categories of SQL types."""

    INTEGER = "integer"
    FLOAT = "float"
    DECIMAL = "decimal"
    STRING = "string"
    BINARY = "binary"
    BOOLEAN = "boolean"
    DATE = "date"
    TIME = "time"
    TIMESTAMP = "timestamp"
    INTERVAL = "interval"
    UUID = "uuid"
    JSON = "json"
    ARRAY = "array"
    ENUM = "enum"
    SPATIAL = "spatial"
    NETWORK = "network"
    BIT = "bit"
    UNKNOWN = "unknown"


class CastSafety(StrEnum):
    """Classification of schema column type transitions."""

    IDENTICAL = "identical"
    WIDENING_LOSSLESS = "widening_lossless"
    REQUIRES_VALIDATION = "requires_validation"
    PRECISION_LOSS = "precision_loss"
    TRUNCATION_RISK = "truncation_risk"
    RANGE_OVERFLOW_RISK = "range_overflow_risk"
    ENCODING_LOSS = "encoding_loss"
    TIMEZONE_LOSS = "timezone_loss"
    INCOMPATIBLE = "incompatible"

    @property
    def has_data_loss_risk(self) -> bool:
        """Return True when transition can silently drop or corrupt data."""
        return self in {
            CastSafety.PRECISION_LOSS,
            CastSafety.TRUNCATION_RISK,
            CastSafety.RANGE_OVERFLOW_RISK,
            CastSafety.ENCODING_LOSS,
            CastSafety.TIMEZONE_LOSS,
            CastSafety.INCOMPATIBLE,
        }


@dataclass(frozen=True, slots=True)
class DataType:
    """Normalized representation of a SQL column or expression data type."""

    category: TypeCategory
    raw_name: str
    dialect: Dialect = Dialect.POSTGRESQL
    length: int | None = None
    precision: int | None = None
    scale: int | None = None
    unsigned: bool = False
    with_timezone: bool = False
    bit_width: int | None = None
    is_unbounded: bool = False
    is_fixed_length: bool = False
    element_type: DataType | None = None
    enum_name: str | None = None
    enum_values: tuple[str, ...] = ()
    charset: str | None = None
    collation: str | None = None
    is_serial: bool = False

    def numeric_bounds(self) -> tuple[int, int] | None:
        """Return exact inclusive (min, max) bounds for integer types."""
        if self.category != TypeCategory.INTEGER:
            return None
        bits = self.bit_width or 32
        if self.unsigned:
            return (0, (1 << bits) - 1)
        half = 1 << (bits - 1)
        return (-half, half - 1)

    def effective_decimal_digits(self) -> tuple[int, int]:
        """Return effective (precision, scale) defaults when unspecified."""
        p = self.precision if self.precision is not None else 38
        s = self.scale if self.scale is not None else 0
        return (p, s)

    def charset_rank(self) -> int:
        """Return encoding expressiveness rank (higher = broader Unicode support)."""
        if not self.charset:
            # Modern defaults: PG/SQLite/NVARCHAR support full UTF-8/UTF-16
            if self.raw_name.startswith("N") or self.dialect in {
                Dialect.POSTGRESQL,
                Dialect.SQLITE,
            }:
                return 4
            return 3
        cs = self.charset.lower().replace("-", "")
        if cs in {"utf8mb4", "utf8", "utf16", "utf32", "al32utf8"}:
            return 4
        if cs in {"utf8mb3"}:
            return 3
        if cs in {"latin1", "iso88591", "cp1252", "we8mswin1252"}:
            return 2
        if cs in {"ascii", "us7ascii"}:
            return 1
        return 2

    def canonical_sql(self) -> str:
        """Render a canonical normalized SQL type signature."""
        if self.category == TypeCategory.ARRAY and self.element_type is not None:
            return f"{self.element_type.canonical_sql()}[]"
        base = self.raw_name.upper()
        if self.category == TypeCategory.DECIMAL:
            if self.precision is not None and self.scale is not None:
                return f"{base}({self.precision},{self.scale})"
            if self.precision is not None:
                return f"{base}({self.precision})"
            return base
        if self.length is not None:
            return f"{base}({self.length})"
        if self.is_unbounded and base in {"VARCHAR", "NVARCHAR", "VARBINARY"}:
            return f"{base}(MAX)"
        if self.category == TypeCategory.TIMESTAMP and self.with_timezone:
            return "TIMESTAMPTZ"
        if self.category == TypeCategory.INTEGER and self.unsigned:
            return f"{base} UNSIGNED"
        return base

    def to_dict(self) -> dict[str, Any]:
        """Serialize DataType into a JSON-compatible dictionary."""
        return {
            "category": self.category.value,
            "raw_name": self.raw_name,
            "dialect": self.dialect.value,
            "length": self.length,
            "precision": self.precision,
            "scale": self.scale,
            "unsigned": self.unsigned,
            "with_timezone": self.with_timezone,
            "bit_width": self.bit_width,
            "is_unbounded": self.is_unbounded,
            "is_fixed_length": self.is_fixed_length,
            "element_type": self.element_type.to_dict() if self.element_type else None,
            "enum_name": self.enum_name,
            "enum_values": list(self.enum_values),
            "charset": self.charset,
            "collation": self.collation,
            "is_serial": self.is_serial,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataType:
        """Deserialize DataType from dictionary."""
        elem = data.get("element_type")
        return cls(
            category=TypeCategory(data["category"]),
            raw_name=data["raw_name"],
            dialect=Dialect(data.get("dialect", Dialect.POSTGRESQL.value)),
            length=data.get("length"),
            precision=data.get("precision"),
            scale=data.get("scale"),
            unsigned=bool(data.get("unsigned", False)),
            with_timezone=bool(data.get("with_timezone", False)),
            bit_width=data.get("bit_width"),
            is_unbounded=bool(data.get("is_unbounded", False)),
            is_fixed_length=bool(data.get("is_fixed_length", False)),
            element_type=cls.from_dict(elem) if isinstance(elem, dict) else None,
            enum_name=data.get("enum_name"),
            enum_values=tuple(data.get("enum_values", ())),
            charset=data.get("charset"),
            collation=data.get("collation"),
            is_serial=bool(data.get("is_serial", False)),
        )


@dataclass(frozen=True, slots=True)
class TypeCompatibilityResult:
    """Detailed assessment of migrating a column from source type to target type."""

    safety: CastSafety
    data_loss_risk: bool
    requires_table_rewrite: bool
    rewrite_reason: str
    summary: str
    edge_cases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment to JSON dictionary."""
        return {
            "safety": self.safety.value,
            "data_loss_risk": self.data_loss_risk,
            "requires_table_rewrite": self.requires_table_rewrite,
            "rewrite_reason": self.rewrite_reason,
            "summary": self.summary,
            "edge_cases": list(self.edge_cases),
        }


@dataclass(frozen=True, slots=True)
class ValueCoercionResult:
    """Result of coercing and validating a concrete Python value against a SQL DataType."""

    valid: bool
    value: Any
    truncated: bool = False
    precision_lost: bool = False
    timezone_stripped: bool = False
    overflow: bool = False
    error_reason: str | None = None


_INT_BITS_MAP: dict[str, tuple[int, bool]] = {
    "TINYINT": (8, False),
    "INT1": (8, False),
    "SMALLINT": (16, False),
    "INT2": (16, False),
    "SMALLSERIAL": (16, True),
    "MEDIUMINT": (24, False),
    "INT3": (24, False),
    "INT": (32, False),
    "INTEGER": (32, False),
    "INT4": (32, False),
    "SERIAL": (32, True),
    "BIGINT": (64, False),
    "INT8": (64, False),
    "BIGSERIAL": (64, True),
    "HUGEINT": (128, False),
}

_FLOAT_BITS_MAP: dict[str, int] = {
    "REAL": 32,
    "FLOAT4": 32,
    "FLOAT": 64,
    "DOUBLE": 64,
    "DOUBLE PRECISION": 64,
    "FLOAT8": 64,
    "BINARY_FLOAT": 32,
    "BINARY_DOUBLE": 64,
}

_TYPE_SPEC_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_ ]*?)\s*(?:\(\s*([^)]+)\s*\))?\s*"
    r"(UNSIGNED|SIGNED|WITH\s+TIME\s+ZONE|WITHOUT\s+TIME\s+ZONE)?\s*(\[\s*\])?\s*$",
    re.IGNORECASE,
)


def parse_type_spec(
    raw: str,
    dialect: Dialect = Dialect.POSTGRESQL,
    *,
    charset: str | None = None,
    collation: str | None = None,
) -> DataType:
    """Parse a SQL type string (e.g. 'DECIMAL(12,4)', 'VARCHAR(255)', 'INT[]') into DataType."""
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return DataType(category=TypeCategory.UNKNOWN, raw_name="UNKNOWN", dialect=dialect)

    if cleaned.endswith("[]"):
        inner = parse_type_spec(cleaned[:-2], dialect, charset=charset, collation=collation)
        return DataType(
            category=TypeCategory.ARRAY,
            raw_name="ARRAY",
            dialect=dialect,
            element_type=inner,
            charset=charset,
            collation=collation,
        )

    match = _TYPE_SPEC_RE.match(cleaned)
    if not match:
        return DataType(
            category=TypeCategory.UNKNOWN,
            raw_name=cleaned.upper(),
            dialect=dialect,
            charset=charset,
            collation=collation,
        )

    base_name = " ".join(match.group(1).upper().split())
    params_str = match.group(2)
    modifier = " ".join(match.group(3).upper().split()) if match.group(3) else ""
    is_array = bool(match.group(4))

    unsigned = modifier == "UNSIGNED"
    if base_name.endswith(" UNSIGNED"):
        unsigned = True
        base_name = base_name[: -len(" UNSIGNED")].strip()

    with_tz = modifier == "WITH TIME ZONE" or base_name in {
        "TIMESTAMPTZ",
        "TIMETZ",
        "DATETIMEOFFSET",
        "TIMESTAMP WITH TIME ZONE",
        "TIME WITH TIME ZONE",
    }

    params: list[str] = []
    if params_str:
        params = [p.strip() for p in params_str.split(",") if p.strip()]

    def _int_param(idx: int) -> int | None:
        if idx < len(params) and params[idx].isdigit():
            return int(params[idx])
        return None

    dtype = _build_data_type(
        base_name=base_name,
        params=params,
        int_param=_int_param,
        dialect=dialect,
        unsigned=unsigned,
        with_tz=with_tz,
        charset=charset,
        collation=collation,
    )

    if is_array:
        return DataType(
            category=TypeCategory.ARRAY,
            raw_name="ARRAY",
            dialect=dialect,
            element_type=dtype,
            charset=charset,
            collation=collation,
        )
    return dtype


def _build_data_type(
    *,
    base_name: str,
    params: list[str],
    int_param: Any,
    dialect: Dialect,
    unsigned: bool,
    with_tz: bool,
    charset: str | None,
    collation: str | None,
) -> DataType:
    """Resolve normalized DataType fields from parsed SQL type tokens."""
    if base_name in _INT_BITS_MAP:
        bits, is_serial = _INT_BITS_MAP[base_name]
        return DataType(
            category=TypeCategory.INTEGER,
            raw_name=base_name,
            dialect=dialect,
            bit_width=bits,
            unsigned=unsigned,
            is_serial=is_serial,
        )

    if base_name in _FLOAT_BITS_MAP:
        bits = _FLOAT_BITS_MAP[base_name]
        if base_name == "FLOAT" and params and params[0].isdigit():
            bits = 32 if int(params[0]) <= 24 else 64
        return DataType(
            category=TypeCategory.FLOAT,
            raw_name=base_name,
            dialect=dialect,
            bit_width=bits,
            precision=int_param(0),
            unsigned=unsigned,
        )

    if base_name in {"DECIMAL", "NUMERIC", "NUMBER", "MONEY", "SMALLMONEY"}:
        if base_name == "MONEY":
            p, s = 19, 4
        elif base_name == "SMALLMONEY":
            p, s = 10, 4
        else:
            p = int_param(0)
            s = int_param(1) if len(params) > 1 else (0 if p is not None else None)
        return DataType(
            category=TypeCategory.DECIMAL,
            raw_name=base_name,
            dialect=dialect,
            precision=p,
            scale=s,
            unsigned=unsigned,
        )

    if base_name in {"BOOL", "BOOLEAN"}:
        return DataType(category=TypeCategory.BOOLEAN, raw_name="BOOLEAN", dialect=dialect, bit_width=1)

    if base_name == "BIT":
        length = int_param(0)
        if length is None or length == 1:
            return DataType(
                category=TypeCategory.BIT if dialect != Dialect.MSSQL else TypeCategory.BOOLEAN,
                raw_name="BIT",
                dialect=dialect,
                length=length or 1,
                bit_width=length or 1,
            )
        return DataType(category=TypeCategory.BIT, raw_name="BIT", dialect=dialect, length=length, bit_width=length)

    if base_name in {"CHAR", "NCHAR", "BPCHAR", "CHARACTER"}:
        return DataType(
            category=TypeCategory.STRING,
            raw_name=base_name,
            dialect=dialect,
            length=int_param(0) or 1,
            is_fixed_length=True,
            charset=charset,
            collation=collation,
        )

    if base_name in {"VARCHAR", "VARCHAR2", "NVARCHAR", "NVARCHAR2", "CHARACTER VARYING"}:
        is_max = bool(params and params[0].upper() == "MAX")
        length = None if is_max else int_param(0)
        return DataType(
            category=TypeCategory.STRING,
            raw_name=base_name,
            dialect=dialect,
            length=length,
            is_unbounded=is_max or length is None,
            charset=charset,
            collation=collation,
        )

    if base_name in {"TEXT", "TINYTEXT", "MEDIUMTEXT", "LONGTEXT", "CLOB", "NCLOB", "CITEXT"}:
        max_len_map = {"TINYTEXT": 255, "MEDIUMTEXT": 16_777_215}
        length = max_len_map.get(base_name)
        return DataType(
            category=TypeCategory.STRING,
            raw_name=base_name,
            dialect=dialect,
            length=length,
            is_unbounded=length is None,
            charset=charset,
            collation=collation,
        )

    if base_name in {"BINARY", "VARBINARY", "BYTEA", "BLOB", "TINYBLOB", "MEDIUMBLOB", "LONGBLOB", "RAW", "LONG RAW"}:
        is_max = bool(params and params[0].upper() == "MAX")
        length = None if is_max else int_param(0)
        unbounded = is_max or base_name in {"BYTEA", "BLOB", "LONGBLOB"} or (base_name == "VARBINARY" and length is None)
        return DataType(
            category=TypeCategory.BINARY,
            raw_name=base_name,
            dialect=dialect,
            length=length,
            is_fixed_length=base_name == "BINARY",
            is_unbounded=unbounded,
        )

    if base_name == "DATE":
        return DataType(category=TypeCategory.DATE, raw_name="DATE", dialect=dialect)

    if base_name in {"TIME", "TIMETZ", "TIME WITH TIME ZONE", "TIME WITHOUT TIME ZONE"}:
        return DataType(
            category=TypeCategory.TIME,
            raw_name=base_name,
            dialect=dialect,
            precision=int_param(0),
            with_timezone=with_tz,
        )

    if base_name in {
        "TIMESTAMP",
        "TIMESTAMPTZ",
        "DATETIME",
        "DATETIME2",
        "SMALLDATETIME",
        "DATETIMEOFFSET",
        "TIMESTAMP WITH TIME ZONE",
        "TIMESTAMP WITHOUT TIME ZONE",
        "TIMESTAMP WITH LOCAL TIME ZONE",
    }:
        return DataType(
            category=TypeCategory.TIMESTAMP,
            raw_name=base_name,
            dialect=dialect,
            precision=int_param(0),
            with_timezone=with_tz or "LOCAL TIME ZONE" in base_name,
        )

    if base_name.startswith("INTERVAL"):
        return DataType(category=TypeCategory.INTERVAL, raw_name=base_name, dialect=dialect, precision=int_param(0))

    if base_name in {"UUID", "UNIQUEIDENTIFIER"}:
        return DataType(category=TypeCategory.UUID, raw_name=base_name, dialect=dialect, length=36)

    if base_name in {"JSON", "JSONB"}:
        return DataType(category=TypeCategory.JSON, raw_name=base_name, dialect=dialect, is_unbounded=True)

    if base_name in {"ENUM", "SET"}:
        enum_vals = tuple(p.strip().strip("'\"") for p in params)
        return DataType(
            category=TypeCategory.ENUM,
            raw_name=base_name,
            dialect=dialect,
            enum_values=enum_vals,
        )

    if base_name in {"INET", "CIDR", "MACADDR", "MACADDR8"}:
        return DataType(category=TypeCategory.NETWORK, raw_name=base_name, dialect=dialect)

    if base_name in {"GEOMETRY", "GEOGRAPHY", "POINT", "POLYGON", "LINESTRING"}:
        return DataType(category=TypeCategory.SPATIAL, raw_name=base_name, dialect=dialect)

    return DataType(
        category=TypeCategory.UNKNOWN,
        raw_name=base_name,
        dialect=dialect,
        length=int_param(0),
        precision=int_param(0),
        scale=int_param(1) if len(params) > 1 else None,
        charset=charset,
        collation=collation,
    )


def render_type_for_dialect(dtype: DataType, target: Dialect) -> str:
    """Translate a normalized DataType into idiomatic SQL for the target dialect."""
    if dtype.category == TypeCategory.ARRAY and dtype.element_type is not None:
        inner = render_type_for_dialect(dtype.element_type, target)
        if target == Dialect.POSTGRESQL:
            return f"{inner}[]"
        return "JSON" if target == Dialect.MYSQL else "TEXT"

    cat = dtype.category
    if cat == TypeCategory.INTEGER:
        bits = dtype.bit_width or 32
        if dtype.is_serial and target == Dialect.POSTGRESQL:
            return {16: "SMALLSERIAL", 32: "SERIAL", 64: "BIGSERIAL"}.get(bits, "SERIAL")
        if target == Dialect.ORACLE:
            return {8: "NUMBER(3)", 16: "NUMBER(5)", 32: "NUMBER(10)", 64: "NUMBER(19)"}.get(bits, "NUMBER(10)")
        if target == Dialect.SQLITE:
            return "INTEGER"
        suffix = " UNSIGNED" if dtype.unsigned and target == Dialect.MYSQL else ""
        if bits <= 8:
            return ("TINYINT" if target in {Dialect.MYSQL, Dialect.MSSQL} else "SMALLINT") + suffix
        if bits <= 16:
            return "SMALLINT" + suffix
        if bits <= 32:
            return "INT" + suffix
        return "BIGINT" + suffix

    if cat == TypeCategory.FLOAT:
        bits = dtype.bit_width or 64
        if target == Dialect.POSTGRESQL:
            return "REAL" if bits <= 32 else "DOUBLE PRECISION"
        if target == Dialect.MYSQL:
            return "FLOAT" if bits <= 32 else "DOUBLE"
        if target == Dialect.SQLITE:
            return "REAL"
        if target == Dialect.ORACLE:
            return "BINARY_FLOAT" if bits <= 32 else "BINARY_DOUBLE"
        return "REAL" if bits <= 32 else "FLOAT"

    if cat == TypeCategory.DECIMAL:
        p, s = dtype.precision, dtype.scale
        kw = "NUMBER" if target == Dialect.ORACLE else "DECIMAL"
        if p is not None and s is not None:
            return f"{kw}({p},{s})"
        if p is not None:
            return f"{kw}({p})"
        return "NUMERIC" if target == Dialect.POSTGRESQL else kw

    if cat == TypeCategory.BOOLEAN:
        if target in {Dialect.POSTGRESQL, Dialect.SQLITE}:
            return "BOOLEAN"
        if target == Dialect.MYSQL:
            return "TINYINT(1)"
        if target == Dialect.MSSQL:
            return "BIT"
        return "NUMBER(1)"

    if cat == TypeCategory.STRING:
        if dtype.is_unbounded or dtype.length is None:
            if target == Dialect.POSTGRESQL or target == Dialect.SQLITE:
                return "TEXT"
            if target == Dialect.MYSQL:
                return "LONGTEXT" if dtype.raw_name in {"LONGTEXT", "CLOB"} else "TEXT"
            if target == Dialect.MSSQL:
                return "NVARCHAR(MAX)"
            return "CLOB"
        kw = "CHAR" if dtype.is_fixed_length else (
            "VARCHAR2" if target == Dialect.ORACLE else ("NVARCHAR" if target == Dialect.MSSQL else "VARCHAR")
        )
        return f"{kw}({dtype.length})"

    if cat == TypeCategory.BINARY:
        if target == Dialect.POSTGRESQL:
            return "BYTEA"
        if target == Dialect.SQLITE:
            return "BLOB"
        if target == Dialect.ORACLE:
            return "BLOB" if dtype.is_unbounded else f"RAW({dtype.length or 2000})"
        if target == Dialect.MSSQL:
            return "VARBINARY(MAX)" if dtype.is_unbounded else f"VARBINARY({dtype.length or 255})"
        return "LONGBLOB" if dtype.is_unbounded else f"VARBINARY({dtype.length or 255})"

    if cat == TypeCategory.DATE:
        return "DATE"

    if cat == TypeCategory.TIME:
        if target == Dialect.POSTGRESQL:
            return "TIMETZ" if dtype.with_timezone else "TIME"
        if target == Dialect.ORACLE:
            return "VARCHAR2(32)"
        return "TIME"

    if cat == TypeCategory.TIMESTAMP:
        if target == Dialect.POSTGRESQL:
            return "TIMESTAMPTZ" if dtype.with_timezone else "TIMESTAMP"
        if target == Dialect.MYSQL:
            return "DATETIME(6)" if dtype.precision == 6 else "DATETIME"
        if target == Dialect.MSSQL:
            return "DATETIMEOFFSET" if dtype.with_timezone else "DATETIME2"
        if target == Dialect.ORACLE:
            return "TIMESTAMP WITH TIME ZONE" if dtype.with_timezone else "TIMESTAMP"
        return "TEXT"

    if cat == TypeCategory.UUID:
        if target == Dialect.POSTGRESQL:
            return "UUID"
        if target == Dialect.MSSQL:
            return "UNIQUEIDENTIFIER"
        if target == Dialect.MYSQL:
            return "CHAR(36)"
        return "VARCHAR2(36)" if target == Dialect.ORACLE else "TEXT"

    if cat == TypeCategory.JSON:
        if target == Dialect.POSTGRESQL:
            return "JSONB" if dtype.raw_name == "JSONB" else "JSON"
        if target == Dialect.MYSQL:
            return "JSON"
        if target == Dialect.ORACLE:
            return "CLOB"
        return "NVARCHAR(MAX)" if target == Dialect.MSSQL else "TEXT"

    if cat == TypeCategory.ENUM:
        if target == Dialect.MYSQL and dtype.enum_values:
            vals = ", ".join(f"'{v}'" for v in dtype.enum_values)
            return f"ENUM({vals})"
        if target == Dialect.POSTGRESQL and dtype.enum_name:
            return dtype.enum_name
        return "VARCHAR(64)"

    return dtype.canonical_sql()


def evaluate_type_transition(
    src: DataType,
    dst: DataType,
    dialect: Dialect = Dialect.POSTGRESQL,
) -> TypeCompatibilityResult:
    """Evaluate safety, data-loss risks, and table rewrite behavior for ALTER COLUMN TYPE."""
    if src.canonical_sql() == dst.canonical_sql() and src.charset_rank() == dst.charset_rank():
        return TypeCompatibilityResult(
            safety=CastSafety.IDENTICAL,
            data_loss_risk=False,
            requires_table_rewrite=False,
            rewrite_reason="Column type unchanged.",
            summary=f"Identical type {src.canonical_sql()}.",
        )

    # Encoding / Charset narrowing check
    if src.category == TypeCategory.STRING and dst.category == TypeCategory.STRING:
        return _eval_string_to_string(src, dst, dialect)

    if src.category == TypeCategory.INTEGER and dst.category == TypeCategory.INTEGER:
        return _eval_int_to_int(src, dst, dialect)

    if src.category == TypeCategory.DECIMAL and dst.category == TypeCategory.DECIMAL:
        return _eval_decimal_to_decimal(src, dst, dialect)

    if src.category == TypeCategory.FLOAT and dst.category == TypeCategory.FLOAT:
        src_bits = src.bit_width or 64
        dst_bits = dst.bit_width or 64
        if dst_bits >= src_bits:
            rewrite = src_bits != dst_bits and dialect != Dialect.SQLITE
            return TypeCompatibilityResult(
                safety=CastSafety.WIDENING_LOSSLESS if dst_bits > src_bits else CastSafety.IDENTICAL,
                data_loss_risk=False,
                requires_table_rewrite=rewrite,
                rewrite_reason="Binary floating-point width change requires page rewrite." if rewrite else "No rewrite.",
                summary=f"Widening float {src_bits}-bit -> {dst_bits}-bit.",
            )
        return TypeCompatibilityResult(
            safety=CastSafety.PRECISION_LOSS,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Narrowing float width requires table rewrite and precision rounding.",
            summary=f"Narrowing float {src_bits}-bit -> {dst_bits}-bit risks precision loss and infinity overflow.",
            edge_cases=("1e300 -> Inf", "0.12345678901234 -> 0.12345679"),
        )

    if src.category == TypeCategory.INTEGER and dst.category in {TypeCategory.DECIMAL, TypeCategory.FLOAT}:
        return _eval_int_to_decimal_or_float(src, dst)

    if src.category in {TypeCategory.DECIMAL, TypeCategory.FLOAT} and dst.category == TypeCategory.INTEGER:
        return TypeCompatibilityResult(
            safety=CastSafety.PRECISION_LOSS,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Converting fractional numeric type to integer rewrites table and truncates decimals.",
            summary=f"{src.canonical_sql()} -> {dst.canonical_sql()} truncates fractional digits and may overflow.",
            edge_cases=("12.99 -> 12 or 13 (dialect-dependent rounding)", "1e25 -> integer overflow"),
        )

    if src.category == TypeCategory.TIMESTAMP and dst.category == TypeCategory.TIMESTAMP:
        return _eval_timestamp_to_timestamp(src, dst, dialect)

    if src.category == TypeCategory.TIMESTAMP and dst.category == TypeCategory.DATE:
        return TypeCompatibilityResult(
            safety=CastSafety.TRUNCATION_RISK,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Dropping time-of-day component rewrites rows.",
            summary="TIMESTAMP -> DATE silently strips hours, minutes, seconds, and timezone offset.",
            edge_cases=("2026-12-11T23:59:59Z -> 2026-12-11",),
        )

    if src.category == TypeCategory.DATE and dst.category == TypeCategory.TIMESTAMP:
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS,
            data_loss_risk=False,
            requires_table_rewrite=dialect in {Dialect.POSTGRESQL, Dialect.MYSQL, Dialect.MSSQL},
            rewrite_reason="On-disk storage representation changes from 4-byte date to 8-byte timestamp.",
            summary="DATE -> TIMESTAMP is lossless (defaults time to 00:00:00) but triggers table rewrite.",
        )

    if src.category == TypeCategory.JSON and dst.category == TypeCategory.STRING:
        if dst.length is not None:
            return TypeCompatibilityResult(
                safety=CastSafety.TRUNCATION_RISK,
                data_loss_risk=True,
                requires_table_rewrite=True,
                rewrite_reason="Bounded string conversion requires rewrite and length verification.",
                summary=f"JSON -> {dst.canonical_sql()} risks truncating JSON payloads exceeding {dst.length} chars.",
            )
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS,
            data_loss_risk=False,
            requires_table_rewrite=dialect == Dialect.POSTGRESQL,
            rewrite_reason="JSONB binary representation to TEXT requires table rewrite.",
            summary="JSON -> unbounded TEXT preserves payload text but loses structural JSON operators.",
        )

    if src.category == TypeCategory.STRING and dst.category in {
        TypeCategory.INTEGER,
        TypeCategory.DECIMAL,
        TypeCategory.FLOAT,
        TypeCategory.UUID,
        TypeCategory.JSON,
        TypeCategory.TIMESTAMP,
        TypeCategory.DATE,
        TypeCategory.BOOLEAN,
    }:
        return TypeCompatibilityResult(
            safety=CastSafety.REQUIRES_VALIDATION,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Parsing arbitrary string column into structured type requires full rewrite and validation.",
            summary=f"String {src.canonical_sql()} -> {dst.canonical_sql()} fails on malformed existing rows.",
            edge_cases=("'' (empty string)", "'N/A'", "whitespace-padded values"),
        )

    if dst.category == TypeCategory.STRING and dst.is_unbounded:
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS,
            data_loss_risk=False,
            requires_table_rewrite=dialect not in {Dialect.POSTGRESQL, Dialect.SQLITE},
            rewrite_reason="Casting non-string column to TEXT serializes values into string pages.",
            summary=f"{src.canonical_sql()} -> {dst.canonical_sql()} is generally lossless.",
        )

    if src.category == TypeCategory.ENUM and dst.category == TypeCategory.ENUM:
        removed = set(src.enum_values) - set(dst.enum_values)
        if removed:
            return TypeCompatibilityResult(
                safety=CastSafety.INCOMPATIBLE,
                data_loss_risk=True,
                requires_table_rewrite=True,
                rewrite_reason="Removing ENUM members invalidates existing rows and rebuilds enum dictionary.",
                summary=f"Removed enum values: {sorted(removed)}.",
                edge_cases=tuple(sorted(removed)[:5]),
            )
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS,
            data_loss_risk=False,
            requires_table_rewrite=False,
            rewrite_reason="Appending ENUM members at the end is metadata-only in PostgreSQL/MySQL.",
            summary="ENUM append-only extension is lossless and metadata-only.",
        )

    return TypeCompatibilityResult(
        safety=CastSafety.INCOMPATIBLE,
        data_loss_risk=True,
        requires_table_rewrite=True,
        rewrite_reason=f"Cross-category conversion {src.category.value} -> {dst.category.value} requires rewrite.",
        summary=f"Incompatible or risky transition from {src.canonical_sql()} to {dst.canonical_sql()}.",
    )


def _eval_string_to_string(src: DataType, dst: DataType, dialect: Dialect) -> TypeCompatibilityResult:
    if dst.charset_rank() < src.charset_rank():
        return TypeCompatibilityResult(
            safety=CastSafety.ENCODING_LOSS,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Character encoding downgrade requires full table rewrite.",
            summary=f"Encoding downgrade ({src.charset or 'utf8'} -> {dst.charset}) corrupts multibyte/emoji characters.",
            edge_cases=("🚀 -> '?'", "naïve -> 'na?ve'"),
        )

    if src.is_unbounded and not dst.is_unbounded and dst.length is not None:
        return TypeCompatibilityResult(
            safety=CastSafety.TRUNCATION_RISK,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Converting unbounded TEXT to bounded VARCHAR requires full scan/rewrite.",
            summary=f"{src.canonical_sql()} -> {dst.canonical_sql()} truncates or fails on values > {dst.length} chars.",
            edge_cases=(f"String length > {dst.length}",),
        )

    if src.length is not None and dst.length is not None and dst.length < src.length:
        return TypeCompatibilityResult(
            safety=CastSafety.TRUNCATION_RISK,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Shrinking VARCHAR/CHAR maximum length requires full scan and possibly table copy.",
            summary=f"Length reduction ({src.length} -> {dst.length}) causes truncation or migration failure.",
            edge_cases=(f"Values with length between {dst.length + 1} and {src.length}",),
        )

    # Widening string length! Check InnoDB 1-byte vs 2-byte length prefix nuance!
    if dialect == Dialect.MYSQL and not src.is_unbounded and not dst.is_unbounded:
        src_len = src.length or 0
        dst_len = dst.length or 0
        # In MySQL InnoDB utf8mb4 (up to 4 bytes/char), <=255 bytes uses 1-byte length prefix vs >=256 bytes uses 2-byte!
        src_bytes = src_len * 4 if (src.charset or "utf8mb4").lower() == "utf8mb4" else src_len * 3
        dst_bytes = dst_len * 4 if (dst.charset or "utf8mb4").lower() == "utf8mb4" else dst_len * 3
        crosses_255 = src_bytes <= 255 < dst_bytes
        if crosses_255 or src.is_fixed_length != dst.is_fixed_length:
            return TypeCompatibilityResult(
                safety=CastSafety.WIDENING_LOSSLESS,
                data_loss_risk=False,
                requires_table_rewrite=True,
                rewrite_reason="MySQL InnoDB length prefix crosses 255-byte threshold (ALGORITHM=COPY required).",
                summary=f"Widening {src.canonical_sql()} -> {dst.canonical_sql()} triggers InnoDB table copy.",
            )
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS,
            data_loss_risk=False,
            requires_table_rewrite=False,
            rewrite_reason="MySQL InnoDB INPLACE metadata-only expansion within length-prefix class.",
            summary=f"Lossless in-place widening {src.canonical_sql()} -> {dst.canonical_sql()}.",
        )

    if dialect == Dialect.POSTGRESQL and not src.is_fixed_length and not dst.is_fixed_length:
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS,
            data_loss_risk=False,
            requires_table_rewrite=False,
            rewrite_reason="PostgreSQL stores VARCHAR/TEXT identically; increasing typmod or converting to TEXT is metadata-only.",
            summary=f"Lossless metadata-only widening {src.canonical_sql()} -> {dst.canonical_sql()}.",
        )

    return TypeCompatibilityResult(
        safety=CastSafety.WIDENING_LOSSLESS,
        data_loss_risk=False,
        requires_table_rewrite=src.is_fixed_length != dst.is_fixed_length,
        rewrite_reason="Fixed vs variable string layout change." if src.is_fixed_length != dst.is_fixed_length else "Metadata-only widening.",
        summary=f"Lossless string widening {src.canonical_sql()} -> {dst.canonical_sql()}.",
    )


def _eval_int_to_int(src: DataType, dst: DataType, dialect: Dialect) -> TypeCompatibilityResult:
    src_min, src_max = src.numeric_bounds() or (-(1 << 31), (1 << 31) - 1)
    dst_min, dst_max = dst.numeric_bounds() or (-(1 << 31), (1 << 31) - 1)
    if dst_min <= src_min and dst_max >= src_max:
        # SQLite uses dynamic varint integers, so INT -> BIGINT is metadata-only there
        rewrite = (src.bit_width != dst.bit_width) and dialect != Dialect.SQLITE
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS if (src_min, src_max) != (dst_min, dst_max) else CastSafety.IDENTICAL,
            data_loss_risk=False,
            requires_table_rewrite=rewrite,
            rewrite_reason="Integer storage width expansion rewrites table pages and rebuilds indexes." if rewrite else "No rewrite.",
            summary=f"Lossless integer widening {src.canonical_sql()} -> {dst.canonical_sql()}.",
        )
    edges: list[str] = []
    if src_min < dst_min:
        edges.append(f"Negative/underflow values < {dst_min} (e.g. {src_min})")
    if src_max > dst_max:
        edges.append(f"Overflow values > {dst_max} (e.g. {src_max})")
    return TypeCompatibilityResult(
        safety=CastSafety.RANGE_OVERFLOW_RISK,
        data_loss_risk=True,
        requires_table_rewrite=dialect != Dialect.SQLITE,
        rewrite_reason="Narrowing integer width rewrites table and fails or clamps out-of-range values.",
        summary=f"Narrowing {src.canonical_sql()} -> {dst.canonical_sql()} risks integer overflow/underflow.",
        edge_cases=tuple(edges),
    )


def _eval_decimal_to_decimal(src: DataType, dst: DataType, dialect: Dialect) -> TypeCompatibilityResult:
    sp, ss = src.effective_decimal_digits()
    dp, ds = dst.effective_decimal_digits()
    src_int_digits = sp - ss
    dst_int_digits = dp - ds
    if dst_int_digits >= src_int_digits and ds >= ss:
        rewrite = (sp, ss) != (dp, ds) and dialect != Dialect.SQLITE
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS if (sp, ss) != (dp, ds) else CastSafety.IDENTICAL,
            data_loss_risk=False,
            requires_table_rewrite=rewrite,
            rewrite_reason="Decimal scale/precision binary layout change." if rewrite else "No rewrite.",
            summary=f"Lossless decimal widening DECIMAL({sp},{ss}) -> DECIMAL({dp},{ds}).",
        )
    reasons: list[str] = []
    edges: list[str] = []
    safety = CastSafety.PRECISION_LOSS
    if ds < ss:
        reasons.append(f"fractional scale shrinks from {ss} to {ds} (rounds/truncates sub-cent precision)")
        edges.append(f"0.{'9' * ss} loses last {ss - ds} decimal digits")
    if dst_int_digits < src_int_digits:
        safety = CastSafety.RANGE_OVERFLOW_RISK
        reasons.append(f"integer digits shrink from {src_int_digits} to {dst_int_digits}")
        edges.append(f"{'9' * src_int_digits} overflows DECIMAL({dp},{ds})")
    return TypeCompatibilityResult(
        safety=safety,
        data_loss_risk=True,
        requires_table_rewrite=True,
        rewrite_reason="Decimal narrowing requires full table rewrite and rounding/overflow validation.",
        summary=f"DECIMAL({sp},{ss}) -> DECIMAL({dp},{ds}): " + "; ".join(reasons) + ".",
        edge_cases=tuple(edges),
    )


def _eval_int_to_decimal_or_float(src: DataType, dst: DataType) -> TypeCompatibilityResult:
    bits = src.bit_width or 32
    if dst.category == TypeCategory.FLOAT:
        float_bits = dst.bit_width or 64
        mantissa_bits = 24 if float_bits == 32 else 53
        if bits > mantissa_bits:
            return TypeCompatibilityResult(
                safety=CastSafety.PRECISION_LOSS,
                data_loss_risk=True,
                requires_table_rewrite=True,
                rewrite_reason="Integer to floating-point rewrites table and loses low-order bits.",
                summary=f"{bits}-bit integer exceeds {mantissa_bits}-bit IEEE-754 mantissa precision.",
                edge_cases=(f"{(1 << mantissa_bits) + 1} rounds to {1 << mantissa_bits}",),
            )
        return TypeCompatibilityResult(
            safety=CastSafety.WIDENING_LOSSLESS,
            data_loss_risk=False,
            requires_table_rewrite=True,
            rewrite_reason="Storage format changes from integer to IEEE-754 float.",
            summary=f"{src.canonical_sql()} fits exactly inside {float_bits}-bit float mantissa.",
        )

    dp, ds = dst.effective_decimal_digits()
    max_int_digits = dp - ds
    needed_digits = math.ceil(bits * math.log10(2))
    if max_int_digits < needed_digits:
        return TypeCompatibilityResult(
            safety=CastSafety.RANGE_OVERFLOW_RISK,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Integer to narrower DECIMAL requires rewrite and overflow check.",
            summary=f"{bits}-bit integer requires up to {needed_digits} digits, but DECIMAL({dp},{ds}) allows {max_int_digits}.",
        )
    return TypeCompatibilityResult(
        safety=CastSafety.WIDENING_LOSSLESS,
        data_loss_risk=False,
        requires_table_rewrite=True,
        rewrite_reason="Storage format changes from binary integer to packed decimal.",
        summary=f"Lossless conversion {src.canonical_sql()} -> DECIMAL({dp},{ds}).",
    )


def _eval_timestamp_to_timestamp(src: DataType, dst: DataType, dialect: Dialect) -> TypeCompatibilityResult:
    if src.with_timezone and not dst.with_timezone:
        return TypeCompatibilityResult(
            safety=CastSafety.TIMEZONE_LOSS,
            data_loss_risk=True,
            requires_table_rewrite=dialect != Dialect.POSTGRESQL,
            rewrite_reason="Converting TIMESTAMPTZ to naive TIMESTAMP drops UTC offset context.",
            summary="Stripping time zone causes ambiguous local times during DST folds.",
            edge_cases=("2026-11-01T01:30:00-04:00 vs -05:00 ambiguity",),
        )
    sp = src.precision if src.precision is not None else 6
    dp = dst.precision if dst.precision is not None else 6
    if dp < sp:
        return TypeCompatibilityResult(
            safety=CastSafety.PRECISION_LOSS,
            data_loss_risk=True,
            requires_table_rewrite=True,
            rewrite_reason="Reducing sub-second timestamp precision rounds microseconds/nanoseconds.",
            summary=f"TIMESTAMP({sp}) -> TIMESTAMP({dp}) loses sub-second precision.",
            edge_cases=(f"Sub-second fraction beyond 10^-{dp}s rounded",),
        )
    return TypeCompatibilityResult(
        safety=CastSafety.WIDENING_LOSSLESS if (dp > sp or dst.with_timezone != src.with_timezone) else CastSafety.IDENTICAL,
        data_loss_risk=False,
        requires_table_rewrite=False if dialect == Dialect.POSTGRESQL else (dp != sp),
        rewrite_reason="PostgreSQL stores TIMESTAMP/TIMESTAMPTZ in identical 8-byte UTC microseconds." if dialect == Dialect.POSTGRESQL else "Sub-second precision width change.",
        summary=f"Timestamp transition {src.canonical_sql()} -> {dst.canonical_sql()}.",
    )


def coerce_and_validate_value(
    value: Any,
    dtype: DataType,
    *,
    strict: bool = True,
) -> ValueCoercionResult:
    """Coerce and validate a Python value against a SQL DataType.

    Used by the shadow-database execution engine to detect silent truncation,
    precision loss, integer overflow, encoding loss, and invalid casts.
    """
    if value is None:
        return ValueCoercionResult(valid=True, value=None)

    cat = dtype.category
    if cat == TypeCategory.INTEGER:
        return _coerce_int(value, dtype, strict=strict)
    if cat == TypeCategory.FLOAT:
        return _coerce_float(value, dtype, strict=strict)
    if cat == TypeCategory.DECIMAL:
        return _coerce_decimal(value, dtype, strict=strict)
    if cat == TypeCategory.BOOLEAN:
        return _coerce_bool(value)
    if cat == TypeCategory.STRING:
        return _coerce_string(value, dtype, strict=strict)
    if cat == TypeCategory.BINARY:
        return _coerce_binary(value, dtype, strict=strict)
    if cat == TypeCategory.DATE:
        return _coerce_date(value)
    if cat == TypeCategory.TIMESTAMP:
        return _coerce_timestamp(value, dtype)
    if cat == TypeCategory.UUID:
        return _coerce_uuid(value)
    if cat == TypeCategory.JSON:
        return _coerce_json(value)
    if cat == TypeCategory.ENUM:
        s = str(value)
        if dtype.enum_values and s not in dtype.enum_values:
            return ValueCoercionResult(
                valid=False,
                value=value,
                error_reason=f"Value {s!r} not in ENUM {dtype.enum_values}",
            )
        return ValueCoercionResult(valid=True, value=s)
    return ValueCoercionResult(valid=True, value=value)


def _coerce_int(value: Any, dtype: DataType, *, strict: bool) -> ValueCoercionResult:
    precision_lost = False
    try:
        if isinstance(value, bool):
            num = int(value)
        elif isinstance(value, int):
            num = value
        elif isinstance(value, (float, decimal.Decimal)):
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                return ValueCoercionResult(valid=False, value=value, overflow=True, error_reason="NaN/Inf cannot convert to integer")
            num = int(value)
            precision_lost = decimal.Decimal(str(value)) != decimal.Decimal(num)
        elif isinstance(value, str):
            stripped = value.strip()
            if "." in stripped:
                d = decimal.Decimal(stripped)
                num = int(d)
                precision_lost = d != decimal.Decimal(num)
            else:
                num = int(stripped)
        else:
            return ValueCoercionResult(valid=False, value=value, error_reason=f"Cannot coerce {type(value).__name__} to INTEGER")
    except (ValueError, decimal.InvalidOperation) as exc:
        return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid integer {value!r}: {exc}")

    bounds = dtype.numeric_bounds()
    if bounds is not None:
        lo, hi = bounds
        if num < lo or num > hi:
            if strict:
                return ValueCoercionResult(
                    valid=False,
                    value=value,
                    overflow=True,
                    error_reason=f"Value {num} out of range [{lo}, {hi}] for {dtype.canonical_sql()}",
                )
            clamped = max(lo, min(hi, num))
            return ValueCoercionResult(valid=True, value=clamped, overflow=True, precision_lost=precision_lost)
    return ValueCoercionResult(valid=True, value=num, precision_lost=precision_lost)


def _coerce_float(value: Any, dtype: DataType, *, strict: bool) -> ValueCoercionResult:
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid float {value!r}: {exc}")

    bits = dtype.bit_width or 64
    precision_lost = False
    if bits == 32 and math.isfinite(f):
        if abs(f) > 3.4028235e38:
            if strict:
                return ValueCoercionResult(valid=False, value=value, overflow=True, error_reason=f"{f} overflows 32-bit FLOAT")
            return ValueCoercionResult(valid=True, value=math.copysign(math.inf, f), overflow=True)
        rounded = float(f"{f:.7g}")
        precision_lost = rounded != f
        f = rounded
    return ValueCoercionResult(valid=True, value=f, precision_lost=precision_lost)


def _coerce_decimal(value: Any, dtype: DataType, *, strict: bool) -> ValueCoercionResult:
    try:
        dec = value if isinstance(value, decimal.Decimal) else decimal.Decimal(str(value).strip())
    except (decimal.InvalidOperation, ValueError) as exc:
        return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid decimal {value!r}: {exc}")

    if not dec.is_finite():
        return ValueCoercionResult(valid=False, value=value, overflow=True, error_reason="Non-finite decimal value")

    precision_lost = False
    p = dtype.precision
    s = dtype.scale
    if s is not None:
        quant = decimal.Decimal(1).scaleb(-s)
        quantized = dec.quantize(quant, rounding=decimal.ROUND_HALF_UP)
        if quantized != dec:
            precision_lost = True
        dec = quantized

    if p is not None:
        eff_scale = s or 0
        max_int_digits = max(0, p - eff_scale)
        limit = decimal.Decimal(10) ** max_int_digits - (decimal.Decimal(10) ** (-eff_scale))
        if abs(dec) > limit:
            if strict:
                return ValueCoercionResult(
                    valid=False,
                    value=value,
                    overflow=True,
                    error_reason=f"Decimal {dec} overflows {dtype.canonical_sql()} (max magnitude {limit})",
                )
            return ValueCoercionResult(valid=True, value=limit if dec > 0 else -limit, overflow=True, precision_lost=True)

    return ValueCoercionResult(valid=True, value=dec, precision_lost=precision_lost)


def _coerce_bool(value: Any) -> ValueCoercionResult:
    if isinstance(value, bool):
        return ValueCoercionResult(valid=True, value=value)
    if isinstance(value, int) and value in (0, 1):
        return ValueCoercionResult(valid=True, value=bool(value))
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "t", "1", "yes", "y", "on"}:
            return ValueCoercionResult(valid=True, value=True)
        if norm in {"false", "f", "0", "no", "n", "off"}:
            return ValueCoercionResult(valid=True, value=False)
    return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid boolean {value!r}")


def _coerce_string(value: Any, dtype: DataType, *, strict: bool) -> ValueCoercionResult:
    text = value if isinstance(value, str) else (
        json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list)) else str(value)
    )
    truncated = False
    # Check charset encodability if an explicit legacy charset is configured
    if dtype.charset:
        cs = dtype.charset.lower().replace("-", "")
        enc_map = {"ascii": "ascii", "us7ascii": "ascii", "latin1": "latin-1", "iso88591": "latin-1"}
        py_enc = enc_map.get(cs)
        if py_enc:
            try:
                text.encode(py_enc)
            except UnicodeEncodeError:
                if strict:
                    return ValueCoercionResult(
                        valid=False,
                        value=value,
                        error_reason=f"String contains characters outside charset {dtype.charset}",
                    )
                text = text.encode(py_enc, errors="replace").decode(py_enc)
                truncated = True

    if not dtype.is_unbounded and dtype.length is not None and len(text) > dtype.length:
        if strict:
            return ValueCoercionResult(
                valid=False,
                value=value,
                truncated=True,
                error_reason=f"String length {len(text)} exceeds {dtype.canonical_sql()} limit of {dtype.length}",
            )
        text = text[: dtype.length]
        truncated = True

    return ValueCoercionResult(valid=True, value=text, truncated=truncated)


def _coerce_binary(value: Any, dtype: DataType, *, strict: bool) -> ValueCoercionResult:
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, bytearray):
        raw = bytes(value)
    elif isinstance(value, str):
        raw = value.encode("utf-8")
    else:
        return ValueCoercionResult(valid=False, value=value, error_reason=f"Cannot coerce {type(value).__name__} to BINARY")

    truncated = False
    if not dtype.is_unbounded and dtype.length is not None and len(raw) > dtype.length:
        if strict:
            return ValueCoercionResult(
                valid=False,
                value=value,
                truncated=True,
                error_reason=f"Binary length {len(raw)} exceeds {dtype.canonical_sql()} limit",
            )
        raw = raw[: dtype.length]
        truncated = True
    return ValueCoercionResult(valid=True, value=raw, truncated=truncated)


def _coerce_date(value: Any) -> ValueCoercionResult:
    if isinstance(value, datetime.datetime):
        return ValueCoercionResult(valid=True, value=value.date().isoformat(), truncated=True)
    if isinstance(value, datetime.date):
        return ValueCoercionResult(valid=True, value=value.isoformat())
    if isinstance(value, str):
        s = value.strip()
        try:
            d = datetime.date.fromisoformat(s[:10])
            truncated = len(s) > 10
            return ValueCoercionResult(valid=True, value=d.isoformat(), truncated=truncated)
        except ValueError as exc:
            return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid DATE {value!r}: {exc}")
    return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid DATE {value!r}")


def _coerce_timestamp(value: Any, dtype: DataType) -> ValueCoercionResult:
    tz_stripped = False
    if isinstance(value, datetime.datetime):
        dt = value
    elif isinstance(value, datetime.date):
        dt = datetime.datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        s = value.strip().replace("Z", "+00:00")
        try:
            dt = datetime.datetime.fromisoformat(s)
        except ValueError as exc:
            return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid TIMESTAMP {value!r}: {exc}")
    else:
        return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid TIMESTAMP {value!r}")

    if dt.tzinfo is not None and not dtype.with_timezone:
        tz_stripped = True
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    elif dt.tzinfo is None and dtype.with_timezone:
        dt = dt.replace(tzinfo=datetime.timezone.utc)

    return ValueCoercionResult(valid=True, value=dt.isoformat(), timezone_stripped=tz_stripped)


def _coerce_uuid(value: Any) -> ValueCoercionResult:
    if isinstance(value, uuid.UUID):
        return ValueCoercionResult(valid=True, value=str(value))
    try:
        parsed = uuid.UUID(str(value).strip())
        return ValueCoercionResult(valid=True, value=str(parsed))
    except (ValueError, AttributeError) as exc:
        return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid UUID {value!r}: {exc}")


def _coerce_json(value: Any) -> ValueCoercionResult:
    if isinstance(value, (dict, list)):
        return ValueCoercionResult(valid=True, value=json.loads(json.dumps(value)))
    if isinstance(value, str):
        try:
            return ValueCoercionResult(valid=True, value=json.loads(value))
        except json.JSONDecodeError as exc:
            return ValueCoercionResult(valid=False, value=value, error_reason=f"Invalid JSON payload: {exc}")
    if isinstance(value, (int, float, bool)):
        return ValueCoercionResult(valid=True, value=value)
    return ValueCoercionResult(valid=False, value=value, error_reason=f"Cannot coerce {type(value).__name__} to JSON")
