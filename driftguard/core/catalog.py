"""Normalized database schema catalog, statistics, and dependency graph model."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from driftguard.core.errors import CatalogError
from driftguard.core.types import DataType, Dialect, TypeCategory


class ConstraintKind(StrEnum):
    """Supported relational integrity constraints."""

    PRIMARY_KEY = "primary_key"
    FOREIGN_KEY = "foreign_key"
    UNIQUE = "unique"
    CHECK = "check"
    NOT_NULL = "not_null"
    EXCLUDE = "exclude"


class ReferentialAction(StrEnum):
    """Foreign key ON DELETE / ON UPDATE actions."""

    NO_ACTION = "NO ACTION"
    RESTRICT = "RESTRICT"
    CASCADE = "CASCADE"
    SET_NULL = "SET NULL"
    SET_DEFAULT = "SET DEFAULT"

    @classmethod
    def parse(cls, text: str | None) -> ReferentialAction:
        """Normalize SQL referential action phrase."""
        if not text:
            return cls.NO_ACTION
        norm = " ".join(text.strip().upper().split())
        for member in cls:
            if member.value == norm:
                return member
        return cls.NO_ACTION


class IndexMethod(StrEnum):
    """Database index storage algorithms."""

    BTREE = "BTREE"
    HASH = "HASH"
    GIN = "GIN"
    GIST = "GIST"
    BRIN = "BRIN"
    FULLTEXT = "FULLTEXT"
    SPATIAL = "SPATIAL"
    CLUSTERED = "CLUSTERED"
    NONCLUSTERED = "NONCLUSTERED"


class TriggerTiming(StrEnum):
    """Trigger firing timing relative to DML operation."""

    BEFORE = "BEFORE"
    AFTER = "AFTER"
    INSTEAD_OF = "INSTEAD OF"


class TriggerEvent(StrEnum):
    """DML event activating a trigger."""

    INSERT = "INSERT"
    UPDATE = "UPDATE"
    DELETE = "DELETE"


@dataclass(slots=True)
class ColumnStats:
    """Optimizer column statistics (NDV, null fraction, MCVs, equi-depth histogram)."""

    ndv: float = 100.0
    null_frac: float = 0.0
    avg_width: int = 16
    min_val: Any = None
    max_val: Any = None
    mcv: list[tuple[Any, float]] = field(default_factory=list)
    histogram_bounds: list[Any] = field(default_factory=list)
    correlation: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize column statistics."""
        return {
            "ndv": self.ndv,
            "null_frac": self.null_frac,
            "avg_width": self.avg_width,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "mcv": [list(pair) for pair in self.mcv],
            "histogram_bounds": list(self.histogram_bounds),
            "correlation": self.correlation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColumnStats:
        """Deserialize column statistics."""
        return cls(
            ndv=float(data.get("ndv", 100.0)),
            null_frac=float(data.get("null_frac", 0.0)),
            avg_width=int(data.get("avg_width", 16)),
            min_val=data.get("min_val"),
            max_val=data.get("max_val"),
            mcv=[(p[0], float(p[1])) for p in data.get("mcv", [])],
            histogram_bounds=list(data.get("histogram_bounds", [])),
            correlation=float(data.get("correlation", 0.0)),
        )


@dataclass(slots=True)
class TableStats:
    """Physical table statistics used by the query planner and lock estimator."""

    row_count: int = 1000
    dead_tuples: int = 0
    avg_row_bytes: int = 64
    page_count: int = 10
    column_stats: dict[str, ColumnStats] = field(default_factory=dict)

    def estimate_pages(self, page_size: int = 8192, fill_factor: float = 0.85) -> int:
        """Compute physical heap page count from row_count and avg_row_bytes."""
        effective = max(1024, int(page_size * fill_factor))
        total_bytes = max(1, self.row_count + self.dead_tuples) * max(24, self.avg_row_bytes + 24)
        return max(1, (total_bytes + effective - 1) // effective)

    def to_dict(self) -> dict[str, Any]:
        """Serialize table statistics."""
        return {
            "row_count": self.row_count,
            "dead_tuples": self.dead_tuples,
            "avg_row_bytes": self.avg_row_bytes,
            "page_count": self.page_count,
            "column_stats": {k: v.to_dict() for k, v in self.column_stats.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableStats:
        """Deserialize table statistics."""
        return cls(
            row_count=int(data.get("row_count", 1000)),
            dead_tuples=int(data.get("dead_tuples", 0)),
            avg_row_bytes=int(data.get("avg_row_bytes", 64)),
            page_count=int(data.get("page_count", 10)),
            column_stats={k: ColumnStats.from_dict(v) for k, v in data.get("column_stats", {}).items()},
        )


@dataclass(slots=True)
class ColumnDef:
    """Normalized definition of a table column."""

    name: str
    data_type: DataType
    nullable: bool = True
    default_expr: str | None = None
    generated_expr: str | None = None
    generated_stored: bool = True
    identity: bool = False
    identity_always: bool = False
    auto_increment: bool = False
    on_update_expr: str | None = None
    collation: str | None = None
    comment: str | None = None
    position: int = 0

    def canonical_signature(self) -> dict[str, Any]:
        """Canonical structural dict for schema drift hashing."""
        return {
            "name": self.name.lower(),
            "type": self.data_type.canonical_sql(),
            "nullable": self.nullable,
            "default_expr": self.default_expr,
            "generated_expr": self.generated_expr,
            "identity": self.identity or self.auto_increment,
            "collation": self.collation,
        }

    def estimate_width_bytes(self) -> int:
        """Estimate average on-disk byte width for planner and lock models."""
        cat = self.data_type.category
        if cat == TypeCategory.INTEGER:
            return max(1, (self.data_type.bit_width or 32) // 8)
        if cat == TypeCategory.FLOAT:
            return max(4, (self.data_type.bit_width or 64) // 8)
        if cat == TypeCategory.DECIMAL:
            p = self.data_type.precision or 18
            return max(4, (p + 1) // 2 + 2)
        if cat == TypeCategory.BOOLEAN:
            return 1
        if cat == TypeCategory.DATE:
            return 4
        if cat in {TypeCategory.TIME, TypeCategory.TIMESTAMP, TypeCategory.INTERVAL}:
            return 8
        if cat == TypeCategory.UUID:
            return 16
        if cat == TypeCategory.STRING:
            if self.data_type.is_unbounded:
                return 64
            return min(64, max(4, (self.data_type.length or 32) // 2))
        if cat == TypeCategory.JSON:
            return 128
        return 16

    def to_dict(self) -> dict[str, Any]:
        """Serialize ColumnDef to dictionary."""
        return {
            "name": self.name,
            "data_type": self.data_type.to_dict(),
            "nullable": self.nullable,
            "default_expr": self.default_expr,
            "generated_expr": self.generated_expr,
            "generated_stored": self.generated_stored,
            "identity": self.identity,
            "identity_always": self.identity_always,
            "auto_increment": self.auto_increment,
            "on_update_expr": self.on_update_expr,
            "collation": self.collation,
            "comment": self.comment,
            "position": self.position,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColumnDef:
        """Deserialize ColumnDef from dictionary."""
        return cls(
            name=data["name"],
            data_type=DataType.from_dict(data["data_type"]),
            nullable=bool(data.get("nullable", True)),
            default_expr=data.get("default_expr"),
            generated_expr=data.get("generated_expr"),
            generated_stored=bool(data.get("generated_stored", True)),
            identity=bool(data.get("identity", False)),
            identity_always=bool(data.get("identity_always", False)),
            auto_increment=bool(data.get("auto_increment", False)),
            on_update_expr=data.get("on_update_expr"),
            collation=data.get("collation"),
            comment=data.get("comment"),
            position=int(data.get("position", 0)),
        )


@dataclass(slots=True)
class ConstraintDef:
    """Normalized definition of a table or column constraint."""

    name: str
    kind: ConstraintKind
    columns: tuple[str, ...] = ()
    ref_schema: str | None = None
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: ReferentialAction = ReferentialAction.NO_ACTION
    on_update: ReferentialAction = ReferentialAction.NO_ACTION
    check_expr: str | None = None
    deferrable: bool = False
    initially_deferred: bool = False
    validated: bool = True
    enabled: bool = True

    def canonical_signature(self) -> dict[str, Any]:
        """Canonical structural dict for drift comparisons."""
        return {
            "kind": self.kind.value,
            "columns": [c.lower() for c in self.columns],
            "ref_table": self.ref_table.lower() if self.ref_table else None,
            "ref_columns": [c.lower() for c in self.ref_columns],
            "on_delete": self.on_delete.value,
            "on_update": self.on_update.value,
            "check_expr": self.check_expr,
            "validated": self.validated,
            "enabled": self.enabled,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize ConstraintDef."""
        return {
            "name": self.name,
            "kind": self.kind.value,
            "columns": list(self.columns),
            "ref_schema": self.ref_schema,
            "ref_table": self.ref_table,
            "ref_columns": list(self.ref_columns),
            "on_delete": self.on_delete.value,
            "on_update": self.on_update.value,
            "check_expr": self.check_expr,
            "deferrable": self.deferrable,
            "initially_deferred": self.initially_deferred,
            "validated": self.validated,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConstraintDef:
        """Deserialize ConstraintDef."""
        return cls(
            name=data["name"],
            kind=ConstraintKind(data["kind"]),
            columns=tuple(data.get("columns", ())),
            ref_schema=data.get("ref_schema"),
            ref_table=data.get("ref_table"),
            ref_columns=tuple(data.get("ref_columns", ())),
            on_delete=ReferentialAction.parse(data.get("on_delete")),
            on_update=ReferentialAction.parse(data.get("on_update")),
            check_expr=data.get("check_expr"),
            deferrable=bool(data.get("deferrable", False)),
            initially_deferred=bool(data.get("initially_deferred", False)),
            validated=bool(data.get("validated", True)),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass(slots=True)
class IndexColumn:
    """Column or expression key inside an index definition."""

    expr: str
    direction: str = "ASC"
    nulls_order: str | None = None
    opclass: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize IndexColumn."""
        return {
            "expr": self.expr,
            "direction": self.direction,
            "nulls_order": self.nulls_order,
            "opclass": self.opclass,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexColumn:
        """Deserialize IndexColumn."""
        return cls(
            expr=data["expr"],
            direction=data.get("direction", "ASC"),
            nulls_order=data.get("nulls_order"),
            opclass=data.get("opclass"),
        )


@dataclass(slots=True)
class IndexDef:
    """Normalized index definition."""

    name: str
    table_name: str
    columns: tuple[IndexColumn, ...]
    unique: bool = False
    method: IndexMethod = IndexMethod.BTREE
    where_clause: str | None = None
    include_columns: tuple[str, ...] = ()
    concurrent: bool = False
    valid: bool = True
    tablespace: str | None = None

    def column_names(self) -> tuple[str, ...]:
        """Return simple lowercase column/expression keys."""
        return tuple(c.expr.strip().lower() for c in self.columns)

    def canonical_signature(self) -> dict[str, Any]:
        """Canonical structural signature for drift detection."""
        return {
            "name": self.name.lower(),
            "columns": [(c.expr.lower(), c.direction.upper()) for c in self.columns],
            "unique": self.unique,
            "method": self.method.value,
            "where_clause": self.where_clause,
            "include_columns": [c.lower() for c in self.include_columns],
            "valid": self.valid,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize IndexDef."""
        return {
            "name": self.name,
            "table_name": self.table_name,
            "columns": [c.to_dict() for c in self.columns],
            "unique": self.unique,
            "method": self.method.value,
            "where_clause": self.where_clause,
            "include_columns": list(self.include_columns),
            "concurrent": self.concurrent,
            "valid": self.valid,
            "tablespace": self.tablespace,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexDef:
        """Deserialize IndexDef."""
        return cls(
            name=data["name"],
            table_name=data["table_name"],
            columns=tuple(IndexColumn.from_dict(c) for c in data.get("columns", [])),
            unique=bool(data.get("unique", False)),
            method=IndexMethod(data.get("method", "BTREE")),
            where_clause=data.get("where_clause"),
            include_columns=tuple(data.get("include_columns", ())),
            concurrent=bool(data.get("concurrent", False)),
            valid=bool(data.get("valid", True)),
            tablespace=data.get("tablespace"),
        )


@dataclass(slots=True)
class TriggerDef:
    """Normalized database trigger definition."""

    name: str
    table_name: str
    timing: TriggerTiming
    events: tuple[TriggerEvent, ...]
    for_each_row: bool = True
    when_expr: str | None = None
    body_sql: str = ""
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize TriggerDef."""
        return {
            "name": self.name,
            "table_name": self.table_name,
            "timing": self.timing.value,
            "events": [e.value for e in self.events],
            "for_each_row": self.for_each_row,
            "when_expr": self.when_expr,
            "body_sql": self.body_sql,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TriggerDef:
        """Deserialize TriggerDef."""
        return cls(
            name=data["name"],
            table_name=data["table_name"],
            timing=TriggerTiming(data["timing"]),
            events=tuple(TriggerEvent(e) for e in data.get("events", [])),
            for_each_row=bool(data.get("for_each_row", True)),
            when_expr=data.get("when_expr"),
            body_sql=data.get("body_sql", ""),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass(slots=True)
class ViewDef:
    """Normalized database view or materialized view."""

    name: str
    query_sql: str
    schema: str = "public"
    materialized: bool = False
    columns: tuple[str, ...] = ()
    referenced_tables: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize ViewDef."""
        return {
            "name": self.name,
            "schema": self.schema,
            "query_sql": self.query_sql,
            "materialized": self.materialized,
            "columns": list(self.columns),
            "referenced_tables": list(self.referenced_tables),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ViewDef:
        """Deserialize ViewDef."""
        return cls(
            name=data["name"],
            schema=data.get("schema", "public"),
            query_sql=data["query_sql"],
            materialized=bool(data.get("materialized", False)),
            columns=tuple(data.get("columns", ())),
            referenced_tables=tuple(data.get("referenced_tables", ())),
        )


@dataclass(slots=True)
class SequenceDef:
    """Normalized sequence generator definition."""

    name: str
    schema: str = "public"
    start_value: int = 1
    increment_by: int = 1
    min_value: int = 1
    max_value: int = (1 << 63) - 1
    current_value: int = 1
    cycle: bool = False

    def next_value(self) -> int:
        """Advance sequence and return next integer."""
        val = self.current_value
        nxt = val + self.increment_by
        if nxt > self.max_value:
            nxt = self.min_value if self.cycle else self.max_value
        self.current_value = nxt
        return val

    def to_dict(self) -> dict[str, Any]:
        """Serialize SequenceDef."""
        return {
            "name": self.name,
            "schema": self.schema,
            "start_value": self.start_value,
            "increment_by": self.increment_by,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "current_value": self.current_value,
            "cycle": self.cycle,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SequenceDef:
        """Deserialize SequenceDef."""
        return cls(
            name=data["name"],
            schema=data.get("schema", "public"),
            start_value=int(data.get("start_value", 1)),
            increment_by=int(data.get("increment_by", 1)),
            min_value=int(data.get("min_value", 1)),
            max_value=int(data.get("max_value", (1 << 63) - 1)),
            current_value=int(data.get("current_value", 1)),
            cycle=bool(data.get("cycle", False)),
        )


@dataclass(slots=True)
class EnumTypeDef:
    """Named ENUM or custom domain type."""

    name: str
    values: tuple[str, ...]
    schema: str = "public"

    def to_dict(self) -> dict[str, Any]:
        """Serialize EnumTypeDef."""
        return {"name": self.name, "schema": self.schema, "values": list(self.values)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnumTypeDef:
        """Deserialize EnumTypeDef."""
        return cls(name=data["name"], schema=data.get("schema", "public"), values=tuple(data.get("values", ())))


@dataclass(slots=True)
class PartitionDef:
    """Declarative partition specification."""

    strategy: str  # RANGE, LIST, HASH
    key_columns: tuple[str, ...]
    partition_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize PartitionDef."""
        return {
            "strategy": self.strategy,
            "key_columns": list(self.key_columns),
            "partition_names": list(self.partition_names),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartitionDef:
        """Deserialize PartitionDef."""
        return cls(
            strategy=data["strategy"],
            key_columns=tuple(data.get("key_columns", ())),
            partition_names=list(data.get("partition_names", [])),
        )


@dataclass(slots=True)
class TableDef:
    """Full normalized relational table definition in the catalog."""

    name: str
    schema: str = "public"
    columns: list[ColumnDef] = field(default_factory=list)
    constraints: list[ConstraintDef] = field(default_factory=list)
    indexes: list[IndexDef] = field(default_factory=list)
    triggers: list[TriggerDef] = field(default_factory=list)
    partition: PartitionDef | None = None
    stats: TableStats = field(default_factory=TableStats)
    engine: str | None = None
    charset: str | None = None
    collation: str | None = None
    strict_mode: bool = False
    without_rowid: bool = False
    comment: str | None = None

    def get_column(self, col_name: str) -> ColumnDef | None:
        """Case-insensitive column lookup."""
        target = col_name.lower()
        for col in self.columns:
            if col.name.lower() == target:
                return col
        return None

    def require_column(self, col_name: str) -> ColumnDef:
        """Return ColumnDef or raise CatalogError if absent."""
        col = self.get_column(col_name)
        if col is None:
            raise CatalogError(f"Column '{col_name}' does not exist on table '{self.full_name}'")
        return col

    @property
    def full_name(self) -> str:
        """Schema-qualified name when schema is non-empty."""
        return f"{self.schema}.{self.name}" if self.schema else self.name

    def column_names(self) -> list[str]:
        """Ordered list of column names."""
        return [c.name for c in self.columns]

    def primary_key(self) -> ConstraintDef | None:
        """Return primary key constraint if present."""
        for c in self.constraints:
            if c.kind == ConstraintKind.PRIMARY_KEY:
                return c
        return None

    def primary_key_columns(self) -> tuple[str, ...]:
        """Return ordered primary key column names."""
        pk = self.primary_key()
        return pk.columns if pk else ()

    def foreign_keys(self) -> list[ConstraintDef]:
        """Return all foreign key constraints on this table."""
        return [c for c in self.constraints if c.kind == ConstraintKind.FOREIGN_KEY]

    def unique_constraints(self) -> list[ConstraintDef]:
        """Return UNIQUE and PRIMARY_KEY constraints."""
        return [c for c in self.constraints if c.kind in {ConstraintKind.UNIQUE, ConstraintKind.PRIMARY_KEY}]

    def check_constraints(self) -> list[ConstraintDef]:
        """Return CHECK constraints."""
        return [c for c in self.constraints if c.kind == ConstraintKind.CHECK]

    def get_constraint(self, name: str) -> ConstraintDef | None:
        """Case-insensitive constraint lookup by name."""
        target = name.lower()
        for c in self.constraints:
            if c.name.lower() == target:
                return c
        return None

    def get_index(self, name: str) -> IndexDef | None:
        """Case-insensitive index lookup by name."""
        target = name.lower()
        for idx in self.indexes:
            if idx.name.lower() == target:
                return idx
        return None

    def indexes_for_column(self, col_name: str) -> list[IndexDef]:
        """Return indexes whose leading key matches col_name."""
        target = col_name.lower()
        matched: list[IndexDef] = []
        for idx in self.indexes:
            if idx.valid and idx.columns and idx.columns[0].expr.strip().lower() == target:
                matched.append(idx)
        return matched

    def has_unique_index_on(self, cols: tuple[str, ...]) -> bool:
        """Return True when PK, UNIQUE constraint, or unique index covers exact columns."""
        norm = tuple(c.lower() for c in cols)
        for c in self.unique_constraints():
            if tuple(x.lower() for x in c.columns) == norm:
                return True
        for idx in self.indexes:
            if idx.unique and idx.valid and idx.where_clause is None and idx.column_names() == norm:
                return True
        return False

    def estimate_row_bytes(self) -> int:
        """Compute estimated row width in bytes from column types."""
        if not self.columns:
            return 64
        return sum(col.estimate_width_bytes() for col in self.columns)

    def refresh_stats_geometry(self) -> None:
        """Sync TableStats row byte width and page count with current columns."""
        self.stats.avg_row_bytes = max(8, self.estimate_row_bytes())
        self.stats.page_count = self.stats.estimate_pages()

    def canonical_signature(self) -> dict[str, Any]:
        """Deterministic canonical structure for hashing and drift detection."""
        return {
            "name": self.name.lower(),
            "columns": [c.canonical_signature() for c in self.columns],
            "constraints": sorted(
                [c.canonical_signature() for c in self.constraints],
                key=lambda d: json.dumps(d, sort_keys=True),
            ),
            "indexes": sorted(
                [i.canonical_signature() for i in self.indexes],
                key=lambda d: json.dumps(d, sort_keys=True),
            ),
        }

    def clone(self) -> TableDef:
        """Deep copy this TableDef."""
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize TableDef."""
        return {
            "name": self.name,
            "schema": self.schema,
            "columns": [c.to_dict() for c in self.columns],
            "constraints": [c.to_dict() for c in self.constraints],
            "indexes": [i.to_dict() for i in self.indexes],
            "triggers": [t.to_dict() for t in self.triggers],
            "partition": self.partition.to_dict() if self.partition else None,
            "stats": self.stats.to_dict(),
            "engine": self.engine,
            "charset": self.charset,
            "collation": self.collation,
            "strict_mode": self.strict_mode,
            "without_rowid": self.without_rowid,
            "comment": self.comment,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableDef:
        """Deserialize TableDef."""
        part = data.get("partition")
        return cls(
            name=data["name"],
            schema=data.get("schema", "public"),
            columns=[ColumnDef.from_dict(c) for c in data.get("columns", [])],
            constraints=[ConstraintDef.from_dict(c) for c in data.get("constraints", [])],
            indexes=[IndexDef.from_dict(i) for i in data.get("indexes", [])],
            triggers=[TriggerDef.from_dict(t) for t in data.get("triggers", [])],
            partition=PartitionDef.from_dict(part) if part else None,
            stats=TableStats.from_dict(data.get("stats", {})),
            engine=data.get("engine"),
            charset=data.get("charset"),
            collation=data.get("collation"),
            strict_mode=bool(data.get("strict_mode", False)),
            without_rowid=bool(data.get("without_rowid", False)),
            comment=data.get("comment"),
        )


@dataclass(slots=True)
class DatabaseCatalog:
    """In-memory normalized database catalog storing schemas, tables, views, enums, and sequences."""

    name: str = "default"
    dialect: Dialect = Dialect.POSTGRESQL
    default_schema: str = "public"
    tables: dict[str, TableDef] = field(default_factory=dict)
    views: dict[str, ViewDef] = field(default_factory=dict)
    sequences: dict[str, SequenceDef] = field(default_factory=dict)
    enum_types: dict[str, EnumTypeDef] = field(default_factory=dict)

    def _normalize_key(self, name: str, schema: str | None = None) -> str:
        if "." in name:
            parts = name.split(".", 1)
            return f"{parts[0].lower()}.{parts[1].lower()}"
        eff_schema = (schema or self.default_schema).lower()
        return f"{eff_schema}.{name.lower()}"

    def add_table(self, table: TableDef, *, replace: bool = False) -> None:
        """Register a table in the catalog."""
        if not table.schema:
            table.schema = self.default_schema
        key = self._normalize_key(table.name, table.schema)
        if key in self.tables and not replace:
            raise CatalogError(f"Table '{table.full_name}' already exists in catalog")
        for pos, col in enumerate(table.columns):
            col.position = pos
        table.refresh_stats_geometry()
        self.tables[key] = table

    def drop_table(self, name: str, *, schema: str | None = None, if_exists: bool = False) -> TableDef | None:
        """Remove a table from the catalog."""
        key = self._normalize_key(name, schema)
        if key not in self.tables:
            # Also try bare lookup across schemas
            found = self.resolve_table_key(name, schema)
            if found is None:
                if if_exists:
                    return None
                raise CatalogError(f"Table '{name}' does not exist in catalog")
            key = found
        return self.tables.pop(key)

    def resolve_table_key(self, name: str, schema: str | None = None) -> str | None:
        """Resolve exact or bare table name to canonical catalog key."""
        direct = self._normalize_key(name, schema)
        if direct in self.tables:
            return direct
        if "." not in name and schema is None:
            bare = name.lower()
            for key, tbl in self.tables.items():
                if tbl.name.lower() == bare:
                    return key
        return None

    def get_table(self, name: str, schema: str | None = None) -> TableDef | None:
        """Look up a TableDef by name (with optional schema)."""
        key = self.resolve_table_key(name, schema)
        return self.tables.get(key) if key else None

    def require_table(self, name: str, schema: str | None = None) -> TableDef:
        """Return TableDef or raise CatalogError if missing."""
        tbl = self.get_table(name, schema)
        if tbl is None:
            raise CatalogError(f"Table '{name}' not found in catalog '{self.name}'")
        return tbl

    def list_tables(self) -> list[TableDef]:
        """Return all tables in deterministic name order."""
        return [self.tables[k] for k in sorted(self.tables)]

    def find_index(self, index_name: str) -> tuple[TableDef, IndexDef] | None:
        """Locate an index across all catalog tables."""
        target = index_name.lower()
        for tbl in self.tables.values():
            for idx in tbl.indexes:
                if idx.name.lower() == target:
                    return (tbl, idx)
        return None

    def add_view(self, view: ViewDef, *, replace: bool = True) -> None:
        """Register a view or materialized view."""
        key = self._normalize_key(view.name, view.schema)
        if key in self.views and not replace:
            raise CatalogError(f"View '{view.name}' already exists")
        self.views[key] = view

    def get_view(self, name: str, schema: str | None = None) -> ViewDef | None:
        """Look up a ViewDef by name."""
        key = self._normalize_key(name, schema)
        if key in self.views:
            return self.views[key]
        bare = name.lower()
        for v in self.views.values():
            if v.name.lower() == bare:
                return v
        return None

    def add_enum_type(self, enum_def: EnumTypeDef, *, replace: bool = True) -> None:
        """Register a custom ENUM type."""
        key = self._normalize_key(enum_def.name, enum_def.schema)
        if key in self.enum_types and not replace:
            raise CatalogError(f"Enum type '{enum_def.name}' already exists")
        self.enum_types[key] = enum_def

    def get_enum_type(self, name: str, schema: str | None = None) -> EnumTypeDef | None:
        """Look up a custom ENUM type."""
        key = self._normalize_key(name, schema)
        if key in self.enum_types:
            return self.enum_types[key]
        bare = name.lower()
        for e in self.enum_types.values():
            if e.name.lower() == bare:
                return e
        return None

    def add_sequence(self, seq: SequenceDef, *, replace: bool = True) -> None:
        """Register a sequence generator."""
        key = self._normalize_key(seq.name, seq.schema)
        if key in self.sequences and not replace:
            raise CatalogError(f"Sequence '{seq.name}' already exists")
        self.sequences[key] = seq

    def topological_table_order(self) -> tuple[list[str], list[tuple[str, str]]]:
        """Compute FK parent-before-child insertion order and detect cycles.

        Returns (ordered_table_keys, cyclic_fk_edges) where cyclic_fk_edges are
        (child_key, parent_key) edges broken to resolve cycles (including self-FKs).
        """
        in_degree: dict[str, int] = {k: 0 for k in self.tables}
        children: dict[str, set[str]] = defaultdict(set)
        self_or_cycle_edges: list[tuple[str, str]] = []

        for key, tbl in self.tables.items():
            for fk in tbl.foreign_keys():
                if not fk.ref_table:
                    continue
                parent_key = self.resolve_table_key(fk.ref_table, fk.ref_schema)
                if parent_key is None:
                    continue
                if parent_key == key:
                    self_or_cycle_edges.append((key, parent_key))
                    continue
                if key not in children[parent_key]:
                    children[parent_key].add(key)
                    in_degree[key] += 1

        queue: deque[str] = deque(sorted(k for k, deg in in_degree.items() if deg == 0))
        ordered: list[str] = []
        visited: set[str] = set()

        while len(ordered) < len(self.tables):
            if not queue:
                # Break dependency cycle deterministically on remaining node with lowest in-degree
                remaining = sorted((k for k in self.tables if k not in visited), key=lambda k: (in_degree[k], k))
                pick = remaining[0]
                for parent_key, ch in children.items():
                    if pick in ch and parent_key not in visited:
                        self_or_cycle_edges.append((pick, parent_key))
                in_degree[pick] = 0
                queue.append(pick)

            curr = queue.popleft()
            if curr in visited:
                continue
            visited.add(curr)
            ordered.append(curr)
            for nxt in sorted(children[curr]):
                in_degree[nxt] -= 1
                if in_degree[nxt] <= 0 and nxt not in visited:
                    queue.append(nxt)

        return ordered, self_or_cycle_edges

    def dependent_views_for_table(self, table_name: str) -> list[ViewDef]:
        """Return views referencing the specified table."""
        target = table_name.lower()
        return [
            v for v in self.views.values()
            if any(t.lower() == target for t in v.referenced_tables)
        ]

    def referencing_foreign_keys(self, table_name: str) -> list[tuple[TableDef, ConstraintDef]]:
        """Return all (child_table, fk_constraint) pointing to table_name."""
        target_key = self.resolve_table_key(table_name)
        bare = table_name.lower()
        refs: list[tuple[TableDef, ConstraintDef]] = []
        for tbl in self.tables.values():
            for fk in tbl.foreign_keys():
                if not fk.ref_table:
                    continue
                ref_key = self.resolve_table_key(fk.ref_table, fk.ref_schema)
                if (target_key and ref_key == target_key) or fk.ref_table.lower() == bare:
                    refs.append((tbl, fk))
        return refs

    def canonical_fingerprint(self) -> str:
        """Compute deterministic SHA-256 hash of canonical schema structure."""
        payload = {
            "dialect": self.dialect.value,
            "tables": {k: self.tables[k].canonical_signature() for k in sorted(self.tables)},
            "views": {
                k: {"name": self.views[k].name.lower(), "sql": self.views[k].query_sql.strip()}
                for k in sorted(self.views)
            },
            "enums": {
                k: {"name": self.enum_types[k].name.lower(), "values": list(self.enum_types[k].values)}
                for k in sorted(self.enum_types)
            },
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def clone(self) -> DatabaseCatalog:
        """Deep copy this catalog for isolated shadow simulations."""
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full DatabaseCatalog to dictionary."""
        return {
            "name": self.name,
            "dialect": self.dialect.value,
            "default_schema": self.default_schema,
            "tables": {k: v.to_dict() for k, v in self.tables.items()},
            "views": {k: v.to_dict() for k, v in self.views.items()},
            "sequences": {k: v.to_dict() for k, v in self.sequences.items()},
            "enum_types": {k: v.to_dict() for k, v in self.enum_types.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatabaseCatalog:
        """Deserialize DatabaseCatalog from dictionary."""
        return cls(
            name=data.get("name", "default"),
            dialect=Dialect(data.get("dialect", Dialect.POSTGRESQL.value)),
            default_schema=data.get("default_schema", "public"),
            tables={k: TableDef.from_dict(v) for k, v in data.get("tables", {}).items()},
            views={k: ViewDef.from_dict(v) for k, v in data.get("views", {}).items()},
            sequences={k: SequenceDef.from_dict(v) for k, v in data.get("sequences", {}).items()},
            enum_types={k: EnumTypeDef.from_dict(v) for k, v in data.get("enum_types", {}).items()},
        )
