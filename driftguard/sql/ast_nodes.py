"""Typed SQL Abstract Syntax Tree (AST) node definitions for DDL, DML, and TCL."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Iterator

from driftguard.core.errors import SourceSpan
from driftguard.core.types import DataType


def _serialize_value(val: Any) -> Any:
    if isinstance(val, ASTNode):
        return val.to_dict()
    if isinstance(val, DataType):
        return val.to_dict()
    if isinstance(val, SourceSpan):
        return val.to_dict()
    if isinstance(val, (list, tuple)):
        return [_serialize_value(item) for item in val]
    if isinstance(val, dict):
        return {str(k): _serialize_value(v) for k, v in val.items()}
    return val


@dataclass(slots=True)
class ASTNode:
    """Base class for all SQL AST nodes."""

    span: SourceSpan | None = field(default=None, kw_only=True, repr=False)

    @property
    def node_type(self) -> str:
        """Return AST class name for diagnostics and JSON export."""
        return type(self).__name__

    def children(self) -> Iterator[ASTNode]:
        """Yield direct child ASTNode instances."""
        for f in fields(self):
            if f.name == "span":
                continue
            val = getattr(self, f.name)
            if isinstance(val, ASTNode):
                yield val
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, ASTNode):
                        yield item
                    elif isinstance(item, (list, tuple)):
                        for sub in item:
                            if isinstance(sub, ASTNode):
                                yield sub

    def walk(self) -> Iterator[ASTNode]:
        """Depth-first pre-order traversal of this subtree."""
        yield self
        for child in self.children():
            yield from child.walk()

    def to_dict(self) -> dict[str, Any]:
        """Recursively serialize AST node to JSON-friendly dictionary."""
        out: dict[str, Any] = {"node_type": self.node_type}
        for f in fields(self):
            if f.name == "span":
                continue
            out[f.name] = _serialize_value(getattr(self, f.name))
        return out


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Expr(ASTNode):
    """Abstract base class for SQL value expressions."""


@dataclass(slots=True)
class LiteralExpr(Expr):
    """Scalar literal: number, string, boolean, NULL, DEFAULT, or INTERVAL."""

    value: Any
    literal_kind: str = "string"  # int | float | string | bool | null | default | hex | bit | interval


@dataclass(slots=True)
class IdentifierExpr(Expr):
    """Column or object identifier, optionally qualified (schema.table.col)."""

    parts: tuple[str, ...]
    quoted: tuple[bool, ...] = ()

    @property
    def name(self) -> str:
        """Return rightmost identifier segment."""
        return self.parts[-1] if self.parts else ""

    @property
    def qualifier(self) -> str | None:
        """Return table/alias qualifier if multi-part."""
        return self.parts[-2] if len(self.parts) >= 2 else None

    @property
    def full_name(self) -> str:
        """Dot-joined identifier string."""
        return ".".join(self.parts)


@dataclass(slots=True)
class StarExpr(Expr):
    """Wildcard projection (* or table.*)."""

    qualifier: str | None = None


@dataclass(slots=True)
class ParameterExpr(Expr):
    """Bind parameter ($1, ?, :name, @var)."""

    raw: str


@dataclass(slots=True)
class UnaryOpExpr(Expr):
    """Prefix unary expression (+, -, NOT, ~)."""

    op: str
    operand: Expr


@dataclass(slots=True)
class BinaryOpExpr(Expr):
    """Binary infix expression (arithmetic, logical, comparison, JSON, regex)."""

    op: str
    left: Expr
    right: Expr


@dataclass(slots=True)
class IsExpr(Expr):
    """Predicate of the form `<expr> IS [NOT] (NULL|TRUE|FALSE|UNKNOWN|DISTINCT FROM x)`."""

    expr: Expr
    negated: bool
    target: str  # NULL | TRUE | FALSE | UNKNOWN | DISTINCT_FROM
    distinct_rhs: Expr | None = None


@dataclass(slots=True)
class BetweenExpr(Expr):
    """Range predicate `<expr> [NOT] BETWEEN <low> AND <high>`."""

    expr: Expr
    low: Expr
    high: Expr
    negated: bool = False


@dataclass(slots=True)
class InExpr(Expr):
    """Membership predicate `<expr> [NOT] IN (<values> | <subquery>)`."""

    expr: Expr
    values: list[Expr] = field(default_factory=list)
    subquery: SelectStmt | None = None
    negated: bool = False


@dataclass(slots=True)
class LikeExpr(Expr):
    """Pattern predicate `<expr> [NOT] (LIKE|ILIKE|SIMILAR TO|REGEXP) <pattern> [ESCAPE <esc>]`."""

    expr: Expr
    pattern: Expr
    operator: str = "LIKE"
    negated: bool = False
    escape: Expr | None = None


@dataclass(slots=True)
class CaseWhenClause(ASTNode):
    """Single WHEN <cond> THEN <result> branch of a CASE expression."""

    condition: Expr
    result: Expr


@dataclass(slots=True)
class CaseExpr(Expr):
    """Searched or simple CASE ... END expression."""

    operand: Expr | None = None
    whens: list[CaseWhenClause] = field(default_factory=list)
    else_expr: Expr | None = None


@dataclass(slots=True)
class CastExpr(Expr):
    """Type cast `CAST(expr AS type)` or `expr::type`."""

    expr: Expr
    type_raw: str
    data_type: DataType | None = None
    try_cast: bool = False


@dataclass(slots=True)
class CollateExpr(Expr):
    """Collation override `<expr> COLLATE <name>`."""

    expr: Expr
    collation: str


@dataclass(slots=True)
class OrderByItem(ASTNode):
    """Single ordering key `<expr> [ASC|DESC] [NULLS FIRST|LAST]`."""

    expr: Expr
    direction: str = "ASC"
    nulls_order: str | None = None


@dataclass(slots=True)
class WindowSpec(ASTNode):
    """Window specification `OVER ([name] [PARTITION BY ...] [ORDER BY ...] [ROWS/RANGE ...])`."""

    window_name: str | None = None
    partition_by: list[Expr] = field(default_factory=list)
    order_by: list[OrderByItem] = field(default_factory=list)
    frame_unit: str | None = None  # ROWS | RANGE | GROUPS
    frame_start: str | None = None
    frame_end: str | None = None


@dataclass(slots=True)
class FunctionCallExpr(Expr):
    """Scalar, aggregate, or window function call."""

    name: str
    args: list[Expr] = field(default_factory=list)
    distinct: bool = False
    filter_where: Expr | None = None
    within_group_order: list[OrderByItem] = field(default_factory=list)
    over: WindowSpec | None = None


@dataclass(slots=True)
class SubqueryExpr(Expr):
    """Scalar or row subquery `(SELECT ...)`."""

    query: SelectStmt


@dataclass(slots=True)
class ExistsExpr(Expr):
    """Existence check `[NOT] EXISTS (SELECT ...)`."""

    query: SelectStmt
    negated: bool = False


@dataclass(slots=True)
class ArrayLiteralExpr(Expr):
    """PostgreSQL `ARRAY[...]` expression."""

    elements: list[Expr] = field(default_factory=list)


@dataclass(slots=True)
class SubscriptExpr(Expr):
    """Array/JSON element subscript `<base>[<index>]`."""

    base: Expr
    index: Expr


@dataclass(slots=True)
class RowExpr(Expr):
    """Tuple / row constructor `(e1, e2, ...)`."""

    elements: list[Expr] = field(default_factory=list)


@dataclass(slots=True)
class RawExpr(Expr):
    """Fallback expression preserving unparsed expression text."""

    raw_sql: str


# ---------------------------------------------------------------------------
# Query Clauses & Table References
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SelectItem(ASTNode):
    """Projection item in SELECT list."""

    expr: Expr
    alias: str | None = None


@dataclass(slots=True)
class TableRef(ASTNode):
    """Base class for FROM-clause table references."""


@dataclass(slots=True)
class NamedTableRef(TableRef):
    """Direct table or view reference `[schema.]name [[AS] alias]`."""

    name: str
    schema: str | None = None
    alias: str | None = None
    hints: list[str] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        """Schema-qualified table name when present."""
        return f"{self.schema}.{self.name}" if self.schema else self.name

    @property
    def effective_alias(self) -> str:
        """Alias if declared, else bare table name."""
        return self.alias or self.name


@dataclass(slots=True)
class SubqueryTableRef(TableRef):
    """Derived table `[LATERAL] (SELECT ...) [AS] alias`."""

    query: SelectStmt
    alias: str | None = None
    lateral: bool = False
    column_aliases: list[str] = field(default_factory=list)


@dataclass(slots=True)
class JoinTableRef(TableRef):
    """Binary relational join between two TableRef nodes."""

    left: TableRef
    right: TableRef
    join_type: str = "INNER"  # INNER | LEFT | RIGHT | FULL | CROSS
    natural: bool = False
    on_expr: Expr | None = None
    using_cols: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CTEClause(ASTNode):
    """Common Table Expression `name [(cols)] AS [MATERIALIZED] (SELECT ...)`."""

    name: str
    query: Statement
    columns: list[str] = field(default_factory=list)
    materialized: bool | None = None


@dataclass(slots=True)
class LockingClause(ASTNode):
    """Row-level locking clause `FOR UPDATE / FOR SHARE [OF tables] [NOWAIT|SKIP LOCKED]`."""

    mode: str  # UPDATE | SHARE | NO KEY UPDATE | KEY SHARE
    of_tables: list[str] = field(default_factory=list)
    nowait: bool = False
    skip_locked: bool = False


@dataclass(slots=True)
class Assignment(ASTNode):
    """Column assignment `col = expr` in UPDATE / ON CONFLICT DO UPDATE."""

    column: str
    value: Expr


@dataclass(slots=True)
class OnConflictClause(ASTNode):
    """PostgreSQL/SQLite `ON CONFLICT (...) DO NOTHING | DO UPDATE SET ...`."""

    target_columns: list[str] = field(default_factory=list)
    constraint_name: str | None = None
    target_where: Expr | None = None
    do_nothing: bool = False
    assignments: list[Assignment] = field(default_factory=list)
    update_where: Expr | None = None


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Statement(ASTNode):
    """Base class for all top-level SQL statements."""


@dataclass(slots=True)
class SelectStmt(Statement):
    """SELECT query with CTEs, joins, grouping, windows, ordering, and set operations."""

    ctes: list[CTEClause] = field(default_factory=list)
    recursive: bool = False
    distinct: bool = False
    distinct_on: list[Expr] = field(default_factory=list)
    top_count: Expr | None = None
    items: list[SelectItem] = field(default_factory=list)
    from_clause: list[TableRef] = field(default_factory=list)
    where_expr: Expr | None = None
    group_by: list[Expr] = field(default_factory=list)
    having_expr: Expr | None = None
    qualify_expr: Expr | None = None
    named_windows: dict[str, WindowSpec] = field(default_factory=dict)
    order_by: list[OrderByItem] = field(default_factory=list)
    limit_expr: Expr | None = None
    offset_expr: Expr | None = None
    locking: list[LockingClause] = field(default_factory=list)
    set_op: str | None = None  # UNION | INTERSECT | EXCEPT
    set_all: bool = False
    set_right: SelectStmt | None = None


@dataclass(slots=True)
class InsertStmt(Statement):
    """INSERT statement supporting VALUES, SELECT, upsert clauses, and RETURNING."""

    table: NamedTableRef
    ctes: list[CTEClause] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    values_rows: list[list[Expr]] = field(default_factory=list)
    select_query: SelectStmt | None = None
    default_values: bool = False
    ignore: bool = False
    on_conflict: OnConflictClause | None = None
    on_duplicate_update: list[Assignment] = field(default_factory=list)
    returning: list[SelectItem] = field(default_factory=list)


@dataclass(slots=True)
class UpdateStmt(Statement):
    """UPDATE statement supporting FROM joins, WHERE predicate, and RETURNING."""

    table: NamedTableRef
    assignments: list[Assignment] = field(default_factory=list)
    ctes: list[CTEClause] = field(default_factory=list)
    from_clause: list[TableRef] = field(default_factory=list)
    where_expr: Expr | None = None
    returning: list[SelectItem] = field(default_factory=list)


@dataclass(slots=True)
class DeleteStmt(Statement):
    """DELETE statement supporting USING joins, WHERE predicate, and RETURNING."""

    table: NamedTableRef
    ctes: list[CTEClause] = field(default_factory=list)
    using_clause: list[TableRef] = field(default_factory=list)
    where_expr: Expr | None = None
    returning: list[SelectItem] = field(default_factory=list)


@dataclass(slots=True)
class MergeWhenClause(ASTNode):
    """WHEN MATCHED / WHEN NOT MATCHED branch inside MERGE."""

    matched: bool
    condition: Expr | None = None
    action: str = "UPDATE"  # UPDATE | DELETE | INSERT
    assignments: list[Assignment] = field(default_factory=list)
    insert_columns: list[str] = field(default_factory=list)
    insert_values: list[Expr] = field(default_factory=list)


@dataclass(slots=True)
class MergeStmt(Statement):
    """SQL MERGE INTO target USING source ON ... statement."""

    target: NamedTableRef
    source: TableRef
    on_expr: Expr
    when_clauses: list[MergeWhenClause] = field(default_factory=list)


# ---------------------------------------------------------------------------
# DDL Statements & Actions
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ColumnConstraintAST(ASTNode):
    """Inline column-level constraint parsed within CREATE/ALTER TABLE."""

    kind: str  # NOT_NULL | NULL | PRIMARY_KEY | UNIQUE | CHECK | REFERENCES | DEFAULT | GENERATED
    name: str | None = None
    expr: Expr | None = None
    ref_table: NamedTableRef | None = None
    ref_columns: list[str] = field(default_factory=list)
    on_delete: str | None = None
    on_update: str | None = None
    autoincrement: bool = False
    generated_stored: bool = True


@dataclass(slots=True)
class ColumnSpecAST(ASTNode):
    """Column specification inside CREATE TABLE or ADD/MODIFY/CHANGE COLUMN."""

    name: str
    data_type_raw: str
    data_type: DataType | None = None
    constraints: list[ColumnConstraintAST] = field(default_factory=list)
    collation: str | None = None
    charset: str | None = None
    comment: str | None = None
    auto_increment: bool = False
    identity: bool = False
    identity_always: bool = False
    on_update_expr: Expr | None = None
    after_column: str | None = None
    first: bool = False


@dataclass(slots=True)
class TableConstraintAST(ASTNode):
    """Table-level constraint in CREATE TABLE or ALTER TABLE ADD CONSTRAINT."""

    kind: str  # PRIMARY_KEY | FOREIGN_KEY | UNIQUE | CHECK | EXCLUDE
    name: str | None = None
    columns: list[str] = field(default_factory=list)
    ref_table: NamedTableRef | None = None
    ref_columns: list[str] = field(default_factory=list)
    on_delete: str | None = None
    on_update: str | None = None
    check_expr: Expr | None = None
    deferrable: bool = False
    initially_deferred: bool = False
    not_valid: bool = False


@dataclass(slots=True)
class IndexKeyAST(ASTNode):
    """Index key column or expression with direction and nulls ordering."""

    expr: Expr
    direction: str = "ASC"
    nulls_order: str | None = None
    opclass: str | None = None


@dataclass(slots=True)
class InlineIndexAST(ASTNode):
    """MySQL inline KEY / INDEX / FULLTEXT / UNIQUE inside CREATE TABLE."""

    name: str | None
    columns: list[IndexKeyAST] = field(default_factory=list)
    unique: bool = False
    method: str = "BTREE"


@dataclass(slots=True)
class PartitionSpecAST(ASTNode):
    """Declarative PARTITION BY clause on CREATE TABLE."""

    strategy: str  # RANGE | LIST | HASH
    columns: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CreateTableStmt(Statement):
    """CREATE [TEMPORARY] TABLE statement."""

    table: NamedTableRef
    if_not_exists: bool = False
    temporary: bool = False
    columns: list[ColumnSpecAST] = field(default_factory=list)
    constraints: list[TableConstraintAST] = field(default_factory=list)
    inline_indexes: list[InlineIndexAST] = field(default_factory=list)
    as_select: SelectStmt | None = None
    partition_by: PartitionSpecAST | None = None
    options: dict[str, str] = field(default_factory=dict)
    strict: bool = False
    without_rowid: bool = False


@dataclass(slots=True)
class AlterAction(ASTNode):
    """Base class for individual actions inside an ALTER TABLE statement."""


@dataclass(slots=True)
class AddColumnAction(AlterAction):
    """ALTER TABLE ... ADD [COLUMN] ..."""

    column: ColumnSpecAST
    if_not_exists: bool = False


@dataclass(slots=True)
class DropColumnAction(AlterAction):
    """ALTER TABLE ... DROP [COLUMN] ..."""

    column_name: str
    if_exists: bool = False
    cascade: bool = False


@dataclass(slots=True)
class AlterColumnTypeAction(AlterAction):
    """ALTER TABLE ... ALTER [COLUMN] col [SET DATA] TYPE type [USING expr]."""

    column_name: str
    data_type_raw: str
    data_type: DataType | None = None
    using_expr: Expr | None = None
    collation: str | None = None


@dataclass(slots=True)
class SetNotNullAction(AlterAction):
    """ALTER TABLE ... ALTER COLUMN col SET NOT NULL."""

    column_name: str


@dataclass(slots=True)
class DropNotNullAction(AlterAction):
    """ALTER TABLE ... ALTER COLUMN col DROP NOT NULL."""

    column_name: str


@dataclass(slots=True)
class SetDefaultAction(AlterAction):
    """ALTER TABLE ... ALTER COLUMN col SET DEFAULT expr."""

    column_name: str
    default_expr: Expr


@dataclass(slots=True)
class DropDefaultAction(AlterAction):
    """ALTER TABLE ... ALTER COLUMN col DROP DEFAULT."""

    column_name: str


@dataclass(slots=True)
class RenameColumnAction(AlterAction):
    """ALTER TABLE ... RENAME [COLUMN] old TO new."""

    old_name: str
    new_name: str


@dataclass(slots=True)
class RenameTableAction(AlterAction):
    """ALTER TABLE ... RENAME TO new_name."""

    new_name: NamedTableRef


@dataclass(slots=True)
class AddConstraintAction(AlterAction):
    """ALTER TABLE ... ADD [CONSTRAINT name] ..."""

    constraint: TableConstraintAST


@dataclass(slots=True)
class DropConstraintAction(AlterAction):
    """ALTER TABLE ... DROP CONSTRAINT [IF EXISTS] name [CASCADE|RESTRICT]."""

    constraint_name: str
    if_exists: bool = False
    cascade: bool = False
    kind_hint: str | None = None


@dataclass(slots=True)
class ValidateConstraintAction(AlterAction):
    """PostgreSQL ALTER TABLE ... VALIDATE CONSTRAINT name."""

    constraint_name: str


@dataclass(slots=True)
class ModifyColumnAction(AlterAction):
    """MySQL/Oracle ALTER TABLE ... MODIFY [COLUMN] ..."""

    column: ColumnSpecAST


@dataclass(slots=True)
class ChangeColumnAction(AlterAction):
    """MySQL ALTER TABLE ... CHANGE [COLUMN] old_name new_col_spec."""

    old_name: str
    column: ColumnSpecAST


@dataclass(slots=True)
class AddIndexAction(AlterAction):
    """MySQL ALTER TABLE ... ADD [UNIQUE|FULLTEXT] INDEX ..."""

    index: InlineIndexAST


@dataclass(slots=True)
class DropIndexAction(AlterAction):
    """MySQL ALTER TABLE ... DROP INDEX name."""

    index_name: str


@dataclass(slots=True)
class SetTableOptionAction(AlterAction):
    """Table option / algorithm / lock / trigger enable-disable action."""

    option_name: str
    option_value: str


@dataclass(slots=True)
class AlterTableStmt(Statement):
    """ALTER TABLE statement containing one or more AlterAction items."""

    table: NamedTableRef
    if_exists: bool = False
    actions: list[AlterAction] = field(default_factory=list)
    algorithm: str | None = None
    lock_mode: str | None = None


@dataclass(slots=True)
class DropTableStmt(Statement):
    """DROP TABLE [IF EXISTS] t1, t2 [CASCADE|RESTRICT]."""

    tables: list[NamedTableRef] = field(default_factory=list)
    if_exists: bool = False
    cascade: bool = False
    restrict: bool = False


@dataclass(slots=True)
class TruncateStmt(Statement):
    """TRUNCATE [TABLE] t1, t2 [RESTART IDENTITY] [CASCADE]."""

    tables: list[NamedTableRef] = field(default_factory=list)
    restart_identity: bool = False
    cascade: bool = False


@dataclass(slots=True)
class CreateIndexStmt(Statement):
    """CREATE [UNIQUE] INDEX [CONCURRENTLY] [IF NOT EXISTS] name ON table (...)."""

    index_name: str
    table: NamedTableRef
    columns: list[IndexKeyAST] = field(default_factory=list)
    unique: bool = False
    if_not_exists: bool = False
    concurrently: bool = False
    using_method: str | None = None
    where_clause: Expr | None = None
    include_columns: list[str] = field(default_factory=list)
    algorithm: str | None = None
    lock_mode: str | None = None


@dataclass(slots=True)
class DropIndexStmt(Statement):
    """DROP INDEX [CONCURRENTLY] [IF EXISTS] name [ON table] [CASCADE]."""

    index_name: str
    table: NamedTableRef | None = None
    if_exists: bool = False
    concurrently: bool = False
    cascade: bool = False


@dataclass(slots=True)
class CreateViewStmt(Statement):
    """CREATE [OR REPLACE] [MATERIALIZED] VIEW name [(cols)] AS SELECT ..."""

    view: NamedTableRef
    query: SelectStmt
    or_replace: bool = False
    materialized: bool = False
    if_not_exists: bool = False
    columns: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DropViewStmt(Statement):
    """DROP [MATERIALIZED] VIEW [IF EXISTS] v1, v2 [CASCADE]."""

    views: list[NamedTableRef] = field(default_factory=list)
    materialized: bool = False
    if_exists: bool = False
    cascade: bool = False


@dataclass(slots=True)
class CreateTypeStmt(Statement):
    """CREATE TYPE name AS ENUM (...)."""

    name: NamedTableRef
    kind: str = "ENUM"
    enum_values: list[str] = field(default_factory=list)
    if_not_exists: bool = False


@dataclass(slots=True)
class AlterTypeStmt(Statement):
    """ALTER TYPE name ADD VALUE [IF NOT EXISTS] 'val' [BEFORE|AFTER 'other']."""

    name: NamedTableRef
    add_value: str | None = None
    before_value: str | None = None
    after_value: str | None = None
    if_not_exists: bool = False
    rename_from: str | None = None
    rename_to: str | None = None


@dataclass(slots=True)
class CreateSequenceStmt(Statement):
    """CREATE SEQUENCE [IF NOT EXISTS] name ..."""

    name: NamedTableRef
    if_not_exists: bool = False
    start_with: int = 1
    increment_by: int = 1
    min_value: int = 1
    max_value: int | None = None
    cycle: bool = False


@dataclass(slots=True)
class CreateTriggerStmt(Statement):
    """CREATE [OR REPLACE] TRIGGER name BEFORE|AFTER|INSTEAD OF events ON table ..."""

    trigger_name: str
    table: NamedTableRef
    timing: str  # BEFORE | AFTER | INSTEAD OF
    events: list[str] = field(default_factory=list)
    for_each_row: bool = True
    when_expr: Expr | None = None
    body_sql: str = ""
    or_replace: bool = False


@dataclass(slots=True)
class DropTriggerStmt(Statement):
    """DROP TRIGGER [IF EXISTS] name [ON table] [CASCADE]."""

    trigger_name: str
    table: NamedTableRef | None = None
    if_exists: bool = False
    cascade: bool = False


@dataclass(slots=True)
class CreateSchemaStmt(Statement):
    """CREATE SCHEMA [IF NOT EXISTS] name."""

    schema_name: str
    if_not_exists: bool = False


# ---------------------------------------------------------------------------
# Transaction, Locking & Session Statements
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BeginStmt(Statement):
    """BEGIN [TRANSACTION] / START TRANSACTION."""

    isolation_level: str | None = None
    read_only: bool = False


@dataclass(slots=True)
class CommitStmt(Statement):
    """COMMIT [TRANSACTION|WORK]."""


@dataclass(slots=True)
class RollbackStmt(Statement):
    """ROLLBACK [TO [SAVEPOINT] name]."""

    savepoint: str | None = None


@dataclass(slots=True)
class SavepointStmt(Statement):
    """SAVEPOINT name."""

    name: str


@dataclass(slots=True)
class LockTableStmt(Statement):
    """LOCK [TABLE] tables IN mode MODE."""

    tables: list[NamedTableRef] = field(default_factory=list)
    mode: str = "ACCESS EXCLUSIVE"
    nowait: bool = False


@dataclass(slots=True)
class SetStmt(Statement):
    """SET [LOCAL] parameter = value (e.g. SET lock_timeout = '2s')."""

    name: str
    value: Expr | str
    is_local: bool = False


@dataclass(slots=True)
class PragmaStmt(Statement):
    """SQLite PRAGMA name [= value | (arg)]."""

    name: str
    value: Expr | None = None


@dataclass(slots=True)
class ExplainStmt(Statement):
    """EXPLAIN [ANALYZE] <statement>."""

    statement: Statement
    analyze: bool = False
    format_name: str = "TEXT"


@dataclass(slots=True)
class AnalyzeStmt(Statement):
    """ANALYZE [table]."""

    table: NamedTableRef | None = None


@dataclass(slots=True)
class RawStmt(Statement):
    """Fallback unparsed statement container preserved with diagnostics."""

    raw_sql: str
