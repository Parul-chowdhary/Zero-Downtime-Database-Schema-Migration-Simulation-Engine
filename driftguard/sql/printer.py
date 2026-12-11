"""AST-to-SQL formatter and cross-dialect SQL transpiler."""

from __future__ import annotations

from dataclasses import dataclass, field

from driftguard.core.types import Dialect, parse_type_spec, render_type_for_dialect
from driftguard.sql.ast_nodes import (
    ASTNode,
    AddColumnAction,
    AddConstraintAction,
    AddIndexAction,
    AlterAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    AlterTypeStmt,
    AnalyzeStmt,
    ArrayLiteralExpr,
    Assignment,
    BeginStmt,
    BetweenExpr,
    BinaryOpExpr,
    CaseExpr,
    CastExpr,
    ChangeColumnAction,
    CollateExpr,
    ColumnConstraintAST,
    ColumnSpecAST,
    CommitStmt,
    CreateIndexStmt,
    CreateSchemaStmt,
    CreateSequenceStmt,
    CreateTableStmt,
    CreateTriggerStmt,
    CreateTypeStmt,
    CreateViewStmt,
    DeleteStmt,
    DropColumnAction,
    DropConstraintAction,
    DropDefaultAction,
    DropIndexAction,
    DropIndexStmt,
    DropNotNullAction,
    DropTableStmt,
    DropTriggerStmt,
    DropViewStmt,
    ExistsExpr,
    ExplainStmt,
    Expr,
    FunctionCallExpr,
    IdentifierExpr,
    InExpr,
    IndexKeyAST,
    InsertStmt,
    IsExpr,
    JoinTableRef,
    LikeExpr,
    LiteralExpr,
    LockTableStmt,
    MergeStmt,
    ModifyColumnAction,
    NamedTableRef,
    OrderByItem,
    ParameterExpr,
    PragmaStmt,
    RawExpr,
    RawStmt,
    RenameColumnAction,
    RenameTableAction,
    RollbackStmt,
    RowExpr,
    SavepointStmt,
    SelectItem,
    SelectStmt,
    SetDefaultAction,
    SetNotNullAction,
    SetStmt,
    SetTableOptionAction,
    StarExpr,
    Statement,
    SubqueryExpr,
    SubqueryTableRef,
    SubscriptExpr,
    TableConstraintAST,
    TableRef,
    TruncateStmt,
    UnaryOpExpr,
    UpdateStmt,
    ValidateConstraintAction,
    WindowSpec,
)
from driftguard.sql.dialects import quote_identifier
from driftguard.sql.parser import parse_sql


@dataclass(slots=True)
class TranspileResult:
    """Result of formatting or transpiling SQL statements to a target dialect."""

    sql: str
    target_dialect: Dialect
    warnings: list[str] = field(default_factory=list)


class SQLPrinter:
    """Renders AST nodes into formatted SQL for a chosen target dialect."""

    def __init__(self, dialect: Dialect = Dialect.POSTGRESQL, *, pretty: bool = True) -> None:
        self.dialect = dialect
        self.pretty = pretty
        self.warnings: list[str] = []

    def format_node(self, node: ASTNode) -> str:
        """Render any Statement or Expr node into SQL text."""
        if isinstance(node, Expr):
            return self.format_expr(node)
        if isinstance(node, Statement):
            return self.format_statement(node)
        return str(node)

    def _q(self, ident: str) -> str:
        return quote_identifier(ident, self.dialect)

    def _tbl(self, ref: NamedTableRef) -> str:
        if ref.schema:
            return f"{self._q(ref.schema)}.{self._q(ref.name)}"
        return self._q(ref.name)

    def format_statement(self, stmt: Statement) -> str:
        """Render a top-level SQL statement."""
        if isinstance(stmt, SelectStmt):
            return self._fmt_select(stmt)
        if isinstance(stmt, InsertStmt):
            return self._fmt_insert(stmt)
        if isinstance(stmt, UpdateStmt):
            return self._fmt_update(stmt)
        if isinstance(stmt, DeleteStmt):
            return self._fmt_delete(stmt)
        if isinstance(stmt, MergeStmt):
            return self._fmt_merge(stmt)
        if isinstance(stmt, CreateTableStmt):
            return self._fmt_create_table(stmt)
        if isinstance(stmt, AlterTableStmt):
            return self._fmt_alter_table(stmt)
        if isinstance(stmt, DropTableStmt):
            ie = "IF EXISTS " if stmt.if_exists else ""
            tbls = ", ".join(self._tbl(t) for t in stmt.tables)
            suffix = " CASCADE" if stmt.cascade and self.dialect != Dialect.SQLITE else ""
            return f"DROP TABLE {ie}{tbls}{suffix}"
        if isinstance(stmt, TruncateStmt):
            tbls = ", ".join(self._tbl(t) for t in stmt.tables)
            if self.dialect == Dialect.SQLITE:
                return "; ".join(f"DELETE FROM {self._tbl(t)}" for t in stmt.tables)
            return f"TRUNCATE TABLE {tbls}"
        if isinstance(stmt, CreateIndexStmt):
            return self._fmt_create_index(stmt)
        if isinstance(stmt, DropIndexStmt):
            ie = "IF EXISTS " if stmt.if_exists else ""
            conc = "CONCURRENTLY " if stmt.concurrently and self.dialect == Dialect.POSTGRESQL else ""
            on_part = f" ON {self._tbl(stmt.table)}" if stmt.table and self.dialect == Dialect.MYSQL else ""
            return f"DROP INDEX {conc}{ie}{self._q(stmt.index_name)}{on_part}"
        if isinstance(stmt, CreateViewStmt):
            orr = "OR REPLACE " if stmt.or_replace and self.dialect != Dialect.SQLITE else ""
            mat = "MATERIALIZED " if stmt.materialized and self.dialect == Dialect.POSTGRESQL else ""
            ine = "IF NOT EXISTS " if stmt.if_not_exists else ""
            cols = f" ({', '.join(self._q(c) for c in stmt.columns)})" if stmt.columns else ""
            return f"CREATE {orr}{mat}VIEW {ine}{self._tbl(stmt.view)}{cols} AS {self._fmt_select(stmt.query)}"
        if isinstance(stmt, DropViewStmt):
            mat = "MATERIALIZED " if stmt.materialized and self.dialect == Dialect.POSTGRESQL else ""
            ie = "IF EXISTS " if stmt.if_exists else ""
            return f"DROP {mat}VIEW {ie}{', '.join(self._tbl(v) for v in stmt.views)}"
        if isinstance(stmt, CreateTypeStmt):
            vals = ", ".join(self._quote_str(v) for v in stmt.enum_values)
            return f"CREATE TYPE {self._tbl(stmt.name)} AS {stmt.kind} ({vals})"
        if isinstance(stmt, AlterTypeStmt):
            if stmt.add_value is not None:
                ine = "IF NOT EXISTS " if stmt.if_not_exists else ""
                return f"ALTER TYPE {self._tbl(stmt.name)} ADD VALUE {ine}{self._quote_str(stmt.add_value)}"
            return f"ALTER TYPE {self._tbl(stmt.name)} RENAME VALUE {self._quote_str(stmt.rename_from or '')} TO {self._quote_str(stmt.rename_to or '')}"
        if isinstance(stmt, CreateSequenceStmt):
            ine = "IF NOT EXISTS " if stmt.if_not_exists else ""
            return (
                f"CREATE SEQUENCE {ine}{self._tbl(stmt.name)} "
                f"START WITH {stmt.start_with} INCREMENT BY {stmt.increment_by}"
            )
        if isinstance(stmt, CreateTriggerStmt):
            evs = " OR ".join(stmt.events)
            gran = "FOR EACH ROW" if stmt.for_each_row else "FOR EACH STATEMENT"
            when = f" WHEN ({self.format_expr(stmt.when_expr)})" if stmt.when_expr else ""
            return (
                f"CREATE TRIGGER {self._q(stmt.trigger_name)} {stmt.timing} {evs} "
                f"ON {self._tbl(stmt.table)} {gran}{when} {stmt.body_sql}".strip()
            )
        if isinstance(stmt, DropTriggerStmt):
            ie = "IF EXISTS " if stmt.if_exists else ""
            on_t = f" ON {self._tbl(stmt.table)}" if stmt.table else ""
            return f"DROP TRIGGER {ie}{self._q(stmt.trigger_name)}{on_t}"
        if isinstance(stmt, CreateSchemaStmt):
            ine = "IF NOT EXISTS " if stmt.if_not_exists else ""
            return f"CREATE SCHEMA {ine}{self._q(stmt.schema_name)}"
        if isinstance(stmt, BeginStmt):
            return "BEGIN TRANSACTION"
        if isinstance(stmt, CommitStmt):
            return "COMMIT"
        if isinstance(stmt, RollbackStmt):
            return f"ROLLBACK TO SAVEPOINT {self._q(stmt.savepoint)}" if stmt.savepoint else "ROLLBACK"
        if isinstance(stmt, SavepointStmt):
            return f"SAVEPOINT {self._q(stmt.name)}"
        if isinstance(stmt, LockTableStmt):
            tbls = ", ".join(self._tbl(t) for t in stmt.tables)
            return f"LOCK TABLE {tbls} IN {stmt.mode} MODE"
        if isinstance(stmt, SetStmt):
            val = stmt.value if isinstance(stmt.value, str) else self.format_expr(stmt.value)
            loc = "LOCAL " if stmt.is_local else ""
            return f"SET {loc}{stmt.name} = {val}"
        if isinstance(stmt, PragmaStmt):
            return f"PRAGMA {stmt.name} = {self.format_expr(stmt.value)}" if stmt.value else f"PRAGMA {stmt.name}"
        if isinstance(stmt, ExplainStmt):
            ana = "ANALYZE " if stmt.analyze else ""
            return f"EXPLAIN {ana}{self.format_statement(stmt.statement)}"
        if isinstance(stmt, AnalyzeStmt):
            return f"ANALYZE {self._tbl(stmt.table)}" if stmt.table else "ANALYZE"
        if isinstance(stmt, RawStmt):
            return stmt.raw_sql
        return ""

    # ------------------------------------------------------------------
    # DML Formatting
    # ------------------------------------------------------------------

    def _fmt_select(self, stmt: SelectStmt) -> str:
        parts: list[str] = []
        if stmt.ctes:
            rec = "RECURSIVE " if stmt.recursive else ""
            cte_strs = []
            for cte in stmt.ctes:
                cols = f"({', '.join(self._q(c) for c in cte.columns)})" if cte.columns else ""
                cte_strs.append(f"{self._q(cte.name)}{cols} AS ({self.format_statement(cte.query)})")
            parts.append(f"WITH {rec}{', '.join(cte_strs)}")

        sel_head = ["SELECT"]
        if stmt.distinct:
            sel_head.append("DISTINCT")
            if stmt.distinct_on:
                if self.dialect == Dialect.POSTGRESQL:
                    sel_head.append(f"ON ({', '.join(self.format_expr(e) for e in stmt.distinct_on)})")
                else:
                    self.warnings.append("DISTINCT ON is PostgreSQL-specific; translated to plain DISTINCT.")
        if stmt.top_count is not None and self.dialect == Dialect.MSSQL:
            sel_head.append(f"TOP ({self.format_expr(stmt.top_count)})")

        sel_head.append(", ".join(self._fmt_select_item(i) for i in stmt.items))
        parts.append(" ".join(sel_head))

        if stmt.from_clause:
            parts.append("FROM " + ", ".join(self._fmt_table_ref(t) for t in stmt.from_clause))
        if stmt.where_expr is not None:
            parts.append("WHERE " + self.format_expr(stmt.where_expr))
        if stmt.group_by:
            parts.append("GROUP BY " + ", ".join(self.format_expr(e) for e in stmt.group_by))
        if stmt.having_expr is not None:
            parts.append("HAVING " + self.format_expr(stmt.having_expr))
        if stmt.qualify_expr is not None:
            parts.append("QUALIFY " + self.format_expr(stmt.qualify_expr))

        if stmt.set_op and stmt.set_right:
            all_kw = " ALL" if stmt.set_all else ""
            parts.append(f"{stmt.set_op}{all_kw} {self._fmt_select(stmt.set_right)}")

        if stmt.order_by:
            parts.append("ORDER BY " + ", ".join(self._fmt_order_by(o) for o in stmt.order_by))

        limit_expr = stmt.limit_expr or (stmt.top_count if self.dialect != Dialect.MSSQL else None)
        if limit_expr is not None:
            if self.dialect == Dialect.MSSQL and stmt.offset_expr is None:
                pass
            elif self.dialect == Dialect.ORACLE:
                parts.append(f"FETCH FIRST {self.format_expr(limit_expr)} ROWS ONLY")
            else:
                parts.append(f"LIMIT {self.format_expr(limit_expr)}")
        if stmt.offset_expr is not None:
            parts.append(f"OFFSET {self.format_expr(stmt.offset_expr)}")

        for lock in stmt.locking:
            if self.dialect != Dialect.SQLITE:
                of_p = f" OF {', '.join(self._q(t) for t in lock.of_tables)}" if lock.of_tables else ""
                tail = " NOWAIT" if lock.nowait else (" SKIP LOCKED" if lock.skip_locked else "")
                parts.append(f"FOR {lock.mode}{of_p}{tail}")

        sep = "\n" if self.pretty else " "
        return sep.join(parts)

    def _fmt_select_item(self, item: SelectItem) -> str:
        s = self.format_expr(item.expr)
        return f"{s} AS {self._q(item.alias)}" if item.alias else s

    def _fmt_table_ref(self, ref: TableRef) -> str:
        if isinstance(ref, NamedTableRef):
            base = self._tbl(ref)
            return f"{base} AS {self._q(ref.alias)}" if ref.alias else base
        if isinstance(ref, SubqueryTableRef):
            lat = "LATERAL " if ref.lateral else ""
            al = f" AS {self._q(ref.alias)}" if ref.alias else ""
            return f"{lat}({self._fmt_select(ref.query)}){al}"
        if isinstance(ref, JoinTableRef):
            nat = "NATURAL " if ref.natural else ""
            jkw = f"{nat}{ref.join_type} JOIN"
            cond = ""
            if ref.on_expr is not None:
                cond = f" ON {self.format_expr(ref.on_expr)}"
            elif ref.using_cols:
                cond = f" USING ({', '.join(self._q(c) for c in ref.using_cols)})"
            return f"{self._fmt_table_ref(ref.left)} {jkw} {self._fmt_table_ref(ref.right)}{cond}"
        return ""

    def _fmt_order_by(self, item: OrderByItem) -> str:
        s = f"{self.format_expr(item.expr)} {item.direction}"
        if item.nulls_order and self.dialect in {Dialect.POSTGRESQL, Dialect.SQLITE, Dialect.ORACLE}:
            s += f" NULLS {item.nulls_order}"
        return s

    def _fmt_insert(self, stmt: InsertStmt) -> str:
        ign = "IGNORE " if stmt.ignore and self.dialect == Dialect.MYSQL else ""
        cols = f" ({', '.join(self._q(c) for c in stmt.columns)})" if stmt.columns else ""
        head = f"INSERT {ign}INTO {self._tbl(stmt.table)}{cols}"
        if stmt.default_values:
            body = "DEFAULT VALUES"
        elif stmt.select_query:
            body = self._fmt_select(stmt.select_query)
        else:
            rows = [f"({', '.join(self.format_expr(e) for e in row)})" for row in stmt.values_rows]
            body = f"VALUES {', '.join(rows)}"
        tail = ""
        if stmt.on_conflict:
            oc = stmt.on_conflict
            tgt = f"({', '.join(self._q(c) for c in oc.target_columns)})" if oc.target_columns else ""
            if oc.do_nothing:
                tail = f" ON CONFLICT {tgt} DO NOTHING".strip()
            else:
                sets = ", ".join(self._fmt_assign(a) for a in oc.assignments)
                tail = f" ON CONFLICT {tgt} DO UPDATE SET {sets}"
        elif stmt.on_duplicate_update:
            sets = ", ".join(self._fmt_assign(a) for a in stmt.on_duplicate_update)
            tail = f" ON DUPLICATE KEY UPDATE {sets}"
        ret = ""
        if stmt.returning and self.dialect in {Dialect.POSTGRESQL, Dialect.SQLITE}:
            ret = " RETURNING " + ", ".join(self._fmt_select_item(r) for r in stmt.returning)
        return f"{head} {body}{tail}{ret}"

    def _fmt_update(self, stmt: UpdateStmt) -> str:
        sets = ", ".join(self._fmt_assign(a) for a in stmt.assignments)
        parts = [f"UPDATE {self._fmt_table_ref(stmt.table)} SET {sets}"]
        if stmt.from_clause:
            parts.append("FROM " + ", ".join(self._fmt_table_ref(t) for t in stmt.from_clause))
        if stmt.where_expr:
            parts.append("WHERE " + self.format_expr(stmt.where_expr))
        if stmt.returning and self.dialect in {Dialect.POSTGRESQL, Dialect.SQLITE}:
            parts.append("RETURNING " + ", ".join(self._fmt_select_item(r) for r in stmt.returning))
        return " ".join(parts)

    def _fmt_delete(self, stmt: DeleteStmt) -> str:
        parts = [f"DELETE FROM {self._fmt_table_ref(stmt.table)}"]
        if stmt.using_clause:
            parts.append("USING " + ", ".join(self._fmt_table_ref(t) for t in stmt.using_clause))
        if stmt.where_expr:
            parts.append("WHERE " + self.format_expr(stmt.where_expr))
        if stmt.returning and self.dialect in {Dialect.POSTGRESQL, Dialect.SQLITE}:
            parts.append("RETURNING " + ", ".join(self._fmt_select_item(r) for r in stmt.returning))
        return " ".join(parts)

    def _fmt_merge(self, stmt: MergeStmt) -> str:
        parts = [f"MERGE INTO {self._fmt_table_ref(stmt.target)} USING {self._fmt_table_ref(stmt.source)} ON {self.format_expr(stmt.on_expr)}"]
        for w in stmt.when_clauses:
            kind = "MATCHED" if w.matched else "NOT MATCHED"
            cond = f" AND {self.format_expr(w.condition)}" if w.condition else ""
            if w.action == "DELETE":
                act = "DELETE"
            elif w.action == "UPDATE":
                act = "UPDATE SET " + ", ".join(self._fmt_assign(a) for a in w.assignments)
            else:
                cols = f" ({', '.join(self._q(c) for c in w.insert_columns)})" if w.insert_columns else ""
                vals = ", ".join(self.format_expr(v) for v in w.insert_values)
                act = f"INSERT{cols} VALUES ({vals})"
            parts.append(f"WHEN {kind}{cond} THEN {act}")
        return " ".join(parts)

    def _fmt_assign(self, assign: Assignment) -> str:
        return f"{self._q(assign.column)} = {self.format_expr(assign.value)}"

    # ------------------------------------------------------------------
    # DDL Formatting
    # ------------------------------------------------------------------

    def _fmt_create_table(self, stmt: CreateTableStmt) -> str:
        temp = "TEMPORARY " if stmt.temporary else ""
        ine = "IF NOT EXISTS " if stmt.if_not_exists and self.dialect != Dialect.ORACLE else ""
        if stmt.as_select:
            return f"CREATE {temp}TABLE {ine}{self._tbl(stmt.table)} AS {self._fmt_select(stmt.as_select)}"
        entries = [self._fmt_col_spec(c) for c in stmt.columns]
        entries.extend(self._fmt_table_constraint(c) for c in stmt.constraints)
        if self.dialect == Dialect.MYSQL:
            for idx in stmt.inline_indexes:
                uk = "UNIQUE " if idx.unique else ""
                nm = f"{self._q(idx.name)} " if idx.name else ""
                cols = ", ".join(self._fmt_index_key(k) for k in idx.columns)
                entries.append(f"{uk}KEY {nm}({cols})")
        sep = ",\n  " if self.pretty else ", "
        prefix = "\n  " if self.pretty else ""
        suffix = "\n" if self.pretty else ""
        body = f"({prefix}{sep.join(entries)}{suffix})" if entries else ""
        tail = ""
        if self.dialect == Dialect.SQLITE:
            if stmt.without_rowid:
                tail += " WITHOUT ROWID"
            if stmt.strict:
                tail += " STRICT"
        elif self.dialect == Dialect.MYSQL and stmt.options:
            tail = " " + " ".join(f"{k}={v}" for k, v in stmt.options.items())
        return f"CREATE {temp}TABLE {ine}{self._tbl(stmt.table)} {body}{tail}".strip()

    def _fmt_col_spec(self, col: ColumnSpecAST) -> str:
        dtype = col.data_type or parse_type_spec(col.data_type_raw, self.dialect)
        type_sql = render_type_for_dialect(dtype, self.dialect)
        parts = [self._q(col.name), type_sql]
        for con in col.constraints:
            if con.kind == "NOT_NULL":
                parts.append("NOT NULL")
            elif con.kind == "NULL":
                parts.append("NULL")
            elif con.kind == "PRIMARY_KEY":
                pk = "PRIMARY KEY"
                if con.autoincrement and self.dialect == Dialect.SQLITE:
                    pk += " AUTOINCREMENT"
                parts.append(pk)
            elif con.kind == "UNIQUE":
                parts.append("UNIQUE")
            elif con.kind == "DEFAULT" and con.expr is not None:
                parts.append(f"DEFAULT {self.format_expr(con.expr)}")
            elif con.kind == "CHECK" and con.expr is not None:
                parts.append(f"CHECK ({self.format_expr(con.expr)})")
            elif con.kind == "REFERENCES" and con.ref_table is not None:
                rc = f"({', '.join(self._q(x) for x in con.ref_columns)})" if con.ref_columns else ""
                ref = f"REFERENCES {self._tbl(con.ref_table)}{rc}"
                if con.on_delete:
                    ref += f" ON DELETE {con.on_delete}"
                if con.on_update:
                    ref += f" ON UPDATE {con.on_update}"
                parts.append(ref)
            elif con.kind == "GENERATED" and con.expr is not None:
                kind = "STORED" if con.generated_stored else "VIRTUAL"
                parts.append(f"GENERATED ALWAYS AS ({self.format_expr(con.expr)}) {kind}")
        if col.auto_increment and self.dialect == Dialect.MYSQL:
            parts.append("AUTO_INCREMENT")
        if col.identity and self.dialect in {Dialect.POSTGRESQL, Dialect.ORACLE}:
            parts.append(f"GENERATED {'ALWAYS' if col.identity_always else 'BY DEFAULT'} AS IDENTITY")
        return " ".join(parts)

    def _fmt_table_constraint(self, con: TableConstraintAST) -> str:
        prefix = f"CONSTRAINT {self._q(con.name)} " if con.name else ""
        cols = ", ".join(self._q(c) for c in con.columns)
        if con.kind == "PRIMARY_KEY":
            body = f"PRIMARY KEY ({cols})"
        elif con.kind == "UNIQUE":
            body = f"UNIQUE ({cols})"
        elif con.kind == "FOREIGN_KEY" and con.ref_table is not None:
            rcols = f" ({', '.join(self._q(c) for c in con.ref_columns)})" if con.ref_columns else ""
            body = f"FOREIGN KEY ({cols}) REFERENCES {self._tbl(con.ref_table)}{rcols}"
            if con.on_delete:
                body += f" ON DELETE {con.on_delete}"
            if con.on_update:
                body += f" ON UPDATE {con.on_update}"
        elif con.kind == "CHECK" and con.check_expr is not None:
            body = f"CHECK ({self.format_expr(con.check_expr)})"
        else:
            body = f"{con.kind} ({cols})"
        if con.not_valid and self.dialect == Dialect.POSTGRESQL:
            body += " NOT VALID"
        return prefix + body

    def _fmt_alter_table(self, stmt: AlterTableStmt) -> str:
        ie = "IF EXISTS " if stmt.if_exists and self.dialect == Dialect.POSTGRESQL else ""
        acts = [self._fmt_alter_action(a) for a in stmt.actions]
        return f"ALTER TABLE {ie}{self._tbl(stmt.table)} {', '.join(acts)}"

    def _fmt_alter_action(self, act: AlterAction) -> str:
        if isinstance(act, AddColumnAction):
            ine = "IF NOT EXISTS " if act.if_not_exists and self.dialect == Dialect.POSTGRESQL else ""
            return f"ADD COLUMN {ine}{self._fmt_col_spec(act.column)}"
        if isinstance(act, DropColumnAction):
            ie = "IF EXISTS " if act.if_exists and self.dialect == Dialect.POSTGRESQL else ""
            cas = " CASCADE" if act.cascade and self.dialect == Dialect.POSTGRESQL else ""
            return f"DROP COLUMN {ie}{self._q(act.column_name)}{cas}"
        if isinstance(act, AlterColumnTypeAction):
            dtype = act.data_type or parse_type_spec(act.data_type_raw, self.dialect)
            tsql = render_type_for_dialect(dtype, self.dialect)
            if self.dialect == Dialect.MYSQL:
                return f"MODIFY COLUMN {self._q(act.column_name)} {tsql}"
            if self.dialect == Dialect.MSSQL:
                return f"ALTER COLUMN {self._q(act.column_name)} {tsql}"
            using = f" USING {self.format_expr(act.using_expr)}" if act.using_expr else ""
            return f"ALTER COLUMN {self._q(act.column_name)} TYPE {tsql}{using}"
        if isinstance(act, SetNotNullAction):
            return f"ALTER COLUMN {self._q(act.column_name)} SET NOT NULL"
        if isinstance(act, DropNotNullAction):
            return f"ALTER COLUMN {self._q(act.column_name)} DROP NOT NULL"
        if isinstance(act, SetDefaultAction):
            return f"ALTER COLUMN {self._q(act.column_name)} SET DEFAULT {self.format_expr(act.default_expr)}"
        if isinstance(act, DropDefaultAction):
            return f"ALTER COLUMN {self._q(act.column_name)} DROP DEFAULT"
        if isinstance(act, RenameColumnAction):
            return f"RENAME COLUMN {self._q(act.old_name)} TO {self._q(act.new_name)}"
        if isinstance(act, RenameTableAction):
            return f"RENAME TO {self._tbl(act.new_name)}"
        if isinstance(act, AddConstraintAction):
            return f"ADD {self._fmt_table_constraint(act.constraint)}"
        if isinstance(act, DropConstraintAction):
            ie = "IF EXISTS " if act.if_exists and self.dialect == Dialect.POSTGRESQL else ""
            cas = " CASCADE" if act.cascade and self.dialect == Dialect.POSTGRESQL else ""
            return f"DROP CONSTRAINT {ie}{self._q(act.constraint_name)}{cas}"
        if isinstance(act, ValidateConstraintAction):
            return f"VALIDATE CONSTRAINT {self._q(act.constraint_name)}"
        if isinstance(act, ModifyColumnAction):
            return f"MODIFY COLUMN {self._fmt_col_spec(act.column)}"
        if isinstance(act, ChangeColumnAction):
            return f"CHANGE COLUMN {self._q(act.old_name)} {self._fmt_col_spec(act.column)}"
        if isinstance(act, AddIndexAction):
            uk = "UNIQUE " if act.index.unique else ""
            nm = self._q(act.index.name) if act.index.name else ""
            cols = ", ".join(self._fmt_index_key(k) for k in act.index.columns)
            return f"ADD {uk}INDEX {nm} ({cols})".strip()
        if isinstance(act, DropIndexAction):
            return f"DROP INDEX {self._q(act.index_name)}"
        if isinstance(act, SetTableOptionAction):
            return f"{act.option_name}={act.option_value}"
        return ""

    def _fmt_create_index(self, stmt: CreateIndexStmt) -> str:
        uk = "UNIQUE " if stmt.unique else ""
        conc = "CONCURRENTLY " if stmt.concurrently and self.dialect == Dialect.POSTGRESQL else ""
        ine = "IF NOT EXISTS " if stmt.if_not_exists else ""
        using = f"USING {stmt.using_method} " if stmt.using_method and self.dialect == Dialect.POSTGRESQL else ""
        cols = ", ".join(self._fmt_index_key(k) for k in stmt.columns)
        inc = f" INCLUDE ({', '.join(self._q(c) for c in stmt.include_columns)})" if stmt.include_columns and self.dialect in {Dialect.POSTGRESQL, Dialect.MSSQL} else ""
        wh = f" WHERE {self.format_expr(stmt.where_clause)}" if stmt.where_clause else ""
        return f"CREATE {uk}INDEX {conc}{ine}{self._q(stmt.index_name)} ON {self._tbl(stmt.table)} {using}({cols}){inc}{wh}".strip()

    def _fmt_index_key(self, key: IndexKeyAST) -> str:
        s = self.format_expr(key.expr)
        if key.direction.upper() == "DESC":
            s += " DESC"
        if key.nulls_order and self.dialect in {Dialect.POSTGRESQL, Dialect.SQLITE}:
            s += f" NULLS {key.nulls_order}"
        return s

    # ------------------------------------------------------------------
    # Expression Formatting
    # ------------------------------------------------------------------

    def format_expr(self, expr: Expr) -> str:
        """Render any AST Expr node into SQL syntax."""
        if isinstance(expr, LiteralExpr):
            if expr.literal_kind == "null":
                return "NULL"
            if expr.literal_kind == "bool":
                return "TRUE" if expr.value else "FALSE"
            if expr.literal_kind == "default":
                return "DEFAULT"
            if expr.literal_kind == "interval":
                return f"INTERVAL '{expr.value}'"
            if expr.literal_kind in {"int", "float"}:
                return str(expr.value)
            if expr.literal_kind in {"hex_literal", "bit_literal"}:
                return str(expr.value)
            return self._quote_str(str(expr.value))

        if isinstance(expr, IdentifierExpr):
            return ".".join(self._q(p) for p in expr.parts)
        if isinstance(expr, StarExpr):
            return f"{self._q(expr.qualifier)}.*" if expr.qualifier else "*"
        if isinstance(expr, ParameterExpr):
            return expr.raw
        if isinstance(expr, UnaryOpExpr):
            space = " " if expr.op.isalpha() else ""
            return f"{expr.op}{space}{self.format_expr(expr.operand)}"
        if isinstance(expr, BinaryOpExpr):
            return f"({self.format_expr(expr.left)} {expr.op} {self.format_expr(expr.right)})"
        if isinstance(expr, IsExpr):
            neg = "NOT " if expr.negated else ""
            if expr.target == "DISTINCT_FROM" and expr.distinct_rhs is not None:
                return f"{self.format_expr(expr.expr)} IS {neg}DISTINCT FROM {self.format_expr(expr.distinct_rhs)}"
            return f"{self.format_expr(expr.expr)} IS {neg}{expr.target}"
        if isinstance(expr, BetweenExpr):
            neg = "NOT " if expr.negated else ""
            return f"{self.format_expr(expr.expr)} {neg}BETWEEN {self.format_expr(expr.low)} AND {self.format_expr(expr.high)}"
        if isinstance(expr, InExpr):
            neg = "NOT " if expr.negated else ""
            inner = self._fmt_select(expr.subquery) if expr.subquery else ", ".join(self.format_expr(v) for v in expr.values)
            return f"{self.format_expr(expr.expr)} {neg}IN ({inner})"
        if isinstance(expr, LikeExpr):
            neg = "NOT " if expr.negated else ""
            op = "LIKE" if (expr.operator == "ILIKE" and self.dialect != Dialect.POSTGRESQL) else expr.operator
            esc = f" ESCAPE {self.format_expr(expr.escape)}" if expr.escape else ""
            return f"{self.format_expr(expr.expr)} {neg}{op} {self.format_expr(expr.pattern)}{esc}"
        if isinstance(expr, CaseExpr):
            op = f" {self.format_expr(expr.operand)}" if expr.operand else ""
            whens = " ".join(f"WHEN {self.format_expr(w.condition)} THEN {self.format_expr(w.result)}" for w in expr.whens)
            els = f" ELSE {self.format_expr(expr.else_expr)}" if expr.else_expr else ""
            return f"CASE{op} {whens}{els} END"
        if isinstance(expr, CastExpr):
            dtype = expr.data_type or parse_type_spec(expr.type_raw, self.dialect)
            tsql = render_type_for_dialect(dtype, self.dialect)
            kw = "TRY_CAST" if expr.try_cast else "CAST"
            return f"{kw}({self.format_expr(expr.expr)} AS {tsql})"
        if isinstance(expr, CollateExpr):
            return f"{self.format_expr(expr.expr)} COLLATE {expr.collation}"
        if isinstance(expr, FunctionCallExpr):
            dist = "DISTINCT " if expr.distinct else ""
            args = ", ".join(self.format_expr(a) for a in expr.args)
            base = f"{expr.name}({dist}{args})"
            if expr.filter_where is not None:
                base += f" FILTER (WHERE {self.format_expr(expr.filter_where)})"
            if expr.over is not None:
                base += f" OVER {self._fmt_window(expr.over)}"
            return base
        if isinstance(expr, SubqueryExpr):
            return f"({self._fmt_select(expr.query)})"
        if isinstance(expr, ExistsExpr):
            neg = "NOT " if expr.negated else ""
            return f"{neg}EXISTS ({self._fmt_select(expr.query)})"
        if isinstance(expr, ArrayLiteralExpr):
            return f"ARRAY[{', '.join(self.format_expr(e) for e in expr.elements)}]"
        if isinstance(expr, SubscriptExpr):
            return f"{self.format_expr(expr.base)}[{self.format_expr(expr.index)}]"
        if isinstance(expr, RowExpr):
            return f"({', '.join(self.format_expr(e) for e in expr.elements)})"
        if isinstance(expr, RawExpr):
            return expr.raw_sql
        return ""

    def _fmt_window(self, win: WindowSpec) -> str:
        if win.window_name and not win.partition_by and not win.order_by and not win.frame_unit:
            return self._q(win.window_name)
        parts: list[str] = []
        if win.window_name:
            parts.append(self._q(win.window_name))
        if win.partition_by:
            parts.append("PARTITION BY " + ", ".join(self.format_expr(e) for e in win.partition_by))
        if win.order_by:
            parts.append("ORDER BY " + ", ".join(self._fmt_order_by(o) for o in win.order_by))
        if win.frame_unit and win.frame_start:
            if win.frame_end:
                parts.append(f"{win.frame_unit} BETWEEN {win.frame_start} AND {win.frame_end}")
            else:
                parts.append(f"{win.frame_unit} {win.frame_start}")
        return f"({' '.join(parts)})"

    @staticmethod
    def _quote_str(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"


def format_sql(
    node: ASTNode,
    dialect: Dialect | str = Dialect.POSTGRESQL,
    *,
    pretty: bool = True,
) -> str:
    """Format an AST node back into SQL in the specified dialect."""
    d = dialect if isinstance(dialect, Dialect) else Dialect.parse(dialect)
    return SQLPrinter(d, pretty=pretty).format_node(node)


def transpile_sql(
    sql: str,
    source_dialect: Dialect | str,
    target_dialect: Dialect | str,
    *,
    pretty: bool = True,
) -> TranspileResult:
    """Parse SQL in source_dialect and render equivalent SQL in target_dialect."""
    src = source_dialect if isinstance(source_dialect, Dialect) else Dialect.parse(source_dialect)
    dst = target_dialect if isinstance(target_dialect, Dialect) else Dialect.parse(target_dialect)
    parsed = parse_sql(sql, dialect=src, recover_errors=False)
    printer = SQLPrinter(dst, pretty=pretty)
    rendered = [printer.format_statement(s) + ";" for s in parsed.statements]
    return TranspileResult(
        sql="\n\n".join(rendered),
        target_dialect=dst,
        warnings=printer.warnings,
    )
