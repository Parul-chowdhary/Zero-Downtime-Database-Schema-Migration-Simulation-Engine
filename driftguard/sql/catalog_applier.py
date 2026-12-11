"""Applies parsed DDL AST statements onto a DatabaseCatalog to materialize schemas."""

from __future__ import annotations

from driftguard.core.catalog import (
    ColumnDef,
    ConstraintDef,
    ConstraintKind,
    DatabaseCatalog,
    EnumTypeDef,
    IndexColumn,
    IndexDef,
    IndexMethod,
    ReferentialAction,
    SequenceDef,
    TableDef,
    TriggerDef,
    TriggerEvent,
    TriggerTiming,
    ViewDef,
)
from driftguard.core.errors import CatalogError
from driftguard.core.types import Dialect, parse_type_spec
from driftguard.sql.ast_nodes import (
    AddColumnAction,
    AddConstraintAction,
    AddIndexAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    AlterTypeStmt,
    ChangeColumnAction,
    ColumnSpecAST,
    CreateIndexStmt,
    CreateSequenceStmt,
    CreateTableStmt,
    CreateTriggerStmt,
    CreateTypeStmt,
    CreateViewStmt,
    DropColumnAction,
    DropConstraintAction,
    DropDefaultAction,
    DropIndexAction,
    DropIndexStmt,
    DropNotNullAction,
    DropTableStmt,
    DropTriggerStmt,
    DropViewStmt,
    IdentifierExpr,
    ModifyColumnAction,
    RenameColumnAction,
    RenameTableAction,
    SetDefaultAction,
    SetNotNullAction,
    Statement,
    TableConstraintAST,
    ValidateConstraintAction,
)
from driftguard.sql.dialects import get_dialect_spec
from driftguard.sql.parser import parse_sql
from driftguard.sql.printer import format_sql


class CatalogApplier:
    """Applies parsed DDL statements sequentially onto a DatabaseCatalog."""

    def __init__(self, catalog: DatabaseCatalog) -> None:
        self.catalog = catalog
        self.dialect = catalog.dialect

    def apply_sql(self, sql: str, *, strict_ddl: bool = False) -> list[Statement]:
        """Parse and apply all DDL statements in a SQL script."""
        parsed = parse_sql(sql, dialect=self.dialect, recover_errors=not strict_ddl)
        for stmt in parsed.statements:
            self.apply_statement(stmt)
        return parsed.statements

    def apply_statement(self, stmt: Statement) -> None:
        """Apply one parsed DDL statement onto the catalog (no-op for DML/TCL)."""
        if isinstance(stmt, CreateTableStmt):
            self._apply_create_table(stmt)
        elif isinstance(stmt, AlterTableStmt):
            self._apply_alter_table(stmt)
        elif isinstance(stmt, DropTableStmt):
            for t in stmt.tables:
                self.catalog.drop_table(t.name, schema=t.schema, if_exists=stmt.if_exists)
        elif isinstance(stmt, CreateIndexStmt):
            self._apply_create_index(stmt)
        elif isinstance(stmt, DropIndexStmt):
            self._apply_drop_index(stmt)
        elif isinstance(stmt, CreateViewStmt):
            self._apply_create_view(stmt)
        elif isinstance(stmt, DropViewStmt):
            for v in stmt.views:
                key = self.catalog._normalize_key(v.name, v.schema)
                if key in self.catalog.views:
                    self.catalog.views.pop(key)
        elif isinstance(stmt, CreateTypeStmt):
            self.catalog.add_enum_type(
                EnumTypeDef(
                    name=stmt.name.name,
                    schema=stmt.name.schema or self.catalog.default_schema,
                    values=tuple(stmt.enum_values),
                )
            )
        elif isinstance(stmt, AlterTypeStmt):
            self._apply_alter_type(stmt)
        elif isinstance(stmt, CreateSequenceStmt):
            self.catalog.add_sequence(
                SequenceDef(
                    name=stmt.name.name,
                    schema=stmt.name.schema or self.catalog.default_schema,
                    start_value=stmt.start_with,
                    increment_by=stmt.increment_by,
                    min_value=stmt.min_value,
                    max_value=stmt.max_value or ((1 << 63) - 1),
                    current_value=stmt.start_with,
                    cycle=stmt.cycle,
                )
            )
        elif isinstance(stmt, CreateTriggerStmt):
            self._apply_create_trigger(stmt)
        elif isinstance(stmt, DropTriggerStmt):
            self._apply_drop_trigger(stmt)

    def _build_column_and_inline_constraints(
        self,
        table_name: str,
        col_spec: ColumnSpecAST,
        position: int,
    ) -> tuple[ColumnDef, list[ConstraintDef]]:
        dtype = col_spec.data_type or parse_type_spec(
            col_spec.data_type_raw,
            self.dialect,
            charset=col_spec.charset,
            collation=col_spec.collation,
        )
        # Resolve custom ENUM type from catalog if registered
        enum_def = self.catalog.get_enum_type(dtype.raw_name)
        if enum_def is not None:
            from driftguard.core.types import DataType, TypeCategory

            dtype = DataType(
                category=TypeCategory.ENUM,
                raw_name=enum_def.name,
                dialect=self.dialect,
                enum_name=enum_def.name,
                enum_values=enum_def.values,
            )

        nullable = True
        default_expr: str | None = None
        generated_expr: str | None = None
        generated_stored = True
        auto_inc = col_spec.auto_increment or dtype.is_serial
        constraints: list[ConstraintDef] = []

        for cc in col_spec.constraints:
            if cc.kind == "NOT_NULL":
                nullable = False
            elif cc.kind == "NULL":
                nullable = True
            elif cc.kind == "DEFAULT" and cc.expr is not None:
                default_expr = format_sql(cc.expr, self.dialect, pretty=False)
            elif cc.kind == "GENERATED" and cc.expr is not None:
                generated_expr = format_sql(cc.expr, self.dialect, pretty=False)
                generated_stored = cc.generated_stored
            elif cc.kind == "PRIMARY_KEY":
                nullable = False
                if cc.autoincrement:
                    auto_inc = True
                constraints.append(
                    ConstraintDef(
                        name=cc.name or f"pk_{table_name}",
                        kind=ConstraintKind.PRIMARY_KEY,
                        columns=(col_spec.name,),
                    )
                )
            elif cc.kind == "UNIQUE":
                constraints.append(
                    ConstraintDef(
                        name=cc.name or f"uq_{table_name}_{col_spec.name}",
                        kind=ConstraintKind.UNIQUE,
                        columns=(col_spec.name,),
                    )
                )
            elif cc.kind == "CHECK" and cc.expr is not None:
                constraints.append(
                    ConstraintDef(
                        name=cc.name or f"chk_{table_name}_{col_spec.name}",
                        kind=ConstraintKind.CHECK,
                        columns=(col_spec.name,),
                        check_expr=format_sql(cc.expr, self.dialect, pretty=False),
                    )
                )
            elif cc.kind == "REFERENCES" and cc.ref_table is not None:
                ref_cols = tuple(cc.ref_columns) if cc.ref_columns else (col_spec.name,)
                constraints.append(
                    ConstraintDef(
                        name=cc.name or f"fk_{table_name}_{col_spec.name}",
                        kind=ConstraintKind.FOREIGN_KEY,
                        columns=(col_spec.name,),
                        ref_schema=cc.ref_table.schema,
                        ref_table=cc.ref_table.name,
                        ref_columns=ref_cols,
                        on_delete=ReferentialAction.parse(cc.on_delete),
                        on_update=ReferentialAction.parse(cc.on_update),
                    )
                )

        col_def = ColumnDef(
            name=col_spec.name,
            data_type=dtype,
            nullable=nullable,
            default_expr=default_expr,
            generated_expr=generated_expr,
            generated_stored=generated_stored,
            identity=col_spec.identity,
            identity_always=col_spec.identity_always,
            auto_increment=auto_inc,
            on_update_expr=format_sql(col_spec.on_update_expr, self.dialect, pretty=False) if col_spec.on_update_expr else None,
            collation=col_spec.collation,
            comment=col_spec.comment,
            position=position,
        )
        return col_def, constraints

    def _convert_table_constraint(self, table_name: str, con: TableConstraintAST, idx: int) -> ConstraintDef:
        kind_map = {
            "PRIMARY_KEY": ConstraintKind.PRIMARY_KEY,
            "FOREIGN_KEY": ConstraintKind.FOREIGN_KEY,
            "UNIQUE": ConstraintKind.UNIQUE,
            "CHECK": ConstraintKind.CHECK,
            "EXCLUDE": ConstraintKind.EXCLUDE,
        }
        kind = kind_map.get(con.kind, ConstraintKind.CHECK)
        default_name = f"{kind.value[:3]}_{table_name}_{idx}"
        return ConstraintDef(
            name=con.name or default_name,
            kind=kind,
            columns=tuple(con.columns),
            ref_schema=con.ref_table.schema if con.ref_table else None,
            ref_table=con.ref_table.name if con.ref_table else None,
            ref_columns=tuple(con.ref_columns),
            on_delete=ReferentialAction.parse(con.on_delete),
            on_update=ReferentialAction.parse(con.on_update),
            check_expr=format_sql(con.check_expr, self.dialect, pretty=False) if con.check_expr else None,
            deferrable=con.deferrable,
            initially_deferred=con.initially_deferred,
            validated=not con.not_valid,
        )

    def _apply_create_table(self, stmt: CreateTableStmt) -> None:
        schema = stmt.table.schema or self.catalog.default_schema
        if stmt.if_not_exists and self.catalog.get_table(stmt.table.name, schema) is not None:
            return
        cols: list[ColumnDef] = []
        constraints: list[ConstraintDef] = []
        for pos, col_spec in enumerate(stmt.columns):
            cdef, inline_cons = self._build_column_and_inline_constraints(stmt.table.name, col_spec, pos)
            cols.append(cdef)
            constraints.extend(inline_cons)

        for idx, tcon in enumerate(stmt.constraints):
            cdef = self._convert_table_constraint(stmt.table.name, tcon, idx)
            constraints.append(cdef)
            if cdef.kind == ConstraintKind.PRIMARY_KEY:
                for pk_col in cdef.columns:
                    col = next((c for c in cols if c.name.lower() == pk_col.lower()), None)
                    if col is not None:
                        col.nullable = False

        indexes: list[IndexDef] = []
        for i, idx_ast in enumerate(stmt.inline_indexes):
            idx_cols = tuple(
                IndexColumn(
                    expr=format_sql(k.expr, self.dialect, pretty=False),
                    direction=k.direction,
                    nulls_order=k.nulls_order,
                )
                for k in idx_ast.columns
            )
            indexes.append(
                IndexDef(
                    name=idx_ast.name or f"idx_{stmt.table.name}_{i}",
                    table_name=stmt.table.name,
                    columns=idx_cols,
                    unique=idx_ast.unique,
                    method=self._parse_index_method(idx_ast.method),
                )
            )

        tbl = TableDef(
            name=stmt.table.name,
            schema=schema,
            columns=cols,
            constraints=constraints,
            indexes=indexes,
            engine=stmt.options.get("ENGINE"),
            charset=stmt.options.get("CHARSET"),
            collation=stmt.options.get("COLLATE"),
            strict_mode=stmt.strict,
            without_rowid=stmt.without_rowid,
        )
        self.catalog.add_table(tbl, replace=stmt.if_not_exists)

    def _apply_alter_table(self, stmt: AlterTableStmt) -> None:
        tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
        if tbl is None:
            if stmt.if_exists:
                return
            raise CatalogError(f"ALTER TABLE target '{stmt.table.full_name}' not found")

        for act in stmt.actions:
            if isinstance(act, AddColumnAction):
                if act.if_not_exists and tbl.get_column(act.column.name) is not None:
                    continue
                cdef, inline_cons = self._build_column_and_inline_constraints(tbl.name, act.column, len(tbl.columns))
                tbl.columns.append(cdef)
                tbl.constraints.extend(inline_cons)
            elif isinstance(act, DropColumnAction):
                col = tbl.get_column(act.column_name)
                if col is None:
                    if act.if_exists:
                        continue
                    raise CatalogError(f"Column '{act.column_name}' not found on '{tbl.name}'")
                tbl.columns = [c for c in tbl.columns if c.name.lower() != act.column_name.lower()]
                for i, c in enumerate(tbl.columns):
                    c.position = i
                tbl.constraints = [
                    con for con in tbl.constraints
                    if act.column_name.lower() not in {x.lower() for x in con.columns}
                ]
                tbl.indexes = [
                    idx for idx in tbl.indexes
                    if act.column_name.lower() not in idx.column_names()
                ]
            elif isinstance(act, AlterColumnTypeAction):
                col = tbl.require_column(act.column_name)
                col.data_type = act.data_type or parse_type_spec(act.data_type_raw, self.dialect)
                if act.collation:
                    col.collation = act.collation
            elif isinstance(act, SetNotNullAction):
                tbl.require_column(act.column_name).nullable = False
            elif isinstance(act, DropNotNullAction):
                tbl.require_column(act.column_name).nullable = True
            elif isinstance(act, SetDefaultAction):
                tbl.require_column(act.column_name).default_expr = format_sql(act.default_expr, self.dialect, pretty=False)
            elif isinstance(act, DropDefaultAction):
                tbl.require_column(act.column_name).default_expr = None
            elif isinstance(act, RenameColumnAction):
                col = tbl.require_column(act.old_name)
                old_lo = act.old_name.lower()
                col.name = act.new_name
                for con in tbl.constraints:
                    con.columns = tuple(act.new_name if c.lower() == old_lo else c for c in con.columns)
                for idx in tbl.indexes:
                    for ic in idx.columns:
                        if ic.expr.strip().lower() == old_lo:
                            ic.expr = act.new_name
            elif isinstance(act, RenameTableAction):
                old_key = self.catalog.resolve_table_key(tbl.name, tbl.schema)
                if old_key:
                    self.catalog.tables.pop(old_key, None)
                tbl.name = act.new_name.name
                if act.new_name.schema:
                    tbl.schema = act.new_name.schema
                self.catalog.add_table(tbl, replace=True)
            elif isinstance(act, AddConstraintAction):
                cdef = self._convert_table_constraint(tbl.name, act.constraint, len(tbl.constraints))
                tbl.constraints.append(cdef)
                if cdef.kind == ConstraintKind.PRIMARY_KEY:
                    for pkc in cdef.columns:
                        c = tbl.get_column(pkc)
                        if c:
                            c.nullable = False
            elif isinstance(act, DropConstraintAction):
                tbl.constraints = [
                    c for c in tbl.constraints if c.name.lower() != act.constraint_name.lower()
                ]
            elif isinstance(act, ValidateConstraintAction):
                con = tbl.get_constraint(act.constraint_name)
                if con is not None:
                    con.validated = True
            elif isinstance(act, ModifyColumnAction):
                col = tbl.require_column(act.column.name)
                new_col, inline_cons = self._build_column_and_inline_constraints(tbl.name, act.column, col.position)
                tbl.columns[col.position] = new_col
                tbl.constraints.extend(inline_cons)
            elif isinstance(act, ChangeColumnAction):
                col = tbl.require_column(act.old_name)
                new_col, inline_cons = self._build_column_and_inline_constraints(tbl.name, act.column, col.position)
                tbl.columns[col.position] = new_col
                tbl.constraints.extend(inline_cons)
            elif isinstance(act, AddIndexAction):
                idx_cols = tuple(
                    IndexColumn(expr=format_sql(k.expr, self.dialect, pretty=False), direction=k.direction)
                    for k in act.index.columns
                )
                tbl.indexes.append(
                    IndexDef(
                        name=act.index.name or f"idx_{tbl.name}_{len(tbl.indexes)}",
                        table_name=tbl.name,
                        columns=idx_cols,
                        unique=act.index.unique,
                        method=self._parse_index_method(act.index.method),
                    )
                )
            elif isinstance(act, DropIndexAction):
                tbl.indexes = [i for i in tbl.indexes if i.name.lower() != act.index_name.lower()]
        tbl.refresh_stats_geometry()

    def _apply_create_index(self, stmt: CreateIndexStmt) -> None:
        tbl = self.catalog.require_table(stmt.table.name, stmt.table.schema)
        if stmt.if_not_exists and tbl.get_index(stmt.index_name) is not None:
            return
        cols = tuple(
            IndexColumn(
                expr=format_sql(k.expr, self.dialect, pretty=False),
                direction=k.direction,
                nulls_order=k.nulls_order,
                opclass=k.opclass,
            )
            for k in stmt.columns
        )
        tbl.indexes.append(
            IndexDef(
                name=stmt.index_name,
                table_name=tbl.name,
                columns=cols,
                unique=stmt.unique,
                method=self._parse_index_method(stmt.using_method or "BTREE"),
                where_clause=format_sql(stmt.where_clause, self.dialect, pretty=False) if stmt.where_clause else None,
                include_columns=tuple(stmt.include_columns),
                concurrent=stmt.concurrently,
            )
        )

    def _apply_drop_index(self, stmt: DropIndexStmt) -> None:
        if stmt.table is not None:
            tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
            if tbl is not None:
                tbl.indexes = [i for i in tbl.indexes if i.name.lower() != stmt.index_name.lower()]
            return
        found = self.catalog.find_index(stmt.index_name)
        if found is not None:
            tbl, _ = found
            tbl.indexes = [i for i in tbl.indexes if i.name.lower() != stmt.index_name.lower()]

    def _apply_create_view(self, stmt: CreateViewStmt) -> None:
        from driftguard.sql.ast_nodes import NamedTableRef

        ref_tables: list[str] = []
        for node in stmt.query.walk():
            if isinstance(node, NamedTableRef):
                ref_tables.append(node.name)
        view = ViewDef(
            name=stmt.view.name,
            schema=stmt.view.schema or self.catalog.default_schema,
            query_sql=format_sql(stmt.query, self.dialect, pretty=False),
            materialized=stmt.materialized,
            columns=tuple(stmt.columns),
            referenced_tables=tuple(dict.fromkeys(ref_tables)),
        )
        self.catalog.add_view(view, replace=stmt.or_replace or stmt.if_not_exists)

    def _apply_alter_type(self, stmt: AlterTypeStmt) -> None:
        et = self.catalog.get_enum_type(stmt.name.name, stmt.name.schema)
        if et is None:
            return
        vals = list(et.values)
        if stmt.add_value is not None and stmt.add_value not in vals:
            if stmt.before_value and stmt.before_value in vals:
                vals.insert(vals.index(stmt.before_value), stmt.add_value)
            elif stmt.after_value and stmt.after_value in vals:
                vals.insert(vals.index(stmt.after_value) + 1, stmt.add_value)
            else:
                vals.append(stmt.add_value)
            et.values = tuple(vals)
        elif stmt.rename_from and stmt.rename_to:
            et.values = tuple(stmt.rename_to if v == stmt.rename_from else v for v in vals)

    def _apply_create_trigger(self, stmt: CreateTriggerStmt) -> None:
        tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
        if tbl is None:
            return
        timing_map = {
            "BEFORE": TriggerTiming.BEFORE,
            "AFTER": TriggerTiming.AFTER,
            "INSTEAD OF": TriggerTiming.INSTEAD_OF,
        }
        trig = TriggerDef(
            name=stmt.trigger_name,
            table_name=tbl.name,
            timing=timing_map.get(stmt.timing.upper(), TriggerTiming.AFTER),
            events=tuple(TriggerEvent(e.upper()) for e in stmt.events),
            for_each_row=stmt.for_each_row,
            when_expr=format_sql(stmt.when_expr, self.dialect, pretty=False) if stmt.when_expr else None,
            body_sql=stmt.body_sql,
        )
        tbl.triggers = [t for t in tbl.triggers if t.name.lower() != trig.name.lower()]
        tbl.triggers.append(trig)

    def _apply_drop_trigger(self, stmt: DropTriggerStmt) -> None:
        if stmt.table:
            tbl = self.catalog.get_table(stmt.table.name, stmt.table.schema)
            if tbl:
                tbl.triggers = [t for t in tbl.triggers if t.name.lower() != stmt.trigger_name.lower()]
            return
        for tbl in self.catalog.tables.values():
            tbl.triggers = [t for t in tbl.triggers if t.name.lower() != stmt.trigger_name.lower()]

    @staticmethod
    def _parse_index_method(raw: str) -> IndexMethod:
        up = raw.strip().upper()
        for member in IndexMethod:
            if member.value == up:
                return member
        return IndexMethod.BTREE


def build_catalog_from_sql(
    schema_sql: str,
    dialect: Dialect | str = Dialect.POSTGRESQL,
    *,
    name: str = "schema",
) -> DatabaseCatalog:
    """Create and populate a fresh DatabaseCatalog from DDL SQL."""
    d = dialect if isinstance(dialect, Dialect) else Dialect.parse(dialect)
    spec = get_dialect_spec(d)
    catalog = DatabaseCatalog(name=name, dialect=d, default_schema=spec.default_schema)
    CatalogApplier(catalog).apply_sql(schema_sql, strict_ddl=True)
    return catalog


def extract_referenced_identifiers(stmt: Statement) -> tuple[set[str], set[str]]:
    """Extract referenced (table_names, column_names) from any parsed SQL AST statement."""
    from driftguard.sql.ast_nodes import NamedTableRef

    tables: set[str] = set()
    cols: set[str] = set()
    for node in stmt.walk():
        if isinstance(node, NamedTableRef):
            tables.add(node.name.lower())
        elif isinstance(node, IdentifierExpr):
            cols.add(node.name.lower())
    return tables, cols
