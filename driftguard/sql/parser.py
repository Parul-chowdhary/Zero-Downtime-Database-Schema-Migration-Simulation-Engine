"""Multi-dialect recursive-descent SQL DDL/DML/TCL parser with error recovery."""

from __future__ import annotations

from dataclasses import dataclass, field

from driftguard.core.errors import Diagnostic, DiagnosticCollector, ParseError, Severity
from driftguard.core.types import Dialect
from driftguard.sql.ast_nodes import (
    AddColumnAction,
    AddConstraintAction,
    AddIndexAction,
    AlterAction,
    AlterColumnTypeAction,
    AlterTableStmt,
    AlterTypeStmt,
    AnalyzeStmt,
    BeginStmt,
    ChangeColumnAction,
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
    DropColumnAction,
    DropConstraintAction,
    DropDefaultAction,
    DropIndexAction,
    DropIndexStmt,
    DropNotNullAction,
    DropTableStmt,
    DropTriggerStmt,
    DropViewStmt,
    ExplainStmt,
    Expr,
    IndexKeyAST,
    InlineIndexAST,
    LockTableStmt,
    ModifyColumnAction,
    NamedTableRef,
    PartitionSpecAST,
    PragmaStmt,
    RawStmt,
    RenameColumnAction,
    RenameTableAction,
    RollbackStmt,
    SavepointStmt,
    SelectStmt,
    SetDefaultAction,
    SetNotNullAction,
    SetStmt,
    SetTableOptionAction,
    Statement,
    TableConstraintAST,
    TruncateStmt,
    ValidateConstraintAction,
)
from driftguard.sql.dml_parser import DMLParserMixin
from driftguard.sql.expr_parser import TokenStream
from driftguard.sql.lexer import tokenize_sql
from driftguard.sql.tokens import TokenKind


@dataclass(slots=True)
class ParseResult:
    """Output of parsing a SQL script containing one or more statements."""

    dialect: Dialect
    statements: list[Statement] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        """Return True if any syntax error diagnostic was recorded."""
        return any(d.severity.rank >= Severity.HIGH.rank for d in self.diagnostics)


class SQLParser(DMLParserMixin):
    """Multi-dialect SQL parser combining Pratt expressions with recursive-descent DDL/DML."""

    def __init__(
        self,
        sql: str,
        dialect: Dialect = Dialect.POSTGRESQL,
        *,
        file_name: str = "<input>",
        recover_errors: bool = True,
    ) -> None:
        self.source = sql
        self.dialect = dialect
        self.file_name = file_name
        self.recover_errors = recover_errors
        tokens = tokenize_sql(sql, dialect=dialect, file_name=file_name)
        self.stream = TokenStream(tokens, dialect=dialect, source=sql)
        self.diagnostics = DiagnosticCollector()

    def parse_script(self) -> ParseResult:
        """Parse all statements in a SQL script, recovering at statement boundaries on errors."""
        stmts: list[Statement] = []
        while not self.stream.at_eof():
            while self.stream.peek().kind in {TokenKind.SEMICOLON, TokenKind.BATCH_SEP}:
                self.stream.advance()
            if self.stream.at_eof():
                break

            stmt_start_offset = self.stream.peek().span.offset
            stmt_start_span = self.stream.peek().span
            try:
                stmt = self.parse_statement()
                stmts.append(stmt)
                while self.stream.peek().kind in {TokenKind.SEMICOLON, TokenKind.BATCH_SEP}:
                    self.stream.advance()
            except ParseError as exc:
                if not self.recover_errors:
                    raise
                self.stream.skip_to_statement_end()
                end_offset = self.stream.prev().span.offset + self.stream.prev().span.length
                raw_sql = self.source[stmt_start_offset:end_offset].strip()
                self.diagnostics.add(
                    "DG_PARSE_RECOVERED",
                    "parser",
                    Severity.HIGH,
                    exc.message,
                    span=exc.span or stmt_start_span,
                    remediation="Fix SQL syntax error near indicated token.",
                )
                stmts.append(RawStmt(raw_sql=raw_sql, span=stmt_start_span))

        return ParseResult(
            dialect=self.dialect,
            statements=stmts,
            diagnostics=self.diagnostics.items,
        )

    def parse_statement(self) -> Statement:
        """Parse a single SQL statement."""
        s = self.stream
        if s.check_kw("WITH"):
            ctes, recursive = self.parse_with_ctes()
            if s.check_kw("INSERT"):
                return self.parse_insert_stmt(ctes=ctes)
            if s.check_kw("UPDATE"):
                return self.parse_update_stmt(ctes=ctes)
            if s.check_kw("DELETE"):
                return self.parse_delete_stmt(ctes=ctes)
            sel = self.parse_select_stmt()
            sel.ctes = ctes + sel.ctes
            sel.recursive = sel.recursive or recursive
            return sel

        if s.check_kw("SELECT") or s.check(TokenKind.LPAREN):
            return self.parse_select_stmt()
        if s.check_kw("INSERT"):
            return self.parse_insert_stmt()
        if s.check_kw("UPDATE"):
            return self.parse_update_stmt()
        if s.check_kw("DELETE"):
            return self.parse_delete_stmt()
        if s.check_kw("MERGE"):
            return self.parse_merge_stmt()

        if s.check_kw("CREATE"):
            return self._parse_create()
        if s.check_kw("ALTER"):
            return self._parse_alter()
        if s.check_kw("DROP"):
            return self._parse_drop()
        if s.check_kw("TRUNCATE"):
            return self._parse_truncate()

        if s.check_kw("BEGIN", "START"):
            return self._parse_begin()
        if s.check_kw("COMMIT", "END"):
            return self._parse_commit()
        if s.check_kw("ROLLBACK", "ABORT"):
            return self._parse_rollback()
        if s.check_kw("SAVEPOINT"):
            return self._parse_savepoint()
        if s.check_kw("LOCK"):
            return self._parse_lock_table()
        if s.check_kw("SET"):
            return self._parse_set()
        if s.check_kw("PRAGMA"):
            return self._parse_pragma()
        if s.check_kw("EXPLAIN"):
            return self._parse_explain()
        if s.check_kw("ANALYZE"):
            return self._parse_analyze()

        tok = s.peek()
        raise ParseError(f"Unsupported or unexpected statement starting with {tok.text!r}", span=tok.span)

    # ------------------------------------------------------------------
    # CREATE Statements
    # ------------------------------------------------------------------

    def _parse_create(self) -> Statement:
        s = self.stream
        start = s.expect_kw("CREATE")
        or_replace = False
        if s.match_kw("OR"):
            s.expect_kw("REPLACE")
            or_replace = True
        temporary = bool(s.match_kw("TEMP", "TEMPORARY"))

        if s.check_kw("TABLE"):
            return self._parse_create_table(start.span, temporary=temporary)
        if s.check_kw("UNIQUE", "INDEX", "FULLTEXT", "SPATIAL"):
            return self._parse_create_index(start.span)
        if s.check_kw("MATERIALIZED", "VIEW"):
            return self._parse_create_view(start.span, or_replace=or_replace)
        if s.check_kw("TYPE"):
            return self._parse_create_type(start.span)
        if s.check_kw("SEQUENCE"):
            return self._parse_create_sequence(start.span)
        if s.check_kw("TRIGGER"):
            return self._parse_create_trigger(start.span, or_replace=or_replace)
        if s.check_kw("SCHEMA", "DATABASE"):
            s.advance()
            ine = self._parse_if_not_exists()
            name, _, sp = s.parse_identifier_text()
            return CreateSchemaStmt(schema_name=name, if_not_exists=ine, span=start.span.merge(sp))

        raise ParseError(f"Unsupported CREATE target {s.peek().text!r}", span=s.peek().span)

    def _parse_if_not_exists(self) -> bool:
        if self.stream.match_kw("IF"):
            self.stream.expect_kw("NOT")
            self.stream.expect_kw("EXISTS")
            return True
        return False

    def _parse_if_exists(self) -> bool:
        if self.stream.match_kw("IF"):
            self.stream.expect_kw("EXISTS")
            return True
        return False

    def _parse_create_table(self, start_span, *, temporary: bool) -> CreateTableStmt:
        s = self.stream
        s.expect_kw("TABLE")
        ine = self._parse_if_not_exists()
        table = self.parse_named_table_ref(allow_alias=False)

        if s.match_kw("AS"):
            query = self.parse_select_stmt()
            return CreateTableStmt(
                table=table,
                if_not_exists=ine,
                temporary=temporary,
                as_select=query,
                span=start_span,
            )

        columns: list[ColumnSpecAST] = []
        constraints: list[TableConstraintAST] = []
        inline_indexes: list[InlineIndexAST] = []

        if s.match(TokenKind.LPAREN):
            while not s.check(TokenKind.RPAREN) and not s.at_eof():
                if self._starts_table_constraint():
                    constraints.append(self._parse_table_constraint())
                elif self._starts_inline_index():
                    inline_indexes.append(self._parse_inline_index())
                else:
                    columns.append(self._parse_column_spec())
                if not s.match(TokenKind.COMMA):
                    break
            s.expect(TokenKind.RPAREN)

        partition_by: PartitionSpecAST | None = None
        if s.match_kw("PARTITION"):
            s.expect_kw("BY")
            strat = s.advance().upper
            s.expect(TokenKind.LPAREN)
            pcols: list[str] = []
            while True:
                c, _, _ = s.parse_identifier_text()
                pcols.append(c)
                if not s.match(TokenKind.COMMA):
                    break
            s.expect(TokenKind.RPAREN)
            partition_by = PartitionSpecAST(strategy=strat, columns=pcols)

        options, strict, without_rowid = self._parse_create_table_options()
        return CreateTableStmt(
            table=table,
            if_not_exists=ine,
            temporary=temporary,
            columns=columns,
            constraints=constraints,
            inline_indexes=inline_indexes,
            partition_by=partition_by,
            options=options,
            strict=strict,
            without_rowid=without_rowid,
            span=start_span,
        )

    def _starts_table_constraint(self) -> bool:
        s = self.stream
        if s.check_kw("CONSTRAINT", "PRIMARY", "FOREIGN", "CHECK", "EXCLUDE"):
            return True
        if s.check_kw("UNIQUE") and not s.peek(1).is_keyword("KEY", "INDEX"):
            return True
        if s.check_kw("UNIQUE") and s.peek(1).kind == TokenKind.LPAREN:
            return True
        return False

    def _starts_inline_index(self) -> bool:
        s = self.stream
        if s.check_kw("INDEX", "KEY", "FULLTEXT", "SPATIAL"):
            return True
        if s.check_kw("UNIQUE") and s.peek(1).is_keyword("KEY", "INDEX"):
            return True
        return False

    def _parse_column_spec(self) -> ColumnSpecAST:
        s = self.stream
        name, _, span = s.parse_identifier_text()
        type_raw, dtype, type_span = self.parse_type_spec_tokens()
        span = span.merge(type_span)

        constraints: list[ColumnConstraintAST] = []
        collation: str | None = None
        charset: str | None = None
        comment: str | None = None
        auto_inc = False
        identity = False
        identity_always = False
        on_update_expr: Expr | None = None
        after_col: str | None = None
        first = False

        while not s.check(TokenKind.COMMA) and not s.check(TokenKind.RPAREN) and not s.at_statement_end():
            cname: str | None = None
            if s.match_kw("CONSTRAINT"):
                cname, _, _ = s.parse_identifier_text()

            if s.match_kw("NOT"):
                s.expect_kw("NULL")
                constraints.append(ColumnConstraintAST(kind="NOT_NULL", name=cname))
            elif s.match_kw("NULL"):
                constraints.append(ColumnConstraintAST(kind="NULL", name=cname))
            elif s.match_kw("PRIMARY"):
                s.expect_kw("KEY")
                auto_inc_pk = bool(s.match_kw("AUTOINCREMENT", "AUTO_INCREMENT"))
                auto_inc = auto_inc or auto_inc_pk
                constraints.append(ColumnConstraintAST(kind="PRIMARY_KEY", name=cname, autoincrement=auto_inc_pk))
            elif s.match_kw("UNIQUE"):
                s.match_kw("KEY")
                constraints.append(ColumnConstraintAST(kind="UNIQUE", name=cname))
            elif s.match_kw("DEFAULT"):
                if s.match_kw("ON"):
                    s.expect_kw("NULL")
                def_expr = self._parse_default_value_expr()
                constraints.append(ColumnConstraintAST(kind="DEFAULT", name=cname, expr=def_expr))
            elif s.match_kw("CHECK"):
                s.expect(TokenKind.LPAREN)
                chk = self.parse_expr()
                s.expect(TokenKind.RPAREN)
                constraints.append(ColumnConstraintAST(kind="CHECK", name=cname, expr=chk))
            elif s.match_kw("REFERENCES"):
                ref_tbl = self.parse_named_table_ref(allow_alias=False)
                ref_cols: list[str] = []
                if s.match(TokenKind.LPAREN):
                    while True:
                        rc, _, _ = s.parse_identifier_text()
                        ref_cols.append(rc)
                        if not s.match(TokenKind.COMMA):
                            break
                    s.expect(TokenKind.RPAREN)
                on_del, on_upd = self._parse_referential_actions()
                constraints.append(
                    ColumnConstraintAST(
                        kind="REFERENCES",
                        name=cname,
                        ref_table=ref_tbl,
                        ref_columns=ref_cols,
                        on_delete=on_del,
                        on_update=on_upd,
                    )
                )
            elif s.match_kw("GENERATED"):
                always = bool(s.match_kw("ALWAYS"))
                if not always:
                    s.match_kw("BY")
                    s.expect_kw("DEFAULT")
                s.expect_kw("AS")
                if s.match_kw("IDENTITY"):
                    identity = True
                    identity_always = always
                    if s.match(TokenKind.LPAREN):
                        self._skip_balanced_parens_inner()
                        s.expect(TokenKind.RPAREN)
                else:
                    s.expect(TokenKind.LPAREN)
                    gen_expr = self.parse_expr()
                    s.expect(TokenKind.RPAREN)
                    stored = not bool(s.match_kw("VIRTUAL"))
                    s.match_kw("STORED")
                    constraints.append(
                        ColumnConstraintAST(kind="GENERATED", name=cname, expr=gen_expr, generated_stored=stored)
                    )
            elif s.match_kw("IDENTITY"):
                identity = True
                if s.match(TokenKind.LPAREN):
                    self._skip_balanced_parens_inner()
                    s.expect(TokenKind.RPAREN)
            elif s.match_kw("AUTO_INCREMENT", "AUTOINCREMENT"):
                auto_inc = True
            elif s.match_kw("ON"):
                s.expect_kw("UPDATE")
                on_update_expr = self._parse_default_value_expr()
            elif s.match_kw("COLLATE"):
                collation, _, _ = s.parse_identifier_text(normalize=False)
            elif s.match_kw("CHARACTER"):
                s.expect_kw("SET")
                charset, _, _ = s.parse_identifier_text(normalize=False)
            elif s.match_kw("CHARSET"):
                charset, _, _ = s.parse_identifier_text(normalize=False)
            elif s.match_kw("COMMENT"):
                comment = s.expect(TokenKind.STRING).value
            elif s.match_kw("AFTER"):
                after_col, _, _ = s.parse_identifier_text()
            elif s.match_kw("FIRST"):
                first = True
            elif s.check_kw("UNSIGNED", "ZEROFILL", "NOT"):
                s.advance()
            else:
                break

        return ColumnSpecAST(
            name=name,
            data_type_raw=type_raw,
            data_type=dtype,
            constraints=constraints,
            collation=collation,
            charset=charset,
            comment=comment,
            auto_increment=auto_inc,
            identity=identity,
            identity_always=identity_always,
            on_update_expr=on_update_expr,
            after_column=after_col,
            first=first,
            span=span,
        )

    def _parse_default_value_expr(self) -> Expr:
        # Handle parenthesized default like MSSQL DEFAULT ((0)) or PG DEFAULT (now())
        if self.stream.check(TokenKind.LPAREN):
            return self.parse_expr()
        return self.parse_expr(min_prec=35)

    def _skip_balanced_parens_inner(self) -> None:
        depth = 1
        while depth > 0 and not self.stream.at_eof():
            if self.stream.check(TokenKind.LPAREN):
                depth += 1
            elif self.stream.check(TokenKind.RPAREN):
                if depth == 1:
                    return
                depth -= 1
            self.stream.advance()

    def _parse_referential_actions(self) -> tuple[str | None, str | None]:
        on_delete: str | None = None
        on_update: str | None = None
        while self.stream.match_kw("ON"):
            is_del = bool(self.stream.match_kw("DELETE"))
            is_upd = False if is_del else bool(self.stream.match_kw("UPDATE"))
            if not is_del and not is_upd:
                raise ParseError("Expected DELETE or UPDATE after ON in foreign key", span=self.stream.peek().span)
            action = self._parse_fk_action()
            if is_del:
                on_delete = action
            else:
                on_update = action
        return on_delete, on_update

    def _parse_fk_action(self) -> str:
        s = self.stream
        if s.match_kw("CASCADE"):
            return "CASCADE"
        if s.match_kw("RESTRICT"):
            return "RESTRICT"
        if s.match_kw("SET"):
            if s.match_kw("NULL"):
                return "SET NULL"
            s.expect_kw("DEFAULT")
            return "SET DEFAULT"
        if s.match_kw("NO"):
            s.expect_kw("ACTION")
            return "NO ACTION"
        raise ParseError(f"Invalid FK referential action {s.peek().text!r}", span=s.peek().span)

    def _parse_table_constraint(self) -> TableConstraintAST:
        s = self.stream
        start = s.peek().span
        cname: str | None = None
        if s.match_kw("CONSTRAINT"):
            cname, _, _ = s.parse_identifier_text()

        kind = ""
        cols: list[str] = []
        ref_tbl: NamedTableRef | None = None
        ref_cols: list[str] = []
        on_del: str | None = None
        on_upd: str | None = None
        check_expr: Expr | None = None

        if s.match_kw("PRIMARY"):
            s.expect_kw("KEY")
            s.match_kw("CLUSTERED", "NONCLUSTERED")
            kind = "PRIMARY_KEY"
            cols = self._parse_paren_ident_list()
        elif s.match_kw("UNIQUE"):
            s.match_kw("CLUSTERED", "NONCLUSTERED")
            kind = "UNIQUE"
            cols = self._parse_paren_ident_list()
        elif s.match_kw("FOREIGN"):
            s.expect_kw("KEY")
            kind = "FOREIGN_KEY"
            cols = self._parse_paren_ident_list()
            s.expect_kw("REFERENCES")
            ref_tbl = self.parse_named_table_ref(allow_alias=False)
            if s.check(TokenKind.LPAREN):
                ref_cols = self._parse_paren_ident_list()
            on_del, on_upd = self._parse_referential_actions()
        elif s.match_kw("CHECK"):
            kind = "CHECK"
            s.expect(TokenKind.LPAREN)
            check_expr = self.parse_expr()
            s.expect(TokenKind.RPAREN)
        elif s.match_kw("EXCLUDE"):
            kind = "EXCLUDE"
            # Consume USING method (...)
            if s.match_kw("USING"):
                s.advance()
            s.expect(TokenKind.LPAREN)
            self._skip_balanced_parens_inner()
            s.expect(TokenKind.RPAREN)
        else:
            raise ParseError(f"Expected constraint definition, got {s.peek().text!r}", span=s.peek().span)

        deferrable = False
        initially_deferred = False
        not_valid = False
        while s.check_kw("NOT", "DEFERRABLE", "INITIALLY", "NOVALIDATE", "ENABLE", "DISABLE", "VALIDATE"):
            if s.match_kw("NOT"):
                if s.match_kw("VALID"):
                    not_valid = True
                elif s.match_kw("DEFERRABLE"):
                    deferrable = False
                else:
                    break
            elif s.match_kw("NOVALIDATE"):
                not_valid = True
            elif s.match_kw("DEFERRABLE"):
                deferrable = True
            elif s.match_kw("INITIALLY"):
                initially_deferred = bool(s.match_kw("DEFERRED"))
                s.match_kw("IMMEDIATE")
            else:
                s.advance()

        return TableConstraintAST(
            kind=kind,
            name=cname,
            columns=cols,
            ref_table=ref_tbl,
            ref_columns=ref_cols,
            on_delete=on_del,
            on_update=on_upd,
            check_expr=check_expr,
            deferrable=deferrable,
            initially_deferred=initially_deferred,
            not_valid=not_valid,
            span=start,
        )

    def _parse_paren_ident_list(self) -> list[str]:
        s = self.stream
        s.expect(TokenKind.LPAREN)
        cols: list[str] = []
        while True:
            col, _, _ = s.parse_identifier_text()
            # Optional MySQL prefix length col(20) or direction ASC/DESC
            if s.match(TokenKind.LPAREN):
                self._skip_balanced_parens_inner()
                s.expect(TokenKind.RPAREN)
            s.match_kw("ASC", "DESC")
            cols.append(col)
            if not s.match(TokenKind.COMMA):
                break
        s.expect(TokenKind.RPAREN)
        return cols

    def _parse_inline_index(self) -> InlineIndexAST:
        s = self.stream
        unique = bool(s.match_kw("UNIQUE"))
        method = "BTREE"
        if s.match_kw("FULLTEXT"):
            method = "FULLTEXT"
        elif s.match_kw("SPATIAL"):
            method = "SPATIAL"
        s.match_kw("INDEX", "KEY")
        name: str | None = None
        if not s.check(TokenKind.LPAREN) and not s.check_kw("USING"):
            name, _, _ = s.parse_identifier_text()
        if s.match_kw("USING"):
            method = s.advance().upper
        keys = self._parse_index_keys()
        if s.match_kw("USING"):
            method = s.advance().upper
        return InlineIndexAST(name=name, columns=keys, unique=unique, method=method)

    def _parse_index_keys(self) -> list[IndexKeyAST]:
        s = self.stream
        s.expect(TokenKind.LPAREN)
        keys: list[IndexKeyAST] = []
        while True:
            expr = self.parse_expr()
            direction = "ASC"
            if s.match_kw("ASC"):
                direction = "ASC"
            elif s.match_kw("DESC"):
                direction = "DESC"
            nulls: str | None = None
            if s.match_kw("NULLS"):
                nulls = "FIRST" if s.match_kw("FIRST") else ("LAST" if s.match_kw("LAST") else None)
            keys.append(IndexKeyAST(expr=expr, direction=direction, nulls_order=nulls, opclass=None))
            if not s.match(TokenKind.COMMA):
                break
        s.expect(TokenKind.RPAREN)
        return keys

    def _parse_create_table_options(self) -> tuple[dict[str, str], bool, bool]:
        s = self.stream
        opts: dict[str, str] = {}
        strict = False
        without_rowid = False
        while not s.at_statement_end():
            s.match(TokenKind.COMMA)
            if s.match_kw("STRICT"):
                strict = True
            elif s.match_kw("WITHOUT"):
                s.expect_kw("ROWID")
                without_rowid = True
            elif s.match_kw("ENGINE", "CHARSET", "COLLATE", "COMMENT", "AUTO_INCREMENT", "ROW_FORMAT"):
                key = s.prev().upper
                s.match(TokenKind.EQ)
                val = s.advance().value
                opts[key] = val
            elif s.match_kw("DEFAULT"):
                s.match_kw("CHARACTER")
                s.match_kw("SET", "CHARSET", "COLLATE")
                s.match(TokenKind.EQ)
                opts["CHARSET"] = s.advance().value
            else:
                break
        return opts, strict, without_rowid

    def _parse_create_index(self, start_span) -> CreateIndexStmt:
        s = self.stream
        unique = bool(s.match_kw("UNIQUE"))
        method: str | None = None
        if s.match_kw("FULLTEXT"):
            method = "FULLTEXT"
        elif s.match_kw("SPATIAL"):
            method = "SPATIAL"
        s.expect_kw("INDEX")
        concurrently = bool(s.match_kw("CONCURRENTLY"))
        ine = self._parse_if_not_exists()
        idx_name, _, _ = s.parse_identifier_text()
        s.expect_kw("ON")
        table = self.parse_named_table_ref(allow_alias=False)
        if s.match_kw("USING"):
            method = s.advance().upper
        keys = self._parse_index_keys()

        include_cols: list[str] = []
        if s.match_kw("INCLUDE"):
            include_cols = self._parse_paren_ident_list()

        where_clause: Expr | None = None
        if s.match_kw("WHERE"):
            where_clause = self.parse_expr()

        algorithm: str | None = None
        lock_mode: str | None = None
        while not s.at_statement_end():
            if s.match_kw("ALGORITHM"):
                s.match(TokenKind.EQ)
                algorithm = s.advance().upper
            elif s.match_kw("LOCK"):
                s.match(TokenKind.EQ)
                lock_mode = s.advance().upper
            elif s.match_kw("WITH"):
                s.expect(TokenKind.LPAREN)
                self._skip_balanced_parens_inner()
                s.expect(TokenKind.RPAREN)
                algorithm = "ONLINE"
            elif s.match_kw("ONLINE"):
                algorithm = "ONLINE"
            else:
                break

        return CreateIndexStmt(
            index_name=idx_name,
            table=table,
            columns=keys,
            unique=unique,
            if_not_exists=ine,
            concurrently=concurrently,
            using_method=method,
            where_clause=where_clause,
            include_columns=include_cols,
            algorithm=algorithm,
            lock_mode=lock_mode,
            span=start_span,
        )

    def _parse_create_view(self, start_span, *, or_replace: bool) -> CreateViewStmt:
        s = self.stream
        materialized = bool(s.match_kw("MATERIALIZED"))
        s.expect_kw("VIEW")
        ine = self._parse_if_not_exists()
        view = self.parse_named_table_ref(allow_alias=False)
        cols: list[str] = []
        if s.check(TokenKind.LPAREN):
            cols = self._parse_paren_ident_list()
        s.expect_kw("AS")
        query = self.parse_select_stmt()
        return CreateViewStmt(
            view=view,
            query=query,
            or_replace=or_replace,
            materialized=materialized,
            if_not_exists=ine,
            columns=cols,
            span=start_span,
        )

    def _parse_create_type(self, start_span) -> CreateTypeStmt:
        s = self.stream
        s.expect_kw("TYPE")
        ine = self._parse_if_not_exists()
        name = self.parse_named_table_ref(allow_alias=False)
        s.expect_kw("AS")
        kind = s.advance().upper
        enum_vals: list[str] = []
        if kind == "ENUM":
            s.expect(TokenKind.LPAREN)
            while not s.check(TokenKind.RPAREN) and not s.at_eof():
                enum_vals.append(s.expect(TokenKind.STRING).value)
                if not s.match(TokenKind.COMMA):
                    break
            s.expect(TokenKind.RPAREN)
        return CreateTypeStmt(name=name, kind=kind, enum_values=enum_vals, if_not_exists=ine, span=start_span)

    def _parse_create_sequence(self, start_span) -> CreateSequenceStmt:
        s = self.stream
        s.expect_kw("SEQUENCE")
        ine = self._parse_if_not_exists()
        name = self.parse_named_table_ref(allow_alias=False)
        start_with = 1
        increment_by = 1
        min_val = 1
        max_val: int | None = None
        cycle = False
        while not s.at_statement_end():
            if s.match_kw("START"):
                s.match_kw("WITH")
                start_with = int(s.expect(TokenKind.NUMBER).value)
            elif s.match_kw("INCREMENT"):
                s.match_kw("BY")
                increment_by = int(s.expect(TokenKind.NUMBER).value)
            elif s.match_kw("MINVALUE"):
                min_val = int(s.expect(TokenKind.NUMBER).value)
            elif s.match_kw("MAXVALUE"):
                max_val = int(s.expect(TokenKind.NUMBER).value)
            elif s.match_kw("CYCLE"):
                cycle = True
            else:
                s.advance()
        return CreateSequenceStmt(
            name=name,
            if_not_exists=ine,
            start_with=start_with,
            increment_by=increment_by,
            min_value=min_val,
            max_value=max_val,
            cycle=cycle,
            span=start_span,
        )

    def _parse_create_trigger(self, start_span, *, or_replace: bool) -> CreateTriggerStmt:
        s = self.stream
        s.expect_kw("TRIGGER")
        trig_name, _, _ = s.parse_identifier_text()
        if s.match_kw("BEFORE"):
            timing = "BEFORE"
        elif s.match_kw("AFTER"):
            timing = "AFTER"
        else:
            s.expect_kw("INSTEAD")
            s.expect_kw("OF")
            timing = "INSTEAD OF"

        events: list[str] = []
        while True:
            ev = s.expect_kw("INSERT", "UPDATE", "DELETE").upper
            events.append(ev)
            if s.match_kw("OF"):
                while True:
                    s.parse_identifier_text()
                    if not s.match(TokenKind.COMMA):
                        break
            if not s.match_kw("OR"):
                break

        s.expect_kw("ON")
        table = self.parse_named_table_ref(allow_alias=False)
        for_each_row = True
        if s.match_kw("FOR"):
            s.match_kw("EACH")
            for_each_row = bool(s.match_kw("ROW"))
            s.match_kw("STATEMENT")

        when_expr: Expr | None = None
        if s.match_kw("WHEN"):
            s.expect(TokenKind.LPAREN)
            when_expr = self.parse_expr()
            s.expect(TokenKind.RPAREN)

        body_parts: list[str] = []
        if s.check_kw("BEGIN"):
            depth = 0
            while not s.at_eof():
                tok = s.advance()
                body_parts.append(tok.text)
                if tok.is_keyword("BEGIN"):
                    depth += 1
                elif tok.is_keyword("END"):
                    depth -= 1
                    if depth <= 0:
                        break
        else:
            while not s.at_statement_end():
                body_parts.append(s.advance().text)
        return CreateTriggerStmt(
            trigger_name=trig_name,
            table=table,
            timing=timing,
            events=events,
            for_each_row=for_each_row,
            when_expr=when_expr,
            body_sql=" ".join(body_parts),
            or_replace=or_replace,
            span=start_span,
        )

    # ------------------------------------------------------------------
    # ALTER Statements
    # ------------------------------------------------------------------

    def _parse_alter(self) -> Statement:
        s = self.stream
        start = s.expect_kw("ALTER")
        if s.match_kw("TYPE"):
            return self._parse_alter_type(start.span)
        s.expect_kw("TABLE")
        if_exists = self._parse_if_exists()
        table = self.parse_named_table_ref(allow_alias=False)

        actions: list[AlterAction] = []
        algorithm: str | None = None
        lock_mode: str | None = None

        while not s.at_statement_end():
            if s.match_kw("ALGORITHM"):
                s.match(TokenKind.EQ)
                algorithm = s.advance().upper
                actions.append(SetTableOptionAction(option_name="ALGORITHM", option_value=algorithm))
            elif s.match_kw("LOCK"):
                s.match(TokenKind.EQ)
                lock_mode = s.advance().upper
                actions.append(SetTableOptionAction(option_name="LOCK", option_value=lock_mode))
            else:
                actions.extend(self._parse_alter_actions())
            if not s.match(TokenKind.COMMA):
                break

        return AlterTableStmt(
            table=table,
            if_exists=if_exists,
            actions=actions,
            algorithm=algorithm,
            lock_mode=lock_mode,
            span=start.span,
        )

    def _parse_alter_type(self, start_span) -> AlterTypeStmt:
        s = self.stream
        name = self.parse_named_table_ref(allow_alias=False)
        if s.match_kw("ADD"):
            s.expect_kw("VALUE")
            ine = self._parse_if_not_exists()
            val = s.expect(TokenKind.STRING).value
            before_v: str | None = None
            after_v: str | None = None
            if s.match_kw("BEFORE"):
                before_v = s.expect(TokenKind.STRING).value
            elif s.match_kw("AFTER"):
                after_v = s.expect(TokenKind.STRING).value
            return AlterTypeStmt(
                name=name,
                add_value=val,
                before_value=before_v,
                after_value=after_v,
                if_not_exists=ine,
                span=start_span,
            )
        if s.match_kw("RENAME"):
            s.expect_kw("VALUE")
            old_v = s.expect(TokenKind.STRING).value
            s.expect_kw("TO")
            new_v = s.expect(TokenKind.STRING).value
            return AlterTypeStmt(name=name, rename_from=old_v, rename_to=new_v, span=start_span)
        raise ParseError(f"Unsupported ALTER TYPE clause near {s.peek().text!r}", span=s.peek().span)

    def _parse_alter_actions(self) -> list[AlterAction]:
        s = self.stream
        if s.match_kw("ADD"):
            if s.check_kw("CONSTRAINT", "PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "EXCLUDE"):
                if s.check_kw("UNIQUE") and s.peek(1).is_keyword("INDEX", "KEY"):
                    return [AddIndexAction(index=self._parse_inline_index())]
                return [AddConstraintAction(constraint=self._parse_table_constraint())]
            if s.check_kw("INDEX", "KEY", "FULLTEXT", "SPATIAL"):
                return [AddIndexAction(index=self._parse_inline_index())]
            if s.match(TokenKind.LPAREN):
                added: list[AlterAction] = []
                while not s.check(TokenKind.RPAREN) and not s.at_eof():
                    added.append(AddColumnAction(column=self._parse_column_spec()))
                    if not s.match(TokenKind.COMMA):
                        break
                s.expect(TokenKind.RPAREN)
                return added
            s.match_kw("COLUMN")
            ine = self._parse_if_not_exists()
            return [AddColumnAction(column=self._parse_column_spec(), if_not_exists=ine)]

        if s.match_kw("MODIFY"):
            s.match_kw("COLUMN")
            if s.match(TokenKind.LPAREN):
                mods: list[AlterAction] = []
                while not s.check(TokenKind.RPAREN) and not s.at_eof():
                    mods.append(ModifyColumnAction(column=self._parse_column_spec()))
                    if not s.match(TokenKind.COMMA):
                        break
                s.expect(TokenKind.RPAREN)
                return mods
            return [ModifyColumnAction(column=self._parse_column_spec())]

        return [self._parse_alter_action_single()]

    def _parse_alter_action_single(self) -> AlterAction:
        s = self.stream

        if s.match_kw("DROP"):
            if s.match_kw("CONSTRAINT"):
                ie = self._parse_if_exists()
                cname, _, _ = s.parse_identifier_text()
                cascade = bool(s.match_kw("CASCADE"))
                s.match_kw("RESTRICT")
                return DropConstraintAction(constraint_name=cname, if_exists=ie, cascade=cascade)
            if s.match_kw("PRIMARY"):
                s.expect_kw("KEY")
                return DropConstraintAction(constraint_name="PRIMARY", kind_hint="PRIMARY_KEY")
            if s.match_kw("FOREIGN"):
                s.expect_kw("KEY")
                cname, _, _ = s.parse_identifier_text()
                return DropConstraintAction(constraint_name=cname, kind_hint="FOREIGN_KEY")
            if s.match_kw("INDEX", "KEY"):
                iname, _, _ = s.parse_identifier_text()
                return DropIndexAction(index_name=iname)
            s.match_kw("COLUMN")
            ie = self._parse_if_exists()
            col, _, _ = s.parse_identifier_text()
            cascade = bool(s.match_kw("CASCADE"))
            s.match_kw("RESTRICT")
            return DropColumnAction(column_name=col, if_exists=ie, cascade=cascade)

        if s.match_kw("RENAME"):
            if s.match_kw("TO"):
                return RenameTableAction(new_name=self.parse_named_table_ref(allow_alias=False))
            if s.match_kw("CONSTRAINT"):
                old_c, _, _ = s.parse_identifier_text()
                s.expect_kw("TO")
                new_c, _, _ = s.parse_identifier_text()
                return SetTableOptionAction(option_name="RENAME_CONSTRAINT", option_value=f"{old_c}->{new_c}")
            s.match_kw("COLUMN")
            old_col, _, _ = s.parse_identifier_text()
            s.expect_kw("TO")
            new_col, _, _ = s.parse_identifier_text()
            return RenameColumnAction(old_name=old_col, new_name=new_col)

        if s.match_kw("ALTER"):
            s.match_kw("COLUMN")
            col, _, _ = s.parse_identifier_text()
            if s.match_kw("SET"):
                if s.match_kw("NOT"):
                    s.expect_kw("NULL")
                    return SetNotNullAction(column_name=col)
                if s.match_kw("DEFAULT"):
                    return SetDefaultAction(column_name=col, default_expr=self.parse_expr())
                if s.match_kw("DATA"):
                    s.expect_kw("TYPE")
                    return self._parse_alter_type_tail(col)
            if s.match_kw("DROP"):
                if s.match_kw("NOT"):
                    s.expect_kw("NULL")
                    return DropNotNullAction(column_name=col)
                if s.match_kw("DEFAULT"):
                    return DropDefaultAction(column_name=col)
            if s.match_kw("TYPE"):
                return self._parse_alter_type_tail(col)
            # MSSQL `ALTER COLUMN col TYPE [NOT] NULL`
            if s.peek().is_ident_like():
                return self._parse_mssql_alter_col_tail(col)
            raise ParseError(f"Unsupported ALTER COLUMN action near {s.peek().text!r}", span=s.peek().span)

        if s.match_kw("CHANGE"):
            s.match_kw("COLUMN")
            old_col, _, _ = s.parse_identifier_text()
            return ChangeColumnAction(old_name=old_col, column=self._parse_column_spec())

        if s.match_kw("VALIDATE"):
            s.expect_kw("CONSTRAINT")
            cname, _, _ = s.parse_identifier_text()
            return ValidateConstraintAction(constraint_name=cname)

        if s.match_kw("ENABLE", "DISABLE"):
            action_kw = s.prev().upper
            target = s.advance().upper
            name_part = s.advance().value if not s.at_statement_end() and not s.check(TokenKind.COMMA) else ""
            return SetTableOptionAction(option_name=f"{action_kw}_{target}", option_value=name_part)

        raise ParseError(f"Unsupported ALTER TABLE action {s.peek().text!r}", span=s.peek().span)

    def _parse_alter_type_tail(self, col: str) -> AlterColumnTypeAction:
        type_raw, dtype, _ = self.parse_type_spec_tokens()
        collation: str | None = None
        if self.stream.match_kw("COLLATE"):
            collation, _, _ = self.stream.parse_identifier_text(normalize=False)
        using_expr: Expr | None = None
        if self.stream.match_kw("USING"):
            using_expr = self.parse_expr()
        return AlterColumnTypeAction(
            column_name=col,
            data_type_raw=type_raw,
            data_type=dtype,
            using_expr=using_expr,
            collation=collation,
        )

    def _parse_mssql_alter_col_tail(self, col: str) -> AlterColumnTypeAction:
        type_raw, dtype, _ = self.parse_type_spec_tokens()
        # Consume optional NULL / NOT NULL (represented if chained or via AlterColumnTypeAction)
        self.stream.match_kw("NOT")
        self.stream.match_kw("NULL")
        return AlterColumnTypeAction(column_name=col, data_type_raw=type_raw, data_type=dtype)

    # ------------------------------------------------------------------
    # DROP, TRUNCATE & Utility Statements
    # ------------------------------------------------------------------

    def _parse_drop(self) -> Statement:
        s = self.stream
        start = s.expect_kw("DROP")
        if s.match_kw("TABLE"):
            ie = self._parse_if_exists()
            tables: list[NamedTableRef] = []
            while True:
                tables.append(self.parse_named_table_ref(allow_alias=False))
                if not s.match(TokenKind.COMMA):
                    break
            cascade = bool(s.match_kw("CASCADE"))
            restrict = bool(s.match_kw("RESTRICT"))
            return DropTableStmt(tables=tables, if_exists=ie, cascade=cascade, restrict=restrict, span=start.span)

        if s.match_kw("INDEX"):
            conc = bool(s.match_kw("CONCURRENTLY"))
            ie = self._parse_if_exists()
            iname, _, _ = s.parse_identifier_text()
            tbl = self.parse_named_table_ref(allow_alias=False) if s.match_kw("ON") else None
            cascade = bool(s.match_kw("CASCADE"))
            return DropIndexStmt(index_name=iname, table=tbl, if_exists=ie, concurrently=conc, cascade=cascade, span=start.span)

        if s.check_kw("MATERIALIZED", "VIEW"):
            mat = bool(s.match_kw("MATERIALIZED"))
            s.expect_kw("VIEW")
            ie = self._parse_if_exists()
            views: list[NamedTableRef] = []
            while True:
                views.append(self.parse_named_table_ref(allow_alias=False))
                if not s.match(TokenKind.COMMA):
                    break
            cascade = bool(s.match_kw("CASCADE"))
            return DropViewStmt(views=views, materialized=mat, if_exists=ie, cascade=cascade, span=start.span)

        if s.match_kw("TRIGGER"):
            ie = self._parse_if_exists()
            tname, _, _ = s.parse_identifier_text()
            tbl = self.parse_named_table_ref(allow_alias=False) if s.match_kw("ON") else None
            cascade = bool(s.match_kw("CASCADE"))
            return DropTriggerStmt(trigger_name=tname, table=tbl, if_exists=ie, cascade=cascade, span=start.span)

        raise ParseError(f"Unsupported DROP target {s.peek().text!r}", span=s.peek().span)

    def _parse_truncate(self) -> TruncateStmt:
        s = self.stream
        start = s.expect_kw("TRUNCATE")
        s.match_kw("TABLE")
        tables: list[NamedTableRef] = []
        while True:
            tables.append(self.parse_named_table_ref(allow_alias=False))
            if not s.match(TokenKind.COMMA):
                break
        restart = False
        if s.match_kw("RESTART"):
            s.expect_kw("IDENTITY")
            restart = True
        elif s.match_kw("CONTINUE"):
            s.expect_kw("IDENTITY")
        cascade = bool(s.match_kw("CASCADE"))
        return TruncateStmt(tables=tables, restart_identity=restart, cascade=cascade, span=start.span)

    def _parse_begin(self) -> BeginStmt:
        s = self.stream
        start = s.advance()
        s.match_kw("TRANSACTION", "WORK")
        iso: str | None = None
        read_only = False
        while not s.at_statement_end():
            if s.match_kw("ISOLATION"):
                s.expect_kw("LEVEL")
                parts = [s.advance().upper]
                if s.check_kw("COMMITTED", "UNCOMMITTED", "READ", "REPEATABLE"):
                    parts.append(s.advance().upper)
                iso = " ".join(parts)
            elif s.match_kw("READ"):
                read_only = bool(s.match_kw("ONLY"))
                s.match_kw("WRITE")
            else:
                s.advance()
        return BeginStmt(isolation_level=iso, read_only=read_only, span=start.span)

    def _parse_commit(self) -> CommitStmt:
        start = self.stream.advance()
        self.stream.match_kw("TRANSACTION", "WORK")
        return CommitStmt(span=start.span)

    def _parse_rollback(self) -> RollbackStmt:
        s = self.stream
        start = s.advance()
        s.match_kw("TRANSACTION", "WORK")
        sp: str | None = None
        if s.match_kw("TO"):
            s.match_kw("SAVEPOINT")
            sp, _, _ = s.parse_identifier_text()
        return RollbackStmt(savepoint=sp, span=start.span)

    def _parse_savepoint(self) -> SavepointStmt:
        start = self.stream.expect_kw("SAVEPOINT")
        name, _, _ = self.stream.parse_identifier_text()
        return SavepointStmt(name=name, span=start.span)

    def _parse_lock_table(self) -> LockTableStmt:
        s = self.stream
        start = s.expect_kw("LOCK")
        s.match_kw("TABLE", "TABLES")
        tables: list[NamedTableRef] = []
        while True:
            tables.append(self.parse_named_table_ref(allow_alias=False))
            if not s.match(TokenKind.COMMA):
                break
        mode = "ACCESS EXCLUSIVE"
        if s.match_kw("IN"):
            mode_parts: list[str] = []
            while not s.at_statement_end() and not s.check_kw("MODE", "NOWAIT"):
                mode_parts.append(s.advance().upper)
            s.match_kw("MODE")
            if mode_parts:
                mode = " ".join(mode_parts)
        nowait = bool(s.match_kw("NOWAIT"))
        return LockTableStmt(tables=tables, mode=mode, nowait=nowait, span=start.span)

    def _parse_set(self) -> SetStmt:
        s = self.stream
        start = s.expect_kw("SET")
        is_local = bool(s.match_kw("LOCAL"))
        s.match_kw("SESSION")
        name_parts, _, _ = s.parse_qualified_parts()
        s.match(TokenKind.EQ, )
        s.match_kw("TO")
        if s.check_kw("ON", "OFF"):
            val: Expr | str = s.advance().upper
        else:
            val = self.parse_expr()
        return SetStmt(name=".".join(name_parts), value=val, is_local=is_local, span=start.span)

    def _parse_pragma(self) -> PragmaStmt:
        s = self.stream
        start = s.expect_kw("PRAGMA")
        name, _, _ = s.parse_identifier_text()
        val: Expr | None = None
        if s.match(TokenKind.EQ):
            val = self.parse_expr()
        elif s.match(TokenKind.LPAREN):
            val = self.parse_expr()
            s.expect(TokenKind.RPAREN)
        return PragmaStmt(name=name, value=val, span=start.span)

    def _parse_explain(self) -> ExplainStmt:
        s = self.stream
        start = s.expect_kw("EXPLAIN")
        analyze = bool(s.match_kw("ANALYZE"))
        fmt = "TEXT"
        if s.match(TokenKind.LPAREN):
            while not s.check(TokenKind.RPAREN) and not s.at_eof():
                if s.match_kw("ANALYZE"):
                    analyze = True
                elif s.match_kw("FORMAT"):
                    fmt = s.advance().upper
                else:
                    s.advance()
            s.expect(TokenKind.RPAREN)
        inner = self.parse_statement()
        return ExplainStmt(statement=inner, analyze=analyze, format_name=fmt, span=start.span)

    def _parse_analyze(self) -> AnalyzeStmt:
        start = self.stream.expect_kw("ANALYZE")
        tbl = None if self.stream.at_statement_end() else self.parse_named_table_ref(allow_alias=False)
        return AnalyzeStmt(table=tbl, span=start.span)


def parse_sql(
    sql: str,
    dialect: Dialect | str = Dialect.POSTGRESQL,
    *,
    file_name: str = "<input>",
    recover_errors: bool = True,
) -> ParseResult:
    """Parse a SQL script containing one or more statements in the specified dialect."""
    d = dialect if isinstance(dialect, Dialect) else Dialect.parse(dialect)
    return SQLParser(sql, dialect=d, file_name=file_name, recover_errors=recover_errors).parse_script()


def parse_statement(
    sql: str,
    dialect: Dialect | str = Dialect.POSTGRESQL,
    *,
    file_name: str = "<input>",
) -> Statement:
    """Parse exactly one SQL statement, raising ParseError on syntax errors."""
    res = parse_sql(sql, dialect=dialect, file_name=file_name, recover_errors=False)
    if not res.statements:
        raise ParseError("Empty SQL statement")
    return res.statements[0]
