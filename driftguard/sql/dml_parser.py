"""SQL DML parser mixin: CTEs, SELECT, joins, set operations, INSERT, UPDATE, DELETE, MERGE."""

from __future__ import annotations

from driftguard.core.errors import ParseError, SourceSpan
from driftguard.sql.ast_nodes import (
    Assignment,
    CTEClause,
    DeleteStmt,
    Expr,
    InsertStmt,
    JoinTableRef,
    LockingClause,
    MergeStmt,
    MergeWhenClause,
    NamedTableRef,
    OnConflictClause,
    OrderByItem,
    SelectItem,
    SelectStmt,
    Statement,
    SubqueryTableRef,
    TableRef,
    UpdateStmt,
    WindowSpec,
)
from driftguard.sql.expr_parser import ExprParserMixin
from driftguard.sql.tokens import TokenKind


class DMLParserMixin(ExprParserMixin):
    """Recursive-descent parser methods for SQL DML statements."""

    def parse_named_table_ref(self, *, allow_alias: bool = True) -> NamedTableRef:
        """Parse `[schema.]table [[AS] alias]`."""
        parts, _, span = self.stream.parse_qualified_parts()
        schema = parts[-2] if len(parts) >= 2 else None
        name = parts[-1]
        alias: str | None = None
        if allow_alias:
            alias, span = self._parse_optional_alias(span)
        hints: list[str] = []
        # MSSQL table hints e.g. WITH (NOLOCK)
        if self.stream.check_kw("WITH") and self.stream.peek(1).kind == TokenKind.LPAREN:
            self.stream.advance()
            self.stream.expect(TokenKind.LPAREN)
            while not self.stream.check(TokenKind.RPAREN) and not self.stream.at_eof():
                hints.append(self.stream.advance().upper)
                self.stream.match(TokenKind.COMMA)
            span = span.merge(self.stream.expect(TokenKind.RPAREN).span)
        return NamedTableRef(name=name, schema=schema, alias=alias, hints=hints, span=span)

    def _parse_optional_alias(self, start_span: SourceSpan) -> tuple[str | None, SourceSpan]:
        s = self.stream
        if s.match_kw("AS"):
            alias, _, sp = s.parse_identifier_text()
            return alias, start_span.merge(sp)
        tok = s.peek()
        if tok.kind in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENT} and not tok.is_keyword(
            "WHERE",
            "GROUP",
            "HAVING",
            "ORDER",
            "LIMIT",
            "OFFSET",
            "UNION",
            "INTERSECT",
            "EXCEPT",
            "JOIN",
            "INNER",
            "LEFT",
            "RIGHT",
            "FULL",
            "CROSS",
            "NATURAL",
            "ON",
            "USING",
            "SET",
            "VALUES",
            "RETURNING",
            "INTO",
            "FOR",
            "WINDOW",
            "QUALIFY",
            "FETCH",
            "WHEN",
            "FROM",
        ):
            alias, _, sp = s.parse_identifier_text()
            return alias, start_span.merge(sp)
        return None, start_span

    def parse_with_ctes(self) -> tuple[list[CTEClause], bool]:
        """Parse `WITH [RECURSIVE] cte1 AS (...), cte2 AS (...)`."""
        self.stream.expect_kw("WITH")
        recursive = bool(self.stream.match_kw("RECURSIVE"))
        ctes: list[CTEClause] = []
        while True:
            cte_name, _, sp = self.stream.parse_identifier_text()
            cols: list[str] = []
            if self.stream.match(TokenKind.LPAREN):
                while True:
                    cname, _, _ = self.stream.parse_identifier_text()
                    cols.append(cname)
                    if not self.stream.match(TokenKind.COMMA):
                        break
                self.stream.expect(TokenKind.RPAREN)
            self.stream.expect_kw("AS")
            materialized: bool | None = None
            if self.stream.match_kw("NOT"):
                self.stream.expect_kw("MATERIALIZED")
                materialized = False
            elif self.stream.match_kw("MATERIALIZED"):
                materialized = True
            self.stream.expect(TokenKind.LPAREN)
            query = self._parse_cte_body()
            rp = self.stream.expect(TokenKind.RPAREN)
            ctes.append(
                CTEClause(
                    name=cte_name,
                    columns=cols,
                    query=query,
                    materialized=materialized,
                    span=sp.merge(rp.span),
                )
            )
            if not self.stream.match(TokenKind.COMMA):
                break
        return ctes, recursive

    def _parse_cte_body(self) -> Statement:
        if self.stream.check_kw("INSERT"):
            return self.parse_insert_stmt()
        if self.stream.check_kw("UPDATE"):
            return self.parse_update_stmt()
        if self.stream.check_kw("DELETE"):
            return self.parse_delete_stmt()
        return self.parse_select_stmt()

    def parse_select_stmt(self) -> SelectStmt:
        """Parse full SELECT statement including CTEs and set operations."""
        ctes: list[CTEClause] = []
        recursive = False
        if self.stream.check_kw("WITH"):
            ctes, recursive = self.parse_with_ctes()

        stmt = self._parse_select_core()
        stmt.ctes = ctes
        stmt.recursive = recursive

        # Set operations: UNION [ALL], INTERSECT [ALL], EXCEPT [ALL]
        curr = stmt
        while self.stream.check_kw("UNION", "INTERSECT", "EXCEPT"):
            op = self.stream.advance().upper
            set_all = bool(self.stream.match_kw("ALL"))
            self.stream.match_kw("DISTINCT")
            rhs = self._parse_select_core()
            curr.set_op = op
            curr.set_all = set_all
            curr.set_right = rhs
            curr = rhs

        # Trailing ORDER BY / LIMIT / OFFSET after set operation applies to combined result
        if stmt.set_right is not None:
            if self.stream.match_kw("ORDER"):
                self.stream.expect_kw("BY")
                stmt.order_by = self.parse_order_by_list()
            stmt.limit_expr, stmt.offset_expr = self._parse_limit_offset()

        return stmt

    def _parse_select_core(self) -> SelectStmt:
        s = self.stream
        if s.match(TokenKind.LPAREN):
            inner = self.parse_select_stmt()
            s.expect(TokenKind.RPAREN)
            return inner

        start = s.expect_kw("SELECT")
        distinct = False
        distinct_on: list[Expr] = []
        if s.match_kw("DISTINCT"):
            distinct = True
            if s.match_kw("ON"):
                s.expect(TokenKind.LPAREN)
                while True:
                    distinct_on.append(self.parse_expr())
                    if not s.match(TokenKind.COMMA):
                        break
                s.expect(TokenKind.RPAREN)
        else:
            s.match_kw("ALL")

        top_count: Expr | None = None
        if s.match_kw("TOP"):
            if s.match(TokenKind.LPAREN):
                top_count = self.parse_expr()
                s.expect(TokenKind.RPAREN)
            else:
                top_count = self.parse_expr()

        items = self._parse_select_items()
        from_clause: list[TableRef] = []
        if s.match_kw("FROM"):
            from_clause = self._parse_from_list()

        where_expr: Expr | None = None
        if s.match_kw("WHERE"):
            where_expr = self.parse_expr()

        group_by: list[Expr] = []
        if s.match_kw("GROUP"):
            s.expect_kw("BY")
            group_by = self._parse_group_by_list()

        having_expr: Expr | None = None
        if s.match_kw("HAVING"):
            having_expr = self.parse_expr()

        named_windows: dict[str, WindowSpec] = {}
        if s.match_kw("WINDOW"):
            while True:
                wname, _, _ = s.parse_identifier_text()
                s.expect_kw("AS")
                named_windows[wname] = self.parse_window_spec()
                if not s.match(TokenKind.COMMA):
                    break

        qualify_expr: Expr | None = None
        if s.match_kw("QUALIFY"):
            qualify_expr = self.parse_expr()

        order_by: list[OrderByItem] = []
        if s.match_kw("ORDER"):
            s.expect_kw("BY")
            order_by = self.parse_order_by_list()

        limit_expr, offset_expr = self._parse_limit_offset()

        locking: list[LockingClause] = []
        while s.check_kw("FOR") and s.peek(1).is_keyword("UPDATE", "SHARE", "NO", "KEY"):
            locking.append(self._parse_locking_clause())

        return SelectStmt(
            distinct=distinct,
            distinct_on=distinct_on,
            top_count=top_count,
            items=items,
            from_clause=from_clause,
            where_expr=where_expr,
            group_by=group_by,
            having_expr=having_expr,
            qualify_expr=qualify_expr,
            named_windows=named_windows,
            order_by=order_by,
            limit_expr=limit_expr,
            offset_expr=offset_expr,
            locking=locking,
            span=start.span,
        )

    def _parse_select_items(self) -> list[SelectItem]:
        items: list[SelectItem] = []
        while True:
            expr = self.parse_expr()
            alias: str | None = None
            if self.stream.match_kw("AS"):
                alias, _, _ = self.stream.parse_identifier_text()
            elif self.stream.peek().kind in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENT} and not self.stream.check_kw(
                "FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "UNION", "INTERSECT", "EXCEPT", "INTO"
            ):
                alias, _, _ = self.stream.parse_identifier_text()
            items.append(SelectItem(expr=expr, alias=alias, span=expr.span))
            if not self.stream.match(TokenKind.COMMA):
                break
        return items

    def _parse_from_list(self) -> list[TableRef]:
        refs: list[TableRef] = []
        while True:
            refs.append(self._parse_table_ref_joined())
            if not self.stream.match(TokenKind.COMMA):
                break
        return refs

    def _parse_table_ref_joined(self) -> TableRef:
        left = self._parse_table_ref_primary()
        while True:
            natural = bool(self.stream.match_kw("NATURAL"))
            join_type: str | None = None
            if self.stream.match_kw("JOIN"):
                join_type = "INNER"
            elif self.stream.match_kw("INNER"):
                self.stream.expect_kw("JOIN")
                join_type = "INNER"
            elif self.stream.match_kw("CROSS"):
                self.stream.expect_kw("JOIN")
                join_type = "CROSS"
            elif self.stream.match_kw("LEFT"):
                self.stream.match_kw("OUTER")
                self.stream.expect_kw("JOIN")
                join_type = "LEFT"
            elif self.stream.match_kw("RIGHT"):
                self.stream.match_kw("OUTER")
                self.stream.expect_kw("JOIN")
                join_type = "RIGHT"
            elif self.stream.match_kw("FULL"):
                self.stream.match_kw("OUTER")
                self.stream.expect_kw("JOIN")
                join_type = "FULL"

            if join_type is None:
                if natural:
                    raise ParseError("Expected JOIN after NATURAL", span=self.stream.peek().span)
                break

            right = self._parse_table_ref_primary()
            on_expr: Expr | None = None
            using_cols: list[str] = []
            if self.stream.match_kw("ON"):
                on_expr = self.parse_expr()
            elif self.stream.match_kw("USING"):
                self.stream.expect(TokenKind.LPAREN)
                while True:
                    col, _, _ = self.stream.parse_identifier_text()
                    using_cols.append(col)
                    if not self.stream.match(TokenKind.COMMA):
                        break
                self.stream.expect(TokenKind.RPAREN)
            left = JoinTableRef(
                left=left,
                right=right,
                join_type=join_type,
                natural=natural,
                on_expr=on_expr,
                using_cols=using_cols,
                span=left.span,
            )
        return left

    def _parse_table_ref_primary(self) -> TableRef:
        s = self.stream
        lateral = bool(s.match_kw("LATERAL"))
        if s.match(TokenKind.LPAREN):
            if s.check_kw("SELECT", "WITH"):
                subq = self.parse_select_stmt()
                rp = s.expect(TokenKind.RPAREN)
                alias, span = self._parse_optional_alias(rp.span)
                col_aliases: list[str] = []
                if s.match(TokenKind.LPAREN):
                    while True:
                        c, _, _ = s.parse_identifier_text()
                        col_aliases.append(c)
                        if not s.match(TokenKind.COMMA):
                            break
                    span = span.merge(s.expect(TokenKind.RPAREN).span)
                return SubqueryTableRef(
                    query=subq,
                    alias=alias,
                    lateral=lateral,
                    column_aliases=col_aliases,
                    span=span,
                )
            joined = self._parse_table_ref_joined()
            s.expect(TokenKind.RPAREN)
            return joined
        return self.parse_named_table_ref(allow_alias=True)

    def _parse_group_by_list(self) -> list[Expr]:
        exprs: list[Expr] = []
        while True:
            exprs.append(self.parse_expr())
            if not self.stream.match(TokenKind.COMMA):
                break
        return exprs

    def _parse_limit_offset(self) -> tuple[Expr | None, Expr | None]:
        s = self.stream
        limit_expr: Expr | None = None
        offset_expr: Expr | None = None

        if s.match_kw("LIMIT"):
            if s.check_kw("ALL"):
                s.advance()
            else:
                first = self.parse_expr()
                # MySQL LIMIT offset, count syntax
                if s.match(TokenKind.COMMA):
                    offset_expr = first
                    limit_expr = self.parse_expr()
                else:
                    limit_expr = first

        if s.match_kw("OFFSET"):
            offset_expr = self.parse_expr()
            s.match_kw("ROW", "ROWS")

        if s.match_kw("FETCH"):
            s.match_kw("FIRST", "NEXT")
            limit_expr = self.parse_expr()
            s.match_kw("ROW", "ROWS")
            s.match_kw("ONLY")

        if limit_expr is None and s.match_kw("LIMIT"):
            limit_expr = self.parse_expr()

        return limit_expr, offset_expr

    def _parse_locking_clause(self) -> LockingClause:
        s = self.stream
        start = s.expect_kw("FOR")
        if s.match_kw("UPDATE"):
            mode = "UPDATE"
        elif s.match_kw("SHARE"):
            mode = "SHARE"
        elif s.match_kw("NO"):
            s.expect_kw("KEY")
            s.expect_kw("UPDATE")
            mode = "NO KEY UPDATE"
        else:
            s.expect_kw("KEY")
            s.expect_kw("SHARE")
            mode = "KEY SHARE"

        of_tables: list[str] = []
        if s.match_kw("OF"):
            while True:
                tname, _, _ = s.parse_identifier_text()
                of_tables.append(tname)
                if not s.match(TokenKind.COMMA):
                    break

        nowait = bool(s.match_kw("NOWAIT"))
        skip_locked = False
        if not nowait and s.match_kw("SKIP"):
            s.expect_kw("LOCKED")
            skip_locked = True

        return LockingClause(
            mode=mode,
            of_tables=of_tables,
            nowait=nowait,
            skip_locked=skip_locked,
            span=start.span,
        )

    def parse_insert_stmt(self, *, ctes: list[CTEClause] | None = None) -> InsertStmt:
        """Parse `INSERT [IGNORE] INTO table [(cols)] VALUES (...) | SELECT ...`."""
        s = self.stream
        start = s.expect_kw("INSERT")
        ignore = bool(s.match_kw("IGNORE"))
        s.match_kw("INTO")
        table = self.parse_named_table_ref(allow_alias=False)

        columns: list[str] = []
        if s.match(TokenKind.LPAREN):
            if not s.check_kw("SELECT", "WITH"):
                while True:
                    cname, _, _ = s.parse_identifier_text()
                    columns.append(cname)
                    if not s.match(TokenKind.COMMA):
                        break
                s.expect(TokenKind.RPAREN)
            else:
                # Parenthesized SELECT without column list: put back or parse directly
                subq = self.parse_select_stmt()
                s.expect(TokenKind.RPAREN)
                return InsertStmt(table=table, ctes=ctes or [], select_query=subq, ignore=ignore, span=start.span)

        default_values = False
        values_rows: list[list[Expr]] = []
        select_query: SelectStmt | None = None

        if s.match_kw("DEFAULT"):
            s.expect_kw("VALUES")
            default_values = True
        elif s.match_kw("VALUES", "VALUE"):
            while True:
                s.expect(TokenKind.LPAREN)
                row: list[Expr] = []
                if not s.check(TokenKind.RPAREN):
                    while True:
                        row.append(self.parse_expr())
                        if not s.match(TokenKind.COMMA):
                            break
                s.expect(TokenKind.RPAREN)
                values_rows.append(row)
                if not s.match(TokenKind.COMMA):
                    break
        elif s.check_kw("SELECT", "WITH"):
            select_query = self.parse_select_stmt()

        on_conflict: OnConflictClause | None = None
        if s.match_kw("ON"):
            if s.match_kw("CONFLICT"):
                on_conflict = self._parse_on_conflict()
            elif s.match_kw("DUPLICATE"):
                s.expect_kw("KEY")
                s.expect_kw("UPDATE")
                dups = self._parse_assignments()
                return InsertStmt(
                    table=table,
                    ctes=ctes or [],
                    columns=columns,
                    values_rows=values_rows,
                    select_query=select_query,
                    default_values=default_values,
                    ignore=ignore,
                    on_duplicate_update=dups,
                    returning=self._parse_returning(),
                    span=start.span,
                )

        returning = self._parse_returning()
        return InsertStmt(
            table=table,
            ctes=ctes or [],
            columns=columns,
            values_rows=values_rows,
            select_query=select_query,
            default_values=default_values,
            ignore=ignore,
            on_conflict=on_conflict,
            returning=returning,
            span=start.span,
        )

    def _parse_on_conflict(self) -> OnConflictClause:
        s = self.stream
        target_cols: list[str] = []
        constraint_name: str | None = None
        target_where: Expr | None = None

        if s.match(TokenKind.LPAREN):
            while True:
                cname, _, _ = s.parse_identifier_text()
                target_cols.append(cname)
                if not s.match(TokenKind.COMMA):
                    break
            s.expect(TokenKind.RPAREN)
            if s.match_kw("WHERE"):
                target_where = self.parse_expr()
        elif s.match_kw("ON"):
            s.expect_kw("CONSTRAINT")
            constraint_name, _, _ = s.parse_identifier_text()

        s.expect_kw("DO")
        if s.match_kw("NOTHING"):
            return OnConflictClause(
                target_columns=target_cols,
                constraint_name=constraint_name,
                target_where=target_where,
                do_nothing=True,
            )
        s.expect_kw("UPDATE")
        s.expect_kw("SET")
        assigns = self._parse_assignments()
        upd_where = self.parse_expr() if s.match_kw("WHERE") else None
        return OnConflictClause(
            target_columns=target_cols,
            constraint_name=constraint_name,
            target_where=target_where,
            do_nothing=False,
            assignments=assigns,
            update_where=upd_where,
        )

    def parse_update_stmt(self, *, ctes: list[CTEClause] | None = None) -> UpdateStmt:
        """Parse `UPDATE table SET ... [FROM ...] [WHERE ...] [RETURNING ...]`."""
        s = self.stream
        start = s.expect_kw("UPDATE")
        table = self.parse_named_table_ref(allow_alias=True)
        s.expect_kw("SET")
        assignments = self._parse_assignments()
        from_clause = self._parse_from_list() if s.match_kw("FROM") else []
        where_expr = self.parse_expr() if s.match_kw("WHERE") else None
        returning = self._parse_returning()
        return UpdateStmt(
            table=table,
            assignments=assignments,
            ctes=ctes or [],
            from_clause=from_clause,
            where_expr=where_expr,
            returning=returning,
            span=start.span,
        )

    def parse_delete_stmt(self, *, ctes: list[CTEClause] | None = None) -> DeleteStmt:
        """Parse `DELETE FROM table [USING ...] [WHERE ...] [RETURNING ...]`."""
        s = self.stream
        start = s.expect_kw("DELETE")
        s.match_kw("FROM")
        table = self.parse_named_table_ref(allow_alias=True)
        using_clause = self._parse_from_list() if s.match_kw("USING") else []
        where_expr = self.parse_expr() if s.match_kw("WHERE") else None
        returning = self._parse_returning()
        return DeleteStmt(
            table=table,
            ctes=ctes or [],
            using_clause=using_clause,
            where_expr=where_expr,
            returning=returning,
            span=start.span,
        )

    def parse_merge_stmt(self) -> MergeStmt:
        """Parse `MERGE INTO target USING source ON expr WHEN [NOT] MATCHED ...`."""
        s = self.stream
        start = s.expect_kw("MERGE")
        s.match_kw("INTO")
        target = self.parse_named_table_ref(allow_alias=True)
        s.expect_kw("USING")
        source = self._parse_table_ref_primary()
        s.expect_kw("ON")
        on_expr = self.parse_expr()
        clauses: list[MergeWhenClause] = []
        while s.match_kw("WHEN"):
            matched = not bool(s.match_kw("NOT"))
            s.expect_kw("MATCHED")
            cond = self.parse_expr() if s.match_kw("AND") else None
            s.expect_kw("THEN")
            if s.match_kw("DELETE"):
                clauses.append(MergeWhenClause(matched=matched, condition=cond, action="DELETE"))
            elif s.match_kw("UPDATE"):
                s.expect_kw("SET")
                clauses.append(
                    MergeWhenClause(matched=matched, condition=cond, action="UPDATE", assignments=self._parse_assignments())
                )
            elif s.match_kw("INSERT"):
                cols: list[str] = []
                if s.match(TokenKind.LPAREN):
                    while True:
                        c, _, _ = s.parse_identifier_text()
                        cols.append(c)
                        if not s.match(TokenKind.COMMA):
                            break
                    s.expect(TokenKind.RPAREN)
                s.expect_kw("VALUES")
                s.expect(TokenKind.LPAREN)
                vals: list[Expr] = []
                while True:
                    vals.append(self.parse_expr())
                    if not s.match(TokenKind.COMMA):
                        break
                s.expect(TokenKind.RPAREN)
                clauses.append(
                    MergeWhenClause(matched=matched, condition=cond, action="INSERT", insert_columns=cols, insert_values=vals)
                )
            else:
                raise ParseError(f"Unsupported MERGE action near {s.peek().text!r}", span=s.peek().span)
        return MergeStmt(target=target, source=source, on_expr=on_expr, when_clauses=clauses, span=start.span)

    def _parse_assignments(self) -> list[Assignment]:
        assigns: list[Assignment] = []
        while True:
            parts, _, sp = self.stream.parse_qualified_parts()
            col = parts[-1]
            self.stream.expect(TokenKind.EQ)
            val = self.parse_expr()
            assigns.append(Assignment(column=col, value=val, span=sp))
            if not self.stream.match(TokenKind.COMMA):
                break
        return assigns

    def _parse_returning(self) -> list[SelectItem]:
        if not self.stream.match_kw("RETURNING"):
            return []
        return self._parse_select_items()
