"""Token stream cursor and Pratt precedence-climbing SQL expression parser."""

from __future__ import annotations

from typing import TYPE_CHECKING

from driftguard.core.errors import ParseError, SourceSpan
from driftguard.core.types import DataType, Dialect, parse_type_spec
from driftguard.sql.ast_nodes import (
    ArrayLiteralExpr,
    BetweenExpr,
    BinaryOpExpr,
    CaseExpr,
    CaseWhenClause,
    CastExpr,
    CollateExpr,
    ExistsExpr,
    Expr,
    FunctionCallExpr,
    IdentifierExpr,
    InExpr,
    IsExpr,
    LikeExpr,
    LiteralExpr,
    OrderByItem,
    ParameterExpr,
    RowExpr,
    StarExpr,
    SubqueryExpr,
    SubscriptExpr,
    UnaryOpExpr,
    WindowSpec,
)
from driftguard.sql.dialects import normalize_identifier
from driftguard.sql.tokens import Token, TokenKind

if TYPE_CHECKING:
    from driftguard.sql.ast_nodes import SelectStmt


# Precedence levels (higher binds tighter)
_PREC_OR = 10
_PREC_AND = 20
_PREC_NOT = 30
_PREC_CMP = 40
_PREC_BIT = 50
_PREC_ADD = 60
_PREC_MUL = 70
_PREC_EXP = 80
_PREC_UNARY = 90
_PREC_POSTFIX = 100


class TokenStream:
    """Lookahead cursor over a sequence of SQL tokens."""

    def __init__(self, tokens: list[Token], dialect: Dialect, source: str = "") -> None:
        self.tokens = tokens
        self.dialect = dialect
        self.source = source
        self.pos = 0
        self.length = len(tokens)

    def peek(self, offset: int = 0) -> Token:
        """Return token at current position + offset (clamped to EOF)."""
        idx = min(self.pos + offset, self.length - 1)
        return self.tokens[idx]

    def prev(self) -> Token:
        """Return previously consumed token."""
        idx = max(0, self.pos - 1)
        return self.tokens[idx]

    def at_eof(self) -> bool:
        """Return True when positioned at EOF."""
        return self.peek().kind == TokenKind.EOF

    def at_statement_end(self) -> bool:
        """Return True at semicolon, GO batch separator, or EOF."""
        return self.peek().kind in {TokenKind.SEMICOLON, TokenKind.BATCH_SEP, TokenKind.EOF}

    def advance(self) -> Token:
        """Consume and return the current token."""
        tok = self.peek()
        if tok.kind != TokenKind.EOF:
            self.pos += 1
        return tok

    def check(self, kind: TokenKind) -> bool:
        """Check whether current token has exact TokenKind."""
        return self.peek().kind == kind

    def check_kw(self, *names: str) -> bool:
        """Check whether current token matches any SQL keyword or unquoted name."""
        return self.peek().is_keyword(*names)

    def match(self, kind: TokenKind) -> Token | None:
        """Consume token if it matches kind; else return None."""
        if self.check(kind):
            return self.advance()
        return None

    def match_kw(self, *names: str) -> Token | None:
        """Consume token if it matches any keyword name; else return None."""
        if self.check_kw(*names):
            return self.advance()
        return None

    def expect(self, kind: TokenKind, msg: str | None = None) -> Token:
        """Consume token of expected kind or raise ParseError."""
        tok = self.peek()
        if tok.kind != kind:
            raise ParseError(
                msg or f"Expected {kind.value}, got {tok.text!r}",
                span=tok.span,
            )
        return self.advance()

    def expect_kw(self, *names: str) -> Token:
        """Consume expected keyword or raise ParseError."""
        tok = self.peek()
        if not tok.is_keyword(*names):
            expected = " or ".join(names)
            raise ParseError(f"Expected keyword {expected}, got {tok.text!r}", span=tok.span)
        return self.advance()

    def parse_identifier_text(self, *, normalize: bool = True) -> tuple[str, bool, SourceSpan]:
        """Parse a single identifier token (quoted or unquoted, including non-reserved keywords)."""
        tok = self.peek()
        if tok.kind == TokenKind.QUOTED_IDENT:
            self.advance()
            name = normalize_identifier(tok.value, self.dialect, quoted=True) if normalize else tok.value
            return name, True, tok.span
        if tok.kind in {TokenKind.IDENTIFIER, TokenKind.KEYWORD}:
            self.advance()
            name = normalize_identifier(tok.value, self.dialect, quoted=False) if normalize else tok.value
            return name, False, tok.span
        raise ParseError(f"Expected identifier, got {tok.text!r}", span=tok.span)

    def parse_qualified_parts(self) -> tuple[tuple[str, ...], tuple[bool, ...], SourceSpan]:
        """Parse dot-separated identifier parts `a.b.c`."""
        first, q0, span = self.parse_identifier_text()
        parts = [first]
        quoted = [q0]
        while self.check(TokenKind.DOT) and self.peek(1).kind != TokenKind.STAR:
            self.advance()
            nxt, qn, spn = self.parse_identifier_text()
            parts.append(nxt)
            quoted.append(qn)
            span = span.merge(spn)
        return tuple(parts), tuple(quoted), span

    def skip_to_statement_end(self) -> None:
        """Advance past current statement boundary for error recovery."""
        while not self.at_statement_end():
            self.advance()
        while self.peek().kind in {TokenKind.SEMICOLON, TokenKind.BATCH_SEP}:
            self.advance()


class ExprParserMixin:
    """Pratt expression parser mixin expecting `self.stream` and `self.parse_select_stmt`."""

    stream: TokenStream
    dialect: Dialect

    def parse_select_stmt(self) -> SelectStmt:  # pragma: no cover - provided by DMLParserMixin
        raise NotImplementedError

    def parse_expr(self, min_prec: int = 0) -> Expr:
        """Parse an expression using Pratt precedence climbing."""
        left = self._parse_prefix()
        while True:
            prec = self._infix_precedence()
            if prec <= min_prec:
                break
            left = self._parse_infix(left, prec)
        return left

    def _parse_prefix(self) -> Expr:
        s = self.stream
        tok = s.peek()

        # Unary operators: +, -, ~, NOT
        if tok.kind in {TokenKind.PLUS, TokenKind.MINUS, TokenKind.TILDE}:
            op_tok = s.advance()
            operand = self.parse_expr(_PREC_UNARY)
            return UnaryOpExpr(op=op_tok.text, operand=operand, span=op_tok.span.merge(operand.span or op_tok.span))

        if s.check_kw("NOT"):
            op_tok = s.advance()
            if s.check_kw("EXISTS"):
                s.advance()
                return self._parse_exists(negated=True, start_span=op_tok.span)
            operand = self.parse_expr(_PREC_NOT)
            return UnaryOpExpr(op="NOT", operand=operand, span=op_tok.span.merge(operand.span or op_tok.span))

        if s.check_kw("EXISTS"):
            start = s.advance()
            return self._parse_exists(negated=False, start_span=start.span)

        # Parenthesized expression, row constructor, or scalar subquery
        if tok.kind == TokenKind.LPAREN:
            return self._parse_paren_or_subquery()

        # Literals
        if tok.kind == TokenKind.NUMBER:
            s.advance()
            kind = "float" if ("." in tok.value or "e" in tok.value.lower()) else "int"
            val: int | float = float(tok.value) if kind == "float" else int(tok.value)
            return LiteralExpr(value=val, literal_kind=kind, span=tok.span)

        if tok.kind in {TokenKind.STRING, TokenKind.DOLLAR_STRING}:
            s.advance()
            return LiteralExpr(value=tok.value, literal_kind="string", span=tok.span)

        if tok.kind in {TokenKind.HEX_LITERAL, TokenKind.BIT_LITERAL}:
            s.advance()
            return LiteralExpr(value=tok.value, literal_kind=tok.kind.value.lower(), span=tok.span)

        if tok.kind == TokenKind.PARAM:
            s.advance()
            return ParameterExpr(raw=tok.value, span=tok.span)

        if tok.kind == TokenKind.STAR:
            s.advance()
            return StarExpr(qualifier=None, span=tok.span)

        if s.check_kw("NULL"):
            s.advance()
            return LiteralExpr(value=None, literal_kind="null", span=tok.span)
        if s.check_kw("TRUE"):
            s.advance()
            return LiteralExpr(value=True, literal_kind="bool", span=tok.span)
        if s.check_kw("FALSE"):
            s.advance()
            return LiteralExpr(value=False, literal_kind="bool", span=tok.span)
        if s.check_kw("DEFAULT"):
            s.advance()
            return LiteralExpr(value="DEFAULT", literal_kind="default", span=tok.span)

        # CASE expression
        if s.check_kw("CASE"):
            return self._parse_case()

        # CAST / TRY_CAST / CONVERT
        if s.check_kw("CAST", "TRY_CAST"):
            return self._parse_cast()

        # ARRAY[...] literal
        if s.check_kw("ARRAY") and s.peek(1).kind == TokenKind.LBRACKET:
            return self._parse_array_literal()

        # INTERVAL '1 day'
        if s.check_kw("INTERVAL"):
            return self._parse_interval()

        # Zero-arg SQL pseudo-constants (CURRENT_TIMESTAMP, CURRENT_DATE, CURRENT_TIME, SYSDATE)
        if s.check_kw("CURRENT_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIME", "SYSDATE", "SYSTIMESTAMP"):
            kw_tok = s.advance()
            if s.check(TokenKind.LPAREN):
                return self._parse_function_call(kw_tok.upper, kw_tok.span)
            return FunctionCallExpr(name=kw_tok.upper, args=[], span=kw_tok.span)

        # Identifier, qualified name, table.*, or function call
        if tok.is_ident_like():
            return self._parse_ident_or_call()

        raise ParseError(f"Unexpected token {tok.text!r} in expression", span=tok.span)

    def _parse_exists(self, *, negated: bool, start_span: SourceSpan) -> ExistsExpr:
        self.stream.expect(TokenKind.LPAREN, "Expected '(' after EXISTS")
        subq = self.parse_select_stmt()
        end = self.stream.expect(TokenKind.RPAREN, "Expected ')' after EXISTS subquery")
        return ExistsExpr(query=subq, negated=negated, span=start_span.merge(end.span))

    def _parse_paren_or_subquery(self) -> Expr:
        lp = self.stream.expect(TokenKind.LPAREN)
        if self.stream.check_kw("SELECT", "WITH"):
            subq = self.parse_select_stmt()
            rp = self.stream.expect(TokenKind.RPAREN, "Expected ')' after subquery")
            return SubqueryExpr(query=subq, span=lp.span.merge(rp.span))
        first = self.parse_expr()
        if self.stream.match(TokenKind.COMMA):
            elems = [first]
            while True:
                elems.append(self.parse_expr())
                if not self.stream.match(TokenKind.COMMA):
                    break
            rp = self.stream.expect(TokenKind.RPAREN, "Expected ')' closing tuple expression")
            return RowExpr(elements=elems, span=lp.span.merge(rp.span))
        self.stream.expect(TokenKind.RPAREN, "Expected ')'")
        return first

    def _parse_case(self) -> CaseExpr:
        start = self.stream.expect_kw("CASE")
        operand: Expr | None = None
        if not self.stream.check_kw("WHEN"):
            operand = self.parse_expr()
        whens: list[CaseWhenClause] = []
        while self.stream.match_kw("WHEN"):
            cond = self.parse_expr()
            self.stream.expect_kw("THEN")
            res = self.parse_expr()
            whens.append(CaseWhenClause(condition=cond, result=res, span=(cond.span or start.span)))
        else_expr: Expr | None = None
        if self.stream.match_kw("ELSE"):
            else_expr = self.parse_expr()
        end = self.stream.expect_kw("END")
        return CaseExpr(operand=operand, whens=whens, else_expr=else_expr, span=start.span.merge(end.span))

    def _parse_cast(self) -> CastExpr:
        start = self.stream.advance()
        try_cast = start.upper == "TRY_CAST"
        self.stream.expect(TokenKind.LPAREN)
        expr = self.parse_expr()
        self.stream.expect_kw("AS")
        type_raw, dtype, type_span = self.parse_type_spec_tokens()
        end = self.stream.expect(TokenKind.RPAREN)
        return CastExpr(
            expr=expr,
            type_raw=type_raw,
            data_type=dtype,
            try_cast=try_cast,
            span=start.span.merge(type_span).merge(end.span),
        )

    def _parse_array_literal(self) -> ArrayLiteralExpr:
        start = self.stream.expect_kw("ARRAY")
        self.stream.expect(TokenKind.LBRACKET)
        elems: list[Expr] = []
        if not self.stream.check(TokenKind.RBRACKET):
            while True:
                elems.append(self.parse_expr())
                if not self.stream.match(TokenKind.COMMA):
                    break
        end = self.stream.expect(TokenKind.RBRACKET)
        return ArrayLiteralExpr(elements=elems, span=start.span.merge(end.span))

    def _parse_interval(self) -> LiteralExpr:
        start = self.stream.expect_kw("INTERVAL")
        parts: list[str] = []
        if self.stream.check(TokenKind.STRING):
            val_tok = self.stream.advance()
            parts.append(val_tok.value)
        elif self.stream.check(TokenKind.NUMBER):
            num_tok = self.stream.advance()
            parts.append(num_tok.value)
        # Optional unit qualifier like DAY, HOUR, MINUTE, SECOND, YEAR, MONTH
        if self.stream.peek().is_ident_like() and not self.stream.check_kw(
            "AND", "OR", "FROM", "WHERE", "AS", "THEN", "ELSE", "END", "ON", "BY", "LIMIT", "OFFSET"
        ):
            parts.append(self.stream.advance().upper)
        return LiteralExpr(value=" ".join(parts), literal_kind="interval", span=start.span)

    def _parse_ident_or_call(self) -> Expr:
        parts, quoted, span = self.stream.parse_qualified_parts()
        if self.stream.match(TokenKind.DOT) and self.stream.check(TokenKind.STAR):
            star_tok = self.stream.advance()
            return StarExpr(qualifier=".".join(parts), span=span.merge(star_tok.span))
        if self.stream.check(TokenKind.LPAREN):
            return self._parse_function_call(".".join(parts), span)
        return IdentifierExpr(parts=parts, quoted=quoted, span=span)

    def _parse_function_call(self, name: str, start_span: SourceSpan) -> FunctionCallExpr:
        self.stream.expect(TokenKind.LPAREN)
        distinct = bool(self.stream.match_kw("DISTINCT"))
        args: list[Expr] = []
        if not self.stream.check(TokenKind.RPAREN):
            while True:
                if self.stream.check(TokenKind.STAR):
                    st = self.stream.advance()
                    args.append(StarExpr(span=st.span))
                else:
                    args.append(self.parse_expr())
                if not self.stream.match(TokenKind.COMMA):
                    break
        end = self.stream.expect(TokenKind.RPAREN)
        span = start_span.merge(end.span)

        within_order: list[OrderByItem] = []
        if self.stream.match_kw("WITHIN"):
            self.stream.expect_kw("GROUP")
            self.stream.expect(TokenKind.LPAREN)
            self.stream.expect_kw("ORDER")
            self.stream.expect_kw("BY")
            within_order = self.parse_order_by_list()
            span = span.merge(self.stream.expect(TokenKind.RPAREN).span)

        filter_where: Expr | None = None
        if self.stream.match_kw("FILTER"):
            self.stream.expect(TokenKind.LPAREN)
            self.stream.expect_kw("WHERE")
            filter_where = self.parse_expr()
            span = span.merge(self.stream.expect(TokenKind.RPAREN).span)

        over: WindowSpec | None = None
        if self.stream.match_kw("OVER"):
            over = self.parse_window_spec()
            if over.span:
                span = span.merge(over.span)

        return FunctionCallExpr(
            name=name.upper(),
            args=args,
            distinct=distinct,
            filter_where=filter_where,
            within_group_order=within_order,
            over=over,
            span=span,
        )

    def parse_window_spec(self) -> WindowSpec:
        """Parse `OVER window_name` or `OVER (PARTITION BY ... ORDER BY ... frame)`."""
        if self.stream.peek().is_ident_like() and not self.stream.check(TokenKind.LPAREN):
            tok = self.stream.advance()
            return WindowSpec(window_name=tok.value, span=tok.span)

        lp = self.stream.expect(TokenKind.LPAREN)
        win_name: str | None = None
        if (
            self.stream.peek().is_ident_like()
            and not self.stream.check_kw("PARTITION", "ORDER", "ROWS", "RANGE", "GROUPS")
        ):
            win_name = self.stream.advance().value

        partition_by: list[Expr] = []
        if self.stream.match_kw("PARTITION"):
            self.stream.expect_kw("BY")
            while True:
                partition_by.append(self.parse_expr())
                if not self.stream.match(TokenKind.COMMA):
                    break

        order_by: list[OrderByItem] = []
        if self.stream.match_kw("ORDER"):
            self.stream.expect_kw("BY")
            order_by = self.parse_order_by_list()

        frame_unit: str | None = None
        frame_start: str | None = None
        frame_end: str | None = None
        if self.stream.check_kw("ROWS", "RANGE", "GROUPS"):
            frame_unit = self.stream.advance().upper
            if self.stream.match_kw("BETWEEN"):
                frame_start = self._consume_frame_bound()
                self.stream.expect_kw("AND")
                frame_end = self._consume_frame_bound()
            else:
                frame_start = self._consume_frame_bound()

        rp = self.stream.expect(TokenKind.RPAREN)
        return WindowSpec(
            window_name=win_name,
            partition_by=partition_by,
            order_by=order_by,
            frame_unit=frame_unit,
            frame_start=frame_start,
            frame_end=frame_end,
            span=lp.span.merge(rp.span),
        )

    def _consume_frame_bound(self) -> str:
        parts: list[str] = []
        while not self.stream.check(TokenKind.RPAREN) and not self.stream.check_kw("AND", "EXCLUDE"):
            parts.append(self.stream.advance().text.upper())
            if parts[-1] in {"ROW", "PRECEDING", "FOLLOWING"}:
                break
        return " ".join(parts)

    def parse_order_by_list(self) -> list[OrderByItem]:
        """Parse comma-separated ORDER BY items."""
        items: list[OrderByItem] = []
        while True:
            expr = self.parse_expr()
            direction = "ASC"
            if self.stream.match_kw("ASC"):
                direction = "ASC"
            elif self.stream.match_kw("DESC"):
                direction = "DESC"
            nulls_order: str | None = None
            if self.stream.match_kw("NULLS"):
                if self.stream.match_kw("FIRST"):
                    nulls_order = "FIRST"
                elif self.stream.match_kw("LAST"):
                    nulls_order = "LAST"
                else:
                    raise ParseError("Expected FIRST or LAST after NULLS", span=self.stream.peek().span)
            items.append(OrderByItem(expr=expr, direction=direction, nulls_order=nulls_order, span=expr.span))
            if not self.stream.match(TokenKind.COMMA):
                break
        return items

    def _infix_precedence(self) -> int:
        s = self.stream
        tok = s.peek()
        if s.check_kw("OR"):
            return _PREC_OR
        if s.check_kw("AND"):
            return _PREC_AND
        if s.check_kw("IS", "ISNULL", "NOTNULL", "IN", "BETWEEN", "LIKE", "ILIKE", "SIMILAR", "REGEXP", "GLOB"):
            return _PREC_CMP
        if s.check_kw("NOT") and s.peek(1).is_keyword("IN", "BETWEEN", "LIKE", "ILIKE", "SIMILAR", "REGEXP", "GLOB"):
            return _PREC_CMP
        if tok.kind in {
            TokenKind.EQ,
            TokenKind.NEQ,
            TokenKind.LT,
            TokenKind.LE,
            TokenKind.GT,
            TokenKind.GE,
            TokenKind.REGEX_MATCH,
            TokenKind.REGEX_IMATCH,
            TokenKind.REGEX_NOT_MATCH,
            TokenKind.REGEX_NOT_IMATCH,
        }:
            return _PREC_CMP
        if tok.kind in {
            TokenKind.AMP,
            TokenKind.PIPE,
            TokenKind.LSHIFT,
            TokenKind.RSHIFT,
            TokenKind.ARROW,
            TokenKind.DOUBLE_ARROW,
            TokenKind.HASH_ARROW,
            TokenKind.HASH_DOUBLE_ARROW,
        }:
            return _PREC_BIT
        if tok.kind in {TokenKind.PLUS, TokenKind.MINUS, TokenKind.CONCAT}:
            return _PREC_ADD
        if tok.kind in {TokenKind.STAR, TokenKind.SLASH, TokenKind.PERCENT}:
            return _PREC_MUL
        if tok.kind == TokenKind.CARET:
            return _PREC_EXP
        if tok.kind in {TokenKind.DOUBLE_COLON, TokenKind.LBRACKET} or s.check_kw("COLLATE"):
            return _PREC_POSTFIX
        return 0

    def _parse_infix(self, left: Expr, prec: int) -> Expr:
        s = self.stream
        tok = s.peek()

        if tok.kind == TokenKind.DOUBLE_COLON:
            s.advance()
            type_raw, dtype, type_span = self.parse_type_spec_tokens()
            return CastExpr(
                expr=left,
                type_raw=type_raw,
                data_type=dtype,
                span=(left.span or type_span).merge(type_span),
            )

        if tok.kind == TokenKind.LBRACKET:
            s.advance()
            idx_expr = self.parse_expr()
            rb = s.expect(TokenKind.RBRACKET)
            return SubscriptExpr(base=left, index=idx_expr, span=(left.span or rb.span).merge(rb.span))

        if s.match_kw("COLLATE"):
            coll, _, sp = s.parse_identifier_text(normalize=False)
            return CollateExpr(expr=left, collation=coll, span=(left.span or sp).merge(sp))

        if s.match_kw("IS"):
            negated = bool(s.match_kw("NOT"))
            if s.match_kw("NULL"):
                return IsExpr(expr=left, negated=negated, target="NULL", span=left.span)
            if s.match_kw("TRUE"):
                return IsExpr(expr=left, negated=negated, target="TRUE", span=left.span)
            if s.match_kw("FALSE"):
                return IsExpr(expr=left, negated=negated, target="FALSE", span=left.span)
            if s.match_kw("UNKNOWN"):
                return IsExpr(expr=left, negated=negated, target="UNKNOWN", span=left.span)
            if s.match_kw("DISTINCT"):
                s.expect_kw("FROM")
                rhs = self.parse_expr(_PREC_CMP)
                return IsExpr(expr=left, negated=negated, target="DISTINCT_FROM", distinct_rhs=rhs, span=left.span)
            raise ParseError(f"Invalid IS predicate target near {s.peek().text!r}", span=s.peek().span)

        if s.match_kw("ISNULL"):
            return IsExpr(expr=left, negated=False, target="NULL", span=left.span)
        if s.match_kw("NOTNULL"):
            return IsExpr(expr=left, negated=True, target="NULL", span=left.span)

        # Optional NOT prefix for IN / BETWEEN / LIKE / ILIKE / SIMILAR
        negated = False
        if s.check_kw("NOT") and s.peek(1).is_keyword("IN", "BETWEEN", "LIKE", "ILIKE", "SIMILAR", "REGEXP", "GLOB"):
            s.advance()
            negated = True

        if s.match_kw("BETWEEN"):
            low = self.parse_expr(_PREC_CMP + 1)
            s.expect_kw("AND")
            high = self.parse_expr(_PREC_CMP + 1)
            return BetweenExpr(expr=left, low=low, high=high, negated=negated, span=left.span)

        if s.match_kw("IN"):
            s.expect(TokenKind.LPAREN, "Expected '(' after IN")
            if s.check_kw("SELECT", "WITH"):
                subq = self.parse_select_stmt()
                rp = s.expect(TokenKind.RPAREN)
                return InExpr(expr=left, subquery=subq, negated=negated, span=(left.span or rp.span).merge(rp.span))
            vals: list[Expr] = []
            if not s.check(TokenKind.RPAREN):
                while True:
                    vals.append(self.parse_expr())
                    if not s.match(TokenKind.COMMA):
                        break
            rp = s.expect(TokenKind.RPAREN)
            return InExpr(expr=left, values=vals, negated=negated, span=(left.span or rp.span).merge(rp.span))

        if s.check_kw("LIKE", "ILIKE", "REGEXP", "GLOB") or (s.check_kw("SIMILAR") and s.peek(1).is_keyword("TO")):
            op_tok = s.advance()
            op_name = op_tok.upper
            if op_name == "SIMILAR":
                s.expect_kw("TO")
                op_name = "SIMILAR TO"
            pattern = self.parse_expr(_PREC_CMP)
            esc: Expr | None = None
            if s.match_kw("ESCAPE"):
                esc = self.parse_expr(_PREC_CMP)
            return LikeExpr(expr=left, pattern=pattern, operator=op_name, negated=negated, escape=esc, span=left.span)

        op_tok = s.advance()
        op_str = op_tok.upper if op_tok.kind == TokenKind.KEYWORD else op_tok.text
        right = self.parse_expr(prec)
        span = (left.span or op_tok.span).merge(right.span or op_tok.span)
        return BinaryOpExpr(op=op_str, left=left, right=right, span=span)

    def parse_type_spec_tokens(self) -> tuple[str, DataType, SourceSpan]:
        """Parse a SQL column or cast type specification (e.g. DOUBLE PRECISION, DECIMAL(18,4), INT[])."""
        s = self.stream
        start = s.peek()
        if not start.is_ident_like():
            raise ParseError(f"Expected SQL data type, got {start.text!r}", span=start.span)

        words = [s.advance()]
        # Multi-word base type names
        first_up = words[0].upper
        if first_up == "DOUBLE" and s.check_kw("PRECISION"):
            words.append(s.advance())
        elif first_up == "CHARACTER" and s.check_kw("VARYING"):
            words.append(s.advance())
        elif first_up in {"TIMESTAMP", "TIME"} and s.check_kw("WITH", "WITHOUT"):
            # Handle TIMESTAMP(6) WITH TIME ZONE or TIMESTAMP WITH TIME ZONE
            pass

        end_span = words[-1].span
        base_str = " ".join(w.text for w in words)

        params_str = ""
        if s.match(TokenKind.LPAREN):
            param_parts: list[str] = []
            depth = 1
            while depth > 0 and not s.at_eof():
                t = s.advance()
                if t.kind == TokenKind.LPAREN:
                    depth += 1
                    param_parts.append("(")
                elif t.kind == TokenKind.RPAREN:
                    depth -= 1
                    if depth > 0:
                        param_parts.append(")")
                    end_span = t.span
                elif t.kind == TokenKind.COMMA:
                    param_parts.append(",")
                else:
                    param_parts.append(t.text)
            params_str = f"({''.join(param_parts)})"

        suffix_parts: list[str] = []
        if s.match_kw("UNSIGNED"):
            suffix_parts.append("UNSIGNED")
            end_span = s.prev().span
        elif s.match_kw("SIGNED"):
            suffix_parts.append("SIGNED")
            end_span = s.prev().span

        if s.check_kw("WITH", "WITHOUT") and s.peek(1).is_keyword("TIME", "LOCAL"):
            mod = s.advance().upper
            if s.match_kw("LOCAL"):
                mod += " LOCAL"
            s.expect_kw("TIME")
            s.expect_kw("ZONE")
            suffix_parts.append(f"{mod} TIME ZONE")
            end_span = s.prev().span

        array_suffix = ""
        while s.check(TokenKind.LBRACKET) and s.peek(1).kind == TokenKind.RBRACKET:
            s.advance()
            rb = s.advance()
            array_suffix += "[]"
            end_span = rb.span

        raw = f"{base_str}{params_str}"
        if suffix_parts:
            raw = f"{raw} {' '.join(suffix_parts)}"
        raw += array_suffix
        dtype = parse_type_spec(raw, self.dialect)
        return raw, dtype, start.span.merge(end_span)
