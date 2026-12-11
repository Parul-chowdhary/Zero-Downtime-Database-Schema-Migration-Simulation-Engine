"""Multi-dialect SQL lexical scanner (tokenizer) with exact source spans."""

from __future__ import annotations

import re

from driftguard.core.errors import LexError, SourceSpan
from driftguard.core.types import Dialect
from driftguard.sql.dialects import DialectSpec, get_dialect_spec
from driftguard.sql.tokens import SQL_KEYWORDS, Token, TokenKind

_MULTI_CHAR_OPS: tuple[tuple[str, TokenKind], ...] = (
    ("#>>", TokenKind.HASH_DOUBLE_ARROW),
    ("->>", TokenKind.DOUBLE_ARROW),
    ("!~*", TokenKind.REGEX_NOT_IMATCH),
    ("#>", TokenKind.HASH_ARROW),
    ("->", TokenKind.ARROW),
    ("::", TokenKind.DOUBLE_COLON),
    ("||", TokenKind.CONCAT),
    ("<>", TokenKind.NEQ),
    ("!=", TokenKind.NEQ),
    ("<=", TokenKind.LE),
    (">=", TokenKind.GE),
    (":=", TokenKind.ASSIGN),
    ("<<", TokenKind.LSHIFT),
    (">>", TokenKind.RSHIFT),
    ("~*", TokenKind.REGEX_IMATCH),
    ("!~", TokenKind.REGEX_NOT_MATCH),
)

_SINGLE_CHAR_OPS: dict[str, TokenKind] = {
    "=": TokenKind.EQ,
    "<": TokenKind.LT,
    ">": TokenKind.GT,
    "+": TokenKind.PLUS,
    "-": TokenKind.MINUS,
    "*": TokenKind.STAR,
    "/": TokenKind.SLASH,
    "%": TokenKind.PERCENT,
    "^": TokenKind.CARET,
    "&": TokenKind.AMP,
    "|": TokenKind.PIPE,
    "~": TokenKind.TILDE,
    "(": TokenKind.LPAREN,
    ")": TokenKind.RPAREN,
    "[": TokenKind.LBRACKET,
    "]": TokenKind.RBRACKET,
    ",": TokenKind.COMMA,
    ".": TokenKind.DOT,
    ";": TokenKind.SEMICOLON,
    ":": TokenKind.COLON,
}

_DOLLAR_TAG_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)?\$")


class SQLLexer:
    """Stateful multi-dialect scanner emitting Token objects with SourceSpan."""

    def __init__(
        self,
        source: str,
        dialect: Dialect = Dialect.POSTGRESQL,
        *,
        file_name: str = "<input>",
        keep_comments: bool = False,
    ) -> None:
        self.source = source
        self.dialect = dialect
        self.spec: DialectSpec = get_dialect_spec(dialect)
        self.file_name = file_name
        self.keep_comments = keep_comments
        self.length = len(source)
        self.pos = 0
        self.line = 1
        self.col = 1

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.source[idx] if 0 <= idx < self.length else ""

    def _advance(self, count: int = 1) -> str:
        chunk = self.source[self.pos : self.pos + count]
        for ch in chunk:
            if ch == "\n":
                self.line += 1
                self.col = 1
            else:
                self.col += 1
        self.pos += len(chunk)
        return chunk

    def _make_span(self, start_line: int, start_col: int, start_pos: int) -> SourceSpan:
        return SourceSpan(
            line=start_line,
            column=start_col,
            offset=start_pos,
            length=self.pos - start_pos,
            file_name=self.file_name,
            source_text=self.source,
        )

    def tokenize(self) -> list[Token]:
        """Scan the entire SQL source into tokens terminated by EOF."""
        tokens: list[Token] = []
        while self.pos < self.length:
            ch = self._peek()
            if ch.isspace():
                self._advance()
                continue

            # Line comments: -- or MySQL #
            if ch == "-" and self._peek(1) == "-":
                tok = self._scan_line_comment()
                if self.keep_comments:
                    tokens.append(tok)
                continue
            if ch == "#" and self.spec.supports_hash_comments:
                tok = self._scan_line_comment()
                if self.keep_comments:
                    tokens.append(tok)
                continue

            # Block comments /* ... */ (and MySQL /*!50000 ... */ conditional comments)
            if ch == "/" and self._peek(1) == "*":
                toks = self._scan_block_comment()
                tokens.extend(toks)
                continue

            # PostgreSQL dollar-quoted strings: $$...$$ or $tag$...$tag$
            if ch == "$" and self.spec.supports_dollar_strings:
                tag_match = _DOLLAR_TAG_RE.match(self.source, self.pos)
                if tag_match:
                    tokens.append(self._scan_dollar_string(tag_match.group(0)))
                    continue

            # Prefixed string literals: E'...', N'...', X'...', B'...'
            if ch in {"E", "e", "N", "n", "X", "x", "B", "b"} and self._peek(1) == "'":
                tokens.append(self._scan_prefixed_string())
                continue

            # Standard single-quoted string
            if ch == "'":
                tokens.append(self._scan_single_quoted_string())
                continue

            # Quoted identifiers: "...", `...`, [...]
            if ch == '"':
                tokens.append(self._scan_delimited_identifier('"', '"'))
                continue
            if ch == "`" and any(op == "`" for op, _ in self.spec.alt_quote_pairs):
                tokens.append(self._scan_delimited_identifier("`", "`"))
                continue
            if ch == "[" and any(op == "[" for op, _ in self.spec.alt_quote_pairs):
                tokens.append(self._scan_delimited_identifier("[", "]"))
                continue

            # Hex 0x... or numeric literal
            if ch.isdigit() or (ch == "." and self._peek(1).isdigit()):
                tokens.append(self._scan_number())
                continue

            # Parameter markers: $1, ?, :name, @var
            if self._is_param_start(ch):
                tokens.append(self._scan_param())
                continue

            # Unquoted identifier or keyword (or MSSQL GO batch separator)
            if ch.isalpha() or ch == "_":
                tokens.append(self._scan_word(tokens))
                continue

            # Multi-character operators
            matched_multi = False
            for op, kind in _MULTI_CHAR_OPS:
                if self.source.startswith(op, self.pos):
                    sl, sc, sp = self.line, self.col, self.pos
                    self._advance(len(op))
                    tokens.append(
                        Token(kind=kind, text=op, value=op, span=self._make_span(sl, sc, sp), dialect=self.dialect)
                    )
                    matched_multi = True
                    break
            if matched_multi:
                continue

            # Single-character operator / punctuation
            if ch in _SINGLE_CHAR_OPS:
                sl, sc, sp = self.line, self.col, self.pos
                self._advance(1)
                tokens.append(
                    Token(
                        kind=_SINGLE_CHAR_OPS[ch],
                        text=ch,
                        value=ch,
                        span=self._make_span(sl, sc, sp),
                        dialect=self.dialect,
                    )
                )
                continue

            raise LexError(
                f"Unexpected character {ch!r} in SQL input",
                span=SourceSpan(
                    line=self.line,
                    column=self.col,
                    offset=self.pos,
                    length=1,
                    file_name=self.file_name,
                    source_text=self.source,
                ),
            )

        tokens.append(
            Token(
                kind=TokenKind.EOF,
                text="",
                value="",
                span=SourceSpan(
                    line=self.line,
                    column=self.col,
                    offset=self.pos,
                    length=0,
                    file_name=self.file_name,
                    source_text=self.source,
                ),
                dialect=self.dialect,
            )
        )
        return tokens

    def _scan_line_comment(self) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        while self.pos < self.length and self._peek() != "\n":
            self._advance()
        text = self.source[sp : self.pos]
        return Token(
            kind=TokenKind.COMMENT,
            text=text,
            value=text,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
        )

    def _scan_block_comment(self) -> list[Token]:
        sl, sc, sp = self.line, self.col, self.pos
        # Check MySQL version-conditional comment: /*!50000 ... */
        if self.dialect == Dialect.MYSQL and self.source.startswith("/*!", self.pos):
            self._advance(3)
            while self.pos < self.length and self._peek().isdigit():
                self._advance()
            inner_start = self.pos
            while self.pos < self.length:
                if self._peek() == "*" and self._peek(1) == "/":
                    inner_sql = self.source[inner_start : self.pos]
                    self._advance(2)
                    sub_lexer = SQLLexer(
                        inner_sql,
                        dialect=self.dialect,
                        file_name=self.file_name,
                        keep_comments=self.keep_comments,
                    )
                    sub_tokens = sub_lexer.tokenize()
                    return [t for t in sub_tokens if t.kind != TokenKind.EOF]
                self._advance()
            raise LexError("Unterminated MySQL conditional comment", span=self._make_span(sl, sc, sp))

        self._advance(2)
        depth = 1
        while self.pos < self.length and depth > 0:
            if self.spec.supports_nested_block_comments and self._peek() == "/" and self._peek(1) == "*":
                depth += 1
                self._advance(2)
            elif self._peek() == "*" and self._peek(1) == "/":
                depth -= 1
                self._advance(2)
            else:
                self._advance()
        if depth > 0:
            raise LexError("Unterminated block comment /* ... */", span=self._make_span(sl, sc, sp))
        text = self.source[sp : self.pos]
        if not self.keep_comments:
            return []
        return [
            Token(
                kind=TokenKind.COMMENT,
                text=text,
                value=text,
                span=self._make_span(sl, sc, sp),
                dialect=self.dialect,
            )
        ]

    def _scan_dollar_string(self, tag: str) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        self._advance(len(tag))
        content_start = self.pos
        close_idx = self.source.find(tag, self.pos)
        if close_idx == -1:
            raise LexError(f"Unterminated dollar-quoted string {tag}", span=self._make_span(sl, sc, sp))
        value = self.source[content_start:close_idx]
        self._advance((close_idx - self.pos) + len(tag))
        return Token(
            kind=TokenKind.DOLLAR_STRING,
            text=self.source[sp : self.pos],
            value=value,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
        )

    def _scan_prefixed_string(self) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        prefix = self._advance(1).upper()
        allow_backslash = (prefix == "E" and self.spec.supports_e_strings) or self.spec.supports_backslash_escapes
        raw_val = self._consume_quoted_body("'", "'", allow_backslash=allow_backslash, start_span=(sl, sc, sp))
        kind = TokenKind.HEX_LITERAL if prefix == "X" else (TokenKind.BIT_LITERAL if prefix == "B" else TokenKind.STRING)
        return Token(
            kind=kind,
            text=self.source[sp : self.pos],
            value=raw_val,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
            quote_char="'",
        )

    def _scan_single_quoted_string(self) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        raw_val = self._consume_quoted_body(
            "'",
            "'",
            allow_backslash=self.spec.supports_backslash_escapes,
            start_span=(sl, sc, sp),
        )
        return Token(
            kind=TokenKind.STRING,
            text=self.source[sp : self.pos],
            value=raw_val,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
            quote_char="'",
        )

    def _scan_delimited_identifier(self, open_q: str, close_q: str) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        val = self._consume_quoted_body(open_q, close_q, allow_backslash=False, start_span=(sl, sc, sp))
        return Token(
            kind=TokenKind.QUOTED_IDENT,
            text=self.source[sp : self.pos],
            value=val,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
            quote_char=open_q,
        )

    def _consume_quoted_body(
        self,
        open_q: str,
        close_q: str,
        *,
        allow_backslash: bool,
        start_span: tuple[int, int, int],
    ) -> str:
        self._advance(len(open_q))
        chars: list[str] = []
        while self.pos < self.length:
            ch = self._peek()
            if allow_backslash and ch == "\\":
                self._advance(1)
                esc = self._peek()
                if not esc:
                    break
                self._advance(1)
                esc_map = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", "\\": "\\", "'": "'"}
                chars.append(esc_map.get(esc, esc))
                continue
            if ch == close_q:
                self._advance(1)
                if self._peek() == close_q:
                    self._advance(1)
                    chars.append(close_q)
                    continue
                return "".join(chars)
            chars.append(self._advance(1))
        sl, sc, sp = start_span
        raise LexError(f"Unterminated delimited token starting with {open_q}", span=self._make_span(sl, sc, sp))

    def _scan_number(self) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        if self._peek() == "0" and self._peek(1) in {"x", "X"}:
            self._advance(2)
            while self.pos < self.length and self._peek() in "0123456789abcdefABCDEF":
                self._advance()
            text = self.source[sp : self.pos]
            return Token(
                kind=TokenKind.HEX_LITERAL,
                text=text,
                value=text,
                span=self._make_span(sl, sc, sp),
                dialect=self.dialect,
            )

        saw_dot = False
        while self.pos < self.length:
            ch = self._peek()
            if ch.isdigit():
                self._advance()
            elif ch == "." and not saw_dot and self._peek(1) != ".":
                saw_dot = True
                self._advance()
            elif ch in {"e", "E"} and (self._peek(1).isdigit() or self._peek(1) in {"+", "-"}):
                self._advance()
                if self._peek() in {"+", "-"}:
                    self._advance()
                while self.pos < self.length and self._peek().isdigit():
                    self._advance()
                break
            else:
                break
        text = self.source[sp : self.pos]
        return Token(
            kind=TokenKind.NUMBER,
            text=text,
            value=text,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
        )

    def _is_param_start(self, ch: str) -> bool:
        if ch == "?":
            return True
        if ch == "$" and "$" in self.spec.parameter_prefixes and self._peek(1).isdigit():
            return True
        if ch == ":" and ":" in self.spec.parameter_prefixes and (self._peek(1).isalpha() or self._peek(1) == "_"):
            return True
        if ch == "@" and "@" in self.spec.parameter_prefixes and (self._peek(1).isalpha() or self._peek(1) in {"@", "_"}):
            return True
        return False

    def _scan_param(self) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        first = self._advance(1)
        if first == "?":
            return Token(kind=TokenKind.PARAM, text="?", value="?", span=self._make_span(sl, sc, sp), dialect=self.dialect)
        if first == "@":
            while self.pos < self.length and (self._peek().isalnum() or self._peek() in {"_", "@"}):
                self._advance()
        elif first == "$":
            while self.pos < self.length and self._peek().isdigit():
                self._advance()
        else:
            while self.pos < self.length and (self._peek().isalnum() or self._peek() == "_"):
                self._advance()
        text = self.source[sp : self.pos]
        return Token(
            kind=TokenKind.PARAM,
            text=text,
            value=text,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
        )

    def _scan_word(self, prev_tokens: list[Token]) -> Token:
        sl, sc, sp = self.line, self.col, self.pos
        while self.pos < self.length and (self._peek().isalnum() or self._peek() in {"_", "$"}):
            self._advance()
        text = self.source[sp : self.pos]
        upper = text.upper()

        # Check MSSQL standalone GO batch separator on its own line
        if self.spec.supports_go_batch and upper == "GO" and self._is_standalone_line(sp, self.pos):
            return Token(
                kind=TokenKind.BATCH_SEP,
                text=text,
                value="GO",
                span=self._make_span(sl, sc, sp),
                dialect=self.dialect,
            )

        is_kw = upper in SQL_KEYWORDS or upper in self.spec.extra_keywords
        # If preceded immediately by '.', treat as identifier (e.g. table.select or t.key)
        if prev_tokens and prev_tokens[-1].kind == TokenKind.DOT:
            is_kw = False

        kind = TokenKind.KEYWORD if is_kw else TokenKind.IDENTIFIER
        return Token(
            kind=kind,
            text=text,
            value=text,
            span=self._make_span(sl, sc, sp),
            dialect=self.dialect,
        )

    def _is_standalone_line(self, start_pos: int, end_pos: int) -> bool:
        i = start_pos - 1
        while i >= 0 and self.source[i] in {" ", "\t"}:
            i -= 1
        if i >= 0 and self.source[i] not in {"\n", "\r"}:
            return False
        j = end_pos
        while j < self.length and self.source[j] in {" ", "\t"}:
            j += 1
        return j >= self.length or self.source[j] in {"\n", "\r"}


def tokenize_sql(
    sql: str,
    dialect: Dialect | str = Dialect.POSTGRESQL,
    *,
    file_name: str = "<input>",
    keep_comments: bool = False,
) -> list[Token]:
    """Convenience helper to tokenize a SQL string for a given dialect."""
    d = dialect if isinstance(dialect, Dialect) else Dialect.parse(dialect)
    return SQLLexer(sql, dialect=d, file_name=file_name, keep_comments=keep_comments).tokenize()
