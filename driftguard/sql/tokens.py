"""SQL token types, keyword tables, and Token model."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from driftguard.core.errors import SourceSpan
from driftguard.core.types import Dialect


class TokenKind(StrEnum):
    """Lexical token classifications emitted by the multi-dialect SQL lexer."""

    IDENTIFIER = "IDENTIFIER"
    QUOTED_IDENT = "QUOTED_IDENT"
    KEYWORD = "KEYWORD"
    STRING = "STRING"
    DOLLAR_STRING = "DOLLAR_STRING"
    NUMBER = "NUMBER"
    HEX_LITERAL = "HEX_LITERAL"
    BIT_LITERAL = "BIT_LITERAL"
    PARAM = "PARAM"

    # Comparison & Assignment Operators
    EQ = "EQ"
    NEQ = "NEQ"
    LT = "LT"
    LE = "LE"
    GT = "GT"
    GE = "GE"
    ASSIGN = "ASSIGN"

    # Arithmetic, String, Bitwise, JSON & Regex Operators
    PLUS = "PLUS"
    MINUS = "MINUS"
    STAR = "STAR"
    SLASH = "SLASH"
    PERCENT = "PERCENT"
    CARET = "CARET"
    CONCAT = "CONCAT"
    DOUBLE_COLON = "DOUBLE_COLON"
    ARROW = "ARROW"
    DOUBLE_ARROW = "DOUBLE_ARROW"
    HASH_ARROW = "HASH_ARROW"
    HASH_DOUBLE_ARROW = "HASH_DOUBLE_ARROW"
    AMP = "AMP"
    PIPE = "PIPE"
    TILDE = "TILDE"
    REGEX_MATCH = "REGEX_MATCH"
    REGEX_IMATCH = "REGEX_IMATCH"
    REGEX_NOT_MATCH = "REGEX_NOT_MATCH"
    REGEX_NOT_IMATCH = "REGEX_NOT_IMATCH"
    LSHIFT = "LSHIFT"
    RSHIFT = "RSHIFT"

    # Delimiters & Punctuation
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    LBRACKET = "LBRACKET"
    RBRACKET = "RBRACKET"
    COMMA = "COMMA"
    DOT = "DOT"
    SEMICOLON = "SEMICOLON"
    COLON = "COLON"

    # Special
    BATCH_SEP = "BATCH_SEP"
    COMMENT = "COMMENT"
    EOF = "EOF"


SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "ABORT",
        "ACTION",
        "ADD",
        "AFTER",
        "ALGORITHM",
        "ALL",
        "ALTER",
        "ALWAYS",
        "ANALYZE",
        "AND",
        "ANY",
        "AS",
        "ASC",
        "AT",
        "ATTACH",
        "AUTO_INCREMENT",
        "AUTOINCREMENT",
        "BEFORE",
        "BEGIN",
        "BETWEEN",
        "BIGINT",
        "BIGSERIAL",
        "BINARY",
        "BIT",
        "BLOB",
        "BOOL",
        "BOOLEAN",
        "BOTH",
        "BRIN",
        "BTREE",
        "BY",
        "BYTEA",
        "CASCADE",
        "CASE",
        "CAST",
        "CHANGE",
        "CHAR",
        "CHARACTER",
        "CHARSET",
        "CHECK",
        "CLOB",
        "CLUSTERED",
        "COALESCE",
        "COLLATE",
        "COLUMN",
        "COMMENT",
        "COMMIT",
        "CONCURRENTLY",
        "CONFLICT",
        "CONNECT",
        "CONSTRAINT",
        "CONVERT",
        "COPY",
        "CREATE",
        "CROSS",
        "CUBE",
        "CURRENT",
        "CURRENT_DATE",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
        "CYCLE",
        "DATA",
        "DATABASE",
        "DATE",
        "DATETIME",
        "DATETIME2",
        "DATETIMEOFFSET",
        "DEC",
        "DECIMAL",
        "DEFAULT",
        "DEFERRABLE",
        "DEFERRED",
        "DELETE",
        "DESC",
        "DETACH",
        "DISABLE",
        "DISTINCT",
        "DO",
        "DOMAIN",
        "DOUBLE",
        "DROP",
        "DUAL",
        "DUPLICATE",
        "EACH",
        "ELSE",
        "ENABLE",
        "ENCODING",
        "END",
        "ENGINE",
        "ENUM",
        "ESCAPE",
        "EXCEPT",
        "EXCLUDE",
        "EXCLUSIVE",
        "EXISTS",
        "EXPLAIN",
        "FALSE",
        "FETCH",
        "FILTER",
        "FIRST",
        "FLOAT",
        "FLOAT4",
        "FLOAT8",
        "FOLLOWING",
        "FOR",
        "FORCE",
        "FOREIGN",
        "FROM",
        "FULL",
        "FULLTEXT",
        "FUNCTION",
        "GENERATED",
        "GIN",
        "GIST",
        "GLOB",
        "GO",
        "GROUP",
        "GROUPING",
        "HASH",
        "HAVING",
        "IF",
        "IGNORE",
        "ILIKE",
        "IMMEDIATE",
        "IN",
        "INCLUDE",
        "INCREMENT",
        "INDEX",
        "INITIALLY",
        "INNER",
        "INPLACE",
        "INSERT",
        "INSTANT",
        "INSTEAD",
        "INT",
        "INT2",
        "INT4",
        "INT8",
        "INTEGER",
        "INTERSECT",
        "INTERVAL",
        "INTO",
        "IS",
        "ISNULL",
        "JSON",
        "JSONB",
        "KEY",
        "LAST",
        "LATERAL",
        "LEFT",
        "LIKE",
        "LIMIT",
        "LIST",
        "LOCK",
        "LOCKED",
        "LONGBLOB",
        "LONGTEXT",
        "MATCH",
        "MATCHED",
        "MATERIALIZED",
        "MAXVALUE",
        "MEDIUMINT",
        "MEDIUMTEXT",
        "MERGE",
        "MINVALUE",
        "MODE",
        "MODIFY",
        "MONEY",
        "NATURAL",
        "NCHAR",
        "NCLOB",
        "NEXT",
        "NO",
        "NONE",
        "NONCLUSTERED",
        "NOT",
        "NOTHING",
        "NOTNULL",
        "NOVALIDATE",
        "NOWAIT",
        "NULL",
        "NULLIF",
        "NULLS",
        "NUMBER",
        "NUMERIC",
        "NVARCHAR",
        "NVARCHAR2",
        "OF",
        "OFFSET",
        "ON",
        "ONLY",
        "OR",
        "ORDER",
        "OUTER",
        "OUTPUT",
        "OVER",
        "PARTITION",
        "PERCENT",
        "PRAGMA",
        "PRECEDING",
        "PRECISION",
        "PRIMARY",
        "PRIOR",
        "PUBLIC",
        "QUALIFY",
        "RANGE",
        "RAW",
        "READ",
        "REAL",
        "RECURSIVE",
        "REFERENCES",
        "REGEXP",
        "RENAME",
        "REPLACE",
        "RESTART",
        "RESTRICT",
        "RETURNING",
        "RIGHT",
        "ROLLBACK",
        "ROLLUP",
        "ROW",
        "ROWID",
        "ROWS",
        "SAVEPOINT",
        "SCHEMA",
        "SELECT",
        "SEQUENCE",
        "SERIAL",
        "SET",
        "SETS",
        "SHARE",
        "SHOW",
        "SIGNED",
        "SIMILAR",
        "SKIP",
        "SMALLINT",
        "SMALLSERIAL",
        "SOME",
        "SPATIAL",
        "START",
        "STATEMENT",
        "STORED",
        "STRICT",
        "SYSDATE",
        "SYSTIMESTAMP",
        "TABLE",
        "TEMP",
        "TEMPORARY",
        "TEXT",
        "THEN",
        "TIME",
        "TIMESTAMP",
        "TIMESTAMPTZ",
        "TIMETZ",
        "TINYINT",
        "TINYTEXT",
        "TO",
        "TOP",
        "TRAILING",
        "TRANSACTION",
        "TRIGGER",
        "TRUE",
        "TRUNCATE",
        "TRY_CAST",
        "TYPE",
        "UNBOUNDED",
        "UNION",
        "UNIQUE",
        "UNIQUEIDENTIFIER",
        "UNKNOWN",
        "UNSIGNED",
        "UPDATE",
        "USING",
        "UUID",
        "VALIDATE",
        "VALUE",
        "VALUES",
        "VARBINARY",
        "VARCHAR",
        "VARCHAR2",
        "VARYING",
        "VIEW",
        "VIRTUAL",
        "WHEN",
        "WHERE",
        "WINDOW",
        "WITH",
        "WITHIN",
        "WITHOUT",
        "WORK",
        "WRITE",
        "ZONE",
    }
)


@dataclass(frozen=True, slots=True)
class Token:
    """Single lexical token with value, location span, and dialect context."""

    kind: TokenKind
    text: str
    value: str
    span: SourceSpan
    dialect: Dialect
    quote_char: str | None = None

    @property
    def upper(self) -> str:
        """Uppercase string representation of value."""
        return self.value.upper()

    def is_keyword(self, *names: str) -> bool:
        """Return True if token is a KEYWORD (or unquoted identifier) matching any given name."""
        if self.kind not in {TokenKind.KEYWORD, TokenKind.IDENTIFIER}:
            return False
        if not names:
            return self.kind == TokenKind.KEYWORD
        up = self.value.upper()
        return any(up == n.upper() for n in names)

    def is_ident_like(self) -> bool:
        """Return True when token can serve as an identifier or unquoted name."""
        return self.kind in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENT, TokenKind.KEYWORD}
