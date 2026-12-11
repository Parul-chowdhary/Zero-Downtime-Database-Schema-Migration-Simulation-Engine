"""Multi-dialect SQL lexer, AST nodes, recursive-descent/Pratt parser, transpiler, and catalog applier."""

from driftguard.sql.ast_nodes import *  # noqa: F403
from driftguard.sql.catalog_applier import CatalogApplier, build_catalog_from_sql, extract_referenced_identifiers
from driftguard.sql.dialects import (
    DialectSpec,
    dialect_feature_matrix,
    get_dialect_spec,
    normalize_identifier,
    quote_identifier,
)
from driftguard.sql.lexer import SQLLexer, tokenize_sql
from driftguard.sql.parser import ParseResult, SQLParser, parse_sql, parse_statement
from driftguard.sql.printer import SQLPrinter, TranspileResult, format_sql, transpile_sql
from driftguard.sql.tokens import SQL_KEYWORDS, Token, TokenKind

__all__ = [
    "CatalogApplier",
    "DialectSpec",
    "ParseResult",
    "SQLLexer",
    "SQLParser",
    "SQLPrinter",
    "SQL_KEYWORDS",
    "Token",
    "TokenKind",
    "TranspileResult",
    "build_catalog_from_sql",
    "dialect_feature_matrix",
    "extract_referenced_identifiers",
    "format_sql",
    "get_dialect_spec",
    "normalize_identifier",
    "parse_sql",
    "parse_statement",
    "quote_identifier",
    "tokenize_sql",
    "transpile_sql",
]
