"""Dialect capability descriptors, identifier normalization, and quoting rules."""

from __future__ import annotations

from dataclasses import dataclass, field

from driftguard.core.types import Dialect


@dataclass(frozen=True, slots=True)
class DialectSpec:
    """Syntax and behavioral rules for a specific SQL dialect."""

    dialect: Dialect
    display_name: str
    default_schema: str
    quote_open: str
    quote_close: str
    alt_quote_pairs: tuple[tuple[str, str], ...]
    supports_dollar_strings: bool = False
    supports_backslash_escapes: bool = False
    supports_e_strings: bool = False
    supports_hash_comments: bool = False
    supports_nested_block_comments: bool = False
    supports_go_batch: bool = False
    supports_concurrent_index: bool = False
    supports_not_valid_constraints: bool = False
    supports_returning: bool = False
    supports_ilike: bool = False
    supports_distinct_on: bool = False
    supports_qualify: bool = False
    supports_on_conflict: bool = False
    supports_on_duplicate_key: bool = False
    supports_mysql_alter_clauses: bool = False
    supports_tsql_top: bool = False
    supports_inline_index: bool = False
    case_fold_unquoted: str = "lower"  # lower | upper | preserve
    parameter_prefixes: tuple[str, ...] = ("$", "?")
    extra_keywords: frozenset[str] = field(default_factory=frozenset)


_DIALECT_SPECS: dict[Dialect, DialectSpec] = {
    Dialect.POSTGRESQL: DialectSpec(
        dialect=Dialect.POSTGRESQL,
        display_name="PostgreSQL",
        default_schema="public",
        quote_open='"',
        quote_close='"',
        alt_quote_pairs=(('"', '"'),),
        supports_dollar_strings=True,
        supports_backslash_escapes=False,
        supports_e_strings=True,
        supports_hash_comments=False,
        supports_nested_block_comments=True,
        supports_concurrent_index=True,
        supports_not_valid_constraints=True,
        supports_returning=True,
        supports_ilike=True,
        supports_distinct_on=True,
        supports_qualify=False,
        supports_on_conflict=True,
        case_fold_unquoted="lower",
        parameter_prefixes=("$", ":"),
        extra_keywords=frozenset({"ILIKE", "CONCURRENTLY", "JSONB", "TIMESTAMPTZ", "RETURNING", "LATERAL", "EXCLUDE"}),
    ),
    Dialect.MYSQL: DialectSpec(
        dialect=Dialect.MYSQL,
        display_name="MySQL / InnoDB",
        default_schema="default",
        quote_open="`",
        quote_close="`",
        alt_quote_pairs=(("`", "`"), ('"', '"')),
        supports_dollar_strings=False,
        supports_backslash_escapes=True,
        supports_e_strings=False,
        supports_hash_comments=True,
        supports_nested_block_comments=False,
        supports_on_duplicate_key=True,
        supports_mysql_alter_clauses=True,
        supports_inline_index=True,
        case_fold_unquoted="preserve",
        parameter_prefixes=("?", ":"),
        extra_keywords=frozenset({"AUTO_INCREMENT", "ENGINE", "CHARSET", "COLLATE", "ALGORITHM", "MODIFY", "CHANGE", "AFTER", "FIRST", "DUPLICATE", "UNSIGNED", "FULLTEXT", "SPATIAL"}),
    ),
    Dialect.SQLITE: DialectSpec(
        dialect=Dialect.SQLITE,
        display_name="SQLite 3",
        default_schema="main",
        quote_open='"',
        quote_close='"',
        alt_quote_pairs=(('"', '"'), ("`", "`"), ("[", "]")),
        supports_dollar_strings=False,
        supports_backslash_escapes=False,
        supports_e_strings=False,
        supports_hash_comments=False,
        supports_nested_block_comments=False,
        supports_returning=True,
        supports_on_conflict=True,
        case_fold_unquoted="lower",
        parameter_prefixes=("?", ":", "@", "$"),
        extra_keywords=frozenset({"AUTOINCREMENT", "STRICT", "WITHOUT", "ROWID", "PRAGMA", "GLOB", "REGEXP"}),
    ),
    Dialect.MSSQL: DialectSpec(
        dialect=Dialect.MSSQL,
        display_name="Microsoft SQL Server (T-SQL)",
        default_schema="dbo",
        quote_open="[",
        quote_close="]",
        alt_quote_pairs=(("[", "]"), ('"', '"')),
        supports_dollar_strings=False,
        supports_backslash_escapes=False,
        supports_e_strings=False,
        supports_hash_comments=False,
        supports_nested_block_comments=True,
        supports_go_batch=True,
        supports_tsql_top=True,
        case_fold_unquoted="preserve",
        parameter_prefixes=("@", "?"),
        extra_keywords=frozenset({"TOP", "IDENTITY", "CLUSTERED", "NONCLUSTERED", "GO", "MERGE", "OUTPUT", "NVARCHAR", "DATETIME2", "DATETIMEOFFSET", "UNIQUEIDENTIFIER", "NOLOCK"}),
    ),
    Dialect.ORACLE: DialectSpec(
        dialect=Dialect.ORACLE,
        display_name="Oracle SQL",
        default_schema="SYSTEM",
        quote_open='"',
        quote_close='"',
        alt_quote_pairs=(('"', '"'),),
        supports_dollar_strings=False,
        supports_backslash_escapes=False,
        supports_e_strings=False,
        supports_hash_comments=False,
        supports_nested_block_comments=False,
        case_fold_unquoted="upper",
        parameter_prefixes=(":", "?"),
        extra_keywords=frozenset({"VARCHAR2", "NVARCHAR2", "NUMBER", "CLOB", "SYSDATE", "SYSTIMESTAMP", "NOVALIDATE", "ENABLE", "DISABLE", "CONNECT", "START", "PRIOR", "MERGE", "DUAL"}),
    ),
}


def get_dialect_spec(dialect: Dialect | str) -> DialectSpec:
    """Return DialectSpec for a Dialect enum or string alias."""
    d = dialect if isinstance(dialect, Dialect) else Dialect.parse(dialect)
    return _DIALECT_SPECS[d]


def normalize_identifier(name: str, dialect: Dialect, *, quoted: bool = False) -> str:
    """Apply dialect case-folding rules to SQL identifiers."""
    if quoted:
        return name
    spec = _DIALECT_SPECS[dialect]
    if spec.case_fold_unquoted == "lower":
        return name.lower()
    if spec.case_fold_unquoted == "upper":
        return name.upper()
    return name


def quote_identifier(name: str, dialect: Dialect, *, always: bool = False) -> str:
    """Quote an identifier safely for the target SQL dialect."""
    spec = _DIALECT_SPECS[dialect]
    needs_quote = always or not name.isidentifier() or name.upper() in CORE_RESERVED_KEYWORDS
    if not needs_quote and spec.case_fold_unquoted == "lower" and name != name.lower():
        needs_quote = True
    if not needs_quote:
        return name
    if spec.quote_open == "[":
        escaped = name.replace("]", "]]")
        return f"[{escaped}]"
    q = spec.quote_open
    escaped = name.replace(q, q + q)
    return f"{q}{escaped}{q}"


def dialect_feature_matrix() -> dict[str, dict[str, bool]]:
    """Return comparison matrix of key migration features across dialects."""
    matrix: dict[str, dict[str, bool]] = {}
    for dialect, spec in _DIALECT_SPECS.items():
        matrix[dialect.value] = {
            "concurrent_index": spec.supports_concurrent_index,
            "not_valid_constraints": spec.supports_not_valid_constraints,
            "returning": spec.supports_returning,
            "on_conflict": spec.supports_on_conflict,
            "on_duplicate_key": spec.supports_on_duplicate_key,
            "mysql_alter_clauses": spec.supports_mysql_alter_clauses,
            "dollar_strings": spec.supports_dollar_strings,
            "go_batch": spec.supports_go_batch,
        }
    return matrix


CORE_RESERVED_KEYWORDS: frozenset[str] = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "INSERT",
        "INTO",
        "VALUES",
        "UPDATE",
        "SET",
        "DELETE",
        "CREATE",
        "ALTER",
        "DROP",
        "TABLE",
        "INDEX",
        "VIEW",
        "TRIGGER",
        "PRIMARY",
        "KEY",
        "FOREIGN",
        "REFERENCES",
        "UNIQUE",
        "CHECK",
        "DEFAULT",
        "NULL",
        "NOT",
        "AND",
        "OR",
        "IN",
        "IS",
        "BETWEEN",
        "LIKE",
        "AS",
        "ON",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "FULL",
        "OUTER",
        "CROSS",
        "GROUP",
        "BY",
        "HAVING",
        "ORDER",
        "ASC",
        "DESC",
        "LIMIT",
        "OFFSET",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "EXISTS",
        "TRUE",
        "FALSE",
        "WITH",
        "CONSTRAINT",
        "DISTINCT",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "TRUNCATE",
    }
)
