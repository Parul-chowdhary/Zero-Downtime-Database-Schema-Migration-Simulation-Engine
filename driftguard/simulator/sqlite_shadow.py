"""SQLite in-memory shadow cross-verification adapter using built-in Python sqlite3."""

from __future__ import annotations

import decimal
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import DatabaseCatalog
from driftguard.core.types import Dialect
from driftguard.sql.printer import transpile_sql
from driftguard.synth.dataset_builder import SyntheticDataset


@dataclass(slots=True)
class SQLiteShadowResult:
    """Outcome of running schema + dataset + queries inside an isolated SQLite :memory: DB."""

    executed_queries: int = 0
    failed_queries: int = 0
    errors: list[str] = field(default_factory=list)
    table_row_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize SQLiteShadowResult."""
        return {
            "executed_queries": self.executed_queries,
            "failed_queries": self.failed_queries,
            "errors": list(self.errors[:10]),
            "table_row_counts": dict(self.table_row_counts),
        }


class SQLiteShadowAdapter:
    """Executes transpiled DDL, synthetic datasets, and workloads on an isolated SQLite :memory: instance."""

    def __init__(self, source_dialect: Dialect = Dialect.POSTGRESQL) -> None:
        self.source_dialect = source_dialect
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")

    def close(self) -> None:
        """Close the in-memory SQLite connection."""
        self.conn.close()

    def load_catalog_and_data(
        self,
        catalog: DatabaseCatalog,
        dataset: SyntheticDataset,
    ) -> list[str]:
        """Create tables in SQLite and bulk insert synthetic rows."""
        warnings: list[str] = []
        ordered_keys, _ = catalog.topological_table_order()
        for key in ordered_keys:
            tbl = catalog.tables[key]
            cols_sql: list[str] = []
            for col in tbl.columns:
                tr_type = transpile_sql(
                    f"CREATE TABLE _tmp ({col.name} {col.data_type.canonical_sql()});",
                    catalog.dialect,
                    Dialect.SQLITE,
                    pretty=False,
                )
                # Extract column type clause safely
                inner = tr_type.sql.split("(", 1)[1].rsplit(")", 1)[0]
                nn = "" if col.nullable else " NOT NULL"
                cols_sql.append(f"{inner}{nn}")
            pk = tbl.primary_key_columns()
            if pk:
                cols_sql.append(f"PRIMARY KEY ({', '.join(pk)})")
            ddl = f'CREATE TABLE "{tbl.name}" ({", ".join(cols_sql)});'
            try:
                self.conn.execute(ddl)
            except sqlite3.Error as exc:
                warnings.append(f"SQLite DDL warning for {tbl.name}: {exc}")

            rows = dataset.tables.get(tbl.name, [])
            if rows:
                col_names = list(rows[0].keys())
                placeholders = ", ".join("?" for _ in col_names)
                ins_sql = f'INSERT INTO "{tbl.name}" ({", ".join(col_names)}) VALUES ({placeholders})'
                tuples = [tuple(self._sqlite_val(r.get(c)) for c in col_names) for r in rows]
                try:
                    self.conn.executemany(ins_sql, tuples)
                except sqlite3.Error as exc:
                    warnings.append(f"SQLite insert warning for {tbl.name}: {exc}")
        self.conn.commit()
        return warnings

    def replay_queries(self, queries: list[str]) -> SQLiteShadowResult:
        """Transpile and execute a sequence of SQL queries on SQLite shadow DB."""
        res = SQLiteShadowResult()
        for sql in queries:
            res.executed_queries += 1
            try:
                tr = transpile_sql(sql, self.source_dialect, Dialect.SQLITE, pretty=False)
                for part in [p.strip() for p in tr.sql.split(";") if p.strip()]:
                    self.conn.execute(part)
                self.conn.commit()
            except Exception as exc:
                res.failed_queries += 1
                res.errors.append(f"{exc} (SQL: {sql[:70]})")
                self.conn.rollback()

        cursor = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
        for row in cursor.fetchall():
            tname = row["name"]
            cnt = self.conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
            res.table_row_counts[tname] = int(cnt)
        return res

    @staticmethod
    def _sqlite_val(val: Any) -> Any:
        if isinstance(val, decimal.Decimal):
            return float(val)
        if isinstance(val, (dict, list)):
            return json.dumps(val, separators=(",", ":"))
        return val
