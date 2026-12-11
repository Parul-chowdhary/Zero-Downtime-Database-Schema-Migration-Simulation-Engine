"""Synthetic OLTP/OLAP SQL workload trace generator for shadow-database replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import DatabaseCatalog, TableDef
from driftguard.core.config import SyntheticConfig
from driftguard.core.types import Dialect, TypeCategory
from driftguard.sql.dialects import quote_identifier
from driftguard.synth.dataset_builder import SyntheticDataset, _sql_literal
from driftguard.synth.generators import ColumnValueSynthesizer
from driftguard.synth.prng import DeterministicRNG


@dataclass(slots=True)
class WorkloadQuery:
    """Single SQL query or DML operation in a replay workload trace."""

    seq_id: int
    kind: str  # SELECT_POINT | SELECT_RANGE | SELECT_JOIN | SELECT_AGG | INSERT | UPDATE | DELETE
    sql: str
    target_table: str
    app_version: str = "v1"  # v1 | v2
    expected_write: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize WorkloadQuery."""
        return {
            "seq_id": self.seq_id,
            "kind": self.kind,
            "sql": self.sql,
            "target_table": self.target_table,
            "app_version": self.app_version,
            "expected_write": self.expected_write,
        }


@dataclass(slots=True)
class WorkloadTrace:
    """Ordered workload stream ready for shadow-database replay."""

    dialect: Dialect
    seed: int
    queries: list[WorkloadQuery] = field(default_factory=list)

    @property
    def read_queries(self) -> list[WorkloadQuery]:
        """Return read-only SELECT queries."""
        return [q for q in self.queries if not q.expected_write]

    @property
    def write_queries(self) -> list[WorkloadQuery]:
        """Return mutating DML queries."""
        return [q for q in self.queries if q.expected_write]

    def to_sql_list(self) -> list[str]:
        """Return raw SQL strings in sequence order."""
        return [q.sql for q in self.queries]

    def to_dict(self) -> dict[str, Any]:
        """Serialize WorkloadTrace summary."""
        return {
            "dialect": self.dialect.value,
            "seed": self.seed,
            "total_queries": len(self.queries),
            "read_count": len(self.read_queries),
            "write_count": len(self.write_queries),
            "queries": [q.to_dict() for q in self.queries],
        }


class WorkloadGenerator:
    """Synthesizes weighted OLTP/OLAP read/write traces from catalog & dataset samples."""

    def __init__(self, config: SyntheticConfig | None = None) -> None:
        self.cfg = config or SyntheticConfig()

    def generate(
        self,
        catalog: DatabaseCatalog,
        dataset: SyntheticDataset | None = None,
        *,
        num_queries: int | None = None,
        app_version: str = "v1",
    ) -> WorkloadTrace:
        """Generate a realistic workload mixing point lookups, joins, aggregations, inserts, updates, deletes."""
        rng = DeterministicRNG(self.cfg.seed + 1009)
        synth = ColumnValueSynthesizer(rng, null_probability=0.02, adversarial_rate=0.08)
        count = num_queries if num_queries is not None else self.cfg.workload_queries
        tables = catalog.list_tables()
        if not tables:
            return WorkloadTrace(dialect=catalog.dialect, seed=self.cfg.seed, queries=[])

        read_ratio = self.cfg.read_write_ratio
        queries: list[WorkloadQuery] = []
        seq = 0
        next_pk_offset = 1_000_000

        for i in range(count):
            tbl = tables[rng.zipf_index(len(tables), skew=0.7)]
            rows = dataset.tables.get(tbl.name, []) if dataset else []
            is_read = rng.rand_bool(read_ratio)

            if is_read:
                qkind = rng.weighted_choice(
                    ["SELECT_POINT", "SELECT_RANGE", "SELECT_JOIN", "SELECT_AGG"],
                    [0.45, 0.25, 0.20, 0.10],
                )
                sql = self._build_read_query(catalog, tbl, rows, qkind, rng)
                queries.append(
                    WorkloadQuery(seq_id=seq, kind=qkind, sql=sql, target_table=tbl.name, app_version=app_version, expected_write=False)
                )
            else:
                qkind = rng.weighted_choice(["INSERT", "UPDATE", "DELETE"], [0.40, 0.45, 0.15])
                next_pk_offset += 1
                sql = self._build_write_query(catalog, tbl, rows, qkind, next_pk_offset, dataset, rng, synth)
                queries.append(
                    WorkloadQuery(seq_id=seq, kind=qkind, sql=sql, target_table=tbl.name, app_version=app_version, expected_write=True)
                )
            seq += 1

        return WorkloadTrace(dialect=catalog.dialect, seed=self.cfg.seed, queries=queries)

    def _build_read_query(
        self,
        catalog: DatabaseCatalog,
        tbl: TableDef,
        rows: list[dict[str, Any]],
        qkind: str,
        rng: DeterministicRNG,
    ) -> str:
        d = catalog.dialect
        q = lambda s: quote_identifier(s, d)
        cols = [c.name for c in tbl.columns]
        proj = ", ".join(q(c) for c in cols[: min(4, len(cols))]) or "*"
        pk_cols = tbl.primary_key_columns()
        pk_col = pk_cols[0] if pk_cols else (cols[0] if cols else "id")

        sample_row = rows[rng.zipf_index(len(rows), skew=self.cfg.zipf_skew)] if rows else {}

        if qkind == "SELECT_POINT":
            val = sample_row.get(pk_col, 1)
            return f"SELECT {proj} FROM {q(tbl.name)} WHERE {q(pk_col)} = {_sql_literal(val)};"

        if qkind == "SELECT_RANGE":
            filter_col = self._pick_filter_col(tbl)
            val = sample_row.get(filter_col.name, 10)
            if filter_col.data_type.category in {TypeCategory.INTEGER, TypeCategory.DECIMAL, TypeCategory.FLOAT}:
                return f"SELECT {proj} FROM {q(tbl.name)} WHERE {q(filter_col.name)} >= {_sql_literal(val)} ORDER BY {q(pk_col)} DESC LIMIT 20;"
            return f"SELECT {proj} FROM {q(tbl.name)} WHERE {q(filter_col.name)} = {_sql_literal(val)} LIMIT 20;"

        if qkind == "SELECT_JOIN":
            fks = tbl.foreign_keys()
            if fks and fks[0].ref_table:
                fk = fks[0]
                parent = catalog.get_table(fk.ref_table, fk.ref_schema)
                if parent:
                    p_col = (fk.ref_columns[0] if fk.ref_columns else (parent.primary_key_columns()[0] if parent.primary_key_columns() else parent.columns[0].name))
                    c_col = fk.columns[0]
                    p_proj_col = parent.columns[1].name if len(parent.columns) > 1 else parent.columns[0].name
                    return (
                        f"SELECT c.{q(pk_col)}, p.{q(p_proj_col)} "
                        f"FROM {q(tbl.name)} c INNER JOIN {q(parent.name)} p ON c.{q(c_col)} = p.{q(p_col)} "
                        f"LIMIT 25;"
                    )
            return f"SELECT {proj} FROM {q(tbl.name)} LIMIT 25;"

        # SELECT_AGG
        grp_col = self._pick_group_col(tbl)
        num_col = next(
            (c for c in tbl.columns if c.data_type.category in {TypeCategory.INTEGER, TypeCategory.DECIMAL, TypeCategory.FLOAT} and c.name != pk_col),
            None,
        )
        agg_expr = f"SUM({q(num_col.name)})" if num_col else "COUNT(*)"
        if grp_col:
            return f"SELECT {q(grp_col.name)}, COUNT(*) AS cnt, {agg_expr} AS metric FROM {q(tbl.name)} GROUP BY {q(grp_col.name)} LIMIT 20;"
        return f"SELECT COUNT(*) AS cnt FROM {q(tbl.name)};"

    def _build_write_query(
        self,
        catalog: DatabaseCatalog,
        tbl: TableDef,
        rows: list[dict[str, Any]],
        qkind: str,
        pk_offset: int,
        dataset: SyntheticDataset | None,
        rng: DeterministicRNG,
        synth: ColumnValueSynthesizer,
    ) -> str:
        d = catalog.dialect
        q = lambda s: quote_identifier(s, d)
        pk_cols = tbl.primary_key_columns()
        pk_col = pk_cols[0] if pk_cols else tbl.columns[0].name
        sample_row = rows[rng.zipf_index(len(rows), skew=self.cfg.zipf_skew)] if rows else {}

        if qkind == "INSERT":
            insert_cols = [c for c in tbl.columns if not c.generated_expr]
            vals: list[str] = []
            col_names: list[str] = []
            for col in insert_cols:
                col_names.append(col.name)
                if col.name in pk_cols and col.data_type.category == TypeCategory.INTEGER:
                    vals.append(str(pk_offset))
                elif any(col.name in fk.columns for fk in tbl.foreign_keys()):
                    fk = next(f for f in tbl.foreign_keys() if col.name in f.columns)
                    p_rows = dataset.tables.get(fk.ref_table or "", []) if dataset else []
                    if p_rows:
                        pr = p_rows[rng.zipf_index(len(p_rows), skew=self.cfg.zipf_skew)]
                        rc = fk.ref_columns[fk.columns.index(col.name)] if fk.ref_columns else col.name
                        vals.append(_sql_literal(pr.get(rc)))
                    else:
                        vals.append(_sql_literal(sample_row.get(col.name, 1)))
                else:
                    v = synth.generate_value(tbl, col, pk_offset, force_non_null=not col.nullable, allow_adversarial=False)
                    vals.append(_sql_literal(v))
            return f"INSERT INTO {q(tbl.name)} ({', '.join(q(c) for c in col_names)}) VALUES ({', '.join(vals)});"

        if qkind == "UPDATE":
            target_pk = sample_row.get(pk_col, 1)
            upd_col = next(
                (c for c in tbl.columns if c.name not in pk_cols and not c.generated_expr),
                tbl.columns[-1],
            )
            new_val = synth.generate_value(tbl, upd_col, pk_offset, force_non_null=not upd_col.nullable, allow_adversarial=False)
            return f"UPDATE {q(tbl.name)} SET {q(upd_col.name)} = {_sql_literal(new_val)} WHERE {q(pk_col)} = {_sql_literal(target_pk)};"

        # DELETE only on tables without referencing FKs or using high non-existent/leaf PK
        refs = catalog.referencing_foreign_keys(tbl.name)
        if refs:
            return f"DELETE FROM {q(tbl.name)} WHERE {q(pk_col)} = {_sql_literal(pk_offset + 900_000)};"
        target_pk = sample_row.get(pk_col, pk_offset)
        return f"DELETE FROM {q(tbl.name)} WHERE {q(pk_col)} = {_sql_literal(target_pk)};"

    @staticmethod
    def _pick_filter_col(tbl: TableDef):
        for idx in tbl.indexes:
            if idx.columns:
                c = tbl.get_column(idx.columns[0].expr)
                if c:
                    return c
        return tbl.columns[min(1, len(tbl.columns) - 1)]

    @staticmethod
    def _pick_group_col(tbl: TableDef):
        for c in tbl.columns:
            if c.data_type.category in {TypeCategory.ENUM, TypeCategory.BOOLEAN, TypeCategory.STRING}:
                if c.name.lower() not in {x.lower() for x in tbl.primary_key_columns()}:
                    return c
        return None
