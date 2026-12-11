"""Controlled chaos and out-of-band schema drift injector for testing guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from driftguard.core.catalog import (
    ColumnDef,
    DatabaseCatalog,
    IndexColumn,
    IndexDef,
)
from driftguard.core.types import parse_type_spec
from driftguard.synth.prng import DeterministicRNG


@dataclass(slots=True)
class DriftInjectionRecord:
    """Audit record describing one injected drift or chaos fault."""

    fault_kind: str
    table_name: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize DriftInjectionRecord."""
        return {
            "fault_kind": self.fault_kind,
            "table_name": self.table_name,
            "description": self.description,
        }


@dataclass(slots=True)
class ChaosFaultResult:
    """Outcome of applying chaos/drift mutations onto a catalog or dataset."""

    mutated_catalog: DatabaseCatalog
    mutated_rows: dict[str, list[dict[str, Any]]]
    records: list[DriftInjectionRecord] = field(default_factory=list)


class DriftChaosInjector:
    """Injects realistic production drift and dirty-row anomalies for simulator verification."""

    def __init__(self, seed: int = 101) -> None:
        self.rng = DeterministicRNG(seed)

    def inject_manual_hotfix_drift(self, catalog: DatabaseCatalog) -> tuple[DatabaseCatalog, list[DriftInjectionRecord]]:
        """Simulate out-of-band manual prod hotfixes (rogue index + undocumented column)."""
        drifted = catalog.clone()
        records: list[DriftInjectionRecord] = []
        tables = drifted.list_tables()
        if not tables:
            return drifted, records

        t0 = tables[0]
        hotfix_col = "manual_hotfix_flag"
        if t0.get_column(hotfix_col) is None:
            t0.columns.append(
                ColumnDef(
                    name=hotfix_col,
                    data_type=parse_type_spec("BOOLEAN", drifted.dialect),
                    nullable=True,
                    default_expr="FALSE",
                    position=len(t0.columns),
                )
            )
            records.append(
                DriftInjectionRecord(
                    fault_kind="rogue_column_added",
                    table_name=t0.name,
                    description=f"Injected unmigrated manual column '{hotfix_col}' on '{t0.name}'.",
                )
            )

        idx_name = f"idx_hotfix_{t0.name}_0"
        if t0.get_index(idx_name) is None and len(t0.columns) > 1:
            target_col = t0.columns[1].name
            t0.indexes.append(
                IndexDef(
                    name=idx_name,
                    table_name=t0.name,
                    columns=(IndexColumn(expr=target_col),),
                )
            )
            records.append(
                DriftInjectionRecord(
                    fault_kind="rogue_index_added",
                    table_name=t0.name,
                    description=f"Injected manual hotfix index '{idx_name}' on '{t0.name}.{target_col}'.",
                )
            )
        return drifted, records

    def inject_dirty_data_anomalies(
        self,
        catalog: DatabaseCatalog,
        rows_by_table: dict[str, list[dict[str, Any]]],
    ) -> ChaosFaultResult:
        """Inject dirty legacy data (over-length strings, NULLs, fractional precision) into existing rows."""
        import copy

        mutated = copy.deepcopy(rows_by_table)
        records: list[DriftInjectionRecord] = []

        for tbl in catalog.list_tables():
            t_rows = mutated.get(tbl.name, [])
            if not t_rows:
                continue
            target_row = t_rows[self.rng.randint(0, len(t_rows) - 1)]
            for col in tbl.columns:
                if col.nullable and col.name not in tbl.primary_key_columns():
                    target_row[col.name] = None
                    records.append(
                        DriftInjectionRecord(
                            fault_kind="injected_null",
                            table_name=tbl.name,
                            description=f"Injected NULL in nullable '{tbl.name}.{col.name}' to test SET NOT NULL guards.",
                        )
                    )
                    break
        return ChaosFaultResult(mutated_catalog=catalog.clone(), mutated_rows=mutated, records=records)
