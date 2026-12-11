"""Structural schema diffing, rename heuristic matching, and schema drift detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from driftguard.core.catalog import (
    ColumnDef,
    ConstraintDef,
    DatabaseCatalog,
    IndexDef,
    TableDef,
)
from driftguard.core.errors import Severity
from driftguard.core.types import evaluate_type_transition


class DiffKind(StrEnum):
    """Granular structural schema difference classification."""

    TABLE_ADDED = "table_added"
    TABLE_DROPPED = "table_dropped"
    TABLE_RENAMED_SUSPECTED = "table_renamed_suspected"
    COLUMN_ADDED = "column_added"
    COLUMN_DROPPED = "column_dropped"
    COLUMN_RENAMED_SUSPECTED = "column_renamed_suspected"
    COLUMN_RETYPED = "column_retyped"
    COLUMN_NULLABILITY_CHANGED = "column_nullability_changed"
    COLUMN_DEFAULT_CHANGED = "column_default_changed"
    CONSTRAINT_ADDED = "constraint_added"
    CONSTRAINT_DROPPED = "constraint_dropped"
    CONSTRAINT_MODIFIED = "constraint_modified"
    INDEX_ADDED = "index_added"
    INDEX_DROPPED = "index_dropped"
    INDEX_MODIFIED = "index_modified"
    VIEW_ADDED = "view_added"
    VIEW_DROPPED = "view_dropped"
    VIEW_MODIFIED = "view_modified"
    TRIGGER_ADDED = "trigger_added"
    TRIGGER_DROPPED = "trigger_dropped"
    ENUM_ADDED = "enum_added"
    ENUM_DROPPED = "enum_dropped"
    ENUM_MODIFIED = "enum_modified"


@dataclass(slots=True)
class SchemaDiffEntry:
    """Single detected schema difference or drift item."""

    kind: DiffKind
    object_name: str
    severity: Severity
    description: str
    table_name: str | None = None
    before: Any = None
    after: Any = None
    data_loss_risk: bool = False
    breaking_compat: bool = False
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize diff entry to JSON dictionary."""
        return {
            "kind": self.kind.value,
            "object_name": self.object_name,
            "table_name": self.table_name,
            "severity": self.severity.value,
            "description": self.description,
            "before": self.before,
            "after": self.after,
            "data_loss_risk": self.data_loss_risk,
            "breaking_compat": self.breaking_compat,
            "remediation": self.remediation,
        }


@dataclass(slots=True)
class SchemaDiffReport:
    """Complete structural diff or drift comparison between two DatabaseCatalog states."""

    source_name: str
    target_name: str
    source_fingerprint: str
    target_fingerprint: str
    entries: list[SchemaDiffEntry] = field(default_factory=list)
    is_drift_check: bool = False

    @property
    def has_changes(self) -> bool:
        """Return True if any structural difference was detected."""
        return len(self.entries) > 0

    @property
    def has_data_loss_risk(self) -> bool:
        """Return True if any difference introduces data-loss risk."""
        return any(e.data_loss_risk for e in self.entries)

    @property
    def has_breaking_changes(self) -> bool:
        """Return True if any difference breaks backward compatibility."""
        return any(e.breaking_compat for e in self.entries)

    def counts_by_severity(self) -> dict[str, int]:
        """Count diff entries grouped by severity."""
        counts: dict[str, int] = {s.value: 0 for s in Severity}
        for e in self.entries:
            counts[e.severity.value] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        """Serialize full diff report."""
        return {
            "source_name": self.source_name,
            "target_name": self.target_name,
            "source_fingerprint": self.source_fingerprint,
            "target_fingerprint": self.target_fingerprint,
            "fingerprints_match": self.source_fingerprint == self.target_fingerprint,
            "is_drift_check": self.is_drift_check,
            "has_changes": self.has_changes,
            "has_data_loss_risk": self.has_data_loss_risk,
            "has_breaking_changes": self.has_breaking_changes,
            "counts_by_severity": self.counts_by_severity(),
            "entries": [e.to_dict() for e in self.entries],
        }

    def format_markdown(self) -> str:
        """Render a concise Markdown summary of schema differences or drift."""
        title = "Schema Drift Report" if self.is_drift_check else "Schema Diff Report"
        lines = [
            f"## {title}: `{self.source_name}` -> `{self.target_name}`",
            f"- Source Fingerprint: `{self.source_fingerprint[:12]}`",
            f"- Target Fingerprint: `{self.target_fingerprint[:12]}`",
            f"- Total Changes: {len(self.entries)}",
            "",
        ]
        if not self.entries:
            lines.append("No structural differences detected.")
            return "\n".join(lines)
        lines.append("| Severity | Kind | Object | Description |")
        lines.append("|---|---|---|---|")
        for e in self.entries:
            lines.append(f"| `{e.severity.value}` | `{e.kind.value}` | `{e.object_name}` | {e.description} |")
        return "\n".join(lines)


class SchemaDiffEngine:
    """Computes normalized structural diffs and detects out-of-band schema drift."""

    def diff(
        self,
        source: DatabaseCatalog,
        target: DatabaseCatalog,
        *,
        is_drift_check: bool = False,
    ) -> SchemaDiffReport:
        """Compare source catalog to target catalog and classify all deltas."""
        entries: list[SchemaDiffEntry] = []
        src_tables = {t.name.lower(): t for t in source.tables.values()}
        dst_tables = {t.name.lower(): t for t in target.tables.values()}

        dropped_keys = sorted(set(src_tables) - set(dst_tables))
        added_keys = sorted(set(dst_tables) - set(src_tables))
        common_keys = sorted(set(src_tables) & set(dst_tables))

        # Heuristic table rename matching when tables share >= 60% of columns
        matched_renames: dict[str, str] = {}
        used_added: set[str] = set()
        for dk in dropped_keys:
            best_ak = None
            best_score = 0.0
            src_cols = {c.name.lower() for c in src_tables[dk].columns}
            for ak in added_keys:
                if ak in used_added:
                    continue
                dst_cols = {c.name.lower() for c in dst_tables[ak].columns}
                union = len(src_cols | dst_cols)
                if union == 0:
                    continue
                jaccard = len(src_cols & dst_cols) / union
                if jaccard >= 0.6 and jaccard > best_score:
                    best_score = jaccard
                    best_ak = ak
            if best_ak is not None:
                matched_renames[dk] = best_ak
                used_added.add(best_ak)
                entries.append(
                    SchemaDiffEntry(
                        kind=DiffKind.TABLE_RENAMED_SUSPECTED,
                        object_name=f"{src_tables[dk].name} -> {dst_tables[best_ak].name}",
                        severity=Severity.HIGH,
                        before=src_tables[dk].name,
                        after=dst_tables[best_ak].name,
                        breaking_compat=True,
                        description=(
                            f"Table '{src_tables[dk].name}' replaced by '{dst_tables[best_ak].name}' "
                            f"(column overlap {best_score:.0%}); verify rename vs drop+create."
                        ),
                        remediation="Use a compatibility VIEW during transition if renaming a live table.",
                    )
                )

        for dk in dropped_keys:
            if dk in matched_renames:
                continue
            tbl = src_tables[dk]
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.TABLE_DROPPED,
                    object_name=tbl.name,
                    table_name=tbl.name,
                    severity=Severity.CRITICAL,
                    before=tbl.column_names(),
                    data_loss_risk=True,
                    breaking_compat=True,
                    description=f"Table '{tbl.name}' ({len(tbl.columns)} columns) removed in target schema.",
                    remediation="Defer DROP TABLE to Contract phase after draining all readers/writers and archiving rows.",
                )
            )

        for ak in added_keys:
            if ak in used_added:
                continue
            tbl = dst_tables[ak]
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.TABLE_ADDED,
                    object_name=tbl.name,
                    table_name=tbl.name,
                    severity=Severity.INFO,
                    after=tbl.column_names(),
                    description=f"New table '{tbl.name}' ({len(tbl.columns)} columns) added.",
                )
            )

        for ck in common_keys:
            self._diff_table(src_tables[ck], dst_tables[ck], target, entries)

        # Also compare renamed table pairs internally so column changes aren't missed
        for dk, ak in matched_renames.items():
            self._diff_table(src_tables[dk], dst_tables[ak], target, entries)

        self._diff_enums(source, target, entries)
        self._diff_views(source, target, entries)

        return SchemaDiffReport(
            source_name=source.name,
            target_name=target.name,
            source_fingerprint=source.canonical_fingerprint(),
            target_fingerprint=target.canonical_fingerprint(),
            entries=entries,
            is_drift_check=is_drift_check,
        )

    def _diff_table(
        self,
        src: TableDef,
        dst: TableDef,
        target_catalog: DatabaseCatalog,
        entries: list[SchemaDiffEntry],
    ) -> None:
        src_cols = {c.name.lower(): c for c in src.columns}
        dst_cols = {c.name.lower(): c for c in dst.columns}

        dropped = sorted(set(src_cols) - set(dst_cols))
        added = sorted(set(dst_cols) - set(src_cols))
        common = sorted(set(src_cols) & set(dst_cols))

        # Heuristic column rename matching (same type category & position/name similarity)
        renamed_pairs: dict[str, str] = {}
        used_add: set[str] = set()
        for dc in dropped:
            sc = src_cols[dc]
            best_ac = None
            best_score = 0.0
            for ac in added:
                if ac in used_add:
                    continue
                tc = dst_cols[ac]
                score = self._column_similarity(sc, tc)
                if score >= 0.72 and score > best_score:
                    best_score = score
                    best_ac = ac
            if best_ac is not None:
                renamed_pairs[dc] = best_ac
                used_add.add(best_ac)
                entries.append(
                    SchemaDiffEntry(
                        kind=DiffKind.COLUMN_RENAMED_SUSPECTED,
                        object_name=f"{src.name}.{sc.name} -> {dst_cols[best_ac].name}",
                        table_name=src.name,
                        severity=Severity.HIGH,
                        before=sc.name,
                        after=dst_cols[best_ac].name,
                        breaking_compat=True,
                        description=(
                            f"Suspected column rename '{sc.name}' -> '{dst_cols[best_ac].name}' on '{src.name}' "
                            f"(similarity {best_score:.0%})."
                        ),
                        remediation="Use Expand-and-Contract dual-write column + sync trigger instead of direct rename.",
                    )
                )

        for dc in dropped:
            if dc in renamed_pairs:
                continue
            sc = src_cols[dc]
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.COLUMN_DROPPED,
                    object_name=f"{src.name}.{sc.name}",
                    table_name=src.name,
                    severity=Severity.CRITICAL,
                    before=sc.data_type.canonical_sql(),
                    data_loss_risk=True,
                    breaking_compat=True,
                    description=f"Column '{src.name}.{sc.name}' ({sc.data_type.canonical_sql()}) dropped.",
                    remediation="Defer DROP COLUMN until application code no longer selects or inserts this column.",
                )
            )

        for ac in added:
            if ac in used_add:
                continue
            tc = dst_cols[ac]
            is_breaking = (not tc.nullable) and (tc.default_expr is None) and (not tc.identity) and (not tc.auto_increment)
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.COLUMN_ADDED,
                    object_name=f"{dst.name}.{tc.name}",
                    table_name=dst.name,
                    severity=Severity.HIGH if is_breaking else Severity.INFO,
                    after=tc.data_type.canonical_sql(),
                    breaking_compat=is_breaking,
                    description=(
                        f"Added NOT NULL column '{dst.name}.{tc.name}' without DEFAULT (breaks v1 inserts)."
                        if is_breaking
                        else f"Added column '{dst.name}.{tc.name}' ({tc.data_type.canonical_sql()})."
                    ),
                    remediation="Add column as NULLable or supply a constant DEFAULT." if is_breaking else None,
                )
            )

        for cc in common:
            self._diff_column(src.name, src_cols[cc], dst_cols[cc], target_catalog, entries)

        for dc, ac in renamed_pairs.items():
            self._diff_column(src.name, src_cols[dc], dst_cols[ac], target_catalog, entries)

        self._diff_constraints(src, dst, entries)
        self._diff_indexes(src, dst, entries)
        self._diff_triggers(src, dst, entries)

    def _diff_column(
        self,
        table_name: str,
        sc: ColumnDef,
        tc: ColumnDef,
        target_catalog: DatabaseCatalog,
        entries: list[SchemaDiffEntry],
    ) -> None:
        compat = evaluate_type_transition(sc.data_type, tc.data_type, target_catalog.dialect)
        if compat.safety.value != "identical":
            sev = (
                Severity.CRITICAL
                if compat.data_loss_risk
                else (Severity.MEDIUM if compat.requires_table_rewrite else Severity.LOW)
            )
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.COLUMN_RETYPED,
                    object_name=f"{table_name}.{sc.name}",
                    table_name=table_name,
                    severity=sev,
                    before=sc.data_type.canonical_sql(),
                    after=tc.data_type.canonical_sql(),
                    data_loss_risk=compat.data_loss_risk,
                    breaking_compat=compat.data_loss_risk,
                    description=f"Type change on '{table_name}.{sc.name}': {compat.summary}",
                    remediation=(
                        "Backfill into a shadow column and verify zero truncation/overflow before switching."
                        if compat.data_loss_risk
                        else None
                    ),
                )
            )

        if sc.nullable != tc.nullable:
            tightened = sc.nullable and not tc.nullable
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.COLUMN_NULLABILITY_CHANGED,
                    object_name=f"{table_name}.{sc.name}",
                    table_name=table_name,
                    severity=Severity.HIGH if tightened else Severity.INFO,
                    before="NULL" if sc.nullable else "NOT NULL",
                    after="NULL" if tc.nullable else "NOT NULL",
                    breaking_compat=tightened,
                    description=(
                        f"Column '{table_name}.{sc.name}' tightened NULL -> NOT NULL."
                        if tightened
                        else f"Column '{table_name}.{sc.name}' relaxed NOT NULL -> NULL."
                    ),
                    remediation="Validate via CHECK (...) NOT VALID + backfill before enforcing NOT NULL." if tightened else None,
                )
            )

        if (sc.default_expr or "") != (tc.default_expr or ""):
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.COLUMN_DEFAULT_CHANGED,
                    object_name=f"{table_name}.{sc.name}",
                    table_name=table_name,
                    severity=Severity.LOW,
                    before=sc.default_expr,
                    after=tc.default_expr,
                    description=f"Default changed on '{table_name}.{sc.name}': {sc.default_expr!r} -> {tc.default_expr!r}.",
                )
            )

    def _diff_constraints(self, src: TableDef, dst: TableDef, entries: list[SchemaDiffEntry]) -> None:
        def _sig(c: ConstraintDef) -> str:
            return f"{c.kind.value}:{','.join(x.lower() for x in c.columns)}:{c.ref_table or ''}:{c.check_expr or ''}"

        src_map = {_sig(c): c for c in src.constraints}
        dst_map = {_sig(c): c for c in dst.constraints}
        for k in sorted(set(src_map) - set(dst_map)):
            c = src_map[k]
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.CONSTRAINT_DROPPED,
                    object_name=f"{src.name}.{c.name}",
                    table_name=src.name,
                    severity=Severity.MEDIUM,
                    before=c.kind.value,
                    description=f"Dropped constraint '{c.name}' ({c.kind.value}) on '{src.name}'.",
                )
            )
        for k in sorted(set(dst_map) - set(src_map)):
            c = dst_map[k]
            sev = Severity.MEDIUM if not c.validated else Severity.HIGH
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.CONSTRAINT_ADDED,
                    object_name=f"{dst.name}.{c.name}",
                    table_name=dst.name,
                    severity=sev,
                    after=c.kind.value,
                    breaking_compat=c.validated,
                    description=f"Added constraint '{c.name}' ({c.kind.value}, validated={c.validated}) on '{dst.name}'.",
                )
            )

    def _diff_indexes(self, src: TableDef, dst: TableDef, entries: list[SchemaDiffEntry]) -> None:
        src_map: dict[str, IndexDef] = {i.name.lower(): i for i in src.indexes}
        dst_map: dict[str, IndexDef] = {i.name.lower(): i for i in dst.indexes}
        for k in sorted(set(src_map) - set(dst_map)):
            idx = src_map[k]
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.INDEX_DROPPED,
                    object_name=f"{src.name}.{idx.name}",
                    table_name=src.name,
                    severity=Severity.HIGH if idx.unique else Severity.MEDIUM,
                    before=list(idx.column_names()),
                    description=f"Index '{idx.name}' on '{src.name}' ({', '.join(idx.column_names())}) dropped (risk of query plan regression).",
                )
            )
        for k in sorted(set(dst_map) - set(src_map)):
            idx = dst_map[k]
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.INDEX_ADDED,
                    object_name=f"{dst.name}.{idx.name}",
                    table_name=dst.name,
                    severity=Severity.INFO,
                    after=list(idx.column_names()),
                    description=f"Index '{idx.name}' added on '{dst.name}' ({', '.join(idx.column_names())}).",
                )
            )
        for k in sorted(set(src_map) & set(dst_map)):
            if src_map[k].canonical_signature() != dst_map[k].canonical_signature():
                entries.append(
                    SchemaDiffEntry(
                        kind=DiffKind.INDEX_MODIFIED,
                        object_name=f"{dst.name}.{dst_map[k].name}",
                        table_name=dst.name,
                        severity=Severity.MEDIUM,
                        before=src_map[k].canonical_signature(),
                        after=dst_map[k].canonical_signature(),
                        description=f"Index '{dst_map[k].name}' definition drifted on '{dst.name}'.",
                    )
                )

    def _diff_triggers(self, src: TableDef, dst: TableDef, entries: list[SchemaDiffEntry]) -> None:
        src_t = {t.name.lower(): t for t in src.triggers}
        dst_t = {t.name.lower(): t for t in dst.triggers}
        for k in sorted(set(src_t) - set(dst_t)):
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.TRIGGER_DROPPED,
                    object_name=f"{src.name}.{src_t[k].name}",
                    table_name=src.name,
                    severity=Severity.MEDIUM,
                    description=f"Trigger '{src_t[k].name}' removed from '{src.name}'.",
                )
            )
        for k in sorted(set(dst_t) - set(src_t)):
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.TRIGGER_ADDED,
                    object_name=f"{dst.name}.{dst_t[k].name}",
                    table_name=dst.name,
                    severity=Severity.INFO,
                    description=f"Trigger '{dst_t[k].name}' added to '{dst.name}'.",
                )
            )

    def _diff_enums(self, src: DatabaseCatalog, dst: DatabaseCatalog, entries: list[SchemaDiffEntry]) -> None:
        src_e = {e.name.lower(): e for e in src.enum_types.values()}
        dst_e = {e.name.lower(): e for e in dst.enum_types.values()}
        for k in sorted(set(src_e) - set(dst_e)):
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.ENUM_DROPPED,
                    object_name=src_e[k].name,
                    severity=Severity.HIGH,
                    data_loss_risk=True,
                    description=f"Enum type '{src_e[k].name}' dropped.",
                )
            )
        for k in sorted(set(dst_e) - set(src_e)):
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.ENUM_ADDED,
                    object_name=dst_e[k].name,
                    severity=Severity.INFO,
                    description=f"Enum type '{dst_e[k].name}' added.",
                )
            )
        for k in sorted(set(src_e) & set(dst_e)):
            if src_e[k].values != dst_e[k].values:
                removed = set(src_e[k].values) - set(dst_e[k].values)
                entries.append(
                    SchemaDiffEntry(
                        kind=DiffKind.ENUM_MODIFIED,
                        object_name=dst_e[k].name,
                        severity=Severity.CRITICAL if removed else Severity.INFO,
                        before=list(src_e[k].values),
                        after=list(dst_e[k].values),
                        data_loss_risk=bool(removed),
                        description=(
                            f"Enum '{dst_e[k].name}' removed values {sorted(removed)}."
                            if removed
                            else f"Enum '{dst_e[k].name}' extended with new values."
                        ),
                    )
                )

    def _diff_views(self, src: DatabaseCatalog, dst: DatabaseCatalog, entries: list[SchemaDiffEntry]) -> None:
        src_v = {v.name.lower(): v for v in src.views.values()}
        dst_v = {v.name.lower(): v for v in dst.views.values()}
        for k in sorted(set(src_v) - set(dst_v)):
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.VIEW_DROPPED,
                    object_name=src_v[k].name,
                    severity=Severity.HIGH,
                    breaking_compat=True,
                    description=f"View '{src_v[k].name}' dropped.",
                )
            )
        for k in sorted(set(dst_v) - set(src_v)):
            entries.append(
                SchemaDiffEntry(
                    kind=DiffKind.VIEW_ADDED,
                    object_name=dst_v[k].name,
                    severity=Severity.INFO,
                    description=f"View '{dst_v[k].name}' added.",
                )
            )
        for k in sorted(set(src_v) & set(dst_v)):
            if src_v[k].query_sql.strip() != dst_v[k].query_sql.strip():
                entries.append(
                    SchemaDiffEntry(
                        kind=DiffKind.VIEW_MODIFIED,
                        object_name=dst_v[k].name,
                        severity=Severity.MEDIUM,
                        before=src_v[k].query_sql,
                        after=dst_v[k].query_sql,
                        description=f"View '{dst_v[k].name}' definition modified.",
                    )
                )

    @staticmethod
    def _column_similarity(a: ColumnDef, b: ColumnDef) -> float:
        score = 0.0
        if a.data_type.category == b.data_type.category:
            score += 0.45
        if a.nullable == b.nullable:
            score += 0.15
        if a.position == b.position:
            score += 0.15
        # Character bigram Dice similarity on column names
        na, nb = a.name.lower(), b.name.lower()
        if na == nb:
            score += 0.25
        elif len(na) >= 2 and len(nb) >= 2:
            ba = {na[i : i + 2] for i in range(len(na) - 1)}
            bb = {nb[i : i + 2] for i in range(len(nb) - 1)}
            dice = (2 * len(ba & bb)) / max(1, len(ba) + len(bb))
            score += 0.25 * dice
        return score


def detect_schema_drift(
    expected_catalog: DatabaseCatalog,
    live_catalog: DatabaseCatalog,
) -> SchemaDiffReport:
    """Detect out-of-band schema drift between expected migrated state and live snapshot."""
    return SchemaDiffEngine().diff(expected_catalog, live_catalog, is_drift_check=True)
