"""Local migration history ledger, checksum tracking, and out-of-band drift auditing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from driftguard.core.catalog import DatabaseCatalog
from driftguard.core.errors import SchemaDriftError
from driftguard.core.types import Dialect
from driftguard.drift.schema_diff import SchemaDiffEngine, SchemaDiffReport
from driftguard.sql.catalog_applier import CatalogApplier, build_catalog_from_sql


def compute_migration_checksum(sql: str) -> str:
    """Compute normalized SHA-256 checksum ignoring insignificant trailing whitespace."""
    normalized = "\n".join(line.rstrip() for line in sql.strip().splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class LedgerRevision:
    """Recorded migration revision in the local DriftGuard migration ledger."""

    revision_id: str
    version_index: int
    description: str
    migration_sql: str
    sql_checksum: str
    catalog_fingerprint: str
    applied_at_utc: str
    catalog_snapshot: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize revision entry."""
        return {
            "revision_id": self.revision_id,
            "version_index": self.version_index,
            "description": self.description,
            "migration_sql": self.migration_sql,
            "sql_checksum": self.sql_checksum,
            "catalog_fingerprint": self.catalog_fingerprint,
            "applied_at_utc": self.applied_at_utc,
            "catalog_snapshot": self.catalog_snapshot,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerRevision:
        """Deserialize revision entry."""
        return cls(
            revision_id=data["revision_id"],
            version_index=int(data["version_index"]),
            description=data.get("description", ""),
            migration_sql=data["migration_sql"],
            sql_checksum=data["sql_checksum"],
            catalog_fingerprint=data["catalog_fingerprint"],
            applied_at_utc=data.get("applied_at_utc", ""),
            catalog_snapshot=data["catalog_snapshot"],
        )


@dataclass(slots=True)
class LedgerAuditResult:
    """Result of auditing migration files & live schema against stored ledger history."""

    checksum_mismatches: list[str] = field(default_factory=list)
    live_drift_report: SchemaDiffReport | None = None
    is_clean: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit result."""
        return {
            "is_clean": self.is_clean,
            "checksum_mismatches": list(self.checksum_mismatches),
            "live_drift_report": self.live_drift_report.to_dict() if self.live_drift_report else None,
        }


class MigrationLedger:
    """Tracks ordered schema revisions, detects edited migration scripts, and audits live drift."""

    def __init__(self, dialect: Dialect = Dialect.POSTGRESQL, name: str = "default") -> None:
        self.dialect = dialect
        self.name = name
        self.revisions: list[LedgerRevision] = []

    def current_catalog(self) -> DatabaseCatalog:
        """Return DatabaseCatalog at the latest recorded revision (or empty catalog)."""
        if not self.revisions:
            return DatabaseCatalog(name=self.name, dialect=self.dialect)
        return DatabaseCatalog.from_dict(self.revisions[-1].catalog_snapshot)

    def apply_revision(
        self,
        revision_id: str,
        migration_sql: str,
        *,
        description: str = "",
        strict_ddl: bool = True,
    ) -> LedgerRevision:
        """Apply a migration script onto the latest catalog and record immutable checksum + snapshot."""
        if any(r.revision_id == revision_id for r in self.revisions):
            raise SchemaDriftError(f"Duplicate revision_id '{revision_id}' in migration ledger")
        cat = self.current_catalog()
        CatalogApplier(cat).apply_sql(migration_sql, strict_ddl=strict_ddl)
        rev = LedgerRevision(
            revision_id=revision_id,
            version_index=len(self.revisions) + 1,
            description=description,
            migration_sql=migration_sql,
            sql_checksum=compute_migration_checksum(migration_sql),
            catalog_fingerprint=cat.canonical_fingerprint(),
            applied_at_utc=datetime.now(timezone.utc).isoformat(),
            catalog_snapshot=cat.to_dict(),
        )
        self.revisions.append(rev)
        return rev

    def verify_scripts(self, scripts_by_revision: dict[str, str]) -> list[str]:
        """Verify previously applied migration files were not altered out-of-band."""
        mismatches: list[str] = []
        for rev in self.revisions:
            if rev.revision_id not in scripts_by_revision:
                mismatches.append(f"Missing previously applied revision '{rev.revision_id}'")
                continue
            actual_hash = compute_migration_checksum(scripts_by_revision[rev.revision_id])
            if actual_hash != rev.sql_checksum:
                mismatches.append(
                    f"Checksum drift on '{rev.revision_id}': expected {rev.sql_checksum[:12]}, got {actual_hash[:12]}"
                )
        return mismatches

    def audit_against_live_sql(
        self,
        live_schema_sql: str,
        *,
        scripts_by_revision: dict[str, str] | None = None,
    ) -> LedgerAuditResult:
        """Compare expected latest catalog against live DDL snapshot and script checksums."""
        checksum_errs = self.verify_scripts(scripts_by_revision) if scripts_by_revision else []
        expected = self.current_catalog()
        live_cat = build_catalog_from_sql(live_schema_sql, self.dialect, name="live")
        drift = SchemaDiffEngine().diff(expected, live_cat, is_drift_check=True)
        clean = (len(checksum_errs) == 0) and (not drift.has_changes)
        return LedgerAuditResult(
            checksum_mismatches=checksum_errs,
            live_drift_report=drift,
            is_clean=clean,
        )

    def save(self, path: str | Path) -> None:
        """Persist migration ledger to a local JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "dialect": self.dialect.value,
            "revisions": [r.to_dict() for r in self.revisions],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MigrationLedger:
        """Load migration ledger from a local JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ledger = cls(dialect=Dialect(data["dialect"]), name=data.get("name", "default"))
        ledger.revisions = [LedgerRevision.from_dict(r) for r in data.get("revisions", [])]
        return ledger
