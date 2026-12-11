"""Schema drift detection, data-loss analysis, rolling compat checks, and Expand-and-Contract synthesis."""

from driftguard.drift.compat import CompatViolation, RollingCompatReport, RollingCompatibilityAnalyzer
from driftguard.drift.data_loss import DataLossAnalyzer, DataLossFinding, DataLossReport
from driftguard.drift.expand_contract import ExpandContractPhase, ExpandContractPlan, ExpandContractSynthesizer
from driftguard.drift.history import LedgerAuditResult, LedgerRevision, MigrationLedger, compute_migration_checksum
from driftguard.drift.schema_diff import DiffKind, SchemaDiffEngine, SchemaDiffEntry, SchemaDiffReport, detect_schema_drift

__all__ = [
    "CompatViolation",
    "DataLossAnalyzer",
    "DataLossFinding",
    "DataLossReport",
    "DiffKind",
    "ExpandContractPhase",
    "ExpandContractPlan",
    "ExpandContractSynthesizer",
    "LedgerAuditResult",
    "LedgerRevision",
    "MigrationLedger",
    "RollingCompatReport",
    "RollingCompatibilityAnalyzer",
    "SchemaDiffEngine",
    "SchemaDiffEntry",
    "SchemaDiffReport",
    "compute_migration_checksum",
    "detect_schema_drift",
]
