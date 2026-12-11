"""Structured exceptions, source locations, and diagnostic reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    """Severity classification for diagnostics, risks, and simulation findings."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    FATAL = "fatal"

    @property
    def rank(self) -> int:
        """Numeric ordering where higher indicates greater severity."""
        return _SEVERITY_ORDER[self]

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank < other.rank


_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
    Severity.FATAL: 5,
}


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """Represents a precise slice in a SQL script or query string."""

    line: int = 1
    column: int = 1
    offset: int = 0
    length: int = 0
    file_name: str = "<input>"
    source_text: str | None = None

    def merge(self, other: SourceSpan) -> SourceSpan:
        """Return a span covering both self and other when from the same input."""
        if self.file_name != other.file_name:
            return self
        start_offset = min(self.offset, other.offset)
        end_offset = max(self.offset + self.length, other.offset + other.length)
        if (self.line, self.column) <= (other.line, other.column):
            start_line, start_col = self.line, self.column
        else:
            start_line, start_col = other.line, other.column
        return SourceSpan(
            line=start_line,
            column=start_col,
            offset=start_offset,
            length=max(0, end_offset - start_offset),
            file_name=self.file_name,
            source_text=self.source_text or other.source_text,
        )

    def format_snippet(self, context_lines: int = 1) -> str:
        """Render a human-readable source excerpt with a caret underline."""
        if not self.source_text:
            return f"{self.file_name}:{self.line}:{self.column}"
        lines = self.source_text.splitlines()
        if self.line < 1 or self.line > len(lines):
            return f"{self.file_name}:{self.line}:{self.column}"
        start = max(1, self.line - context_lines)
        end = min(len(lines), self.line + context_lines)
        width = len(str(end))
        rendered: list[str] = [f"--> {self.file_name}:{self.line}:{self.column}"]
        for idx in range(start, end + 1):
            text = lines[idx - 1]
            rendered.append(f"{idx:>{width}} | {text}")
            if idx == self.line:
                pad = " " * max(0, self.column - 1)
                carets = "^" * max(1, min(self.length or 1, max(1, len(text) - self.column + 2)))
                rendered.append(f"{'':>{width}} | {pad}{carets}")
        return "\n".join(rendered)

    def to_dict(self) -> dict[str, Any]:
        """Serialize location metadata without duplicating full source text."""
        return {
            "file_name": self.file_name,
            "line": self.line,
            "column": self.column,
            "offset": self.offset,
            "length": self.length,
        }


class DriftGuardError(Exception):
    """Base exception for all DriftGuard subsystems."""

    default_code: str = "DG_ERROR"
    default_severity: Severity = Severity.HIGH

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        severity: Severity | None = None,
        span: SourceSpan | None = None,
        hint: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.message = message
        self.code = code or self.default_code
        self.severity = severity or self.default_severity
        self.span = span
        self.hint = hint
        self.context = dict(context) if context else {}
        super().__init__(self.format_message())

    def format_message(self) -> str:
        """Build a detailed diagnostic string including location and hint."""
        parts = [f"[{self.code}] ({self.severity.value}) {self.message}"]
        if self.span is not None:
            parts.append(self.span.format_snippet())
        if self.hint:
            parts.append(f"Hint: {self.hint}")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize exception details for JSON reports or web API responses."""
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "hint": self.hint,
            "span": self.span.to_dict() if self.span else None,
            "context": self.context,
        }


class LexError(DriftGuardError):
    """Raised when the SQL tokenizer encounters malformed input."""

    default_code = "DG_LEX_ERROR"


class ParseError(DriftGuardError):
    """Raised when the SQL parser encounters invalid syntax."""

    default_code = "DG_PARSE_ERROR"


class UnsupportedDialectFeatureError(DriftGuardError):
    """Raised when a SQL construct is unsupported in a target dialect."""

    default_code = "DG_DIALECT_UNSUPPORTED"
    default_severity = Severity.MEDIUM


class SemanticError(DriftGuardError):
    """Raised when SQL references missing tables, columns, or incompatible types."""

    default_code = "DG_SEMANTIC_ERROR"


class CatalogError(DriftGuardError):
    """Raised on invalid schema catalog operations or cyclic dependencies."""

    default_code = "DG_CATALOG_ERROR"


class SchemaDriftError(DriftGuardError):
    """Raised when unexpected schema drift is detected between states."""

    default_code = "DG_SCHEMA_DRIFT"
    default_severity = Severity.CRITICAL


class DataLossRiskError(DriftGuardError):
    """Raised when a migration risks destructive or silent data loss."""

    default_code = "DG_DATA_LOSS_RISK"
    default_severity = Severity.CRITICAL


class CompatibilityBreakError(DriftGuardError):
    """Raised when N-1 or N+1 rolling deployment compatibility fails."""

    default_code = "DG_COMPAT_BREAK"
    default_severity = Severity.HIGH


class LockContentionError(DriftGuardError):
    """Raised when DDL lock acquisition exceeds configured downtime budget."""

    default_code = "DG_LOCK_CONTENTION"
    default_severity = Severity.HIGH


class PlanningError(DriftGuardError):
    """Raised when logical/physical query planning cannot construct a valid plan."""

    default_code = "DG_PLAN_ERROR"


class SyntheticGenError(DriftGuardError):
    """Raised when synthetic data generation cannot satisfy schema constraints."""

    default_code = "DG_SYNTH_ERROR"


class ConstraintViolationError(DriftGuardError):
    """Raised by the shadow execution engine when a row violates schema constraints."""

    default_code = "DG_CONSTRAINT_VIOLATION"
    default_severity = Severity.HIGH


class ReplayError(DriftGuardError):
    """Raised when shadow-database replay fails or detects fatal divergence."""

    default_code = "DG_REPLAY_ERROR"
    default_severity = Severity.CRITICAL


class TransactionAbortedError(DriftGuardError):
    """Raised when a simulated transaction aborts or deadlocks."""

    default_code = "DG_TX_ABORTED"
    default_severity = Severity.MEDIUM


@dataclass(slots=True)
class Diagnostic:
    """Non-fatal or fatal diagnostic record emitted during analysis or simulation."""

    code: str
    category: str
    severity: Severity
    message: str
    object_name: str | None = None
    span: SourceSpan | None = None
    remediation: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic to JSON-friendly dictionary."""
        return {
            "code": self.code,
            "category": self.category,
            "severity": self.severity.value,
            "message": self.message,
            "object_name": self.object_name,
            "span": self.span.to_dict() if self.span else None,
            "remediation": self.remediation,
            "metadata": self.metadata,
        }


class DiagnosticCollector:
    """Collects, filters, and summarizes diagnostics across pipeline stages."""

    def __init__(self) -> None:
        self._items: list[Diagnostic] = []

    def add(
        self,
        code: str,
        category: str,
        severity: Severity,
        message: str,
        *,
        object_name: str | None = None,
        span: SourceSpan | None = None,
        remediation: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Diagnostic:
        """Append a new diagnostic and return it."""
        diag = Diagnostic(
            code=code,
            category=category,
            severity=severity,
            message=message,
            object_name=object_name,
            span=span,
            remediation=remediation,
            metadata=dict(metadata) if metadata else {},
        )
        self._items.append(diag)
        return diag

    def extend(self, diagnostics: list[Diagnostic]) -> None:
        """Add multiple existing diagnostics."""
        self._items.extend(diagnostics)

    @property
    def items(self) -> list[Diagnostic]:
        """Return a shallow copy of collected diagnostics."""
        return list(self._items)

    def by_severity(self, min_severity: Severity = Severity.INFO) -> list[Diagnostic]:
        """Filter diagnostics at or above the specified minimum severity."""
        return [d for d in self._items if d.severity.rank >= min_severity.rank]

    def has_blocking(self, threshold: Severity = Severity.HIGH) -> bool:
        """Return True if any diagnostic meets or exceeds the blocking threshold."""
        return any(d.severity.rank >= threshold.rank for d in self._items)

    def max_severity(self) -> Severity:
        """Return the highest severity seen, or INFO when empty."""
        if not self._items:
            return Severity.INFO
        return max((d.severity for d in self._items), key=lambda s: s.rank)

    def counts_by_severity(self) -> dict[str, int]:
        """Count diagnostics grouped by severity level."""
        counts: dict[str, int] = {sev.value: 0 for sev in Severity}
        for item in self._items:
            counts[item.severity.value] += 1
        return counts

    def to_list(self) -> list[dict[str, Any]]:
        """Serialize all diagnostics."""
        return [d.to_dict() for d in self._items]
