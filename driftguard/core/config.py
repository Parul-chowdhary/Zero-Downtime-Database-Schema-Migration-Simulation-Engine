"""Engine configuration, safety policy thresholds, and simulation profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from driftguard.core.types import Dialect


class SafetyProfile(StrEnum):
    """Preconfigured policy strictness levels."""

    STRICT = "strict"
    PRODUCTION = "production"
    STAGING = "staging"
    PERMISSIVE = "permissive"


@dataclass(slots=True)
class LockPolicy:
    """Zero-downtime lock duration and rewrite safety limits."""

    max_exclusive_lock_ms: float = 250.0
    max_share_lock_ms: float = 2000.0
    max_rewrite_rows_blocking: int = 50_000
    require_concurrent_index: bool = True
    require_not_valid_constraints: bool = True
    lock_timeout_required_ms: int | None = 2000
    background_qps_threshold: float = 500.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize LockPolicy."""
        return {
            "max_exclusive_lock_ms": self.max_exclusive_lock_ms,
            "max_share_lock_ms": self.max_share_lock_ms,
            "max_rewrite_rows_blocking": self.max_rewrite_rows_blocking,
            "require_concurrent_index": self.require_concurrent_index,
            "require_not_valid_constraints": self.require_not_valid_constraints,
            "lock_timeout_required_ms": self.lock_timeout_required_ms,
            "background_qps_threshold": self.background_qps_threshold,
        }


@dataclass(slots=True)
class DataLossPolicy:
    """Rules controlling acceptance of destructive or lossy schema changes."""

    allow_drop_table: bool = False
    allow_drop_column: bool = False
    allow_truncate: bool = False
    allow_narrowing_cast: bool = False
    allow_encoding_downgrade: bool = False
    allow_timezone_strip: bool = False
    require_default_for_not_null: bool = True
    require_expand_contract_for_breaking: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize DataLossPolicy."""
        return {
            "allow_drop_table": self.allow_drop_table,
            "allow_drop_column": self.allow_drop_column,
            "allow_truncate": self.allow_truncate,
            "allow_narrowing_cast": self.allow_narrowing_cast,
            "allow_encoding_downgrade": self.allow_encoding_downgrade,
            "allow_timezone_strip": self.allow_timezone_strip,
            "require_default_for_not_null": self.require_default_for_not_null,
            "require_expand_contract_for_breaking": self.require_expand_contract_for_breaking,
        }


@dataclass(slots=True)
class PlannerConfig:
    """Cost-model parameters for logical/physical query execution planning."""

    seq_page_cost: float = 1.0
    random_page_cost: float = 4.0
    cpu_tuple_cost: float = 0.01
    cpu_index_tuple_cost: float = 0.005
    cpu_operator_cost: float = 0.0025
    work_mem_kb: int = 4096
    effective_cache_pages: int = 16384
    page_size_bytes: int = 8192
    regression_cost_ratio_warn: float = 2.0
    regression_cost_ratio_critical: float = 5.0
    ssd_iops: int = 5000

    def to_dict(self) -> dict[str, Any]:
        """Serialize PlannerConfig."""
        return {
            "seq_page_cost": self.seq_page_cost,
            "random_page_cost": self.random_page_cost,
            "cpu_tuple_cost": self.cpu_tuple_cost,
            "cpu_index_tuple_cost": self.cpu_index_tuple_cost,
            "cpu_operator_cost": self.cpu_operator_cost,
            "work_mem_kb": self.work_mem_kb,
            "effective_cache_pages": self.effective_cache_pages,
            "page_size_bytes": self.page_size_bytes,
            "regression_cost_ratio_warn": self.regression_cost_ratio_warn,
            "regression_cost_ratio_critical": self.regression_cost_ratio_critical,
            "ssd_iops": self.ssd_iops,
        }


@dataclass(slots=True)
class SyntheticConfig:
    """Parameters guiding synthetic dataset and workload generation."""

    seed: int = 42
    default_rows_per_table: int = 200
    null_probability: float = 0.08
    adversarial_rate: float = 0.12
    zipf_skew: float = 1.15
    max_unique_retries: int = 32
    max_check_retries: int = 32
    workload_queries: int = 120
    read_write_ratio: float = 0.70

    def to_dict(self) -> dict[str, Any]:
        """Serialize SyntheticConfig."""
        return {
            "seed": self.seed,
            "default_rows_per_table": self.default_rows_per_table,
            "null_probability": self.null_probability,
            "adversarial_rate": self.adversarial_rate,
            "zipf_skew": self.zipf_skew,
            "max_unique_retries": self.max_unique_retries,
            "max_check_retries": self.max_check_retries,
            "workload_queries": self.workload_queries,
            "read_write_ratio": self.read_write_ratio,
        }


@dataclass(slots=True)
class SimulationConfig:
    """Controls shadow-database replay execution and concurrency modeling."""

    strict_type_enforcement: bool = True
    verify_sqlite_shadow: bool = True
    simulate_concurrency: bool = True
    simulated_qps: float = 600.0
    backfill_batch_size: int = 50
    enable_auto_rollback_check: bool = True
    check_rolling_compat: bool = True
    max_allowed_error_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize SimulationConfig."""
        return {
            "strict_type_enforcement": self.strict_type_enforcement,
            "verify_sqlite_shadow": self.verify_sqlite_shadow,
            "simulate_concurrency": self.simulate_concurrency,
            "simulated_qps": self.simulated_qps,
            "backfill_batch_size": self.backfill_batch_size,
            "enable_auto_rollback_check": self.enable_auto_rollback_check,
            "check_rolling_compat": self.check_rolling_compat,
            "max_allowed_error_rate": self.max_allowed_error_rate,
        }


@dataclass(slots=True)
class EngineConfig:
    """Top-level DriftGuard engine configuration."""

    dialect: Dialect = Dialect.POSTGRESQL
    profile: SafetyProfile = SafetyProfile.PRODUCTION
    lock_policy: LockPolicy = field(default_factory=LockPolicy)
    data_loss_policy: DataLossPolicy = field(default_factory=DataLossPolicy)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)

    @classmethod
    def for_profile(
        cls,
        profile: SafetyProfile | str,
        *,
        dialect: Dialect | str = Dialect.POSTGRESQL,
    ) -> EngineConfig:
        """Create an EngineConfig tuned for a specific deployment safety profile."""
        prof = profile if isinstance(profile, SafetyProfile) else SafetyProfile(profile.lower())
        dial = dialect if isinstance(dialect, Dialect) else Dialect.parse(dialect)

        if prof == SafetyProfile.STRICT:
            return cls(
                dialect=dial,
                profile=prof,
                lock_policy=LockPolicy(
                    max_exclusive_lock_ms=50.0,
                    max_share_lock_ms=500.0,
                    max_rewrite_rows_blocking=5_000,
                    require_concurrent_index=True,
                    require_not_valid_constraints=True,
                    lock_timeout_required_ms=1000,
                ),
                data_loss_policy=DataLossPolicy(),
            )
        if prof == SafetyProfile.STAGING:
            return cls(
                dialect=dial,
                profile=prof,
                lock_policy=LockPolicy(
                    max_exclusive_lock_ms=1500.0,
                    max_share_lock_ms=5000.0,
                    max_rewrite_rows_blocking=250_000,
                    require_concurrent_index=False,
                    require_not_valid_constraints=False,
                    lock_timeout_required_ms=None,
                ),
                data_loss_policy=DataLossPolicy(allow_drop_column=True, allow_drop_table=True),
            )
        if prof == SafetyProfile.PERMISSIVE:
            return cls(
                dialect=dial,
                profile=prof,
                lock_policy=LockPolicy(
                    max_exclusive_lock_ms=30_000.0,
                    max_share_lock_ms=60_000.0,
                    max_rewrite_rows_blocking=10_000_000,
                    require_concurrent_index=False,
                    require_not_valid_constraints=False,
                    lock_timeout_required_ms=None,
                ),
                data_loss_policy=DataLossPolicy(
                    allow_drop_table=True,
                    allow_drop_column=True,
                    allow_truncate=True,
                    allow_narrowing_cast=True,
                    allow_encoding_downgrade=True,
                    allow_timezone_strip=True,
                    require_default_for_not_null=False,
                    require_expand_contract_for_breaking=False,
                ),
            )
        return cls(dialect=dial, profile=SafetyProfile.PRODUCTION)

    def to_dict(self) -> dict[str, Any]:
        """Serialize EngineConfig."""
        return {
            "dialect": self.dialect.value,
            "profile": self.profile.value,
            "lock_policy": self.lock_policy.to_dict(),
            "data_loss_policy": self.data_loss_policy.to_dict(),
            "planner": self.planner.to_dict(),
            "synthetic": self.synthetic.to_dict(),
            "simulation": self.simulation.to_dict(),
        }
