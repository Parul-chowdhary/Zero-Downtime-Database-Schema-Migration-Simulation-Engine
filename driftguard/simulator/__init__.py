"""Shadow-database execution engine, SQLite adapter, chaos drift injector, and replay simulator."""

from driftguard.simulator.drift_injector import ChaosFaultResult, DriftChaosInjector, DriftInjectionRecord
from driftguard.simulator.executor import QueryExecutionResult, ShadowDatabaseEngine
from driftguard.simulator.remediation import RemediationPlan, RemediationSynthesizer
from driftguard.simulator.shadow_replay import (
    QueryParityMismatch,
    ShadowReplaySimulator,
    SimulationReport,
    SimulationVerdict,
)
from driftguard.simulator.sqlite_shadow import SQLiteShadowAdapter, SQLiteShadowResult

__all__ = [
    "ChaosFaultResult",
    "DriftChaosInjector",
    "DriftInjectionRecord",
    "QueryExecutionResult",
    "QueryParityMismatch",
    "RemediationPlan",
    "RemediationSynthesizer",
    "SQLiteShadowAdapter",
    "SQLiteShadowResult",
    "ShadowDatabaseEngine",
    "ShadowReplaySimulator",
    "SimulationReport",
    "SimulationVerdict",
]
