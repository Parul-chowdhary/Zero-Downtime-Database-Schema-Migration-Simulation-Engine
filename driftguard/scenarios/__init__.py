"""Built-in multi-dialect migration benchmark scenarios and runner."""

from driftguard.scenarios.registry import (
    BUILTIN_SCENARIOS,
    MigrationScenario,
    ScenarioExecutionResult,
    get_scenario,
    list_scenarios,
    run_all_scenarios,
    run_scenario,
)

__all__ = [
    "BUILTIN_SCENARIOS",
    "MigrationScenario",
    "ScenarioExecutionResult",
    "get_scenario",
    "list_scenarios",
    "run_all_scenarios",
    "run_scenario",
]
