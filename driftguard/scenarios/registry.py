"""Built-in multi-dialect migration benchmark scenarios and scenario runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from driftguard.core.config import EngineConfig, SafetyProfile
from driftguard.core.types import Dialect
from driftguard.drift.schema_diff import SchemaDiffReport, detect_schema_drift
from driftguard.simulator.shadow_replay import ShadowReplaySimulator, SimulationReport, SimulationVerdict
from driftguard.sql.catalog_applier import CatalogApplier, build_catalog_from_sql


@dataclass(frozen=True, slots=True)
class MigrationScenario:
    """Self-contained reproducible migration test scenario."""

    scenario_id: str
    title: str
    dialect: Dialect
    category: str
    description: str
    baseline_sql: str
    migration_sql: str
    v1_queries: tuple[str, ...]
    v2_queries: tuple[str, ...] = ()
    live_drift_sql: str | None = None
    row_counts: dict[str, int] = field(default_factory=dict)
    synthetic_rows: int = 35
    expected_verdict: SimulationVerdict = SimulationVerdict.REJECTED_DATA_LOSS
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize scenario metadata and SQL scripts for CLI/Web UI."""
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "dialect": self.dialect.value,
            "category": self.category,
            "description": self.description,
            "baseline_sql": self.baseline_sql.strip(),
            "migration_sql": self.migration_sql.strip(),
            "v1_queries": list(self.v1_queries),
            "v2_queries": list(self.v2_queries),
            "live_drift_sql": self.live_drift_sql.strip() if self.live_drift_sql else None,
            "row_counts": dict(self.row_counts),
            "expected_verdict": self.expected_verdict.value,
            "tags": list(self.tags),
        }


@dataclass(slots=True)
class ScenarioExecutionResult:
    """Combined output of running a built-in MigrationScenario."""

    scenario: MigrationScenario
    simulation: SimulationReport
    drift_report: SchemaDiffReport | None = None
    matched_expected_verdict: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize ScenarioExecutionResult."""
        return {
            "scenario_id": self.scenario.scenario_id,
            "title": self.scenario.title,
            "expected_verdict": self.scenario.expected_verdict.value,
            "actual_verdict": self.simulation.verdict.value,
            "matched_expected_verdict": self.matched_expected_verdict,
            "simulation": self.simulation.to_dict(),
            "drift_report": self.drift_report.to_dict() if self.drift_report else None,
        }


BUILTIN_SCENARIOS: dict[str, MigrationScenario] = {
    "fintech-ledger-precision": MigrationScenario(
        scenario_id="fintech-ledger-precision",
        title="Fintech Ledger Narrowing Cast & Timezone Strip",
        dialect=Dialect.POSTGRESQL,
        category="data_loss",
        description=(
            "Narrows DECIMAL(18,4) -> DECIMAL(10,2), strips TIMESTAMPTZ -> TIMESTAMP, "
            "and drops memo column on a 250k-row payment ledger."
        ),
        baseline_sql="""
CREATE TABLE accounts (
    id BIGINT PRIMARY KEY,
    owner_email VARCHAR(160) NOT NULL UNIQUE,
    currency CHAR(3) NOT NULL
);
CREATE TABLE ledger_entries (
    id BIGINT PRIMARY KEY,
    account_id BIGINT NOT NULL REFERENCES accounts(id),
    amount DECIMAL(18,4) NOT NULL CHECK (amount >= 0),
    memo VARCHAR(255),
    settled_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX idx_ledger_acct ON ledger_entries (account_id, settled_at DESC);
""",
        migration_sql="""
ALTER TABLE ledger_entries ALTER COLUMN amount TYPE DECIMAL(10,2);
ALTER TABLE ledger_entries ALTER COLUMN settled_at TYPE TIMESTAMP;
ALTER TABLE ledger_entries DROP COLUMN memo;
""",
        v1_queries=(
            "SELECT id, amount, memo FROM ledger_entries WHERE account_id = 1 ORDER BY settled_at DESC LIMIT 20;",
            "SELECT a.owner_email, SUM(l.amount) AS total_amt FROM accounts a INNER JOIN ledger_entries l ON a.id = l.account_id GROUP BY a.owner_email LIMIT 10;",
            "INSERT INTO ledger_entries (id, account_id, amount, memo, settled_at) VALUES (999001, 1, 42.1250, 'wire fee', '2026-06-01T12:00:00+00:00');",
        ),
        v2_queries=(
            "SELECT id, amount, settled_at FROM ledger_entries WHERE account_id = 1 LIMIT 10;",
        ),
        row_counts={"accounts": 25_000, "ledger_entries": 250_000},
        expected_verdict=SimulationVerdict.REJECTED_DATA_LOSS,
        tags=("postgresql", "decimal-precision", "timezone", "drop-column"),
    ),
    "mysql-innodb-lock-storm": MigrationScenario(
        scenario_id="mysql-innodb-lock-storm",
        title="MySQL InnoDB Prefix Threshold Rewrite & Column Rename",
        dialect=Dialect.MYSQL,
        category="lock_contention",
        description=(
            "Widens VARCHAR(50) -> VARCHAR(120) crossing InnoDB 255-byte prefix threshold (forcing ALGORITHM=COPY), "
            "adds blocking secondary index, and renames column breaking v1 queries."
        ),
        baseline_sql="""
CREATE TABLE `users` (
    `id` BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    `username` VARCHAR(50) NOT NULL,
    `plan_tier` VARCHAR(32) NOT NULL,
    `created_at` DATETIME NOT NULL
) ENGINE=InnoDB CHARSET=utf8mb4;
""",
        migration_sql="""
ALTER TABLE `users` MODIFY COLUMN `username` VARCHAR(120) NOT NULL;
ALTER TABLE `users` CHANGE COLUMN `plan_tier` `subscription_tier` VARCHAR(32) NOT NULL;
CREATE INDEX `idx_users_tier` ON `users` (`subscription_tier`);
""",
        v1_queries=(
            "SELECT `id`, `username`, `plan_tier` FROM `users` WHERE `plan_tier` = 'pro' LIMIT 20;",
            "UPDATE `users` SET `plan_tier` = 'enterprise' WHERE `id` = 1;",
        ),
        v2_queries=(
            "SELECT `id`, `username`, `subscription_tier` FROM `users` WHERE `subscription_tier` = 'pro' LIMIT 20;",
        ),
        row_counts={"users": 400_000},
        expected_verdict=SimulationVerdict.REJECTED_COMPAT_BREAK,
        tags=("mysql", "innodb", "copy-rewrite", "rolling-compat"),
    ),
    "saas-tenant-not-null-lock": MigrationScenario(
        scenario_id="saas-tenant-not-null-lock",
        title="Multi-Tenant Synchronous NOT NULL & Foreign Key Lock",
        dialect=Dialect.POSTGRESQL,
        category="lock_contention",
        description=(
            "Adds required NOT NULL column without default and validates a synchronous FK constraint "
            "without NOT VALID on a busy 300k-row tasks table."
        ),
        baseline_sql="""
CREATE TABLE tenants (
    id BIGINT PRIMARY KEY,
    slug VARCHAR(64) NOT NULL UNIQUE
);
CREATE TABLE tasks (
    id BIGINT PRIMARY KEY,
    title VARCHAR(180) NOT NULL,
    owner_note VARCHAR(255)
);
""",
        migration_sql="""
ALTER TABLE tasks ADD COLUMN tenant_id BIGINT NOT NULL;
ALTER TABLE tasks ADD CONSTRAINT fk_tasks_tenant FOREIGN KEY (tenant_id) REFERENCES tenants(id);
""",
        v1_queries=(
            "SELECT id, title, owner_note FROM tasks WHERE id = 1;",
            "INSERT INTO tasks (id, title, owner_note) VALUES (880001, 'sync job', 'ok');",
        ),
        v2_queries=(
            "SELECT id, tenant_id, title FROM tasks WHERE tenant_id = 1 LIMIT 10;",
        ),
        row_counts={"tenants": 5_000, "tasks": 300_000},
        expected_verdict=SimulationVerdict.REJECTED_REPLAY_FAILURE,
        tags=("postgresql", "not-null", "foreign-key", "not-valid"),
    ),
    "analytics-index-regression": MigrationScenario(
        scenario_id="analytics-index-regression",
        title="Covering Index Drop Causing Critical Query Plan Regression",
        dialect=Dialect.POSTGRESQL,
        category="query_planner",
        description=(
            "Drops a composite covering index (INCLUDE) used by latency-critical order lookups, "
            "degrading IndexOnlyScan to full 1M-row SeqScan."
        ),
        baseline_sql="""
CREATE TABLE orders (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL,
    status VARCHAR(32) NOT NULL,
    total DECIMAL(12,2) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX idx_orders_cust_status ON orders (customer_id, status) INCLUDE (total);
""",
        migration_sql="""
SET lock_timeout = '2s';
DROP INDEX CONCURRENTLY IF EXISTS idx_orders_cust_status;
""",
        v1_queries=(
            "SELECT customer_id, total FROM orders WHERE customer_id = 1 AND status = 'active';",
            "SELECT id, total FROM orders WHERE customer_id = 2 AND status = 'pending';",
        ),
        v2_queries=(
            "SELECT customer_id, total FROM orders WHERE customer_id = 1 AND status = 'active';",
        ),
        row_counts={"orders": 1_000_000},
        expected_verdict=SimulationVerdict.APPROVED_WITH_WARNINGS,
        tags=("postgresql", "query-plan", "index-only-scan", "regression"),
    ),
    "healthcare-oracle-drift": MigrationScenario(
        scenario_id="healthcare-oracle-drift",
        title="Oracle Patient Record Schema Drift & Unvalidated Check",
        dialect=Dialect.ORACLE,
        category="schema_drift",
        description=(
            "Detects undocumented hotfix column/index drift against expected Oracle schema alongside "
            "VARCHAR2 length shrinkage."
        ),
        baseline_sql="""
CREATE TABLE PATIENTS (
    ID NUMBER(19) PRIMARY KEY,
    MRN VARCHAR2(64) NOT NULL UNIQUE,
    FULL_NAME VARCHAR2(160) NOT NULL,
    STATUS VARCHAR2(32) NOT NULL
);
""",
        migration_sql="""
ALTER TABLE PATIENTS ADD (CONSENT_VERSION NUMBER(5));
""",
        live_drift_sql="""
CREATE TABLE PATIENTS (
    ID NUMBER(19) PRIMARY KEY,
    MRN VARCHAR2(32) NOT NULL UNIQUE,
    FULL_NAME VARCHAR2(160) NOT NULL,
    STATUS VARCHAR2(32) NOT NULL,
    CONSENT_VERSION NUMBER(5),
    HOTFIX_AUDIT_FLAG VARCHAR2(8)
);
CREATE INDEX IDX_PATIENTS_HOTFIX ON PATIENTS (STATUS);
""",
        v1_queries=(
            "SELECT ID, MRN, FULL_NAME FROM PATIENTS WHERE STATUS = 'active';",
        ),
        row_counts={"PATIENTS": 50_000},
        expected_verdict=SimulationVerdict.APPROVED,
        tags=("oracle", "schema-drift", "hotfix"),
    ),
    "logistics-mssql-rolling": MigrationScenario(
        scenario_id="logistics-mssql-rolling",
        title="MSSQL Positional Insert & NVARCHAR Narrowing Break",
        dialect=Dialect.MSSQL,
        category="compat_and_loss",
        description=(
            "Shrinks NVARCHAR(MAX) -> NVARCHAR(40) and adds column while v1 app still executes positional INSERTs."
        ),
        baseline_sql="""
CREATE TABLE [dbo].[Shipments] (
    [Id] INT PRIMARY KEY,
    [TrackingCode] NVARCHAR(40) NOT NULL UNIQUE,
    [RouteNotes] NVARCHAR(MAX)
);
""",
        migration_sql="""
ALTER TABLE [dbo].[Shipments] ALTER COLUMN [RouteNotes] NVARCHAR(40);
ALTER TABLE [dbo].[Shipments] ADD [CarrierCode] NVARCHAR(16);
""",
        v1_queries=(
            "SELECT [Id], [TrackingCode], [RouteNotes] FROM [dbo].[Shipments] WHERE [Id] = 1;",
            "INSERT INTO [dbo].[Shipments] VALUES (77001, 'TRK-99912', 'priority express');",
        ),
        row_counts={"Shipments": 120_000},
        expected_verdict=SimulationVerdict.REJECTED_DATA_LOSS,
        tags=("mssql", "tsql", "positional-insert", "truncation"),
    ),
    "sqlite-safe-additive": MigrationScenario(
        scenario_id="sqlite-safe-additive",
        title="Zero-Downtime Safe Additive Schema Evolution",
        dialect=Dialect.SQLITE,
        category="safe_migration",
        description=(
            "Cleanly adds a nullable metadata column and auxiliary index without breaking v1 reads/writes or losing data."
        ),
        baseline_sql="""
CREATE TABLE sessions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    token VARCHAR(128) NOT NULL UNIQUE,
    expires_at TEXT NOT NULL
) STRICT;
""",
        migration_sql="""
ALTER TABLE sessions ADD COLUMN client_region VARCHAR(32);
CREATE INDEX idx_sessions_user ON sessions (user_id);
""",
        v1_queries=(
            "SELECT id, user_id, token FROM sessions WHERE user_id = 1 LIMIT 10;",
            "INSERT INTO sessions (id, user_id, token, expires_at) VALUES (99001, 1, 'tok_safe_99001', '2027-01-01T00:00:00Z');",
        ),
        v2_queries=(
            "SELECT id, user_id, token FROM sessions WHERE user_id = 1 LIMIT 10;",
        ),
        row_counts={"sessions": 10_000},
        expected_verdict=SimulationVerdict.APPROVED,
        tags=("sqlite", "safe", "zero-downtime", "additive"),
    ),
}


def list_scenarios() -> list[MigrationScenario]:
    """Return all built-in benchmark scenarios in deterministic order."""
    return [BUILTIN_SCENARIOS[k] for k in sorted(BUILTIN_SCENARIOS)]


def get_scenario(scenario_id: str) -> MigrationScenario:
    """Look up a built-in scenario by ID or raise KeyError."""
    if scenario_id not in BUILTIN_SCENARIOS:
        raise KeyError(f"Unknown scenario {scenario_id!r}. Available: {sorted(BUILTIN_SCENARIOS)}")
    return BUILTIN_SCENARIOS[scenario_id]


def run_scenario(
    scenario_id: str,
    *,
    profile: SafetyProfile = SafetyProfile.PRODUCTION,
    strict_types: bool = False,
) -> ScenarioExecutionResult:
    """Execute one built-in scenario end-to-end through ShadowReplaySimulator."""
    sc = get_scenario(scenario_id)
    baseline = build_catalog_from_sql(sc.baseline_sql, sc.dialect, name=sc.scenario_id)
    for tname, rc in sc.row_counts.items():
        tbl = baseline.get_table(tname)
        if tbl is not None:
            tbl.stats.row_count = rc

    cfg = EngineConfig.for_profile(profile, dialect=sc.dialect)
    cfg.synthetic.default_rows_per_table = sc.synthetic_rows
    cfg.simulation.strict_type_enforcement = strict_types

    sim_report = ShadowReplaySimulator(cfg).simulate(
        baseline,
        sc.migration_sql,
        v1_queries=list(sc.v1_queries),
        v2_queries=list(sc.v2_queries) if sc.v2_queries else None,
    )

    drift_report: SchemaDiffReport | None = None
    if sc.live_drift_sql:
        expected_v2 = baseline.clone()
        CatalogApplier(expected_v2).apply_sql(sc.migration_sql)
        live_cat = build_catalog_from_sql(sc.live_drift_sql, sc.dialect, name="live_prod")
        drift_report = detect_schema_drift(expected_v2, live_cat)

    return ScenarioExecutionResult(
        scenario=sc,
        simulation=sim_report,
        drift_report=drift_report,
        matched_expected_verdict=(sim_report.verdict == sc.expected_verdict),
    )


def run_all_scenarios() -> list[ScenarioExecutionResult]:
    """Execute every built-in benchmark scenario and return scorecard results."""
    return [run_scenario(k) for k in sorted(BUILTIN_SCENARIOS)]
