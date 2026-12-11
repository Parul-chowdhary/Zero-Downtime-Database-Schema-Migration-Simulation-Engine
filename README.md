# DriftGuard — Zero-Downtime Database Schema Migration & Simulation Engine

**DriftGuard** is a 100% offline, zero-external-API engine for preventing **data loss**, **schema drift**, **rolling-deployment breakage**, **DDL lock-queue outages**, and **query execution plan regressions** during database schema migrations.

It includes four tightly integrated subsystems built from scratch without external APIs or cloud dependencies:

1. **Multi-Dialect SQL Lexer, AST Parser & Transpiler (`driftguard.sql`)**
   - Supports **PostgreSQL**, **MySQL / InnoDB**, **SQLite 3**, **Microsoft SQL Server (T-SQL)**, and **Oracle SQL**.
   - Hand-written scanner supporting dialect quoting (`"..."`, `` `...` ``, `[...]`), PostgreSQL `$tag$...$tag$` dollar-quoted strings, nested block comments, MySQL conditional comments (`/*!50000 ... */`), MSSQL `GO` batch separators, and parameter tokens.
   - Recursive-descent DDL/DML/TCL parser + Pratt precedence-climbing expression parser (`SELECT` with CTEs/windows/`UNION`/`INTERSECT`/`EXCEPT`, `INSERT`/`UPDATE`/`DELETE`/`MERGE`, `CREATE`/`ALTER`/`DROP`/`TRUNCATE`, `CREATE/DROP INDEX`, `CREATE VIEW`, `CREATE TRIGGER`, `CREATE TYPE`, `BEGIN`/`COMMIT`/`ROLLBACK`/`SAVEPOINT`).
   - Dialect-aware `SQLPrinter` / `transpile_sql` and `CatalogApplier` materializing normalized `DatabaseCatalog` graphs.

2. **Schema Drift, Data-Loss & Rolling Compatibility Analyzers (`driftguard.drift`)**
   - **Schema Diff & Drift Detector**: canonical SHA-256 catalog fingerprinting, heuristic table/column rename matching (Jaccard & bigram Dice similarity), and `MigrationLedger` checksum verification to catch tampered scripts or out-of-band hotfix drift.
   - **Data-Loss Analyzer (`DL001`–`DL009`)**: detects destructive drops, narrowing `INTEGER`/`DECIMAL`/`FLOAT`/`VARCHAR`/`TIMESTAMP` conversions, encoding downgrades (`utf8mb4` → `latin1`/`ascii`), timezone stripping, unbounded `UPDATE`/`DELETE`, and synchronous constraint validation risks.
   - **Rolling Compatibility Verifier (`CMP001`–`CMP005`)**: checks **N-1** (old v1 app vs new v2 schema) and **N+1** (new v2 app vs old v1 schema) queries for `SELECT *`, positional `INSERT`, missing `NOT NULL` columns, and dropped/renamed references.
   - **4-Phase Expand-and-Contract Synthesizer**: rewrites unsafe renames, type changes, `NOT NULL` additions, and blocking indexes into `EXPAND → BACKFILL → SWITCH → CONTRACT` dual-write trigger + batched backfill plans.

3. **Cost-Based Query Execution Planner & DDL Lock Estimator (`driftguard.planner`)**
   - Equi-depth histograms, MCV lists, NDV, and correlation-adjusted selectivity estimation.
   - Relational algebra IR with constant folding and predicate pushdown (`LogicalPlanBuilder`).
   - Costed physical optimizer (`SeqScan`, `IndexScan`, `IndexOnlyScan` with `INCLUDE`, `BitmapIndexScan`, `NestedLoopJoin`, `HashJoin`, `MergeJoin`, `TopNHeapSort`, `ExternalSort`, `HashAggregate`).
   - **Plan Regression Detector** & **Index Advisor** comparing `v1` vs `v2` workload plans.
   - **DDL Lock & Table-Rewrite Model**: models PostgreSQL 8-level locks + queue starvation, MySQL InnoDB `INSTANT`/`INPLACE`/`COPY` (including the 255-byte `VARCHAR` length-prefix crossing), SQLite exclusive locks, and MSSQL/Oracle online builds.

4. **Constraint-Aware Synthetic Data Generator & Shadow-Database Replay Simulator (`driftguard.synth`, `driftguard.simulator`)**
   - Deterministic `SplitMix64` PRNG (`Uniform`, `Zipfian`, `Normal`, `LogNormal`, `MiniRegexGenerator`).
   - FK topological sort (with cycle/self-FK two-pass resolution), `UNIQUE` collision avoidance, AST `CHECK` constraint evaluation, and **adversarial edge-case injection** (max-length UTF-8/emojis, sub-cent decimal precision, DST fold timestamps, integer boundaries).
   - **ShadowDatabaseEngine**: in-memory transactional SQL engine (`BEGIN`/`COMMIT`/`SAVEPOINT`/`ROLLBACK`, joins, aggregates, window functions, FK actions, strict type validation) paired with built-in `sqlite3 :memory:` shadow cross-verification.
   - Outputs executive Markdown, JSON, and standalone offline **HTML reports with inline SVG Gantt charts**, plus an interactive **DriftGuard Studio** offline web UI.

---

## Quick Start

```bash
# Run all built-in multi-dialect benchmark scenarios
python -m driftguard scenarios --run all

# Run a full shadow-database replay simulation with JSON/Markdown/HTML output
python -m driftguard simulate schema.sql migration.sql --dialect postgresql --html-out report.html

# Synthesize a 4-phase Expand-and-Contract zero-downtime migration plan
python -m driftguard expand-contract schema.sql migration.sql --dialect postgresql

# Generate constraint-valid synthetic dataset and workload
python -m driftguard synth schema.sql --rows 50 --workload 25 --format sql

# Compare physical query execution plans & detect index regressions
python -m driftguard plan schema.sql queries.sql --migration migration.sql --rows 500000

# Launch the offline DriftGuard Studio Web UI (zero external APIs)
python -m driftguard serve --port 8765 --open-browser

# Run full test suite
python -m pytest -v
```
