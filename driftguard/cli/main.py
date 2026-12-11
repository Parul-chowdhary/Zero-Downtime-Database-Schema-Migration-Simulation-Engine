"""Command-line interface for DriftGuard Zero-Downtime Migration & Simulation Engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from driftguard.core.config import EngineConfig, SafetyProfile
from driftguard.core.types import Dialect
from driftguard.drift.compat import RollingCompatibilityAnalyzer
from driftguard.drift.data_loss import DataLossAnalyzer
from driftguard.drift.expand_contract import ExpandContractSynthesizer
from driftguard.drift.schema_diff import SchemaDiffEngine
from driftguard.planner.ddl_lock_model import DDLLockModel
from driftguard.planner.physical_plan import PhysicalPlanner, QueryPlanComparator
from driftguard.scenarios.registry import list_scenarios, run_all_scenarios, run_scenario
from driftguard.simulator.shadow_replay import ShadowReplaySimulator, SimulationVerdict
from driftguard.sql.catalog_applier import CatalogApplier, build_catalog_from_sql
from driftguard.sql.lexer import tokenize_sql
from driftguard.sql.parser import parse_sql
from driftguard.sql.printer import format_sql, transpile_sql
from driftguard.synth.dataset_builder import SyntheticDatasetBuilder
from driftguard.synth.workload_gen import WorkloadGenerator


def _read_sql_input(file_or_sql: str) -> str:
    p = Path(file_or_sql)
    if p.exists() and p.is_file():
        return p.read_text(encoding="utf-8")
    return file_or_sql


def _read_queries_file(path_or_none: str | None) -> list[str] | None:
    if not path_or_none:
        return None
    raw = _read_sql_input(path_or_none)
    return [q.strip() + ";" for q in raw.split(";") if q.strip()]


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level CLI argument parser."""
    root = argparse.ArgumentParser(
        prog="driftguard",
        description="DriftGuard: Offline Zero-Downtime Database Schema Migration & Simulation Engine",
    )
    sub = root.add_subparsers(dest="command", required=True)

    # 1. parse
    p_parse = sub.add_parser("parse", help="Tokenize and parse SQL into AST JSON or normalized SQL")
    p_parse.add_argument("input", help="SQL string or path to .sql file")
    p_parse.add_argument("--dialect", default="postgresql", help="postgresql|mysql|sqlite|mssql|oracle")
    p_parse.add_argument("--tokens", action="store_true", help="Include lexical token stream")
    p_parse.add_argument("--format", choices=["json", "sql"], default="json")

    # 2. transpile
    p_tr = sub.add_parser("transpile", help="Transpile SQL between dialects offline")
    p_tr.add_argument("input", help="SQL string or path to .sql file")
    p_tr.add_argument("--from", dest="src_dialect", required=True)
    p_tr.add_argument("--to", dest="dst_dialect", required=True)

    # 3. diff
    p_diff = sub.add_parser("diff", help="Compute structural schema diff or drift between two DDL files")
    p_diff.add_argument("expected", help="Baseline/expected schema DDL file or SQL")
    p_diff.add_argument("target", help="Target/live schema DDL file or SQL")
    p_diff.add_argument("--dialect", default="postgresql")
    p_diff.add_argument("--drift", action="store_true", help="Label report as out-of-band drift check")
    p_diff.add_argument("--json", action="store_true", dest="as_json")

    # 4. analyze
    p_an = sub.add_parser("analyze", help="Static data-loss, lock contention, and N-1/N+1 compatibility audit")
    p_an.add_argument("schema", help="Baseline schema DDL file or SQL")
    p_an.add_argument("migration", help="Migration SQL file or SQL")
    p_an.add_argument("--dialect", default="postgresql")
    p_an.add_argument("--profile", default="production", choices=["strict", "production", "staging", "permissive"])
    p_an.add_argument("--queries-v1", help="Optional v1 query corpus file/SQL")
    p_an.add_argument("--queries-v2", help="Optional v2 query corpus file/SQL")
    p_an.add_argument("--json", action="store_true", dest="as_json")

    # 5. plan
    p_plan = sub.add_parser("plan", help="Generate cost-based physical execution plan (EXPLAIN) or compare plans")
    p_plan.add_argument("schema", help="Schema DDL file or SQL")
    p_plan.add_argument("query", help="SQL query or queries file")
    p_plan.add_argument("--dialect", default="postgresql")
    p_plan.add_argument("--migration", help="Optional migration SQL to check plan regressions before vs after")
    p_plan.add_argument("--rows", type=int, default=100000, help="Assumed table row count for cost estimation")
    p_plan.add_argument("--json", action="store_true", dest="as_json")

    # 6. synth
    p_synth = sub.add_parser("synth", help="Generate constraint-aware synthetic dataset and workload")
    p_synth.add_argument("schema", help="Schema DDL file or SQL")
    p_synth.add_argument("--dialect", default="postgresql")
    p_synth.add_argument("--rows", type=int, default=50)
    p_synth.add_argument("--seed", type=int, default=42)
    p_synth.add_argument("--format", choices=["sql", "json", "csv"], default="sql")
    p_synth.add_argument("--table", help="Table name when --format=csv")
    p_synth.add_argument("--workload", type=int, default=0, help="Also emit N synthetic workload queries")

    # 7. simulate
    p_sim = sub.add_parser("simulate", help="Run full shadow-database replay simulation")
    p_sim.add_argument("schema", help="Baseline schema DDL file or SQL")
    p_sim.add_argument("migration", help="Migration SQL file or SQL")
    p_sim.add_argument("--dialect", default="postgresql")
    p_sim.add_argument("--profile", default="production", choices=["strict", "production", "staging", "permissive"])
    p_sim.add_argument("--rows", type=int, default=40)
    p_sim.add_argument("--queries", type=int, default=40)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--queries-v1", help="Optional v1 app SQL queries")
    p_sim.add_argument("--queries-v2", help="Optional v2 app SQL queries")
    p_sim.add_argument("--strict-types", action="store_true")
    p_sim.add_argument("--json-out", help="Write full JSON report to path")
    p_sim.add_argument("--md-out", help="Write Markdown report to path")
    p_sim.add_argument("--html-out", help="Write standalone offline HTML report to path")

    # 8. expand-contract
    p_ec = sub.add_parser("expand-contract", help="Rewrite unsafe DDL into 4-phase zero-downtime SQL")
    p_ec.add_argument("schema", help="Baseline schema DDL file or SQL")
    p_ec.add_argument("migration", help="Migration SQL file or SQL")
    p_ec.add_argument("--dialect", default="postgresql")
    p_ec.add_argument("--batch-size", type=int, default=5000)

    # 9. scenarios
    p_sc = sub.add_parser("scenarios", help="List or run built-in multi-dialect migration scenarios")
    p_sc.add_argument("--run", help="Scenario ID or 'all'")
    p_sc.add_argument("--json", action="store_true", dest="as_json")

    # 10. serve
    p_srv = sub.add_parser("serve", help="Launch local offline Web Workbench UI (zero external APIs)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--open-browser", action="store_true")

    # 11. ledger
    p_led = sub.add_parser("ledger", help="Record or audit local migration history ledger against live schema")
    p_led.add_argument("ledger_file", help="Path to ledger.json")
    p_led.add_argument("--dialect", default="postgresql")
    p_led.add_argument("--record", help="Record a new migration SQL file under --rev")
    p_led.add_argument("--rev", help="Revision ID when using --record")
    p_led.add_argument("--audit-live", help="Audit expected ledger catalog against live DDL file/SQL")

    return root


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "parse":
        return _cmd_parse(args)
    if args.command == "transpile":
        return _cmd_transpile(args)
    if args.command == "diff":
        return _cmd_diff(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "synth":
        return _cmd_synth(args)
    if args.command == "simulate":
        return _cmd_simulate(args)
    if args.command == "expand-contract":
        return _cmd_expand_contract(args)
    if args.command == "scenarios":
        return _cmd_scenarios(args)
    if args.command == "ledger":
        return _cmd_ledger(args)
    if args.command == "serve":
        from driftguard.web.server import run_server

        run_server(host=args.host, port=args.port, open_browser=args.open_browser)
        return 0
    return 1


def _cmd_parse(args: argparse.Namespace) -> int:
    sql = _read_sql_input(args.input)
    dialect = Dialect.parse(args.dialect)
    res = parse_sql(sql, dialect=dialect, recover_errors=True)
    if args.format == "sql":
        for stmt in res.statements:
            print(format_sql(stmt, dialect) + ";")
        return 1 if res.has_errors else 0

    payload: dict[str, object] = {
        "dialect": dialect.value,
        "diagnostics": [d.to_dict() for d in res.diagnostics],
        "statements": [s.to_dict() for s in res.statements],
    }
    if args.tokens:
        toks = tokenize_sql(sql, dialect=dialect)
        payload["tokens"] = [{"kind": t.kind.value, "text": t.text, "line": t.span.line, "col": t.span.column} for t in toks]
    print(json.dumps(payload, indent=2, default=str))
    return 1 if res.has_errors else 0


def _cmd_transpile(args: argparse.Namespace) -> int:
    sql = _read_sql_input(args.input)
    res = transpile_sql(sql, args.src_dialect, args.dst_dialect)
    print(res.sql)
    for w in res.warnings:
        print(f"-- WARNING: {w}", file=sys.stderr)
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    d = Dialect.parse(args.dialect)
    c1 = build_catalog_from_sql(_read_sql_input(args.expected), d, name="expected")
    c2 = build_catalog_from_sql(_read_sql_input(args.target), d, name="target")
    rep = SchemaDiffEngine().diff(c1, c2, is_drift_check=args.drift)
    if args.as_json:
        print(json.dumps(rep.to_dict(), indent=2, default=str))
    else:
        print(rep.format_markdown())
    return 1 if (rep.has_data_loss_risk or rep.has_breaking_changes) else 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    d = Dialect.parse(args.dialect)
    cfg = EngineConfig.for_profile(SafetyProfile(args.profile), dialect=d)
    base = build_catalog_from_sql(_read_sql_input(args.schema), d, name="baseline")
    mig_sql = _read_sql_input(args.migration)

    dl = DataLossAnalyzer(cfg).analyze_sql(base, mig_sql)
    lk = DDLLockModel(cfg).analyze_sql(base, mig_sql)

    v2 = base.clone()
    CatalogApplier(v2).apply_sql(mig_sql)
    q1 = _read_queries_file(args.queries_v1) or []
    q2 = _read_queries_file(args.queries_v2)
    compat = RollingCompatibilityAnalyzer().analyze(base, v2, q1, q2)

    if args.as_json:
        print(
            json.dumps(
                {
                    "data_loss": dl.to_dict(),
                    "locks": lk.to_dict(),
                    "compatibility": compat.to_dict(),
                },
                indent=2,
                default=str,
            )
        )
    else:
        print(dl.format_markdown())
        print()
        print(lk.format_markdown())
        if q1 or q2:
            print()
            print(compat.format_markdown())

    blocked = dl.blocking or lk.sla_breached or not compat.n_minus_1_safe
    return 1 if blocked else 0


def _cmd_plan(args: argparse.Namespace) -> int:
    d = Dialect.parse(args.dialect)
    base = build_catalog_from_sql(_read_sql_input(args.schema), d, name="baseline")
    for tbl in base.tables.values():
        tbl.stats.row_count = args.rows
        tbl.refresh_stats_geometry()
    query_sql = _read_sql_input(args.query)

    if args.migration:
        v2 = base.clone()
        CatalogApplier(v2).apply_sql(_read_sql_input(args.migration))
        queries = [q.strip() + ";" for q in query_sql.split(";") if q.strip()]
        cmp_rep = QueryPlanComparator().compare(base, v2, queries)
        if args.as_json:
            print(json.dumps(cmp_rep.to_dict(), indent=2))
        else:
            print(f"Queries analyzed: {cmp_rep.queries_analyzed}, Regressions: {len(cmp_rep.regressions)}")
            for r in cmp_rep.regressions:
                print(f"- [{r.severity.value.upper()}] {r.reason}")
            for rec in cmp_rep.recommendations:
                print(f"- [INDEX ADVICE] {rec.create_index_sql} (speedup ~{rec.estimated_speedup:.1f}x)")
        return 1 if cmp_rep.has_critical_regression else 0

    planner = PhysicalPlanner(base)
    plan = planner.plan_sql(query_sql)
    if args.as_json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(plan.explain())
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    d = Dialect.parse(args.dialect)
    cat = build_catalog_from_sql(_read_sql_input(args.schema), d, name="synth")
    cfg = EngineConfig.for_profile(SafetyProfile.PRODUCTION, dialect=d)
    cfg.synthetic.seed = args.seed
    cfg.synthetic.default_rows_per_table = args.rows
    cfg.synthetic.workload_queries = args.workload

    ds = SyntheticDatasetBuilder(cfg.synthetic).build(cat)
    if args.format == "csv":
        tname = args.table or next(iter(ds.tables), "")
        print(ds.to_csv(tname))
    elif args.format == "json":
        print(json.dumps({"summary": ds.to_dict(), "tables": ds.tables}, indent=2, default=str))
    else:
        print(ds.to_sql_inserts(d))

    if args.workload > 0:
        trace = WorkloadGenerator(cfg.synthetic).generate(cat, ds)
        print("\n-- Synthetic Workload --")
        for q in trace.queries:
            print(q.sql)
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    d = Dialect.parse(args.dialect)
    cfg = EngineConfig.for_profile(SafetyProfile(args.profile), dialect=d)
    cfg.synthetic.seed = args.seed
    cfg.synthetic.default_rows_per_table = args.rows
    cfg.synthetic.workload_queries = args.queries
    cfg.simulation.strict_type_enforcement = args.strict_types

    base = build_catalog_from_sql(_read_sql_input(args.schema), d, name="baseline")
    mig_sql = _read_sql_input(args.migration)
    q1 = _read_queries_file(args.queries_v1)
    q2 = _read_queries_file(args.queries_v2)

    rep = ShadowReplaySimulator(cfg).simulate(base, mig_sql, v1_queries=q1, v2_queries=q2)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep.to_dict(), indent=2, default=str), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(rep.format_markdown(), encoding="utf-8")
    if args.html_out:
        from driftguard.cli.html_report import render_simulation_html

        Path(args.html_out).write_text(render_simulation_html(rep), encoding="utf-8")

    print(rep.format_markdown())
    approved = rep.verdict in {SimulationVerdict.APPROVED, SimulationVerdict.APPROVED_WITH_WARNINGS}
    return 0 if approved else 1


def _cmd_expand_contract(args: argparse.Namespace) -> int:
    d = Dialect.parse(args.dialect)
    base = build_catalog_from_sql(_read_sql_input(args.schema), d, name="baseline")
    plan = ExpandContractSynthesizer().synthesize(base, _read_sql_input(args.migration), batch_size=args.batch_size)
    print(plan.to_sql())
    return 0


def _cmd_scenarios(args: argparse.Namespace) -> int:
    if not args.run:
        items = list_scenarios()
        if args.as_json:
            print(json.dumps([s.to_dict() for s in items], indent=2))
        else:
            for sc in items:
                print(f"{sc.scenario_id:<28} [{sc.dialect.value:<10}] ({sc.expected_verdict.value}) - {sc.title}")
        return 0

    results = run_all_scenarios() if args.run == "all" else [run_scenario(args.run)]
    if args.as_json:
        print(json.dumps([r.to_dict() for r in results], indent=2, default=str))
    else:
        for r in results:
            status = "PASS" if r.matched_expected_verdict else "FAIL"
            print(
                f"[{status}] {r.scenario.scenario_id:<28} "
                f"verdict={r.simulation.verdict.value:<22} "
                f"risk={r.simulation.risk_score:5.1f} "
                f"anomalies={r.simulation.metrics.integrity.total_anomalies}"
            )
    return 0 if all(r.matched_expected_verdict for r in results) else 1


def _cmd_ledger(args: argparse.Namespace) -> int:
    from driftguard.drift.history import MigrationLedger

    ledger_path = Path(args.ledger_file)
    d = Dialect.parse(args.dialect)
    ledger = MigrationLedger.load(ledger_path) if ledger_path.exists() else MigrationLedger(dialect=d)

    if args.record:
        rev_id = args.rev or f"rev_{len(ledger.revisions) + 1:04d}"
        rev = ledger.apply_revision(rev_id, _read_sql_input(args.record))
        ledger.save(ledger_path)
        print(f"Recorded {rev.revision_id} (fingerprint={rev.catalog_fingerprint[:12]})")
        return 0

    if args.audit_live:
        audit = ledger.audit_against_live_sql(_read_sql_input(args.audit_live))
        print(json.dumps(audit.to_dict(), indent=2))
        return 0 if audit.is_clean else 1

    print(json.dumps([r.to_dict() for r in ledger.revisions], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
