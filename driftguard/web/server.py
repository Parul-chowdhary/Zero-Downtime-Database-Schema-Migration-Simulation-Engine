"""Zero-external-API local HTTP server and REST API for DriftGuard Workbench."""

from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from driftguard.core.config import EngineConfig, SafetyProfile
from driftguard.core.types import Dialect
from driftguard.drift.expand_contract import ExpandContractSynthesizer
from driftguard.drift.schema_diff import SchemaDiffEngine
from driftguard.planner.physical_plan import PhysicalPlanner
from driftguard.scenarios.registry import list_scenarios
from driftguard.simulator.shadow_replay import ShadowReplaySimulator
from driftguard.sql.catalog_applier import build_catalog_from_sql
from driftguard.sql.lexer import tokenize_sql
from driftguard.sql.parser import parse_sql
from driftguard.sql.printer import transpile_sql
from driftguard.synth.dataset_builder import SyntheticDatasetBuilder
from driftguard.synth.workload_gen import WorkloadGenerator

STATIC_DIR = Path(__file__).parent / "static"


def handle_api_request(path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    """Pure request dispatcher usable both by HTTP server and direct unit tests."""
    data = payload or {}
    if path == "/api/health":
        return 200, {"status": "ok", "engine": "DriftGuard", "external_apis": False}

    if path == "/api/scenarios":
        return 200, {"scenarios": [s.to_dict() for s in list_scenarios()]}

    try:
        if path == "/api/simulate":
            return 200, _api_simulate(data)
        if path == "/api/parse":
            return 200, _api_parse(data)
        if path == "/api/plan":
            return 200, _api_plan(data)
        if path == "/api/diff":
            return 200, _api_diff(data)
        if path == "/api/expand-contract":
            return 200, _api_expand_contract(data)
        if path == "/api/synth":
            return 200, _api_synth(data)
        if path == "/api/transpile":
            return 200, _api_transpile(data)
        return 404, {"error": f"Unknown API endpoint {path}"}
    except Exception as exc:
        return 400, {"error": str(exc), "error_type": type(exc).__name__}


def _split_queries(raw: str | list[str] | None) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        return [str(q).strip() for q in raw if str(q).strip()]
    items = [q.strip() + ";" for q in str(raw).split(";") if q.strip()]
    return items or None


def _api_simulate(data: dict[str, Any]) -> dict[str, Any]:
    dialect = Dialect.parse(str(data.get("dialect", "postgresql")))
    profile = SafetyProfile(str(data.get("profile", "production")).lower())
    cfg = EngineConfig.for_profile(profile, dialect=dialect)
    cfg.synthetic.default_rows_per_table = max(5, min(500, int(data.get("rows", 35))))
    cfg.synthetic.workload_queries = max(5, min(200, int(data.get("queries_count", 30))))
    cfg.synthetic.seed = int(data.get("seed", 42))
    cfg.simulation.strict_type_enforcement = bool(data.get("strict_types", False))

    baseline_sql = str(data.get("baseline_sql", ""))
    migration_sql = str(data.get("migration_sql", ""))
    baseline = build_catalog_from_sql(baseline_sql, dialect, name="workbench")
    row_overrides = data.get("row_counts") or {}
    for tname, rc in row_overrides.items():
        tbl = baseline.get_table(str(tname))
        if tbl is not None:
            tbl.stats.row_count = int(rc)

    v1_queries = _split_queries(data.get("v1_queries"))
    v2_queries = _split_queries(data.get("v2_queries"))
    report = ShadowReplaySimulator(cfg).simulate(
        baseline,
        migration_sql,
        v1_queries=v1_queries,
        v2_queries=v2_queries,
    )
    return report.to_dict()


def _api_parse(data: dict[str, Any]) -> dict[str, Any]:
    dialect = Dialect.parse(str(data.get("dialect", "postgresql")))
    sql = str(data.get("sql", ""))
    res = parse_sql(sql, dialect=dialect, recover_errors=True)
    toks = tokenize_sql(sql, dialect=dialect)
    return {
        "dialect": dialect.value,
        "has_errors": res.has_errors,
        "diagnostics": [d.to_dict() for d in res.diagnostics],
        "statements": [s.to_dict() for s in res.statements],
        "tokens": [{"kind": t.kind.value, "text": t.text, "line": t.span.line, "col": t.span.column} for t in toks[:-1]],
    }


def _api_transpile(data: dict[str, Any]) -> dict[str, Any]:
    res = transpile_sql(
        str(data.get("sql", "")),
        str(data.get("source_dialect", "postgresql")),
        str(data.get("target_dialect", "mysql")),
    )
    return {
        "sql": res.sql,
        "target_dialect": res.target_dialect.value,
        "warnings": res.warnings,
    }


def _api_plan(data: dict[str, Any]) -> dict[str, Any]:
    dialect = Dialect.parse(str(data.get("dialect", "postgresql")))
    baseline_sql = str(data.get("baseline_sql", ""))
    query_sql = str(data.get("query_sql", ""))
    assumed_rows = int(data.get("assumed_rows", 100000))

    cat = build_catalog_from_sql(baseline_sql, dialect, name="plan")
    for t in cat.tables.values():
        t.stats.row_count = assumed_rows
        t.refresh_stats_geometry()

    planner = PhysicalPlanner(cat)
    plan = planner.plan_sql(query_sql)
    recs = planner.recommend_indexes([query_sql])
    return {
        "explain": plan.explain(),
        "tree": plan.to_dict(),
        "recommendations": [r.to_dict() for r in recs],
    }


def _api_diff(data: dict[str, Any]) -> dict[str, Any]:
    dialect = Dialect.parse(str(data.get("dialect", "postgresql")))
    c1 = build_catalog_from_sql(str(data.get("expected_sql", "")), dialect, name="expected")
    c2 = build_catalog_from_sql(str(data.get("target_sql", "")), dialect, name="live")
    rep = SchemaDiffEngine().diff(c1, c2, is_drift_check=bool(data.get("is_drift_check", True)))
    return rep.to_dict()


def _api_expand_contract(data: dict[str, Any]) -> dict[str, Any]:
    dialect = Dialect.parse(str(data.get("dialect", "postgresql")))
    cat = build_catalog_from_sql(str(data.get("baseline_sql", "")), dialect, name="ec")
    plan = ExpandContractSynthesizer().synthesize(
        cat,
        str(data.get("migration_sql", "")),
        batch_size=int(data.get("batch_size", 5000)),
    )
    out = plan.to_dict()
    out["full_sql"] = plan.to_sql()
    return out


def _api_synth(data: dict[str, Any]) -> dict[str, Any]:
    dialect = Dialect.parse(str(data.get("dialect", "postgresql")))
    cat = build_catalog_from_sql(str(data.get("baseline_sql", "")), dialect, name="synth")
    cfg = EngineConfig.for_profile(SafetyProfile.PRODUCTION, dialect=dialect).synthetic
    cfg.default_rows_per_table = max(1, min(200, int(data.get("rows", 20))))
    cfg.seed = int(data.get("seed", 42))
    cfg.workload_queries = max(0, min(50, int(data.get("workload_queries", 12))))
    ds = SyntheticDatasetBuilder(cfg).build(cat)
    trace = WorkloadGenerator(cfg).generate(cat, ds) if cfg.workload_queries > 0 else None
    return {
        "summary": ds.to_dict(),
        "tables": ds.tables,
        "inserts_sql": ds.to_sql_inserts(dialect),
        "workload": trace.to_dict() if trace else None,
    }


class DriftGuardHTTPHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static offline workbench files and local JSON API."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        clean_path = self.path.split("?", 1)[0]
        if clean_path.startswith("/api/"):
            status, body = handle_api_request(clean_path)
            self._send_json(status, body)
            return

        rel = "index.html" if clean_path in {"/", ""} else clean_path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        mime, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:  # noqa: N802
        clean_path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body"})
            return
        status, body = handle_api_request(clean_path, payload)
        self._send_json(status, body)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer without starting blocking loop."""
    return ThreadingHTTPServer((host, port), DriftGuardHTTPHandler)


def run_server(host: str = "127.0.0.1", port: int = 8765, *, open_browser: bool = False) -> None:
    """Start local offline HTTP server until interrupted."""
    server = create_server(host=host, port=port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"DriftGuard Offline Studio listening on {url} (zero external APIs)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
