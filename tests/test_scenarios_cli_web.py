"""End-to-end integration tests for built-in scenarios, CLI subcommands, and offline Web API."""

from __future__ import annotations

import json

from driftguard.cli.main import main as cli_main
from driftguard.scenarios import list_scenarios, run_all_scenarios, run_scenario
from driftguard.web.server import create_server, handle_api_request


def test_all_builtin_scenarios_match_expected_verdicts() -> None:
    scenarios = list_scenarios()
    assert len(scenarios) >= 7
    results = run_all_scenarios()
    for res in results:
        assert res.matched_expected_verdict, (
            f"Scenario {res.scenario.scenario_id} expected {res.scenario.expected_verdict}, "
            f"got {res.simulation.verdict}"
        )

    # Verify Oracle drift scenario also detects out-of-band hotfix drift
    ora = run_scenario("healthcare-oracle-drift")
    assert ora.drift_report is not None
    assert ora.drift_report.has_changes
    assert any("HOTFIX_AUDIT_FLAG" in e.object_name or "IDX_PATIENTS_HOTFIX" in e.object_name for e in ora.drift_report.entries)


def test_cli_commands_end_to_end(tmp_path, capsys) -> None:
    schema_file = tmp_path / "schema.sql"
    schema_file.write_text(
        "CREATE TABLE items (id BIGINT PRIMARY KEY, code VARCHAR(32) NOT NULL, price DECIMAL(12,2) NOT NULL);\n",
        encoding="utf-8",
    )
    mig_file = tmp_path / "mig.sql"
    mig_file.write_text(
        "SET lock_timeout = '2s';\nALTER TABLE items ADD COLUMN tag VARCHAR(40);\nCREATE INDEX CONCURRENTLY idx_items_tag ON items (tag);\n",
        encoding="utf-8",
    )

    assert cli_main(["parse", str(schema_file), "--tokens"]) == 0
    parse_out = json.loads(capsys.readouterr().out)
    assert len(parse_out["statements"]) == 1
    assert len(parse_out["tokens"]) > 5

    assert cli_main(["transpile", str(schema_file), "--from", "postgresql", "--to", "mysql"]) == 0
    tr_out = capsys.readouterr().out
    assert "CREATE TABLE" in tr_out

    assert cli_main(["synth", str(schema_file), "--rows", "10", "--format", "csv", "--table", "items"]) == 0
    csv_out = capsys.readouterr().out
    assert "id,code,price" in csv_out

    json_out_path = tmp_path / "sim.json"
    assert cli_main(["simulate", str(schema_file), str(mig_file), "--rows", "15", "--queries", "12", "--json-out", str(json_out_path)]) == 0
    capsys.readouterr()
    sim_data = json.loads(json_out_path.read_text(encoding="utf-8"))
    assert sim_data["verdict"] == "approved"

    assert cli_main(["scenarios", "--run", "sqlite-safe-additive"]) == 0
    sc_out = capsys.readouterr().out
    assert "[PASS]" in sc_out


def test_web_api_and_live_http_server() -> None:
    code, health = handle_api_request("/api/health")
    assert code == 200
    assert health["external_apis"] is False

    code, sc_list = handle_api_request("/api/scenarios")
    assert code == 200
    first = sc_list["scenarios"][0]

    code, sim = handle_api_request(
        "/api/simulate",
        {
            "dialect": first["dialect"],
            "baseline_sql": first["baseline_sql"],
            "migration_sql": first["migration_sql"],
            "v1_queries": first["v1_queries"],
            "rows": 15,
        },
    )
    assert code == 200
    assert "verdict" in sim

    code, ec = handle_api_request(
        "/api/expand-contract",
        {
            "dialect": "postgresql",
            "baseline_sql": "CREATE TABLE t (id INT PRIMARY KEY, old_col VARCHAR(30) NOT NULL);",
            "migration_sql": "ALTER TABLE t RENAME COLUMN old_col TO new_col;",
        },
    )
    assert code == 200
    assert "CREATE TRIGGER" in ec["full_sql"]

    # Verify all static UI assets exist and contain zero external network URLs
    from driftguard.web.server import STATIC_DIR

    for fname in ("index.html", "styles.css", "app.js"):
        content = (STATIC_DIR / fname).read_text(encoding="utf-8")
        assert len(content) > 200
        assert "https://" not in content
        assert "http://" not in content

    # Verify remaining API endpoints offline
    code, parsed = handle_api_request("/api/parse", {"dialect": "mysql", "sql": "SELECT `id` FROM `users`;"})
    assert code == 200 and not parsed["has_errors"]

    code, tr = handle_api_request(
        "/api/transpile",
        {"source_dialect": "postgresql", "target_dialect": "oracle", "sql": "SELECT id::INT FROM t LIMIT 5;"},
    )
    assert code == 200 and "FETCH FIRST" in tr["sql"]

    code, plan = handle_api_request(
        "/api/plan",
        {
            "dialect": "postgresql",
            "baseline_sql": "CREATE TABLE items (id BIGINT PRIMARY KEY, price DECIMAL(10,2));",
            "query_sql": "SELECT id, price FROM items WHERE id = 1;",
        },
    )
    assert code == 200 and "explain" in plan and plan["tree"]["op"]

    code, synth = handle_api_request(
        "/api/synth",
        {"dialect": "sqlite", "baseline_sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, title TEXT);", "rows": 8},
    )
    assert code == 200 and synth["summary"]["total_rows"] == 8

    # Verify HTTP server can bind cleanly without network calls
    server = create_server(host="127.0.0.1", port=0)
    assert server.server_address[1] > 0
    server.server_close()
