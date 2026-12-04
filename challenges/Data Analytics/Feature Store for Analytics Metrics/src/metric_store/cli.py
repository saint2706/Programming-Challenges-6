"""CLI for Feature Store for Analytics Metrics."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path

import uvicorn

from metric_store.demo import run_demo
from metric_store.paths import project_root
from metric_store.specs import load_specs_from_file
from metric_store.store import MetricStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="metric-store",
        description="Bi-temporal feature store for versioned analytics metrics.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser(
        "demo", help="Generate 90-day bi-temporal data and run evaluations."
    )
    p_demo.add_argument("--json", action="store_true")

    p_reg = sub.add_parser(
        "register", help="Register metric specs from a YAML or TOML file."
    )
    p_reg.add_argument("spec_file", type=Path)
    p_reg.add_argument(
        "--db", type=Path, default=project_root() / "data" / "metric_store.duckdb"
    )

    p_mat = sub.add_parser(
        "materialize", help="Materialize an immutable Parquet snapshot."
    )
    p_mat.add_argument("name")
    p_mat.add_argument("--version", type=int, default=1)
    p_mat.add_argument("--start", required=True)
    p_mat.add_argument("--end", required=True)
    p_mat.add_argument("--as-of", required=True)
    p_mat.add_argument(
        "--db", type=Path, default=project_root() / "data" / "metric_store.duckdb"
    )

    p_q = sub.add_parser("query", help="Query a metric at a point in time.")
    p_q.add_argument("name")
    p_q.add_argument("--version", type=int, default=1)
    p_q.add_argument("--start", required=True)
    p_q.add_argument("--end", required=True)
    p_q.add_argument("--as-of", required=True)
    p_q.add_argument("--source", choices=["auto", "live", "snapshot"], default="auto")
    p_q.add_argument(
        "--db", type=Path, default=project_root() / "data" / "metric_store.duckdb"
    )

    p_dt = sub.add_parser("diff-time", help="Compare two as_of timestamps.")
    p_dt.add_argument("name")
    p_dt.add_argument("--version", type=int, default=1)
    p_dt.add_argument("--start", required=True)
    p_dt.add_argument("--end", required=True)
    p_dt.add_argument("--as-of-a", required=True)
    p_dt.add_argument("--as-of-b", required=True)
    p_dt.add_argument(
        "--db", type=Path, default=project_root() / "data" / "metric_store.duckdb"
    )

    p_dv = sub.add_parser(
        "diff-versions", help="Compare two metric versions on one as_of."
    )
    p_dv.add_argument("name")
    p_dv.add_argument("--version-a", type=int, default=1)
    p_dv.add_argument("--version-b", type=int, default=2)
    p_dv.add_argument("--start", required=True)
    p_dv.add_argument("--end", required=True)
    p_dv.add_argument("--as-of", required=True)
    p_dv.add_argument(
        "--db", type=Path, default=project_root() / "data" / "metric_store.duckdb"
    )

    p_snaps = sub.add_parser("snapshots", help="List materialized snapshots.")
    p_snaps.add_argument("--name", default=None)
    p_snaps.add_argument(
        "--db", type=Path, default=project_root() / "data" / "metric_store.duckdb"
    )

    p_serve = sub.add_parser("serve", help="Start the FastAPI explorer.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.cmd == "demo":
        report = run_demo()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                "Demo complete. Wrote results/evaluation.json and results/evaluation.md"
            )
        return 0
    if args.cmd == "register":
        store = MetricStore(args.db)
        specs = load_specs_from_file(args.spec_file)
        for s in specs:
            store.register_spec(s)
        print(f"Registered {len(specs)} metric specs.")
        return 0
    if args.cmd == "materialize":
        store = MetricStore(args.db)
        res = store.materialize(
            args.name,
            args.version,
            date.fromisoformat(args.start),
            date.fromisoformat(args.end),
            datetime.fromisoformat(args.as_of),
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "query":
        store = MetricStore(args.db)
        res = store.query(
            args.name,
            args.version,
            date.fromisoformat(args.start),
            date.fromisoformat(args.end),
            datetime.fromisoformat(args.as_of),
            source=args.source,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "diff-time":
        store = MetricStore(args.db)
        res = store.diff_time(
            args.name,
            args.version,
            date.fromisoformat(args.start),
            date.fromisoformat(args.end),
            datetime.fromisoformat(args.as_of_a),
            datetime.fromisoformat(args.as_of_b),
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "diff-versions":
        store = MetricStore(args.db)
        res = store.diff_versions(
            args.name,
            args.version_a,
            args.version_b,
            date.fromisoformat(args.start),
            date.fromisoformat(args.end),
            datetime.fromisoformat(args.as_of),
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "snapshots":
        store = MetricStore(args.db)
        print(json.dumps(store.list_snapshots(args.name), indent=2))
        return 0
    if args.cmd == "serve":
        uvicorn.run("metric_store.server:app", host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
