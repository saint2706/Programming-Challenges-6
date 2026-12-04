"""Typer-free stdlib CLI for the Privacy-Preserving Analytics Engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from dp_analytics.accounting import BudgetLedger
from dp_analytics.demo import default_demo_catalog, run_demo
from dp_analytics.paths import project_root
from dp_analytics.rewriter import SQLDPRewriter
from dp_analytics.schema import PrivacyCatalog


def _load_catalog(spec_path: Path | None) -> PrivacyCatalog:
    if spec_path and spec_path.exists():
        return PrivacyCatalog.from_file(spec_path)
    default_spec = project_root() / "data" / "catalog.json"
    if default_spec.exists():
        return PrivacyCatalog.from_file(default_spec)
    return default_demo_catalog()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dp-analytics",
        description="Differential privacy SQL query rewriter and budget ledger.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Build demo data, run audits & benchmarks.")
    p_demo.add_argument("--json", action="store_true", help="Print full JSON report.")

    p_query = sub.add_parser(
        "query", help="Execute a differentially private SQL query."
    )
    p_query.add_argument("sql", help="SELECT query to run.")
    p_query.add_argument(
        "--db", type=Path, default=project_root() / "data" / "demo.duckdb"
    )
    p_query.add_argument(
        "--ledger", type=Path, default=project_root() / "data" / "ledger.sqlite"
    )
    p_query.add_argument("--spec", type=Path, default=None)
    p_query.add_argument("--epsilon", type=float, default=1.0)
    p_query.add_argument("--delta", type=float, default=1e-5)
    p_query.add_argument(
        "--mechanism",
        choices=["laplace", "discrete_laplace", "gaussian"],
        default="laplace",
    )

    p_budget = sub.add_parser(
        "budget", help="Show remaining privacy budget for a dataset."
    )
    p_budget.add_argument("dataset", nargs="?", default="orders")
    p_budget.add_argument(
        "--ledger", type=Path, default=project_root() / "data" / "ledger.sqlite"
    )

    p_serve = sub.add_parser("serve", help="Start the FastAPI DP Analytics Explorer.")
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

    if args.cmd == "query":
        catalog = _load_catalog(args.spec)
        ledger = BudgetLedger(args.ledger)
        rewriter = SQLDPRewriter(args.db, catalog, ledger=ledger)
        res = rewriter.execute(
            args.sql,
            epsilon=args.epsilon,
            delta=args.delta,
            mechanism=args.mechanism,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.cmd == "budget":
        ledger = BudgetLedger(args.ledger)
        print(json.dumps(ledger.status(args.dataset).to_dict(), indent=2))
        return 0

    if args.cmd == "serve":
        uvicorn.run("dp_analytics.server:app", host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
