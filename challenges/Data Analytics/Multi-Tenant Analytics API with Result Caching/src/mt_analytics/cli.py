"""CLI for Multi-Tenant Analytics API with Result Caching."""

from __future__ import annotations

import argparse
import json

import uvicorn

from mt_analytics.demo import run_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mt-analytics",
        description="Multi-tenant DuckDB analytics API with MV rewriting and fair SWR caching.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser(
        "demo", help="Seed 4 tenants and run MV/cache/security benchmarks."
    )
    p_demo.add_argument("--json", action="store_true")

    p_serve = sub.add_parser("serve", help="Start the FastAPI multi-tenant server.")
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
    if args.cmd == "serve":
        uvicorn.run("mt_analytics.server:app", host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
