"""FastAPI server for Privacy-Preserving Analytics Engine."""

from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from dp_analytics.accounting import BudgetExhaustedError, BudgetLedger
from dp_analytics.demo import default_demo_catalog
from dp_analytics.paths import project_root
from dp_analytics.rewriter import SQLDPRewriter, SQLValidationError
from dp_analytics.schema import PrivacyCatalog

app = FastAPI(title="Privacy-Preserving Analytics Engine")
_extra = [h for h in os.environ.get("DP_ANALYTICS_HOSTS", "").split(",") if h]
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "[::1]", *_extra],
)


def _paths() -> tuple[Path, Path, Path]:
    root = project_root()
    db_path = Path(os.environ.get("DP_ANALYTICS_DB", root / "data" / "demo.duckdb"))
    ledger_path = Path(
        os.environ.get("DP_ANALYTICS_LEDGER", root / "data" / "ledger.sqlite")
    )
    spec_path = Path(
        os.environ.get("DP_ANALYTICS_SPEC", root / "data" / "catalog.json")
    )
    return db_path, ledger_path, spec_path


def _load_catalog(spec_path: Path) -> PrivacyCatalog:
    if spec_path.exists():
        return PrivacyCatalog.from_file(spec_path)
    return default_demo_catalog()


class QueryRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=4000)
    epsilon: float = Field(1.0, gt=0.0, le=20.0)
    delta: float = Field(1e-5, gt=0.0, lt=0.1)
    mechanism: Literal["laplace", "discrete_laplace", "gaussian"] = "laplace"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (
        files("dp_analytics").joinpath("static/index.html").read_text(encoding="utf-8")
    )


@app.get("/api/schema")
def get_schema() -> dict:
    _, _, spec_path = _paths()
    cat = _load_catalog(spec_path)
    return {"tables": {k: v.to_dict() for k, v in cat.tables.items()}}


@app.get("/api/budget/{dataset}")
def get_budget(dataset: str) -> dict:
    _, ledger_path, _ = _paths()
    ledger = BudgetLedger(ledger_path)
    return ledger.status(dataset).to_dict()


@app.get("/api/history")
def get_history(dataset: str | None = None, limit: int = 50) -> list[dict]:
    _, ledger_path, _ = _paths()
    ledger = BudgetLedger(ledger_path)
    return ledger.history(dataset=dataset, limit=min(max(limit, 1), 200))


@app.post("/api/query")
def run_query(req: QueryRequest) -> dict:
    db_path, ledger_path, spec_path = _paths()
    if not db_path.exists():
        raise HTTPException(
            404, "Demo database not initialized; run `dp-analytics demo` first."
        )
    catalog = _load_catalog(spec_path)
    ledger = BudgetLedger(ledger_path)
    rewriter = SQLDPRewriter(db_path, catalog, ledger=ledger)
    try:
        res = rewriter.execute(
            req.sql,
            epsilon=req.epsilon,
            delta=req.delta,
            mechanism=req.mechanism,
        )
    except SQLValidationError as exc:
        raise HTTPException(400, str(exc)) from exc
    except BudgetExhaustedError as exc:
        raise HTTPException(429, str(exc)) from exc
    return res.to_dict()
