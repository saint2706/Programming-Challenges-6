"""FastAPI explorer for bi-temporal metrics, time-travel diffs, and version diffs."""

from __future__ import annotations

import os
from datetime import date, datetime
from importlib.resources import files
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from metric_store.paths import project_root
from metric_store.store import MetricStore

app = FastAPI(title="Feature Store for Analytics Metrics")
_extra = [h for h in os.environ.get("METRIC_STORE_HOSTS", "").split(",") if h]
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "[::1]", *_extra],
)


def _store() -> MetricStore:
    root = project_root()
    db_path = Path(
        os.environ.get("METRIC_STORE_DB", root / "data" / "metric_store.duckdb")
    )
    snap_dir = Path(
        os.environ.get("METRIC_STORE_SNAPSHOTS", db_path.parent / "snapshots")
    )
    return MetricStore(db_path, snap_dir)


def _parse_date(s: str) -> date:
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise HTTPException(400, f"Invalid ISO date: {s!r}") from exc


def _parse_dt(s: str) -> datetime:
    try:
        return datetime.fromisoformat(s)
    except ValueError as exc:
        raise HTTPException(400, f"Invalid ISO timestamp: {s!r}") from exc


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (
        files("metric_store").joinpath("static/index.html").read_text(encoding="utf-8")
    )


@app.get("/api/metrics")
def list_metrics() -> list[dict]:
    return _store().list_specs()


@app.get("/api/snapshots")
def list_snapshots(name: str | None = None) -> list[dict]:
    return _store().list_snapshots(name=name)


@app.get("/api/query")
def query_metric(
    name: str = Query(..., max_length=64),
    version: int = Query(1, ge=1),
    start: str = Query(...),
    end: str = Query(...),
    as_of: str = Query(...),
    source: Literal["auto", "live", "snapshot"] = "auto",
) -> dict:
    try:
        return _store().query(
            name,
            version,
            _parse_date(start),
            _parse_date(end),
            _parse_dt(as_of),
            source=source,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/diff/time")
def diff_time(
    name: str = Query(..., max_length=64),
    version: int = Query(1, ge=1),
    start: str = Query(...),
    end: str = Query(...),
    as_of_a: str = Query(...),
    as_of_b: str = Query(...),
) -> dict:
    try:
        return _store().diff_time(
            name,
            version,
            _parse_date(start),
            _parse_date(end),
            _parse_dt(as_of_a),
            _parse_dt(as_of_b),
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/diff/versions")
def diff_versions(
    name: str = Query(..., max_length=64),
    version_a: int = Query(1, ge=1),
    version_b: int = Query(2, ge=1),
    start: str = Query(...),
    end: str = Query(...),
    as_of: str = Query(...),
) -> dict:
    try:
        return _store().diff_versions(
            name,
            version_a,
            version_b,
            _parse_date(start),
            _parse_date(end),
            _parse_dt(as_of),
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
