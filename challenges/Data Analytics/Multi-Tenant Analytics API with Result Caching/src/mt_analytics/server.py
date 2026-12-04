"""FastAPI server for Multi-Tenant Analytics API with Bearer auth and TrustedHostMiddleware."""

from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mt_analytics.engine import MultiTenantEngine
from mt_analytics.paths import project_root
from mt_analytics.rewriter import SQLSecurityError
from mt_analytics.tenants import AuthError, TenantContext, TenantRegistry

app = FastAPI(title="Multi-Tenant Analytics API")
_extra = [h for h in os.environ.get("MT_ANALYTICS_HOSTS", "").split(",") if h]
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "[::1]", *_extra],
)

_STATE: dict[str, MultiTenantEngine | TenantRegistry] = {}


def get_registry() -> TenantRegistry:
    reg = _STATE.get("registry")
    if isinstance(reg, TenantRegistry):
        return reg
    reg = TenantRegistry()
    # Default demo tenants when launched directly via `mt-analytics serve`
    reg.register("acme", "acme-secret-key-1234", tier="pro")
    reg.register("globex", "globex-secret-key-5678", tier="free")
    reg.register("heavycorp", "heavy-secret-key-9012", tier="enterprise")
    _STATE["registry"] = reg
    return reg


def get_engine() -> MultiTenantEngine:
    eng = _STATE.get("engine")
    if isinstance(eng, MultiTenantEngine):
        return eng
    db_path = Path(
        os.environ.get("MT_ANALYTICS_DB", project_root() / "data" / "mt_demo.duckdb")
    )
    db_path.parent.mkdir(parents=True, exist_ok=True)
    eng = MultiTenantEngine(db_path, get_registry())
    _STATE["engine"] = eng
    return eng


def configure_runtime(engine: MultiTenantEngine, registry: TenantRegistry) -> None:
    _STATE["engine"] = engine
    _STATE["registry"] = registry


def _current_tenant(
    authorization: Annotated[str | None, Header()] = None,
) -> TenantContext:
    reg = get_registry()
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing or malformed Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        return reg.authenticate(token)
    except AuthError as exc:
        raise HTTPException(401, str(exc)) from exc


class QueryRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=4000)
    bypass_cache: bool = False
    allow_stale: bool = True


class OrderItem(BaseModel):
    order_id: int
    customer_id: int
    order_date: str
    region: str
    category: str
    status: str
    quantity: int
    revenue: float


class IngestRequest(BaseModel):
    orders: list[OrderItem] = Field(..., min_length=1, max_length=5000)
    refresh_mvs: bool = True


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (
        files("mt_analytics").joinpath("static/index.html").read_text(encoding="utf-8")
    )


@app.post("/api/query")
def query_endpoint(
    req: QueryRequest,
    ctx: Annotated[TenantContext, Depends(_current_tenant)],
) -> dict:
    engine = get_engine()
    try:
        res = engine.query(
            ctx,
            req.sql,
            bypass_cache=req.bypass_cache,
            allow_stale=req.allow_stale,
        )
    except SQLSecurityError as exc:
        raise HTTPException(403, str(exc)) from exc
    return res.to_dict()


@app.post("/api/ingest")
def ingest_endpoint(
    req: IngestRequest,
    ctx: Annotated[TenantContext, Depends(_current_tenant)],
) -> dict:
    engine = get_engine()
    rows = [
        (
            o.order_id,
            o.customer_id,
            o.order_date,
            o.region,
            o.category,
            o.status,
            o.quantity,
            o.revenue,
        )
        for o in req.orders
    ]
    inserted = engine.ingest_orders(ctx, rows, refresh_mvs=req.refresh_mvs)
    return {"tenant_id": ctx.tenant_id, "inserted": inserted}


@app.post("/api/mvs/refresh")
def refresh_endpoint(ctx: Annotated[TenantContext, Depends(_current_tenant)]) -> dict:
    engine = get_engine()
    engine.refresh_mvs(ctx)
    return {"tenant_id": ctx.tenant_id, "status": "refreshed"}


@app.get("/api/stats")
def stats_endpoint(ctx: Annotated[TenantContext, Depends(_current_tenant)]) -> dict:
    engine = get_engine()
    return engine.stats(ctx)
