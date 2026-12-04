"""Tenant registry, HMAC API key verification, and per-tenant DuckDB schema setup."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from typing import Literal

import duckdb

_SLUG_RE = re.compile(r"^[a-z0-9_]{1,32}$")

TIER_QUOTAS: dict[str, tuple[int, int]] = {
    # (reserved_bytes, max_bytes)
    "free": (64 * 1024, 128 * 1024),
    "pro": (256 * 1024, 512 * 1024),
    "enterprise": (1024 * 1024, 2048 * 1024),
}


class AuthError(PermissionError):
    """Raised on missing, invalid, or unknown tenant credentials."""


@dataclass(frozen=True)
class TenantContext:
    """Authenticated tenant identity and cache quota configuration."""

    tenant_id: str
    schema_name: str
    tier: Literal["free", "pro", "enterprise"]
    reserved_bytes: int
    max_bytes: int


def validate_slug(slug: str) -> str:
    if not _SLUG_RE.match(slug):
        raise ValueError(
            f"Invalid tenant slug {slug!r}: must match ^[a-z0-9_]{{1,32}}$"
        )
    return slug


def schema_for_tenant(slug: str) -> str:
    validate_slug(slug)
    return f"tenant_{slug}"


def hash_api_key(api_key: str, pepper: str = "mt-analytics-pepper") -> str:
    return hmac.new(
        pepper.encode("utf-8"),
        api_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class TenantRegistry:
    """In-memory + DuckDB-backed tenant registry with HMAC-SHA256 API key auth."""

    def __init__(self, pepper: str = "mt-analytics-pepper") -> None:
        self._pepper = pepper
        self._tenants: dict[str, TenantContext] = {}
        self._key_hashes: dict[str, str] = {}  # tenant_id -> hmac_hex

    def register(
        self,
        tenant_id: str,
        api_key: str,
        tier: Literal["free", "pro", "enterprise"] = "pro",
        reserved_bytes: int | None = None,
        max_bytes: int | None = None,
    ) -> TenantContext:
        validate_slug(tenant_id)
        if not api_key or len(api_key) < 8:
            raise ValueError("API key must be at least 8 characters")
        default_res, default_max = TIER_QUOTAS[tier]
        ctx = TenantContext(
            tenant_id=tenant_id,
            schema_name=schema_for_tenant(tenant_id),
            tier=tier,
            reserved_bytes=reserved_bytes
            if reserved_bytes is not None
            else default_res,
            max_bytes=max_bytes if max_bytes is not None else default_max,
        )
        self._tenants[tenant_id] = ctx
        self._key_hashes[tenant_id] = hash_api_key(api_key, self._pepper)
        return ctx

    def authenticate(self, token: str | None) -> TenantContext:
        if not token:
            raise AuthError("Missing Bearer token")
        candidate = hash_api_key(token, self._pepper)
        matched_id: str | None = None
        for tid, expected in self._key_hashes.items():
            if hmac.compare_digest(candidate, expected):
                matched_id = tid
        if matched_id is None:
            raise AuthError("Invalid API token")
        return self._tenants[matched_id]

    def get(self, tenant_id: str) -> TenantContext | None:
        return self._tenants.get(tenant_id)

    def all_tenants(self) -> list[TenantContext]:
        return list(self._tenants.values())


def init_tenant_schema(conn: duckdb.DuckDBPyConnection, schema_name: str) -> None:
    """Create isolated schema, base tables, and materialized view tables for a tenant."""
    if not schema_name.startswith("tenant_") or not _SLUG_RE.match(schema_name[7:]):
        raise ValueError(f"Unsafe schema name: {schema_name!r}")
    s = f'"{schema_name}"'
    conn.execute(f"CREATE SCHEMA IF NOT EXISTS {s}")
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {s}.orders (
            order_id BIGINT PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_date DATE NOT NULL,
            region VARCHAR NOT NULL,
            category VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            quantity INTEGER NOT NULL,
            revenue DOUBLE NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {s}.customers (
            customer_id INTEGER PRIMARY KEY,
            segment VARCHAR NOT NULL,
            signup_date DATE NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {s}.mv_daily_region_category (
            order_date DATE NOT NULL,
            region VARCHAR NOT NULL,
            category VARCHAR NOT NULL,
            order_count BIGINT NOT NULL,
            total_quantity BIGINT NOT NULL,
            total_revenue DOUBLE NOT NULL,
            PRIMARY KEY (order_date, region, category)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {s}.mv_monthly_status (
            order_month DATE NOT NULL,
            status VARCHAR NOT NULL,
            order_count BIGINT NOT NULL,
            total_revenue DOUBLE NOT NULL,
            PRIMARY KEY (order_month, status)
        )
        """
    )
