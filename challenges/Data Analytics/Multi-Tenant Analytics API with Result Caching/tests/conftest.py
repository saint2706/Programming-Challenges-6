"""Shared pytest fixtures for Multi-Tenant Analytics API tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from mt_analytics.engine import MultiTenantEngine
from mt_analytics.tenants import TenantContext, TenantRegistry


@pytest.fixture
def registry() -> TenantRegistry:
    reg = TenantRegistry()
    reg.register(
        "acme", "acme-secret-key-1234", tier="pro", reserved_bytes=4096, max_bytes=8192
    )
    reg.register(
        "globex",
        "globex-secret-key-5678",
        tier="free",
        reserved_bytes=4096,
        max_bytes=8192,
    )
    return reg


@pytest.fixture
def engine(tmp_path: Path, registry: TenantRegistry) -> MultiTenantEngine:
    eng = MultiTenantEngine(
        tmp_path / "mt_test.duckdb", registry, fresh_ttl=0.2, stale_ttl=10.0
    )
    acme = registry.get("acme")
    globex = registry.get("globex")
    assert acme is not None and globex is not None
    eng.ingest_orders(
        acme,
        [
            (1, 10, "2026-01-15", "North", "Electronics", "completed", 2, 100.0),
            (2, 11, "2026-01-16", "North", "Electronics", "completed", 1, 50.0),
            (3, 12, "2026-02-01", "South", "Home", "refunded", 3, 150.0),
        ],
    )
    eng.ingest_orders(
        globex,
        [
            (1, 99, "2026-01-15", "West", "Books", "completed", 5, 999.0),
        ],
    )
    yield eng
    eng.close()


@pytest.fixture
def acme_ctx(registry: TenantRegistry) -> TenantContext:
    ctx = registry.get("acme")
    assert ctx is not None
    return ctx


@pytest.fixture
def globex_ctx(registry: TenantRegistry) -> TenantContext:
    ctx = registry.get("globex")
    assert ctx is not None
    return ctx
