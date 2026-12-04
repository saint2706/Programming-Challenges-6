"""Multi-tenant analytics API with per-tenant DuckDB schemas, MV rewriting, and fair SWR caching."""

from mt_analytics.cache import CacheStatus, FairTenantCache, NaiveGlobalLRUCache
from mt_analytics.engine import MultiTenantEngine
from mt_analytics.rewriter import MVQueryRewriter, SQLSecurityError
from mt_analytics.tenants import AuthError, TenantContext, TenantRegistry

__all__ = [
    "AuthError",
    "CacheStatus",
    "FairTenantCache",
    "MVQueryRewriter",
    "MultiTenantEngine",
    "NaiveGlobalLRUCache",
    "SQLSecurityError",
    "TenantContext",
    "TenantRegistry",
]
