"""Fair per-tenant result cache with SWR, single-flight coalescing, and global LRU baseline."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

CacheStatus = Literal["HIT", "STALE_HIT", "MISS"]


@dataclass
class CacheEntry:
    """Cached query result with freshness, stale-while-revalidate, and tenant generation."""

    tenant_id: str
    cache_key: tuple[str, str]
    value: Any
    size_bytes: int
    created_at: float
    fresh_until: float
    stale_until: float
    generation: int


def estimate_bytes(value: Any) -> int:
    return len(json.dumps(value, default=str).encode("utf-8"))


class NaiveGlobalLRUCache:
    """Unfair global LRU cache baseline where one noisy tenant can evict everyone else."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[tuple[str, str], CacheEntry] = OrderedDict()
        self._total_bytes = 0
        self.evictions = 0
        self._lock = threading.Lock()

    def get(
        self, tenant_id: str, sql_hash: str, current_generation: int = 0
    ) -> tuple[CacheStatus, Any | None]:
        key = (tenant_id, sql_hash)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return "MISS", None
            now = time.monotonic()
            if entry.generation == current_generation and now <= entry.fresh_until:
                self._entries.move_to_end(key)
                return "HIT", entry.value
            if now <= entry.stale_until:
                self._entries.move_to_end(key)
                return "STALE_HIT", entry.value
            self._remove_locked(key)
            return "MISS", None

    def put(
        self,
        tenant_id: str,
        sql_hash: str,
        value: Any,
        fresh_ttl: float = 30.0,
        stale_ttl: float = 120.0,
        generation: int = 0,
    ) -> None:
        key = (tenant_id, sql_hash)
        size = estimate_bytes(value)
        if size > self.max_bytes:
            return
        now = time.monotonic()
        entry = CacheEntry(
            tenant_id=tenant_id,
            cache_key=key,
            value=value,
            size_bytes=size,
            created_at=now,
            fresh_until=now + fresh_ttl,
            stale_until=now + fresh_ttl + stale_ttl,
            generation=generation,
        )
        with self._lock:
            if key in self._entries:
                self._remove_locked(key)
            self._entries[key] = entry
            self._total_bytes += size
            while self._total_bytes > self.max_bytes and len(self._entries) > 1:
                old_k, old_e = self._entries.popitem(last=False)
                if old_k == key:
                    self._entries[old_k] = old_e
                    break
                self._total_bytes -= old_e.size_bytes
                self.evictions += 1

    def _remove_locked(self, key: tuple[str, str]) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._total_bytes -= old.size_bytes


class FairTenantCache:
    """Per-tenant quota-isolated LRU cache with SWR and single-flight deduplication."""

    def __init__(self, global_max_bytes: int = 4 * 1024 * 1024) -> None:
        self.global_max_bytes = global_max_bytes
        self._entries: OrderedDict[tuple[str, str], CacheEntry] = OrderedDict()
        self._tenant_bytes: dict[str, int] = {}
        self._tenant_reserved: dict[str, int] = {}
        self._tenant_max: dict[str, int] = {}
        self._total_bytes = 0
        self._lock = threading.Lock()
        self._inflight: dict[tuple[str, str], Future[Any]] = {}
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mt-swr")
        self.evictions_by_tenant: dict[str, int] = {}
        self.single_flight_coalesced = 0

    def configure_tenant(
        self, tenant_id: str, reserved_bytes: int, max_bytes: int
    ) -> None:
        with self._lock:
            self._tenant_reserved[tenant_id] = reserved_bytes
            self._tenant_max[tenant_id] = max_bytes
            self._tenant_bytes.setdefault(tenant_id, 0)

    def tenant_usage(self, tenant_id: str) -> int:
        with self._lock:
            return self._tenant_bytes.get(tenant_id, 0)

    def get(
        self,
        tenant_id: str,
        sql_hash: str,
        current_generation: int = 0,
        allow_stale: bool = True,
    ) -> tuple[CacheStatus, Any | None]:
        key = (tenant_id, sql_hash)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return "MISS", None
            now = time.monotonic()
            if entry.generation == current_generation and now <= entry.fresh_until:
                self._entries.move_to_end(key)
                return "HIT", entry.value
            if allow_stale and now <= entry.stale_until:
                self._entries.move_to_end(key)
                return "STALE_HIT", entry.value
            self._remove_locked(key)
            return "MISS", None

    def put(
        self,
        tenant_id: str,
        sql_hash: str,
        value: Any,
        fresh_ttl: float = 30.0,
        stale_ttl: float = 120.0,
        generation: int = 0,
    ) -> None:
        key = (tenant_id, sql_hash)
        size = estimate_bytes(value)
        t_max = self._tenant_max.get(tenant_id, self.global_max_bytes)
        if size > min(t_max, self.global_max_bytes):
            return

        now = time.monotonic()
        entry = CacheEntry(
            tenant_id=tenant_id,
            cache_key=key,
            value=value,
            size_bytes=size,
            created_at=now,
            fresh_until=now + fresh_ttl,
            stale_until=now + fresh_ttl + stale_ttl,
            generation=generation,
        )
        with self._lock:
            if key in self._entries:
                self._remove_locked(key)

            # 1. Enforce this tenant's own max_bytes cap first
            while self._tenant_bytes.get(tenant_id, 0) + size > t_max:
                if not self._evict_oldest_for_tenant_locked(tenant_id):
                    break

            # 2. Enforce global cap by evicting from tenants ABOVE their reserved quota first
            while self._total_bytes + size > self.global_max_bytes and self._entries:
                evicted = self._evict_over_reserved_locked(prefer_tenant=tenant_id)
                if not evicted and not self._evict_oldest_for_tenant_locked(tenant_id):
                    # Fallback: evict oldest entry from global LRU
                    old_k, _ = next(iter(self._entries.items()))
                    self._remove_locked(old_k)
                    self.evictions_by_tenant[old_k[0]] = (
                        self.evictions_by_tenant.get(old_k[0], 0) + 1
                    )

            self._entries[key] = entry
            self._tenant_bytes[tenant_id] = self._tenant_bytes.get(tenant_id, 0) + size
            self._total_bytes += size

    def run_single_flight(
        self, tenant_id: str, sql_hash: str, fn: Callable[[], Any]
    ) -> tuple[Any, bool]:
        """Execute fn once for concurrent callers on the same key. Returns (result, was_coalesced)."""
        key = (tenant_id, sql_hash)
        is_leader = False
        with self._lock:
            fut = self._inflight.get(key)
            if fut is None:
                fut = Future()
                self._inflight[key] = fut
                is_leader = True
            else:
                self.single_flight_coalesced += 1

        if is_leader:
            try:
                result = fn()
                fut.set_result(result)
                return result, False
            except BaseException as exc:
                fut.set_exception(exc)
                raise
            finally:
                with self._lock:
                    self._inflight.pop(key, None)
        return fut.result(timeout=30.0), True

    def trigger_background_refresh(
        self, tenant_id: str, sql_hash: str, fn: Callable[[], Any]
    ) -> bool:
        """Schedule a deduplicated background refresh for SWR stale hits."""
        key = (tenant_id, sql_hash)
        with self._lock:
            if key in self._inflight:
                self.single_flight_coalesced += 1
                return False
            fut: Future[Any] = Future()
            self._inflight[key] = fut

        def _worker() -> None:
            try:
                res = fn()
                fut.set_result(res)
            except BaseException as exc:  # noqa: BLE001
                fut.set_exception(exc)
            finally:
                with self._lock:
                    self._inflight.pop(key, None)

        self._executor.submit(_worker)
        return True

    def _evict_oldest_for_tenant_locked(self, tenant_id: str) -> bool:
        for k in list(self._entries.keys()):
            if k[0] == tenant_id:
                self._remove_locked(k)
                self.evictions_by_tenant[tenant_id] = (
                    self.evictions_by_tenant.get(tenant_id, 0) + 1
                )
                return True
        return False

    def _evict_over_reserved_locked(self, prefer_tenant: str) -> bool:
        # Prefer evicting the requesting tenant if it is over its reserved quota,
        # otherwise evict any tenant above its reserved quota.
        candidates = [
            tid
            for tid, used in self._tenant_bytes.items()
            if used > self._tenant_reserved.get(tid, 0)
        ]
        if not candidates:
            return False
        if prefer_tenant in candidates:
            return self._evict_oldest_for_tenant_locked(prefer_tenant)
        for k in list(self._entries.keys()):
            if k[0] in candidates:
                self._remove_locked(k)
                self.evictions_by_tenant[k[0]] = (
                    self.evictions_by_tenant.get(k[0], 0) + 1
                )
                return True
        return False

    def _remove_locked(self, key: tuple[str, str]) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._total_bytes -= old.size_bytes
            self._tenant_bytes[old.tenant_id] = max(
                0, self._tenant_bytes.get(old.tenant_id, 0) - old.size_bytes
            )

    def close(self) -> None:
        self._executor.shutdown(wait=True)
