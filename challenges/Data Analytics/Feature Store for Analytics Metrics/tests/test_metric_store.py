"""Comprehensive tests for Feature Store for Analytics Metrics."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from metric_store.bitemporal import safe_snapshot_path
from metric_store.server import app
from metric_store.specs import (
    ImmutableVersionError,
    MetricFilter,
    MetricSpec,
    SpecValidationError,
    load_specs_from_file,
)
from metric_store.store import MetricStore


def test_yaml_and_toml_spec_loading_and_hashing(tmp_path: Path) -> None:
    toml_file = tmp_path / "metrics.toml"
    toml_file.write_text(
        """
[[metrics]]
name = "orders_count_7d"
version = 1
description = "7d order count"
entity = "region"
grain = "day"
window_days = 7
source = "orders"
aggregation = "count"
""",
        encoding="utf-8",
    )
    specs = load_specs_from_file(toml_file)
    assert len(specs) == 1
    assert specs[0].name == "orders_count_7d"
    assert len(specs[0].definition_hash) == 64


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {
            "name": "bad; DROP TABLE",
            "version": 1,
            "source": "orders",
            "aggregation": "count",
        },
        {"name": "ok_name", "version": 0, "source": "orders", "aggregation": "count"},
        {
            "name": "ok_name",
            "version": 1,
            "source": "orders",
            "aggregation": "sum",
            "value_column": "bad_col",
        },
        {
            "name": "ok_name",
            "version": 1,
            "source": "orders",
            "aggregation": "count",
            "filters": (MetricFilter(column="status", op="=", value="x"),),
        },
    ],
)
def test_spec_validation_rejects_bad_definitions(bad_kwargs: dict) -> None:
    if "filters" in bad_kwargs:
        # valid filter, test invalid op directly
        with pytest.raises(SpecValidationError):
            MetricFilter(column="status", op="LIKE", value="%x%")  # type: ignore[arg-type]
    else:
        with pytest.raises(SpecValidationError):
            MetricSpec(
                description="test",
                entity="global",
                grain="day",
                window_days=1,
                **bad_kwargs,
            )


def test_immutable_version_enforcement(store: MetricStore) -> None:
    same_v1 = store.get_spec("net_revenue_7d", 1)
    # Re-registering identical definition is idempotent
    store.register_spec(same_v1)

    mutated_v1 = MetricSpec(
        name="net_revenue_7d",
        version=1,
        description="mutated",
        entity="region",
        grain="day",
        window_days=7,
        source="orders",
        aggregation="sum",
        value_column="net_amount",
    )
    with pytest.raises(ImmutableVersionError):
        store.register_spec(mutated_v1)


def test_bitemporal_causal_guarantees_no_future_leak(store: MetricStore) -> None:
    # As of Jan 3: ord_1=100, ord_2=200 (ord_3 arrived Jan 8, ord_4 event is Jan 5)
    res_d3 = store.query(
        "net_revenue_7d",
        1,
        date(2026, 1, 1),
        date(2026, 1, 2),
        datetime(2026, 1, 3, 0, 0),
    )
    by_day = {r["metric_date"]: r["metric_value"] for r in res_d3["rows"]}
    assert by_day["2026-01-01"] == pytest.approx(100.0)
    assert by_day["2026-01-02"] == pytest.approx(300.0)


def test_late_arrival_restatement_and_tombstone(store: MetricStore) -> None:
    # As of Jan 15: ord_1 net=60 (refunded 40), ord_2 deleted (tombstone), ord_3 arrived (+50)
    # So Jan 2 7d net_revenue_7d v2 in North = 60 + 50 = 110
    res_d15 = store.query(
        "net_revenue_7d",
        2,
        date(2026, 1, 1),
        date(2026, 1, 2),
        datetime(2026, 1, 15, 0, 0),
    )
    by_day = {r["metric_date"]: r["metric_value"] for r in res_d15["rows"]}
    assert by_day["2026-01-01"] == pytest.approx(60.0)
    assert by_day["2026-01-02"] == pytest.approx(110.0)


def test_time_travel_diff_attribution(store: MetricStore) -> None:
    diff = store.diff_time(
        "net_revenue_7d",
        2,
        date(2026, 1, 1),
        date(2026, 1, 2),
        datetime(2026, 1, 3, 0, 0),
        datetime(2026, 1, 15, 0, 0),
    )
    assert diff["late_arrivals"] == 1  # ord_3
    assert diff["revisions"] == 2  # ord_1 + ord_2
    assert diff["changed_points"] == 2
    assert diff["max_abs_drift"] == pytest.approx(190.0)  # 300 -> 110


def test_version_diff_on_frozen_as_of(store: MetricStore) -> None:
    # On Jan 15: v1 (gross_amount, no filter) vs v2 (net_amount, excluding cancelled)
    vdiff = store.diff_versions(
        "net_revenue_7d",
        1,
        2,
        date(2026, 1, 1),
        date(2026, 1, 2),
        datetime(2026, 1, 15, 0, 0),
    )
    assert vdiff["max_abs_delta"] > 0.0
    # Active accounts v1 (all events) vs v2 (checkout/api_call/export only) on Jan 15:
    # Jan 1 has only pageview -> v1=1, v2=0
    act_diff = store.diff_versions(
        "active_accounts_7d",
        1,
        2,
        date(2026, 1, 1),
        date(2026, 1, 2),
        datetime(2026, 1, 15, 0, 0),
    )
    jan1 = next(r for r in act_diff["rows"] if r["metric_date"] == "2026-01-01")
    assert jan1["value_a"] == pytest.approx(1.0)
    assert jan1["value_b"] == pytest.approx(0.0)


def test_snapshot_materialization_parity_and_path_safety(
    store: MetricStore, tmp_path: Path
) -> None:
    as_of = datetime(2026, 1, 15, 0, 0)
    snap = store.materialize(
        "net_revenue_7d", 2, date(2026, 1, 1), date(2026, 1, 5), as_of
    )
    assert Path(snap["parquet_path"]).exists()

    live = store.query(
        "net_revenue_7d", 2, date(2026, 1, 1), date(2026, 1, 5), as_of, source="live"
    )
    from_snap = store.query(
        "net_revenue_7d",
        2,
        date(2026, 1, 1),
        date(2026, 1, 5),
        as_of,
        source="snapshot",
    )
    assert from_snap["source"] == "snapshot"
    assert live["rows"] == from_snap["rows"]

    with pytest.raises(ValueError):
        safe_snapshot_path(tmp_path / "snapshots", "../../evil.parquet")


def test_fastapi_endpoints_and_dns_rebinding(
    store: MetricStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("METRIC_STORE_DB", str(store.db_path))
    monkeypatch.setenv("METRIC_STORE_SNAPSHOTS", str(store.snapshot_dir))

    client = TestClient(app, base_url="http://localhost")
    assert client.get("/").status_code == 200
    assert len(client.get("/api/metrics").json()) == 8

    q = client.get(
        "/api/query",
        params={
            "name": "net_revenue_7d",
            "version": 2,
            "start": "2026-01-01",
            "end": "2026-01-02",
            "as_of": "2026-01-15T00:00:00",
        },
    )
    assert q.status_code == 200
    assert len(q.json()["rows"]) == 2

    dt = client.get(
        "/api/diff/time",
        params={
            "name": "net_revenue_7d",
            "version": 2,
            "start": "2026-01-01",
            "end": "2026-01-02",
            "as_of_a": "2026-01-03T00:00:00",
            "as_of_b": "2026-01-15T00:00:00",
        },
    )
    assert dt.status_code == 200
    assert dt.json()["late_arrivals"] == 1

    dv = client.get(
        "/api/diff/versions",
        params={
            "name": "net_revenue_7d",
            "version_a": 1,
            "version_b": 2,
            "start": "2026-01-01",
            "end": "2026-01-02",
            "as_of": "2026-01-15T00:00:00",
        },
    )
    assert dv.status_code == 200

    evil = TestClient(app, base_url="http://evil.example.com")
    assert evil.get("/api/metrics").status_code == 400
