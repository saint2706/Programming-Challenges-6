"""Deterministic 90-day bi-temporal demo, time-travel & version diffs, and snapshot parity."""

from __future__ import annotations

import json
import random
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from metric_store.paths import project_root
from metric_store.specs import ImmutableVersionError, MetricSpec, load_specs_from_file
from metric_store.store import MetricStore


def build_demo_dataset(store: MetricStore, seed: int = 42) -> tuple[int, int]:
    """Generate 90 days of orders & events with late arrivals, delayed refunds, and Day-40 restatement."""
    rng = random.Random(seed)
    start = date(2026, 1, 1)
    regions = ("North", "South", "East", "West")
    plans = ("free", "pro", "enterprise")

    order_rows: list[tuple[Any, ...]] = []
    event_rows: list[tuple[Any, ...]] = []

    for day_idx in range(90):
        ev_date = start + timedelta(days=day_idx)
        ev_ts = datetime.combine(ev_date, datetime.min.time()) + timedelta(hours=12)

        # 60 orders per day
        for j in range(60):
            rid = f"ord_{day_idx:03d}_{j:03d}"
            acc = f"acc_{rng.randint(1, 400):04d}"
            reg = rng.choice(regions)
            plan = rng.choice(plans)
            gross = round(rng.uniform(40.0, 300.0), 2)
            # Initial ingestion arrives within 0..2 days
            ing_ts = ev_ts + timedelta(days=rng.randint(0, 2))
            order_rows.append(
                (
                    rid,
                    acc,
                    reg,
                    plan,
                    "completed",
                    gross,
                    0.0,
                    gross,
                    ev_ts,
                    ing_ts,
                    False,
                )
            )
            # 12% get a delayed refund 5-14 days later
            if rng.random() < 0.12:
                refund = round(gross * rng.uniform(0.3, 1.0), 2)
                ref_ts = ev_ts + timedelta(days=rng.randint(5, 14))
                order_rows.append(
                    (
                        rid,
                        acc,
                        reg,
                        plan,
                        "refunded" if refund == gross else "completed",
                        gross,
                        refund,
                        round(gross - refund, 2),
                        ev_ts,
                        ref_ts,
                        False,
                    )
                )

        # Day-40 billing correction batch: restates 20 orders from Day 15..20
        if day_idx == 40:
            corr_ts = datetime.combine(ev_date, datetime.min.time()) + timedelta(
                hours=18
            )
            for k in range(20):
                rid = f"ord_{15 + (k % 5):03d}_{k:03d}"
                order_rows.append(
                    (
                        rid,
                        f"acc_{(k + 1):04d}",
                        "North",
                        "enterprise",
                        "cancelled",
                        200.0,
                        200.0,
                        0.0,
                        datetime.combine(
                            start + timedelta(days=15 + (k % 5)), datetime.min.time()
                        )
                        + timedelta(hours=12),
                        corr_ts,
                        False,
                    )
                )

        # 180 events per day with 1-7 day mobile arrival lag for 15% of events
        for j in range(180):
            rid = f"evt_{day_idx:03d}_{j:03d}"
            acc = f"acc_{rng.randint(1, 400):04d}"
            reg = rng.choice(regions)
            plan = rng.choice(plans)
            etype = rng.choices(
                ("pageview", "bot_ping", "checkout", "api_call", "export"),
                weights=(0.45, 0.15, 0.15, 0.15, 0.10),
                k=1,
            )[0]
            qual = etype in ("checkout", "api_call", "export")
            lag_days = rng.randint(2, 7) if rng.random() < 0.15 else 0
            ing_ts = ev_ts + timedelta(days=lag_days)
            event_rows.append(
                (
                    rid,
                    acc,
                    reg,
                    plan,
                    etype,
                    qual,
                    f"sess_{day_idx}_{j}",
                    ev_ts,
                    ing_ts,
                    False,
                )
            )

    n_orders = store.ingest_orders(order_rows)
    n_events = store.ingest_events(event_rows)
    return n_orders, n_events


def run_demo(root: Path | None = None) -> dict[str, Any]:
    base = root or project_root()
    data_dir = base / "data"
    results_dir = base / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    db_path = data_dir / "metric_store.duckdb"
    snap_dir = data_dir / "snapshots"
    if db_path.exists():
        db_path.unlink()
    if snap_dir.exists():
        for p in snap_dir.glob("*.parquet"):
            p.unlink()

    store = MetricStore(db_path, snap_dir)
    specs = load_specs_from_file(base / "specs" / "analytics_metrics.yaml")
    for s in specs:
        store.register_spec(s)

    n_orders, n_events = build_demo_dataset(store)

    start_d = date(2026, 1, 1)
    end_d = date(2026, 2, 15)
    as_of_30 = datetime(2026, 1, 31, 0, 0, 0)
    as_of_45 = datetime(2026, 2, 15, 0, 0, 0)

    # Materialize snapshots at Day 30 and Day 45
    snap_rev_v2 = store.materialize("net_revenue_7d", 2, start_d, end_d, as_of_45)
    snap_act_v2 = store.materialize("active_accounts_7d", 2, start_d, end_d, as_of_45)

    # Snapshot vs live compute latency (1 warmup + median of 5 runs) & exact parity
    live_res = store.query("net_revenue_7d", 2, start_d, end_d, as_of_45, source="live")
    live_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        store.query("net_revenue_7d", 2, start_d, end_d, as_of_45, source="live")
        live_times.append((time.perf_counter() - t0) * 1000.0)
    live_ms = sorted(live_times)[2]

    snap_res = store.query(
        "net_revenue_7d", 2, start_d, end_d, as_of_45, source="snapshot"
    )
    snap_times = []
    for _ in range(5):
        t1 = time.perf_counter()
        store.query("net_revenue_7d", 2, start_d, end_d, as_of_45, source="snapshot")
        snap_times.append((time.perf_counter() - t1) * 1000.0)
    snap_ms = sorted(snap_times)[2]

    max_parity_diff = max(
        abs((lr["metric_value"] or 0.0) - (sr["metric_value"] or 0.0))
        for lr, sr in zip(live_res["rows"], snap_res["rows"], strict=True)
    )

    # Time-travel diff: Day 30 vs Day 45 over Jan 1..Jan 30 (pure restatement + late-arrival drift)
    t_diff_rev = store.diff_time(
        "net_revenue_7d", 2, date(2026, 1, 1), date(2026, 1, 30), as_of_30, as_of_45
    )
    t_diff_act = store.diff_time(
        "active_accounts_7d", 2, date(2026, 1, 1), date(2026, 1, 30), as_of_30, as_of_45
    )

    # Version diff on frozen as_of_45: v1 vs v2
    v_diff_rev = store.diff_versions("net_revenue_7d", 1, 2, start_d, end_d, as_of_45)
    v_diff_act = store.diff_versions(
        "active_accounts_7d", 1, 2, start_d, end_d, as_of_45
    )
    v_diff_aov = store.diff_versions("daily_aov", 1, 2, start_d, end_d, as_of_45)

    # Immutability check: mutating v1 must raise ImmutableVersionError
    immutability_blocked = False
    try:
        mutated = MetricSpec(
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
        store.register_spec(mutated)
    except ImmutableVersionError:
        immutability_blocked = True

    report: dict[str, Any] = {
        "dataset": {
            "order_log_rows": n_orders,
            "event_log_rows": n_events,
            "registered_metric_versions": len(specs),
        },
        "snapshot_parity": {
            "snapshots_materialized": [
                snap_rev_v2["snapshot_id"],
                snap_act_v2["snapshot_id"],
            ],
            "live_ms": round(live_ms, 3),
            "snapshot_ms": round(snap_ms, 3),
            "max_parity_diff": round(max_parity_diff, 10),
        },
        "time_travel_diffs": {
            "net_revenue_7d_v2": {
                "late_arrivals": t_diff_rev["late_arrivals"],
                "revisions": t_diff_rev["revisions"],
                "changed_points": t_diff_rev["changed_points"],
                "max_abs_drift": t_diff_rev["max_abs_drift"],
            },
            "active_accounts_7d_v2": {
                "late_arrivals": t_diff_act["late_arrivals"],
                "revisions": t_diff_act["revisions"],
                "changed_points": t_diff_act["changed_points"],
                "max_abs_drift": t_diff_act["max_abs_drift"],
            },
        },
        "version_diffs_frozen_as_of": {
            "net_revenue_7d_v1_vs_v2": {
                "mean_delta": v_diff_rev["mean_delta"],
                "max_abs_delta": v_diff_rev["max_abs_delta"],
            },
            "active_accounts_7d_v1_vs_v2": {
                "mean_delta": v_diff_act["mean_delta"],
                "max_abs_delta": v_diff_act["max_abs_delta"],
            },
            "daily_aov_v1_vs_v2": {
                "mean_delta": v_diff_aov["mean_delta"],
                "max_abs_delta": v_diff_aov["max_abs_delta"],
            },
        },
        "immutability_enforced": immutability_blocked,
    }

    (results_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# Feature Store for Analytics Metrics — Evaluation",
        "",
        (
            f"Seeded `{n_orders}` order log rows and `{n_events}` event log rows across 90 days "
            f"with 8 registered metric versions."
        ),
        "",
        "## Snapshot Materialization & Parity",
        "",
        f"- Live compute latency: `{live_ms:.3f} ms` vs Parquet snapshot read: `{snap_ms:.3f} ms`",
        f"- Max numeric parity diff: `{max_parity_diff:.2e}`",
        f"- Immutable version overwrite blocked: `{immutability_blocked}`",
        "",
        "## Time-Travel Diffs (Jan 1–30 evaluated at Day 30 vs Day 45)",
        "",
        "| Metric | Late Arrivals | Revisions | Changed Points | Max Abs Drift |",
        "| ------ | ------------- | --------- | -------------- | ------------- |",
        (
            f"| `net_revenue_7d` v2 | {t_diff_rev['late_arrivals']} | {t_diff_rev['revisions']} | "
            f"{t_diff_rev['changed_points']} | {t_diff_rev['max_abs_drift']} |"
        ),
        (
            f"| `active_accounts_7d` v2 | {t_diff_act['late_arrivals']} | {t_diff_act['revisions']} | "
            f"{t_diff_act['changed_points']} | {t_diff_act['max_abs_drift']} |"
        ),
        "",
        "## Version Diffs on Frozen Knowledge State (Day 45)",
        "",
        "| Metric | Mean Delta (v2 - v1) | Max Abs Delta |",
        "| ------ | -------------------- | ------------- |",
        f"| `net_revenue_7d` | {v_diff_rev['mean_delta']} | {v_diff_rev['max_abs_delta']} |",
        f"| `active_accounts_7d` | {v_diff_act['mean_delta']} | {v_diff_act['max_abs_delta']} |",
        f"| `daily_aov` | {v_diff_aov['mean_delta']} | {v_diff_aov['max_abs_delta']} |",
    ]

    (results_dir / "evaluation.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return report
