import random
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from polymarket_mm.analytics.jumps import count_jumps, find_jumps
from polymarket_mm.analytics.report import build_report
from polymarket_mm.config import Settings
from polymarket_mm.dashboard.app import create_app
from polymarket_mm.dashboard.series import downsample
from polymarket_mm.models import Market
from polymarket_mm.rewards import BookMetrics
from polymarket_mm.scanner.service import ScanOutcome, ScanRow, save_scan
from polymarket_mm.storage.db import connect, connect_readonly
from polymarket_mm.storage.markets import upsert_markets

NOW = 1_800_000_000_000
SEC = 1_000
HOUR = 3_600_000
DAY = 86_400_000
SESSION_START = NOW - 2 * HOUR
DISCONNECT = NOW - HOUR
RECONNECT = DISCONNECT + 60 * SEC
JUMP_2C_TS = SESSION_START + 60 * 30 * SEC
JUMP_5C_TS = RECONNECT + 60 * 30 * SEC
LAST_SNAPSHOT = NOW - 5 * SEC
DENSE_START = NOW - 3_100 * SEC
DENSE_ROWS = 3_000
DENSE_SPIKE_TS = DENSE_START + 1_234 * SEC


def make_settings(db_path, **overrides) -> Settings:
    values = {
        "db_path": db_path,
        "max_spread_multiple": 2,
        "min_volume_24h_usd": 500,
        "snapshot_heartbeat_sec": 30,
        "batch_flush_sec": 2,
        "capital_usd": 200,
        "min_hours_observed": 1,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_market(condition_id, reward_daily=20.0, volume=5_000.0) -> Market:
    return Market(
        condition_id=condition_id,
        question=f"Question {condition_id}?",
        slug=f"market-{condition_id}",
        yes_token=f"yes-{condition_id}",
        no_token=f"no-{condition_id}",
        end_ts_ms=NOW + 30 * DAY,
        reward_daily_usd=reward_daily,
        min_incentive_size=10.0,
        max_incentive_spread=0.04,
        liquidity_usd=10_000.0,
        volume_24h_usd=volume,
    )


def scan_row(market, midpoint, spread, competing) -> ScanRow:
    metrics = BookMetrics(
        best_bid=midpoint - spread / 2,
        best_ask=midpoint + spread / 2,
        midpoint=midpoint,
        spread=spread,
        adjusted_midpoint=midpoint,
        eligible_bid_usd=competing / 2,
        eligible_ask_usd=competing / 2,
        q_bid=10.0,
        q_ask=10.0,
    )
    score = market.reward_daily_usd / max(competing, 1.0)
    return ScanRow(market=market, metrics=metrics, score=score, hours_to_expiry=720.0)


def insert_snapshot(conn, ts_ms, condition_id, midpoint, spread=0.02, bid_usd=100.0, ask_usd=50.0):
    conn.execute(
        "INSERT INTO book_snapshots ("
        "ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, reason, "
        "best_bid, best_ask, midpoint, spread, adjusted_midpoint, "
        "eligible_bid_usd, eligible_ask_usd, q_bid, q_ask, top_bids, top_asks"
        ") VALUES (?, ?, 1, ?, ?, 'change', ?, ?, ?, ?, ?, ?, ?, 10.0, 10.0, '[]', '[]')",
        (
            ts_ms,
            ts_ms,
            condition_id,
            f"yes-{condition_id}",
            midpoint - spread / 2,
            midpoint + spread / 2,
            midpoint,
            spread,
            midpoint,
            bid_usd,
            ask_usd,
        ),
    )


def insert_event(conn, ts_ms, event, asset_id=None):
    conn.execute(
        "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
        "VALUES (?, 1, ?, ?, NULL)",
        (ts_ms, event, asset_id),
    )


def insert_trade(conn, ts_ms, condition_id, asset_id, price, size, side="BUY"):
    conn.execute(
        "INSERT INTO trades (ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, "
        "price, size, side, fee_rate_bps, transaction_hash) "
        "VALUES (?, ?, 1, ?, ?, ?, ?, ?, NULL, 'tx')",
        (ts_ms, ts_ms, condition_id, asset_id, price, size, side),
    )


def c1_midpoint(ts_ms: int) -> float:
    if ts_ms >= JUMP_5C_TS:
        return 0.60
    if ts_ms >= JUMP_2C_TS:
        return 0.53
    return 0.50


def seed(path) -> None:
    """c1 passes the Top N filters and is recorded. c2 is wide, c3 is thin.

    c4 is recorded but missing from the scan, with one snapshot per second.
    """
    c1 = make_market("c1", reward_daily=20.0)
    c2 = make_market("c2", reward_daily=50.0)
    c3 = make_market("c3", reward_daily=5.0, volume=100.0)
    c4 = make_market("c4", reward_daily=8.0)
    outcome = ScanOutcome(
        ts_ms=NOW - 600 * SEC,
        rewarded_count=7,
        rows=[
            scan_row(c2, 0.40, 0.20, 50.0),
            scan_row(c1, 0.50, 0.02, 200.0),
            scan_row(c3, 0.30, 0.02, 100.0),
        ],
        excluded=Counter(),
    )
    with closing(connect(path)) as conn:
        save_scan(conn, outcome)
        with conn:
            upsert_markets(conn, [c4], NOW - 600 * SEC)
            conn.execute(
                "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) "
                "VALUES (1, ?, ?, NULL)",
                (SESSION_START, NOW),
            )
            conn.executemany(
                "INSERT INTO session_markets (session_id, condition_id) VALUES (1, ?)",
                [("c1",), ("c4",)],
            )
            insert_event(conn, SESSION_START, "connected")
            insert_event(conn, DISCONNECT, "disconnected")
            insert_event(conn, RECONNECT, "connected")
            insert_event(conn, RECONNECT + SEC, "resync_requested", "yes-c1")
            for i in range(120):
                ts_ms = SESSION_START + i * 30 * SEC
                insert_snapshot(conn, ts_ms, "c1", c1_midpoint(ts_ms))
            for i in range(118):
                ts_ms = RECONNECT + i * 30 * SEC
                insert_snapshot(conn, ts_ms, "c1", c1_midpoint(ts_ms))
            insert_snapshot(conn, LAST_SNAPSHOT, "c1", 0.60)
            for i in range(DENSE_ROWS):
                ts_ms = DENSE_START + i * SEC
                spike = ts_ms == DENSE_SPIKE_TS
                insert_snapshot(
                    conn,
                    ts_ms,
                    "c4",
                    0.91 if spike else 0.40 + 0.01 * ((i // 300) % 2),
                    spread=0.09 if i == 2_000 else 0.02,
                )
            insert_trade(conn, SESSION_START + 10 * SEC, "c1", "yes-c1", 0.50, 10)
            insert_trade(conn, JUMP_5C_TS + SEC, "c1", "yes-c1", 0.60, 25, side="SELL")
            insert_trade(conn, JUMP_5C_TS + 2 * SEC, "c1", "no-c1", 0.40, 5)
            conn.execute(
                "INSERT INTO reward_rates (ts_ms, condition_id, reward_daily_usd, "
                "min_incentive_size, max_incentive_spread) VALUES (?, 'c1', 20, 10, 0.04)",
                (SESSION_START,),
            )


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("dashboard") / "polymarket.db"
    seed(path)
    return path


def make_client(db_path, now_ms=NOW, **app_options) -> TestClient:
    app = create_app(make_settings(db_path), now_ms=lambda: now_ms, **app_options)
    return TestClient(app, base_url="http://127.0.0.1:8000")


@pytest.fixture
def client(db_path):
    with make_client(db_path) as test_client:
        yield test_client


def by_id(payload) -> dict:
    return {row["condition_id"]: row for row in payload["markets"]}


# --- /api/overview ---------------------------------------------------------------------


def test_overview_summarises_scan_recorder_and_db(client, db_path):
    data = client.get("/api/overview").json()

    assert data["db_path"] == str(db_path.resolve())
    assert data["db_exists"] is True
    assert data["now_ms"] == NOW
    assert data["scan"]["ts_ms"] == NOW - 600 * SEC
    assert data["scan"]["age_sec"] == pytest.approx(600)
    assert data["scan"]["rewarded_count"] == 7
    assert data["scan"]["kept_count"] == 3
    assert data["scan"]["top_n_count"] == 1
    recorder = data["recorder"]
    assert recorder["active"] is True
    assert recorder["status"] == "active"
    assert recorder["last_snapshot_ms"] == LAST_SNAPSHOT
    assert recorder["last_snapshot_age_sec"] == pytest.approx(5)
    assert recorder["markets_monitored"] == 2
    assert recorder["reconnects_24h"] == 1
    assert recorder["disconnects_24h"] == 1


def test_overview_marks_recorder_stopped_when_snapshots_are_old(db_path):
    with make_client(db_path, NOW + 10 * 60 * SEC) as client:
        recorder = client.get("/api/overview").json()["recorder"]

    assert recorder["active"] is False
    assert recorder["status"] == "stopped"
    assert recorder["last_snapshot_ms"] == LAST_SNAPSHOT


def test_overview_ignores_reconnects_older_than_24h(db_path):
    with make_client(db_path, RECONNECT + DAY + SEC) as client:
        recorder = client.get("/api/overview").json()["recorder"]

    assert recorder["reconnects_24h"] == 0
    assert recorder["disconnects_24h"] == 0


def test_endpoints_answer_cleanly_without_a_database(tmp_path):
    missing = tmp_path / "nope" / "polymarket.db"
    with make_client(missing) as client:
        overview = client.get("/api/overview")
        markets = client.get("/api/markets")
        series = client.get("/api/markets/c1/series")

    assert overview.status_code == 200
    assert overview.json()["db_exists"] is False
    assert overview.json()["scan"] is None
    assert overview.json()["recorder"]["status"] == "never"
    assert markets.status_code == 200
    assert markets.json()["markets"] == []
    assert series.status_code == 404
    assert not missing.parent.exists()


def test_zero_byte_database_returns_the_same_empty_state_as_missing(tmp_path):
    empty = tmp_path / "empty.db"
    empty.touch()
    with make_client(empty) as client:
        overview = client.get("/api/overview")
        markets = client.get("/api/markets")
        series = client.get("/api/markets/c1/series")

    assert overview.status_code == 200
    assert overview.json()["db_exists"] is False
    assert overview.json()["scan"] is None
    assert overview.json()["recorder"]["status"] == "never"
    assert markets.status_code == 200
    assert markets.json()["markets"] == []
    assert series.status_code == 404


def test_corrupt_database_still_returns_503(tmp_path):
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is not a sqlite database" * 100)
    with make_client(corrupt) as client:
        assert client.get("/api/overview").status_code == 503
        assert client.get("/api/markets").status_code == 503


def test_overview_follows_the_live_session_when_a_newer_one_has_ended(tmp_path):
    path = tmp_path / "two-sessions.db"
    with closing(connect(path)) as conn, conn:
        upsert_markets(conn, [make_market("long"), make_market("short")], NOW - HOUR)
        conn.execute(
            "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES "
            "(1, ?, ?, NULL), (2, ?, ?, ?)",
            (NOW - HOUR, NOW - 2 * SEC, NOW - 600 * SEC, NOW - 300 * SEC, NOW - 300 * SEC),
        )
        conn.executemany(
            "INSERT INTO session_markets (session_id, condition_id) VALUES (?, ?)",
            [(1, "long"), (2, "short")],
        )
        insert_snapshot(conn, NOW - 3 * SEC, "long", 0.50)
        insert_snapshot(conn, NOW - 301 * SEC, "short", 0.50)
    with make_client(path) as client:
        recorder = client.get("/api/overview").json()["recorder"]

    assert recorder["status"] == "active"
    assert recorder["session_id"] == 1
    assert recorder["markets_monitored"] == 1
    assert recorder["last_snapshot_ms"] == NOW - 3 * SEC


def test_overview_marks_ended_session_stopped_even_with_a_recent_snapshot(tmp_path):
    path = tmp_path / "clean-stop.db"
    with closing(connect(path)) as conn, conn:
        upsert_markets(conn, [make_market("done")], NOW - HOUR)
        conn.execute(
            "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (1, ?, ?, ?)",
            (NOW - HOUR, NOW - SEC, NOW - SEC),
        )
        conn.execute("INSERT INTO session_markets (session_id, condition_id) VALUES (1, 'done')")
        insert_snapshot(conn, NOW - SEC, "done", 0.50)
    with make_client(path) as client:
        recorder = client.get("/api/overview").json()["recorder"]

    assert recorder["active"] is False
    assert recorder["status"] == "stopped"
    assert recorder["session_id"] == 1
    assert recorder["last_snapshot_ms"] == NOW - SEC


def test_overview_is_active_when_a_live_session_has_a_newer_ended_session(tmp_path):
    path = tmp_path / "live-next-ended.db"
    with closing(connect(path)) as conn, conn:
        upsert_markets(conn, [make_market("live"), make_market("ended")], NOW - HOUR)
        conn.execute(
            "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES "
            "(1, ?, ?, NULL), (2, ?, ?, ?)",
            (NOW - 2 * HOUR, NOW - SEC, NOW - HOUR, NOW - 2 * SEC, NOW - 2 * SEC),
        )
        conn.executemany(
            "INSERT INTO session_markets (session_id, condition_id) VALUES (?, ?)",
            [(1, "live"), (2, "ended")],
        )
        insert_snapshot(conn, NOW - 2 * SEC, "ended", 0.50)
        insert_snapshot(conn, NOW - SEC, "live", 0.50)
    with make_client(path) as client:
        recorder = client.get("/api/overview").json()["recorder"]

    assert recorder["active"] is True
    assert recorder["status"] == "active"
    assert recorder["session_id"] == 1
    assert recorder["markets_monitored"] == 1
    assert recorder["last_snapshot_ms"] == NOW - SEC


# --- /api/markets ----------------------------------------------------------------------


def test_markets_default_applies_top_n_filters_and_joins_report(client, db_path):
    data = client.get("/api/markets").json()
    rows = by_id(data)

    assert set(rows) == {"c1", "c4"}
    assert data["scan"]["kept_count"] == 3
    assert data["total"] == 3
    assert data["excluded"] == {"wide_spread": 1, "low_volume": 1}
    assert data["params"] == {
        "include_wide": False,
        "min_vol": 500,
        "max_spread_mult": 2,
        "capital": 200,
        "hours": 24,
    }
    c1 = rows["c1"]
    assert c1["in_scan"] is True
    assert c1["rank"] == 2
    assert c1["url"] == "https://polymarket.com/market/market-c1"
    assert c1["reward_daily_usd"] == 20
    assert c1["competing_usd"] == 200
    assert c1["score"] == pytest.approx(0.1)
    assert c1["spread"] == pytest.approx(0.02)
    assert c1["volume_24h_usd"] == 5_000
    assert c1["hours_to_expiry"] == pytest.approx(720)
    assert c1["top_n_exclusion"] is None
    report = c1["report"]
    assert report["jumps_2c_60s"] == 2
    assert report["jumps_5c_60s"] == 1
    assert report["disconnects"] == 1
    assert 99 < report["uptime_pct"] < 100
    assert report["yield_pct"] > 0
    assert report["verdict"] == "risky"

    with closing(connect_readonly(db_path)) as conn:
        expected = build_report(conn, make_settings(db_path), 24, 200, now_ms=NOW)
    expected_c1 = next(row for row in expected.rows if row.condition_id == "c1")
    assert report == {**asdict(expected_c1), "reasons": list(expected_c1.reasons)}
    assert data["overall_uptime_pct"] == pytest.approx(expected.overall_uptime_pct)


def test_markets_lists_recorded_market_missing_from_the_scan(client):
    c4 = by_id(client.get("/api/markets").json())["c4"]

    assert c4["in_scan"] is False
    assert c4["rank"] is None
    assert c4["score"] is None
    assert c4["reward_daily_usd"] == 8
    assert c4["report"]["snapshots"] == DENSE_ROWS


def test_markets_include_wide_lifts_filters_and_keeps_scan_order(client):
    data = client.get("/api/markets", params={"include_wide": "true"}).json()
    in_scan = [row for row in data["markets"] if row["in_scan"]]

    assert [row["condition_id"] for row in in_scan] == ["c2", "c1", "c3"]
    assert [row["top_n_exclusion"] for row in in_scan] == ["wide_spread", None, "low_volume"]
    assert in_scan[0]["report"] is None
    assert data["excluded"] == {}


def test_markets_min_vol_and_max_spread_mult_override_settings(client):
    thin = by_id(client.get("/api/markets", params={"min_vol": 0}).json())
    wide = by_id(client.get("/api/markets", params={"max_spread_mult": 10}).json())

    assert set(thin) == {"c1", "c3", "c4"}
    assert set(wide) == {"c1", "c2", "c4"}


def test_markets_capital_and_hours_feed_the_report(client):
    small = by_id(client.get("/api/markets", params={"capital": 5}).json())["c1"]["report"]
    recent = by_id(client.get("/api/markets", params={"hours": 0.25}).json())["c1"]["report"]

    assert small["eligible"] is False
    assert small["reason"] == "below_min_size"
    assert recent["jumps_2c_60s"] == 0
    assert recent["observed_hours"] <= 0.25


def test_markets_report_is_computed_once_per_window_and_capital_within_ttl(db_path, monkeypatch):
    calls = []

    def counting(conn, settings, hours, capital, now_ms=None):
        calls.append((hours, capital))
        return build_report(conn, settings, hours, capital, now_ms)

    monkeypatch.setattr("polymarket_mm.dashboard.queries.build_report", counting)
    with make_client(db_path, report_ttl_sec=60) as cached:
        first = cached.get("/api/markets").json()
        # The Top N filters do not touch the report, so they reuse it.
        wide = cached.get("/api/markets", params={"include_wide": "true"}).json()
        cached.get("/api/markets", params={"capital": 50})
    with make_client(db_path, report_ttl_sec=0) as uncached:
        uncached.get("/api/markets")
        uncached.get("/api/markets")

    assert calls == [(24, 200), (24, 50), (24, 200), (24, 200)]
    assert by_id(wide)["c1"]["report"] == by_id(first)["c1"]["report"]
    assert first["window_end_ms"] == NOW
    assert first["window_start_ms"] == NOW - DAY


def test_report_cache_default_ttl_is_a_minute_and_grows_with_slow_compute(db_path, monkeypatch):
    from polymarket_mm.dashboard import app as app_module
    from polymarket_mm.dashboard import queries

    assert app_module.REPORT_TTL_SEC >= 60
    fake_now = [0.0]
    monkeypatch.setattr(
        queries, "time", SimpleNamespace(monotonic=lambda: fake_now[0], time=lambda: 0.0)
    )
    calls = []
    real = queries.build_report

    def slow_report(*args, **kwargs):
        calls.append(1)
        fake_now[0] += 10.0
        return real(*args, **kwargs)

    monkeypatch.setattr(queries, "build_report", slow_report)
    with make_client(db_path) as client:
        first = client.get("/api/markets").json()
        fake_now[0] = 10.0 + 199.0
        second = client.get("/api/markets").json()
        fake_now[0] = 10.0 + 201.0
        client.get("/api/markets")

    assert len(calls) == 2
    assert first["report_compute_ms"] == pytest.approx(10_000.0)
    assert second == first


@pytest.mark.parametrize(
    "params",
    [{"hours": 0}, {"hours": 100_000}, {"capital": 0}, {"max_spread_mult": 0}, {"min_vol": -1}],
)
def test_markets_rejects_out_of_range_params(client, params):
    assert client.get("/api/markets", params=params).status_code == 422


# --- /api/markets/{id}/series ----------------------------------------------------------


def test_series_returns_book_series_jumps_and_trades(client):
    data = client.get("/api/markets/c1/series", params={"hours": 24}).json()
    points = data["points"]

    assert data["market"]["condition_id"] == "c1"
    assert data["market"]["max_incentive_spread"] == pytest.approx(0.04)
    assert data["raw_points"] == 239
    assert data["downsampled"] is False
    assert set(points) == {"ts_ms", "midpoint", "best_bid", "best_ask", "spread", "competing_usd"}
    assert {len(values) for values in points.values()} == {239}
    assert points["ts_ms"] == sorted(points["ts_ms"])
    assert points["ts_ms"][-1] == LAST_SNAPSHOT
    assert points["midpoint"][0] == pytest.approx(0.50)
    assert points["best_bid"][0] == pytest.approx(0.49)
    assert points["best_ask"][0] == pytest.approx(0.51)
    assert points["spread"][0] == pytest.approx(0.02)
    assert points["competing_usd"][0] == pytest.approx(150)
    # The feed was down for a minute, so the line must break there.
    assert data["segment_starts"] == [0, 120]
    assert points["ts_ms"][120] == RECONNECT

    assert data["jumps"]["window_ms"] == 60_000
    assert [jump["ts_ms"] for jump in data["jumps"]["2c"]] == [JUMP_2C_TS, JUMP_5C_TS]
    assert [jump["ts_ms"] for jump in data["jumps"]["5c"]] == [JUMP_5C_TS]
    assert data["jumps"]["5c"][0]["midpoint"] == pytest.approx(0.60)
    assert set(data["jumps"]["5c"][0]) == {"ts_ms", "midpoint"}

    assert data["trades_total"] == 3
    assert [trade["outcome"] for trade in data["trades"]] == ["yes", "yes", "no"]
    assert data["trades"][1]["side"] == "SELL"
    assert data["trades"][2]["price"] == pytest.approx(0.40)
    assert data["trades"][2]["yes_price"] == pytest.approx(0.60)


def test_series_downsamples_dense_markets_and_keeps_spikes(client):
    data = client.get("/api/markets/c4/series").json()
    points = data["points"]

    assert data["raw_points"] == DENSE_ROWS
    assert data["downsampled"] is True
    assert data["max_points"] == 1_500
    assert 500 < len(points["ts_ms"]) <= 1_500
    assert points["ts_ms"] == sorted(set(points["ts_ms"]))
    assert max(points["midpoint"]) == pytest.approx(0.91)
    assert max(points["spread"]) == pytest.approx(0.09)
    assert points["ts_ms"][-1] == DENSE_START + (DENSE_ROWS - 1) * SEC
    assert DENSE_SPIKE_TS in [jump["ts_ms"] for jump in data["jumps"]["5c"]]


def test_series_honours_max_points_and_window(client):
    capped = client.get("/api/markets/c4/series", params={"max_points": 200}).json()
    recent = client.get("/api/markets/c1/series", params={"hours": 0.25}).json()

    assert len(capped["points"]["ts_ms"]) <= 200
    assert recent["window_start_ms"] == NOW - 900 * SEC
    assert min(recent["points"]["ts_ms"]) >= NOW - 900 * SEC
    assert recent["jumps"]["2c"] == []


def test_series_resolves_slug_and_rejects_unknown_markets(client):
    assert client.get("/api/markets/market-c1/series").json()["market"]["condition_id"] == "c1"
    assert client.get("/api/markets/nope/series").status_code == 404
    assert client.get("/api/markets/c1/series", params={"hours": 0}).status_code == 422


def test_series_of_unrecorded_market_is_empty(client):
    data = client.get("/api/markets/c2/series").json()

    assert data["raw_points"] == 0
    assert data["points"]["ts_ms"] == []
    assert data["jumps"] == {"window_ms": 60_000, "2c": [], "5c": []}
    assert data["trades"] == []


def test_downsample_keeps_short_series_and_bounds_long_ones():
    rows = [(i * 1_000, 0.5 + (0.3 if i == 777 else 0.0), 0.02) for i in range(10_000)]

    assert downsample(rows[:50], 100) == list(range(50))
    kept = downsample(rows, 400)
    assert len(kept) <= 400
    assert kept == sorted(set(kept))
    assert 777 in kept
    assert kept[-1] == 9_999


def test_series_cache_avoids_recomputing_the_same_window(db_path, monkeypatch):
    from polymarket_mm.dashboard import series as series_module

    calls = []
    real = series_module.market_series

    def counting(*args, **kwargs):
        calls.append((args[3], args[4]))
        return real(*args, **kwargs)

    monkeypatch.setattr(series_module, "market_series", counting)
    with make_client(db_path, series_ttl_sec=60) as client:
        first = client.get("/api/markets/c1/series").json()
        second = client.get("/api/markets/c1/series").json()
        client.get("/api/markets/c1/series", params={"hours": 1})

    assert calls == [(24, 1_500), (1, 1_500)]
    assert second == first


def test_series_keeps_each_same_millisecond_snapshot_quote(tmp_path):
    path = tmp_path / "same-ms.db"
    market = make_market("same")
    with closing(connect(path)) as conn, conn:
        upsert_markets(conn, [market], NOW - HOUR)
        conn.execute(
            "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (1, ?, ?, NULL)",
            (NOW - HOUR, NOW),
        )
        conn.execute("INSERT INTO session_markets (session_id, condition_id) VALUES (1, 'same')")
        insert_event(conn, NOW - HOUR, "connected")
        ts_ms = NOW - 10 * SEC
        conn.execute(
            "INSERT INTO book_snapshots (ts_ms, exchange_ts_ms, session_id, condition_id, "
            "asset_id, reason, best_bid, best_ask, midpoint, spread, adjusted_midpoint, "
            "eligible_bid_usd, eligible_ask_usd, q_bid, q_ask, top_bids, top_asks) VALUES "
            "(?, ?, 1, 'same', 'yes-same', 'change', 0.48, 0.52, 0.50, 0.04, 0.50, 10, 10, "
            "10, 10, '[]', '[]'), "
            "(?, ?, 1, 'same', 'yes-same', 'change', 0.47, 0.53, 0.50, 0.06, 0.50, 20, 20, "
            "10, 10, '[]', '[]')",
            (ts_ms, ts_ms, ts_ms, ts_ms),
        )
    with make_client(path) as client:
        data = client.get("/api/markets/same/series").json()

    assert data["points"]["ts_ms"] == [ts_ms, ts_ms]
    assert data["points"]["best_bid"] == [pytest.approx(0.48), pytest.approx(0.47)]
    assert data["points"]["best_ask"] == [pytest.approx(0.52), pytest.approx(0.53)]
    assert data["points"]["spread"] == [pytest.approx(0.04), pytest.approx(0.06)]


def test_series_limits_trades_in_sql_and_keeps_total(tmp_path, monkeypatch):
    from polymarket_mm.dashboard import app as app_module

    path = tmp_path / "many-trades.db"
    market = make_market("trades")
    with closing(connect(path)) as conn, conn:
        upsert_markets(conn, [market], NOW - HOUR)
        conn.execute(
            "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (1, ?, ?, NULL)",
            (NOW - HOUR, NOW),
        )
        conn.execute("INSERT INTO session_markets (session_id, condition_id) VALUES (1, 'trades')")
        insert_event(conn, NOW - HOUR, "connected")
        insert_snapshot(conn, NOW - SEC, "trades", 0.50)
        conn.executemany(
            "INSERT INTO trades (ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, "
            "price, size, side, fee_rate_bps, transaction_hash) "
            "VALUES (?, ?, 1, 'trades', 'yes-trades', ?, ?, 'BUY', NULL, 'tx')",
            [(NOW - 100 * SEC + i, NOW - 100 * SEC + i, 0.5, float(i + 1)) for i in range(2_500)],
        )
    statements = []
    real_connect = app_module.connect_readonly

    def traced_connect(db_path):
        traced = real_connect(db_path)
        traced.set_trace_callback(statements.append)
        return traced

    monkeypatch.setattr(app_module, "connect_readonly", traced_connect)
    with make_client(path) as client:
        data = client.get("/api/markets/trades/series").json()

    assert data["trades_total"] == 2_500
    assert len(data["trades"]) == 2_000
    assert min(trade["size"] for trade in data["trades"]) == 501
    assert [trade["ts_ms"] for trade in data["trades"]] == sorted(
        trade["ts_ms"] for trade in data["trades"]
    )
    trade_queries = [sql for sql in statements if "FROM trades" in sql]
    assert trade_queries and all(
        "LIMIT" in sql.upper() for sql in trade_queries if "SELECT ts" in sql
    )


# --- reuse and read-only guarantees ----------------------------------------------------


def test_find_jumps_returns_the_indices_count_jumps_counts():
    points = [(0, 0.50), (1_000, 0.53), (2_000, 0.54), (90_000, 0.60), (91_000, 0.50)]

    assert find_jumps(points, 60_000, 0.02) == [1, 3, 4]
    assert find_jumps(points, 60_000, 0.05) == [3, 4]
    for threshold in (0.02, 0.05):
        assert count_jumps(points, 60_000, threshold) == len(find_jumps(points, 60_000, threshold))


def test_find_jumps_matches_count_jumps_prefixes_on_random_data():
    rng = random.Random(11)
    for _ in range(40):
        ts_ms, value, points = 0, 0.50, []
        for _ in range(rng.randint(0, 700)):
            ts_ms += rng.choice([0, 1, 500, 1_000, 5_000, 40_000, 90_000])
            if rng.random() < 0.1:
                value = round(rng.uniform(0.05, 0.95), 2)
            else:
                delta = rng.choice([-0.03, -0.02, -0.01, 0.0, 0.0, 0.01, 0.02, 0.03])
                value = round(min(max(value + delta, 0.05), 0.95), 2)
            points.append((ts_ms, value))
        for window_ms in (5_000, 60_000):
            for threshold in (0.02, 0.05):
                counts = [
                    count_jumps(points[:end], window_ms, threshold)
                    for end in range(len(points) + 1)
                ]
                expected = [i for i in range(len(points)) if counts[i + 1] > counts[i]]
                assert find_jumps(points, window_ms, threshold) == expected


def test_connect_readonly_refuses_writes_and_missing_files(db_path, tmp_path):
    with closing(connect_readonly(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO scans (ts_ms, rewarded_count, kept_count) VALUES (1, 1, 1)")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE nope (id INTEGER)")
    with pytest.raises(sqlite3.OperationalError):
        connect_readonly(tmp_path / "missing.db")
    assert not (tmp_path / "missing.db").exists()


def test_api_reads_while_the_recorder_holds_a_write_transaction(client, db_path):
    with closing(connect(db_path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute(
            "INSERT INTO scans (ts_ms, rewarded_count, kept_count) VALUES (?, 99, 99)", (NOW,)
        )
        overview = client.get("/api/overview")
        markets = client.get("/api/markets")
        writer.rollback()

    assert overview.status_code == 200
    assert overview.json()["scan"]["rewarded_count"] == 7
    assert markets.status_code == 200


# --- HTML ------------------------------------------------------------------------------


def test_root_serves_the_single_page_dashboard(client):
    response = client.get("/")
    html = response.text

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "cdn.jsdelivr.net/npm/echarts@" in html
    assert 'integrity="sha384-' in html
    for hook in ('id="ranking"', 'id="chart-price"', 'id="chart-liquidity"', 'id="autorefresh"'):
        assert hook in html
    for endpoint in ("/api/overview", "/api/markets"):
        assert endpoint in html
    csp = response.headers["content-security-policy"]
    nonce = re.search(r"'nonce-([^']+)'", csp).group(1)
    assert f'<script nonce="{nonce}">' in html
    assert f'<script nonce="{nonce}" src="https://cdn.jsdelivr.net/' in html
    assert f"script-src 'nonce-{nonce}';" in csp
    assert "jsdelivr" not in csp
    assert "__NONCE__" not in html
    assert response.headers["cache-control"] == "no-store"


def test_requests_for_another_host_are_refused(db_path):
    """A page on another domain that resolves to 127.0.0.1 must not read the API."""
    with make_client(db_path) as client:
        rebound = client.get("/api/overview", headers={"host": "evil.example:8000"})
        local = client.get("/api/overview", headers={"host": "localhost:8000"})
    with make_client(db_path, allowed_hosts=("*",)) as open_client:
        opened = open_client.get("/api/overview", headers={"host": "192.168.1.20:8000"})

    assert rebound.status_code == 400
    assert local.status_code == 200
    assert opened.status_code == 200


def _dashboard_cli(monkeypatch, tmp_path, *args):
    import uvicorn

    from polymarket_mm import cli

    captured = {}

    def fake_run(app, **kwargs):
        captured["app"] = app
        captured.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(cli, "_settings", lambda: make_settings(tmp_path / "cli.db"))
    result = CliRunner().invoke(cli.app, ["dashboard", *args])
    return result, captured


def test_dashboard_cli_rejects_an_empty_host(monkeypatch, tmp_path):
    result, captured = _dashboard_cli(monkeypatch, tmp_path, "--host", "")

    assert result.exit_code != 0
    assert "host" in result.output.lower()
    assert "empty" in result.output.lower()
    assert "app" not in captured


@pytest.mark.parametrize(
    ("bind", "allowed", "refused"),
    [
        (
            "192.168.1.50",
            ["192.168.1.50:8123", "127.0.0.1:8123", "localhost:8123", "[::1]:8123"],
            ["evil.example:8123", "192.168.1.51:8123"],
        ),
        (
            "0.0.0.0",
            ["192.168.1.20:8123", "127.0.0.1:8123", "localhost:8123", "[2001:db8::1]:8123"],
            ["evil.example:8123", "rebind.test:8123"],
        ),
        (
            "::",
            ["[2001:db8::1]:8123", "127.0.0.1:8123", "localhost:8123", "[::1]:8123"],
            ["evil.example:8123", "sub.evil.example:8123"],
        ),
        (
            "[::]",
            ["[2001:db8::1]:8123", "localhost:8123"],
            ["evil.example:8123"],
        ),
    ],
)
def test_dashboard_cli_host_header_policy(monkeypatch, tmp_path, bind, allowed, refused):
    result, captured = _dashboard_cli(monkeypatch, tmp_path, "--host", bind, "--port", "8123")

    assert result.exit_code == 0, result.output
    with TestClient(captured["app"], base_url="http://127.0.0.1:8123") as client:
        for host in allowed:
            assert client.get("/api/overview", headers={"host": host}).status_code == 200, host
        for host in refused:
            assert client.get("/api/overview", headers={"host": host}).status_code == 400, host
