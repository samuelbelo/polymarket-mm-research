import asyncio
import json
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from polymarket_mm.dashboard import live_app
from polymarket_mm.dashboard.live import (
    BATCH_MAX_EVENTS,
    BATCH_MAX_POINTS,
    BATCH_MAX_TRADES,
    FAIR_BACKFILL_LIMIT,
    ROW_LIMIT,
    SKIP_AHEAD_LIMIT,
    STALE_LAG_MS,
    LiveTailer,
    connect_live,
    fair_history,
    spot_history,
)
from polymarket_mm.dashboard.live_app import (
    PING_INTERVAL_SEC,
    SUBSCRIBER_QUEUE_MAX,
    LiveHub,
    MoneyBroadcaster,
    _poller_loop,
    _stream_events,
    create_live_app,
    format_sse,
    live_csp,
    money_unavailable,
)
from polymarket_mm.oracle.types import NO_FEE, CryptoMarket
from polymarket_mm.storage.oracle_db import connect_oracle, upsert_oracle_markets

NOW = 1_800_000_000_000
SEC = 1_000
MIN = 60 * SEC
HOUR = 60 * MIN
DAY = 24 * HOUR
TOTALS_KEYS = {
    "binance_ticks",
    "deribit_iv",
    "book_snapshots",
    "trades",
    "fair_values",
    "feed_events",
}
COUNT_KEYS = {
    "binance_book",
    "binance_trade",
    "binance_kline",
    "deribit_iv",
    "book_snapshots",
    "trades",
    "fair_values",
    "feed_events",
}
MARKET_KEYS = {
    "condition_id",
    "asset",
    "symbol",
    "strike",
    "expiry_ts_ms",
    "question",
    "slug",
    "yes_token",
    "no_token",
    "tick_size",
    "reward_daily_usd",
    "resolved_outcome",
    "binance_close",
}
FAIR_KEYS = {
    "ts_ms",
    "spot",
    "sigma",
    "sigma_source",
    "p_fair",
    "pm_bid",
    "pm_ask",
    "pm_mid",
    "t_years",
}
BOOK_KEYS = {"ts_ms", "best_bid", "best_ask", "midpoint", "spread", "bids", "asks"}
SPOT_KEYS = {
    "recv_ms",
    "bid",
    "ask",
    "mid",
    "last_trade",
    "last_trade_ms",
    "kline_close",
    "kline_open_ms",
}
DERIBIT_KEYS = {"ts_ms", "recv_ms", "rows", "index_price", "atm_iv", "expiry_ts_ms"}
TRADE_KEYS = {"ts_ms", "condition_id", "outcome", "price", "size", "side"}
EVENT_KEYS = {"ts_ms", "event", "asset_id", "condition_id", "detail"}
LOG_KEYS = {"ts_ms", "level", "event", "fields"}
HELLO_KEYS = {
    "server_ms",
    "db_path",
    "session",
    "markets",
    "fair",
    "books",
    "spot",
    "deribit",
    "totals",
    "db_bytes",
    "wal_bytes",
    "events",
    "trades",
    "log",
    "live_money",
}


class FakeLiveMoney:
    def __init__(self, capital: float = 200.0, min_edge: float = 0.01) -> None:
        self.capital = capital
        self.min_edge = min_edge
        self.capital_calls = []
        self.market_calls = []
        self.fair_rows = []
        self.book_calls = []
        self.backfill_done_calls = 0
        self.payload_calls = []

    def set_capital(self, capital: float) -> None:
        self.capital = capital
        self.capital_calls.append(capital)

    def set_markets(self, markets) -> None:
        self.market_calls.append([dict(row) for row in markets])

    def on_fair(self, row) -> None:
        self.fair_rows.append(dict(row))

    def on_book(self, condition_id: str, book) -> None:
        self.book_calls.append((condition_id, dict(book)))

    def mark_backfill_done(self) -> None:
        self.backfill_done_calls += 1

    def payload(self, now_ms: int) -> dict:
        self.payload_calls.append(now_ms)
        return {
            "capital": self.capital,
            "fair_rows": len(self.fair_rows),
            "books": len(self.book_calls),
            "backfill_done": self.backfill_done_calls > 0,
            "now_ms": now_ms,
        }


class FakeMoneyEngine:
    def __init__(
        self,
        db_path,
        *,
        capital: float = 200.0,
        workers: int = 2,
        min_interval_sec: float = 300.0,
        now_ms=None,
        **kwargs,
    ) -> None:
        self.db_path = Path(db_path)
        self.capital = capital
        self.workers = workers
        self.min_interval_sec = min_interval_sec
        self.now_ms = now_ms
        self.extra_kwargs = kwargs
        self.started = 0
        self.stopped = 0
        self.on_update = None
        self.capital_calls = []
        self.snapshot_calls = 0
        self.snapshot_payload = {
            "status": "ok",
            "computed_ms": NOW,
            "pnl_rows": [{"market": "c1", "pnl": 1.5}],
            "capital": capital,
        }

    def start(self, on_update=None) -> None:
        self.started += 1
        self.on_update = on_update

    def stop(self) -> None:
        self.stopped += 1

    def set_capital(self, capital: float) -> None:
        self.capital = capital
        self.capital_calls.append(capital)
        self.snapshot_payload["capital"] = capital

    def snapshot(self) -> dict:
        self.snapshot_calls += 1
        return self.snapshot_payload


def make_fake_app(db_path, **kwargs):
    live_moneys = []
    engines = []

    def live_money_factory(capital=200.0, **_):
        item = FakeLiveMoney(capital=capital)
        live_moneys.append(item)
        return item

    def money_engine_factory(db_path, **engine_kwargs):
        item = FakeMoneyEngine(db_path, **engine_kwargs)
        engines.append(item)
        return item

    kwargs.setdefault("live_money_factory", live_money_factory)
    kwargs.setdefault("money_engine_factory", money_engine_factory)
    app = create_live_app(db_path, **kwargs)
    return app, live_moneys, engines


def make_market(condition_id, *, asset="btc", strike=50000.0, expiry=None) -> CryptoMarket:
    expires = NOW + DAY if expiry is None else expiry
    return CryptoMarket(
        condition_id=condition_id,
        asset=asset,
        kind="above",
        strike=strike,
        expiry_ts_ms=expires,
        event_slug=f"event-{condition_id}",
        slug=f"slug-{condition_id}",
        question=f"Question {condition_id}?",
        yes_token=f"yes-{condition_id}",
        no_token=f"no-{condition_id}",
        tick_size=0.001,
        min_order_size=5.0,
        fee=NO_FEE,
        reward_daily_usd=10.0,
    )


def insert_book(conn, recv_ms, symbol, bid, ask):
    conn.execute(
        "INSERT INTO binance_ticks (recv_ns, symbol, kind, bid, ask) VALUES (?, ?, 'book', ?, ?)",
        (recv_ms * 1_000_000, symbol, bid, ask),
    )


def insert_binance_trade(conn, recv_ms, symbol, price, trade_ms):
    conn.execute(
        "INSERT INTO binance_ticks (recv_ns, symbol, kind, price, qty, trade_ms) "
        "VALUES (?, ?, 'trade', ?, 1.0, ?)",
        (recv_ms * 1_000_000, symbol, price, trade_ms),
    )


def insert_kline(conn, recv_ms, symbol, open_ms, close, closed=1):
    conn.execute(
        "INSERT INTO binance_ticks (recv_ns, symbol, kind, kline_open_ms, kline_close, "
        "kline_closed) VALUES (?, ?, 'kline', ?, ?, ?)",
        (recv_ms * 1_000_000, symbol, open_ms, close, closed),
    )


def insert_deribit(
    conn,
    *,
    recv_ms,
    ts_ms,
    asset,
    expiry_ts_ms,
    strike,
    mark_iv,
    underlying,
    index_price,
    option_type="C",
    instrument_name=None,
):
    conn.execute(
        "INSERT INTO deribit_iv (recv_ns, ts_ms, asset, instrument_name, expiry_ts_ms, "
        "strike, option_type, mark_iv, underlying_price, index_price) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            recv_ms * 1_000_000,
            ts_ms,
            asset,
            instrument_name or f"{asset.upper()}-{expiry_ts_ms}-{strike}-{option_type}",
            expiry_ts_ms,
            strike,
            option_type,
            mark_iv,
            underlying,
            index_price,
        ),
    )


def insert_fair(
    conn,
    ts_ms,
    condition_id,
    *,
    asset="btc",
    spot=100.0,
    strike=50000.0,
    sigma=0.5,
    p_fair=0.5,
    pm_bid=0.48,
    pm_ask=0.52,
    pm_mid=0.5,
    sigma_source="deribit",
    t_years=0.01,
):
    conn.execute(
        "INSERT INTO fair_values (ts_ms, recv_ns, condition_id, asset, spot, strike, "
        "t_years, sigma, sigma_source, p_fair, pm_bid, pm_ask, pm_mid) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ts_ms,
            ts_ms * 1_000_000,
            condition_id,
            asset,
            spot,
            strike,
            t_years,
            sigma,
            sigma_source,
            p_fair,
            pm_bid,
            pm_ask,
            pm_mid,
        ),
    )


def insert_snapshot(
    conn,
    ts_ms,
    condition_id,
    asset_id,
    *,
    midpoint=0.5,
    spread=0.02,
    top_bids=None,
    top_asks=None,
    session_id=1,
):
    conn.execute(
        "INSERT INTO book_snapshots (ts_ms, exchange_ts_ms, session_id, condition_id, "
        "asset_id, reason, best_bid, best_ask, midpoint, spread, adjusted_midpoint, "
        "eligible_bid_usd, eligible_ask_usd, q_bid, q_ask, top_bids, top_asks) "
        "VALUES (?, ?, ?, ?, ?, 'mid', ?, ?, ?, ?, ?, 100.0, 100.0, 10.0, 10.0, ?, ?)",
        (
            ts_ms,
            ts_ms,
            session_id,
            condition_id,
            asset_id,
            midpoint - spread / 2,
            midpoint + spread / 2,
            midpoint,
            spread,
            midpoint,
            json.dumps([] if top_bids is None else top_bids),
            json.dumps([] if top_asks is None else top_asks),
        ),
    )


def insert_trade(conn, ts_ms, condition_id, asset_id, price, size, side="BUY"):
    conn.execute(
        "INSERT INTO trades (ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, "
        "price, size, side) VALUES (?, ?, 1, ?, ?, ?, ?, ?)",
        (ts_ms, ts_ms, condition_id, asset_id, price, size, side),
    )


def insert_event(conn, ts_ms, event, asset_id=None, detail=None):
    conn.execute(
        "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
        "VALUES (?, 1, ?, ?, ?)",
        (ts_ms, event, asset_id, detail),
    )


def totals_of(conn):
    return {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TOTALS_KEYS
    }


def assert_finite(value):
    if isinstance(value, float):
        assert value == value and abs(value) != float("inf")
    elif isinstance(value, dict):
        for item in value.values():
            assert_finite(item)
    elif isinstance(value, list):
        for item in value:
            assert_finite(item)


# --- snapshot ----------------------------------------------------------------------------


def test_snapshot_handles_absent_and_empty_databases(tmp_path):
    missing = tmp_path / "nope" / "oracle.db"
    tailer = LiveTailer(missing, now_ms=lambda: NOW)
    snap = tailer.snapshot()

    assert set(snap) == HELLO_KEYS
    assert snap["server_ms"] == NOW
    assert snap["db_path"] == str(missing.resolve())
    assert snap["session"] == {
        "id": None,
        "started_ms": None,
        "last_seen_ms": None,
        "ended_ms": None,
    }
    assert snap["markets"] == []
    assert snap["fair"] == {}
    assert snap["books"] == {}
    assert snap["spot"] == {}
    assert snap["deribit"] == {}
    assert snap["totals"] == {key: 0 for key in TOTALS_KEYS}
    assert snap["db_bytes"] == 0
    assert snap["wal_bytes"] == 0
    assert snap["events"] == []
    assert snap["trades"] == []
    assert snap["log"] == []
    assert tailer.poll() is None
    assert not missing.exists()

    empty = tmp_path / "empty.db"
    empty.touch()
    empty_tailer = LiveTailer(empty, now_ms=lambda: NOW)
    assert empty_tailer.snapshot()["markets"] == []
    assert empty_tailer.poll() is None

    bare = tmp_path / "bare.db"
    with closing(sqlite3.connect(bare)) as conn:
        conn.execute("CREATE TABLE other (id INTEGER)")
        conn.commit()
    bare_tailer = LiveTailer(bare, now_ms=lambda: NOW)
    assert bare_tailer.snapshot()["markets"] == []
    assert bare_tailer.poll() is None


def test_snapshot_shape_with_populated_database(tmp_path):
    path = tmp_path / "oracle.db"
    log_path = tmp_path / "oracle-record.log"
    log_path.write_text(
        json.dumps(
            {
                "ts": "2026-12-23T18:00:00.000+00:00",
                "level": "INFO",
                "logger": "feed",
                "event": "feed_audit",
                "checked": 2,
            }
        )
        + "\n"
        + "not json\n"
        + json.dumps(
            {
                "ts": "2026-12-23T18:01:00.000+00:00",
                "level": "WARNING",
                "logger": "binance",
                "event": "binance_disconnected",
                "error": "boom",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    exp_btc = NOW + DAY
    exp_eth = NOW + 2 * DAY
    expired = NOW - 2 * DAY
    with closing(connect_oracle(path)) as writer:
        upsert_oracle_markets(
            writer,
            [
                make_market("active-btc", asset="btc", strike=50000.0, expiry=exp_btc),
                make_market("active-eth", asset="eth", strike=3000.0, expiry=exp_eth),
                make_market("old-btc", asset="btc", strike=40000.0, expiry=expired),
            ],
            NOW - HOUR,
        )
        with writer:
            writer.execute(
                "UPDATE oracle_markets SET resolved_outcome = 'yes', binance_close = 51000.0 "
                "WHERE condition_id = 'active-btc'"
            )
            writer.execute(
                "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES "
                "(1, ?, ?, ?), (2, ?, ?, NULL)",
                (NOW - 2 * HOUR, NOW - HOUR, NOW - HOUR, NOW - MIN, NOW - SEC),
            )
            insert_book(writer, NOW - 5 * SEC, "BTCUSDT", 100.0, 100.2)
            insert_binance_trade(writer, NOW - 4 * SEC, "BTCUSDT", 100.15, NOW - 4 * SEC)
            insert_kline(writer, NOW - 3 * SEC, "BTCUSDT", NOW - 65 * SEC, 100.05)
            insert_book(writer, NOW - 2 * SEC, "ETHUSDT", 3000.0, 3002.0)
            insert_deribit(
                writer,
                recv_ms=NOW - 100 * SEC,
                ts_ms=NOW - 100 * SEC,
                asset="btc",
                expiry_ts_ms=exp_btc,
                strike=50000.0,
                mark_iv=99.0,
                underlying=50000.0,
                index_price=50000.0,
            )
            insert_deribit(
                writer,
                recv_ms=NOW - 10 * SEC,
                ts_ms=NOW - 10 * SEC,
                asset="btc",
                expiry_ts_ms=exp_btc,
                strike=49900.0,
                mark_iv=55.0,
                underlying=50000.0,
                index_price=50010.0,
                option_type="P",
            )
            insert_deribit(
                writer,
                recv_ms=NOW - 9 * SEC,
                ts_ms=NOW - 10 * SEC,
                asset="btc",
                expiry_ts_ms=exp_btc,
                strike=52000.0,
                mark_iv=51.0,
                underlying=50000.0,
                index_price=50010.0,
            )
            insert_deribit(
                writer,
                recv_ms=NOW - 8 * SEC,
                ts_ms=NOW - 10 * SEC,
                asset="btc",
                expiry_ts_ms=exp_eth,
                strike=50000.0,
                mark_iv=60.0,
                underlying=50000.0,
                index_price=50010.0,
            )
            insert_fair(writer, NOW - 2 * SEC, "active-btc", p_fair=0.4, pm_bid=0.38, pm_ask=0.42)
            insert_fair(writer, NOW - SEC, "active-btc", p_fair=0.55, pm_bid=0.52, pm_ask=0.58)
            insert_fair(writer, NOW - 2 * SEC, "active-eth", asset="eth", p_fair=0.3)
            insert_fair(writer, NOW - SEC, "old-btc", p_fair=0.9)
            insert_snapshot(
                writer,
                NOW - 3 * SEC,
                "active-btc",
                "yes-active-btc",
                midpoint=0.45,
            )
            insert_snapshot(
                writer,
                NOW - 2 * SEC,
                "active-btc",
                "yes-active-btc",
                midpoint=0.5,
                top_bids=[[0.49, 10.0], [0.48, 20.5]],
                top_asks=[[0.51, 12.0]],
            )
            for index in range(55):
                asset_id = "yes-active-btc" if index % 2 == 0 else "no-active-btc"
                insert_trade(
                    writer,
                    NOW - 55 * SEC + index * SEC,
                    "active-btc",
                    asset_id,
                    0.5 + index / 1000,
                    float(index + 1),
                )
            for index in range(55):
                asset_id = "yes-active-btc" if index % 2 == 0 else "unknown-token"
                insert_event(
                    writer,
                    NOW - 55 * SEC + index * SEC,
                    "resynced",
                    asset_id,
                    f"detail-{index}",
                )
            total_rows = totals_of(writer)

    tailer = LiveTailer(path, log_path=log_path, now_ms=lambda: NOW)
    snap = tailer.snapshot()

    assert set(snap) == HELLO_KEYS
    assert snap["server_ms"] == NOW
    assert snap["db_path"] == str(path.resolve())
    assert snap["session"] == {
        "id": 2,
        "started_ms": NOW - MIN,
        "last_seen_ms": NOW - SEC,
        "ended_ms": None,
    }
    assert snap["totals"] == total_rows
    assert snap["db_bytes"] > 0
    assert snap["wal_bytes"] >= 0
    assert snap["events"] and len(snap["events"]) == 50
    assert snap["trades"] and len(snap["trades"]) == 50
    assert [trade["ts_ms"] for trade in snap["trades"]] == sorted(
        trade["ts_ms"] for trade in snap["trades"]
    )
    assert snap["trades"][0]["ts_ms"] == NOW - 50 * SEC
    assert snap["trades"][0]["outcome"] == "no"
    assert snap["trades"][1]["outcome"] == "yes"
    assert set(snap["trades"][0]) == TRADE_KEYS
    assert snap["events"][0]["ts_ms"] == NOW - 50 * SEC
    assert snap["events"][0]["condition_id"] is None
    assert snap["events"][0]["detail"] == "detail-5"
    assert snap["events"][1]["condition_id"] == "active-btc"
    assert set(snap["events"][0]) == EVENT_KEYS

    markets = snap["markets"]
    assert [market["condition_id"] for market in markets] == ["active-btc", "active-eth"]
    assert set(markets[0]) == MARKET_KEYS
    assert markets[0]["symbol"] == "BTCUSDT"
    assert markets[0]["asset"] == "btc"
    assert markets[0]["strike"] == pytest.approx(50000.0)
    assert markets[0]["expiry_ts_ms"] == exp_btc
    assert markets[0]["resolved_outcome"] == "yes"
    assert markets[0]["binance_close"] == pytest.approx(51000.0)
    assert markets[0]["tick_size"] == pytest.approx(0.001)
    assert markets[0]["reward_daily_usd"] == pytest.approx(10.0)
    assert markets[1]["symbol"] == "ETHUSDT"

    fair = snap["fair"]
    assert set(fair) == {"active-btc", "active-eth"}
    assert set(fair["active-btc"]) == FAIR_KEYS
    assert fair["active-btc"]["ts_ms"] == NOW - SEC
    assert fair["active-btc"]["p_fair"] == pytest.approx(0.55)
    assert fair["active-btc"]["pm_bid"] == pytest.approx(0.52)
    assert fair["active-btc"]["pm_ask"] == pytest.approx(0.58)
    assert fair["active-btc"]["pm_mid"] == pytest.approx(0.5)
    assert fair["active-eth"]["p_fair"] == pytest.approx(0.3)

    book = snap["books"]
    assert set(book) == {"active-btc"}
    assert set(book["active-btc"]) == BOOK_KEYS
    assert book["active-btc"]["ts_ms"] == NOW - 2 * SEC
    assert book["active-btc"]["midpoint"] == pytest.approx(0.5)
    assert book["active-btc"]["bids"] == [[0.49, 10.0], [0.48, 20.5]]
    assert book["active-btc"]["asks"] == [[0.51, 12.0]]

    spot = snap["spot"]
    assert set(spot) == {"BTCUSDT", "ETHUSDT"}
    assert set(spot["BTCUSDT"]) == SPOT_KEYS
    assert spot["BTCUSDT"]["recv_ms"] == NOW - 5 * SEC
    assert spot["BTCUSDT"]["bid"] == pytest.approx(100.0)
    assert spot["BTCUSDT"]["ask"] == pytest.approx(100.2)
    assert spot["BTCUSDT"]["mid"] == pytest.approx(100.1)
    assert spot["BTCUSDT"]["last_trade"] == pytest.approx(100.15)
    assert spot["BTCUSDT"]["last_trade_ms"] == NOW - 4 * SEC
    assert spot["BTCUSDT"]["kline_close"] == pytest.approx(100.05)
    assert spot["BTCUSDT"]["kline_open_ms"] == NOW - 65 * SEC
    assert spot["ETHUSDT"]["recv_ms"] == NOW - 2 * SEC
    assert spot["ETHUSDT"]["last_trade"] is None
    assert spot["ETHUSDT"]["kline_close"] is None

    deribit = snap["deribit"]
    assert set(deribit) == {"btc"}
    assert set(deribit["btc"]) == DERIBIT_KEYS
    assert deribit["btc"]["ts_ms"] == NOW - 10 * SEC
    assert deribit["btc"]["recv_ms"] == NOW - 8 * SEC
    assert deribit["btc"]["rows"] == 3
    assert isinstance(deribit["btc"]["rows"], int)
    assert deribit["btc"]["index_price"] == pytest.approx(50010.0)
    assert deribit["btc"]["expiry_ts_ms"] == exp_btc
    assert deribit["btc"]["atm_iv"] == pytest.approx(55.0)

    assert snap["log"] == [
        {
            "ts_ms": 1798048860000,
            "level": "WARNING",
            "event": "binance_disconnected",
            "fields": {"error": "boom"},
        }
    ]
    assert set(snap["log"][0]) == LOG_KEYS
    assert_finite(snap)
    assert tailer._conn is not None and tailer._conn.in_transaction is False
    tailer.close()


# --- incremental batches -----------------------------------------------------------------


def test_poll_returns_batches_and_markets_only_when_they_change(tmp_path):
    path = tmp_path / "oracle.db"
    clock = [NOW]
    exp_btc = NOW + DAY
    exp_eth = NOW + DAY
    writer = connect_oracle(path)
    upsert_oracle_markets(
        writer,
        [
            make_market("c-btc", asset="btc", strike=50000.0, expiry=exp_btc),
            make_market("c-eth", asset="eth", strike=3000.0, expiry=exp_eth),
        ],
        NOW - HOUR,
    )
    with writer:
        writer.execute(
            "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (1, ?, ?, NULL)",
            (NOW - HOUR, NOW - SEC),
        )
        insert_book(writer, NOW - 5 * SEC, "BTCUSDT", 100.0, 100.2)
        insert_binance_trade(writer, NOW - 4 * SEC, "BTCUSDT", 99.5, NOW - 4 * SEC)
        insert_kline(writer, NOW - 3 * SEC, "BTCUSDT", NOW - 65 * SEC, 100.05)
        insert_fair(writer, NOW - 2 * SEC, "c-btc", p_fair=0.49)
        insert_snapshot(writer, NOW - 2 * SEC, "c-btc", "yes-c-btc", midpoint=0.49)
    baseline_totals = totals_of(writer)

    tailer = LiveTailer(path, now_ms=lambda: clock[0])
    snap = tailer.snapshot()
    assert snap["session"]["id"] == 1
    assert tailer.poll() is None
    assert tailer.poll() is None

    now2 = NOW + 10 * SEC
    clock[0] = now2
    with writer:
        insert_book(writer, NOW + 5 * SEC, "BTCUSDT", 101.0, 101.4)
        insert_book(writer, NOW + 4500, "ETHUSDT", 3000.0, 3002.0)
        insert_binance_trade(writer, NOW + 6 * SEC, "BTCUSDT", 101.3, NOW + 5800)
        insert_kline(writer, NOW + 6500, "BTCUSDT", NOW + 6 * SEC, 101.5)
        insert_deribit(
            writer,
            recv_ms=NOW + 7000,
            ts_ms=NOW + SEC,
            asset="btc",
            expiry_ts_ms=exp_btc,
            strike=49500.0,
            mark_iv=52.0,
            underlying=50000.0,
            index_price=50020.0,
            option_type="P",
        )
        insert_deribit(
            writer,
            recv_ms=NOW + 7001,
            ts_ms=NOW + SEC,
            asset="btc",
            expiry_ts_ms=exp_btc,
            strike=50500.0,
            mark_iv=48.0,
            underlying=50000.0,
            index_price=50020.0,
        )
        insert_deribit(
            writer,
            recv_ms=NOW + 7000,
            ts_ms=NOW + SEC,
            asset="eth",
            expiry_ts_ms=exp_eth,
            strike=3000.0,
            mark_iv=70.0,
            underlying=3001.0,
            index_price=3002.0,
        )
        insert_fair(
            writer,
            NOW + 2 * SEC,
            "c-btc",
            p_fair=0.6,
            pm_bid=0.58,
            pm_ask=0.62,
            pm_mid=0.6,
            spot=101.2,
            sigma=0.5,
        )
        insert_fair(
            writer,
            NOW + 8 * SEC,
            "c-btc",
            p_fair=0.65,
            pm_bid=0.63,
            pm_ask=0.67,
            pm_mid=0.65,
            spot=101.3,
            sigma=0.51,
        )
        insert_fair(
            writer,
            NOW + 3 * SEC,
            "c-eth",
            asset="eth",
            strike=3000.0,
            spot=3001.0,
            sigma=0.7,
            p_fair=0.4,
            pm_bid=None,
            pm_ask=None,
            pm_mid=None,
        )
        insert_snapshot(
            writer,
            NOW + 2500,
            "c-btc",
            "yes-c-btc",
            midpoint=0.6,
            spread=0.06,
            top_bids=[[0.57, 15.0], [0.56, 20.0]],
            top_asks=[[0.63, 12.0]],
        )
        insert_snapshot(writer, NOW + 2600, "c-btc", "no-c-btc", midpoint=0.4)
        insert_trade(writer, NOW + 2800, "c-btc", "yes-c-btc", 0.61, 5.0, "BUY")
        insert_trade(writer, NOW + 2900, "c-btc", "no-c-btc", 0.39, 3.0, "SELL")
        insert_event(writer, NOW + 100, "connected", "yes-c-btc", "ok")
        insert_event(writer, NOW + 150, "resync_requested", "mystery", None)
        writer.execute("UPDATE sessions SET last_seen_ms = ? WHERE id = 1", (NOW + 9 * SEC,))

    batch = tailer.poll()
    assert batch is not None
    assert batch["seq"] == 1
    assert "markets" not in batch
    assert batch["server_ms"] == now2
    assert batch["counts"] == {
        "binance_book": 2,
        "binance_trade": 1,
        "binance_kline": 1,
        "deribit_iv": 3,
        "book_snapshots": 2,
        "trades": 2,
        "fair_values": 3,
        "feed_events": 2,
    }
    assert set(batch["counts"]) == COUNT_KEYS
    assert batch["newest_ms"] == {
        "binance_book": NOW + 5 * SEC,
        "binance_trade": NOW + 6 * SEC,
        "binance_kline": NOW + 6500,
        "deribit_iv": NOW + 7001,
        "book_snapshots": NOW + 2600,
        "trades": NOW + 2900,
        "fair_values": NOW + 8 * SEC,
        "feed_events": NOW + 150,
    }
    assert batch["lag_ms"] == {"min": 2000, "max": 8000}
    assert batch["totals"]["binance_ticks"] == baseline_totals["binance_ticks"] + 4
    assert batch["totals"]["deribit_iv"] == 3
    assert batch["totals"]["fair_values"] == 1 + 3
    assert batch["session"] == {
        "id": 1,
        "started_ms": NOW - HOUR,
        "last_seen_ms": NOW + 9 * SEC,
        "ended_ms": None,
    }
    assert batch["db_bytes"] > 0
    assert batch["wal_bytes"] >= 0

    fair = batch["fair"]
    assert set(fair) == {"c-btc", "c-eth"}
    assert set(fair["c-btc"]) == FAIR_KEYS
    assert fair["c-btc"]["ts_ms"] == NOW + 8 * SEC
    assert fair["c-btc"]["p_fair"] == pytest.approx(0.65)
    assert fair["c-btc"]["pm_mid"] == pytest.approx(0.65)
    assert fair["c-btc"]["spot"] == pytest.approx(101.3)
    assert fair["c-btc"]["sigma"] == pytest.approx(0.51)
    assert fair["c-eth"]["pm_bid"] is None
    assert fair["c-eth"]["pm_ask"] is None
    assert fair["c-eth"]["pm_mid"] is None
    assert batch["fair_points"] == {
        "c-btc": [
            [NOW + 2 * SEC, 0.6, 0.58, 0.62],
            [NOW + 8 * SEC, 0.65, 0.63, 0.67],
        ],
        "c-eth": [[NOW + 3 * SEC, 0.4, None, None]],
    }

    book = batch["books"]
    assert set(book) == {"c-btc"}
    assert set(book["c-btc"]) == BOOK_KEYS
    assert book["c-btc"]["ts_ms"] == NOW + 2500
    assert book["c-btc"]["best_bid"] == pytest.approx(0.57)
    assert book["c-btc"]["best_ask"] == pytest.approx(0.63)
    assert book["c-btc"]["midpoint"] == pytest.approx(0.6)
    assert book["c-btc"]["spread"] == pytest.approx(0.06)
    assert book["c-btc"]["bids"] == [[0.57, 15.0], [0.56, 20.0]]
    assert book["c-btc"]["asks"] == [[0.63, 12.0]]

    spot = batch["spot"]
    assert set(spot) == {"BTCUSDT", "ETHUSDT"}
    assert set(spot["BTCUSDT"]) == SPOT_KEYS
    assert spot["BTCUSDT"] == {
        "recv_ms": NOW + 5 * SEC,
        "bid": 101.0,
        "ask": 101.4,
        "mid": pytest.approx(101.2),
        "last_trade": 101.3,
        "last_trade_ms": NOW + 5800,
        "kline_close": 101.5,
        "kline_open_ms": NOW + 6 * SEC,
    }
    assert spot["ETHUSDT"]["recv_ms"] == NOW + 4500
    assert spot["ETHUSDT"]["mid"] == pytest.approx(3001.0)
    assert spot["ETHUSDT"]["last_trade"] is None
    assert batch["spot_points"] == {
        "BTCUSDT": [[NOW + 5 * SEC, 101.2]],
        "ETHUSDT": [[NOW + 4500, 3001.0]],
    }

    deribit = batch["deribit"]
    assert set(deribit) == {"btc", "eth"}
    assert set(deribit["btc"]) == DERIBIT_KEYS
    assert deribit["btc"]["ts_ms"] == NOW + SEC
    assert deribit["btc"]["recv_ms"] == NOW + 7001
    assert deribit["btc"]["rows"] == 2
    assert isinstance(deribit["btc"]["rows"], int)
    assert deribit["btc"]["index_price"] == pytest.approx(50020.0)
    assert deribit["btc"]["expiry_ts_ms"] == exp_btc
    assert deribit["btc"]["atm_iv"] == pytest.approx(48.0)
    assert deribit["eth"]["ts_ms"] == NOW + SEC
    assert deribit["eth"]["recv_ms"] == NOW + 7000
    assert deribit["eth"]["atm_iv"] == pytest.approx(70.0)
    assert deribit["eth"]["index_price"] == pytest.approx(3002.0)

    trades = batch["trades"]
    assert trades == [
        {
            "ts_ms": NOW + 2800,
            "condition_id": "c-btc",
            "outcome": "yes",
            "price": 0.61,
            "size": 5.0,
            "side": "BUY",
        },
        {
            "ts_ms": NOW + 2900,
            "condition_id": "c-btc",
            "outcome": "no",
            "price": 0.39,
            "size": 3.0,
            "side": "SELL",
        },
    ]
    assert set(trades[0]) == TRADE_KEYS
    events = batch["events"]
    assert events == [
        {
            "ts_ms": NOW + 100,
            "event": "connected",
            "asset_id": "yes-c-btc",
            "condition_id": "c-btc",
            "detail": "ok",
        },
        {
            "ts_ms": NOW + 150,
            "event": "resync_requested",
            "asset_id": "mystery",
            "condition_id": None,
            "detail": None,
        },
    ]
    assert set(events[0]) == EVENT_KEYS
    assert tailer._conn is not None and tailer._conn.in_transaction is False
    assert tailer.poll() is None

    clock[0] = NOW + 20 * SEC
    with writer:
        writer.execute(
            "UPDATE oracle_markets SET tick_size = 0.01, updated_ms = ? "
            "WHERE condition_id = 'c-btc'",
            (NOW + 20 * SEC,),
        )
    market_batch = tailer.poll()
    assert market_batch is not None
    assert market_batch["seq"] == 2
    assert market_batch["counts"] == {key: 0 for key in COUNT_KEYS}
    assert market_batch["newest_ms"] == {key: None for key in COUNT_KEYS}
    assert market_batch["lag_ms"] is None
    assert market_batch["fair"] == {}
    assert market_batch["fair_points"] == {}
    assert market_batch["books"] == {}
    assert market_batch["spot"] == {}
    assert market_batch["spot_points"] == {}
    assert market_batch["deribit"] == {}
    assert market_batch["trades"] == []
    assert market_batch["events"] == []
    assert [market["condition_id"] for market in market_batch["markets"]] == [
        "c-btc",
        "c-eth",
    ]
    assert market_batch["markets"][0]["tick_size"] == pytest.approx(0.01)
    assert tailer.poll() is None

    with writer:
        insert_event(writer, NOW + 21 * SEC, "connected", None, None)
    third = tailer.poll()
    assert third is not None
    assert third["seq"] == 3
    assert third["counts"]["feed_events"] == 1
    assert "markets" not in third
    tailer.close()
    writer.close()


def test_poll_continues_after_row_limit_without_skipping_or_duplicating(tmp_path):
    assert ROW_LIMIT == 5_000
    assert SKIP_AHEAD_LIMIT == 4 * ROW_LIMIT
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    tailer = LiveTailer(path, now_ms=lambda: NOW)
    assert tailer.poll() is None
    total = ROW_LIMIT + 3
    with writer:
        writer.executemany(
            "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
            "VALUES (?, 1, ?, NULL, NULL)",
            [(NOW + index, f"event-{index}") for index in range(total)],
        )
    first = tailer.poll()
    assert first is not None
    assert first["seq"] == 1
    assert first["counts"]["feed_events"] == ROW_LIMIT
    assert len(first["events"]) == BATCH_MAX_EVENTS
    assert [event["event"] for event in first["events"]] == [
        f"event-{index}" for index in range(ROW_LIMIT - BATCH_MAX_EVENTS, ROW_LIMIT)
    ]
    assert tailer.poll_resync() is False
    second = tailer.poll()
    assert second is not None
    assert second["seq"] == 2
    assert second["counts"]["feed_events"] == 3
    assert len(second["events"]) == 3
    assert [event["event"] for event in second["events"]] == [
        f"event-{ROW_LIMIT + index}" for index in range(3)
    ]
    assert tailer._cursors["feed_events"] == total
    assert tailer.poll() is None
    assert tailer.poll_resync() is False
    tailer.close()
    writer.close()


# --- locks and recovery ------------------------------------------------------------------


def test_reads_never_hold_transactions_or_block_wal_checkpoint(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    with writer:
        insert_fair(writer, NOW - 2 * SEC, "c1")
        insert_book(writer, NOW - 2 * SEC, "BTCUSDT", 100.0, 100.2)
    tailer = LiveTailer(path, now_ms=lambda: NOW)
    tailer.snapshot()
    assert tailer._conn is not None
    assert tailer._conn.in_transaction is False
    assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0

    with writer:
        insert_fair(writer, NOW - SEC, "c1")
        insert_book(writer, NOW - SEC, "BTCUSDT", 101.0, 101.2)
    batch = tailer.poll()
    assert batch is not None and batch["seq"] == 1
    assert tailer._conn is not None and tailer._conn.in_transaction is False
    assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0

    with closing(connect_live(path)) as reader:
        fair_history(reader, "c1", NOW - MIN, 100)
        spot_history(reader, "BTCUSDT", NOW - MIN, 100)
        assert reader.in_transaction is False
    assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    tailer.close()
    writer.close()


def test_wal_checkpoint_after_backfill_and_history_routes(tmp_path, monkeypatch):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    base = NOW - 200 * SEC
    with writer:
        for index in range(12):
            insert_fair(writer, base + index * SEC, "c1", p_fair=(index + 1) / 20)
            insert_book(writer, base + index * SEC, "BTCUSDT", 100.0 + index, 100.2 + index)
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    monkeypatch.setattr("polymarket_mm.dashboard.live.FAIR_BACKFILL_LIMIT", 5)

    def checkpoint_is_free():
        return writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0

    tailer.snapshot()
    assert checkpoint_is_free()
    tailer.poll()
    assert len(fake.fair_rows) == 5
    assert checkpoint_is_free()
    tailer.poll()
    assert len(fake.fair_rows) == 10
    assert checkpoint_is_free()
    with writer:
        insert_fair(writer, base + 20 * SEC, "c1", p_fair=0.8)
        insert_book(writer, base + 20 * SEC, "BTCUSDT", 200.0, 200.2)
    batch = tailer.poll()
    assert batch is not None
    assert fake.backfill_done_calls == 1
    assert checkpoint_is_free()
    assert tailer.poll_live_money() is not None
    assert checkpoint_is_free()

    app, _, _ = make_fake_app(path, now_ms=lambda: NOW)
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        fair_response = client.get(
            "/api/live/fair",
            params={"condition_id": "c1", "minutes": 1440, "max_points": 100},
        )
        assert fair_response.status_code == 200
        assert checkpoint_is_free()
        spot_response = client.get(
            "/api/live/spot",
            params={"symbol": "BTCUSDT", "minutes": 1440, "max_points": 100},
        )
        assert spot_response.status_code == 200
        assert checkpoint_is_free()
    tailer.close()
    writer.close()


def test_reconnect_preserves_cursors_and_deribit_batch(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    expiry = NOW + DAY
    with writer:
        insert_fair(writer, NOW - 10 * SEC, "c1", p_fair=0.1)
        insert_deribit(
            writer,
            recv_ms=NOW - 10 * SEC,
            ts_ms=NOW - 10 * SEC,
            asset="btc",
            expiry_ts_ms=expiry,
            strike=50000.0,
            mark_iv=50.0,
            underlying=50000.0,
            index_price=50000.0,
        )
    tailer = LiveTailer(path, now_ms=lambda: NOW)
    assert tailer.snapshot()["markets"][0]["condition_id"] == "c1"
    assert tailer.poll() is None

    lote_ts = NOW - 5 * SEC
    with writer:
        insert_deribit(
            writer,
            recv_ms=NOW - 5 * SEC,
            ts_ms=lote_ts,
            asset="btc",
            expiry_ts_ms=expiry,
            strike=51000.0,
            mark_iv=51.0,
            underlying=50000.0,
            index_price=50010.0,
        )
    first = tailer.poll()
    assert first is not None
    assert first["seq"] == 1
    assert first["deribit"]["btc"]["rows"] == 1
    saved_cursors = dict(tailer._cursors)

    real_conn = tailer._conn
    assert real_conn is not None

    class BrokenConnection:
        def execute(self, *args, **kwargs):
            raise sqlite3.OperationalError("boom")

        def close(self):
            pass

    tailer._conn = BrokenConnection()
    assert tailer.poll() is None
    assert tailer._conn is None
    real_conn.close()
    assert dict(tailer._cursors) == saved_cursors

    with writer:
        insert_deribit(
            writer,
            recv_ms=NOW - 4 * SEC,
            ts_ms=lote_ts,
            asset="btc",
            expiry_ts_ms=expiry,
            strike=52000.0,
            mark_iv=52.0,
            underlying=50000.0,
            index_price=50010.0,
        )
        insert_fair(writer, NOW - 4 * SEC, "c1", p_fair=0.2)
        insert_event(writer, NOW - 4 * SEC, "resynced", None, "x")
    second = tailer.poll()
    assert second is not None
    assert second["seq"] == 2
    assert second["counts"]["fair_values"] == 1
    assert second["counts"]["deribit_iv"] == 1
    assert second["counts"]["feed_events"] == 1
    assert second["fair"]["c1"]["p_fair"] == pytest.approx(0.2)
    assert second["deribit"]["btc"]["ts_ms"] == lote_ts
    assert second["deribit"]["btc"]["rows"] == 2
    assert len(second["events"]) == 1
    assert second["events"][0]["event"] == "resynced"
    assert dict(tailer._cursors) != saved_cursors
    assert tailer._cursors["fair_values"] == saved_cursors["fair_values"] + 1
    tailer.close()
    writer.close()


def test_reconnect_resets_cursors_and_markets_when_database_shrinks(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("old")], NOW - HOUR)
    with writer:
        for index in range(10):
            insert_event(writer, NOW - 100 * SEC + index, f"old-{index}", None, None)
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    snap = tailer.snapshot()
    assert [market["condition_id"] for market in snap["markets"]] == ["old"]
    assert len(fake.market_calls) == 1
    assert fake.market_calls[0][0]["condition_id"] == "old"
    saved = dict(tailer._cursors)
    assert saved["feed_events"] == 10
    tailer._close_conn()
    writer.close()
    path.unlink()
    for suffix in ("-wal", "-shm"):
        extra = Path(str(path) + suffix)
        if extra.exists():
            extra.unlink()

    new_writer = connect_oracle(path)
    upsert_oracle_markets(new_writer, [make_market("new")], NOW - HOUR)
    with new_writer:
        insert_event(new_writer, NOW - SEC, "connected", None, None)
    new_snap = tailer.snapshot()
    assert [market["condition_id"] for market in new_snap["markets"]] == ["new"]
    assert len(fake.market_calls) == 2
    assert fake.market_calls[1][0]["condition_id"] == "new"
    assert tailer._cursors["feed_events"] == 1
    assert tailer._cursors["fair_values"] == 0
    assert tailer._fair_cursor == 0
    assert tailer._fair_backfill_done is False
    assert tailer._live_money_last_push_ms is None

    assert tailer.poll() is None
    assert fake.backfill_done_calls == 1
    with new_writer:
        insert_event(new_writer, NOW, "resynced", None, None)
    batch = tailer.poll()
    assert batch is not None
    assert batch["seq"] == 1
    assert batch["counts"]["feed_events"] == 1
    assert [event["event"] for event in batch["events"]] == ["resynced"]
    new_writer.close()
    tailer.close()


def test_poll_recovers_after_missing_database_and_sqlite_error(tmp_path):
    path = tmp_path / "late" / "oracle.db"
    tailer = LiveTailer(path, now_ms=lambda: NOW)
    assert tailer.snapshot()["markets"] == []
    assert tailer.poll() is None

    with closing(connect_oracle(path)) as creator:
        upsert_oracle_markets(creator, [make_market("c1")], NOW - HOUR)
        with creator:
            insert_fair(creator, NOW - 2 * SEC, "c1", p_fair=0.4)
            insert_event(creator, NOW - 2 * SEC, "connected", None, None)

    snap = tailer.snapshot()
    assert [market["condition_id"] for market in snap["markets"]] == ["c1"]
    assert snap["fair"]["c1"]["p_fair"] == pytest.approx(0.4)
    assert tailer._conn is not None

    real_conn = tailer._conn

    class BrokenConnection:
        def execute(self, *args, **kwargs):
            raise sqlite3.OperationalError("boom")

        def close(self):
            pass

    tailer._conn = BrokenConnection()
    assert tailer.poll() is None
    assert tailer._conn is None
    real_conn.close()

    writer = connect_oracle(path)
    with writer:
        insert_fair(writer, NOW - SEC, "c1", p_fair=0.45)
    batch = tailer.poll()
    assert batch is not None
    assert batch["seq"] == 1
    assert batch["counts"]["fair_values"] == 1
    assert batch["fair"]["c1"]["p_fair"] == pytest.approx(0.45)
    assert tailer.snapshot()["fair"]["c1"]["p_fair"] == pytest.approx(0.45)

    with writer:
        insert_fair(writer, NOW, "c1", p_fair=0.5)
    batch = tailer.poll()
    assert batch is not None
    assert batch["seq"] == 2
    assert batch["counts"]["fair_values"] == 1
    assert batch["fair"]["c1"]["p_fair"] == pytest.approx(0.5)
    tailer.close()
    writer.close()


# --- logs --------------------------------------------------------------------------------


def _log_line(ts, level, event, **extras):
    return json.dumps(
        {
            "ts": ts,
            "level": level,
            "logger": "polymarket_mm.recorder.oracle_service",
            "event": event,
            **extras,
        }
    )


def test_poll_log_filters_handles_partial_invalid_and_truncation(tmp_path):
    log_path = tmp_path / "oracle-record.log"
    tailer = LiveTailer(tmp_path / "missing.db", log_path=log_path, now_ms=lambda: NOW)
    assert tailer.poll_log() == []

    initial = (
        "\n".join(
            [
                _log_line("2026-12-23T18:00:00.000+00:00", "INFO", "feed_audit", checked=1),
                _log_line(
                    "2026-12-23T18:00:01.000+00:00",
                    "WARNING",
                    "binance_disconnected",
                    error="boom",
                ),
                "{broken json",
                "[]",
                _log_line(
                    "2026-12-23T18:00:02.000+00:00",
                    "INFO",
                    "oracle_recorder_status",
                    pending_rows=12,
                    db_size_mb=1.5,
                    reconnects={"binance": 0},
                ),
                _log_line("2026-12-23T18:00:03.000+00:00", "ERROR", "oracle_fail", code=3),
                _log_line("2026-12-23T18:00:04.000+00:00", "CRITICAL", "oracle_dead"),
            ]
        )
        + "\n"
    )
    log_path.write_text(initial, encoding="utf-8")

    lines = tailer.poll_log()
    assert [line["event"] for line in lines] == [
        "binance_disconnected",
        "oracle_recorder_status",
        "oracle_fail",
        "oracle_dead",
    ]
    assert [line["level"] for line in lines] == ["WARNING", "INFO", "ERROR", "CRITICAL"]
    assert all(set(line) == LOG_KEYS for line in lines)
    assert lines[0]["ts_ms"] == 1798048801000
    assert lines[0]["fields"] == {"error": "boom"}
    assert lines[1]["fields"] == {
        "pending_rows": 12,
        "db_size_mb": 1.5,
        "reconnects": {"binance": 0},
    }
    assert lines[2]["fields"] == {"code": 3}
    assert lines[3]["fields"] == {}
    assert tailer.poll_log() == []

    with log_path.open("ab") as handle:
        handle.write(b'{"ts":"2026-12-23T18:01:00.000+00:00","level":"WARNING","event":"partial"}')
    assert tailer.poll_log() == []
    with log_path.open("ab") as handle:
        handle.write(b"\n")
    assert [line["event"] for line in tailer.poll_log()] == ["partial"]
    assert tailer.poll_log() == []

    with log_path.open("ab") as handle:
        handle.write(
            b'{"ts":"2026-12-23T18:02:00.000+00:00","level":"WARNING",'
            b'"event":"complete","n":1}\n'
            b'{"ts":"2026-12-23T18:02:01.000+00:00","level":"WARNING",'
            b'"event":"half","n":2}'
        )
    first = tailer.poll_log()
    assert [line["event"] for line in first] == ["complete"]
    with log_path.open("ab") as handle:
        handle.write(b"\n")
    assert [line["event"] for line in tailer.poll_log()] == ["half"]
    assert tailer.poll_log() == []

    log_path.write_text(
        _log_line("2026-12-23T18:03:00.000+00:00", "WARNING", "after_truncate", n=7) + "\n",
        encoding="utf-8",
    )
    truncated = tailer.poll_log()
    assert [line["event"] for line in truncated] == ["after_truncate"]
    assert truncated[0]["fields"] == {"n": 7}
    assert tailer.poll_log() == []

    log_path.unlink()
    assert tailer.poll_log() == []
    log_path.write_text(
        _log_line("2026-12-23T18:04:00.000+00:00", "ERROR", "recreated") + "\n",
        encoding="utf-8",
    )
    assert [line["event"] for line in tailer.poll_log()] == ["recreated"]


def test_snapshot_log_keeps_last_50_relevant_lines(tmp_path):
    log_path = tmp_path / "oracle-record.log"
    rows = []
    for index in range(70):
        rows.append(
            _log_line(
                f"2026-12-23T17:{index // 60:02d}:{index % 60:02d}.000+00:00",
                "WARNING",
                f"warning_{index}",
            )
        )
        rows.append(
            _log_line(
                f"2026-12-23T17:{index // 60:02d}:{index % 60:02d}.500+00:00",
                "INFO",
                "feed_audit",
            )
        )
    log_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    tailer = LiveTailer(tmp_path / "missing.db", log_path=log_path, now_ms=lambda: NOW)

    snap = tailer.snapshot()
    assert len(snap["log"]) == 50
    assert [line["event"] for line in snap["log"]] == [
        f"warning_{index}" for index in range(20, 70)
    ]
    assert tailer.poll_log() == []

    with log_path.open("ab") as handle:
        handle.write(
            (
                _log_line(
                    "2026-12-23T18:05:00.000+00:00",
                    "WARNING",
                    "warning_70",
                )
                + "\n"
            ).encode("utf-8")
        )
    assert [line["event"] for line in tailer.poll_log()] == ["warning_70"]
    updated = tailer.snapshot()["log"]
    assert len(updated) == 50
    assert updated[-1]["event"] == "warning_70"
    assert updated[0]["event"] == "warning_21"


# --- history -----------------------------------------------------------------------------


def test_fair_history_and_spot_history_downsample_and_keep_last_point(tmp_path):
    path = tmp_path / "oracle.db"
    base = NOW - 1000 * SEC
    with closing(connect_oracle(path)) as writer, writer:
        for index in range(300):
            insert_fair(
                writer,
                base + index * SEC,
                "c1",
                p_fair=(index + 1) / 1000,
                pm_bid=None if index % 2 else 0.4,
                pm_ask=0.6,
                spot=100.0 + index,
                sigma=0.5,
            )
        insert_fair(writer, base + SEC, "other", p_fair=0.9)
        for index in range(300):
            insert_book(
                writer,
                base + index * 100,
                "BTCUSDT",
                100.0 + index,
                100.2 + index,
            )
        insert_binance_trade(writer, base + 150 * 100, "BTCUSDT", 150.0, base)
        insert_book(writer, base, "ETHUSDT", 1.0, 1.2)

    with closing(connect_live(path)) as conn:
        all_points = fair_history(conn, "c1", base, 1000)
        assert len(all_points) == 300
        assert all_points[0][0] == base
        assert all_points[0][1] == pytest.approx(0.001)
        assert all_points[1][2] is None
        assert all_points[0][3] == pytest.approx(0.6)
        assert all_points[-1][0] == base + 299 * SEC
        assert all_points[-1][1] == pytest.approx(0.3)

        down = fair_history(conn, "c1", base, 100)
        assert len(down) <= 100
        assert down[-1][0] == base + 299 * SEC
        assert [point[0] for point in down] == sorted(point[0] for point in down)
        assert len({point[0] for point in down}) == len(down)

        recent = fair_history(conn, "c1", base + 100 * SEC, 1000)
        assert len(recent) == 200
        assert recent[0][0] == base + 100 * SEC

        spot_all = spot_history(conn, "BTCUSDT", base, 1000)
        assert len(spot_all) == 300
        assert spot_all[0] == [base, pytest.approx(100.1)]
        assert spot_all[-1] == [base + 299 * 100, pytest.approx(100.1 + 299)]

        spot_down = spot_history(conn, "BTCUSDT", base, 100)
        assert len(spot_down) <= 100
        assert spot_down[-1] == [base + 299 * 100, pytest.approx(100.1 + 299)]
        assert [point[0] for point in spot_down] == sorted(point[0] for point in spot_down)

        spot_recent = spot_history(conn, "BTCUSDT", base + 100 * 100, 1000)
        assert len(spot_recent) == 200
        assert spot_recent[0][0] == base + 100 * 100

        eth_points = spot_history(conn, "ETHUSDT", base, 1000)
        assert eth_points == [[base, pytest.approx(1.1)]]
        assert fair_history(conn, "missing", base, 100) == []
        assert spot_history(conn, "MISSING", base, 100) == []
        assert conn.in_transaction is False


def test_history_bucket_queries_use_indexes(tmp_path):
    path = tmp_path / "oracle.db"
    base = NOW - 1000 * SEC
    with closing(connect_oracle(path)) as writer, writer:
        for index in range(20):
            insert_fair(writer, base + index * SEC, "c1", p_fair=(index + 1) / 100)
            insert_book(writer, base + index * 100, "BTCUSDT", 100.0 + index, 100.2 + index)
    with closing(connect_live(path)) as conn:
        statements = []
        conn.set_trace_callback(statements.append)
        fair_points = fair_history(conn, "c1", base, 5)
        spot_points = spot_history(conn, "BTCUSDT", base, 5)
        conn.set_trace_callback(None)
        assert len(fair_points) <= 5
        assert fair_points[-1][0] == base + 19 * SEC
        assert len(spot_points) <= 5
        assert spot_points[-1][0] == base + 19 * 100
        fair_sql = [sql for sql in statements if "FROM fair_values" in sql and "AND ts_ms <" in sql]
        spot_sql = [
            sql for sql in statements if "FROM binance_ticks" in sql and "AND recv_ns <" in sql
        ]
        assert fair_sql and spot_sql
        fair_plan = conn.execute("EXPLAIN QUERY PLAN " + fair_sql[0]).fetchall()
        spot_plan = conn.execute("EXPLAIN QUERY PLAN " + spot_sql[0]).fetchall()
        fair_text = " ".join(str(row[-1]) for row in fair_plan)
        spot_text = " ".join(str(row[-1]) for row in spot_plan)
        assert "USING INDEX" in fair_text
        assert "ix_fair_values" in fair_text
        assert "USING INDEX" in spot_text
        assert "ix_binance_ticks" in spot_text


# --- REST routes -------------------------------------------------------------------------


def _rest_seed(path):
    with closing(connect_oracle(path)) as writer:
        upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
        with writer:
            writer.execute(
                "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) "
                "VALUES (1, ?, ?, NULL)",
                (NOW - HOUR, NOW - SEC),
            )
            insert_book(writer, NOW - 5 * SEC, "BTCUSDT", 100.0, 100.2)
            insert_book(writer, NOW - 20 * MIN, "BTCUSDT", 90.0, 90.2)
            insert_fair(writer, NOW - 20 * MIN, "c1", p_fair=0.1)
            insert_fair(writer, NOW - 5 * MIN, "c1", p_fair=0.5)
            insert_fair(writer, NOW - MIN, "c1", p_fair=0.6)


def test_rest_routes_html_nonce_state_history_and_limits(tmp_path, monkeypatch):
    db_path = tmp_path / "oracle.db"
    _rest_seed(db_path)
    page = tmp_path / "live.html"
    page.write_text(
        '<!doctype html><script nonce="__NONCE__">window.x = 1</script>',
        encoding="utf-8",
    )
    monkeypatch.setattr(live_app, "_INDEX", page)
    app, live_moneys, engines = make_fake_app(db_path, now_ms=lambda: NOW)
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        root = client.get("/")
        assert root.status_code == 200
        assert root.headers["content-type"].startswith("text/html")
        assert "__NONCE__" not in root.text
        csp = root.headers["content-security-policy"]
        nonce = re.search(r"'nonce-([^']+)'", csp).group(1)
        assert f'<script nonce="{nonce}">' in root.text
        assert csp == live_csp(nonce)
        assert "script-src 'nonce-" in csp
        assert f"script-src 'nonce-{nonce}' https://cdn.jsdelivr.net 'wasm-unsafe-eval';" in csp
        assert "style-src 'unsafe-inline' https://cdn.jsdelivr.net;" in csp
        assert "img-src data: blob:;" in csp
        assert "connect-src 'self' https://cdn.jsdelivr.net;" in csp
        assert "worker-src blob:;" in csp
        assert "font-src" not in csp
        assert "img-src 'self'" not in csp
        assert "worker-src 'self'" not in csp
        script_src = csp.split("script-src ", 1)[1].split(";", 1)[0]
        assert "'unsafe-eval'" not in script_src
        assert "'unsafe-inline'" not in script_src
        assert "'wasm-unsafe-eval'" in script_src
        assert root.headers["cache-control"] == "no-store"
        assert root.headers["x-content-type-options"] == "nosniff"
        assert root.headers["referrer-policy"] == "no-referrer"

        state = client.get("/api/live/state")
        assert state.status_code == 200
        payload = state.json()
        assert set(payload) == HELLO_KEYS | {"money"}
        assert payload["server_ms"] == NOW
        assert [market["condition_id"] for market in payload["markets"]] == ["c1"]
        assert payload["fair"]["c1"]["p_fair"] == pytest.approx(0.6)
        assert payload["spot"]["BTCUSDT"]["mid"] == pytest.approx(100.1)
        assert payload["totals"]["fair_values"] == 3
        assert payload["live_money"]["capital"] == 200.0
        assert payload["money"] == engines[0].snapshot_payload
        assert payload["money"]["pnl_rows"] == [{"market": "c1", "pnl": 1.5}]
        assert engines[0].started == 1
        assert engines[0].on_update is not None
        assert live_moneys[0].market_calls

        money_response = client.get("/api/live/money")
        assert money_response.status_code == 200
        assert money_response.json() == engines[0].snapshot_payload
        assert money_response.json()["pnl_rows"] == [{"market": "c1", "pnl": 1.5}]

        fair = client.get("/api/live/fair", params={"condition_id": "c1"})
        assert fair.status_code == 200
        assert fair.json() == {
            "condition_id": "c1",
            "points": [
                [NOW - 5 * MIN, 0.5, 0.48, 0.52, 100.0, 0.5],
                [NOW - MIN, 0.6, 0.48, 0.52, 100.0, 0.5],
            ],
        }
        assert client.get("/api/live/fair", params={"condition_id": "nope"}).status_code == 404
        assert client.get("/api/live/fair").status_code == 422
        assert client.get("/api/live/fair", params={"condition_id": "c1"}).status_code == 200
        for params in (
            {"condition_id": "c1", "minutes": 0},
            {"condition_id": "c1", "minutes": 1441},
            {"condition_id": "c1", "max_points": 99},
            {"condition_id": "c1", "max_points": 5001},
        ):
            assert client.get("/api/live/fair", params=params).status_code == 422, params
        wide = client.get(
            "/api/live/fair",
            params={"condition_id": "c1", "minutes": 1440, "max_points": 100},
        )
        assert wide.status_code == 200
        assert len(wide.json()["points"]) == 3

        spot = client.get("/api/live/spot", params={"symbol": "BTCUSDT"})
        assert spot.status_code == 200
        assert spot.json() == {
            "symbol": "BTCUSDT",
            "points": [[NOW - 5 * SEC, pytest.approx(100.1)]],
        }
        wide_spot = client.get("/api/live/spot", params={"symbol": "BTCUSDT", "minutes": 30})
        assert wide_spot.status_code == 200
        assert wide_spot.json() == {
            "symbol": "BTCUSDT",
            "points": [
                [NOW - 20 * MIN, pytest.approx(90.1)],
                [NOW - 5 * SEC, pytest.approx(100.1)],
            ],
        }
        lower = client.get("/api/live/spot", params={"symbol": "btcusdt"})
        assert lower.status_code == 200
        assert len(lower.json()["points"]) == 1
        empty = client.get("/api/live/spot", params={"symbol": "SOLUSDT"})
        assert empty.status_code == 200
        assert empty.json() == {"symbol": "SOLUSDT", "points": []}
        assert client.get("/api/live/spot").status_code == 422
        for params in (
            {"symbol": "BTCUSDT", "minutes": 0},
            {"symbol": "BTCUSDT", "minutes": 1441},
            {"symbol": "BTCUSDT", "max_points": 99},
            {"symbol": "BTCUSDT", "max_points": 5001},
        ):
            assert client.get("/api/live/spot", params=params).status_code == 422, params

        assert (
            client.get("/api/live/state", headers={"host": "evil.example:8011"}).status_code == 400
        )
        assert client.get("/api/live/state", headers={"host": "localhost:8011"}).status_code == 200

        monkeypatch.setattr(live_app, "_INDEX", tmp_path / "missing-live.html")
        missing_page = client.get("/")
        assert missing_page.status_code == 503
        assert missing_page.headers["content-type"].startswith("text/plain")
        assert "not available" in missing_page.text

    assert engines[0].stopped == 1
    open_app, _, _ = make_fake_app(
        db_path,
        now_ms=lambda: NOW,
        allowed_hosts=("*",),
        allow_ip_literals=True,
    )
    with TestClient(open_app, base_url="http://127.0.0.1:8011") as client:
        assert (
            client.get("/api/live/state", headers={"host": "192.168.1.20:8011"}).status_code == 200
        )
        assert (
            client.get("/api/live/state", headers={"host": "evil.example:8011"}).status_code == 400
        )


def test_rest_routes_return_503_for_corrupt_database(tmp_path, monkeypatch):
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is not sqlite" * 100)
    page = tmp_path / "live.html"
    page.write_text("ok", encoding="utf-8")
    monkeypatch.setattr(live_app, "_INDEX", page)
    app, _, _ = make_fake_app(corrupt, now_ms=lambda: NOW)
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        fair = client.get("/api/live/fair", params={"condition_id": "c1"})
        spot = client.get("/api/live/spot", params={"symbol": "BTCUSDT"})
        assert fair.status_code == 503
        assert fair.json() == {"detail": "database unavailable"}
        assert spot.status_code == 503
        assert spot.json() == {"detail": "database unavailable"}


def test_rest_routes_with_missing_database(tmp_path):
    missing = tmp_path / "missing" / "oracle.db"
    app, _, _ = make_fake_app(missing, now_ms=lambda: NOW)
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        assert client.get("/api/live/fair", params={"condition_id": "c1"}).status_code == 404
        spot = client.get("/api/live/spot", params={"symbol": "BTCUSDT"})
        assert spot.status_code == 200
        assert spot.json() == {"symbol": "BTCUSDT", "points": []}
        state = client.get("/api/live/state")
        assert state.status_code == 200
        assert state.json()["markets"] == []


# --- SSE ---------------------------------------------------------------------------------


def _parse_sse(chunk):
    assert chunk.endswith("\n\n")
    lines = chunk[:-2].split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("event: ")
    assert lines[1].startswith("data: ")
    return lines[0][7:], json.loads(lines[1][6:])


def test_format_sse_is_compact_single_line():
    assert format_sse("ping", {"server_ms": 123}) == 'event: ping\ndata: {"server_ms":123}\n\n'


async def test_stream_generator_hello_then_batch_then_ping(tmp_path):
    assert PING_INTERVAL_SEC == 1.0
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    with writer:
        insert_event(writer, NOW - 2 * SEC, "connected", None, None)
    fake_money = FakeLiveMoney(capital=200.0)
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake_money)
    executor = ThreadPoolExecutor(max_workers=1)
    hub = LiveHub()
    shutdown = asyncio.Event()
    clock = lambda: NOW  # noqa: E731
    money_snapshot = {
        "status": "ok",
        "computed_ms": NOW,
        "pnl_rows": [{"market": "c1", "pnl": 1.0}],
    }
    try:
        generator = _stream_events(
            hub,
            tailer,
            executor,
            clock,
            shutdown,
            ping_sec=0.05,
            money_snapshot=lambda: money_snapshot,
        )
        first = await anext(generator)
        event, hello = _parse_sse(first)
        assert event == "hello"
        assert set(hello) == HELLO_KEYS | {"money"}
        assert hello["server_ms"] == NOW
        assert [market["condition_id"] for market in hello["markets"]] == ["c1"]
        assert hello["money"] == money_snapshot
        assert hello["money"]["pnl_rows"] == [{"market": "c1", "pnl": 1.0}]
        assert hello["live_money"]["capital"] == 200.0
        assert len(hub.subscribers) == 1

        poller = asyncio.create_task(_poller_loop(hub, tailer, executor, shutdown, 0.01))
        with writer:
            insert_fair(writer, NOW - SEC, "c1", p_fair=0.55)
        second = await asyncio.wait_for(anext(generator), timeout=1.0)
        batch_event, batch = _parse_sse(second)
        assert batch_event == "batch"
        assert batch["seq"] == 1
        assert batch["counts"]["fair_values"] == 1
        assert batch["fair"]["c1"]["p_fair"] == pytest.approx(0.55)
        assert batch["live_money"]["capital"] == 200.0
        assert "markets" not in batch

        poller.cancel()
        await asyncio.gather(poller, return_exceptions=True)
        await generator.aclose()
        assert hub.subscribers == set()

        fake_calls = [0.0, 1.0]
        ping_generator = _stream_events(
            hub,
            tailer,
            executor,
            clock,
            shutdown,
            ping_sec=1.0,
            monotonic=lambda: fake_calls.pop(0) if fake_calls else 1.0,
        )
        hello_chunk = await anext(ping_generator)
        assert _parse_sse(hello_chunk)[0] == "hello"
        ping_chunk = await asyncio.wait_for(anext(ping_generator), timeout=0.5)
        assert _parse_sse(ping_chunk) == ("ping", {"server_ms": NOW})

        shutdown.set()
        with pytest.raises(StopAsyncIteration):
            await anext(ping_generator)
        assert hub.subscribers == set()
    finally:
        shutdown.set()
        hub.close_all()
        task = hub.task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(executor, tailer.close)
        executor.shutdown(wait=True)
        writer.close()


async def test_slow_subscriber_is_dropped_without_blocking_others():
    hub = LiveHub()
    slow = hub.add()
    fast = hub.add()
    received = []
    for index in range(SUBSCRIBER_QUEUE_MAX + 5):
        hub.broadcast("batch", {"seq": index})
        if not fast.queue.empty():
            received.append(fast.queue.get_nowait())
    assert slow.closed is True
    assert slow not in hub.subscribers
    assert fast.closed is False
    assert fast in hub.subscribers
    assert len(received) == SUBSCRIBER_QUEUE_MAX + 5
    assert slow.queue.get_nowait() is None
    hub.close_all()
    assert fast.closed is True
    assert hub.subscribers == set()


# --- LiveMoney in the tailer -------------------------------------------------------------


FULL_MARKET_KEYS = {
    "condition_id",
    "asset",
    "kind",
    "strike",
    "expiry_ts_ms",
    "event_slug",
    "slug",
    "question",
    "yes_token",
    "no_token",
    "tick_size",
    "min_order_size",
    "fee_rate",
    "fee_exponent",
    "fee_taker_only",
    "reward_daily_usd",
    "rewards_min_size",
    "rewards_max_spread",
    "discovered_ms",
    "updated_ms",
    "resolved_outcome",
    "resolved_ms",
    "binance_close",
}
FAIR_ROW_KEYS = {
    "ts_ms",
    "recv_ns",
    "condition_id",
    "asset",
    "spot",
    "strike",
    "t_years",
    "sigma",
    "sigma_source",
    "p_fair",
    "pm_bid",
    "pm_ask",
    "pm_mid",
}


def test_live_money_gets_full_markets_books_and_market_changes(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(
        writer,
        [
            make_market("c-btc", asset="btc", strike=50000.0, expiry=NOW + DAY),
            make_market("c-eth", asset="eth", strike=3000.0, expiry=NOW + DAY),
        ],
        NOW - HOUR,
    )
    with writer:
        insert_snapshot(writer, NOW - 5 * SEC, "c-btc", "yes-c-btc", midpoint=0.4)
        insert_snapshot(
            writer,
            NOW - 2 * SEC,
            "c-btc",
            "yes-c-btc",
            midpoint=0.5,
            top_bids=[[0.49, 10.0]],
            top_asks=[[0.51, 12.0]],
        )
        insert_snapshot(writer, NOW - 3 * SEC, "c-btc", "no-c-btc", midpoint=0.45)
        insert_snapshot(writer, NOW - 2 * SEC, "c-eth", "yes-c-eth", midpoint=0.6)

    fake = FakeLiveMoney(capital=123.0)
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    snap = tailer.snapshot()

    assert len(fake.market_calls) == 1
    markets = fake.market_calls[0]
    assert [row["condition_id"] for row in markets] == ["c-btc", "c-eth"]
    assert all(set(row) == FULL_MARKET_KEYS for row in markets)
    assert markets[0]["fee_rate"] == pytest.approx(0.0)
    assert markets[0]["fee_taker_only"] == 1
    assert markets[0]["min_order_size"] == pytest.approx(5.0)
    assert markets[0]["fee_exponent"] == pytest.approx(1.0)

    assert len(fake.book_calls) == 2
    books = dict(fake.book_calls)
    assert books["c-btc"]["midpoint"] == pytest.approx(0.5)
    assert books["c-btc"]["bids"] == [[0.49, 10.0]]
    assert books["c-btc"]["asks"] == [[0.51, 12.0]]
    assert books["c-eth"]["midpoint"] == pytest.approx(0.6)
    assert snap["live_money"]["capital"] == 123.0
    assert snap["live_money"]["fair_rows"] == 0
    assert fake.payload_calls == [NOW]

    assert tailer.poll() is None
    assert fake.backfill_done_calls == 1
    assert len(fake.market_calls) == 1
    assert len(fake.book_calls) == 2
    assert tailer.poll() is None
    assert fake.backfill_done_calls == 1
    assert len(tailer.snapshot()["live_money"]) > 0
    assert fake.payload_calls == [NOW, NOW]

    with writer:
        writer.execute(
            "UPDATE oracle_markets SET tick_size = 0.01, updated_ms = ? "
            "WHERE condition_id = 'c-btc'",
            (NOW + SEC,),
        )
        insert_snapshot(writer, NOW - SEC, "c-btc", "yes-c-btc", midpoint=0.55)
        insert_snapshot(writer, NOW - SEC, "c-btc", "no-c-btc", midpoint=0.45)
    batch = tailer.poll()
    assert batch is not None
    assert batch["seq"] == 1
    assert batch["live_money"]["capital"] == 123.0
    assert len(fake.market_calls) == 2
    updated_markets = fake.market_calls[1]
    assert updated_markets[0]["condition_id"] == "c-btc"
    assert updated_markets[0]["tick_size"] == pytest.approx(0.01)
    assert set(updated_markets[0]) == FULL_MARKET_KEYS
    assert len(fake.book_calls) == 3
    assert fake.book_calls[-1][0] == "c-btc"
    assert fake.book_calls[-1][1]["midpoint"] == pytest.approx(0.55)

    assert tailer.poll() is None
    assert len(fake.market_calls) == 2
    tailer.close()
    writer.close()


def test_live_money_set_markets_includes_expired_markets_and_backfills_them(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    expired_expiry = NOW - 48 * HOUR
    upsert_oracle_markets(
        writer,
        [
            make_market("c-active", asset="btc", strike=50000.0, expiry=NOW + DAY),
            make_market("c-old", asset="eth", strike=2500.0, expiry=expired_expiry),
        ],
        NOW - HOUR,
    )
    with writer:
        insert_fair(
            writer,
            NOW - 49 * HOUR,
            "c-old",
            asset="eth",
            strike=2500.0,
            p_fair=0.4,
        )
        insert_fair(writer, NOW - SEC, "c-active", p_fair=0.5)
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    snap = tailer.snapshot()

    assert [market["condition_id"] for market in snap["markets"]] == ["c-active"]
    assert "c-old" not in snap["fair"]
    assert len(fake.market_calls) == 1
    passed_markets = fake.market_calls[0]
    assert {row["condition_id"] for row in passed_markets} == {"c-active", "c-old"}
    assert all(set(row) == FULL_MARKET_KEYS for row in passed_markets)
    expired_row = next(row for row in passed_markets if row["condition_id"] == "c-old")
    assert expired_row["expiry_ts_ms"] == expired_expiry
    assert expired_row["asset"] == "eth"
    assert expired_row["strike"] == pytest.approx(2500.0)
    assert expired_row["fee_rate"] == pytest.approx(0.0)
    assert expired_row["fee_taker_only"] == 1

    assert tailer.poll() is None
    assert [row["condition_id"] for row in fake.fair_rows] == ["c-old", "c-active"]
    assert fake.fair_rows[0]["ts_ms"] == NOW - 49 * HOUR
    assert fake.fair_rows[0]["p_fair"] == pytest.approx(0.4)
    assert fake.backfill_done_calls == 1
    tailer.close()
    writer.close()


def test_live_money_fair_backfill_order_limit_and_live_follow(tmp_path, monkeypatch):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    base = NOW - 1000 * SEC
    with writer:
        for index in range(25):
            insert_fair(writer, base + index * SEC, "c1", p_fair=(index + 1) / 100)
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    monkeypatch.setattr("polymarket_mm.dashboard.live.FAIR_BACKFILL_LIMIT", 7)

    assert tailer.poll() is None
    assert len(fake.fair_rows) == 7
    assert fake.fair_rows[0]["ts_ms"] == base
    assert fake.fair_rows[-1]["ts_ms"] == base + 6 * SEC
    assert set(fake.fair_rows[0]) == FAIR_ROW_KEYS
    assert fake.backfill_done_calls == 0

    with writer:
        insert_fair(writer, base + 100 * SEC, "c1", p_fair=0.99)
        insert_event(writer, NOW - SEC, "connected", None, None)
    live_batch = tailer.poll()
    assert live_batch is not None
    assert live_batch["seq"] == 1
    assert live_batch["counts"]["fair_values"] == 1
    assert live_batch["counts"]["feed_events"] == 1
    assert "live_money" in live_batch
    assert len(fake.fair_rows) == 14
    assert fake.fair_rows[-1]["ts_ms"] == base + 13 * SEC
    assert fake.backfill_done_calls == 0

    assert tailer.poll() is None
    assert len(fake.fair_rows) == 21
    assert fake.fair_rows[-1]["ts_ms"] == base + 20 * SEC
    assert fake.backfill_done_calls == 0

    assert tailer.poll() is None
    assert len(fake.fair_rows) == 26
    assert fake.fair_rows[-1]["ts_ms"] == base + 100 * SEC
    assert fake.backfill_done_calls == 1
    ts_values = [row["ts_ms"] for row in fake.fair_rows]
    assert ts_values == [base + index * SEC for index in range(25)] + [base + 100 * SEC]
    assert len(set(ts_values)) == 26

    assert tailer.poll() is None
    assert fake.backfill_done_calls == 1
    assert len(fake.fair_rows) == 26

    with writer:
        insert_fair(writer, base + 200 * SEC, "c1", p_fair=0.2)
        insert_fair(writer, base + 201 * SEC, "c1", p_fair=0.3)
    batch = tailer.poll()
    assert batch is not None and batch["seq"] == 2
    assert batch["counts"]["fair_values"] == 2
    assert len(fake.fair_rows) == 28
    assert [row["ts_ms"] for row in fake.fair_rows[-2:]] == [
        base + 200 * SEC,
        base + 201 * SEC,
    ]
    assert fake.backfill_done_calls == 1
    assert tailer.poll() is None
    tailer.close()
    writer.close()


def test_fair_backfill_caps_each_poll_at_10000_rows(tmp_path):
    assert FAIR_BACKFILL_LIMIT == 10_000
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    base = NOW - 20_000 * SEC
    total = 10_005
    rows = [
        (
            base + index * SEC,
            (base + index * SEC) * 1_000_000,
            "c1",
            "btc",
            100.0,
            50000.0,
            0.01,
            0.5,
            "deribit",
            0.5,
            0.48,
            0.52,
            0.5,
        )
        for index in range(total)
    ]
    with writer:
        writer.executemany(
            "INSERT INTO fair_values (ts_ms, recv_ns, condition_id, asset, spot, strike, "
            "t_years, sigma, sigma_source, p_fair, pm_bid, pm_ask, pm_mid) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    assert tailer.poll() is None
    assert len(fake.fair_rows) == 10_000
    assert fake.fair_rows[0]["ts_ms"] == base
    assert fake.fair_rows[-1]["ts_ms"] == base + 9_999 * SEC
    assert fake.backfill_done_calls == 0
    assert tailer.poll() is None
    assert len(fake.fair_rows) == total
    assert fake.fair_rows[-1]["ts_ms"] == base + (total - 1) * SEC
    assert fake.backfill_done_calls == 1
    assert len({row["ts_ms"] for row in fake.fair_rows}) == total
    assert tailer.poll() is None
    assert fake.backfill_done_calls == 1
    tailer.close()
    writer.close()


def test_live_money_pending_capital_is_applied_on_next_poll(tmp_path):
    path = tmp_path / "oracle.db"
    with closing(connect_oracle(path)) as writer:
        upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    fake = FakeLiveMoney(capital=200.0)
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    assert tailer.poll() is None
    assert fake.capital_calls == []

    thread = threading.Thread(target=tailer.set_capital, args=(450.0,))
    thread.start()
    thread.join()
    assert fake.capital_calls == []
    assert tailer.poll() is None
    assert fake.capital_calls == [450.0]
    assert fake.capital == 450.0

    tailer.set_capital(275.0)
    tailer.set_capital(310.0)
    assert tailer.poll() is None
    assert fake.capital_calls == [450.0, 310.0]
    tailer.close()


def test_backfill_live_money_event_throttle_final_and_capital(tmp_path, monkeypatch):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    base = NOW - 1000 * SEC
    with writer:
        for index in range(7):
            insert_fair(writer, base + index * SEC, "c1", p_fair=(index + 1) / 10)
    clock = [NOW]
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: clock[0], live_money=fake)
    monkeypatch.setattr("polymarket_mm.dashboard.live.FAIR_BACKFILL_LIMIT", 2)

    assert tailer.poll() is None
    first = tailer.poll_live_money()
    assert first is not None
    assert first["fair_rows"] == 2
    assert first["backfill_done"] is False
    assert first["now_ms"] == NOW

    clock[0] += 500
    assert tailer.poll() is None
    assert len(fake.fair_rows) == 4
    assert tailer.poll_live_money() is None

    clock[0] += 500
    assert tailer.poll() is None
    second = tailer.poll_live_money()
    assert second is not None
    assert second["fair_rows"] == 6
    assert second["backfill_done"] is False
    assert second["now_ms"] == NOW + 1000

    clock[0] += 400
    assert tailer.poll() is None
    final = tailer.poll_live_money()
    assert final is not None
    assert final["fair_rows"] == 7
    assert final["backfill_done"] is True
    assert fake.backfill_done_calls == 1
    assert tailer.poll() is None
    assert tailer.poll_live_money() is None

    clock[0] += 100
    tailer.set_capital(333.0)
    assert tailer.poll() is None
    capital_event = tailer.poll_live_money()
    assert capital_event is not None
    assert capital_event["capital"] == 333.0
    assert capital_event["backfill_done"] is True
    assert fake.capital_calls == [333.0]
    tailer.close()
    writer.close()


def test_batch_suppresses_backfill_live_money_progress_event(tmp_path, monkeypatch):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    base = NOW - 1000 * SEC
    with writer:
        for index in range(10):
            insert_fair(writer, base + index * SEC, "c1", p_fair=(index + 1) / 20)
    clock = [NOW]
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: clock[0], live_money=fake)
    monkeypatch.setattr("polymarket_mm.dashboard.live.FAIR_BACKFILL_LIMIT", 2)

    assert tailer.poll() is None
    first = tailer.poll_live_money()
    assert first is not None and first["fair_rows"] == 2

    clock[0] += 200
    with writer:
        insert_event(writer, NOW - SEC, "connected", None, None)
    batch = tailer.poll()
    assert batch is not None
    assert batch["counts"]["feed_events"] == 1
    assert len(fake.fair_rows) == 4
    assert tailer.poll_live_money() is None

    clock[0] += 500
    assert tailer.poll() is None
    assert len(fake.fair_rows) == 6
    assert tailer.poll_live_money() is None

    clock[0] += 500
    assert tailer.poll() is None
    assert len(fake.fair_rows) == 8
    progress = tailer.poll_live_money()
    assert progress is not None
    assert progress["fair_rows"] == 8
    assert progress["backfill_done"] is False
    tailer.close()
    writer.close()


async def test_poller_emits_live_money_event_during_backfill(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    with writer:
        insert_fair(writer, NOW - SEC, "c1", p_fair=0.5)
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    executor = ThreadPoolExecutor(max_workers=1)
    hub = LiveHub()
    subscriber = hub.add()
    shutdown = asyncio.Event()
    poller = None
    try:
        poller = asyncio.create_task(_poller_loop(hub, tailer, executor, shutdown, 0.01))
        event, payload = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
        assert event == "live_money"
        assert payload["fair_rows"] == 1
        assert payload["backfill_done"] is True
    finally:
        shutdown.set()
        hub.close_all()
        if poller is not None:
            poller.cancel()
            await asyncio.gather(poller, return_exceptions=True)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(executor, tailer.close)
        executor.shutdown(wait=True)
        writer.close()


# --- MoneyEngine, crypto CSP and capital route ------------------------------------------


def test_create_live_app_passes_money_options_and_shutdown_stops_engine(tmp_path):
    path = tmp_path / "oracle.db"
    _rest_seed(path)
    app, live_moneys, engines = make_fake_app(
        path,
        now_ms=lambda: NOW,
        capital=350.0,
        money_workers=3,
        money_interval_sec=120.0,
    )
    assert live_moneys[0].capital == 350.0
    assert engines[0].capital == 350.0
    assert engines[0].workers == 3
    assert engines[0].min_interval_sec == 120.0
    assert engines[0].db_path == path
    assert engines[0].now_ms() == NOW
    assert engines[0].started == 0
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        assert engines[0].started == 1
        assert engines[0].stopped == 0
        assert callable(engines[0].on_update)
        assert engines[0].on_update.__self__ is app.state.money_broadcaster
        assert client.get("/api/live/money").status_code == 200
    assert engines[0].stopped == 1


async def test_money_broadcaster_full_light_throttle_and_thread_bridge():
    hub = LiveHub()
    subscriber = hub.add()
    fake_now = [0.0]
    broadcaster = MoneyBroadcaster(
        hub,
        clock=lambda: NOW,
        progress_interval=0.05,
        monotonic=lambda: fake_now[0],
    )
    broadcaster.bind_loop(asyncio.get_running_loop())

    first = {
        "status": "ok",
        "computed_ms": 1000,
        "pnl_rows": [{"market": "c1", "pnl": 1.0}],
        "progress": 0,
    }
    broadcaster.publish(first)
    event, payload = subscriber.queue.get_nowait()
    assert event == "money"
    assert payload == first
    assert payload["pnl_rows"] == [{"market": "c1", "pnl": 1.0}]

    fake_now[0] = 0.01
    broadcaster.publish(
        {"status": "running", "computed_ms": 1000, "pnl_rows": [{"x": 1}], "progress": 1}
    )
    fake_now[0] = 0.02
    broadcaster.publish(
        {"status": "running", "computed_ms": 1000, "pnl_rows": [{"x": 2}], "progress": 2}
    )
    assert subscriber.queue.empty()

    await asyncio.sleep(0.08)
    event, payload = subscriber.queue.get_nowait()
    assert event == "money"
    assert payload["pnl_rows"] is None
    assert payload["progress"] == 2
    assert payload["computed_ms"] == 1000
    assert subscriber.queue.empty()

    fake_now[0] = 0.2
    broadcaster.publish(
        {"status": "running", "computed_ms": 1000, "pnl_rows": [{"x": 3}], "progress": 3}
    )
    event, payload = subscriber.queue.get_nowait()
    assert event == "money"
    assert payload["pnl_rows"] is None
    assert payload["progress"] == 3

    fake_now[0] = 0.21
    second = {
        "status": "ok",
        "computed_ms": 2000,
        "pnl_rows": [{"market": "c2", "pnl": 2.0}],
        "progress": 0,
    }
    broadcaster.publish(second)
    event, payload = subscriber.queue.get_nowait()
    assert event == "money"
    assert payload["computed_ms"] == 2000
    assert payload["pnl_rows"] == [{"market": "c2", "pnl": 2.0}]

    fake_now[0] = 0.22
    broadcaster.publish(
        {"status": "running", "computed_ms": 2000, "pnl_rows": [{"y": 1}], "progress": 1}
    )
    assert subscriber.queue.empty()
    fake_now[0] = 0.23
    third = {
        "status": "ok",
        "computed_ms": 3000,
        "pnl_rows": [{"market": "c3", "pnl": 3.0}],
        "progress": 0,
    }
    broadcaster.publish(third)
    event, payload = subscriber.queue.get_nowait()
    assert payload["computed_ms"] == 3000
    assert payload["pnl_rows"] == [{"market": "c3", "pnl": 3.0}]
    await asyncio.sleep(0.07)
    assert subscriber.queue.empty()

    threaded = {
        "status": "ok",
        "computed_ms": 4000,
        "pnl_rows": [{"market": "c4", "pnl": 4.0}],
        "progress": 0,
    }
    thread = threading.Thread(target=broadcaster.publish_from_thread, args=(threaded,))
    thread.start()
    thread.join()
    await asyncio.sleep(0.01)
    event, payload = subscriber.queue.get_nowait()
    assert event == "money"
    assert payload == threaded
    assert payload["pnl_rows"] == [{"market": "c4", "pnl": 4.0}]

    broadcaster.close()
    broadcaster.publish({"status": "ok", "computed_ms": 5000, "pnl_rows": [], "progress": 0})
    assert subscriber.queue.empty()


def test_post_capital_validation_origin_and_apply(tmp_path, monkeypatch):
    path = tmp_path / "oracle.db"
    _rest_seed(path)
    app, live_moneys, engines = make_fake_app(path, now_ms=lambda: NOW)
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        url = "/api/live/capital"
        json_headers = {"content-type": "application/json"}
        response = client.post(
            url,
            json={"capital": 350},
            headers={**json_headers, "origin": "http://127.0.0.1:8011"},
        )
        assert response.status_code == 200
        assert response.json() == {"capital": 350.0}
        assert engines[0].capital_calls == [350.0]
        assert live_moneys[0].capital_calls == []
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not live_moneys[0].capital_calls:
            time.sleep(0.01)
        assert live_moneys[0].capital_calls == [350.0]
        assert live_moneys[0].capital == 350.0

        assert client.post(url, json={"capital": 1}, headers=json_headers).status_code == 200
        assert (
            client.post(url, json={"capital": 1_000_000}, headers=json_headers).status_code == 200
        )
        applied = list(engines[0].capital_calls)

        invalid_values = [0, -5, 1_000_000.01, "abc", None, True, [], {}]
        for value in invalid_values:
            response = client.post(url, json={"capital": value}, headers=json_headers)
            assert response.status_code == 422, value
        assert client.post(url, json={}, headers=json_headers).status_code == 422
        assert client.post(url, json=[{"capital": 200}], headers=json_headers).status_code == 422
        assert client.post(url, content="{bad", headers=json_headers).status_code == 422
        for raw in ('{"capital": NaN}', '{"capital": Infinity}'):
            assert client.post(url, content=raw, headers=json_headers).status_code == 422
        assert engines[0].capital_calls == applied

        for content_type in ("text/plain", "application/x-www-form-urlencoded"):
            response = client.post(
                url,
                content='{"capital": 250}',
                headers={"content-type": content_type},
            )
            assert response.status_code == 422, content_type
        assert engines[0].capital_calls == applied

        for origin in (
            "https://evil.example",
            "http://127.0.0.1:9999",
            "https://127.0.0.1:8011",
            "null",
        ):
            response = client.post(
                url,
                json={"capital": 250},
                headers={**json_headers, "origin": origin},
            )
            assert response.status_code == 403, origin
        assert engines[0].capital_calls == applied

        same_origin = client.post(
            url,
            json={"capital": 250},
            headers={**json_headers, "origin": "http://127.0.0.1:8011"},
        )
        assert same_origin.status_code == 200
        assert engines[0].capital_calls[-1] == 250.0


def test_app_survives_missing_money_module(tmp_path, monkeypatch):
    path = tmp_path / "oracle.db"
    _rest_seed(path)
    monkeypatch.setitem(sys.modules, "polymarket_mm.dashboard.money", None)
    app = create_live_app(path, now_ms=lambda: NOW)
    fallback = money_unavailable()
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        state = client.get("/api/live/state")
        assert state.status_code == 200
        payload = state.json()
        assert set(payload) == HELLO_KEYS | {"money"}
        assert payload["live_money"] is None
        assert payload["money"] == fallback
        assert payload["money"]["status"] == "error"
        assert payload["money"]["error"] == "money engine unavailable"
        money = client.get("/api/live/money")
        assert money.status_code == 200
        assert money.json() == fallback
        capital = client.post(
            "/api/live/capital",
            json={"capital": 300},
            headers={"content-type": "application/json"},
        )
        assert capital.status_code == 200
        assert capital.json() == {"capital": 300.0}


async def test_stream_hello_without_live_money_or_money_engine(tmp_path):
    tailer = LiveTailer(tmp_path / "missing.db", now_ms=lambda: NOW)
    executor = ThreadPoolExecutor(max_workers=1)
    hub = LiveHub()
    shutdown = asyncio.Event()
    try:
        generator = _stream_events(
            hub,
            tailer,
            executor,
            lambda: NOW,
            shutdown,
            money_snapshot=money_unavailable,
        )
        event, hello = _parse_sse(await anext(generator))
        assert event == "hello"
        assert hello["live_money"] is None
        assert hello["money"]["status"] == "error"
        assert hello["money"]["error"] == "money engine unavailable"
        await generator.aclose()
    finally:
        shutdown.set()
        hub.close_all()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(executor, tailer.close)
        executor.shutdown(wait=True)


async def test_second_lifespan_same_loop_resets_shutdown_event(tmp_path):
    path = tmp_path / "oracle.db"
    _rest_seed(path)
    app, _, engines = make_fake_app(path, now_ms=lambda: NOW)
    async with app.router.lifespan_context(app):
        first = app.state.live_shutdown()
        assert first.is_set() is False
        assert engines[0].started == 1
        first_task = app.state.live_hub.task
        assert first_task is not None and not first_task.done()
        await asyncio.sleep(0.08)
        assert not first_task.done()
    assert first.is_set() is True
    assert engines[0].stopped == 1
    assert app.state.live_hub.task is None
    async with app.router.lifespan_context(app):
        second = app.state.live_shutdown()
        assert second.is_set() is False
        assert second is not first
        assert engines[0].started == 2
        second_task = app.state.live_hub.task
        assert second_task is not None
        assert second_task is not first_task
        assert not second_task.done()
        loop = asyncio.get_running_loop()
        snap = await loop.run_in_executor(app.state.live_executor, app.state.live_tailer.snapshot)
        assert snap["markets"]
        await asyncio.sleep(0.08)
        assert not second_task.done()
    assert second.is_set() is True
    assert engines[0].stopped == 2
    assert app.state.live_hub.task is None


# --- always-on poller, resync and batch caps ---------------------------------------------


def test_poller_runs_without_subscribers_and_updates_state(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    app, live_moneys, _ = make_fake_app(path, now_ms=lambda: NOW)
    with TestClient(app, base_url="http://127.0.0.1:8011") as client:
        fake = live_moneys[0]
        assert app.state.live_hub.task is not None
        assert not app.state.live_hub.task.done()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and fake.backfill_done_calls < 1:
            time.sleep(0.01)
        assert fake.backfill_done_calls == 1
        with writer:
            insert_fair(writer, NOW - SEC, "c1", p_fair=0.77)
            insert_snapshot(writer, NOW - SEC, "c1", "yes-c1", midpoint=0.66)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if fake.fair_rows and any(
                condition_id == "c1" and book["midpoint"] > 0.6
                for condition_id, book in fake.book_calls
            ):
                break
            time.sleep(0.01)
        assert fake.fair_rows[-1]["p_fair"] == pytest.approx(0.77)
        assert fake.book_calls[-1][0] == "c1"
        assert fake.book_calls[-1][1]["midpoint"] == pytest.approx(0.66)
        state = client.get("/api/live/state")
        assert state.status_code == 200
        payload = state.json()
        assert payload["live_money"]["fair_rows"] >= 1
        assert payload["live_money"]["books"] >= 1
        assert payload["live_money"]["catching_up"] is False
        assert payload["fair"]["c1"]["p_fair"] == pytest.approx(0.77)
        assert payload["books"]["c1"]["midpoint"] == pytest.approx(0.66)
    assert app.state.live_hub.task is None
    writer.close()


async def test_first_subscriber_gets_no_accumulated_batches(tmp_path):
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    app, live_moneys, _ = make_fake_app(path, now_ms=lambda: NOW)
    try:
        async with app.router.lifespan_context(app):
            fake = live_moneys[0]
            hub = app.state.live_hub
            tailer = app.state.live_tailer
            executor = app.state.live_executor
            shutdown = app.state.live_shutdown()
            for _ in range(100):
                if fake.backfill_done_calls >= 1:
                    break
                await asyncio.sleep(0.01)
            assert fake.backfill_done_calls == 1
            with writer:
                insert_fair(writer, NOW - 2 * SEC, "c1", p_fair=0.61)
                insert_snapshot(writer, NOW - 2 * SEC, "c1", "yes-c1", midpoint=0.62)
            for _ in range(100):
                if fake.fair_rows and any(
                    condition_id == "c1" and book["midpoint"] > 0.6
                    for condition_id, book in fake.book_calls
                ):
                    break
                await asyncio.sleep(0.01)
            assert len(fake.fair_rows) == 1
            await asyncio.sleep(0.08)
            money_snapshot = {
                "status": "ok",
                "computed_ms": NOW,
                "pnl_rows": [],
            }
            generator = _stream_events(
                hub,
                tailer,
                executor,
                lambda: NOW,
                shutdown,
                ping_sec=0.05,
                money_snapshot=lambda: money_snapshot,
            )
            event, hello = _parse_sse(await anext(generator))
            assert event == "hello"
            assert set(hello) == HELLO_KEYS | {"money"}
            assert hello["live_money"]["fair_rows"] == 1
            assert hello["live_money"]["catching_up"] is False
            event, _ = _parse_sse(await asyncio.wait_for(anext(generator), timeout=0.5))
            assert event != "batch"
            with writer:
                insert_event(writer, NOW - SEC, "fresh", None, "new")
            batch = None
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and batch is None:
                event, payload = _parse_sse(await asyncio.wait_for(anext(generator), timeout=1.0))
                if event == "batch":
                    batch = payload
            assert batch is not None
            assert batch["counts"]["feed_events"] == 1
            assert batch["counts"]["fair_values"] == 0
            assert batch["counts"]["book_snapshots"] == 0
            assert [item["event"] for item in batch["events"]] == ["fresh"]
            await generator.aclose()
            assert not hub.task.done()
        assert app.state.live_hub.task is None
    finally:
        writer.close()


def test_skip_ahead_repositions_cursors_and_keeps_fair_cursor(tmp_path, monkeypatch):
    monkeypatch.setattr("polymarket_mm.dashboard.live.SKIP_AHEAD_LIMIT", 5)
    monkeypatch.setattr("polymarket_mm.dashboard.live.FAIR_BACKFILL_LIMIT", 3)
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    expiry = NOW + DAY
    base = NOW - 1000 * SEC
    with writer:
        for index in range(4):
            insert_fair(writer, base + index * SEC, "c1", p_fair=(index + 1) / 10)
        insert_snapshot(writer, NOW - 10 * SEC, "c1", "yes-c1", midpoint=0.4)
        insert_book(writer, NOW - 10 * SEC, "BTCUSDT", 100.0, 100.2)
        insert_deribit(
            writer,
            recv_ms=NOW - 10 * SEC,
            ts_ms=NOW - 10 * SEC,
            asset="btc",
            expiry_ts_ms=expiry,
            strike=50000.0,
            mark_iv=50.0,
            underlying=50000.0,
            index_price=50000.0,
        )
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    assert tailer.snapshot()["markets"][0]["condition_id"] == "c1"
    assert tailer.poll() is None
    assert len(fake.fair_rows) == 3
    assert tailer.poll_live_money() is not None
    assert tailer.poll() is None
    assert len(fake.fair_rows) == 4
    assert fake.backfill_done_calls == 1
    assert tailer.poll_live_money() is not None
    assert tailer.poll_resync() is False
    baseline_books = len(fake.book_calls)
    with writer:
        writer.executemany(
            "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
            "VALUES (?, 1, ?, NULL, NULL)",
            [(NOW - 6 * SEC + index, f"old-{index}") for index in range(6)],
        )
        for index in range(5):
            insert_fair(
                writer,
                base + (10 + index) * SEC,
                "c1",
                p_fair=(5 + index) / 10,
            )
        insert_snapshot(writer, NOW - 2 * SEC, "c1", "yes-c1", midpoint=0.65)
        insert_book(writer, NOW - 2 * SEC, "BTCUSDT", 200.0, 200.2)
        insert_deribit(
            writer,
            recv_ms=NOW - 2 * SEC,
            ts_ms=NOW - 2 * SEC,
            asset="btc",
            expiry_ts_ms=expiry,
            strike=50000.0,
            mark_iv=55.0,
            underlying=50000.0,
            index_price=50010.0,
        )
    assert tailer.poll() is None
    assert tailer.poll_resync() is True
    assert tailer.poll_resync() is False
    assert tailer._cursors["feed_events"] == 6
    assert tailer._cursors["fair_values"] == 9
    assert tailer._fair_cursor == 7
    assert len(fake.fair_rows) == 7
    assert len(fake.book_calls) == baseline_books + 1
    assert fake.book_calls[-1][0] == "c1"
    assert fake.book_calls[-1][1]["midpoint"] == pytest.approx(0.65)
    assert fake.backfill_done_calls == 1
    assert tailer._fair_catching_up is True
    snap = tailer.snapshot()
    assert snap["live_money"]["catching_up"] is True
    assert snap["fair"]["c1"]["p_fair"] == pytest.approx(0.9)
    assert snap["books"]["c1"]["midpoint"] == pytest.approx(0.65)
    assert snap["spot"]["BTCUSDT"]["mid"] == pytest.approx(200.1)
    assert snap["deribit"]["btc"]["atm_iv"] == pytest.approx(55.0)
    assert tailer.poll() is None
    assert len(fake.fair_rows) == 9
    assert tailer._fair_catching_up is False
    assert tailer.snapshot()["live_money"]["catching_up"] is False
    expected_ts = [base + index * SEC for index in range(4)] + [
        base + (10 + index) * SEC for index in range(5)
    ]
    assert [row["ts_ms"] for row in fake.fair_rows] == expected_ts
    assert len(set(expected_ts)) == 9
    assert fake.backfill_done_calls == 1
    with writer:
        insert_fair(writer, NOW, "c1", p_fair=0.42)
        insert_event(writer, NOW, "after", None, None)
    batch = tailer.poll()
    assert batch is not None
    assert batch["seq"] == 1
    assert batch["counts"]["feed_events"] == 1
    assert batch["counts"]["fair_values"] == 1
    assert batch["lag_ms"]["min"] == 0
    assert "stale" not in batch
    assert len(fake.fair_rows) == 10
    assert fake.fair_rows[-1]["ts_ms"] == NOW
    assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    tailer.close()
    writer.close()


async def test_poller_broadcasts_resync_hello_and_drops_skipped_rows(tmp_path, monkeypatch):
    monkeypatch.setattr("polymarket_mm.dashboard.live.SKIP_AHEAD_LIMIT", 5)
    monkeypatch.setattr("polymarket_mm.dashboard.live.FAIR_BACKFILL_LIMIT", 2)
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    fake = FakeLiveMoney()
    tailer = LiveTailer(path, now_ms=lambda: NOW, live_money=fake)
    executor = ThreadPoolExecutor(max_workers=1)
    hub = LiveHub()
    subscriber = hub.add()
    shutdown = asyncio.Event()
    money_snapshot = {"status": "ok", "computed_ms": NOW, "pnl_rows": []}
    poller = None
    try:
        poller = asyncio.create_task(
            _poller_loop(
                hub,
                tailer,
                executor,
                shutdown,
                0.01,
                money_snapshot=lambda: money_snapshot,
            )
        )
        for _ in range(100):
            if fake.backfill_done_calls >= 1:
                break
            await asyncio.sleep(0.01)
        while not subscriber.queue.empty():
            subscriber.queue.get_nowait()
        with writer:
            for index in range(6):
                insert_fair(
                    writer,
                    NOW - 100 * SEC + index * SEC,
                    "c1",
                    p_fair=(index + 1) / 10,
                )
                insert_event(writer, NOW - 100 * SEC + index, f"old-{index}", None, None)
            insert_snapshot(writer, NOW - 10 * SEC, "c1", "yes-c1", midpoint=0.7)
        hello = None
        batches = []
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and hello is None:
            event, payload = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
            if event == "batch":
                batches.append(payload)
            elif event == "hello":
                hello = payload
        assert hello is not None
        assert batches == []
        assert set(hello) == HELLO_KEYS | {"money"}
        assert hello["fair"]["c1"]["p_fair"] == pytest.approx(0.6)
        assert hello["books"]["c1"]["midpoint"] == pytest.approx(0.7)
        assert hello["live_money"]["catching_up"] is True
        for _ in range(100):
            if len(fake.fair_rows) >= 6 and not tailer._fair_catching_up:
                break
            await asyncio.sleep(0.01)
        assert [row["ts_ms"] for row in fake.fair_rows] == [
            NOW - 100 * SEC + index * SEC for index in range(6)
        ]
        assert tailer._fair_catching_up is False
        with writer:
            insert_event(writer, NOW, "fresh", None, None)
        batch = None
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and batch is None:
            event, payload = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
            if event == "batch":
                batch = payload
        assert batch is not None
        assert batch["counts"]["feed_events"] == 1
        assert batch["counts"]["fair_values"] == 0
        assert [item["event"] for item in batch["events"]] == ["fresh"]
    finally:
        shutdown.set()
        hub.close_all()
        if poller is not None:
            poller.cancel()
            await asyncio.gather(poller, return_exceptions=True)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(executor, tailer.close)
        executor.shutdown(wait=True)
        writer.close()


def test_batch_caps_points_trades_and_events(tmp_path):
    assert BATCH_MAX_POINTS == 600
    assert BATCH_MAX_TRADES == 200
    assert BATCH_MAX_EVENTS == 200
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    tailer = LiveTailer(path, now_ms=lambda: NOW)
    assert tailer.poll() is None
    base_ms = NOW - 2_000
    with writer:
        for index in range(650):
            insert_fair(
                writer,
                base_ms + index,
                "c1",
                p_fair=(index + 1) / 1000,
            )
            insert_book(
                writer,
                base_ms + index,
                "BTCUSDT",
                100.0 + index,
                100.2 + index,
            )
        for index in range(240):
            insert_trade(
                writer,
                base_ms + index,
                "c1",
                "yes-c1",
                0.5,
                float(index + 1),
            )
            insert_event(writer, base_ms + index, f"ev-{index}")
    batch = tailer.poll()
    assert batch is not None
    assert batch["seq"] == 1
    assert batch["counts"]["fair_values"] == 650
    assert batch["counts"]["binance_book"] == 650
    assert batch["counts"]["trades"] == 240
    assert batch["counts"]["feed_events"] == 240
    fair_points = batch["fair_points"]["c1"]
    assert len(fair_points) == BATCH_MAX_POINTS
    assert fair_points[0][0] == base_ms + 50
    assert fair_points[0][1] == pytest.approx(51 / 1000)
    assert fair_points[-1][0] == base_ms + 649
    spot_points = batch["spot_points"]["BTCUSDT"]
    assert len(spot_points) == BATCH_MAX_POINTS
    assert spot_points[0][0] == base_ms + 50
    assert spot_points[-1][0] == base_ms + 649
    assert spot_points[-1][1] == pytest.approx(100.0 + 649 + 0.1)
    assert len(batch["trades"]) == BATCH_MAX_TRADES
    assert [trade["size"] for trade in batch["trades"]] == [
        float(index + 1) for index in range(40, 240)
    ]
    assert len(batch["events"]) == BATCH_MAX_EVENTS
    assert [event["event"] for event in batch["events"]] == [
        f"ev-{index}" for index in range(40, 240)
    ]
    assert "stale" not in batch
    encoded = json.dumps(batch, separators=(",", ":"))
    assert len(encoded) < 500_000
    assert tailer.poll() is None
    tailer.close()
    writer.close()


def test_batch_marks_stale_when_min_lag_exceeds_a_minute(tmp_path):
    assert STALE_LAG_MS == 60_000
    path = tmp_path / "oracle.db"
    writer = connect_oracle(path)
    upsert_oracle_markets(writer, [make_market("c1")], NOW - HOUR)
    tailer = LiveTailer(path, now_ms=lambda: NOW)
    assert tailer.poll() is None
    with writer:
        insert_fair(writer, NOW - 120_000, "c1", p_fair=0.3)
    stale_batch = tailer.poll()
    assert stale_batch is not None
    assert stale_batch["lag_ms"]["min"] == 120_000
    assert stale_batch["stale"] is True
    with writer:
        insert_fair(writer, NOW, "c1", p_fair=0.4)
    fresh_batch = tailer.poll()
    assert fresh_batch is not None
    assert fresh_batch["lag_ms"]["min"] == 0
    assert "stale" not in fresh_batch
    tailer.close()
    writer.close()


def test_live_csp_allows_perspective_but_not_unsafe_script():
    csp = live_csp("abc123")
    assert csp == (
        "default-src 'none'; "
        "script-src 'nonce-abc123' https://cdn.jsdelivr.net 'wasm-unsafe-eval'; "
        "style-src 'unsafe-inline' https://cdn.jsdelivr.net; "
        "img-src data: blob:; "
        "connect-src 'self' https://cdn.jsdelivr.net; "
        "worker-src blob:; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    script_src = csp.split("script-src ", 1)[1].split(";", 1)[0]
    assert "'nonce-abc123'" in script_src
    assert "https://cdn.jsdelivr.net" in script_src
    assert "'wasm-unsafe-eval'" in script_src
    assert "'unsafe-eval'" not in script_src
    assert "'unsafe-inline'" not in script_src
    assert "font-src" not in csp
    assert "img-src data: blob:;" in csp
    assert "worker-src blob:;" in csp
    assert "frame-ancestors 'none'" in csp


# --- CLI ---------------------------------------------------------------------------------


def test_oracle_live_cli_uses_defaults_and_options(monkeypatch, tmp_path):
    import uvicorn

    from polymarket_mm import cli
    from polymarket_mm.dashboard import live_app as live_app_module

    captured = {}

    def fake_run(app, **kwargs):
        captured["app"] = app
        captured.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    db_path = tmp_path / "oracle.db"
    log_path = tmp_path / "oracle-record.log"
    log_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "_settings",
        lambda: type("S", (), {"oracle_db_path": db_path})(),
    )
    app_calls = []
    fake_app = object()

    def fake_create_live_app(db_path_arg, **kwargs):
        app_calls.append((db_path_arg, kwargs))
        return fake_app

    monkeypatch.setattr(live_app_module, "create_live_app", fake_create_live_app)
    from typer.testing import CliRunner

    result = CliRunner().invoke(
        cli.app,
        ["oracle-live", "--port", "8123", "--host", "127.0.0.1"],
    )
    assert result.exit_code == 0, result.output
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    assert captured["timeout_graceful_shutdown"] == 2
    assert captured["app"] is fake_app
    assert "capital 200" in result.output
    assert app_calls[-1][0] == db_path
    assert app_calls[-1][1]["capital"] == 200.0
    assert app_calls[-1][1]["money_workers"] == 2
    assert app_calls[-1][1]["money_interval_sec"] == 600.0
    assert app_calls[-1][1]["log_path"] == tmp_path / "oracle-record.log"

    future_log = tmp_path / "future.log"
    assert not future_log.exists()
    result = CliRunner().invoke(
        cli.app,
        [
            "oracle-live",
            "--db",
            str(db_path),
            "--log",
            str(future_log),
            "--port",
            "8124",
            "--capital",
            "350.5",
            "--money-workers",
            "4",
            "--money-interval-sec",
            "120",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["port"] == 8124
    assert "capital 350.5" in result.output
    assert app_calls[-1][1]["capital"] == 350.5
    assert app_calls[-1][1]["money_workers"] == 4
    assert app_calls[-1][1]["money_interval_sec"] == 120.0
    assert app_calls[-1][1]["log_path"] == future_log

    for bad in (
        ["--capital", "0"],
        ["--money-workers", "0"],
        ["--money-interval-sec", "29"],
    ):
        result = CliRunner().invoke(cli.app, ["oracle-live", *bad])
        assert result.exit_code != 0, bad

    result = CliRunner().invoke(cli.app, ["oracle-live", "--host", ""])
    assert result.exit_code != 0
    assert "empty" in result.output.lower()
