import asyncio
import sqlite3
import time
from dataclasses import replace
from typing import Any

import pytest

from polymarket_mm.config import Settings
from polymarket_mm.oracle.fair import fair_probability, year_fraction
from polymarket_mm.oracle.types import NO_FEE, AssetSpec, CryptoMarket
from polymarket_mm.orderbook import BookStore
from polymarket_mm.recorder import oracle_service
from polymarket_mm.recorder.binance import BinanceBook, BinanceKline, BinanceTrade
from polymarket_mm.recorder.deribit import OptionQuote
from polymarket_mm.recorder.feed import FeedEvent
from polymarket_mm.recorder.oracle_service import (
    FAIR_HEARTBEAT_MS,
    FairValue,
    KlineClose,
    build_surface,
    compute_fair_value,
    diff_markets,
    find_market_by_token,
    has_live_market,
    merge_tracked,
    outcome_for_token,
    parse_klines_closes,
    parse_tick_size,
    prune_expired,
    resolution_open_ms,
    restart_blocked,
    run_oracle_recorder,
    select_candle_close,
    set_binance_close,
    set_resolved_outcome,
    set_tick_size,
    should_write_fair,
)
from polymarket_mm.storage.oracle_db import connect_oracle, upsert_oracle_markets

NOW_MS = 1_800_000_000_000
DAY_MS = 86_400_000
SECOND_NS = 1_000_000_000
BTC = AssetSpec(
    asset="btc",
    gamma_tag="bitcoin",
    slug_prefix="bitcoin",
    binance_symbol="BTCUSDT",
    deribit_currency="BTC",
    deribit_prefix="BTC",
    deribit_index="btc_usd",
)


def make_market(**overrides: Any) -> CryptoMarket:
    base = CryptoMarket(
        condition_id="0xabc",
        asset="btc",
        kind="above",
        strike=100_000.0,
        expiry_ts_ms=NOW_MS + DAY_MS,
        event_slug="bitcoin-above-on-january-1-2027",
        slug="bitcoin-above-on-january-1-2027",
        question="Will Bitcoin be above $100,000?",
        yes_token="yes-token",
        no_token="no-token",
        tick_size=0.01,
        min_order_size=5.0,
        fee=NO_FEE,
        reward_daily_usd=1.0,
        rewards_min_size=10.0,
        rewards_max_spread=0.05,
    )
    return replace(base, **overrides)


def make_quote(
    *,
    expiry_ts_ms: int,
    strike: float = 100_000.0,
    underlying: float = 100_000.0,
    mark_iv: float = 50.0,
) -> OptionQuote:
    return OptionQuote(
        asset="btc",
        instrument_name=f"BTC-TEST-{strike:.0f}-C",
        expiry_ts_ms=expiry_ts_ms,
        strike=strike,
        option_type="C",
        mark_iv=mark_iv,
        underlying_price=underlying,
        mark_price=1.0,
        bid_price=0.9,
        ask_price=1.1,
        open_interest=10.0,
    )


def make_fair(
    *,
    p_fair: float = 0.5,
    ts_ms: int = NOW_MS,
    pm_bid: float | None = 0.48,
    pm_ask: float | None = 0.52,
    pm_mid: float | None = 0.50,
) -> FairValue:
    return FairValue(
        ts_ms=ts_ms,
        recv_ns=ts_ms * 1_000_000,
        condition_id="0xabc",
        asset="btc",
        spot=100_000.0,
        strike=100_000.0,
        t_years=year_fraction(ts_ms, ts_ms + DAY_MS),
        sigma=0.5,
        sigma_source="deribit",
        p_fair=p_fair,
        pm_bid=pm_bid,
        pm_ask=pm_ask,
        pm_mid=pm_mid,
    )


def test_build_surface_converts_percent_to_decimal_and_cache_reuses():
    expiry = NOW_MS + 30 * DAY_MS
    quote = make_quote(expiry_ts_ms=expiry, mark_iv=55.0)
    surface = build_surface([quote], as_of_ms=NOW_MS)
    assert not surface.empty
    assert surface.sigma(100_000.0, 100_000.0, NOW_MS, expiry) == pytest.approx(0.55)

    cache = oracle_service.SurfaceCache()
    poll = (NOW_MS, 100_000.0, [quote])
    first, ts_first = cache.get("btc", poll)
    again, ts_again = cache.get("btc", poll)
    assert first is again
    assert (ts_first, ts_again) == (NOW_MS, NOW_MS)
    later, ts_later = cache.get("btc", (NOW_MS + 10_000, 100_000.0, [quote]))
    assert later is not first
    assert ts_later == NOW_MS + 10_000
    assert cache.get("btc", None) == (None, None)


def test_compute_fair_value_uses_deribit_and_last_candle_route():
    expiry = NOW_MS + DAY_MS
    market = make_market(expiry_ts_ms=expiry, strike=100_000.0)
    surface = build_surface([make_quote(expiry_ts_ms=expiry, mark_iv=50.0)], NOW_MS)
    now_ns = NOW_MS * 1_000_000
    fair = compute_fair_value(
        market,
        now_ms=NOW_MS,
        now_ns=now_ns,
        spot=100_000.0,
        spot_recv_ns=now_ns - SECOND_NS,
        surface=surface,
        surface_ts_ms=NOW_MS,
        realized=0.8,
        last_price=100_010.0,
        pm_bid=0.48,
        pm_ask=0.52,
        pm_mid=0.50,
    )
    assert fair is not None
    assert fair.sigma_source == "deribit"
    assert fair.sigma == pytest.approx(0.5)
    half_spread = (0.52 - 0.48) / (2.0 * 0.50)
    expected = fair_probability(
        100_000.0,
        100_000.0,
        NOW_MS,
        expiry,
        0.5,
        sigma_short=0.8,
        last_price=100_010.0,
        half_spread_frac=half_spread,
    )
    assert fair.p_fair == pytest.approx(expected)
    assert fair.pm_bid == 0.48
    assert fair.pm_ask == 0.52
    assert fair.pm_mid == 0.50
    assert fair.t_years == pytest.approx(year_fraction(NOW_MS, expiry))
    row = fair.to_row()
    assert row["sigma_source"] == "deribit"
    assert row["condition_id"] == market.condition_id

    last_minute_market = make_market(expiry_ts_ms=NOW_MS + 30_000, strike=100_100.0)
    last_minute = compute_fair_value(
        last_minute_market,
        now_ms=NOW_MS,
        now_ns=now_ns,
        spot=100_000.0,
        spot_recv_ns=now_ns - SECOND_NS,
        surface=surface,
        surface_ts_ms=NOW_MS,
        realized=0.8,
        last_price=100_500.0,
        pm_bid=0.47,
        pm_ask=0.53,
        pm_mid=0.50,
    )
    assert last_minute is not None
    assert last_minute.p_fair == pytest.approx(
        fair_probability(
            100_000.0,
            100_100.0,
            NOW_MS,
            NOW_MS + 30_000,
            0.5,
            sigma_short=0.8,
            last_price=100_500.0,
            half_spread_frac=(0.53 - 0.47) / (2.0 * 0.50),
        )
    )
    assert last_minute.p_fair > 0.4

    outside_last_minute_market = make_market(expiry_ts_ms=NOW_MS + 120_000, strike=100_100.0)
    outside = compute_fair_value(
        outside_last_minute_market,
        now_ms=NOW_MS,
        now_ns=now_ns,
        spot=100_000.0,
        spot_recv_ns=now_ns - SECOND_NS,
        surface=surface,
        surface_ts_ms=NOW_MS,
        realized=0.8,
        last_price=100_500.0,
        pm_bid=0.47,
        pm_ask=0.53,
        pm_mid=0.50,
    )
    assert outside is not None
    assert outside.p_fair == pytest.approx(
        fair_probability(
            100_000.0,
            100_100.0,
            NOW_MS,
            NOW_MS + 120_000,
            0.5,
            sigma_short=0.8,
            last_price=100_500.0,
            half_spread_frac=(0.53 - 0.47) / (2.0 * 0.50),
        )
    )
    assert outside.p_fair < 0.3


def test_compute_fair_value_staleness_fallbacks_and_missing_spot():
    expiry = NOW_MS + DAY_MS
    market = make_market(expiry_ts_ms=expiry)
    surface = build_surface([make_quote(expiry_ts_ms=expiry, mark_iv=50.0)], NOW_MS)
    now_ns = NOW_MS * 1_000_000
    base_kwargs: dict[str, Any] = {
        "now_ms": NOW_MS,
        "now_ns": now_ns,
        "spot": 100_000.0,
        "spot_recv_ns": now_ns - SECOND_NS,
        "surface": surface,
        "surface_ts_ms": NOW_MS,
        "realized": 0.8,
        "last_price": 100_000.0,
        "pm_bid": 0.48,
        "pm_ask": 0.52,
        "pm_mid": 0.50,
    }
    stale_deribit = compute_fair_value(
        market,
        **{**base_kwargs, "surface_ts_ms": NOW_MS - 60_001},
    )
    assert stale_deribit is not None
    assert stale_deribit.sigma_source == "realized"
    assert stale_deribit.sigma == pytest.approx(0.8)
    assert stale_deribit.p_fair == pytest.approx(
        fair_probability(
            100_000.0,
            100_000.0,
            NOW_MS,
            expiry,
            0.8,
            sigma_short=0.8,
            last_price=100_000.0,
            half_spread_frac=0.04,
        )
    )

    fresh_deribit = compute_fair_value(
        market,
        **{**base_kwargs, "surface_ts_ms": NOW_MS - 60_000},
    )
    assert fresh_deribit is not None
    assert fresh_deribit.sigma_source == "deribit"

    no_realized = compute_fair_value(
        market,
        **{**base_kwargs, "surface_ts_ms": NOW_MS - 60_001, "realized": None},
    )
    assert no_realized is None

    stale_spot = compute_fair_value(
        market,
        **{**base_kwargs, "spot_recv_ns": now_ns - 5_000_000_001},
    )
    assert stale_spot is None
    edge_spot = compute_fair_value(
        market,
        **{**base_kwargs, "spot_recv_ns": now_ns - 5_000_000_000},
    )
    assert edge_spot is not None

    missing_spot = compute_fair_value(market, **{**base_kwargs, "spot": None})
    assert missing_spot is None


def test_should_write_fair_change_top_and_heartbeat_rules():
    previous = make_fair(p_fair=0.5000, ts_ms=NOW_MS)
    assert should_write_fair(None, previous) is True
    below = make_fair(p_fair=0.5004, ts_ms=NOW_MS + 10_000)
    assert should_write_fair(previous, below) is False
    at_threshold = make_fair(p_fair=0.50051, ts_ms=NOW_MS + 10_000)
    assert should_write_fair(previous, at_threshold) is True
    negative_move = make_fair(p_fair=0.49949, ts_ms=NOW_MS + 10_000)
    assert should_write_fair(previous, negative_move) is True

    top_mid_changed = make_fair(p_fair=0.5000, ts_ms=NOW_MS + 1_000, pm_mid=0.51)
    assert should_write_fair(previous, top_mid_changed) is True
    top_bid_changed = make_fair(p_fair=0.5000, ts_ms=NOW_MS + 1_000, pm_bid=0.49)
    assert should_write_fair(previous, top_bid_changed) is True
    top_ask_changed = make_fair(p_fair=0.5000, ts_ms=NOW_MS + 1_000, pm_ask=0.51)
    assert should_write_fair(previous, top_ask_changed) is True
    none_to_value = make_fair(p_fair=0.5000, ts_ms=NOW_MS + 1_000, pm_bid=None)
    assert should_write_fair(previous, none_to_value) is True

    just_before = make_fair(p_fair=0.5000, ts_ms=NOW_MS + FAIR_HEARTBEAT_MS - 1)
    assert should_write_fair(previous, just_before) is False
    at_heartbeat = make_fair(p_fair=0.5000, ts_ms=NOW_MS + FAIR_HEARTBEAT_MS)
    assert should_write_fair(previous, at_heartbeat) is True


def test_tracked_set_diff_merge_and_restart_block():
    live = make_market(condition_id="a", expiry_ts_ms=NOW_MS + 3_600_000)
    old = make_market(condition_id="old", expiry_ts_ms=NOW_MS - 16 * 60_000)
    recent_expired = make_market(condition_id="recent", expiry_ts_ms=NOW_MS - 14 * 60_000)
    discovered = make_market(condition_id="b", expiry_ts_ms=NOW_MS + 5_000_000)

    tracked = {"a": live, "old": old, "recent": recent_expired}
    merged = merge_tracked(tracked, [discovered], NOW_MS)
    assert set(merged) == {"a", "recent", "b"}
    assert merged["a"] == live
    assert merged["b"] == discovered

    kept_without_discovery = merge_tracked({"a": live}, [], NOW_MS)
    assert set(kept_without_discovery) == {"a"}
    assert set(prune_expired(tracked, NOW_MS)) == {"a", "recent"}

    diff = diff_markets(["a", "old"], ["a", "b", "recent"])
    assert diff.changed
    assert diff.added == frozenset({"b", "recent"})
    assert diff.removed == frozenset({"old"})
    assert not diff_markets(["a"], ["a"]).changed

    assert restart_blocked([make_market(expiry_ts_ms=NOW_MS + 9 * 60_000)], NOW_MS)
    assert restart_blocked([make_market(expiry_ts_ms=NOW_MS - 9 * 60_000)], NOW_MS)
    assert restart_blocked([make_market(expiry_ts_ms=NOW_MS + 10 * 60_000 - 1)], NOW_MS)
    assert not restart_blocked([make_market(expiry_ts_ms=NOW_MS + 11 * 60_000)], NOW_MS)
    assert not restart_blocked([make_market(expiry_ts_ms=NOW_MS - 11 * 60_000)], NOW_MS)
    assert not restart_blocked([], NOW_MS)

    assert has_live_market([live], NOW_MS)
    assert not has_live_market([make_market(expiry_ts_ms=NOW_MS - 1)], NOW_MS)


def test_resolution_candle_selection_rest_parse_and_binance_close_write(tmp_path):
    expiry = NOW_MS
    assert resolution_open_ms(expiry) == expiry - 60_000
    detail_open = expiry - 60_000
    klines = [
        BinanceKline(
            symbol="BTCUSDT",
            open_ms=expiry - 120_000,
            close_ms=expiry - 60_001,
            open=99.0,
            high=100.0,
            low=98.0,
            close=100.0,
            volume=1.0,
            closed=True,
            event_ms=expiry - 60_000,
            recv_ns=1,
        ),
        BinanceKline(
            symbol="BTCUSDT",
            open_ms=detail_open,
            close_ms=expiry - 1,
            open=100.0,
            high=102.0,
            low=99.0,
            close=101.5,
            volume=1.0,
            closed=True,
            event_ms=expiry,
            recv_ns=2,
        ),
        BinanceKline(
            symbol="BTCUSDT",
            open_ms=expiry,
            close_ms=expiry + 59_999,
            open=101.5,
            high=103.0,
            low=101.0,
            close=102.5,
            volume=1.0,
            closed=True,
            event_ms=expiry + 60_000,
            recv_ns=3,
        ),
    ]
    assert select_candle_close(klines, detail_open) == 101.5
    assert select_candle_close(klines, expiry) == 102.5
    not_closed = [KlineClose(open_ms=detail_open, close=101.5, closed=False)]
    assert select_candle_close(not_closed, detail_open) is None

    payload = [
        [detail_open, "100.0", "102.0", "99.0", "101.5", "12.0", expiry - 1],
        [expiry, "101.5", "103.0", "101.0", "102.5", "7.0", expiry + 59_999],
    ]
    at_expiry = parse_klines_closes(payload, now_ms=expiry)
    assert [(c.open_ms, c.close, c.closed) for c in at_expiry] == [
        (detail_open, 101.5, True),
        (expiry, 102.5, False),
    ]
    assert select_candle_close(at_expiry, detail_open) == 101.5
    assert select_candle_close(at_expiry, expiry) is None
    later = parse_klines_closes(payload, now_ms=expiry + 60_000)
    assert select_candle_close(later, expiry) == 102.5
    assert parse_klines_closes("bad", now_ms=expiry) == []

    market = make_market()
    conn = connect_oracle(tmp_path / "oracle.db")
    try:
        with conn:
            upsert_oracle_markets(conn, [market], NOW_MS)
        with conn:
            set_binance_close(conn, market.condition_id, 101.5, NOW_MS + 1_000)
        row = conn.execute(
            "SELECT binance_close, updated_ms FROM oracle_markets WHERE condition_id = ?",
            (market.condition_id,),
        ).fetchone()
        assert row["binance_close"] == 101.5
        assert row["updated_ms"] == NOW_MS + 1_000
    finally:
        conn.close()


def test_market_resolved_tick_size_mapping_and_db_updates(tmp_path):
    first = make_market(condition_id="0x1", yes_token="y1", no_token="n1")
    second = make_market(condition_id="0x2", yes_token="y2", no_token="n2")
    markets = [first, second]
    assert find_market_by_token(markets, "y2") is second
    assert find_market_by_token(markets, "n1") is first
    assert find_market_by_token(markets, "missing") is None
    assert find_market_by_token(markets, None) is None
    assert outcome_for_token(first, "y1") == "yes"
    assert outcome_for_token(first, "n1") == "no"
    assert outcome_for_token(first, "y2") is None
    assert outcome_for_token(first, None) is None

    assert parse_tick_size("0.001") == 0.001
    assert parse_tick_size("0.01") == 0.01
    for bad in (None, "", "abc", "0", "-0.01", "nan", "inf"):
        assert parse_tick_size(bad) is None

    conn = connect_oracle(tmp_path / "oracle.db")
    try:
        with conn:
            upsert_oracle_markets(conn, [first], NOW_MS)
        with conn:
            set_tick_size(conn, first.condition_id, 0.001, NOW_MS + 100)
            set_resolved_outcome(
                conn,
                first.condition_id,
                outcome_for_token(first, "y1") or "",
                resolved_ms=NOW_MS + 500,
                now_ms=NOW_MS + 600,
            )
        row = conn.execute(
            "SELECT tick_size, resolved_outcome, resolved_ms, updated_ms "
            "FROM oracle_markets WHERE condition_id = ?",
            (first.condition_id,),
        ).fetchone()
        assert row["tick_size"] == 0.001
        assert row["resolved_outcome"] == "yes"
        assert row["resolved_ms"] == NOW_MS + 500
        assert row["updated_ms"] == NOW_MS + 600
    finally:
        conn.close()


class FakeBinanceFeed:
    def __init__(self, settings: Settings, symbols, *, on_row) -> None:
        self.symbols = list(symbols)
        self._on_row = on_row
        self._emitted_book = False

    async def backfill_klines(self, http, limit: int = 240) -> None:
        now_ms = int(time.time() * 1000)
        self._on_row(
            "binance_ticks",
            {
                "recv_ns": time.time_ns(),
                "event_ms": now_ms,
                "symbol": "BTCUSDT",
                "kind": "kline",
                "kline_open_ms": now_ms - 60_000,
                "kline_open": 100_000.0,
                "kline_high": 100_100.0,
                "kline_low": 99_900.0,
                "kline_close": 100_050.0,
                "kline_volume": 1.0,
                "kline_closed": 1,
            },
        )

    async def run(self, stop: asyncio.Event) -> None:
        if not self._emitted_book:
            self._emitted_book = True
            self._on_row(
                "binance_ticks",
                {
                    "recv_ns": time.time_ns(),
                    "event_ms": None,
                    "symbol": "BTCUSDT",
                    "kind": "book",
                    "bid": 100_000.0,
                    "ask": 100_002.0,
                    "bid_qty": 1.0,
                    "ask_qty": 1.0,
                    "update_id": 1,
                },
            )
        await stop.wait()

    def latest_book(self, symbol: str) -> BinanceBook | None:
        if symbol.upper() != "BTCUSDT":
            return None
        return BinanceBook(
            symbol="BTCUSDT",
            bid=100_000.0,
            ask=100_002.0,
            bid_qty=1.0,
            ask_qty=1.0,
            update_id=1,
            recv_ns=time.time_ns(),
            event_ms=None,
        )

    def latest_trade(self, symbol: str) -> BinanceTrade | None:
        if symbol.upper() != "BTCUSDT":
            return None
        now_ms = int(time.time() * 1000)
        return BinanceTrade(
            symbol="BTCUSDT",
            price=100_001.0,
            qty=0.1,
            is_buyer_maker=False,
            trade_ms=now_ms,
            agg_id=1,
            event_ms=now_ms,
            recv_ns=time.time_ns(),
        )

    def closed_klines(self, symbol: str):
        if symbol.upper() != "BTCUSDT":
            return ()
        now_ms = int(time.time() * 1000)
        closes = (99_900.0, 100_000.0, 100_100.0)
        return tuple(
            BinanceKline(
                symbol="BTCUSDT",
                open_ms=now_ms - (len(closes) - index) * 60_000,
                close_ms=now_ms - (len(closes) - index - 1) * 60_000 - 1,
                open=close,
                high=close * 1.001,
                low=close * 0.999,
                close=close,
                volume=1.0,
                closed=True,
                event_ms=now_ms,
                recv_ns=time.time_ns(),
            )
            for index, close in enumerate(closes)
        )


class FakeDeribitPoller:
    def __init__(self, settings: Settings, assets, *, horizon_days: float, on_row) -> None:
        self.assets = list(assets)
        self._on_row = on_row
        self._emitted = False

    async def run(self, stop: asyncio.Event) -> None:
        if not self._emitted:
            self._emitted = True
            now_ms = int(time.time() * 1000)
            self._on_row(
                "deribit_iv",
                {
                    "recv_ns": time.time_ns(),
                    "ts_ms": now_ms,
                    "asset": "btc",
                    "instrument_name": "BTC-TEST-100000-C",
                    "expiry_ts_ms": now_ms + 3_600_000,
                    "strike": 100_000.0,
                    "option_type": "C",
                    "mark_iv": 50.0,
                    "underlying_price": 100_000.0,
                    "index_price": 100_000.0,
                    "mark_price": 1.0,
                    "bid_price": 0.9,
                    "ask_price": 1.1,
                    "open_interest": 10.0,
                },
            )
        await stop.wait()

    def latest(self, asset: str):
        if asset != "btc":
            return None
        now_ms = int(time.time() * 1000)
        expiry = now_ms + 3_600_000
        return (
            now_ms,
            100_000.0,
            [make_quote(expiry_ts_ms=expiry, mark_iv=50.0, underlying=100_000.0)],
        )


class FakeMarketFeed:
    def __init__(self, settings, client, tokens, *, stop_on_normal_close: bool = False) -> None:
        self.tokens = list(tokens)
        self.store = BookStore(self.tokens)
        self.on_trade = None
        self.on_event = None
        self.ended_normally = False
        now_ms = int(time.time() * 1000)
        for book in self.store.books.values():
            book.apply_snapshot(
                [(0.48, 100.0)],
                [(0.52, 100.0)],
                ts_ms=now_ms,
                epoch="a",
                seq=1,
            )

    async def run(self, stop: asyncio.Event) -> None:
        assert self.on_event is not None
        self.on_event(FeedEvent("connected", None, None, int(time.time() * 1000)))
        for book in self.store.books.values():
            self.store.notify(book)
        try:
            await stop.wait()
        finally:
            self.on_event(FeedEvent("disconnected", None, "stopped", int(time.time() * 1000)))


class FakeDiscovery:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        client,
        assets,
        *,
        now_ms: int,
        max_days: float,
        spot_by_asset=None,
        strike_band_pct=None,
    ) -> list[CryptoMarket]:
        self.calls.append(
            {
                "now_ms": now_ms,
                "max_days": max_days,
                "spot_by_asset": spot_by_asset,
                "strike_band_pct": strike_band_pct,
            }
        )
        return [
            make_market(
                condition_id="0xintegration",
                expiry_ts_ms=now_ms + 3_600_000,
                yes_token="yes-int",
                no_token="no-int",
            )
        ]


async def fake_fetch_resolutions(client, condition_ids):
    return {}


async def test_run_oracle_recorder_short_integration(tmp_path, monkeypatch):
    db_path = tmp_path / "oracle.db"
    settings = Settings(
        _env_file=None,
        oracle_rediscover_sec=60.0,
        batch_max_rows=5,
        batch_flush_sec=0.05,
        snapshot_interval_sec=0.1,
        snapshot_heartbeat_sec=0.5,
        oracle_top_depth=5,
        binance_sample_ms=100,
    )
    discovery = FakeDiscovery()
    monkeypatch.setattr(oracle_service, "BinanceFeed", FakeBinanceFeed)
    monkeypatch.setattr(oracle_service, "DeribitPoller", FakeDeribitPoller)
    monkeypatch.setattr(oracle_service, "MarketFeed", FakeMarketFeed)
    monkeypatch.setattr(oracle_service, "discover_crypto_markets", discovery)
    monkeypatch.setattr(oracle_service, "fetch_resolutions", fake_fetch_resolutions)
    monkeypatch.setattr(oracle_service, "FAIR_INTERVAL_SEC", 0.05)
    monkeypatch.setattr(oracle_service, "RESOLUTION_LOOP_INTERVAL_SEC", 0.05)
    monkeypatch.setattr(oracle_service, "RESOLUTION_POLL_SEC", 60.0)
    monkeypatch.setattr(oracle_service, "MANAGER_TICK_SEC", 0.05)

    await asyncio.wait_for(
        run_oracle_recorder(
            settings,
            client=object(),  # type: ignore[arg-type]
            assets=[BTC],
            max_days=3,
            duration_sec=0.6,
            db_path=db_path,
            strike_band_pct=50.0,
        ),
        timeout=10.0,
    )

    assert discovery.calls
    assert discovery.calls[0]["max_days"] == 3
    assert discovery.calls[0]["strike_band_pct"] == 50.0
    assert discovery.calls[0]["spot_by_asset"]["btc"] == pytest.approx(100_001.0)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        session = conn.execute("SELECT * FROM sessions").fetchone()
        assert session is not None
        assert session["ended_ms"] is not None
        assert session["last_seen_ms"] == session["ended_ms"]
        session_mask = conn.execute(
            "SELECT COUNT(*) FROM session_markets WHERE condition_id = ?",
            ("0xintegration",),
        ).fetchone()[0]
        assert session_mask == 1
        market_row = conn.execute(
            "SELECT * FROM oracle_markets WHERE condition_id = ?", ("0xintegration",)
        ).fetchone()
        assert market_row is not None
        assert market_row["asset"] == "btc"
        assert market_row["strike"] == 100_000.0
        assert market_row["yes_token"] == "yes-int"
        assert market_row["no_token"] == "no-int"

        fair_rows = conn.execute("SELECT * FROM fair_values ORDER BY rowid").fetchall()
        assert fair_rows
        latest = fair_rows[-1]
        assert latest["condition_id"] == "0xintegration"
        assert latest["sigma_source"] == "deribit"
        assert latest["sigma"] == pytest.approx(0.5)
        assert latest["pm_bid"] == 0.48
        assert latest["pm_ask"] == 0.52
        assert latest["pm_mid"] == 0.5
        assert 0.0 < latest["p_fair"] < 1.0
        assert conn.execute("SELECT COUNT(*) FROM book_snapshots").fetchone()[0] >= 1
        assert conn.execute("SELECT COUNT(*) FROM binance_ticks").fetchone()[0] >= 2
        assert conn.execute("SELECT COUNT(*) FROM deribit_iv").fetchone()[0] >= 1
        events = [
            row["event"] for row in conn.execute("SELECT event FROM feed_events ORDER BY rowid")
        ]
        assert "connected" in events
        assert "disconnected" in events
    finally:
        conn.close()
