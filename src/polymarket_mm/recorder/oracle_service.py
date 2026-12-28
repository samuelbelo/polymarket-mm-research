"""Live oracle recorder: Polymarket crypto books, Binance ticks, Deribit IV and fair values."""

from __future__ import annotations

import asyncio
import logging
import math
import signal
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx

from polymarket_mm.client import PolymarketClient
from polymarket_mm.config import Settings
from polymarket_mm.oracle.fair import (
    VolPoint,
    VolSurface,
    ewma_realized_vol,
    fair_probability,
    resolve_sigma,
    year_fraction,
)
from polymarket_mm.oracle.types import AssetSpec, CryptoMarket
from polymarket_mm.orderbook import OrderBook
from polymarket_mm.recorder.binance import BinanceFeed
from polymarket_mm.recorder.deribit import DeribitPoller, OptionQuote
from polymarket_mm.recorder.feed import FeedEvent, MarketFeed, TradeEvent
from polymarket_mm.recorder.policy import SnapshotPolicy
from polymarket_mm.recorder.service import (
    _finish_session,
    _init_session,
    _insert_reward_rates,
    _now_ms,
    _touch_session,
    _wait_for_stop,
)
from polymarket_mm.scanner.crypto import discover_crypto_markets, fetch_resolutions
from polymarket_mm.storage.oracle_db import (
    connect_oracle,
    load_oracle_markets,
    upsert_oracle_markets,
)
from polymarket_mm.storage.writer import BatchWriter

log = logging.getLogger(__name__)

FIRST_SPOT_WAIT_SEC = 15.0
FAIR_INTERVAL_SEC = 1.0
RESOLUTION_LOOP_INTERVAL_SEC = 1.0
RESOLUTION_POLL_SEC = 300.0
RESOLUTION_RETRY_WINDOW_MS = 24 * 60 * 60 * 1000
RESOLUTION_FALLBACK_DELAY_MS = 5_000
RESOLUTION_FALLBACK_RETRY_MS = 15_000
RESOLUTION_CANDLE_MS = 60_000
EXIT_GRACE_MS = 15 * 60_000
RESTART_BLOCK_MS = 10 * 60_000
NORMAL_CLOSE_PAUSE_SEC = 2.0
FEED_RESTART_PAUSE_SEC = 2.0
AUX_RESTART_PAUSE_SEC = 2.0
MANAGER_TICK_SEC = 0.25
LAST_SEEN_INTERVAL_SEC = 5.0
STATUS_INTERVAL_SEC = 60.0
BINANCE_BOOK_MAX_AGE_NS = 5_000_000_000
DERIBIT_POLL_MAX_AGE_MS = 60_000
FAIR_CHANGE_THRESHOLD = 0.0005
FAIR_HEARTBEAT_MS = 30_000


@dataclass(frozen=True, slots=True)
class FairValue:
    ts_ms: int
    recv_ns: int
    condition_id: str
    asset: str
    spot: float
    strike: float
    t_years: float
    sigma: float
    sigma_source: str
    p_fair: float
    pm_bid: float | None
    pm_ask: float | None
    pm_mid: float | None

    def to_row(self) -> dict[str, Any]:
        return {
            "ts_ms": self.ts_ms,
            "recv_ns": self.recv_ns,
            "condition_id": self.condition_id,
            "asset": self.asset,
            "spot": self.spot,
            "strike": self.strike,
            "t_years": self.t_years,
            "sigma": self.sigma,
            "sigma_source": self.sigma_source,
            "p_fair": self.p_fair,
            "pm_bid": self.pm_bid,
            "pm_ask": self.pm_ask,
            "pm_mid": self.pm_mid,
        }


@dataclass(frozen=True, slots=True)
class KlineClose:
    open_ms: int
    close: float
    closed: bool = True


@dataclass(frozen=True, slots=True)
class MarketDiff:
    added: frozenset[str]
    removed: frozenset[str]

    @property
    def changed(self) -> bool:
        return bool(self.added or self.removed)


def build_surface(quotes: Sequence[OptionQuote], as_of_ms: int) -> VolSurface:
    """Build a decimal-IV vol surface from Deribit percentage quotes."""
    points = [
        VolPoint(
            expiry_ms=quote.expiry_ts_ms,
            strike=quote.strike,
            forward=quote.underlying_price,
            iv=quote.mark_iv / 100.0,
        )
        for quote in quotes
    ]
    return VolSurface(points, as_of_ms)


class SurfaceCache:
    """Cache the Deribit surface per asset keyed by the poll timestamp."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[int, VolSurface]] = {}

    def get(
        self, asset: str, poll: tuple[int, float | None, Sequence[OptionQuote]] | None
    ) -> tuple[VolSurface | None, int | None]:
        if poll is None:
            return None, None
        ts_ms, _, quotes = poll
        cached = self._entries.get(asset)
        if cached is not None and cached[0] == ts_ms:
            return cached[1], ts_ms
        surface = build_surface(quotes, ts_ms)
        self._entries[asset] = (ts_ms, surface)
        return surface, ts_ms


def compute_fair_value(
    market: CryptoMarket,
    *,
    now_ms: int,
    now_ns: int,
    spot: float | None,
    spot_recv_ns: int | None,
    surface: VolSurface | None,
    surface_ts_ms: int | None,
    realized: float | None,
    last_price: float | None,
    pm_bid: float | None,
    pm_ask: float | None,
    pm_mid: float | None,
) -> FairValue | None:
    """Compute one fair value row, applying the staleness and source rules."""
    if spot is None or not math.isfinite(spot) or spot <= 0 or spot_recv_ns is None:
        return None
    if now_ns - spot_recv_ns > BINANCE_BOOK_MAX_AGE_NS:
        return None
    if surface_ts_ms is None or now_ms - surface_ts_ms > DERIBIT_POLL_MAX_AGE_MS:
        surface = None
    resolved = resolve_sigma(surface, realized, market.strike, spot, now_ms, market.expiry_ts_ms)
    if resolved is None:
        return None
    sigma, source = resolved
    half_spread_frac = 0.0
    if (
        pm_bid is not None
        and pm_ask is not None
        and pm_mid is not None
        and pm_mid > 0
        and pm_ask >= pm_bid
    ):
        half_spread_frac = (pm_ask - pm_bid) / (2.0 * pm_mid)
    p_fair = fair_probability(
        spot,
        market.strike,
        now_ms,
        market.expiry_ts_ms,
        sigma,
        sigma_short=realized,
        last_price=last_price,
        half_spread_frac=half_spread_frac,
    )
    return FairValue(
        ts_ms=now_ms,
        recv_ns=now_ns,
        condition_id=market.condition_id,
        asset=market.asset,
        spot=spot,
        strike=market.strike,
        t_years=year_fraction(now_ms, market.expiry_ts_ms),
        sigma=sigma,
        sigma_source=source,
        p_fair=p_fair,
        pm_bid=pm_bid,
        pm_ask=pm_ask,
        pm_mid=pm_mid,
    )


def should_write_fair(
    previous: FairValue | None,
    current: FairValue,
    *,
    threshold: float = FAIR_CHANGE_THRESHOLD,
    heartbeat_ms: int = FAIR_HEARTBEAT_MS,
) -> bool:
    """Write on the first row, fair move, Polymarket top change or heartbeat."""
    if previous is None:
        return True
    if abs(current.p_fair - previous.p_fair) >= threshold:
        return True
    if not _same_price(current.pm_bid, previous.pm_bid):
        return True
    if not _same_price(current.pm_ask, previous.pm_ask):
        return True
    if not _same_price(current.pm_mid, previous.pm_mid):
        return True
    return current.ts_ms - previous.ts_ms >= heartbeat_ms


def _same_price(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return abs(left - right) <= 1e-12


def diff_markets(current: Iterable[str], next_ids: Iterable[str]) -> MarketDiff:
    current_set = set(current)
    next_set = set(next_ids)
    return MarketDiff(frozenset(next_set - current_set), frozenset(current_set - next_set))


def prune_expired(tracked: Mapping[str, CryptoMarket], now_ms: int) -> dict[str, CryptoMarket]:
    return {
        condition_id: market
        for condition_id, market in tracked.items()
        if now_ms - market.expiry_ts_ms <= EXIT_GRACE_MS
    }


def merge_tracked(
    tracked: Mapping[str, CryptoMarket],
    discovered: Sequence[CryptoMarket],
    now_ms: int,
) -> dict[str, CryptoMarket]:
    """Add discovered markets, keep already tracked ones and drop only expired ones."""
    merged = dict(tracked)
    for market in discovered:
        merged[market.condition_id] = market
    return prune_expired(merged, now_ms)


def restart_blocked(markets: Iterable[CryptoMarket], now_ms: int) -> bool:
    """True while any market is within 10 minutes of expiry, before or after."""
    return any(abs(now_ms - market.expiry_ts_ms) < RESTART_BLOCK_MS for market in markets)


def has_live_market(markets: Iterable[CryptoMarket], now_ms: int) -> bool:
    return any(market.expiry_ts_ms > now_ms for market in markets)


def find_market_by_token(
    markets: Iterable[CryptoMarket], asset_id: str | None
) -> CryptoMarket | None:
    if asset_id is None:
        return None
    for market in markets:
        if asset_id == market.yes_token or asset_id == market.no_token:
            return market
    return None


def outcome_for_token(market: CryptoMarket, asset_id: str | None) -> str | None:
    if asset_id is None:
        return None
    if asset_id == market.yes_token:
        return "yes"
    if asset_id == market.no_token:
        return "no"
    return None


def parse_tick_size(detail: str | None) -> float | None:
    if detail is None:
        return None
    try:
        value = float(detail)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def resolution_open_ms(expiry_ts_ms: int) -> int:
    return expiry_ts_ms - RESOLUTION_CANDLE_MS


def select_candle_close(candles: Iterable[Any], open_ms: int) -> float | None:
    for candle in candles:
        if candle.open_ms == open_ms and candle.closed:
            return float(candle.close)
    return None


def parse_klines_closes(payload: Any, *, now_ms: int) -> list[KlineClose]:
    if not isinstance(payload, list):
        return []
    closes: list[KlineClose] = []
    for item in payload:
        if not isinstance(item, (list, tuple)) or len(item) < 5:
            continue
        try:
            open_ms = int(item[0])
            close = float(item[4])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close):
            continue
        closes.append(
            KlineClose(
                open_ms=open_ms,
                close=close,
                closed=now_ms >= open_ms + RESOLUTION_CANDLE_MS,
            )
        )
    return closes


def set_tick_size(
    conn: sqlite3.Connection, condition_id: str, tick_size: float, now_ms: int
) -> None:
    conn.execute(
        "UPDATE oracle_markets SET tick_size = ?, updated_ms = ? WHERE condition_id = ?",
        (tick_size, now_ms, condition_id),
    )


def set_resolved_outcome(
    conn: sqlite3.Connection,
    condition_id: str,
    outcome: str,
    resolved_ms: int,
    now_ms: int | None = None,
) -> None:
    updated_ms = resolved_ms if now_ms is None else now_ms
    conn.execute(
        "UPDATE oracle_markets SET resolved_outcome = ?, resolved_ms = ?, updated_ms = ? "
        "WHERE condition_id = ?",
        (outcome, resolved_ms, updated_ms, condition_id),
    )


def set_binance_close(
    conn: sqlite3.Connection, condition_id: str, close: float, now_ms: int
) -> None:
    conn.execute(
        "UPDATE oracle_markets SET binance_close = ?, updated_ms = ? WHERE condition_id = ?",
        (close, now_ms, condition_id),
    )


def save_oracle_markets(
    conn: sqlite3.Connection,
    session_id: int,
    markets: Sequence[CryptoMarket],
    new_ids: set[str],
    now_ms: int,
) -> None:
    upsert_oracle_markets(conn, markets, now_ms)
    new_markets = [market for market in markets if market.condition_id in new_ids]
    if not new_markets:
        return
    with conn:
        conn.executemany(
            "INSERT OR IGNORE INTO session_markets (session_id, condition_id) VALUES (?, ?)",
            [(session_id, market.condition_id) for market in new_markets],
        )
        _insert_reward_rates(conn, [market.to_market() for market in new_markets], now_ms)


def load_persisted_states(
    conn: sqlite3.Connection,
) -> tuple[dict[str, str], dict[str, float]]:
    resolved: dict[str, str] = {}
    closes: dict[str, float] = {}
    for row in conn.execute(
        "SELECT condition_id, resolved_outcome, binance_close FROM oracle_markets"
    ):
        outcome = row["resolved_outcome"]
        if outcome in ("yes", "no"):
            resolved[row["condition_id"]] = outcome
        if row["binance_close"] is not None:
            closes[row["condition_id"]] = float(row["binance_close"])
    return resolved, closes


@dataclass(slots=True)
class _FeedSession:
    markets: dict[str, CryptoMarket]
    token_to_condition: dict[str, str]
    feed: MarketFeed
    policy: SnapshotPolicy
    task: asyncio.Task[None] | None = None
    connections: int = 0


@dataclass(slots=True)
class _OracleState:
    tracked: dict[str, CryptoMarket] = field(default_factory=dict)
    feed_session: _FeedSession | None = None
    start_not_before: float = 0.0
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    block_logged: float = 0.0


@dataclass(slots=True)
class _Counters:
    snapshots: int = 0
    trades: int = 0
    feed_events: int = 0
    deribit_rows: int = 0
    fair_values: int = 0
    binance: dict[str, int] = field(default_factory=dict)
    pm_connections: int = 0
    pm_reconnects: int = 0
    resyncs: int = 0
    resync_requested: int = 0
    binance_connections: int = 0
    deribit_failures: int = 0


class _FeedLogCounter(logging.Handler):
    def __init__(self, counters: _Counters) -> None:
        super().__init__(level=logging.INFO)
        self._counters = counters

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message == "binance_connected":
            self._counters.binance_connections += 1
        elif message == "deribit_poll_failed":
            self._counters.deribit_failures += 1


async def _supervise(name: str, stop: asyncio.Event, run: Callable[[], Awaitable[None]]) -> None:
    while not stop.is_set():
        try:
            await run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("oracle_aux_failed", extra={"task": name, "error": repr(exc)})
        if stop.is_set():
            break
        try:
            await asyncio.wait_for(stop.wait(), timeout=AUX_RESTART_PAUSE_SEC)
        except TimeoutError:
            pass


async def _guard_aux(name: str, coro: Awaitable[None]) -> None:
    try:
        await coro
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("oracle_aux_task_failed", extra={"task": name, "error": repr(exc)})


async def _wait_spots(binance: Any, specs: Sequence[AssetSpec], stop: asyncio.Event) -> None:
    deadline = time.monotonic() + FIRST_SPOT_WAIT_SEC
    while not stop.is_set():
        if all(binance.latest_book(spec.binance_symbol) is not None for spec in specs):
            return
        if time.monotonic() >= deadline:
            missing = [
                spec.binance_symbol
                for spec in specs
                if binance.latest_book(spec.binance_symbol) is None
            ]
            log.warning("oracle_binance_spot_wait_timeout", extra={"missing": missing})
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.1)
        except TimeoutError:
            pass


async def _wait_task(task: asyncio.Task[Any], wait_sec: float) -> bool:
    if not task.done():
        await asyncio.wait({task}, timeout=wait_sec)
    return task.done()


def _consume_task_error(task: asyncio.Task[Any]) -> BaseException | None:
    if not task.done() or task.cancelled():
        return None
    return task.exception()


async def run_oracle_recorder(
    settings: Settings,
    client: PolymarketClient,
    *,
    assets: Sequence[AssetSpec],
    max_days: float,
    duration_sec: float | None,
    db_path: Path,
    strike_band_pct: float | None,
) -> None:
    writer = BatchWriter(
        db_path,
        settings.batch_max_rows,
        settings.batch_flush_sec,
        connect_fn=connect_oracle,
    )
    await writer.start()
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    signals: list[tuple[signal.Signals, Any, bool]] = []
    counters = _Counters()
    log_counter = _FeedLogCounter(counters)
    attached_loggers = [
        logging.getLogger("polymarket_mm.recorder.binance"),
        logging.getLogger("polymarket_mm.recorder.deribit"),
    ]
    for logger in attached_loggers:
        logger.addHandler(log_counter)
    http: httpx.AsyncClient | None = None

    def restore_signals() -> None:
        for sig, previous, via_loop in reversed(signals):
            if via_loop:
                try:
                    loop.remove_signal_handler(sig)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass
            if previous is not None:
                try:
                    signal.signal(sig, previous)
                except (ValueError, OSError, RuntimeError):
                    log.warning("signal_restore_failed", extra={"signal": sig.name})
        signals.clear()

    try:
        started_ms = _now_ms()
        session_id = await writer.run(lambda conn: _init_session(conn, [], started_ms))
        sid = session_id
        specs = list(assets)
        symbol_by_asset = {spec.asset: spec.binance_symbol for spec in specs}
        state = _OracleState()
        all_markets: dict[str, CryptoMarket] = {}
        session_conditions: set[str] = set()
        resolved_state, binance_close_state = await writer.run(load_persisted_states)
        stored_markets = await writer.run(load_oracle_markets)
        stored_cutoff_ms = _now_ms() - RESOLUTION_RETRY_WINDOW_MS
        for stored in stored_markets:
            if stored.expiry_ts_ms >= stored_cutoff_ms:
                all_markets[stored.condition_id] = stored
        next_candle_logged: set[str] = set()
        fallback_next_ms: dict[tuple[str, str], int] = {}
        surface_cache = SurfaceCache()
        last_fair: dict[str, FairValue] = {}
        db_queue: asyncio.Queue[tuple[str, str, Any, int]] = asyncio.Queue()
        discovery_lock = asyncio.Lock()

        def on_binance_row(table: str, row: dict[str, Any]) -> None:
            writer.add(table, row)
            kind = str(row.get("kind", ""))
            counters.binance[kind] = counters.binance.get(kind, 0) + 1

        def on_deribit_row(table: str, row: dict[str, Any]) -> None:
            writer.add(table, row)
            counters.deribit_rows += 1

        binance = BinanceFeed(
            settings,
            [spec.binance_symbol for spec in specs],
            on_row=on_binance_row,
        )
        deribit = DeribitPoller(
            settings,
            specs,
            horizon_days=max_days,
            on_row=on_deribit_row,
        )
        http = httpx.AsyncClient(timeout=settings.http_timeout_sec)

        def update_tick_size(condition_id: str, tick_size: float) -> None:
            market = all_markets.get(condition_id)
            if market is None:
                return
            updated = replace(market, tick_size=tick_size)
            all_markets[condition_id] = updated
            if condition_id in state.tracked:
                state.tracked[condition_id] = updated
            session = state.feed_session
            if session is not None and condition_id in session.markets:
                session.markets[condition_id] = updated

        def handle_tick_size_change(
            token_to_condition: Mapping[str, str], event: FeedEvent
        ) -> None:
            condition_id = token_to_condition.get(event.asset_id or "")
            if condition_id is None:
                log.warning("tick_size_unknown_asset", extra={"asset_id": event.asset_id})
                return
            tick_size = parse_tick_size(event.detail)
            if tick_size is None:
                log.warning(
                    "tick_size_invalid",
                    extra={"condition_id": condition_id, "detail": event.detail},
                )
                return
            update_tick_size(condition_id, tick_size)
            db_queue.put_nowait(("tick_size", condition_id, tick_size, event.ts_ms))
            log.info(
                "oracle_tick_size_change",
                extra={"condition_id": condition_id, "tick_size": tick_size},
            )

        def handle_market_resolved(token_to_condition: Mapping[str, str], event: FeedEvent) -> None:
            condition_id = token_to_condition.get(event.asset_id or "")
            market = all_markets.get(condition_id) if condition_id is not None else None
            if market is None:
                market = find_market_by_token(all_markets.values(), event.asset_id)
                condition_id = market.condition_id if market is not None else None
            if market is None or condition_id is None:
                log.warning("oracle_resolved_unknown_asset", extra={"asset_id": event.asset_id})
                return
            outcome = outcome_for_token(market, event.asset_id)
            if outcome is None:
                log.warning(
                    "oracle_resolved_invalid_outcome",
                    extra={"condition_id": condition_id, "asset_id": event.asset_id},
                )
                return
            previous = resolved_state.get(condition_id)
            if previous is not None:
                if previous != outcome:
                    log.warning(
                        "oracle_resolved_conflict",
                        extra={
                            "condition_id": condition_id,
                            "previous": previous,
                            "outcome": outcome,
                        },
                    )
                return
            resolved_state[condition_id] = outcome
            db_queue.put_nowait(("resolved", condition_id, outcome, event.ts_ms))
            log.info(
                "oracle_market_resolved",
                extra={"condition_id": condition_id, "outcome": outcome, "source": "event"},
            )

        def start_feed(markets: dict[str, CryptoMarket]) -> _FeedSession:
            tokens = [
                token
                for market in markets.values()
                for token in (market.yes_token, market.no_token)
            ]
            token_to_condition = {
                token: market.condition_id
                for market in markets.values()
                for token in (market.yes_token, market.no_token)
            }
            feed = MarketFeed(settings, client, tokens, stop_on_normal_close=True)
            policy = SnapshotPolicy(
                [market.to_market() for market in markets.values()],
                feed.store.books,
                session_id=sid,
                snapshot_interval_sec=settings.snapshot_interval_sec,
                snapshot_heartbeat_sec=settings.snapshot_heartbeat_sec,
                record_both_tokens=False,
                top_depth=settings.oracle_top_depth,
            )
            session = _FeedSession(
                markets=dict(markets),
                token_to_condition=token_to_condition,
                feed=feed,
                policy=policy,
            )

            def add_snapshot_rows(rows: list[dict[str, Any]]) -> None:
                for row in rows:
                    writer.add("book_snapshots", row)
                    counters.snapshots += 1

            def on_book(book: OrderBook) -> None:
                add_snapshot_rows(policy.handle_book(book, _now_ms(), time.monotonic()))

            def on_trade(trade: TradeEvent) -> None:
                condition_id = token_to_condition.get(trade.asset_id)
                if condition_id is None:
                    log.warning("trade_unknown_asset", extra={"asset_id": trade.asset_id})
                    return
                writer.add(
                    "trades",
                    {
                        "ts_ms": trade.ts_ms,
                        "exchange_ts_ms": trade.exchange_ts_ms,
                        "session_id": sid,
                        "condition_id": condition_id,
                        "asset_id": trade.asset_id,
                        "price": trade.price,
                        "size": trade.size,
                        "side": trade.side,
                        "fee_rate_bps": trade.fee_rate_bps,
                        "transaction_hash": trade.transaction_hash,
                    },
                )
                counters.trades += 1

            def on_event(event: FeedEvent) -> None:
                writer.add(
                    "feed_events",
                    {
                        "ts_ms": event.ts_ms,
                        "session_id": sid,
                        "event": event.event,
                        "asset_id": event.asset_id,
                        "detail": event.detail,
                    },
                )
                counters.feed_events += 1
                if event.event == "connected":
                    policy.set_connected(True)
                    policy.mark_all_sync()
                    counters.pm_connections += 1
                    if session.connections > 0:
                        counters.pm_reconnects += 1
                    session.connections += 1
                elif event.event == "disconnected":
                    policy.set_connected(False)
                elif event.event == "resync_requested":
                    policy.mark_sync(event.asset_id)
                    counters.resync_requested += 1
                elif event.event == "resynced":
                    counters.resyncs += 1
                elif event.event == "tick_size_change":
                    handle_tick_size_change(token_to_condition, event)
                elif event.event == "market_resolved":
                    handle_market_resolved(token_to_condition, event)

            feed.on_trade = on_trade
            feed.on_event = on_event
            feed.store.subscribe(on_book)
            session.task = asyncio.create_task(feed.run(stop))
            return session

        async def stop_feed_session(session: _FeedSession) -> None:
            task = session.task
            if task is None or task.done():
                return
            task.cancel()
            if not await _wait_task(task, 2.5):
                log.warning("oracle_feed_stop_timeout")
                return
            exc = _consume_task_error(task)
            if exc is not None:
                log.warning("oracle_feed_task_failed", extra={"error": repr(exc)})

        async def shutdown_feed_session(session: _FeedSession) -> None:
            task = session.task
            if task is None or task.done():
                return
            if not await _wait_task(task, 2.5):
                task.cancel()
                if not await _wait_task(task, 2.5):
                    log.warning("oracle_feed_shutdown_timeout")
                    return
            exc = _consume_task_error(task)
            if exc is not None:
                log.warning("oracle_feed_task_failed", extra={"error": repr(exc)})

        async def discover_once() -> None:
            async with discovery_lock:
                spots: dict[str, float] = {}
                for spec in specs:
                    book = binance.latest_book(spec.binance_symbol)
                    if book is None:
                        continue
                    if not (math.isfinite(book.bid) and math.isfinite(book.ask)):
                        continue
                    if book.bid <= 0 or book.ask <= 0:
                        continue
                    spots[spec.asset] = (book.bid + book.ask) / 2.0
                now_ms = _now_ms()
                try:
                    discovered = await discover_crypto_markets(
                        client,
                        specs,
                        now_ms=now_ms,
                        max_days=max_days,
                        spot_by_asset=spots or None,
                        strike_band_pct=strike_band_pct,
                    )
                except Exception as exc:
                    log.warning(
                        "oracle_discovery_failed",
                        extra={"error": f"{type(exc).__name__}: {exc}"},
                    )
                    return
                if not discovered:
                    log.warning(
                        "oracle_discovery_empty",
                        extra={"assets": [spec.asset for spec in specs]},
                    )
                for market in discovered:
                    all_markets[market.condition_id] = market
                previous_ids = set(state.tracked)
                merged = merge_tracked(state.tracked, discovered, now_ms)
                for condition_id, market in merged.items():
                    all_markets.setdefault(condition_id, market)
                new_ids = {
                    condition_id
                    for condition_id in merged
                    if condition_id not in session_conditions
                }
                state.tracked = merged
                diff = diff_markets(previous_ids, merged.keys())
                if diff.changed:
                    log.info(
                        "oracle_markets_updated",
                        extra={
                            "tracked": len(merged),
                            "added": len(diff.added),
                            "removed": len(diff.removed),
                        },
                    )
                    state.wake.set()
                if merged:
                    try:
                        await writer.run(
                            lambda conn: save_oracle_markets(
                                conn, sid, list(merged.values()), new_ids, now_ms
                            )
                        )
                        session_conditions.update(new_ids)
                    except Exception as exc:
                        log.warning(
                            "oracle_markets_save_failed",
                            extra={"error": repr(exc)},
                        )

        def apply_db_event(
            conn: sqlite3.Connection,
            item: tuple[str, str, Any, int],
            now_ms: int,
        ) -> None:
            kind, condition_id, value, ts_ms = item
            if kind == "tick_size":
                set_tick_size(conn, condition_id, float(value), ts_ms)
            elif kind == "resolved":
                set_resolved_outcome(conn, condition_id, str(value), ts_ms, now_ms)

        async def db_events_loop() -> None:
            while True:
                item = await db_queue.get()
                try:
                    await writer.run(lambda conn, item=item: apply_db_event(conn, item, _now_ms()))
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("oracle_db_event_failed", extra={"error": repr(exc)})
                finally:
                    db_queue.task_done()

        def pm_top(
            session: _FeedSession | None, market: CryptoMarket
        ) -> tuple[float | None, float | None, float | None]:
            if session is None:
                return None, None, None
            book = session.feed.store.books.get(market.yes_token)
            if book is None or not book.synced:
                return None, None, None
            bid = book.best_bid
            ask = book.best_ask
            mid = (bid + ask) / 2.0 if bid is not None and ask is not None else None
            return bid, ask, mid

        def fair_pass() -> None:
            now_ns = time.time_ns()
            now_ms = now_ns // 1_000_000
            session = state.feed_session
            realized_by_asset: dict[str, float | None] = {}
            for spec in specs:
                closes = [kline.close for kline in binance.closed_klines(spec.binance_symbol)]
                realized_by_asset[spec.asset] = (
                    ewma_realized_vol(closes) if len(closes) >= 3 else None
                )
            for market in list(state.tracked.values()):
                if market.expiry_ts_ms <= now_ms:
                    continue
                symbol = symbol_by_asset.get(market.asset)
                book = binance.latest_book(symbol) if symbol is not None else None
                spot: float | None = None
                spot_recv_ns: int | None = None
                if book is not None and math.isfinite(book.bid) and math.isfinite(book.ask):
                    if book.bid > 0 and book.ask > 0:
                        spot = (book.bid + book.ask) / 2.0
                        spot_recv_ns = book.recv_ns
                poll = deribit.latest(market.asset)
                surface, surface_ts_ms = surface_cache.get(market.asset, poll)
                trade = binance.latest_trade(symbol) if symbol is not None else None
                last_price = trade.price if trade is not None and trade.price > 0 else None
                pm_bid, pm_ask, pm_mid = pm_top(session, market)
                fair = compute_fair_value(
                    market,
                    now_ms=now_ms,
                    now_ns=now_ns,
                    spot=spot,
                    spot_recv_ns=spot_recv_ns,
                    surface=surface,
                    surface_ts_ms=surface_ts_ms,
                    realized=realized_by_asset.get(market.asset),
                    last_price=last_price,
                    pm_bid=pm_bid,
                    pm_ask=pm_ask,
                    pm_mid=pm_mid,
                )
                if fair is None:
                    continue
                if should_write_fair(last_fair.get(market.condition_id), fair):
                    writer.add("fair_values", fair.to_row())
                    counters.fair_values += 1
                    last_fair[market.condition_id] = fair

        async def fair_loop() -> None:
            while not stop.is_set():
                try:
                    fair_pass()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("oracle_fair_failed", extra={"error": repr(exc)})
                if not await _wait_for_stop(stop, FAIR_INTERVAL_SEC):
                    break

        async def persist_binance_close(condition_id: str, close: float) -> None:
            now_ms = _now_ms()
            await writer.run(lambda conn: set_binance_close(conn, condition_id, close, now_ms))
            binance_close_state[condition_id] = close
            log.info(
                "oracle_binance_close",
                extra={"condition_id": condition_id, "binance_close": close},
            )

        def log_next_candle(market: CryptoMarket, close: float) -> None:
            next_candle_logged.add(market.condition_id)
            log.info(
                "oracle_next_candle_close",
                extra={
                    "condition_id": market.condition_id,
                    "asset": market.asset,
                    "expiry_ts_ms": market.expiry_ts_ms,
                    "open_ms": market.expiry_ts_ms,
                    "close": close,
                },
            )

        async def fetch_resolution_fallback(market: CryptoMarket, kind: str, now_ms: int) -> None:
            key = (market.condition_id, kind)
            if now_ms < fallback_next_ms.get(key, 0):
                return
            fallback_next_ms[key] = now_ms + RESOLUTION_FALLBACK_RETRY_MS
            symbol = symbol_by_asset.get(market.asset)
            if symbol is None or http is None:
                return
            start_ms = resolution_open_ms(market.expiry_ts_ms)
            url = f"{settings.binance_rest_url.rstrip('/')}/api/v3/klines"
            try:
                response = await http.get(
                    url,
                    params={
                        "symbol": symbol,
                        "interval": "1m",
                        "startTime": start_ms,
                        "limit": 2,
                    },
                )
                response.raise_for_status()
                candles = parse_klines_closes(response.json(), now_ms=now_ms)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning(
                    "oracle_resolution_fallback_failed",
                    extra={
                        "condition_id": market.condition_id,
                        "symbol": symbol,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                return
            if market.condition_id not in binance_close_state:
                close = select_candle_close(candles, start_ms)
                if close is not None:
                    await persist_binance_close(market.condition_id, close)
            if market.condition_id not in next_candle_logged:
                next_close = select_candle_close(candles, market.expiry_ts_ms)
                if next_close is not None:
                    log_next_candle(market, next_close)

        async def resolution_pass() -> None:
            now_ms = _now_ms()
            for market in list(all_markets.values()):
                if market.expiry_ts_ms > now_ms:
                    continue
                if now_ms - market.expiry_ts_ms > RESOLUTION_RETRY_WINDOW_MS:
                    continue
                symbol = symbol_by_asset.get(market.asset)
                candles = binance.closed_klines(symbol) if symbol is not None else ()
                start_ms = resolution_open_ms(market.expiry_ts_ms)
                if market.condition_id not in binance_close_state:
                    close = select_candle_close(candles, start_ms)
                    if close is not None:
                        await persist_binance_close(market.condition_id, close)
                    elif now_ms >= market.expiry_ts_ms + RESOLUTION_FALLBACK_DELAY_MS:
                        await fetch_resolution_fallback(market, "resolution", now_ms)
                if market.condition_id not in next_candle_logged:
                    next_close = select_candle_close(candles, market.expiry_ts_ms)
                    if next_close is not None:
                        log_next_candle(market, next_close)
                    elif (
                        now_ms
                        >= market.expiry_ts_ms + RESOLUTION_CANDLE_MS + RESOLUTION_FALLBACK_DELAY_MS
                    ):
                        await fetch_resolution_fallback(market, "next", now_ms)

        async def resolution_loop() -> None:
            while not stop.is_set():
                try:
                    await resolution_pass()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("oracle_resolution_failed", extra={"error": repr(exc)})
                if not await _wait_for_stop(stop, RESOLUTION_LOOP_INTERVAL_SEC):
                    break

        async def poll_resolutions_once() -> None:
            now_ms = _now_ms()
            candidates = [
                condition_id
                for condition_id, market in all_markets.items()
                if condition_id not in resolved_state
                and market.expiry_ts_ms <= now_ms
                and now_ms - market.expiry_ts_ms <= RESOLUTION_RETRY_WINDOW_MS
            ]
            if not candidates:
                return
            outcomes = await fetch_resolutions(client, candidates)
            for condition_id, outcome in outcomes.items():
                if outcome not in ("yes", "no") or condition_id in resolved_state:
                    continue
                resolved_state[condition_id] = outcome
                ts_ms = _now_ms()
                await writer.run(
                    lambda conn, cid=condition_id, out=outcome, ts=ts_ms: set_resolved_outcome(
                        conn, cid, out, ts, ts
                    )
                )
                log.info(
                    "oracle_market_resolved",
                    extra={"condition_id": condition_id, "outcome": outcome, "source": "poll"},
                )

        async def resolution_poll_loop() -> None:
            while not stop.is_set():
                try:
                    await poll_resolutions_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("oracle_resolution_poll_failed", extra={"error": repr(exc)})
                if not await _wait_for_stop(stop, RESOLUTION_POLL_SEC):
                    break

        async def pm_tick_loop() -> None:
            interval = max(
                0.01,
                min(
                    0.25,
                    settings.snapshot_interval_sec / 4,
                    settings.snapshot_heartbeat_sec / 4,
                ),
            )
            while await _wait_for_stop(stop, interval):
                session = state.feed_session
                if session is None:
                    continue
                try:
                    rows = session.policy.tick(_now_ms(), time.monotonic())
                    for row in rows:
                        writer.add("book_snapshots", row)
                        counters.snapshots += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("oracle_pm_tick_failed", extra={"error": repr(exc)})

        async def last_seen_loop() -> None:
            while await _wait_for_stop(stop, LAST_SEEN_INTERVAL_SEC):
                now_ms = _now_ms()
                try:
                    await writer.run(
                        lambda conn, session_id=sid, ts=now_ms: _touch_session(conn, session_id, ts)
                    )
                except Exception:
                    log.exception("last_seen_update_failed")

        def db_size_mb() -> float:
            try:
                return round(db_path.stat().st_size / 1_048_576, 3)
            except OSError:
                return 0.0

        async def status_loop() -> None:
            while await _wait_for_stop(stop, STATUS_INTERVAL_SEC):
                by_asset: dict[str, int] = {}
                for market in state.tracked.values():
                    by_asset[market.asset] = by_asset.get(market.asset, 0) + 1
                log.info(
                    "oracle_recorder_status",
                    extra={
                        "session_id": sid,
                        "markets_by_asset": by_asset,
                        "tracked_markets": len(state.tracked),
                        "book_snapshots": counters.snapshots,
                        "trades": counters.trades,
                        "feed_events": counters.feed_events,
                        "binance": dict(counters.binance),
                        "deribit_iv": counters.deribit_rows,
                        "fair_values": counters.fair_values,
                        "pending_rows": writer.pending_rows,
                        "reconnects": {
                            "polymarket": counters.pm_reconnects,
                            "binance": max(0, counters.binance_connections - 1),
                            "deribit_failures": counters.deribit_failures,
                        },
                        "db_size_mb": db_size_mb(),
                    },
                )

        async def writer_guard() -> None:
            error_task = asyncio.create_task(writer.wait_error())
            stop_task = asyncio.create_task(stop.wait())
            try:
                done, _ = await asyncio.wait(
                    [error_task, stop_task], return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                for task in (error_task, stop_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(error_task, stop_task, return_exceptions=True)
            if error_task in done and not error_task.cancelled():
                error = error_task.result()
                log.error(
                    "oracle_recorder_stopping",
                    extra={"reason": "writer_buffer_full", "error": repr(error)},
                )
                raise error

        async def stop_after_duration() -> None:
            if duration_sec is None:
                return
            try:
                await asyncio.wait_for(stop.wait(), timeout=duration_sec)
            except TimeoutError:
                stop.set()

        async def feed_manager_step() -> None:
            now_mono = time.monotonic()
            session = state.feed_session
            if session is not None and session.task is not None and session.task.done():
                state.feed_session = None
                exc = _consume_task_error(session.task)
                if exc is not None:
                    log.warning("oracle_feed_task_failed", extra={"error": repr(exc)})
                    state.start_not_before = time.monotonic() + FEED_RESTART_PAUSE_SEC
                elif session.feed.ended_normally and not stop.is_set():
                    log.info(
                        "oracle_feed_closed_normally",
                        extra={"markets": len(session.markets)},
                    )
                    await discover_once()
                    if has_live_market(state.tracked.values(), _now_ms()):
                        state.start_not_before = time.monotonic() + NORMAL_CLOSE_PAUSE_SEC
                    else:
                        log.info("oracle_feed_waiting_for_discovery")
                        state.start_not_before = 0.0
                elif not stop.is_set():
                    state.start_not_before = time.monotonic() + FEED_RESTART_PAUSE_SEC
                session = None
            if stop.is_set():
                return
            now_ms = _now_ms()
            pruned = prune_expired(state.tracked, now_ms)
            if len(pruned) != len(state.tracked):
                state.tracked = pruned
                state.wake.set()
            if state.feed_session is None:
                if (
                    state.tracked
                    and has_live_market(state.tracked.values(), now_ms)
                    and time.monotonic() >= state.start_not_before
                ):
                    state.feed_session = start_feed(dict(state.tracked))
                return
            current = state.feed_session
            desired_ids = set(state.tracked)
            current_ids = set(current.markets)
            if desired_ids == current_ids:
                return
            combined = list(current.markets.values()) + [
                market
                for condition_id, market in state.tracked.items()
                if condition_id not in current.markets
            ]
            now_ms = _now_ms()
            if restart_blocked(combined, now_ms):
                if now_mono - state.block_logged >= 60.0:
                    log.info(
                        "oracle_feed_swap_postponed",
                        extra={
                            "current": len(current_ids),
                            "next": len(desired_ids),
                        },
                    )
                    state.block_logged = now_mono
                return
            old = current
            state.feed_session = None
            await stop_feed_session(old)
            if state.tracked and not stop.is_set():
                state.feed_session = start_feed(dict(state.tracked))

        async def feed_manager_loop() -> None:
            while not stop.is_set():
                try:
                    await feed_manager_step()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("oracle_feed_manager_failed", extra={"error": repr(exc)})
                if stop.is_set():
                    break
                try:
                    await asyncio.wait_for(state.wake.wait(), timeout=MANAGER_TICK_SEC)
                except TimeoutError:
                    pass
                state.wake.clear()

        async def discovery_loop() -> None:
            while not stop.is_set():
                if not await _wait_for_stop(stop, settings.oracle_rediscover_sec):
                    break
                try:
                    await discover_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("oracle_discovery_failed", extra={"error": repr(exc)})

        async def backfill() -> None:
            try:
                await binance.backfill_klines(http)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("oracle_binance_backfill_failed", extra={"error": repr(exc)})

        def request_stop(signum: int, frame: Any) -> None:
            loop.call_soon_threadsafe(stop.set)

        handle_signals = [signal.SIGINT, signal.SIGTERM]
        sigbreak = getattr(signal, "SIGBREAK", None)
        if sigbreak is not None:
            handle_signals.append(sigbreak)
        for sig in handle_signals:
            try:
                previous = signal.getsignal(sig)
            except (ValueError, OSError):
                previous = None
            try:
                loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError):
                try:
                    signal.signal(sig, request_stop)
                except (ValueError, OSError, RuntimeError) as exc:
                    log.warning(
                        "signal_handler_unavailable",
                        extra={"signal": sig.name, "error": repr(exc)},
                    )
                    continue
                signals.append((sig, previous, False))
            else:
                signals.append((sig, previous, True))

        aux_tasks: list[asyncio.Task[Any]] = []

        async def guarded(name: str, coro: Awaitable[None]) -> None:
            await _guard_aux(name, coro)

        def spawn(name: str, coro: Awaitable[None]) -> asyncio.Task[Any]:
            task = asyncio.create_task(guarded(name, coro))
            aux_tasks.append(task)
            return task

        spawn("binance", _supervise("binance", stop, lambda: binance.run(stop)))
        spawn("deribit", _supervise("deribit", stop, lambda: deribit.run(stop)))
        spawn("backfill", backfill())

        await _wait_spots(binance, specs, stop)
        if not stop.is_set():
            await discover_once()

        spawn("discovery", discovery_loop())
        spawn("fair", fair_loop())
        spawn("resolution", resolution_loop())
        spawn("resolution_poll", resolution_poll_loop())
        spawn("db_events", db_events_loop())
        spawn("pm_tick", pm_tick_loop())
        spawn("last_seen", last_seen_loop())
        spawn("status", status_loop())
        spawn("feed_manager", feed_manager_loop())
        writer_guard_task = asyncio.create_task(writer_guard())
        duration_task: asyncio.Task[Any] | None = None
        if duration_sec is not None:
            duration_task = asyncio.create_task(stop_after_duration())

        error: BaseException | None = None
        stop_waiter = asyncio.create_task(stop.wait())
        watched: list[asyncio.Task[Any]] = [*aux_tasks, writer_guard_task, stop_waiter]
        if duration_task is not None:
            watched.append(duration_task)
        pending: set[asyncio.Task[Any]] = set(watched)
        try:
            while not stop.is_set() and pending:
                done, _ = await asyncio.wait(
                    [*pending, stop_waiter], return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    if task is stop_waiter:
                        continue
                    pending.discard(task)
                    if task is writer_guard_task:
                        exc = _consume_task_error(task)
                        if exc is not None and error is None:
                            error = exc
                    elif task.cancelled():
                        continue
                    elif task.exception() is not None:
                        log.warning(
                            "oracle_aux_task_failed",
                            extra={"error": repr(task.exception())},
                        )
                if error is not None or stop_waiter in done or stop.is_set():
                    break
            if error is None:
                exc = _consume_task_error(writer_guard_task)
                if exc is not None:
                    error = exc
        finally:
            stop.set()
            session = state.feed_session
            if session is not None:
                state.feed_session = None
                await shutdown_feed_session(session)
            try:
                await asyncio.wait_for(db_queue.join(), timeout=1.0)
            except Exception:
                log.warning("oracle_db_queue_drain_timeout")
            for task in [*aux_tasks, writer_guard_task, stop_waiter]:
                if not task.done():
                    task.cancel()
            if duration_task is not None and not duration_task.done():
                duration_task.cancel()
            gather_tasks = [*aux_tasks, writer_guard_task, stop_waiter]
            if duration_task is not None:
                gather_tasks.append(duration_task)
            results = await asyncio.gather(*gather_tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception) and error is None:
                    error = result
            if writer.error is None:
                await writer.flush()
                end_ms = _now_ms()
                await writer.run(lambda conn: _finish_session(conn, sid, end_ms))
            else:
                log.warning(
                    "oracle_recorder_skipping_final_flush",
                    extra={"error": repr(writer.error)},
                )
        if error is not None:
            raise error
    finally:
        try:
            if http is not None:
                try:
                    await http.aclose()
                except Exception:
                    pass
            for logger in attached_loggers:
                logger.removeHandler(log_counter)
        finally:
            try:
                await writer.close()
            finally:
                restore_signals()
