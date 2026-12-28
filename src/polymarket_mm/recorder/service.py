"""Run a recording session until stopped."""

import asyncio
import logging
import signal
import sqlite3
import time
from dataclasses import dataclass, replace
from typing import Any

from polymarket_mm.client import PolymarketClient
from polymarket_mm.config import Settings
from polymarket_mm.models import Market
from polymarket_mm.orderbook import OrderBook
from polymarket_mm.recorder.feed import FeedEvent, MarketFeed, TradeEvent
from polymarket_mm.recorder.policy import SnapshotPolicy
from polymarket_mm.storage.markets import upsert_markets
from polymarket_mm.storage.writer import BatchWriter

log = logging.getLogger(__name__)

LAST_SEEN_INTERVAL_SEC = 5.0
STATUS_INTERVAL_SEC = 60.0

_REWARD_RATE_SQL = (
    "INSERT INTO reward_rates "
    "(ts_ms, condition_id, reward_daily_usd, min_incentive_size, max_incentive_spread) "
    "VALUES (?, ?, ?, ?, ?)"
)


@dataclass(slots=True)
class _Counters:
    snapshots: int = 0
    trades: int = 0
    connections: int = 0
    resyncs: int = 0
    resync_requested: int = 0


def _now_ms() -> int:
    return int(time.time() * 1000)


def _insert_reward_rates(conn: sqlite3.Connection, markets: list[Market], ts_ms: int) -> None:
    conn.executemany(
        _REWARD_RATE_SQL,
        [
            (
                ts_ms,
                market.condition_id,
                market.reward_daily_usd,
                market.min_incentive_size,
                market.max_incentive_spread,
            )
            for market in markets
        ],
    )


def _init_session(conn: sqlite3.Connection, markets: list[Market], now_ms: int) -> int:
    upsert_markets(conn, markets, now_ms)
    cursor = conn.execute(
        "INSERT INTO sessions (started_ms, last_seen_ms) VALUES (?, ?)", (now_ms, now_ms)
    )
    session_id = int(cursor.lastrowid)
    conn.executemany(
        "INSERT INTO session_markets (session_id, condition_id) VALUES (?, ?)",
        [(session_id, market.condition_id) for market in markets],
    )
    _insert_reward_rates(conn, markets, now_ms)
    return session_id


def _save_rewards(conn: sqlite3.Connection, markets: list[Market], now_ms: int) -> None:
    upsert_markets(conn, markets, now_ms)
    _insert_reward_rates(conn, markets, now_ms)


def _touch_session(conn: sqlite3.Connection, session_id: int, now_ms: int) -> None:
    conn.execute("UPDATE sessions SET last_seen_ms = ? WHERE id = ?", (now_ms, session_id))


def _finish_session(conn: sqlite3.Connection, session_id: int, now_ms: int) -> None:
    conn.execute(
        "UPDATE sessions SET ended_ms = ?, last_seen_ms = ? WHERE id = ?",
        (now_ms, now_ms, session_id),
    )


async def _wait_for_stop(stop: asyncio.Event, wait_sec: float) -> bool:
    """Return True when the wait elapsed, False when stop was set."""
    try:
        await asyncio.wait_for(stop.wait(), timeout=wait_sec)
    except TimeoutError:
        return True
    return False


async def run_recorder(
    settings: Settings,
    client: PolymarketClient,
    markets: list[Market],
    duration_sec: float | None,
) -> None:
    writer = BatchWriter(settings.db_path, settings.batch_max_rows, settings.batch_flush_sec)
    await writer.start()
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    signals: list[tuple[signal.Signals, Any, bool]] = []
    session_id: int | None = None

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
        session_id = await writer.run(lambda conn: _init_session(conn, list(markets), started_ms))
        sid = session_id
        current_markets = list(markets)
        condition_by_token = {
            token: market.condition_id
            for market in current_markets
            for token in (market.yes_token, market.no_token)
        }
        tokens = [
            token for market in current_markets for token in (market.yes_token, market.no_token)
        ]
        counters = _Counters()
        feed = MarketFeed(settings, client, tokens)
        policy = SnapshotPolicy(
            current_markets,
            feed.store.books,
            session_id=sid,
            snapshot_interval_sec=settings.snapshot_interval_sec,
            snapshot_heartbeat_sec=settings.snapshot_heartbeat_sec,
            record_both_tokens=settings.record_both_tokens,
        )

        def add_snapshot_rows(rows: list[dict[str, Any]]) -> None:
            for row in rows:
                writer.add("book_snapshots", row)
                counters.snapshots += 1

        def on_book(book: OrderBook) -> None:
            add_snapshot_rows(policy.handle_book(book, _now_ms(), time.monotonic()))

        def on_trade(trade: TradeEvent) -> None:
            condition_id = condition_by_token.get(trade.asset_id)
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
            if event.event == "connected":
                policy.set_connected(True)
                policy.mark_all_sync()
                counters.connections += 1
            elif event.event == "disconnected":
                policy.set_connected(False)
            elif event.event == "resync_requested":
                policy.mark_sync(event.asset_id)
                counters.resync_requested += 1
            elif event.event == "resynced":
                counters.resyncs += 1

        feed.on_trade = on_trade
        feed.on_event = on_event
        feed.store.subscribe(on_book)

        async def tick_loop() -> None:
            interval = max(
                0.01,
                min(
                    0.25,
                    settings.snapshot_interval_sec / 4,
                    settings.snapshot_heartbeat_sec / 4,
                ),
            )
            while await _wait_for_stop(stop, interval):
                add_snapshot_rows(policy.tick(_now_ms(), time.monotonic()))

        async def last_seen_loop() -> None:
            while await _wait_for_stop(stop, LAST_SEEN_INTERVAL_SEC):
                now_ms = _now_ms()
                try:
                    await writer.run(
                        lambda conn, session_id=sid, ts=now_ms: _touch_session(conn, session_id, ts)
                    )
                except Exception:
                    log.exception("last_seen_update_failed")

        async def rewards_loop() -> None:
            while await _wait_for_stop(stop, settings.rewards_refresh_sec):
                try:
                    configs = await client.fetch_reward_configs()
                    by_condition = {config.condition_id: config for config in configs}
                    updated: list[Market] = []
                    for market in current_markets:
                        config = by_condition.get(market.condition_id)
                        if config is None:
                            updated.append(replace(market, reward_daily_usd=0.0))
                        else:
                            updated.append(
                                replace(
                                    market,
                                    reward_daily_usd=config.total_daily_rate,
                                    min_incentive_size=config.rewards_min_size,
                                    max_incentive_spread=config.rewards_max_spread / 100,
                                )
                            )
                    now_ms = _now_ms()
                    await writer.run(
                        lambda conn, rows=updated, ts=now_ms: _save_rewards(conn, rows, ts)
                    )
                    current_markets[:] = updated
                    for market in updated:
                        policy.update_market(market)
                except Exception as exc:
                    log.warning(
                        "rewards_refresh_failed",
                        extra={"error": f"{type(exc).__name__}: {exc}"},
                    )

        async def status_loop() -> None:
            while await _wait_for_stop(stop, STATUS_INTERVAL_SEC):
                log.info(
                    "recorder_status",
                    extra={
                        "session_id": sid,
                        "snapshots": counters.snapshots,
                        "trades": counters.trades,
                        "reconnects": max(0, counters.connections - 1),
                        "resyncs": counters.resyncs,
                        "pending_rows": writer.pending_rows,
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
                    "recorder_stopping",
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

        feed_task = asyncio.create_task(feed.run(stop))
        aux_tasks = [
            asyncio.create_task(tick_loop()),
            asyncio.create_task(last_seen_loop()),
            asyncio.create_task(rewards_loop()),
            asyncio.create_task(status_loop()),
            asyncio.create_task(writer_guard()),
        ]
        if duration_sec is not None:
            aux_tasks.append(asyncio.create_task(stop_after_duration()))
        error: BaseException | None = None
        stop_waiter = asyncio.create_task(stop.wait())
        pending: set[asyncio.Task[Any]] = {feed_task, *aux_tasks}
        try:
            while not stop.is_set() and pending:
                done, _ = await asyncio.wait(
                    [*pending, stop_waiter], return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    if task is stop_waiter:
                        continue
                    pending.discard(task)
                    if task.cancelled():
                        continue
                    exc = task.exception()
                    if exc is not None and error is None:
                        error = exc
                if error is not None or stop_waiter in done or stop.is_set():
                    break
        finally:
            stop.set()
            for task in aux_tasks:
                if not task.done():
                    task.cancel()
            stop_waiter.cancel()
            try:
                await asyncio.wait_for(feed_task, timeout=2.5)
            except TimeoutError:
                feed_task.cancel()
                await asyncio.gather(feed_task, return_exceptions=True)
            except asyncio.CancelledError:
                feed_task.cancel()
                await asyncio.gather(feed_task, return_exceptions=True)
            except Exception as exc:
                if error is None:
                    error = exc
            results = await asyncio.gather(*aux_tasks, stop_waiter, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception) and error is None:
                    error = result
            if writer.error is None:
                await writer.flush()
                end_ms = _now_ms()
                await writer.run(lambda conn: _finish_session(conn, sid, end_ms))
            else:
                log.warning(
                    "recorder_skipping_final_flush",
                    extra={"error": repr(writer.error)},
                )
        if error is not None:
            raise error
    finally:
        try:
            await writer.close()
        finally:
            restore_signals()
