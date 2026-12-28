"""Read-only replay: window, market selection, keyset pagination and merge."""

from __future__ import annotations

import heapq
import json
import math
import sqlite3
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from polymarket_mm.models import Market
from polymarket_mm.storage.markets import market_from_row

PAGE_SIZE = 2000
MIN_TS_MS = -(1 << 63)
DEDUPE_LIMIT = 1024
SUPPORTED_FEED_EVENTS = (
    "connected",
    "disconnected",
    "resync_requested",
    "resynced",
    "tick_size_change",
    "market_resolved",
)
PRIORITY = {
    "connected": 0,
    "resync_requested": 0,
    "tick_size_change": 0,
    "reward_rate": 1,
    "trade": 2,
    "snapshot": 3,
    "resynced": 4,
    "disconnected": 4,
    "market_resolved": 4,
}


class UnknownMarketError(LookupError):
    pass


@dataclass(frozen=True, slots=True)
class SnapshotData:
    session_id: int
    reason: str
    best_bid: float
    best_ask: float
    midpoint: float
    adjusted_midpoint: float
    q_bid: float
    q_ask: float
    top_bids: tuple[tuple[float, float], ...]
    top_asks: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class TradeData:
    session_id: int
    price: float
    size: float
    side: str
    transaction_hash: str | None


@dataclass(frozen=True, slots=True)
class RateData:
    reward_daily_usd: float
    min_incentive_size: float
    max_incentive_spread: float


@dataclass(frozen=True, slots=True)
class FeedData:
    session_id: int
    event: str
    asset_id: str | None
    detail: str | None


@dataclass(frozen=True, slots=True)
class ReplayEvent:
    ts_ms: int
    priority: int
    rowid: int
    kind: str
    data: SnapshotData | TradeData | RateData | FeedData


@dataclass(frozen=True, slots=True)
class InitialState:
    rate: RateData
    tick_override: float | None
    session_connected: dict[int, bool]
    session_connected_rowid: dict[int, int | None]
    resolved: bool = False
    resolved_mark: float | None = None


def resolved_mark_from_event(
    market: Market,
    asset_id: str | None,
    detail: str | None,
) -> float | None:
    if asset_id is not None:
        if asset_id == market.yes_token:
            return 1.0
        if asset_id == market.no_token:
            return 0.0
        return None
    if detail is None:
        return None
    text = detail.strip().lower()
    if text in ("yes", "true", "1"):
        return 1.0
    if text in ("no", "false", "0"):
        return 0.0
    return None


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _max_value(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]) -> int | None:
    row = conn.execute(sql, params).fetchone()
    if row is None or row[0] is None:
        return None
    return int(row[0])


def latest_recorded_ms(conn: sqlite3.Connection) -> int | None:
    """Latest recorded timestamp without scanning book_snapshots."""
    candidates: list[int] = []
    has_sessions = _table_exists(conn, "sessions")
    has_markets = _table_exists(conn, "markets")
    has_snapshots = _table_exists(conn, "book_snapshots")
    has_trades = _table_exists(conn, "trades")
    has_rates = _table_exists(conn, "reward_rates")
    has_events = _table_exists(conn, "feed_events")
    if has_sessions:
        value = _max_value(conn, "SELECT MAX(COALESCE(ended_ms, last_seen_ms)) FROM sessions", ())
        if value is not None:
            candidates.append(value)
    if has_markets:
        markets = conn.execute("SELECT condition_id, yes_token, no_token FROM markets").fetchall()
        for row in markets:
            if has_snapshots:
                for token in (row["yes_token"], row["no_token"]):
                    value = _max_value(
                        conn,
                        "SELECT MAX(ts_ms) FROM book_snapshots WHERE asset_id = ?",
                        (token,),
                    )
                    if value is not None:
                        candidates.append(value)
            if has_trades:
                value = _max_value(
                    conn,
                    "SELECT MAX(ts_ms) FROM trades WHERE condition_id = ?",
                    (row["condition_id"],),
                )
                if value is not None:
                    candidates.append(value)
            if has_rates:
                value = _max_value(
                    conn,
                    "SELECT MAX(ts_ms) FROM reward_rates WHERE condition_id = ?",
                    (row["condition_id"],),
                )
                if value is not None:
                    candidates.append(value)
    if has_sessions and has_events:
        session_ids = conn.execute("SELECT id FROM sessions ORDER BY id").fetchall()
        for row in session_ids:
            value = _max_value(
                conn,
                "SELECT MAX(ts_ms) FROM feed_events WHERE session_id = ?",
                (row["id"],),
            )
            if value is not None:
                candidates.append(value)
    return max(candidates) if candidates else None


def earliest_recorded_ms(conn: sqlite3.Connection) -> int | None:
    candidates: list[int] = []
    has_sessions = _table_exists(conn, "sessions")
    has_markets = _table_exists(conn, "markets")
    has_snapshots = _table_exists(conn, "book_snapshots")
    has_trades = _table_exists(conn, "trades")
    has_rates = _table_exists(conn, "reward_rates")
    has_events = _table_exists(conn, "feed_events")
    if has_sessions:
        value = _max_value(conn, "SELECT MIN(started_ms) FROM sessions", ())
        if value is not None:
            candidates.append(value)
        if has_events:
            session_ids = conn.execute("SELECT id FROM sessions ORDER BY id").fetchall()
            for row in session_ids:
                value = _max_value(
                    conn,
                    "SELECT MIN(ts_ms) FROM feed_events WHERE session_id = ?",
                    (row["id"],),
                )
                if value is not None:
                    candidates.append(value)
    if has_markets:
        markets = conn.execute("SELECT condition_id, yes_token, no_token FROM markets").fetchall()
        for row in markets:
            if has_snapshots:
                for token in (row["yes_token"], row["no_token"]):
                    value = _max_value(
                        conn,
                        "SELECT MIN(ts_ms) FROM book_snapshots WHERE asset_id = ?",
                        (token,),
                    )
                    if value is not None:
                        candidates.append(value)
            if has_trades:
                value = _max_value(
                    conn,
                    "SELECT MIN(ts_ms) FROM trades WHERE condition_id = ?",
                    (row["condition_id"],),
                )
                if value is not None:
                    candidates.append(value)
            if has_rates:
                value = _max_value(
                    conn,
                    "SELECT MIN(ts_ms) FROM reward_rates WHERE condition_id = ?",
                    (row["condition_id"],),
                )
                if value is not None:
                    candidates.append(value)
    return min(candidates) if candidates else None


def select_markets(
    conn: sqlite3.Connection,
    market_query: str | None,
    window_start_ms: int,
    window_end_ms: int,
    top: int,
) -> list[Market]:
    if not _table_exists(conn, "markets"):
        if market_query is not None:
            raise UnknownMarketError(market_query)
        return []
    if market_query is not None:
        row = conn.execute(
            "SELECT * FROM markets WHERE condition_id = ?", (market_query,)
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM markets WHERE slug = ? ORDER BY condition_id LIMIT 1",
                (market_query,),
            ).fetchone()
        if row is None:
            raise UnknownMarketError(market_query)
        return [market_from_row(row)]
    has_rates = _table_exists(conn, "reward_rates")
    has_snapshots = _table_exists(conn, "book_snapshots")
    has_trades = _table_exists(conn, "trades")
    if not (has_snapshots or has_trades):
        return []
    rate_expr = (
        "COALESCE((SELECT r.reward_daily_usd FROM reward_rates r "
        "WHERE r.condition_id = m.condition_id AND r.ts_ms <= ? "
        "ORDER BY r.ts_ms DESC, r.rowid DESC LIMIT 1), m.reward_daily_usd)"
        if has_rates
        else "m.reward_daily_usd"
    )
    params: list[Any] = []
    if has_rates:
        params.append(window_end_ms)
    exists_parts: list[str] = []
    if has_snapshots:
        exists_parts.append(
            "EXISTS (SELECT 1 FROM book_snapshots s WHERE s.asset_id = m.yes_token "
            "AND s.ts_ms BETWEEN ? AND ?)"
        )
        params.extend([window_start_ms, window_end_ms])
    if has_trades:
        exists_parts.append(
            "EXISTS (SELECT 1 FROM trades t WHERE t.condition_id = m.condition_id "
            "AND t.ts_ms BETWEEN ? AND ?)"
        )
        params.extend([window_start_ms, window_end_ms])
    sql = (
        f"SELECT m.*, {rate_expr} AS latest_rate FROM markets m "
        f"WHERE {' OR '.join(exists_parts)} "
        "ORDER BY latest_rate DESC, m.condition_id ASC LIMIT ?"
    )
    params.append(top)
    rows = conn.execute(sql, params).fetchall()
    return [market_from_row(row) for row in rows]


def _iter_paged(
    conn: sqlite3.Connection,
    select_columns: str,
    from_where: str,
    params: tuple[Any, ...],
    start_ts_ms: int,
    end_ts_ms: int,
    page_size: int | None = None,
) -> Iterator[sqlite3.Row]:
    page = PAGE_SIZE if page_size is None else page_size
    last_ts: int | None = None
    last_rowid: int | None = None
    while True:
        if last_ts is None:
            sql = (
                f"SELECT {select_columns} FROM {from_where} "
                "AND ts_ms >= ? AND ts_ms <= ? "
                "ORDER BY ts_ms, rowid LIMIT ?"
            )
            rows = conn.execute(sql, (*params, start_ts_ms, end_ts_ms, page)).fetchall()
        else:
            sql = (
                f"SELECT {select_columns} FROM {from_where} "
                "AND ts_ms >= ? AND ts_ms <= ? "
                "AND (ts_ms > ? OR rowid > ?) "
                "ORDER BY ts_ms, rowid LIMIT ?"
            )
            rows = conn.execute(
                sql,
                (
                    *params,
                    last_ts,
                    end_ts_ms,
                    last_ts,
                    last_rowid,
                    page,
                ),
            ).fetchall()
        if not rows:
            break
        yield from rows
        if len(rows) < page:
            break
        last_ts = int(rows[-1]["ts_ms"])
        last_rowid = int(rows[-1]["rowid"])


def _market_session_ids(conn: sqlite3.Connection, condition_id: str) -> list[int]:
    if not _table_exists(conn, "session_markets"):
        return []
    rows = conn.execute(
        "SELECT session_id FROM session_markets WHERE condition_id = ? ORDER BY session_id",
        (condition_id,),
    ).fetchall()
    return [int(row["session_id"]) for row in rows]


def _parse_levels(text: str | None) -> tuple[tuple[float, float], ...]:
    if not text:
        return ()
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return ()
    if not isinstance(raw, list):
        return ()
    levels: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            price = float(item[0])
            size = float(item[1])
        except (TypeError, ValueError):
            continue
        if math.isfinite(price) and math.isfinite(size):
            levels.append((price, size))
    return tuple(levels)


def _parse_tick(detail: str | None) -> float | None:
    if detail is None:
        return None
    try:
        value = float(detail)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or not 0 < value < 1:
        return None
    return value


def load_initial_state(
    conn: sqlite3.Connection,
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
    page_size: int | None = None,
) -> InitialState:
    rate = RateData(
        reward_daily_usd=market.reward_daily_usd,
        min_incentive_size=market.min_incentive_size,
        max_incentive_spread=market.max_incentive_spread,
    )
    if _table_exists(conn, "reward_rates"):
        row = conn.execute(
            "SELECT reward_daily_usd, min_incentive_size, max_incentive_spread "
            "FROM reward_rates WHERE condition_id = ? AND ts_ms < ? "
            "ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
            (market.condition_id, window_start_ms),
        ).fetchone()
        if row is not None:
            rate = RateData(
                reward_daily_usd=float(row["reward_daily_usd"]),
                min_incentive_size=float(row["min_incentive_size"]),
                max_incentive_spread=float(row["max_incentive_spread"]),
            )
    session_ids = _market_session_ids(conn, market.condition_id)
    tick_override: float | None = None
    if _table_exists(conn, "feed_events") and session_ids:
        row = conn.execute(
            "SELECT e.detail FROM feed_events e "
            "JOIN session_markets sm ON sm.session_id = e.session_id "
            "WHERE sm.condition_id = ? AND e.ts_ms < ? "
            "AND e.event = 'tick_size_change' "
            "AND (e.asset_id = ? OR e.asset_id IS NULL) "
            "ORDER BY e.ts_ms DESC, e.rowid DESC LIMIT 1",
            (market.condition_id, window_start_ms, market.yes_token),
        ).fetchone()
        if row is not None:
            tick_override = _parse_tick(row["detail"])
    session_connected: dict[int, bool] = {session_id: False for session_id in session_ids}
    session_connected_rowid: dict[int, int | None] = {
        session_id: None for session_id in session_ids
    }
    resolved = False
    resolved_mark: float | None = None
    if _table_exists(conn, "feed_events") and session_ids:
        resolved_rows = conn.execute(
            "SELECT e.asset_id, e.detail FROM feed_events e "
            "JOIN session_markets sm ON sm.session_id = e.session_id "
            "WHERE sm.condition_id = ? AND e.event = 'market_resolved' "
            "AND e.ts_ms < ? "
            "ORDER BY e.ts_ms DESC, e.rowid DESC",
            (market.condition_id, window_start_ms),
        ).fetchall()
        for row in resolved_rows:
            mark = resolved_mark_from_event(market, row["asset_id"], row["detail"])
            if mark is not None:
                resolved = True
                resolved_mark = mark
                break
    if _table_exists(conn, "feed_events"):
        for session_id in session_ids:
            connected = False
            connected_rowid: int | None = None
            rows = _iter_paged(
                conn,
                "rowid, ts_ms, event",
                "feed_events WHERE session_id = ? AND event IN ('connected', 'disconnected')",
                (session_id,),
                MIN_TS_MS,
                window_start_ms - 1,
                page_size,
            )
            for row in rows:
                event = str(row["event"])
                rowid = int(row["rowid"])
                if event == "connected":
                    connected = True
                    connected_rowid = rowid
                elif event == "disconnected":
                    if connected_rowid is not None and rowid < connected_rowid:
                        continue
                    connected = False
            session_connected[session_id] = connected
            session_connected_rowid[session_id] = connected_rowid
    return InitialState(
        rate=rate,
        tick_override=tick_override,
        session_connected=session_connected,
        session_connected_rowid=session_connected_rowid,
        resolved=resolved,
        resolved_mark=resolved_mark,
    )


def _iter_snapshot_events(
    conn: sqlite3.Connection,
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
    page_size: int | None,
) -> Iterator[ReplayEvent]:
    if not _table_exists(conn, "book_snapshots"):
        return
    rows = _iter_paged(
        conn,
        "rowid, ts_ms, session_id, reason, best_bid, best_ask, midpoint, "
        "adjusted_midpoint, q_bid, q_ask, top_bids, top_asks",
        "book_snapshots WHERE asset_id = ?",
        (market.yes_token,),
        window_start_ms,
        window_end_ms,
        page_size,
    )
    for row in rows:
        yield ReplayEvent(
            ts_ms=int(row["ts_ms"]),
            priority=PRIORITY["snapshot"],
            rowid=int(row["rowid"]),
            kind="snapshot",
            data=SnapshotData(
                session_id=int(row["session_id"]),
                reason=str(row["reason"]),
                best_bid=float(row["best_bid"]),
                best_ask=float(row["best_ask"]),
                midpoint=float(row["midpoint"]),
                adjusted_midpoint=float(row["adjusted_midpoint"]),
                q_bid=float(row["q_bid"]),
                q_ask=float(row["q_ask"]),
                top_bids=_parse_levels(row["top_bids"]),
                top_asks=_parse_levels(row["top_asks"]),
            ),
        )


def _iter_trade_events(
    conn: sqlite3.Connection,
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
    page_size: int | None,
) -> Iterator[ReplayEvent]:
    if not _table_exists(conn, "trades"):
        return
    rows = _iter_paged(
        conn,
        "rowid, ts_ms, session_id, asset_id, price, size, side, transaction_hash",
        "trades WHERE condition_id = ?",
        (market.condition_id,),
        window_start_ms,
        window_end_ms,
        page_size,
    )
    seen: OrderedDict[str, list[tuple[str, float, float]]] = OrderedDict()
    for row in rows:
        asset_id = str(row["asset_id"])
        if asset_id == market.yes_token:
            token = "yes"
            price = float(row["price"])
            side = str(row["side"])
        elif asset_id == market.no_token:
            token = "no"
            price = 1.0 - float(row["price"])
            raw_side = str(row["side"])
            if raw_side == "BUY":
                side = "SELL"
            elif raw_side == "SELL":
                side = "BUY"
            else:
                continue
        else:
            continue
        if token == "yes" and side not in ("BUY", "SELL"):
            continue
        size = float(row["size"])
        tx_hash = row["transaction_hash"]
        if tx_hash:
            tx_key = str(tx_hash)
            entries = seen.get(tx_key)
            if entries is not None:
                duplicate = any(
                    prev_token != token
                    and abs(prev_size - size) <= 1e-9
                    and abs(prev_price - price) <= 1e-9
                    for prev_token, prev_price, prev_size in entries
                )
                if duplicate:
                    continue
                entries.append((token, price, size))
                if len(entries) > 4:
                    entries.pop(0)
                seen.move_to_end(tx_key)
            else:
                seen[tx_key] = [(token, price, size)]
                if len(seen) > DEDUPE_LIMIT:
                    seen.popitem(last=False)
        yield ReplayEvent(
            ts_ms=int(row["ts_ms"]),
            priority=PRIORITY["trade"],
            rowid=int(row["rowid"]),
            kind="trade",
            data=TradeData(
                session_id=int(row["session_id"]),
                price=price,
                size=size,
                side=side,
                transaction_hash=None if tx_hash is None else str(tx_hash),
            ),
        )


def _iter_rate_events(
    conn: sqlite3.Connection,
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
    page_size: int | None,
) -> Iterator[ReplayEvent]:
    if not _table_exists(conn, "reward_rates"):
        return
    rows = _iter_paged(
        conn,
        "rowid, ts_ms, reward_daily_usd, min_incentive_size, max_incentive_spread",
        "reward_rates WHERE condition_id = ?",
        (market.condition_id,),
        window_start_ms,
        window_end_ms,
        page_size,
    )
    for row in rows:
        yield ReplayEvent(
            ts_ms=int(row["ts_ms"]),
            priority=PRIORITY["reward_rate"],
            rowid=int(row["rowid"]),
            kind="reward_rate",
            data=RateData(
                reward_daily_usd=float(row["reward_daily_usd"]),
                min_incentive_size=float(row["min_incentive_size"]),
                max_incentive_spread=float(row["max_incentive_spread"]),
            ),
        )


def _iter_feed_events(
    conn: sqlite3.Connection,
    session_id: int,
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
    page_size: int | None,
) -> Iterator[ReplayEvent]:
    if not _table_exists(conn, "feed_events"):
        return
    rows = _iter_paged(
        conn,
        "rowid, ts_ms, event, asset_id, detail",
        "feed_events WHERE session_id = ? AND (asset_id IS NULL OR asset_id = ? OR asset_id = ?)",
        (
            session_id,
            market.yes_token,
            market.no_token,
        ),
        window_start_ms,
        window_end_ms,
        page_size,
    )

    def emit_bucket(bucket: list[sqlite3.Row]) -> list[ReplayEvent]:
        events: list[ReplayEvent] = []
        for row in bucket:
            event = str(row["event"])
            if event not in SUPPORTED_FEED_EVENTS:
                continue
            asset_id = None if row["asset_id"] is None else str(row["asset_id"])
            if (
                event in ("resync_requested", "resynced", "tick_size_change")
                and asset_id == market.no_token
            ):
                continue
            events.append(
                ReplayEvent(
                    ts_ms=int(row["ts_ms"]),
                    priority=PRIORITY[event],
                    rowid=int(row["rowid"]),
                    kind=event,
                    data=FeedData(
                        session_id=session_id,
                        event=event,
                        asset_id=asset_id,
                        detail=None if row["detail"] is None else str(row["detail"]),
                    ),
                )
            )
        events.sort(key=lambda event: (event.priority, event.rowid))
        return events

    bucket: list[sqlite3.Row] = []
    current_ts: int | None = None
    for row in rows:
        ts_ms = int(row["ts_ms"])
        if current_ts is None:
            current_ts = ts_ms
        if ts_ms != current_ts:
            yield from emit_bucket(bucket)
            bucket = []
            current_ts = ts_ms
        bucket.append(row)
    if bucket:
        yield from emit_bucket(bucket)


def iter_market_events(
    conn: sqlite3.Connection,
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
    page_size: int | None = None,
) -> Iterator[ReplayEvent]:
    generators: list[Iterator[ReplayEvent]] = [
        _iter_rate_events(conn, market, window_start_ms, window_end_ms, page_size),
        _iter_trade_events(conn, market, window_start_ms, window_end_ms, page_size),
        _iter_snapshot_events(conn, market, window_start_ms, window_end_ms, page_size),
    ]
    session_ids = _market_session_ids(conn, market.condition_id)
    for session_id in session_ids:
        generators.append(
            _iter_feed_events(
                conn,
                session_id,
                market,
                window_start_ms,
                window_end_ms,
                page_size,
            )
        )
    yield from heapq.merge(
        *generators,
        key=lambda event: (event.ts_ms, event.priority, event.rowid),
    )
