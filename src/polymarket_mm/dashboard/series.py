"""Chart series of one market: book, competing liquidity, jumps and trades.

Valid data and jumps come from the same segmentation the report uses, so the chart
marks exactly the moves the report counts. Rows are streamed into compact arrays instead
of materialising sqlite rows and a full dict of quotes.
"""

import sqlite3
import threading
import time
from array import array
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from typing import Any, overload

from polymarket_mm.analytics.jumps import THRESHOLDS, WINDOWS_MS, find_jumps
from polymarket_mm.analytics.report import market_feed_intervals, max_snapshot_gap_ms
from polymarket_mm.config import Settings
from polymarket_mm.dashboard.queries import market_url
from polymarket_mm.models import Market

MAX_TRADES = 2_000
SERIES_TTL_SEC = 30.0
JUMP_WINDOW_MS = WINDOWS_MS[-1]  # the window behind the report's jumps per day
_JUMP_KEYS = dict(zip(THRESHOLDS, ("2c", "5c"), strict=True))
_PICKS_PER_BUCKET = 4

_SNAPSHOTS = (
    "SELECT ts_ms, midpoint, spread, eligible_bid_usd + eligible_ask_usd, best_bid, best_ask "
    "FROM book_snapshots WHERE asset_id = ? AND ts_ms BETWEEN ? AND ? ORDER BY ts_ms"
)
_TRADES_COUNT = "SELECT COUNT(*) FROM trades WHERE condition_id = ? AND ts_ms BETWEEN ? AND ?"
_TRADES_ALL = (
    "SELECT ts_ms, asset_id, price, size, side FROM trades "
    "WHERE condition_id = ? AND ts_ms BETWEEN ? AND ? ORDER BY ts_ms, rowid"
)
_TRADES_TOP = (
    "SELECT ts_ms, asset_id, price, size, side FROM trades "
    "WHERE condition_id = ? AND ts_ms BETWEEN ? AND ? "
    "ORDER BY price * size DESC, ts_ms, rowid LIMIT ?"
)


class _Columns(Sequence[tuple[int, float, float]]):
    """Light view over parallel arrays so downsample reads without a tuple list."""

    __slots__ = ("_ts", "_mid", "_spread")

    def __init__(self, ts: array, mid: array, spread: array) -> None:
        self._ts = ts
        self._mid = mid
        self._spread = spread

    def __len__(self) -> int:
        return len(self._ts)

    @overload
    def __getitem__(self, index: int) -> tuple[int, float, float]: ...

    @overload
    def __getitem__(self, index: slice) -> list[tuple[int, float, float]]: ...

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [
                (self._ts[i], self._mid[i], self._spread[i])
                for i in range(*index.indices(len(self._ts)))
            ]
        return (self._ts[index], self._mid[index], self._spread[index])


class _PointPairs(Sequence[tuple[int, float]]):
    """One segment slice of the compact timestamp and midpoint arrays."""

    __slots__ = ("_ts", "_mid", "_start", "_stop")

    def __init__(self, ts: array, mid: array, start: int, stop: int) -> None:
        self._ts = ts
        self._mid = mid
        self._start = start
        self._stop = stop

    def __len__(self) -> int:
        return self._stop - self._start

    def __iter__(self) -> Iterator[tuple[int, float]]:
        for i in range(self._start, self._stop):
            yield (self._ts[i], self._mid[i])

    @overload
    def __getitem__(self, index: int) -> tuple[int, float]: ...

    @overload
    def __getitem__(self, index: slice) -> list[tuple[int, float]]: ...

    def __getitem__(self, index: int | slice) -> Any:
        length = self._stop - self._start
        if isinstance(index, slice):
            return [
                (self._ts[self._start + i], self._mid[self._start + i])
                for i in range(*index.indices(length))
            ]
        if index < 0:
            index += length
        if index < 0 or index >= length:
            raise IndexError(index)
        i = self._start + index
        return (self._ts[i], self._mid[i])


class SeriesCache:
    """Short cache of chart series, so auto refresh does not redo a long window."""

    def __init__(self, ttl_sec: float = SERIES_TTL_SEC, max_entries: int = 16) -> None:
        self._ttl_sec = ttl_sec
        self._max_entries = max_entries
        self._lock = threading.Lock()
        # key -> (created, payload, ttl)
        self._entries: dict[tuple[str, float, int], tuple[float, dict[str, Any], float]] = {}

    def get(
        self,
        conn: sqlite3.Connection,
        settings: Settings,
        market: Market,
        hours: float,
        max_points: int,
        now_ms: int,
    ) -> dict[str, Any]:
        key = (market.condition_id, hours, max_points)
        with self._lock:
            now = time.monotonic()
            entry = self._entries.get(key)
            if entry is not None and now - entry[0] < entry[2]:
                return entry[1]
            started = time.monotonic()
            payload = market_series(conn, settings, market, hours, max_points, now_ms)
            elapsed = time.monotonic() - started
            if self._ttl_sec <= 0:
                self._entries.pop(key, None)
                return payload
            now = time.monotonic()
            ttl = max(self._ttl_sec, 5.0 * elapsed)
            fresh = {k: value for k, value in self._entries.items() if now - value[0] < value[2]}
            fresh[key] = (now, payload, ttl)
            while len(fresh) > self._max_entries:
                oldest = min(fresh, key=lambda k: fresh[k][0])
                del fresh[oldest]
            self._entries = fresh
            return payload


def downsample(rows: Sequence[tuple[int, float, float]], max_points: int) -> list[int]:
    """Indices to keep from ordered (ts_ms, midpoint, spread) rows, at most max_points.

    Time is cut into equal buckets. Each bucket keeps its lowest and highest midpoint,
    its widest spread and its last row, so spikes survive.
    """
    total = len(rows)
    if total <= max_points:
        return list(range(total))
    buckets = max(1, max_points // _PICKS_PER_BUCKET)
    first_ts = rows[0][0]
    span = rows[-1][0] - first_ts + 1
    kept: list[int] = []
    start = 0
    for bucket in range(1, buckets + 1):
        end = start
        if bucket == buckets:
            end = total
        else:
            limit = first_ts + span * bucket / buckets
            while end < total and rows[end][0] < limit:
                end += 1
        if end == start:
            continue
        indices = range(start, end)
        picks = {
            min(indices, key=lambda i: rows[i][1]),
            max(indices, key=lambda i: rows[i][1]),
            max(indices, key=lambda i: rows[i][2]),
            end - 1,
        }
        kept.extend(sorted(picks))
        start = end
    return kept


def _snapshot_stream(
    conn: sqlite3.Connection,
    settings: Settings,
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
) -> tuple[array, array, array, array, array, array, list[int], dict[str, Any]]:
    """Stream snapshots into compact arrays, splitting segments like build_segments."""
    ts_values = array("q")
    midpoints = array("d")
    spreads = array("d")
    bids = array("d")
    asks = array("d")
    competing = array("d")
    segment_offsets: list[int] = []
    marks: dict[str, Any] = {"window_ms": JUMP_WINDOW_MS, "2c": [], "5c": []}
    _, connected = market_feed_intervals(conn, market.condition_id, window_start_ms, window_end_ms)
    if not connected:
        return (
            ts_values,
            midpoints,
            spreads,
            bids,
            asks,
            competing,
            segment_offsets,
            marks,
        )
    max_gap_ms = max_snapshot_gap_ms(settings)
    interval_i = 0
    interval_count = len(connected)
    pending: tuple[int, float, float, float, float, float] | None = None
    pending_ts = 0
    pending_end = 0
    pending_interval = -1
    seg_start: int | None = None

    def append_point(point: tuple[int, float, float, float, float, float]) -> None:
        nonlocal seg_start
        if seg_start is None:
            seg_start = len(ts_values)
        ts_ms, midpoint, spread, eligible, best_bid, best_ask = point
        ts_values.append(ts_ms)
        midpoints.append(midpoint)
        spreads.append(spread)
        competing.append(eligible)
        bids.append(best_bid)
        asks.append(best_ask)

    def finalize_segment() -> None:
        nonlocal seg_start
        if seg_start is None:
            return
        start = seg_start
        points = _PointPairs(ts_values, midpoints, start, len(ts_values))
        for threshold, key in _JUMP_KEYS.items():
            for index in find_jumps(points, JUMP_WINDOW_MS, threshold):
                ts_ms, midpoint = points[index]
                marks[key].append({"ts_ms": ts_ms, "midpoint": midpoint})
        segment_offsets.append(start)
        seg_start = None

    def flush(
        point: tuple[int, float, float, float, float, float], duration_ms: int, same: bool
    ) -> None:
        duration_ms = max(0, duration_ms)
        if same:
            append_point(point)
            return
        if seg_start is not None or duration_ms > 0:
            append_point(point)
            finalize_segment()

    cursor = conn.execute(_SNAPSHOTS, (market.yes_token, window_start_ms, window_end_ms))
    for row in cursor:
        ts_ms = int(row[0])
        while interval_i < interval_count and connected[interval_i][1] <= ts_ms:
            interval_i += 1
        if interval_i >= interval_count:
            break
        start, end = connected[interval_i]
        if ts_ms < start:
            continue
        point = (
            ts_ms,
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
        )
        if pending is not None:
            gap = ts_ms - pending_ts
            same = pending_interval == interval_i and gap <= max_gap_ms
            duration = gap if same else min(pending_end - pending_ts, max_gap_ms)
            flush(pending, duration, same)
        pending = point
        pending_ts = ts_ms
        pending_end = end
        pending_interval = interval_i
    if pending is not None:
        duration = min(pending_end - pending_ts, max_gap_ms)
        flush(pending, duration, True)
    if seg_start is not None:
        finalize_segment()
    return (
        ts_values,
        midpoints,
        spreads,
        bids,
        asks,
        competing,
        segment_offsets,
        marks,
    )


def _trades(
    conn: sqlite3.Connection, market: Market, window_start_ms: int, window_end_ms: int
) -> tuple[list[dict[str, Any]], int]:
    """Trades on the YES price scale. Past MAX_TRADES only the largest by value stay."""
    total = conn.execute(
        _TRADES_COUNT, (market.condition_id, window_start_ms, window_end_ms)
    ).fetchone()[0]
    total = int(total)
    if total > MAX_TRADES:
        rows = conn.execute(
            _TRADES_TOP, (market.condition_id, window_start_ms, window_end_ms, MAX_TRADES)
        ).fetchall()
        rows.sort(key=lambda row: row["ts_ms"])
    else:
        rows = conn.execute(
            _TRADES_ALL, (market.condition_id, window_start_ms, window_end_ms)
        ).fetchall()
    trades = []
    for row in rows:
        is_yes = row["asset_id"] == market.yes_token
        trades.append(
            {
                "ts_ms": row["ts_ms"],
                "price": row["price"],
                "yes_price": row["price"] if is_yes else 1 - row["price"],
                "size": row["size"],
                "side": row["side"],
                "outcome": "yes" if is_yes else "no",
            }
        )
    return trades, total


def market_series(
    conn: sqlite3.Connection,
    settings: Settings,
    market: Market,
    hours: float,
    max_points: int,
    now_ms: int,
) -> dict[str, Any]:
    window_start_ms = now_ms - int(round(hours * 3_600_000))
    (
        ts_values,
        midpoints,
        spreads,
        bids,
        asks,
        competing,
        segment_offsets,
        jumps,
    ) = _snapshot_stream(conn, settings, market, window_start_ms, now_ms)
    valid = _Columns(ts_values, midpoints, spreads)
    kept = downsample(valid, max_points)

    points: dict[str, list[float]] = {
        "ts_ms": [],
        "midpoint": [],
        "best_bid": [],
        "best_ask": [],
        "spread": [],
        "competing_usd": [],
    }
    segment_starts: list[int] = []
    previous_segment = -1
    for position, index in enumerate(kept):
        segment_index = bisect_right(segment_offsets, index) - 1
        if segment_index != previous_segment:
            segment_starts.append(position)
            previous_segment = segment_index
        points["ts_ms"].append(ts_values[index])
        points["midpoint"].append(midpoints[index])
        points["best_bid"].append(bids[index])
        points["best_ask"].append(asks[index])
        points["spread"].append(spreads[index])
        points["competing_usd"].append(competing[index])

    trades, trades_total = _trades(conn, market, window_start_ms, now_ms)
    return {
        "market": {
            "condition_id": market.condition_id,
            "question": market.question,
            "slug": market.slug,
            "url": market_url(market.slug),
            "reward_daily_usd": market.reward_daily_usd,
            "min_incentive_size": market.min_incentive_size,
            "max_incentive_spread": market.max_incentive_spread,
        },
        "hours": hours,
        "window_start_ms": window_start_ms,
        "window_end_ms": now_ms,
        "raw_points": len(ts_values),
        "max_points": max_points,
        "downsampled": len(kept) < len(ts_values),
        "points": points,
        "segment_starts": segment_starts,
        "jumps": jumps,
        "trades": trades,
        "trades_total": trades_total,
    }
