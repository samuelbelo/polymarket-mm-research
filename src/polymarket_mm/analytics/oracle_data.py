"""Offline data loader for the phase 3 oracle report.

Everything here is read-only over the recorded SQLite database. It builds one
100 ms grid per market with the Binance spot, the recalculated fair value, the
Polymarket mid, the YES-equivalent trades and the book snapshots used by the
simulator.
"""

from __future__ import annotations

import math
import sqlite3
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from polymarket_mm.oracle.fair import (
    LAST_CANDLE_SEC,
    SECONDS_PER_YEAR,
    VolPoint,
    VolSurface,
    digital_above_array,
    digital_delta_array,
    fair_probability,
    surface_sigma_array,
)
from polymarket_mm.oracle.types import ASSETS, CryptoMarket, FeeSchedule
from polymarket_mm.simulator.oracle_sim import BookTick, TradeTick
from polymarket_mm.simulator.replay import _iter_paged, _parse_levels

GRID_MS = 100
SPOT_MAX_AGE_MS = 5_000
DERIBIT_MAX_AGE_MS = 120_000
BOOK_MAX_GAP_MS = 60_000
LAST_CANDLE_MS = int(LAST_CANDLE_SEC * 1000)
BINANCE_BLOCK_ROWS = 100_000
DEDUPE_LIMIT = 1024
DEFAULT_BAR_SEC = 60.0
DEFAULT_HALFLIFE_BARS = 30.0
_EPS = 1e-12


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    """Return True when a table or view with this name exists."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


@dataclass(frozen=True, slots=True)
class OracleMarketInfo:
    condition_id: str
    asset: str
    kind: str
    strike: float
    expiry_ts_ms: int
    event_slug: str
    slug: str
    question: str
    yes_token: str
    no_token: str
    tick_size: float
    min_order_size: float
    fee_rate: float
    fee_exponent: float
    fee_taker_only: bool
    reward_daily_usd: float
    rewards_min_size: float
    rewards_max_spread: float
    resolved_outcome: str | None
    resolved_ms: int | None
    binance_close: float | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> OracleMarketInfo:
        resolved = row["resolved_outcome"]
        resolved_outcome = None if resolved is None else str(resolved).strip().lower()
        resolved_ms = row["resolved_ms"]
        binance_close = row["binance_close"]
        return cls(
            condition_id=str(row["condition_id"]),
            asset=str(row["asset"]).lower(),
            kind=str(row["kind"]),
            strike=float(row["strike"]),
            expiry_ts_ms=int(row["expiry_ts_ms"]),
            event_slug=str(row["event_slug"]),
            slug=str(row["slug"]),
            question=str(row["question"]),
            yes_token=str(row["yes_token"]),
            no_token=str(row["no_token"]),
            tick_size=float(row["tick_size"]),
            min_order_size=float(row["min_order_size"]),
            fee_rate=float(row["fee_rate"]),
            fee_exponent=float(row["fee_exponent"]),
            fee_taker_only=bool(row["fee_taker_only"]),
            reward_daily_usd=float(row["reward_daily_usd"]),
            rewards_min_size=float(row["rewards_min_size"]),
            rewards_max_spread=float(row["rewards_max_spread"]),
            resolved_outcome=resolved_outcome,
            resolved_ms=None if resolved_ms is None else int(resolved_ms),
            binance_close=None if binance_close is None else float(binance_close),
        )

    def crypto_market(self) -> CryptoMarket:
        return CryptoMarket(
            condition_id=self.condition_id,
            asset=self.asset,
            kind=self.kind,
            strike=self.strike,
            expiry_ts_ms=self.expiry_ts_ms,
            event_slug=self.event_slug,
            slug=self.slug,
            question=self.question,
            yes_token=self.yes_token,
            no_token=self.no_token,
            tick_size=self.tick_size,
            min_order_size=self.min_order_size,
            fee=FeeSchedule(
                rate=self.fee_rate,
                exponent=self.fee_exponent,
                taker_only=self.fee_taker_only,
            ),
            reward_daily_usd=self.reward_daily_usd,
            rewards_min_size=self.rewards_min_size,
            rewards_max_spread=self.rewards_max_spread,
        )


@dataclass
class AssetData:
    asset: str
    spot_ts_ms: np.ndarray
    spot_mid: np.ndarray
    valid_close_ts_ms: np.ndarray
    vol_by_count: np.ndarray
    trade_ts_ms: np.ndarray
    trade_price: np.ndarray
    lots_ts_ms: np.ndarray
    lots_points: list[np.ndarray]
    # Vol surface per Deribit lot index, built on first use. A surface depends
    # only on its lot, so every market of this asset shares it.
    surface_cache: dict[int, VolSurface | None] = field(
        default_factory=dict, repr=False, compare=False
    )

    def realized_vol_at(self, ts_ms: np.ndarray) -> np.ndarray:
        query = np.asarray(ts_ms, dtype=np.int64)
        if self.valid_close_ts_ms.size == 0:
            return np.full(query.shape, np.nan, dtype=np.float64)
        counts = np.searchsorted(self.valid_close_ts_ms, query, side="right")
        return self.vol_by_count[counts]

    def spot_at(self, ts_ms: np.ndarray) -> np.ndarray:
        """Binance book mid at each instant, valid while the feed is alive.

        The book ticker is only recorded when it changes, so a quiet book is
        not a dead feed. Trades keep arriving and act as the heartbeat.
        """
        return lookup_spot_with_heartbeat(
            ts_ms,
            self.spot_ts_ms,
            self.spot_mid,
            self.trade_ts_ms,
            max_age_ms=SPOT_MAX_AGE_MS,
        )


@dataclass(frozen=True, slots=True)
class FairEvaluation:
    ts_ms: np.ndarray
    p_fair: np.ndarray
    delta: np.ndarray
    sigma: np.ndarray
    from_deribit: np.ndarray


@dataclass
class MarketBase:
    info: OracleMarketInfo
    grid_ts_ms: np.ndarray
    spot: np.ndarray
    pm_mid: np.ndarray
    pm_valid: np.ndarray
    pm_changes: int
    has_book: bool
    books: tuple[BookTick, ...]
    trades: tuple[TradeTick, ...]
    fair_ts_ms: np.ndarray
    fair_p_fair: np.ndarray


def lookup_forward(
    query_ts: np.ndarray,
    source_ts: np.ndarray,
    source_vals: np.ndarray,
    *,
    max_age_ms: int | None = None,
) -> np.ndarray:
    """Forward fill source_vals onto query_ts, optionally limiting the age."""
    query = np.asarray(query_ts, dtype=np.int64)
    out = np.full(query.shape, np.nan, dtype=np.float64)
    if source_ts.size == 0 or query.size == 0:
        return out
    idx = np.searchsorted(source_ts, query, side="right") - 1
    valid = idx >= 0
    if max_age_ms is not None:
        safe = np.where(valid, idx, 0)
        valid &= (query - source_ts[safe]) <= max_age_ms
    if np.any(valid):
        out[valid] = source_vals[idx[valid]]
    return out


def lookup_spot_with_heartbeat(
    query_ts: np.ndarray,
    book_ts: np.ndarray,
    book_mid: np.ndarray,
    trade_ts: np.ndarray,
    *,
    max_age_ms: int,
) -> np.ndarray:
    """Forward fill the last book mid while the feed shows signs of life.

    The value is always the last book mid at or before the query instant. The
    age check uses the most recent book OR trade tick at or before the query,
    so a book that did not change for a while stays valid as long as trades
    keep arriving. Nothing after the query instant is used. Without a book mid
    at or before the query the result is NaN.
    """
    query = np.asarray(query_ts, dtype=np.int64)
    out = np.full(query.shape, np.nan, dtype=np.float64)
    if book_ts.size == 0 or query.size == 0:
        return out
    idx = np.searchsorted(book_ts, query, side="right") - 1
    valid = idx >= 0
    safe = np.where(valid, idx, 0)
    last_seen = book_ts[safe]
    if trade_ts.size:
        trade_idx = np.searchsorted(trade_ts, query, side="right") - 1
        trade_valid = trade_idx >= 0
        trade_safe = np.where(trade_valid, trade_idx, 0)
        last_trade = np.where(trade_valid, trade_ts[trade_safe], last_seen)
        last_seen = np.maximum(last_seen, last_trade)
    valid &= (query - last_seen) <= max_age_ms
    if np.any(valid):
        out[valid] = book_mid[idx[valid]]
    return out


def _ewma_vol_by_count(closes: Sequence[float]) -> np.ndarray:
    """EWMA realized vol for every prefix length, matching ewma_realized_vol."""
    count = len(closes)
    out = np.full(count + 1, np.nan, dtype=np.float64)
    if count < 3:
        return out
    values = [float(c) for c in closes if math.isfinite(c) and c > 0]
    if len(values) < 3:
        return out
    returns = [math.log(values[i] / values[i - 1]) for i in range(1, len(values))]
    decay = 0.5 ** (1.0 / DEFAULT_HALFLIFE_BARS)
    energy = 0.0
    for index, ret in enumerate(returns, start=1):
        energy = ret * ret + decay * energy
        if index < 2:
            continue
        denom = (1.0 - decay**index) / (1.0 - decay)
        variance = energy / denom
        out[index + 1] = math.sqrt(max(variance, 0.0) * SECONDS_PER_YEAR / DEFAULT_BAR_SEC)
    return out


def _load_spot(conn: sqlite3.Connection, symbol: str) -> tuple[np.ndarray, np.ndarray]:
    ts_chunks: list[np.ndarray] = []
    mid_chunks: list[np.ndarray] = []
    last_ns: int | None = None
    last_rowid: int | None = None
    while True:
        if last_ns is None:
            rows = conn.execute(
                "SELECT rowid, recv_ns, bid, ask FROM binance_ticks "
                "WHERE symbol = ? AND kind = 'book' "
                "ORDER BY recv_ns, rowid LIMIT ?",
                (symbol, BINANCE_BLOCK_ROWS),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT rowid, recv_ns, bid, ask FROM binance_ticks "
                "WHERE symbol = ? AND kind = 'book' "
                "AND (recv_ns > ? OR (recv_ns = ? AND rowid > ?)) "
                "ORDER BY recv_ns, rowid LIMIT ?",
                (symbol, last_ns, last_ns, last_rowid, BINANCE_BLOCK_ROWS),
            ).fetchall()
        if not rows:
            break
        ts_block: list[int] = []
        mid_block: list[float] = []
        for row in rows:
            bid = row[2]
            ask = row[3]
            if bid is None or ask is None:
                continue
            bid_f = float(bid)
            ask_f = float(ask)
            if not (math.isfinite(bid_f) and math.isfinite(ask_f)) or bid_f <= 0 or ask_f <= 0:
                continue
            ts_block.append(int(row[1]) // 1_000_000)
            mid_block.append((bid_f + ask_f) / 2.0)
        if ts_block:
            ts_chunks.append(np.asarray(ts_block, dtype=np.int64))
            mid_chunks.append(np.asarray(mid_block, dtype=np.float64))
        last_ns = int(rows[-1][1])
        last_rowid = int(rows[-1][0])
        if len(rows) < BINANCE_BLOCK_ROWS:
            break
    if not ts_chunks:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    return np.concatenate(ts_chunks), np.concatenate(mid_chunks)


def _load_binance_trades(conn: sqlite3.Connection, symbol: str) -> tuple[np.ndarray, np.ndarray]:
    ts_chunks: list[np.ndarray] = []
    price_chunks: list[np.ndarray] = []
    last_ns: int | None = None
    last_rowid: int | None = None
    while True:
        if last_ns is None:
            rows = conn.execute(
                "SELECT rowid, recv_ns, price FROM binance_ticks "
                "WHERE symbol = ? AND kind = 'trade' "
                "ORDER BY recv_ns, rowid LIMIT ?",
                (symbol, BINANCE_BLOCK_ROWS),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT rowid, recv_ns, price FROM binance_ticks "
                "WHERE symbol = ? AND kind = 'trade' "
                "AND (recv_ns > ? OR (recv_ns = ? AND rowid > ?)) "
                "ORDER BY recv_ns, rowid LIMIT ?",
                (symbol, last_ns, last_ns, last_rowid, BINANCE_BLOCK_ROWS),
            ).fetchall()
        if not rows:
            break
        ts_block: list[int] = []
        price_block: list[float] = []
        for row in rows:
            price = row[2]
            if price is None:
                continue
            price_f = float(price)
            if not math.isfinite(price_f) or price_f <= 0:
                continue
            ts_block.append(int(row[1]) // 1_000_000)
            price_block.append(price_f)
        if ts_block:
            ts_chunks.append(np.asarray(ts_block, dtype=np.int64))
            price_chunks.append(np.asarray(price_block, dtype=np.float64))
        last_ns = int(rows[-1][1])
        last_rowid = int(rows[-1][0])
        if len(rows) < BINANCE_BLOCK_ROWS:
            break
    if not ts_chunks:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    return np.concatenate(ts_chunks), np.concatenate(price_chunks)


def _load_klines(conn: sqlite3.Connection, symbol: str) -> tuple[np.ndarray, np.ndarray]:
    latest: dict[int, tuple[int, int, float | None]] = {}
    for row in conn.execute(
        "SELECT kline_open_ms, kline_close, recv_ns, rowid FROM binance_ticks "
        "WHERE symbol = ? AND kind = 'kline'",
        (symbol,),
    ):
        open_ms = row[0]
        if open_ms is None:
            continue
        close = row[1]
        close_f = None if close is None else float(close)
        order_key = (int(row[2]), int(row[3]))
        current = latest.get(int(open_ms))
        if current is not None and current[:2] > order_key:
            continue
        latest[int(open_ms)] = (order_key[0], order_key[1], close_f)
    if not latest:
        return (
            np.zeros(0, dtype=np.int64),
            np.full(1, np.nan, dtype=np.float64),
        )
    opens = sorted(latest)
    closes: list[float] = []
    close_ts_list: list[int] = []
    for open_ms in opens:
        close = latest[open_ms][2]
        if close is None or not math.isfinite(close) or close <= 0:
            continue
        closes.append(close)
        close_ts_list.append(open_ms + 60_000)
    if not closes:
        return (
            np.zeros(0, dtype=np.int64),
            np.full(1, np.nan, dtype=np.float64),
        )
    return (
        np.asarray(close_ts_list, dtype=np.int64),
        _ewma_vol_by_count(closes),
    )


def _load_deribit_lots(conn: sqlite3.Connection, asset: str) -> tuple[np.ndarray, list[np.ndarray]]:
    lots: list[tuple[int, np.ndarray]] = []
    current_ts: int | None = None
    current_recv_ms: int | None = None
    buffer: list[tuple[float, float, float, float]] = []

    def flush() -> None:
        nonlocal buffer
        if buffer and current_recv_ms is not None:
            points = np.asarray(buffer, dtype=np.float64)
            points = points[points[:, 0] > current_recv_ms]
            if points.size:
                lots.append((current_recv_ms, points))
        buffer = []

    cursor = conn.execute(
        "SELECT ts_ms, expiry_ts_ms, strike, mark_iv, underlying_price, recv_ns "
        "FROM deribit_iv WHERE asset = ? ORDER BY ts_ms, rowid",
        (asset,),
    )
    for row in cursor:
        ts = int(row[0])
        recv_ms = int(row[5]) // 1_000_000
        if current_ts is None:
            current_ts = ts
            current_recv_ms = recv_ms
        elif ts != current_ts:
            flush()
            current_ts = ts
            current_recv_ms = recv_ms
        else:
            assert current_recv_ms is not None
            current_recv_ms = max(current_recv_ms, recv_ms)
        expiry = int(row[1])
        strike = float(row[2])
        mark_iv = float(row[3])
        forward = float(row[4])
        if not (
            math.isfinite(mark_iv)
            and mark_iv > 0
            and math.isfinite(strike)
            and strike > 0
            and math.isfinite(forward)
            and forward > 0
            and expiry > ts
        ):
            continue
        buffer.append((float(expiry), strike, forward, mark_iv / 100.0))
    flush()
    lots.sort(key=lambda item: item[0])
    lots_ts = [item[0] for item in lots]
    lots_points = [item[1] for item in lots]
    return np.asarray(lots_ts, dtype=np.int64), lots_points


def load_asset_data(conn: sqlite3.Connection, asset: str) -> AssetData:
    """Load and cache the shared per-asset Binance and Deribit series."""
    spec = ASSETS.get(asset)
    if spec is None:
        raise ValueError(f"unknown asset: {asset!r}")
    symbol = spec.binance_symbol
    spot_ts, spot_mid = _load_spot(conn, symbol)
    valid_close_ts, vol_by_count = _load_klines(conn, symbol)
    trade_ts, trade_price = _load_binance_trades(conn, symbol)
    lots_ts, lots_points = _load_deribit_lots(conn, asset)
    return AssetData(
        asset=asset,
        spot_ts_ms=spot_ts,
        spot_mid=spot_mid,
        valid_close_ts_ms=valid_close_ts,
        vol_by_count=vol_by_count,
        trade_ts_ms=trade_ts,
        trade_price=trade_price,
        lots_ts_ms=lots_ts,
        lots_points=lots_points,
    )


class AssetCache:
    """Per-run cache of AssetData keyed by asset."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._assets: dict[str, AssetData] = {}

    def get(self, asset: str) -> AssetData:
        existing = self._assets.get(asset)
        if existing is not None:
            return existing
        loaded = load_asset_data(self._conn, asset)
        self._assets[asset] = loaded
        return loaded


def _min_max(
    conn: sqlite3.Connection,
    sql: str,
    params: tuple[Any, ...],
    *,
    divisor: int = 1,
) -> tuple[int, int] | None:
    row = conn.execute(sql, params).fetchone()
    if row is None or row[0] is None or row[1] is None:
        return None
    return int(row[0]) // divisor, int(row[1]) // divisor


def market_data_range(conn: sqlite3.Connection, info: OracleMarketInfo) -> tuple[int, int] | None:
    """First and last market timestamp, capped at expiry."""
    bounds: list[tuple[int, int]] = []
    if table_exists(conn, "book_snapshots"):
        found = _min_max(
            conn,
            "SELECT MIN(ts_ms), MAX(ts_ms) FROM book_snapshots WHERE asset_id = ?",
            (info.yes_token,),
        )
        if found is not None:
            bounds.append(found)
    if table_exists(conn, "trades"):
        found = _min_max(
            conn,
            "SELECT MIN(ts_ms), MAX(ts_ms) FROM trades WHERE condition_id = ?",
            (info.condition_id,),
        )
        if found is not None:
            bounds.append(found)
    if table_exists(conn, "fair_values"):
        found = _min_max(
            conn,
            "SELECT MIN(ts_ms), MAX(ts_ms) FROM fair_values WHERE condition_id = ?",
            (info.condition_id,),
        )
        if found is not None:
            bounds.append(found)
    if not bounds:
        return None
    start = min(item[0] for item in bounds)
    end = min(max(item[1] for item in bounds), info.expiry_ts_ms)
    if end < start:
        return None
    return start, end


def _load_trades(
    conn: sqlite3.Connection,
    info: OracleMarketInfo,
    start_ms: int,
    end_ms: int,
) -> tuple[TradeTick, ...]:
    if not table_exists(conn, "trades"):
        return ()
    rows = _iter_paged(
        conn,
        "rowid, ts_ms, asset_id, price, size, side, transaction_hash",
        "trades WHERE condition_id = ?",
        (info.condition_id,),
        start_ms,
        end_ms,
        5_000,
    )
    seen: OrderedDict[str, list[tuple[str, float, float]]] = OrderedDict()
    trades: list[TradeTick] = []
    for row in rows:
        asset_id = str(row["asset_id"])
        if asset_id == info.yes_token:
            token = "yes"
            price = float(row["price"])
            side = str(row["side"])
        elif asset_id == info.no_token:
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
        trades.append(
            TradeTick(
                ts_ms=int(row["ts_ms"]),
                price=price,
                size=size,
                taker_side=side,
            )
        )
    return tuple(trades)


def load_market_base(
    conn: sqlite3.Connection,
    info: OracleMarketInfo,
    asset: AssetData,
) -> MarketBase | None:
    """Load the market grid, spot, mid, book ticks and YES-equivalent trades."""
    bounds = market_data_range(conn, info)
    if bounds is None:
        return None
    first_ms, last_ms = bounds
    start_grid = (first_ms // GRID_MS) * GRID_MS
    end_grid = min(last_ms, info.expiry_ts_ms)
    if end_grid < start_grid:
        return None
    grid = np.arange(start_grid, end_grid + 1, GRID_MS, dtype=np.int64)
    if grid.size == 0:
        return None

    session_ids: set[int] = set()
    snap_ts: list[int] = []
    snap_mid: list[float] = []
    sync_ts: list[int] = []
    books: list[BookTick] = []
    if table_exists(conn, "book_snapshots"):
        rows = _iter_paged(
            conn,
            "rowid, ts_ms, session_id, reason, midpoint, q_bid, q_ask, "
            "adjusted_midpoint, top_bids, top_asks",
            "book_snapshots WHERE asset_id = ?",
            (info.yes_token,),
            start_grid,
            end_grid,
            5_000,
        )
        for row in rows:
            session_ids.add(int(row["session_id"]))
            bids = _parse_levels(row["top_bids"])
            asks = _parse_levels(row["top_asks"])
            if not bids or not asks:
                continue
            midpoint = float(row["midpoint"])
            if not math.isfinite(midpoint) or midpoint <= 0:
                continue
            ts_ms = int(row["ts_ms"])
            snap_ts.append(ts_ms)
            snap_mid.append(midpoint)
            if str(row["reason"]) == "sync":
                sync_ts.append(ts_ms)
            books.append(
                BookTick(
                    ts_ms=ts_ms,
                    bids=bids,
                    asks=asks,
                    q_bid=float(row["q_bid"]),
                    q_ask=float(row["q_ask"]),
                    adjusted_midpoint=float(row["adjusted_midpoint"]),
                )
            )

    snap_ts_arr = np.asarray(snap_ts, dtype=np.int64)
    snap_mid_arr = np.asarray(snap_mid, dtype=np.float64)
    has_book = bool(snap_ts_arr.size)
    pm_mid = lookup_forward(grid, snap_ts_arr, snap_mid_arr, max_age_ms=BOOK_MAX_GAP_MS)
    pm_valid = np.isfinite(pm_mid)

    if has_book and session_ids and table_exists(conn, "feed_events"):
        placeholders = ",".join("?" for _ in session_ids)
        disc_rows = conn.execute(
            f"SELECT ts_ms FROM feed_events WHERE session_id IN ({placeholders}) "
            "AND event = 'disconnected' AND (asset_id IS NULL OR asset_id = ?) "
            "ORDER BY ts_ms, rowid",
            (*sorted(session_ids), info.yes_token),
        ).fetchall()
        sync_arr = np.asarray(sorted(set(sync_ts)), dtype=np.int64)
        for row in disc_rows:
            disc_ts = int(row[0])
            if sync_arr.size:
                pos = int(np.searchsorted(sync_arr, disc_ts, side="left"))
                gap_end = int(sync_arr[pos]) if pos < sync_arr.size else None
            else:
                gap_end = None
            if gap_end is None:
                pm_valid &= grid < disc_ts
            else:
                pm_valid &= ~((grid >= disc_ts) & (grid < gap_end))
    pm_mid = np.where(pm_valid, pm_mid, np.nan)

    pm_changes = 0
    if grid.size >= 2:
        pairs = pm_valid[1:] & pm_valid[:-1]
        diffs = np.abs(pm_mid[1:] - pm_mid[:-1])
        pm_changes = int(np.count_nonzero(pairs & (diffs > _EPS)))

    spot = asset.spot_at(grid)

    trades = _load_trades(conn, info, start_grid, end_grid)

    fair_ts_list: list[int] = []
    fair_p_list: list[float] = []
    if table_exists(conn, "fair_values"):
        for row in conn.execute(
            "SELECT ts_ms, p_fair FROM fair_values "
            "WHERE condition_id = ? AND ts_ms >= ? AND ts_ms <= ? "
            "ORDER BY ts_ms, rowid",
            (info.condition_id, start_grid, end_grid),
        ):
            p_fair = float(row[1])
            if not math.isfinite(p_fair):
                continue
            fair_ts_list.append(int(row[0]))
            fair_p_list.append(p_fair)

    return MarketBase(
        info=info,
        grid_ts_ms=grid,
        spot=spot,
        pm_mid=pm_mid,
        pm_valid=pm_valid,
        pm_changes=pm_changes,
        has_book=has_book,
        books=tuple(books),
        trades=trades,
        fair_ts_ms=np.asarray(fair_ts_list, dtype=np.int64),
        fair_p_fair=np.asarray(fair_p_list, dtype=np.float64),
    )


def _surface_from_lot(points: np.ndarray, as_of_ms: int) -> VolSurface | None:
    vol_points = [
        VolPoint(
            expiry_ms=int(row[0]),
            strike=float(row[1]),
            forward=float(row[2]),
            iv=float(row[3]),
        )
        for row in points
    ]
    surface = VolSurface(vol_points, as_of_ms)
    return None if surface.empty else surface


def _compute_sigma(
    ts: np.ndarray,
    spot: np.ndarray,
    asset: AssetData,
    strike: float,
    expiry_ms: int,
    iv_scale: float,
    surface_cache: dict[int, VolSurface | None] | None,
) -> tuple[np.ndarray, np.ndarray]:
    size = ts.size
    sigma = np.full(size, np.nan, dtype=np.float64)
    from_deribit = np.zeros(size, dtype=bool)
    candidate = np.isfinite(spot) & (spot > 0)
    if asset.lots_ts_ms.size > 0 and np.any(candidate):
        lot_idx = np.searchsorted(asset.lots_ts_ms, ts, side="right") - 1
        safe = np.clip(lot_idx, 0, asset.lots_ts_ms.size - 1)
        valid_lot = (lot_idx >= 0) & ((ts - asset.lots_ts_ms[safe]) <= DERIBIT_MAX_AGE_MS)
        mask = candidate & valid_lot
        positions = np.flatnonzero(mask)
        if positions.size:
            lot_pos = lot_idx[positions]
            uniq, starts, counts = np.unique(lot_pos, return_index=True, return_counts=True)
            cache = asset.surface_cache if surface_cache is None else surface_cache
            for raw_idx, start, count in zip(uniq, starts, counts, strict=True):
                idx = int(raw_idx)
                if idx in cache:
                    surface = cache[idx]
                else:
                    surface = _surface_from_lot(asset.lots_points[idx], int(asset.lots_ts_ms[idx]))
                    cache[idx] = surface
                if surface is None:
                    continue
                pos = positions[start : start + count]
                values = surface_sigma_array(
                    surface,
                    strike,
                    spot[pos],
                    int(asset.lots_ts_ms[idx]),
                    expiry_ms,
                    scale=iv_scale,
                )
                ok = np.isfinite(values) & (values > 0)
                if np.any(ok):
                    hit = pos[ok]
                    sigma[hit] = values[ok]
                    from_deribit[hit] = True
    need = candidate & ~np.isfinite(sigma)
    if np.any(need):
        need_idx = np.flatnonzero(need)
        realized = asset.realized_vol_at(ts[need_idx]) * iv_scale
        ok = np.isfinite(realized) & (realized > 0)
        if np.any(ok):
            sigma[need_idx[ok]] = realized[ok]
    return sigma, from_deribit


def evaluate_fair(
    ts_ms: np.ndarray,
    spot: np.ndarray,
    asset: AssetData,
    strike: float,
    expiry_ms: int,
    iv_scale: float = 1.0,
    surface_cache: dict[int, VolSurface | None] | None = None,
) -> FairEvaluation:
    """Recalculate fair value, delta and sigma on arbitrary timestamps.

    Vol surfaces come from asset.surface_cache unless surface_cache is given.
    """
    ts = np.asarray(ts_ms, dtype=np.int64)
    spot_arr = np.asarray(spot, dtype=np.float64)
    size = ts.size
    sigma, from_deribit = _compute_sigma(
        ts, spot_arr, asset, strike, expiry_ms, iv_scale, surface_cache
    )
    p_fair = np.full(size, np.nan, dtype=np.float64)
    # NaN means "unknown" and the simulator forward fills the last known delta.
    # A zero here would read as "flatten the hedge" on every spot or sigma gap.
    delta = np.full(size, np.nan, dtype=np.float64)
    remaining_ms = expiry_ms - ts
    valid_spot = np.isfinite(spot_arr) & (spot_arr > 0)
    valid_sigma = np.isfinite(sigma) & (sigma > 0)
    t_years = np.maximum(remaining_ms, 0).astype(np.float64) / 1000.0 / SECONDS_PER_YEAR

    valid_delta = valid_spot & valid_sigma
    if np.any(valid_delta):
        delta[valid_delta] = digital_delta_array(
            spot_arr[valid_delta],
            strike,
            sigma[valid_delta],
            t_years[valid_delta],
        )
    # Once expired the digital no longer moves with spot, so the hedge target is
    # zero even when no vol input is available.
    delta[remaining_ms <= 0] = 0.0

    digital_mask = valid_spot & valid_sigma & (remaining_ms >= LAST_CANDLE_MS)
    if np.any(digital_mask):
        p_fair[digital_mask] = digital_above_array(
            spot_arr[digital_mask],
            strike,
            sigma[digital_mask],
            t_years[digital_mask],
        )

    last_mask = valid_spot & (remaining_ms < LAST_CANDLE_MS)
    if np.any(last_mask):
        last_idx = np.flatnonzero(last_mask)
        if asset.trade_ts_ms.size:
            trade_pos = np.searchsorted(asset.trade_ts_ms, ts[last_idx], side="right") - 1
        else:
            trade_pos = np.full(last_idx.shape, -1, dtype=np.int64)
        realized_last = asset.realized_vol_at(ts[last_idx]) * iv_scale
        for offset, pos_i in enumerate(last_idx):
            spot_value = float(spot_arr[pos_i])
            if not math.isfinite(spot_value) or spot_value <= 0:
                continue
            last_price: float | None = None
            tp = int(trade_pos[offset])
            if tp >= 0:
                candidate = float(asset.trade_price[tp])
                if math.isfinite(candidate) and candidate > 0:
                    last_price = candidate
            remaining = int(remaining_ms[pos_i])
            if remaining <= 0:
                reference = last_price if last_price is not None else spot_value
                p_fair[pos_i] = 1.0 if reference > strike else 0.0
                continue
            realized_value = float(realized_last[offset])
            realized_opt = (
                realized_value if math.isfinite(realized_value) and realized_value > 0 else None
            )
            sigma_main = (
                float(sigma[pos_i]) if math.isfinite(sigma[pos_i]) and sigma[pos_i] > 0 else None
            )
            sigma_short = realized_opt if realized_opt is not None else sigma_main
            if sigma_short is None:
                continue
            sigma_arg = sigma_main if sigma_main is not None else sigma_short
            try:
                p_fair[pos_i] = fair_probability(
                    spot_value,
                    strike,
                    int(ts[pos_i]),
                    expiry_ms,
                    sigma_arg,
                    sigma_short=sigma_short,
                    last_price=last_price,
                )
            except ValueError:
                continue

    return FairEvaluation(
        ts_ms=ts,
        p_fair=p_fair,
        delta=delta,
        sigma=sigma,
        from_deribit=from_deribit,
    )


def fair_check_for_market(base: MarketBase, asset: AssetData) -> dict[str, Any]:
    """Compare the recalculated fair value with fair_values at the same instants."""
    if base.fair_ts_ms.size == 0:
        return {"n": 0, "mean_abs_diff": None, "max_abs_diff": None}
    spot_at = asset.spot_at(base.fair_ts_ms)
    evaluation = evaluate_fair(
        base.fair_ts_ms,
        spot_at,
        asset,
        base.info.strike,
        base.info.expiry_ts_ms,
        1.0,
    )
    mask = np.isfinite(evaluation.p_fair) & np.isfinite(base.fair_p_fair)
    if not np.any(mask):
        return {"n": 0, "mean_abs_diff": None, "max_abs_diff": None}
    diffs = np.abs(evaluation.p_fair[mask] - base.fair_p_fair[mask])
    return {
        "n": int(diffs.size),
        "mean_abs_diff": float(np.mean(diffs)),
        "max_abs_diff": float(np.max(diffs)),
    }


def fair_series_for_market(
    base: MarketBase,
    asset: AssetData,
    iv_scale: float = 1.0,
) -> tuple[FairEvaluation, np.ndarray]:
    """Return the fair evaluation and the p_fair delivered to the simulator."""
    evaluation = evaluate_fair(
        base.grid_ts_ms,
        base.spot,
        asset,
        base.info.strike,
        base.info.expiry_ts_ms,
        iv_scale,
    )
    p_fair_sim = np.where(base.pm_valid, evaluation.p_fair, np.nan)
    return evaluation, p_fair_sim
