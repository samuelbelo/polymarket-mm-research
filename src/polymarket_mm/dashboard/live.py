"""Read-only live state for the oracle recorder: snapshot, incremental batches and logs.

The recorder writes in batches to a WAL database. This module keeps its own read-only
connection, tracks every table by rowid and never leaves a read transaction open.
"""

import json
import math
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polymarket_mm.oracle.types import ASSETS

DAY_MS = 24 * 60 * 60 * 1000
ROW_LIMIT = 5_000
SKIP_AHEAD_LIMIT = ROW_LIMIT * 4
FAIR_BACKFILL_LIMIT = 10_000
LIVE_MONEY_EVENT_MIN_INTERVAL_MS = 1_000
BATCH_MAX_POINTS = 600
BATCH_MAX_TRADES = 200
BATCH_MAX_EVENTS = 200
STALE_LAG_MS = 60_000
LOG_TAIL_LINES = 50
LOG_RELEVANT_LEVELS = frozenset({"WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"})
LOG_STATUS_EVENT = "oracle_recorder_status"
_LOG_CORE_FIELDS = frozenset({"ts", "level", "logger", "event"})

_CURSOR_TABLES = (
    "binance_ticks",
    "deribit_iv",
    "book_snapshots",
    "trades",
    "fair_values",
    "feed_events",
)
_TOTAL_TABLES = (
    "binance_ticks",
    "deribit_iv",
    "book_snapshots",
    "trades",
    "fair_values",
    "feed_events",
)
_REQUIRED_TABLES = frozenset(
    {
        "oracle_markets",
        "binance_ticks",
        "deribit_iv",
        "fair_values",
        "book_snapshots",
        "trades",
        "feed_events",
        "sessions",
    }
)
COUNT_KEYS = (
    "binance_book",
    "binance_trade",
    "binance_kline",
    "deribit_iv",
    "book_snapshots",
    "trades",
    "fair_values",
    "feed_events",
)
_REALTIME_KEYS = (
    "binance_book",
    "binance_trade",
    "book_snapshots",
    "trades",
    "fair_values",
)


def connect_live(path: str | Path) -> sqlite3.Connection:
    """Open an existing database read-only for the live tailer.

    Autocommit plus query_only means every SELECT ends as soon as it is consumed and
    no read transaction stays open against the recorder's WAL.
    """
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(
        uri,
        uri=True,
        timeout=1.0,
        check_same_thread=False,
        isolation_level=None,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON").fetchall()
    return conn


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _sanitize(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return str(value)


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _parse_levels(raw: Any) -> list[list[float]]:
    if not isinstance(raw, str) or not raw:
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    levels: list[list[float]] = []
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        price = _number(item[0])
        size = _number(item[1])
        if price is not None and size is not None:
            levels.append([price, size])
    return levels


def _market_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    asset = str(row["asset"])
    spec = ASSETS.get(asset)
    symbol = spec.binance_symbol if spec is not None else asset.upper()
    return {
        "condition_id": str(row["condition_id"]),
        "asset": asset,
        "symbol": symbol,
        "strike": _number(row["strike"]),
        "expiry_ts_ms": _int_or_none(row["expiry_ts_ms"]),
        "question": row["question"],
        "slug": row["slug"],
        "yes_token": str(row["yes_token"]),
        "no_token": str(row["no_token"]),
        "tick_size": _number(row["tick_size"]),
        "reward_daily_usd": _number(row["reward_daily_usd"]),
        "resolved_outcome": row["resolved_outcome"],
        "binance_close": _number(row["binance_close"]),
    }


def _fair_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ts_ms": int(row["ts_ms"]),
        "spot": _number(row["spot"]),
        "sigma": _number(row["sigma"]),
        "sigma_source": row["sigma_source"],
        "p_fair": _number(row["p_fair"]),
        "pm_bid": _number(row["pm_bid"]),
        "pm_ask": _number(row["pm_ask"]),
        "pm_mid": _number(row["pm_mid"]),
        "t_years": _number(row["t_years"]),
    }


def _book_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ts_ms": int(row["ts_ms"]),
        "best_bid": _number(row["best_bid"]),
        "best_ask": _number(row["best_ask"]),
        "midpoint": _number(row["midpoint"]),
        "spread": _number(row["spread"]),
        "bids": _parse_levels(row["top_bids"]),
        "asks": _parse_levels(row["top_asks"]),
    }


def _session_payload(row: Mapping[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"id": None, "started_ms": None, "last_seen_ms": None, "ended_ms": None}
    return {
        "id": int(row["id"]),
        "started_ms": _int_or_none(row["started_ms"]),
        "last_seen_ms": _int_or_none(row["last_seen_ms"]),
        "ended_ms": _int_or_none(row["ended_ms"]),
    }


def _event_payload(row: Mapping[str, Any], token_to_condition: Mapping[str, str]) -> dict[str, Any]:
    asset_id = row["asset_id"]
    condition_id = None
    if asset_id is not None:
        condition_id = token_to_condition.get(str(asset_id))
    return {
        "ts_ms": int(row["ts_ms"]),
        "event": row["event"],
        "asset_id": asset_id,
        "condition_id": condition_id,
        "detail": row["detail"],
    }


def _outcome_for(
    condition_id: str, asset_id: Any, condition_tokens: Mapping[str, tuple[str, str]]
) -> str | None:
    tokens = condition_tokens.get(condition_id)
    if tokens is None:
        return None
    yes_token, no_token = tokens
    if asset_id == yes_token:
        return "yes"
    if asset_id == no_token:
        return "no"
    return None


def _trade_payload(
    row: Mapping[str, Any], condition_tokens: Mapping[str, tuple[str, str]]
) -> dict[str, Any]:
    condition_id = str(row["condition_id"])
    return {
        "ts_ms": int(row["ts_ms"]),
        "condition_id": condition_id,
        "outcome": _outcome_for(condition_id, row["asset_id"], condition_tokens),
        "price": _number(row["price"]),
        "size": _number(row["size"]),
        "side": row["side"],
    }


def _new_spot() -> dict[str, Any]:
    return {
        "recv_ms": None,
        "bid": None,
        "ask": None,
        "mid": None,
        "last_trade": None,
        "last_trade_ms": None,
        "kline_close": None,
        "kline_open_ms": None,
    }


def _apply_spot_book(state: dict[str, Any], recv_ns: Any, bid: Any, ask: Any) -> None:
    bid_value = _number(bid)
    ask_value = _number(ask)
    state["recv_ms"] = int(recv_ns) // 1_000_000
    state["bid"] = bid_value
    state["ask"] = ask_value
    state["mid"] = (
        (bid_value + ask_value) / 2.0 if bid_value is not None and ask_value is not None else None
    )


def _apply_spot_trade(state: dict[str, Any], price: Any, trade_ms: Any) -> None:
    state["last_trade"] = _number(price)
    state["last_trade_ms"] = _int_or_none(trade_ms)


def _apply_spot_kline(state: dict[str, Any], close: Any, open_ms: Any) -> None:
    state["kline_close"] = _number(close)
    state["kline_open_ms"] = _int_or_none(open_ms)


def _deribit_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "instrument_name": row["instrument_name"],
        "expiry_ts_ms": _int_or_none(row["expiry_ts_ms"]),
        "strike": _number(row["strike"]),
        "option_type": row["option_type"],
        "mark_iv": _number(row["mark_iv"]),
        "underlying_price": _number(row["underlying_price"]),
        "index_price": _number(row["index_price"]),
        "mark_price": _number(row["mark_price"]),
        "bid_price": _number(row["bid_price"]),
        "ask_price": _number(row["ask_price"]),
        "open_interest": _number(row["open_interest"]),
    }


def _deribit_payload(ts_ms: int, items: Sequence[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    rows = [item[1] for item in items]
    recv_ms = max((item[0] for item in items), default=None)
    index_price = None
    for row in reversed(rows):
        if row.get("index_price") is not None:
            index_price = row["index_price"]
            break
    expiries = [r["expiry_ts_ms"] for r in rows if r.get("expiry_ts_ms") is not None]
    if not expiries:
        return {
            "ts_ms": ts_ms,
            "recv_ms": recv_ms,
            "rows": len(rows),
            "index_price": index_price,
            "atm_iv": None,
            "expiry_ts_ms": None,
        }
    nearest = min(expiries)
    best: dict[str, Any] | None = None
    best_key: tuple[float, float, str] | None = None
    for row in rows:
        if row.get("expiry_ts_ms") != nearest:
            continue
        strike = row.get("strike")
        underlying = row.get("underlying_price")
        if strike is None or underlying is None or strike <= 0 or underlying <= 0:
            continue
        key = (abs(math.log(strike / underlying)), strike, str(row.get("option_type") or ""))
        if best_key is None or key < best_key:
            best_key = key
            best = row
    return {
        "ts_ms": ts_ms,
        "recv_ms": recv_ms,
        "rows": len(rows),
        "index_price": index_price,
        "atm_iv": None if best is None else best.get("mark_iv"),
        "expiry_ts_ms": nearest,
    }


def _log_ts_ms(raw: Any) -> int:
    if not isinstance(raw, str) or not raw.strip():
        return 0
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return 0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp() * 1000)


def _decode_log_object(raw: bytes | str) -> dict[str, Any] | None:
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = raw
    text = text.strip()
    if not text:
        return None
    try:
        entry = json.loads(text)
    except (TypeError, ValueError):
        return None
    return entry if isinstance(entry, dict) else None


def _log_line_from_entry(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    level = str(entry.get("level") or "").upper()
    raw_event = entry.get("event")
    if isinstance(raw_event, str):
        event = raw_event
    elif raw_event is None:
        event = ""
    else:
        event = str(raw_event)
    if level not in LOG_RELEVANT_LEVELS and event != LOG_STATUS_EVENT:
        return None
    fields = {key: _sanitize(value) for key, value in entry.items() if key not in _LOG_CORE_FIELDS}
    return {
        "ts_ms": _log_ts_ms(entry.get("ts")),
        "level": level,
        "event": event,
        "fields": fields,
    }


def _parse_log_line(raw: bytes | str) -> dict[str, Any] | None:
    entry = _decode_log_object(raw)
    if entry is None:
        return None
    return _log_line_from_entry(entry)


def _downsample_points(points: list[list[Any]], max_points: int) -> list[list[Any]]:
    limit = max(1, int(max_points))
    count = len(points)
    if count <= limit:
        return points
    stride = max(1, (count + limit - 1) // limit)
    selected = points[::stride]
    if selected[-1] is not points[-1]:
        if len(selected) >= limit:
            selected[-1] = points[-1]
        else:
            selected.append(points[-1])
    return selected


def _fair_point(row: Mapping[str, Any]) -> list[Any]:
    return [
        int(row["ts_ms"]),
        _number(row["p_fair"]),
        _number(row["pm_bid"]),
        _number(row["pm_ask"]),
        _number(row["spot"]),
        _number(row["sigma"]),
    ]


def _spot_point(row: Mapping[str, Any]) -> list[Any] | None:
    bid = _number(row["bid"])
    ask = _number(row["ask"])
    if bid is None or ask is None:
        return None
    return [int(row["recv_ns"]) // 1_000_000, (bid + ask) / 2.0]


def _ensure_last_point(points: list[list[Any]], last_point: list[Any], limit: int) -> None:
    if points and points[-1][0] == last_point[0]:
        points[-1] = last_point
    elif len(points) >= limit:
        points[-1] = last_point
    else:
        points.append(last_point)


def fair_history(
    conn: sqlite3.Connection,
    condition_id: str,
    since_ms: int,
    max_points: int,
) -> list[list[Any]]:
    """Fair value history for one market, one indexed point per time bucket."""
    limit = max(1, int(max_points))
    start_ms = int(since_ms)
    rows = conn.execute(
        "SELECT ts_ms, p_fair, pm_bid, pm_ask, spot, sigma FROM fair_values "
        "WHERE condition_id = ? AND ts_ms >= ? ORDER BY ts_ms, rowid LIMIT ?",
        (condition_id, start_ms, limit + 1),
    ).fetchall()
    if len(rows) <= limit:
        return [_fair_point(row) for row in rows]
    last_row = conn.execute(
        "SELECT ts_ms, p_fair, pm_bid, pm_ask, spot, sigma FROM fair_values "
        "WHERE condition_id = ? AND ts_ms >= ? "
        "ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
        (condition_id, start_ms),
    ).fetchone()
    if last_row is None:
        return []
    last_ts = int(last_row["ts_ms"])
    last_point = _fair_point(last_row)
    span = last_ts - start_ms
    points: list[list[Any]] = []
    for index in range(limit):
        low = start_ms + (span * index) // limit
        high = last_ts + 1 if index == limit - 1 else start_ms + (span * (index + 1)) // limit
        if low >= high:
            continue
        row = conn.execute(
            "SELECT ts_ms, p_fair, pm_bid, pm_ask, spot, sigma FROM fair_values "
            "WHERE condition_id = ? AND ts_ms >= ? AND ts_ms < ? "
            "ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
            (condition_id, low, high),
        ).fetchone()
        if row is not None:
            points.append(_fair_point(row))
    _ensure_last_point(points, last_point, limit)
    return points


def spot_history(
    conn: sqlite3.Connection,
    symbol: str,
    since_ms: int,
    max_points: int,
) -> list[list[Any]]:
    """Binance book midpoint history, one indexed point per time bucket."""
    limit = max(1, int(max_points))
    since_ns = int(since_ms) * 1_000_000
    rows = conn.execute(
        "SELECT recv_ns, bid, ask FROM binance_ticks "
        "WHERE symbol = ? AND kind = 'book' AND recv_ns >= ? "
        "ORDER BY recv_ns, rowid LIMIT ?",
        (symbol, since_ns, limit + 1),
    ).fetchall()
    if len(rows) <= limit:
        points: list[list[Any]] = []
        for row in rows:
            point = _spot_point(row)
            if point is not None:
                points.append(point)
        return points
    last_row = conn.execute(
        "SELECT recv_ns, bid, ask FROM binance_ticks "
        "WHERE symbol = ? AND kind = 'book' AND recv_ns >= ? "
        "ORDER BY recv_ns DESC, rowid DESC LIMIT 1",
        (symbol, since_ns),
    ).fetchone()
    if last_row is None:
        return []
    last_ns = int(last_row["recv_ns"])
    last_point = _spot_point(last_row)
    span = last_ns - since_ns
    points = []
    for index in range(limit):
        low = since_ns + (span * index) // limit
        high = last_ns + 1 if index == limit - 1 else since_ns + (span * (index + 1)) // limit
        if low >= high:
            continue
        row = conn.execute(
            "SELECT recv_ns, bid, ask FROM binance_ticks "
            "WHERE symbol = ? AND kind = 'book' AND recv_ns >= ? AND recv_ns < ? "
            "ORDER BY recv_ns DESC, rowid DESC LIMIT 1",
            (symbol, low, high),
        ).fetchone()
        if row is not None:
            point = _spot_point(row)
            if point is not None:
                points.append(point)
    if last_point is not None:
        _ensure_last_point(points, last_point, limit)
    return points


class LiveTailer:
    """Incremental read-only tailer over the oracle database and recorder log."""

    def __init__(
        self,
        db_path: str | Path,
        log_path: str | Path | None = None,
        now_ms: Callable[[], int] | int | None = None,
        live_money: Any = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.log_path = None if log_path is None else Path(log_path)
        if now_ms is None:
            self._now_ms: Callable[[], int] = lambda: int(time.time() * 1000)
        elif callable(now_ms):
            self._now_ms = now_ms
        else:
            fixed_ms = int(now_ms)
            self._now_ms = lambda: fixed_ms
        self._live_money = live_money
        self._fair_cursor = 0
        self._fair_backfill_done = False
        self._fair_has_more = False
        self._fair_catching_up = False
        self._live_money_pending = False
        self._live_money_last_push_ms: int | None = None
        self._resync_pending = False
        self._pending_capital: float | None = None
        self._capital_lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._data_version: int | None = None
        self._cursors: dict[str, int] = {}
        self._has_more = False
        self._seq = 0
        self._market_sig: tuple[int | None, int] | None = None
        self._markets: list[dict[str, Any]] = []
        self._token_to_condition: dict[str, str] = {}
        self._condition_tokens: dict[str, tuple[str, str]] = {}
        self._yes_token_to_condition: dict[str, str] = {}
        self._spot_state: dict[str, dict[str, Any]] = {}
        self._deribit_batch: dict[str, tuple[int, list[tuple[int, dict[str, Any]]]]] = {}
        self._deribit_state: dict[str, dict[str, Any]] = {}
        self._log_started = False
        self._log_offset = 0
        self._recent_log: deque[dict[str, Any]] = deque(maxlen=LOG_TAIL_LINES)

    def set_capital(self, capital: float) -> None:
        """Queue a capital change from another thread for the next poll."""
        with self._capital_lock:
            self._pending_capital = float(capital)

    def _apply_pending_capital(self) -> bool:
        with self._capital_lock:
            capital = self._pending_capital
            self._pending_capital = None
        if capital is not None and self._live_money is not None:
            self._live_money.set_capital(capital)
            return True
        return False

    def _live_money_payload(self, now_ms: int) -> Any:
        if self._live_money is None:
            return None
        payload = dict(self._live_money.payload(now_ms))
        payload["catching_up"] = bool(self._fair_catching_up or not self._fair_backfill_done)
        return payload

    def poll_live_money(self) -> dict[str, Any] | None:
        """Return the pending full LiveMoney payload for the SSE live_money event."""
        if not self._live_money_pending or self._live_money is None:
            self._live_money_pending = False
            return None
        self._live_money_pending = False
        now_ms = int(self._now_ms())
        self._live_money_last_push_ms = now_ms
        return self._live_money_payload(now_ms)

    def poll_resync(self) -> bool:
        """Return and clear the pending skip-ahead resync signal."""
        pending = self._resync_pending
        self._resync_pending = False
        return pending

    # --- connection and baseline state -------------------------------------------------

    def _ensure_connected(self) -> bool:
        if self._conn is not None:
            return True
        try:
            if not self.db_path.is_file() or self.db_path.stat().st_size == 0:
                return False
        except OSError:
            return False
        conn: sqlite3.Connection | None = None
        try:
            conn = connect_live(self.db_path)
            names = {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if not _REQUIRED_TABLES.issubset(names):
                conn.close()
                return False
            version = int(conn.execute("PRAGMA data_version").fetchone()[0])
            max_rowids: dict[str, int] = {}
            for table in _CURSOR_TABLES:
                row = conn.execute(f"SELECT COALESCE(MAX(rowid), 0) FROM {table}").fetchone()
                max_rowids[table] = int(row[0])
            first_connect = not self._cursors
            reset = first_connect or any(
                max_rowids[table] < self._cursors.get(table, 0) for table in _CURSOR_TABLES
            )
            if reset:
                now = int(self._now_ms())
                markets, maps, sig, full_rows = self._load_market_rows(conn, now)
                initial_books = self._initial_books(conn, markets)
                spot = self._load_spot_all(conn)
        except sqlite3.Error:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            return False
        self._conn = conn
        if not reset:
            self._data_version = None
            self._has_more = False
            return True
        self._data_version = version
        self._cursors = max_rowids
        self._has_more = False
        self._fair_cursor = 0
        self._fair_backfill_done = False
        self._fair_has_more = False
        self._fair_catching_up = False
        self._live_money_pending = False
        self._live_money_last_push_ms = None
        self._resync_pending = False
        self._deribit_batch = {}
        self._deribit_state = {}
        self._apply_markets(markets, maps, sig, full_rows, notify_money=True)
        self._spot_state = spot
        if self._live_money is not None:
            for condition_id, book in initial_books:
                self._live_money.on_book(condition_id, book)
        return True

    def _close_conn(self) -> None:
        conn = self._conn
        self._conn = None
        self._data_version = None
        self._has_more = False
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def close(self) -> None:
        """Close the read-only connection. A later call reopens it on demand."""
        self._close_conn()

    # --- markets and token maps ----------------------------------------------------------

    def _market_sig_query(self, conn: sqlite3.Connection) -> tuple[int | None, int]:
        row = conn.execute("SELECT MAX(updated_ms), COUNT(*) FROM oracle_markets").fetchone()
        if row is None:
            return (None, 0)
        return (_int_or_none(row[0]), int(row[1]))

    def _load_market_rows(
        self, conn: sqlite3.Connection, now_ms: int
    ) -> tuple[
        list[dict[str, Any]],
        dict[str, Any],
        tuple[int | None, int],
        list[dict[str, Any]],
    ]:
        rows = conn.execute(
            "SELECT * FROM oracle_markets ORDER BY expiry_ts_ms, asset, strike, condition_id"
        ).fetchall()
        full_rows = [dict(row) for row in rows]
        cutoff_ms = now_ms - DAY_MS
        listed: list[dict[str, Any]] = []
        token_to_condition: dict[str, str] = {}
        condition_tokens: dict[str, tuple[str, str]] = {}
        yes_token_to_condition: dict[str, str] = {}
        max_updated: int | None = None
        for row in rows:
            condition_id = str(row["condition_id"])
            yes_token = str(row["yes_token"])
            no_token = str(row["no_token"])
            token_to_condition[yes_token] = condition_id
            token_to_condition[no_token] = condition_id
            condition_tokens[condition_id] = (yes_token, no_token)
            yes_token_to_condition[yes_token] = condition_id
            updated = _int_or_none(row["updated_ms"])
            if updated is not None and (max_updated is None or updated > max_updated):
                max_updated = updated
            expiry = _int_or_none(row["expiry_ts_ms"])
            if expiry is not None and expiry >= cutoff_ms:
                listed.append(_market_payload(row))
        maps = {
            "token_to_condition": token_to_condition,
            "condition_tokens": condition_tokens,
            "yes_token_to_condition": yes_token_to_condition,
        }
        return listed, maps, (max_updated, len(rows)), full_rows

    def _apply_markets(
        self,
        markets: list[dict[str, Any]],
        maps: Mapping[str, Any],
        sig: tuple[int | None, int],
        full_rows: list[dict[str, Any]],
        *,
        notify_money: bool = False,
    ) -> None:
        self._markets = markets
        self._market_sig = sig
        self._token_to_condition = dict(maps["token_to_condition"])
        self._condition_tokens = dict(maps["condition_tokens"])
        self._yes_token_to_condition = dict(maps["yes_token_to_condition"])
        if notify_money and self._live_money is not None:
            # LiveMoney scores the full fair_values history, including expired markets.
            self._live_money.set_markets(full_rows)

    def _initial_books(
        self, conn: sqlite3.Connection, markets: Sequence[Mapping[str, Any]]
    ) -> list[tuple[str, dict[str, Any]]]:
        result: list[tuple[str, dict[str, Any]]] = []
        for market in markets:
            row = conn.execute(
                "SELECT ts_ms, best_bid, best_ask, midpoint, spread, top_bids, top_asks "
                "FROM book_snapshots WHERE asset_id = ? "
                "ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                (market["yes_token"],),
            ).fetchone()
            if row is not None:
                result.append((str(market["condition_id"]), _book_payload(row)))
        return result

    def _feed_fair_backfill(self, conn: sqlite3.Connection) -> tuple[bool, bool]:
        if self._live_money is None:
            return False, False
        rows = conn.execute(
            "SELECT rowid AS _rowid, * FROM fair_values WHERE rowid > ? ORDER BY rowid LIMIT ?",
            (self._fair_cursor, FAIR_BACKFILL_LIMIT),
        ).fetchall()
        advanced = bool(rows)
        if rows:
            for row in rows:
                data = {key: row[key] for key in row.keys() if key != "_rowid"}
                self._live_money.on_fair(data)
            self._fair_cursor = int(rows[-1]["_rowid"])
        self._fair_has_more = len(rows) == FAIR_BACKFILL_LIMIT
        finished_now = False
        if not self._fair_backfill_done or self._fair_catching_up:
            top = conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM fair_values").fetchone()
            max_rowid = int(top[0]) if top is not None else 0
            if self._fair_cursor >= max_rowid:
                if not self._fair_backfill_done:
                    self._live_money.mark_backfill_done()
                    self._fair_backfill_done = True
                    finished_now = True
                self._fair_catching_up = False
        return advanced, finished_now

    def _skip_ahead_rowids(self, conn: sqlite3.Connection) -> dict[str, int] | None:
        max_rowids: dict[str, int] = {}
        for table in _CURSOR_TABLES:
            row = conn.execute(f"SELECT COALESCE(MAX(rowid), 0) FROM {table}").fetchone()
            max_rowids[table] = int(row[0])
        limit = min(SKIP_AHEAD_LIMIT, ROW_LIMIT * 4)
        for table in _CURSOR_TABLES:
            if max_rowids[table] - self._cursors.get(table, 0) > limit:
                return max_rowids
        return None

    def _resync_live_state(
        self, conn: sqlite3.Connection, now_ms: int, max_rowids: dict[str, int]
    ) -> None:
        markets, maps, sig, full_rows = self._load_market_rows(conn, now_ms)
        self._apply_markets(markets, maps, sig, full_rows, notify_money=True)
        self._spot_state = self._load_spot_all(conn)
        self._deribit_batch = {}
        self._deribit_state = {}
        self._load_deribit_all(conn)
        if self._live_money is not None:
            for condition_id, book in self._initial_books(conn, markets):
                self._live_money.on_book(condition_id, book)
        self._cursors = max_rowids
        self._has_more = False
        self._fair_catching_up = bool(
            self._live_money is not None and self._fair_cursor < max_rowids.get("fair_values", 0)
        )
        self._resync_pending = True

    def _queue_backfill_live_money(
        self, advanced: bool, finished: bool, now_ms: int, *, batch_emitted: bool
    ) -> None:
        if self._live_money is None:
            return
        if finished:
            self._live_money_pending = True
            return
        if batch_emitted:
            self._live_money_last_push_ms = now_ms
            return
        if not advanced:
            return
        last_push = self._live_money_last_push_ms
        if last_push is None or now_ms - last_push >= LIVE_MONEY_EVENT_MIN_INTERVAL_MS:
            self._live_money_pending = True

    # --- snapshot helpers ----------------------------------------------------------------

    def _session(self, conn: sqlite3.Connection) -> dict[str, Any]:
        row = conn.execute(
            "SELECT id, started_ms, last_seen_ms, ended_ms FROM sessions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return _session_payload(row)

    def _totals(self, conn: sqlite3.Connection) -> dict[str, int]:
        totals: dict[str, int] = {}
        for table in _TOTAL_TABLES:
            row = conn.execute(f"SELECT COALESCE(MAX(rowid), 0) FROM {table}").fetchone()
            totals[table] = int(row[0]) if row is not None else 0
        return totals

    def _file_sizes(self) -> tuple[int, int]:
        wal_path = Path(str(self.db_path) + "-wal")
        return _file_size(self.db_path), _file_size(wal_path)

    def _load_spot_symbol(self, conn: sqlite3.Connection, symbol: str) -> dict[str, Any] | None:
        book = conn.execute(
            "SELECT recv_ns, bid, ask FROM binance_ticks "
            "WHERE symbol = ? AND kind = 'book' "
            "ORDER BY recv_ns DESC, rowid DESC LIMIT 1",
            (symbol,),
        ).fetchone()
        trade = conn.execute(
            "SELECT price, trade_ms FROM binance_ticks "
            "WHERE symbol = ? AND kind = 'trade' "
            "ORDER BY recv_ns DESC, rowid DESC LIMIT 1",
            (symbol,),
        ).fetchone()
        kline = conn.execute(
            "SELECT kline_close, kline_open_ms FROM binance_ticks "
            "WHERE symbol = ? AND kind = 'kline' AND kline_closed = 1 "
            "ORDER BY recv_ns DESC, rowid DESC LIMIT 1",
            (symbol,),
        ).fetchone()
        if book is None and trade is None and kline is None:
            return None
        state = _new_spot()
        if book is not None:
            _apply_spot_book(state, book["recv_ns"], book["bid"], book["ask"])
        if trade is not None:
            _apply_spot_trade(state, trade["price"], trade["trade_ms"])
        if kline is not None:
            _apply_spot_kline(state, kline["kline_close"], kline["kline_open_ms"])
        return state

    def _load_spot_all(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        symbols = {spec.binance_symbol for spec in ASSETS.values()}
        symbols.update(self._spot_state)
        result: dict[str, dict[str, Any]] = {}
        for symbol in sorted(symbols):
            state = self._load_spot_symbol(conn, symbol)
            if state is not None:
                result[symbol] = state
        return result

    def _load_deribit_all(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        assets = sorted(set(ASSETS) | set(self._deribit_batch))
        for asset in assets:
            row = conn.execute(
                "SELECT MAX(ts_ms) FROM deribit_iv WHERE asset = ?", (asset,)
            ).fetchone()
            ts = None if row is None else _int_or_none(row[0])
            if ts is None:
                continue
            rows = conn.execute(
                "SELECT recv_ns, ts_ms, asset, instrument_name, expiry_ts_ms, strike, "
                "option_type, mark_iv, underlying_price, index_price, mark_price, "
                "bid_price, ask_price, open_interest FROM deribit_iv "
                "WHERE asset = ? AND ts_ms = ? ORDER BY rowid",
                (asset, ts),
            ).fetchall()
            items = [(int(r["recv_ns"]) // 1_000_000, _deribit_row(r)) for r in rows]
            self._deribit_batch[asset] = (ts, items)
            payload = _deribit_payload(ts, items)
            self._deribit_state[asset] = payload
            result[asset] = payload
        return result

    def _recent_events(self, conn: sqlite3.Connection, limit: int) -> list[dict[str, Any]]:
        rows = conn.execute(
            "SELECT ts_ms, event, asset_id, detail FROM feed_events ORDER BY rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        events = [_event_payload(row, self._token_to_condition) for row in reversed(rows)]
        return events

    def _recent_trades(self, conn: sqlite3.Connection, limit: int) -> list[dict[str, Any]]:
        rows = conn.execute(
            "SELECT ts_ms, condition_id, asset_id, price, size, side FROM trades "
            "ORDER BY rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_trade_payload(row, self._condition_tokens) for row in reversed(rows)]

    def _empty_snapshot(self, now_ms: int) -> dict[str, Any]:
        db_bytes, wal_bytes = self._file_sizes()
        return {
            "server_ms": now_ms,
            "db_path": str(self.db_path.resolve()),
            "session": _session_payload(None),
            "markets": [],
            "fair": {},
            "books": {},
            "spot": {},
            "deribit": {},
            "totals": {table: 0 for table in _TOTAL_TABLES},
            "db_bytes": db_bytes,
            "wal_bytes": wal_bytes,
            "events": [],
            "trades": [],
            "log": list(self._recent_log),
            "live_money": self._live_money_payload(now_ms),
        }

    def snapshot(self) -> dict[str, Any]:
        """Full state for the hello event and /api/live/state."""
        self._init_log()
        now_ms = int(self._now_ms())
        try:
            if not self._ensure_connected():
                return self._empty_snapshot(now_ms)
            conn = self._conn
            if conn is None:
                return self._empty_snapshot(now_ms)
            markets, maps, sig, full_rows = self._load_market_rows(conn, now_ms)
            markets_changed = sig != self._market_sig
            self._apply_markets(markets, maps, sig, full_rows, notify_money=markets_changed)
            session = self._session(conn)
            fair: dict[str, dict[str, Any]] = {}
            books: dict[str, dict[str, Any]] = {}
            for market in markets:
                condition_id = market["condition_id"]
                fair_row = conn.execute(
                    "SELECT ts_ms, spot, sigma, sigma_source, p_fair, pm_bid, pm_ask, "
                    "pm_mid, t_years FROM fair_values WHERE condition_id = ? "
                    "ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                    (condition_id,),
                ).fetchone()
                if fair_row is not None:
                    fair[condition_id] = _fair_payload(fair_row)
                book_row = conn.execute(
                    "SELECT ts_ms, best_bid, best_ask, midpoint, spread, top_bids, "
                    "top_asks FROM book_snapshots WHERE asset_id = ? "
                    "ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                    (market["yes_token"],),
                ).fetchone()
                if book_row is not None:
                    books[condition_id] = _book_payload(book_row)
            spot = self._load_spot_all(conn)
            self._spot_state = spot
            deribit = self._load_deribit_all(conn)
            totals = self._totals(conn)
            db_bytes, wal_bytes = self._file_sizes()
            events = self._recent_events(conn, 50)
            trades = self._recent_trades(conn, 50)
        except sqlite3.Error:
            self._close_conn()
            return self._empty_snapshot(now_ms)
        return {
            "server_ms": now_ms,
            "db_path": str(self.db_path.resolve()),
            "session": session,
            "markets": markets,
            "fair": fair,
            "books": books,
            "spot": spot,
            "deribit": deribit,
            "totals": totals,
            "db_bytes": db_bytes,
            "wal_bytes": wal_bytes,
            "events": events,
            "trades": trades,
            "log": list(self._recent_log),
            "live_money": self._live_money_payload(now_ms),
        }

    # --- incremental poll ----------------------------------------------------------------

    def _read_new_rows(
        self, conn: sqlite3.Connection, table: str
    ) -> tuple[list[sqlite3.Row], int, bool]:
        cursor = self._cursors.get(table, 0)
        rows = conn.execute(
            f"SELECT rowid AS _rowid, * FROM {table} WHERE rowid > ? ORDER BY rowid LIMIT ?",
            (cursor, ROW_LIMIT),
        ).fetchall()
        if rows:
            cursor = int(rows[-1]["_rowid"])
            self._cursors[table] = cursor
        return rows, cursor, len(rows) == ROW_LIMIT

    @staticmethod
    def _track_ts(bounds: dict[str, list[int] | None], key: str, ts_ms: int) -> None:
        current = bounds[key]
        if current is None:
            bounds[key] = [ts_ms, ts_ms]
        else:
            if ts_ms < current[0]:
                current[0] = ts_ms
            if ts_ms > current[1]:
                current[1] = ts_ms

    def poll(self) -> dict[str, Any] | None:
        """Return a batch payload for new commits, or None when nothing changed."""
        if self._apply_pending_capital():
            self._live_money_pending = True
        try:
            if not self._ensure_connected():
                return None
            conn = self._conn
            if conn is None:
                return None
            previous_version = self._data_version
            version = int(conn.execute("PRAGMA data_version").fetchone()[0])
            live_due = version != previous_version or self._has_more
            if not live_due:
                if self._live_money is not None and (
                    not self._fair_backfill_done or self._fair_has_more or self._fair_catching_up
                ):
                    advanced, finished = self._feed_fair_backfill(conn)
                    self._queue_backfill_live_money(
                        advanced,
                        finished,
                        int(self._now_ms()),
                        batch_emitted=False,
                    )
                return None
            self._data_version = version
            now_ms = int(self._now_ms())
            max_rowids = self._skip_ahead_rowids(conn)
            if max_rowids is not None:
                self._resync_live_state(conn, now_ms, max_rowids)
                if self._live_money is not None:
                    self._feed_fair_backfill(conn)
                return None
            sig = self._market_sig_query(conn)
            markets_changed = sig != self._market_sig
            markets_payload: list[dict[str, Any]] | None = None
            if markets_changed:
                markets, maps, loaded_sig, full_rows = self._load_market_rows(conn, now_ms)
                self._apply_markets(markets, maps, loaded_sig, full_rows, notify_money=True)
                markets_payload = markets

            counts = {key: 0 for key in COUNT_KEYS}
            bounds: dict[str, list[int] | None] = {key: None for key in COUNT_KEYS}
            hit_limit = False
            total_rows = 0

            def read(table: str) -> list[sqlite3.Row]:
                nonlocal hit_limit, total_rows
                rows, _, limit_hit = self._read_new_rows(conn, table)
                hit_limit = hit_limit or limit_hit
                total_rows += len(rows)
                return rows

            # Binance spot ticks.
            spot_updates: dict[str, list[tuple[Any, ...]]] = {}
            spot_points: dict[str, list[list[Any]]] = {}
            for row in read("binance_ticks"):
                kind = row["kind"]
                symbol = str(row["symbol"])
                recv_ms = int(row["recv_ns"]) // 1_000_000
                if kind == "book":
                    counts["binance_book"] += 1
                    self._track_ts(bounds, "binance_book", recv_ms)
                    bid = _number(row["bid"])
                    ask = _number(row["ask"])
                    mid = (bid + ask) / 2.0 if bid is not None and ask is not None else None
                    if mid is not None:
                        spot_points.setdefault(symbol, []).append([recv_ms, mid])
                    spot_updates.setdefault(symbol, []).append(("book", row["recv_ns"], bid, ask))
                elif kind == "trade":
                    counts["binance_trade"] += 1
                    self._track_ts(bounds, "binance_trade", recv_ms)
                    spot_updates.setdefault(symbol, []).append(
                        ("trade", row["price"], row["trade_ms"])
                    )
                elif kind == "kline":
                    counts["binance_kline"] += 1
                    self._track_ts(bounds, "binance_kline", recv_ms)
                    if row["kline_closed"]:
                        spot_updates.setdefault(symbol, []).append(
                            ("kline", row["kline_close"], row["kline_open_ms"])
                        )

            current_spot: dict[str, dict[str, Any]] = {}
            for symbol, updates in spot_updates.items():
                state = self._spot_state.get(symbol)
                if state is None:
                    state = _new_spot()
                    self._spot_state[symbol] = state
                for update in updates:
                    kind = update[0]
                    if kind == "book":
                        _apply_spot_book(state, update[1], update[2], update[3])
                    elif kind == "trade":
                        _apply_spot_trade(state, update[1], update[2])
                    elif kind == "kline":
                        _apply_spot_kline(state, update[1], update[2])
                current_spot[symbol] = dict(state)

            # Deribit option surface.
            new_deribit: dict[str, dict[int, list[tuple[int, dict[str, Any]]]]] = {}
            for row in read("deribit_iv"):
                counts["deribit_iv"] += 1
                recv_ms = int(row["recv_ns"]) // 1_000_000
                self._track_ts(bounds, "deribit_iv", recv_ms)
                asset = str(row["asset"])
                ts_ms = int(row["ts_ms"])
                item = (recv_ms, _deribit_row(row))
                new_deribit.setdefault(asset, {}).setdefault(ts_ms, []).append(item)
            current_deribit: dict[str, dict[str, Any]] = {}
            for asset, by_ts in new_deribit.items():
                newest_ts = max(by_ts)
                existing = self._deribit_batch.get(asset)
                if existing is not None and existing[0] > newest_ts:
                    continue
                items = list(by_ts[newest_ts])
                if existing is not None and existing[0] == newest_ts:
                    items = existing[1] + items
                self._deribit_batch[asset] = (newest_ts, items)
                payload = _deribit_payload(newest_ts, items)
                self._deribit_state[asset] = payload
                current_deribit[asset] = payload

            # Fair values.
            fair: dict[str, dict[str, Any]] = {}
            fair_points: dict[str, list[list[Any]]] = {}
            for row in read("fair_values"):
                counts["fair_values"] += 1
                ts_ms = int(row["ts_ms"])
                self._track_ts(bounds, "fair_values", ts_ms)
                condition_id = str(row["condition_id"])
                payload = _fair_payload(row)
                fair[condition_id] = payload
                fair_points.setdefault(condition_id, []).append(
                    [ts_ms, payload["p_fair"], payload["pm_bid"], payload["pm_ask"]]
                )

            # Polymarket YES book snapshots.
            books: dict[str, dict[str, Any]] = {}
            for row in read("book_snapshots"):
                counts["book_snapshots"] += 1
                ts_ms = int(row["ts_ms"])
                self._track_ts(bounds, "book_snapshots", ts_ms)
                condition_id = self._yes_token_to_condition.get(str(row["asset_id"]))
                if condition_id is None:
                    continue
                book_payload = _book_payload(row)
                books[condition_id] = book_payload
                if self._live_money is not None:
                    self._live_money.on_book(condition_id, book_payload)

            # Polymarket trades.
            trades: list[dict[str, Any]] = []
            for row in read("trades"):
                counts["trades"] += 1
                ts_ms = int(row["ts_ms"])
                self._track_ts(bounds, "trades", ts_ms)
                trades.append(_trade_payload(row, self._condition_tokens))

            # Feed events.
            events: list[dict[str, Any]] = []
            for row in read("feed_events"):
                counts["feed_events"] += 1
                ts_ms = int(row["ts_ms"])
                self._track_ts(bounds, "feed_events", ts_ms)
                events.append(_event_payload(row, self._token_to_condition))

            advanced = False
            finished = False
            if self._live_money is not None:
                advanced, finished = self._feed_fair_backfill(conn)

            self._has_more = hit_limit
            if version == previous_version and total_rows == 0 and not markets_changed:
                self._queue_backfill_live_money(advanced, finished, now_ms, batch_emitted=False)
                return None

            for symbol, points in spot_points.items():
                if len(points) > BATCH_MAX_POINTS:
                    spot_points[symbol] = points[-BATCH_MAX_POINTS:]
            for condition_id, points in fair_points.items():
                if len(points) > BATCH_MAX_POINTS:
                    fair_points[condition_id] = points[-BATCH_MAX_POINTS:]
            if len(trades) > BATCH_MAX_TRADES:
                trades = trades[-BATCH_MAX_TRADES:]
            if len(events) > BATCH_MAX_EVENTS:
                events = events[-BATCH_MAX_EVENTS:]

            newest_ms: dict[str, int | None] = {}
            for key in COUNT_KEYS:
                bound = bounds[key]
                newest_ms[key] = None if bound is None else bound[1]

            realtime: list[int] = []
            for key in _REALTIME_KEYS:
                bound = bounds[key]
                if bound is not None:
                    realtime.extend(bound)
            lag_ms = (
                None
                if not realtime
                else {"min": now_ms - max(realtime), "max": now_ms - min(realtime)}
            )

            totals = self._totals(conn)
            session = self._session(conn)
            db_bytes, wal_bytes = self._file_sizes()
            self._seq += 1
            batch: dict[str, Any] = {
                "server_ms": now_ms,
                "seq": self._seq,
                "counts": counts,
                "newest_ms": newest_ms,
                "lag_ms": lag_ms,
                "totals": totals,
                "session": session,
                "db_bytes": db_bytes,
                "wal_bytes": wal_bytes,
                "fair": fair,
                "fair_points": fair_points,
                "books": books,
                "spot": current_spot,
                "spot_points": spot_points,
                "deribit": current_deribit,
                "trades": trades,
                "events": events,
                "live_money": self._live_money_payload(now_ms),
            }
            if lag_ms is not None and lag_ms["min"] > STALE_LAG_MS:
                batch["stale"] = True
            if markets_payload is not None:
                batch["markets"] = markets_payload
            self._queue_backfill_live_money(advanced, finished, now_ms, batch_emitted=True)
            return batch
        except sqlite3.Error:
            self._close_conn()
            return None

    # --- incremental log tail ------------------------------------------------------------

    def _init_log(self) -> None:
        if self._log_started:
            return
        self._log_started = True
        self._log_offset = 0
        path = self.log_path
        if path is None:
            return
        try:
            data = path.read_bytes()
        except OSError:
            return
        if not data:
            return
        if data.endswith(b"\n"):
            complete = data
            tail_entry = None
            self._log_offset = len(data)
        else:
            last_newline = data.rfind(b"\n")
            complete = data[: last_newline + 1] if last_newline >= 0 else b""
            tail = data[last_newline + 1 :]
            tail_entry = _decode_log_object(tail)
            if tail_entry is not None:
                self._log_offset = len(data)
            else:
                # A half written final line is retried on the next poll_log.
                self._log_offset = len(complete)
        for raw in complete.splitlines():
            line = _parse_log_line(raw)
            if line is not None:
                self._recent_log.append(line)
        if tail_entry is not None:
            line = _log_line_from_entry(tail_entry)
            if line is not None:
                self._recent_log.append(line)

    def poll_log(self) -> list[dict[str, Any]]:
        """Read new relevant recorder log lines since the last call."""
        self._init_log()
        path = self.log_path
        if path is None:
            return []
        try:
            size = path.stat().st_size
        except OSError:
            self._log_offset = 0
            return []
        offset = self._log_offset
        if size < offset:
            # Truncated or rotated file: read it from the start.
            offset = 0
            self._log_offset = 0
        if size == offset:
            return []
        try:
            with path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
        except OSError:
            return []
        if not chunk:
            return []
        last_newline = chunk.rfind(b"\n")
        if last_newline < 0:
            return []
        consumed = chunk[: last_newline + 1]
        self._log_offset = offset + last_newline + 1
        lines: list[dict[str, Any]] = []
        for raw in consumed.splitlines():
            line = _parse_log_line(raw)
            if line is not None:
                lines.append(line)
                self._recent_log.append(line)
        return lines
