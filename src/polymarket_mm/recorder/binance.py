"""Binance spot combined-stream feed with sampling and kline backfill."""

import asyncio
import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from polymarket_mm.client import backoff_delay
from polymarket_mm.config import Settings

log = logging.getLogger(__name__)

MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024
OPEN_TIMEOUT_SEC = 10.0
CLOSE_TIMEOUT_SEC = 2.0
KLINE_HISTORY = 240
STREAM_SUFFIXES = ("bookTicker", "aggTrade", "kline_1m")


@dataclass(frozen=True, slots=True)
class BinanceBook:
    symbol: str
    bid: float
    ask: float
    bid_qty: float
    ask_qty: float
    update_id: int
    recv_ns: int
    event_ms: int | None


@dataclass(frozen=True, slots=True)
class BinanceTrade:
    symbol: str
    price: float
    qty: float
    is_buyer_maker: bool
    trade_ms: int
    agg_id: int
    event_ms: int
    recv_ns: int


@dataclass(frozen=True, slots=True)
class BinanceKline:
    symbol: str
    open_ms: int
    close_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    closed: bool
    event_ms: int
    recv_ns: int


@dataclass(slots=True)
class _SymbolState:
    book: BinanceBook | None = None
    last_book_row: BinanceBook | None = None
    book_pending: BinanceBook | None = None
    book_due_ns: int | None = None
    trade: BinanceTrade | None = None
    trade_pending: BinanceTrade | None = None
    trade_qty: float = 0.0
    trade_count: int = 0
    trade_due_ns: int | None = None


class BinanceFeed:
    def __init__(
        self,
        settings: Settings,
        symbols: Sequence[str],
        *,
        on_row: Callable[[str, dict[str, Any]], None],
        on_book: Callable[[BinanceBook], None] | None = None,
        on_trade: Callable[[BinanceTrade], None] | None = None,
        on_kline: Callable[[BinanceKline], None] | None = None,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self._settings = settings
        self._symbols = list(dict.fromkeys(str(symbol).upper() for symbol in symbols))
        self._on_row = on_row
        self._on_book = on_book
        self._on_trade = on_trade
        self._on_kline = on_kline
        self._clock = clock or time.time_ns
        self._sample_ms = settings.binance_sample_ms
        self._sample_interval_ns = self._sample_ms * 1_000_000
        self._states = {symbol: _SymbolState() for symbol in self._symbols}
        self._closed_klines: dict[str, deque[BinanceKline]] = {
            symbol: deque(maxlen=KLINE_HISTORY) for symbol in self._symbols
        }
        self._current_klines: dict[str, BinanceKline | None] = {
            symbol: None for symbol in self._symbols
        }
        self._emitted_kline_keys: set[tuple[str, int]] = set()
        self._connection_got_message = False

    def latest_book(self, symbol: str) -> BinanceBook | None:
        state = self._states.get(symbol.upper())
        return None if state is None else state.book

    def latest_trade(self, symbol: str) -> BinanceTrade | None:
        state = self._states.get(symbol.upper())
        return None if state is None else state.trade

    def closed_klines(self, symbol: str) -> Sequence[BinanceKline]:
        klines = self._closed_klines.get(symbol.upper())
        return () if klines is None else tuple(klines)

    def current_kline(self, symbol: str) -> BinanceKline | None:
        return self._current_klines.get(symbol.upper())

    async def backfill_klines(self, http: httpx.AsyncClient, limit: int = 240) -> None:
        base = self._settings.binance_rest_url.rstrip("/")
        for symbol in self._symbols:
            try:
                response = await http.get(
                    f"{base}/api/v3/klines",
                    params={"symbol": symbol, "interval": "1m", "limit": limit},
                )
                response.raise_for_status()
                items = response.json()
                if not isinstance(items, list):
                    raise ValueError("klines response is not a list")
                now_ns = self._clock()
                now_ms = now_ns // 1_000_000
                for item in items:
                    kline = _parse_rest_kline(symbol, item, now_ns)
                    if kline is None or kline.close_ms >= now_ms:
                        continue
                    self._record_closed_kline(symbol, kline)
            except Exception as exc:
                log.warning(
                    "binance_backfill_failed",
                    extra={"symbol": symbol, "error": f"{type(exc).__name__}: {exc}"},
                )

    async def run(self, stop: asyncio.Event) -> None:
        attempt = 0
        url = self._stream_url()
        while not stop.is_set():
            received = await self._run_connection(url, stop)
            if stop.is_set():
                break
            if received:
                attempt = 0
            else:
                attempt += 1
            wait = backoff_delay(
                attempt, self._settings.backoff_base_sec, self._settings.backoff_max_sec
            )
            try:
                await asyncio.wait_for(stop.wait(), timeout=wait)
            except TimeoutError:
                pass

    def _stream_url(self) -> str:
        streams = "/".join(
            f"{symbol.lower()}@{suffix}" for symbol in self._symbols for suffix in STREAM_SUFFIXES
        )
        base = self._settings.binance_ws_url.rstrip("/")
        return f"{base}/stream?streams={streams}"

    async def _run_connection(self, url: str, stop: asyncio.Event) -> bool:
        self._connection_got_message = False
        self._reset_pending()
        try:
            async with connect(
                url,
                ping_interval=None,
                max_size=MAX_WS_MESSAGE_BYTES,
                open_timeout=OPEN_TIMEOUT_SEC,
                close_timeout=CLOSE_TIMEOUT_SEC,
                proxy=None,
            ) as ws:
                log.info("binance_connected", extra={"symbols": self._symbols})
                reader = asyncio.create_task(self._reader(ws, stop))
                flusher = asyncio.create_task(self._flush_loop(stop))
                stopper = asyncio.create_task(stop.wait())
                tasks = [reader, flusher, stopper]
                reason = "closed"
                try:
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    if stopper in done:
                        reason = "stopped"
                    elif reader in done:
                        exc = reader.exception()
                        if exc is not None:
                            log.warning("binance_reader_failed", extra={"error": repr(exc)})
                            reason = f"reader_error:{type(exc).__name__}"
                        else:
                            reason = reader.result()
                    elif flusher in done:
                        exc = flusher.exception()
                        if exc is not None:
                            log.warning("binance_flush_failed", extra={"error": repr(exc)})
                            reason = f"flush_error:{type(exc).__name__}"
                        else:
                            reason = flusher.result()
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                log.info("binance_disconnected", extra={"reason": reason})
                return self._connection_got_message
        except asyncio.CancelledError:
            log.info("binance_disconnected", extra={"reason": "stopped"})
            raise
        except Exception as exc:
            log.warning(
                "binance_disconnected",
                extra={"reason": f"error:{type(exc).__name__}", "error": str(exc)},
            )
            return self._connection_got_message
        finally:
            self._reset_pending()

    async def _reader(self, ws: Any, stop: asyncio.Event) -> str:
        last_recv = time.monotonic()
        while not stop.is_set():
            remaining = self._settings.stale_feed_sec - (time.monotonic() - last_recv)
            if remaining <= 0:
                return "stale"
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                return "stale"
            except ConnectionClosed as exc:
                return _close_reason(exc)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("binance_recv_failed", extra={"error": repr(exc)})
                return f"recv_error:{type(exc).__name__}"
            last_recv = time.monotonic()
            self.handle_message(raw, self._clock())
        return "stopped"

    async def _flush_loop(self, stop: asyncio.Event) -> str:
        if self._sample_interval_ns <= 0:
            await stop.wait()
            return "stopped"
        period = max(0.001, min(0.05, self._sample_interval_ns / 1e9 / 4))
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=period)
                return "stopped"
            except TimeoutError:
                pass
            self.flush_due(self._clock())
        return "stopped"

    def handle_message(self, raw: str | bytes, recv_ns: int | None = None) -> None:
        if recv_ns is None:
            recv_ns = self._clock()
        try:
            if isinstance(raw, bytes):
                text = raw.decode("utf-8")
            else:
                text = raw
            payload = json.loads(text)
            if not isinstance(payload, dict):
                log.warning("binance_malformed_message", extra={"error": "not an object"})
                return
            data = payload.get("data", payload)
            if not isinstance(data, dict):
                log.warning("binance_malformed_message", extra={"error": "data is not an object"})
                return
            if self._sample_interval_ns > 0:
                self.flush_due(recv_ns)
            stream = payload.get("stream")
            channel = (
                stream.rsplit("@", 1)[-1] if isinstance(stream, str) and "@" in stream else None
            )
            event = data.get("e")
            if event == "aggTrade" or channel == "aggTrade":
                self._handle_trade(data, recv_ns)
            elif event == "kline" or (channel or "").startswith("kline"):
                self._handle_kline(data, recv_ns)
            elif (
                event == "bookTicker"
                or channel == "bookTicker"
                or ("u" in data and "b" in data and "a" in data and "s" in data)
            ):
                self._handle_book(data, recv_ns)
            else:
                log.debug("binance_unknown_message", extra={"stream": stream})
        except Exception as exc:
            log.warning(
                "binance_malformed_message",
                extra={"error": f"{type(exc).__name__}: {exc}"},
            )

    def flush_due(self, now_ns: int | None = None) -> None:
        if now_ns is None:
            now_ns = self._clock()
        if self._sample_interval_ns <= 0:
            return
        for state in self._states.values():
            if (
                state.book_pending is not None
                and state.book_due_ns is not None
                and state.book_due_ns <= now_ns
            ):
                pending = state.book_pending
                state.book_pending = None
                state.book_due_ns = None
                last = state.last_book_row
                if last is None or pending.bid != last.bid or pending.ask != last.ask:
                    state.last_book_row = pending
                    self._emit_row(_book_row(pending))
            if (
                state.trade_pending is not None
                and state.trade_due_ns is not None
                and state.trade_due_ns <= now_ns
            ):
                trade = state.trade_pending
                qty = state.trade_qty
                count = state.trade_count
                state.trade_pending = None
                state.trade_qty = 0.0
                state.trade_count = 0
                state.trade_due_ns = None
                self._emit_row(_trade_row(trade, qty, count))

    def _handle_book(self, data: dict[str, Any], recv_ns: int) -> None:
        symbol = self._resolve_symbol(data.get("s"))
        if symbol is None:
            return
        book = BinanceBook(
            symbol=symbol,
            bid=_float_field(data, "b"),
            ask=_float_field(data, "a"),
            bid_qty=_float_field(data, "B"),
            ask_qty=_float_field(data, "A"),
            update_id=int(data["u"]),
            recv_ns=recv_ns,
            event_ms=None,
        )
        state = self._states[symbol]
        state.book = book
        self._connection_got_message = True
        if self._on_book is not None:
            try:
                self._on_book(book)
            except Exception:
                log.exception("binance_book_callback_failed", extra={"symbol": symbol})
        if self._sample_interval_ns == 0:
            state.last_book_row = book
            self._emit_row(_book_row(book))
            return
        if state.book_pending is None:
            state.book_due_ns = recv_ns + self._sample_interval_ns
        state.book_pending = book

    def _handle_trade(self, data: dict[str, Any], recv_ns: int) -> None:
        symbol = self._resolve_symbol(data.get("s"))
        if symbol is None:
            return
        trade = BinanceTrade(
            symbol=symbol,
            price=_float_field(data, "p"),
            qty=_float_field(data, "q"),
            is_buyer_maker=bool(data["m"]),
            trade_ms=int(data["T"]),
            agg_id=int(data["a"]),
            event_ms=int(data["E"]),
            recv_ns=recv_ns,
        )
        state = self._states[symbol]
        state.trade = trade
        self._connection_got_message = True
        if self._on_trade is not None:
            try:
                self._on_trade(trade)
            except Exception:
                log.exception("binance_trade_callback_failed", extra={"symbol": symbol})
        if self._sample_interval_ns == 0:
            self._emit_row(_trade_row(trade, trade.qty, 1))
            return
        if state.trade_pending is None:
            state.trade_pending = trade
            state.trade_qty = trade.qty
            state.trade_count = 1
            state.trade_due_ns = recv_ns + self._sample_interval_ns
        else:
            state.trade_pending = trade
            state.trade_qty += trade.qty
            state.trade_count += 1

    def _handle_kline(self, data: dict[str, Any], recv_ns: int) -> None:
        symbol = self._resolve_symbol(data.get("s"))
        if symbol is None:
            return
        k = data["k"]
        if not isinstance(k, dict):
            raise ValueError("kline field is not an object")
        kline = BinanceKline(
            symbol=symbol,
            open_ms=int(k["t"]),
            close_ms=int(k["T"]),
            open=_float_field(k, "o"),
            high=_float_field(k, "h"),
            low=_float_field(k, "l"),
            close=_float_field(k, "c"),
            volume=_float_field(k, "v"),
            closed=bool(k["x"]),
            event_ms=int(data["E"]),
            recv_ns=recv_ns,
        )
        self._connection_got_message = True
        if kline.closed:
            self._record_closed_kline(symbol, kline)
            self._current_klines[symbol] = None
        else:
            self._current_klines[symbol] = kline
        if self._on_kline is not None:
            try:
                self._on_kline(kline)
            except Exception:
                log.exception("binance_kline_callback_failed", extra={"symbol": symbol})

    def _resolve_symbol(self, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        symbol = value.upper()
        if symbol not in self._states:
            log.debug("binance_unknown_symbol", extra={"symbol": value})
            return None
        return symbol

    def _record_closed_kline(self, symbol: str, kline: BinanceKline) -> None:
        """Emit closed klines once per process. Cross-process duplicates are the reader's job."""
        self._add_closed_kline(symbol, kline)
        key = (symbol, kline.open_ms)
        if key in self._emitted_kline_keys:
            return
        self._emitted_kline_keys.add(key)
        self._emit_row(_kline_row(kline))

    def _add_closed_kline(self, symbol: str, kline: BinanceKline) -> None:
        klines = self._closed_klines[symbol]
        if not klines:
            klines.append(kline)
            return
        last = klines[-1]
        if kline.open_ms > last.open_ms:
            klines.append(kline)
        elif kline.open_ms == last.open_ms:
            klines[-1] = kline
        else:
            merged = {item.open_ms: item for item in klines}
            merged[kline.open_ms] = kline
            ordered = [merged[key] for key in sorted(merged)]
            klines.clear()
            klines.extend(ordered[-KLINE_HISTORY:])

    def _reset_pending(self) -> None:
        for state in self._states.values():
            state.book_pending = None
            state.book_due_ns = None
            state.trade_pending = None
            state.trade_qty = 0.0
            state.trade_count = 0
            state.trade_due_ns = None

    def _emit_row(self, row: dict[str, Any]) -> None:
        try:
            self._on_row("binance_ticks", row)
        except Exception:
            log.exception(
                "binance_row_callback_failed",
                extra={"symbol": row.get("symbol"), "kind": row.get("kind")},
            )


def _float_field(data: dict[str, Any], key: str) -> float:
    value = float(data[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite value in {key}")
    return value


def _parse_rest_kline(symbol: str, item: Any, recv_ns: int) -> BinanceKline | None:
    try:
        if not isinstance(item, list) or len(item) < 7:
            return None
        open_ms = int(item[0])
        close_ms = int(item[6])
        return BinanceKline(
            symbol=symbol,
            open_ms=open_ms,
            close_ms=close_ms,
            open=float(item[1]),
            high=float(item[2]),
            low=float(item[3]),
            close=float(item[4]),
            volume=float(item[5]),
            closed=True,
            event_ms=close_ms,
            recv_ns=recv_ns,
        )
    except (TypeError, ValueError):
        return None


def _book_row(book: BinanceBook) -> dict[str, Any]:
    return {
        "recv_ns": book.recv_ns,
        "event_ms": book.event_ms,
        "symbol": book.symbol,
        "kind": "book",
        "bid": book.bid,
        "ask": book.ask,
        "bid_qty": book.bid_qty,
        "ask_qty": book.ask_qty,
        "update_id": book.update_id,
    }


def _trade_row(trade: BinanceTrade, qty: float, count: int) -> dict[str, Any]:
    return {
        "recv_ns": trade.recv_ns,
        "event_ms": trade.event_ms,
        "symbol": trade.symbol,
        "kind": "trade",
        "price": trade.price,
        "qty": qty,
        "is_buyer_maker": int(trade.is_buyer_maker),
        "trade_ms": trade.trade_ms,
        "agg_id": trade.agg_id,
        "trade_count": count,
    }


def _kline_row(kline: BinanceKline) -> dict[str, Any]:
    return {
        "recv_ns": kline.recv_ns,
        "event_ms": kline.event_ms,
        "symbol": kline.symbol,
        "kind": "kline",
        "kline_open_ms": kline.open_ms,
        "kline_open": kline.open,
        "kline_high": kline.high,
        "kline_low": kline.low,
        "kline_close": kline.close,
        "kline_volume": kline.volume,
        "kline_closed": 1,
    }


def _close_reason(exc: ConnectionClosed) -> str:
    rcvd = exc.rcvd
    if rcvd is None:
        return "closed"
    if rcvd.reason:
        return f"closed:{rcvd.code}:{rcvd.reason}"
    return f"closed:{rcvd.code}"
