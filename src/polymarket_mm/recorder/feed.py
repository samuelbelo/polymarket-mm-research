"""Polymarket market WebSocket feed with REST resync."""

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from polymarket_mm.client import PolymarketClient, backoff_delay
from polymarket_mm.config import Settings
from polymarket_mm.models import BookPayload, Level
from polymarket_mm.orderbook import BookStore, DeltaResult, OrderBook

log = logging.getLogger(__name__)

DELTA_BUFFER_LIMIT = 5000
RESYNC_COOLDOWN_SEC = 1.0
RESYNC_COOLDOWN_MAX_SEC = 30.0
RESYNC_GOOD_HOLD_SEC = 30.0
RESYNC_MAX_STEP = 5
OPEN_TIMEOUT_SEC = 10.0
CLOSE_TIMEOUT_SEC = 2.0
AUDIT_INTERVAL_SEC = 60.0
AUDIT_SILENCE_SEC = 60.0
AUDIT_GRACE_SEC = 5.0
AUDIT_LEVEL_TOLERANCE = 1e-9
STALE_REST_LIMIT = 3
MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024
INITIAL_DUMP_THRESHOLD = 750


@dataclass(frozen=True, slots=True)
class TradeEvent:
    asset_id: str
    price: float
    size: float
    side: str
    fee_rate_bps: float | None
    transaction_hash: str | None
    exchange_ts_ms: int
    ts_ms: int


@dataclass(frozen=True, slots=True)
class FeedEvent:
    event: str
    asset_id: str | None
    detail: str | None
    ts_ms: int


@dataclass(slots=True)
class _DeltaLeg:
    side: str
    price: float
    size: float
    ts_ms: int
    epoch: str | None
    seq: int | None


@dataclass(slots=True)
class _AssetUpdate:
    applied: bool = False
    bad: bool = False
    best_bid: float | None = None
    best_ask: float | None = None


@dataclass(slots=True)
class _ConnectionState:
    generation: int
    last_recv_mono: float
    last_recv_ms: int
    last_data_mono: dict[str, float]
    got_book: bool = False
    end_reason: str | None = None


class _PriceChangeLeg(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    asset_id: str
    price: float = Field(ge=0.0, le=1.0)
    size: float = Field(ge=0.0)
    side: Literal["BUY", "SELL"]
    best_bid: float | None = Field(default=None, ge=0.0, le=1.0)
    best_ask: float | None = Field(default=None, ge=0.0, le=1.0)
    epoch: str | None = None
    seq: int | None = None


class _PriceChange(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    timestamp: int = 0
    price_changes: list[_PriceChangeLeg]


class _Trade(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    asset_id: str
    price: float = Field(ge=0.0, le=1.0)
    size: float = Field(ge=0.0)
    side: str
    fee_rate_bps: float | None = None
    transaction_hash: str | None = None
    timestamp: int = 0


class MarketFeed:
    def __init__(
        self,
        settings: Settings,
        client: PolymarketClient,
        tokens: Sequence[str],
        *,
        on_trade: Callable[[TradeEvent], None] | None = None,
        on_event: Callable[[FeedEvent], None] | None = None,
        audit_interval_sec: float | None = None,
        audit_silence_sec: float | None = None,
        audit_grace_sec: float | None = None,
        stop_on_normal_close: bool = False,
    ) -> None:
        self._settings = settings
        self._client = client
        self._tokens = list(tokens)
        self.on_trade = on_trade
        self.on_event = on_event
        self._stop_on_normal_close = stop_on_normal_close
        self.ended_normally = False
        self._unknown_asset_logged: set[str] = set()
        self._audit_interval_sec = (
            AUDIT_INTERVAL_SEC if audit_interval_sec is None else audit_interval_sec
        )
        self._audit_silence_sec = (
            AUDIT_SILENCE_SEC if audit_silence_sec is None else audit_silence_sec
        )
        self._audit_grace_sec = AUDIT_GRACE_SEC if audit_grace_sec is None else audit_grace_sec
        self.store = BookStore(self._tokens)
        self._delta_buffers: dict[str, deque[_DeltaLeg]] = {
            token: deque(maxlen=DELTA_BUFFER_LIMIT) for token in self._tokens
        }
        self._generation = 0
        self._pending_resync: dict[str, str] = {}
        self._resync_due: dict[str, float] = {}
        self._resync_inflight: set[str] = set()
        self._resync_step: dict[str, int] = {}
        self._resync_next: dict[str, float] = {}
        self._resync_last_attempt: dict[str, float] = {}
        self._resync_required_ts: dict[str, int] = {}
        self._resync_stale_count: dict[str, int] = {}
        self._resync_wake = asyncio.Event()

    async def run(self, stop: asyncio.Event) -> None:
        attempt = 0
        self.ended_normally = False
        while not stop.is_set():
            state = await self._run_connection(stop)
            if stop.is_set():
                break
            reason = state.end_reason if state is not None else None
            if self._stop_on_normal_close and _is_close_code(reason, 1000):
                self.ended_normally = True
                break
            if state is not None and state.got_book and not _is_close_code(reason, 1013):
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

    async def _run_connection(self, stop: asyncio.Event) -> _ConnectionState | None:
        state: _ConnectionState | None = None
        disconnected = False
        try:
            async with connect(
                self._settings.ws_url,
                ping_interval=None,
                max_size=MAX_WS_MESSAGE_BYTES,
                open_timeout=OPEN_TIMEOUT_SEC,
                close_timeout=CLOSE_TIMEOUT_SEC,
                proxy=None,
            ) as ws:
                self._generation += 1
                generation = self._generation
                self._prepare_connection()
                await ws.send(json.dumps(self._subscription_message()))
                mono = time.monotonic()
                now_ms = self._now_ms()
                state = _ConnectionState(
                    generation=generation,
                    last_recv_mono=mono,
                    last_recv_ms=now_ms,
                    last_data_mono={token: mono for token in self._tokens},
                )
                self._emit_event("connected", None, None, now_ms)
                for token in self._tokens:
                    self._request_resync(token, "connected", generation)
                reader = asyncio.create_task(self._reader(ws, state, stop))
                pinger = asyncio.create_task(self._pinger(ws))
                stopper = asyncio.create_task(stop.wait())
                resync = asyncio.create_task(self._resync_worker(stop, generation))
                audit = asyncio.create_task(self._audit_worker(stop, state))
                tasks = [reader, pinger, stopper, resync, audit]
                try:
                    done, _ = await asyncio.wait(
                        [reader, pinger, stopper, resync, audit],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    reason = await self._finish_reason(done, reader, pinger, stopper, resync, audit)
                    state.end_reason = reason
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                self.store.invalidate_all()
                self._emit_event("disconnected", None, reason, state.last_recv_ms)
                disconnected = True
                return state
        except asyncio.CancelledError:
            self.store.invalidate_all()
            if state is not None and not disconnected:
                state.end_reason = "stopped"
                self._emit_event("disconnected", None, "stopped", state.last_recv_ms)
            raise
        except Exception as exc:
            self.store.invalidate_all()
            log.warning("feed_connection_failed", extra={"error": f"{type(exc).__name__}: {exc}"})
            if state is not None and not disconnected:
                state.end_reason = f"error:{type(exc).__name__}"
                self._emit_event(
                    "disconnected", None, f"error:{type(exc).__name__}", state.last_recv_ms
                )
            return state
        finally:
            self.store.invalidate_all()

    def _subscription_message(self) -> dict[str, Any]:
        subscription: dict[str, Any] = {
            "type": "market",
            "assets_ids": self._tokens,
            "custom_feature_enabled": True,
        }
        if len(self._tokens) > INITIAL_DUMP_THRESHOLD:
            subscription["initial_dump"] = True
        return subscription

    async def _finish_reason(
        self,
        done: set[asyncio.Task[Any]],
        reader: asyncio.Task[str],
        pinger: asyncio.Task[Any],
        stopper: asyncio.Task[Any],
        resync: asyncio.Task[Any],
        audit: asyncio.Task[str],
    ) -> str:
        if stopper in done:
            return "stopped"
        if resync in done:
            if resync.cancelled():
                return "stopped"
            exc = resync.exception()
            if exc is not None:
                log.warning("feed_resync_failed", extra={"error": repr(exc)})
                return "resync_error"
            return "stopped"
        if audit in done:
            exc = audit.exception()
            if exc is not None:
                log.warning("feed_audit_failed", extra={"error": repr(exc)})
                return "audit_error"
            return audit.result()
        if reader in done:
            exc = reader.exception()
            if exc is not None:
                log.warning("feed_reader_failed", extra={"error": repr(exc)})
                return f"reader_error:{type(exc).__name__}"
            return reader.result()
        if pinger in done:
            exc = pinger.exception()
            if exc is not None:
                log.warning("feed_ping_failed", extra={"error": repr(exc)})
                return "ping_failed"
            return "ping_stopped"
        return "closed"

    async def _reader(self, ws: Any, state: _ConnectionState, stop: asyncio.Event) -> str:
        while not stop.is_set():
            remaining = self._settings.stale_feed_sec - (time.monotonic() - state.last_recv_mono)
            if remaining <= 0:
                return "stale"
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                return "stale"
            except ConnectionClosed as exc:
                return self._close_reason(exc)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("feed_recv_failed", extra={"error": repr(exc)})
                return f"recv_error:{type(exc).__name__}"
            state.last_recv_mono = time.monotonic()
            state.last_recv_ms = self._now_ms()
            self._handle_frame(raw, state)
        return "stopped"

    async def _pinger(self, ws: Any) -> str:
        while True:
            await asyncio.sleep(self._settings.ping_interval_sec)
            await ws.send("PING")

    async def _audit_worker(self, stop: asyncio.Event, state: _ConnectionState) -> str:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._audit_interval_sec)
                return "stopped"
            except TimeoutError:
                pass
            if state.generation != self._generation or stop.is_set():
                return "stopped"
            try:
                frozen = await self._audit_once(stop, state)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("feed_audit_error", extra={"error": repr(exc)})
                frozen = False
            if frozen:
                return "frozen"
        return "stopped"

    async def _audit_once(self, stop: asyncio.Event, state: _ConnectionState) -> bool:
        if state.generation != self._generation:
            return False
        now = time.monotonic()
        candidates: list[str] = []
        for token in self._tokens:
            book = self.store.books.get(token)
            if book is None or not book.synced:
                continue
            last = state.last_data_mono.get(token, state.last_recv_mono)
            if now - last >= self._audit_silence_sec:
                candidates.append(token)
        if not candidates:
            log.info(
                "feed_audit",
                extra={
                    "generation": state.generation,
                    "checked": 0,
                    "suspects": 0,
                    "frozen": 0,
                },
            )
            return False
        baselines = {
            token: state.last_data_mono.get(token, state.last_recv_mono) for token in candidates
        }
        try:
            payloads = await self._client.fetch_books(candidates)
        except Exception as exc:
            log.warning(
                "feed_audit_fetch_failed",
                extra={"tokens": len(candidates), "error": repr(exc)},
            )
            log.info(
                "feed_audit",
                extra={
                    "generation": state.generation,
                    "checked": len(candidates),
                    "suspects": 0,
                    "frozen": 0,
                    "fetch_failed": True,
                },
            )
            return False
        if state.generation != self._generation or stop.is_set():
            return False
        suspects: list[str] = []
        for token in candidates:
            payload = payloads.get(token)
            if payload is None:
                log.warning("feed_audit_token_missing", extra={"asset_id": token})
                continue
            book = self.store.books.get(token)
            if book is None or not book.synced:
                continue
            if payload.timestamp <= book.ts_ms:
                continue
            if _levels_match(book.bids, payload.bids) and _levels_match(book.asks, payload.asks):
                continue
            suspects.append(token)
            log.warning(
                "feed_audit_suspect",
                extra={"asset_id": token, **_describe_difference(book, payload)},
            )
        if not suspects:
            log.info(
                "feed_audit",
                extra={
                    "generation": state.generation,
                    "checked": len(candidates),
                    "suspects": 0,
                    "frozen": 0,
                },
            )
            return False
        await asyncio.sleep(self._audit_grace_sec)
        if state.generation != self._generation or stop.is_set():
            return False
        frozen = [
            token
            for token in suspects
            if state.last_data_mono.get(token, baselines[token]) <= baselines[token]
        ]
        log.info(
            "feed_audit",
            extra={
                "generation": state.generation,
                "checked": len(candidates),
                "suspects": len(suspects),
                "frozen": len(frozen),
            },
        )
        if frozen:
            log.warning("feed_frozen", extra={"asset_id": frozen[0], "tokens": frozen})
            return True
        return False

    def _close_reason(self, exc: ConnectionClosed) -> str:
        rcvd = exc.rcvd
        if rcvd is None:
            return "closed"
        if rcvd.reason:
            return f"closed:{rcvd.code}:{rcvd.reason}"
        return f"closed:{rcvd.code}"

    def _handle_frame(self, raw: str | bytes, state: _ConnectionState) -> None:
        if isinstance(raw, bytes):
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                log.warning("malformed_message", extra={"error": str(exc)})
                return
        else:
            text = raw
        if text.strip() == "PONG":
            return
        try:
            payload = json.loads(text)
        except (ValueError, TypeError) as exc:
            log.warning("malformed_message", extra={"error": str(exc)})
            return
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                log.warning("malformed_message", extra={"error": "item is not an object"})
                continue
            try:
                self._dispatch(item, state)
            except Exception as exc:
                log.warning(
                    "malformed_message",
                    extra={
                        "error": f"{type(exc).__name__}: {exc}",
                        "event_type": item.get("event_type"),
                    },
                )
                self._handle_invalid_item(item, state.generation)

    def _dispatch(self, msg: dict[str, Any], state: _ConnectionState) -> None:
        event_type = msg.get("event_type")
        if event_type == "book":
            self._handle_book(msg, state)
        elif event_type == "price_change":
            self._handle_price_change(msg, state)
        elif event_type == "last_trade_price":
            self._handle_trade(msg, state)
        elif event_type in ("tick_size_change", "market_resolved"):
            self._handle_event(msg, state, event_type)

    def _handle_book(self, msg: dict[str, Any], state: _ConnectionState) -> None:
        payload = BookPayload.model_validate(msg)
        book = self.store.books.get(payload.asset_id)
        if book is None:
            log.warning("unknown_asset", extra={"asset_id": payload.asset_id})
            return
        state.last_data_mono[payload.asset_id] = time.monotonic()
        book.apply_snapshot(
            [(level.price, level.size) for level in payload.bids],
            [(level.price, level.size) for level in payload.asks],
            payload.timestamp,
            payload.epoch,
            payload.seq,
        )
        self._delta_buffers[payload.asset_id].clear()
        state.got_book = True
        if book.crossed:
            book.invalidate()
            self._require_resync_ts(payload.asset_id, payload.timestamp)
            self._request_resync(payload.asset_id, "crossed", state.generation)
            return
        self._resync_required_ts.pop(payload.asset_id, None)
        self._resync_stale_count.pop(payload.asset_id, None)
        self._notify(book)

    def _handle_price_change(self, msg: dict[str, Any], state: _ConnectionState) -> None:
        raw_legs = msg.get("price_changes")
        if isinstance(raw_legs, list):
            known_legs = []
            for raw_leg in raw_legs:
                if isinstance(raw_leg, dict) and isinstance(raw_leg.get("asset_id"), str):
                    asset_id = raw_leg["asset_id"]
                    if asset_id not in self.store.books:
                        self._log_unknown_asset(asset_id)
                        continue
                known_legs.append(raw_leg)
            if not known_legs:
                return
            msg = {**msg, "price_changes": known_legs}
        payload = _PriceChange.model_validate(msg)
        touched: dict[str, _AssetUpdate] = {}
        for leg in payload.price_changes:
            book = self.store.books.get(leg.asset_id)
            if book is None:
                continue
            state.last_data_mono[leg.asset_id] = time.monotonic()
            update = touched.setdefault(leg.asset_id, _AssetUpdate())
            result = book.apply_delta(
                leg.side, leg.price, leg.size, payload.timestamp, leg.epoch, leg.seq
            )
            if result is DeltaResult.APPLIED:
                update.applied = True
                update.best_bid = leg.best_bid
                update.best_ask = leg.best_ask
            elif result in (DeltaResult.GAP, DeltaResult.UNSYNCED):
                update.bad = True
                if result is DeltaResult.GAP:
                    self._require_resync_ts(leg.asset_id, payload.timestamp)
                buffer = self._delta_buffers[leg.asset_id]
                buffer.append(
                    _DeltaLeg(
                        leg.side,
                        leg.price,
                        leg.size,
                        payload.timestamp,
                        leg.epoch,
                        leg.seq,
                    )
                )
                self._request_resync(leg.asset_id, result.value, state.generation)
        for asset_id, update in touched.items():
            if update.bad or not update.applied:
                continue
            book = self.store.books[asset_id]
            crossed = book.crossed
            mismatch = (
                update.best_bid is not None
                and update.best_ask is not None
                and not book.matches_top(update.best_bid, update.best_ask)
            )
            if crossed or mismatch:
                book.invalidate()
                self._require_resync_ts(asset_id, payload.timestamp)
                self._request_resync(
                    asset_id, "crossed" if crossed else "mismatch", state.generation
                )
                continue
            self._notify(book)

    def _handle_trade(self, msg: dict[str, Any], state: _ConnectionState) -> None:
        payload = _Trade.model_validate(msg)
        if self.on_trade is None:
            return
        trade = TradeEvent(
            asset_id=payload.asset_id,
            price=payload.price,
            size=payload.size,
            side=payload.side,
            fee_rate_bps=payload.fee_rate_bps,
            transaction_hash=payload.transaction_hash or None,
            exchange_ts_ms=payload.timestamp,
            ts_ms=state.last_recv_ms,
        )
        try:
            self.on_trade(trade)
        except Exception:
            log.exception("trade_callback_failed", extra={"asset_id": payload.asset_id})

    def _handle_event(self, msg: dict[str, Any], state: _ConnectionState, event_type: str) -> None:
        asset_id: Any
        detail: Any
        if event_type == "tick_size_change":
            asset_id = msg.get("asset_id")
            raw_tick = msg.get("new_tick_size")
            detail = None if raw_tick is None else str(raw_tick)
        else:
            asset_id = msg.get("winning_asset_id")
            if not isinstance(asset_id, str):
                assets = msg.get("assets_ids")
                if isinstance(assets, list) and assets:
                    asset_id = assets[0]
            detail = msg.get("winning_outcome")
        self._emit_event(
            event_type,
            asset_id if isinstance(asset_id, str) else None,
            detail if isinstance(detail, str) else None,
            state.last_recv_ms,
        )

    def _handle_invalid_item(self, item: dict[str, Any], generation: int) -> None:
        event_type = item.get("event_type")
        if event_type == "book":
            asset_id = item.get("asset_id")
            if isinstance(asset_id, str):
                self._invalidate_and_request_resync(asset_id, "bad_book", generation)
        elif event_type == "price_change":
            legs = item.get("price_changes")
            if not isinstance(legs, list):
                return
            seen: set[str] = set()
            for leg in legs:
                if not isinstance(leg, dict):
                    continue
                asset_id = leg.get("asset_id")
                if isinstance(asset_id, str) and asset_id not in seen:
                    seen.add(asset_id)
                    self._invalidate_and_request_resync(asset_id, "bad_leg", generation)

    def _invalidate_and_request_resync(self, asset_id: str, reason: str, generation: int) -> None:
        book = self.store.books.get(asset_id)
        if book is None:
            return
        book.invalidate()
        self._request_resync(asset_id, reason, generation)

    def _require_resync_ts(self, asset_id: str, ts_ms: int) -> None:
        current = self._resync_required_ts.get(asset_id)
        if current is None or ts_ms > current:
            self._resync_required_ts[asset_id] = ts_ms

    def _request_resync(self, asset_id: str, reason: str, generation: int) -> None:
        if generation != self._generation:
            return
        if asset_id in self._resync_inflight or asset_id in self._pending_resync:
            return
        now = time.monotonic()
        last = self._resync_last_attempt.get(asset_id)
        if last is not None and now - last >= RESYNC_GOOD_HOLD_SEC:
            self._resync_step[asset_id] = 0
        self._pending_resync[asset_id] = reason
        self._resync_due[asset_id] = max(now, self._resync_next.get(asset_id, 0.0))
        self._emit_event("resync_requested", asset_id, reason, self._now_ms())
        self._resync_wake.set()

    async def _resync_worker(self, stop: asyncio.Event, generation: int) -> None:
        while not stop.is_set():
            self._resync_wake.clear()
            now = time.monotonic()
            due = [
                token
                for token in self._pending_resync
                if token not in self._resync_inflight and self._resync_due.get(token, 0.0) <= now
            ]
            if due:
                await self._run_resync_batch(due, generation)
                continue
            deadlines = [
                self._resync_due.get(token, 0.0)
                for token in self._pending_resync
                if token not in self._resync_inflight
            ]
            timeout = None if not deadlines else max(0.0, min(deadlines) - now)
            try:
                if timeout is None:
                    await self._resync_wake.wait()
                else:
                    await asyncio.wait_for(self._resync_wake.wait(), timeout=timeout)
            except TimeoutError:
                pass

    async def _run_resync_batch(self, due: list[str], generation: int) -> None:
        batch = {token: self._pending_resync.pop(token) for token in due}
        for token in due:
            self._resync_due.pop(token, None)
            self._resync_inflight.add(token)
        try:
            try:
                payloads = await self._client.fetch_books(due)
            except Exception as exc:
                log.warning(
                    "resync_fetch_failed",
                    extra={"tokens": len(due), "error": repr(exc)},
                )
                if generation != self._generation:
                    return
                now = time.monotonic()
                for token, reason in batch.items():
                    self._schedule_retry(token, reason, now, emit=False)
                return
            if generation != self._generation:
                return
            now = time.monotonic()
            for token, reason in batch.items():
                try:
                    self._resync_inflight.discard(token)
                    payload = payloads.get(token)
                    if payload is None:
                        log.warning("resync_token_missing", extra={"asset_id": token})
                        self._schedule_retry(token, reason, now, emit=False)
                        continue
                    outcome = self._apply_rest_snapshot(token, payload)
                    if outcome == "ok":
                        self._record_attempt(token, now)
                        self._emit_event("resynced", token, reason, self._now_ms())
                    else:
                        log.warning(
                            "resync_bad_book",
                            extra={"asset_id": token, "reason": outcome},
                        )
                        self._schedule_retry(token, outcome, now, emit=True)
                except Exception as exc:
                    log.warning(
                        "resync_token_failed",
                        extra={"asset_id": token, "error": repr(exc)},
                    )
                    book = self.store.books.get(token)
                    if book is not None:
                        book.invalidate()
                    self._schedule_retry(token, "error", now, emit=True)
        finally:
            if generation == self._generation:
                self._resync_inflight.difference_update(due)

    def _apply_rest_snapshot(self, token: str, payload: BookPayload) -> str:
        book = self.store.books.get(token)
        if book is None:
            return "unsynced"
        required = self._resync_required_ts.get(token)
        if required is not None and payload.timestamp < required:
            stale_count = self._resync_stale_count.get(token, 0) + 1
            self._resync_stale_count[token] = stale_count
            if stale_count < STALE_REST_LIMIT:
                log.warning(
                    "resync_stale_rest",
                    extra={
                        "asset_id": token,
                        "rest_ts_ms": payload.timestamp,
                        "required_ts_ms": required,
                        "stale_count": stale_count,
                    },
                )
                return "stale"
            log.warning(
                "resync_stale_rest_accepted",
                extra={
                    "asset_id": token,
                    "rest_ts_ms": payload.timestamp,
                    "required_ts_ms": required,
                    "stale_count": stale_count,
                },
            )
        applied = False
        if not book.synced or payload.timestamp > book.ts_ms:
            book.apply_snapshot(
                [(level.price, level.size) for level in payload.bids],
                [(level.price, level.size) for level in payload.asks],
                payload.timestamp,
            )
            applied = True
        if applied:
            outcome = self._replay_buffer(token, book)
            if outcome != "ok":
                return outcome
        if not book.synced:
            return "unsynced"
        if book.crossed:
            book.invalidate()
            self._require_resync_ts(token, payload.timestamp)
            return "crossed"
        self._delta_buffers[token].clear()
        self._resync_required_ts.pop(token, None)
        self._resync_stale_count.pop(token, None)
        if applied:
            self._notify(book)
        return "ok"

    def _replay_buffer(self, token: str, book: OrderBook) -> str:
        for leg in list(self._delta_buffers[token]):
            try:
                result = book.apply_delta(
                    leg.side, leg.price, leg.size, leg.ts_ms, leg.epoch, leg.seq
                )
            except ValueError:
                log.warning("bad_buffered_leg", extra={"asset_id": token})
                continue
            if result is DeltaResult.GAP:
                book.invalidate()
                return "gap"
            if result is DeltaResult.UNSYNCED:
                return "unsynced"
        return "ok"

    def _schedule_retry(self, token: str, reason: str, now: float, *, emit: bool) -> None:
        self._resync_inflight.discard(token)
        self._record_attempt(token, now)
        self._pending_resync[token] = reason
        self._resync_due[token] = self._resync_next[token]
        if emit:
            self._emit_event("resync_requested", token, reason, self._now_ms())
        self._resync_wake.set()

    def _record_attempt(self, token: str, now: float) -> None:
        step = self._resync_step.get(token, 0)
        delay = min(RESYNC_COOLDOWN_MAX_SEC, RESYNC_COOLDOWN_SEC * (2**step))
        self._resync_next[token] = now + delay
        self._resync_step[token] = min(step + 1, RESYNC_MAX_STEP)
        self._resync_last_attempt[token] = now

    def _prepare_connection(self) -> None:
        self.store.invalidate_all()
        for buffer in self._delta_buffers.values():
            buffer.clear()
        self._pending_resync.clear()
        self._resync_due.clear()
        self._resync_inflight.clear()
        self._resync_step.clear()
        self._resync_next.clear()
        self._resync_last_attempt.clear()
        self._resync_required_ts.clear()
        self._resync_stale_count.clear()
        self._unknown_asset_logged.clear()
        self._resync_wake = asyncio.Event()

    def _log_unknown_asset(self, asset_id: str) -> None:
        if asset_id in self._unknown_asset_logged:
            return
        self._unknown_asset_logged.add(asset_id)
        log.warning("unknown_asset", extra={"asset_id": asset_id})

    def _notify(self, book: OrderBook) -> None:
        try:
            self.store.notify(book)
        except Exception:
            log.exception("book_listener_failed", extra={"asset_id": book.asset_id})

    def _emit_event(
        self,
        event: str,
        asset_id: str | None,
        detail: str | None,
        ts_ms: int,
    ) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(FeedEvent(event, asset_id, detail, ts_ms))
        except Exception:
            log.exception("event_callback_failed", extra={"event": event})

    def _now_ms(self) -> int:
        return int(time.time() * 1000)


def _is_close_code(reason: str | None, code: int) -> bool:
    if reason is None:
        return False
    prefix = f"closed:{code}"
    return reason == prefix or reason.startswith(f"{prefix}:")


def _levels_match(local: dict[float, float], remote: Sequence[Level]) -> bool:
    local_levels = sorted(
        ((price, size) for price, size in local.items() if size > 0),
        key=lambda level: level[0],
    )
    remote_levels = sorted(
        ((level.price, level.size) for level in remote if level.size > 0),
        key=lambda level: level[0],
    )
    if len(local_levels) != len(remote_levels):
        return False
    return all(
        abs(local_price - remote_price) <= AUDIT_LEVEL_TOLERANCE
        and abs(local_size - remote_size) <= AUDIT_LEVEL_TOLERANCE
        for (local_price, local_size), (remote_price, remote_size) in zip(
            local_levels, remote_levels, strict=True
        )
    )


def _describe_difference(book: OrderBook, payload: BookPayload) -> dict[str, Any]:
    local_bids, local_asks = book.top(3)
    rest_bids = sorted(
        ((level.price, level.size) for level in payload.bids if level.size > 0),
        reverse=True,
    )[:3]
    rest_asks = sorted((level.price, level.size) for level in payload.asks if level.size > 0)[:3]
    return {
        "book_ts_ms": book.ts_ms,
        "rest_ts_ms": payload.timestamp,
        "local_levels": [len(book.bids), len(book.asks)],
        "rest_levels": [
            sum(1 for level in payload.bids if level.size > 0),
            sum(1 for level in payload.asks if level.size > 0),
        ],
        "local_top": [local_bids, local_asks],
        "rest_top": [rest_bids, rest_asks],
    }
