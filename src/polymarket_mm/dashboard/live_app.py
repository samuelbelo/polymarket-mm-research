"""Live read-only dashboard app: SSE stream, full state and history endpoints.

One LiveTailer per app runs on a single worker thread, so its SQLite connection is
only touched there. REST history routes open their own short-lived read-only
connection per request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import sqlite3
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.middleware.trustedhost import TrustedHostMiddleware

from polymarket_mm.dashboard.app import LOCAL_HOSTS, _IPLiteralHostMiddleware
from polymarket_mm.dashboard.live import LiveTailer, connect_live, fair_history, spot_history

log = logging.getLogger(__name__)

_INDEX = Path(__file__).parent / "static" / "live.html"
_NONCE_MARK = "__NONCE__"
LOG_POLL_SEC = 0.5
PING_INTERVAL_SEC = 1.0
SUBSCRIBER_QUEUE_MAX = 64
MAX_MINUTES = 1440
DEFAULT_MINUTES = 15
DEFAULT_MAX_POINTS = 2_000
MIN_MAX_POINTS = 100
MAX_MAX_POINTS = 5_000
DEFAULT_CAPITAL = 200.0
MIN_CAPITAL = 1.0
MAX_CAPITAL = 1_000_000.0
MONEY_PROGRESS_MIN_INTERVAL_SEC = 0.5
_UNSET = object()

LIVE_CSP_TEMPLATE = (
    "default-src 'none'; "
    "script-src 'nonce-{nonce}' https://cdn.jsdelivr.net 'wasm-unsafe-eval'; "
    "style-src 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src data: blob:; "
    "connect-src 'self' https://cdn.jsdelivr.net; "
    "worker-src blob:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def live_csp(nonce: str) -> str:
    """Content-Security-Policy for the live page with Perspective from the CDN."""
    return LIVE_CSP_TEMPLATE.format(nonce=nonce)


def format_sse(event: str, payload: Any) -> str:
    """Format one SSE message with compact single line JSON."""
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return f"event: {event}\ndata: {data}\n\n"


def money_unavailable() -> dict[str, Any]:
    return {
        "status": "error",
        "error": "money engine unavailable",
        "computed_ms": None,
        "pnl_rows": [],
    }


class MoneyBroadcaster:
    """Thread-to-loop bridge for Money updates with full/light and throttled emission."""

    def __init__(
        self,
        hub: LiveHub,
        clock: Callable[[], int],
        *,
        progress_interval: float = MONEY_PROGRESS_MIN_INTERVAL_SEC,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.hub = hub
        self.clock = clock
        self.progress_interval = progress_interval
        self.monotonic = monotonic or time.monotonic
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_computed: Any = _UNSET
        self._last_sent_at = float("-inf")
        self._pending: dict[str, Any] | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._closed = False

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._cancel_timer()
        self._loop = loop
        self._closed = False
        self._last_computed = _UNSET
        self._last_sent_at = float("-inf")
        self._pending = None

    def publish_from_thread(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or self._closed:
            return
        try:
            loop.call_soon_threadsafe(self.publish, payload)
        except RuntimeError:
            pass

    @staticmethod
    def _light(payload: dict[str, Any]) -> dict[str, Any]:
        light = dict(payload)
        light["pnl_rows"] = None
        return light

    def publish(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        computed_ms = payload.get("computed_ms")
        if computed_ms != self._last_computed:
            self._cancel_timer()
            self._pending = None
            self._last_computed = computed_ms
            self._last_sent_at = self.monotonic()
            self.hub.broadcast("money", dict(payload))
            return
        now = self.monotonic()
        if now - self._last_sent_at >= self.progress_interval:
            self._cancel_timer()
            self._pending = None
            self._last_sent_at = now
            self.hub.broadcast("money", self._light(payload))
            return
        self._pending = payload
        if self._timer is None:
            loop = self._loop
            if loop is None:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                else:
                    self._loop = loop
            if loop is not None:
                delay = max(0.0, self.progress_interval - (now - self._last_sent_at))
                self._timer = loop.call_later(delay, self._flush)

    def _flush(self) -> None:
        self._timer = None
        if self._closed:
            self._pending = None
            return
        payload = self._pending
        self._pending = None
        if payload is None:
            return
        if payload.get("computed_ms") != self._last_computed:
            self.publish(payload)
            return
        self._last_sent_at = self.monotonic()
        self.hub.broadcast("money", self._light(payload))

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def close(self) -> None:
        self._closed = True
        self._cancel_timer()
        self._pending = None


class LiveSubscriber:
    __slots__ = ("queue", "closed")

    def __init__(self, maxsize: int = SUBSCRIBER_QUEUE_MAX) -> None:
        self.queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue(maxsize=maxsize)
        self.closed = False


class LiveHub:
    """Fan out events to SSE subscribers without ever blocking the poller."""

    def __init__(self) -> None:
        self.subscribers: set[LiveSubscriber] = set()
        self.task: asyncio.Task[None] | None = None

    def add(self) -> LiveSubscriber:
        subscriber = LiveSubscriber()
        self.subscribers.add(subscriber)
        return subscriber

    def remove(self, subscriber: LiveSubscriber) -> None:
        subscriber.closed = True
        self.subscribers.discard(subscriber)

    def broadcast(self, event: str, payload: Any) -> None:
        for subscriber in list(self.subscribers):
            if subscriber.closed:
                self.subscribers.discard(subscriber)
                continue
            try:
                subscriber.queue.put_nowait((event, payload))
            except asyncio.QueueFull:
                self._drop(subscriber)

    def _drop(self, subscriber: LiveSubscriber) -> None:
        self.remove(subscriber)
        queue = subscriber.queue
        while not queue.empty():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        try:
            queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    def close_all(self) -> None:
        for subscriber in list(self.subscribers):
            self._drop(subscriber)


async def _poller_loop(
    hub: LiveHub,
    tailer: LiveTailer,
    executor: ThreadPoolExecutor,
    shutdown: asyncio.Event,
    poll_sec: float,
    money_snapshot: Callable[[], dict[str, Any]] | None = None,
) -> None:
    loop = asyncio.get_running_loop()
    last_log = 0.0
    interval = max(0.001, poll_sec)
    try:
        while not shutdown.is_set():
            try:
                batch = await loop.run_in_executor(executor, tailer.poll)
                live_money_payload = await loop.run_in_executor(executor, tailer.poll_live_money)
                resync = await loop.run_in_executor(executor, tailer.poll_resync)
                resync_hello = None
                if resync:
                    resync_hello = await loop.run_in_executor(executor, tailer.snapshot)
                    if money_snapshot is not None:
                        resync_hello["money"] = money_snapshot()
            except RuntimeError:
                break
            if not shutdown.is_set():
                if resync_hello is not None:
                    hub.broadcast("hello", resync_hello)
                if batch is not None:
                    hub.broadcast("batch", batch)
                if live_money_payload is not None:
                    hub.broadcast("live_money", live_money_payload)
            now_mono = time.monotonic()
            if now_mono - last_log >= LOG_POLL_SEC:
                try:
                    lines = await loop.run_in_executor(executor, tailer.poll_log)
                except RuntimeError:
                    break
                if lines and not shutdown.is_set():
                    hub.broadcast("log", {"lines": lines})
                last_log = now_mono
            try:
                await asyncio.wait_for(shutdown.wait(), timeout=interval)
            except TimeoutError:
                pass
    finally:
        hub.task = None


async def _stream_events(
    hub: LiveHub,
    tailer: LiveTailer,
    executor: ThreadPoolExecutor,
    clock: Callable[[], int],
    shutdown: asyncio.Event,
    *,
    ping_sec: float = PING_INTERVAL_SEC,
    monotonic: Callable[[], float] | None = None,
    ensure_poller: Callable[[], None] | None = None,
    money_snapshot: Callable[[], dict[str, Any]] | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    monotonic_fn = monotonic or time.monotonic
    subscriber = hub.add()
    try:
        hello = await loop.run_in_executor(executor, tailer.snapshot)
        if shutdown.is_set():
            return
        if money_snapshot is not None:
            hello["money"] = money_snapshot()
        if ensure_poller is not None:
            ensure_poller()
        yield format_sse("hello", hello)
        last_sent = monotonic_fn()
        while not shutdown.is_set():
            if subscriber.closed and subscriber.queue.empty():
                break
            if is_disconnected is not None and await is_disconnected():
                break
            try:
                item = subscriber.queue.get_nowait()
            except asyncio.QueueEmpty:
                timeout = ping_sec - (monotonic_fn() - last_sent)
                if timeout <= 0:
                    if subscriber.closed and subscriber.queue.empty():
                        break
                    yield format_sse("ping", {"server_ms": int(clock())})
                    last_sent = monotonic_fn()
                    continue
                try:
                    item = await asyncio.wait_for(subscriber.queue.get(), timeout=timeout)
                except TimeoutError:
                    if shutdown.is_set():
                        break
                    if subscriber.closed and subscriber.queue.empty():
                        break
                    if is_disconnected is not None and await is_disconnected():
                        break
                    yield format_sse("ping", {"server_ms": int(clock())})
                    last_sent = monotonic_fn()
                    continue
            if item is None:
                break
            event, payload = item
            if shutdown.is_set():
                break
            yield format_sse(event, payload)
            last_sent = monotonic_fn()
    finally:
        hub.remove(subscriber)


def create_live_app(
    db_path: str | Path,
    log_path: str | Path | None = None,
    now_ms: Callable[[], int] | int | None = None,
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
    allow_ip_literals: bool = False,
    poll_sec: float = 0.05,
    capital: float = DEFAULT_CAPITAL,
    money_workers: int = 2,
    money_interval_sec: float = 600.0,
    live_money_factory: Callable[..., Any] | None = None,
    money_engine_factory: Callable[..., Any] | None = None,
) -> FastAPI:
    """Build the live dashboard app over the oracle recorder database."""
    if now_ms is None:

        def clock() -> int:
            return int(time.time() * 1000)
    elif callable(now_ms):
        clock = now_ms
    else:
        fixed_ms = int(now_ms)

        def clock() -> int:
            return fixed_ms

    db_file = Path(db_path)
    live_money_cls: Any = None
    money_engine_cls: Any = None
    if live_money_factory is None or money_engine_factory is None:
        try:
            from polymarket_mm.dashboard.money import LiveMoney, MoneyEngine
        except Exception:
            LiveMoney = None
            MoneyEngine = None
        if live_money_factory is None:
            live_money_cls = LiveMoney
        if money_engine_factory is None:
            money_engine_cls = MoneyEngine

    live_money_obj: Any = None
    if live_money_factory is not None:
        live_money_obj = live_money_factory(capital=capital)
    elif live_money_cls is not None:
        try:
            live_money_obj = live_money_cls(capital=capital)
        except Exception:
            log.exception("live_money_init_failed")

    money_engine: Any = None
    if money_engine_factory is not None:
        money_engine = money_engine_factory(
            db_path=db_file,
            capital=capital,
            workers=money_workers,
            min_interval_sec=money_interval_sec,
            now_ms=clock,
        )
    elif money_engine_cls is not None:
        try:
            money_engine = money_engine_cls(
                db_file,
                capital=capital,
                workers=money_workers,
                min_interval_sec=money_interval_sec,
                now_ms=clock,
            )
        except Exception:
            log.exception("money_engine_init_failed")
            money_engine = None

    log_file = None if log_path is None else Path(log_path)
    tailer = LiveTailer(db_file, log_file, now_ms=clock, live_money=live_money_obj)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oracle-live")
    hub = LiveHub()
    broadcaster = MoneyBroadcaster(hub, clock)
    shutdown_holder: dict[str, Any] = {"loop": None, "event": None}

    def get_shutdown() -> asyncio.Event:
        loop = asyncio.get_running_loop()
        if shutdown_holder["event"] is None or shutdown_holder["loop"] is not loop:
            shutdown_holder["event"] = asyncio.Event()
            shutdown_holder["loop"] = loop
        return shutdown_holder["event"]

    def money_snapshot() -> dict[str, Any]:
        if money_engine is None:
            return money_unavailable()
        try:
            return money_engine.snapshot()
        except Exception:
            log.exception("money_snapshot_failed")
            return money_unavailable()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal executor
        loop = asyncio.get_running_loop()
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oracle-live")
            app.state.live_executor = executor
        shutdown = asyncio.Event()
        shutdown_holder["event"] = shutdown
        shutdown_holder["loop"] = loop
        broadcaster.bind_loop(loop)
        if money_engine is not None:
            try:
                money_engine.start(on_update=broadcaster.publish_from_thread)
            except Exception:
                log.exception("money_engine_start_failed")
        ensure_poller()
        try:
            yield
        finally:
            shutdown.set()
            hub.close_all()
            task = hub.task
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                hub.task = None
            broadcaster.close()
            if money_engine is not None:
                try:
                    money_engine.stop()
                except Exception:
                    log.exception("money_engine_stop_failed")
            try:
                await loop.run_in_executor(executor, tailer.close)
            except RuntimeError:
                pass
            if executor is not None:
                executor.shutdown(wait=True)
                executor = None
                app.state.live_executor = None

    app = FastAPI(
        title="polymarket-mm oracle live",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    if allow_ip_literals:
        app.add_middleware(_IPLiteralHostMiddleware, allowed_hosts=list(allowed_hosts))
    else:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @contextmanager
    def database() -> Any:
        """Yield a read-only connection, or None while the database does not exist."""
        try:
            if not db_file.is_file() or db_file.stat().st_size == 0:
                yield None
                return
        except OSError:
            yield None
            return
        conn = connect_live(db_file)
        try:
            yield conn
        finally:
            conn.close()

    @app.exception_handler(sqlite3.Error)
    async def database_error(_: Request, exc: sqlite3.Error) -> JSONResponse:
        log.error("live_dashboard_database_error", extra={"error": str(exc)})
        return JSONResponse({"detail": "database unavailable"}, status_code=503)

    def ensure_poller() -> None:
        shutdown = get_shutdown()
        if shutdown.is_set():
            return
        task = hub.task
        if task is None or task.done():
            hub.task = asyncio.create_task(
                _poller_loop(
                    hub,
                    tailer,
                    executor,
                    shutdown,
                    poll_sec,
                    money_snapshot=money_snapshot,
                )
            )

    @app.get("/", response_class=HTMLResponse)
    def index() -> Response:
        nonce = secrets.token_urlsafe(16)
        try:
            page = _INDEX.read_text(encoding="utf-8")
        except OSError:
            return PlainTextResponse("live dashboard not available", status_code=503)
        html = page.replace(_NONCE_MARK, nonce)
        headers = {
            "Content-Security-Policy": live_csp(nonce),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        }
        return HTMLResponse(html, headers=headers)

    @app.get("/api/live/state")
    async def live_state() -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        snapshot = await loop.run_in_executor(executor, tailer.snapshot)
        snapshot["money"] = money_snapshot()
        return snapshot

    @app.get("/api/live/money")
    def live_money_state() -> dict[str, Any]:
        return money_snapshot()

    @app.post("/api/live/capital")
    async def set_live_capital(request: Request) -> dict[str, Any]:
        origin = request.headers.get("origin")
        if origin is not None:
            parsed = urlsplit(origin)
            host = request.headers.get("host", "").strip().lower()
            scheme = request.url.scheme.lower()
            if (
                not parsed.scheme
                or not parsed.netloc
                or not host
                or parsed.scheme.lower() != scheme
                or parsed.netloc.lower() != host
            ):
                raise HTTPException(status_code=403, detail="origin not allowed")
        content_type = request.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            raise HTTPException(status_code=422, detail="Content-Type must be application/json")
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(status_code=422, detail="invalid JSON body") from None
        if not isinstance(body, dict) or "capital" not in body:
            raise HTTPException(status_code=422, detail="capital is required")
        raw_capital = body["capital"]
        if isinstance(raw_capital, bool) or not isinstance(raw_capital, (int, float)):
            raise HTTPException(status_code=422, detail="capital must be a number")
        value = float(raw_capital)
        if not math.isfinite(value) or value < MIN_CAPITAL or value > MAX_CAPITAL:
            raise HTTPException(status_code=422, detail="capital out of range")
        if money_engine is not None:
            money_engine.set_capital(value)
        tailer.set_capital(value)
        return {"capital": value}

    @app.get("/api/live/fair")
    def live_fair(
        condition_id: Annotated[str, Query(min_length=1)],
        minutes: Annotated[float, Query(gt=0, le=MAX_MINUTES)] = DEFAULT_MINUTES,
        max_points: Annotated[
            int, Query(ge=MIN_MAX_POINTS, le=MAX_MAX_POINTS)
        ] = DEFAULT_MAX_POINTS,
    ) -> dict[str, Any]:
        since_ms = int(clock()) - int(minutes * 60_000)
        with database() as conn:
            if conn is None:
                raise HTTPException(status_code=404, detail="market not found")
            row = conn.execute(
                "SELECT 1 FROM oracle_markets WHERE condition_id = ? LIMIT 1",
                (condition_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="market not found")
            points = fair_history(conn, condition_id, since_ms, max_points)
        return {"condition_id": condition_id, "points": points}

    @app.get("/api/live/spot")
    def live_spot(
        symbol: Annotated[str, Query(min_length=1)],
        minutes: Annotated[float, Query(gt=0, le=MAX_MINUTES)] = DEFAULT_MINUTES,
        max_points: Annotated[
            int, Query(ge=MIN_MAX_POINTS, le=MAX_MAX_POINTS)
        ] = DEFAULT_MAX_POINTS,
    ) -> dict[str, Any]:
        since_ms = int(clock()) - int(minutes * 60_000)
        with database() as conn:
            if conn is None:
                points: list[list[Any]] = []
            else:
                points = spot_history(conn, symbol.strip().upper(), since_ms, max_points)
        return {"symbol": symbol, "points": points}

    @app.get("/api/live/stream")
    async def live_stream(request: Request) -> StreamingResponse:
        shutdown = get_shutdown()
        generator = _stream_events(
            hub,
            tailer,
            executor,
            clock,
            shutdown,
            ensure_poller=ensure_poller,
            money_snapshot=money_snapshot,
            is_disconnected=request.is_disconnected,
        )
        headers = {
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        }
        return StreamingResponse(generator, media_type="text/event-stream", headers=headers)

    app.state.live_tailer = tailer
    app.state.live_hub = hub
    app.state.live_executor = executor
    app.state.live_clock = clock
    app.state.live_money = live_money_obj
    app.state.money_engine = money_engine
    app.state.money_broadcaster = broadcaster
    app.state.money_snapshot = money_snapshot
    app.state.live_shutdown = get_shutdown
    return app
