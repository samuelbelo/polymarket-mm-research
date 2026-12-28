"""Local read-only dashboard: a JSON API over the SQLite file plus one static page.

Every request opens its own read-only connection, so a recorder running in parallel
is never blocked and nothing here can write.
"""

import logging
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware, parse_host_header
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from polymarket_mm.config import Settings
from polymarket_mm.dashboard import queries
from polymarket_mm.dashboard.series import SERIES_TTL_SEC, SeriesCache
from polymarket_mm.storage.db import connect_readonly

log = logging.getLogger(__name__)

MAX_HOURS = 24 * 30
DEFAULT_MAX_POINTS = 1_500
_INDEX = Path(__file__).parent / "static" / "index.html"
_NONCE_MARK = "__NONCE__"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "[::1]")
WILDCARD_HOSTS = ("0.0.0.0", "::")
REPORT_TTL_SEC = 60.0


def host_policy(host: str) -> tuple[tuple[str, ...], bool]:
    """Allowed Host names for a bind address and whether any IP literal is allowed."""
    value = host.strip()
    if not value:
        raise ValueError("host cannot be empty")
    bare = value[1:-1] if value.startswith("[") and value.endswith("]") else value
    bare = bare.lower()
    if bare in WILDCARD_HOSTS:
        return LOCAL_HOSTS, True
    if bare in ("127.0.0.1", "localhost", "::1"):
        return LOCAL_HOSTS, False
    allowed = list(LOCAL_HOSTS)
    names = [bare]
    if ":" in bare:
        names.append(f"[{bare}]")
    for name in names:
        if name not in allowed:
            allowed.append(name)
    return tuple(allowed), False


class _IPLiteralHostMiddleware:
    """Allow the local names and any IP literal Host header, never a domain name."""

    def __init__(self, app: ASGIApp, allowed_hosts: Sequence[str]) -> None:
        self.app = app
        self.allowed_hosts = {host.lower() for host in allowed_hosts}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        parsed = parse_host_header(Headers(scope=scope).get("host"))
        allowed = False
        if parsed is not None:
            host = parsed.host.lower()
            bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
            if host in self.allowed_hosts:
                allowed = True
            else:
                try:
                    ip_address(bare)
                    allowed = True
                except ValueError:
                    allowed = False
        if allowed:
            await self.app(scope, receive, send)
            return
        response = PlainTextResponse("Invalid host header", status_code=400)
        await response(scope, receive, send)


Hours = Annotated[float, Query(gt=0, le=MAX_HOURS, description="How far back to look.")]


def _csp(nonce: str) -> str:
    return (
        "default-src 'none'; "
        # Both script tags carry the nonce, so no host is allowed wholesale.
        f"script-src 'nonce-{nonce}'; "
        # ECharts positions its tooltip with inline styles.
        "style-src 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )


def create_app(
    settings: Settings,
    now_ms: Callable[[], int] | None = None,
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
    report_ttl_sec: float = REPORT_TTL_SEC,
    series_ttl_sec: float = SERIES_TTL_SEC,
    allow_ip_literals: bool = False,
) -> FastAPI:
    """Build the app. now_ms is injectable so tests can pin the clock.

    allowed_hosts is checked against the Host header, so a web page that points its
    own domain at 127.0.0.1 (DNS rebinding) cannot read the API.
    allow_ip_literals is for wildcard binds, where any IP address literal is fine
    but a domain name could still be a rebinding host.
    """
    clock = now_ms or (lambda: int(time.time() * 1000))
    reports = queries.ReportCache(report_ttl_sec)
    series_cache = SeriesCache(series_ttl_sec)
    app = FastAPI(title="polymarket-mm dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    if allow_ip_literals:
        app.add_middleware(_IPLiteralHostMiddleware, allowed_hosts=list(allowed_hosts))
    else:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @contextmanager
    def database() -> Iterator[sqlite3.Connection | None]:
        """Yield a read-only connection, or None while the database does not exist."""
        db_file = Path(settings.db_path)
        if not db_file.is_file() or db_file.stat().st_size == 0:
            yield None
            return
        conn = connect_readonly(settings.db_path)
        try:
            yield conn
        finally:
            conn.close()

    @app.exception_handler(sqlite3.Error)
    async def database_error(_: Request, exc: sqlite3.Error) -> JSONResponse:
        log.error("dashboard_database_error", extra={"error": str(exc)})
        return JSONResponse({"detail": "database unavailable"}, status_code=503)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        nonce = secrets.token_urlsafe(16)
        html = _INDEX.read_text(encoding="utf-8").replace(_NONCE_MARK, nonce)
        headers = {
            "Content-Security-Policy": _csp(nonce),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        }
        return HTMLResponse(html, headers=headers)

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        with database() as conn:
            return queries.overview(conn, settings, clock())

    @app.get("/api/markets")
    def markets(
        include_wide: Annotated[bool, Query(description="Lift the Top N filters.")] = False,
        min_vol: Annotated[float | None, Query(ge=0, description="Minimum 24h volume.")] = None,
        max_spread_mult: Annotated[
            float | None, Query(gt=0, description="Spread cap as a multiple of the band.")
        ] = None,
        capital: Annotated[float | None, Query(gt=0, description="Simulated capital.")] = None,
        hours: Hours = 24,
    ) -> dict[str, Any]:
        query = queries.MarketQuery(
            include_wide=include_wide,
            min_vol=settings.min_volume_24h_usd if min_vol is None else min_vol,
            max_spread_mult=(
                settings.max_spread_multiple if max_spread_mult is None else max_spread_mult
            ),
            capital=settings.capital_usd if capital is None else capital,
            hours=hours,
        )
        with database() as conn:
            return queries.markets(conn, settings, query, clock(), reports)

    @app.get("/api/markets/{market_id}/series")
    def series(
        market_id: str,
        hours: Hours = 24,
        max_points: Annotated[int, Query(ge=100, le=5_000)] = DEFAULT_MAX_POINTS,
    ) -> dict[str, Any]:
        with database() as conn:
            market = None if conn is None else queries.find_market(conn, market_id)
            if conn is None or market is None:
                raise HTTPException(status_code=404, detail="market not found")
            return series_cache.get(conn, settings, market, hours, max_points, clock())

    return app
