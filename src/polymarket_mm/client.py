"""Read-only HTTP client for the public Gamma and CLOB endpoints."""

import asyncio
import logging
import math
import random
from collections.abc import Iterable, Sequence
from types import TracebackType
from typing import Any, Self, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from polymarket_mm.config import Settings
from polymarket_mm.models import BookPayload, GammaMarket, RewardConfig

log = logging.getLogger(__name__)

GAMMA_BATCH = 50
BOOKS_BATCH = 200
LAST_CURSOR = "LTE="
T = TypeVar("T", bound=BaseModel)


def backoff_delay(attempt: int, base: float, maximum: float) -> float:
    """Exponential backoff with jitter. attempt starts at 0."""
    return min(maximum, base * 2 ** min(attempt, 16)) * random.uniform(0.5, 1.0)


def _retry_after(response: httpx.Response) -> float:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return value


def _parse_rows(model: type[T], rows: Iterable[Any], event: str) -> list[T]:
    parsed: list[T] = []
    for row in rows:
        try:
            parsed.append(model.model_validate(row))
        except ValidationError as exc:
            log.warning(event, extra={"error": str(exc)})
    return parsed


class PolymarketClient:
    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._http = httpx.AsyncClient(timeout=settings.http_timeout_sec, transport=transport)
        self._slots = asyncio.Semaphore(settings.http_concurrency)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    async def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        """Retry on 429, 5xx and network errors. Other 4xx raise at once."""
        cfg = self._settings
        for attempt in range(cfg.http_max_retries + 1):
            wait = backoff_delay(attempt, cfg.backoff_base_sec, cfg.backoff_max_sec)
            last = attempt == cfg.http_max_retries
            try:
                async with self._slots:
                    response = await self._http.request(method, url, **kwargs)
            except httpx.TransportError as exc:
                if last:
                    raise
                reason = type(exc).__name__
            else:
                if response.status_code != 429 and response.status_code < 500:
                    response.raise_for_status()
                    return response.json()
                if last:
                    response.raise_for_status()
                reason = str(response.status_code)
                wait = min(cfg.backoff_max_sec, max(wait, _retry_after(response)))
            log.warning("http_retry", extra={"url": url, "reason": reason, "wait_sec": wait})
            await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    async def fetch_reward_configs(self) -> list[RewardConfig]:
        """Every market with an active reward config."""
        found: list[RewardConfig] = []
        cursor = ""
        while True:
            page = await self._request(
                "GET",
                f"{self._settings.clob_url}/rewards/markets/current",
                params={"next_cursor": cursor} if cursor else None,
            )
            rows = page.get("data") or []
            found += _parse_rows(RewardConfig, rows, "invalid_reward_config")
            following = page.get("next_cursor") or LAST_CURSOR
            if not rows or following in (LAST_CURSOR, cursor):
                return found
            cursor = following

    async def fetch_markets(self, condition_ids: Sequence[str]) -> list[GammaMarket]:
        url = f"{self._settings.gamma_url}/markets"
        pages = await asyncio.gather(
            *(
                self._request(
                    "GET",
                    url,
                    params=[("condition_ids", cid) for cid in batch] + [("limit", len(batch))],
                )
                for batch in _batches(condition_ids, GAMMA_BATCH)
            )
        )
        return _parse_rows(GammaMarket, (row for page in pages for row in page), "invalid_market")

    async def fetch_market_by_slug(self, slug: str) -> GammaMarket | None:
        rows = await self._request(
            "GET", f"{self._settings.gamma_url}/markets", params={"slug": slug}
        )
        if not rows:
            return None
        try:
            return GammaMarket.model_validate(rows[0])
        except ValidationError as exc:
            log.warning("invalid_market", extra={"error": str(exc)})
            return None

    async def fetch_events(
        self, tag_slug: str, *, limit: int = 100, max_pages: int = 30
    ) -> list[dict[str, Any]]:
        """Active, non-closed events for a tag, following offset pages."""
        url = f"{self._settings.gamma_url}/events"
        events: list[dict[str, Any]] = []
        offset = 0
        for page in range(max_pages):
            rows = await self._request(
                "GET",
                url,
                params={
                    "tag_slug": tag_slug,
                    "active": "true",
                    "closed": "false",
                    "limit": limit,
                    "offset": offset,
                },
                headers={"Accept-Encoding": "gzip"},
            )
            events.extend(rows)
            if len(rows) < limit:
                return events
            offset += limit
            if page == max_pages - 1:
                log.warning(
                    "events_page_limit",
                    extra={"tag_slug": tag_slug, "max_pages": max_pages, "offset": offset},
                )
        return events

    async def fetch_clob_market(self, condition_id: str) -> dict[str, Any] | None:
        """Public CLOB metadata for a market. A 404 returns None."""
        url = f"{self._settings.clob_url}/clob-markets/{condition_id}"
        try:
            payload = await self._request("GET", url)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise
        return payload if isinstance(payload, dict) else None

    async def fetch_gamma_markets_raw(
        self, condition_ids: Sequence[str], *, closed: bool | None = None
    ) -> list[dict[str, Any]]:
        """Raw Gamma markets for condition ids, optionally filtered by closed state."""
        if not condition_ids:
            return []
        url = f"{self._settings.gamma_url}/markets"
        closed_params: list[tuple[str, str]] = []
        if closed is not None:
            closed_params = [("closed", "true" if closed else "false")]
        pages = await asyncio.gather(
            *(
                self._request(
                    "GET",
                    url,
                    params=[("condition_ids", cid) for cid in batch]
                    + [("limit", len(batch))]
                    + closed_params,
                )
                for batch in _batches(condition_ids, GAMMA_BATCH)
            )
        )
        return [row for page in pages for row in page]

    async def fetch_books(self, token_ids: Sequence[str]) -> dict[str, BookPayload]:
        """Current books by token. Tokens without a book are left out of the result."""
        pages = await asyncio.gather(
            *(
                self._request(
                    "POST",
                    f"{self._settings.clob_url}/books",
                    json=[{"token_id": token} for token in batch],
                )
                for batch in _batches(token_ids, BOOKS_BATCH)
            )
        )
        books = _parse_rows(BookPayload, (row for page in pages for row in page), "invalid_book")
        return {book.asset_id: book for book in books}


def _batches(items: Sequence[str], size: int) -> list[Sequence[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]
