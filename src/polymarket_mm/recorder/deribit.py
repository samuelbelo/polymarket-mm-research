"""Deribit public option summaries and index prices, polled over REST."""

import asyncio
import logging
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from polymarket_mm.config import Settings
from polymarket_mm.oracle.types import AssetSpec

log = logging.getLogger(__name__)

_MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_EXPIRY_RE = re.compile(r"^(\d{1,2})([A-Z]{3})(\d{2})$")
_STRIKE_RE = re.compile(r"^\d+(?:[d.]\d+)?$")


@dataclass(frozen=True, slots=True)
class OptionQuote:
    asset: str
    instrument_name: str
    expiry_ts_ms: int
    strike: float
    option_type: str
    mark_iv: float
    underlying_price: float
    mark_price: float | None
    bid_price: float | None
    ask_price: float | None
    open_interest: float | None


def parse_instrument_name(name: str, prefix: str) -> tuple[int, float, str] | None:
    """Parse <PREFIX>-<DMMMYY>-<STRIKE>-<C|P>. Expiry is 08:00 UTC on that date."""
    if not prefix or not name.startswith(f"{prefix}-"):
        return None
    parts = name[len(prefix) + 1 :].split("-")
    if len(parts) != 3:
        return None
    expiry_part, strike_part, option_type = parts
    if option_type not in ("C", "P"):
        return None
    expiry_match = _EXPIRY_RE.fullmatch(expiry_part)
    if expiry_match is None:
        return None
    day_text, month_text, year_text = expiry_match.groups()
    month = _MONTHS.get(month_text)
    if month is None:
        return None
    try:
        expiry = datetime(2000 + int(year_text), month, int(day_text), 8, 0, tzinfo=UTC)
    except ValueError:
        return None
    if _STRIKE_RE.fullmatch(strike_part) is None:
        return None
    strike = float(strike_part.replace("d", "."))
    if not math.isfinite(strike) or strike <= 0:
        return None
    expiry_ts_ms = int(expiry.timestamp() * 1000)
    return expiry_ts_ms, strike, option_type


def select_quotes(
    quotes: Sequence[OptionQuote],
    *,
    now_ms: int,
    horizon_ms: int,
    max_log_moneyness: float = 0.35,
) -> list[OptionQuote]:
    """Keep live quotes up to the first expiry past the horizon, near the money, OTM side."""
    valid: list[OptionQuote] = []
    for quote in quotes:
        if quote.expiry_ts_ms <= now_ms:
            continue
        if not math.isfinite(quote.mark_iv) or quote.mark_iv <= 0:
            continue
        if not math.isfinite(quote.underlying_price) or quote.underlying_price <= 0:
            continue
        if not math.isfinite(quote.strike) or quote.strike <= 0:
            continue
        valid.append(quote)
    if not valid:
        return []
    target_ms = now_ms + horizon_ms
    cutoff = next(
        (expiry for expiry in sorted({q.expiry_ts_ms for q in valid}) if expiry >= target_ms), None
    )
    if cutoff is not None:
        valid = [quote for quote in valid if quote.expiry_ts_ms <= cutoff]
    near: list[OptionQuote] = []
    for quote in valid:
        log_moneyness = math.log(quote.strike / quote.underlying_price)
        if abs(log_moneyness) <= max_log_moneyness:
            near.append(quote)
    groups: dict[tuple[int, float], list[tuple[int, OptionQuote]]] = {}
    for index, quote in enumerate(near):
        groups.setdefault((quote.expiry_ts_ms, quote.strike), []).append((index, quote))
    kept_indexes: set[int] = set()
    for members in groups.values():
        _, first = members[0]
        preferred = "C" if first.strike >= first.underlying_price else "P"
        matching = [index for index, quote in members if quote.option_type == preferred]
        if matching:
            kept_indexes.update(matching)
        else:
            kept_indexes.update(index for index, _ in members)
    return [quote for index, quote in enumerate(near) if index in kept_indexes]


class DeribitPoller:
    def __init__(
        self,
        settings: Settings,
        assets: Sequence[AssetSpec],
        *,
        horizon_days: float,
        on_row: Callable[[str, dict[str, Any]], None],
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._assets = list(assets)
        self._horizon_ms = int(round(horizon_days * 86_400_000))
        self._on_row = on_row
        self._http = http or httpx.AsyncClient(timeout=settings.http_timeout_sec)
        self._owns_http = http is None
        self._latest: dict[str, tuple[int, float | None, list[OptionQuote]]] = {}
        self._last_poll_had_error = False

    def latest(self, asset: str) -> tuple[int, float | None, list[OptionQuote]] | None:
        value = self._latest.get(asset.lower())
        if value is None:
            return None
        ts_ms, index_price, quotes = value
        return ts_ms, index_price, list(quotes)

    async def run(self, stop: asyncio.Event) -> None:
        try:
            while not stop.is_set():
                await self.poll_once()
                if stop.is_set():
                    break
                wait = self._settings.deribit_poll_sec
                if self._last_poll_had_error:
                    wait *= 2
                try:
                    await asyncio.wait_for(stop.wait(), timeout=wait)
                except TimeoutError:
                    pass
        finally:
            if self._owns_http:
                await self._http.aclose()

    async def poll_once(self) -> None:
        ts_ms = int(time.time() * 1000)
        had_error = False
        for spec in self._assets:
            try:
                await self._poll_asset(spec, ts_ms)
            except Exception as exc:
                had_error = True
                log.warning(
                    "deribit_poll_failed",
                    extra={
                        "asset": spec.asset,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
        self._last_poll_had_error = had_error

    async def _poll_asset(self, spec: AssetSpec, ts_ms: int) -> None:
        base = self._settings.deribit_url.rstrip("/")
        summary_response = await self._http.get(
            f"{base}/public/get_book_summary_by_currency",
            params={"currency": spec.deribit_currency, "kind": "option"},
        )
        summary_response.raise_for_status()
        summary_payload = summary_response.json()
        items = summary_payload.get("result") if isinstance(summary_payload, dict) else None
        if not isinstance(items, list):
            raise ValueError("book summary result is not a list")
        index_response = await self._http.get(
            f"{base}/public/get_index_price",
            params={"index_name": spec.deribit_index},
        )
        index_response.raise_for_status()
        index_price = _extract_index_price(index_response.json())
        quotes: list[OptionQuote] = []
        for item in items:
            quote = _quote_from_summary(spec.asset, spec.deribit_prefix, item)
            if quote is not None:
                quotes.append(quote)
        selected = select_quotes(quotes, now_ms=ts_ms, horizon_ms=self._horizon_ms)
        recv_ns = time.time_ns()
        for quote in selected:
            row = {
                "recv_ns": recv_ns,
                "ts_ms": ts_ms,
                "asset": spec.asset,
                "instrument_name": quote.instrument_name,
                "expiry_ts_ms": quote.expiry_ts_ms,
                "strike": quote.strike,
                "option_type": quote.option_type,
                "mark_iv": quote.mark_iv,
                "underlying_price": quote.underlying_price,
                "index_price": index_price,
                "mark_price": quote.mark_price,
                "bid_price": quote.bid_price,
                "ask_price": quote.ask_price,
                "open_interest": quote.open_interest,
            }
            try:
                self._on_row("deribit_iv", row)
            except Exception:
                log.exception("deribit_row_callback_failed", extra={"asset": spec.asset})
        self._latest[spec.asset] = (ts_ms, index_price, selected)


def _extract_index_price(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    result = payload.get("result")
    if not isinstance(result, dict):
        return None
    value = result.get("index_price")
    if value is None:
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    return price


def _quote_from_summary(asset: str, prefix: str, item: Any) -> OptionQuote | None:
    if not isinstance(item, dict):
        return None
    name = item.get("instrument_name")
    if not isinstance(name, str):
        return None
    if name.split("-", 1)[0] != prefix:
        return None
    parsed = parse_instrument_name(name, prefix)
    if parsed is None:
        return None
    expiry_ts_ms, strike, option_type = parsed
    mark_iv = _optional_float(item.get("mark_iv"))
    underlying_price = _optional_float(item.get("underlying_price"))
    if mark_iv is None or underlying_price is None:
        return None
    return OptionQuote(
        asset=asset,
        instrument_name=name,
        expiry_ts_ms=expiry_ts_ms,
        strike=strike,
        option_type=option_type,
        mark_iv=mark_iv,
        underlying_price=underlying_price,
        mark_price=_optional_float(item.get("mark_price")),
        bid_price=_optional_float(item.get("bid_price")),
        ask_price=_optional_float(item.get("ask_price")),
        open_interest=_optional_float(item.get("open_interest")),
    )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result
