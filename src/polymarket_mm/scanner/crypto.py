"""Discovery and parsing of Polymarket crypto above markets."""

import asyncio
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from polymarket_mm.client import PolymarketClient
from polymarket_mm.oracle.types import ASSETS, NO_FEE, AssetSpec, CryptoMarket, FeeSchedule

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
MS_PER_DAY = 86_400_000
END_DATE_TOLERANCE_MS = 60_000

_PREFIX_TO_ASSET = {spec.slug_prefix: spec.asset for spec in ASSETS.values()}
_KNOWN_PREFIXES = "|".join(re.escape(prefix) for prefix in _PREFIX_TO_ASSET)
_EVENT_SLUG = re.compile(rf"^({_KNOWN_PREFIXES})-above-on-([a-z]+)-(\d{{1,2}})-(\d{{4}})$")
_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_QUESTION_STRIKE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")
_SLUG_STRIKE = re.compile(r"-above-([a-z0-9.]+)-on-")
_PLAIN_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def parse_event_slug(slug: str) -> tuple[str, date] | None:
    """Parse '<asset>-above-on-<month>-<day>-<year>' into asset code and date."""
    if not isinstance(slug, str):
        return None
    match = _EVENT_SLUG.fullmatch(slug.strip().lower())
    if match is None:
        return None
    prefix, month_name, day_raw, year_raw = match.groups()
    month = _MONTHS.get(month_name)
    if month is None:
        return None
    try:
        day = date(int(year_raw), month, int(day_raw))
    except ValueError:
        return None
    return _PREFIX_TO_ASSET[prefix], day


def expiry_ms(day: date) -> int:
    """UTC milliseconds of 12:00 America/New_York on the given date."""
    local = datetime(day.year, day.month, day.day, 12, 0, tzinfo=ET)
    return int(local.timestamp()) * 1000


def _positive_number(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        text = raw.replace(",", "").strip()
    elif isinstance(raw, (int, float)):
        value = float(raw)
        return value if math.isfinite(value) and value > 0 else None
    else:
        return None
    if not _PLAIN_NUMBER.fullmatch(text):
        return None
    value = float(text)
    return value if math.isfinite(value) and value > 0 else None


def _group_title_strike(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("$"):
        text = text[1:]
    return _positive_number(text)


def _question_strike(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    match = _QUESTION_STRIKE.search(raw)
    if match is None:
        return None
    return _positive_number(match.group(1))


def _slug_strike(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    match = _SLUG_STRIKE.search(raw.lower())
    if match is None:
        return None
    token = match.group(1)
    multiplier = 1000.0 if token.endswith("k") else 1.0
    if multiplier != 1.0:
        token = token[:-1]
    token = token.replace("pt", ".")
    return _scaled_positive(token, multiplier)


def _scaled_positive(text: str, multiplier: float) -> float | None:
    if not _PLAIN_NUMBER.fullmatch(text):
        return None
    value = float(text) * multiplier
    return value if math.isfinite(value) and value > 0 else None


def parse_strike(
    group_item_title: str | None, question: str | None, slug: str | None
) -> float | None:
    """Extract the strike, preferring the title, then the question, then the slug."""
    for raw in (
        _group_title_strike(group_item_title),
        _question_strike(question),
        _slug_strike(slug),
    ):
        if raw is not None:
            return raw
    return None


def _finite_number(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _nonneg_number(raw: Any) -> float | None:
    value = _finite_number(raw)
    if value is None or value < 0:
        return None
    return value


def parse_fee_schedule(clob_market: Mapping[str, Any]) -> FeeSchedule:
    """Parse `fd` from CLOB metadata. Missing or invalid means no fee."""
    raw = clob_market.get("fd")
    if not isinstance(raw, Mapping):
        return NO_FEE
    rate = _finite_number(raw.get("r"))
    if rate is None or rate < 0:
        return NO_FEE
    exponent_raw = raw.get("e")
    if exponent_raw is None:
        exponent = 1.0
    else:
        exponent = _finite_number(exponent_raw)
        if exponent is None or exponent <= 0:
            return NO_FEE
    taker_raw = raw.get("to")
    if taker_raw is None:
        taker_only = True
    elif isinstance(taker_raw, bool):
        taker_only = taker_raw
    else:
        return NO_FEE
    return FeeSchedule(rate=rate, exponent=exponent, taker_only=taker_only)


def _json_list(raw: Any) -> list[Any] | None:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    return raw if isinstance(raw, list) else None


def parse_resolution(gamma_market: Mapping[str, Any]) -> str | None:
    """Return 'yes' or 'no' for a closed market with settled outcome prices."""
    if not gamma_market.get("closed"):
        return None
    prices = _json_list(gamma_market.get("outcomePrices"))
    if prices is None or len(prices) != 2:
        return None
    yes_price = _finite_number(prices[0])
    no_price = _finite_number(prices[1])
    if yes_price is None or no_price is None:
        return None
    tolerance = 1e-6
    if abs(yes_price - 1.0) <= tolerance and abs(no_price) <= tolerance:
        return "yes"
    if abs(yes_price) <= tolerance and abs(no_price - 1.0) <= tolerance:
        return "no"
    return None


def _reject_market(condition_id: str | None, reason: str) -> None:
    log.warning(
        "crypto_market_rejected",
        extra={"condition_id": condition_id, "reason": reason},
    )


def _parse_end_ms(raw: Any) -> int | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp() * 1000)


def _yes_no_tokens(clob_market: Mapping[str, Any]) -> tuple[str, str] | None:
    rows = clob_market.get("t")
    if not isinstance(rows, list):
        return None
    yes_token: str | None = None
    no_token: str | None = None
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        token = row.get("t")
        outcome = row.get("o")
        if not isinstance(token, str) or not token or not isinstance(outcome, str):
            continue
        label = outcome.strip().lower()
        if label == "yes" and yes_token is None:
            yes_token = token
        elif label == "no" and no_token is None:
            no_token = token
    if yes_token is None or no_token is None or yes_token == no_token:
        return None
    return yes_token, no_token


def _first_positive(*values: Any) -> float | None:
    for raw in values:
        value = _finite_number(raw)
        if value is not None and value > 0:
            return value
    return None


def build_crypto_market(
    asset: str,
    event: Mapping[str, Any],
    gamma_market: Mapping[str, Any],
    clob_market: Mapping[str, Any],
) -> CryptoMarket | None:
    """Build a CryptoMarket from raw Gamma event, Gamma market and CLOB payloads."""
    raw_condition_id = gamma_market.get("conditionId")
    condition_id = raw_condition_id if isinstance(raw_condition_id, str) else None
    if not condition_id:
        _reject_market(None, "missing_condition_id")
        return None

    parsed_slug = parse_event_slug(event.get("slug"))
    if parsed_slug is None:
        _reject_market(condition_id, "bad_event_slug")
        return None
    slug_asset, day = parsed_slug
    if slug_asset != asset:
        _reject_market(condition_id, "asset_mismatch")
        return None

    if event.get("negRisk") or gamma_market.get("negRisk"):
        _reject_market(condition_id, "neg_risk")
        return None
    if not gamma_market.get("active"):
        _reject_market(condition_id, "inactive")
        return None
    if gamma_market.get("closed"):
        _reject_market(condition_id, "closed")
        return None
    if not gamma_market.get("acceptingOrders"):
        _reject_market(condition_id, "not_accepting_orders")
        return None
    if not gamma_market.get("enableOrderBook"):
        _reject_market(condition_id, "orderbook_disabled")
        return None

    strike = parse_strike(
        gamma_market.get("groupItemTitle"),
        gamma_market.get("question"),
        gamma_market.get("slug"),
    )
    if strike is None:
        _reject_market(condition_id, "unparseable_strike")
        return None

    tokens = _yes_no_tokens(clob_market)
    if tokens is None:
        _reject_market(condition_id, "missing_tokens")
        return None
    yes_token, no_token = tokens

    tick_size = _first_positive(clob_market.get("mts"), gamma_market.get("orderPriceMinTickSize"))
    min_order_size = _first_positive(clob_market.get("mos"), gamma_market.get("orderMinSize"))
    if tick_size is None or min_order_size is None:
        _reject_market(condition_id, "missing_tick_or_min_size")
        return None

    rewards = clob_market.get("r")
    rewards_min_size: float | None = None
    rewards_max_spread_cents: float | None = None
    if isinstance(rewards, Mapping):
        rewards_min_size = _nonneg_number(rewards.get("mi"))
        rewards_max_spread_cents = _nonneg_number(rewards.get("ma"))
    if rewards_min_size is None:
        rewards_min_size = _nonneg_number(gamma_market.get("rewardsMinSize")) or 0.0
    if rewards_max_spread_cents is None:
        rewards_max_spread_cents = _nonneg_number(gamma_market.get("rewardsMaxSpread")) or 0.0

    clob_rewards = gamma_market.get("clobRewards")
    reward_daily_usd = 0.0
    if isinstance(clob_rewards, list):
        for item in clob_rewards:
            if not isinstance(item, Mapping):
                continue
            rate = _finite_number(item.get("rewardsDailyRate"))
            if rate is not None:
                reward_daily_usd += rate

    expiry_ts_ms = expiry_ms(day)
    end_ms = _parse_end_ms(gamma_market.get("endDate"))
    if end_ms is not None and abs(end_ms - expiry_ts_ms) > END_DATE_TOLERANCE_MS:
        log.warning(
            "crypto_market_end_date_mismatch",
            extra={
                "condition_id": condition_id,
                "end_date_ms": end_ms,
                "expiry_ts_ms": expiry_ts_ms,
            },
        )

    slug = gamma_market.get("slug")
    question = gamma_market.get("question")
    event_slug = event.get("slug")
    return CryptoMarket(
        condition_id=condition_id,
        asset=slug_asset,
        kind="above",
        strike=strike,
        expiry_ts_ms=expiry_ts_ms,
        event_slug=event_slug if isinstance(event_slug, str) else "",
        slug=slug if isinstance(slug, str) else "",
        question=question if isinstance(question, str) else "",
        yes_token=yes_token,
        no_token=no_token,
        tick_size=tick_size,
        min_order_size=min_order_size,
        fee=parse_fee_schedule(clob_market),
        reward_daily_usd=reward_daily_usd,
        rewards_min_size=rewards_min_size,
        rewards_max_spread=rewards_max_spread_cents / 100.0,
    )


def within_strike_band(strike: float, spot: float | None, band_pct: float | None) -> bool:
    """True when the strike is within band_pct percent of spot, or no band applies."""
    if spot is None or band_pct is None:
        return True
    if not math.isfinite(spot) or spot <= 0:
        return True
    return abs(strike / spot - 1.0) * 100.0 <= band_pct + 1e-9


def _is_tradable_gamma(gamma_market: Mapping[str, Any]) -> bool:
    return bool(
        gamma_market.get("active")
        and not gamma_market.get("closed")
        and gamma_market.get("acceptingOrders")
        and gamma_market.get("enableOrderBook")
        and not gamma_market.get("negRisk")
    )


async def _fetch_events_safe(client: PolymarketClient, spec: AssetSpec) -> list[dict[str, Any]]:
    try:
        return await client.fetch_events(spec.gamma_tag)
    except Exception as exc:
        log.warning("crypto_events_failed", extra={"asset": spec.asset, "error": str(exc)})
        return []


async def _fetch_clob_safe(client: PolymarketClient, condition_id: str) -> dict[str, Any] | None:
    try:
        return await client.fetch_clob_market(condition_id)
    except Exception as exc:
        log.warning(
            "crypto_clob_market_failed",
            extra={"condition_id": condition_id, "error": str(exc)},
        )
        return None


async def discover_crypto_markets(
    client: PolymarketClient,
    assets: Sequence[AssetSpec],
    *,
    now_ms: int,
    max_days: float,
    spot_by_asset: Mapping[str, float] | None = None,
    strike_band_pct: float | None = None,
) -> list[CryptoMarket]:
    """Discover live crypto above markets within the expiry horizon and strike band."""
    event_lists = await asyncio.gather(*(_fetch_events_safe(client, spec) for spec in assets))
    horizon_ms = now_ms + max_days * MS_PER_DAY
    candidates: dict[str, tuple[AssetSpec, Mapping[str, Any], Mapping[str, Any]]] = {}
    for spec, events in zip(assets, event_lists, strict=True):
        spot = spot_by_asset.get(spec.asset) if spot_by_asset is not None else None
        for event in events:
            if not isinstance(event, Mapping):
                continue
            parsed = parse_event_slug(event.get("slug"))
            if parsed is None or parsed[0] != spec.asset:
                continue
            if not (now_ms < expiry_ms(parsed[1]) <= horizon_ms):
                continue
            if event.get("negRisk"):
                continue
            markets = event.get("markets")
            if not isinstance(markets, list):
                continue
            for gamma_market in markets:
                if not isinstance(gamma_market, Mapping):
                    continue
                condition_id = gamma_market.get("conditionId")
                if not isinstance(condition_id, str) or not condition_id:
                    continue
                if condition_id in candidates or not _is_tradable_gamma(gamma_market):
                    continue
                strike = parse_strike(
                    gamma_market.get("groupItemTitle"),
                    gamma_market.get("question"),
                    gamma_market.get("slug"),
                )
                if strike is None:
                    continue
                if not within_strike_band(strike, spot, strike_band_pct):
                    continue
                candidates[condition_id] = (spec, event, gamma_market)

    condition_ids = list(candidates)
    clob_markets = await asyncio.gather(
        *(_fetch_clob_safe(client, condition_id) for condition_id in condition_ids)
    )
    discovered: dict[str, CryptoMarket] = {}
    for condition_id, clob_market in zip(condition_ids, clob_markets, strict=True):
        if clob_market is None:
            continue
        spec, event, gamma_market = candidates[condition_id]
        market = build_crypto_market(spec.asset, event, gamma_market, clob_market)
        if market is not None and market.condition_id not in discovered:
            discovered[market.condition_id] = market
    return sorted(
        discovered.values(),
        key=lambda market: (market.asset, market.expiry_ts_ms, market.strike),
    )


async def fetch_resolutions(
    client: PolymarketClient, condition_ids: Sequence[str]
) -> dict[str, str]:
    """Resolved outcomes for condition ids, only for markets that already closed."""
    unique_ids = list(dict.fromkeys(condition_ids))
    if not unique_ids:
        return {}
    rows = await client.fetch_gamma_markets_raw(unique_ids, closed=True)
    outcomes: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        condition_id = row.get("conditionId")
        if not isinstance(condition_id, str):
            continue
        outcome = parse_resolution(row)
        if outcome is not None:
            outcomes[condition_id] = outcome
    return outcomes
