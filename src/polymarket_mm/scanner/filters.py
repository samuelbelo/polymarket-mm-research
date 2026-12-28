"""Scanner filters: which rewarded markets are worth a look."""

import re

from polymarket_mm.config import Settings
from polymarket_mm.models import GammaMarket, Market, RewardConfig

_UP_DOWN_SLUG = re.compile(r"(?:^|-)updown-(?:5m|15m|1h|4h)(?:-|$)")
_SHORT_RECURRENCES = frozenset({"5m", "15m", "hourly", "4h"})


def is_ultra_short_crypto(gamma: GammaMarket) -> bool:
    """Short up or down crypto markets end before a reward can be earned."""
    slugs = [gamma.slug, *(event.slug for event in gamma.events)]
    if any(_UP_DOWN_SLUG.search(slug.lower()) for slug in slugs):
        return True
    return any(
        "up-or-down" in series.slug.lower()
        and (series.recurrence or "").strip().lower() in _SHORT_RECURRENCES
        for event in gamma.events
        for series in event.series
    )


def exclusion_reason(
    gamma: GammaMarket, reward: RewardConfig, settings: Settings, now_ms: int
) -> str | None:
    """Return the first filter that drops the market, or None to keep it."""
    if reward.total_daily_rate <= 0 or reward.total_daily_rate < settings.min_reward_daily_usd:
        return "no_reward"
    if (
        not gamma.active
        or gamma.closed
        or not gamma.accepting_orders
        or not gamma.enable_order_book
    ):
        return "inactive"
    if len(gamma.clob_token_ids) != 2:
        return "bad_tokens"

    market = Market.from_payloads(gamma, reward)
    if market.max_incentive_spread <= 0:
        return "no_incentive_band"
    if is_ultra_short_crypto(gamma):
        return "ultra_short_crypto"
    hours = market.hours_to_expiry(now_ms)
    if hours is None:
        return "no_end_date"
    if hours < settings.min_hours_to_expiry:
        return "expires_soon"
    if market.liquidity_usd < settings.min_liquidity_usd:
        return "low_liquidity"
    return None


def top_n_exclusion(
    competing_usd: float,
    spread: float,
    max_incentive_spread: float,
    volume_24h_usd: float,
    settings: Settings,
) -> str | None:
    """First Top N filter the market fails, or None when it enters the pool."""
    if competing_usd <= 0:
        return "no_competition"
    if spread > settings.max_spread_multiple * max_incentive_spread + 1e-9:
        return "wide_spread"
    if volume_24h_usd < settings.min_volume_24h_usd:
        return "low_volume"
    return None
