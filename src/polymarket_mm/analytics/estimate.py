"""Reward estimate for one market with a fixed capital split over both sides."""

from dataclasses import dataclass

from polymarket_mm.rewards import maker_score, order_score


@dataclass(frozen=True, slots=True)
class RewardEstimate:
    eligible: bool
    reason: str | None
    quote_distance: float
    quote_bid: float | None
    quote_ask: float | None
    bid_shares: float | None
    ask_shares: float | None
    our_score: float | None
    competition_score: float
    share: float
    reward_daily_usd: float
    yield_pct: float
    below_min_payout: bool
    min_capital_usd: float | None
    usd_share: float


def _usd_share(capital_usd: float, eligible_usd: float) -> float:
    total = capital_usd + eligible_usd
    return capital_usd / total if total > 0 else 0.0


def estimate_reward(
    *,
    capital_usd: float,
    quote_distance_fraction: float,
    midpoint: float,
    min_incentive_size: float,
    max_incentive_spread: float,
    competition_score: float,
    reward_daily_usd: float,
    eligible_usd: float,
) -> RewardEstimate:
    """Estimate the daily reward and yield for quoting around midpoint.

    Competition is the time-weighted average of competitor_score over the
    snapshots. competitor_score is already an upper bound for the visible book, so
    combining its average with our fixed score keeps the share and yield
    conservative.
    """
    distance = quote_distance_fraction * max_incentive_spread
    bid_price = midpoint - distance
    ask_price = midpoint + distance
    usd_share = _usd_share(capital_usd, eligible_usd)
    if not (0 < bid_price < 1 and 0 < ask_price < 1):
        return RewardEstimate(
            eligible=False,
            reason="price_out_of_range",
            quote_distance=distance,
            quote_bid=bid_price,
            quote_ask=ask_price,
            bid_shares=None,
            ask_shares=None,
            our_score=None,
            competition_score=competition_score,
            share=0.0,
            reward_daily_usd=0.0,
            yield_pct=0.0,
            below_min_payout=False,
            min_capital_usd=None,
            usd_share=usd_share,
        )

    bid_cost = bid_price
    ask_cost = 1 - ask_price
    half_capital = capital_usd / 2
    bid_shares = half_capital / bid_cost
    ask_shares = half_capital / ask_cost
    min_capital = 2 * min_incentive_size * max(bid_cost, ask_cost)
    if bid_shares < min_incentive_size or ask_shares < min_incentive_size:
        return RewardEstimate(
            eligible=False,
            reason="below_min_size",
            quote_distance=distance,
            quote_bid=bid_price,
            quote_ask=ask_price,
            bid_shares=bid_shares,
            ask_shares=ask_shares,
            our_score=None,
            competition_score=competition_score,
            share=0.0,
            reward_daily_usd=0.0,
            yield_pct=0.0,
            below_min_payout=False,
            min_capital_usd=min_capital,
            usd_share=usd_share,
        )

    q_bid = order_score(bid_price, bid_shares, midpoint, max_incentive_spread)
    q_ask = order_score(ask_price, ask_shares, midpoint, max_incentive_spread)
    our_score = maker_score(q_bid, q_ask, midpoint)
    denominator = our_score + competition_score
    share = our_score / denominator if denominator > 0 else 0.0
    daily = share * reward_daily_usd
    return RewardEstimate(
        eligible=True,
        reason=None,
        quote_distance=distance,
        quote_bid=bid_price,
        quote_ask=ask_price,
        bid_shares=bid_shares,
        ask_shares=ask_shares,
        our_score=our_score,
        competition_score=competition_score,
        share=share,
        reward_daily_usd=daily,
        yield_pct=100 * daily / capital_usd,
        below_min_payout=daily < 1,
        min_capital_usd=min_capital,
        usd_share=usd_share,
    )


def no_snapshot_estimate(capital_usd: float, eligible_usd: float = 0.0) -> RewardEstimate:
    return RewardEstimate(
        eligible=False,
        reason="no_snapshots",
        quote_distance=0.0,
        quote_bid=None,
        quote_ask=None,
        bid_shares=None,
        ask_shares=None,
        our_score=None,
        competition_score=0.0,
        share=0.0,
        reward_daily_usd=0.0,
        yield_pct=0.0,
        below_min_payout=False,
        min_capital_usd=None,
        usd_share=_usd_share(capital_usd, eligible_usd),
    )
