"""Liquidity reward math, following the official methodology.

An order scores ((v - s) / v)^2 * size, with v the max spread and s the distance to the midpoint.
Sizes are in shares. Outside [0.10, 0.90] only two-sided liquidity scores. Inside it, one-sided
liquidity scores a third.

The public book only shows the total size per level, so the score of each maker is unknown.
competitor_score returns the highest total the visible book allows, which makes our share a
lower bound.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from polymarket_mm.orderbook import OrderBook

ONE_SIDED_DIVISOR = 3.0
TWO_SIDED_ONLY_BELOW = 0.10
TWO_SIDED_ONLY_ABOVE = 0.90
_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class BookMetrics:
    best_bid: float
    best_ask: float
    midpoint: float
    spread: float
    adjusted_midpoint: float
    eligible_bid_usd: float
    eligible_ask_usd: float
    q_bid: float
    q_ask: float

    @property
    def eligible_usd(self) -> float:
        return self.eligible_bid_usd + self.eligible_ask_usd


def adjusted_midpoint(book: OrderBook, min_size: float) -> float | None:
    """Midpoint that ignores levels smaller than the minimum incentive size."""
    bid = max((p for p, s in book.bids.items() if s >= min_size), default=None)
    ask = min((p for p, s in book.asks.items() if s >= min_size), default=None)
    return book.midpoint if bid is None or ask is None else (bid + ask) / 2


def eligible_levels(
    levels: Mapping[float, float], midpoint: float, max_spread: float, min_size: float
) -> list[tuple[float, float]]:
    """Levels inside the incentive band.

    A level whose total is below min_size cannot hold a single qualifying order.
    """
    return [
        (price, size)
        for price, size in levels.items()
        if size >= min_size and abs(price - midpoint) <= max_spread + _EPS
    ]


def notional_usd(levels: Iterable[tuple[float, float]]) -> float:
    return sum(price * size for price, size in levels)


def order_score(price: float, size: float, midpoint: float, max_spread: float) -> float:
    distance = abs(price - midpoint)
    if max_spread <= 0 or distance >= max_spread - _EPS:
        return 0.0
    return ((max_spread - distance) / max_spread) ** 2 * size


def two_sided_only(midpoint: float) -> bool:
    return midpoint < TWO_SIDED_ONLY_BELOW - _EPS or midpoint > TWO_SIDED_ONLY_ABOVE + _EPS


def maker_score(q_bid: float, q_ask: float, midpoint: float) -> float:
    """Official Q_min of one maker."""
    low, high = min(q_bid, q_ask), max(q_bid, q_ask)
    return low if two_sided_only(midpoint) else max(low, high / ONE_SIDED_DIVISOR)


def competitor_score(q_bid: float, q_ask: float, midpoint: float) -> float:
    """Upper bound for the sum of Q_min over every maker behind the visible book.

    The worst case is one maker matching both sides and others holding the one-sided excess.
    """
    low, high = min(q_bid, q_ask), max(q_bid, q_ask)
    return low if two_sided_only(midpoint) else low + (high - low) / ONE_SIDED_DIVISOR


def compute_metrics(book: OrderBook, min_size: float, max_spread: float) -> BookMetrics | None:
    """Everything the scanner and the recorder need. None when a side is empty."""
    bid, ask = book.best_bid, book.best_ask
    center = adjusted_midpoint(book, min_size)
    if bid is None or ask is None or center is None:
        return None
    bids = eligible_levels(book.bids, center, max_spread, min_size)
    asks = eligible_levels(book.asks, center, max_spread, min_size)
    return BookMetrics(
        best_bid=bid,
        best_ask=ask,
        midpoint=(bid + ask) / 2,
        spread=ask - bid,
        adjusted_midpoint=center,
        eligible_bid_usd=notional_usd(bids),
        eligible_ask_usd=notional_usd(asks),
        q_bid=sum(order_score(p, s, center, max_spread) for p, s in bids),
        q_ask=sum(order_score(p, s, center, max_spread) for p, s in asks),
    )
