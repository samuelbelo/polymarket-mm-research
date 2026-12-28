"""Pure quoting math: tick rounding, skew, order size and post-only clamp."""

from __future__ import annotations

import math
from collections.abc import Iterable
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

EPS = 1e-9
VALID_TICKS = (0.1, 0.01, 0.001, 0.0001)


def _decimal(value: float) -> Decimal:
    return Decimal(str(round(value, 10)))


def floor_to_tick(value: float, tick: float) -> float:
    """Round down to a tick multiple without float division noise."""
    if tick <= 0:
        return value
    tick_d = Decimal(str(tick))
    units = (_decimal(value) / tick_d).to_integral_value(rounding=ROUND_FLOOR)
    return float(units * tick_d)


def ceil_to_tick(value: float, tick: float) -> float:
    """Round up to a tick multiple without float division noise."""
    if tick <= 0:
        return value
    tick_d = Decimal(str(tick))
    units = (_decimal(value) / tick_d).to_integral_value(rounding=ROUND_CEILING)
    return float(units * tick_d)


def infer_tick(prices: Iterable[float]) -> float | None:
    """Finest tick readable from observed prices, or None when there are none."""
    decimals = 0
    seen = False
    for price in prices:
        if not math.isfinite(price) or price <= 0 or price >= 1:
            continue
        value = Decimal(str(round(price, 10))).normalize()
        exponent = value.as_tuple().exponent
        places = max(0, -int(exponent))
        decimals = max(decimals, places)
        seen = True
    if not seen:
        return None
    if decimals <= 2:
        return 0.01
    if decimals == 3:
        return 0.001
    return 0.0001


def is_on_tick_grid(price: float, tick: float) -> bool:
    if tick <= 0:
        return True
    ratio = _decimal(price) / Decimal(str(tick))
    return abs(ratio - ratio.to_integral_value()) <= Decimal("1e-7")


def effective_mid(adjusted_midpoint: float | None, midpoint: float | None) -> float | None:
    if adjusted_midpoint is not None and math.isfinite(adjusted_midpoint):
        if 0 < adjusted_midpoint < 1:
            return adjusted_midpoint
    if midpoint is not None and math.isfinite(midpoint):
        return midpoint
    return None


def exposure_at_cost_usd(q: float, avg: float) -> float:
    if q > 0:
        return q * avg
    if q < 0:
        return abs(q) * (1 - avg)
    return 0.0


def signed_exposure_usd(q: float, avg: float) -> float:
    if q > 0:
        return q * avg
    if q < 0:
        return q * (1 - avg)
    return 0.0


def clamp_ratio(value: float, limit: float = 1.0) -> float:
    if limit <= 0:
        return 0.0
    return max(-1.0, min(1.0, value / limit))


def skew_shift(
    q: float,
    avg: float,
    max_exposure_usd: float,
    inventory_skew: float,
    distance: float,
) -> float:
    ratio = clamp_ratio(signed_exposure_usd(q, avg), max_exposure_usd)
    return inventory_skew * ratio * distance


def target_price(
    side: str,
    mid: float,
    distance: float,
    skew: float,
    tick: float,
    best_bid: float | None,
    best_ask: float | None,
) -> float | None:
    if side == "bid":
        price = floor_to_tick(mid - distance - skew, tick)
        if best_ask is not None:
            price = min(price, floor_to_tick(best_ask - tick, tick))
    else:
        price = ceil_to_tick(mid + distance - skew, tick)
        if best_bid is not None:
            price = max(price, ceil_to_tick(best_bid + tick, tick))
    if not 0 < price < 1:
        return None
    return price


def target_prices(
    mid: float,
    distance: float,
    skew: float,
    tick: float,
    best_bid: float | None,
    best_ask: float | None,
) -> tuple[float | None, float | None]:
    bid = target_price("bid", mid, distance, skew, tick, best_bid, best_ask)
    ask = target_price("ask", mid, distance, skew, tick, best_bid, best_ask)
    if bid is not None and ask is not None and bid >= ask:
        return None, None
    return bid, ask


def unit_cost(side: str, price: float) -> float:
    return price if side == "bid" else 1 - price


def base_order_size(side_capital: float, cost: float, min_size: float) -> float:
    return max(min_size, 0.5 * side_capital / cost)


def fits_min_size(
    min_size: float,
    bid: float | None,
    ask: float | None,
    side_capital: float,
) -> bool:
    """False when the minimum order on either quoted side needs more than side capital."""
    if bid is not None and min_size * bid > side_capital + 1e-12:
        return False
    if ask is not None and min_size * (1 - ask) > side_capital + 1e-12:
        return False
    return True


def risk_side(side: str, q: float) -> bool:
    """Whether quoting this side can increase the absolute exposure."""
    if q == 0:
        return True
    if q > 0:
        return side == "bid"
    return side == "ask"
