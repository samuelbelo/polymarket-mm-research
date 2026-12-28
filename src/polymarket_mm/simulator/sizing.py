"""Order sizing math with the exact decimal rules of the CLOB.

Shares carry at most 2 decimal places, prices sit on the market tick grid and
the order cost is price * shares as an exact Decimal.
"""

from __future__ import annotations

import math
from decimal import ROUND_DOWN, Decimal
from functools import lru_cache

from polymarket_mm.simulator.quoting import ceil_to_tick, floor_to_tick, is_on_tick_grid

_PRECISION = 10
_SHARE_QUANT = Decimal("0.01")


def _dec(value: float) -> Decimal:
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    return Decimal(str(round(value, _PRECISION)))


def round_shares(shares: float) -> float:
    """Truncate shares down to 2 decimal places."""
    if not math.isfinite(shares) or shares < 0:
        raise ValueError("shares must be finite and non-negative")
    return float(_dec(shares).quantize(_SHARE_QUANT, rounding=ROUND_DOWN))


def price_decimals(tick: float) -> int:
    """Number of decimal places of a tick size."""
    if not math.isfinite(tick) or tick <= 0:
        raise ValueError("tick must be positive and finite")
    exponent = _dec(tick).normalize().as_tuple().exponent
    return max(0, -int(exponent))


def quantize_bid(price: float, tick: float) -> float:
    """Floor a bid price to the tick grid."""
    if not math.isfinite(tick) or tick <= 0:
        raise ValueError("tick must be positive and finite")
    if not math.isfinite(price):
        raise ValueError("price must be finite")
    return floor_to_tick(price, tick)


def quantize_ask(price: float, tick: float) -> float:
    """Ceil an ask price to the tick grid."""
    if not math.isfinite(tick) or tick <= 0:
        raise ValueError("tick must be positive and finite")
    if not math.isfinite(price):
        raise ValueError("price must be finite")
    return ceil_to_tick(price, tick)


def order_cost(price: float, shares: float, tick: float) -> Decimal:
    """Exact price * shares, rejecting invalid share or price precision."""
    if not math.isfinite(price) or not math.isfinite(shares) or not math.isfinite(tick):
        raise ValueError("price, shares and tick must be finite")
    if tick <= 0:
        raise ValueError("tick must be positive")
    if shares < 0:
        raise ValueError("shares must be non-negative")
    if not is_on_tick_grid(price, tick):
        raise ValueError("price is not on the tick grid")
    shares_d = _dec(shares)
    if shares_d != shares_d.quantize(_SHARE_QUANT):
        raise ValueError("shares cannot have more than 2 decimal places")
    product = _dec(price) * shares_d
    allowed = Decimal(1).scaleb(-(price_decimals(tick) + 2))
    if product != product.quantize(allowed):
        raise ValueError("order cost has more decimal places than price_decimals + 2")
    return product


# Pure function of its arguments. The oracle simulator asks for the same few
# hundred combinations millions of times per market, so the Decimal math runs once.
@lru_cache(maxsize=65536)
def shares_for_notional(notional_usd: float, unit_cost: float, min_size: float) -> float | None:
    """Shares bought for a notional at a unit cost, or None below min_size."""
    if (
        not math.isfinite(notional_usd)
        or not math.isfinite(unit_cost)
        or not math.isfinite(min_size)
    ):
        raise ValueError("notional, cost and min_size must be finite")
    if notional_usd <= 0 or unit_cost <= 0 or min_size < 0:
        return None
    shares = float(
        (_dec(notional_usd) / _dec(unit_cost)).quantize(_SHARE_QUANT, rounding=ROUND_DOWN)
    )
    if shares < min_size - 1e-12:
        return None
    return shares
