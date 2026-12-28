"""Polymarket fee math for taker and maker fills.

The official formula is fee = shares * rate * (price * (1 - price)) ** exponent,
rounded to 5 decimal places. Fees below 0.00001 USDC round to zero.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

from polymarket_mm.oracle.types import FeeSchedule

FEE_QUANT = Decimal("0.00001")
_PRECISION = 10


def _dec(value: float) -> Decimal:
    return Decimal(str(round(value, _PRECISION)))


def _fee_usd(fee: FeeSchedule, shares: float, price: float) -> float:
    if fee.rate == 0:
        return 0.0
    if not math.isfinite(shares) or not math.isfinite(price) or shares < 0:
        raise ValueError("shares must be finite and non-negative and price finite")
    if not math.isfinite(fee.rate) or not math.isfinite(fee.exponent):
        raise ValueError("fee rate and exponent must be finite")
    if fee.rate < 0 or fee.exponent <= 0:
        raise ValueError("fee rate cannot be negative and exponent must be positive")
    if price < 0 or price > 1:
        raise ValueError("price must be between 0 and 1")
    if shares == 0 or price == 0 or price == 1:
        return 0.0
    base = _dec(price) * (Decimal(1) - _dec(price))
    if fee.exponent == 1:
        price_term = base
    elif fee.exponent == int(fee.exponent):
        price_term = base ** int(fee.exponent)
    else:
        price_term = base ** _dec(fee.exponent)
    raw = _dec(fee.rate) * _dec(shares) * price_term
    rounded = raw.quantize(FEE_QUANT, rounding=ROUND_HALF_UP)
    if rounded < FEE_QUANT:
        return 0.0
    return float(rounded)


def taker_fee_usd(fee: FeeSchedule, shares: float, price: float) -> float:
    """Fee charged to a taker in USD."""
    return _fee_usd(fee, shares, price)


def maker_fee_usd(fee: FeeSchedule, shares: float, price: float) -> float:
    """Fee charged to a maker in USD. Taker-only schedules charge makers zero."""
    if fee.taker_only:
        return 0.0
    return _fee_usd(fee, shares, price)
