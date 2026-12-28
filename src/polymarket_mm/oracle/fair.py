"""Fair value math for Polymarket crypto digital and one-touch markets.

Zero rate throughout. A digital pays 1 when the 1 minute Binance close at the
expiry is strictly above the strike. The fair probability uses the Binance spot
mid and a Deribit implied vol surface with a close-of-last-candle fallback.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

SECONDS_PER_YEAR = 365 * 24 * 3600
LAST_CANDLE_SEC = 60.0

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal CDF via erfc for accurate tails."""
    return 0.5 * math.erfc(-x / _SQRT_2)


def norm_cdf_array(x: np.ndarray) -> np.ndarray:
    """Vectorized norm_cdf, identical to the scalar version element by element."""
    arr = np.asarray(x, dtype=np.float64)
    flat = arr.ravel()
    values = [0.5 * math.erfc(-v / _SQRT_2) for v in flat.tolist()]
    return np.asarray(values, dtype=np.float64).reshape(arr.shape)


def year_fraction(now_ms: int, expiry_ms: int) -> float:
    """Time to expiry in 365 day years, floored at zero."""
    return max(0, expiry_ms - now_ms) / 1000.0 / SECONDS_PER_YEAR


def d2(spot: float, strike: float, sigma: float, t_years: float) -> float:
    """d2 of a zero-rate digital, with positive spot, strike, sigma and time."""
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if sigma <= 0 or t_years <= 0:
        raise ValueError("sigma and t_years must be positive")
    vol_sqrt_t = sigma * math.sqrt(t_years)
    return (math.log(spot / strike) - 0.5 * sigma * sigma * t_years) / vol_sqrt_t


def digital_above(spot: float, strike: float, sigma: float, t_years: float) -> float:
    """Fair probability that expiry spot is strictly above strike.

    With t_years <= 0 or sigma <= 0 the distribution collapses to the indicator
    of spot > strike, so an exact tie pays 0.
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if t_years <= 0 or sigma <= 0:
        return 1.0 if spot > strike else 0.0
    return norm_cdf(d2(spot, strike, sigma, t_years))


def digital_above_array(
    spot: np.ndarray,
    strike: float,
    sigma: np.ndarray | float,
    t_years: np.ndarray,
) -> np.ndarray:
    """Vectorized digital_above over spot, sigma and t_years.

    The same limit cases apply element by element. spot and strike must be
    positive and sigma and t_years broadcast against spot.
    """
    spot_arr = np.asarray(spot, dtype=np.float64)
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    t_arr = np.asarray(t_years, dtype=np.float64)
    if strike <= 0 or np.any(spot_arr <= 0):
        raise ValueError("spot and strike must be positive")
    spot_arr, sigma_arr, t_arr = np.broadcast_arrays(spot_arr, sigma_arr, t_arr)
    out = np.where(spot_arr > strike, 1.0, 0.0)
    active = (t_arr > 0) & (sigma_arr > 0)
    if np.any(active):
        s = spot_arr[active]
        sig = sigma_arr[active]
        t = t_arr[active]
        dd2 = (np.log(s / strike) - 0.5 * sig * sig * t) / (sig * np.sqrt(t))
        out[active] = norm_cdf_array(dd2)
    return out


def digital_delta(spot: float, strike: float, sigma: float, t_years: float) -> float:
    """Digital call delta dp/dS = phi(d2) / (S * sigma * sqrt(T)).

    Returns 0.0 in the expiry or zero vol limit.
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if t_years <= 0 or sigma <= 0:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(t_years)
    dd2 = d2(spot, strike, sigma, t_years)
    density = math.exp(-0.5 * dd2 * dd2) / _SQRT_2PI
    return density / (spot * vol_sqrt_t)


def digital_delta_array(
    spot: np.ndarray,
    strike: float,
    sigma: np.ndarray | float,
    t_years: np.ndarray,
) -> np.ndarray:
    """Vectorized digital_delta over spot, sigma and t_years.

    The same limit cases apply element by element. Returns zero where time or
    vol is not positive and raises when strike or any spot is not positive.
    """
    if strike <= 0:
        raise ValueError("strike must be positive")
    spot_arr = np.asarray(spot, dtype=np.float64)
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    t_arr = np.asarray(t_years, dtype=np.float64)
    if np.any(spot_arr <= 0):
        raise ValueError("spot must be positive")
    spot_arr, sigma_arr, t_arr = np.broadcast_arrays(spot_arr, sigma_arr, t_arr)
    out = np.zeros(spot_arr.shape, dtype=np.float64)
    active = (t_arr > 0) & (sigma_arr > 0)
    if np.any(active):
        s = spot_arr[active]
        sig = sigma_arr[active]
        t = t_arr[active]
        vol_sqrt_t = sig * np.sqrt(t)
        dd2 = (np.log(s / strike) - 0.5 * sig * sig * t) / vol_sqrt_t
        density = np.exp(-0.5 * dd2 * dd2) / _SQRT_2PI
        out[active] = density / (s * vol_sqrt_t)
    return out


@dataclass(frozen=True, slots=True)
class VolPoint:
    """One Deribit mark. iv is a decimal annualized vol, not a percentage."""

    expiry_ms: int
    strike: float
    forward: float
    iv: float


class VolSurface:
    """Smile per Deribit expiry and linear total variance in time."""

    def __init__(self, points: Iterable[VolPoint], as_of_ms: int) -> None:
        grouped: dict[int, dict[float, list[tuple[float, float]]]] = {}
        for point in points:
            if (
                not math.isfinite(point.iv)
                or point.iv <= 0
                or not math.isfinite(point.forward)
                or point.forward <= 0
                or not math.isfinite(point.strike)
                or point.strike <= 0
                or point.expiry_ms <= as_of_ms
            ):
                continue
            k = math.log(point.strike / point.forward)
            grouped.setdefault(point.expiry_ms, {}).setdefault(point.strike, []).append(
                (k, point.iv)
            )
        self._expiries: list[int] = []
        self._ks: list[np.ndarray] = []
        self._ivs: list[np.ndarray] = []
        for expiry in sorted(grouped):
            nodes: list[tuple[float, float]] = []
            for entries in grouped[expiry].values():
                # Call and put at the same strike collapse to their average.
                k_mean = sum(k for k, _ in entries) / len(entries)
                iv_mean = sum(iv for _, iv in entries) / len(entries)
                nodes.append((k_mean, iv_mean))
            nodes.sort(key=lambda node: node[0])
            self._expiries.append(expiry)
            self._ks.append(np.array([k for k, _ in nodes], dtype=np.float64))
            self._ivs.append(np.array([iv for _, iv in nodes], dtype=np.float64))

    @property
    def empty(self) -> bool:
        return not self._expiries

    def _smile(self, index: int, k: float) -> float:
        ks = self._ks[index]
        ivs = self._ivs[index]
        if k <= ks[0]:
            return float(ivs[0])
        if k >= ks[-1]:
            return float(ivs[-1])
        return float(np.interp(k, ks, ivs))

    def _between(
        self,
        left: tuple[float, int],
        right: tuple[float, int],
        k: float,
        target_t: float,
        scale: float,
    ) -> float:
        iv_left = self._smile(left[1], k)
        iv_right = self._smile(right[1], k)
        w_left = iv_left * iv_left * left[0]
        w_right = iv_right * iv_right * right[0]
        if w_right < w_left:
            # Calendar arbitrage in the marks: fall back to the closest expiry.
            nearest = left if target_t - left[0] <= right[0] - target_t else right
            return self._smile(nearest[1], k) * scale
        weight = (target_t - left[0]) / (right[0] - left[0])
        total_var = w_left + (w_right - w_left) * weight
        return math.sqrt(total_var / target_t) * scale

    def sigma(
        self,
        strike: float,
        spot: float,
        now_ms: int,
        expiry_ms: int,
        *,
        scale: float = 1.0,
    ) -> float | None:
        """Interpolated IV at strike and expiry, or None when unavailable.

        Smile is linear in log-moneyness k = ln(strike / spot) with flat
        extrapolation. Between expiries total variance iv^2 * t is linear in t
        measured from now_ms. Before the first expiry and after the last one the
        nearest expiry smile is held flat in vol.
        """
        if strike <= 0 or spot <= 0:
            raise ValueError("strike and spot must be positive")
        if self.empty or expiry_ms <= now_ms:
            return None
        k = math.log(strike / spot)
        target_t = (expiry_ms - now_ms) / 1000.0 / SECONDS_PER_YEAR
        active: list[tuple[float, int]] = [
            ((expiry - now_ms) / 1000.0 / SECONDS_PER_YEAR, index)
            for index, expiry in enumerate(self._expiries)
            if expiry > now_ms
        ]
        if not active:
            return self._smile(len(self._expiries) - 1, k) * scale
        first_t, first_index = active[0]
        if target_t <= first_t:
            return self._smile(first_index, k) * scale
        previous = active[0]
        for current in active[1:]:
            if target_t == current[0]:
                return self._smile(current[1], k) * scale
            if target_t < current[0]:
                return self._between(previous, current, k, target_t, scale)
            previous = current
        return self._smile(previous[1], k) * scale


def surface_sigma_array(
    surface: VolSurface,
    strike: float,
    spots: np.ndarray,
    now_ms: int,
    expiry_ms: int,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Vectorized VolSurface.sigma for one strike, time and expiry across spots.

    Matches VolSurface.sigma element by element. Returns NaN when the surface is
    empty or the expiry is not after now_ms. Spots must be positive.
    """
    if strike <= 0:
        raise ValueError("strike must be positive")
    spot_arr = np.asarray(spots, dtype=np.float64)
    if np.any(spot_arr <= 0):
        raise ValueError("spot must be positive")
    if surface.empty or expiry_ms <= now_ms:
        return np.full(spot_arr.shape, np.nan, dtype=np.float64)
    k = np.log(strike / spot_arr)
    target_t = (expiry_ms - now_ms) / 1000.0 / SECONDS_PER_YEAR

    def smile(index: int) -> np.ndarray:
        return np.interp(k, surface._ks[index], surface._ivs[index])

    active: list[tuple[float, int]] = [
        ((expiry - now_ms) / 1000.0 / SECONDS_PER_YEAR, index)
        for index, expiry in enumerate(surface._expiries)
        if expiry > now_ms
    ]
    if not active:
        return smile(len(surface._expiries) - 1) * scale
    first_t, first_index = active[0]
    if target_t <= first_t:
        return smile(first_index) * scale
    previous = active[0]
    for current in active[1:]:
        if target_t == current[0]:
            return smile(current[1]) * scale
        if target_t < current[0]:
            t_left, index_left = previous
            t_right, index_right = current
            iv_left = smile(index_left)
            iv_right = smile(index_right)
            w_left = iv_left * iv_left * t_left
            w_right = iv_right * iv_right * t_right
            weight = (target_t - t_left) / (t_right - t_left)
            total_var = w_left + (w_right - w_left) * weight
            between = np.sqrt(total_var / target_t) * scale
            nearest = previous if target_t - t_left <= t_right - target_t else current
            nearest_val = smile(nearest[1]) * scale
            return np.where(w_right < w_left, nearest_val, between)
        previous = current
    return smile(previous[1]) * scale


def ewma_realized_vol(
    closes: Sequence[float],
    *,
    bar_sec: float = 60.0,
    halflife_bars: float = 30.0,
) -> float | None:
    """Annualized EWMA volatility of log close-to-close returns.

    Returns are averaged with zero mean and weights halving every
    halflife_bars bars, so the newest return carries the largest weight.
    Non-positive and non-finite closes are skipped. Needs at least 3 valid
    closes (2 returns).
    """
    if bar_sec <= 0 or halflife_bars <= 0:
        raise ValueError("bar_sec and halflife_bars must be positive")
    valid = [float(c) for c in closes if math.isfinite(c) and c > 0]
    if len(valid) < 3:
        return None
    returns = [math.log(valid[i] / valid[i - 1]) for i in range(1, len(valid))]
    decay = 0.5 ** (1.0 / halflife_bars)
    weights: list[float] = []
    weight = 1.0
    for _ in returns:
        weights.append(weight)
        weight *= decay
    weights.reverse()
    variance = sum(w * r * r for w, r in zip(weights, returns, strict=True)) / sum(weights)
    return math.sqrt(variance * SECONDS_PER_YEAR / bar_sec)


def resolve_sigma(
    surface: VolSurface | None,
    realized: float | None,
    strike: float,
    spot: float,
    now_ms: int,
    expiry_ms: int,
    *,
    scale: float = 1.0,
) -> tuple[float, str] | None:
    """Prefer the Deribit surface and fall back to realized volatility."""
    if surface is not None:
        iv = surface.sigma(strike, spot, now_ms, expiry_ms, scale=scale)
        if iv is not None:
            return iv, "deribit"
    if realized is not None:
        return realized * scale, "realized"
    return None


def last_candle_probability(
    last_price: float,
    strike: float,
    seconds_left: float,
    sigma_short: float,
    *,
    half_spread_frac: float = 0.0,
) -> float:
    """Fair probability from the current candle close distribution.

    The close is lognormal around last_price with zero drift and log standard
    deviation sqrt(sigma_short^2 * seconds_left / SECONDS_PER_YEAR +
    half_spread_frac^2). The spread term accounts for the close printing at bid
    or ask. With zero deviation the result is the strict indicator.
    """
    if last_price <= 0 or strike <= 0:
        raise ValueError("last_price and strike must be positive")
    remaining = max(seconds_left, 0.0) / SECONDS_PER_YEAR
    variance = sigma_short * sigma_short * remaining + half_spread_frac * half_spread_frac
    deviation = math.sqrt(variance)
    if deviation == 0.0:
        return 1.0 if last_price > strike else 0.0
    return norm_cdf(math.log(last_price / strike) / deviation)


def fair_probability(
    spot: float,
    strike: float,
    now_ms: int,
    expiry_ms: int,
    sigma: float,
    *,
    sigma_short: float | None = None,
    last_price: float | None = None,
    half_spread_frac: float = 0.0,
) -> float:
    """Route between the digital model and the last candle close model.

    At 60 seconds or more before expiry the digital model is used. Inside the
    last minute the close distribution around the last price takes over. Once
    expired the result is the indicator on last_price (or spot if missing).
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if last_price is not None and last_price <= 0:
        raise ValueError("last_price must be positive")
    remaining_ms = expiry_ms - now_ms
    reference = spot if last_price is None else last_price
    if remaining_ms <= 0:
        return 1.0 if reference > strike else 0.0
    if remaining_ms >= LAST_CANDLE_SEC * 1000:
        return digital_above(spot, strike, sigma, year_fraction(now_ms, expiry_ms))
    short_vol = sigma if sigma_short is None else sigma_short
    return last_candle_probability(
        reference,
        strike,
        remaining_ms / 1000.0,
        short_vol,
        half_spread_frac=half_spread_frac,
    )


def one_touch(
    spot: float,
    barrier: float,
    sigma: float,
    t_years: float,
    *,
    direction: Literal["up", "down"],
    running_extreme: float | None = None,
) -> float:
    """Probability that the path touches barrier before expiry.

    Reflection principle for Brownian motion with drift -sigma^2 / 2 in log
    price, barrier b = ln(barrier / spot). running_extreme is the max High for
    an up barrier or the min Low for a down barrier from candles already seen.
    """
    if spot <= 0 or barrier <= 0:
        raise ValueError("spot and barrier must be positive")
    if direction == "up":
        if spot >= barrier or (running_extreme is not None and running_extreme >= barrier):
            return 1.0
    elif direction == "down":
        if spot <= barrier or (running_extreme is not None and running_extreme <= barrier):
            return 1.0
    else:
        raise ValueError("direction must be 'up' or 'down'")
    if t_years <= 0 or sigma <= 0:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(t_years)
    half_var = 0.5 * sigma * sigma * t_years
    log_ratio = math.log(spot / barrier)
    if direction == "up":
        arg_1 = (log_ratio - half_var) / vol_sqrt_t
        arg_2 = (log_ratio + half_var) / vol_sqrt_t
    else:
        arg_1 = (-log_ratio + half_var) / vol_sqrt_t
        arg_2 = (-log_ratio - half_var) / vol_sqrt_t
    value = norm_cdf(arg_1) + (spot / barrier) * norm_cdf(arg_2)
    return min(1.0, max(0.0, value))
