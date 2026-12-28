"""Lead-lag, reach time and explained-move analysis for the oracle report."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

GRID_MS = 100
MAX_LAG_STEPS = 100
LAG_CURVE_LEN = 2 * MAX_LAG_STEPS + 1
LAG0_INDEX = MAX_LAG_STEPS
MIN_PRICE = 0.05
MAX_PRICE = 0.95
MIN_PM_CHANGES = 200
WINDOW_MS = 10_000
JUMP_WINDOW_MS = 1_000
REACH_WINDOW_MS = 60_000
REACH_DEDUPE_MS = 60_000
JUMP_SPOT_THRESHOLD = 0.001
JUMP_PFAIR_MIN_CHANGE = 0.005
REACH_FRACTION = 0.5


@dataclass
class CurveResult:
    lags_ms: np.ndarray
    curve: np.ndarray
    sums: np.ndarray
    peak_lag_ms: float | None
    peak_corr: float | None
    lag0_corr: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_lag_ms": self.peak_lag_ms,
            "peak_corr": self.peak_corr,
            "lag0_corr": self.lag0_corr,
            "curve": self.curve.tolist(),
        }


@dataclass
class RegressionResult:
    beta: float | None
    r2: float | None
    windows: int
    sums: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {"beta": self.beta, "r2": self.r2, "windows": self.windows}


@dataclass
class ReachResult:
    events: int
    reached_ms: list[float] = field(default_factory=list)
    censored: int = 0

    def summary(self) -> dict[str, Any]:
        values = np.asarray(self.reached_ms, dtype=np.float64)
        reached = int(values.size)
        mean_ms = float(np.mean(values)) if reached else None
        median_ms = float(np.median(values)) if reached else None
        p90_ms = float(np.percentile(values, 90)) if reached else None
        fraction = (self.censored / self.events) if self.events else None
        return {
            "events": self.events,
            "reached": reached,
            "censored": self.censored,
            "censored_fraction": fraction,
            "mean_ms": mean_ms,
            "median_ms": median_ms,
            "p90_ms": p90_ms,
        }


@dataclass
class LeadLagResult:
    pm_changes: int
    sufficient: bool
    reason: str | None
    hundred_ms: CurveResult
    one_sec: CurveResult
    regression: RegressionResult
    reach: ReachResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "pm_changes": self.pm_changes,
            "sufficient": self.sufficient,
            "insufficient": not self.sufficient,
            "status": "ok" if self.sufficient else "insufficient",
            "reason": self.reason,
            "peak_lag_ms": self.hundred_ms.peak_lag_ms,
            "peak_corr": self.hundred_ms.peak_corr,
            "lag0_corr": self.hundred_ms.lag0_corr,
            "curve": self.hundred_ms.curve.tolist(),
            "r2": self.regression.r2,
            "beta": self.regression.beta,
            "hundred_ms": self.hundred_ms.to_dict(),
            "one_sec": self.one_sec.to_dict(),
            "regression": self.regression.to_dict(),
            "reach": self.reach.summary(),
        }


def empty_sums() -> np.ndarray:
    return np.zeros((LAG_CURVE_LEN, 6), dtype=np.float64)


def curve_from_sums(sums: np.ndarray, *, max_lag_steps: int = MAX_LAG_STEPS) -> CurveResult:
    """Build the correlation curve from accumulated lag sums."""
    lags = np.arange(-max_lag_steps, max_lag_steps + 1, dtype=np.int64) * GRID_MS
    count = sums[:, 0]
    sx = sums[:, 1]
    sy = sums[:, 2]
    sxx = sums[:, 3]
    syy = sums[:, 4]
    sxy = sums[:, 5]
    curve = np.full(sums.shape[0], np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_count = np.where(count > 0, count, 1.0)
        cov = sxy - sx * sy / safe_count
        var_x = sxx - sx * sx / safe_count
        var_y = syy - sy * sy / safe_count
        denom = np.sqrt(np.where((var_x > 0) & (var_y > 0), var_x * var_y, np.nan))
        rho = cov / denom
        valid = (count >= 2) & np.isfinite(rho)
        curve = np.where(valid, rho, np.nan)
    finite = np.isfinite(curve)
    if np.any(finite):
        peak_index = int(np.nanargmax(curve))
        peak_lag_ms: float | None = float(lags[peak_index])
        peak_corr: float | None = float(curve[peak_index])
    else:
        peak_lag_ms = None
        peak_corr = None
    lag0_index = max_lag_steps
    lag0 = float(curve[lag0_index]) if np.isfinite(curve[lag0_index]) else None
    return CurveResult(
        lags_ms=lags,
        curve=curve,
        sums=sums,
        peak_lag_ms=peak_lag_ms,
        peak_corr=peak_corr,
        lag0_corr=lag0,
    )


def diff_sums(
    p_fair: np.ndarray,
    pm_mid: np.ndarray,
    *,
    diff_steps: int,
    max_lag_steps: int = MAX_LAG_STEPS,
    min_price: float = MIN_PRICE,
    max_price: float = MAX_PRICE,
) -> np.ndarray:
    """Accumulate raw cross-moments of the price differences for all lags."""
    p = np.asarray(p_fair, dtype=np.float64)
    m = np.asarray(pm_mid, dtype=np.float64)
    size = p.size
    sums = np.zeros((2 * max_lag_steps + 1, 6), dtype=np.float64)
    if size == 0 or p.size != m.size or size <= diff_steps:
        return sums
    valid_price = np.isfinite(p) & np.isfinite(m) & (p >= min_price) & (p <= max_price)
    cumulative = np.concatenate(([0], np.cumsum(valid_price.astype(np.int64))))
    window_ok = np.zeros(size, dtype=bool)
    window_ok[diff_steps:] = (cumulative[diff_steps + 1 :] - cumulative[: size - diff_steps]) == (
        diff_steps + 1
    )
    a = np.zeros(size, dtype=np.float64)
    b = np.zeros(size, dtype=np.float64)
    a[diff_steps:] = p[diff_steps:] - p[: size - diff_steps]
    b[diff_steps:] = m[diff_steps:] - m[: size - diff_steps]
    a = np.where(window_ok, a, 0.0)
    b = np.where(window_ok, b, 0.0)
    va = window_ok.astype(np.float64)
    vb = va
    a2 = a * a
    b2 = b * b

    for lag in range(-max_lag_steps, max_lag_steps + 1):
        index = lag + max_lag_steps
        if lag >= 0:
            cut = size - lag
            if cut <= 1:
                continue
            a_s = a[:cut]
            va_s = va[:cut]
            a2_s = a2[:cut]
            b_s = b[lag:]
            vb_s = vb[lag:]
            b2_s = b2[lag:]
        else:
            shift = -lag
            cut = size - shift
            if cut <= 1:
                continue
            a_s = a[shift:]
            va_s = va[shift:]
            a2_s = a2[shift:]
            b_s = b[:cut]
            vb_s = vb[:cut]
            b2_s = b2[:cut]
        count = float(va_s @ vb_s)
        if count < 2:
            continue
        sx = float(a_s @ vb_s)
        sy = float(va_s @ b_s)
        sxx = float(a2_s @ vb_s)
        syy = float(va_s @ b2_s)
        sxy = float(a_s @ b_s)
        sums[index] = (count, sx, sy, sxx, syy, sxy)
    return sums


def regression_sums(
    p_fair: np.ndarray,
    pm_mid: np.ndarray,
    lag_steps: int,
    *,
    window_steps: int = WINDOW_MS // GRID_MS,
    min_price: float = MIN_PRICE,
    max_price: float = MAX_PRICE,
) -> np.ndarray:
    """Raw OLS sums over non-overlapping 10 s windows shifted by the peak lag."""
    p = np.asarray(p_fair, dtype=np.float64)
    m = np.asarray(pm_mid, dtype=np.float64)
    size = p.size
    result = np.zeros(6, dtype=np.float64)
    if size == 0 or p.size != m.size or size <= window_steps:
        return result
    valid_price = np.isfinite(p) & np.isfinite(m) & (p >= min_price) & (p <= max_price)
    cumulative = np.concatenate(([0], np.cumsum(valid_price.astype(np.int64))))
    starts = np.arange(0, size - window_steps, window_steps, dtype=np.int64)
    if starts.size == 0:
        return result
    fair_starts = starts - lag_steps
    fair_ends = starts + window_steps - lag_steps
    bounds_ok = (fair_starts >= 0) & (fair_ends < size) & (starts + window_steps < size)
    starts = starts[bounds_ok]
    fair_starts = fair_starts[bounds_ok]
    fair_ends = fair_ends[bounds_ok]
    if starts.size == 0:
        return result
    pm_counts = cumulative[starts + window_steps + 1] - cumulative[starts]
    fair_counts = cumulative[fair_ends + 1] - cumulative[fair_starts]
    ok = (pm_counts == window_steps + 1) & (fair_counts == window_steps + 1)
    if not np.any(ok):
        return result
    starts = starts[ok]
    fair_starts = fair_starts[ok]
    fair_ends = fair_ends[ok]
    x = p[fair_ends] - p[fair_starts]
    y = m[starts + window_steps] - m[starts]
    result[0] = float(x.size)
    result[1] = float(np.sum(x))
    result[2] = float(np.sum(y))
    result[3] = float(np.sum(x * x))
    result[4] = float(np.sum(y * y))
    result[5] = float(np.sum(x * y))
    return result


def regression_from_sums(sums: np.ndarray) -> RegressionResult:
    count = float(sums[0])
    windows = int(round(count))
    if count < 2:
        return RegressionResult(beta=None, r2=None, windows=windows, sums=sums)
    sx, sy, sxx, syy, sxy = (float(value) for value in sums[1:6])
    var_x = sxx - sx * sx / count
    var_y = syy - sy * sy / count
    cov = sxy - sx * sy / count
    if var_x <= 0:
        return RegressionResult(beta=None, r2=None, windows=windows, sums=sums)
    beta = cov / var_x
    r2: float | None
    if var_y > 0:
        r2 = cov * cov / (var_x * var_y)
        r2 = min(1.0, max(0.0, r2))
    else:
        r2 = None
    return RegressionResult(beta=beta, r2=r2, windows=windows, sums=sums)


def reach_analysis(
    grid_ts_ms: np.ndarray,
    spot: np.ndarray,
    p_fair: np.ndarray,
    pm_mid: np.ndarray,
    *,
    jump_threshold: float = JUMP_SPOT_THRESHOLD,
    pfair_min_change: float = JUMP_PFAIR_MIN_CHANGE,
    reach_fraction: float = REACH_FRACTION,
    window_ms: int = REACH_WINDOW_MS,
    dedupe_ms: int = REACH_DEDUPE_MS,
    jump_window_ms: int = JUMP_WINDOW_MS,
    grid_ms: int = GRID_MS,
) -> ReachResult:
    """Time until the PM mid covers half of the fair move after a spot jump."""
    ts = np.asarray(grid_ts_ms, dtype=np.int64)
    s = np.asarray(spot, dtype=np.float64)
    p = np.asarray(p_fair, dtype=np.float64)
    m = np.asarray(pm_mid, dtype=np.float64)
    size = ts.size
    if size == 0 or s.size != size or p.size != size or m.size != size:
        return ReachResult(events=0)
    jump_steps = max(1, int(round(jump_window_ms / grid_ms)))
    window_steps = int(round(window_ms / grid_ms))
    if size <= 2 * jump_steps:
        return ReachResult(events=0)

    reached: list[float] = []
    censored = 0
    events = 0
    next_allowed_ms: int | None = None
    for index in range(jump_steps, size - jump_steps):
        ts_ms = int(ts[index])
        if next_allowed_ms is not None and ts_ms < next_allowed_ms:
            continue
        spot_now = s[index]
        spot_prev = s[index - jump_steps]
        if not (
            math.isfinite(spot_now) and math.isfinite(spot_prev) and spot_now > 0 and spot_prev > 0
        ):
            continue
        move = abs(spot_now / spot_prev - 1.0)
        if move <= jump_threshold:
            continue
        p_before = p[index - jump_steps]
        p_after = p[index + jump_steps]
        if not (math.isfinite(p_before) and math.isfinite(p_after)):
            continue
        fair_move = p_after - p_before
        if abs(fair_move) < pfair_min_change:
            continue
        baseline = m[index - jump_steps]
        if not math.isfinite(baseline):
            continue
        events += 1
        next_allowed_ms = ts_ms + dedupe_ms
        direction = 1.0 if fair_move > 0 else -1.0
        target = reach_fraction * abs(fair_move)
        last_index = min(size - 1, index + window_steps)
        hit_ms: float | None = None
        for future in range(index, last_index + 1):
            value = m[future]
            if not math.isfinite(value):
                continue
            if direction * (value - baseline) >= target:
                hit_ms = float(ts[future] - ts_ms)
                break
        if hit_ms is None:
            censored += 1
        else:
            reached.append(hit_ms)
    return ReachResult(events=events, reached_ms=reached, censored=censored)


def analyze_leadlag(
    grid_ts_ms: np.ndarray,
    spot: np.ndarray,
    p_fair: np.ndarray,
    pm_mid: np.ndarray,
    *,
    pm_changes: int,
    has_book: bool = True,
    min_price: float = MIN_PRICE,
    max_price: float = MAX_PRICE,
    min_pm_changes: int = MIN_PM_CHANGES,
    jump_threshold: float = JUMP_SPOT_THRESHOLD,
    pfair_min_change: float = JUMP_PFAIR_MIN_CHANGE,
    reach_fraction: float = REACH_FRACTION,
    reach_window_ms: int = REACH_WINDOW_MS,
    reach_dedupe_ms: int = REACH_DEDUPE_MS,
    max_lag_ms: int = MAX_LAG_STEPS * GRID_MS,
) -> LeadLagResult:
    max_lag_steps = int(round(max_lag_ms / GRID_MS))
    sums_100 = diff_sums(
        p_fair,
        pm_mid,
        diff_steps=1,
        max_lag_steps=max_lag_steps,
        min_price=min_price,
        max_price=max_price,
    )
    sums_1s = diff_sums(
        p_fair,
        pm_mid,
        diff_steps=max(1, int(round(1_000 / GRID_MS))),
        max_lag_steps=max_lag_steps,
        min_price=min_price,
        max_price=max_price,
    )
    hundred = curve_from_sums(sums_100, max_lag_steps=max_lag_steps)
    one_sec = curve_from_sums(sums_1s, max_lag_steps=max_lag_steps)
    if hundred.peak_lag_ms is not None:
        lag_steps = int(round(hundred.peak_lag_ms / GRID_MS))
        reg_sums = regression_sums(
            p_fair,
            pm_mid,
            lag_steps,
            min_price=min_price,
            max_price=max_price,
        )
    else:
        reg_sums = np.zeros(6, dtype=np.float64)
    regression = regression_from_sums(reg_sums)
    reach = reach_analysis(
        grid_ts_ms,
        spot,
        p_fair,
        pm_mid,
        jump_threshold=jump_threshold,
        pfair_min_change=pfair_min_change,
        reach_fraction=reach_fraction,
        window_ms=reach_window_ms,
        dedupe_ms=reach_dedupe_ms,
    )
    if not has_book:
        sufficient = False
        reason: str | None = "no_book"
    elif pm_changes < min_pm_changes:
        sufficient = False
        reason = "few_pm_changes"
    elif hundred.peak_lag_ms is None:
        sufficient = False
        reason = "no_valid_samples"
    else:
        sufficient = True
        reason = None
    return LeadLagResult(
        pm_changes=pm_changes,
        sufficient=sufficient,
        reason=reason,
        hundred_ms=hundred,
        one_sec=one_sec,
        regression=regression,
        reach=reach,
    )


def aggregate_leadlag(results: list[LeadLagResult]) -> dict[str, Any]:
    """Pool sufficient markets into one curve, regression and reach summary."""
    sufficient = [result for result in results if result.sufficient]
    sums_100 = empty_sums()
    sums_1s = empty_sums()
    reg_sums = np.zeros(6, dtype=np.float64)
    reached: list[float] = []
    censored = 0
    events = 0
    for result in sufficient:
        sums_100 += result.hundred_ms.sums
        sums_1s += result.one_sec.sums
        reg_sums += result.regression.sums
        reached.extend(result.reach.reached_ms)
        censored += result.reach.censored
        events += result.reach.events
    hundred = curve_from_sums(sums_100)
    one_sec = curve_from_sums(sums_1s)
    regression = regression_from_sums(reg_sums)
    reach = ReachResult(events=events, reached_ms=reached, censored=censored).summary()
    return {
        "markets_included": len(sufficient),
        "markets_excluded": len(results) - len(sufficient),
        "peak_lag_ms": hundred.peak_lag_ms,
        "peak_corr": hundred.peak_corr,
        "lag0_corr": hundred.lag0_corr,
        "curve": hundred.curve.tolist(),
        "r2": regression.r2,
        "beta": regression.beta,
        "hundred_ms": hundred.to_dict(),
        "one_sec": one_sec.to_dict(),
        "regression": regression.to_dict(),
        "reach": reach,
    }
