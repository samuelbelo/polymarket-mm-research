"""Calibration, resolution and implied-vol diagnostics for the oracle report."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from polymarket_mm.oracle.fair import digital_above, norm_cdf

BUCKET_LABELS = (">6h", "1h-6h", "10min-1h", "<10min")
HOUR_MS = 3_600_000
SIX_HOURS_MS = 6 * HOUR_MS
TEN_MIN_MS = 600_000
LOGLOSS_CLIP = 1e-4


def bucket_for_tte(tte_ms: int | float) -> str:
    """Time-to-expiry bucket label for a positive remaining time."""
    if tte_ms > SIX_HOURS_MS:
        return ">6h"
    if tte_ms > HOUR_MS:
        return "1h-6h"
    if tte_ms > TEN_MIN_MS:
        return "10min-1h"
    return "<10min"


def resolve_outcome(
    resolved_outcome: str | None,
    binance_close: float | None,
    strike: float,
) -> tuple[float | None, str | None, bool]:
    """Return (y, source, mismatch) for one market.

    resolved_outcome wins when present. binance_close is the fallback. A
    mismatch is reported when both sources exist and disagree.
    """
    outcome = None if resolved_outcome is None else str(resolved_outcome).strip().lower()
    y_resolved: float | None = None
    if outcome == "yes":
        y_resolved = 1.0
    elif outcome == "no":
        y_resolved = 0.0
    close_valid = (
        binance_close is not None
        and math.isfinite(float(binance_close))
        and math.isfinite(strike)
        and strike > 0
    )
    y_close: float | None = None
    if close_valid:
        y_close = 1.0 if float(binance_close) > strike else 0.0
    mismatch = y_resolved is not None and y_close is not None and abs(y_resolved - y_close) > 0.5
    if y_resolved is not None:
        return y_resolved, "resolved", mismatch
    if y_close is not None:
        return y_close, "binance_close", False
    return None, None, False


def _loss_terms(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, LOGLOSS_CLIP, 1.0 - LOGLOSS_CLIP)
    return -(outcomes * np.log(clipped) + (1.0 - outcomes) * np.log(1.0 - clipped))


def empty_raw() -> dict[str, float]:
    return {
        "count": 0.0,
        "sq_fair": 0.0,
        "sq_pm": 0.0,
        "ll_fair": 0.0,
        "ll_pm": 0.0,
    }


def accumulate_raw(
    raw: dict[str, float],
    probs_fair: np.ndarray,
    probs_pm: np.ndarray,
    outcomes: np.ndarray,
) -> None:
    if probs_fair.size == 0:
        return
    raw["count"] += float(probs_fair.size)
    raw["sq_fair"] += float(np.sum((probs_fair - outcomes) ** 2))
    raw["sq_pm"] += float(np.sum((probs_pm - outcomes) ** 2))
    raw["ll_fair"] += float(np.sum(_loss_terms(probs_fair, outcomes)))
    raw["ll_pm"] += float(np.sum(_loss_terms(probs_pm, outcomes)))


def raw_averages(raw: Mapping[str, float]) -> dict[str, Any]:
    count = float(raw["count"])
    if count <= 0:
        return {
            "samples": 0,
            "brier_fair": None,
            "brier_pm": None,
            "logloss_fair": None,
            "logloss_pm": None,
        }
    return {
        "samples": int(round(count)),
        "brier_fair": float(raw["sq_fair"]) / count,
        "brier_pm": float(raw["sq_pm"]) / count,
        "logloss_fair": float(raw["ll_fair"]) / count,
        "logloss_pm": float(raw["ll_pm"]) / count,
    }


def calibration_stats(
    samples: Sequence[tuple[int, float, float]],
    y: float,
    expiry_ms: int,
) -> dict[str, Any]:
    """Brier and log-loss per market and per time-to-expiry bucket.

    samples are (ts_ms, p_fair, pm_mid) for every 60 s sample where both prices
    exist. Returns public averages plus raw accumulators for pooling.
    """
    raw_all = empty_raw()
    raw_buckets = {label: empty_raw() for label in BUCKET_LABELS}
    grouped: dict[str, list[tuple[float, float]]] = {label: [] for label in BUCKET_LABELS}
    for ts_ms, p_fair, pm_mid in samples:
        tte = expiry_ms - ts_ms
        if tte <= 0:
            continue
        label = bucket_for_tte(tte)
        grouped[label].append((p_fair, pm_mid))
    outcomes_all: list[float] = []
    fair_all: list[float] = []
    pm_all: list[float] = []
    for label in BUCKET_LABELS:
        rows = grouped[label]
        if not rows:
            continue
        fair_arr = np.asarray([row[0] for row in rows], dtype=np.float64)
        pm_arr = np.asarray([row[1] for row in rows], dtype=np.float64)
        out_arr = np.full(fair_arr.size, float(y), dtype=np.float64)
        accumulate_raw(raw_buckets[label], fair_arr, pm_arr, out_arr)
        accumulate_raw(raw_all, fair_arr, pm_arr, out_arr)
        fair_all.extend(fair_arr.tolist())
        pm_all.extend(pm_arr.tolist())
        outcomes_all.extend(out_arr.tolist())
    public = raw_averages(raw_all)
    bucket_public = {label: raw_averages(raw_buckets[label]) for label in BUCKET_LABELS}
    return {
        "samples": public["samples"],
        "brier_fair": public["brier_fair"],
        "brier_pm": public["brier_pm"],
        "logloss_fair": public["logloss_fair"],
        "logloss_pm": public["logloss_pm"],
        "buckets": bucket_public,
        "raw": {"all": raw_all, "buckets": raw_buckets},
    }


def implied_sigma_digital(
    price: float,
    spot: float,
    strike: float,
    t_years: float,
) -> float | None:
    """Invert price = N(d2) for the smallest annualized positive sigma.

    Returns None when price, spot, strike or time is invalid or when no root
    exists. For out-of-the-money strikes N(d2) is not monotone in sigma and
    there can be two roots. The smaller sigma branch is returned.
    """
    if not (
        math.isfinite(price)
        and 0.0 < price < 1.0
        and math.isfinite(spot)
        and spot > 0
        and math.isfinite(strike)
        and strike > 0
        and math.isfinite(t_years)
        and t_years > 0
    ):
        return None
    log_ratio = math.log(spot / strike)

    def f(x: float) -> float:
        if x <= 0:
            return (-1.0 if log_ratio < 0 else 1.0) - price
        return norm_cdf(log_ratio / x - 0.5 * x) - price

    if log_ratio >= 0:
        if log_ratio == 0.0 and price >= 0.5:
            return None
        x_lo = 1e-12
        if f(x_lo) <= 0:
            x_lo = 1e-15
            if f(x_lo) <= 0:
                return None
        x_hi = 1.0
        for _ in range(60):
            if f(x_hi) < 0:
                break
            x_hi *= 2.0
        else:
            return None
        if f(x_hi) >= 0:
            return None
        for _ in range(90):
            mid = 0.5 * (x_lo + x_hi)
            if f(mid) > 0:
                x_lo = mid
            else:
                x_hi = mid
        sigma = 0.5 * (x_lo + x_hi) / math.sqrt(t_years)
        return sigma if math.isfinite(sigma) and sigma > 0 else None

    x_peak = math.sqrt(2.0 * abs(log_ratio))
    peak_value = f(x_peak)
    if peak_value < -1e-14:
        return None
    if peak_value <= 1e-14:
        sigma_peak = x_peak / math.sqrt(t_years)
        recovered = digital_above(spot, strike, sigma_peak, t_years)
        if abs(recovered - price) <= 1e-6:
            return sigma_peak
        return None
    x_lo = 1e-12
    if f(x_lo) >= 0:
        return None
    x_hi = x_peak
    for _ in range(90):
        mid = 0.5 * (x_lo + x_hi)
        if f(mid) < 0:
            x_lo = mid
        else:
            x_hi = mid
    sigma = 0.5 * (x_lo + x_hi) / math.sqrt(t_years)
    return sigma if math.isfinite(sigma) and sigma > 0 else None


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _diagnostic_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sigma_pm = [
        float(row["sigma_pm"])
        for row in rows
        if math.isfinite(float(row["sigma_pm"])) and float(row["sigma_pm"]) > 0
    ]
    sigma_model = [
        float(row["sigma_model"])
        for row in rows
        if math.isfinite(float(row["sigma_model"])) and float(row["sigma_model"]) > 0
    ]
    ratios = [
        float(row["sigma_pm"]) / float(row["sigma_model"])
        for row in rows
        if math.isfinite(float(row["sigma_pm"]))
        and math.isfinite(float(row["sigma_model"]))
        and float(row["sigma_pm"]) > 0
        and float(row["sigma_model"]) > 0
    ]
    realized = [
        float(row["realized"])
        for row in rows
        if row.get("realized") is not None and math.isfinite(float(row["realized"]))
    ]
    return {
        "samples": len([row for row in rows if float(row["sigma_pm"]) > 0]),
        "sigma_pm_median": _median(sigma_pm),
        "sigma_model_median": _median(sigma_model),
        "ratio_median": _median(ratios),
        "realized_median": _median(realized),
    }


def summarize_iv_diagnostic(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate implied PM sigma diagnostics by bucket and asset."""
    by_bucket_asset: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        label: {} for label in BUCKET_LABELS
    }
    by_asset: dict[str, list[Mapping[str, Any]]] = {}
    for row in samples:
        bucket = str(row["bucket"])
        asset = str(row["asset"])
        by_bucket_asset.setdefault(bucket, {}).setdefault(asset, []).append(row)
        by_asset.setdefault(asset, []).append(row)
    buckets_out: dict[str, Any] = {}
    for label in BUCKET_LABELS:
        assets = by_bucket_asset.get(label, {})
        rows_all = [row for rows in assets.values() for row in rows]
        bucket_summary = _diagnostic_group(rows_all)
        bucket_summary["by_asset"] = {
            asset: _diagnostic_group(rows) for asset, rows in sorted(assets.items())
        }
        buckets_out[label] = bucket_summary
    assets_out = {asset: _diagnostic_group(rows) for asset, rows in sorted(by_asset.items())}
    return {
        "total": _diagnostic_group(list(samples)),
        "_by_bucket": buckets_out,
        "by_asset": assets_out,
    }


def finalize_iv_diagnostic(summary: dict[str, Any]) -> dict[str, Any]:
    """Move the internal bucket mapping to the public by_bucket key."""
    return {
        "total": summary["total"],
        "by_bucket": summary["_by_bucket"],
        "by_asset": summary["by_asset"],
    }
