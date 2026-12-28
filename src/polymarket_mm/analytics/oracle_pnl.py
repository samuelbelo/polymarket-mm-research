"""Market making scenario execution and aggregation for the oracle report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from polymarket_mm.analytics.oracle_data import OracleMarketInfo
from polymarket_mm.oracle.types import FeeSchedule
from polymarket_mm.simulator.oracle_sim import (
    FairSeries,
    MarketSimResult,
    OracleSimConfig,
    SimMarket,
    run_market,
)

DEFAULT_LATENCIES = (100, 15)
DEFAULT_HALF_SPREADS = (0.005, 0.01, 0.02, 0.03)
DEFAULT_MARKOUT_HORIZONS_MS = (5_000, 30_000, 300_000)
STRESS_IV_SCALES = (0.9, 1.1)

SCALAR_SUM_FIELDS = (
    "fills_count",
    "buy_shares",
    "sell_shares",
    "volume_usd",
    "orders_posted",
    "orders_cancelled",
    "orders_rejected_post_only",
    "orders_failed",
    "remainders_discarded",
    "spread_captured_usd",
    "maker_fees_usd",
    "taker_fees_usd",
    "reward_usd",
    "inventory_end",
    "hedge_pnl",
    "hedge_fees",
    "hedge_trades",
    "pnl_marked",
    "pnl_liquidated",
    "pnl_net",
    "pnl_net_hedged",
    "quoted_ms",
)


def sim_market_from_info(info: OracleMarketInfo) -> SimMarket:
    return SimMarket(
        condition_id=info.condition_id,
        tick_size=info.tick_size,
        min_order_size=info.min_order_size,
        fee=FeeSchedule(
            rate=info.fee_rate,
            exponent=info.fee_exponent,
            taker_only=info.fee_taker_only,
        ),
        expiry_ts_ms=info.expiry_ts_ms,
        reward_daily_usd=info.reward_daily_usd,
        rewards_min_size=info.rewards_min_size,
        rewards_max_spread=info.rewards_max_spread,
    )


def build_sim_config(
    *,
    capital: float,
    latency_ms: int,
    half_spread: float,
    hedge: bool,
    queue_mode: str,
    reward_multiplier: float,
    markout_horizons_ms: tuple[int, ...],
    inventory_skew: float = 0.01,
    requote_ticks: float = 2.0,
    min_requote_interval_ms: int = 200,
    min_edge_price: float = 0.02,
    stop_before_expiry_ms: int = 120_000,
    hedge_fee_rate: float = 0.0005,
    hedge_rebalance_usd: float = 50.0,
) -> OracleSimConfig:
    max_inventory_usd = capital / 3.0
    order_notional_usd = max_inventory_usd / 2.0
    return OracleSimConfig(
        half_spread=half_spread,
        inventory_skew=inventory_skew,
        order_notional_usd=order_notional_usd,
        max_inventory_usd=max_inventory_usd,
        latency_ms=latency_ms,
        requote_ticks=requote_ticks,
        min_requote_interval_ms=min_requote_interval_ms,
        min_edge_price=min_edge_price,
        stop_before_expiry_ms=stop_before_expiry_ms,
        queue_mode=queue_mode,
        reward_multiplier=reward_multiplier,
        markout_horizons_ms=markout_horizons_ms,
        hedge=hedge,
        hedge_fee_rate=hedge_fee_rate,
        hedge_rebalance_usd=hedge_rebalance_usd,
    )


def run_sim_scenario_result(
    market: SimMarket,
    sim_config: OracleSimConfig,
    grid_ts_ms: np.ndarray,
    p_fair_sim: np.ndarray,
    spot: np.ndarray,
    delta: np.ndarray,
    books: Sequence[Any],
    trades: Sequence[Any],
    resolution: float | None,
    pnl_bucket_ms: int | None = None,
) -> MarketSimResult:
    fair = FairSeries(
        ts_ms=grid_ts_ms,
        p_fair=p_fair_sim,
        spot=spot,
        delta=delta,
    )
    return run_market(
        market,
        sim_config,
        fair,
        books,
        trades,
        start_ms=int(grid_ts_ms[0]),
        end_ms=int(grid_ts_ms[-1]),
        resolution=resolution,
        pnl_bucket_ms=pnl_bucket_ms,
    )


def run_sim_scenario(
    market: SimMarket,
    sim_config: OracleSimConfig,
    grid_ts_ms: np.ndarray,
    p_fair_sim: np.ndarray,
    spot: np.ndarray,
    delta: np.ndarray,
    books: Sequence[Any],
    trades: Sequence[Any],
    resolution: float | None,
    pnl_bucket_ms: int | None = None,
) -> dict[str, Any]:
    return run_sim_scenario_result(
        market,
        sim_config,
        grid_ts_ms,
        p_fair_sim,
        spot,
        delta,
        books,
        trades,
        resolution,
        pnl_bucket_ms=pnl_bucket_ms,
    ).to_dict()


def stress_specs(latency_ms: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "reward_zero",
            "params": {"reward_multiplier": 0.0},
            "iv_scale": 1.0,
        },
        {
            "name": "latency_x2",
            "params": {"latency_ms": latency_ms * 2},
            "iv_scale": 1.0,
        },
        {
            "name": "queue_worse",
            "params": {"queue_mode": "worse"},
            "iv_scale": 1.0,
        },
        {
            "name": "iv_low",
            "params": {},
            "iv_scale": 0.9,
        },
        {
            "name": "iv_high",
            "params": {},
            "iv_scale": 1.1,
        },
    ]


def aggregate_scenario_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum per-market simulator results and recompute per-share markouts."""
    totals: dict[str, Any] = {field: 0.0 for field in SCALAR_SUM_FIELDS}
    daily: dict[str, float] = {}
    markout_usd: dict[str, float] = {}
    adverse_selection_usd: dict[str, float] = {}
    quoted_markets = 0
    filled_markets = 0
    short_liquidation = 0
    resolved_markets = 0
    for row in rows:
        for field in SCALAR_SUM_FIELDS:
            value = row.get(field)
            if value is not None:
                totals[field] += float(value)
        for day, value in row.get("daily_pnl", {}).items():
            daily[str(day)] = daily.get(str(day), 0.0) + float(value)
        for key, value in row.get("markout_usd", {}).items():
            markout_usd[str(key)] = markout_usd.get(str(key), 0.0) + float(value)
        for key, value in row.get("adverse_selection_usd", {}).items():
            adverse_selection_usd[str(key)] = adverse_selection_usd.get(str(key), 0.0) + float(
                value
            )
        if float(row.get("quoted_ms", 0.0)) > 0:
            quoted_markets += 1
        if int(row.get("fills_count", 0)) > 0:
            filled_markets += 1
        if row.get("liquidation_depth_short"):
            short_liquidation += 1
        if row.get("resolved"):
            resolved_markets += 1

    totals["fills_count"] = int(round(totals["fills_count"]))
    totals["orders_posted"] = int(round(totals["orders_posted"]))
    totals["orders_cancelled"] = int(round(totals["orders_cancelled"]))
    totals["orders_rejected_post_only"] = int(round(totals["orders_rejected_post_only"]))
    totals["orders_failed"] = int(round(totals["orders_failed"]))
    totals["remainders_discarded"] = int(round(totals["remainders_discarded"]))
    totals["hedge_trades"] = int(round(totals["hedge_trades"]))
    totals["quoted_ms"] = int(round(totals["quoted_ms"]))
    totals["markout_usd"] = dict(sorted(markout_usd.items()))
    totals["adverse_selection_usd"] = dict(sorted(adverse_selection_usd.items()))
    total_shares = float(totals["buy_shares"]) + float(totals["sell_shares"])
    totals["markout_per_share"] = {
        key: (value / total_shares if total_shares > 0 else 0.0)
        for key, value in sorted(totals["markout_usd"].items())
    }
    totals["daily_pnl"] = dict(sorted(daily.items()))
    totals["markets"] = len(rows)
    totals["quoted_markets"] = quoted_markets
    totals["filled_markets"] = filled_markets
    totals["liquidation_depth_short_markets"] = short_liquidation
    totals["resolved_markets"] = resolved_markets
    totals["filled_fraction_of_quoted"] = (
        filled_markets / quoted_markets if quoted_markets > 0 else None
    )
    totals["filled_fraction_of_markets"] = filled_markets / len(rows) if rows else None
    return totals
