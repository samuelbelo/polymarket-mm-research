"""Phase 3 oracle report: lead-lag, calibration, market making P&L and verdict.

All analyses run offline over the recorded SQLite database. The report never
touches the network and never places orders.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console, Group
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text

from polymarket_mm.analytics.oracle_calibration import (
    BUCKET_LABELS,
    bucket_for_tte,
    calibration_stats,
    empty_raw,
    finalize_iv_diagnostic,
    implied_sigma_digital,
    raw_averages,
    resolve_outcome,
    summarize_iv_diagnostic,
)
from polymarket_mm.analytics.oracle_data import (
    GRID_MS,
    AssetCache,
    AssetData,
    OracleMarketInfo,
    fair_check_for_market,
    fair_series_for_market,
    load_asset_data,
    load_market_base,
    table_exists,
)
from polymarket_mm.analytics.oracle_leadlag import (
    LeadLagResult,
    aggregate_leadlag,
    analyze_leadlag,
)
from polymarket_mm.analytics.oracle_pnl import (
    DEFAULT_HALF_SPREADS,
    DEFAULT_LATENCIES,
    DEFAULT_MARKOUT_HORIZONS_MS,
    aggregate_scenario_rows,
    build_sim_config,
    run_sim_scenario,
    run_sim_scenario_result,
    sim_market_from_info,
    stress_specs,
)
from polymarket_mm.oracle.fair import SECONDS_PER_YEAR
from polymarket_mm.simulator.oracle_sim import PnlBucket
from polymarket_mm.storage.db import connect_readonly

DAY_MS = 86_400_000
LAST_CANDLE_MS = 60_000
DIAGNOSTIC_MIN_PM = 0.05
DIAGNOSTIC_MAX_PM = 0.95


@dataclass
class OracleReportConfig:
    capital: float = 150.0
    hedge: bool = False
    markets: list[str] | None = None
    max_markets: int | None = None
    latencies: tuple[int, ...] = DEFAULT_LATENCIES
    half_spreads: tuple[float, ...] = DEFAULT_HALF_SPREADS
    markout_horizons_ms: tuple[int, ...] = DEFAULT_MARKOUT_HORIZONS_MS
    queue_mode: str = "conservative"
    workers: int = 1
    show_progress: bool = True
    min_observed_hours: float = 72.0
    min_peak_lag_ms: float = 300.0
    min_markout_30s_per_share: float = 0.0
    min_positive_markets_fraction: float = 0.60
    min_positive_days_of_three: int = 2
    min_positive_days_fraction: float = 2.0 / 3.0
    min_price: float = 0.05
    max_price: float = 0.95
    min_pm_changes: int = 200
    jump_spot_threshold: float = 0.001
    jump_pfair_min_change: float = 0.005
    reach_fraction: float = 0.5
    reach_window_ms: int = 60_000
    reach_dedupe_ms: int = 60_000
    sample_interval_ms: int = 60_000
    inventory_skew: float = 0.01
    requote_ticks: float = 2.0
    min_requote_interval_ms: int = 200
    min_edge_price: float = 0.02
    stop_before_expiry_ms: int = 120_000
    hedge_fee_rate: float = 0.0005
    hedge_rebalance_usd: float = 50.0


@dataclass(frozen=True, slots=True)
class VerdictThresholds:
    min_observed_hours: float = 72.0
    min_peak_lag_ms: float = 300.0
    min_markout_30s_per_share: float = 0.0
    min_positive_markets_fraction: float = 0.60
    min_positive_days_short: int = 2
    short_days_window: int = 3
    min_positive_days_fraction: float = 2.0 / 3.0


@dataclass(frozen=True, slots=True)
class LatencyMetrics:
    net_pnl_usd: float | None
    markout_30s_per_share: float | None
    positive_days: int
    quoted_markets: int
    positive_markets: int
    filled_markets: int = 0
    markets_total: int = 0


@dataclass(frozen=True, slots=True)
class VerdictDecision:
    verdict: str
    provisional_verdict: str | None
    criteria: dict[str, Any]
    reasons: tuple[str, ...]


@dataclass
class MarketBaseResult:
    condition_id: str
    slug: str
    question: str
    asset: str
    strike: float
    expiry_ts_ms: int
    start_ms: int
    end_ms: int
    grid_points: int
    has_book: bool
    pm_changes: int
    fair_check: dict[str, Any]
    leadlag: LeadLagResult
    calibration_stats: dict[str, Any] | None
    calibration_raw: dict[str, Any] | None
    diagnostic_samples: list[dict[str, Any]]
    resolution: dict[str, Any]
    pnl: dict[str, dict[str, dict[str, Any]]]
    pnl_buckets: dict[str, dict[str, tuple[PnlBucket, ...]]] = field(default_factory=dict)


@dataclass
class MarketStressResult:
    condition_id: str
    results: dict[str, dict[str, dict[str, Any]]]


@dataclass
class OracleReport:
    window_start_ms: int | None
    window_end_ms: int | None
    observed_hours: float
    runtime_sec: float
    markets_total: int
    markets_without_book: int
    capital: float
    hedge: bool
    parameters: dict[str, Any]
    notes: list[str]
    message: str | None
    verdict: str
    provisional_verdict: str | None
    reasons: list[str]
    criteria: dict[str, Any]
    fair_check: dict[str, Any]
    markets: list[dict[str, Any]]
    leadlag: dict[str, Any]
    calibration: dict[str, Any] | None
    iv_diagnostic: dict[str, Any]
    pnl: dict[str, Any]
    stress: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        calibration = self.calibration
        data: dict[str, Any] = {
            "window_start_ms": self.window_start_ms,
            "window_end_ms": self.window_end_ms,
            "observed_hours": self.observed_hours,
            "runtime_sec": self.runtime_sec,
            "markets_total": self.markets_total,
            "markets_without_book": self.markets_without_book,
            "capital": self.capital,
            "hedge": self.hedge,
            "parameters": self.parameters,
            "notes": self.notes,
            "message": self.message,
            "verdict": self.verdict,
            "provisional_verdict": self.provisional_verdict,
            "reasons": self.reasons,
            "criteria": self.criteria,
            "fair_check": self.fair_check,
            "markets": self.markets,
            "leadlag": self.leadlag,
            "calibration": calibration,
            "iv_diagnostic": self.iv_diagnostic,
            "pnl": self.pnl,
            "stress": self.stress,
        }
        return _clean_json(data)


def _clean_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_clean_json(item) for item in value.tolist()]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _half_spread_key(value: float) -> str:
    return f"{float(value):g}"


def _utc_day_iso(day_index: int) -> str:
    return datetime.fromtimestamp(day_index * 86_400, tz=UTC).strftime("%Y-%m-%d")


def _observed_window(conn: sqlite3.Connection) -> tuple[int | None, int | None]:
    bounds: list[tuple[int, int]] = []

    def add(sql: str) -> None:
        try:
            row = conn.execute(sql).fetchone()
        except sqlite3.Error:
            return
        if row is None or row[0] is None or row[1] is None:
            return
        bounds.append((int(row[0]), int(row[1])))

    if table_exists(conn, "sessions"):
        add("SELECT MIN(started_ms), MAX(COALESCE(ended_ms, last_seen_ms)) FROM sessions")
    if table_exists(conn, "feed_events"):
        add("SELECT MIN(ts_ms), MAX(ts_ms) FROM feed_events")
    if table_exists(conn, "book_snapshots"):
        add("SELECT MIN(ts_ms), MAX(ts_ms) FROM book_snapshots")
    if table_exists(conn, "trades"):
        add("SELECT MIN(ts_ms), MAX(ts_ms) FROM trades")
    if table_exists(conn, "fair_values"):
        add("SELECT MIN(ts_ms), MAX(ts_ms) FROM fair_values")
    if table_exists(conn, "deribit_iv"):
        add("SELECT MIN(ts_ms), MAX(ts_ms) FROM deribit_iv")
    if table_exists(conn, "binance_ticks"):
        try:
            row = conn.execute("SELECT MIN(recv_ns), MAX(recv_ns) FROM binance_ticks").fetchone()
        except sqlite3.Error:
            row = None
        if row is not None and row[0] is not None and row[1] is not None:
            bounds.append((int(row[0]) // 1_000_000, int(row[1]) // 1_000_000))
    if not bounds:
        return None, None
    return min(item[0] for item in bounds), max(item[1] for item in bounds)


def _counts_by(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    values: Sequence[str],
) -> dict[str, int]:
    if not values or not table_exists(conn, table):
        return {}
    counts: dict[str, int] = {}
    unique = list(dict.fromkeys(values))
    for start in range(0, len(unique), 500):
        chunk = unique[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT {column}, COUNT(*) FROM {table} "
            f"WHERE {column} IN ({placeholders}) GROUP BY {column}",
            tuple(chunk),
        ).fetchall()
        for row in rows:
            counts[str(row[0])] = int(row[1])
    return counts


def observed_window(conn: sqlite3.Connection) -> tuple[int | None, int | None]:
    """Public wrapper for the observed database time window."""
    return _observed_window(conn)


def scan_markets(conn: sqlite3.Connection, config: OracleReportConfig) -> list[OracleMarketInfo]:
    """Public wrapper for scanning and filtering oracle markets."""
    return _scan_markets(conn, config)


def _scan_markets(conn: sqlite3.Connection, config: OracleReportConfig) -> list[OracleMarketInfo]:
    if not table_exists(conn, "oracle_markets"):
        return []
    rows = conn.execute(
        "SELECT * FROM oracle_markets ORDER BY expiry_ts_ms, condition_id"
    ).fetchall()
    infos = [OracleMarketInfo.from_row(row) for row in rows]
    if config.markets:
        wanted = {item.strip() for item in config.markets if item and item.strip()}
        if wanted:
            infos = [info for info in infos if info.condition_id in wanted or info.slug in wanted]
    if config.max_markets is not None and len(infos) > config.max_markets:
        snapshot_counts = _counts_by(
            conn, "book_snapshots", "asset_id", [info.yes_token for info in infos]
        )
        trade_counts = _counts_by(
            conn, "trades", "condition_id", [info.condition_id for info in infos]
        )
        fair_counts = _counts_by(
            conn, "fair_values", "condition_id", [info.condition_id for info in infos]
        )

        def score(info: OracleMarketInfo) -> int:
            return (
                snapshot_counts.get(info.yes_token, 0)
                + trade_counts.get(info.condition_id, 0)
                + fair_counts.get(info.condition_id, 0)
            )

        scored = sorted(
            infos,
            key=lambda info: (-score(info), info.expiry_ts_ms, info.condition_id),
        )
        infos = scored[: config.max_markets]
    return infos


def _resolution_info(info: OracleMarketInfo) -> dict[str, Any]:
    y, source, mismatch = resolve_outcome(info.resolved_outcome, info.binance_close, info.strike)
    return {"y": y, "resolution_source": source, "mismatch": mismatch}


def _process_market_base(
    conn: sqlite3.Connection,
    info: OracleMarketInfo,
    get_asset: Callable[[str], AssetData],
    config: OracleReportConfig,
    *,
    pnl_bucket_ms: int | None = None,
) -> MarketBaseResult | None:
    asset = get_asset(info.asset)
    base = load_market_base(conn, info, asset)
    if base is None:
        return None
    fair_check = fair_check_for_market(base, asset)
    evaluation, p_fair_sim = fair_series_for_market(base, asset, 1.0)
    leadlag = analyze_leadlag(
        base.grid_ts_ms,
        base.spot,
        evaluation.p_fair,
        base.pm_mid,
        pm_changes=base.pm_changes,
        has_book=base.has_book,
        min_price=config.min_price,
        max_price=config.max_price,
        min_pm_changes=config.min_pm_changes,
        jump_threshold=config.jump_spot_threshold,
        pfair_min_change=config.jump_pfair_min_change,
        reach_fraction=config.reach_fraction,
        reach_window_ms=config.reach_window_ms,
        reach_dedupe_ms=config.reach_dedupe_ms,
    )
    resolution = _resolution_info(info)
    y = resolution["y"]

    step = max(1, int(round(config.sample_interval_ms / GRID_MS)))
    sample_indices = np.arange(0, base.grid_ts_ms.size, step, dtype=np.int64)
    sample_ts = base.grid_ts_ms[sample_indices]
    sample_p_fair = evaluation.p_fair[sample_indices]
    sample_pm = base.pm_mid[sample_indices]
    sample_spot = base.spot[sample_indices]
    sample_sigma = evaluation.sigma[sample_indices]
    sample_realized = asset.realized_vol_at(sample_ts)
    valid_sample = (
        (sample_ts < info.expiry_ts_ms) & np.isfinite(sample_p_fair) & np.isfinite(sample_pm)
    )
    calibration: dict[str, Any] | None = None
    calibration_raw: dict[str, Any] | None = None
    samples: list[tuple[int, float, float]] = []
    diagnostic_samples: list[dict[str, Any]] = []
    for offset in np.flatnonzero(valid_sample).tolist():
        ts_ms = int(sample_ts[offset])
        p_fair_value = float(sample_p_fair[offset])
        pm_value = float(sample_pm[offset])
        samples.append((ts_ms, p_fair_value, pm_value))
        tte_ms = int(info.expiry_ts_ms - ts_ms)
        if tte_ms <= LAST_CANDLE_MS:
            continue
        if not (DIAGNOSTIC_MIN_PM <= pm_value <= DIAGNOSTIC_MAX_PM):
            continue
        spot_value = float(sample_spot[offset])
        sigma_value = float(sample_sigma[offset])
        if not (
            math.isfinite(spot_value)
            and spot_value > 0
            and math.isfinite(sigma_value)
            and sigma_value > 0
        ):
            continue
        sigma_pm = implied_sigma_digital(
            pm_value,
            spot_value,
            info.strike,
            tte_ms / 1000.0 / SECONDS_PER_YEAR,
        )
        if sigma_pm is None:
            continue
        realized_value = float(sample_realized[offset])
        diagnostic_samples.append(
            {
                "asset": info.asset,
                "bucket": bucket_for_tte(tte_ms),
                "sigma_pm": sigma_pm,
                "sigma_model": sigma_value,
                "realized": realized_value if math.isfinite(realized_value) else None,
            }
        )
    if y is not None:
        calibration = calibration_stats(samples, y, info.expiry_ts_ms)
        calibration_raw = calibration.get("raw")
        calibration = {key: value for key, value in calibration.items() if key != "raw"}

    sim_market = sim_market_from_info(info)
    pnl: dict[str, dict[str, dict[str, Any]]] = {}
    pnl_buckets: dict[str, dict[str, tuple[PnlBucket, ...]]] = {}
    for latency in config.latencies:
        latency_key = str(int(latency))
        pnl[latency_key] = {}
        if pnl_bucket_ms is not None:
            pnl_buckets[latency_key] = {}
        for half_spread in config.half_spreads:
            half_key = _half_spread_key(half_spread)
            sim_config = build_sim_config(
                capital=config.capital,
                latency_ms=int(latency),
                half_spread=float(half_spread),
                hedge=config.hedge,
                queue_mode=config.queue_mode,
                reward_multiplier=1.0,
                markout_horizons_ms=config.markout_horizons_ms,
                inventory_skew=config.inventory_skew,
                requote_ticks=config.requote_ticks,
                min_requote_interval_ms=config.min_requote_interval_ms,
                min_edge_price=config.min_edge_price,
                stop_before_expiry_ms=config.stop_before_expiry_ms,
                hedge_fee_rate=config.hedge_fee_rate,
                hedge_rebalance_usd=config.hedge_rebalance_usd,
            )
            if pnl_bucket_ms is None:
                result = run_sim_scenario(
                    sim_market,
                    sim_config,
                    base.grid_ts_ms,
                    p_fair_sim,
                    base.spot,
                    evaluation.delta,
                    base.books,
                    base.trades,
                    y,
                )
            else:
                sim_result = run_sim_scenario_result(
                    sim_market,
                    sim_config,
                    base.grid_ts_ms,
                    p_fair_sim,
                    base.spot,
                    evaluation.delta,
                    base.books,
                    base.trades,
                    y,
                    pnl_bucket_ms=pnl_bucket_ms,
                )
                result = sim_result.to_dict()
                pnl_buckets[latency_key][half_key] = sim_result.pnl_buckets
            pnl[latency_key][half_key] = result

    return MarketBaseResult(
        condition_id=info.condition_id,
        slug=info.slug,
        question=info.question,
        asset=info.asset,
        strike=info.strike,
        expiry_ts_ms=info.expiry_ts_ms,
        start_ms=int(base.grid_ts_ms[0]),
        end_ms=int(base.grid_ts_ms[-1]),
        grid_points=int(base.grid_ts_ms.size),
        has_book=base.has_book,
        pm_changes=base.pm_changes,
        fair_check=fair_check,
        leadlag=leadlag,
        calibration_stats=calibration,
        calibration_raw=calibration_raw,
        diagnostic_samples=diagnostic_samples,
        resolution=resolution,
        pnl=pnl,
        pnl_buckets=pnl_buckets,
    )


def _process_market_stress(
    conn: sqlite3.Connection,
    info: OracleMarketInfo,
    get_asset: Callable[[str], AssetData],
    config: OracleReportConfig,
    best_half_spread: Mapping[str, float],
) -> MarketStressResult | None:
    asset = get_asset(info.asset)
    base = load_market_base(conn, info, asset)
    if base is None:
        return None
    fair_cache: dict[float, tuple[Any, np.ndarray]] = {}

    def get_fair(iv_scale: float) -> tuple[Any, np.ndarray]:
        if iv_scale not in fair_cache:
            fair_cache[iv_scale] = fair_series_for_market(base, asset, iv_scale)
        return fair_cache[iv_scale]

    sim_market = sim_market_from_info(info)
    y, _, _ = resolve_outcome(info.resolved_outcome, info.binance_close, info.strike)
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for latency in config.latencies:
        latency_key = str(int(latency))
        best_h = float(best_half_spread[latency_key])
        latency_results: dict[str, dict[str, Any]] = {}
        for spec in stress_specs(int(latency)):
            params = dict(spec["params"])
            iv_scale = float(spec["iv_scale"])
            evaluation, p_fair_sim = get_fair(iv_scale)
            sim_config = build_sim_config(
                capital=config.capital,
                latency_ms=int(params.get("latency_ms", latency)),
                half_spread=best_h,
                hedge=config.hedge,
                queue_mode=str(params.get("queue_mode", config.queue_mode)),
                reward_multiplier=float(params.get("reward_multiplier", 1.0)),
                markout_horizons_ms=config.markout_horizons_ms,
                inventory_skew=config.inventory_skew,
                requote_ticks=config.requote_ticks,
                min_requote_interval_ms=config.min_requote_interval_ms,
                min_edge_price=config.min_edge_price,
                stop_before_expiry_ms=config.stop_before_expiry_ms,
                hedge_fee_rate=config.hedge_fee_rate,
                hedge_rebalance_usd=config.hedge_rebalance_usd,
            )
            result = run_sim_scenario(
                sim_market,
                sim_config,
                base.grid_ts_ms,
                p_fair_sim,
                base.spot,
                evaluation.delta,
                base.books,
                base.trades,
                y,
            )
            latency_results[str(spec["name"])] = result
        results[latency_key] = latency_results
    return MarketStressResult(condition_id=info.condition_id, results=results)


_WORKER_ASSETS: dict[tuple[str, str, str | None], AssetData] = {}


def _worker_asset(
    conn: sqlite3.Connection,
    db_path: str,
    asset: str,
    cache_token: str | None = None,
) -> AssetData:
    key = (db_path, asset, cache_token)
    data = _WORKER_ASSETS.get(key)
    if data is None:
        # A new token means a new cycle, and entries of older tokens are never
        # read again. Drop them first: each one holds the vol surfaces of its asset.
        stale = [item for item in _WORKER_ASSETS if item[0] == db_path and item[2] != cache_token]
        for item in stale:
            del _WORKER_ASSETS[item]
        if len(_WORKER_ASSETS) >= 9:
            _WORKER_ASSETS.clear()
        data = load_asset_data(conn, asset)
        _WORKER_ASSETS[key] = data
    return data


def compute_market_base(
    db_path: str | Path,
    info: OracleMarketInfo,
    config: OracleReportConfig,
    *,
    pnl_bucket_ms: int | None = None,
    cache_token: str | None = None,
) -> MarketBaseResult | None:
    """Compute one market base result in a worker-safe way.

    The function is picklable for ProcessPoolExecutor on Windows spawn. Each call
    opens its own read-only connection and caches AssetData per asset and database.
    cache_token separates asset caches across incremental live cycles.
    """
    key = str(db_path)
    conn = connect_readonly(key)
    try:
        return _process_market_base(
            conn,
            info,
            lambda asset: _worker_asset(conn, key, asset, cache_token),
            config,
            pnl_bucket_ms=pnl_bucket_ms,
        )
    finally:
        conn.close()


def _worker_base(
    db_path: str,
    info: OracleMarketInfo,
    config: OracleReportConfig,
) -> MarketBaseResult | None:
    return compute_market_base(db_path, info, config)


def _worker_stress(
    db_path: str,
    info: OracleMarketInfo,
    config: OracleReportConfig,
    best_half_spread: Mapping[str, float],
) -> MarketStressResult | None:
    conn = connect_readonly(db_path)
    try:
        return _process_market_stress(
            conn,
            info,
            lambda asset: _worker_asset(conn, db_path, asset),
            config,
            best_half_spread,
        )
    finally:
        conn.close()


def _database_path(conn: sqlite3.Connection) -> str | None:
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error:
        return None
    for row in rows:
        if row[1] == "main":
            path = str(row[2]) if row[2] else ""
            return path or None
    return None


def _rich_progress(config: OracleReportConfig, label: str, total: int) -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=Console(stderr=True),
        transient=True,
        disable=not config.show_progress,
    )


def _run_phase_base(
    conn: sqlite3.Connection,
    infos: list[OracleMarketInfo],
    config: OracleReportConfig,
) -> list[MarketBaseResult | None]:
    if not infos:
        return []
    db_path = _database_path(conn)
    workers = max(1, int(config.workers))
    progress = _rich_progress(config, "base", len(infos))
    results: list[MarketBaseResult | None] = [None] * len(infos)
    with progress:
        task = progress.add_task("Analisando mercados (base)", total=len(infos))
        if workers > 1 and db_path is not None and len(infos) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(infos))) as pool:
                futures = {
                    pool.submit(_worker_base, db_path, info, config): index
                    for index, info in enumerate(infos)
                }
                done = 0
                for future in as_completed(futures):
                    index = futures[future]
                    results[index] = future.result()
                    done += 1
                    label = f"Base mercado {done} de {len(infos)}"
                    progress.update(task, description=label)
                    if not progress.console.is_terminal:
                        progress.console.print(label)
                    progress.advance(task)
        else:
            cache = AssetCache(conn)
            for index, info in enumerate(infos):
                label = f"Base mercado {index + 1} de {len(infos)}"
                progress.update(task, description=label)
                if not progress.console.is_terminal:
                    progress.console.print(label)
                results[index] = _process_market_base(conn, info, cache.get, config)
                progress.advance(task)
    return results


def _run_phase_stress(
    conn: sqlite3.Connection,
    infos: list[OracleMarketInfo],
    config: OracleReportConfig,
    best_half_spread: Mapping[str, float],
) -> list[MarketStressResult | None]:
    if not infos:
        return []
    db_path = _database_path(conn)
    workers = max(1, int(config.workers))
    progress = _rich_progress(config, "stress", len(infos))
    results: list[MarketStressResult | None] = [None] * len(infos)
    with progress:
        task = progress.add_task("Analisando mercados (estresse)", total=len(infos))
        if workers > 1 and db_path is not None and len(infos) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(infos))) as pool:
                futures = {
                    pool.submit(
                        _worker_stress, db_path, info, config, dict(best_half_spread)
                    ): index
                    for index, info in enumerate(infos)
                }
                done = 0
                for future in as_completed(futures):
                    index = futures[future]
                    results[index] = future.result()
                    done += 1
                    label = f"Estresse mercado {done} de {len(infos)}"
                    progress.update(task, description=label)
                    if not progress.console.is_terminal:
                        progress.console.print(label)
                    progress.advance(task)
        else:
            cache = AssetCache(conn)
            for index, info in enumerate(infos):
                label = f"Estresse mercado {index + 1} de {len(infos)}"
                progress.update(task, description=label)
                if not progress.console.is_terminal:
                    progress.console.print(label)
                results[index] = _process_market_stress(
                    conn, info, cache.get, config, best_half_spread
                )
                progress.advance(task)
    return results


def _merge_raw_into(dst: dict[str, float], src: Mapping[str, float]) -> None:
    for key in dst:
        dst[key] += float(src.get(key, 0.0))


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _build_calibration(
    results: list[MarketBaseResult],
    infos: list[OracleMarketInfo],
    diagnostic: dict[str, Any],
) -> dict[str, Any] | None:
    resolved_infos = [info for info in infos if _resolution_info(info)["y"] is not None]
    if not resolved_infos:
        return None
    raw_total = empty_raw()
    raw_buckets = {label: empty_raw() for label in BUCKET_LABELS}
    raw_asset: dict[str, dict[str, float]] = {}
    raw_asset_bucket: dict[str, dict[str, dict[str, float]]] = {}
    market_fair: list[float] = []
    market_pm: list[float] = []
    bucket_market_fair: dict[str, list[float]] = {label: [] for label in BUCKET_LABELS}
    bucket_market_pm: dict[str, list[float]] = {label: [] for label in BUCKET_LABELS}
    bucket_markets: dict[str, int] = {label: 0 for label in BUCKET_LABELS}
    asset_market_fair: dict[str, list[float]] = {}
    asset_market_pm: dict[str, list[float]] = {}
    asset_market_count: dict[str, int] = {}
    asset_bucket_markets: dict[str, dict[str, int]] = {}
    for result in results:
        stats = result.calibration_stats
        raw = result.calibration_raw
        if stats is None or raw is None:
            continue
        asset = result.asset
        raw_asset.setdefault(asset, empty_raw())
        raw_asset_bucket.setdefault(asset, {label: empty_raw() for label in BUCKET_LABELS})
        asset_market_fair.setdefault(asset, [])
        asset_market_pm.setdefault(asset, [])
        asset_market_count.setdefault(asset, 0)
        asset_bucket_markets.setdefault(asset, {label: 0 for label in BUCKET_LABELS})
        if stats["samples"] > 0:
            market_fair.append(float(stats["brier_fair"]))
            market_pm.append(float(stats["brier_pm"]))
            asset_market_fair[asset].append(float(stats["brier_fair"]))
            asset_market_pm[asset].append(float(stats["brier_pm"]))
            asset_market_count[asset] += 1
        _merge_raw_into(raw_total, raw["all"])
        _merge_raw_into(raw_asset[asset], raw["all"])
        for label in BUCKET_LABELS:
            bucket_raw = raw["buckets"][label]
            _merge_raw_into(raw_buckets[label], bucket_raw)
            _merge_raw_into(raw_asset_bucket[asset][label], bucket_raw)
            bucket_stats = stats["buckets"][label]
            if bucket_stats["samples"] > 0:
                bucket_markets[label] += 1
                asset_bucket_markets[asset][label] += 1
                bucket_market_fair[label].append(float(bucket_stats["brier_fair"]))
                bucket_market_pm[label].append(float(bucket_stats["brier_pm"]))

    overall = raw_averages(raw_total)
    overall["markets"] = len(market_fair)
    overall["brier_fair_market_mean"] = _mean(market_fair)
    overall["brier_pm_market_mean"] = _mean(market_pm)
    buckets_out: dict[str, Any] = {}
    for label in BUCKET_LABELS:
        summary = raw_averages(raw_buckets[label])
        summary["markets"] = bucket_markets[label]
        summary["brier_fair_market_mean"] = _mean(bucket_market_fair[label])
        summary["brier_pm_market_mean"] = _mean(bucket_market_pm[label])
        by_asset: dict[str, Any] = {}
        for asset in sorted(raw_asset):
            asset_summary = raw_averages(raw_asset_bucket[asset][label])
            asset_summary["markets"] = asset_bucket_markets[asset][label]
            by_asset[asset] = asset_summary
        summary["by_asset"] = by_asset
        buckets_out[label] = summary
    by_asset_out: dict[str, Any] = {}
    for asset in sorted(raw_asset):
        asset_summary = raw_averages(raw_asset[asset])
        asset_summary["markets"] = asset_market_count[asset]
        asset_summary["brier_fair_market_mean"] = _mean(asset_market_fair[asset])
        asset_summary["brier_pm_market_mean"] = _mean(asset_market_pm[asset])
        by_asset_out[asset] = asset_summary
    mismatch = [
        {
            "condition_id": info.condition_id,
            "slug": info.slug,
            "resolved_outcome": info.resolved_outcome,
            "binance_close": info.binance_close,
            "strike": info.strike,
        }
        for info in infos
        if _resolution_info(info)["mismatch"]
    ]
    return {
        "markets_resolved": len(resolved_infos),
        "markets_with_samples": len(market_fair),
        "brier_market_mean": {
            "fair": overall["brier_fair_market_mean"],
            "pm_mid": overall["brier_pm_market_mean"],
        },
        "logloss_market_mean": {
            "fair": _mean(
                [
                    float(result.calibration_stats["logloss_fair"])
                    for result in results
                    if result.calibration_stats is not None
                    and result.calibration_stats["samples"] > 0
                ]
            ),
            "pm_mid": _mean(
                [
                    float(result.calibration_stats["logloss_pm"])
                    for result in results
                    if result.calibration_stats is not None
                    and result.calibration_stats["samples"] > 0
                ]
            ),
        },
        "overall": overall,
        "buckets": buckets_out,
        "by_asset": by_asset_out,
        "resolution_mismatch": mismatch,
        "iv_diagnostic": diagnostic,
    }


def _go_keys() -> tuple[str, ...]:
    return (
        "peak_lag_ms",
        "markout_30s_per_share",
        "positive_days",
        "positive_markets_fraction",
        "calibration_brier_fair_le_pm",
        "net_pnl_usd",
    )


def _criterion_keys() -> tuple[str, ...]:
    return _go_keys()


def _criterion(
    value: Any,
    threshold: Any,
    passed: bool,
    **extra: Any,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "value": value,
        "threshold": threshold,
        "pass": bool(passed),
    }
    result.update(extra)
    return result


def decide_verdict(
    *,
    observed_hours: float,
    observed_utc_days: int,
    lag_ms: float | None,
    metrics_100: LatencyMetrics,
    metrics_15: LatencyMetrics,
    fair_brier: float | None,
    pm_brier: float | None,
    thresholds: VerdictThresholds | None = None,
) -> VerdictDecision:
    """Apply the phase 3 GO/NO-GO rules and return criteria and reasons."""
    limits = thresholds or VerdictThresholds()

    def latency_criteria(metrics: LatencyMetrics) -> dict[str, Any]:
        lag_pass = lag_ms is not None and lag_ms >= limits.min_peak_lag_ms
        markout_pass = (
            metrics.markout_30s_per_share is not None
            and metrics.markout_30s_per_share >= limits.min_markout_30s_per_share
        )
        days_valid = observed_utc_days > 0 and 0 <= metrics.positive_days <= observed_utc_days
        if observed_utc_days <= limits.short_days_window:
            days_threshold: Any = (
                f"{limits.min_positive_days_short} de {limits.short_days_window} dias UTC"
            )
            days_pass = days_valid and metrics.positive_days >= limits.min_positive_days_short
        else:
            days_threshold = f"{limits.min_positive_days_fraction:.4f} dos dias UTC"
            days_pass = (
                days_valid
                and metrics.positive_days / observed_utc_days
                >= limits.min_positive_days_fraction - 1e-12
            )
        markets_fraction = (
            metrics.positive_markets / metrics.quoted_markets
            if metrics.quoted_markets > 0
            else None
        )
        markets_pass = (
            markets_fraction is not None
            and markets_fraction >= limits.min_positive_markets_fraction - 1e-12
        )
        calibration_pass = (
            fair_brier is not None and pm_brier is not None and fair_brier <= pm_brier
        )
        net_pass = metrics.net_pnl_usd is not None and metrics.net_pnl_usd > 0.0
        return {
            "peak_lag_ms": _criterion(lag_ms, limits.min_peak_lag_ms, lag_pass),
            "markout_30s_per_share": _criterion(
                metrics.markout_30s_per_share,
                limits.min_markout_30s_per_share,
                markout_pass,
            ),
            "positive_days": _criterion(
                metrics.positive_days,
                days_threshold,
                days_pass,
                observed_days=observed_utc_days,
            ),
            "positive_markets_fraction": _criterion(
                markets_fraction,
                limits.min_positive_markets_fraction,
                markets_pass,
                positive_markets=metrics.positive_markets,
                quoted_markets=metrics.quoted_markets,
                filled_markets=metrics.filled_markets,
                markets_total=metrics.markets_total,
                filled_fraction_of_quoted=(
                    metrics.filled_markets / metrics.quoted_markets
                    if metrics.quoted_markets > 0
                    else None
                ),
            ),
            "calibration_brier_fair_le_pm": _criterion(
                (
                    fair_brier - pm_brier
                    if fair_brier is not None and pm_brier is not None
                    else None
                ),
                0.0,
                calibration_pass,
                fair_brier=fair_brier,
                pm_brier=pm_brier,
            ),
            "net_pnl_usd": _criterion(metrics.net_pnl_usd, 0.0, net_pass),
        }

    criteria_100 = latency_criteria(metrics_100)
    criteria_15 = latency_criteria(metrics_15)
    criteria = {"100": criteria_100, "15": criteria_15}
    keys = _go_keys()
    all_100 = all(criteria_100[key]["pass"] for key in keys)
    all_15 = all(criteria_15[key]["pass"] for key in keys)

    def rules() -> tuple[str, list[str]]:
        if lag_ms is not None and lag_ms <= 0.0:
            return "no_go", [
                "Lag de pico agregado <= 0: a Polymarket anda junto ou antes da Binance."
            ]
        if metrics_15.net_pnl_usd is not None and metrics_15.net_pnl_usd < 0.0:
            return "no_go", ["P&L líquido total com 15 ms negativo."]
        if all_100:
            return "go", [
                "Todos os critérios atendidos com latência de 100 ms. "
                "Teste live pequeno: US$ 150, 3 mercados, post-only."
            ]
        if all_15:
            return "go_conditional_aws", [
                "Critérios atendidos apenas com latência de 15 ms. "
                "Exige VPS AWS eu-west-1 + PrivateLink."
            ]
        reasons: list[str] = []
        if not criteria_100["peak_lag_ms"]["pass"]:
            reasons.append("Lag de pico agregado abaixo de 300 ms ou indisponível.")
        if not criteria_100["markout_30s_per_share"]["pass"]:
            if metrics_100.markout_30s_per_share is None:
                reasons.append(
                    "Markout médio de 30 s ausente: sem fills ou horizonte não configurado."
                )
            else:
                reasons.append("Markout médio de 30 s dos fills abaixo de zero.")
        if not criteria_100["positive_days"]["pass"]:
            if observed_utc_days <= 0:
                reasons.append("Sem dias UTC observados para o critério de dias.")
            else:
                reasons.append(
                    f"P&L líquido positivo em {metrics_100.positive_days} de "
                    f"{observed_utc_days} dias UTC."
                )
        if not criteria_100["positive_markets_fraction"]["pass"]:
            if metrics_100.quoted_markets <= 0:
                reasons.append("Nenhum mercado cotado.")
            else:
                fraction = metrics_100.positive_markets / metrics_100.quoted_markets
                reasons.append(
                    f"P&L líquido positivo em {fraction:.1%} dos mercados cotados, abaixo de 60%."
                )
        if not criteria_100["calibration_brier_fair_le_pm"]["pass"]:
            if fair_brier is None or pm_brier is None:
                reasons.append(
                    "Calibração ausente: sem mercado resolvido com amostras para comparar Brier."
                )
            else:
                reasons.append(
                    "Calibração do p_fair pior que o mid da PM no Brier médio por mercado."
                )
        if not criteria_100["net_pnl_usd"]["pass"]:
            if metrics_100.net_pnl_usd is None:
                reasons.append("P&L líquido total ausente.")
            else:
                reasons.append("P&L líquido total com 100 ms não é positivo.")
        if not reasons:
            reasons.append("Critérios não atendidos.")
        return "no_go", reasons

    rule_verdict, rule_reasons = rules()
    if observed_hours < limits.min_observed_hours:
        reasons = [
            f"Dados insuficientes: {observed_hours:.2f} h observadas de "
            f"{limits.min_observed_hours:.0f} h.",
            *rule_reasons,
        ]
        return VerdictDecision(
            verdict="insufficient_data",
            provisional_verdict=rule_verdict,
            criteria=criteria,
            reasons=tuple(reasons),
        )
    return VerdictDecision(
        verdict=rule_verdict,
        provisional_verdict=None,
        criteria=criteria,
        reasons=tuple(rule_reasons),
    )


def _window_days(start_ms: int | None, end_ms: int | None) -> tuple[int, int]:
    if start_ms is None or end_ms is None:
        return 0, 0
    start_day = start_ms // DAY_MS
    end_day = end_ms // DAY_MS
    return start_day, max(0, end_day - start_day + 1)


def _observed_day_labels(start_ms: int | None, end_ms: int | None) -> list[str]:
    if start_ms is None or end_ms is None:
        return []
    start_day = start_ms // DAY_MS
    end_day = end_ms // DAY_MS
    return [_utc_day_iso(day) for day in range(start_day, end_day + 1)]


def _select_best_half_spreads(
    base_results: Sequence[MarketBaseResult],
    config: OracleReportConfig,
) -> dict[str, float]:
    best_h: dict[str, float] = {}
    for latency in config.latencies:
        latency_int = int(latency)
        latency_key = str(latency_int)
        candidates: list[tuple[float, dict[str, Any]]] = []
        for half_spread in config.half_spreads:
            half_key = _half_spread_key(half_spread)
            rows = [
                result.pnl[latency_key][half_key]
                for result in base_results
                if latency_key in result.pnl and half_key in result.pnl[latency_key]
            ]
            candidates.append((float(half_spread), aggregate_scenario_rows(rows)))
        chosen_h, _ = max(
            enumerate(candidates),
            key=lambda item: (float(item[1][1]["pnl_net_hedged"]), -item[0]),
        )[1]
        best_h[latency_key] = float(chosen_h)
    return best_h


def assemble_oracle_report(
    config: OracleReportConfig,
    *,
    window_start_ms: int | None,
    window_end_ms: int | None,
    observed_hours: float,
    infos: Sequence[OracleMarketInfo],
    base_results: Sequence[MarketBaseResult],
    stress_results: Sequence[MarketStressResult | None] | None = None,
    started_at: float | None = None,
) -> OracleReport:
    """Assemble an oracle report from already computed per-market results.

    infos keeps the scanned markets for messages and metadata lookup.
    When stress_results is None stress is skipped and report.stress is empty.
    Otherwise stress_results matches the analyzed markets order and may hold None.
    """
    assembly_started = time.perf_counter() if started_at is None else float(started_at)
    base_results = list(base_results)
    infos_list = list(infos)
    info_by_id = {info.condition_id: info for info in infos_list}
    analyzed_infos: list[OracleMarketInfo] = [
        info_by_id[result.condition_id]
        for result in base_results
        if result.condition_id in info_by_id
    ]

    fair_by_market = {result.condition_id: result.fair_check for result in base_results}
    fair_n = sum(int(item.get("n", 0)) for item in fair_by_market.values())
    if fair_n > 0:
        weighted = sum(
            float(item["mean_abs_diff"]) * int(item["n"])
            for item in fair_by_market.values()
            if item.get("mean_abs_diff") is not None
        )
        max_diffs = [
            float(item["max_abs_diff"])
            for item in fair_by_market.values()
            if item.get("max_abs_diff") is not None
        ]
        fair_check_agg = {
            "n": fair_n,
            "mean_abs_diff": weighted / fair_n,
            "max_abs_diff": max(max_diffs) if max_diffs else None,
            "by_market": fair_by_market,
        }
    else:
        fair_check_agg = {
            "n": 0,
            "mean_abs_diff": None,
            "max_abs_diff": None,
            "by_market": fair_by_market,
        }

    leadlag_agg = aggregate_leadlag([result.leadlag for result in base_results])

    diagnostic_samples = [row for result in base_results for row in result.diagnostic_samples]
    iv_diagnostic = finalize_iv_diagnostic(summarize_iv_diagnostic(diagnostic_samples))
    calibration = _build_calibration(base_results, analyzed_infos, iv_diagnostic)

    totals: dict[tuple[int, float], dict[str, Any]] = {}
    scenario_rows: list[dict[str, Any]] = []
    for latency in config.latencies:
        latency_int = int(latency)
        latency_key = str(latency_int)
        for half_spread in config.half_spreads:
            half_key = _half_spread_key(half_spread)
            rows = [
                result.pnl[latency_key][half_key]
                for result in base_results
                if latency_key in result.pnl and half_key in result.pnl[latency_key]
            ]
            total = aggregate_scenario_rows(rows)
            total["latency_ms"] = latency_int
            total["half_spread"] = float(half_spread)
            totals[(latency_int, float(half_spread))] = total
            scenario_rows.append(total)

    best_h: dict[str, float] = {}
    best_total: dict[str, dict[str, Any]] = {}
    for latency in config.latencies:
        latency_int = int(latency)
        candidates = [(float(h), totals[(latency_int, float(h))]) for h in config.half_spreads]
        chosen_h, chosen_total = max(
            enumerate(candidates),
            key=lambda item: (float(item[1][1]["pnl_net_hedged"]), -item[0]),
        )[1]
        best_h[str(latency_int)] = chosen_h
        best_total[str(latency_int)] = chosen_total

    stress_out: dict[str, Any] = {}
    if stress_results is not None:
        grouped_stress: dict[str, list[MarketStressResult]] = {}
        for result in stress_results:
            if result is None:
                continue
            for latency in config.latencies:
                latency_key = str(int(latency))
                if latency_key in result.results:
                    grouped_stress.setdefault(latency_key, []).append(result)
        for latency in config.latencies:
            latency_int = int(latency)
            latency_key = str(latency_int)
            chosen_h = best_h[latency_key]
            base_pnl = float(best_total[latency_key]["pnl_net_hedged"])
            scenario_entries: list[dict[str, Any]] = []
            for spec in stress_specs(latency_int):
                name = str(spec["name"])
                rows = [
                    result.results[latency_key][name]
                    for result in grouped_stress.get(latency_key, [])
                    if name in result.results.get(latency_key, {})
                ]
                total = aggregate_scenario_rows(rows)
                pnl_value = float(total["pnl_net_hedged"])
                params = dict(spec["params"])
                effective_latency = int(params.get("latency_ms", latency_int))
                entry = {
                    "name": name,
                    "latency_ms": effective_latency,
                    "half_spread": chosen_h,
                    "pnl_net_hedged": pnl_value,
                    "delta_vs_base": pnl_value - base_pnl,
                    "pnl_net": float(total["pnl_net"]),
                    "fills_count": total["fills_count"],
                    "reward_usd": float(total["reward_usd"]),
                    "queue_mode": str(params.get("queue_mode", config.queue_mode)),
                    "reward_multiplier": float(params.get("reward_multiplier", 1.0)),
                    "iv_scale": float(spec["iv_scale"]),
                }
                scenario_entries.append(entry)
            worst = (
                min(scenario_entries, key=lambda item: item["pnl_net_hedged"])
                if scenario_entries
                else {"name": None, "pnl_net_hedged": None, "delta_vs_base": None}
            )
            stress_out[latency_key] = {
                "best_half_spread": chosen_h,
                "best_h_in_sample": True,
                "base_pnl_net_hedged": base_pnl,
                "scenarios": scenario_entries,
                "worst": worst,
            }

    markets_without_book = sum(1 for result in base_results if not result.has_book)
    observed_day_labels = _observed_day_labels(window_start_ms, window_end_ms)
    observed_utc_days = len(observed_day_labels)

    def metrics_for_latency(latency_int: int) -> LatencyMetrics:
        key = str(latency_int)
        total = best_total.get(key)
        if total is None:
            return LatencyMetrics(
                net_pnl_usd=None,
                markout_30s_per_share=None,
                positive_days=0,
                quoted_markets=0,
                positive_markets=0,
                filled_markets=0,
                markets_total=len(base_results),
            )
        chosen_h = best_h[key]
        half_key = _half_spread_key(chosen_h)
        totals_shares = float(total["buy_shares"]) + float(total["sell_shares"])
        markout_30s: float | None = None
        if int(total.get("fills_count", 0)) > 0 and totals_shares > 0:
            per_share = total.get("markout_per_share", {})
            if "30000" in per_share:
                markout_30s = float(per_share["30000"])
            elif "30000" in total.get("markout_usd", {}):
                markout_30s = float(total["markout_usd"]["30000"]) / totals_shares
        positive_days = sum(
            1 for day in observed_day_labels if float(total["daily_pnl"].get(day, 0.0)) > 0.0
        )
        quoted_markets = 0
        positive_markets = 0
        filled_markets = 0
        for result in base_results:
            row = result.pnl.get(key, {}).get(half_key)
            if row is None:
                continue
            if float(row.get("quoted_ms", 0.0)) > 0:
                quoted_markets += 1
                if float(row.get("pnl_net_hedged", 0.0)) > 0:
                    positive_markets += 1
            if int(row.get("fills_count", 0)) > 0:
                filled_markets += 1
        return LatencyMetrics(
            net_pnl_usd=float(total["pnl_net_hedged"]),
            markout_30s_per_share=markout_30s,
            positive_days=positive_days,
            quoted_markets=quoted_markets,
            positive_markets=positive_markets,
            filled_markets=filled_markets,
            markets_total=len(base_results),
        )

    metrics_100 = metrics_for_latency(100)
    metrics_15 = metrics_for_latency(15)
    fair_brier = None
    pm_brier = None
    if calibration is not None:
        means = calibration.get("brier_market_mean", {})
        fair_brier = means.get("fair")
        pm_brier = means.get("pm_mid")
    thresholds = VerdictThresholds(
        min_observed_hours=config.min_observed_hours,
        min_peak_lag_ms=config.min_peak_lag_ms,
        min_markout_30s_per_share=config.min_markout_30s_per_share,
        min_positive_markets_fraction=config.min_positive_markets_fraction,
        min_positive_days_short=config.min_positive_days_of_three,
        min_positive_days_fraction=config.min_positive_days_fraction,
    )
    decision = decide_verdict(
        observed_hours=observed_hours,
        observed_utc_days=observed_utc_days,
        lag_ms=leadlag_agg.get("peak_lag_ms"),
        metrics_100=metrics_100,
        metrics_15=metrics_15,
        fair_brier=fair_brier,
        pm_brier=pm_brier,
        thresholds=thresholds,
    )
    verdict = decision.verdict
    provisional = decision.provisional_verdict
    reasons = list(decision.reasons)
    message: str | None = None
    if not base_results:
        message = (
            "Nenhum mercado com dados gravados para analisar."
            if not infos_list
            else "Nenhum mercado selecionado tem dados no banco."
        )
        provisional = decision.verdict if decision.verdict != "insufficient_data" else provisional
        if provisional is None:
            provisional = "no_go"
        verdict = "insufficient_data"
        reasons = [message, *reasons]

    market_dicts: list[dict[str, Any]] = []
    for result in base_results:
        market_dicts.append(
            {
                "condition_id": result.condition_id,
                "slug": result.slug,
                "question": result.question,
                "asset": result.asset,
                "strike": result.strike,
                "expiry_ts_ms": result.expiry_ts_ms,
                "start_ms": result.start_ms,
                "end_ms": result.end_ms,
                "grid_points": result.grid_points,
                "has_book": result.has_book,
                "pm_changes": result.pm_changes,
                "fair_check": result.fair_check,
                "leadlag": result.leadlag.to_dict(),
                "calibration": result.calibration_stats,
                "resolution": result.resolution,
                "resolution_source": result.resolution.get("resolution_source"),
                "pnl": result.pnl,
            }
        )

    pnl_out = {
        "scenarios": scenario_rows,
        "best": {
            key: {
                "half_spread": best_h[key],
                "pnl_net_hedged": float(best_total[key]["pnl_net_hedged"]),
                "pnl_net": float(best_total[key]["pnl_net"]),
                "fills_count": int(best_total[key]["fills_count"]),
                "quoted_markets": int(best_total[key]["quoted_markets"]),
                "filled_markets": int(best_total[key]["filled_markets"]),
                "filled_fraction_of_quoted": best_total[key]["filled_fraction_of_quoted"],
                "filled_fraction_of_markets": best_total[key]["filled_fraction_of_markets"],
            }
            for key in best_total
        },
    }

    notes = [
        "Polymarket e Binance usam o mesmo relogio local de recebimento. "
        "O lead-lag medido reflete o que esta maquina enxerga da sua posicao de rede.",
        "Amostras de 60 s do mesmo mercado sao correlacionadas. "
        "A metrica de calibracao do veredito e o Brier medio por mercado.",
        "O h de melhor P&L foi escolhido dentro da amostra.",
    ]

    parameters = {
        "capital": config.capital,
        "hedge": config.hedge,
        "latencies": [int(value) for value in config.latencies],
        "half_spreads": [float(value) for value in config.half_spreads],
        "markout_horizons_ms": [int(value) for value in config.markout_horizons_ms],
        "queue_mode": config.queue_mode,
        "min_observed_hours": config.min_observed_hours,
        "min_peak_lag_ms": config.min_peak_lag_ms,
        "min_markout_30s_per_share": config.min_markout_30s_per_share,
        "min_positive_markets_fraction": config.min_positive_markets_fraction,
        "min_positive_days_of_three": config.min_positive_days_of_three,
        "min_positive_days_fraction": config.min_positive_days_fraction,
        "min_price": config.min_price,
        "max_price": config.max_price,
        "min_pm_changes": config.min_pm_changes,
        "jump_spot_threshold": config.jump_spot_threshold,
        "jump_pfair_min_change": config.jump_pfair_min_change,
        "reach_fraction": config.reach_fraction,
        "reach_window_ms": config.reach_window_ms,
        "reach_dedupe_ms": config.reach_dedupe_ms,
        "sample_interval_ms": config.sample_interval_ms,
    }

    runtime_sec = time.perf_counter() - assembly_started
    return OracleReport(
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        observed_hours=observed_hours,
        runtime_sec=runtime_sec,
        markets_total=len(base_results),
        markets_without_book=markets_without_book,
        capital=config.capital,
        hedge=config.hedge,
        parameters=parameters,
        notes=notes,
        message=message,
        verdict=verdict,
        provisional_verdict=provisional,
        reasons=reasons,
        criteria=decision.criteria,
        fair_check=fair_check_agg,
        markets=market_dicts,
        leadlag=leadlag_agg,
        calibration=calibration,
        iv_diagnostic=iv_diagnostic,
        pnl=pnl_out,
        stress=stress_out,
    )


def build_oracle_report(
    conn: sqlite3.Connection,
    config: OracleReportConfig,
) -> OracleReport:
    """Build the complete phase 3 oracle report from a read-only database."""
    started_at = time.perf_counter()
    window_start_ms, window_end_ms = _observed_window(conn)
    if window_start_ms is not None and window_end_ms is not None:
        observed_hours = max(0.0, (window_end_ms - window_start_ms) / 3_600_000.0)
    else:
        observed_hours = 0.0
    infos = _scan_markets(conn, config)
    base_results_raw = _run_phase_base(conn, infos, config)
    base_results: list[MarketBaseResult] = []
    analyzed_infos: list[OracleMarketInfo] = []
    for info, result in zip(infos, base_results_raw, strict=True):
        if result is not None:
            base_results.append(result)
            analyzed_infos.append(info)
    best_h = _select_best_half_spreads(base_results, config)
    stress_results = _run_phase_stress(conn, analyzed_infos, config, best_h)
    return assemble_oracle_report(
        config,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        observed_hours=observed_hours,
        infos=infos,
        base_results=base_results,
        stress_results=stress_results,
        started_at=started_at,
    )


def export_oracle_json(report: OracleReport, path: Path | str) -> None:
    """Write the report as UTF-8 JSON with non-finite numbers converted to null."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = report.to_dict()
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    target.write_text(text + "\n", encoding="utf-8")


def _fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "sim" if value else "nao"
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "-"
    if abs(number) >= 1000:
        return f"{number:,.{digits}f}"
    return f"{number:.{digits}f}"


def _fmt_ms(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.0f} ms"


def _fmt_time(ms: int | None) -> str:
    if ms is None:
        return "-"
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _compact_table(title: str, columns: Sequence[tuple[str, bool]]) -> Table:
    table = Table(title=title, pad_edge=False)
    for label, right in columns:
        table.add_column(
            label,
            justify="right" if right else "left",
            overflow="fold",
            no_wrap=False,
        )
    return table


def _fmt_cents(value: Any) -> str:
    if value is None:
        return "-"
    return _fmt_number(float(value) * 100.0, 2)


_CRITERIA_LABELS = {
    "peak_lag_ms": "Lag pico ms",
    "markout_30s_per_share": "Markout 30s",
    "positive_days": "Dias positivos",
    "positive_markets_fraction": "% mercados",
    "calibration_brier_fair_le_pm": "Brier fair<=PM",
    "net_pnl_usd": "Net total $",
}


def _render_leadlag(report: OracleReport) -> Table:
    table = _compact_table(
        "Lead-lag (relogio local desta maquina)",
        (
            ("Ver", False),
            ("Pico ms", True),
            ("Corr", True),
            ("Lag0", True),
            ("R2", True),
            ("Beta", True),
            ("Ev", True),
            ("P50 ms", True),
            ("P90 ms", True),
            ("Cens", True),
        ),
    )
    agg = report.leadlag
    if not agg.get("markets_included"):
        table.add_row("sem dados", *["-"] * 9)
        return table
    regression = agg.get("regression", {})
    reach = agg.get("reach", {})
    hundred = agg.get("hundred_ms", {})
    one_sec = agg.get("one_sec", {})
    for label, curve in (("100 ms", hundred), ("1 s", one_sec)):
        table.add_row(
            label,
            _fmt_number(curve.get("peak_lag_ms"), 0),
            _fmt_number(curve.get("peak_corr"), 3),
            _fmt_number(curve.get("lag0_corr"), 3),
            _fmt_number(regression.get("r2"), 3),
            _fmt_number(regression.get("beta"), 3),
            str(reach.get("events", 0)),
            _fmt_number(reach.get("median_ms"), 0),
            _fmt_number(reach.get("p90_ms"), 0),
            _fmt_number(reach.get("censored_fraction"), 2),
        )
    return table


def _render_calibration(report: OracleReport) -> Table:
    table = _compact_table(
        "Calibracao",
        (
            ("Faixa", False),
            ("Ativo", False),
            ("Merc", True),
            ("Amost", True),
            ("Brier F", True),
            ("Brier PM", True),
            ("LL F", True),
            ("LL PM", True),
        ),
    )
    calibration = report.calibration
    if calibration is None:
        table.add_row("sem resolvido", "-", "-", "-", "-", "-", "-", "-")
        return table
    for label in BUCKET_LABELS:
        bucket = calibration["buckets"][label]
        table.add_row(
            label,
            "total",
            str(bucket["markets"]),
            str(bucket["samples"]),
            _fmt_number(bucket["brier_fair"], 4),
            _fmt_number(bucket["brier_pm"], 4),
            _fmt_number(bucket["logloss_fair"], 4),
            _fmt_number(bucket["logloss_pm"], 4),
        )
    overall = calibration["overall"]
    table.add_row(
        "total",
        "total",
        str(overall["markets"]),
        str(overall["samples"]),
        _fmt_number(overall["brier_fair"], 4),
        _fmt_number(overall["brier_pm"], 4),
        _fmt_number(overall["logloss_fair"], 4),
        _fmt_number(overall["logloss_pm"], 4),
    )
    table.add_row(
        "media/merc",
        "total",
        str(overall["markets"]),
        str(overall["samples"]),
        _fmt_number(overall["brier_fair_market_mean"], 4),
        _fmt_number(overall["brier_pm_market_mean"], 4),
        "-",
        "-",
    )
    return table


def _render_iv_diagnostic(report: OracleReport) -> Table:
    table = _compact_table(
        "Vol implicita da PM (diagnostico)",
        (
            ("Faixa", False),
            ("N", True),
            ("Sig PM", True),
            ("Sig mod", True),
            ("Razao", True),
            ("Vol real", True),
        ),
    )
    diagnostic = report.iv_diagnostic
    total = diagnostic.get("total", {})
    for label in BUCKET_LABELS:
        bucket = diagnostic.get("by_bucket", {}).get(label, {})
        table.add_row(
            label,
            str(bucket.get("samples", 0)),
            _fmt_number(bucket.get("sigma_pm_median"), 3),
            _fmt_number(bucket.get("sigma_model_median"), 3),
            _fmt_number(bucket.get("ratio_median"), 3),
            _fmt_number(bucket.get("realized_median"), 3),
        )
    table.add_row(
        "total",
        str(total.get("samples", 0)),
        _fmt_number(total.get("sigma_pm_median"), 3),
        _fmt_number(total.get("sigma_model_median"), 3),
        _fmt_number(total.get("ratio_median"), 3),
        _fmt_number(total.get("realized_median"), 3),
    )
    return table


def _render_pnl(report: OracleReport) -> Group:
    table = _compact_table(
        "P&L de market making",
        (
            ("Lat", False),
            ("h (c)", True),
            ("Fills", True),
            ("Vol $", True),
            ("Net $", True),
            ("Spread $", True),
            ("AS 30s $", True),
            ("Mk30/sh (c)", True),
            ("Fees $", True),
            ("Inv fim", True),
        ),
    )
    for row in report.pnl["scenarios"]:
        adverse = row.get("adverse_selection_usd", {})
        per_share = row.get("markout_per_share", {})
        fees = float(row.get("maker_fees_usd", 0.0)) + float(row.get("taker_fees_usd", 0.0))
        h_cents = float(row.get("half_spread", 0.0)) * 100.0
        table.add_row(
            str(row.get("latency_ms")),
            _half_spread_key(h_cents),
            str(int(row.get("fills_count", 0))),
            _fmt_number(row.get("volume_usd")),
            _fmt_number(row.get("pnl_net")),
            _fmt_number(row.get("spread_captured_usd")),
            _fmt_number(adverse.get("30000")),
            _fmt_cents(per_share.get("30000")),
            _fmt_number(fees),
            _fmt_number(row.get("inventory_end")),
        )
    renderables: list[Any] = [table]
    if report.hedge:
        hedge_table = _compact_table(
            "Hedge (Binance)",
            (
                ("Lat", False),
                ("h", True),
                ("Hedge $", True),
                ("Fees hedge $", True),
                ("Net c/ hedge $", True),
            ),
        )
        for row in report.pnl["scenarios"]:
            hedge_table.add_row(
                str(row.get("latency_ms")),
                _half_spread_key(row.get("half_spread", 0.0)),
                _fmt_number(row.get("hedge_pnl")),
                _fmt_number(row.get("hedge_fees")),
                _fmt_number(row.get("pnl_net_hedged")),
            )
        renderables.append(hedge_table)
    return Group(*renderables)


def _render_stress(report: OracleReport) -> Table:
    table = _compact_table(
        "Estresse (h escolhido na amostra)",
        (
            ("Lat", False),
            ("Cenario", False),
            ("h (c)", True),
            ("Net $", True),
            ("Delta $", True),
        ),
    )
    for latency_key in sorted(report.stress.keys(), key=lambda value: int(value), reverse=True):
        section = report.stress[latency_key]
        chosen_h = _half_spread_key(float(section.get("best_half_spread", 0.0)) * 100.0)
        for entry in section.get("scenarios", []):
            table.add_row(
                latency_key,
                str(entry.get("name")),
                chosen_h,
                _fmt_number(entry.get("pnl_net_hedged")),
                _fmt_number(entry.get("delta_vs_base")),
            )
        worst = section.get("worst", {})
        table.add_row(
            latency_key,
            f"pior ({worst.get('name', '-')})",
            chosen_h,
            _fmt_number(worst.get("pnl_net_hedged")),
            _fmt_number(worst.get("delta_vs_base")),
        )
    return table


def _render_verdict(report: OracleReport) -> Group:
    lines: list[Text] = []
    verdict_style = {
        "go": "bold green",
        "go_conditional_aws": "bold yellow",
        "no_go": "bold red",
        "insufficient_data": "bold dim",
    }.get(report.verdict, "bold")
    verdict_text = Text(f"Veredito: {report.verdict}", style=verdict_style)
    lines.append(verdict_text)
    if report.provisional_verdict is not None:
        lines.append(Text(f"Veredito provisorio: {report.provisional_verdict}"))
    if report.message:
        lines.append(Text(report.message, style="yellow"))
    table = _compact_table(
        "Criterios do veredito",
        (
            ("Criterio", False),
            ("Limiar", False),
            ("100 ms", True),
            ("P100", True),
            ("15 ms", True),
            ("P15", True),
        ),
    )
    criteria = report.criteria or {}
    for key in _criterion_keys():
        c100 = criteria.get("100", {}).get(key, {})
        c15 = criteria.get("15", {}).get(key, {})
        threshold = c100.get("threshold")
        if isinstance(threshold, float):
            threshold_text = _fmt_number(threshold, 4)
        else:
            threshold_text = str(threshold)
        table.add_row(
            _CRITERIA_LABELS.get(key, key),
            threshold_text,
            _fmt_number(c100.get("value"), 4),
            "sim" if c100.get("pass") else ("nao" if isinstance(c100.get("pass"), bool) else "-"),
            _fmt_number(c15.get("value"), 4),
            "sim" if c15.get("pass") else ("nao" if isinstance(c15.get("pass"), bool) else "-"),
        )
    lines.append(table)
    for reason in report.reasons:
        lines.append(Text(f"- {reason}"))
    return Group(*lines)


def render_oracle_report(report: OracleReport) -> Group:
    """Render the oracle report as a compact Rich renderable."""
    header_lines = [
        Text("Oracle Report", style="bold"),
        Text(f"Janela: {_fmt_time(report.window_start_ms)} a {_fmt_time(report.window_end_ms)}"),
        Text(
            f"Horas: {report.observed_hours:.2f}  "
            f"Tempo: {report.runtime_sec:.2f} s  "
            f"Mercados: {report.markets_total}  "
            f"Sem livro: {report.markets_without_book}  "
            f"Capital: {report.capital:.0f}  "
            f"Hedge: {'sim' if report.hedge else 'nao'}"
        ),
    ]
    for note in report.notes:
        header_lines.append(Text(note, style="dim"))
    renderables: list[Any] = [*header_lines]
    renderables.append(_render_leadlag(report))
    renderables.append(_render_calibration(report))
    renderables.append(_render_iv_diagnostic(report))
    renderables.append(_render_pnl(report))
    if report.stress:
        renderables.append(_render_stress(report))
    renderables.append(_render_verdict(report))
    return Group(*renderables)
