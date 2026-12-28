"""Result dataclasses, consolidation, verdict, rendering and exports."""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rich.console import Group
from rich.table import Table
from rich.text import Text

from polymarket_mm.analytics.report import _csv_cell
from polymarket_mm.analytics.series import merge_intervals, total_ms
from polymarket_mm.config import Settings
from polymarket_mm.simulator.config import (
    STRESS_HIGH_NAME,
    STRESS_LOW_NAME,
    SimConfig,
    build_scenarios,
)
from polymarket_mm.simulator.engine import MarketEngine, SimulationMetrics
from polymarket_mm.simulator.ledger import DAY_MS, DailyAmounts, utc_day
from polymarket_mm.simulator.replay import (
    earliest_recorded_ms,
    iter_market_events,
    latest_recorded_ms,
    load_initial_state,
    select_markets,
)

GO_MIN_HOURS = 72.0
GO_MIN_REWARD_PER_DAY_USD = 1.0
GO_MIN_WORST_NET_PCT = 0.005
_VERDICT_STYLES = {
    "go": "bold green",
    "marginal": "yellow",
    "no_go": "bold red",
    "insufficient_data": "dim",
}


@dataclass(frozen=True, slots=True)
class DailyPnl:
    day: str
    net_pnl_usd: float
    reward_usd: float
    realized_spread_pnl_usd: float
    inventory_mtm_pnl_usd: float


@dataclass(frozen=True, slots=True)
class MarketMetrics:
    eligible: bool
    reason: str | None
    observed_hours: float
    reward_est_usd: float
    realized_spread_pnl_usd: float
    inventory_mtm_pnl_usd: float
    liquidation_pnl_usd: float
    liquidation_depth_short: bool
    net_pnl_usd: float
    net_liquidation_pnl_usd: float
    worst_net_usd: float
    max_drawdown_usd: float
    fills_count: int
    post_only_rejects: int
    turnover_usd: float
    quoting_uptime_pct: float
    two_sided_uptime_pct: float
    kill_switch_hits: int
    kill_switch_ts_ms: int | None
    adverse_selection_30s_usd: float
    adverse_selection_60s_usd: float
    markout_vs_fill_30s_usd: float
    markout_vs_fill_60s_usd: float
    markouts_missing_30s: int
    markouts_missing_60s: int
    daily_pnl: tuple[DailyPnl, ...]


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    name: str
    metrics: MarketMetrics


@dataclass(frozen=True, slots=True)
class MarketResult(MarketMetrics):
    condition_id: str
    question: str
    slug: str
    stress_results: tuple[ScenarioResult, ...]
    verdict: str
    reasons: tuple[str, ...]
    health_intervals: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ConsolidatedResult(MarketMetrics):
    markets: int
    capital_usd: float
    excluded_markets: int
    max_drawdown_upper_bound: bool
    stress_results: tuple[ScenarioResult, ...]
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SimReport:
    window_start_ms: int
    window_end_ms: int
    hours: float
    capital_usd: float
    config: SimConfig
    scenarios: tuple[SimConfig, ...]
    rows: tuple[MarketResult, ...]
    consolidated: ConsolidatedResult | None


def _days_for_intervals(intervals: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> set[str]:
    days: set[str] = set()
    for start, end in intervals:
        if end <= start:
            continue
        first_day = start // DAY_MS
        last_day = (end - 1) // DAY_MS
        for index in range(first_day, last_day + 1):
            days.add(utc_day(index * DAY_MS))
    return days


def _daily_entry(day: str, amounts: DailyAmounts) -> DailyPnl:
    return DailyPnl(
        day=day,
        net_pnl_usd=(
            amounts.reward_usd + amounts.realized_spread_pnl_usd + amounts.inventory_mtm_pnl_usd
        ),
        reward_usd=amounts.reward_usd,
        realized_spread_pnl_usd=amounts.realized_spread_pnl_usd,
        inventory_mtm_pnl_usd=amounts.inventory_mtm_pnl_usd,
    )


def _metrics_from_engine(metrics: SimulationMetrics) -> MarketMetrics:
    daily_map = dict(metrics.daily)
    days = _days_for_intervals(metrics.health_intervals)
    for day, amounts in daily_map.items():
        if amounts.net_pnl_usd != 0.0:
            days.add(day)
    daily_pnl = tuple(_daily_entry(day, daily_map.get(day, DailyAmounts())) for day in sorted(days))
    return MarketMetrics(
        eligible=metrics.eligible,
        reason=metrics.reason,
        observed_hours=metrics.observed_hours,
        reward_est_usd=metrics.reward_est_usd,
        realized_spread_pnl_usd=metrics.realized_spread_pnl_usd,
        inventory_mtm_pnl_usd=metrics.inventory_mtm_pnl_usd,
        liquidation_pnl_usd=metrics.liquidation_pnl_usd,
        liquidation_depth_short=metrics.liquidation_depth_short,
        net_pnl_usd=metrics.net_pnl_usd,
        net_liquidation_pnl_usd=metrics.net_liquidation_pnl_usd,
        worst_net_usd=metrics.worst_net_usd,
        max_drawdown_usd=metrics.max_drawdown_usd,
        fills_count=metrics.fills_count,
        post_only_rejects=metrics.post_only_rejects,
        turnover_usd=metrics.turnover_usd,
        quoting_uptime_pct=metrics.quoting_uptime_pct,
        two_sided_uptime_pct=metrics.two_sided_uptime_pct,
        kill_switch_hits=metrics.kill_switch_hits,
        kill_switch_ts_ms=metrics.kill_switch_ts_ms,
        adverse_selection_30s_usd=metrics.adverse_selection_30s_usd,
        adverse_selection_60s_usd=metrics.adverse_selection_60s_usd,
        markout_vs_fill_30s_usd=metrics.markout_vs_fill_30s_usd,
        markout_vs_fill_60s_usd=metrics.markout_vs_fill_60s_usd,
        markouts_missing_30s=metrics.markouts_missing_30s,
        markouts_missing_60s=metrics.markouts_missing_60s,
        daily_pnl=tuple(daily_pnl),
    )


def _aggregate_metrics(
    items: list[MarketMetrics],
    *,
    observed_hours: float,
    healthy_intervals: list[tuple[int, int]],
) -> MarketMetrics:
    reward = sum(item.reward_est_usd for item in items)
    realized = sum(item.realized_spread_pnl_usd for item in items)
    mtm = sum(item.inventory_mtm_pnl_usd for item in items)
    liquidation = sum(item.liquidation_pnl_usd for item in items)
    net = reward + realized + mtm
    net_liquidation = reward + realized + liquidation
    worst = min(net, net_liquidation)
    daily_totals: dict[str, DailyAmounts] = {}
    for item in items:
        for entry in item.daily_pnl:
            total = daily_totals.get(entry.day)
            if total is None:
                total = DailyAmounts()
                daily_totals[entry.day] = total
            total.reward_usd += entry.reward_usd
            total.realized_spread_pnl_usd += entry.realized_spread_pnl_usd
            total.inventory_mtm_pnl_usd += entry.inventory_mtm_pnl_usd
    days = _days_for_intervals(healthy_intervals)
    for day, total in daily_totals.items():
        if total.net_pnl_usd != 0.0:
            days.add(day)
    daily_pnl = tuple(
        _daily_entry(day, daily_totals.get(day, DailyAmounts())) for day in sorted(days)
    )
    observed_sum = sum(item.observed_hours for item in items)
    if observed_sum > 0:
        quoting_pct = (
            sum(item.quoting_uptime_pct * item.observed_hours for item in items) / observed_sum
        )
        two_sided_pct = (
            sum(item.two_sided_uptime_pct * item.observed_hours for item in items) / observed_sum
        )
    else:
        quoting_pct = 0.0
        two_sided_pct = 0.0
    kill_times = [item.kill_switch_ts_ms for item in items if item.kill_switch_ts_ms is not None]
    eligible = all(item.eligible for item in items)
    reason: str | None = None
    if not eligible:
        reason = next(
            (item.reason for item in items if not item.eligible and item.reason is not None),
            "ineligible",
        )
    return MarketMetrics(
        eligible=eligible,
        reason=reason,
        observed_hours=observed_hours,
        reward_est_usd=reward,
        realized_spread_pnl_usd=realized,
        inventory_mtm_pnl_usd=mtm,
        liquidation_pnl_usd=liquidation,
        liquidation_depth_short=any(item.liquidation_depth_short for item in items),
        net_pnl_usd=net,
        net_liquidation_pnl_usd=net_liquidation,
        worst_net_usd=worst,
        max_drawdown_usd=sum(item.max_drawdown_usd for item in items),
        fills_count=sum(item.fills_count for item in items),
        post_only_rejects=sum(item.post_only_rejects for item in items),
        turnover_usd=sum(item.turnover_usd for item in items),
        quoting_uptime_pct=quoting_pct,
        two_sided_uptime_pct=two_sided_pct,
        kill_switch_hits=sum(item.kill_switch_hits for item in items),
        kill_switch_ts_ms=min(kill_times) if kill_times else None,
        adverse_selection_30s_usd=sum(item.adverse_selection_30s_usd for item in items),
        adverse_selection_60s_usd=sum(item.adverse_selection_60s_usd for item in items),
        markout_vs_fill_30s_usd=sum(item.markout_vs_fill_30s_usd for item in items),
        markout_vs_fill_60s_usd=sum(item.markout_vs_fill_60s_usd for item in items),
        markouts_missing_30s=sum(item.markouts_missing_30s for item in items),
        markouts_missing_60s=sum(item.markouts_missing_60s for item in items),
        daily_pnl=daily_pnl,
    )


def decide_verdict(
    metrics: MarketMetrics,
    *,
    capital: float,
    min_hours_observed: float,
    stress_worst_net: float | None,
    stress_ran: bool,
    killed: bool,
    consolidated: bool,
    stress_killed: bool = False,
) -> tuple[str, tuple[str, ...]]:
    if metrics.observed_hours < min_hours_observed:
        return "insufficient_data", (
            f"observed {metrics.observed_hours:.2f} h, need {min_hours_observed:g} h",
        )
    no_go_reasons: list[str] = []
    if not metrics.eligible:
        no_go_reasons.append(f"ineligible: {metrics.reason or 'not eligible'}")
    if metrics.worst_net_usd <= 0:
        no_go_reasons.append(f"worst net ${metrics.worst_net_usd:.2f} at or below $0")
    if killed and not consolidated:
        no_go_reasons.append("kill switch hit")
    if no_go_reasons:
        return "no_go", tuple(no_go_reasons)
    go_fail: list[str] = []
    if metrics.observed_hours < GO_MIN_HOURS:
        go_fail.append(f"observed {metrics.observed_hours:.2f} h, need {GO_MIN_HOURS:g} h")
    if not stress_ran or stress_worst_net is None:
        go_fail.append("stress not run")
    elif stress_worst_net <= 0:
        go_fail.append(f"stress worst net ${stress_worst_net:.2f} at or below $0")
    day_count = len(metrics.daily_pnl)
    positive_days = sum(1 for day in metrics.daily_pnl if day.net_pnl_usd > 0)
    if day_count == 0 or positive_days * 2 <= day_count:
        go_fail.append(f"{positive_days}/{day_count} UTC days positive, need more than half")
    observed_days = metrics.observed_hours / 24
    if observed_days <= 0:
        go_fail.append("no observed days")
    else:
        worst_per_day = metrics.worst_net_usd / observed_days
        worst_floor = GO_MIN_WORST_NET_PCT * capital
        if worst_per_day < worst_floor - 1e-9:
            go_fail.append(f"worst net per day ${worst_per_day:.2f} below ${worst_floor:.2f}")
        reward_per_day = metrics.reward_est_usd / observed_days
        if reward_per_day < GO_MIN_REWARD_PER_DAY_USD - 1e-9:
            go_fail.append(
                f"reward ${reward_per_day:.2f}/day below ${GO_MIN_REWARD_PER_DAY_USD:g}/day"
            )
    if metrics.liquidation_depth_short:
        go_fail.append("liquidation depth short")
    if killed:
        go_fail.append("kill switch hit")
    if stress_killed:
        go_fail.append("kill switch hit in stress scenario")
    if not go_fail:
        return "go", ("all go rules met",)
    return "marginal", tuple(go_fail)


def _scenario_metrics(
    configs: tuple[SimConfig, ...],
    results: list[SimulationMetrics],
) -> tuple[MarketMetrics, tuple[ScenarioResult, ...]]:
    base = _metrics_from_engine(results[0])
    stress = tuple(
        ScenarioResult(
            name=configs[index].name,
            metrics=_metrics_from_engine(results[index]),
        )
        for index in range(1, len(configs))
    )
    return base, stress


def _run_market(
    conn: sqlite3.Connection,
    market: Any,
    config: SimConfig,
    scenario_configs: tuple[SimConfig, ...],
    window_start_ms: int,
    window_end_ms: int,
) -> MarketResult:
    initial = load_initial_state(conn, market, window_start_ms, window_end_ms)
    engines = [
        MarketEngine(market, scenario, initial, window_start_ms, window_end_ms)
        for scenario in scenario_configs
    ]
    for event in iter_market_events(conn, market, window_start_ms, window_end_ms):
        for engine in engines:
            engine.on_event(event)
    results = [engine.finish(window_end_ms) for engine in engines]
    base, stress = _scenario_metrics(scenario_configs, results)
    stress_ran = bool(stress)
    stress_worst = min(item.metrics.worst_net_usd for item in stress) if stress else None
    killed = base.kill_switch_hits > 0
    stress_killed = any(item.metrics.kill_switch_hits > 0 for item in stress)
    verdict, reasons = decide_verdict(
        base,
        capital=config.capital,
        min_hours_observed=config.min_hours_observed,
        stress_worst_net=stress_worst,
        stress_ran=stress_ran,
        killed=killed,
        consolidated=False,
        stress_killed=stress_killed,
    )
    metrics_fields = {field.name: getattr(base, field.name) for field in fields(MarketMetrics)}
    return MarketResult(
        **metrics_fields,
        condition_id=market.condition_id,
        question=market.question,
        slug=market.slug,
        stress_results=stress,
        verdict=verdict,
        reasons=reasons,
        health_intervals=results[0].health_intervals,
    )


def _build_consolidated(
    rows: list[MarketResult],
    config: SimConfig,
    stress_names: tuple[str, ...],
) -> ConsolidatedResult:
    included = [row for row in rows if row.eligible]
    excluded = len(rows) - len(included)
    if not included:
        base = _aggregate_metrics([], observed_hours=0.0, healthy_intervals=[])
        metrics_fields = {field.name: getattr(base, field.name) for field in fields(MarketMetrics)}
        metrics_fields["eligible"] = False
        metrics_fields["reason"] = "all_markets_ineligible"
        return ConsolidatedResult(
            **metrics_fields,
            markets=0,
            capital_usd=0.0,
            excluded_markets=excluded,
            max_drawdown_upper_bound=True,
            stress_results=(),
            verdict="no_go",
            reasons=(f"all {len(rows)} markets ineligible",),
        )
    union_intervals = merge_intervals(
        interval for row in included for interval in row.health_intervals
    )
    union_hours = total_ms(union_intervals) / 3_600_000
    base_items = [
        MarketMetrics(**{field.name: getattr(row, field.name) for field in fields(MarketMetrics)})
        for row in included
    ]
    base = _aggregate_metrics(
        base_items,
        observed_hours=union_hours,
        healthy_intervals=union_intervals,
    )
    total_capital = config.capital * len(included)
    stress_results: list[ScenarioResult] = []
    for index, name in enumerate(stress_names):
        scenario_items = [row.stress_results[index].metrics for row in included]
        stress_metrics = _aggregate_metrics(
            scenario_items,
            observed_hours=union_hours,
            healthy_intervals=union_intervals,
        )
        stress_results.append(ScenarioResult(name=name, metrics=stress_metrics))
    stress = tuple(stress_results)
    if stress:
        consolidated_stress_worst = min(item.metrics.worst_net_usd for item in stress)
        stress_ran = True
    else:
        consolidated_stress_worst = None
        stress_ran = False
    killed = base.kill_switch_hits > 0
    stress_killed = any(item.metrics.kill_switch_hits > 0 for item in stress)
    verdict, reasons = decide_verdict(
        base,
        capital=total_capital,
        min_hours_observed=config.min_hours_observed,
        stress_worst_net=consolidated_stress_worst,
        stress_ran=stress_ran,
        killed=killed,
        consolidated=True,
        stress_killed=stress_killed,
    )
    if excluded:
        noun = "market" if excluded == 1 else "markets"
        reasons = (*reasons, f"{excluded} ineligible {noun} excluded from totals")
    metrics_fields = {field.name: getattr(base, field.name) for field in fields(MarketMetrics)}
    return ConsolidatedResult(
        **metrics_fields,
        markets=len(included),
        capital_usd=total_capital,
        excluded_markets=excluded,
        max_drawdown_upper_bound=True,
        stress_results=stress,
        verdict=verdict,
        reasons=reasons,
    )


def build_simulation(
    conn: sqlite3.Connection,
    settings: Settings,
    config: SimConfig,
) -> SimReport:
    del settings
    scenario_configs = build_scenarios(config)
    latest = latest_recorded_ms(conn)
    if latest is None:
        if config.market is not None:
            select_markets(conn, config.market, 0, 0, config.top)
        return SimReport(
            window_start_ms=0,
            window_end_ms=0,
            hours=0.0,
            capital_usd=config.capital,
            config=config,
            scenarios=scenario_configs,
            rows=(),
            consolidated=None,
        )
    window_end_ms = latest
    if config.hours is None:
        earliest = earliest_recorded_ms(conn)
        window_start_ms = earliest if earliest is not None else latest
    else:
        window_start_ms = window_end_ms - int(round(config.hours * 3_600_000))
    markets = select_markets(
        conn,
        config.market,
        window_start_ms,
        window_end_ms,
        config.top,
    )
    if not markets:
        return SimReport(
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            hours=(window_end_ms - window_start_ms) / 3_600_000,
            capital_usd=config.capital,
            config=config,
            scenarios=scenario_configs,
            rows=(),
            consolidated=None,
        )
    rows = [
        _run_market(
            conn,
            market,
            config,
            scenario_configs,
            window_start_ms,
            window_end_ms,
        )
        for market in markets
    ]
    stress_names = tuple(scenario.name for scenario in scenario_configs[1:])
    consolidated = _build_consolidated(rows, config, stress_names)
    return SimReport(
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        hours=(window_end_ms - window_start_ms) / 3_600_000,
        capital_usd=config.capital,
        config=config,
        scenarios=scenario_configs,
        rows=tuple(rows),
        consolidated=consolidated,
    )


run_simulation = build_simulation


_CSV_FIELDS = [
    "condition_id",
    "question",
    "slug",
    "eligible",
    "reason",
    "observed_hours",
    "reward_est_usd",
    "realized_spread_pnl_usd",
    "inventory_mtm_pnl_usd",
    "liquidation_pnl_usd",
    "liquidation_depth_short",
    "net_pnl_usd",
    "net_liquidation_pnl_usd",
    "worst_net_usd",
    "max_drawdown_usd",
    "fills_count",
    "post_only_rejects",
    "turnover_usd",
    "quoting_uptime_pct",
    "two_sided_uptime_pct",
    "kill_switch_hits",
    "kill_switch_ts_ms",
    "adverse_selection_30s_usd",
    "adverse_selection_60s_usd",
    "markout_vs_fill_30s_usd",
    "markout_vs_fill_60s_usd",
    "markouts_missing_30s",
    "markouts_missing_60s",
    "stress_worst_net_usd",
    "stress_queue_halved_worst_net_usd",
    "stress_queue_doubled_worst_net_usd",
    "verdict",
    "reasons",
]


def _stress_by_name(row: MarketResult) -> dict[str, ScenarioResult]:
    return {item.name: item for item in row.stress_results}


def export_csv(report: SimReport, path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row in report.rows:
            stress = _stress_by_name(row)
            selected = (
                min(item.metrics.worst_net_usd for item in row.stress_results)
                if row.stress_results
                else None
            )
            low = stress.get(STRESS_LOW_NAME)
            high = stress.get(STRESS_HIGH_NAME)
            data: dict[str, Any] = {
                "condition_id": row.condition_id,
                "question": row.question,
                "slug": row.slug,
                "eligible": row.eligible,
                "reason": row.reason,
                "observed_hours": row.observed_hours,
                "reward_est_usd": row.reward_est_usd,
                "realized_spread_pnl_usd": row.realized_spread_pnl_usd,
                "inventory_mtm_pnl_usd": row.inventory_mtm_pnl_usd,
                "liquidation_pnl_usd": row.liquidation_pnl_usd,
                "liquidation_depth_short": row.liquidation_depth_short,
                "net_pnl_usd": row.net_pnl_usd,
                "net_liquidation_pnl_usd": row.net_liquidation_pnl_usd,
                "worst_net_usd": row.worst_net_usd,
                "max_drawdown_usd": row.max_drawdown_usd,
                "fills_count": row.fills_count,
                "post_only_rejects": row.post_only_rejects,
                "turnover_usd": row.turnover_usd,
                "quoting_uptime_pct": row.quoting_uptime_pct,
                "two_sided_uptime_pct": row.two_sided_uptime_pct,
                "kill_switch_hits": row.kill_switch_hits,
                "kill_switch_ts_ms": row.kill_switch_ts_ms,
                "adverse_selection_30s_usd": row.adverse_selection_30s_usd,
                "adverse_selection_60s_usd": row.adverse_selection_60s_usd,
                "markout_vs_fill_30s_usd": row.markout_vs_fill_30s_usd,
                "markout_vs_fill_60s_usd": row.markout_vs_fill_60s_usd,
                "markouts_missing_30s": row.markouts_missing_30s,
                "markouts_missing_60s": row.markouts_missing_60s,
                "stress_worst_net_usd": selected,
                "stress_queue_halved_worst_net_usd": (
                    None if low is None else low.metrics.worst_net_usd
                ),
                "stress_queue_doubled_worst_net_usd": (
                    None if high is None else high.metrics.worst_net_usd
                ),
                "verdict": row.verdict,
                "reasons": " | ".join(row.reasons),
            }
            writer.writerow({key: _csv_cell(data.get(key)) for key in _CSV_FIELDS})


def _metrics_dict(metrics: MarketMetrics) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for field in fields(MarketMetrics):
        if field.name == "daily_pnl":
            continue
        value = getattr(metrics, field.name)
        payload[field.name] = value
    payload["daily_pnl"] = [asdict(entry) for entry in metrics.daily_pnl]
    return payload


def _row_dict(row: MarketResult) -> dict[str, Any]:
    payload = _metrics_dict(row)
    payload.update(
        {
            "condition_id": row.condition_id,
            "question": row.question,
            "slug": row.slug,
            "stress_results": {
                item.name: _metrics_dict(item.metrics) for item in row.stress_results
            },
            "verdict": row.verdict,
            "reasons": list(row.reasons),
        }
    )
    return payload


def _consolidated_dict(result: ConsolidatedResult) -> dict[str, Any]:
    payload = _metrics_dict(result)
    payload.update(
        {
            "markets": result.markets,
            "capital_usd": result.capital_usd,
            "excluded_markets": result.excluded_markets,
            "max_drawdown_upper_bound": result.max_drawdown_upper_bound,
            "stress_results": {
                item.name: _metrics_dict(item.metrics) for item in result.stress_results
            },
            "verdict": result.verdict,
            "reasons": list(result.reasons),
        }
    )
    return payload


def export_json(report: SimReport, path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "window_start_ms": report.window_start_ms,
        "window_end_ms": report.window_end_ms,
        "hours": report.hours,
        "capital_usd": report.capital_usd,
        "config": asdict(report.config),
        "scenarios": [asdict(scenario) for scenario in report.scenarios],
        "rows": [_row_dict(row) for row in report.rows],
        "consolidated": (
            None if report.consolidated is None else _consolidated_dict(report.consolidated)
        ),
    }
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _format_time(ts_ms: int) -> str:
    moment = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=ts_ms)
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else f"{text[: width - 3].rstrip()}..."


def _usd(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 0:
        return f"-${abs(value):,.2f}"
    return f"${value:,.2f}"


def _num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _setup_table(title: str) -> Table:
    return Table(
        title=title,
        title_justify="left",
        title_style="bold",
        box=None,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
        header_style="bold",
    )


def _row_label(condition_id: str, slug: str, question: str, width: int = 18) -> str:
    if condition_id == "TOTAL":
        return "TOTAL"
    return _clip(slug or question or condition_id, width)


def _table_rows(report: SimReport) -> list[Any]:
    rows: list[Any] = list(report.rows)
    if report.consolidated is not None:
        rows.append(report.consolidated)
    return rows


def _condition_id(row: Any) -> str:
    return "TOTAL" if isinstance(row, ConsolidatedResult) else row.condition_id


def _slug(row: Any) -> str:
    return "TOTAL" if isinstance(row, ConsolidatedResult) else row.slug


def _question(row: Any) -> str:
    return "TOTAL" if isinstance(row, ConsolidatedResult) else row.question


def _row_cells(row: Any) -> Text:
    return Text(_row_label(_condition_id(row), _slug(row), _question(row), 16))


def _rewards_table(report: SimReport) -> Table:
    table = _setup_table("Rewards and PnL ($)")
    table.add_column("Market", no_wrap=True)
    for title in ("Reward $", "Realized $", "MTM $", "Liq $", "Net $"):
        table.add_column(title, justify="right", no_wrap=True)
    for row in _table_rows(report):
        table.add_row(
            _row_cells(row),
            _usd(row.reward_est_usd),
            _usd(row.realized_spread_pnl_usd),
            _usd(row.inventory_mtm_pnl_usd),
            _usd(row.liquidation_pnl_usd),
            _usd(row.net_pnl_usd),
        )
    return table


def _adverse_table(report: SimReport) -> Table:
    table = _setup_table("Adverse selection ($)")
    table.add_column("Market", no_wrap=True)
    for title in ("AS 30s $", "AS 60s $"):
        table.add_column(title, justify="right", no_wrap=True)
    for row in _table_rows(report):
        table.add_row(
            _row_cells(row),
            _usd(row.adverse_selection_30s_usd),
            _usd(row.adverse_selection_60s_usd),
        )
    return table


def _risk_table(report: SimReport) -> Table:
    table = _setup_table("Risk and activity")
    table.add_column("Market", no_wrap=True)
    for title in ("Worst $", "MaxDD $", "Fills", "Turnover $"):
        table.add_column(title, justify="right", no_wrap=True)
    for row in _table_rows(report):
        table.add_row(
            _row_cells(row),
            _usd(row.worst_net_usd),
            _usd(row.max_drawdown_usd),
            f"{row.fills_count:,}",
            _usd(row.turnover_usd),
        )
    return table


def _verdict_table(report: SimReport) -> Table:
    table = _setup_table("Uptime and verdict")
    table.add_column("Market", no_wrap=True)
    for title in ("Quote %", "2-side %", "Kill"):
        table.add_column(title, justify="right", no_wrap=True)
    table.add_column("Verdict", no_wrap=True)
    for row in _table_rows(report):
        style = _VERDICT_STYLES.get(row.verdict, "")
        table.add_row(
            _row_cells(row),
            f"{row.quoting_uptime_pct:.1f}",
            f"{row.two_sided_uptime_pct:.1f}",
            f"{row.kill_switch_hits:,}",
            Text(row.verdict, style=style),
        )
    return table


def _stress_table(report: SimReport) -> Table | None:
    stress_names = [scenario.name for scenario in report.scenarios[1:]]
    if not stress_names:
        return None
    table = _setup_table("Stress worst net ($)")
    table.add_column("Market", no_wrap=True)
    for name in stress_names:
        label = name.replace("stress_queue_", "queue ")
        table.add_column(label, justify="right", no_wrap=True)
    table.add_column("Used", justify="right", no_wrap=True)
    for row in _table_rows(report):
        results = (
            {item.name: item.metrics for item in row.stress_results}
            if not isinstance(row, ConsolidatedResult)
            else {item.name: item.metrics for item in row.stress_results}
        )
        values = [results.get(name) for name in stress_names]
        used = min(
            (item.worst_net_usd for item in results.values()),
            default=None,
        )
        table.add_row(
            Text(_row_label(_condition_id(row), _slug(row), _question(row))),
            *[_usd(None if item is None else item.worst_net_usd) for item in values],
            _usd(used),
        )
    return table


def _legend() -> Text:
    return Text(
        "Columns: Reward $=reward_est_usd, Realized $=realized_spread_pnl_usd,\n"
        "MTM $=inventory_mtm_pnl_usd, Liq $=liquidation_pnl_usd,\n"
        "AS 30s $=adverse_selection_30s_usd, AS 60s $=adverse_selection_60s_usd,\n"
        "Net $=net_pnl_usd, Worst $=worst_net_usd, MaxDD $=max_drawdown_usd,\n"
        "Fills=fills_count, Turnover $=turnover_usd, Quote %=quoting_uptime_pct,\n"
        "2-side %=two_sided_uptime_pct, Kill=kill_switch_hits, Verdict=verdict.",
        style="dim",
    )


def _assumptions(report: SimReport) -> Text:
    lines = [
        "Assumptions: maker fee 0 and rebates ignored. No network and no real orders.",
        "Queue position is unknown. Trades at our price use the capture ratio and snapshot",
        "crossings fill the full remainder. Turnover is shares times the YES fill price.",
        "Equity for drawdown is realized plus MTM, without rewards. Daily PnL is the UTC",
        "day change in reward plus realized plus MTM. MaxDD total is an upper bound and sums",
        "market drawdowns.",
    ]
    if report.config.market is not None:
        lines.append(f"Selected market: {report.config.market}.")
    if not report.config.stress:
        lines.append("Stress scenarios were not run. Use --stress to run both.")
    lines.append("Good for discarding bad markets, not for proving profit.")
    return Text("\n".join(lines), style="dim")


def render_report(report: SimReport) -> Group:
    header = Text()
    header.append(
        f"Window: {_format_time(report.window_start_ms)} to "
        f"{_format_time(report.window_end_ms)} ({report.hours:g} h)\n",
        style="bold",
    )
    header.append(f"Capital per market: ${report.capital_usd:,.2f}   Markets: {len(report.rows)}")
    if report.consolidated is not None and report.consolidated.excluded_markets:
        header.append(f" ({report.consolidated.excluded_markets} ineligible excluded)")
    if not report.rows or report.consolidated is None:
        message = Text(
            "No recorded market data in this window. Check the recorder or widen the window.",
            style="yellow",
        )
        return Group(header, Text(""), message, Text(""), _assumptions(report))
    parts: list[Any] = [
        header,
        Text(""),
        _rewards_table(report),
        Text(""),
        _adverse_table(report),
        Text(""),
        _risk_table(report),
        Text(""),
        _verdict_table(report),
        Text(""),
    ]
    stress = _stress_table(report)
    if stress is not None:
        parts.extend([stress, Text("")])
    parts.extend(
        [
            _assumptions(report),
            Text(""),
            _legend(),
            Text(""),
            Text("Verdict reasons:", style="bold"),
        ]
    )
    for row in _table_rows(report):
        label = _row_label(_condition_id(row), _slug(row), _question(row))
        parts.append(Text(f"{label}: {row.verdict} - {' | '.join(row.reasons)}", style="dim"))
    return Group(*parts)
