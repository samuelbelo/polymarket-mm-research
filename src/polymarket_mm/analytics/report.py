"""Market report: time-weighted quality metrics, reward estimate and verdict."""

import csv
import json
import sqlite3
import time
from bisect import bisect_left
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rich.console import Group
from rich.table import Table
from rich.text import Text

from polymarket_mm.analytics.estimate import (
    RewardEstimate,
    estimate_reward,
    no_snapshot_estimate,
)
from polymarket_mm.analytics.jumps import THRESHOLDS, WINDOWS_MS, count_jumps
from polymarket_mm.analytics.series import (
    Interval,
    Session,
    SnapshotPoint,
    build_segments,
    connected_intervals_for_sessions,
    merge_intervals,
    recorded_intervals,
    session_connected_intervals,
    time_weighted_mean,
    time_weighted_median,
    total_ms,
)
from polymarket_mm.config import Settings
from polymarket_mm.models import Market
from polymarket_mm.rewards import competitor_score
from polymarket_mm.storage.markets import market_from_row

_JUMPS_2C, _JUMPS_5C = THRESHOLDS
_WINDOW_5S, _WINDOW_30S, _WINDOW_60S = WINDOWS_MS
_VERDICT_RANK = {"candidate": 0, "neutral": 1, "risky": 2, "insufficient_data": 3}
_VERDICT_STYLES = {
    "candidate": "bold green",
    "neutral": "yellow",
    "risky": "bold red",
    "insufficient_data": "dim",
}


@dataclass(frozen=True, slots=True)
class MarketReport:
    condition_id: str
    question: str
    slug: str
    recorded_hours: float
    observed_hours: float
    uptime_pct: float
    disconnects: int
    resyncs: int
    snapshots: int
    trades: int
    traded_usd: float
    mean_spread_cents: float | None
    median_spread_cents: float | None
    midpoint_changes_per_minute: float
    jumps_2c_5s: int
    jumps_2c_30s: int
    jumps_2c_60s: int
    jumps_5c_5s: int
    jumps_5c_30s: int
    jumps_5c_60s: int
    jumps_2c_per_day: float
    jumps_5c_per_day: float
    mean_competing_usd: float
    mean_reward_rate_usd: float
    mean_adjusted_midpoint: float | None
    eligible: bool
    reason: str | None
    quote_distance: float
    quote_bid: float | None
    quote_ask: float | None
    bid_shares: float | None
    ask_shares: float | None
    our_score: float | None
    competition_score: float
    share: float
    reward_daily_usd: float
    yield_pct: float
    below_min_payout: bool
    min_capital_usd: float | None
    usd_share: float
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Report:
    window_start_ms: int
    window_end_ms: int
    hours: float
    capital_usd: float
    parameters: dict[str, float]
    overall_uptime_pct: float
    rows: tuple[MarketReport, ...]


def _load_sessions(conn: sqlite3.Connection) -> list[Session]:
    rows = conn.execute("SELECT id, started_ms, last_seen_ms, ended_ms FROM sessions")
    return [
        Session(
            id=int(row["id"]),
            started_ms=int(row["started_ms"]),
            last_seen_ms=int(row["last_seen_ms"]),
            ended_ms=None if row["ended_ms"] is None else int(row["ended_ms"]),
        )
        for row in rows
    ]


def _market_sessions(
    conn: sqlite3.Connection,
    condition_id: str,
    window_start_ms: int,
    window_end_ms: int,
) -> list[Session]:
    rows = conn.execute(
        "SELECT s.id, s.started_ms, s.last_seen_ms, s.ended_ms FROM sessions s "
        "JOIN session_markets sm ON sm.session_id = s.id "
        "WHERE sm.condition_id = ? AND s.started_ms < ? "
        "AND COALESCE(s.ended_ms, s.last_seen_ms) > ? "
        "ORDER BY s.started_ms",
        (condition_id, window_end_ms, window_start_ms),
    )
    return [
        Session(
            id=int(row["id"]),
            started_ms=int(row["started_ms"]),
            last_seen_ms=int(row["last_seen_ms"]),
            ended_ms=None if row["ended_ms"] is None else int(row["ended_ms"]),
        )
        for row in rows
    ]


def _connected_for_market(
    conn: sqlite3.Connection,
    sessions: list[Session],
    window_start_ms: int,
    window_end_ms: int,
    cache: dict[int, list[Interval]],
) -> list[Interval]:
    pieces: list[Interval] = []
    for session in sessions:
        if session.id not in cache:
            cache[session.id] = session_connected_intervals(
                conn, session, window_start_ms, window_end_ms
            )
        pieces.extend(cache[session.id])
    return merge_intervals(pieces)


def market_feed_intervals(
    conn: sqlite3.Connection,
    condition_id: str,
    window_start_ms: int,
    window_end_ms: int,
    cache: dict[int, list[Interval]] | None = None,
) -> tuple[list[Session], list[Interval]]:
    """Sessions that recorded the market and the intervals with a live feed."""
    sessions = _market_sessions(conn, condition_id, window_start_ms, window_end_ms)
    connected = _connected_for_market(
        conn, sessions, window_start_ms, window_end_ms, {} if cache is None else cache
    )
    return sessions, connected


def max_snapshot_gap_ms(settings: Settings) -> int:
    """Longest time one snapshot stays valid: two missed heartbeats."""
    return int(round(2 * settings.snapshot_heartbeat_sec * 1000))


@dataclass(frozen=True, slots=True)
class _RateRow:
    ts_ms: int
    reward_daily_usd: float
    min_incentive_size: float
    max_incentive_spread: float


@dataclass(frozen=True, slots=True)
class _ConfigBlock:
    start_ms: int
    end_ms: int | None
    min_incentive_size: float
    max_incentive_spread: float


def _rate_row(row: sqlite3.Row) -> _RateRow:
    return _RateRow(
        ts_ms=int(row["ts_ms"]),
        reward_daily_usd=float(row["reward_daily_usd"]),
        min_incentive_size=float(row["min_incentive_size"]),
        max_incentive_spread=float(row["max_incentive_spread"]),
    )


def _rate_history(
    conn: sqlite3.Connection,
    condition_id: str,
    window_start_ms: int,
    window_end_ms: int,
) -> list[_RateRow]:
    columns = "ts_ms, reward_daily_usd, min_incentive_size, max_incentive_spread"
    before = conn.execute(
        f"SELECT {columns} FROM reward_rates WHERE condition_id = ? AND ts_ms < ? "
        "ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
        (condition_id, window_start_ms),
    ).fetchone()
    inside = conn.execute(
        f"SELECT {columns} FROM reward_rates WHERE condition_id = ? "
        "AND ts_ms BETWEEN ? AND ? ORDER BY ts_ms, rowid",
        (condition_id, window_start_ms, window_end_ms),
    ).fetchall()
    rows: list[_RateRow] = []
    if before is not None:
        rows.append(_rate_row(before))
    rows.extend(_rate_row(row) for row in inside)
    return rows


def _config_blocks(
    rows: list[_RateRow], market: Market, window_start_ms: int
) -> list[_ConfigBlock]:
    if not rows:
        return [
            _ConfigBlock(
                window_start_ms,
                None,
                market.min_incentive_size,
                market.max_incentive_spread,
            )
        ]
    blocks: list[_ConfigBlock] = []
    for row in rows:
        if (
            blocks
            and blocks[-1].min_incentive_size == row.min_incentive_size
            and blocks[-1].max_incentive_spread == row.max_incentive_spread
        ):
            continue
        if blocks:
            last = blocks[-1]
            blocks[-1] = _ConfigBlock(
                last.start_ms,
                row.ts_ms,
                last.min_incentive_size,
                last.max_incentive_spread,
            )
        blocks.append(
            _ConfigBlock(
                row.ts_ms,
                None,
                row.min_incentive_size,
                row.max_incentive_spread,
            )
        )
    return blocks


def _choose_config_block(blocks: list[_ConfigBlock], points: list[SnapshotPoint]) -> _ConfigBlock:
    times = [point.ts_ms for point in points]
    for block in reversed(blocks):
        index = bisect_left(times, block.start_ms)
        if index < len(times) and (block.end_ms is None or times[index] < block.end_ms):
            return block
    return blocks[-1]


def _block_points(points: list[SnapshotPoint], block: _ConfigBlock) -> list[SnapshotPoint]:
    selected: list[SnapshotPoint] = []
    for point in points:
        if point.ts_ms < block.start_ms:
            continue
        if block.end_ms is not None and point.ts_ms >= block.end_ms:
            continue
        duration = point.duration_ms
        if block.end_ms is not None:
            duration = min(duration, block.end_ms - point.ts_ms)
        selected.append(
            point if duration == point.duration_ms else replace(point, duration_ms=max(0, duration))
        )
    return selected


def _rate_intervals(
    rows: list[_RateRow],
    market: Market,
    window_start_ms: int,
    window_end_ms: int,
) -> list[tuple[int, int, float]]:
    if window_end_ms <= window_start_ms:
        return []
    if not rows:
        return [(window_start_ms, window_end_ms, market.reward_daily_usd)]
    intervals: list[tuple[int, int, float]] = []
    if rows[0].ts_ms > window_start_ms:
        intervals.append((window_start_ms, rows[0].ts_ms, market.reward_daily_usd))
    for index, row in enumerate(rows):
        start = max(row.ts_ms, window_start_ms)
        next_ts = rows[index + 1].ts_ms if index + 1 < len(rows) else window_end_ms
        end = min(next_ts, window_end_ms)
        if end > start:
            intervals.append((start, end, row.reward_daily_usd))
    return intervals


def _weighted_rate(
    points: list[SnapshotPoint],
    intervals: list[tuple[int, int, float]],
    fallback_rate: float,
) -> float:
    total = 0.0
    weighted = 0.0
    rate_index = 0
    interval_count = len(intervals)
    for point in points:
        if point.duration_ms <= 0:
            continue
        start = point.ts_ms
        end = start + point.duration_ms
        while rate_index < interval_count and intervals[rate_index][1] <= start:
            rate_index += 1
        index = rate_index
        while index < interval_count and intervals[index][0] < end:
            overlap_start = max(start, intervals[index][0])
            overlap_end = min(end, intervals[index][1])
            if overlap_end > overlap_start:
                duration = overlap_end - overlap_start
                weighted += intervals[index][2] * duration
                total += duration
            if intervals[index][1] <= end:
                index += 1
            else:
                break
    return weighted / total if total > 0 else fallback_rate


def _count_events(
    conn: sqlite3.Connection,
    condition_id: str,
    event: str,
    window_start_ms: int,
    window_end_ms: int,
    asset_id: str | None = None,
) -> int:
    sql = (
        "SELECT COUNT(*) FROM feed_events e "
        "JOIN session_markets sm ON sm.session_id = e.session_id "
        "WHERE sm.condition_id = ? AND e.event = ? AND e.ts_ms BETWEEN ? AND ?"
    )
    params: list[Any] = [condition_id, event, window_start_ms, window_end_ms]
    if asset_id is not None:
        sql += " AND e.asset_id = ?"
        params.append(asset_id)
    if event == "disconnected":
        sql += " AND COALESCE(e.detail, '') != 'stopped'"
    row = conn.execute(sql, params).fetchone()
    return int(row[0])


def _jump_counts(
    segments: list[list[SnapshotPoint]],
) -> dict[tuple[int, float], int]:
    counts: dict[tuple[int, float], int] = {}
    for threshold in (_JUMPS_2C, _JUMPS_5C):
        for window_ms in WINDOWS_MS:
            counts[(window_ms, threshold)] = 0
    for segment in segments:
        points = [(point.ts_ms, point.midpoint) for point in segment]
        for threshold in (_JUMPS_2C, _JUMPS_5C):
            for window_ms in WINDOWS_MS:
                counts[(window_ms, threshold)] += count_jumps(points, window_ms, threshold)
    return counts


def _midpoint_changes(segments: list[list[SnapshotPoint]]) -> int:
    changes = 0
    for segment in segments:
        for previous, current in zip(segment, segment[1:], strict=False):
            if abs(current.midpoint - previous.midpoint) > 1e-9:
                changes += 1
    return changes


def _decide(
    observed_hours: float,
    jumps_2c_per_day: float,
    jumps_5c_per_day: float,
    estimate: RewardEstimate,
    settings: Settings,
) -> tuple[str, tuple[str, ...]]:
    if observed_hours < settings.min_hours_observed:
        return "insufficient_data", (
            f"observed {observed_hours:.2f} h, need {settings.min_hours_observed:g} h",
        )
    risky_reasons: list[str] = []
    if jumps_5c_per_day >= settings.risky_jumps_5c_per_day:
        risky_reasons.append(
            f"5c jumps per day {jumps_5c_per_day:.2f} at or above "
            f"{settings.risky_jumps_5c_per_day:g}"
        )
    if jumps_2c_per_day > settings.candidate_max_jumps_2c_per_day:
        risky_reasons.append(
            f"2c jumps per day {jumps_2c_per_day:.2f} above "
            f"{settings.candidate_max_jumps_2c_per_day:g}"
        )
    if risky_reasons:
        return "risky", tuple(risky_reasons)
    if (
        estimate.eligible
        and not estimate.below_min_payout
        and estimate.yield_pct >= settings.candidate_min_yield_pct
    ):
        return "candidate", (
            f"yield {estimate.yield_pct:.2f}% at or above {settings.candidate_min_yield_pct:g}%",
        )
    reasons: list[str] = []
    if not estimate.eligible:
        if estimate.reason == "below_min_size":
            if estimate.min_capital_usd is not None:
                reasons.append(f"below min size, needs ${estimate.min_capital_usd:.2f} capital")
            else:
                reasons.append("below min size")
        elif estimate.reason == "price_out_of_range":
            reasons.append("quote price out of range")
        elif estimate.reason == "no_snapshots":
            reasons.append("no book snapshots")
        else:
            reasons.append(estimate.reason or "not eligible")
    elif estimate.below_min_payout:
        reasons.append(f"daily reward ${estimate.reward_daily_usd:.2f} below 1 USD payout floor")
    elif estimate.yield_pct < settings.candidate_min_yield_pct:
        reasons.append(
            f"yield {estimate.yield_pct:.2f}% below {settings.candidate_min_yield_pct:g}%"
        )
    if not reasons:
        reasons.append("does not meet candidate rules")
    return "neutral", tuple(reasons)


def _market_report(
    conn: sqlite3.Connection,
    market: Market,
    settings: Settings,
    capital_usd: float,
    window_start_ms: int,
    window_end_ms: int,
    interval_cache: dict[int, list[Interval]],
) -> MarketReport:
    sessions, connected_intervals = market_feed_intervals(
        conn, market.condition_id, window_start_ms, window_end_ms, interval_cache
    )
    recorded_ms = total_ms(recorded_intervals(sessions, window_start_ms, window_end_ms))
    connected_ms = total_ms(connected_intervals)
    uptime_pct = 100 * connected_ms / recorded_ms if recorded_ms > 0 else 0.0
    disconnects = _count_events(
        conn, market.condition_id, "disconnected", window_start_ms, window_end_ms
    )
    resyncs = _count_events(
        conn,
        market.condition_id,
        "resync_requested",
        window_start_ms,
        window_end_ms,
        asset_id=market.yes_token,
    )
    snapshot_row = conn.execute(
        "SELECT COUNT(*) FROM book_snapshots WHERE asset_id = ? AND ts_ms BETWEEN ? AND ?",
        (market.yes_token, window_start_ms, window_end_ms),
    ).fetchone()
    snapshots = int(snapshot_row[0])
    max_gap_ms = max_snapshot_gap_ms(settings)
    snapshot_rows = conn.execute(
        "SELECT ts_ms, midpoint, spread, adjusted_midpoint, "
        "eligible_bid_usd + eligible_ask_usd, q_bid, q_ask "
        "FROM book_snapshots WHERE asset_id = ? AND ts_ms BETWEEN ? AND ? "
        "ORDER BY ts_ms",
        (market.yes_token, window_start_ms, window_end_ms),
    )
    segments = build_segments(snapshot_rows, connected_intervals, max_gap_ms)
    segment_points = [point for segment in segments for point in segment]
    observed_ms = sum(point.duration_ms for point in segment_points)
    observed_hours = observed_ms / 3_600_000
    spread_pairs = [(point.spread, point.duration_ms) for point in segment_points]
    mean_spread = time_weighted_mean(spread_pairs)
    median_spread = time_weighted_median(spread_pairs)
    mean_spread_cents = None if mean_spread is None else mean_spread * 100
    median_spread_cents = None if median_spread is None else median_spread * 100
    observed_minutes = observed_ms / 60_000
    changes = _midpoint_changes(segments)
    changes_per_minute = changes / observed_minutes if observed_minutes > 0 else 0.0

    jump_counts = _jump_counts(segments)
    jumps_2c_5s = jump_counts[(_WINDOW_5S, _JUMPS_2C)]
    jumps_2c_30s = jump_counts[(_WINDOW_30S, _JUMPS_2C)]
    jumps_2c_60s = jump_counts[(_WINDOW_60S, _JUMPS_2C)]
    jumps_5c_5s = jump_counts[(_WINDOW_5S, _JUMPS_5C)]
    jumps_5c_30s = jump_counts[(_WINDOW_30S, _JUMPS_5C)]
    jumps_5c_60s = jump_counts[(_WINDOW_60S, _JUMPS_5C)]
    observed_days = observed_ms / 86_400_000
    jumps_2c_per_day = jumps_2c_60s / observed_days if observed_days > 0 else 0.0
    jumps_5c_per_day = jumps_5c_60s / observed_days if observed_days > 0 else 0.0

    rate_rows = _rate_history(conn, market.condition_id, window_start_ms, window_end_ms)
    blocks = _config_blocks(rate_rows, market, window_start_ms)
    block = _choose_config_block(blocks, segment_points)
    estimate_points = _block_points(segment_points, block)
    rate_intervals = _rate_intervals(rate_rows, market, window_start_ms, window_end_ms)
    fallback_rate = rate_rows[-1].reward_daily_usd if rate_rows else market.reward_daily_usd
    reward_rate = _weighted_rate(estimate_points, rate_intervals, fallback_rate)
    eligible_pairs = [(point.eligible_usd, point.duration_ms) for point in estimate_points]
    mean_competing = time_weighted_mean(eligible_pairs)
    mean_competing_usd = 0.0 if mean_competing is None else mean_competing
    midpoint_pairs = [(point.adjusted_midpoint, point.duration_ms) for point in estimate_points]
    mean_midpoint = time_weighted_mean(midpoint_pairs)
    competition_pairs = [
        (
            competitor_score(point.q_bid, point.q_ask, point.adjusted_midpoint),
            point.duration_ms,
        )
        for point in estimate_points
    ]
    competition = time_weighted_mean(competition_pairs)
    if mean_midpoint is not None and competition is not None:
        estimate = estimate_reward(
            capital_usd=capital_usd,
            quote_distance_fraction=settings.quote_distance_fraction,
            midpoint=mean_midpoint,
            min_incentive_size=block.min_incentive_size,
            max_incentive_spread=block.max_incentive_spread,
            competition_score=competition,
            reward_daily_usd=reward_rate,
            eligible_usd=mean_competing_usd,
        )
    else:
        estimate = no_snapshot_estimate(capital_usd, mean_competing_usd)

    trade_row = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(price * size), 0.0) FROM trades "
        "WHERE condition_id = ? AND ts_ms BETWEEN ? AND ?",
        (market.condition_id, window_start_ms, window_end_ms),
    ).fetchone()
    trades = int(trade_row[0])
    traded_usd = float(trade_row[1])
    verdict, reasons = _decide(
        observed_hours, jumps_2c_per_day, jumps_5c_per_day, estimate, settings
    )
    return MarketReport(
        condition_id=market.condition_id,
        question=market.question,
        slug=market.slug,
        recorded_hours=recorded_ms / 3_600_000,
        observed_hours=observed_hours,
        uptime_pct=uptime_pct,
        disconnects=disconnects,
        resyncs=resyncs,
        snapshots=snapshots,
        trades=trades,
        traded_usd=traded_usd,
        mean_spread_cents=mean_spread_cents,
        median_spread_cents=median_spread_cents,
        midpoint_changes_per_minute=changes_per_minute,
        jumps_2c_5s=jumps_2c_5s,
        jumps_2c_30s=jumps_2c_30s,
        jumps_2c_60s=jumps_2c_60s,
        jumps_5c_5s=jumps_5c_5s,
        jumps_5c_30s=jumps_5c_30s,
        jumps_5c_60s=jumps_5c_60s,
        jumps_2c_per_day=jumps_2c_per_day,
        jumps_5c_per_day=jumps_5c_per_day,
        mean_competing_usd=mean_competing_usd,
        mean_reward_rate_usd=reward_rate,
        mean_adjusted_midpoint=mean_midpoint,
        eligible=estimate.eligible,
        reason=estimate.reason,
        quote_distance=estimate.quote_distance,
        quote_bid=estimate.quote_bid,
        quote_ask=estimate.quote_ask,
        bid_shares=estimate.bid_shares,
        ask_shares=estimate.ask_shares,
        our_score=estimate.our_score,
        competition_score=estimate.competition_score,
        share=estimate.share,
        reward_daily_usd=estimate.reward_daily_usd,
        yield_pct=estimate.yield_pct,
        below_min_payout=estimate.below_min_payout,
        min_capital_usd=estimate.min_capital_usd,
        usd_share=estimate.usd_share,
        verdict=verdict,
        reasons=reasons,
    )


def build_report(
    conn: sqlite3.Connection,
    settings: Settings,
    hours: float,
    capital: float,
    now_ms: int | None = None,
) -> Report:
    window_end_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    window_start_ms = window_end_ms - int(round(hours * 3_600_000))
    parameters = {
        "hours": float(hours),
        "capital_usd": float(capital),
        "quote_distance_fraction": settings.quote_distance_fraction,
        "min_hours_observed": settings.min_hours_observed,
        "candidate_min_yield_pct": settings.candidate_min_yield_pct,
        "candidate_max_jumps_2c_per_day": settings.candidate_max_jumps_2c_per_day,
        "risky_jumps_5c_per_day": settings.risky_jumps_5c_per_day,
        "snapshot_heartbeat_sec": settings.snapshot_heartbeat_sec,
    }
    all_sessions = _load_sessions(conn)
    overall_recorded = recorded_intervals(all_sessions, window_start_ms, window_end_ms)
    overall_connected = connected_intervals_for_sessions(
        conn, all_sessions, window_start_ms, window_end_ms
    )
    recorded_ms = total_ms(overall_recorded)
    overall_uptime_pct = 100 * total_ms(overall_connected) / recorded_ms if recorded_ms > 0 else 0.0
    market_rows = conn.execute(
        "SELECT m.* FROM markets m WHERE "
        "EXISTS (SELECT 1 FROM book_snapshots s "
        "WHERE s.asset_id = m.yes_token AND s.ts_ms BETWEEN ? AND ?) "
        "OR EXISTS (SELECT 1 FROM trades t "
        "WHERE t.condition_id = m.condition_id AND t.ts_ms BETWEEN ? AND ?) "
        "ORDER BY m.condition_id",
        (window_start_ms, window_end_ms, window_start_ms, window_end_ms),
    ).fetchall()
    interval_cache: dict[int, list[Interval]] = {}
    rows = [
        _market_report(
            conn,
            market_from_row(row),
            settings,
            capital,
            window_start_ms,
            window_end_ms,
            interval_cache,
        )
        for row in market_rows
    ]
    rows.sort(key=lambda row: (_VERDICT_RANK[row.verdict], -row.yield_pct, row.condition_id))
    return Report(
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        hours=float(hours),
        capital_usd=float(capital),
        parameters=parameters,
        overall_uptime_pct=overall_uptime_pct,
        rows=tuple(rows),
    )


_CSV_FIELDS = [field.name for field in fields(MarketReport)]


def _flat_row(row: MarketReport) -> dict[str, Any]:
    data = asdict(row)
    data["reasons"] = " | ".join(row.reasons)
    return data


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def export_csv(report: Report, path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row in report.rows:
            data = _flat_row(row)
            writer.writerow({key: _csv_cell(value) for key, value in data.items()})


def export_json(report: Report, path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "window_start_ms": report.window_start_ms,
        "window_end_ms": report.window_end_ms,
        "hours": report.hours,
        "capital_usd": report.capital_usd,
        "overall_uptime_pct": report.overall_uptime_pct,
        "parameters": report.parameters,
        "rows": [{**asdict(row), "reasons": list(row.reasons)} for row in report.rows],
    }
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _format_time(ts_ms: int) -> str:
    return (_EPOCH + timedelta(milliseconds=ts_ms)).strftime("%Y-%m-%d %H:%M UTC")


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else f"{text[: width - 3].rstrip()}..."


def _num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _usd(value: float | None) -> str:
    return "-" if value is None else f"${value:,.2f}"


def _market_label(row: MarketReport, width: int) -> str:
    return _clip(row.slug or row.question or row.condition_id, width)


def _estimate_status(row: MarketReport) -> str:
    if not row.eligible:
        if row.reason == "below_min_size":
            return "below min size"
        if row.reason == "price_out_of_range":
            return "price out of range"
        if row.reason == "no_snapshots":
            return "no snapshots"
        return row.reason or "not eligible"
    if row.below_min_payout:
        return "eligible, < $1/day"
    return "eligible"


def _setup_table(title: str) -> Table:
    table = Table(
        title=title,
        title_justify="left",
        title_style="bold",
        box=None,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
        header_style="bold",
    )
    return table


def _collection_table(report: Report) -> Table:
    table = _setup_table("Market quality and verdict")
    table.add_column("Market", no_wrap=True)
    table.add_column("Verdict", no_wrap=True)
    table.add_column("Obs h", justify="right", no_wrap=True)
    table.add_column("Rec h", justify="right", no_wrap=True)
    table.add_column("Up %", justify="right", no_wrap=True)
    table.add_column("D/R", justify="right", no_wrap=True)
    for row in report.rows:
        table.add_row(
            Text(_market_label(row, 24)),
            Text(row.verdict, style=_VERDICT_STYLES[row.verdict]),
            _num(row.observed_hours),
            _num(row.recorded_hours),
            f"{row.uptime_pct:.1f}",
            f"{row.disconnects:,}/{row.resyncs:,}",
        )
    return table


def _book_table(report: Report) -> Table:
    table = _setup_table("Book quality and activity")
    table.add_column("Market", no_wrap=True)
    table.add_column("Mean spr c", justify="right", no_wrap=True)
    table.add_column("Med spr c", justify="right", no_wrap=True)
    table.add_column("Mid/min", justify="right", no_wrap=True)
    table.add_column("Snap/Trd", justify="right", no_wrap=True)
    table.add_column("Traded $", justify="right", no_wrap=True)
    for row in report.rows:
        snap_trades = f"{row.snapshots:,}/{row.trades:,}"
        table.add_row(
            Text(_market_label(row, 18)),
            _num(row.mean_spread_cents),
            _num(row.median_spread_cents),
            _num(row.midpoint_changes_per_minute),
            snap_trades,
            _usd(row.traded_usd),
        )
    return table


def _jumps_table(report: Report) -> Table:
    table = _setup_table("Midpoint jumps")
    table.add_column("Market", no_wrap=True)
    table.add_column("2c 5s", justify="right", no_wrap=True)
    table.add_column("2c 30s", justify="right", no_wrap=True)
    table.add_column("2c 60s", justify="right", no_wrap=True)
    table.add_column("5c 5s", justify="right", no_wrap=True)
    table.add_column("5c 30s", justify="right", no_wrap=True)
    table.add_column("5c 60s", justify="right", no_wrap=True)
    table.add_column("2c/d", justify="right", no_wrap=True)
    table.add_column("5c/d", justify="right", no_wrap=True)
    for row in report.rows:
        table.add_row(
            Text(_market_label(row, 18)),
            f"{row.jumps_2c_5s:,}",
            f"{row.jumps_2c_30s:,}",
            f"{row.jumps_2c_60s:,}",
            f"{row.jumps_5c_5s:,}",
            f"{row.jumps_5c_30s:,}",
            f"{row.jumps_5c_60s:,}",
            _num(row.jumps_2c_per_day, 1),
            _num(row.jumps_5c_per_day, 1),
        )
    return table


def _quote_table(report: Report) -> Table:
    table = _setup_table("Reward estimate")
    table.add_column("Market", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Bid/Ask", justify="right", no_wrap=True)
    table.add_column("Share %", justify="right", no_wrap=True)
    table.add_column("Yield %", justify="right", no_wrap=True)
    for row in report.rows:
        quotes = (
            "-"
            if row.quote_bid is None or row.quote_ask is None
            else f"{row.quote_bid:.3f}/{row.quote_ask:.3f}"
        )
        table.add_row(
            Text(_market_label(row, 24)),
            Text(_estimate_status(row)),
            quotes,
            f"{100 * row.share:,.1f}",
            _num(row.yield_pct),
        )
    return table


def _money_table(report: Report) -> Table:
    table = _setup_table("Reward money")
    table.add_column("Market", no_wrap=True)
    table.add_column("Comp $", justify="right", no_wrap=True)
    table.add_column("Rate $/d", justify="right", no_wrap=True)
    table.add_column("Daily $", justify="right", no_wrap=True)
    table.add_column("Min cap $", justify="right", no_wrap=True)
    for row in report.rows:
        table.add_row(
            Text(_market_label(row, 24)),
            _usd(row.mean_competing_usd),
            _usd(row.mean_reward_rate_usd),
            _usd(row.reward_daily_usd),
            _usd(row.min_capital_usd),
        )
    return table


def _scores_table(report: Report) -> Table:
    table = _setup_table("Scores and capital share")
    table.add_column("Market", no_wrap=True)
    table.add_column("Our score", justify="right", no_wrap=True)
    table.add_column("Comp score", justify="right", no_wrap=True)
    table.add_column("USD share", justify="right", no_wrap=True)
    for row in report.rows:
        table.add_row(
            Text(_market_label(row, 24)),
            _num(row.our_score),
            _num(row.competition_score),
            f"{row.usd_share:.2f}",
        )
    return table


def _legend() -> Text:
    return Text(
        "Obs h/Rec h = observed/recorded hours. Up % = uptime. D/R = disconnects/resyncs.\n"
        "Mean/Med spr c = spread cents. Mid/min = midpoint changes per minute.\n"
        "Snap/Trd = snapshots/trades. 2c/5c = jump thresholds. Rows show 5s, 30s, 60s.\n"
        "2c/d and 5c/d = jumps per day. Status = reward eligibility.\n"
        "Share % = capital share. Comp $ = mean competing USD.\n"
        "Rate $/d = mean reward rate. Daily $ = estimated reward.\n"
        "Min cap $ = capital for min size. Yield % = daily yield.\n"
        "USD share = C/(C+eligible USD).",
        style="dim",
    )


def render_report(report: Report) -> Group:
    header = Text()
    header.append(
        f"Window: {_format_time(report.window_start_ms)} to {_format_time(report.window_end_ms)} "
        f"({report.hours:g} h)\n",
        style="bold",
    )
    header.append(
        f"Capital: ${report.capital_usd:,.2f}   Overall uptime: {report.overall_uptime_pct:.1f}%"
    )
    caption = Text(
        "Estimate ignores fills, adverse selection losses and fees,\nso yield is not profit.",
        style="italic dim",
    )
    if not report.rows:
        message = Text(
            "No recorded market data in this window. Check the recorder or widen the window.",
            style="yellow",
        )
        return Group(header, Text(""), message, Text(""), caption)
    slug_lines = [
        Text(row.slug or row.question or row.condition_id, no_wrap=True, overflow="ignore")
        for row in report.rows
    ]
    return Group(
        header,
        Text(""),
        _collection_table(report),
        Text(""),
        _book_table(report),
        Text(""),
        _jumps_table(report),
        Text(""),
        _quote_table(report),
        Text(""),
        _money_table(report),
        Text(""),
        _scores_table(report),
        Text(""),
        Text("Market slugs:", style="bold"),
        *slug_lines,
        Text(""),
        _legend(),
        Text(""),
        caption,
    )
