"""Read-only queries behind the dashboard: scan summary, recorder status and ranking.

Scores, filters, jumps and reward estimates come from scanner and analytics. This
module only joins their results.
"""

import sqlite3
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from polymarket_mm.analytics.report import MarketReport, Report, build_report
from polymarket_mm.config import Settings
from polymarket_mm.models import Market
from polymarket_mm.scanner.filters import top_n_exclusion
from polymarket_mm.scanner.selection import latest_scan, scan_rows
from polymarket_mm.storage.markets import market_from_row

DAY_MS = 86_400_000
_MARKET_URL = "https://polymarket.com/market/"


@dataclass(frozen=True, slots=True)
class MarketQuery:
    include_wide: bool
    min_vol: float
    max_spread_mult: float
    capital: float
    hours: float


class ReportCache:
    """Share one report between requests for the same window and capital.

    The report reads every snapshot of the window, so it is the costly part of a
    refresh. The lock keeps a single computation in flight: several tabs, or a refresh
    slower than its interval, wait for one result instead of piling up readers.
    The entry lives at least ttl_sec, and longer when the computation was slow, so a
    costly window does not run again on every refresh.
    """

    def __init__(self, ttl_sec: float, max_entries: int = 16) -> None:
        self._ttl_sec = ttl_sec
        self._max_entries = max_entries
        self._lock = threading.Lock()
        # key -> (created, report, ttl, compute seconds)
        self._entries: dict[tuple[float, float], tuple[float, Report, float, float]] = {}

    def get(
        self,
        conn: sqlite3.Connection,
        settings: Settings,
        hours: float,
        capital: float,
        now_ms: int,
    ) -> tuple[Report, float]:
        key = (hours, capital)
        with self._lock:
            now = time.monotonic()
            entry = self._entries.get(key)
            if entry is not None and now - entry[0] < entry[2]:
                return entry[1], entry[3]
            started = time.monotonic()
            report = build_report(conn, settings, hours, capital, now_ms)
            elapsed = time.monotonic() - started
            if self._ttl_sec <= 0:
                self._entries.pop(key, None)
                return report, elapsed
            now = time.monotonic()
            ttl = max(self._ttl_sec, 20.0 * elapsed)
            fresh = {k: value for k, value in self._entries.items() if now - value[0] < value[2]}
            fresh[key] = (now, report, ttl, elapsed)
            while len(fresh) > self._max_entries:
                oldest = min(fresh, key=lambda k: fresh[k][0])
                del fresh[oldest]
            self._entries = fresh
            return report, elapsed


def market_url(slug: str) -> str | None:
    return f"{_MARKET_URL}{quote(slug, safe='')}" if slug else None


def recorder_stale_after_sec(settings: Settings) -> float:
    """A live recorder writes every token at each heartbeat, so two misses mean it stopped."""
    return 2 * settings.snapshot_heartbeat_sec + settings.batch_flush_sec


def find_market(conn: sqlite3.Connection, market_id: str) -> Market | None:
    """Look a market up by condition id first, then by slug."""
    row = conn.execute(
        "SELECT * FROM markets WHERE condition_id = ? OR slug = ? "
        "ORDER BY condition_id = ? DESC LIMIT 1",
        (market_id, market_id, market_id),
    ).fetchone()
    return None if row is None else market_from_row(row)


def _top_n_reason(row: sqlite3.Row, settings: Settings) -> str | None:
    return top_n_exclusion(
        row["scan_competing_usd"],
        row["scan_spread"],
        row["scan_max_incentive_spread"],
        row["scan_volume_24h_usd"],
        settings,
    )


def _scan_summary(
    conn: sqlite3.Connection, settings: Settings, now_ms: int
) -> dict[str, Any] | None:
    scan = latest_scan(conn)
    if scan is None:
        return None
    rows = scan_rows(conn, scan["id"])
    return {
        "id": scan["id"],
        "ts_ms": scan["ts_ms"],
        "age_sec": (now_ms - scan["ts_ms"]) / 1000,
        "rewarded_count": scan["rewarded_count"],
        "kept_count": scan["kept_count"],
        "top_n_count": sum(1 for row in rows if _top_n_reason(row, settings) is None),
    }


def _recorder_sessions(conn: sqlite3.Connection, now_ms: int, live_ms: float) -> list[int]:
    """Sessions still being written, newest first. Falls back to the newest session.

    Two recorders can run at once, and a short run can start and end while a long one
    keeps writing, so the newest session alone does not tell whether recording goes on.
    """
    live = conn.execute(
        "SELECT id FROM sessions WHERE ended_ms IS NULL AND last_seen_ms >= ? "
        "ORDER BY started_ms DESC, id DESC",
        (now_ms - live_ms,),
    ).fetchall()
    if live:
        return [row["id"] for row in live]
    newest = conn.execute(
        "SELECT id FROM sessions ORDER BY started_ms DESC, id DESC LIMIT 1"
    ).fetchone()
    return [] if newest is None else [newest["id"]]


def _last_snapshot_ms(conn: sqlite3.Connection, tokens: set[str]) -> int | None:
    """Newest snapshot of the tokens, one index seek per token."""
    newest: int | None = None
    for token in tokens:
        ts_ms = conn.execute(
            "SELECT MAX(ts_ms) FROM book_snapshots WHERE asset_id = ?", (token,)
        ).fetchone()[0]
        if ts_ms is not None and (newest is None or ts_ms > newest):
            newest = int(ts_ms)
    return newest


def _recorder_status(
    conn: sqlite3.Connection | None, settings: Settings, now_ms: int
) -> dict[str, Any]:
    stale_after = recorder_stale_after_sec(settings)
    status: dict[str, Any] = {
        "status": "never",
        "active": False,
        "last_snapshot_ms": None,
        "last_snapshot_age_sec": None,
        "stale_after_sec": stale_after,
        "session_id": None,
        "session_started_ms": None,
        "markets_monitored": 0,
        "reconnects_24h": 0,
        "disconnects_24h": 0,
    }
    if conn is None:
        return status
    session_ids = _recorder_sessions(conn, now_ms, stale_after * 1000)
    if not session_ids:
        return status
    marks = ", ".join("?" for _ in session_ids)
    monitored = conn.execute(
        "SELECT DISTINCT m.condition_id, m.yes_token, m.no_token FROM session_markets sm "
        f"JOIN markets m ON m.condition_id = sm.condition_id WHERE sm.session_id IN ({marks})",
        session_ids,
    ).fetchall()
    session = conn.execute(
        "SELECT started_ms, ended_ms FROM sessions WHERE id = ?", (session_ids[0],)
    ).fetchone()
    started_ms = session["started_ms"]
    since_ms = now_ms - DAY_MS
    # A reconnect is any connect after the first one of its session.
    reconnects = conn.execute(
        "SELECT COUNT(*) FROM feed_events e WHERE e.event = 'connected' "
        "AND e.ts_ms BETWEEN ? AND ? AND EXISTS ("
        "SELECT 1 FROM feed_events p WHERE p.session_id = e.session_id "
        "AND p.event = 'connected' "
        "AND (p.ts_ms < e.ts_ms OR (p.ts_ms = e.ts_ms AND p.rowid < e.rowid)))",
        (since_ms, now_ms),
    ).fetchone()[0]
    disconnects = conn.execute(
        "SELECT COUNT(*) FROM feed_events WHERE event = 'disconnected' "
        "AND COALESCE(detail, '') != 'stopped' AND ts_ms BETWEEN ? AND ?",
        (since_ms, now_ms),
    ).fetchone()[0]
    tokens = {token for row in monitored for token in (row["yes_token"], row["no_token"])}
    last_ms = _last_snapshot_ms(conn, tokens)
    age_sec = None if last_ms is None else (now_ms - last_ms) / 1000
    active = session["ended_ms"] is None and age_sec is not None and age_sec <= stale_after
    return {
        **status,
        "status": "active" if active else "stopped",
        "active": active,
        "last_snapshot_ms": last_ms,
        "last_snapshot_age_sec": age_sec,
        "session_id": session_ids[0],
        "session_started_ms": started_ms,
        "markets_monitored": len(monitored),
        "reconnects_24h": reconnects,
        "disconnects_24h": disconnects,
    }


def overview(conn: sqlite3.Connection | None, settings: Settings, now_ms: int) -> dict[str, Any]:
    """Latest scan, recorder health and database location. conn is None without a database."""
    db_path = Path(settings.db_path).resolve()
    return {
        "now_ms": now_ms,
        "db_path": str(db_path),
        "db_exists": conn is not None,
        "db_size_bytes": db_path.stat().st_size if conn is not None else None,
        "scan": None if conn is None else _scan_summary(conn, settings, now_ms),
        "recorder": _recorder_status(conn, settings, now_ms),
    }


def _report_payload(report: MarketReport | None) -> dict[str, Any] | None:
    return None if report is None else {**asdict(report), "reasons": list(report.reasons)}


def _entry(
    market: Market,
    now_ms: int,
    report: MarketReport | None,
    scan: sqlite3.Row | None = None,
    exclusion: str | None = None,
) -> dict[str, Any]:
    """One ranking row. Without a scan row the scan-time metrics are unknown, not zero."""
    hours = market.hours_to_expiry(now_ms)
    if hours is None and scan is not None:
        hours = scan["scan_hours_to_expiry"]
    entry: dict[str, Any] = {
        "condition_id": market.condition_id,
        "question": market.question,
        "slug": market.slug,
        "url": market_url(market.slug),
        "in_scan": scan is not None,
        "rank": None,
        "reward_daily_usd": market.reward_daily_usd,
        "min_incentive_size": market.min_incentive_size,
        "max_incentive_spread": market.max_incentive_spread,
        "midpoint": None,
        "spread": None,
        "competing_usd": None,
        "score": None,
        "volume_24h_usd": market.volume_24h_usd,
        "hours_to_expiry": hours,
        "end_ts_ms": market.end_ts_ms,
        "top_n_exclusion": exclusion,
        "report": _report_payload(report),
    }
    if scan is None:
        return entry
    return {
        **entry,
        "rank": scan["scan_rank"],
        "reward_daily_usd": scan["scan_reward_daily_usd"],
        "min_incentive_size": scan["scan_min_incentive_size"],
        "max_incentive_spread": scan["scan_max_incentive_spread"],
        "midpoint": scan["scan_midpoint"],
        "spread": scan["scan_spread"],
        "competing_usd": scan["scan_competing_usd"],
        "score": scan["scan_score"],
        "volume_24h_usd": scan["scan_volume_24h_usd"],
    }


def _recorded_outside_scan(conn: sqlite3.Connection, condition_ids: list[str]) -> list[Market]:
    if not condition_ids:
        return []
    marks = ", ".join("?" for _ in condition_ids)
    rows = conn.execute(
        f"SELECT * FROM markets WHERE condition_id IN ({marks}) ORDER BY condition_id",
        condition_ids,
    )
    return [market_from_row(row) for row in rows]


def markets(
    conn: sqlite3.Connection | None,
    settings: Settings,
    query: MarketQuery,
    now_ms: int,
    cache: ReportCache | None = None,
) -> dict[str, Any]:
    """Latest scan in rank order, joined with the report of the recorded window.

    Recorded markets that left the scan follow at the end, outside the Top N filters,
    the same way record --markets bypasses them.
    """
    payload: dict[str, Any] = {
        "scan": None,
        "params": asdict(query),
        "window_start_ms": now_ms - int(round(query.hours * 3_600_000)),
        "window_end_ms": now_ms,
        "overall_uptime_pct": 0.0,
        "total": 0,
        "excluded": {},
        "report_compute_ms": None,
        "markets": [],
    }
    if conn is None:
        return payload
    filters = settings.model_copy(
        update={
            "max_spread_multiple": query.max_spread_mult,
            "min_volume_24h_usd": query.min_vol,
        }
    )
    started = time.monotonic()
    if cache is None:
        report = build_report(conn, settings, query.hours, query.capital, now_ms)
        compute_sec = time.monotonic() - started
    else:
        report, compute_sec = cache.get(conn, settings, query.hours, query.capital, now_ms)
    payload["report_compute_ms"] = round(compute_sec * 1000, 1)
    reports = {row.condition_id: row for row in report.rows}
    scan = latest_scan(conn)
    rows = [] if scan is None else scan_rows(conn, scan["id"])
    excluded: Counter[str] = Counter()
    entries: list[dict[str, Any]] = []
    for row in rows:
        reason = _top_n_reason(row, filters)
        if reason is not None and not query.include_wide:
            excluded[reason] += 1
            continue
        market = market_from_row(row)
        entries.append(_entry(market, now_ms, reports.get(market.condition_id), row, reason))
    scanned = {row["condition_id"] for row in rows}
    outside = [condition_id for condition_id in reports if condition_id not in scanned]
    entries.extend(
        _entry(market, now_ms, reports[market.condition_id])
        for market in _recorded_outside_scan(conn, outside)
    )
    return {
        **payload,
        "scan": None if scan is None else dict(scan),
        "window_start_ms": report.window_start_ms,
        "window_end_ms": report.window_end_ms,
        "overall_uptime_pct": report.overall_uptime_pct,
        "total": len(rows),
        "excluded": dict(excluded),
        "markets": entries,
    }
