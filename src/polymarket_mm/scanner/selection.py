"""Pick markets for the recorder, from explicit ids or the latest scan."""

import asyncio
import sqlite3
import time

from polymarket_mm.client import PolymarketClient
from polymarket_mm.config import Settings
from polymarket_mm.models import GammaMarket, Market, RewardConfig
from polymarket_mm.scanner.filters import top_n_exclusion
from polymarket_mm.scanner.service import run_scan, save_scan
from polymarket_mm.storage.markets import market_from_row, upsert_markets


class MarketSelectionError(Exception):
    """The requested markets cannot be resolved."""


def _now_ms() -> int:
    return int(time.time() * 1000)


async def resolve_markets(
    settings: Settings,
    client: PolymarketClient,
    conn: sqlite3.Connection,
    top: int,
    wanted: list[str],
    include_wide: bool = False,
) -> list[Market]:
    now_ms = _now_ms()
    if wanted:
        chosen = await _resolve_wanted(client, wanted)
    else:
        chosen = await _from_latest_scan(settings, client, conn, top, include_wide, now_ms)
    if not chosen:
        if wanted:
            raise MarketSelectionError("no markets left to record")
        raise MarketSelectionError(
            "no markets passed the Top N filters. Relax MAX_SPREAD_MULTIPLE or "
            "MIN_VOLUME_24H_USD, or pass --include-wide"
        )
    with conn:
        upsert_markets(conn, chosen, now_ms)
    return chosen


def _wanted_problem(gamma: GammaMarket | None, rewards: dict[str, RewardConfig]) -> str | None:
    if gamma is None:
        return "not found"
    if gamma.closed:
        return "closed"
    if len(gamma.clob_token_ids) != 2:
        return "needs 2 tokens"
    reward = rewards.get(gamma.condition_id)
    if reward is None or reward.total_daily_rate <= 0:
        return "no active reward"
    return None


async def _resolve_wanted(client: PolymarketClient, wanted: list[str]) -> list[Market]:
    items = list(dict.fromkeys(wanted))
    condition_ids = [item for item in items if item.startswith("0x")]
    slugs = [item for item in items if not item.startswith("0x")]

    gammas_by_id: dict[str, GammaMarket] = {}
    if condition_ids:
        gammas_by_id = {
            gamma.condition_id: gamma for gamma in await client.fetch_markets(condition_ids)
        }
    slug_results = await asyncio.gather(*(client.fetch_market_by_slug(slug) for slug in slugs))
    gammas_by_slug = dict(zip(slugs, slug_results, strict=True))
    rewards = {reward.condition_id: reward for reward in await client.fetch_reward_configs()}

    chosen: list[Market] = []
    seen: set[str] = set()
    errors: list[str] = []
    for item in items:
        gamma = gammas_by_id.get(item) if item.startswith("0x") else gammas_by_slug[item]
        problem = _wanted_problem(gamma, rewards)
        if problem is not None:
            errors.append(f"{item}: {problem}")
            continue
        assert gamma is not None
        market = Market.from_payloads(gamma, rewards[gamma.condition_id])
        if market.condition_id not in seen:
            seen.add(market.condition_id)
            chosen.append(market)
    if errors:
        raise MarketSelectionError("\n".join(errors))
    return chosen


_SCAN_ROWS = (
    "SELECT m.*, r.rank AS scan_rank, r.reward_daily_usd AS scan_reward_daily_usd, "
    "r.min_incentive_size AS scan_min_incentive_size, "
    "r.max_incentive_spread AS scan_max_incentive_spread, r.midpoint AS scan_midpoint, "
    "r.spread AS scan_spread, r.competing_usd AS scan_competing_usd, r.score AS scan_score, "
    "r.volume_24h_usd AS scan_volume_24h_usd, r.hours_to_expiry AS scan_hours_to_expiry "
    "FROM scan_results AS r JOIN markets AS m "
    "ON m.condition_id = r.condition_id WHERE r.scan_id = ? ORDER BY r.rank"
)


def latest_scan(conn: sqlite3.Connection) -> sqlite3.Row | None:
    """The newest saved scan, or None before the first scan."""
    return conn.execute("SELECT * FROM scans ORDER BY ts_ms DESC, id DESC LIMIT 1").fetchone()


def scan_rows(conn: sqlite3.Connection, scan_id: int) -> list[sqlite3.Row]:
    """Ranked rows of one scan: the market columns plus the scan_* metrics."""
    return conn.execute(_SCAN_ROWS, (scan_id,)).fetchall()


def _passes_top_n(
    settings: Settings,
    competing_usd: float,
    spread: float,
    max_incentive_spread: float,
    volume_24h_usd: float,
    include_wide: bool,
) -> bool:
    if include_wide:
        return True
    return (
        top_n_exclusion(
            competing_usd,
            spread,
            max_incentive_spread,
            volume_24h_usd,
            settings,
        )
        is None
    )


async def _from_latest_scan(
    settings: Settings,
    client: PolymarketClient,
    conn: sqlite3.Connection,
    top: int,
    include_wide: bool,
    now_ms: int,
) -> list[Market]:
    scan = latest_scan(conn)
    if scan is not None and now_ms - scan["ts_ms"] < settings.scan_max_age_min * 60_000:
        rows = scan_rows(conn, scan["id"])
        chosen: list[Market] = []
        for row in rows:
            market = market_from_row(row)
            hours = market.hours_to_expiry(now_ms)
            if hours is not None and hours < settings.min_hours_to_expiry:
                continue
            if not _passes_top_n(
                settings,
                row["scan_competing_usd"],
                row["scan_spread"],
                row["scan_max_incentive_spread"],
                row["scan_volume_24h_usd"],
                include_wide,
            ):
                continue
            chosen.append(market)
            if len(chosen) == top:
                break
        return chosen

    outcome = await run_scan(settings, client, now_ms)
    save_scan(conn, outcome)
    chosen = []
    for row in outcome.rows:
        market = row.market
        hours = market.hours_to_expiry(now_ms)
        if hours is not None and hours < settings.min_hours_to_expiry:
            continue
        if not _passes_top_n(
            settings,
            row.metrics.eligible_usd,
            row.metrics.spread,
            market.max_incentive_spread,
            market.volume_24h_usd,
            include_wide,
        ):
            continue
        chosen.append(market)
        if len(chosen) == top:
            break
    return chosen
