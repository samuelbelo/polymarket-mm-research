"""Scan every rewarded market and rank it by reward per competing dollar."""

import logging
import textwrap
import time
from collections import Counter
from dataclasses import dataclass
from sqlite3 import Connection

from rich.console import Group
from rich.table import Table
from rich.text import Text

from polymarket_mm.client import PolymarketClient
from polymarket_mm.config import Settings
from polymarket_mm.models import BookPayload, GammaMarket, Market, RewardConfig
from polymarket_mm.orderbook import OrderBook
from polymarket_mm.rewards import BookMetrics, compute_metrics
from polymarket_mm.scanner.filters import exclusion_reason, top_n_exclusion
from polymarket_mm.storage.markets import upsert_markets

log = logging.getLogger(__name__)

_INSERT_SCAN = "INSERT INTO scans (ts_ms, rewarded_count, kept_count) VALUES (?, ?, ?)"
_INSERT_RESULT = (
    "INSERT INTO scan_results (scan_id, rank, condition_id, reward_daily_usd, "
    "min_incentive_size, max_incentive_spread, midpoint, spread, eligible_bid_usd, "
    "eligible_ask_usd, competing_usd, score, volume_24h_usd, hours_to_expiry) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True, slots=True)
class ScanRow:
    market: Market
    metrics: BookMetrics
    score: float
    hours_to_expiry: float


@dataclass(frozen=True, slots=True)
class ScanOutcome:
    ts_ms: int
    rewarded_count: int
    rows: list[ScanRow]
    excluded: Counter[str]


def attractiveness_score(reward_daily_usd: float, competing_usd: float) -> float:
    """Reward per competing dollar, with a one dollar floor on the denominator."""
    return reward_daily_usd / max(competing_usd, 1.0)


def _has_enough_reward(reward: RewardConfig, settings: Settings) -> bool:
    return reward.total_daily_rate > 0 and reward.total_daily_rate >= settings.min_reward_daily_usd


def _book_from_payload(token: str, payload: BookPayload) -> OrderBook:
    book = OrderBook(token)
    book.apply_snapshot(
        [(level.price, level.size) for level in payload.bids],
        [(level.price, level.size) for level in payload.asks],
        payload.timestamp,
    )
    return book


async def run_scan(
    settings: Settings, client: PolymarketClient, now_ms: int | None = None
) -> ScanOutcome:
    ts_ms = _now_ms() if now_ms is None else now_ms
    configs = await client.fetch_reward_configs()
    excluded: Counter[str] = Counter()
    rewards = []
    for reward in configs:
        if _has_enough_reward(reward, settings):
            rewards.append(reward)
        else:
            excluded["no_reward"] += 1

    gammas: list[GammaMarket] = []
    if rewards:
        gammas = await client.fetch_markets([reward.condition_id for reward in rewards])
    gamma_by_id = {gamma.condition_id: gamma for gamma in gammas}

    kept: list[tuple[Market, float]] = []
    for reward in rewards:
        gamma = gamma_by_id.get(reward.condition_id)
        if gamma is None:
            excluded["not_in_gamma"] += 1
            continue
        reason = exclusion_reason(gamma, reward, settings, ts_ms)
        if reason is not None:
            excluded[reason] += 1
            continue
        market = Market.from_payloads(gamma, reward)
        hours = market.hours_to_expiry(ts_ms)
        assert hours is not None  # exclusion_reason already rejected missing end dates
        kept.append((market, hours))

    books = await client.fetch_books([market.yes_token for market, _ in kept]) if kept else {}
    rows: list[ScanRow] = []
    for market, hours in kept:
        payload = books.get(market.yes_token)
        if payload is None:
            excluded["no_two_sided_book"] += 1
            continue
        book = _book_from_payload(market.yes_token, payload)
        if book.crossed:
            excluded["crossed_book"] += 1
            continue
        metrics = compute_metrics(book, market.min_incentive_size, market.max_incentive_spread)
        if metrics is None:
            excluded["no_two_sided_book"] += 1
            continue
        score = attractiveness_score(market.reward_daily_usd, metrics.eligible_usd)
        rows.append(ScanRow(market=market, metrics=metrics, score=score, hours_to_expiry=hours))

    rows.sort(key=lambda row: row.score, reverse=True)
    outcome = ScanOutcome(
        ts_ms=ts_ms,
        rewarded_count=len(configs),
        rows=rows,
        excluded=excluded,
    )
    log.info(
        "scan_complete",
        extra={
            "ts_ms": ts_ms,
            "rewarded_count": outcome.rewarded_count,
            "kept_count": len(rows),
            "excluded": dict(excluded),
        },
    )
    return outcome


def save_scan(conn: Connection, outcome: ScanOutcome) -> int:
    """Store the market metadata, the scan and every ranked row in one transaction."""
    with conn:
        upsert_markets(conn, (row.market for row in outcome.rows), outcome.ts_ms)
        cursor = conn.execute(
            _INSERT_SCAN, (outcome.ts_ms, outcome.rewarded_count, len(outcome.rows))
        )
        scan_id = cursor.lastrowid
        if scan_id is None:
            raise RuntimeError("scan insert returned no id")
        conn.executemany(
            _INSERT_RESULT,
            [
                (
                    scan_id,
                    rank,
                    row.market.condition_id,
                    row.market.reward_daily_usd,
                    row.market.min_incentive_size,
                    row.market.max_incentive_spread,
                    row.metrics.midpoint,
                    row.metrics.spread,
                    row.metrics.eligible_bid_usd,
                    row.metrics.eligible_ask_usd,
                    row.metrics.eligible_usd,
                    row.score,
                    row.market.volume_24h_usd,
                    row.hours_to_expiry,
                )
                for rank, row in enumerate(outcome.rows, start=1)
            ],
        )
    return scan_id


def _clip(text: str, width: int = 45) -> str:
    return text if len(text) <= width else f"{text[: width - 3].rstrip()}..."


def _expiry_text(hours: float) -> str:
    return f"{hours:.1f}h" if hours < 48 else f"{hours / 24:.1f}d"


def _top_n_pool(
    outcome: ScanOutcome, settings: Settings, include_wide: bool
) -> tuple[list[ScanRow], Counter[str]]:
    if include_wide:
        return list(outcome.rows), Counter()
    pool: list[ScanRow] = []
    excluded: Counter[str] = Counter()
    for row in outcome.rows:
        reason = top_n_exclusion(
            row.metrics.eligible_usd,
            row.metrics.spread,
            row.market.max_incentive_spread,
            row.market.volume_24h_usd,
            settings,
        )
        if reason is None:
            pool.append(row)
        else:
            excluded[reason] += 1
    return pool, excluded


def _excluded_text(excluded: Counter[str]) -> str:
    reasons = ", ".join(f"{reason}={count}" for reason, count in sorted(excluded.items()))
    return reasons or "none"


def _scan_table(title: str) -> Table:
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


def _scan_reward_table(rows: list[ScanRow]) -> Table:
    table = _scan_table("Polymarket reward scan")
    table.add_column("Rank", justify="right", no_wrap=True)
    table.add_column("Market", no_wrap=True)
    table.add_column("Reward $/d", justify="right", no_wrap=True)
    table.add_column("Min size", justify="right", no_wrap=True)
    table.add_column("Max spr c", justify="right", no_wrap=True)
    table.add_column("Expiry", justify="right", no_wrap=True)
    for rank, row in enumerate(rows, start=1):
        market = row.market
        table.add_row(
            str(rank),
            Text(_clip(market.question, 26)),
            f"{market.reward_daily_usd:,.2f}",
            f"{market.min_incentive_size:,.0f}",
            f"{market.max_incentive_spread * 100:.2f}",
            _expiry_text(row.hours_to_expiry),
        )
    return table


def _scan_book_table(rows: list[ScanRow]) -> Table:
    table = _scan_table("Book and activity")
    table.add_column("Rank", justify="right", no_wrap=True)
    table.add_column("Mid c", justify="right", no_wrap=True)
    table.add_column("Spr c", justify="right", no_wrap=True)
    table.add_column("Comp $", justify="right", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Vol 24h $", justify="right", no_wrap=True)
    for rank, row in enumerate(rows, start=1):
        metrics = row.metrics
        table.add_row(
            str(rank),
            f"{metrics.midpoint * 100:.2f}",
            f"{metrics.spread * 100:.2f}",
            f"{metrics.eligible_usd:,.2f}",
            f"{row.score:,.4f}",
            f"{row.market.volume_24h_usd:,.0f}",
        )
    return table


def render_scan(
    outcome: ScanOutcome, top: int, settings: Settings, include_wide: bool = False
) -> Group:
    pool, top_excluded = _top_n_pool(outcome, settings, include_wide)
    rows = pool[:top]
    reward_table = _scan_reward_table(rows)
    top_text = (
        "Top N filters off" if include_wide else f"Top N excluded: {_excluded_text(top_excluded)}"
    )
    caption_parts = [
        f"{outcome.rewarded_count} rewarded, {len(outcome.rows)} passed base filters, "
        f"{len(pool)} in Top N pool",
        f"Base excluded: {_excluded_text(outcome.excluded)}",
        top_text,
    ]
    reward_table.caption = "\n".join(
        line for part in caption_parts for line in textwrap.wrap(part, width=78)
    )
    parts: list[Text | Table] = [reward_table, Text(""), _scan_book_table(rows)]
    if rows:
        slug_lines = [
            Text(f"{rank} {row.market.slug}", no_wrap=True, overflow="ignore")
            for rank, row in enumerate(rows, start=1)
        ]
        parts.extend([Text(""), Text("Markets (rank slug):", style="bold"), *slug_lines])
    return Group(*parts)
