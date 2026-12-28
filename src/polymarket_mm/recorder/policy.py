"""Snapshot policy: decides when a live book becomes a book_snapshots row."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from polymarket_mm.models import Market
from polymarket_mm.orderbook import OrderBook
from polymarket_mm.rewards import BookMetrics, compute_metrics

TOP_DEPTH = 5
_EPS = 1e-9


@dataclass(slots=True)
class _TokenConfig:
    condition_id: str
    min_size: float
    max_spread: float


@dataclass(slots=True)
class _TokenState:
    needs_sync: bool = True
    last_saved_mono: float | None = None
    last_mid: tuple[float, float] | None = None
    last_depth: tuple[Any, ...] | None = None


class SnapshotPolicy:
    def __init__(
        self,
        markets: Sequence[Market],
        books: Mapping[str, OrderBook],
        *,
        session_id: int,
        snapshot_interval_sec: float,
        snapshot_heartbeat_sec: float,
        record_both_tokens: bool,
        top_depth: int = TOP_DEPTH,
    ) -> None:
        self._books = books
        self._session_id = session_id
        self._interval_sec = snapshot_interval_sec
        self._heartbeat_sec = snapshot_heartbeat_sec
        self._top_depth = top_depth
        self._connected = False
        self._configs: dict[str, _TokenConfig] = {}
        self._order: list[str] = []
        self._states: dict[str, _TokenState] = {}
        for market in markets:
            tokens = [market.yes_token]
            if record_both_tokens:
                tokens.append(market.no_token)
            for token in tokens:
                if token not in self._configs:
                    self._order.append(token)
                    self._states[token] = _TokenState()
                self._configs[token] = _TokenConfig(
                    market.condition_id,
                    market.min_incentive_size,
                    market.max_incentive_spread,
                )

    def set_connected(self, connected: bool) -> None:
        self._connected = connected

    def mark_sync(self, asset_id: str | None) -> None:
        if asset_id is None:
            return
        state = self._states.get(asset_id)
        if state is not None:
            state.needs_sync = True

    def mark_all_sync(self) -> None:
        for state in self._states.values():
            state.needs_sync = True

    def update_market(self, market: Market) -> None:
        for config in self._configs.values():
            if config.condition_id == market.condition_id:
                config.min_size = market.min_incentive_size
                config.max_spread = market.max_incentive_spread

    def handle_book(self, book: OrderBook, now_ms: int, now_mono: float) -> list[dict[str, Any]]:
        row = self._evaluate(book.asset_id, book, now_ms, now_mono)
        return [] if row is None else [row]

    def tick(self, now_ms: int, now_mono: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for token in self._order:
            book = self._books.get(token)
            if book is None:
                continue
            row = self._evaluate(token, book, now_ms, now_mono)
            if row is not None:
                rows.append(row)
        return rows

    def _evaluate(
        self, token: str, book: OrderBook, now_ms: int, now_mono: float
    ) -> dict[str, Any] | None:
        if not self._connected:
            return None
        config = self._configs.get(token)
        if config is None:
            return None
        if not book.synced or book.crossed:
            return None
        metrics = compute_metrics(book, config.min_size, config.max_spread)
        if metrics is None:
            return None
        bids, asks = book.top(self._top_depth)
        top_bids = [[price, size] for price, size in bids]
        top_asks = [[price, size] for price, size in asks]
        mid = (metrics.best_bid, metrics.best_ask)
        depth = (
            round(metrics.adjusted_midpoint, 10),
            round(metrics.eligible_bid_usd, 10),
            round(metrics.eligible_ask_usd, 10),
            round(metrics.q_bid, 10),
            round(metrics.q_ask, 10),
            tuple((round(price, 10), round(size, 10)) for price, size in bids),
            tuple((round(price, 10), round(size, 10)) for price, size in asks),
        )
        state = self._states[token]
        reason: str | None = None
        if state.needs_sync or state.last_saved_mono is None:
            reason = "sync"
        elif mid != state.last_mid:
            reason = "mid"
        elif depth != state.last_depth:
            elapsed = now_mono - state.last_saved_mono
            if elapsed + _EPS >= self._interval_sec:
                reason = "depth"
            else:
                return None
        else:
            elapsed = now_mono - state.last_saved_mono
            if elapsed + _EPS >= self._heartbeat_sec:
                reason = "heartbeat"
            else:
                return None
        row = self._build_row(token, book, config, metrics, top_bids, top_asks, reason, now_ms)
        state.needs_sync = False
        state.last_saved_mono = now_mono
        state.last_mid = mid
        state.last_depth = depth
        return row

    def _build_row(
        self,
        token: str,
        book: OrderBook,
        config: _TokenConfig,
        metrics: BookMetrics,
        top_bids: list[list[float]],
        top_asks: list[list[float]],
        reason: str,
        now_ms: int,
    ) -> dict[str, Any]:
        return {
            "ts_ms": now_ms,
            "exchange_ts_ms": book.ts_ms,
            "session_id": self._session_id,
            "condition_id": config.condition_id,
            "asset_id": token,
            "reason": reason,
            "best_bid": metrics.best_bid,
            "best_ask": metrics.best_ask,
            "midpoint": metrics.midpoint,
            "spread": metrics.spread,
            "adjusted_midpoint": metrics.adjusted_midpoint,
            "eligible_bid_usd": metrics.eligible_bid_usd,
            "eligible_ask_usd": metrics.eligible_ask_usd,
            "q_bid": metrics.q_bid,
            "q_ask": metrics.q_ask,
            "top_bids": json.dumps(top_bids),
            "top_asks": json.dumps(top_asks),
        }
