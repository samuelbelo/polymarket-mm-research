"""Pure market making simulator around an external fair price.

The simulator receives already loaded series (fair value, recorded YES book and
YES-equivalent trades) and returns fills, PnL and reward attribution. It never
touches the network or the database. Our quotes do not change the recorded book.

The inventory convention is YES-equivalent: a bid buys YES and an ask sells YES
(buys NO). Inventory q is in YES shares and may be negative.
"""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np

from polymarket_mm.oracle.types import FeeSchedule
from polymarket_mm.rewards import competitor_score, maker_score, order_score
from polymarket_mm.simulator.fees import maker_fee_usd, taker_fee_usd
from polymarket_mm.simulator.quoting import EPS, effective_mid
from polymarket_mm.simulator.sizing import (
    order_cost,
    quantize_ask,
    quantize_bid,
    round_shares,
    shares_for_notional,
)

_DAY_MS = 86_400_000
_GTD_CLOSE_BUFFER_MS = 60_000
_GTD_MIN_LIFETIME_MS = 240_000
_REWARD_GAP_CAP_MS = 60_000
_SCAN_BLOCK = 4096
_SCAN_EPS = 1e-9
_EPOCH_DATE = date(1970, 1, 1)

_PENDING_NEW = "pending_new"
_LIVE = "live"
_PENDING_CANCEL = "pending_cancel"
_DONE = "done"


def _utc_day(ts_ms: int) -> str:
    return (_EPOCH_DATE + timedelta(days=ts_ms // _DAY_MS)).isoformat()


def validate_order_params(order_type: str, expiration_ms: int, now_ms: int) -> None:
    """Raise ValueError when an order type and expiration are invalid.

    GTC requires expiration 0. GTD requires expiration at least 3 minutes plus
    the 60 second close buffer ahead of now. The effective GTD lifetime is
    expiration - 60 seconds because the CLOB stops matching it 60 s early.
    """
    if order_type == "GTC":
        if expiration_ms != 0:
            raise ValueError("GTC orders require expiration_ms == 0")
        return
    if order_type == "GTD":
        if expiration_ms < now_ms + _GTD_MIN_LIFETIME_MS:
            raise ValueError("GTD expiration must be at least 4 minutes ahead of now")
        return
    raise ValueError("order_type must be 'GTC' or 'GTD'")


@dataclass(frozen=True, slots=True)
class SimMarket:
    condition_id: str
    tick_size: float
    min_order_size: float
    fee: FeeSchedule
    expiry_ts_ms: int
    reward_daily_usd: float = 0.0
    rewards_min_size: float = 0.0
    rewards_max_spread: float = 0.0


@dataclass(frozen=True, slots=True)
class FairSeries:
    """Fair value grid delivered to the simulator.

    ``spot`` and ``delta`` feed the hedge. NaN means "unknown at this tick" and
    the last known value is carried forward. A finite ``delta`` of 0.0 is a real
    target and flattens the hedge, so producers must emit NaN, not zero, on gaps.
    """

    ts_ms: np.ndarray
    p_fair: np.ndarray
    spot: np.ndarray | None = None
    delta: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class BookTick:
    ts_ms: int
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    q_bid: float = 0.0
    q_ask: float = 0.0
    adjusted_midpoint: float | None = None


@dataclass(frozen=True, slots=True)
class TradeTick:
    ts_ms: int
    price: float
    size: float
    taker_side: str


@dataclass(frozen=True, slots=True)
class OracleSimConfig:
    half_spread: float = 0.01
    inventory_skew: float = 0.01
    order_notional_usd: float = 25.0
    max_inventory_usd: float = 50.0
    latency_ms: int = 100
    requote_ticks: float = 2.0
    min_requote_interval_ms: int = 200
    min_edge_price: float = 0.02
    stop_before_expiry_ms: int = 120_000
    order_type: str = "GTC"
    gtd_lifetime_ms: int = 600_000
    queue_mode: str = "conservative"
    reward_multiplier: float = 1.0
    match_fail_prob: float = 0.0
    seed: int = 0
    markout_horizons_ms: tuple[int, ...] = (5_000, 30_000, 300_000)
    hedge: bool = False
    # Binance USD-M perpetual taker fee, 5 bps.
    hedge_fee_rate: float = 0.0005
    hedge_rebalance_usd: float = 50.0

    def validate(self) -> None:
        floats = (
            ("half_spread", self.half_spread),
            ("inventory_skew", self.inventory_skew),
            ("order_notional_usd", self.order_notional_usd),
            ("max_inventory_usd", self.max_inventory_usd),
            ("requote_ticks", self.requote_ticks),
            ("min_edge_price", self.min_edge_price),
            ("reward_multiplier", self.reward_multiplier),
            ("match_fail_prob", self.match_fail_prob),
            ("hedge_fee_rate", self.hedge_fee_rate),
            ("hedge_rebalance_usd", self.hedge_rebalance_usd),
        )
        for name, value in floats:
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.half_spread < 0.5:
            raise ValueError("half_spread must be between 0 and 0.5")
        if not 0 <= self.inventory_skew <= 1:
            raise ValueError("inventory_skew must be between 0 and 1")
        if self.order_notional_usd <= 0:
            raise ValueError("order_notional_usd must be greater than 0")
        if self.max_inventory_usd <= 0:
            raise ValueError("max_inventory_usd must be greater than 0")
        if self.latency_ms < 0:
            raise ValueError("latency_ms cannot be negative")
        if self.requote_ticks <= 0:
            raise ValueError("requote_ticks must be greater than 0")
        if self.min_requote_interval_ms < 0:
            raise ValueError("min_requote_interval_ms cannot be negative")
        if not 0 <= self.min_edge_price < 0.5:
            raise ValueError("min_edge_price must be between 0 and 0.5")
        if self.stop_before_expiry_ms < 0:
            raise ValueError("stop_before_expiry_ms cannot be negative")
        if self.order_type not in ("GTC", "GTD"):
            raise ValueError("order_type must be 'GTC' or 'GTD'")
        if self.gtd_lifetime_ms <= 0:
            raise ValueError("gtd_lifetime_ms must be greater than 0")
        if self.order_type == "GTD" and self.gtd_lifetime_ms < _GTD_MIN_LIFETIME_MS:
            raise ValueError("gtd_lifetime_ms must be at least 240000 for GTD orders")
        if self.queue_mode not in ("conservative", "worse"):
            raise ValueError("queue_mode must be 'conservative' or 'worse'")
        if self.reward_multiplier < 0:
            raise ValueError("reward_multiplier cannot be negative")
        if not 0 <= self.match_fail_prob <= 1:
            raise ValueError("match_fail_prob must be between 0 and 1")
        if not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        for horizon in self.markout_horizons_ms:
            if not isinstance(horizon, int) or horizon < 0:
                raise ValueError("markout horizons must be non-negative integers")
        if not 0 <= self.hedge_fee_rate < 1:
            raise ValueError("hedge_fee_rate must be between 0 and 1")
        if self.hedge_rebalance_usd < 0:
            raise ValueError("hedge_rebalance_usd cannot be negative")


@dataclass(frozen=True, slots=True)
class SimFill:
    ts_ms: int
    order_id: int
    side: str
    price: float
    shares: float
    p_fair: float
    queue_ahead_at_post: float
    reason: str


@dataclass(frozen=True, slots=True)
class PnlBucket:
    """Marked PnL increments inside one UTC-aligned time bucket."""

    ts_ms: int
    pnl: float
    hedge_pnl: float
    liquidation_adjustment: float
    spread_captured: float
    markout: dict[int, float]
    fills: int
    volume_usd: float


@dataclass(frozen=True, slots=True)
class MarketSimResult:
    condition_id: str
    fills: tuple[SimFill, ...]
    fills_count: int
    buy_shares: float
    sell_shares: float
    volume_usd: float
    orders_posted: int
    orders_cancelled: int
    orders_rejected_post_only: int
    orders_failed: int
    remainders_discarded: int
    spread_captured_usd: float
    markout_usd: dict[int, float]
    adverse_selection_usd: dict[int, float]
    markout_per_share: dict[int, float]
    maker_fees_usd: float
    taker_fees_usd: float
    reward_usd: float
    inventory_end: float
    mark_price: float
    resolved: bool
    pnl_marked: float
    pnl_liquidated: float
    pnl_net: float
    liquidation_depth_short: bool
    daily_pnl: dict[str, float]
    hedge_pnl: float
    hedge_fees: float
    hedge_trades: int
    pnl_net_hedged: float
    quoted_ms: int
    pnl_buckets: tuple[PnlBucket, ...] = ()

    def to_dict(self, *, include_fills: bool = False) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        data: dict[str, Any] = {
            "condition_id": self.condition_id,
            "fills_count": self.fills_count,
            "buy_shares": self.buy_shares,
            "sell_shares": self.sell_shares,
            "volume_usd": self.volume_usd,
            "orders_posted": self.orders_posted,
            "orders_cancelled": self.orders_cancelled,
            "orders_rejected_post_only": self.orders_rejected_post_only,
            "orders_failed": self.orders_failed,
            "remainders_discarded": self.remainders_discarded,
            "spread_captured_usd": self.spread_captured_usd,
            "markout_usd": {str(key): value for key, value in self.markout_usd.items()},
            "adverse_selection_usd": {
                str(key): value for key, value in self.adverse_selection_usd.items()
            },
            "markout_per_share": {str(key): value for key, value in self.markout_per_share.items()},
            "maker_fees_usd": self.maker_fees_usd,
            "taker_fees_usd": self.taker_fees_usd,
            "reward_usd": self.reward_usd,
            "inventory_end": self.inventory_end,
            "mark_price": self.mark_price,
            "resolved": self.resolved,
            "pnl_marked": self.pnl_marked,
            "pnl_liquidated": self.pnl_liquidated,
            "pnl_net": self.pnl_net,
            "liquidation_depth_short": self.liquidation_depth_short,
            "daily_pnl": dict(self.daily_pnl),
            "hedge_pnl": self.hedge_pnl,
            "hedge_fees": self.hedge_fees,
            "hedge_trades": self.hedge_trades,
            "pnl_net_hedged": self.pnl_net_hedged,
            "quoted_ms": self.quoted_ms,
        }
        if include_fills:
            data["fills"] = [
                {
                    "ts_ms": fill.ts_ms,
                    "order_id": fill.order_id,
                    "side": fill.side,
                    "price": fill.price,
                    "shares": fill.shares,
                    "p_fair": _json_value(fill.p_fair),
                    "queue_ahead_at_post": _json_value(fill.queue_ahead_at_post),
                    "reason": fill.reason,
                }
                for fill in self.fills
            ]
        return data


def _json_value(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return value


@dataclass(slots=True)
class _Order:
    id: int
    side: str
    price: float
    size: float
    remaining: float
    created_ms: int
    active_at: int
    status: str
    expiration_ms: int = 0
    cancel_at: int | None = None
    queue_ahead: float = 0.0
    initial_queue: float = 0.0
    expiry_at: int | None = None


def _validate_fair_series(fair: FairSeries) -> tuple[np.ndarray, np.ndarray]:
    ts = np.asarray(fair.ts_ms, dtype=np.int64)
    p = np.asarray(fair.p_fair, dtype=np.float64)
    if ts.ndim != 1 or p.ndim != 1 or ts.shape != p.shape:
        raise ValueError("fair ts_ms and p_fair must be 1D arrays of equal length")
    if ts.size > 1 and np.any(np.diff(ts) <= 0):
        raise ValueError("fair ts_ms must be strictly increasing")
    if fair.spot is not None:
        spot = np.asarray(fair.spot, dtype=np.float64)
        if spot.shape != ts.shape:
            raise ValueError("fair spot must have the same shape as ts_ms")
    if fair.delta is not None:
        delta = np.asarray(fair.delta, dtype=np.float64)
        if delta.shape != ts.shape:
            raise ValueError("fair delta must have the same shape as ts_ms")
    return ts, p


def _forward_fill(values: np.ndarray | None, mask: np.ndarray) -> np.ndarray | None:
    if values is None or values.size == 0:
        return None
    arr = np.asarray(values, dtype=np.float64)
    indices = np.arange(arr.size)
    last = np.maximum.accumulate(np.where(mask, indices, -1))
    out = np.full(arr.size, np.nan, dtype=np.float64)
    valid = last >= 0
    if np.any(valid):
        out[valid] = arr[last[valid]]
    return out


class _OracleSimEngine:
    def __init__(
        self,
        market: SimMarket,
        config: OracleSimConfig,
        fair: FairSeries,
        books: list[BookTick],
        trades: list[TradeTick],
        start_ms: int,
        end_ms: int,
        resolution: float | None,
        pnl_bucket_ms: int | None = None,
    ) -> None:
        self.market = market
        self.config = config
        self.pnl_bucket_ms = pnl_bucket_ms
        self.fair_ts, self.fair_p = _validate_fair_series(fair)
        self.books = books
        self.trades = trades
        self.start_ms = start_ms
        self.end_ms = end_ms
        self.resolution = resolution
        self.resolved = resolution is not None
        self.tick = market.tick_size
        self.min_size = market.min_order_size
        self.m_ticks = max(1, math.ceil(config.requote_ticks - _SCAN_EPS))

        n_fair = self.fair_p.size
        if n_fair:
            self.valid_mask = (
                np.isfinite(self.fair_p)
                & (self.fair_p >= config.min_edge_price)
                & (self.fair_p <= 1.0 - config.min_edge_price)
            )
            indices = np.arange(n_fair)
            self.last_finite = np.maximum.accumulate(
                np.where(np.isfinite(self.fair_p), indices, -1)
            )
        else:
            self.valid_mask = np.zeros(0, dtype=bool)
            self.last_finite = np.zeros(0, dtype=np.int64)

        self.spot_ff: np.ndarray | None = None
        self.delta_ff: np.ndarray | None = None
        if config.hedge and n_fair:
            if fair.spot is not None:
                spot = np.asarray(fair.spot, dtype=np.float64)
                self.spot_ff = _forward_fill(spot, np.isfinite(spot) & (spot > 0))
            if fair.delta is not None:
                delta = np.asarray(fair.delta, dtype=np.float64)
                self.delta_ff = _forward_fill(delta, np.isfinite(delta))

        self.orders: dict[int, _Order] = {}
        self.next_order_id = 0
        self.timers: list[tuple[int, int, int, str, int]] = []
        self.timer_seq = 0

        self.stop_at = market.expiry_ts_ms - config.stop_before_expiry_ms
        self.stopped = self.stop_at <= start_ms
        if not self.stopped and self.stop_at <= end_ms:
            self._add_timer(self.stop_at, 0, "stop", 0)
        if config.hedge:
            # Wake up at expiry to settle the hedge even with no other event there.
            self._schedule_decide(market.expiry_ts_ms)

        self.last_book: BookTick | None = None
        self.prev_book: BookTick | None = None
        self.prev_book_ts: int | None = None
        self.prev_book_snapshot: dict[int, tuple[str, float, float]] = {}
        self.consumed: dict[str, dict[float, float]] = {"bid": {}, "ask": {}}

        self.orders_posted = 0
        self.orders_cancelled = 0
        self.orders_rejected_post_only = 0
        self.orders_failed = 0
        self.remainders_discarded = 0

        self.cash = 0.0
        self.q = 0.0
        self.avg = 0.0
        self.buy_shares = 0.0
        self.sell_shares = 0.0
        self.volume_usd = 0.0
        self.maker_fees = 0.0
        self.reward_usd = 0.0
        self.fills: list[SimFill] = []
        self.fill_events: list[tuple[int, float, float, float]] = []
        self.reward_events: list[tuple[int, float]] = []
        self.rng = random.Random(config.seed)

        self.last_send_ms: dict[str, int | None] = {"bid": None, "ask": None}
        self.blocked_until: dict[str, int | None] = {"bid": None, "ask": None}
        self.rejected: dict[str, tuple[int, float] | None] = {"bid": None, "ask": None}
        self.scan_mode: dict[str, tuple[str, float]] = {
            "bid": ("none", 0.0),
            "ask": ("none", 0.0),
        }

        self.hedge_pos = 0.0
        self.hedge_cash = 0.0
        self.hedge_fees = 0.0
        self.hedge_trades = 0
        self.hedge_events: list[tuple[int, float, float, float]] = []

        self.quoted_ms = 0
        self._clock_ms = start_ms
        self._live_flag = False

    # ---- housekeeping -------------------------------------------------

    def _add_timer(self, when: int, priority: int, kind: str, order_id: int) -> None:
        self.timer_seq += 1
        heapq.heappush(self.timers, (when, priority, self.timer_seq, kind, order_id))

    def _schedule_decide(self, when: int) -> None:
        if self.start_ms <= when <= self.end_ms:
            self._add_timer(when, 4, "decide", 0)

    def _advance_clock(self, ts_ms: int) -> None:
        if ts_ms > self._clock_ms:
            if self._live_flag:
                self.quoted_ms += ts_ms - self._clock_ms
            self._clock_ms = ts_ms

    def _update_live_flag(self) -> None:
        self._live_flag = any(
            order.status in (_LIVE, _PENDING_CANCEL) and order.remaining > 0
            for order in self.orders.values()
        )

    def _index_at(self, ts_ms: int) -> int:
        if self.fair_ts.size == 0:
            return -1
        return int(np.searchsorted(self.fair_ts, ts_ms, side="right")) - 1

    def _fair_raw_at(self, ts_ms: int) -> float:
        idx = self._index_at(ts_ms)
        if idx < 0:
            return math.nan
        return float(self.fair_p[idx])

    def _fair_valid_at(self, ts_ms: int) -> bool:
        idx = self._index_at(ts_ms)
        if idx < 0:
            return False
        return bool(self.valid_mask[idx])

    def _fair_finite_at(self, ts_ms: int) -> float | None:
        idx = self._index_at(ts_ms)
        if idx < 0:
            return None
        finite_idx = int(self.last_finite[idx])
        if finite_idx < 0:
            return None
        return float(self.fair_p[finite_idx])

    def _hedge_values_at(self, ts_ms: int) -> tuple[float, float] | None:
        if self.spot_ff is None or self.delta_ff is None:
            return None
        idx = self._index_at(ts_ms)
        if idx < 0:
            return None
        spot = float(self.spot_ff[idx])
        delta = float(self.delta_ff[idx])
        if not (math.isfinite(spot) and spot > 0 and math.isfinite(delta)):
            return None
        return spot, delta

    # ---- event loop ---------------------------------------------------

    def run(self) -> MarketSimResult:
        trade_index = 0
        book_index = 0
        total_trades = len(self.trades)
        total_books = len(self.books)
        current_ms: int | None = None
        inf = 10**30

        while True:
            if current_ms is not None and current_ms >= self.end_ms:
                break
            next_trade = self.trades[trade_index].ts_ms if trade_index < total_trades else inf
            next_book = self.books[book_index].ts_ms if book_index < total_books else inf
            next_timer = self.timers[0][0] if self.timers else inf
            next_external = min(next_trade, next_book, next_timer, self.end_ms)
            if current_ms is None:
                ts_ms = self.start_ms
            else:
                next_fair = self._scan_next_fair(current_ms, next_external)
                ts_ms = min(next_external, next_fair) if next_fair is not None else next_external
                if ts_ms == inf:
                    ts_ms = self.end_ms

            self._advance_clock(ts_ms)
            current_ms = ts_ms

            # 1. Scheduled stops and activations at this timestamp.
            while (
                self.timers
                and self.timers[0][0] <= ts_ms
                and self.timers[0][3] in ("stop", "activate")
            ):
                _, _, _, kind, order_id = heapq.heappop(self.timers)
                if kind == "stop":
                    self._on_stop(ts_ms)
                else:
                    self._on_activate(order_id, ts_ms)

            # 2. Trades at this timestamp.
            while trade_index < total_trades and self.trades[trade_index].ts_ms == ts_ms:
                self._on_trade(self.trades[trade_index])
                trade_index += 1

            # 3. Effective cancels and GTD expiries. Cancels at the same ms as
            # a trade lose to the trade, so they run after trade processing.
            while (
                self.timers
                and self.timers[0][0] <= ts_ms
                and self.timers[0][3] in ("cancel", "gtd")
            ):
                _, _, _, kind, order_id = heapq.heappop(self.timers)
                if kind == "cancel":
                    self._on_cancel_effective(order_id, ts_ms)
                else:
                    self._on_gtd_expire(order_id, ts_ms)
            while self.timers and self.timers[0][0] <= ts_ms and self.timers[0][3] == "decide":
                heapq.heappop(self.timers)

            # 4. Recorded books at this timestamp.
            while book_index < total_books and self.books[book_index].ts_ms == ts_ms:
                self._on_book(self.books[book_index])
                book_index += 1

            # 5. Quote decision with the fair value at this instant.
            self._decide(ts_ms)
            self._update_live_flag()

            if ts_ms >= self.end_ms:
                break

        return self._finalize()

    # ---- book and reward ----------------------------------------------

    def _on_book(self, book: BookTick) -> None:
        ts_ms = book.ts_ms
        if (
            self.prev_book is not None
            and self.prev_book_ts is not None
            and self.market.reward_daily_usd > 0
            and self.config.reward_multiplier > 0
        ):
            dt = min(ts_ms - self.prev_book_ts, _REWARD_GAP_CAP_MS)
            if dt > 0:
                self._accrue_reward(
                    self.prev_book,
                    self.prev_book_snapshot,
                    ts_ms - dt,
                    ts_ms,
                    dt,
                )

        self._sync_consumed(book)
        for side in ("bid", "ask"):
            orders = sorted(
                (
                    order
                    for order in self.orders.values()
                    if order.side == side
                    and order.status in (_LIVE, _PENDING_CANCEL)
                    and order.remaining > 0
                ),
                key=(
                    (lambda item: (-item.price, item.id))
                    if side == "bid"
                    else (lambda item: (item.price, item.id))
                ),
            )
            for order in orders:
                if order.id not in self.orders or order.status not in (
                    _LIVE,
                    _PENDING_CANCEL,
                ):
                    continue
                book_side, items, available = self._crossing_liquidity(side, order.price, book)
                if available <= 0:
                    continue
                raw_shares = min(order.remaining, available)
                filled = self._execute_match(order, ts_ms, raw_shares, "cross")
                if filled > 0:
                    self._consume_levels(book_side, items, filled)

        for order in sorted(list(self.orders.values()), key=lambda item: item.id):
            if (
                order.id in self.orders
                and order.status in (_LIVE, _PENDING_CANCEL)
                and order.remaining > 0
            ):
                self._update_queue_on_book(order, book)

        self.last_book = book
        self.prev_book = book
        self.prev_book_ts = ts_ms
        self.prev_book_snapshot = self._snapshot_live_orders(book)

    def _book_mid(self, book: BookTick) -> float | None:
        midpoint = None
        if book.bids and book.asks:
            midpoint = (float(book.bids[0][0]) + float(book.asks[0][0])) / 2.0
        return effective_mid(book.adjusted_midpoint, midpoint)

    def _level_map(self, levels: tuple[tuple[float, float], ...]) -> dict[float, float]:
        result: dict[float, float] = {}
        for price, size in levels:
            shown = float(size)
            if shown <= 0:
                continue
            key = round(float(price), 10)
            result[key] = result.get(key, 0.0) + shown
        return result

    def _sync_consumed(self, book: BookTick) -> None:
        for side, levels in (("bid", book.bids), ("ask", book.asks)):
            displayed_levels = self._level_map(levels)
            updated: dict[float, float] = {}
            for key, used in self.consumed[side].items():
                shown = displayed_levels.get(key)
                if shown is None or shown <= 0:
                    continue
                value = shown if shown < used else used
                if value > 0:
                    updated[key] = value
            self.consumed[side] = updated

    def _crossing_liquidity(
        self, order_side: str, order_price: float, book: BookTick
    ) -> tuple[str, list[tuple[float, float]], float]:
        book_side = "ask" if order_side == "bid" else "bid"
        levels = book.asks if book_side == "ask" else book.bids
        displayed_levels = self._level_map(levels)
        consumed = self.consumed[book_side]
        items: list[tuple[float, float]] = []
        for key, shown in displayed_levels.items():
            if book_side == "ask":
                if key > order_price + EPS:
                    continue
            elif key < order_price - EPS:
                continue
            available = shown - consumed.get(key, 0.0)
            if available > 0:
                items.append((key, available))
        if book_side == "ask":
            items.sort(key=lambda item: item[0])
        else:
            items.sort(key=lambda item: -item[0])
        total = sum(available for _, available in items)
        return book_side, items, total

    def _consume_levels(
        self,
        book_side: str,
        items: list[tuple[float, float]],
        shares: float,
    ) -> None:
        remaining = shares
        registry = self.consumed[book_side]
        for key, available in items:
            if remaining <= 0:
                break
            take = min(remaining, available)
            if take <= 0:
                continue
            registry[key] = registry.get(key, 0.0) + take
            remaining -= take

    def _snapshot_live_orders(self, book: BookTick) -> dict[int, tuple[str, float, float]]:
        mid = self._book_mid(book)
        if mid is None:
            return {}
        snapshot: dict[int, tuple[str, float, float]] = {}
        max_spread = self.market.rewards_max_spread
        min_size = self.market.rewards_min_size
        for order in self.orders.values():
            if order.status != _LIVE or order.remaining <= 0:
                continue
            if order.remaining + EPS < min_size:
                continue
            score = order_score(order.price, order.remaining, mid, max_spread)
            if score > 0:
                snapshot[order.id] = (order.side, order.price, score)
        return snapshot

    def _best_levels(self, book: BookTick | None) -> tuple[float | None, float | None]:
        if book is None:
            return None, None
        best_bid = float(book.bids[0][0]) if book.bids else None
        best_ask = float(book.asks[0][0]) if book.asks else None
        return best_bid, best_ask

    def _book_crosses(self, order: _Order, book: BookTick) -> bool:
        best_bid, best_ask = self._best_levels(book)
        if order.side == "bid":
            return best_ask is not None and best_ask <= order.price + EPS
        return best_bid is not None and best_bid + EPS >= order.price

    def _displayed_at(self, side: str, price: float, book: BookTick) -> float | None:
        levels = book.bids if side == "bid" else book.asks
        total = 0.0
        found = False
        for level_price, size in levels:
            if abs(float(level_price) - price) <= EPS:
                total += float(size)
                found = True
        if found:
            return total
        if not levels:
            return 0.0
        deepest = float(levels[-1][0])
        if side == "bid" and price < deepest - EPS:
            return None
        if side == "ask" and price > deepest + EPS:
            return None
        return 0.0

    def _initial_queue_ahead(self, side: str, price: float) -> float:
        book = self.last_book
        if book is None:
            return 0.0
        displayed = self._displayed_at(side, price, book)
        if displayed is None:
            return math.inf
        return displayed

    def _update_queue_on_book(self, order: _Order, book: BookTick) -> None:
        if self.config.queue_mode == "worse":
            return
        displayed = self._displayed_at(order.side, order.price, book)
        if displayed is None:
            return
        if displayed < order.queue_ahead:
            order.queue_ahead = displayed

    def _accrue_reward(
        self,
        book: BookTick,
        snapshot: dict[int, tuple[str, float, float]],
        start_ms: int,
        end_ms: int,
        dt: int,
    ) -> None:
        mid = self._book_mid(book)
        if mid is None:
            return
        q_bid = 0.0
        q_ask = 0.0
        for order_id, (side, price, score) in snapshot.items():
            order = self.orders.get(order_id)
            if order is None or order.status != _LIVE:
                continue
            if abs(order.price - price) > EPS:
                continue
            if side == "bid":
                q_bid += score
            else:
                q_ask += score
        ours = maker_score(q_bid, q_ask, mid)
        if ours <= 0:
            return
        competition = competitor_score(book.q_bid, book.q_ask, mid)
        if competition < 0:
            competition = 0.0
        denominator = ours + competition
        if denominator <= 0:
            return
        share = ours / denominator
        amount = (
            self.market.reward_daily_usd * (dt / _DAY_MS) * share * self.config.reward_multiplier
        )
        if amount <= 0:
            return
        self.reward_usd += amount
        cursor = start_ms
        while cursor < end_ms:
            next_day = (cursor // _DAY_MS + 1) * _DAY_MS
            stop = min(end_ms, next_day)
            if stop > cursor:
                part = amount * (stop - cursor) / dt
                self.reward_events.append((cursor, part))
            cursor = stop

    # ---- order lifecycle ----------------------------------------------

    def _target_crosses_book(self, side: str, price: float, book: BookTick | None) -> bool:
        best_bid, best_ask = self._best_levels(book)
        if side == "bid":
            return best_ask is not None and price + EPS >= best_ask
        return best_bid is not None and price - EPS <= best_bid

    def _post_only_reject(self, order: _Order) -> bool:
        return self._target_crosses_book(order.side, order.price, self.last_book)

    def _on_stop(self, ts_ms: int) -> None:
        self.stopped = True
        for order in sorted(list(self.orders.values()), key=lambda item: item.id):
            if order.status in (_PENDING_NEW, _LIVE) and order.cancel_at is None:
                self._request_cancel(order, ts_ms)

    def _on_activate(self, order_id: int, ts_ms: int) -> None:
        order = self.orders.get(order_id)
        if order is None or order.status != _PENDING_NEW:
            return
        if order.active_at > ts_ms:
            self._add_timer(order.active_at, 1, "activate", order_id)
            return
        if order.cancel_at is not None and order.cancel_at <= ts_ms:
            order.status = _DONE
            self.orders.pop(order_id, None)
            return
        if self._post_only_reject(order):
            self.orders_rejected_post_only += 1
            self.rejected[order.side] = (ts_ms, order.price)
            order.status = _DONE
            self.orders.pop(order_id, None)
            return
        queue = self._initial_queue_ahead(order.side, order.price)
        if self.config.queue_mode == "worse" and not math.isinf(queue):
            queue *= 2.0
        order.initial_queue = queue
        order.queue_ahead = queue
        if order.cancel_at is not None:
            order.status = _PENDING_CANCEL
        else:
            order.status = _LIVE

    def _request_cancel(self, order: _Order, ts_ms: int) -> None:
        if order.status == _DONE or order.cancel_at is not None:
            return
        order.cancel_at = ts_ms + self.config.latency_ms
        if order.status == _LIVE:
            order.status = _PENDING_CANCEL
        self._add_timer(order.cancel_at, 2, "cancel", order.id)

    def _on_cancel_effective(self, order_id: int, ts_ms: int) -> None:
        order = self.orders.get(order_id)
        if order is None or order.cancel_at is None or order.cancel_at > ts_ms:
            return
        order.status = _DONE
        self.orders.pop(order_id, None)
        self.orders_cancelled += 1

    def _on_gtd_expire(self, order_id: int, ts_ms: int) -> None:
        order = self.orders.get(order_id)
        if order is None or order.expiry_at is None or order.expiry_at > ts_ms:
            return
        order.status = _DONE
        self.orders.pop(order_id, None)

    def _place_order(self, side: str, price: float, size: float, ts_ms: int) -> _Order:
        if self.config.order_type == "GTC":
            expiration = 0
        else:
            expiration = ts_ms + self.config.gtd_lifetime_ms
        validate_order_params(self.config.order_type, expiration, ts_ms)
        order_id = self.next_order_id
        self.next_order_id += 1
        order = _Order(
            id=order_id,
            side=side,
            price=price,
            size=size,
            remaining=size,
            created_ms=ts_ms,
            active_at=ts_ms + self.config.latency_ms,
            status=_PENDING_NEW,
            expiration_ms=expiration,
        )
        self.orders[order_id] = order
        self.orders_posted += 1
        self._add_timer(order.active_at, 1, "activate", order_id)
        if self.config.order_type == "GTD":
            expiry_at = expiration - _GTD_CLOSE_BUFFER_MS
            order.expiry_at = expiry_at
            self._add_timer(expiry_at, 3, "gtd", order_id)
        return order

    def _cancel_working(self, side: str, ts_ms: int) -> bool:
        sent = False
        for order in sorted(list(self.orders.values()), key=lambda item: item.id):
            if (
                order.side == side
                and order.status in (_PENDING_NEW, _LIVE)
                and order.cancel_at is None
            ):
                self._request_cancel(order, ts_ms)
                sent = True
        return sent

    # ---- fills --------------------------------------------------------

    def _on_trade(self, trade: TradeTick) -> None:
        ts_ms = trade.ts_ms
        if trade.taker_side == "SELL":
            side = "bid"
        elif trade.taker_side == "BUY":
            side = "ask"
        else:
            return
        budget = float(trade.size)
        if budget <= 0:
            return
        exposed = sorted(
            (
                order
                for order in self.orders.values()
                if order.side == side
                and order.status in (_LIVE, _PENDING_CANCEL)
                and order.remaining > 0
            ),
            key=(
                (lambda item: (-item.price, item.id))
                if side == "bid"
                else (lambda item: (item.price, item.id))
            ),
        )
        for order in exposed:
            if budget <= 0:
                break
            if order.id not in self.orders or order.status not in (
                _LIVE,
                _PENDING_CANCEL,
            ):
                continue
            if side == "bid":
                if trade.price < order.price - EPS:
                    raw_shares = min(order.remaining, budget)
                    budget -= raw_shares
                    self._execute_match(order, ts_ms, raw_shares, "through")
                elif abs(trade.price - order.price) <= EPS:
                    budget = self._trade_at_price(order, budget, ts_ms)
            else:
                if trade.price > order.price + EPS:
                    raw_shares = min(order.remaining, budget)
                    budget -= raw_shares
                    self._execute_match(order, ts_ms, raw_shares, "through")
                elif abs(trade.price - order.price) <= EPS:
                    budget = self._trade_at_price(order, budget, ts_ms)

    def _trade_at_price(self, order: _Order, budget: float, ts_ms: int) -> float:
        if self.config.queue_mode == "worse":
            return budget
        if math.isinf(order.queue_ahead):
            return 0.0
        if order.queue_ahead > 0:
            consumed = min(budget, order.queue_ahead)
            order.queue_ahead -= consumed
            budget -= consumed
            if order.queue_ahead <= EPS:
                order.queue_ahead = 0.0
            if budget <= 0:
                return 0.0
        raw_shares = min(order.remaining, budget)
        if raw_shares <= 0:
            return budget
        budget -= raw_shares
        self._execute_match(order, ts_ms, raw_shares, "queue")
        return budget

    def _execute_match(self, order: _Order, ts_ms: int, raw_shares: float, reason: str) -> float:
        if raw_shares <= 0:
            return 0.0
        shares = round_shares(min(raw_shares, order.remaining))
        if shares <= 0:
            return 0.0
        if self.config.match_fail_prob > 0 and self.rng.random() < self.config.match_fail_prob:
            # A failed match consumes the order. In live trading every resend
            # needs a new EIP-712 order hash and salt, so the side only returns
            # with a freshly placed order id.
            self.orders_failed += 1
            order.status = _DONE
            self.orders.pop(order.id, None)
            return 0.0
        self._record_fill(order, ts_ms, shares, reason)
        order.remaining = round(order.remaining - shares, 2)
        if order.remaining <= EPS:
            order.remaining = 0.0
            order.status = _DONE
            self.orders.pop(order.id, None)
        elif order.remaining < self.min_size - EPS:
            self.remainders_discarded += 1
            order.remaining = 0.0
            order.status = _DONE
            self.orders.pop(order.id, None)
        return shares

    def _record_fill(self, order: _Order, ts_ms: int, shares: float, reason: str) -> None:
        price = order.price
        cost = float(order_cost(price, shares, self.tick))
        p_fair = self._fair_finite_at(ts_ms)
        if p_fair is None:
            p_fair = math.nan
        if order.side == "bid":
            self.buy_shares += shares
            cash_delta = -cost
            self.cash += cash_delta
            self._apply_buy(shares, price)
            q_delta = shares
        else:
            self.sell_shares += shares
            cash_delta = cost
            self.cash += cash_delta
            self._apply_sell(shares, price)
            q_delta = -shares
        self.volume_usd += cost
        fee = maker_fee_usd(self.market.fee, shares, price)
        self.maker_fees += fee
        self.fills.append(
            SimFill(
                ts_ms=ts_ms,
                order_id=order.id,
                side=order.side,
                price=price,
                shares=shares,
                p_fair=p_fair,
                queue_ahead_at_post=order.initial_queue,
                reason=reason,
            )
        )
        self.fill_events.append((ts_ms, q_delta, cash_delta, fee))

    def _apply_buy(self, size: float, price: float) -> None:
        if self.q < 0:
            close = min(size, -self.q)
            left = size - close
            self.q += close
            if abs(self.q) <= EPS:
                self.q = 0.0
                self.avg = 0.0
            if left > EPS:
                self.q = left
                self.avg = price
        else:
            new_q = self.q + size
            self.avg = (self.q * self.avg + size * price) / new_q if new_q > EPS else price
            self.q = new_q
        self.q = round(self.q, 2)

    def _apply_sell(self, size: float, price: float) -> None:
        if self.q > 0:
            close = min(size, self.q)
            left = size - close
            self.q -= close
            if abs(self.q) <= EPS:
                self.q = 0.0
                self.avg = 0.0
            if left > EPS:
                self.q = -left
                self.avg = price
        else:
            old_abs = -self.q
            new_abs = old_abs + size
            self.avg = (old_abs * self.avg + size * price) / new_abs if new_abs > EPS else price
            self.q = -new_abs
        self.q = round(self.q, 2)

    # ---- quoting ------------------------------------------------------

    def _exposure_cost(self) -> float:
        if self.q > 0:
            return self.q * self.avg
        if self.q < 0:
            return abs(self.q) * (1.0 - self.avg)
        return 0.0

    def _exposure_ratio(self) -> float:
        if self.q > 0:
            signed = self.q * self.avg
        elif self.q < 0:
            signed = self.q * (1.0 - self.avg)
        else:
            signed = 0.0
        ratio = signed / self.config.max_inventory_usd
        return max(-1.0, min(1.0, ratio))

    def _risk_increasing(self, side: str) -> bool:
        if side == "bid":
            return self.q >= 0
        return self.q <= 0

    def _size_for_side(self, side: str, price: float) -> float | None:
        cost = price if side == "bid" else 1.0 - price
        if cost <= 0:
            return None
        base = shares_for_notional(self.config.order_notional_usd, cost, self.min_size)
        if base is None:
            return None
        if not self._risk_increasing(side):
            room_shares = shares_for_notional(self.config.max_inventory_usd, cost, 0.0)
            if room_shares is None:
                return None
            allowed = round(abs(self.q) + room_shares, 2)
            size = round(min(base, allowed), 2)
            if size < self.min_size - EPS:
                return None
            return size
        available = self.config.max_inventory_usd - self._exposure_cost()
        if available <= 0:
            return None
        capped = shares_for_notional(available, cost, self.min_size)
        if capped is None:
            return None
        size = round(min(base, capped), 2)
        if size < self.min_size - EPS:
            return None
        return size

    def _size_scan_mode(self, side: str) -> tuple[str, float]:
        min_required = math.ceil((self.min_size - 1e-12) * 100.0) / 100.0
        if min_required <= 0:
            return ("none", 0.0)
        if self._risk_increasing(side):
            available = self.config.max_inventory_usd - self._exposure_cost()
            if available <= 0:
                return ("none", 0.0)
            amount = min(self.config.order_notional_usd, available)
            if amount <= 0:
                return ("none", 0.0)
            limit_cost = amount / min_required
        else:
            limit_cost = self.config.order_notional_usd / min_required
            need = round(min_required - abs(self.q), 2)
            if need > 0:
                limit_cost = min(limit_cost, self.config.max_inventory_usd / need)
        max_units = max(1, int(math.floor((1.0 - 1e-12) / self.tick)))
        if side == "bid":
            units = int(math.floor(limit_cost / self.tick + 1e-9))
            units = max(0, min(max_units, units))
            while (
                units < max_units and self._size_for_side(side, (units + 1) * self.tick) is not None
            ):
                units += 1
            while units > 0 and self._size_for_side(side, units * self.tick) is None:
                units -= 1
            if units < 1 or self._size_for_side(side, units * self.tick) is None:
                return ("none", 0.0)
            return ("size", (units + 1) * self.tick)
        min_price = 1.0 - limit_cost
        units = int(math.floor(min_price / self.tick + 1e-9))
        units = max(1, min(max_units, units))
        while units > 1 and self._size_for_side(side, (units - 1) * self.tick) is not None:
            units -= 1
        while units < max_units and self._size_for_side(side, units * self.tick) is None:
            units += 1
        if self._size_for_side(side, units * self.tick) is None:
            return ("none", 0.0)
        return ("size", (units - 1) * self.tick)

    def _can_send(self, side: str, ts_ms: int) -> bool:
        last = self.last_send_ms[side]
        if last is None:
            return True
        return ts_ms - last >= self.config.min_requote_interval_ms

    def _decide(self, ts_ms: int) -> None:
        # Once quoting stops before expiry the hedge is frozen too. Near expiry
        # the ATM digital delta blows up as 1/sqrt(T), so rebalancing there
        # would produce absurd notionals and fees. The frozen position is
        # closed once at expiry, or by _finalize when the run ends earlier.
        if self.config.hedge:
            if ts_ms >= self.market.expiry_ts_ms:
                self._close_hedge(ts_ms)
            elif not self.stopped:
                self._maybe_hedge(ts_ms)
        if self.stopped:
            self.scan_mode["bid"] = ("none", 0.0)
            self.scan_mode["ask"] = ("none", 0.0)
            return
        p_fair = self._fair_raw_at(ts_ms)
        if not (
            math.isfinite(p_fair)
            and self.config.min_edge_price <= p_fair <= 1.0 - self.config.min_edge_price
        ):
            for side in ("bid", "ask"):
                self.rejected[side] = None
                self.blocked_until[side] = None
                if self._cancel_working(side, ts_ms):
                    self.last_send_ms[side] = ts_ms
                self.scan_mode[side] = ("none", 0.0)
            return
        skew = self.config.inventory_skew * self._exposure_ratio()
        center = p_fair - skew
        bid_price = quantize_bid(center - self.config.half_spread, self.tick)
        ask_price = quantize_ask(center + self.config.half_spread, self.tick)
        self._decide_side("bid", bid_price, ts_ms)
        self._decide_side("ask", ask_price, ts_ms)

    def _decide_side(self, side: str, raw_target: float, ts_ms: int) -> None:
        if self.blocked_until[side] is not None and ts_ms >= self.blocked_until[side]:
            self.blocked_until[side] = None

        working = sorted(
            (
                order
                for order in self.orders.values()
                if order.side == side
                and order.status in (_PENDING_NEW, _LIVE)
                and order.cancel_at is None
            ),
            key=lambda item: item.id,
        )
        primary = working[0] if working else None
        for extra in working[1:]:
            self._request_cancel(extra, ts_ms)

        target_valid = 0.0 < raw_target < 1.0
        if not target_valid:
            self.rejected[side] = None
            self.blocked_until[side] = None
            if primary is not None:
                self._request_cancel(primary, ts_ms)
                self.last_send_ms[side] = ts_ms
            self.scan_mode[side] = ("price", raw_target)
            return

        target = raw_target

        if primary is not None:
            self.rejected[side] = None
            diff_ticks = abs(target - primary.price) / self.tick
            price_moved = diff_ticks >= self.config.requote_ticks - _SCAN_EPS
            cap_shrink = False
            if self._risk_increasing(side):
                available = self.config.max_inventory_usd - self._exposure_cost()
                existing_cost = primary.remaining * (
                    primary.price if side == "bid" else 1.0 - primary.price
                )
                if available <= 0 or existing_cost > available + 1e-9:
                    cap_shrink = True
            if price_moved or cap_shrink:
                if self._can_send(side, ts_ms):
                    size = self._size_for_side(side, target)
                    self._request_cancel(primary, ts_ms)
                    if size is not None:
                        self._place_order(side, target, size, ts_ms)
                        self.scan_mode[side] = ("working", target)
                    else:
                        self.scan_mode[side] = self._size_scan_mode(side)
                    self.last_send_ms[side] = ts_ms
                    self.blocked_until[side] = None
                else:
                    when = self.last_send_ms[side] + self.config.min_requote_interval_ms
                    self.blocked_until[side] = when
                    self._schedule_decide(when)
                    self.scan_mode[side] = ("blocked", 0.0)
                return
            self.scan_mode[side] = ("working", primary.price)
            return

        reject = self.rejected[side]
        if reject is not None:
            reject_ms, reject_price = reject
            same_target = abs(target - reject_price) <= EPS
            if same_target:
                interval = self.config.min_requote_interval_ms
                if interval == 0:
                    book_now = self.last_book is not None and self.last_book.ts_ms == ts_ms
                    can_retry = (
                        ts_ms > reject_ms
                        and book_now
                        and not self._target_crosses_book(side, target, self.last_book)
                    )
                    if not can_retry:
                        self.scan_mode[side] = ("rejected", reject_price)
                        return
                elif ts_ms - reject_ms < interval:
                    self._schedule_decide(reject_ms + interval)
                    self.scan_mode[side] = ("rejected", reject_price)
                    return
            self.rejected[side] = None
            size = self._size_for_side(side, target)
            if size is not None:
                self._place_order(side, target, size, ts_ms)
                self.last_send_ms[side] = ts_ms
                self.blocked_until[side] = None
                self.scan_mode[side] = ("working", target)
            else:
                self.scan_mode[side] = self._size_scan_mode(side)
            return

        if not self._can_send(side, ts_ms):
            size = self._size_for_side(side, target)
            if size is None:
                self.scan_mode[side] = self._size_scan_mode(side)
                return
            when = self.last_send_ms[side] + self.config.min_requote_interval_ms
            self.blocked_until[side] = when
            self._schedule_decide(when)
            self.scan_mode[side] = ("blocked", 0.0)
            return
        size = self._size_for_side(side, target)
        if size is None:
            self.scan_mode[side] = self._size_scan_mode(side)
            return
        self._place_order(side, target, size, ts_ms)
        self.last_send_ms[side] = ts_ms
        self.blocked_until[side] = None
        self.scan_mode[side] = ("working", target)

    # ---- hedge --------------------------------------------------------

    def _exec_hedge(self, delta_coin: float, spot: float, ts_ms: int | None = None) -> None:
        notional = abs(delta_coin) * spot
        self.hedge_cash += -delta_coin * spot
        self.hedge_pos += delta_coin
        fee = notional * self.config.hedge_fee_rate
        self.hedge_fees += fee
        self.hedge_trades += 1
        if self.pnl_bucket_ms is not None and ts_ms is not None:
            self.hedge_events.append((ts_ms, delta_coin, spot, fee))

    def _maybe_hedge(self, ts_ms: int) -> None:
        values = self._hedge_values_at(ts_ms)
        if values is None:
            return
        spot, delta = values
        target = -self.q * delta
        diff = target - self.hedge_pos
        if abs(diff) <= 1e-12:
            return
        notional = abs(diff) * spot
        if notional < self.config.hedge_rebalance_usd - 1e-12:
            return
        self._exec_hedge(diff, spot, ts_ms)

    def _close_hedge(self, ts_ms: int) -> None:
        if not self.config.hedge:
            return
        if abs(self.hedge_pos) <= 1e-12:
            self.hedge_pos = 0.0
            return
        values = self._hedge_values_at(ts_ms)
        if values is None:
            return
        spot, _ = values
        diff = -self.hedge_pos
        self._exec_hedge(diff, spot, ts_ms)
        self.hedge_pos = 0.0

    # ---- fair scan ----------------------------------------------------

    def _scan_next_fair(self, ts_ms: int, limit_ts: int) -> int | None:
        if self.fair_ts.size == 0 or limit_ts <= ts_ms:
            return None
        # After the stop neither quotes nor the frozen hedge react to the fair
        # series, so there is nothing to wake up for.
        if self.stopped:
            return None
        start_idx = int(np.searchsorted(self.fair_ts, ts_ms, side="right"))
        limit_idx = int(np.searchsorted(self.fair_ts, limit_ts, side="left"))
        if start_idx >= limit_idx:
            return None

        current_valid = self._fair_valid_at(ts_ms)
        skew = self.config.inventory_skew * self._exposure_ratio()
        half_spread = self.config.half_spread
        tick = self.tick
        m_ticks = self.m_ticks

        side_specs: list[tuple[str, str, float]] = []
        if current_valid:
            for side in ("bid", "ask"):
                mode, price = self.scan_mode[side]
                if mode in ("none", "blocked"):
                    continue
                side_specs.append((side, mode, price))

        hedge_on = self.config.hedge and self.spot_ff is not None and self.delta_ff is not None

        start = start_idx
        while start < limit_idx:
            end = min(start + _SCAN_BLOCK, limit_idx)
            p = self.fair_p[start:end]
            valid = self.valid_mask[start:end]
            cond = valid != current_valid
            if current_valid and side_specs:
                center = p - skew
                with np.errstate(invalid="ignore"):
                    for side, mode, price in side_specs:
                        if side == "bid":
                            x = center - half_spread
                            if mode == "working":
                                trigger = (x < price - (m_ticks - 1) * tick) | (
                                    x >= price + m_ticks * tick
                                )
                            elif mode == "rejected":
                                trigger = (x < price) | (x >= price + tick)
                            elif mode == "size":
                                trigger = x < price
                            elif price <= 0:
                                trigger = x >= tick
                            else:
                                trigger = x < 1.0
                        else:
                            x = center + half_spread
                            if mode == "working":
                                trigger = (x > price + (m_ticks - 1) * tick) | (
                                    x <= price - m_ticks * tick
                                )
                            elif mode == "rejected":
                                trigger = (x > price) | (x <= price - tick)
                            elif mode == "size":
                                trigger = x > price
                            elif price <= 0:
                                trigger = x > 0.0
                            else:
                                trigger = x <= 1.0 - tick
                        cond |= trigger & valid
            if hedge_on:
                spot = self.spot_ff[start:end]  # type: ignore[index]
                delta = self.delta_ff[start:end]  # type: ignore[index]
                with np.errstate(invalid="ignore"):
                    diff = -self.q * delta - self.hedge_pos
                    notional = np.abs(diff) * spot
                    hedge_cond = (
                        np.isfinite(spot)
                        & np.isfinite(delta)
                        & (np.abs(diff) > 1e-12)
                        & (notional >= self.config.hedge_rebalance_usd - 1e-12)
                    )
                    cond |= hedge_cond
            if bool(np.any(cond)):
                offset = int(np.argmax(cond))
                return int(self.fair_ts[start + offset])
            start = end
        return None

    # ---- final accounting ---------------------------------------------

    def _hedge_spot_at(self, ts_ms: int) -> float:
        values = self._hedge_values_at(ts_ms)
        return float(values[0]) if values is not None else 0.0

    def _build_pnl_buckets(
        self,
        p_fair_final: float,
        resolved_value: float | None,
        pnl_net: float,
        pnl_marked: float,
        horizons: list[int],
    ) -> tuple[PnlBucket, ...]:
        bucket_ms = self.pnl_bucket_ms
        if bucket_ms is None:
            return ()
        first_bucket = self.start_ms // bucket_ms
        last_bucket = self.end_ms // bucket_ms
        count = last_bucket - first_bucket + 1
        q_deltas = [0.0] * count
        cash = [0.0] * count
        fees = [0.0] * count
        rewards = [0.0] * count
        fills_count = [0] * count
        volume = [0.0] * count
        spread = [0.0] * count
        markout: list[dict[int, float]] = [{h: 0.0 for h in horizons} for _ in range(count)]
        hedge_deltas = [0.0] * count
        hedge_cash = [0.0] * count
        hedge_fees = [0.0] * count

        def bucket_index(ts_ms: int) -> int:
            return ts_ms // bucket_ms - first_bucket  # type: ignore[operator]

        for ts_ms, q_delta, cash_delta, fee in self.fill_events:
            index = bucket_index(ts_ms)
            q_deltas[index] += q_delta
            cash[index] += cash_delta
            fees[index] += fee
            fills_count[index] += 1
            volume[index] += abs(cash_delta)
        for ts_ms, amount in self.reward_events:
            rewards[bucket_index(ts_ms)] += amount
        for ts_ms, delta_coin, spot, fee in self.hedge_events:
            index = bucket_index(ts_ms)
            hedge_deltas[index] += delta_coin
            hedge_cash[index] += -delta_coin * spot
            hedge_fees[index] += fee
        for fill in self.fills:
            index = bucket_index(fill.ts_ms)
            sign = 1.0 if fill.side == "bid" else -1.0
            p_fill = fill.p_fair if math.isfinite(fill.p_fair) else fill.price
            spread[index] += sign * (p_fill - fill.price) * fill.shares
            for horizon in horizons:
                mark_ts = fill.ts_ms + horizon
                if resolved_value is not None and mark_ts >= self.market.expiry_ts_ms:
                    fair_t = resolved_value
                else:
                    value = self._fair_finite_at(mark_ts)
                    fair_t = value if value is not None else p_fill
                markout[index][horizon] += sign * (fair_t - fill.price) * fill.shares

        default_mark = resolved_value if resolved_value is not None else p_fair_final
        liquidation_adjustment = pnl_net - pnl_marked
        q_running = 0.0
        hedge_pos_running = 0.0
        rows: list[PnlBucket] = []
        for offset in range(count):
            bucket = first_bucket + offset
            t0 = bucket * bucket_ms
            t1 = t0 + bucket_ms
            period_start = self.start_ms if offset == 0 else t0
            period_end = self.end_ms if offset == count - 1 else t1
            q_start = q_running
            q_end = round(q_start + q_deltas[offset], 2)
            p_start = self._fair_finite_at(period_start)
            if p_start is None:
                p_start = default_mark
            if resolved_value is not None and offset == count - 1:
                p_end = resolved_value
            else:
                p_end = self._fair_finite_at(period_end)
                if p_end is None:
                    p_end = default_mark
            pnl = cash[offset] - fees[offset] + rewards[offset] + q_end * p_end - q_start * p_start
            adjustment = 0.0
            if offset == count - 1:
                adjustment = liquidation_adjustment
                pnl += adjustment
            hedge_start = hedge_pos_running
            hedge_end = hedge_start + hedge_deltas[offset]
            if offset == count - 1:
                hedge_end = 0.0
            hedge_pnl = (
                hedge_cash[offset]
                - hedge_fees[offset]
                + hedge_end * self._hedge_spot_at(period_end)
                - hedge_start * self._hedge_spot_at(period_start)
            )
            rows.append(
                PnlBucket(
                    ts_ms=t0,
                    pnl=pnl,
                    hedge_pnl=hedge_pnl,
                    liquidation_adjustment=adjustment,
                    spread_captured=spread[offset],
                    markout=dict(markout[offset]),
                    fills=fills_count[offset],
                    volume_usd=volume[offset],
                )
            )
            q_running = q_end
            hedge_pos_running = hedge_end
        return tuple(rows)

    def _liquidate(
        self, q: float, book: BookTick | None, fallback_price: float
    ) -> tuple[float, float, bool]:
        if abs(q) <= EPS:
            return 0.0, 0.0, False
        levels: list[tuple[float, float]] = []
        if book is not None:
            raw_levels = book.bids if q > 0 else book.asks
            levels = [(float(price), float(size)) for price, size in raw_levels if float(size) > 0]
            if q > 0:
                levels.sort(key=lambda level: level[0], reverse=True)
            else:
                levels.sort(key=lambda level: level[0])
        remaining = abs(q)
        value = 0.0
        fee_total = 0.0
        short = False
        for price, size in levels:
            if remaining <= EPS:
                break
            take = min(remaining, size)
            if take <= 0:
                continue
            if q > 0:
                value += take * price
            else:
                value -= take * price
            fee_total += taker_fee_usd(self.market.fee, take, price)
            remaining -= take
        if remaining > EPS:
            short = True
            worst = levels[-1][0] if levels else fallback_price
            if q > 0:
                value += remaining * worst
            else:
                value -= remaining * worst
            fee_total += taker_fee_usd(self.market.fee, remaining, worst)
        return value, fee_total, short

    def _daily_pnl(
        self,
        p_fair_final: float,
        resolved_value: float | None,
    ) -> dict[str, float]:
        fills_by_day: dict[int, list[tuple[int, float, float, float]]] = {}
        for event in self.fill_events:
            day = event[0] // _DAY_MS
            fills_by_day.setdefault(day, []).append(event)
        rewards_by_day: dict[int, float] = {}
        for ts_ms, amount in self.reward_events:
            day = ts_ms // _DAY_MS
            rewards_by_day[day] = rewards_by_day.get(day, 0.0) + amount

        start_day = self.start_ms // _DAY_MS
        end_day = self.end_ms // _DAY_MS
        default_mark = resolved_value if resolved_value is not None else p_fair_final
        daily: dict[str, float] = {}
        q_running = 0.0
        for day in range(start_day, end_day + 1):
            period_start = self.start_ms if day == start_day else day * _DAY_MS
            period_end = self.end_ms if day == end_day else (day + 1) * _DAY_MS
            events = fills_by_day.get(day, [])
            cash_day = 0.0
            fees_day = 0.0
            q_delta_day = 0.0
            for _, q_delta, cash_delta, fee in events:
                q_delta_day += q_delta
                cash_day += cash_delta
                fees_day += fee
            rewards_day = rewards_by_day.get(day, 0.0)
            q_start = q_running
            q_end = round(q_start + q_delta_day, 2)
            p_start = self._fair_finite_at(period_start)
            if p_start is None:
                p_start = default_mark
            if resolved_value is not None and day == end_day:
                p_end = resolved_value
            else:
                p_end = self._fair_finite_at(period_end)
                if p_end is None:
                    p_end = default_mark
            pnl_day = cash_day - fees_day + rewards_day + q_end * p_end - q_start * p_start
            daily[_utc_day(day * _DAY_MS)] = pnl_day
            q_running = q_end
        return daily

    def _finalize(self) -> MarketSimResult:
        self._close_hedge(self.end_ms)

        p_fair_final = self._fair_finite_at(self.end_ms)
        if p_fair_final is None:
            midpoint = None
            if self.last_book is not None and self.last_book.bids and self.last_book.asks:
                midpoint = (
                    float(self.last_book.bids[0][0]) + float(self.last_book.asks[0][0])
                ) / 2.0
            p_fair_final = midpoint if midpoint is not None else 0.5
        if self.resolved and self.resolution is not None:
            resolved_value: float | None = float(self.resolution)
        else:
            resolved_value = None
        mark_price = resolved_value if resolved_value is not None else p_fair_final

        taker_fees = 0.0
        liquidation_value = 0.0
        depth_short = False
        if resolved_value is not None:
            pnl_marked = self.cash + self.q * resolved_value - self.maker_fees + self.reward_usd
            pnl_liquidated = pnl_marked
            pnl_net = pnl_marked
        else:
            pnl_marked = self.cash + self.q * p_fair_final - self.maker_fees + self.reward_usd
            liquidation_value, taker_fees, depth_short = self._liquidate(
                self.q, self.last_book, p_fair_final
            )
            pnl_liquidated = (
                self.cash + liquidation_value - self.maker_fees - taker_fees + self.reward_usd
            )
            pnl_net = pnl_liquidated

        horizons = list(dict.fromkeys(self.config.markout_horizons_ms))
        markout_usd = {h: 0.0 for h in horizons}
        spread_captured = 0.0
        total_shares = 0.0
        for fill in self.fills:
            sign = 1.0 if fill.side == "bid" else -1.0
            total_shares += fill.shares
            p_fill = fill.p_fair if math.isfinite(fill.p_fair) else fill.price
            spread = sign * (p_fill - fill.price) * fill.shares
            spread_captured += spread
            for horizon in horizons:
                mark_ts = fill.ts_ms + horizon
                if resolved_value is not None and mark_ts >= self.market.expiry_ts_ms:
                    fair_t = resolved_value
                else:
                    value = self._fair_finite_at(mark_ts)
                    fair_t = value if value is not None else p_fill
                markout_usd[horizon] += sign * (fair_t - fill.price) * fill.shares
        adverse_selection_usd = {
            horizon: markout_usd[horizon] - spread_captured for horizon in horizons
        }
        markout_per_share = {
            horizon: (markout_usd[horizon] / total_shares if total_shares > 0 else 0.0)
            for horizon in horizons
        }

        daily_pnl = self._daily_pnl(p_fair_final, resolved_value)
        pnl_buckets = self._build_pnl_buckets(
            p_fair_final, resolved_value, pnl_net, pnl_marked, horizons
        )
        hedge_pnl = self.hedge_cash if self.config.hedge else 0.0
        hedge_fees = self.hedge_fees if self.config.hedge else 0.0
        hedge_trades = self.hedge_trades if self.config.hedge else 0
        pnl_net_hedged = pnl_net + hedge_pnl - hedge_fees

        return MarketSimResult(
            condition_id=self.market.condition_id,
            fills=tuple(self.fills),
            fills_count=len(self.fills),
            buy_shares=self.buy_shares,
            sell_shares=self.sell_shares,
            volume_usd=self.volume_usd,
            orders_posted=self.orders_posted,
            orders_cancelled=self.orders_cancelled,
            orders_rejected_post_only=self.orders_rejected_post_only,
            orders_failed=self.orders_failed,
            remainders_discarded=self.remainders_discarded,
            spread_captured_usd=spread_captured,
            markout_usd=markout_usd,
            adverse_selection_usd=adverse_selection_usd,
            markout_per_share=markout_per_share,
            maker_fees_usd=self.maker_fees,
            taker_fees_usd=taker_fees,
            reward_usd=self.reward_usd,
            inventory_end=self.q,
            mark_price=mark_price,
            resolved=resolved_value is not None,
            pnl_marked=pnl_marked,
            pnl_liquidated=pnl_liquidated,
            pnl_net=pnl_net,
            liquidation_depth_short=depth_short,
            daily_pnl=daily_pnl,
            hedge_pnl=hedge_pnl,
            hedge_fees=hedge_fees,
            hedge_trades=hedge_trades,
            pnl_net_hedged=pnl_net_hedged,
            quoted_ms=self.quoted_ms,
            pnl_buckets=pnl_buckets,
        )


def _resolve_window(
    fair: FairSeries,
    books: Sequence[BookTick],
    trades: Sequence[TradeTick],
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[int, int]:
    stamps: list[int] = []
    fair_ts = np.asarray(fair.ts_ms, dtype=np.int64)
    if fair_ts.size:
        stamps.extend((int(fair_ts[0]), int(fair_ts[-1])))
    if books:
        stamps.extend((min(book.ts_ms for book in books), max(book.ts_ms for book in books)))
    if trades:
        stamps.extend((min(trade.ts_ms for trade in trades), max(trade.ts_ms for trade in trades)))
    if start_ms is None:
        start_ms = min(stamps) if stamps else (end_ms if end_ms is not None else 0)
    if end_ms is None:
        end_ms = max(stamps) if stamps else start_ms
    if end_ms < start_ms:
        raise ValueError("end_ms must be greater than or equal to start_ms")
    return int(start_ms), int(end_ms)


def _validate_market(market: SimMarket) -> None:
    if not math.isfinite(market.tick_size) or market.tick_size <= 0:
        raise ValueError("tick_size must be positive and finite")
    if not math.isfinite(market.min_order_size) or market.min_order_size <= 0:
        raise ValueError("min_order_size must be positive and finite")
    if not math.isfinite(market.fee.rate) or market.fee.rate < 0:
        raise ValueError("fee rate must be non-negative and finite")
    if not math.isfinite(market.fee.exponent) or market.fee.exponent <= 0:
        raise ValueError("fee exponent must be positive and finite")
    if not math.isfinite(market.reward_daily_usd) or market.reward_daily_usd < 0:
        raise ValueError("reward_daily_usd must be non-negative and finite")
    if not math.isfinite(market.rewards_min_size) or market.rewards_min_size < 0:
        raise ValueError("rewards_min_size must be non-negative and finite")
    if not math.isfinite(market.rewards_max_spread) or market.rewards_max_spread < 0:
        raise ValueError("rewards_max_spread must be non-negative and finite")


def run_market(
    market: SimMarket,
    config: OracleSimConfig,
    fair: FairSeries,
    books: Sequence[BookTick],
    trades: Sequence[TradeTick],
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    resolution: float | None = None,
    pnl_bucket_ms: int | None = None,
) -> MarketSimResult:
    """Run one market scenario over already loaded series."""
    config.validate()
    _validate_market(market)
    if config.hedge and (fair.spot is None or fair.delta is None):
        raise ValueError("hedge requires fair spot and delta arrays")
    if resolution is not None:
        if not math.isfinite(resolution) or not 0.0 <= resolution <= 1.0:
            raise ValueError("resolution must be between 0 and 1")
        resolution = float(resolution)
    if pnl_bucket_ms is not None and (
        not isinstance(pnl_bucket_ms, int) or isinstance(pnl_bucket_ms, bool) or pnl_bucket_ms <= 0
    ):
        raise ValueError("pnl_bucket_ms must be a positive integer")
    window_start, window_end = _resolve_window(fair, books, trades, start_ms, end_ms)
    sorted_books = sorted(
        (book for book in books if window_start <= book.ts_ms <= window_end),
        key=lambda book: book.ts_ms,
    )
    sorted_trades = sorted(
        (trade for trade in trades if window_start <= trade.ts_ms <= window_end),
        key=lambda trade: trade.ts_ms,
    )
    engine = _OracleSimEngine(
        market,
        config,
        fair,
        sorted_books,
        sorted_trades,
        window_start,
        window_end,
        resolution,
        pnl_bucket_ms=pnl_bucket_ms,
    )
    return engine.run()
