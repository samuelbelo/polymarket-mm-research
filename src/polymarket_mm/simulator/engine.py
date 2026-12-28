"""Event loop per market and scenario, including reward accrual and pauses."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from polymarket_mm.models import Market
from polymarket_mm.rewards import competitor_score, maker_score, order_score
from polymarket_mm.simulator.config import ONE_DAY_MS, SimConfig
from polymarket_mm.simulator.ledger import DailyAmounts, Ledger
from polymarket_mm.simulator.orders import (
    DONE,
    LIVE,
    PENDING_CANCEL,
    PENDING_NEW,
    Order,
    apply_fill,
    crosses_snapshot,
    request_cancel,
    snapshot_beyond,
    trade_fill_size,
)
from polymarket_mm.simulator.quoting import (
    EPS,
    base_order_size,
    effective_mid,
    exposure_at_cost_usd,
    fits_min_size,
    infer_tick,
    is_on_tick_grid,
    risk_side,
    skew_shift,
    target_prices,
    unit_cost,
)
from polymarket_mm.simulator.replay import (
    FeedData,
    InitialState,
    RateData,
    ReplayEvent,
    SnapshotData,
    TradeData,
    resolved_mark_from_event,
)

MARKOUT_HORIZONS_MS = ((30_000, 30), (60_000, 60))


@dataclass(frozen=True, slots=True)
class SimulationMetrics:
    eligible: bool
    reason: str | None
    observed_hours: float
    health_intervals: tuple[tuple[int, int], ...]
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
    daily: tuple[tuple[str, DailyAmounts], ...]


def _parse_tick_detail(detail: str | None) -> float | None:
    if detail is None:
        return None
    try:
        value = float(detail)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or not 0 < value < 1:
        return None
    return value


class MarketEngine:
    """One scenario for one market. Feed events in chronological order."""

    def __init__(
        self,
        market: Market,
        config: SimConfig,
        initial: InitialState,
        window_start_ms: int,
        window_end_ms: int,
    ) -> None:
        self.market = market
        self.config = config
        self.window_start_ms = window_start_ms
        self.window_end_ms = window_end_ms
        self.ledger = Ledger()
        self.reward_daily_usd = initial.rate.reward_daily_usd
        self.min_incentive_size = initial.rate.min_incentive_size
        self.max_incentive_spread = initial.rate.max_incentive_spread
        self.tick_override = initial.tick_override
        self.inferred_tick: float | None = None
        self.session_connected = dict(initial.session_connected)
        self.session_connected_rowid = dict(initial.session_connected_rowid)
        self.needs_sync = False
        self.resynced_pending = False
        self.feed_healthy = False
        self._health_start: int | None = None
        self.health_intervals: list[tuple[int, int]] = []
        self.has_valid_snapshot = False
        self.last_valid_mid: float | None = None
        self.mid: float | None = None
        self.snapshot_best_bid: float | None = None
        self.snapshot_best_ask: float | None = None
        self.snapshot_top_bids: tuple[tuple[float, float], ...] = ()
        self.snapshot_top_asks: tuple[tuple[float, float], ...] = ()
        self.snapshot_q_bid = 0.0
        self.snapshot_q_ask = 0.0
        self.last_snapshot_ts: int | None = None
        self.orders: dict[int, Order] = {}
        self._next_order_id = 0
        self.activation_heap: list[tuple[int, int]] = []
        self.cancel_heap: list[tuple[int, int]] = []
        self.markout_heap: list[tuple[int, int, int]] = []
        self.quoting_ms = 0
        self.two_sided_ms = 0
        self.post_only_rejects = 0
        self.kill_switch_ts_ms: int | None = None
        self.kill_switch_hits = 0
        self.resolved = initial.resolved
        if initial.resolved and initial.resolved_mark is not None:
            self.ledger.set_resolved_mark(window_start_ms, initial.resolved_mark)
        self._size_checked = False
        self._size_ok_ever = False
        self._cap_bad_seen = False
        self._cap_ok_ever = False
        self._edge_bad_seen = False
        self._edge_ok_ever = False
        self._last_integrate_ms = window_start_ms
        self._now_ms = window_start_ms
        self._end_pause_ms: int | None = None
        if market.end_ts_ms is not None:
            buffer_ms = int(round(config.end_buffer_hours * 3_600_000))
            self._end_pause_ms = market.end_ts_ms - buffer_ms
        self._end_pause_applied = (
            self._end_pause_ms is not None and self._end_pause_ms <= window_start_ms
        )

    def on_event(self, event: ReplayEvent) -> None:
        ts_ms = event.ts_ms
        if ts_ms > self.window_end_ms:
            return
        self._process_before(ts_ms)
        self._advance_to(ts_ms)
        self._apply_event(event)

    def finish(self, window_end_ms: int) -> SimulationMetrics:
        self._process_before(window_end_ms)
        self._advance_to(window_end_ms)
        self._close_health_interval(window_end_ms)
        self.ledger.refresh_mtm(window_end_ms)
        self.ledger.mark_remaining_missing()
        observed_ms = sum(end - start for start, end in self.health_intervals)
        observed_hours = observed_ms / 3_600_000
        reward = self.ledger.reward
        realized = self.ledger.realized
        mtm = self.ledger.mtm
        liquidation, depth_short = self.ledger.liquidation_pnl(
            list(self.snapshot_top_bids),
            list(self.snapshot_top_asks),
            self.last_valid_mid,
        )
        net = reward + realized + mtm
        net_liquidation = reward + realized + liquidation
        worst = min(net, net_liquidation)
        quoting_pct = 100 * self.quoting_ms / observed_ms if observed_ms > 0 else 0.0
        two_sided_pct = 100 * self.two_sided_ms / observed_ms if observed_ms > 0 else 0.0
        if self.ledger.fills_count > 0:
            eligible = True
            reason = None
        elif self._edge_bad_seen and not self._edge_ok_ever:
            # The midpoint never left the edge band, so no capital would be committed.
            eligible = False
            reason = "never_quoted_edge"
        elif self._size_checked and not self._size_ok_ever:
            eligible = False
            reason = "below_min_size"
        elif self._cap_bad_seen and not self._cap_ok_ever:
            eligible = False
            reason = "inventory_cap_below_min_size"
        else:
            eligible = True
            reason = None
        daily = tuple(sorted((day, amounts) for day, amounts in self.ledger.daily.items()))
        return SimulationMetrics(
            eligible=eligible,
            reason=reason,
            observed_hours=observed_hours,
            health_intervals=tuple(self.health_intervals),
            reward_est_usd=reward,
            realized_spread_pnl_usd=realized,
            inventory_mtm_pnl_usd=mtm,
            liquidation_pnl_usd=liquidation,
            liquidation_depth_short=depth_short,
            net_pnl_usd=net,
            net_liquidation_pnl_usd=net_liquidation,
            worst_net_usd=worst,
            max_drawdown_usd=self.ledger.max_drawdown,
            fills_count=self.ledger.fills_count,
            post_only_rejects=self.post_only_rejects,
            turnover_usd=self.ledger.turnover,
            quoting_uptime_pct=quoting_pct,
            two_sided_uptime_pct=two_sided_pct,
            kill_switch_hits=self.kill_switch_hits,
            kill_switch_ts_ms=self.kill_switch_ts_ms,
            adverse_selection_30s_usd=self.ledger.adverse_selection_30s_usd,
            adverse_selection_60s_usd=self.ledger.adverse_selection_60s_usd,
            markout_vs_fill_30s_usd=self.ledger.markout_vs_fill_30s_usd,
            markout_vs_fill_60s_usd=self.ledger.markout_vs_fill_60s_usd,
            markouts_missing_30s=self.ledger.markouts_missing_30s,
            markouts_missing_60s=self.ledger.markouts_missing_60s,
            daily=daily,
        )

    def _advance_to(self, ts_ms: int) -> None:
        if ts_ms > self._now_ms:
            self._now_ms = ts_ms
        if ts_ms <= self._last_integrate_ms:
            return
        start = self._last_integrate_ms
        self._integrate_interval(start, ts_ms)
        self._last_integrate_ms = ts_ms

    def _integrate_interval(self, start_ms: int, end_ms: int) -> None:
        if end_ms <= start_ms:
            return
        if self.resolved or not self.feed_healthy or not self.has_valid_snapshot:
            return
        active_orders = [
            order for order in self.orders.values() if order.active_for_reward(start_ms)
        ]
        if active_orders:
            dt = end_ms - start_ms
            self.quoting_ms += dt
            if any(order.side == "bid" for order in active_orders) and any(
                order.side == "ask" for order in active_orders
            ):
                self.two_sided_ms += dt
        rate = self._reward_rate_per_ms(start_ms)
        if rate > 0:
            self.ledger.add_reward_interval(start_ms, end_ms, rate)

    def _reward_rate_per_ms(self, start_ms: int) -> float:
        if self.resolved or not self.feed_healthy or self.mid is None:
            return 0.0
        if self.reward_daily_usd <= 0:
            return 0.0
        bid_order: Order | None = None
        ask_order: Order | None = None
        for order in self.orders.values():
            if not order.active_for_reward(start_ms):
                continue
            if order.remaining < self.min_incentive_size - EPS:
                continue
            if order.side == "bid":
                bid_order = order
            else:
                ask_order = order
        mid = self.mid
        q_bid = (
            0.0
            if bid_order is None
            else order_score(
                bid_order.price,
                bid_order.remaining,
                mid,
                self.max_incentive_spread,
            )
        )
        q_ask = (
            0.0
            if ask_order is None
            else order_score(
                ask_order.price,
                ask_order.remaining,
                mid,
                self.max_incentive_spread,
            )
        )
        ours = maker_score(q_bid, q_ask, mid)
        if ours <= 0:
            return 0.0
        competition = (
            competitor_score(self.snapshot_q_bid, self.snapshot_q_ask, mid)
            * self.config.competition_multiplier
        )
        if competition < 0:
            competition = 0.0
        denominator = ours + competition
        if denominator <= 0:
            return 0.0
        share = ours / denominator
        return share * self.reward_daily_usd / ONE_DAY_MS

    def _process_before(self, limit_ms: int) -> None:
        while True:
            candidates: list[tuple[int, int, int, str, int]] = []
            if self.activation_heap and self.activation_heap[0][0] <= limit_ms:
                when, order_id = self.activation_heap[0]
                candidates.append((when, 2, order_id, "activation", 0))
            if self.cancel_heap and self.cancel_heap[0][0] < limit_ms:
                when, order_id = self.cancel_heap[0]
                candidates.append((when, 3, order_id, "cancel", 0))
            if self.markout_heap and self.markout_heap[0][0] <= limit_ms:
                when, fill_id, horizon = self.markout_heap[0]
                candidates.append((when, 4, fill_id * 1000 + horizon, "markout", horizon))
            if not self.resolved and self.feed_healthy and self.last_snapshot_ts is not None:
                gap_time = self.last_snapshot_ts + self.config.max_snapshot_gap_ms
                if gap_time < limit_ms:
                    candidates.append((gap_time, 0, 0, "gap", 0))
            if (
                not self.resolved
                and not self._end_pause_applied
                and self._end_pause_ms is not None
                and self._end_pause_ms <= limit_ms
            ):
                candidates.append((self._end_pause_ms, 1, 0, "end_buffer", 0))
            if not candidates:
                self._advance_to(limit_ms)
                return
            when, _priority, seq, kind, extra = min(
                candidates, key=lambda item: (item[0], item[1], item[2])
            )
            if kind == "gap":
                self._advance_to(when)
                if self.feed_healthy and not self.resolved:
                    self._feed_drop(when, orderly=False)
                continue
            if kind == "end_buffer":
                self._advance_to(when)
                self._end_pause_applied = True
                self._decide_quotes(when)
                continue
            if kind == "activation":
                heapq.heappop(self.activation_heap)
                self._advance_to(when)
                order = self.orders.get(seq)
                if order is not None and order.status == PENDING_NEW and order.active_at == when:
                    self._activate_order(order, when)
                continue
            if kind == "cancel":
                heapq.heappop(self.cancel_heap)
                self._advance_to(when)
                order = self.orders.get(seq)
                if order is not None and order.cancel_at is not None and order.cancel_at <= when:
                    order.status = DONE
                    self.orders.pop(seq, None)
                continue
            heapq.heappop(self.markout_heap)
            self._advance_to(when)
            self._resolve_markout(seq // 1000, extra, when)

    def _apply_event(self, event: ReplayEvent) -> None:
        kind = event.kind
        ts_ms = event.ts_ms
        data = event.data
        if kind == "snapshot" and isinstance(data, SnapshotData):
            self._on_snapshot(ts_ms, data)
        elif kind == "trade" and isinstance(data, TradeData):
            self._on_trade(ts_ms, data)
        elif kind == "reward_rate" and isinstance(data, RateData):
            self._on_reward_rate(ts_ms, data)
        elif kind == "connected" and isinstance(data, FeedData):
            self._on_connected(ts_ms, data, event.rowid)
        elif kind == "disconnected" and isinstance(data, FeedData):
            self._on_disconnected(ts_ms, data, event.rowid)
        elif kind == "resync_requested" and isinstance(data, FeedData):
            self._on_resync_requested(ts_ms, data)
        elif kind == "resynced" and isinstance(data, FeedData):
            self._on_resynced(ts_ms, data)
        elif kind == "tick_size_change" and isinstance(data, FeedData):
            self._on_tick_size_change(ts_ms, data)
        elif kind == "market_resolved" and isinstance(data, FeedData):
            self._on_market_resolved(ts_ms, data)

    def _set_feed_healthy(self, healthy: bool, ts_ms: int) -> None:
        if healthy:
            if not self.feed_healthy:
                self.feed_healthy = True
                if not self.resolved and self._health_start is None:
                    self._health_start = ts_ms
        elif self.feed_healthy:
            self.feed_healthy = False
            self._close_health_interval(ts_ms)

    def _close_health_interval(self, ts_ms: int) -> None:
        if self._health_start is not None:
            if ts_ms > self._health_start:
                self.health_intervals.append((self._health_start, ts_ms))
            self._health_start = None

    def _feed_drop(self, ts_ms: int, *, orderly: bool) -> None:
        self._set_feed_healthy(False, ts_ms)
        if orderly:
            self._cancel_all(ts_ms, skip_frozen=False)
            return
        for order in list(self.orders.values()):
            if order.status == LIVE and not order.frozen:
                order.frozen = True

    def _on_connected(self, ts_ms: int, data: FeedData, rowid: int) -> None:
        self.session_connected[data.session_id] = True
        self.session_connected_rowid[data.session_id] = rowid
        self.needs_sync = True
        self.resynced_pending = False
        self._feed_drop(ts_ms, orderly=False)

    def _on_disconnected(self, ts_ms: int, data: FeedData, rowid: int) -> None:
        session_id = data.session_id
        if not self.session_connected.get(session_id, False):
            return
        opened = self.session_connected_rowid.get(session_id)
        if opened is not None and rowid < opened:
            return
        self.session_connected[session_id] = False
        self.needs_sync = True
        self._feed_drop(ts_ms, orderly=data.detail == "stopped")

    def _on_resync_requested(self, ts_ms: int, data: FeedData) -> None:
        if data.asset_id not in (None, self.market.yes_token):
            return
        if not self.session_connected.get(data.session_id, False):
            return
        self.needs_sync = True
        self.resynced_pending = False
        self._feed_drop(ts_ms, orderly=False)

    def _on_resynced(self, ts_ms: int, data: FeedData) -> None:
        if data.asset_id not in (None, self.market.yes_token):
            return
        if not self.session_connected.get(data.session_id, False):
            return
        self.resynced_pending = True

    def _on_tick_size_change(self, ts_ms: int, data: FeedData) -> None:
        if data.asset_id not in (None, self.market.yes_token):
            return
        parsed = _parse_tick_detail(data.detail)
        if parsed is not None:
            self.tick_override = parsed
        if not self.resolved and self.kill_switch_ts_ms is None:
            self._decide_quotes(ts_ms)

    def _on_reward_rate(self, ts_ms: int, data: RateData) -> None:
        self.reward_daily_usd = data.reward_daily_usd
        self.min_incentive_size = data.min_incentive_size
        self.max_incentive_spread = data.max_incentive_spread
        if not self.resolved and self.kill_switch_ts_ms is None:
            self._decide_quotes(ts_ms)

    def _on_market_resolved(self, ts_ms: int, data: FeedData) -> None:
        if self.resolved:
            return
        mark = resolved_mark_from_event(self.market, data.asset_id, data.detail)
        self._close_health_interval(ts_ms)
        self.resolved = True
        if mark is not None:
            self.ledger.set_resolved_mark(ts_ms, mark)
        self._cancel_all(ts_ms, skip_frozen=False)
        self._check_kill_switch(ts_ms)

    def _on_snapshot(self, ts_ms: int, data: SnapshotData) -> None:
        if self.resolved:
            return
        if not self.session_connected.get(data.session_id, False):
            return
        if self.needs_sync:
            if data.reason == "sync" or self.resynced_pending:
                self.needs_sync = False
                self.resynced_pending = False
            else:
                return
        mid = effective_mid(data.adjusted_midpoint, data.midpoint)
        if mid is None:
            return
        prices = [price for price, _size in data.top_bids] + [
            price for price, _size in data.top_asks
        ]
        inferred = infer_tick(prices)
        if inferred is not None:
            if self.inferred_tick is None:
                self.inferred_tick = inferred
            else:
                self.inferred_tick = min(self.inferred_tick, inferred)
        old_mid = self.last_valid_mid
        best_bid = data.best_bid
        best_ask = data.best_ask
        for order in sorted(list(self.orders.values()), key=lambda item: item.id):
            if not order.frozen:
                continue
            order.frozen = False
            if snapshot_beyond(order.side, order.price, best_bid, best_ask):
                if order.remaining > 0:
                    self._execute_fill(order, ts_ms, order.remaining, old_mid)
            if order.id in self.orders:
                order.status = DONE
                self.orders.pop(order.id, None)
        for order in sorted(list(self.orders.values()), key=lambda item: item.id):
            if not order.exposed_at(ts_ms):
                continue
            if snapshot_beyond(order.side, order.price, best_bid, best_ask):
                self._execute_fill(order, ts_ms, order.remaining, old_mid)
        self.mid = mid
        self.last_valid_mid = mid
        self.snapshot_best_bid = best_bid
        self.snapshot_best_ask = best_ask
        self.snapshot_top_bids = data.top_bids
        self.snapshot_top_asks = data.top_asks
        self.snapshot_q_bid = data.q_bid
        self.snapshot_q_ask = data.q_ask
        self.has_valid_snapshot = True
        self.last_snapshot_ts = ts_ms
        self.ledger.set_mark(ts_ms, mid)
        self._set_feed_healthy(True, ts_ms)
        self._check_kill_switch(ts_ms)
        if not self.resolved and self.kill_switch_ts_ms is None:
            self._decide_quotes(ts_ms)

    def _on_trade(self, ts_ms: int, data: TradeData) -> None:
        if self.resolved:
            return
        if not self.session_connected.get(data.session_id, False):
            return
        side = "bid" if data.side == "SELL" else "ask" if data.side == "BUY" else None
        if side is None:
            return
        mid_before = self.last_valid_mid
        budget = data.size
        filled = False
        for order in sorted(list(self.orders.values()), key=lambda item: item.id):
            if order.side != side or not order.exposed_at(ts_ms):
                continue
            amount = trade_fill_size(
                order,
                data.side,
                data.price,
                data.size,
                self.config.queue_capture_ratio,
                budget,
            )
            if amount <= 0:
                continue
            budget -= amount
            self._execute_fill(order, ts_ms, amount, mid_before)
            filled = True
            if budget <= EPS:
                break
        if filled:
            self._check_kill_switch(ts_ms)
            if not self.resolved and self.kill_switch_ts_ms is None:
                self._decide_quotes(ts_ms)

    def _execute_fill(
        self,
        order: Order,
        ts_ms: int,
        amount: float,
        mid_before: float | None,
    ) -> None:
        ledger_side = "buy" if order.side == "bid" else "sell"
        fill_id = self.ledger.record_fill(ts_ms, ledger_side, order.price, amount, mid_before)
        for delay_ms, horizon_s in MARKOUT_HORIZONS_MS:
            heapq.heappush(
                self.markout_heap,
                (ts_ms + delay_ms, fill_id, horizon_s),
            )
        apply_fill(order, amount)
        if order.status == DONE:
            self.orders.pop(order.id, None)

    def _resolve_markout(self, fill_id: int, horizon_s: int, ts_ms: int) -> None:
        mid_t: float | None = None
        if self.resolved:
            mid_t = self.ledger.resolved_mark
        elif self.feed_healthy and self.last_valid_mid is not None:
            mid_t = self.last_valid_mid
        self.ledger.resolve_markout(fill_id, horizon_s, mid_t)

    def _check_kill_switch(self, ts_ms: int) -> None:
        threshold = self.config.max_drawdown_pct * self.config.capital
        triggered = self.ledger.update_drawdown(threshold)
        if triggered and self.kill_switch_ts_ms is None:
            self.kill_switch_ts_ms = ts_ms
            self.kill_switch_hits = 1
            self._cancel_all(ts_ms, skip_frozen=False)

    def _activation_tick(self) -> float:
        if self.tick_override is not None:
            return self.tick_override
        if self.inferred_tick is not None:
            return self.inferred_tick
        return 0.01

    def _decide_quotes(self, ts_ms: int) -> None:
        if self.resolved or self.kill_switch_ts_ms is not None:
            self._cancel_all(ts_ms, skip_frozen=True)
            return
        if not self.feed_healthy or not self.has_valid_snapshot or self.mid is None:
            return
        mid = self.mid
        cfg = self.config
        if mid < cfg.min_edge_price or mid > 1 - cfg.min_edge_price:
            self._edge_bad_seen = True
            self._cancel_all(ts_ms, skip_frozen=False)
            return
        self._edge_ok_ever = True
        if self._end_pause_ms is not None and ts_ms >= self._end_pause_ms:
            self._cancel_all(ts_ms, skip_frozen=False)
            return
        if self.reward_daily_usd <= 0:
            self._cancel_all(ts_ms, skip_frozen=False)
            return
        tick = self._activation_tick()
        distance = cfg.spread_fraction * self.max_incentive_spread
        max_exp = cfg.max_inventory_pct * cfg.capital
        skew = skew_shift(
            self.ledger.q,
            self.ledger.avg,
            max_exp,
            cfg.inventory_skew,
            distance,
        )
        bid_price, ask_price = target_prices(
            mid,
            distance,
            skew,
            tick,
            self.snapshot_best_bid,
            self.snapshot_best_ask,
        )
        if bid_price is None and ask_price is None:
            self._cancel_all(ts_ms, skip_frozen=False)
            return
        side_capital = cfg.capital / 2
        if not fits_min_size(self.min_incentive_size, bid_price, ask_price, side_capital):
            self._size_checked = True
            self._cancel_all(ts_ms, skip_frozen=False)
            return
        self._size_checked = True
        self._size_ok_ever = True
        if (
            self.ledger.q == 0
            and bid_price is not None
            and ask_price is not None
            and self.min_incentive_size * bid_price > max_exp + 1e-12
            and self.min_incentive_size * (1 - ask_price) > max_exp + 1e-12
        ):
            self._cap_bad_seen = True
            self._cancel_all(ts_ms, skip_frozen=False)
            return
        self._cap_ok_ever = True
        exposure = exposure_at_cost_usd(self.ledger.q, self.ledger.avg)
        threshold = cfg.requote_ticks * tick
        for side, side_price in (("bid", bid_price), ("ask", ask_price)):
            if side_price is None:
                self._cancel_side(side, ts_ms)
                continue
            working = sorted(
                (
                    order
                    for order in self.orders.values()
                    if order.side == side
                    and order.status in (PENDING_NEW, LIVE)
                    and order.cancel_at is None
                ),
                key=lambda item: item.id,
            )
            if not working:
                size = self._target_size(
                    side,
                    side_price,
                    exposure,
                    max_exp,
                    side_capital,
                )
                if size is not None:
                    self._place_order(side, side_price, size, ts_ms, mid, skew)
                continue
            order = working[0]
            for extra in working[1:]:
                self._request_cancel(extra, ts_ms)
            replacement_size = self._target_size(
                side,
                side_price,
                exposure,
                max_exp,
                side_capital,
                exclude_order_id=order.id,
            )
            mid_moved = abs(mid - order.quote_mid) >= threshold - 1e-12
            price_moved = abs(side_price - order.price) >= threshold - 1e-12
            off_grid = not is_on_tick_grid(order.price, tick)
            target_off = replacement_size is None
            remaining_low = order.remaining < self.min_incentive_size - EPS and (
                replacement_size is None or replacement_size > order.remaining + EPS
            )
            risk_cap_bad = False
            if risk_side(side, self.ledger.q):
                open_cost = sum(
                    item.remaining * item.unit_cost
                    for item in self.orders.values()
                    if item.side == side
                    and item.status in (PENDING_NEW, LIVE)
                    and item.cancel_at is None
                )
                if exposure + open_cost > max_exp + 1e-9:
                    risk_cap_bad = True
            if mid_moved or price_moved or off_grid or target_off or remaining_low or risk_cap_bad:
                self._request_cancel(order, ts_ms)
                if replacement_size is not None:
                    self._place_order(side, side_price, replacement_size, ts_ms, mid, skew)

    def _target_size(
        self,
        side: str,
        price: float,
        exposure: float,
        max_exp: float,
        side_capital: float,
        exclude_order_id: int | None = None,
    ) -> float | None:
        cost = unit_cost(side, price)
        if cost <= 0:
            return None
        base = base_order_size(side_capital, cost, self.min_incentive_size)
        if risk_side(side, self.ledger.q):
            open_cost = sum(
                order.remaining * order.unit_cost
                for order in self.orders.values()
                if order.side == side
                and order.status in (PENDING_NEW, LIVE)
                and order.cancel_at is None
                and order.id != exclude_order_id
            )
            remaining_cap = max(0.0, max_exp - exposure - open_cost)
            capacity_shares = remaining_cap / cost
            if capacity_shares < self.min_incentive_size - EPS:
                return None
            return min(base, capacity_shares)
        capacity_other = max_exp / cost
        return min(base, abs(self.ledger.q) + capacity_other)

    def _place_order(
        self,
        side: str,
        price: float,
        size: float,
        ts_ms: int,
        mid: float,
        skew: float,
    ) -> None:
        order_id = self._next_order_id
        self._next_order_id += 1
        order = Order(
            id=order_id,
            side=side,
            price=price,
            size=size,
            remaining=size,
            unit_cost=unit_cost(side, price),
            created_ms=ts_ms,
            active_at=ts_ms + self.config.latency_ms,
            quote_mid=mid,
            quote_skew_shift=skew,
        )
        self.orders[order_id] = order
        if order.active_at <= ts_ms:
            self._activate_order(order, ts_ms)
        else:
            heapq.heappush(self.activation_heap, (order.active_at, order_id))

    def _activate_order(self, order: Order, ts_ms: int) -> None:
        if order.id not in self.orders or order.status != PENDING_NEW:
            return
        if order.cancel_at is not None and order.cancel_at <= ts_ms:
            order.status = DONE
            self.orders.pop(order.id, None)
            return
        if self.has_valid_snapshot and crosses_snapshot(
            order.side,
            order.price,
            self.snapshot_best_bid,
            self.snapshot_best_ask,
        ):
            self.post_only_rejects += 1
            order.status = DONE
            self.orders.pop(order.id, None)
            if not self.resolved and self.kill_switch_ts_ms is None:
                self._decide_quotes(ts_ms)
            return
        if order.cancel_at is not None:
            order.status = PENDING_CANCEL
        else:
            order.status = LIVE
            if not self.feed_healthy:
                order.frozen = True

    def _request_cancel(self, order: Order, ts_ms: int) -> None:
        when = request_cancel(order, ts_ms, self.config.latency_ms)
        if when is not None:
            heapq.heappush(self.cancel_heap, (when, order.id))

    def _cancel_side(self, side: str, ts_ms: int) -> None:
        for order in list(self.orders.values()):
            if order.side == side and order.status != DONE:
                self._request_cancel(order, ts_ms)

    def _cancel_all(self, ts_ms: int, *, skip_frozen: bool) -> None:
        for order in list(self.orders.values()):
            if order.status == DONE:
                continue
            if skip_frozen and order.frozen:
                continue
            self._request_cancel(order, ts_ms)
