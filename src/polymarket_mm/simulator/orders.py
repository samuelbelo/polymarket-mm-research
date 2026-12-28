"""Order lifecycle states and pure exchange fill rules."""

from __future__ import annotations

from dataclasses import dataclass

from polymarket_mm.simulator.quoting import EPS

PENDING_NEW = "pending_new"
LIVE = "live"
PENDING_CANCEL = "pending_cancel"
DONE = "done"


@dataclass(slots=True)
class Order:
    id: int
    side: str
    price: float
    size: float
    remaining: float
    unit_cost: float
    created_ms: int
    active_at: int
    status: str = PENDING_NEW
    cancel_at: int | None = None
    frozen: bool = False
    quote_mid: float = 0.0
    quote_skew_shift: float = 0.0

    def exposed_at(self, ts_ms: int) -> bool:
        """True when a market event at ts_ms can hit this order."""
        if self.status not in (LIVE, PENDING_CANCEL):
            return False
        if self.remaining <= 0:
            return False
        if self.active_at >= ts_ms:
            return False
        if self.cancel_at is not None and self.cancel_at < ts_ms:
            return False
        return True

    def active_for_reward(self, t_ms: int) -> bool:
        if self.status not in (LIVE, PENDING_CANCEL):
            return False
        if self.remaining <= 0:
            return False
        if self.active_at > t_ms:
            return False
        if self.cancel_at is not None and t_ms >= self.cancel_at:
            return False
        return True


def request_cancel(order: Order, now_ms: int, latency_ms: int) -> int | None:
    """Schedule a cancel. Returns cancel_at when it is newly scheduled."""
    if order.status == DONE:
        return None
    if order.cancel_at is not None:
        return None
    order.cancel_at = now_ms + latency_ms
    if order.status == LIVE:
        order.status = PENDING_CANCEL
    return order.cancel_at


def crosses_snapshot(
    side: str,
    price: float,
    best_bid: float | None,
    best_ask: float | None,
) -> bool:
    if side == "bid":
        return best_ask is not None and price + EPS >= best_ask
    return best_bid is not None and price - EPS <= best_bid


def snapshot_beyond(
    side: str,
    price: float,
    best_bid: float | None,
    best_ask: float | None,
) -> bool:
    """Market moved through our price, so the full remainder fills."""
    if side == "bid":
        return best_ask is not None and best_ask <= price + EPS
    return best_bid is not None and best_bid + EPS >= price


def trade_fill_size(
    order: Order,
    taker_side: str,
    trade_price: float,
    trade_size: float,
    queue_capture_ratio: float,
    budget: float,
) -> float:
    if order.remaining <= 0 or budget <= 0:
        return 0.0
    if order.side == "bid":
        if taker_side != "SELL":
            return 0.0
        if trade_price < order.price - EPS:
            return min(order.remaining, budget)
        if abs(trade_price - order.price) <= EPS:
            return min(order.remaining, trade_size * queue_capture_ratio, budget)
        return 0.0
    if taker_side != "BUY":
        return 0.0
    if trade_price > order.price + EPS:
        return min(order.remaining, budget)
    if abs(trade_price - order.price) <= EPS:
        return min(order.remaining, trade_size * queue_capture_ratio, budget)
    return 0.0


def apply_fill(order: Order, amount: float) -> None:
    order.remaining = max(0.0, order.remaining - amount)
    if order.remaining <= EPS:
        order.remaining = 0.0
        order.status = DONE
