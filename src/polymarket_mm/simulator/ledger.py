"""Position ledger: average cost PnL, markouts, drawdown and daily PnL."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from polymarket_mm.simulator.quoting import EPS

DAY_MS = 86_400_000
_EPOCH_DATE = date(1970, 1, 1)


def utc_day(ts_ms: int) -> str:
    return (_EPOCH_DATE + timedelta(days=ts_ms // DAY_MS)).isoformat()


def day_start_ms(ts_ms: int) -> int:
    return (ts_ms // DAY_MS) * DAY_MS


@dataclass(slots=True)
class DailyAmounts:
    reward_usd: float = 0.0
    realized_spread_pnl_usd: float = 0.0
    inventory_mtm_pnl_usd: float = 0.0

    @property
    def net_pnl_usd(self) -> float:
        return self.reward_usd + self.realized_spread_pnl_usd + self.inventory_mtm_pnl_usd


@dataclass(slots=True)
class PendingMarkout:
    fill_id: int
    ts_ms: int
    side: str
    price: float
    size: float
    mid_before: float | None
    done_30: bool = False
    done_60: bool = False


class Ledger:
    """Mutable accounting state for one market and scenario."""

    def __init__(self) -> None:
        self.q = 0.0
        self.avg = 0.0
        self.realized = 0.0
        self.reward = 0.0
        self.mtm = 0.0
        self.fills_count = 0
        self.turnover = 0.0
        self.mark: float | None = None
        self.resolved_mark: float | None = None
        self.peak_equity = 0.0
        self.max_drawdown = 0.0
        self.adverse_selection_30s_usd = 0.0
        self.adverse_selection_60s_usd = 0.0
        self.markout_vs_fill_30s_usd = 0.0
        self.markout_vs_fill_60s_usd = 0.0
        self.markouts_missing_30s = 0
        self.markouts_missing_60s = 0
        self.daily: dict[str, DailyAmounts] = {}
        self._pending_markouts: dict[int, PendingMarkout] = {}
        self._next_fill_id = 0

    @property
    def effective_mark(self) -> float | None:
        if self.resolved_mark is not None:
            return self.resolved_mark
        return self.mark

    def _add_daily(
        self,
        ts_ms: int,
        *,
        reward: float = 0.0,
        realized: float = 0.0,
        mtm: float = 0.0,
    ) -> None:
        if reward == 0.0 and realized == 0.0 and mtm == 0.0:
            return
        key = utc_day(ts_ms)
        entry = self.daily.get(key)
        if entry is None:
            entry = DailyAmounts()
            self.daily[key] = entry
        entry.reward_usd += reward
        entry.realized_spread_pnl_usd += realized
        entry.inventory_mtm_pnl_usd += mtm

    def add_reward_interval(self, start_ms: int, end_ms: int, usd_per_ms: float) -> None:
        if end_ms <= start_ms or usd_per_ms == 0.0:
            return
        cursor = start_ms
        while cursor < end_ms:
            next_day = (cursor // DAY_MS + 1) * DAY_MS
            stop = min(end_ms, next_day)
            if stop > cursor:
                amount = usd_per_ms * (stop - cursor)
                self.reward += amount
                self._add_daily(cursor, reward=amount)
            cursor = stop

    def refresh_mtm(self, ts_ms: int) -> None:
        mark = self.effective_mark
        new_mtm = self.q * (mark - self.avg) if mark is not None and self.q != 0 else 0.0
        delta = new_mtm - self.mtm
        if delta != 0.0:
            self.mtm = new_mtm
            self._add_daily(ts_ms, mtm=delta)

    def set_mark(self, ts_ms: int, mark: float) -> None:
        if self.resolved_mark is not None:
            return
        self.mark = mark
        self.refresh_mtm(ts_ms)

    def set_resolved_mark(self, ts_ms: int, mark: float) -> None:
        self.resolved_mark = mark
        self.refresh_mtm(ts_ms)

    def record_fill(
        self,
        ts_ms: int,
        side: str,
        price: float,
        size: float,
        mid_before: float | None,
    ) -> int:
        realized_delta = 0.0
        if side == "buy":
            if self.q < 0:
                close = min(size, -self.q)
                realized_delta += (self.avg - price) * close
                size_left = size - close
                self.q += close
                if abs(self.q) <= EPS:
                    self.q = 0.0
                    self.avg = 0.0
                if size_left > EPS:
                    self.q = size_left
                    self.avg = price
            else:
                new_q = self.q + size
                self.avg = (self.q * self.avg + size * price) / new_q if new_q > EPS else price
                self.q = new_q
        else:
            if self.q > 0:
                close = min(size, self.q)
                realized_delta += (price - self.avg) * close
                size_left = size - close
                self.q -= close
                if abs(self.q) <= EPS:
                    self.q = 0.0
                    self.avg = 0.0
                if size_left > EPS:
                    self.q = -size_left
                    self.avg = price
            else:
                old_abs = -self.q
                new_abs = old_abs + size
                self.avg = (old_abs * self.avg + size * price) / new_abs if new_abs > EPS else price
                self.q = -new_abs
        self.realized += realized_delta
        self.fills_count += 1
        self.turnover += price * size
        self._add_daily(ts_ms, realized=realized_delta)
        self.refresh_mtm(ts_ms)
        fill_id = self._next_fill_id
        self._next_fill_id += 1
        self._pending_markouts[fill_id] = PendingMarkout(
            fill_id=fill_id,
            ts_ms=ts_ms,
            side=side,
            price=price,
            size=size,
            mid_before=mid_before,
        )
        return fill_id

    def resolve_markout(self, fill_id: int, horizon_s: int, mid_t: float | None) -> None:
        pending = self._pending_markouts.get(fill_id)
        if pending is None:
            return
        if horizon_s == 30:
            pending.done_30 = True
        else:
            pending.done_60 = True
        if mid_t is None:
            if horizon_s == 30:
                self.markouts_missing_30s += 1
            else:
                self.markouts_missing_60s += 1
        else:
            if pending.mid_before is not None:
                if pending.side == "buy":
                    adverse = (mid_t - pending.mid_before) * pending.size
                else:
                    adverse = (pending.mid_before - mid_t) * pending.size
                if horizon_s == 30:
                    self.adverse_selection_30s_usd += adverse
                else:
                    self.adverse_selection_60s_usd += adverse
            if pending.side == "buy":
                vs_fill = (mid_t - pending.price) * pending.size
            else:
                vs_fill = (pending.price - mid_t) * pending.size
            if horizon_s == 30:
                self.markout_vs_fill_30s_usd += vs_fill
            else:
                self.markout_vs_fill_60s_usd += vs_fill
        if pending.done_30 and pending.done_60:
            self._pending_markouts.pop(fill_id, None)

    def mark_remaining_missing(self) -> None:
        for pending in self._pending_markouts.values():
            if not pending.done_30:
                self.markouts_missing_30s += 1
            if not pending.done_60:
                self.markouts_missing_60s += 1
        self._pending_markouts.clear()

    def update_drawdown(self, threshold_usd: float) -> bool:
        """Update peak and max drawdown. True when drawdown reaches the threshold."""
        equity = self.realized + self.mtm
        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = self.peak_equity - equity
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown
        return drawdown >= threshold_usd - EPS

    def liquidation_pnl(
        self,
        top_bids: list[tuple[float, float]],
        top_asks: list[tuple[float, float]],
        fallback_price: float | None,
    ) -> tuple[float, bool]:
        if self.q == 0:
            return 0.0, False
        if self.resolved_mark is not None:
            return self.q * (self.resolved_mark - self.avg), False
        if self.q > 0:
            levels = sorted(
                ((p, s) for p, s in top_bids if s > 0),
                key=lambda level: level[0],
                reverse=True,
            )
            remaining = self.q
            pnl = 0.0
            for price, size in levels:
                take = min(remaining, size)
                if take <= 0:
                    continue
                pnl += (price - self.avg) * take
                remaining -= take
                if remaining <= EPS:
                    remaining = 0.0
                    break
            if remaining > EPS:
                last_price = self._last_visible_price(levels, fallback_price)
                pnl += (last_price - self.avg) * remaining
                return pnl, True
            return pnl, False
        levels = sorted(
            ((p, s) for p, s in top_asks if s > 0),
            key=lambda level: level[0],
        )
        remaining = -self.q
        pnl = 0.0
        for price, size in levels:
            take = min(remaining, size)
            if take <= 0:
                continue
            pnl += (self.avg - price) * take
            remaining -= take
            if remaining <= EPS:
                remaining = 0.0
                break
        if remaining > EPS:
            last_price = self._last_visible_price(levels, fallback_price)
            pnl += (self.avg - last_price) * remaining
            return pnl, True
        return pnl, False

    def _last_visible_price(
        self,
        levels: list[tuple[float, float]],
        fallback_price: float | None,
    ) -> float:
        if levels:
            return levels[-1][0]
        if fallback_price is not None:
            return fallback_price
        mark = self.effective_mark
        if mark is not None:
            return mark
        return self.avg
