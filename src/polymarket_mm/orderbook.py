"""In-memory L2 order book. The Phase 2 paper trading engine consumes this same object."""

from collections.abc import Callable, Iterable
from enum import Enum

Levels = list[tuple[float, float]]


class DeltaResult(Enum):
    APPLIED = "applied"
    IGNORED = "ignored"  # older than the current state
    GAP = "gap"  # a message was missed, the book needs a resync
    UNSYNCED = "unsynced"  # no valid snapshot yet


class OrderBook:
    def __init__(self, asset_id: str) -> None:
        self.asset_id = asset_id
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.ts_ms = 0  # exchange time of the last applied change
        self.epoch: str | None = None
        self.seq: int | None = None
        self.synced = False

    def apply_snapshot(
        self,
        bids: Iterable[tuple[float, float]],
        asks: Iterable[tuple[float, float]],
        ts_ms: int,
        epoch: str | None = None,
        seq: int | None = None,
    ) -> None:
        self.bids = {price: size for price, size in bids if size > 0}
        self.asks = {price: size for price, size in asks if size > 0}
        self.ts_ms, self.epoch, self.seq = ts_ms, epoch, seq
        self.synced = True

    def apply_delta(
        self,
        side: str,
        price: float,
        size: float,
        ts_ms: int,
        epoch: str | None = None,
        seq: int | None = None,
    ) -> DeltaResult:
        """Set the absolute size of one level. Legs of the same message may repeat a seq."""
        if not self.synced:
            return DeltaResult.UNSYNCED
        if self.seq is not None and seq is not None:
            if epoch != self.epoch or seq > self.seq + 1:
                self.invalidate()
                return DeltaResult.GAP
            if seq < self.seq:
                return DeltaResult.IGNORED
        elif ts_ms < self.ts_ms:
            # Without a sequence (REST snapshot) the exchange time decides.
            return DeltaResult.IGNORED
        if side not in ("BUY", "SELL"):
            raise ValueError(f"unknown side: {side!r}")
        levels = self.bids if side == "BUY" else self.asks
        if size > 0:
            levels[price] = size
        else:
            levels.pop(price, None)
        self.ts_ms = max(self.ts_ms, ts_ms)
        if seq is not None:
            self.epoch, self.seq = epoch, seq
        return DeltaResult.APPLIED

    def invalidate(self) -> None:
        self.synced = False

    @property
    def best_bid(self) -> float | None:
        return max(self.bids, default=None)

    @property
    def best_ask(self) -> float | None:
        return min(self.asks, default=None)

    @property
    def midpoint(self) -> float | None:
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else (bid + ask) / 2

    @property
    def spread(self) -> float | None:
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else ask - bid

    @property
    def crossed(self) -> bool:
        spread = self.spread
        return spread is not None and spread <= 0

    def matches_top(self, best_bid: float, best_ask: float) -> bool:
        """Compare with the best_bid and best_ask of a price_change. Empty sides are 0 and 1."""
        mine_bid = 0.0 if self.best_bid is None else self.best_bid
        mine_ask = 1.0 if self.best_ask is None else self.best_ask
        return abs(mine_bid - best_bid) < 1e-9 and abs(mine_ask - best_ask) < 1e-9

    def top(self, depth: int) -> tuple[Levels, Levels]:
        """Best levels first on both sides."""
        return (
            sorted(self.bids.items(), reverse=True)[:depth],
            sorted(self.asks.items())[:depth],
        )


BookListener = Callable[[OrderBook], None]


class BookStore:
    """All live books plus listeners. Phase 2 plugs in with store.subscribe(engine.on_book)."""

    def __init__(self, asset_ids: Iterable[str]) -> None:
        self.books = {asset_id: OrderBook(asset_id) for asset_id in asset_ids}
        self._listeners: list[BookListener] = []

    def subscribe(self, listener: BookListener) -> None:
        self._listeners.append(listener)

    def notify(self, book: OrderBook) -> None:
        for listener in self._listeners:
            listener(book)

    def invalidate_all(self) -> None:
        for book in self.books.values():
            book.invalidate()
