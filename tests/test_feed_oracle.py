import asyncio
import json
import logging
import time
from typing import Any

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from polymarket_mm.config import Settings
from polymarket_mm.models import BookPayload, Market, RewardConfig
from polymarket_mm.orderbook import OrderBook
from polymarket_mm.recorder import feed as feed_module
from polymarket_mm.recorder.feed import FeedEvent, MarketFeed
from polymarket_mm.recorder.policy import SnapshotPolicy


class FakeServer:
    def __init__(self) -> None:
        self.connections: asyncio.Queue[ServerConnection] = asyncio.Queue()
        self.subscriptions: list[dict[str, Any]] = []
        self.url = ""
        self._server: Any = None

    async def _handler(self, ws: ServerConnection) -> None:
        try:
            raw = await ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode()
            self.subscriptions.append(json.loads(raw))
            await self.connections.put(ws)
            async for message in ws:
                if message == "PING":
                    await ws.send("PONG")
        except ConnectionClosed:
            pass

    async def start(self) -> None:
        self._server = await serve(self._handler, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/ws/market"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def next_connection(self, wait_sec: float = 2.0) -> ServerConnection:
        return await asyncio.wait_for(self.connections.get(), wait_sec)


class FakeClient:
    def __init__(self, books: dict[str, BookPayload] | None = None) -> None:
        self.books: dict[str, BookPayload] = books or {}
        self.book_error: Exception | None = None

    async def fetch_books(self, token_ids) -> dict[str, BookPayload]:
        if self.book_error is not None:
            raise self.book_error
        return {token: self.books[token] for token in token_ids if token in self.books}

    async def fetch_reward_configs(self) -> list[RewardConfig]:
        return []


class Collector:
    def __init__(self) -> None:
        self.events: list[FeedEvent] = []

    def on_event(self, event: FeedEvent) -> None:
        self.events.append(event)


def make_settings(url: str, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "ws_url": url,
        "ping_interval_sec": 30.0,
        "stale_feed_sec": 5.0,
        "backoff_base_sec": 0.02,
        "backoff_max_sec": 0.05,
        "snapshot_interval_sec": 0.2,
        "snapshot_heartbeat_sec": 1.0,
        "batch_max_rows": 2,
        "batch_flush_sec": 0.05,
    }
    values.update(overrides)
    return Settings(**values)


def make_market() -> Market:
    return Market(
        condition_id="m1",
        question="question",
        slug="slug",
        yes_token="yes",
        no_token="no",
        end_ts_ms=None,
        reward_daily_usd=10.0,
        min_incentive_size=10.0,
        max_incentive_spread=0.05,
    )


def book_message(
    asset_id: str,
    *,
    ts: int = 1000,
    epoch: str = "a",
    seq: int = 10,
    bids: tuple[tuple[float, float], ...] = ((0.48, 100), (0.47, 50)),
    asks: tuple[tuple[float, float], ...] = ((0.52, 80),),
) -> dict[str, Any]:
    return {
        "event_type": "book",
        "market": "m",
        "asset_id": asset_id,
        "bids": [{"price": str(price), "size": str(size)} for price, size in bids],
        "asks": [{"price": str(price), "size": str(size)} for price, size in asks],
        "timestamp": str(ts),
        "hash": "h",
        "epoch": epoch,
        "seq": seq,
    }


def price_change_leg(
    asset_id: str,
    *,
    side: str = "BUY",
    price: float = 0.49,
    size: float = 5,
    best_bid: float = 0.49,
    best_ask: float = 0.52,
    epoch: str = "a",
    seq: int = 11,
) -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "price": str(price),
        "size": str(size),
        "side": side,
        "best_bid": str(best_bid),
        "best_ask": str(best_ask),
        "epoch": epoch,
        "seq": seq,
    }


def price_change_message(timestamp: int, legs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "event_type": "price_change",
        "market": "m",
        "timestamp": str(timestamp),
        "price_changes": legs,
    }


def rest_book(
    asset_id: str,
    ts_ms: int,
    bids: tuple[tuple[float, float], ...] = ((0.48, 100),),
    asks: tuple[tuple[float, float], ...] = ((0.52, 100),),
) -> BookPayload:
    return BookPayload(
        asset_id=asset_id,
        timestamp=ts_ms,
        bids=[{"price": str(price), "size": str(size)} for price, size in bids],
        asks=[{"price": str(price), "size": str(size)} for price, size in asks],
    )


def make_state(feed: MarketFeed, tokens: list[str]) -> Any:
    return feed_module._ConnectionState(
        generation=feed._generation,
        last_recv_mono=time.monotonic(),
        last_recv_ms=0,
        last_data_mono={token: time.monotonic() for token in tokens},
    )


async def wait_until(predicate, limit: float = 3.0) -> None:
    deadline = time.monotonic() + limit
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def stop_feed(task: asyncio.Task, stop: asyncio.Event) -> None:
    stop.set()
    try:
        await asyncio.wait_for(task, 2.0)
    except TimeoutError:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise


def assert_paired(events: list[FeedEvent]) -> None:
    open_count = 0
    for event in events:
        if event.event == "connected":
            open_count += 1
        elif event.event == "disconnected":
            open_count -= 1
            assert open_count >= 0
    assert open_count == 0


def test_price_change_unknown_asset_never_touches_signed_book(caplog):
    settings = make_settings("ws://127.0.0.1:1/ws/market")
    events: list[FeedEvent] = []
    feed = MarketFeed(settings, FakeClient(), ["yes"], on_event=events.append)
    state = make_state(feed, ["yes"])
    book = feed.store.books["yes"]
    book.apply_snapshot([(0.48, 100)], [(0.52, 100)], 1000, "a", 10)

    with caplog.at_level(logging.WARNING, logger="polymarket_mm.recorder.feed"):
        feed._handle_frame(
            json.dumps(
                price_change_message(
                    1001,
                    [
                        price_change_leg("yes", side="BUY", price=0.49, size=5, seq=11),
                        price_change_leg("other", side="SELL", price=0.40, size=1, seq=99),
                    ],
                )
            ),
            state,
        )
        feed._handle_frame(
            json.dumps(
                price_change_message(
                    1002,
                    [
                        price_change_leg("yes", side="BUY", price=0.48, size=30, seq=12),
                        {
                            "asset_id": "other2",
                            "price": "2.0",
                            "size": "-5",
                            "side": "BUY",
                        },
                    ],
                )
            ),
            state,
        )
        feed._handle_frame(
            json.dumps(
                price_change_message(
                    1003,
                    [
                        price_change_leg("other", side="SELL", price=0.41, size=2, seq=99),
                    ],
                )
            ),
            state,
        )

    assert book.synced
    assert (book.epoch, book.seq) == ("a", 12)
    assert book.bids[0.49] == 5
    assert book.bids[0.48] == 30
    assert 0.40 not in book.asks
    assert not feed._pending_resync
    assert events == []
    unknown_logs = [record for record in caplog.records if record.getMessage() == "unknown_asset"]
    assert [record.asset_id for record in unknown_logs] == ["other", "other2"]


def test_subscription_initial_dump_only_above_threshold():
    settings = make_settings("ws://127.0.0.1:1/ws/market")
    small_tokens = [f"t{i}" for i in range(750)]
    small = MarketFeed(settings, FakeClient(), small_tokens)
    assert small._subscription_message() == {
        "type": "market",
        "assets_ids": small_tokens,
        "custom_feature_enabled": True,
    }
    big = MarketFeed(settings, FakeClient(), [f"t{i}" for i in range(751)])
    message = big._subscription_message()
    assert message["initial_dump"] is True
    assert message["type"] == "market"
    assert message["custom_feature_enabled"] is True
    assert len(message["assets_ids"]) == 751


def test_tick_size_change_detail_is_string():
    settings = make_settings("ws://127.0.0.1:1/ws/market")
    events: list[FeedEvent] = []
    feed = MarketFeed(settings, FakeClient(), ["yes"], on_event=events.append)
    state = make_state(feed, ["yes"])
    feed._handle_frame(
        json.dumps(
            {
                "event_type": "tick_size_change",
                "asset_id": "yes",
                "new_tick_size": "0.001",
            }
        ),
        state,
    )
    feed._handle_frame(
        json.dumps(
            {
                "event_type": "tick_size_change",
                "asset_id": "yes",
                "new_tick_size": 0.01,
            }
        ),
        state,
    )
    assert [(event.event, event.asset_id, event.detail) for event in events] == [
        ("tick_size_change", "yes", "0.001"),
        ("tick_size_change", "yes", "0.01"),
    ]


def test_snapshot_policy_custom_top_depth():
    market = make_market()
    book = OrderBook("yes")
    bids = tuple((0.50 - index * 0.01, 10 + index) for index in range(12))
    asks = tuple((0.51 + index * 0.01, 20 + index) for index in range(12))
    book.apply_snapshot(bids, asks, 1000, "a", 1)
    policy = SnapshotPolicy(
        [market],
        {"yes": book},
        session_id=1,
        snapshot_interval_sec=1.0,
        snapshot_heartbeat_sec=10.0,
        record_both_tokens=False,
        top_depth=10,
    )
    policy.set_connected(True)
    rows = policy.handle_book(book, 1000, 0.0)
    assert len(rows) == 1
    top_bids = json.loads(rows[0]["top_bids"])
    top_asks = json.loads(rows[0]["top_asks"])
    assert len(top_bids) == 10
    assert len(top_asks) == 10
    assert top_bids == [[price, size] for price, size in bids[:10]]
    assert top_asks == [[price, size] for price, size in asks[:10]]


async def test_feed_close_1013_reconnects_with_backoff_and_clean_snapshot(monkeypatch):
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url, backoff_base_sec=0.01, backoff_max_sec=0.02)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    waits: list[int] = []

    def fake_backoff(attempt: int, base: float, maximum: float) -> float:
        waits.append(attempt)
        return 0.01

    monkeypatch.setattr(feed_module, "backoff_delay", fake_backoff)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws1 = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws1.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].seq == 10
        )
        client.books.pop("yes", None)
        client.book_error = RuntimeError("rest down")
        await ws1.send(
            json.dumps(
                price_change_message(
                    2500,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.50,
                            size=5,
                            best_bid=0.50,
                            best_ask=0.52,
                            seq=13,
                        )
                    ],
                )
            )
        )
        await wait_until(
            lambda: any(
                e.event == "resync_requested" and e.detail == "gap" for e in collector.events
            )
        )
        assert len(feed._delta_buffers["yes"]) == 1
        client.books["yes"] = rest_book("yes", 2000, ((0.49, 20),), ((0.52, 20),))
        await ws1.close(code=1013, reason="try again later")
        await wait_until(
            lambda: any(
                e.event == "disconnected" and (e.detail or "").startswith("closed:1013")
                for e in collector.events
            )
        )
        client.book_error = None

        ws2 = await server.next_connection()
        await wait_until(lambda: sum(e.event == "connected" for e in collector.events) == 2)
        assert waits == [1]
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].ts_ms == 2000
        )
        book = feed.store.books["yes"]
        assert 0.50 not in book.bids
        assert book.bids == {0.49: 20}
        assert len(feed._delta_buffers["yes"]) == 0

        await ws2.send(
            json.dumps(book_message("yes", ts=3000, seq=30, bids=((0.48, 50),), asks=((0.53, 50),)))
        )
        await wait_until(lambda: feed.store.books["yes"].seq == 30)
        await ws2.close(code=1013, reason="try again later")
        await wait_until(lambda: sum(e.event == "connected" for e in collector.events) == 3)
        assert waits == [1, 2]
        await server.next_connection()
        await stop_feed(task, stop)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_normal_close_stops_cleanly_when_enabled(caplog):
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url, backoff_base_sec=0.01, backoff_max_sec=0.02)
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(
        settings,
        FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))}),
        ["yes"],
        on_event=collector.on_event,
        stop_on_normal_close=True,
    )
    with caplog.at_level(logging.WARNING, logger="polymarket_mm.recorder.feed"):
        task = asyncio.create_task(feed.run(stop))
        try:
            ws = await server.next_connection()
            await wait_until(lambda: any(e.event == "connected" for e in collector.events))
            await ws.close(code=1000, reason="server done")
            await asyncio.wait_for(task, 2.0)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await server.stop()
    assert feed.ended_normally is True
    assert len(server.subscriptions) == 1
    assert collector.events[-1].event == "disconnected"
    assert collector.events[-1].detail == "closed:1000:server done"
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert_paired(collector.events)


async def test_feed_normal_close_reconnects_by_default():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url, backoff_base_sec=0.01, backoff_max_sec=0.02)
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, FakeClient(), ["yes"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws1 = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await ws1.close(code=1000, reason="normal")
        await wait_until(
            lambda: any(
                e.event == "disconnected" and (e.detail or "").startswith("closed:1000")
                for e in collector.events
            )
        )
        await server.next_connection()
        await wait_until(lambda: sum(e.event == "connected" for e in collector.events) == 2)
        assert feed.ended_normally is False
        assert len(server.subscriptions) == 2
        await stop_feed(task, stop)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()
    assert_paired(collector.events)
