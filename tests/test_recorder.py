import asyncio
import json
import logging
import signal
import sqlite3
import time
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from polymarket_mm.config import Settings
from polymarket_mm.models import BookPayload, Market, RewardConfig
from polymarket_mm.orderbook import OrderBook
from polymarket_mm.recorder import feed as feed_module
from polymarket_mm.recorder.feed import FeedEvent, MarketFeed, TradeEvent
from polymarket_mm.recorder.policy import SnapshotPolicy
from polymarket_mm.recorder.service import run_recorder
from polymarket_mm.storage import writer as writer_module
from polymarket_mm.storage.writer import BufferLimitError


class FakeServer:
    def __init__(self, *, auto_pong: bool = True) -> None:
        self.auto_pong = auto_pong
        self.connections: asyncio.Queue[ServerConnection] = asyncio.Queue()
        self.subscriptions: list[dict[str, Any]] = []
        self.received: list[str] = []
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
                if isinstance(message, str):
                    self.received.append(message)
                    if self.auto_pong and message == "PING":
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
        self.calls: list[list[str]] = []
        self.reward_configs: list[RewardConfig] = []
        self.book_error: Exception | None = None
        self.book_gate: asyncio.Event | None = None

    async def fetch_books(self, token_ids) -> dict[str, BookPayload]:
        self.calls.append(list(token_ids))
        if self.book_gate is not None:
            await self.book_gate.wait()
        if self.book_error is not None:
            raise self.book_error
        return {token: self.books[token] for token in token_ids if token in self.books}

    async def fetch_reward_configs(self) -> list[RewardConfig]:
        return list(self.reward_configs)


class Collector:
    def __init__(self) -> None:
        self.events: list[FeedEvent] = []
        self.trades: list[TradeEvent] = []

    def on_event(self, event: FeedEvent) -> None:
        self.events.append(event)

    def on_trade(self, trade: TradeEvent) -> None:
        self.trades.append(trade)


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


def trade_message(
    asset_id: str,
    *,
    price: float = 0.5,
    size: float = 12,
    timestamp: int = 1500,
) -> dict[str, Any]:
    return {
        "event_type": "last_trade_price",
        "market": "m",
        "asset_id": asset_id,
        "price": str(price),
        "size": str(size),
        "side": "BUY",
        "fee_rate_bps": "0",
        "timestamp": str(timestamp),
        "transaction_hash": "0xabc",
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


def make_market(
    condition_id: str = "m1",
    yes_token: str = "yes",
    no_token: str = "no",
    *,
    reward: float = 10.0,
    min_size: float = 10.0,
    max_spread: float = 0.05,
) -> Market:
    return Market(
        condition_id=condition_id,
        question="question",
        slug="slug",
        yes_token=yes_token,
        no_token=no_token,
        end_ts_ms=None,
        reward_daily_usd=reward,
        min_incentive_size=min_size,
        max_incentive_spread=max_spread,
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


async def test_feed_snapshot_delta_and_trade():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient()
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(
        settings,
        client,
        ["yes", "no"],
        on_trade=collector.on_trade,
        on_event=collector.on_event,
    )
    notifications: list[tuple[str, float | None, float | None]] = []
    feed.store.subscribe(
        lambda book: notifications.append((book.asset_id, book.best_bid, book.best_ask))
    )
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        assert server.subscriptions[0] == {
            "type": "market",
            "assets_ids": ["yes", "no"],
            "custom_feature_enabled": True,
        }
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await ws.send(
            json.dumps([book_message("yes", seq=10), book_message("no", epoch="a", seq=20)])
        )
        await wait_until(lambda: feed.store.books["yes"].synced and feed.store.books["no"].synced)
        yes_book = feed.store.books["yes"]
        assert (yes_book.epoch, yes_book.seq) == ("a", 10)
        assert (yes_book.best_bid, yes_book.best_ask) == (0.48, 0.52)
        notifications.clear()

        await ws.send(
            json.dumps(
                price_change_message(
                    1001,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.49,
                            size=5,
                            best_bid=0.49,
                            best_ask=0.52,
                            seq=11,
                        ),
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.48,
                            size=30,
                            best_bid=0.49,
                            best_ask=0.52,
                            seq=11,
                        ),
                        price_change_leg(
                            "no",
                            side="SELL",
                            price=0.52,
                            size=40,
                            best_bid=0.48,
                            best_ask=0.52,
                            seq=21,
                        ),
                    ],
                )
            )
        )
        await wait_until(
            lambda: (
                feed.store.books["yes"].bids.get(0.48) == 30
                and feed.store.books["no"].asks.get(0.52) == 40
            )
        )
        assert feed.store.books["yes"].bids[0.49] == 5
        assert [item[0] for item in notifications] == ["yes", "no"]

        await ws.send(json.dumps(trade_message("yes")))
        await wait_until(lambda: len(collector.trades) == 1)
        trade = collector.trades[0]
        assert trade.asset_id == "yes"
        assert (trade.price, trade.size) == (0.5, 12)
        assert trade.exchange_ts_ms == 1500
        assert trade.fee_rate_bps == 0
        assert trade.transaction_hash == "0xabc"
        assert trade.ts_ms > 0
        empty_hash = trade_message("yes", timestamp=1600)
        empty_hash["transaction_hash"] = ""
        await ws.send(json.dumps(empty_hash))
        await wait_until(lambda: len(collector.trades) == 2)
        assert collector.trades[1].transaction_hash is None
        assert any(e.event == "connected" and e.asset_id is None for e in collector.events)
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert collector.events[-1].event == "disconnected"
    assert collector.events[-1].detail == "stopped"
    assert_paired(collector.events)


async def test_feed_gap_resyncs_and_replays_buffer():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(lambda: feed.store.books["yes"].seq == 10)

        client.calls.clear()
        client.books["yes"] = rest_book("yes", 1500, ((0.49, 100),), ((0.52, 80),))
        await ws.send(
            json.dumps(
                price_change_message(
                    1500,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.50,
                            size=5,
                            best_bid=0.50,
                            best_ask=0.52,
                            seq=13,
                        ),
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.50,
                            size=8,
                            best_bid=0.50,
                            best_ask=0.52,
                            seq=14,
                        ),
                    ],
                )
            )
        )
        await wait_until(
            lambda: (
                feed.store.books["yes"].synced
                and feed.store.books["yes"].best_bid == 0.50
                and feed.store.books["yes"].bids.get(0.50) == 8
            )
        )
        book = feed.store.books["yes"]
        assert book.bids[0.49] == 100
        assert book.ts_ms == 1500
        assert client.calls == [["yes"]]
        requested = [
            e for e in collector.events if e.event == "resync_requested" and e.detail == "gap"
        ]
        assert [(e.asset_id, e.detail) for e in requested] == [("yes", "gap")]
        assert any(
            e.event == "resynced" and e.asset_id == "yes" and e.detail == "gap"
            for e in collector.events
        )
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_mismatch_and_crossed_trigger_resync():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(lambda: feed.store.books["yes"].seq == 10)

        client.calls.clear()
        client.books["yes"] = rest_book("yes", 1200, ((0.49, 10),), ((0.52, 10),))
        await ws.send(
            json.dumps(
                price_change_message(
                    1100,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.49,
                            size=5,
                            best_bid=0.47,
                            best_ask=0.52,
                            seq=11,
                        )
                    ],
                )
            )
        )
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].ts_ms == 1200
        )
        assert not feed.store.books["yes"].crossed
        assert any(
            e.event == "resync_requested" and e.detail == "mismatch" for e in collector.events
        )
        assert len(client.calls) == 1

        client.books["yes"] = rest_book("yes", 1400, ((0.50, 10),), ((0.52, 10),))
        await ws.send(
            json.dumps(
                price_change_message(
                    1300,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.55,
                            size=5,
                            best_bid=0.55,
                            best_ask=0.52,
                            epoch="b",
                            seq=1,
                        )
                    ],
                )
            )
        )
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].ts_ms == 1400
        )
        assert feed.store.books["yes"].best_bid == 0.50
        assert not feed.store.books["yes"].crossed
        assert any(
            e.event == "resync_requested" and e.detail == "crossed" for e in collector.events
        )
        assert len(client.calls) == 2
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_reconnects_with_full_resync_and_paired_events():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url, backoff_base_sec=0.03, backoff_max_sec=0.08)
    client = FakeClient(
        {
            "yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),)),
            "no": rest_book("no", 500, ((0.47, 10),), ((0.53, 10),)),
        }
    )
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes", "no"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: sum(e.event == "resynced" for e in collector.events) == 2)
        books_before = int(time.time() * 1000)
        await ws.send(
            json.dumps([book_message("yes", seq=10), book_message("no", epoch="a", seq=20)])
        )
        await wait_until(lambda: feed.store.books["yes"].synced and feed.store.books["no"].synced)
        await asyncio.sleep(0.12)
        await ws.close()
        closed_at = int(time.time() * 1000)
        await wait_until(lambda: any(e.event == "disconnected" for e in collector.events))
        disconnected = next(e for e in collector.events if e.event == "disconnected")
        assert disconnected.ts_ms >= books_before - 5
        assert disconnected.ts_ms < closed_at - 50
        assert disconnected.detail is not None

        client.calls.clear()
        client.books["yes"] = rest_book("yes", 2000, ((0.49, 20),), ((0.52, 20),))
        client.books["no"] = rest_book("no", 2000, ((0.49, 20),), ((0.52, 20),))
        ws2 = await server.next_connection()
        assert ws2 is not None
        await wait_until(
            lambda: (
                feed.store.books["yes"].synced
                and feed.store.books["yes"].ts_ms == 2000
                and feed.store.books["no"].ts_ms == 2000
            )
        )
        assert client.calls == [["yes", "no"]]
        assert sum(e.event == "connected" for e in collector.events) == 2
        assert sum(e.event == "disconnected" for e in collector.events) == 1
        assert server.subscriptions[-1]["assets_ids"] == ["yes", "no"]
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)
    assert collector.events[-1].event == "disconnected"
    assert collector.events[-1].detail == "stopped"


async def test_feed_stale_detection_reconnects():
    server = FakeServer(auto_pong=False)
    await server.start()
    settings = make_settings(
        server.url,
        stale_feed_sec=0.15,
        ping_interval_sec=0.03,
        backoff_base_sec=0.02,
        backoff_max_sec=0.04,
    )
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, FakeClient(), ["yes"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await ws.send(json.dumps(book_message("yes")))
        await wait_until(lambda: feed.store.books["yes"].synced)
        await wait_until(
            lambda: any(e.event == "disconnected" and e.detail == "stale" for e in collector.events)
        )
        assert "PING" in server.received
        await server.next_connection()
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_ignores_malformed_messages():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, FakeClient(), ["yes"], on_event=collector.on_event)
    notifications: list[str] = []
    feed.store.subscribe(lambda book: notifications.append(book.asset_id))
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", seq=10)))
        await wait_until(lambda: feed.store.books["yes"].synced)
        await ws.send("not json")
        await ws.send(json.dumps({"event_type": "price_change", "timestamp": "1001"}))
        await ws.send("PONG")
        await ws.send(json.dumps({"event_type": "unknown_thing", "asset_id": "yes"}))
        await ws.send(json.dumps([{"event_type": "book"}, "bad"]))
        notifications.clear()
        await ws.send(
            json.dumps(
                price_change_message(
                    1002,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.49,
                            size=5,
                            best_bid=0.49,
                            best_ask=0.52,
                            seq=11,
                        )
                    ],
                )
            )
        )
        await wait_until(lambda: feed.store.books["yes"].best_bid == 0.49)
        assert feed.store.books["yes"].synced
        assert notifications == ["yes"]
        assert len(server.subscriptions) == 1
        assert not any(e.event == "disconnected" for e in collector.events)
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_frozen_detected_despite_pong():
    server = FakeServer(auto_pong=True)
    await server.start()
    settings = make_settings(server.url, ping_interval_sec=0.03, stale_feed_sec=1.0)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(
        settings,
        client,
        ["yes"],
        on_event=collector.on_event,
        audit_interval_sec=0.1,
        audit_silence_sec=0.1,
        audit_grace_sec=0.05,
    )
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(lambda: feed.store.books["yes"].synced)
        client.books["yes"] = rest_book("yes", 2000, ((0.49, 100),), ((0.52, 100),))
        await ws.send(json.dumps({"event_type": "new_market", "assets_ids": ["yes"]}))
        await wait_until(
            lambda: any(
                e.event == "disconnected" and e.detail == "frozen" for e in collector.events
            )
        )
        assert "PING" in server.received
        await server.next_connection()
        assert server.subscriptions[-1]["assets_ids"] == ["yes"]
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_audit_quiet_market_matching_does_not_reconnect():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.48, 100), (0.47, 50)), ((0.52, 80),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(
        settings,
        client,
        ["yes"],
        on_event=collector.on_event,
        audit_interval_sec=0.08,
        audit_silence_sec=0.08,
        audit_grace_sec=0.04,
    )
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(lambda: feed.store.books["yes"].synced)
        client.calls.clear()
        client.books["yes"] = rest_book("yes", 5000, ((0.48, 100), (0.47, 50)), ((0.52, 80),))
        await wait_until(lambda: len(client.calls) >= 2)
        await asyncio.sleep(0.08)
        assert not any(e.event == "disconnected" for e in collector.events)
        assert len(server.subscriptions) == 1
        assert feed.store.books["yes"].synced
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_audit_rest_failure_does_not_reconnect():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.48, 100), (0.47, 50)), ((0.52, 80),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(
        settings,
        client,
        ["yes"],
        on_event=collector.on_event,
        audit_interval_sec=0.08,
        audit_silence_sec=0.08,
        audit_grace_sec=0.04,
    )
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(lambda: feed.store.books["yes"].synced)
        client.calls.clear()
        client.book_error = RuntimeError("rest down")
        await wait_until(lambda: len(client.calls) >= 2)
        assert not any(e.event == "disconnected" for e in collector.events)
        assert len(server.subscriptions) == 1
        assert feed.store.books["yes"].synced
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_audit_suspect_resolved_by_grace_message():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(
        settings,
        client,
        ["yes"],
        on_event=collector.on_event,
        audit_interval_sec=0.1,
        audit_silence_sec=0.1,
        audit_grace_sec=0.25,
    )
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(lambda: feed.store.books["yes"].synced)
        client.calls.clear()
        client.books["yes"] = rest_book("yes", 2000, ((0.49, 100),), ((0.52, 80),))
        await wait_until(lambda: len(client.calls) >= 1)
        await asyncio.sleep(0.03)
        await ws.send(
            json.dumps(
                book_message(
                    "yes",
                    ts=2000,
                    seq=11,
                    bids=((0.49, 100),),
                    asks=((0.52, 80),),
                )
            )
        )
        await wait_until(lambda: feed.store.books["yes"].ts_ms == 2000)
        await asyncio.sleep(0.35)
        assert not any(e.event == "disconnected" for e in collector.events)
        assert len(server.subscriptions) == 1
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_crossed_book_snapshot_resyncs_without_notify():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),))})
    collector = Collector()
    notifications: list[tuple[float | None, float | None]] = []
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    feed.store.subscribe(lambda book: notifications.append((book.best_bid, book.best_ask)))
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        notifications.clear()
        client.calls.clear()
        client.book_gate = asyncio.Event()
        client.books["yes"] = rest_book("yes", 3000, ((0.49, 100),), ((0.52, 80),))
        await ws.send(
            json.dumps(
                book_message(
                    "yes",
                    ts=2000,
                    seq=11,
                    bids=((0.55, 10),),
                    asks=((0.52, 80),),
                )
            )
        )
        await wait_until(
            lambda: any(
                e.event == "resync_requested" and e.detail == "crossed" for e in collector.events
            )
        )
        assert notifications == []
        assert not feed.store.books["yes"].synced
        client.book_gate.set()
        await wait_until(
            lambda: any(e.event == "resynced" and e.detail == "crossed" for e in collector.events)
        )
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].best_bid == 0.49
        )
        assert notifications == [(0.49, 0.52)]
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_books_unsynced_right_after_disconnect():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url, backoff_base_sec=0.5, backoff_max_sec=1.0)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(lambda: feed.store.books["yes"].synced)
        await ws.close()
        await wait_until(lambda: any(e.event == "disconnected" for e in collector.events))
        assert all(not book.synced for book in feed.store.books.values())
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_resync_worker_error_disconnects_and_reconnects(monkeypatch):
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url, backoff_base_sec=0.02, backoff_max_sec=0.05)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    original = feed._resync_worker
    calls = {"count": 0}

    async def flaky_worker(stop_event, generation):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("worker exploded")
        return await original(stop_event, generation)

    monkeypatch.setattr(feed, "_resync_worker", flaky_worker)
    task = asyncio.create_task(feed.run(stop))
    try:
        await server.next_connection()
        await wait_until(
            lambda: any(
                e.event == "disconnected" and e.detail == "resync_error" for e in collector.events
            )
        )
        assert calls["count"] == 1
        await server.next_connection()
        await wait_until(lambda: sum(e.event == "connected" for e in collector.events) >= 2)
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].ts_ms == 500
        )
        assert len(server.subscriptions) == 2
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_resync_batch_continues_after_one_token_error(monkeypatch):
    monkeypatch.setattr(feed_module, "RESYNC_COOLDOWN_SEC", 0.05)
    monkeypatch.setattr(feed_module, "RESYNC_COOLDOWN_MAX_SEC", 0.2)
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient(
        {
            "good": rest_book("good", 600, ((0.48, 100), (0.47, 50)), ((0.52, 80),)),
            "bad": rest_book("bad", 600, ((0.48, 100), (0.47, 50)), ((0.52, 80),)),
        }
    )
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["good", "bad"], on_event=collector.on_event)
    original = feed._apply_rest_snapshot
    failed = {"done": False}

    def flaky(token, payload):
        if token == "bad" and not failed["done"]:
            failed["done"] = True
            raise RuntimeError("bad payload")
        return original(token, payload)

    monkeypatch.setattr(feed, "_apply_rest_snapshot", flaky)
    task = asyncio.create_task(feed.run(stop))
    try:
        await server.next_connection()
        await wait_until(lambda: feed.store.books["good"].synced and feed.store.books["bad"].synced)
        assert client.calls == [["good", "bad"], ["bad"]]
        assert feed.store.books["good"].ts_ms == 600
        assert feed.store.books["bad"].ts_ms == 600
        resynced = [(e.asset_id, e.detail) for e in collector.events if e.event == "resynced"]
        assert ("good", "connected") in resynced
        assert ("bad", "error") in resynced
        assert not any(e.event == "disconnected" for e in collector.events)
        assert len(server.subscriptions) == 1
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_rejects_stale_rest_then_accepts_fresh(monkeypatch):
    monkeypatch.setattr(feed_module, "RESYNC_COOLDOWN_SEC", 0.1)
    monkeypatch.setattr(feed_module, "RESYNC_COOLDOWN_MAX_SEC", 0.3)
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1030, seq=10)))
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].seq == 10
        )
        client.calls.clear()
        client.books["yes"] = rest_book("yes", 1020, ((0.49, 100),), ((0.52, 80),))
        await ws.send(
            json.dumps(
                price_change_message(
                    1060,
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
                e.event == "resync_requested" and e.detail == "stale" for e in collector.events
            )
        )
        assert not feed.store.books["yes"].synced
        assert feed.store.books["yes"].ts_ms == 1030
        assert 0.49 not in feed.store.books["yes"].bids
        assert client.calls
        client.books["yes"] = rest_book("yes", 1100, ((0.49, 50),), ((0.52, 80),))
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].ts_ms == 1100
        )
        assert feed.store.books["yes"].bids[0.49] == 50
        assert len(client.calls) >= 2
        assert not any(e.event == "disconnected" for e in collector.events)
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_accepts_third_stale_rest(monkeypatch, caplog):
    monkeypatch.setattr(feed_module, "RESYNC_COOLDOWN_SEC", 0.03)
    monkeypatch.setattr(feed_module, "RESYNC_COOLDOWN_MAX_SEC", 0.2)
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),))})
    collector = Collector()
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1030, seq=10)))
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].seq == 10
        )
        client.calls.clear()
        client.books["yes"] = rest_book("yes", 1020, ((0.49, 100),), ((0.52, 80),))
        with caplog.at_level(logging.WARNING, logger="polymarket_mm.recorder.feed"):
            await ws.send(
                json.dumps(
                    price_change_message(
                        1060,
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
            await wait_until(lambda: feed.store.books["yes"].synced and len(client.calls) >= 3)
        assert len(client.calls) == 3
        assert feed.store.books["yes"].bids[0.49] == 100
        assert feed.store.books["yes"].bids.get(0.50) == 5
        accepted = [
            record
            for record in caplog.records
            if record.getMessage() == "resync_stale_rest_accepted"
        ]
        stale = [record for record in caplog.records if record.getMessage() == "resync_stale_rest"]
        assert len(accepted) == 1
        assert len(stale) == 2
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_bad_ws_book_invalidates_and_resyncs():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),))})
    collector = Collector()
    notifications: list[tuple[float | None, float | None]] = []
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    feed.store.subscribe(lambda book: notifications.append((book.best_bid, book.best_ask)))
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].seq == 10
        )
        notifications.clear()
        client.book_gate = asyncio.Event()
        client.books["yes"] = rest_book("yes", 2000, ((0.49, 50),), ((0.53, 70),))
        bad = book_message("yes", ts=1500, seq=11)
        bad["bids"] = [{"price": "1.5", "size": "10"}]
        await ws.send(json.dumps(bad))
        await wait_until(
            lambda: any(
                e.event == "resync_requested" and e.detail == "bad_book" for e in collector.events
            )
        )
        assert notifications == []
        assert not feed.store.books["yes"].synced
        client.book_gate.set()
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].ts_ms == 2000
        )
        assert notifications == [(0.49, 0.53)]
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_feed_bad_ws_leg_invalidates_and_resyncs():
    server = FakeServer()
    await server.start()
    settings = make_settings(server.url)
    client = FakeClient({"yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),))})
    collector = Collector()
    notifications: list[tuple[float | None, float | None]] = []
    stop = asyncio.Event()
    feed = MarketFeed(settings, client, ["yes"], on_event=collector.on_event)
    feed.store.subscribe(lambda book: notifications.append((book.best_bid, book.best_ask)))
    task = asyncio.create_task(feed.run(stop))
    try:
        ws = await server.next_connection()
        await wait_until(lambda: any(e.event == "connected" for e in collector.events))
        await wait_until(lambda: any(e.event == "resynced" for e in collector.events))
        await ws.send(json.dumps(book_message("yes", ts=1000, seq=10)))
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].seq == 10
        )
        notifications.clear()
        client.book_gate = asyncio.Event()
        client.books["yes"] = rest_book("yes", 2000, ((0.49, 50),), ((0.53, 70),))
        await ws.send(
            json.dumps(
                price_change_message(
                    1500,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.50,
                            size=-5,
                            best_bid=0.50,
                            best_ask=0.52,
                            seq=11,
                        )
                    ],
                )
            )
        )
        await wait_until(
            lambda: any(
                e.event == "resync_requested" and e.detail == "bad_leg" for e in collector.events
            )
        )
        assert notifications == []
        assert not feed.store.books["yes"].synced
        client.book_gate.set()
        await wait_until(
            lambda: feed.store.books["yes"].synced and feed.store.books["yes"].ts_ms == 2000
        )
        assert notifications == [(0.49, 0.53)]
    finally:
        await stop_feed(task, stop)
        await server.stop()
    assert_paired(collector.events)


async def test_run_recorder_stops_when_writer_buffer_full(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(writer_module, "MAX_PENDING_ROWS", 1)
    server = FakeServer()
    await server.start()
    db_path = tmp_path / "cap.db"
    settings = make_settings(
        server.url,
        db_path=db_path,
        batch_flush_sec=60,
        batch_max_rows=100,
    )
    client = FakeClient()
    with caplog.at_level(logging.ERROR, logger="polymarket_mm"):
        task = asyncio.create_task(
            run_recorder(settings, client, [make_market()], duration_sec=None)
        )
        try:
            await server.next_connection()
            with pytest.raises(BufferLimitError):
                await asyncio.wait_for(task, 2.0)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await server.stop()
    assert any(record.getMessage() == "writer_buffer_full" for record in caplog.records)
    assert any(record.getMessage() == "recorder_stopping" for record in caplog.records)


def test_snapshot_policy_mid_depth_trailing_and_heartbeat():
    market = make_market()
    yes_book = OrderBook("yes")
    no_book = OrderBook("no")
    yes_book.apply_snapshot(
        [(0.49, 100), (0.48, 100)],
        [(0.51, 100), (0.52, 100)],
        ts_ms=1000,
        epoch="a",
        seq=1,
    )
    no_book.apply_snapshot(
        [(0.49, 100), (0.48, 100)],
        [(0.51, 100), (0.52, 100)],
        ts_ms=1000,
        epoch="a",
        seq=1,
    )
    policy = SnapshotPolicy(
        [market],
        {"yes": yes_book, "no": no_book},
        session_id=7,
        snapshot_interval_sec=1.0,
        snapshot_heartbeat_sec=10.0,
        record_both_tokens=False,
    )
    policy.set_connected(True)

    assert policy.handle_book(no_book, 9_000, -1.0) == []
    rows = policy.handle_book(yes_book, 10_000, 0.0)
    assert len(rows) == 1
    first = rows[0]
    assert first["reason"] == "sync"
    assert first["session_id"] == 7
    assert first["condition_id"] == "m1"
    assert first["asset_id"] == "yes"
    assert first["ts_ms"] == 10_000
    assert first["exchange_ts_ms"] == 1000
    assert json.loads(first["top_bids"]) == [[0.49, 100], [0.48, 100]]
    assert json.loads(first["top_asks"]) == [[0.51, 100], [0.52, 100]]

    yes_book.apply_delta("BUY", 0.50, 10, ts_ms=1001, epoch="a", seq=2)
    rows = policy.handle_book(yes_book, 10_100, 0.05)
    assert [row["reason"] for row in rows] == ["mid"]
    assert json.loads(rows[0]["top_bids"])[0] == [0.50, 10]

    yes_book.apply_delta("BUY", 0.48, 50, ts_ms=1002, epoch="a", seq=3)
    assert policy.handle_book(yes_book, 10_150, 0.1) == []
    assert policy.tick(10_500, 0.5) == []
    rows = policy.tick(11_100, 1.2)
    assert [row["reason"] for row in rows] == ["depth"]
    assert rows[0]["ts_ms"] == 11_100
    assert rows[0]["exchange_ts_ms"] == 1002
    assert json.loads(rows[0]["top_bids"]) == [[0.50, 10], [0.49, 100], [0.48, 50]]

    assert policy.tick(14_000, 5.0) == []
    policy.set_connected(False)
    assert policy.tick(21_000, 12.0) == []
    policy.set_connected(True)
    rows = policy.tick(21_500, 12.5)
    assert [row["reason"] for row in rows] == ["heartbeat"]
    assert policy.tick(22_000, 13.0) == []

    yes_book.asks[0.50] = 1
    assert policy.tick(32_000, 23.0) == []
    yes_book.asks.pop(0.50)
    yes_book.invalidate()
    assert policy.tick(33_000, 24.0) == []

    yes_book.apply_snapshot([(0.49, 100)], [(0.51, 100)], ts_ms=2000, epoch="c", seq=1)
    policy.mark_sync("yes")
    rows = policy.handle_book(yes_book, 34_000, 25.0)
    assert [row["reason"] for row in rows] == ["sync"]


def test_snapshot_policy_records_both_tokens_when_enabled():
    market = make_market()
    books = {"yes": OrderBook("yes"), "no": OrderBook("no")}
    for book in books.values():
        book.apply_snapshot([(0.49, 100)], [(0.51, 100)], ts_ms=1000, epoch="a", seq=1)
    policy = SnapshotPolicy(
        [market],
        books,
        session_id=1,
        snapshot_interval_sec=1.0,
        snapshot_heartbeat_sec=10.0,
        record_both_tokens=True,
    )
    policy.set_connected(True)
    assert policy.handle_book(books["yes"], 1000, 0.0)[0]["asset_id"] == "yes"
    assert policy.handle_book(books["no"], 1000, 0.0)[0]["asset_id"] == "no"


def test_snapshot_policy_does_not_write_while_disconnected():
    market = make_market()
    yes_book = OrderBook("yes")
    yes_book.apply_snapshot(
        [(0.49, 100), (0.48, 100)],
        [(0.51, 100), (0.52, 100)],
        ts_ms=1000,
        epoch="a",
        seq=1,
    )
    policy = SnapshotPolicy(
        [market],
        {"yes": yes_book},
        session_id=1,
        snapshot_interval_sec=1.0,
        snapshot_heartbeat_sec=10.0,
        record_both_tokens=False,
    )
    policy.set_connected(True)
    assert policy.handle_book(yes_book, 1000, 0.0)[0]["reason"] == "sync"
    policy.set_connected(False)
    assert policy.handle_book(yes_book, 2000, 2.0) == []
    assert policy.tick(5000, 20.0) == []
    policy.update_market(make_market(max_spread=0.03))
    assert policy.tick(6000, 30.0) == []
    assert policy.handle_book(yes_book, 7000, 20.0) == []


async def test_run_recorder_stops_flushes_and_ends_session(tmp_path):
    server = FakeServer()
    await server.start()
    db_path = tmp_path / "recorder.db"
    client = FakeClient(
        {
            "yes": rest_book("yes", 500, ((0.47, 10),), ((0.53, 10),)),
            "no": rest_book("no", 500, ((0.47, 10),), ((0.53, 10),)),
        }
    )
    settings = make_settings(
        server.url,
        db_path=db_path,
        snapshot_interval_sec=0.2,
        snapshot_heartbeat_sec=1.0,
        batch_max_rows=3,
        batch_flush_sec=0.05,
    )
    market = make_market()
    task = asyncio.create_task(run_recorder(settings, client, [market], duration_sec=0.6))
    try:
        ws = await server.next_connection()
        await ws.send(
            json.dumps([book_message("yes", seq=10), book_message("no", epoch="a", seq=20)])
        )
        await asyncio.sleep(0.05)
        await ws.send(
            json.dumps(
                price_change_message(
                    1001,
                    [
                        price_change_leg(
                            "yes",
                            side="BUY",
                            price=0.49,
                            size=5,
                            best_bid=0.49,
                            best_ask=0.52,
                            seq=11,
                        )
                    ],
                )
            )
        )
        await ws.send(
            json.dumps([trade_message("yes", timestamp=1500), trade_message("no", timestamp=1501)])
        )
        await asyncio.wait_for(task, 4.0)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        session = conn.execute("SELECT * FROM sessions").fetchone()
        assert session["ended_ms"] is not None
        assert session["started_ms"] <= session["ended_ms"]
        assert session["last_seen_ms"] == session["ended_ms"]
        events = [
            (row["event"], row["asset_id"], row["detail"])
            for row in conn.execute(
                "SELECT event, asset_id, detail FROM feed_events ORDER BY rowid"
            )
        ]
        connected = [event for event in events if event[0] == "connected"]
        disconnected = [event for event in events if event[0] == "disconnected"]
        assert len(connected) == len(disconnected) == 1
        assert connected[0][1] is None
        assert disconnected == [("disconnected", None, "stopped")]
        assert conn.execute("SELECT COUNT(*) FROM session_markets").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM reward_rates").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 2
        reasons = {
            row["reason"]: row["count"]
            for row in conn.execute(
                "SELECT reason, COUNT(*) AS count FROM book_snapshots GROUP BY reason"
            )
        }
        assert reasons.get("sync", 0) >= 1
        assert reasons.get("mid", 0) >= 1
        market_row = conn.execute("SELECT reward_daily_usd FROM markets").fetchone()
        assert market_row["reward_daily_usd"] == 10.0
    finally:
        conn.close()


async def test_run_recorder_sigint_fallback_restores_handlers(tmp_path, monkeypatch):
    server = FakeServer()
    await server.start()
    db_path = tmp_path / "sigint.db"
    client = FakeClient(
        {
            "yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),)),
            "no": rest_book("no", 500, ((0.48, 100),), ((0.52, 80),)),
        }
    )
    settings = make_settings(
        server.url,
        db_path=db_path,
        batch_flush_sec=60,
        batch_max_rows=100,
        snapshot_interval_sec=0.2,
        snapshot_heartbeat_sec=1.0,
    )
    loop = asyncio.get_running_loop()

    def not_implemented(*args, **kwargs):
        raise NotImplementedError

    monkeypatch.setattr(loop, "add_signal_handler", not_implemented)
    original_sigint = signal.getsignal(signal.SIGINT)

    def previous_handler(signum, frame):
        return None

    signal.signal(signal.SIGINT, previous_handler)
    task = asyncio.create_task(run_recorder(settings, client, [make_market()], duration_sec=None))
    try:
        ws = await server.next_connection()
        await ws.send(
            json.dumps([book_message("yes", seq=10), book_message("no", epoch="a", seq=20)])
        )
        await ws.send(json.dumps(trade_message("yes")))
        await asyncio.sleep(0.05)
        signal.raise_signal(signal.SIGINT)
        await asyncio.wait_for(task, 3.0)
        assert signal.getsignal(signal.SIGINT) is previous_handler
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()
        signal.signal(signal.SIGINT, original_sigint)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        session = conn.execute("SELECT ended_ms FROM sessions").fetchone()
        assert session["ended_ms"] is not None
        assert conn.execute("SELECT COUNT(*) FROM book_snapshots").fetchone()[0] >= 1
        assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] >= 1
        last_disconnect = conn.execute(
            "SELECT detail FROM feed_events WHERE event = 'disconnected' "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert last_disconnect["detail"] == "stopped"
    finally:
        conn.close()


async def test_run_recorder_cancellation_flushes_and_ends_session(tmp_path):
    server = FakeServer()
    await server.start()
    db_path = tmp_path / "cancel.db"
    client = FakeClient(
        {
            "yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),)),
            "no": rest_book("no", 500, ((0.48, 100),), ((0.52, 80),)),
        }
    )
    settings = make_settings(
        server.url,
        db_path=db_path,
        batch_flush_sec=60,
        batch_max_rows=100,
        snapshot_interval_sec=0.2,
        snapshot_heartbeat_sec=1.0,
    )
    task = asyncio.create_task(run_recorder(settings, client, [make_market()], duration_sec=None))
    try:
        ws = await server.next_connection()
        await ws.send(
            json.dumps([book_message("yes", seq=10), book_message("no", epoch="a", seq=20)])
        )
        await ws.send(json.dumps(trade_message("yes")))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        session = conn.execute("SELECT ended_ms FROM sessions").fetchone()
        assert session["ended_ms"] is not None
        assert conn.execute("SELECT COUNT(*) FROM book_snapshots").fetchone()[0] >= 1
        assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] >= 1
        last_disconnect = conn.execute(
            "SELECT detail FROM feed_events WHERE event = 'disconnected' "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert last_disconnect["detail"] == "stopped"
    finally:
        conn.close()


async def test_run_recorder_sigint_ends_long_duration_quickly(tmp_path):
    server = FakeServer()
    await server.start()
    db_path = tmp_path / "long_duration.db"
    client = FakeClient(
        {
            "yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),)),
            "no": rest_book("no", 500, ((0.48, 100),), ((0.52, 80),)),
        }
    )
    settings = make_settings(
        server.url,
        db_path=db_path,
        batch_flush_sec=60,
        batch_max_rows=100,
        snapshot_interval_sec=0.2,
        snapshot_heartbeat_sec=1.0,
    )
    original_sigint = signal.getsignal(signal.SIGINT)
    task = asyncio.create_task(run_recorder(settings, client, [make_market()], duration_sec=60))
    try:
        ws = await server.next_connection()
        await ws.send(
            json.dumps([book_message("yes", seq=10), book_message("no", epoch="a", seq=20)])
        )
        await ws.send(json.dumps(trade_message("yes")))
        await asyncio.sleep(0.05)
        started = time.monotonic()
        signal.raise_signal(signal.SIGINT)
        await asyncio.wait_for(task, 5.0)
        assert time.monotonic() - started < 5.0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()
        signal.signal(signal.SIGINT, original_sigint)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        session = conn.execute("SELECT ended_ms FROM sessions").fetchone()
        assert session["ended_ms"] is not None
        assert conn.execute("SELECT COUNT(*) FROM book_snapshots").fetchone()[0] >= 1
        assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] >= 1
        last_disconnect = conn.execute(
            "SELECT detail FROM feed_events WHERE event = 'disconnected' "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert last_disconnect["detail"] == "stopped"
    finally:
        conn.close()


async def test_run_recorder_stops_while_reward_fetch_hangs(tmp_path, monkeypatch):
    server = FakeServer()
    await server.start()
    db_path = tmp_path / "hang_rewards.db"
    client = FakeClient(
        {
            "yes": rest_book("yes", 500, ((0.48, 100),), ((0.52, 80),)),
            "no": rest_book("no", 500, ((0.48, 100),), ((0.52, 80),)),
        }
    )

    async def hang():
        await asyncio.sleep(3600)
        return []

    monkeypatch.setattr(client, "fetch_reward_configs", hang)
    settings = make_settings(
        server.url,
        db_path=db_path,
        rewards_refresh_sec=0.05,
        batch_flush_sec=60,
        batch_max_rows=100,
        snapshot_interval_sec=0.2,
        snapshot_heartbeat_sec=1.0,
    )
    started = time.monotonic()
    task = asyncio.create_task(run_recorder(settings, client, [make_market()], duration_sec=0.5))
    try:
        ws = await server.next_connection()
        await ws.send(
            json.dumps([book_message("yes", seq=10), book_message("no", epoch="a", seq=20)])
        )
        await ws.send(json.dumps(trade_message("yes")))
        await asyncio.sleep(0.2)
        await asyncio.wait_for(task, 5.0)
        assert time.monotonic() - started < 5.0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        session = conn.execute("SELECT ended_ms FROM sessions").fetchone()
        assert session["ended_ms"] is not None
        assert conn.execute("SELECT COUNT(*) FROM book_snapshots").fetchone()[0] >= 1
        assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] >= 1
        last_disconnect = conn.execute(
            "SELECT detail FROM feed_events WHERE event = 'disconnected' "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert last_disconnect["detail"] == "stopped"
    finally:
        conn.close()


async def test_run_recorder_refreshes_rewards(tmp_path):
    server = FakeServer()
    await server.start()
    db_path = tmp_path / "rewards.db"
    client = FakeClient(
        {
            "y1": rest_book("y1", 1000),
            "n1": rest_book("n1", 1000),
            "y2": rest_book("y2", 1000),
            "n2": rest_book("n2", 1000),
        }
    )
    client.reward_configs = [
        RewardConfig(
            condition_id="m1",
            rewards_max_spread=3.0,
            rewards_min_size=25,
            total_daily_rate=50,
        )
    ]
    settings = make_settings(
        server.url,
        db_path=db_path,
        rewards_refresh_sec=0.15,
        snapshot_interval_sec=10.0,
        snapshot_heartbeat_sec=20.0,
        batch_max_rows=10,
        batch_flush_sec=0.05,
    )
    markets = [
        make_market("m1", "y1", "n1", reward=10.0, min_size=10.0, max_spread=0.05),
        make_market("m2", "y2", "n2", reward=20.0, min_size=20.0, max_spread=0.04),
    ]
    task = asyncio.create_task(run_recorder(settings, client, markets, duration_sec=0.5))
    try:
        await server.next_connection()
        await asyncio.wait_for(task, 4.0)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = {row["condition_id"]: row for row in conn.execute("SELECT * FROM markets")}
        assert rows["m1"]["reward_daily_usd"] == 50.0
        assert rows["m1"]["min_incentive_size"] == 25.0
        assert rows["m1"]["max_incentive_spread"] == 0.03
        assert rows["m2"]["reward_daily_usd"] == 0.0
        assert rows["m2"]["min_incentive_size"] == 20.0
        assert rows["m2"]["max_incentive_spread"] == 0.04
        rates = conn.execute(
            "SELECT condition_id, reward_daily_usd, min_incentive_size, max_incentive_spread "
            "FROM reward_rates ORDER BY rowid"
        ).fetchall()
        assert len(rates) >= 4
        latest = {}
        for rate in rates:
            latest[rate["condition_id"]] = rate
        assert latest["m1"]["reward_daily_usd"] == 50.0
        assert latest["m1"]["min_incentive_size"] == 25.0
        assert latest["m1"]["max_incentive_spread"] == 0.03
        assert latest["m2"]["reward_daily_usd"] == 0.0
        assert latest["m2"]["min_incentive_size"] == 20.0
        assert latest["m2"]["max_incentive_spread"] == 0.04
        session = conn.execute("SELECT * FROM sessions").fetchone()
        assert session["ended_ms"] is not None
    finally:
        conn.close()
