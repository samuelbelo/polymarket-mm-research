import asyncio
import json
import logging
import time
from typing import Any

import httpx
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from polymarket_mm.config import Settings
from polymarket_mm.recorder.binance import BinanceFeed


class FakeServer:
    def __init__(self) -> None:
        self.connections: asyncio.Queue[ServerConnection] = asyncio.Queue()
        self.url = ""
        self._server: Any = None

    async def _handler(self, ws: ServerConnection) -> None:
        await self.connections.put(ws)
        try:
            async for _ in ws:
                pass
        except ConnectionClosed:
            pass

    async def start(self) -> None:
        self._server = await serve(self._handler, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def next_connection(self, wait_sec: float = 2.0) -> ServerConnection:
        return await asyncio.wait_for(self.connections.get(), wait_sec)


def make_settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "binance_sample_ms": 100,
        "backoff_base_sec": 0.01,
        "backoff_max_sec": 0.02,
        "stale_feed_sec": 5.0,
    }
    values.update(overrides)
    return Settings(**values)


def book_payload(
    symbol: str = "BTCUSDT",
    *,
    bid: str = "100.0",
    ask: str = "101.0",
    bid_qty: str = "1.0",
    ask_qty: str = "2.0",
    update_id: int = 1,
) -> dict[str, Any]:
    return {
        "stream": f"{symbol.lower()}@bookTicker",
        "data": {
            "u": update_id,
            "s": symbol,
            "b": bid,
            "B": bid_qty,
            "a": ask,
            "A": ask_qty,
        },
    }


def trade_payload(
    symbol: str = "BTCUSDT",
    *,
    price: str = "100.5",
    qty: str = "0.25",
    is_buyer_maker: bool = False,
    trade_ms: int = 1000,
    agg_id: int = 1,
    event_ms: int = 1001,
) -> dict[str, Any]:
    return {
        "stream": f"{symbol.lower()}@aggTrade",
        "data": {
            "e": "aggTrade",
            "E": event_ms,
            "s": symbol,
            "a": agg_id,
            "p": price,
            "q": qty,
            "f": 1,
            "l": 1,
            "T": trade_ms,
            "m": is_buyer_maker,
            "M": True,
        },
    }


def kline_payload(
    symbol: str = "BTCUSDT",
    *,
    open_ms: int = 1000,
    close_ms: int = 61000,
    open: str = "100.0",
    high: str = "105.0",
    low: str = "95.0",
    close: str = "102.0",
    volume: str = "12.5",
    closed: bool = False,
    event_ms: int = 2000,
) -> dict[str, Any]:
    return {
        "stream": f"{symbol.lower()}@kline_1m",
        "data": {
            "e": "kline",
            "E": event_ms,
            "s": symbol,
            "k": {
                "t": open_ms,
                "T": close_ms,
                "s": symbol,
                "i": "1m",
                "o": open,
                "h": high,
                "l": low,
                "c": close,
                "v": volume,
                "n": 1,
                "x": closed,
            },
        },
    }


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


def test_binance_stream_url_and_parse_three_types():
    rows: list[tuple[str, dict[str, Any]]] = []
    books = []
    trades = []
    klines = []
    settings = make_settings(binance_sample_ms=0)
    feed = BinanceFeed(
        settings,
        ["btcusdt"],
        on_row=lambda table, row: rows.append((table, row)),
        on_book=books.append,
        on_trade=trades.append,
        on_kline=klines.append,
        clock=lambda: 42,
    )
    assert feed._stream_url() == (
        "wss://stream.binance.com:9443/stream?streams="
        "btcusdt@bookTicker/btcusdt@aggTrade/btcusdt@kline_1m"
    )
    feed.handle_message(json.dumps(book_payload(bid="100.0", ask="101.0")), recv_ns=111)
    feed.handle_message(json.dumps(trade_payload(qty="0.25", agg_id=7)).encode(), recv_ns=222)
    feed.handle_message(json.dumps(kline_payload(closed=False)), recv_ns=333)

    book = feed.latest_book("btcusdt")
    assert book is not None
    assert (book.symbol, book.bid, book.ask) == ("BTCUSDT", 100.0, 101.0)
    assert (book.bid_qty, book.ask_qty, book.update_id) == (1.0, 2.0, 1)
    assert book.recv_ns == 111
    assert book.event_ms is None
    assert books == [book]

    trade = feed.latest_trade("BTCUSDT")
    assert trade is not None
    assert (trade.symbol, trade.price, trade.qty) == ("BTCUSDT", 100.5, 0.25)
    assert (trade.is_buyer_maker, trade.trade_ms) == (False, 1000)
    assert (trade.agg_id, trade.event_ms, trade.recv_ns) == (7, 1001, 222)
    assert trades == [trade]

    kline = feed.current_kline("BTCUSDT")
    assert kline is not None
    assert (kline.symbol, kline.open_ms, kline.close_ms) == ("BTCUSDT", 1000, 61000)
    assert (kline.open, kline.high, kline.low, kline.close) == (100.0, 105.0, 95.0, 102.0)
    assert (kline.volume, kline.closed, kline.event_ms, kline.recv_ns) == (
        12.5,
        False,
        2000,
        333,
    )
    assert klines == [kline]

    assert [table for table, _ in rows] == ["binance_ticks", "binance_ticks"]
    assert [row["kind"] for _, row in rows] == ["book", "trade"]
    assert rows[0][1] == {
        "recv_ns": 111,
        "event_ms": None,
        "symbol": "BTCUSDT",
        "kind": "book",
        "bid": 100.0,
        "ask": 101.0,
        "bid_qty": 1.0,
        "ask_qty": 2.0,
        "update_id": 1,
    }
    assert rows[1][1]["price"] == 100.5
    assert rows[1][1]["qty"] == 0.25
    assert rows[1][1]["trade_count"] == 1
    assert rows[1][1]["is_buyer_maker"] == 0


def test_binance_book_sampling_pending_unchanged_and_original_recv_ns():
    rows: list[tuple[str, dict[str, Any]]] = []
    books = []
    feed = BinanceFeed(
        make_settings(binance_sample_ms=100),
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
        on_book=books.append,
    )
    feed.handle_message(
        json.dumps(book_payload(bid="100.0", ask="101.0", update_id=1)), recv_ns=1_000_000_000
    )
    assert rows == []
    feed.handle_message(
        json.dumps(book_payload(bid="100.5", ask="101.5", update_id=2)), recv_ns=1_050_000_000
    )
    assert rows == []
    feed.flush_due(1_099_999_999)
    assert rows == []
    feed.flush_due(1_100_000_000)
    assert len(rows) == 1
    first = rows[0][1]
    assert (first["kind"], first["bid"], first["ask"]) == ("book", 100.5, 101.5)
    assert (first["recv_ns"], first["update_id"]) == (1_050_000_000, 2)

    feed.handle_message(
        json.dumps(book_payload(bid="100.5", ask="101.5", bid_qty="9.0", update_id=3)),
        recv_ns=1_120_000_000,
    )
    assert feed.latest_book("BTCUSDT").update_id == 3
    feed.flush_due(1_250_000_000)
    assert len(rows) == 1

    feed.handle_message(
        json.dumps(book_payload(bid="99.0", ask="101.0", update_id=4)), recv_ns=1_300_000_000
    )
    feed.flush_due(1_400_000_000)
    assert len(rows) == 2
    assert rows[1][1]["bid"] == 99.0
    assert rows[1][1]["recv_ns"] == 1_300_000_000

    feed.handle_message(
        json.dumps(book_payload(bid="98.0", ask="101.0", update_id=5)), recv_ns=1_500_000_000
    )
    feed.handle_message(
        json.dumps(book_payload(bid="97.0", ask="101.0", update_id=6)), recv_ns=1_650_000_000
    )
    assert len(rows) == 3
    assert rows[2][1]["bid"] == 98.0
    assert rows[2][1]["recv_ns"] == 1_500_000_000
    assert len(books) == 6
    assert books[-1].bid == 97.0


def test_binance_trade_aggregation_per_interval():
    rows: list[tuple[str, dict[str, Any]]] = []
    trades = []
    feed = BinanceFeed(
        make_settings(binance_sample_ms=100),
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
        on_trade=trades.append,
    )
    feed.handle_message(
        json.dumps(trade_payload(price="100.0", qty="0.3", agg_id=1, trade_ms=10, event_ms=11)),
        recv_ns=2_000_000_000,
    )
    feed.handle_message(
        json.dumps(
            trade_payload(
                price="100.2",
                qty="0.2",
                is_buyer_maker=True,
                agg_id=2,
                trade_ms=20,
                event_ms=21,
            )
        ),
        recv_ns=2_020_000_000,
    )
    assert feed.latest_trade("BTCUSDT").price == 100.2
    feed.handle_message(
        json.dumps(
            trade_payload(
                price="100.5",
                qty="0.5",
                is_buyer_maker=False,
                agg_id=3,
                trade_ms=30,
                event_ms=31,
            )
        ),
        recv_ns=2_050_000_000,
    )
    assert rows == []
    feed.flush_due(2_099_999_999)
    assert rows == []
    feed.flush_due(2_100_000_000)
    assert len(rows) == 1
    row = rows[0][1]
    assert row["kind"] == "trade"
    assert row["symbol"] == "BTCUSDT"
    assert row["price"] == 100.5
    assert row["qty"] == 1.0
    assert row["trade_count"] == 3
    assert row["is_buyer_maker"] == 0
    assert row["trade_ms"] == 30
    assert row["agg_id"] == 3
    assert row["event_ms"] == 31
    assert row["recv_ns"] == 2_050_000_000

    feed.handle_message(
        json.dumps(
            trade_payload(
                price="101.0",
                qty="0.1",
                is_buyer_maker=True,
                agg_id=4,
                trade_ms=40,
                event_ms=41,
            )
        ),
        recv_ns=2_150_000_000,
    )
    feed.flush_due(2_250_000_000)
    assert len(rows) == 2
    second = rows[1][1]
    assert (second["price"], second["qty"], second["trade_count"]) == (101.0, 0.1, 1)
    assert second["is_buyer_maker"] == 1
    assert second["recv_ns"] == 2_150_000_000
    assert len(trades) == 4
    assert trades[-1].price == 101.0


def test_binance_raw_mode_with_zero_sample_ms():
    rows: list[tuple[str, dict[str, Any]]] = []
    feed = BinanceFeed(
        make_settings(binance_sample_ms=0),
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
    )
    feed.handle_message(json.dumps(book_payload(bid="100.0", ask="101.0", update_id=1)), recv_ns=10)
    feed.handle_message(json.dumps(book_payload(bid="100.0", ask="101.0", update_id=2)), recv_ns=20)
    feed.handle_message(json.dumps(trade_payload(price="100.5", qty="0.4", agg_id=1)), recv_ns=30)
    feed.handle_message(json.dumps(trade_payload(price="100.6", qty="0.6", agg_id=2)), recv_ns=40)
    assert [row["kind"] for _, row in rows] == ["book", "book", "trade", "trade"]
    assert [row["recv_ns"] for _, row in rows] == [10, 20, 30, 40]
    assert [row["update_id"] for _, row in rows[:2]] == [1, 2]
    assert [row["qty"] for _, row in rows[2:]] == [0.4, 0.6]
    assert [row["trade_count"] for _, row in rows[2:]] == [1, 1]


def test_binance_kline_only_closed_emits_rows_and_history():
    rows: list[tuple[str, dict[str, Any]]] = []
    klines = []
    feed = BinanceFeed(
        make_settings(binance_sample_ms=100),
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
        on_kline=klines.append,
    )
    feed.handle_message(
        json.dumps(kline_payload(open_ms=1000, close_ms=61000, closed=False, event_ms=500)),
        recv_ns=555,
    )
    assert feed.current_kline("BTCUSDT").closed is False
    assert feed.closed_klines("BTCUSDT") == ()
    assert rows == []
    assert len(klines) == 1

    feed.handle_message(
        json.dumps(
            kline_payload(
                open_ms=1000,
                close_ms=61000,
                open="100.0",
                high="110.0",
                low="95.0",
                close="108.0",
                volume="25.0",
                closed=True,
                event_ms=61005,
            )
        ),
        recv_ns=61010,
    )
    assert feed.current_kline("BTCUSDT") is None
    assert len(rows) == 1
    table, row = rows[0]
    assert table == "binance_ticks"
    assert row == {
        "recv_ns": 61010,
        "event_ms": 61005,
        "symbol": "BTCUSDT",
        "kind": "kline",
        "kline_open_ms": 1000,
        "kline_open": 100.0,
        "kline_high": 110.0,
        "kline_low": 95.0,
        "kline_close": 108.0,
        "kline_volume": 25.0,
        "kline_closed": 1,
    }
    closed = feed.closed_klines("BTCUSDT")
    assert len(closed) == 1
    assert closed[0].open_ms == 1000
    assert closed[0].closed is True

    feed.handle_message(
        json.dumps(kline_payload(open_ms=61000, close_ms=121000, closed=True, event_ms=121005)),
        recv_ns=121010,
    )
    assert [kline.open_ms for kline in feed.closed_klines("BTCUSDT")] == [1000, 61000]
    assert len(rows) == 2
    assert len(klines) == 3


def test_binance_malformed_messages_do_not_crash_or_emit(caplog):
    rows: list[tuple[str, dict[str, Any]]] = []
    feed = BinanceFeed(
        make_settings(binance_sample_ms=100),
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
    )
    bad_messages: list[str | bytes] = [
        "not json",
        b"\xff\xfe",
        json.dumps([]),
        json.dumps(book_payload(bid="oops")),
        json.dumps({"stream": "btcusdt@aggTrade", "data": {"e": "aggTrade", "s": "BTCUSDT"}}),
        json.dumps(
            {
                "stream": "btcusdt@kline_1m",
                "data": {"e": "kline", "E": 1, "s": "BTCUSDT", "k": "bad"},
            }
        ),
        json.dumps(book_payload(symbol="ETHUSDT")),
        json.dumps({"stream": "btcusdt@markPrice", "data": {"e": "markPrice", "s": "BTCUSDT"}}),
    ]
    with caplog.at_level(logging.WARNING, logger="polymarket_mm.recorder.binance"):
        for message in bad_messages:
            feed.handle_message(message, recv_ns=1)
        feed.handle_message(
            json.dumps(book_payload(bid="100.0", ask="101.0", update_id=9)), recv_ns=2
        )
        feed.flush_due(200_000_000)
    assert len(rows) == 1
    assert feed.latest_book("BTCUSDT").update_id == 9
    assert feed.latest_trade("BTCUSDT") is None
    assert feed.current_kline("BTCUSDT") is None
    assert any(record.getMessage() == "binance_malformed_message" for record in caplog.records)


async def test_binance_backfill_klines(caplog):
    rows: list[tuple[str, dict[str, Any]]] = []
    requests: list[httpx.Request] = []
    feed = BinanceFeed(
        make_settings(binance_sample_ms=0),
        ["BTCUSDT", "ETHUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
        clock=lambda: 1_700_000_000_000_000_000,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.path == "/api/v3/klines"
        assert request.url.params["interval"] == "1m"
        symbol = request.url.params["symbol"]
        if symbol == "BTCUSDT":
            assert request.url.params["limit"] == "2"
            return httpx.Response(
                200,
                json=[
                    [
                        1000,
                        "100.0",
                        "110.0",
                        "90.0",
                        "105.0",
                        "12.5",
                        60999,
                        "0",
                        1,
                        "0",
                        "0",
                        "0",
                    ],
                    [
                        60000,
                        "105.0",
                        "115.0",
                        "100.0",
                        "112.0",
                        "20.0",
                        119999,
                        "0",
                        1,
                        "0",
                        "0",
                        "0",
                    ],
                ],
            )
        if symbol == "ETHUSDT":
            return httpx.Response(500, text="boom")
        return httpx.Response(404)

    with caplog.at_level(logging.WARNING, logger="polymarket_mm.recorder.binance"):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await feed.backfill_klines(http, limit=2)

    assert [request.url.params["symbol"] for request in requests] == ["BTCUSDT", "ETHUSDT"]
    assert len(rows) == 2
    first_table, first_row = rows[0]
    assert first_table == "binance_ticks"
    assert first_row == {
        "recv_ns": 1_700_000_000_000_000_000,
        "event_ms": 60999,
        "symbol": "BTCUSDT",
        "kind": "kline",
        "kline_open_ms": 1000,
        "kline_open": 100.0,
        "kline_high": 110.0,
        "kline_low": 90.0,
        "kline_close": 105.0,
        "kline_volume": 12.5,
        "kline_closed": 1,
    }
    assert rows[1][1]["kline_open_ms"] == 60000
    btc = feed.closed_klines("BTCUSDT")
    assert [kline.open_ms for kline in btc] == [1000, 60000]
    assert btc[0].close == 105.0
    assert btc[0].close_ms == 60999
    assert btc[0].event_ms == 60999
    assert btc[0].closed is True
    assert feed.closed_klines("ETHUSDT") == ()
    assert any(record.getMessage() == "binance_backfill_failed" for record in caplog.records)


async def test_binance_backfill_discards_forming_candle():
    rows: list[tuple[str, dict[str, Any]]] = []
    now_ms = 179_999
    now_ns = now_ms * 1_000_000
    feed = BinanceFeed(
        make_settings(binance_sample_ms=0),
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
        clock=lambda: now_ns,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["symbol"] == "BTCUSDT"
        return httpx.Response(
            200,
            json=[
                [
                    60000,
                    "100.0",
                    "110.0",
                    "90.0",
                    "105.0",
                    "12.5",
                    119999,
                    "0",
                    1,
                    "0",
                    "0",
                    "0",
                ],
                [
                    120000,
                    "105.0",
                    "115.0",
                    "100.0",
                    "112.0",
                    "20.0",
                    179999,
                    "0",
                    1,
                    "0",
                    "0",
                    "0",
                ],
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        await feed.backfill_klines(http, limit=2)

    assert len(rows) == 1
    assert rows[0][1]["kline_open_ms"] == 60000
    assert rows[0][1]["kline_closed"] == 1
    assert rows[0][1]["recv_ns"] == now_ns
    assert rows[0][1]["event_ms"] == 119999
    closed = feed.closed_klines("BTCUSDT")
    assert [kline.open_ms for kline in closed] == [60000]
    assert feed.current_kline("BTCUSDT") is None


async def test_binance_ws_kline_repeating_backfill_open_ms_does_not_emit_twice():
    rows: list[tuple[str, dict[str, Any]]] = []
    now_ns = 200_000 * 1_000_000
    feed = BinanceFeed(
        make_settings(binance_sample_ms=0),
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
        clock=lambda: now_ns,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                [
                    60000,
                    "100.0",
                    "110.0",
                    "90.0",
                    "105.0",
                    "12.5",
                    119999,
                    "0",
                    1,
                    "0",
                    "0",
                    "0",
                ]
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        await feed.backfill_klines(http, limit=1)
        await feed.backfill_klines(http, limit=1)
    assert len(rows) == 1

    feed.handle_message(
        json.dumps(
            kline_payload(
                open_ms=60000,
                close_ms=119999,
                open="100.0",
                high="110.0",
                low="90.0",
                close="105.0",
                volume="12.5",
                closed=True,
                event_ms=120000,
            )
        ),
        recv_ns=now_ns + 1,
    )
    assert len(rows) == 1
    assert [kline.open_ms for kline in feed.closed_klines("BTCUSDT")] == [60000]

    feed.handle_message(
        json.dumps(
            kline_payload(
                open_ms=120000,
                close_ms=179999,
                closed=True,
                event_ms=180000,
            )
        ),
        recv_ns=now_ns + 2,
    )
    assert len(rows) == 2
    assert [row["kline_open_ms"] for _, row in rows] == [60000, 120000]
    assert [kline.open_ms for kline in feed.closed_klines("BTCUSDT")] == [60000, 120000]


async def test_binance_run_flushes_samples_and_reconnects_on_close_and_stale(caplog):
    server = FakeServer()
    await server.start()
    settings = make_settings(
        binance_ws_url=server.url,
        binance_sample_ms=100,
        backoff_base_sec=0.01,
        backoff_max_sec=0.02,
        stale_feed_sec=0.2,
    )
    rows: list[tuple[str, dict[str, Any]]] = []
    books = []
    feed = BinanceFeed(
        settings,
        ["BTCUSDT"],
        on_row=lambda table, row: rows.append((table, row)),
        on_book=books.append,
    )
    stop = asyncio.Event()
    with caplog.at_level(logging.INFO, logger="polymarket_mm.recorder.binance"):
        task = asyncio.create_task(feed.run(stop))
        try:
            ws1 = await server.next_connection()
            await ws1.send(json.dumps(book_payload(bid="100.0", ask="101.0", update_id=1)))
            await wait_until(lambda: len(rows) == 1)
            assert rows[0][1]["kind"] == "book"
            assert rows[0][1]["update_id"] == 1
            assert feed.latest_book("BTCUSDT").update_id == 1
            assert books

            await ws1.close()
            ws2 = await server.next_connection()
            assert ws2 is not None
            await wait_until(
                lambda: any(
                    record.getMessage() == "binance_disconnected"
                    and getattr(record, "reason", "").startswith("closed:")
                    for record in caplog.records
                )
            )
            await server.next_connection()
            await wait_until(
                lambda: any(
                    record.getMessage() == "binance_disconnected"
                    and getattr(record, "reason", "") == "stale"
                    for record in caplog.records
                )
            )
            await stop_feed(task, stop)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await server.stop()
    connected = [record for record in caplog.records if record.getMessage() == "binance_connected"]
    disconnected = [
        record for record in caplog.records if record.getMessage() == "binance_disconnected"
    ]
    assert len(connected) >= 3
    assert len(disconnected) >= 3
