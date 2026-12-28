import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from polymarket_mm.config import Settings
from polymarket_mm.oracle.types import ASSETS
from polymarket_mm.recorder.deribit import (
    DeribitPoller,
    OptionQuote,
    parse_instrument_name,
    select_quotes,
)

DAY_MS = 86_400_000


def make_settings(**overrides) -> Settings:
    values = {"_env_file": None, "deribit_url": "https://deribit.test/api/v2"}
    values.update(overrides)
    return Settings(**values)


def utc_ms(year: int, month: int, day: int, hour: int = 8) -> int:
    return int(datetime(year, month, day, hour, tzinfo=UTC).timestamp() * 1000)


def make_quote(
    *,
    expiry_ts_ms: int,
    strike: float,
    underlying: float = 100_000.0,
    option_type: str = "C",
    mark_iv: float = 50.0,
    name: str | None = None,
) -> OptionQuote:
    return OptionQuote(
        asset="btc",
        instrument_name=name or f"BTC-26MAR27-{strike:.0f}-{option_type}",
        expiry_ts_ms=expiry_ts_ms,
        strike=strike,
        option_type=option_type,
        mark_iv=mark_iv,
        underlying_price=underlying,
        mark_price=0.01,
        bid_price=0.009,
        ask_price=0.011,
        open_interest=10.0,
    )


def test_parse_instrument_name_variants_and_garbage():
    assert parse_instrument_name("BTC-26MAR27-82000-C", "BTC") == (
        utc_ms(2027, 3, 26),
        82000.0,
        "C",
    )
    assert parse_instrument_name("SOL_USDC-8JAN27-150-P", "SOL_USDC") == (
        utc_ms(2027, 1, 8),
        150.0,
        "P",
    )
    assert parse_instrument_name("SOL_USDC-24DEC26-1d5-C", "SOL_USDC") == (
        utc_ms(2026, 12, 24),
        1.5,
        "C",
    )
    expiry_ms, _, _ = parse_instrument_name("BTC-26MAR27-82000-C", "BTC")
    expiry = datetime.fromtimestamp(expiry_ms / 1000, tz=UTC)
    assert (expiry.year, expiry.month, expiry.day, expiry.hour, expiry.minute) == (
        2027,
        3,
        26,
        8,
        0,
    )

    invalid = [
        ("BTC-26MAR27-82000-X", "BTC"),
        ("BTC-26MAR27-82000", "BTC"),
        ("BTC-26MAR27-82000-C-extra", "BTC"),
        ("BTC-30FEB27-82000-C", "BTC"),
        ("BTC-32DEC26-82000-C", "BTC"),
        ("BTC-26ABC27-82000-C", "BTC"),
        ("BTC-26MAR27-abc-C", "BTC"),
        ("BTC-26MAR27-1d5d5-C", "BTC"),
        ("ETH-26MAR27-82000-C", "BTC"),
        ("BTC_USDC-26MAR27-82000-C", "BTC"),
        ("garbage", "BTC"),
        ("", "BTC"),
    ]
    for name, prefix in invalid:
        assert parse_instrument_name(name, prefix) is None


def test_select_quotes_filters_expired_iv_and_underlying():
    now = 1_800_000_000_000
    expiry = now + 10 * DAY_MS
    valid = make_quote(expiry_ts_ms=expiry, strike=100_000)
    quotes = [
        make_quote(expiry_ts_ms=now - 1, strike=100_000),
        make_quote(expiry_ts_ms=now, strike=100_000),
        make_quote(expiry_ts_ms=expiry, strike=100_000, mark_iv=0.0),
        make_quote(expiry_ts_ms=expiry, strike=100_000, underlying=0.0),
        valid,
    ]
    assert select_quotes(quotes, now_ms=now, horizon_ms=30 * DAY_MS) == [valid]


def test_select_quotes_horizon_keeps_until_first_expiry_past_target():
    now = 1_800_000_000_000
    e10 = now + 10 * DAY_MS
    e40 = now + 40 * DAY_MS
    e80 = now + 80 * DAY_MS
    q10 = make_quote(expiry_ts_ms=e10, strike=100_000, name="BTC-e10-100000-C")
    q40 = make_quote(expiry_ts_ms=e40, strike=100_000, name="BTC-e40-100000-C")
    q80 = make_quote(expiry_ts_ms=e80, strike=100_000, name="BTC-e80-100000-C")
    selected = select_quotes([q10, q40, q80], now_ms=now, horizon_ms=30 * DAY_MS)
    assert selected == [q10, q40]

    fallback = select_quotes([q10, q40], now_ms=now, horizon_ms=90 * DAY_MS)
    assert fallback == [q10, q40]


def test_select_quotes_moneyness_and_otm_side_with_fallback():
    now = 1_800_000_000_000
    expiry = now + 10 * DAY_MS
    underlying = 100_000.0
    q70_put = make_quote(
        expiry_ts_ms=expiry,
        strike=70_000,
        underlying=underlying,
        option_type="P",
        name="BTC-70000-P",
    )
    q75_put = make_quote(
        expiry_ts_ms=expiry,
        strike=75_000,
        underlying=underlying,
        option_type="P",
        name="BTC-75000-P",
    )
    q130_call = make_quote(
        expiry_ts_ms=expiry,
        strike=130_000,
        underlying=underlying,
        option_type="C",
        name="BTC-130000-C",
    )
    q150_call = make_quote(
        expiry_ts_ms=expiry,
        strike=150_000,
        underlying=underlying,
        option_type="C",
        name="BTC-150000-C",
    )
    selected = select_quotes(
        [q70_put, q75_put, q130_call, q150_call],
        now_ms=now,
        horizon_ms=30 * DAY_MS,
        max_log_moneyness=0.35,
    )
    assert selected == [q75_put, q130_call]

    q90_call = make_quote(
        expiry_ts_ms=expiry,
        strike=90_000,
        underlying=underlying,
        option_type="C",
        name="BTC-90000-C",
    )
    q90_put = make_quote(
        expiry_ts_ms=expiry,
        strike=90_000,
        underlying=underlying,
        option_type="P",
        name="BTC-90000-P",
    )
    q110_call = make_quote(
        expiry_ts_ms=expiry,
        strike=110_000,
        underlying=underlying,
        option_type="C",
        name="BTC-110000-C",
    )
    q110_put = make_quote(
        expiry_ts_ms=expiry,
        strike=110_000,
        underlying=underlying,
        option_type="P",
        name="BTC-110000-P",
    )
    q95_call_only = make_quote(
        expiry_ts_ms=expiry,
        strike=95_000,
        underlying=underlying,
        option_type="C",
        name="BTC-95000-C",
    )
    q105_put_only = make_quote(
        expiry_ts_ms=expiry,
        strike=105_000,
        underlying=underlying,
        option_type="P",
        name="BTC-105000-P",
    )
    q100_call = make_quote(
        expiry_ts_ms=expiry,
        strike=100_000,
        underlying=underlying,
        option_type="C",
        name="BTC-100000-C",
    )
    q100_put = make_quote(
        expiry_ts_ms=expiry,
        strike=100_000,
        underlying=underlying,
        option_type="P",
        name="BTC-100000-P",
    )
    selected = select_quotes(
        [
            q90_call,
            q90_put,
            q110_call,
            q110_put,
            q95_call_only,
            q105_put_only,
            q100_call,
            q100_put,
        ],
        now_ms=now,
        horizon_ms=30 * DAY_MS,
    )
    assert [quote.instrument_name for quote in selected] == [
        "BTC-90000-P",
        "BTC-110000-C",
        "BTC-95000-C",
        "BTC-105000-P",
        "BTC-100000-C",
    ]


async def test_deribit_poller_rows_prefix_filter_error_isolation_and_latest(caplog):
    requests: list[tuple[str, str]] = []
    btc_items: list[dict[str, Any]] = [
        {
            "instrument_name": "BTC-26MAR99-90000-P",
            "mark_iv": 55.0,
            "underlying_price": 100_000.0,
            "mark_price": 0.01,
            "bid_price": 0.009,
            "ask_price": 0.011,
            "open_interest": 100.0,
        },
        {
            "instrument_name": "BTC-26MAR99-90000-C",
            "mark_iv": 56.0,
            "underlying_price": 100_000.0,
            "mark_price": 0.02,
            "bid_price": 0.019,
            "ask_price": 0.021,
            "open_interest": 200.0,
        },
        {
            "instrument_name": "BTC-26MAR99-100000-C",
            "mark_iv": 60.0,
            "underlying_price": 100_000.0,
            "mark_price": 0.03,
            "bid_price": 0.029,
            "ask_price": 0.031,
            "open_interest": 300.0,
        },
        {
            "instrument_name": "BTC-26MAR99-100000-P",
            "mark_iv": 61.0,
            "underlying_price": 100_000.0,
            "mark_price": 0.04,
            "bid_price": 0.039,
            "ask_price": 0.041,
            "open_interest": 400.0,
        },
        {"instrument_name": "BTC-bad", "mark_iv": 50.0, "underlying_price": 100_000.0},
    ]
    usdc_items: list[dict[str, Any]] = [
        {
            "instrument_name": "BTC_USDC-26MAR99-100000-C",
            "mark_iv": 50.0,
            "underlying_price": 100_000.0,
            "mark_price": 0.01,
            "bid_price": 0.009,
            "ask_price": 0.011,
            "open_interest": 1.0,
        },
        {
            "instrument_name": "XRP_USDC-26MAR99-2-C",
            "mark_iv": 50.0,
            "underlying_price": 2.0,
            "mark_price": 0.01,
            "bid_price": 0.009,
            "ask_price": 0.011,
            "open_interest": 1.0,
        },
        {
            "instrument_name": "SOL_USDC-8JAN99-150-C",
            "mark_iv": 80.0,
            "underlying_price": 150.0,
            "mark_price": 22.0,
            "bid_price": 21.5,
            "ask_price": 22.5,
            "open_interest": 10.0,
        },
        {
            "instrument_name": "SOL_USDC-8JAN99-150-P",
            "mark_iv": 81.0,
            "underlying_price": 150.0,
            "mark_price": 20.0,
            "bid_price": 19.5,
            "ask_price": 20.5,
            "open_interest": 11.0,
        },
        {
            "instrument_name": "SOL_USDC-8JAN99-120-P",
            "mark_iv": 70.0,
            "underlying_price": 150.0,
            "mark_price": 5.0,
            "bid_price": 4.5,
            "ask_price": 5.5,
            "open_interest": 12.0,
        },
        {
            "instrument_name": "SOL_USDC-8JAN99-120-C",
            "mark_iv": 71.0,
            "underlying_price": 150.0,
            "mark_price": 60.0,
            "bid_price": 59.5,
            "ask_price": 60.5,
            "open_interest": 13.0,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v2/public/get_book_summary_by_currency":
            currency = request.url.params["currency"]
            assert request.url.params["kind"] == "option"
            requests.append(("book", currency))
            if currency == "BTC":
                return httpx.Response(200, json={"result": btc_items})
            if currency == "ETH":
                return httpx.Response(500, json={"error": {"message": "boom"}})
            if currency == "USDC":
                return httpx.Response(200, json={"result": usdc_items})
        if path == "/api/v2/public/get_index_price":
            index_name = request.url.params["index_name"]
            requests.append(("index", index_name))
            if index_name == "btc_usd":
                return httpx.Response(200, json={"result": {"index_price": 100_500.0}})
            if index_name == "sol_usdc":
                return httpx.Response(200, json={"result": {"index_price": 150.25}})
        return httpx.Response(404)

    rows: list[tuple[str, dict[str, Any]]] = []
    settings = make_settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        poller = DeribitPoller(
            settings,
            [ASSETS["btc"], ASSETS["eth"], ASSETS["sol"]],
            horizon_days=3650,
            on_row=lambda table, row: rows.append((table, row)),
            http=http,
        )
        with caplog.at_level(logging.WARNING, logger="polymarket_mm.recorder.deribit"):
            await poller.poll_once()
        latest_btc = poller.latest("btc")
        latest_eth = poller.latest("eth")
        latest_sol = poller.latest("sol")
        latest_btc_upper = poller.latest("BTC")

    assert requests == [
        ("book", "BTC"),
        ("index", "btc_usd"),
        ("book", "ETH"),
        ("book", "USDC"),
        ("index", "sol_usdc"),
    ]
    assert len(rows) == 4
    assert all(table == "deribit_iv" for table, _ in rows)
    assert [row["asset"] for _, row in rows] == ["btc", "btc", "sol", "sol"]
    assert [row["instrument_name"] for _, row in rows] == [
        "BTC-26MAR99-90000-P",
        "BTC-26MAR99-100000-C",
        "SOL_USDC-8JAN99-150-C",
        "SOL_USDC-8JAN99-120-P",
    ]
    expected_keys = {
        "recv_ns",
        "ts_ms",
        "asset",
        "instrument_name",
        "expiry_ts_ms",
        "strike",
        "option_type",
        "mark_iv",
        "underlying_price",
        "index_price",
        "mark_price",
        "bid_price",
        "ask_price",
        "open_interest",
    }
    for _, row in rows:
        assert set(row) == expected_keys
        assert row["recv_ns"] > 0
        assert row["mark_iv"] > 0
    first = rows[0][1]
    assert first["asset"] == "btc"
    assert first["expiry_ts_ms"] == utc_ms(2099, 3, 26)
    assert first["strike"] == 90_000.0
    assert first["option_type"] == "P"
    assert first["mark_iv"] == 55.0
    assert first["underlying_price"] == 100_000.0
    assert first["index_price"] == 100_500.0
    assert first["mark_price"] == 0.01
    assert first["bid_price"] == 0.009
    assert first["ask_price"] == 0.011
    assert first["open_interest"] == 100.0
    assert first["ts_ms"] == rows[1][1]["ts_ms"] == rows[2][1]["ts_ms"]
    assert rows[2][1]["index_price"] == 150.25
    assert rows[2][1]["asset"] == "sol"

    assert latest_btc is not None
    assert latest_btc[0] == first["ts_ms"]
    assert latest_btc[1] == 100_500.0
    assert [quote.instrument_name for quote in latest_btc[2]] == [
        "BTC-26MAR99-90000-P",
        "BTC-26MAR99-100000-C",
    ]
    assert latest_eth is None
    assert latest_btc_upper == latest_btc
    assert latest_sol is not None
    assert latest_sol[1] == 150.25
    assert [quote.instrument_name for quote in latest_sol[2]] == [
        "SOL_USDC-8JAN99-150-C",
        "SOL_USDC-8JAN99-120-P",
    ]
    failed = [record for record in caplog.records if record.getMessage() == "deribit_poll_failed"]
    assert len(failed) == 1
    assert getattr(failed[0], "asset", None) == "eth"


async def test_deribit_poller_run_polls_until_stopped():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/public/get_book_summary_by_currency":
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "instrument_name": "BTC-26MAR99-100000-C",
                            "mark_iv": 60.0,
                            "underlying_price": 100_000.0,
                            "mark_price": 0.03,
                            "bid_price": 0.029,
                            "ask_price": 0.031,
                            "open_interest": 300.0,
                        }
                    ]
                },
            )
        if request.url.path == "/api/v2/public/get_index_price":
            return httpx.Response(200, json={"result": {"index_price": 100_500.0}})
        return httpx.Response(404)

    rows: list[tuple[str, dict[str, Any]]] = []
    settings = make_settings(deribit_poll_sec=0.05)
    stop = asyncio.Event()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        poller = DeribitPoller(
            settings,
            [ASSETS["btc"]],
            horizon_days=3650,
            on_row=lambda table, row: rows.append((table, row)),
            http=http,
        )
        task = asyncio.create_task(poller.run(stop))
        try:
            deadline = time.monotonic() + 2.0
            while poller.latest("btc") is None:
                if time.monotonic() >= deadline:
                    raise AssertionError("condition not met in time")
                await asyncio.sleep(0.01)
            stop.set()
            await asyncio.wait_for(task, 2.0)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    assert poller.latest("btc") is not None
    assert len(rows) >= 1
    assert rows[0][0] == "deribit_iv"
    assert rows[0][1]["instrument_name"] == "BTC-26MAR99-100000-C"
