import logging
from datetime import UTC, date, datetime

import httpx
import pytest

from polymarket_mm import client as client_module
from polymarket_mm.client import PolymarketClient
from polymarket_mm.config import Settings
from polymarket_mm.oracle.types import ASSETS, NO_FEE, FeeSchedule
from polymarket_mm.scanner.crypto import (
    build_crypto_market,
    discover_crypto_markets,
    expiry_ms,
    fetch_resolutions,
    parse_event_slug,
    parse_fee_schedule,
    parse_resolution,
    parse_strike,
    within_strike_band,
)

WINTER_EXPIRY_MS = 1798131600000  # 2026-12-24 17:00 UTC
SUMMER_EXPIRY_MS = 1782921600000  # 2026-07-01 16:00 UTC
SPRING_DST_EXPIRY_MS = 1772985600000  # 2026-03-08 16:00 UTC
FALL_DST_EXPIRY_MS = 1793552400000  # 2026-11-01 17:00 UTC


def make_settings(**overrides) -> Settings:
    values = {"http_max_retries": 0}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_gamma_market(condition_id: str = "0xabc", **overrides) -> dict:
    market = {
        "conditionId": condition_id,
        "slug": "bitcoin-above-32k-on-december-24-2026",
        "question": "Will the price of Bitcoin be above $32,000 on December 24?",
        "groupItemTitle": "32,000",
        "clobTokenIds": '["gamma-yes", "gamma-no"]',
        "outcomes": '["Yes", "No"]',
        "negRisk": False,
        "orderPriceMinTickSize": 0.001,
        "orderMinSize": 5,
        "rewardsMinSize": 50,
        "rewardsMaxSpread": 4.5,
        "clobRewards": [{"rewardsDailyRate": 10.5}, {"rewardsDailyRate": 2.5}],
        "active": True,
        "closed": False,
        "acceptingOrders": True,
        "enableOrderBook": True,
        "endDate": "2026-12-24T17:00:00Z",
        "outcomePrices": '["0.5", "0.5"]',
        "feesEnabled": True,
    }
    market.update(overrides)
    return market


def make_event(
    slug: str = "bitcoin-above-on-december-24-2026",
    markets: list[dict] | None = None,
    **overrides,
) -> dict:
    event = {
        "slug": slug,
        "negRisk": False,
        "endDate": "2026-12-24T17:00:00Z",
        "markets": list(markets or []),
    }
    event.update(overrides)
    return event


def make_clob_market(
    yes_token: str = "yes-token",
    no_token: str = "no-token",
    tokens: list[dict] | None = None,
) -> dict:
    return {
        "r": {"mi": 50, "ma": 4.5, "moas": 30},
        "t": tokens
        if tokens is not None
        else [{"t": yes_token, "o": "Yes"}, {"t": no_token, "o": "No"}],
        "c": "0x01e2",
        "mos": 5,
        "mts": 0.001,
        "mbf": 1000,
        "tbf": 1000,
        "ao": True,
        "cbos": True,
        "aot": "2026-12-16T17:00:16Z",
        "ibce": True,
        "fd": {"r": 0.01, "e": 1, "to": True},
        "v": "v2",
    }


@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        ("bitcoin-above-on-december-24-2026", ("btc", date(2026, 12, 24))),
        ("ethereum-above-on-july-1-2026", ("eth", date(2026, 7, 1))),
        ("solana-above-on-january-5-2027", ("sol", date(2027, 1, 5))),
    ],
)
def test_parse_event_slug_accepts_three_assets(slug, expected):
    assert parse_event_slug(slug) == expected


@pytest.mark.parametrize(
    "slug",
    [
        "btc-updown-5m-1766162100",
        "bitcoin-price-on-december-24-2026",
        "what-price-will-bitcoin-hit-in-december-2026",
        "bitcoin-above-on-smarch-1-2026",
        "bitcoin-above-on-february-30-2026",
        "bitcoin-above-on-december-24-2026-extra",
        "dogecoin-above-on-december-24-2026",
    ],
)
def test_parse_event_slug_rejects_other_shapes(slug):
    assert parse_event_slug(slug) is None


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 24), WINTER_EXPIRY_MS),
        (date(2026, 7, 1), SUMMER_EXPIRY_MS),
        (date(2026, 3, 8), SPRING_DST_EXPIRY_MS),
        (date(2026, 11, 1), FALL_DST_EXPIRY_MS),
    ],
)
def test_expiry_ms_uses_noon_new_york(day, expected):
    assert expiry_ms(day) == expected


@pytest.mark.parametrize(
    ("title", "question", "slug", "expected"),
    [
        ("32,000", None, None, 32000.0),
        ("$32,000", None, None, 32000.0),
        ("58.5", None, None, 58.5),
        ("1,850", None, None, 1850.0),
        (None, "Will the price of Bitcoin be above $32,000 on December 23?", None, 32000.0),
        (None, "Will the price of Ethereum be above $58.50 on December 23?", None, 58.5),
        (None, None, "bitcoin-above-32k-on-december-23-2026", 32000.0),
        (None, None, "solana-above-58pt5-on-december-23-2026", 58.5),
        (None, None, "bitcoin-above-1850-on-december-23-2026", 1850.0),
    ],
)
def test_parse_strike_sources(title, question, slug, expected):
    assert parse_strike(title, question, slug) == pytest.approx(expected)


def test_parse_strike_prefers_title_then_question_then_slug():
    assert parse_strike("32,000", "above $99,000", "bitcoin-above-1k-on-x") == 32000.0
    assert parse_strike("n/a", "above $58.50", "bitcoin-above-1k-on-x") == 58.5
    assert parse_strike("n/a", "no price", "solana-above-58pt5-on-x") == 58.5


@pytest.mark.parametrize(
    ("title", "question", "slug"),
    [
        (None, None, None),
        ("N/A", "no price here", "not-a-market"),
        ("", "", ""),
        ("0", "$0", "bitcoin-above-0-on-december-23-2026"),
        ("-5", "above $-5", "bitcoin-above--5-on-december-23-2026"),
        ("32k", "no price", "bitcoin-above-k-on-december-23-2026"),
    ],
)
def test_parse_strike_rejects_garbage(title, question, slug):
    assert parse_strike(title, question, slug) is None


def test_parse_fee_schedule_reads_real_payload():
    assert parse_fee_schedule(make_clob_market()) == FeeSchedule(0.01, 1.0, True)


def test_parse_fee_schedule_missing_or_none_is_no_fee():
    assert parse_fee_schedule({}) == NO_FEE
    assert parse_fee_schedule({"fd": None}) == NO_FEE


@pytest.mark.parametrize(
    "fd",
    [
        {"bad": 1},
        {"r": "x"},
        {"r": True},
        {"r": -0.1},
        {"r": 0.01, "e": "x"},
        {"r": 0.01, "to": "yes"},
        [],
        "x",
    ],
)
def test_parse_fee_schedule_malformed_is_no_fee(fd):
    assert parse_fee_schedule({"fd": fd}) == NO_FEE


def test_parse_fee_schedule_partial_defaults():
    assert parse_fee_schedule({"fd": {"r": 0.02}}) == FeeSchedule(0.02, 1.0, True)
    assert parse_fee_schedule({"fd": {"r": 0.02, "e": 1.5}}) == FeeSchedule(0.02, 1.5, True)
    assert parse_fee_schedule({"fd": {"r": 0.02, "to": False}}) == FeeSchedule(0.02, 1.0, False)


def test_build_crypto_market_from_real_payload_shapes():
    gamma_market = make_gamma_market()
    event = make_event(markets=[gamma_market])
    clob_market = make_clob_market()

    market = build_crypto_market("btc", event, gamma_market, clob_market)

    assert market is not None
    assert market.condition_id == "0xabc"
    assert market.asset == "btc"
    assert market.kind == "above"
    assert market.strike == 32000.0
    assert market.expiry_ts_ms == WINTER_EXPIRY_MS
    assert market.event_slug == "bitcoin-above-on-december-24-2026"
    assert market.slug == gamma_market["slug"]
    assert market.question == gamma_market["question"]
    assert (market.yes_token, market.no_token) == ("yes-token", "no-token")
    assert market.tick_size == 0.001
    assert market.min_order_size == 5.0
    assert market.fee == FeeSchedule(0.01, 1.0, True)
    assert market.reward_daily_usd == pytest.approx(13.0)
    assert market.rewards_min_size == 50.0
    assert market.rewards_max_spread == pytest.approx(0.045)


@pytest.mark.parametrize("where", ["event", "market"])
def test_build_crypto_market_rejects_neg_risk(where):
    gamma_market = make_gamma_market()
    event = make_event(markets=[gamma_market])
    if where == "event":
        event["negRisk"] = True
    else:
        gamma_market["negRisk"] = True

    assert build_crypto_market("btc", event, gamma_market, make_clob_market()) is None


def test_build_crypto_market_maps_reversed_token_list():
    gamma_market = make_gamma_market()
    event = make_event(markets=[gamma_market])
    clob_market = make_clob_market(
        tokens=[{"t": "token-no", "o": "NO"}, {"t": "token-yes", "o": "yes"}]
    )

    market = build_crypto_market("btc", event, gamma_market, clob_market)

    assert market is not None
    assert (market.yes_token, market.no_token) == ("token-yes", "token-no")


@pytest.mark.parametrize(
    "overrides",
    [
        {"closed": True},
        {"active": False},
        {"acceptingOrders": False},
        {"enableOrderBook": False},
    ],
)
def test_build_crypto_market_rejects_inactive_markets(overrides):
    gamma_market = make_gamma_market(**overrides)
    event = make_event(markets=[gamma_market])

    assert build_crypto_market("btc", event, gamma_market, make_clob_market()) is None


def test_build_crypto_market_keeps_et_expiry_when_end_date_differs(caplog):
    gamma_market = make_gamma_market(endDate="2026-12-23T17:00:00Z")
    event = make_event(markets=[gamma_market])

    with caplog.at_level(logging.WARNING, logger="polymarket_mm.scanner.crypto"):
        market = build_crypto_market("btc", event, gamma_market, make_clob_market())

    assert market is not None
    assert market.expiry_ts_ms == WINTER_EXPIRY_MS
    assert any("crypto_market_end_date_mismatch" in rec.getMessage() for rec in caplog.records)


def test_build_crypto_market_uses_gamma_fallbacks_when_clob_fields_missing():
    gamma_market = make_gamma_market(clobRewards=None)
    event = make_event(markets=[gamma_market])
    clob_market = make_clob_market()
    for key in ("mts", "mos", "r", "fd"):
        clob_market.pop(key)

    market = build_crypto_market("btc", event, gamma_market, clob_market)

    assert market is not None
    assert market.tick_size == 0.001
    assert market.min_order_size == 5.0
    assert market.rewards_min_size == 50.0
    assert market.rewards_max_spread == pytest.approx(0.045)
    assert market.reward_daily_usd == 0.0
    assert market.fee == NO_FEE


def test_build_crypto_market_rejects_missing_tokens_and_bad_strike():
    gamma_market = make_gamma_market()
    event = make_event(markets=[gamma_market])
    clob_market = make_clob_market(tokens=[{"t": "only-yes", "o": "Yes"}])

    assert build_crypto_market("btc", event, gamma_market, clob_market) is None

    bad_strike = make_gamma_market(groupItemTitle="N/A", question="No price", slug="no-strike")
    bad_event = make_event(markets=[bad_strike])
    assert build_crypto_market("btc", bad_event, bad_strike, make_clob_market()) is None


@pytest.mark.parametrize(
    ("closed", "prices", "expected"),
    [
        (True, '["1", "0"]', "yes"),
        (True, '["0", "1"]', "no"),
        (True, [1, 0], "yes"),
        (True, '["1.0", "0.0"]', "yes"),
        (True, '["0.9999995", "0.0000005"]', "yes"),
        (True, '["0", "0.9999999"]', "no"),
        (False, '["1", "0"]', None),
        (True, '["0.5", "0.5"]', None),
        (True, '["1", "1"]', None),
        (True, '["1"]', None),
        (True, "not json", None),
        (True, None, None),
    ],
)
def test_parse_resolution(closed, prices, expected):
    payload = {"closed": closed, "outcomePrices": prices}
    assert parse_resolution(payload) == expected


def test_within_strike_band():
    assert within_strike_band(100.0, None, 10.0)
    assert within_strike_band(100.0, 100.0, None)
    assert within_strike_band(110.0, 100.0, 10.0)
    assert within_strike_band(90.0, 100.0, 10.0)
    assert not within_strike_band(110.01, 100.0, 10.0)
    assert not within_strike_band(89.99, 100.0, 10.0)


async def test_fetch_events_paginates_and_requests_gzip():
    requests: list[int] = []
    pages = {0: [{"slug": "a"}, {"slug": "b"}], 2: [{"slug": "c"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/events"
        assert request.headers.get("accept-encoding") == "gzip"
        assert request.url.params["tag_slug"] == "bitcoin"
        assert request.url.params["active"] == "true"
        assert request.url.params["closed"] == "false"
        assert request.url.params["limit"] == "2"
        offset = int(request.url.params["offset"])
        requests.append(offset)
        return httpx.Response(200, json=pages[offset])

    async with PolymarketClient(make_settings(), httpx.MockTransport(handler)) as client:
        events = await client.fetch_events("bitcoin", limit=2)

    assert [event["slug"] for event in events] == ["a", "b", "c"]
    assert requests == [0, 2]


async def test_fetch_events_stops_at_max_pages(caplog):
    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        return httpx.Response(200, json=[{"offset": offset}, {"offset": offset + 1}])

    with caplog.at_level(logging.WARNING, logger="polymarket_mm.client"):
        async with PolymarketClient(make_settings(), httpx.MockTransport(handler)) as client:
            events = await client.fetch_events("bitcoin", limit=2, max_pages=2)

    assert [event["offset"] for event in events] == [0, 1, 2, 3]
    assert any("events_page_limit" in rec.getMessage() for rec in caplog.records)


async def test_discover_filters_horizon_band_and_survives_errors(caplog):
    now_ms = int(datetime(2026, 12, 23, 12, 0, tzinfo=UTC).timestamp() * 1000)
    btc_dec23 = make_gamma_market(
        "0xbtc-dec23",
        slug="bitcoin-above-90k-on-december-23-2026",
        question="Will the price of Bitcoin be above $90,000 on December 23?",
        groupItemTitle="90,000",
        endDate="2026-12-23T17:00:00Z",
    )
    btc_404 = make_gamma_market(
        "0x404",
        slug="bitcoin-above-100k-on-december-23-2026",
        question="Will the price of Bitcoin be above $100,000 on December 23?",
        groupItemTitle="100,000",
        endDate="2026-12-23T17:00:00Z",
    )
    btc_dec24_in = make_gamma_market(
        "0xbtc-dec24-95",
        slug="bitcoin-above-95k-on-december-24-2026",
        question="Will the price of Bitcoin be above $95,000 on December 24?",
        groupItemTitle="95,000",
    )
    btc_dec24_out = make_gamma_market(
        "0xbtc-dec24-120",
        slug="bitcoin-above-120k-on-december-24-2026",
        question="Will the price of Bitcoin be above $120,000 on December 24?",
        groupItemTitle="120,000",
    )
    btc_far = make_gamma_market(
        "0xbtc-far",
        groupItemTitle="100,000",
        endDate="2026-12-26T17:00:00Z",
    )
    btc_past = make_gamma_market(
        "0xbtc-past",
        groupItemTitle="100,000",
        endDate="2026-12-22T17:00:00Z",
    )
    eth_market = make_gamma_market(
        "0xeth-dec24",
        slug="ethereum-above-1850-on-december-24-2026",
        question="Will the price of Ethereum be above $1,850 on December 24?",
        groupItemTitle="1,850",
    )
    events_by_tag = {
        "bitcoin": [
            make_event(slug="btc-updown-5m-1766162100", markets=[btc_dec23]),
            make_event(slug="bitcoin-price-on-december-24-2026"),
            make_event(
                slug="bitcoin-above-on-december-23-2026",
                markets=[btc_dec23, btc_dec23, btc_404],
            ),
            make_event(
                slug="bitcoin-above-on-december-24-2026", markets=[btc_dec24_in, btc_dec24_out]
            ),
            make_event(slug="bitcoin-above-on-december-26-2026", markets=[btc_far]),
            make_event(slug="bitcoin-above-on-december-22-2026", markets=[btc_past]),
        ],
        "ethereum": [make_event(slug="ethereum-above-on-december-24-2026", markets=[eth_market])],
    }
    clob_calls: list[str] = []
    event_tags: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/events":
            assert request.headers.get("accept-encoding") == "gzip"
            tag = request.url.params["tag_slug"]
            event_tags.append(tag)
            if tag == "solana":
                return httpx.Response(500, json={"error": "boom"})
            if int(request.url.params["offset"]) > 0:
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=events_by_tag[tag])
        if request.url.path.startswith("/clob-markets/"):
            condition_id = request.url.path.rsplit("/", 1)[1]
            clob_calls.append(condition_id)
            if condition_id == "0x404":
                return httpx.Response(404, json={"error": "not found"})
            clob = make_clob_market(yes_token=f"{condition_id}-yes", no_token=f"{condition_id}-no")
            return httpx.Response(200, json=clob)
        raise AssertionError(f"unexpected path: {request.url.path}")

    with caplog.at_level(logging.WARNING, logger="polymarket_mm.scanner.crypto"):
        async with PolymarketClient(make_settings(), httpx.MockTransport(handler)) as client:
            markets = await discover_crypto_markets(
                client,
                [ASSETS["btc"], ASSETS["eth"], ASSETS["sol"]],
                now_ms=now_ms,
                max_days=3,
                spot_by_asset={"btc": 100_000.0},
                strike_band_pct=10.0,
            )

    assert [(market.asset, market.strike) for market in markets] == [
        ("btc", 90000.0),
        ("btc", 95000.0),
        ("eth", 1850.0),
    ]
    assert markets[0].expiry_ts_ms == expiry_ms(date(2026, 12, 23))
    assert markets[1].expiry_ts_ms == expiry_ms(date(2026, 12, 24))
    assert markets[2].expiry_ts_ms == expiry_ms(date(2026, 12, 24))
    assert len({market.condition_id for market in markets}) == 3
    assert (markets[0].yes_token, markets[0].no_token) == ("0xbtc-dec23-yes", "0xbtc-dec23-no")
    assert clob_calls.count("0xbtc-dec23") == 1
    assert "0xbtc-dec24-120" not in clob_calls
    assert "0xbtc-far" not in clob_calls
    assert "0xbtc-past" not in clob_calls
    assert set(event_tags) == {"bitcoin", "ethereum", "solana"}
    assert any("crypto_events_failed" in rec.getMessage() for rec in caplog.records)


async def test_discover_skips_market_when_clob_request_fails():
    now_ms = int(datetime(2026, 12, 23, 12, 0, tzinfo=UTC).timestamp() * 1000)
    good = make_gamma_market("0xgood", groupItemTitle="100,000")
    broken = make_gamma_market("0xbroken", groupItemTitle="101,000")
    event = make_event(markets=[broken, good])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/events":
            return httpx.Response(200, json=[event])
        if request.url.path.endswith("/0xbroken"):
            return httpx.Response(500, json={"error": "boom"})
        if request.url.path.endswith("/0xgood"):
            return httpx.Response(200, json=make_clob_market())
        raise AssertionError(f"unexpected path: {request.url.path}")

    async with PolymarketClient(make_settings(), httpx.MockTransport(handler)) as client:
        markets = await discover_crypto_markets(client, [ASSETS["btc"]], now_ms=now_ms, max_days=3)

    assert [market.condition_id for market in markets] == ["0xgood"]


async def test_fetch_gamma_markets_raw_batches_and_sets_closed(monkeypatch):
    monkeypatch.setattr(client_module, "GAMMA_BATCH", 2)
    requests: list[tuple[list[str], str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/markets"
        ids = request.url.params.get_list("condition_ids")
        closed = request.url.params.get("closed")
        requests.append((ids, closed))
        return httpx.Response(
            200,
            json=[
                {"conditionId": cid, "closed": True, "outcomePrices": '["1", "0"]'} for cid in ids
            ],
        )

    async with PolymarketClient(make_settings(), httpx.MockTransport(handler)) as client:
        rows = await client.fetch_gamma_markets_raw(["a", "b", "c"], closed=True)
        empty = await client.fetch_gamma_markets_raw([])

    assert sorted(row["conditionId"] for row in rows) == ["a", "b", "c"]
    assert sorted(len(ids) for ids, _ in requests) == [1, 2]
    assert all(closed == "true" for _, closed in requests)
    assert empty == []


async def test_fetch_clob_market_returns_none_on_404():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/clob-markets/0xmissing":
            return httpx.Response(404)
        return httpx.Response(200, json={"t": []})

    async with PolymarketClient(make_settings(), httpx.MockTransport(handler)) as client:
        assert await client.fetch_clob_market("0xmissing") is None
        assert await client.fetch_clob_market("0xok") == {"t": []}


async def test_fetch_resolutions_maps_only_resolved_closed_markets():
    seen_closed: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/markets"
        seen_closed.append(request.url.params.get("closed"))
        return httpx.Response(
            200,
            json=[
                {"conditionId": "0xa", "closed": True, "outcomePrices": '["1", "0"]'},
                {"conditionId": "0xb", "closed": True, "outcomePrices": '["0", "1"]'},
                {"conditionId": "0xc", "closed": True, "outcomePrices": '["0.5", "0.5"]'},
                {"conditionId": "0xd", "closed": False, "outcomePrices": '["1", "0"]'},
            ],
        )

    async with PolymarketClient(make_settings(), httpx.MockTransport(handler)) as client:
        resolutions = await fetch_resolutions(client, ["0xa", "0xb", "0xc", "0xd", "0xa"])

    assert resolutions == {"0xa": "yes", "0xb": "no"}
    assert seen_closed == ["true"]
