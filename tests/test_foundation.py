import json

import httpx
import pytest
from pydantic import ValidationError

from polymarket_mm import client as client_module
from polymarket_mm.client import PolymarketClient
from polymarket_mm.config import Settings
from polymarket_mm.models import BookPayload, GammaMarket, Level, Market, RewardConfig
from polymarket_mm.orderbook import DeltaResult, OrderBook
from polymarket_mm.rewards import (
    adjusted_midpoint,
    competitor_score,
    compute_metrics,
    maker_score,
    order_score,
)


def make_book(bids, asks, **kwargs) -> OrderBook:
    book = OrderBook("yes")
    book.apply_snapshot(bids, asks, ts_ms=1000, **kwargs)
    return book


def test_delta_sets_the_absolute_size_and_zero_removes_the_level():
    book = make_book([(0.48, 100), (0.47, 50)], [(0.52, 80)], epoch="a", seq=10)

    assert book.apply_delta("BUY", 0.48, 30, 1001, "a", 11) is DeltaResult.APPLIED
    assert book.bids[0.48] == 30
    book.apply_delta("BUY", 0.48, 0, 1002, "a", 12)
    book.apply_delta("SELL", 0.51, 5, 1002, "a", 12)

    assert (book.best_bid, book.best_ask) == (0.47, 0.51)
    assert book.top(1) == ([(0.47, 50)], [(0.51, 5)])


@pytest.mark.parametrize(("epoch", "seq"), [("a", 12), ("b", 11)])
def test_missed_message_or_new_epoch_needs_a_resync(epoch, seq):
    book = make_book([(0.48, 100)], [(0.52, 80)], epoch="a", seq=10)

    assert book.apply_delta("BUY", 0.49, 1, 1001, epoch, seq) is DeltaResult.GAP
    assert not book.synced
    assert book.apply_delta("BUY", 0.49, 1, 1002, epoch, seq + 1) is DeltaResult.UNSYNCED
    assert 0.49 not in book.bids

    book.apply_snapshot([(0.49, 1)], [(0.52, 80)], 1003, epoch, seq + 1)
    assert book.synced


def test_rest_snapshot_ignores_older_deltas_then_adopts_the_sequence():
    book = make_book([(0.48, 100)], [(0.52, 80)])

    assert book.apply_delta("BUY", 0.48, 1, 999, "a", 5) is DeltaResult.IGNORED
    assert book.apply_delta("BUY", 0.48, 7, 1001, "a", 6) is DeltaResult.APPLIED
    assert book.apply_delta("BUY", 0.48, 9, 1002, "a", 8) is DeltaResult.GAP


def test_top_check_and_crossed_book():
    book = make_book([(0.48, 1)], [])
    assert book.matches_top(0.48, 1)
    assert not book.matches_top(0.47, 1)
    book.asks[0.48] = 1
    assert book.crossed


def test_eligible_liquidity_keeps_only_levels_inside_the_band():
    # midpoint 0.50 and band of 3 cents: 0.47 is on the edge, 0.46 is out, 0.53 is too small
    book = make_book([(0.49, 100), (0.47, 200), (0.46, 999)], [(0.51, 100), (0.53, 10)])

    metrics = compute_metrics(book, min_size=20, max_spread=0.03)

    assert metrics.eligible_bid_usd == pytest.approx(0.49 * 100 + 0.47 * 200)
    assert metrics.eligible_ask_usd == pytest.approx(51)
    assert metrics.q_bid == pytest.approx((2 / 3) ** 2 * 100)
    assert metrics.spread == pytest.approx(0.02)


def test_small_orders_do_not_move_the_adjusted_midpoint():
    book = make_book([(0.49, 1), (0.40, 100)], [(0.50, 100)])
    assert book.midpoint == pytest.approx(0.495)
    assert adjusted_midpoint(book, min_size=50) == pytest.approx(0.45)


def test_one_sided_book_has_no_metrics():
    assert compute_metrics(make_book([(0.49, 100)], []), 20, 0.03) is None


def test_official_scores():
    assert order_score(0.48, 100, 0.50, 0.04) == pytest.approx(25)
    assert order_score(0.46, 100, 0.50, 0.04) == 0
    assert maker_score(90, 0, 0.5) == 30
    assert maker_score(90, 0, 0.05) == 0


def test_competitor_score_is_never_below_the_sum_of_makers():
    makers = [(3, 3), (10, 0), (0, 4), (6, 5)]
    real = sum(maker_score(b, a, 0.5) for b, a in makers)
    total = competitor_score(sum(b for b, _ in makers), sum(a for _, a in makers), 0.5)
    assert total >= real


def test_market_from_real_payload_shapes():
    gamma = GammaMarket.model_validate(
        {
            "conditionId": "0x1",
            "clobTokenIds": '["11", "22"]',
            "endDate": "2026-12-29T00:00:00Z",
            "gameStartTime": "2026-12-22 00:00:00+00",
        }
    )
    reward = RewardConfig(condition_id="0x1", rewards_max_spread=4.5, total_daily_rate=50)
    market = Market.from_payloads(gamma, reward)
    assert (market.yes_token, market.no_token) == ("11", "22")
    assert market.max_incentive_spread == pytest.approx(0.045)
    assert market.end_ts_ms == 1797897600000


async def test_client_retries_429_and_follows_the_cursor(monkeypatch):
    waits = []

    async def no_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(client_module.asyncio, "sleep", no_sleep)
    replies = [
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(200, json={"data": [{"condition_id": "a"}], "next_cursor": "NTAw"}),
        httpx.Response(200, json={"data": [{"condition_id": "b"}], "next_cursor": "LTE="}),
    ]
    transport = httpx.MockTransport(lambda request: replies.pop(0))
    async with PolymarketClient(Settings(_env_file=None), transport) as client:
        configs = await client.fetch_reward_configs()

    assert [c.condition_id for c in configs] == ["a", "b"]
    assert waits == [7]


async def test_client_sends_books_in_batches(monkeypatch):
    monkeypatch.setattr(client_module, "BOOKS_BATCH", 2)
    sizes = []

    def handler(request):
        body = json.loads(request.content)
        sizes.append(len(body))
        return httpx.Response(200, json=[{"asset_id": row["token_id"]} for row in body])

    transport = httpx.MockTransport(handler)
    async with PolymarketClient(Settings(_env_file=None), transport) as client:
        books = await client.fetch_books(["1", "2", "3"])

    assert sorted(books) == ["1", "2", "3"]
    assert sorted(sizes) == [1, 2]


def test_payload_models_reject_non_finite_and_invalid_levels():
    with pytest.raises(ValidationError):
        Level(price=float("nan"), size=1)
    with pytest.raises(ValidationError):
        Level(price=0.5, size=float("inf"))
    with pytest.raises(ValidationError):
        Level(price=1.2, size=1)
    with pytest.raises(ValidationError):
        Level(price=0.5, size=-1)
    with pytest.raises(ValidationError):
        BookPayload(asset_id="x", bids=[{"price": "NaN", "size": "1"}])
    with pytest.raises(ValidationError):
        RewardConfig(condition_id="x", total_daily_rate=float("nan"))


async def test_client_skips_invalid_rows_and_keeps_valid_ones():
    def handler(request):
        path = request.url.path
        if path == "/rewards/markets/current":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"condition_id": "bad", "total_daily_rate": "Infinity"},
                        {"condition_id": "good"},
                    ],
                    "next_cursor": "LTE=",
                },
            )
        if path == "/markets":
            return httpx.Response(
                200,
                json=[
                    {"conditionId": "bad", "liquidityNum": "NaN"},
                    {"conditionId": "good"},
                ],
            )
        if path == "/books":
            return httpx.Response(
                200,
                json=[
                    {"asset_id": "bad", "bids": [{"price": "1.5", "size": "1"}]},
                    {"asset_id": "good", "bids": [], "asks": []},
                ],
            )
        raise AssertionError(f"unexpected path: {path}")

    transport = httpx.MockTransport(handler)
    async with PolymarketClient(Settings(_env_file=None), transport) as client:
        rewards = await client.fetch_reward_configs()
        markets = await client.fetch_markets(["m1", "m2"])
        books = await client.fetch_books(["t1", "t2"])

    assert [reward.condition_id for reward in rewards] == ["good"]
    assert [market.condition_id for market in markets] == ["good"]
    assert sorted(books) == ["good"]


async def test_client_clamps_and_ignores_retry_after(monkeypatch):
    waits: list[float] = []

    async def no_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(client_module.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(client_module, "backoff_delay", lambda attempt, base, maximum: 1.0)
    settings = Settings(_env_file=None, backoff_max_sec=5.0)
    for header, expected in [("999", 5.0), ("nan", 1.0), ("inf", 1.0), ("-4", 1.0)]:
        replies = [
            httpx.Response(429, headers={"Retry-After": header}),
            httpx.Response(200, json={"data": [], "next_cursor": "LTE="}),
        ]
        transport = httpx.MockTransport(lambda request, replies=replies: replies.pop(0))
        async with PolymarketClient(settings, transport) as client:
            await client.fetch_reward_configs()
        assert waits[-1] == expected
