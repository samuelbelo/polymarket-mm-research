import json
import math
import time
from decimal import Decimal

import numpy as np
import pytest

from polymarket_mm.oracle.types import NO_FEE, FeeSchedule
from polymarket_mm.simulator.fees import maker_fee_usd, taker_fee_usd
from polymarket_mm.simulator.oracle_sim import (
    BookTick,
    FairSeries,
    OracleSimConfig,
    SimMarket,
    TradeTick,
    run_market,
    validate_order_params,
)
from polymarket_mm.simulator.sizing import (
    order_cost,
    price_decimals,
    quantize_ask,
    quantize_bid,
    round_shares,
    shares_for_notional,
)

DAY = 86_400_000
TICK = 0.001
MIN_SIZE = 5.0
FEE = FeeSchedule(0.01, 1.0, True)
EXPIRY = 10_000_000


def make_market(**overrides):
    values = {
        "condition_id": "c1",
        "tick_size": TICK,
        "min_order_size": MIN_SIZE,
        "fee": FEE,
        "expiry_ts_ms": EXPIRY,
        "reward_daily_usd": 0.0,
        "rewards_min_size": 0.0,
        "rewards_max_spread": 0.0,
    }
    values.update(overrides)
    return SimMarket(**values)


def make_config(**overrides):
    values = {
        "half_spread": 0.01,
        "inventory_skew": 0.0,
        "order_notional_usd": 25.0,
        "max_inventory_usd": 50.0,
        "latency_ms": 100,
        "requote_ticks": 2.0,
        "min_requote_interval_ms": 0,
        "min_edge_price": 0.02,
        "stop_before_expiry_ms": 0,
        "markout_horizons_ms": (),
    }
    values.update(overrides)
    return OracleSimConfig(**values)


def make_fair(points, *, spot=None, delta=None):
    ts = np.array([point[0] for point in points], dtype=np.int64)
    p = np.array(
        [point[1] if point[1] is not None else math.nan for point in points],
        dtype=np.float64,
    )
    spot_arr = None if spot is None else np.array(spot, dtype=np.float64)
    delta_arr = None if delta is None else np.array(delta, dtype=np.float64)
    return FairSeries(ts_ms=ts, p_fair=p, spot=spot_arr, delta=delta_arr)


def book(ts, bids=((0.40, 100.0),), asks=((0.60, 100.0),), **overrides):
    return BookTick(
        ts_ms=ts,
        bids=tuple(bids),
        asks=tuple(asks),
        q_bid=overrides.get("q_bid", 0.0),
        q_ask=overrides.get("q_ask", 0.0),
        adjusted_midpoint=overrides.get("adjusted_midpoint"),
    )


def trade(ts, price, size, side):
    return TradeTick(ts_ms=ts, price=price, size=size, taker_side=side)


def run_sim(
    *,
    market=None,
    config=None,
    fair_points=((0, 0.5), (5_000, 0.5)),
    books=(),
    trades=(),
    start_ms=None,
    end_ms=None,
    resolution=None,
    fair=None,
):
    market = market or make_market()
    config = config or make_config()
    if fair is None:
        fair = make_fair(fair_points)
    return run_market(
        market,
        config,
        fair,
        list(books),
        list(trades),
        start_ms=start_ms,
        end_ms=end_ms,
        resolution=resolution,
    )


# ---- fees and sizing -------------------------------------------------


def test_taker_fee_doc_table():
    fee = FeeSchedule(0.01, 1.0, True)
    assert taker_fee_usd(fee, 100, 0.50) == pytest.approx(0.25)
    assert taker_fee_usd(fee, 100, 0.30) == pytest.approx(0.21)
    assert taker_fee_usd(fee, 100, 0.10) == pytest.approx(0.09)
    assert taker_fee_usd(fee, 100, 0.05) == pytest.approx(0.0475)
    assert taker_fee_usd(fee, 100, 0.01) == pytest.approx(0.0099)

    high = FeeSchedule(0.05, 1.0, True)
    assert taker_fee_usd(high, 100, 0.50) == pytest.approx(1.25)
    assert taker_fee_usd(high, 100, 0.30) == pytest.approx(1.05)


def test_fee_taker_only_no_fee_exponent_and_rounding():
    taker_only = FeeSchedule(0.01, 1.0, True)
    both = FeeSchedule(0.01, 1.0, False)
    assert maker_fee_usd(taker_only, 100, 0.50) == 0.0
    assert maker_fee_usd(both, 100, 0.50) == pytest.approx(0.25)
    assert taker_fee_usd(taker_only, 100, 0.50) == pytest.approx(0.25)
    assert taker_fee_usd(NO_FEE, 100, 0.50) == 0.0
    assert maker_fee_usd(NO_FEE, 100, 0.50) == 0.0

    squared = FeeSchedule(0.01, 2.0, True)
    assert taker_fee_usd(squared, 100, 0.50) == pytest.approx(0.0625)
    assert taker_fee_usd(squared, 100, 0.30) == pytest.approx(
        float((Decimal("0.21") ** 2 * Decimal("1.00")).quantize(Decimal("0.00001")))
    )

    small = FeeSchedule(0.01, 1.0, True)
    assert taker_fee_usd(small, 1, 0.123) == pytest.approx(0.00108)
    assert taker_fee_usd(FeeSchedule(1e-9, 1.0, True), 1, 0.50) == 0.0
    assert taker_fee_usd(FeeSchedule(0.0, 1.0, True), 100, 0.50) == 0.0
    assert taker_fee_usd(small, 100, 0.0) == 0.0


def test_sizing_rounding_tick_and_cost():
    assert round_shares(0.129999) == pytest.approx(0.12)
    assert round_shares(5.0) == pytest.approx(5.0)
    assert round_shares(51.02999) == pytest.approx(51.02)
    assert price_decimals(0.01) == 2
    assert price_decimals(0.001) == 3
    assert price_decimals(0.0001) == 4
    assert quantize_bid(0.5009, 0.001) == pytest.approx(0.500)
    assert quantize_ask(0.5001, 0.001) == pytest.approx(0.501)
    assert quantize_bid(0.50, 0.01) == pytest.approx(0.50)
    assert quantize_ask(0.50, 0.01) == pytest.approx(0.50)

    cost = order_cost(0.49, 51.02, 0.001)
    assert cost == Decimal("0.49") * Decimal("51.02")
    assert cost == Decimal("24.9998")
    with pytest.raises(ValueError):
        order_cost(0.49, 5.001, 0.001)
    with pytest.raises(ValueError):
        order_cost(0.4905, 5.0, 0.001)
    with pytest.raises(ValueError):
        order_cost(0.5000000001, 5.0, 0.001)

    assert shares_for_notional(25.0, 0.49, MIN_SIZE) == pytest.approx(51.02)
    assert shares_for_notional(2.5, 0.5, MIN_SIZE) == pytest.approx(5.0)
    assert shares_for_notional(2.4, 0.5, MIN_SIZE) is None
    assert shares_for_notional(25.0, 0.0, MIN_SIZE) is None
    assert shares_for_notional(25.0, -0.1, MIN_SIZE) is None


def test_shares_for_notional_cache_matches_uncached_math():
    uncached = shares_for_notional.__wrapped__
    for notional in (0.0, 2.4, 2.5, 25.0, 33.333333, 66.67):
        for cost in (-0.1, 0.0, 0.01, 0.49, 0.5, 0.99):
            for min_size in (0.0, MIN_SIZE):
                expected = uncached(notional, cost, min_size)
                # Asked twice so the second answer comes from the cache.
                assert shares_for_notional(notional, cost, min_size) == expected
                assert shares_for_notional(notional, cost, min_size) == expected
    # Errors are never cached, so every call with a bad input still raises.
    for bad in (math.nan, math.inf):
        for _ in range(2):
            with pytest.raises(ValueError):
                shares_for_notional(bad, 0.5, MIN_SIZE)


def test_validate_order_params_and_config():
    validate_order_params("GTC", 0, 1000)
    with pytest.raises(ValueError):
        validate_order_params("GTC", 1, 1000)
    validate_order_params("GTD", 1000 + 240_000, 1000)
    with pytest.raises(ValueError):
        validate_order_params("GTD", 1000 + 239_999, 1000)
    with pytest.raises(ValueError):
        validate_order_params("IOC", 0, 1000)

    make_config().validate()
    with pytest.raises(ValueError):
        make_config(latency_ms=-1).validate()
    with pytest.raises(ValueError):
        make_config(queue_mode="optimistic").validate()
    with pytest.raises(ValueError):
        make_config(match_fail_prob=1.5).validate()
    with pytest.raises(ValueError):
        make_config(order_type="GTD", gtd_lifetime_ms=100_000).validate()
    with pytest.raises(ValueError):
        make_config(requote_ticks=0).validate()
    with pytest.raises(ValueError):
        make_config(min_edge_price=0.5).validate()


# ---- quoting, latency and post-only ----------------------------------


def test_quotes_around_fair_with_latency_and_skew_sign():
    books = [book(0)]
    trades = [
        trade(200, 0.49, 100.0, "SELL"),
        trade(300, 0.51, 100.0, "BUY"),
    ]
    result = run_sim(books=books, trades=trades)
    assert result.fills_count == 2
    bid_fill, ask_fill = result.fills
    assert bid_fill.side == "bid"
    assert bid_fill.price == pytest.approx(0.49)
    assert bid_fill.shares == pytest.approx(51.02)
    assert bid_fill.reason == "queue"
    assert bid_fill.p_fair == pytest.approx(0.5)
    assert bid_fill.queue_ahead_at_post == pytest.approx(0.0)
    assert ask_fill.side == "ask"
    assert ask_fill.price == pytest.approx(0.51)
    assert ask_fill.shares == pytest.approx(51.02)
    assert result.orders_posted == 4
    assert result.buy_shares == pytest.approx(51.02)
    assert result.sell_shares == pytest.approx(51.02)
    assert result.volume_usd == pytest.approx(51.02 * (0.49 + 0.51))
    assert result.inventory_end == pytest.approx(0.0)
    assert result.maker_fees_usd == 0.0
    assert result.quoted_ms == 4_900


def test_order_not_active_before_latency_and_cancel_effective_same_ms():
    trades = [
        trade(50, 0.49, 100.0, "SELL"),
        trade(100, 0.49, 100.0, "SELL"),
    ]
    result = run_sim(books=[book(0)], trades=trades, fair_points=((0, 0.5), (200, 0.5)))
    assert result.fills_count == 1
    assert result.fills[0].ts_ms == 100
    assert result.orders_posted == 3

    # Cancel requested at 200 becomes effective at 300. A trade at 300 still
    # executes against the old order. One at 301 does not.
    fair_points = ((0, 0.5), (200, 0.01), (500, 0.01))
    trades = [
        trade(250, 0.49, 10.0, "SELL"),
        trade(300, 0.49, 10.0, "SELL"),
        trade(301, 0.49, 10.0, "SELL"),
    ]
    result = run_sim(
        books=[book(0)],
        trades=trades,
        fair_points=fair_points,
        end_ms=500,
    )
    assert result.fills_count == 2
    assert [fill.ts_ms for fill in result.fills] == [250, 300]
    assert result.fills[0].shares == pytest.approx(10.0)
    assert result.orders_cancelled == 2
    assert result.orders_posted == 2


def test_inventory_skew_moves_quotes_to_reduce_inventory():
    # Buy 20 shares at 0.49. Signed cost exposure is 20 * 0.49 = 9.8.
    # skew = 0.01 * 9.8 / 50 = 0.00196, so center = 0.49804.
    # bid target = floor(0.48804) = 0.488, ask target = ceil(0.50804) = 0.509.
    config = make_config(inventory_skew=0.01, min_requote_interval_ms=0, requote_ticks=1.0)
    bid_run = run_sim(
        books=[book(0)],
        trades=[
            trade(200, 0.49, 20.0, "SELL"),
            trade(400, 0.488, 100.0, "SELL"),
        ],
        config=config,
    )
    assert bid_run.fills[0].ts_ms == 200
    assert bid_run.fills[0].shares == pytest.approx(20.0)
    new_bid = [fill for fill in bid_run.fills if fill.ts_ms == 400]
    assert new_bid
    assert new_bid[0].side == "bid"
    assert new_bid[0].price == pytest.approx(0.488)

    ask_run = run_sim(
        books=[book(0)],
        trades=[
            trade(200, 0.49, 20.0, "SELL"),
            trade(500, 0.509, 100.0, "BUY"),
        ],
        config=config,
    )
    new_ask = [fill for fill in ask_run.fills if fill.ts_ms == 500]
    assert new_ask
    assert new_ask[0].side == "ask"
    assert new_ask[0].price == pytest.approx(0.509)


def test_inventory_cap_blocks_risk_side_and_keeps_reducing_side():
    config = make_config(max_inventory_usd=20.0, order_notional_usd=25.0)
    assert shares_for_notional(20.0, 0.49, MIN_SIZE) == pytest.approx(40.81)
    trades = [
        trade(200, 0.49, 40.81, "SELL"),
        trade(400, 0.49, 100.0, "SELL"),
        trade(500, 0.51, 60.0, "BUY"),
    ]
    result = run_sim(books=[book(0)], trades=trades, config=config, end_ms=800)
    bid_fills = [fill for fill in result.fills if fill.side == "bid"]
    ask_fills = [fill for fill in result.fills if fill.side == "ask"]
    assert [fill.ts_ms for fill in bid_fills] == [200]
    assert bid_fills[0].shares == pytest.approx(40.81)
    assert ask_fills and ask_fills[0].shares == pytest.approx(40.81)


def test_inventory_cap_below_min_size_skips_side():
    config = make_config(max_inventory_usd=20.0, order_notional_usd=25.0)
    # After this fill the remaining capacity cannot fit 5 shares at 0.49.
    trades = [
        trade(200, 0.49, 40.0, "SELL"),
        trade(400, 0.49, 100.0, "SELL"),
    ]
    result = run_sim(books=[book(0)], trades=trades, config=config, end_ms=600)
    assert result.fills_count == 1
    assert result.fills[0].shares == pytest.approx(40.0)


def test_size_none_side_recovers_when_fair_moves():
    market = make_market(min_order_size=60.0)
    config = make_config(order_notional_usd=25.0)
    books = [
        book(0, bids=((0.40, 100.0),), asks=((0.70, 100.0),)),
    ]
    trades = [trade(1_200, 0.61, 100.0, "BUY")]
    result = run_sim(
        market=market,
        config=config,
        books=books,
        trades=trades,
        fair_points=((0, 0.5), (1_000, 0.6), (2_000, 0.6)),
        end_ms=1_500,
    )
    assert result.fills_count == 1
    fill = result.fills[0]
    assert fill.ts_ms == 1_200
    assert fill.side == "ask"
    assert fill.price == pytest.approx(0.61)
    assert fill.shares == pytest.approx(64.10)


def test_size_none_side_recovers_after_other_side_fill():
    config = make_config(max_inventory_usd=20.0, order_notional_usd=25.0)
    trades = [
        trade(200, 0.49, 40.81, "SELL"),
        trade(500, 0.51, 40.81, "BUY"),
        trade(800, 0.49, 100.0, "SELL"),
        trade(900, 0.51, 100.0, "BUY"),
    ]
    result = run_sim(books=[book(0)], trades=trades, config=config, end_ms=1_500)
    assert [fill.ts_ms for fill in result.fills] == [200, 500, 800, 900]
    assert [fill.side for fill in result.fills] == ["bid", "ask", "bid", "ask"]


def test_reducing_side_cap_prevents_opposite_inventory_overshoot():
    config = make_config(
        max_inventory_usd=10.0,
        order_notional_usd=25.0,
        inventory_skew=0.01,
    )
    trades = [
        trade(200, 0.49, 20.40, "SELL"),
        trade(400, 0.501, 100.0, "BUY"),
    ]
    result = run_sim(books=[book(0)], trades=trades, config=config, end_ms=600)
    ask_fills = [fill for fill in result.fills if fill.side == "ask"]
    assert len(ask_fills) == 1
    assert ask_fills[0].ts_ms == 400
    assert ask_fills[0].price == pytest.approx(0.501)
    assert ask_fills[0].shares == pytest.approx(40.44)
    assert result.inventory_end == pytest.approx(-20.04)
    if result.inventory_end < 0:
        cost_exposure = abs(result.inventory_end) * (1.0 - 0.501)
        assert cost_exposure <= 10.0 + 1e-9


def test_post_only_rejects_without_repricing_and_retries_on_target_change():
    crossing_book = book(0, bids=(), asks=((0.48, 100.0),))
    config = make_config(min_requote_interval_ms=1_000)
    fair_points = ((0, 0.5), (600, 0.4), (2_000, 0.4))
    trades = [trade(800, 0.39, 100.0, "SELL")]
    result = run_sim(
        books=[crossing_book],
        trades=trades,
        config=config,
        fair_points=fair_points,
        end_ms=1_500,
    )
    assert result.orders_rejected_post_only == 1
    assert result.fills_count == 1
    fill = result.fills[0]
    assert fill.ts_ms == 800
    assert fill.price == pytest.approx(0.39)
    # Initial bid+ask, then on the 0.4 target change both sides requote.
    assert result.orders_posted == 4


def test_post_only_retry_after_min_interval_without_target_change():
    crossing_book = book(0, bids=((0.47, 100.0),), asks=((0.48, 100.0),))
    config = make_config(min_requote_interval_ms=300)
    result = run_sim(
        books=[crossing_book],
        config=config,
        fair_points=((0, 0.5), (1_000, 0.5)),
        end_ms=1_000,
    )
    # Rejected at 100, retried at 400, rejected again at 500, retried at 800.
    assert result.orders_rejected_post_only == 3
    assert result.orders_posted == 4
    assert result.fills_count == 0


def test_post_only_retry_interval_zero_on_next_non_crossing_book():
    books = [
        book(0, bids=((0.47, 100.0),), asks=((0.48, 100.0),)),
        book(100, bids=((0.40, 100.0),), asks=((0.55, 100.0),)),
        book(200, bids=((0.40, 100.0),), asks=((0.55, 100.0),)),
    ]
    trades = [trade(400, 0.49, 100.0, "SELL")]
    result = run_sim(
        books=books,
        trades=trades,
        config=make_config(min_requote_interval_ms=0),
        fair_points=((0, 0.5), (1_000, 0.5)),
        end_ms=600,
    )
    assert result.orders_rejected_post_only == 1
    assert result.orders_posted == 4
    assert result.fills_count == 1
    fill = result.fills[0]
    assert fill.ts_ms == 400
    assert fill.price == pytest.approx(0.49)


def test_requote_band_and_min_requote_interval():
    fair_points = ((0, 0.5), (50, 0.53), (1_000, 0.53))
    # interval 0: requote at 50, new bid 0.52 active at 150.
    trades = [trade(160, 0.52, 10.0, "SELL")]
    fast = run_sim(
        books=[book(0)],
        trades=trades,
        config=make_config(min_requote_interval_ms=0),
        fair_points=fair_points,
        end_ms=500,
    )
    assert fast.fills_count == 1
    assert fast.fills[0].price == pytest.approx(0.52)

    # interval 200: requote waits until 200, new bid active at 300.
    slow = run_sim(
        books=[book(0)],
        trades=trades,
        config=make_config(min_requote_interval_ms=200),
        fair_points=fair_points,
        end_ms=500,
    )
    assert slow.fills_count == 0

    # A one-tick move below requote_ticks=2 does not requote.
    fair_points = ((0, 0.5), (50, 0.501), (1_000, 0.501))
    trades = [trade(400, 0.49, 100.0, "SELL")]
    result = run_sim(
        books=[book(0)],
        trades=trades,
        config=make_config(requote_ticks=2.0, min_requote_interval_ms=1_000),
        fair_points=fair_points,
        end_ms=600,
    )
    assert result.orders_posted == 2
    assert result.fills_count == 1
    assert result.fills[0].price == pytest.approx(0.49)


# ---- queue, fills and failures ---------------------------------------


def test_queue_conservative_partial_excess_and_full_fill():
    books = [book(0, bids=((0.49, 50.0),), asks=((0.51, 50.0),))]
    trades = [
        trade(200, 0.49, 30.0, "SELL"),
        trade(300, 0.49, 25.0, "SELL"),
        trade(400, 0.49, 15.0, "SELL"),
        trade(500, 0.49, 100.0, "SELL"),
    ]
    result = run_sim(books=books, trades=trades, end_ms=800)
    bid_fills = [fill for fill in result.fills if fill.side == "bid"]
    assert [fill.ts_ms for fill in bid_fills] == [300, 400, 500]
    assert bid_fills[0].shares == pytest.approx(5.0)
    assert bid_fills[0].reason == "queue"
    assert bid_fills[0].queue_ahead_at_post == pytest.approx(50.0)
    assert bid_fills[1].shares == pytest.approx(15.0)
    assert bid_fills[2].shares == pytest.approx(31.02)


def test_trade_through_respects_trade_size_budget():
    books = [book(0, bids=((0.49, 50.0),), asks=((0.51, 50.0),))]
    trades = [trade(200, 0.48, 1.0, "SELL")]
    result = run_sim(books=books, trades=trades, end_ms=400)
    assert result.fills_count == 1
    fill = result.fills[0]
    assert fill.side == "bid"
    assert fill.price == pytest.approx(0.49)
    assert fill.shares == pytest.approx(1.0)
    assert fill.reason == "through"

    sweep = run_sim(
        books=books,
        trades=[
            trade(200, 0.48, 1.0, "SELL"),
            trade(300, 0.48, 100.0, "SELL"),
        ],
        end_ms=400,
    )
    assert [fill.shares for fill in sweep.fills] == pytest.approx([1.0, 50.02])


def test_trade_through_two_orders_uses_budget_on_best_price_first():
    config = make_config(latency_ms=500, requote_ticks=1.0)
    result = run_sim(
        books=[book(0)],
        trades=[trade(600, 0.48, 1.0, "SELL")],
        config=config,
        fair_points=((0, 0.5), (100, 0.53), (1_000, 0.53)),
        end_ms=700,
    )
    assert result.fills_count == 1
    fill = result.fills[0]
    assert fill.order_id == 2
    assert fill.side == "bid"
    assert fill.price == pytest.approx(0.52)
    assert fill.shares == pytest.approx(1.0)
    assert fill.reason == "through"
    assert result.buy_shares == pytest.approx(1.0)


def test_trade_sweep_sequence_fills_exact_total():
    config = make_config(latency_ms=500, requote_ticks=1.0)
    books = [book(0)]
    trades = [
        trade(600, 0.48, 30.0, "SELL"),
        trade(600, 0.48, 30.0, "SELL"),
        trade(600, 0.49, 25.0, "SELL"),
    ]
    result = run_sim(
        books=books,
        trades=trades,
        config=config,
        fair_points=((0, 0.5), (100, 0.53), (1_000, 0.53)),
        end_ms=700,
    )
    assert result.fills_count == 4
    assert sum(fill.shares for fill in result.fills) == pytest.approx(85.0)
    assert [fill.shares for fill in result.fills] == pytest.approx([30.0, 18.07, 11.93, 25.0])
    assert [fill.reason for fill in result.fills] == [
        "through",
        "through",
        "through",
        "queue",
    ]
    assert [fill.price for fill in result.fills] == pytest.approx([0.52, 0.52, 0.49, 0.49])


def test_book_cross_fills_all_at_our_price():
    books = [
        book(0, bids=((0.40, 100.0),), asks=((0.60, 100.0),)),
        book(200, bids=((0.40, 100.0),), asks=((0.48, 100.0),)),
    ]
    result = run_sim(books=books, end_ms=400)
    bid_fills = [fill for fill in result.fills if fill.side == "bid"]
    assert len(bid_fills) == 1
    fill = bid_fills[0]
    assert fill.ts_ms == 200
    assert fill.price == pytest.approx(0.49)
    assert fill.shares == pytest.approx(51.02)
    assert fill.reason == "cross"


def test_book_cross_limited_to_crossing_depth_and_consumed_once():
    books = [
        book(0, bids=((0.40, 100.0),), asks=((0.60, 100.0),)),
        book(200, bids=((0.40, 100.0),), asks=((0.48, 10.0), (0.49, 20.0))),
        book(300, bids=((0.40, 100.0),), asks=((0.48, 10.0), (0.49, 20.0))),
        book(400, bids=((0.40, 100.0),), asks=((0.48, 10.0), (0.49, 20.0))),
    ]
    result = run_sim(books=books, end_ms=500)
    bid_fills = [fill for fill in result.fills if fill.side == "bid"]
    assert len(bid_fills) == 1
    assert bid_fills[0].ts_ms == 200
    assert bid_fills[0].shares == pytest.approx(30.0)
    assert bid_fills[0].price == pytest.approx(0.49)
    assert bid_fills[0].reason == "cross"

    grown = run_sim(
        books=books
        + [
            book(
                500,
                bids=((0.40, 100.0),),
                asks=((0.48, 10.0), (0.49, 25.0)),
            ),
            book(
                600,
                bids=((0.40, 100.0),),
                asks=((0.48, 10.0), (0.49, 25.0)),
            ),
        ],
        end_ms=700,
    )
    grown_bid = [fill for fill in grown.fills if fill.side == "bid"]
    assert [fill.ts_ms for fill in grown_bid] == [200, 500]
    assert [fill.shares for fill in grown_bid] == pytest.approx([30.0, 5.0])

    reset = run_sim(
        books=[
            books[0],
            book(200, bids=((0.40, 100.0),), asks=((0.48, 10.0),)),
            book(300, bids=((0.40, 100.0),), asks=((0.60, 100.0),)),
            book(400, bids=((0.40, 100.0),), asks=((0.48, 10.0),)),
        ],
        end_ms=500,
    )
    reset_bid = [fill for fill in reset.fills if fill.side == "bid"]
    assert [fill.ts_ms for fill in reset_bid] == [200, 400]
    assert [fill.shares for fill in reset_bid] == pytest.approx([10.0, 10.0])


def test_queue_reduces_with_displayed_size_and_level_disappearing_no_fill():
    books = [
        book(0, bids=((0.49, 50.0),), asks=((0.60, 100.0),)),
        book(150, bids=((0.49, 20.0),), asks=((0.60, 100.0),)),
        book(180, bids=((0.40, 100.0),), asks=((0.60, 100.0),)),
    ]
    trades = [
        trade(140, 0.49, 10.0, "SELL"),  # queue 50 -> 40
        trade(160, 0.49, 15.0, "SELL"),  # queue 20 -> 5
        trade(165, 0.49, 10.0, "SELL"),  # excess 5 fills 5
        trade(190, 0.49, 1.0, "SELL"),  # level gone, queue 0, fills our order
    ]
    result = run_sim(books=books, trades=trades, end_ms=400)
    bid_fills = [fill for fill in result.fills if fill.side == "bid"]
    assert [fill.ts_ms for fill in bid_fills] == [165, 190]
    assert bid_fills[0].shares == pytest.approx(5.0)
    assert bid_fills[1].shares == pytest.approx(1.0)


def test_queue_unknown_is_infinite_and_worse_mode_never_exact_fills():
    # Our bid 0.49 is below the deepest visible bid 0.495.
    books = [
        book(
            0,
            bids=((0.50, 100.0), (0.495, 100.0)),
            asks=((0.55, 100.0),),
        ),
    ]
    trades = [
        trade(200, 0.49, 1_000.0, "SELL"),
        trade(220, 0.48, 1.0, "SELL"),
    ]
    result = run_sim(books=books, trades=trades, end_ms=400)
    bid_fills = [fill for fill in result.fills if fill.side == "bid"]
    assert len(bid_fills) == 1
    assert bid_fills[0].ts_ms == 220
    assert bid_fills[0].reason == "through"
    assert math.isinf(bid_fills[0].queue_ahead_at_post)

    # Visible level appears later: conservative learns the new queue.
    books2 = books + [
        book(
            250,
            bids=((0.50, 100.0), (0.495, 100.0), (0.49, 20.0)),
            asks=((0.55, 100.0),),
        )
    ]
    trades2 = [
        trade(260, 0.49, 15.0, "SELL"),
        trade(270, 0.49, 10.0, "SELL"),
    ]
    result2 = run_sim(books=books2, trades=trades2, end_ms=400)
    bid_fills2 = [fill for fill in result2.fills if fill.side == "bid"]
    assert len(bid_fills2) == 1
    assert bid_fills2[0].shares == pytest.approx(5.0)

    # Worse mode: initial queue doubled, never reduced and exact trades never fill.
    books3 = [book(0, bids=((0.49, 50.0),), asks=((0.60, 100.0),))]
    trades3 = [
        trade(200, 0.49, 1_000.0, "SELL"),
        trade(220, 0.48, 1.0, "SELL"),
    ]
    worse = run_sim(
        books=books3,
        trades=trades3,
        config=make_config(queue_mode="worse"),
        end_ms=400,
    )
    worse_bid = [fill for fill in worse.fills if fill.side == "bid"]
    assert len(worse_bid) == 1
    assert worse_bid[0].ts_ms == 220
    assert worse_bid[0].reason == "through"
    assert worse_bid[0].queue_ahead_at_post == pytest.approx(100.0)


def test_partial_fill_remainder_below_min_size_is_discarded():
    config = make_config(order_notional_usd=6.0, min_requote_interval_ms=1_000)
    # 6 / 0.49 = 12.24 shares. Fill 8 leaves 4.24 < min size 5.
    trades = [
        trade(200, 0.49, 8.0, "SELL"),
        trade(300, 0.49, 100.0, "SELL"),
    ]
    result = run_sim(books=[book(0)], trades=trades, config=config, end_ms=500)
    assert result.fills_count == 1
    assert result.fills[0].shares == pytest.approx(8.0)
    assert result.remainders_discarded == 1
    assert result.orders_cancelled == 0
    assert result.inventory_end == pytest.approx(8.0)


def test_failed_match_consumes_order_and_reposts_with_new_id():
    config = make_config(match_fail_prob=1.0, min_requote_interval_ms=1_000, seed=7)
    trades = [
        trade(200, 0.49, 5.0, "SELL"),
        trade(250, 0.49, 100.0, "SELL"),
    ]
    failed = run_sim(books=[book(0)], trades=trades, config=config, end_ms=500)
    assert failed.fills_count == 0
    assert failed.orders_failed == 1
    assert failed.inventory_end == 0.0
    assert failed.orders_posted == 2

    ok = run_sim(
        books=[book(0)],
        trades=trades,
        config=make_config(min_requote_interval_ms=1_000),
        end_ms=500,
    )
    assert ok.fills_count == 2
    assert ok.orders_failed == 0


# ---- zones, stop, GTC/GTD --------------------------------------------


def test_forbidden_edge_and_nan_zones_cancel_and_resume():
    fair_points = (
        (0, 0.01),
        (500, 0.01),
        (1_000, 0.5),
        (2_000, None),
        (3_000, 0.99),
        (4_000, 0.5),
        (5_000, 0.5),
    )
    trades = [
        trade(1_050, 0.49, 100.0, "SELL"),
        trade(2_150, 0.49, 100.0, "SELL"),
        trade(3_050, 0.49, 100.0, "SELL"),
        trade(4_050, 0.49, 100.0, "SELL"),
        trade(4_200, 0.49, 100.0, "SELL"),
    ]
    result = run_sim(
        books=[book(0)],
        trades=trades,
        fair_points=fair_points,
        end_ms=5_500,
    )
    fill_times = [fill.ts_ms for fill in result.fills if fill.side == "bid"]
    assert fill_times == [4_200]
    assert result.orders_posted > 0


def test_stop_before_expiry_cancels_with_latency_and_never_quotes_again():
    market = make_market(expiry_ts_ms=20_000)
    config = make_config(stop_before_expiry_ms=5_000)
    trades = [
        trade(15_050, 0.49, 5.0, "SELL"),
        trade(15_200, 0.49, 100.0, "SELL"),
    ]
    result = run_sim(
        market=market,
        config=config,
        books=[book(0)],
        trades=trades,
        end_ms=16_000,
    )
    assert result.fills_count == 1
    assert result.fills[0].ts_ms == 15_050
    assert result.orders_posted == 2
    assert result.orders_cancelled == 2
    assert result.quoted_ms == 15_000


def test_gtd_expires_sixty_seconds_before_expiration():
    market = make_market(expiry_ts_ms=1_000_000)
    config = make_config(
        order_type="GTD",
        gtd_lifetime_ms=240_000,
        min_requote_interval_ms=10_000,
        stop_before_expiry_ms=0,
    )
    trades = [trade(180_050, 0.49, 100.0, "SELL")]
    expired = run_sim(
        market=market,
        config=config,
        books=[book(0)],
        trades=trades,
        end_ms=200_000,
    )
    assert expired.fills_count == 0

    trades_early = [trade(179_999, 0.49, 100.0, "SELL")]
    early = run_sim(
        market=market,
        config=config,
        books=[book(0)],
        trades=trades_early,
        end_ms=180_000,
    )
    assert early.fills_count == 1
    assert early.fills[0].ts_ms == 179_999

    gtc = run_sim(
        market=market,
        config=make_config(
            order_type="GTC", min_requote_interval_ms=10_000, stop_before_expiry_ms=0
        ),
        books=[book(0)],
        trades=trades,
        end_ms=200_000,
    )
    assert gtc.fills_count == 1
    assert gtc.fills[0].ts_ms == 180_050


# ---- PnL, decomposition, liquidation and daily -----------------------


def test_markout_decomposition_resolved_and_manual_numbers():
    fair_points = (
        (0, 0.50),
        (200, 0.52),
        (1_200, 0.54),
        (2_200, 0.51),
        (2_500, 0.51),
    )
    config = make_config(
        order_notional_usd=4.9,
        markout_horizons_ms=(1_000, 2_000, 10_000),
        min_edge_price=0.01,
    )
    trades = [trade(200, 0.49, 10.0, "SELL")]
    result = run_sim(
        books=[book(0)],
        trades=trades,
        config=config,
        fair_points=fair_points,
        end_ms=2_500,
    )
    assert result.fills_count == 1
    fill = result.fills[0]
    assert fill.shares == pytest.approx(10.0)
    assert fill.p_fair == pytest.approx(0.52)
    assert result.spread_captured_usd == pytest.approx(0.30)
    assert result.markout_usd[1_000] == pytest.approx(0.50)
    assert result.markout_usd[2_000] == pytest.approx(0.20)
    assert result.markout_usd[10_000] == pytest.approx(0.20)
    assert result.adverse_selection_usd[1_000] == pytest.approx(0.20)
    assert result.adverse_selection_usd[2_000] == pytest.approx(-0.10)
    assert result.markout_per_share[1_000] == pytest.approx(0.05)
    assert result.markout_per_share[2_000] == pytest.approx(0.02)

    # Unresolved: marked at fair and liquidated against visible bids at 0.40.
    assert result.pnl_marked == pytest.approx(0.20)
    assert result.taker_fees_usd == pytest.approx(10 * 0.01 * 0.40 * 0.60)
    assert result.pnl_liquidated == pytest.approx(-4.9 + 4.0 - 0.024)
    assert result.pnl_net == pytest.approx(result.pnl_liquidated)
    assert result.liquidation_depth_short is False
    assert sum(result.daily_pnl.values()) == pytest.approx(result.pnl_marked)
    assert result.mark_price == pytest.approx(0.51)

    # Same fill resolved YES pays 1 at expiry with no closing fee.
    resolved = run_sim(
        market=make_market(expiry_ts_ms=5_000),
        books=[book(0)],
        trades=trades,
        config=config,
        fair_points=fair_points,
        end_ms=2_500,
        resolution=1.0,
    )
    assert resolved.resolved is True
    assert resolved.pnl_net == pytest.approx(-4.9 + 10.0)
    assert resolved.pnl_marked == pytest.approx(resolved.pnl_net)
    assert resolved.taker_fees_usd == 0.0
    assert resolved.mark_price == pytest.approx(1.0)
    assert resolved.liquidation_depth_short is False
    assert sum(resolved.daily_pnl.values()) == pytest.approx(resolved.pnl_net)


def test_sell_fill_decomposition_and_resolution_markout():
    market = make_market(expiry_ts_ms=5_000)
    config = make_config(
        order_notional_usd=5.1,
        markout_horizons_ms=(100, 5_000),
        stop_before_expiry_ms=0,
    )
    fair_points = ((0, 0.50), (200, 0.48), (400, 0.46), (2_500, 0.46))
    # Ask price 0.51 sells 10.40 shares. 5.1 / (1 - 0.51) = 10.408.
    trades = [trade(200, 0.51, 100.0, "BUY")]
    result = run_sim(
        market=market,
        config=config,
        books=[book(0)],
        trades=trades,
        fair_points=fair_points,
        end_ms=2_500,
        resolution=0.0,
    )
    assert result.fills_count == 1
    fill = result.fills[0]
    assert fill.side == "ask"
    assert fill.price == pytest.approx(0.51)
    shares = 10.40
    assert fill.shares == pytest.approx(shares)
    assert result.spread_captured_usd == pytest.approx((0.48 - 0.51) * (-shares))
    # At +100ms fair 0.48. At +5000ms the mark passes expiry and uses resolution.
    assert result.markout_usd[100] == pytest.approx((0.48 - 0.51) * (-shares))
    assert result.markout_usd[5_000] == pytest.approx((0.0 - 0.51) * (-shares))
    assert result.pnl_net == pytest.approx(fill.price * shares)


def test_liquidation_depth_short_uses_worst_visible_and_taker_fee():
    fair_points = ((0, 0.50), (1_000, 0.50))
    config = make_config(order_notional_usd=49.0)
    market = make_market()
    # Bid order 100 shares at 0.49 (49 / 0.49). Fill 100. Visible bids are thin.
    trades = [trade(200, 0.49, 100.0, "SELL")]
    books = [
        book(0, bids=((0.40, 10.0), (0.30, 5.0)), asks=((0.60, 100.0),)),
        book(500, bids=((0.40, 10.0), (0.30, 5.0)), asks=((0.60, 100.0),)),
    ]
    result = run_sim(
        market=market,
        config=config,
        books=books,
        trades=trades,
        fair_points=fair_points,
        end_ms=1_000,
    )
    assert result.fills_count == 1
    assert result.inventory_end == pytest.approx(100.0)
    assert result.liquidation_depth_short is True
    # Proceeds: 10 @ 0.40, 5 @ 0.30, remaining 85 at worst visible 0.30.
    proceeds = 10 * 0.40 + 5 * 0.30 + 85 * 0.30
    fee = taker_fee_usd(FEE, 10, 0.40) + taker_fee_usd(FEE, 5, 0.30) + taker_fee_usd(FEE, 85, 0.30)
    assert result.taker_fees_usd == pytest.approx(fee)
    assert result.pnl_liquidated == pytest.approx(-49.0 + proceeds - fee)
    assert result.pnl_marked == pytest.approx(-49.0 + 100 * 0.50)
    assert result.pnl_net == pytest.approx(result.pnl_liquidated)


def test_daily_pnl_marks_inventory_across_utc_days():
    fair_points = (
        (0, 0.50),
        (1_000, 0.50),
        (DAY, 0.50),
        (DAY + 1_000, 0.60),
        (DAY + 2_000, 0.60),
    )
    config = make_config(order_notional_usd=4.9)
    trades = [trade(200, 0.49, 10.0, "SELL")]
    result = run_sim(
        books=[book(0)],
        trades=trades,
        config=config,
        fair_points=fair_points,
        end_ms=DAY + 2_000,
    )
    assert result.pnl_marked == pytest.approx(1.1)
    daily = result.daily_pnl
    assert list(daily) == ["1970-01-01", "1970-01-02"]
    assert daily["1970-01-01"] == pytest.approx(0.1)
    assert daily["1970-01-02"] == pytest.approx(1.0)
    assert sum(daily.values()) == pytest.approx(result.pnl_marked)


# ---- rewards ---------------------------------------------------------


def test_rewards_share_multiplier_zero_and_gap_cap():
    market = make_market(
        reward_daily_usd=86.4,
        rewards_min_size=10.0,
        rewards_max_spread=0.04,
    )
    books = [book(1_000, q_bid=0.0, q_ask=0.0), book(2_000, q_bid=0.0, q_ask=0.0)]
    base = run_sim(market=market, books=books, end_ms=2_500)
    assert base.reward_usd == pytest.approx(0.001)

    competitor = run_sim(
        market=market,
        books=[book(1_000, q_bid=10.0, q_ask=10.0), book(2_000, q_bid=10.0, q_ask=10.0)],
        end_ms=2_500,
    )
    dist = 0.01
    q = ((0.04 - dist) / 0.04) ** 2 * 51.02
    assert competitor.reward_usd == pytest.approx(0.001 * q / (q + 10.0))

    zero = run_sim(
        market=market,
        books=books,
        config=make_config(reward_multiplier=0.0),
        end_ms=2_500,
    )
    assert zero.reward_usd == 0.0

    gap_books = [book(1_000), book(121_000)]
    gap = run_sim(market=market, books=gap_books, end_ms=122_000)
    assert gap.reward_usd == pytest.approx(86.4 * 60_000 / DAY)

    small = run_sim(
        market=make_market(reward_daily_usd=86.4, rewards_min_size=60.0, rewards_max_spread=0.04),
        books=books,
        end_ms=2_500,
    )
    assert small.reward_usd == 0.0

    wide = run_sim(
        market=make_market(reward_daily_usd=86.4, rewards_min_size=10.0, rewards_max_spread=0.004),
        books=books,
        end_ms=2_500,
    )
    assert wide.reward_usd == 0.0


def test_rewards_use_previous_book_and_order_must_stay_live():
    market = make_market(
        reward_daily_usd=86.4,
        rewards_min_size=10.0,
        rewards_max_spread=0.04,
    )
    books = [
        book(1_000, adjusted_midpoint=0.5),
        book(
            2_000,
            bids=((0.40, 100.0),),
            asks=((0.60, 100.0),),
            adjusted_midpoint=0.65,
            q_bid=500.0,
            q_ask=500.0,
        ),
    ]
    previous = run_sim(market=market, books=books, end_ms=2_500)
    assert previous.reward_usd == pytest.approx(0.001)

    late_books = [book(0), book(1_000), book(2_000)]
    late = run_sim(market=market, books=late_books, end_ms=2_500)
    assert late.reward_usd == pytest.approx(0.001)


def test_reward_does_not_pay_replacement_order_for_previous_interval():
    market = make_market(
        reward_daily_usd=86.4,
        rewards_min_size=10.0,
        rewards_max_spread=0.04,
    )
    result = run_sim(
        market=market,
        books=[book(1_000), book(2_000)],
        fair_points=((0, 0.5), (1_500, 0.01), (1_600, 0.5), (2_500, 0.5)),
        end_ms=2_500,
    )
    assert result.orders_posted == 4
    assert result.reward_usd == pytest.approx(0.0)


# ---- hedge -----------------------------------------------------------


def _hedge_scenario(final_spot_offset):
    spot_end = 100.0 + final_spot_offset
    fair_end = 0.5 + 0.1 * final_spot_offset
    fair_points = ((0, 0.5), (1_000, fair_end), (2_000, fair_end))
    spot = [100.0, spot_end, spot_end]
    delta = [0.1, 0.1, 0.1]
    fair = make_fair(fair_points, spot=spot, delta=delta)
    final_bid = round(fair_end - 0.01, 3)
    final_ask = round(fair_end + 0.01, 3)
    books = [
        book(2_000, bids=((final_bid, 100.0),), asks=((final_ask, 100.0),)),
    ]
    trades = [trade(200, 0.49, 10.0, "SELL")]
    market = make_market()
    base_config = make_config(order_notional_usd=4.9)
    unhedged = run_sim(
        market=market,
        config=base_config,
        fair=fair,
        books=books,
        trades=trades,
        end_ms=2_000,
    )
    hedged_config = make_config(
        order_notional_usd=4.9,
        hedge=True,
        hedge_fee_rate=0.001,
        hedge_rebalance_usd=1.0,
    )
    hedged = run_sim(
        market=market,
        config=hedged_config,
        fair=fair,
        books=books,
        trades=trades,
        end_ms=2_000,
    )
    return unhedged, hedged


def test_hedge_reduces_variance_and_charges_fees():
    unhedged_up, hedged_up = _hedge_scenario(1.0)
    unhedged_down, hedged_down = _hedge_scenario(-1.0)

    assert hedged_up.hedge_trades == 2
    assert hedged_up.hedge_pnl == pytest.approx(-1.0)
    assert hedged_down.hedge_pnl == pytest.approx(1.0)
    expected_fees = 100.0 * 0.001 + 101.0 * 0.001
    assert hedged_up.hedge_fees == pytest.approx(expected_fees)
    assert hedged_down.hedge_fees == pytest.approx(100.0 * 0.001 + 99.0 * 0.001)
    assert hedged_up.pnl_net_hedged == pytest.approx(
        hedged_up.pnl_net + hedged_up.hedge_pnl - hedged_up.hedge_fees
    )
    assert unhedged_up.hedge_trades == 0
    assert unhedged_up.hedge_pnl == 0.0

    hedged_variance = float(np.var([hedged_up.pnl_net_hedged, hedged_down.pnl_net_hedged]))
    unhedged_variance = float(np.var([unhedged_up.pnl_net, unhedged_down.pnl_net]))
    assert hedged_variance < unhedged_variance
    assert unhedged_up.pnl_net - unhedged_down.pnl_net > 1.5
    assert abs(hedged_up.pnl_net_hedged - hedged_down.pnl_net_hedged) < 0.1


def test_hedge_requires_spot_and_delta():
    with pytest.raises(ValueError):
        run_sim(config=make_config(hedge=True), books=[book(0)], end_ms=1_000)


def _run_hedged(fair, *, expiry=EXPIRY, end_ms):
    market = make_market(expiry_ts_ms=expiry)
    config = make_config(
        order_notional_usd=4.9,
        hedge=True,
        hedge_fee_rate=0.001,
        hedge_rebalance_usd=1.0,
    )
    # One SELL trade at 0.49 fills our bid: q = +10 shares, hedge target -1 coin.
    trades = [trade(200, 0.49, 10.0, "SELL")]
    return run_sim(market=market, config=config, fair=fair, trades=trades, end_ms=end_ms)


def test_hedge_ignores_nan_gaps_in_spot_and_delta():
    ticks = (0, 1_000, 2_000, 3_000, 4_000)
    fair_points = tuple((ts, 0.5) for ts in ticks)
    spot = [100.0, math.nan, math.nan, 100.0, 100.0]
    delta = [0.1, math.nan, math.nan, 0.1, 0.1]
    result = _run_hedged(make_fair(fair_points, spot=spot, delta=delta), end_ms=4_000)
    # Open once after the fill and close once at the end. No flatten/reopen on the gap.
    assert result.hedge_trades == 2
    assert result.hedge_fees == pytest.approx(2 * 100.0 * 0.001)
    assert result.hedge_pnl == pytest.approx(0.0)


def test_hedge_spot_gap_alone_does_not_trigger_rebalance():
    ticks = (0, 1_000, 2_000, 3_000, 4_000)
    fair_points = tuple((ts, 0.5) for ts in ticks)
    spot = [100.0, math.nan, math.nan, 100.0, 100.0]
    delta = [0.1, 0.1, 0.1, 0.1, 0.1]
    result = _run_hedged(make_fair(fair_points, spot=spot, delta=delta), end_ms=4_000)
    assert result.hedge_trades == 2


def test_hedge_honours_explicit_zero_delta():
    ticks = (0, 1_000, 2_000, 3_000, 4_000)
    fair_points = tuple((ts, 0.5) for ts in ticks)
    spot = [100.0, 100.0, 100.0, 100.0, 100.0]
    delta = [0.1, 0.0, 0.0, 0.1, 0.1]
    result = _run_hedged(make_fair(fair_points, spot=spot, delta=delta), end_ms=4_000)
    # A real zero flattens at 1_000, reopens at 3_000 and closes at the end.
    assert result.hedge_trades == 4
    assert result.hedge_fees == pytest.approx(4 * 100.0 * 0.001)


def test_hedge_closes_at_expiry_when_delta_drops_to_zero():
    expiry = 3_000
    ticks = (0, 1_000, 2_000, 3_000, 4_000)
    fair_points = ((0, 0.5), (1_000, 0.5), (2_000, 0.5), (3_000, None), (4_000, None))
    assert len(fair_points) == len(ticks)
    # Spot jumps after expiry: a hedge still open at the end would show pnl/fees at 120.
    spot = [100.0, 100.0, 100.0, 100.0, 120.0]
    delta = [0.1, 0.1, 0.1, 0.0, 0.0]
    result = _run_hedged(
        make_fair(fair_points, spot=spot, delta=delta), expiry=expiry, end_ms=4_000
    )
    assert result.hedge_trades == 2
    assert result.hedge_fees == pytest.approx(2 * 100.0 * 0.001)
    assert result.hedge_pnl == pytest.approx(0.0)


def test_hedge_defaults_use_perp_taker_fee_and_50_usd_rebalance():
    config = OracleSimConfig()
    assert config.hedge_fee_rate == 0.0005
    assert config.hedge_rebalance_usd == 50.0
    config.validate()


def _exploding_delta_fair(expiry, stop_at, *, end=None, spot_after_expiry=100.0):
    end = expiry if end is None else end
    ticks = tuple(range(0, end + 1, 1_000))
    fair_points = tuple((ts, 0.5 if ts < expiry else None) for ts in ticks)
    spot = [100.0 if ts <= expiry else spot_after_expiry for ts in ticks]
    # The ATM digital delta blows up as 1/sqrt(T) near expiry and is zero after.
    delta = []
    for ts in ticks:
        if ts < stop_at:
            delta.append(0.1)
        elif ts < expiry:
            delta.append(50.0 * (1 + (ts - stop_at) // 1_000))
        else:
            delta.append(0.0)
    return make_fair(fair_points, spot=spot, delta=delta), ticks


def test_hedge_is_frozen_after_stop_before_expiry():
    expiry = 10_000
    stop_at = 8_000
    fair, ticks = _exploding_delta_fair(expiry, stop_at)
    market = make_market(expiry_ts_ms=expiry)
    config = make_config(
        order_notional_usd=4.9,
        stop_before_expiry_ms=expiry - stop_at,
        hedge=True,
        hedge_fee_rate=0.001,
        hedge_rebalance_usd=1.0,
    )
    # One SELL trade at 0.49 fills our bid: q = +10 shares, hedge target -1 coin.
    trades = [trade(200, 0.49, 10.0, "SELL")]
    result = run_market(market, config, fair, [], trades, end_ms=expiry, pnl_bucket_ms=1_000)
    # Open once after the fill, nothing after the stop, close once at the end.
    assert result.hedge_trades == 2
    assert result.hedge_fees == pytest.approx(2 * 100.0 * 0.001)
    assert result.hedge_pnl == pytest.approx(0.0)
    assert result.inventory_end == pytest.approx(10.0)
    # Buckets agree with the final hedge accounting.
    assert sum(bucket.hedge_pnl for bucket in result.pnl_buckets) == pytest.approx(
        result.hedge_pnl - result.hedge_fees
    )
    closing = [bucket for bucket in result.pnl_buckets if bucket.ts_ms == expiry]
    assert len(closing) == 1
    assert closing[0].hedge_pnl == pytest.approx(-100.0 * 0.001)

    # Without the stop the same series rebalances into the exploding delta.
    no_stop = make_config(
        order_notional_usd=4.9,
        stop_before_expiry_ms=0,
        hedge=True,
        hedge_fee_rate=0.001,
        hedge_rebalance_usd=1.0,
    )
    blown = run_market(market, no_stop, fair, [], trades, end_ms=expiry, pnl_bucket_ms=1_000)
    assert blown.hedge_trades > result.hedge_trades
    assert blown.hedge_fees > 10.0
    # Everything before the stop is identical in both runs.
    assert blown.fills == result.fills
    before_stop = [bucket for bucket in result.pnl_buckets if bucket.ts_ms < stop_at]
    blown_before_stop = [bucket for bucket in blown.pnl_buckets if bucket.ts_ms < stop_at]
    assert before_stop == blown_before_stop
    assert len(before_stop) == stop_at // 1_000


def test_frozen_hedge_closes_at_expiry_not_at_end_of_run():
    expiry = 10_000
    stop_at = 8_000
    # Spot jumps after expiry. A hedge still open past expiry would show it.
    fair, _ = _exploding_delta_fair(expiry, stop_at, end=12_000, spot_after_expiry=120.0)
    market = make_market(expiry_ts_ms=expiry)
    config = make_config(
        order_notional_usd=4.9,
        stop_before_expiry_ms=expiry - stop_at,
        hedge=True,
        hedge_fee_rate=0.001,
        hedge_rebalance_usd=1.0,
    )
    trades = [trade(200, 0.49, 10.0, "SELL")]
    result = run_market(market, config, fair, [], trades, end_ms=12_000, pnl_bucket_ms=1_000)
    assert result.hedge_trades == 2
    assert result.hedge_fees == pytest.approx(2 * 100.0 * 0.001)
    assert result.hedge_pnl == pytest.approx(0.0)
    assert sum(bucket.hedge_pnl for bucket in result.pnl_buckets) == pytest.approx(
        result.hedge_pnl - result.hedge_fees
    )
    after_expiry = [bucket for bucket in result.pnl_buckets if bucket.ts_ms > expiry]
    assert after_expiry
    assert all(bucket.hedge_pnl == pytest.approx(0.0) for bucket in after_expiry)


def test_hedge_stays_flat_when_simulation_starts_after_stop():
    expiry = 10_000
    stop_at = 8_000
    fair, _ = _exploding_delta_fair(expiry, stop_at)
    market = make_market(expiry_ts_ms=expiry)
    config = make_config(
        order_notional_usd=4.9,
        stop_before_expiry_ms=expiry - stop_at,
        hedge=True,
        hedge_fee_rate=0.001,
        hedge_rebalance_usd=1.0,
    )
    trades = [trade(8_600, 0.49, 10.0, "SELL")]
    result = run_market(market, config, fair, [], trades, start_ms=8_500, end_ms=expiry)
    assert result.orders_posted == 0
    assert result.fills_count == 0
    assert result.hedge_trades == 0
    assert result.hedge_fees == 0.0
    assert result.hedge_pnl == 0.0


# ---- determinism, serialization and performance ----------------------


def test_determinism_and_json_serializable_output():
    market = make_market(reward_daily_usd=10.0, rewards_min_size=5.0, rewards_max_spread=0.04)
    config = make_config(
        match_fail_prob=0.4,
        seed=123,
        markout_horizons_ms=(100, 500),
        min_requote_interval_ms=50,
    )
    fair_points = ((0, 0.5), (150, 0.51), (400, 0.49), (900, 0.5))
    books = [
        book(0, bids=((0.49, 20.0),), asks=((0.51, 20.0),)),
        book(300, q_bid=5.0, q_ask=5.0),
        book(600, q_bid=2.0, q_ask=2.0),
    ]
    trades = [
        trade(200, 0.49, 10.0, "SELL"),
        trade(250, 0.48, 20.0, "SELL"),
        trade(500, 0.52, 15.0, "BUY"),
    ]
    first = run_sim(
        market=market,
        config=config,
        books=books,
        trades=trades,
        fair_points=fair_points,
        end_ms=1_000,
    )
    second = run_sim(
        market=market,
        config=config,
        books=books,
        trades=trades,
        fair_points=fair_points,
        end_ms=1_000,
    )
    assert first == second
    assert first.to_dict() == second.to_dict()
    payload = first.to_dict(include_fills=True)
    assert "fills" not in first.to_dict()
    assert len(payload["fills"]) == first.fills_count
    text = json.dumps(payload)
    assert json.loads(text)["fills_count"] == first.fills_count


def test_performance_smoke_500k_fair_points():
    n = 500_000
    ts = np.arange(n, dtype=np.int64) * 100
    rng = np.random.default_rng(42)
    steps = rng.normal(0.0, 0.00005, size=n)
    p = np.clip(0.5 + np.cumsum(steps), 0.1, 0.9).astype(np.float64)
    fair = FairSeries(ts_ms=ts, p_fair=p)
    books = [
        book(
            int(ts[i]),
            bids=((float(round(p[i] - 0.01, 3)), 100.0),),
            asks=((float(round(p[i] + 0.01, 3)), 100.0),),
        )
        for i in range(0, n, 5_000)
    ]
    trades = [
        trade(int(ts[i]), round(float(p[i] - 0.01), 3), 20.0, "SELL")
        for i in range(10_000, n, 50_000)
    ]
    config = make_config(min_requote_interval_ms=200)
    started = time.perf_counter()
    result = run_sim(
        market=make_market(reward_daily_usd=10.0, rewards_min_size=5.0, rewards_max_spread=0.04),
        config=config,
        fair=fair,
        books=books,
        trades=trades,
        end_ms=int(ts[-1]),
    )
    elapsed = time.perf_counter() - started
    assert result.orders_posted > 0
    assert elapsed < 10.0
