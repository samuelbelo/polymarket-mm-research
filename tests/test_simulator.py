import ast
import csv
import json
import socket
import sqlite3
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from polymarket_mm import cli as cli_module
from polymarket_mm.config import Settings
from polymarket_mm.models import Market
from polymarket_mm.simulator import replay
from polymarket_mm.simulator.config import (
    STRESS_HIGH_NAME,
    STRESS_LOW_NAME,
    SimConfig,
    build_scenarios,
)
from polymarket_mm.simulator.ledger import Ledger
from polymarket_mm.simulator.quoting import (
    ceil_to_tick,
    floor_to_tick,
    infer_tick,
    skew_shift,
    target_prices,
)
from polymarket_mm.simulator.replay import (
    iter_market_events,
    load_initial_state,
    select_markets,
)
from polymarket_mm.simulator.report import (
    DailyPnl,
    MarketMetrics,
    build_simulation,
    decide_verdict,
    render_report,
)
from polymarket_mm.storage.db import connect, connect_readonly
from polymarket_mm.storage.markets import upsert_markets

SETTINGS = Settings(_env_file=None)
DAY = 86_400_000


def make_market(
    condition_id="c1",
    reward=86.4,
    min_size=10.0,
    max_spread=0.04,
    end_ts_ms=None,
    slug=None,
    yes_token=None,
    no_token=None,
):
    return Market(
        condition_id=condition_id,
        question=f"Question {condition_id}?",
        slug=slug or f"market-{condition_id}",
        yes_token=yes_token or f"yes-{condition_id}",
        no_token=no_token or f"no-{condition_id}",
        end_ts_ms=end_ts_ms,
        reward_daily_usd=reward,
        min_incentive_size=min_size,
        max_incentive_spread=max_spread,
    )


def add_session(conn, session_id, condition_ids, started_ms, ended_ms):
    conn.execute(
        "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (?, ?, ?, ?)",
        (session_id, started_ms, ended_ms if ended_ms is not None else started_ms, ended_ms),
    )
    for condition_id in condition_ids:
        conn.execute(
            "INSERT INTO session_markets (session_id, condition_id) VALUES (?, ?)",
            (session_id, condition_id),
        )


def add_event(conn, ts_ms, session_id, event, asset_id=None, detail=None):
    conn.execute(
        "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
        "VALUES (?, ?, ?, ?, ?)",
        (ts_ms, session_id, event, asset_id, detail),
    )


def add_snapshot(
    conn,
    ts_ms,
    mid,
    *,
    session_id=1,
    condition_id="c1",
    asset_id=None,
    reason="mid",
    spread=0.02,
    best_bid=None,
    best_ask=None,
    adjusted=None,
    q_bid=0.0,
    q_ask=0.0,
    top_bids=None,
    top_asks=None,
):
    bid = mid - spread / 2 if best_bid is None else best_bid
    ask = mid + spread / 2 if best_ask is None else best_ask
    if top_bids is None:
        top_bids = [[round(bid, 6), 100.0]]
    if top_asks is None:
        top_asks = [[round(ask, 6), 100.0]]
    conn.execute(
        "INSERT INTO book_snapshots ("
        "ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, reason, "
        "best_bid, best_ask, midpoint, spread, adjusted_midpoint, "
        "eligible_bid_usd, eligible_ask_usd, q_bid, q_ask, top_bids, top_asks"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ts_ms,
            ts_ms,
            session_id,
            condition_id,
            asset_id or f"yes-{condition_id}",
            reason,
            bid,
            ask,
            mid,
            ask - bid,
            mid if adjusted is None else adjusted,
            bid * 100.0,
            (1 - ask) * 100.0,
            q_bid,
            q_ask,
            json.dumps(top_bids),
            json.dumps(top_asks),
        ),
    )


def add_trade(
    conn,
    ts_ms,
    price,
    size,
    side,
    *,
    session_id=1,
    condition_id="c1",
    asset_id=None,
    tx=None,
):
    conn.execute(
        "INSERT INTO trades ("
        "ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, price, size, "
        "side, fee_rate_bps, transaction_hash"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ts_ms,
            ts_ms,
            session_id,
            condition_id,
            asset_id or f"yes-{condition_id}",
            price,
            size,
            side,
            None,
            tx,
        ),
    )


def add_rate(conn, ts_ms, condition_id="c1", reward=86.4, min_size=10.0, max_spread=0.04):
    conn.execute(
        "INSERT INTO reward_rates ("
        "ts_ms, condition_id, reward_daily_usd, min_incentive_size, max_incentive_spread"
        ") VALUES (?, ?, ?, ?, ?)",
        (ts_ms, condition_id, reward, min_size, max_spread),
    )


def seed_basic(
    conn,
    market=None,
    *,
    end_ms=1500,
    connected_ts=0,
    rate_ts=0,
    rate_reward=None,
):
    market = market or make_market()
    with conn:
        upsert_markets(conn, [market], 0)
        add_session(conn, 1, [market.condition_id], 0, end_ms)
        add_event(conn, connected_ts, 1, "connected")
        add_rate(
            conn,
            rate_ts,
            market.condition_id,
            market.reward_daily_usd if rate_reward is None else rate_reward,
            market.min_incentive_size,
            market.max_incentive_spread,
        )
    return market


def run_sim(db_path, **kwargs):
    config = SimConfig(**kwargs)
    ro = connect_readonly(db_path)
    try:
        return build_simulation(ro, SETTINGS, config)
    finally:
        ro.close()


def test_constant_book_exact_reward_and_uptime(tmp_path):
    db_path = tmp_path / "book.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=1500)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync", q_bid=10, q_ask=10)
        add_snapshot(conn, 1500, 0.50, q_bid=10, q_ask=10)
    conn.close()

    report = run_sim(db_path)
    assert report.window_start_ms == 0
    assert report.window_end_ms == 1500
    assert len(report.rows) == 1
    row = report.rows[0]
    size = 0.5 * 100 / 0.48
    our_side = 0.25 * size
    share = our_side / (our_side + 10.0)
    assert size == pytest.approx(625 / 6)
    assert row.reward_est_usd == pytest.approx(0.001 * share)
    assert row.reward_est_usd == pytest.approx(0.001 * 125 / 173)
    expected_net = 0.001 * 125 / 173
    assert row.reward_est_usd == pytest.approx(expected_net)
    assert row.realized_spread_pnl_usd == pytest.approx(0.0)
    assert row.inventory_mtm_pnl_usd == pytest.approx(0.0)
    assert row.net_pnl_usd == pytest.approx(expected_net)
    assert row.fills_count == 0
    assert row.observed_hours == pytest.approx(1500 / 3_600_000)
    assert row.quoting_uptime_pct == pytest.approx(100 * 1000 / 1500)
    assert row.two_sided_uptime_pct == pytest.approx(100 * 1000 / 1500)
    assert row.eligible
    assert row.verdict == "insufficient_data"
    assert row.daily_pnl[0].day == "1970-01-01"
    assert row.daily_pnl[0].reward_usd == pytest.approx(expected_net)
    assert row.daily_pnl[0].net_pnl_usd == pytest.approx(expected_net)


def test_same_ms_order_determinism_and_pagination(tmp_path):
    db_path = tmp_path / "order.db"
    conn = connect(db_path)
    market = seed_basic(conn)
    with conn:
        add_event(conn, 0, 1, "disconnected")
        add_event(conn, 0, 1, "resynced", asset_id=market.yes_token)
        add_event(conn, 0, 1, "connected")
        add_event(conn, 0, 1, "market_resolved", asset_id=market.yes_token, detail="Yes")
        add_rate(conn, 0, market.condition_id, 86.4)
        add_trade(conn, 0, 0.50, 10, "BUY", tx="t1")
        for index in range(5):
            add_snapshot(conn, 0, 0.50, reason="sync" if index == 0 else "mid")
    conn.close()

    ro = connect_readonly(db_path)
    market_obj = make_market()
    events_small = list(iter_market_events(ro, market_obj, 0, 10, page_size=1))
    events_big = list(iter_market_events(ro, market_obj, 0, 10, page_size=100))
    ro.close()
    assert events_small == events_big
    kinds = [event.kind for event in events_small if event.ts_ms == 0]
    assert kinds == (
        ["connected", "connected", "reward_rate", "reward_rate", "trade"]
        + ["snapshot"] * 5
        + ["disconnected", "resynced", "market_resolved"]
    )
    keys = [(event.ts_ms, event.priority, event.rowid) for event in events_small]
    assert keys == sorted(keys)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(replay, "PAGE_SIZE", 1)
    try:
        first = run_sim(db_path, hours=0.00001)
        second = run_sim(db_path, hours=0.00001)
    finally:
        monkeypatch.undo()
    assert first == second


def test_page_boundaries_with_equal_ts_keep_all_rows(tmp_path):
    db_path = tmp_path / "pages.db"
    conn = connect(db_path)
    market = seed_basic(conn)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        for index in range(7):
            add_snapshot(conn, 1000, 0.50 + 0.01 * (index % 2))
    conn.close()
    ro = connect_readonly(db_path)
    events_one = list(iter_market_events(ro, market, 0, 1000, page_size=1))
    events_three = list(iter_market_events(ro, market, 0, 1000, page_size=3))
    ro.close()
    snapshots_one = [e for e in events_one if e.kind == "snapshot"]
    snapshots_three = [e for e in events_three if e.kind == "snapshot"]
    assert len(snapshots_one) == 8
    assert snapshots_one == snapshots_three


def test_fill_ties_cancel_latency_and_activation(tmp_path):
    db_path = tmp_path / "ties.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=3000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_rate(conn, 1000, market.condition_id, 0.0)
        add_trade(conn, 499, 0.48, 40, "SELL")
        add_trade(conn, 500, 0.48, 40, "SELL")
        add_trade(conn, 501, 0.48, 40, "SELL")
        add_trade(conn, 1499, 0.48, 40, "SELL")
        add_trade(conn, 1500, 0.48, 40, "SELL")
        add_trade(conn, 1501, 0.48, 40, "SELL")
        add_snapshot(conn, 3000, 0.50)
    conn.close()

    row = run_sim(db_path, inventory_skew=0.0).rows[0]
    assert row.fills_count == 3
    assert row.turnover_usd == pytest.approx(3 * 10 * 0.48)
    assert row.reward_est_usd == pytest.approx(0.0005)
    assert row.realized_spread_pnl_usd == pytest.approx(0.0)
    assert row.inventory_mtm_pnl_usd == pytest.approx(30 * (0.50 - 0.48))
    assert row.net_pnl_usd == pytest.approx(0.6005)


def test_post_only_reject_not_a_fill(tmp_path):
    db_path = tmp_path / "reject.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=1000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 400, 0.44, best_bid=0.43, best_ask=0.45)
        add_snapshot(conn, 1000, 0.44, best_bid=0.43, best_ask=0.45)
    conn.close()

    row = run_sim(db_path).rows[0]
    assert row.post_only_rejects == 1
    assert row.fills_count == 0


def test_snapshot_cross_full_fill_at_our_price(tmp_path):
    db_path = tmp_path / "cross.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=2500)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 1000, 0.46, best_bid=0.45, best_ask=0.47)
        add_snapshot(conn, 2500, 0.46, best_bid=0.45, best_ask=0.47)
    conn.close()

    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.realized_spread_pnl_usd == pytest.approx(0.0)
    assert row.turnover_usd == pytest.approx(50.0)
    expected_mtm = (625 / 6) * (0.46 - 0.48)
    assert row.reward_est_usd == pytest.approx(0.0015)
    assert row.inventory_mtm_pnl_usd == pytest.approx(expected_mtm)
    assert row.net_pnl_usd == pytest.approx(0.0015 + expected_mtm)


def test_trade_partial_through_and_flip_pnl_identity(tmp_path):
    db_path = tmp_path / "trades.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=1300)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 1000, 0.48, 40, "SELL")
        add_trade(conn, 1100, 0.47, 20, "SELL")
        add_trade(conn, 1200, 0.52, 40, "BUY")
        add_trade(conn, 1300, 0.53, 30, "BUY")
    conn.close()

    row = run_sim(db_path).rows[0]
    assert row.fills_count == 4
    assert row.turnover_usd == pytest.approx(30 * 0.48 + 40 * 0.52)
    assert row.reward_est_usd == pytest.approx(0.0008)
    assert row.realized_spread_pnl_usd == pytest.approx(1.2)
    assert row.inventory_mtm_pnl_usd == pytest.approx(0.2)
    assert row.net_pnl_usd == pytest.approx(1.4008)


def test_no_trade_conversion_and_dedupe(tmp_path):
    db_path = tmp_path / "no.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=1200)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(
            conn,
            1000,
            0.48,
            40,
            "SELL",
            asset_id=market.no_token,
        )
        add_trade(
            conn,
            1100,
            0.48,
            40,
            "SELL",
            asset_id=market.yes_token,
            tx="dup",
        )
        add_trade(
            conn,
            1100,
            0.52,
            40,
            "BUY",
            asset_id=market.no_token,
            tx="dup",
        )
    conn.close()

    row = run_sim(db_path).rows[0]
    assert row.fills_count == 2
    assert row.turnover_usd == pytest.approx(10 * 0.52 + 10 * 0.48)
    assert row.reward_est_usd == pytest.approx(0.0007)
    assert row.realized_spread_pnl_usd == pytest.approx(0.4)
    assert row.inventory_mtm_pnl_usd == pytest.approx(0.0)
    assert row.net_pnl_usd == pytest.approx(0.4007)


def test_skew_direction_and_tick_rounding():
    assert floor_to_tick(0.52, 0.01) == pytest.approx(0.52)
    assert floor_to_tick(0.5199999999999999, 0.01) == pytest.approx(0.52)
    assert ceil_to_tick(0.52, 0.01) == pytest.approx(0.52)
    assert ceil_to_tick(0.5200000000000001, 0.01) == pytest.approx(0.52)

    long_skew = skew_shift(100, 0.5, 100, 0.5, 0.02)
    short_skew = skew_shift(-100, 0.5, 100, 0.5, 0.02)
    assert long_skew == pytest.approx(0.005)
    assert short_skew == pytest.approx(-0.005)

    long_bid, long_ask = target_prices(0.50, 0.02, long_skew, 0.001, 0.49, 0.51)
    base_bid, base_ask = target_prices(0.50, 0.02, 0.0, 0.001, 0.49, 0.51)
    assert long_bid == pytest.approx(0.475)
    assert long_ask == pytest.approx(0.515)
    assert long_bid < base_bid
    assert long_ask < base_ask

    short_bid, short_ask = target_prices(0.50, 0.02, short_skew, 0.001, 0.49, 0.51)
    assert short_bid == pytest.approx(0.485)
    assert short_ask == pytest.approx(0.525)
    assert short_bid > base_bid
    assert short_ask > base_ask
    assert infer_tick([0.5, 0.51]) == 0.01
    assert infer_tick([0.5, 0.6]) == 0.01
    assert infer_tick([0.5]) == 0.01
    assert infer_tick([0.501, 0.52]) == 0.001
    assert infer_tick([]) is None


def test_inventory_lock_keeps_only_reducing_side(tmp_path):
    db_path = tmp_path / "lock.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=1800)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 1000, 0.455, best_bid=0.44, best_ask=0.47)
        add_trade(conn, 1600, 0.47, 100, "BUY")
        add_trade(conn, 1700, 0.42, 100, "SELL")
    conn.close()

    row = run_sim(db_path, max_inventory_pct=0.1, latency_ms=500).rows[0]
    assert row.fills_count == 2
    assert row.turnover_usd == pytest.approx((20 / 0.48) * 0.48 + 25 * 0.47)
    assert row.realized_spread_pnl_usd == pytest.approx((0.47 - 0.48) * 25)


def test_gap_cap_stops_reward_and_freezes_orders(tmp_path):
    db_path = tmp_path / "gap.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=20_000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 20_000, 0.50)
    conn.close()

    row = run_sim(db_path, max_snapshot_gap_ms=10_000).rows[0]
    assert row.reward_est_usd == pytest.approx(0.001 * 9.5)
    assert row.observed_hours == pytest.approx(10_000 / 3_600_000)
    assert row.quoting_uptime_pct == pytest.approx(95.0)
    assert row.fills_count == 0


def test_backdated_disconnect_ignores_stale_snapshots(tmp_path):
    db_path = tmp_path / "backdated.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=1000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_event(conn, 400, 1, "disconnected", detail="stale")
        add_snapshot(conn, 600, 0.45, best_bid=0.44, best_ask=0.46)
        add_snapshot(conn, 1000, 0.45, best_bid=0.44, best_ask=0.46)
    conn.close()

    row = run_sim(db_path).rows[0]
    assert row.fills_count == 0
    assert row.observed_hours == pytest.approx(400 / 3_600_000)


def test_disconnected_with_lower_rowid_than_connected_is_ignored(tmp_path):
    db_path = tmp_path / "lower.db"
    conn = connect(db_path)
    seed_basic(conn, connected_ts=100, end_ms=1200)
    with conn:
        conn.execute(
            "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
            "VALUES (?, ?, ?, ?, ?)",
            (1000, 1, "disconnected", None, None),
        )
        conn.execute(
            "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
            "VALUES (?, ?, ?, ?, ?)",
            (100, 1, "connected", None, None),
        )
        add_snapshot(conn, 100, 0.50, reason="sync")
        add_snapshot(conn, 1200, 0.45, best_bid=0.44, best_ask=0.46)
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1


def test_outage_return_beyond_order_fills_remaining(tmp_path):
    db_path = tmp_path / "outage.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=2500)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_event(conn, 1000, 1, "disconnected", detail="stale")
        add_snapshot(conn, 1500, 0.50)
        add_event(conn, 2000, 1, "connected")
        add_snapshot(
            conn,
            2500,
            0.46,
            best_bid=0.45,
            best_ask=0.47,
            reason="sync",
        )
    conn.close()

    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.turnover_usd == pytest.approx(50.0)
    assert row.inventory_mtm_pnl_usd == pytest.approx((625 / 6) * (0.46 - 0.48))


def test_outage_return_not_beyond_order_cancels_without_fill(tmp_path):
    db_path = tmp_path / "outage_cancel.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=2500)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_event(conn, 1000, 1, "disconnected", detail="stale")
        add_event(conn, 2000, 1, "connected")
        add_snapshot(conn, 2500, 0.52, best_bid=0.51, best_ask=0.53, reason="sync")
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 0


def test_kill_switch_fires_once_and_never_quotes_again(tmp_path):
    db_path = tmp_path / "kill.db"
    conn = connect(db_path)
    end_ms = 12 * 3_600_000
    seed_basic(conn, end_ms=end_ms)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 1000, 0.46, best_bid=0.45, best_ask=0.47)
        add_snapshot(conn, 2000, 0.28, best_bid=0.27, best_ask=0.29)
        add_snapshot(conn, 4000, 0.25, best_bid=0.24, best_ask=0.26)
        add_trade(conn, 4000, 0.48, 100, "BUY")
        add_snapshot(conn, end_ms, 0.25, best_bid=0.24, best_ask=0.26)
    conn.close()

    row = run_sim(
        db_path,
        max_inventory_pct=0.25,
        max_drawdown_pct=0.10,
        max_snapshot_gap_ms=50_000_000,
    ).rows[0]
    assert row.kill_switch_hits == 1
    assert row.kill_switch_ts_ms == 2000
    assert row.fills_count == 1
    assert row.max_drawdown_usd == pytest.approx((625 / 6) * (0.48 - 0.25))
    assert row.verdict == "no_go"


def test_reward_requires_size_and_spread(tmp_path):
    db_path = tmp_path / "size.db"
    conn = connect(db_path)
    market = make_market(min_size=150.0)
    seed_basic(conn, market=market, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync", q_bid=10, q_ask=10)
        add_trade(conn, 1000, 0.48, 500, "SELL")
        add_snapshot(conn, 2000, 0.50, q_bid=10, q_ask=10)
    conn.close()
    row = run_sim(db_path).rows[0]
    expected = 0.0005 * (15 / 19) + 0.001 * (5 / 9)
    assert row.fills_count == 1
    assert row.reward_est_usd == pytest.approx(expected)

    spread_db = tmp_path / "spread.db"
    conn = connect(spread_db)
    market = make_market()
    seed_basic(conn, market=market, end_ms=1500)
    conn.execute(
        "UPDATE markets SET max_incentive_spread = ? WHERE condition_id = ?",
        (0.01, market.condition_id),
    )
    conn.execute(
        "UPDATE reward_rates SET max_incentive_spread = ? WHERE condition_id = ?",
        (0.01, market.condition_id),
    )
    conn.commit()
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync", q_bid=10, q_ask=10)
        add_snapshot(conn, 1500, 0.50, q_bid=10, q_ask=10)
    conn.close()
    spread_row = run_sim(spread_db).rows[0]
    assert spread_row.quoting_uptime_pct > 0
    assert spread_row.reward_est_usd == 0.0


def test_market_below_min_size_is_ineligible(tmp_path):
    db_path = tmp_path / "ineligible.db"
    conn = connect(db_path)
    market = make_market(min_size=300.0)
    seed_basic(conn, market=market, end_ms=1000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 1000, 0.50)
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.eligible is False
    assert row.reason == "below_min_size"
    assert row.fills_count == 0


def test_tick_size_change_overrides_inferred_tick(tmp_path):
    db_path = tmp_path / "tick.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=1000)
    with conn:
        add_event(conn, 0, 1, "tick_size_change", asset_id=market.yes_token, detail="0.05")
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 501, 0.45, 40, "SELL")
        add_trade(conn, 502, 0.55, 40, "BUY")
        add_snapshot(conn, 1000, 0.50)
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 2
    assert row.turnover_usd == pytest.approx(10 * 0.45 + 10 * 0.55)


def test_market_selection_latest_rate_tie_and_slug(tmp_path):
    db_path = tmp_path / "select.db"
    conn = connect(db_path)
    markets = [
        make_market("c1", reward=10, slug="slug-one"),
        make_market("c2", reward=10, slug="slug-two"),
        make_market("c3", reward=50, slug="slug-three"),
    ]
    with conn:
        upsert_markets(conn, markets, 0)
        add_session(conn, 1, ["c1", "c2", "c3"], 0, 1000)
        add_event(conn, 0, 1, "connected")
        add_rate(conn, 0, "c1", 10)
        add_rate(conn, 500, "c1", 100)
        add_rate(conn, 0, "c2", 20)
        add_rate(conn, 0, "c3", 50)
        for market in markets:
            add_snapshot(conn, 0, 0.50, reason="sync", condition_id=market.condition_id)
    chosen = select_markets(conn, None, 0, 1000, 2)
    assert [market.condition_id for market in chosen] == ["c1", "c3"]
    assert select_markets(conn, "slug-two", 0, 1000, 2)[0].condition_id == "c2"
    assert select_markets(conn, "c3", 0, 1000, 2)[0].condition_id == "c3"
    conn.close()


def test_reward_not_earned_while_unhealthy(tmp_path):
    db_path = tmp_path / "unhealthy.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=3000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_event(conn, 1000, 1, "disconnected", detail="stale")
        add_event(conn, 2000, 1, "connected")
        add_snapshot(conn, 3000, 0.50, reason="sync")
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.reward_est_usd == pytest.approx(0.001 * 0.5)
    assert row.observed_hours == pytest.approx(1000 / 3_600_000)


def test_ledger_flip_identity_liquidation_and_markouts():
    ledger = Ledger()
    ledger.set_mark(0, 0.40)
    ledger.record_fill(1, "buy", 0.40, 100, 0.40)
    ledger.add_reward_interval(2, 1002, 0.001)
    ledger.set_mark(2000, 0.50)
    ledger.record_fill(3000, "sell", 0.50, 150, 0.50)
    ledger.set_mark(4000, 0.45)
    assert ledger.q == pytest.approx(-50)
    assert ledger.avg == pytest.approx(0.50)
    assert ledger.realized == pytest.approx(10.0)
    assert ledger.mtm == pytest.approx(2.5)
    assert ledger.reward == pytest.approx(1.0)
    assert ledger.realized + ledger.mtm + ledger.reward == pytest.approx(13.5)
    assert ledger.turnover == pytest.approx(100 * 0.40 + 150 * 0.50)

    long_ledger = Ledger()
    long_ledger.record_fill(0, "buy", 0.40, 100, 0.40)
    pnl, short = long_ledger.liquidation_pnl([(0.45, 40), (0.42, 30)], [], 0.40)
    assert pnl == pytest.approx((0.45 - 0.40) * 40 + (0.42 - 0.40) * 60)
    assert short is True
    pnl_full, short_full = long_ledger.liquidation_pnl([(0.45, 100)], [], 0.40)
    assert pnl_full == pytest.approx(5.0)
    assert short_full is False

    short_ledger = Ledger()
    short_ledger.record_fill(0, "sell", 0.60, 100, 0.60)
    pnl_short, short_flag = short_ledger.liquidation_pnl([], [(0.55, 20), (0.58, 50)], 0.60)
    assert pnl_short == pytest.approx((0.60 - 0.55) * 20 + (0.60 - 0.58) * 80)
    assert short_flag is True

    mark = Ledger()
    mark.record_fill(1000, "buy", 0.48, 10, 0.50)
    mark.resolve_markout(0, 30, 0.45)
    mark.resolve_markout(0, 60, 0.47)
    assert mark.adverse_selection_30s_usd == pytest.approx(-0.5)
    assert mark.adverse_selection_60s_usd == pytest.approx(-0.3)
    assert mark.markout_vs_fill_30s_usd == pytest.approx(-0.3)
    assert mark.markout_vs_fill_60s_usd == pytest.approx(-0.1)

    sell_mark = Ledger()
    sell_mark.record_fill(1000, "sell", 0.52, 10, 0.50)
    sell_mark.resolve_markout(0, 30, 0.47)
    assert sell_mark.adverse_selection_30s_usd == pytest.approx(0.3)
    assert sell_mark.markout_vs_fill_30s_usd == pytest.approx(0.5)
    sell_mark.mark_remaining_missing()
    assert sell_mark.markouts_missing_30s == 0
    assert sell_mark.markouts_missing_60s == 1


def test_engine_markouts_signed_and_window_missing(tmp_path):
    db_path = tmp_path / "markouts.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=62_000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 1000, 0.48, 40, "SELL")
        add_rate(conn, 2000, market.condition_id, 0.0)
        add_snapshot(conn, 30_000, 0.45, best_bid=0.44, best_ask=0.46)
        add_snapshot(conn, 60_000, 0.47, best_bid=0.46, best_ask=0.48)
        add_snapshot(conn, 62_000, 0.47, best_bid=0.46, best_ask=0.48)
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.adverse_selection_30s_usd == pytest.approx(-0.5)
    assert row.adverse_selection_60s_usd == pytest.approx(-0.3)
    assert row.markout_vs_fill_30s_usd == pytest.approx(-0.3)
    assert row.markout_vs_fill_60s_usd == pytest.approx(-0.1)
    assert row.markouts_missing_30s == 0
    assert row.markouts_missing_60s == 0

    missing_db = tmp_path / "missing.db"
    conn = connect(missing_db)
    seed_basic(conn, end_ms=21_000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 1000, 0.48, 40, "SELL")
        add_snapshot(conn, 21_000, 0.50)
    conn.close()
    missing_row = run_sim(missing_db).rows[0]
    assert missing_row.fills_count == 1
    assert missing_row.markouts_missing_30s == 1
    assert missing_row.markouts_missing_60s == 1


def test_engine_markouts_missing_when_unhealthy_at_horizon(tmp_path):
    db_path = tmp_path / "markout_unhealthy.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=70_000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 1000, 0.48, 40, "SELL")
        add_event(conn, 25_000, 1, "disconnected", detail="stale")
        add_event(conn, 70_000, 1, "connected")
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.markouts_missing_30s == 1
    assert row.markouts_missing_60s == 1


def _base_metrics(**overrides):
    defaults = {
        "eligible": True,
        "reason": None,
        "observed_hours": 72.0,
        "reward_est_usd": 144.0,
        "realized_spread_pnl_usd": 80.0,
        "inventory_mtm_pnl_usd": 20.0,
        "liquidation_pnl_usd": 10.0,
        "liquidation_depth_short": False,
        "net_pnl_usd": 244.0,
        "net_liquidation_pnl_usd": 234.0,
        "worst_net_usd": 234.0,
        "max_drawdown_usd": 10.0,
        "fills_count": 2,
        "post_only_rejects": 0,
        "turnover_usd": 100.0,
        "quoting_uptime_pct": 90.0,
        "two_sided_uptime_pct": 80.0,
        "kill_switch_hits": 0,
        "kill_switch_ts_ms": None,
        "adverse_selection_30s_usd": -1.0,
        "adverse_selection_60s_usd": -2.0,
        "markout_vs_fill_30s_usd": 0.0,
        "markout_vs_fill_60s_usd": 0.0,
        "markouts_missing_30s": 0,
        "markouts_missing_60s": 0,
        "daily_pnl": (
            DailyPnl("2026-01-01", 100.0, 48.0, 40.0, 12.0),
            DailyPnl("2026-01-02", 80.0, 48.0, 30.0, 2.0),
            DailyPnl("2026-01-03", 64.0, 48.0, 10.0, 6.0),
        ),
    }
    defaults.update(overrides)
    return MarketMetrics(**defaults)


def test_verdict_branches():
    metrics = _base_metrics()
    verdict, reasons = decide_verdict(
        metrics,
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "go"
    assert reasons == ("all go rules met",)

    verdict, _ = decide_verdict(
        replace(metrics, observed_hours=11.9),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "insufficient_data"

    verdict, reasons = decide_verdict(
        _base_metrics(eligible=False, reason="below_min_size"),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "no_go"
    assert any("ineligible" in reason for reason in reasons)

    verdict, _ = decide_verdict(
        _base_metrics(worst_net_usd=0.0),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "no_go"

    verdict, _ = decide_verdict(
        _base_metrics(kill_switch_hits=1),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=True,
        consolidated=False,
    )
    assert verdict == "no_go"

    verdict, reasons = decide_verdict(
        _base_metrics(kill_switch_hits=1),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=True,
        consolidated=True,
    )
    assert verdict == "marginal"
    assert any("kill switch" in reason for reason in reasons)

    verdict, reasons = decide_verdict(
        _base_metrics(observed_hours=24.0, reward_est_usd=48.0),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "marginal"
    assert any("need 72 h" in reason for reason in reasons)

    verdict, reasons = decide_verdict(
        metrics,
        capital=200,
        min_hours_observed=12,
        stress_worst_net=None,
        stress_ran=False,
        killed=False,
        consolidated=False,
    )
    assert verdict == "marginal"
    assert any("stress not run" in reason for reason in reasons)

    verdict, _ = decide_verdict(
        metrics,
        capital=200,
        min_hours_observed=12,
        stress_worst_net=0.0,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "marginal"

    bad_days = (
        DailyPnl("2026-01-01", 100.0, 48.0, 40.0, 12.0),
        DailyPnl("2026-01-02", -10.0, 48.0, 30.0, -88.0),
        DailyPnl("2026-01-03", 0.0, 48.0, 10.0, -58.0),
    )
    verdict, reasons = decide_verdict(
        replace(metrics, daily_pnl=bad_days),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "marginal"
    assert any("UTC days positive" in reason for reason in reasons)

    verdict, reasons = decide_verdict(
        replace(metrics, worst_net_usd=2.0),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "marginal"
    assert any("worst net per day" in reason for reason in reasons)

    verdict, reasons = decide_verdict(
        replace(metrics, reward_est_usd=2.0),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "marginal"
    assert any("reward" in reason for reason in reasons)

    verdict, reasons = decide_verdict(
        replace(metrics, liquidation_depth_short=True),
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
    )
    assert verdict == "marginal"
    assert any("liquidation depth short" in reason for reason in reasons)


def test_stress_scenarios_config():
    config = SimConfig(stress=True, latency_ms=400, queue_capture_ratio=0.25)
    scenarios = build_scenarios(config)
    assert [scenario.name for scenario in scenarios] == [
        "base",
        STRESS_LOW_NAME,
        STRESS_HIGH_NAME,
    ]
    low, high = scenarios[1], scenarios[2]
    assert low.latency_ms == 800
    assert low.competition_multiplier == 2.0
    assert low.queue_capture_ratio == pytest.approx(0.125)
    assert high.queue_capture_ratio == pytest.approx(0.5)
    capped = build_scenarios(SimConfig(stress=True, queue_capture_ratio=0.8))
    assert capped[2].queue_capture_ratio == pytest.approx(1.0)
    with pytest.raises(ValueError):
        SimConfig(capital=0)
    with pytest.raises(ValueError):
        SimConfig(queue_capture_ratio=1.1)
    with pytest.raises(ValueError):
        SimConfig(spread_fraction=1.0)


def test_cli_empty_unknown_missing_stress_and_exports(tmp_path, monkeypatch):
    empty_db = tmp_path / "empty.db"
    connect(empty_db).close()
    monkeypatch.setenv("DB_PATH", str(empty_db))
    result = CliRunner().invoke(cli_module.app, ["simulate"])
    assert result.exit_code == 0, result.output
    assert "No recorded market data" in result.output
    assert "Traceback" not in result.output

    unknown = CliRunner().invoke(cli_module.app, ["simulate", "--market", "nope"])
    assert unknown.exit_code == 1
    assert "Unknown market" in unknown.output

    db_path = tmp_path / "cli.db"
    conn = connect(db_path)
    market = make_market("c1", slug="=SUM(A1)")
    seed_basic(conn, market=market, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 2000, 0.50)
    conn.close()
    monkeypatch.setenv("DB_PATH", str(db_path))
    csv_path = tmp_path / "out" / "sim.csv"
    json_path = tmp_path / "out" / "sim.json"
    result = CliRunner().invoke(
        cli_module.app,
        [
            "simulate",
            "--capital",
            "200",
            "--stress",
            "--csv",
            str(csv_path),
            "--json",
            str(json_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rewards and PnL" in result.output
    assert "Reward $" in result.output
    assert "Realized $" in result.output
    assert "MTM $" in result.output
    assert "Liq $" in result.output
    assert "AS 30s $" in result.output
    assert "AS 60s $" in result.output
    assert "Net $" in result.output
    assert "MaxDD $" in result.output
    assert "Fills" in result.output
    assert "Turnover $" in result.output
    assert "Quote %" in result.output
    assert "Kill" in result.output
    assert "Verdict" in result.output
    assert "Stress worst net" in result.output
    assert "Assumptions:" in result.output

    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["condition_id"] == "c1"
    assert rows[0]["slug"] == "'=SUM(A1)"
    assert float(rows[0]["reward_est_usd"]) == pytest.approx(0.0015)
    assert rows[0]["verdict"] == "insufficient_data"
    assert rows[0]["reasons"].startswith("observed")
    assert float(rows[0]["stress_worst_net_usd"]) > 0
    assert "stress_queue_halved_worst_net_usd" in rows[0]
    assert "stress_queue_doubled_worst_net_usd" in rows[0]

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["config"]["capital"] == 200.0
    assert payload["config"]["stress"] is True
    assert len(payload["scenarios"]) == 3
    assert payload["scenarios"][0]["name"] == "base"
    assert payload["scenarios"][1]["name"] == STRESS_LOW_NAME
    assert len(payload["rows"]) == 1
    row = payload["rows"][0]
    assert row["condition_id"] == "c1"
    assert row["reasons"] == ["observed 0.00 h, need 12 h"]
    assert len(row["daily_pnl"]) >= 1
    assert row["daily_pnl"][0]["day"] == "1970-01-01"
    assert set(row["stress_results"]) == {STRESS_LOW_NAME, STRESS_HIGH_NAME}
    assert payload["consolidated"]["markets"] == 1
    assert payload["consolidated"]["max_drawdown_upper_bound"] is True
    assert payload["consolidated"]["reasons"] == ["observed 0.00 h, need 12 h"]


def test_cli_missing_db_and_invalid_ranges(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "missing.db"))
    result = CliRunner().invoke(cli_module.app, ["simulate"])
    assert result.exit_code == 1
    assert "No database" in result.output
    assert "Traceback" not in result.output

    db_path = tmp_path / "range.db"
    connect(db_path).close()
    monkeypatch.setenv("DB_PATH", str(db_path))
    bad = CliRunner().invoke(cli_module.app, ["simulate", "--capital", "-1"])
    assert bad.exit_code == 1
    assert "capital" in bad.output


def test_readonly_database_unchanged_writes_refused_and_wal_writer(tmp_path):
    db_path = tmp_path / "ro.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 2000, 0.50)
    conn.close()
    original = db_path.read_bytes()

    writer = connect(db_path)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute(
        "INSERT INTO reward_rates "
        "(ts_ms, condition_id, reward_daily_usd, min_incentive_size, max_incentive_spread) "
        "VALUES (999999, 'c1', 1.0, 10.0, 0.04)"
    )
    try:
        ro = connect_readonly(db_path)
        try:
            with pytest.raises(sqlite3.OperationalError):
                ro.execute(
                    "INSERT INTO reward_rates "
                    "(ts_ms, condition_id, reward_daily_usd, min_incentive_size, "
                    "max_incentive_spread) VALUES (1, 'c1', 1.0, 10.0, 0.04)"
                )
            report = build_simulation(ro, SETTINGS, SimConfig(hours=1))
            assert len(report.rows) == 1
            assert report.rows[0].reward_est_usd == pytest.approx(0.0015)
        finally:
            ro.close()
    finally:
        writer.rollback()
        writer.close()
    assert db_path.read_bytes() == original


def test_no_network_during_run_and_no_network_imports(tmp_path, monkeypatch):
    db_path = tmp_path / "net.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 2000, 0.50)
    conn.close()

    def fail_connect(*args, **kwargs):
        raise AssertionError("network connection attempted")

    monkeypatch.setattr(socket.socket, "connect", fail_connect)
    report = run_sim(db_path)
    assert len(report.rows) == 1

    simulator_dir = Path(__file__).resolve().parents[1] / "src" / "polymarket_mm" / "simulator"
    banned = {"httpx", "websockets", "polymarket_mm.client", "polymarket_mm.scanner"}
    for path in simulator_dir.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == item or alias.name.startswith(item + ".") for item in banned
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module == item or node.module.startswith(item + ".") for item in banned
                )


def test_render_fits_120_and_totals_union_hours(tmp_path):
    db_path = tmp_path / "render.db"
    conn = connect(db_path)
    first = make_market("c1", slug="market-one")
    second = make_market("c2", slug="market-two")
    with conn:
        upsert_markets(conn, [first, second], 0)
        add_session(conn, 1, ["c1"], 0, 2000)
        add_session(conn, 2, ["c2"], 1000, 3000)
        add_event(conn, 0, 1, "connected")
        add_event(conn, 1000, 2, "connected")
        add_rate(conn, 0, "c1")
        add_rate(conn, 1000, "c2")
        add_snapshot(conn, 0, 0.50, reason="sync", session_id=1, condition_id="c1")
        add_snapshot(conn, 2000, 0.50, session_id=1, condition_id="c1")
        add_snapshot(conn, 1000, 0.50, reason="sync", session_id=2, condition_id="c2")
        add_snapshot(conn, 3000, 0.50, session_id=2, condition_id="c2")
    conn.close()
    report = run_sim(db_path, stress=True)
    assert report.consolidated is not None
    assert report.consolidated.observed_hours == pytest.approx(3000 / 3_600_000)
    assert report.consolidated.markets == 2
    assert report.consolidated.max_drawdown_upper_bound is True
    output = StringIO()
    Console(file=output, width=120, force_terminal=False).print(
        render_report(report),
        soft_wrap=True,
    )
    text = output.getvalue()
    lines = text.splitlines()
    assert "TOTAL" in text
    assert "Verdict reasons:" in text
    assert max(len(line) for line in lines) <= 120


def test_pending_new_survives_drop_until_activation_then_frozen_and_filled(tmp_path):
    db_path = tmp_path / "pending_drop.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=3000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_event(conn, 200, 1, "disconnected", detail="stale")
        add_event(conn, 1200, 1, "connected")
        add_snapshot(conn, 1500, 0.46, best_bid=0.45, best_ask=0.47, reason="sync")
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.turnover_usd == pytest.approx(50.0)
    assert row.realized_spread_pnl_usd == pytest.approx(0.0)
    assert row.inventory_mtm_pnl_usd == pytest.approx((625 / 6) * (0.46 - 0.48))


def test_pending_new_recovers_before_activation_as_normal_order(tmp_path):
    db_path = tmp_path / "pending_recover.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=1000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_event(conn, 100, 1, "disconnected", detail="stale")
        add_event(conn, 300, 1, "connected")
        add_snapshot(conn, 300, 0.50, reason="sync")
        add_trade(conn, 700, 0.48, 40, "SELL")
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.turnover_usd == pytest.approx(10 * 0.48)


@pytest.mark.parametrize(
    "winner, expected_adverse, expected_vs_fill, expected_missing",
    [
        ("yes", 5.0, 5.2, 0),
        ("no", -5.0, -4.8, 0),
        ("unknown", 0.0, 0.0, 1),
    ],
)
def test_markouts_after_market_resolved_use_resolved_mark(
    tmp_path, winner, expected_adverse, expected_vs_fill, expected_missing
):
    db_path = tmp_path / f"resolved_markout_{winner}.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=70_000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 1000, 0.48, 40, "SELL")
        if winner == "yes":
            add_event(conn, 5000, 1, "market_resolved", asset_id=market.yes_token, detail="Yes")
        elif winner == "no":
            add_event(conn, 5000, 1, "market_resolved", asset_id=market.no_token, detail="No")
        else:
            add_event(conn, 5000, 1, "market_resolved")
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.adverse_selection_30s_usd == pytest.approx(expected_adverse)
    assert row.adverse_selection_60s_usd == pytest.approx(expected_adverse)
    assert row.markout_vs_fill_30s_usd == pytest.approx(expected_vs_fill)
    assert row.markout_vs_fill_60s_usd == pytest.approx(expected_vs_fill)
    assert row.markouts_missing_30s == expected_missing
    assert row.markouts_missing_60s == expected_missing


def test_reducing_side_below_min_size_and_no_requote_churn(tmp_path):
    db_path = tmp_path / "reduce_small.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.94, best_bid=0.93, best_ask=0.95, reason="sync")
        add_trade(conn, 600, 0.96, 4, "BUY")
        add_snapshot(conn, 1200, 0.94, best_bid=0.93, best_ask=0.95)
        add_snapshot(conn, 1300, 0.94, best_bid=0.93, best_ask=0.95)
        add_trade(conn, 1800, 0.92, 100, "SELL")
    conn.close()
    row = run_sim(db_path, max_inventory_pct=0.005).rows[0]
    assert row.fills_count == 2
    assert row.turnover_usd == pytest.approx(1 * 0.96 + (1 + 1 / 0.92) * 0.92)
    assert row.realized_spread_pnl_usd == pytest.approx(0.04)
    assert row.inventory_mtm_pnl_usd == pytest.approx((1 + 1 / 0.92 - 1) * (0.94 - 0.92))


def test_inventory_cap_below_min_size_marks_market_ineligible(tmp_path):
    db_path = tmp_path / "cap_small.db"
    conn = connect(db_path)
    market = make_market(min_size=100.0)
    seed_basic(conn, market=market, end_ms=1000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 1000, 0.50)
    conn.close()
    row = run_sim(db_path, max_inventory_pct=0.2).rows[0]
    assert row.eligible is False
    assert row.reason == "inventory_cap_below_min_size"
    assert row.fills_count == 0


def test_market_always_outside_edge_is_ineligible_and_left_out_of_totals(tmp_path):
    db_path = tmp_path / "edge_always.db"
    conn = connect(db_path)
    markets = [make_market("c1"), make_market("c2"), make_market("c3")]
    with conn:
        upsert_markets(conn, markets, 0)
        add_session(conn, 1, ["c1", "c2", "c3"], 0, 1500)
        add_event(conn, 0, 1, "connected")
        for market, mid in zip(markets, (0.50, 0.03, 0.97), strict=True):
            add_rate(conn, 0, market.condition_id)
            add_snapshot(conn, 0, mid, reason="sync", condition_id=market.condition_id)
            add_snapshot(conn, 1500, mid, condition_id=market.condition_id)
    conn.close()
    report = run_sim(db_path)
    rows = {row.condition_id: row for row in report.rows}
    assert rows["c1"].eligible is True
    for condition_id in ("c2", "c3"):
        assert rows[condition_id].eligible is False
        assert rows[condition_id].reason == "never_quoted_edge"
        assert rows[condition_id].quoting_uptime_pct == 0.0
        assert rows[condition_id].reward_est_usd == 0.0
    consolidated = report.consolidated
    assert consolidated is not None
    assert consolidated.markets == 1
    assert consolidated.excluded_markets == 2
    assert consolidated.capital_usd == pytest.approx(200.0)


def test_market_outside_edge_for_part_of_window_stays_eligible(tmp_path):
    db_path = tmp_path / "edge_part.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.03, reason="sync")
        add_snapshot(conn, 1000, 0.50)
        add_snapshot(conn, 2000, 0.50)
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.eligible is True
    assert row.reason is None
    # Quotes go out at 1000 and become active after 500 ms of latency.
    assert row.quoting_uptime_pct == pytest.approx(100 * 500 / 2000)


def test_requote_when_max_spread_changes_price(tmp_path):
    db_path = tmp_path / "spread_change.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_rate(conn, 1000, market.condition_id, 86.4, 10.0, 0.08)
        add_trade(conn, 1600, 0.46, 40, "SELL")
        add_trade(conn, 1601, 0.54, 40, "BUY")
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 2
    assert row.turnover_usd == pytest.approx(10 * 0.46 + 10 * 0.54)


def test_requote_when_order_price_off_new_tick_grid(tmp_path):
    db_path = tmp_path / "tick_change.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=2000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_event(conn, 1000, 1, "tick_size_change", asset_id=market.yes_token, detail="0.05")
        add_trade(conn, 1600, 0.45, 40, "SELL")
    conn.close()
    row = run_sim(db_path, requote_ticks=100).rows[0]
    assert row.fills_count == 1
    assert row.turnover_usd == pytest.approx(10 * 0.45)


@pytest.mark.parametrize(
    "asset_kind, detail, expected_mark",
    [
        ("yes", None, 1.0),
        ("no", None, 0.0),
        (None, "Yes", 1.0),
        (None, "No", 0.0),
    ],
)
def test_load_initial_state_prewindow_resolved_mark(tmp_path, asset_kind, detail, expected_mark):
    db_path = tmp_path / f"prewindow_{asset_kind}_{detail}.db"
    conn = connect(db_path)
    market = make_market()
    asset = (
        market.yes_token if asset_kind == "yes" else market.no_token if asset_kind == "no" else None
    )
    with conn:
        upsert_markets(conn, [market], 0)
        add_session(conn, 1, [market.condition_id], 0, 1000)
        add_event(conn, 0, 1, "connected")
        add_event(conn, 100, 1, "market_resolved", asset_id=asset, detail=detail)
    initial = load_initial_state(conn, market, 200, 1000)
    conn.close()
    assert initial.resolved is True
    assert initial.resolved_mark == expected_mark


def test_prewindow_resolved_engine_never_quotes_or_earns(tmp_path):
    db_path = tmp_path / "prewindow_engine.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=10_000_000)
    with conn:
        add_event(conn, 0, 1, "market_resolved", asset_id=market.yes_token, detail="Yes")
        add_snapshot(conn, 7_000_000, 0.50, reason="sync")
        add_snapshot(conn, 10_000_000, 0.50)
        add_trade(conn, 8_000_000, 0.48, 40, "SELL")
    conn.close()
    row = run_sim(db_path, hours=1).rows[0]
    assert row.fills_count == 0
    assert row.turnover_usd == 0.0
    assert row.reward_est_usd == 0.0
    assert row.observed_hours == 0.0


def test_paged_readers_use_index_and_no_temp_b_tree(tmp_path):
    db_path = tmp_path / "plan.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=10)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 2, 0.50)
        add_trade(conn, 1, 0.50, 10, "BUY")
        add_rate(conn, 0, market.condition_id, 86.4)
    conn.close()

    class RecordingConnection:
        def __init__(self, inner):
            self.inner = inner
            self.calls = []

        def execute(self, sql, params=()):
            self.calls.append((sql, tuple(params)))
            return self.inner.execute(sql, params)

    ro = connect_readonly(db_path)
    recorder = RecordingConnection(ro)
    try:
        list(iter_market_events(recorder, market, 0, 10, page_size=1))
        paged_calls = [
            (sql, params)
            for sql, params in recorder.calls
            if "ORDER BY ts_ms, rowid LIMIT ?" in sql
            and any(
                f"FROM {table} " in sql
                for table in (
                    "book_snapshots",
                    "trades",
                    "reward_rates",
                    "feed_events",
                )
            )
        ]
        tables = set()
        next_page_tables = set()
        for sql, params in paged_calls:
            table = sql.split(" FROM ")[1].split()[0]
            tables.add(table)
            if "ts_ms >= ?" in sql and "ts_ms <= ?" in sql:
                next_page_tables.add(table)
            plan = ro.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
            details = " ".join(str(row["detail"]) for row in plan)
            expected_index = {
                "book_snapshots": "ix_snapshots",
                "trades": "ix_trades",
                "reward_rates": "ix_rates",
                "feed_events": "ix_feed_events",
            }[table]
            assert expected_index in details
            assert "ts_ms" in details
            assert "TEMP B-TREE" not in details
        assert tables == {"book_snapshots", "trades", "reward_rates", "feed_events"}
        assert next_page_tables == tables
    finally:
        ro.close()


def test_daily_pnl_includes_fill_at_window_end_midnight(tmp_path):
    db_path = tmp_path / "midnight.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=DAY)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, DAY, 0.46, best_bid=0.45, best_ask=0.47)
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert [entry.day for entry in row.daily_pnl] == ["1970-01-01", "1970-01-02"]
    assert row.daily_pnl[0].reward_usd == pytest.approx(0.0595)
    assert row.daily_pnl[0].net_pnl_usd == pytest.approx(0.0595)
    assert row.daily_pnl[1].inventory_mtm_pnl_usd == pytest.approx((625 / 6) * (0.46 - 0.48))
    assert row.daily_pnl[1].net_pnl_usd == pytest.approx((625 / 6) * (0.46 - 0.48))
    assert sum(entry.net_pnl_usd for entry in row.daily_pnl) == pytest.approx(row.net_pnl_usd)


def test_verdict_day_count_only_healthy_days(tmp_path):
    db_path = tmp_path / "day_count.db"
    conn = connect(db_path)
    seed_basic(conn, end_ms=3 * DAY)
    with conn:
        add_event(conn, 3 * DAY, 1, "disconnected", detail="stale")
        add_session(conn, 2, [], 5 * DAY, 6 * DAY)
        add_snapshot(conn, 0, 0.50, reason="sync")
    conn.close()
    row = run_sim(db_path, max_snapshot_gap_ms=4 * DAY).rows[0]
    assert report_days(row) == ["1970-01-01", "1970-01-02", "1970-01-03"]
    assert all(entry.net_pnl_usd > 0 for entry in row.daily_pnl)
    assert row.reasons == ("stress not run",)
    assert row.verdict == "marginal"


def report_days(row):
    return [entry.day for entry in row.daily_pnl]


def test_consolidated_excludes_ineligible_market_from_capital_and_verdict(tmp_path):
    db_path = tmp_path / "mixed.db"
    conn = connect(db_path)
    eligible = make_market("c1")
    ineligible = make_market("c2", min_size=300.0)
    end_ms = 13 * 3_600_000
    with conn:
        upsert_markets(conn, [eligible, ineligible], 0)
        add_session(conn, 1, ["c1", "c2"], 0, end_ms)
        add_event(conn, 0, 1, "connected")
        add_rate(conn, 0, "c1", 86.4, 10.0, 0.04)
        add_rate(conn, 0, "c2", 86.4, 300.0, 0.04)
        add_snapshot(conn, 0, 0.50, reason="sync", condition_id="c1")
        add_snapshot(conn, end_ms, 0.50, condition_id="c1")
        add_snapshot(conn, 0, 0.50, reason="sync", condition_id="c2")
        add_snapshot(conn, end_ms, 0.50, condition_id="c2")
    conn.close()
    report = run_sim(db_path, max_snapshot_gap_ms=60_000_000)
    assert report.consolidated is not None
    consolidated = report.consolidated
    assert consolidated.verdict == "marginal"
    assert consolidated.capital_usd == pytest.approx(200.0)
    assert consolidated.markets == 1
    assert consolidated.excluded_markets == 1
    assert any(
        "1 ineligible market excluded from totals" in reason for reason in consolidated.reasons
    )
    output = StringIO()
    Console(file=output, width=140, force_terminal=False).print(
        render_report(report), soft_wrap=True
    )
    assert "1 ineligible excluded" in output.getvalue()


def test_consolidated_all_ineligible_is_no_go(tmp_path):
    db_path = tmp_path / "all_bad.db"
    conn = connect(db_path)
    first = make_market("c1", min_size=300.0)
    second = make_market("c2", min_size=300.0)
    with conn:
        upsert_markets(conn, [first, second], 0)
        add_session(conn, 1, ["c1", "c2"], 0, 1000)
        add_event(conn, 0, 1, "connected")
        add_rate(conn, 0, "c1", 86.4, 300.0, 0.04)
        add_rate(conn, 0, "c2", 86.4, 300.0, 0.04)
        add_snapshot(conn, 0, 0.50, reason="sync", condition_id="c1")
        add_snapshot(conn, 1000, 0.50, condition_id="c1")
        add_snapshot(conn, 0, 0.50, reason="sync", condition_id="c2")
        add_snapshot(conn, 1000, 0.50, condition_id="c2")
    conn.close()
    report = run_sim(db_path)
    consolidated = report.consolidated
    assert consolidated is not None
    assert consolidated.verdict == "no_go"
    assert consolidated.markets == 0
    assert consolidated.capital_usd == 0.0
    assert consolidated.excluded_markets == 2
    assert consolidated.reasons == ("all 2 markets ineligible",)


def test_stress_kill_blocks_go_but_is_marginal(tmp_path):
    metrics = _base_metrics()
    verdict, reasons = decide_verdict(
        metrics,
        capital=200,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=False,
        stress_killed=True,
    )
    assert verdict == "marginal"
    assert any("kill switch hit in stress scenario" in reason for reason in reasons)
    consolidated_verdict, consolidated_reasons = decide_verdict(
        metrics,
        capital=400,
        min_hours_observed=12,
        stress_worst_net=50,
        stress_ran=True,
        killed=False,
        consolidated=True,
        stress_killed=True,
    )
    assert consolidated_verdict == "marginal"
    assert any("kill switch hit in stress scenario" in reason for reason in consolidated_reasons)

    db_path = tmp_path / "stress_kill.db"
    conn = connect(db_path)
    market = make_market(end_ts_ms=2500)
    seed_basic(conn, market=market, end_ms=4000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 2000, 0.48, 100, "SELL")
        add_snapshot(conn, 4000, 0.42, best_bid=0.41, best_ask=0.43)
    conn.close()
    row = run_sim(
        db_path,
        end_buffer_hours=0.0,
        max_drawdown_pct=0.025,
        queue_capture_ratio=0.5,
        stress=True,
    ).rows[0]
    assert row.kill_switch_hits == 0
    stress = {item.name: item.metrics for item in row.stress_results}
    assert stress[STRESS_LOW_NAME].kill_switch_hits == 0
    assert stress[STRESS_HIGH_NAME].kill_switch_hits == 1


@pytest.mark.parametrize(
    "position, winner_token, expected_pnl",
    [
        ("long", "yes", (625 / 6) * (1.0 - 0.48)),
        ("long", "no", (625 / 6) * (0.0 - 0.48)),
        ("short", "yes", -(625 / 6) * (1.0 - 0.52)),
        ("short", "no", -(625 / 6) * (0.0 - 0.52)),
    ],
)
def test_resolved_pnl_marks_long_and_short_for_both_winners(
    tmp_path, position, winner_token, expected_pnl
):
    db_path = tmp_path / f"resolved_pnl_{position}_{winner_token}.db"
    conn = connect(db_path)
    market = seed_basic(conn, end_ms=2000)
    if position == "long":
        snapshot_args = {"mid": 0.46, "best_bid": 0.45, "best_ask": 0.47}
    else:
        snapshot_args = {"mid": 0.54, "best_bid": 0.53, "best_ask": 0.55}
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_snapshot(conn, 1000, **snapshot_args)
        add_event(
            conn,
            2000,
            1,
            "market_resolved",
            asset_id=market.yes_token if winner_token == "yes" else market.no_token,
            detail="Yes" if winner_token == "yes" else "No",
        )
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.fills_count == 1
    assert row.inventory_mtm_pnl_usd == pytest.approx(expected_pnl)
    assert row.liquidation_pnl_usd == pytest.approx(expected_pnl)
    assert row.liquidation_depth_short is False


def test_end_buffer_pause_cancels_and_stops_quoting(tmp_path):
    db_path = tmp_path / "end_buffer.db"
    conn = connect(db_path)
    market = make_market(end_ts_ms=2_000_000)
    seed_basic(conn, market=market, end_ms=1_000_000)
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 199_000, 0.48, 40, "SELL")
        add_trade(conn, 201_000, 0.48, 40, "SELL")
        add_snapshot(conn, 300_000, 0.50)
    conn.close()
    row = run_sim(
        db_path,
        end_buffer_hours=0.5,
        inventory_skew=0.0,
        max_snapshot_gap_ms=2_000_000,
    ).rows[0]
    assert row.fills_count == 1
    assert row.turnover_usd == pytest.approx(10 * 0.48)


def test_two_sessions_first_crashed_without_disconnect(tmp_path):
    db_path = tmp_path / "crash.db"
    conn = connect(db_path)
    market = make_market()
    with conn:
        upsert_markets(conn, [market], 0)
        add_session(conn, 1, ["c1"], 0, None)
        conn.execute("UPDATE sessions SET last_seen_ms = 1000 WHERE id = 1")
        add_event(conn, 0, 1, "connected")
        add_rate(conn, 0, "c1", 86.4, 10.0, 0.04)
        add_snapshot(conn, 0, 0.50, reason="sync", session_id=1)
        add_snapshot(conn, 1000, 0.50, session_id=1)
        add_session(conn, 2, ["c1"], 2000, 5000)
        add_event(conn, 2000, 2, "connected")
        add_snapshot(conn, 2000, 0.50, reason="sync", session_id=2)
        add_snapshot(conn, 5000, 0.50, session_id=2)
    conn.close()
    row = run_sim(db_path).rows[0]
    assert row.observed_hours == pytest.approx(5000 / 3_600_000)
    assert row.fills_count == 0
    assert row.reward_est_usd > 0


def _seed_reader_rows(conn, reader, count):
    market = make_market("c1")
    with conn:
        upsert_markets(conn, [market], 0)
        add_session(conn, 1, ["c1"], 0, count + 10)
        if reader == "snapshots":
            conn.executemany(
                "INSERT INTO book_snapshots ("
                "ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, reason, "
                "best_bid, best_ask, midpoint, spread, adjusted_midpoint, "
                "eligible_bid_usd, eligible_ask_usd, q_bid, q_ask, top_bids, top_asks"
                ") VALUES (?, ?, 1, 'c1', 'yes-c1', ?, 0.49, 0.51, 0.50, 0.02, "
                "0.50, 0.0, 0.0, 0.0, 0.0, '[]', '[]')",
                ((ts_ms, ts_ms, "sync" if ts_ms == 0 else "mid") for ts_ms in range(count)),
            )
        elif reader == "trades":
            conn.executemany(
                "INSERT INTO trades ("
                "ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, price, size, "
                "side, fee_rate_bps, transaction_hash"
                ") VALUES (?, ?, 1, 'c1', 'yes-c1', 0.50, 10.0, 'BUY', NULL, NULL)",
                ((ts_ms, ts_ms) for ts_ms in range(count)),
            )
        elif reader == "rates":
            conn.executemany(
                "INSERT INTO reward_rates ("
                "ts_ms, condition_id, reward_daily_usd, min_incentive_size, "
                "max_incentive_spread"
                ") VALUES (?, 'c1', 86.4, 10.0, 0.04)",
                ((ts_ms,) for ts_ms in range(count)),
            )
        elif reader == "feed":
            conn.executemany(
                "INSERT INTO feed_events ("
                "ts_ms, session_id, event, asset_id, detail"
                ") VALUES (?, 1, 'tick_size_change', 'yes-c1', '0.01')",
                ((ts_ms,) for ts_ms in range(count)),
            )
        elif reader == "connected":
            conn.executemany(
                "INSERT INTO feed_events ("
                "ts_ms, session_id, event, asset_id, detail"
                ") VALUES (?, 1, 'connected', NULL, NULL)",
                ((ts_ms,) for ts_ms in range(count)),
            )
    return market


def _count_vm_steps(conn, action, step=100):
    steps = 0

    def handler():
        nonlocal steps
        steps += 1
        return 0

    conn.set_progress_handler(handler, step)
    try:
        action()
    finally:
        conn.set_progress_handler(None, 0)
    return steps * step


@pytest.mark.parametrize("reader", ["snapshots", "trades", "rates", "feed", "connected"])
def test_paged_readers_work_scales_linearly(reader):
    page_size = 10
    small_count = 1000
    large_count = 4 * small_count

    def measure(count):
        conn = connect(":memory:")
        market = _seed_reader_rows(conn, reader, count)
        if reader == "connected":

            def counted():
                load_initial_state(conn, market, count + 1, count + 2, page_size)
        else:

            def counted():
                for _ in iter_market_events(conn, market, 0, count - 1, page_size=page_size):
                    pass

        work = _count_vm_steps(conn, counted, step=100)
        conn.close()
        return work

    small_work = measure(small_count)
    large_work = measure(large_count)
    assert small_work > 0
    assert large_work / small_work < 6


def test_market_with_fills_stays_eligible_after_cap_condition(tmp_path):
    db_path = tmp_path / "cap_after_loss.db"
    conn = connect(db_path)
    market = make_market("c1", reward=1.0, min_size=10.0)
    seed_basic(conn, market=market, end_ms=4000)
    bid_fill = 40 / 0.48
    with conn:
        add_snapshot(conn, 0, 0.50, reason="sync")
        add_trade(conn, 600, 0.48, 100, "SELL")
        add_snapshot(conn, 1000, 0.46, best_bid=0.45, best_ask=0.47)
        add_trade(conn, 1600, 0.47, bid_fill, "BUY")
        add_rate(conn, 3000, "c1", 1.0, 100.0, 0.04)
    conn.close()
    report = run_sim(
        db_path,
        max_inventory_pct=0.2,
        queue_capture_ratio=1.0,
    )
    row = report.rows[0]
    expected_loss = (0.47 - 0.48) * bid_fill
    assert row.eligible is True
    assert row.reason is None
    assert row.fills_count == 2
    assert row.realized_spread_pnl_usd == pytest.approx(expected_loss)
    assert row.inventory_mtm_pnl_usd == pytest.approx(0.0)
    assert row.net_pnl_usd < -0.8
    consolidated = report.consolidated
    assert consolidated is not None
    assert consolidated.markets == 1
    assert consolidated.excluded_markets == 0
    assert consolidated.realized_spread_pnl_usd == pytest.approx(expected_loss)
    assert consolidated.net_pnl_usd == pytest.approx(row.net_pnl_usd)
    assert consolidated.net_pnl_usd < -0.8
