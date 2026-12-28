import csv
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from polymarket_mm import cli as cli_module
from polymarket_mm.analytics.estimate import estimate_reward
from polymarket_mm.analytics.jumps import count_jumps
from polymarket_mm.analytics.report import (
    _format_time,
    build_report,
    export_csv,
    export_json,
    render_report,
)
from polymarket_mm.analytics.series import (
    Session,
    build_segments,
    merge_intervals,
    recorded_intervals,
    session_connected_intervals,
    time_weighted_mean,
    time_weighted_median,
    total_ms,
)
from polymarket_mm.config import Settings
from polymarket_mm.models import Market
from polymarket_mm.storage.db import connect
from polymarket_mm.storage.markets import upsert_markets


def brute_count_jumps(points, window_ms, threshold):
    if len(points) < 2:
        return 0
    jumps = 0
    reference_start = 0
    for i in range(1, len(points)):
        cutoff = points[i][0] - window_ms
        active = []
        for j in range(reference_start, i):
            if j == i - 1 or points[j + 1][0] > cutoff:
                active.append(points[j][1])
        if any(abs(points[i][1] - value) > threshold + 1e-9 for value in active):
            jumps += 1
            reference_start = i
    return jumps


def snapshot_row(ts_ms, midpoint, spread=0.02, adjusted=None, eligible=100.0):
    return (
        ts_ms,
        midpoint,
        spread,
        midpoint if adjusted is None else adjusted,
        eligible,
        10.0,
        10.0,
    )


def test_jumps_use_only_values_inside_the_window():
    points = [(0, 0.50), (10_000, 0.51), (20_000, 0.52), (40_000, 0.53)]

    assert count_jumps(points, 5_000, 0.02) == 0
    assert count_jumps(points, 60_000, 0.02) == 1


def test_jumps_step_after_long_quiet_time_counts_for_every_window():
    points = [(0, 0.50), (60_000, 0.53)]

    for window_ms in (5_000, 30_000, 60_000):
        assert count_jumps(points, window_ms, 0.02) == 1


def test_jumps_exact_threshold_and_float_noise_do_not_count():
    assert count_jumps([(0, 0.50), (1_000, 0.52)], 60_000, 0.02) == 0
    assert count_jumps([(0, 0.50), (1_000, 0.48)], 60_000, 0.02) == 0
    assert count_jumps([(0, 0.50), (1_000, 0.5200000000000001)], 60_000, 0.02) == 0
    assert count_jumps([(0, 0.50), (1_000, 0.520001)], 60_000, 0.02) == 1


def test_jumps_count_both_directions():
    points = [(0, 0.50), (1_000, 0.53), (2_000, 0.50)]
    assert count_jumps(points, 60_000, 0.02) == 2
    assert count_jumps([(0, 0.50), (1_000, 0.47)], 60_000, 0.02) == 1


def test_jumps_restart_reference_after_one_move():
    points = [(0, 0.50), (1_000, 0.53), (2_000, 0.54)]
    assert count_jumps(points, 60_000, 0.02) == 1
    points_staying = [(0, 0.50), (1_000, 0.53), (2_000, 0.53), (3_000, 0.53)]
    assert count_jumps(points_staying, 60_000, 0.02) == 1


def test_jumps_match_brute_force_on_random_data():
    rng = random.Random(7)
    for _ in range(25):
        ts_ms = 0
        value = 0.50
        points = []
        for _ in range(rng.randint(2, 120)):
            ts_ms += rng.randint(1, 5_000)
            if rng.random() < 0.15:
                value = round(rng.uniform(0.10, 0.90), 2)
            else:
                delta = rng.choice([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
                value = round(min(max(value + delta, 0.05), 0.95), 2)
            points.append((ts_ms, value))
        for window_ms in (5_000, 30_000, 60_000):
            for threshold in (0.02, 0.05):
                assert count_jumps(points, window_ms, threshold) == brute_count_jumps(
                    points, window_ms, threshold
                )


def test_build_segments_splits_on_gap_and_reconnect_and_caps_duration():
    rows = [
        snapshot_row(0, 0.50),
        snapshot_row(30_000, 0.50),
        snapshot_row(300_000, 0.56),
    ]
    segments = build_segments(rows, [(0, 1_000_000)], max_gap_ms=60_000)

    assert len(segments) == 2
    assert [[point.ts_ms for point in segment] for segment in segments] == [
        [0, 30_000],
        [300_000],
    ]
    assert [point.duration_ms for segment in segments for point in segment] == [
        30_000,
        60_000,
        60_000,
    ]
    jumps = sum(
        count_jumps([(point.ts_ms, point.midpoint) for point in segment], 60_000, 0.02)
        for segment in segments
    )
    assert jumps == 0
    assert count_jumps([(0, 0.50), (30_000, 0.50), (300_000, 0.56)], 60_000, 0.02) == 1

    reconnect = build_segments(
        [snapshot_row(50_000, 0.50), snapshot_row(250_000, 0.56)],
        [(0, 100_000), (200_000, 400_000)],
        max_gap_ms=1_000_000,
    )
    assert len(reconnect) == 2


def test_time_weighted_mean_and_median():
    pairs = [(1.0, 1.0), (3.0, 3.0)]
    assert time_weighted_mean(pairs) == pytest.approx(2.5)
    assert time_weighted_median(pairs) == pytest.approx(3.0)
    assert time_weighted_median([(1.0, 1.0), (5.0, 1.0)]) == 1.0

    more = [(0.02, 60), (0.04, 180), (0.06, 60)]
    assert time_weighted_mean(more) == pytest.approx(0.04)
    assert time_weighted_median(more) == pytest.approx(0.04)

    assert time_weighted_mean([]) is None
    assert time_weighted_median([]) is None
    assert time_weighted_mean([(100.0, 0.0), (2.0, 2.0)]) == 2.0
    assert time_weighted_median([(100.0, -1.0), (2.0, 2.0)]) == 2.0


def test_connected_intervals_reconnect_crash_and_window_cut():
    conn = connect(":memory:")
    with conn:
        conn.executemany(
            "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (?, ?, ?, ?)",
            [
                (1, 0, 100_000, 100_000),
                (2, 0, 80_000, None),
                (3, 0, 100_000, 100_000),
            ],
        )
        conn.executemany(
            "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                (0, 1, "connected", None, None),
                (30_000, 1, "disconnected", None, None),
                (40_000, 1, "connected", None, None),
                (0, 2, "connected", None, None),
                (0, 3, "connected", None, None),
                (80_000, 3, "disconnected", None, None),
            ],
        )

    reconnected = Session(1, 0, 100_000, 100_000)
    assert session_connected_intervals(conn, reconnected, 0, 100_000) == [
        (0, 30_000),
        (40_000, 100_000),
    ]
    recorded = total_ms(recorded_intervals([reconnected], 0, 100_000))
    connected = total_ms(session_connected_intervals(conn, reconnected, 0, 100_000))
    assert 100 * connected / recorded == pytest.approx(90.0)

    crashed = Session(2, 0, 80_000, None)
    assert session_connected_intervals(conn, crashed, 0, 100_000) == [(0, 80_000)]
    assert total_ms(recorded_intervals([crashed], 0, 100_000)) == 80_000

    clipping = Session(3, 0, 100_000, 100_000)
    assert session_connected_intervals(conn, clipping, 20_000, 60_000) == [(20_000, 60_000)]
    assert session_connected_intervals(conn, clipping, 50_000, 120_000) == [(50_000, 80_000)]
    recorded = total_ms(recorded_intervals([clipping], 50_000, 120_000))
    connected = total_ms(session_connected_intervals(conn, clipping, 50_000, 120_000))
    assert 100 * connected / recorded == pytest.approx(60.0)


def test_overlapping_sessions_are_not_counted_twice():
    first = Session(1, 0, 100_000, 100_000)
    second = Session(2, 50_000, 150_000, 150_000)

    assert recorded_intervals([first, second], 0, 200_000) == [(0, 150_000)]
    assert merge_intervals([(0, 100_000), (50_000, 150_000), (150_000, 200_000)]) == [(0, 200_000)]


def test_estimate_reward_hand_computed_share():
    estimate = estimate_reward(
        capital_usd=200,
        quote_distance_fraction=0.5,
        midpoint=0.50,
        min_incentive_size=10,
        max_incentive_spread=0.04,
        competition_score=100,
        reward_daily_usd=90,
        eligible_usd=300,
    )

    assert estimate.eligible
    assert estimate.reason is None
    assert estimate.quote_distance == pytest.approx(0.02)
    assert estimate.quote_bid == pytest.approx(0.48)
    assert estimate.quote_ask == pytest.approx(0.52)
    assert estimate.bid_shares == pytest.approx(100 / 0.48)
    assert estimate.ask_shares == pytest.approx(100 / 0.48)
    assert estimate.our_score == pytest.approx(0.25 * 100 / 0.48)
    assert estimate.share == pytest.approx(25 / 73)
    assert estimate.reward_daily_usd == pytest.approx(2250 / 73)
    assert estimate.yield_pct == pytest.approx(100 * (2250 / 73) / 200)
    assert not estimate.below_min_payout
    assert estimate.min_capital_usd == pytest.approx(9.6)
    assert estimate.usd_share == pytest.approx(200 / 500)


def test_estimate_reward_below_min_size_gives_min_capital():
    estimate = estimate_reward(
        capital_usd=10,
        quote_distance_fraction=0.5,
        midpoint=0.50,
        min_incentive_size=20,
        max_incentive_spread=0.04,
        competition_score=100,
        reward_daily_usd=90,
        eligible_usd=0,
    )

    assert not estimate.eligible
    assert estimate.reason == "below_min_size"
    assert estimate.reward_daily_usd == 0
    assert estimate.yield_pct == 0
    assert estimate.share == 0
    assert not estimate.below_min_payout
    assert estimate.min_capital_usd == pytest.approx(19.2)
    assert estimate.bid_shares == pytest.approx(5 / 0.48)


@pytest.mark.parametrize("midpoint", [0.02, 0.98])
def test_estimate_reward_extreme_midpoint_is_out_of_range(midpoint):
    estimate = estimate_reward(
        capital_usd=200,
        quote_distance_fraction=0.5,
        midpoint=midpoint,
        min_incentive_size=10,
        max_incentive_spread=0.04,
        competition_score=100,
        reward_daily_usd=90,
        eligible_usd=100,
    )

    assert not estimate.eligible
    assert estimate.reason == "price_out_of_range"
    assert estimate.reward_daily_usd == 0
    assert estimate.min_capital_usd is None
    assert estimate.usd_share == pytest.approx(200 / 300)


def test_estimate_reward_below_one_dollar_payout():
    estimate = estimate_reward(
        capital_usd=200,
        quote_distance_fraction=0.5,
        midpoint=0.50,
        min_incentive_size=10,
        max_incentive_spread=0.04,
        competition_score=100,
        reward_daily_usd=2,
        eligible_usd=0,
    )

    assert estimate.eligible
    assert estimate.reward_daily_usd == pytest.approx(50 / 73)
    assert estimate.below_min_payout


def insert_session(conn, session_id, started_ms, last_seen_ms, ended_ms, condition_ids):
    conn.execute(
        "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (?, ?, ?, ?)",
        (session_id, started_ms, last_seen_ms, ended_ms),
    )
    for condition_id in condition_ids:
        conn.execute(
            "INSERT INTO session_markets (session_id, condition_id) VALUES (?, ?)",
            (session_id, condition_id),
        )


def insert_event(conn, ts_ms, session_id, event, asset_id=None, detail=None):
    conn.execute(
        "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
        "VALUES (?, ?, ?, ?, ?)",
        (ts_ms, session_id, event, asset_id, detail),
    )


def insert_snapshot(
    conn,
    ts_ms,
    session_id,
    condition_id,
    asset_id,
    midpoint,
    spread,
    adjusted_midpoint,
    eligible_usd,
    q_bid=10.0,
    q_ask=10.0,
):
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
            asset_id,
            "change",
            midpoint - spread / 2,
            midpoint + spread / 2,
            midpoint,
            spread,
            adjusted_midpoint,
            eligible_usd,
            0.0,
            q_bid,
            q_ask,
            "[]",
            "[]",
        ),
    )


def insert_trade(conn, ts_ms, session_id, condition_id, asset_id, price, size):
    conn.execute(
        "INSERT INTO trades ("
        "ts_ms, exchange_ts_ms, session_id, condition_id, asset_id, price, size, "
        "side, fee_rate_bps, transaction_hash"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (ts_ms, ts_ms, session_id, condition_id, asset_id, price, size, "BUY", None, "tx"),
    )


def insert_rate(conn, ts_ms, condition_id, reward_daily, min_size=10.0, max_spread=0.04):
    conn.execute(
        "INSERT INTO reward_rates ("
        "ts_ms, condition_id, reward_daily_usd, min_incentive_size, max_incentive_spread"
        ") VALUES (?, ?, ?, ?, ?)",
        (ts_ms, condition_id, reward_daily, min_size, max_spread),
    )


def make_market(condition_id, reward_daily=20.0):
    return Market(
        condition_id=condition_id,
        question=f"Question {condition_id}?",
        slug=f"market-{condition_id}",
        yes_token=f"yes-{condition_id}",
        no_token=f"no-{condition_id}",
        end_ts_ms=None,
        reward_daily_usd=reward_daily,
        min_incentive_size=10.0,
        max_incentive_spread=0.04,
    )


def seed_small_database(conn):
    market = make_market("c1")
    with conn:
        upsert_markets(conn, [market], now_ms=0)
        insert_session(conn, 1, 0, 1_800_000, 1_800_000, ["c1"])
        insert_event(conn, 0, 1, "connected")
        insert_event(conn, 600_000, 1, "resync_requested", "yes-c1")
        insert_event(conn, 610_000, 1, "resynced", "yes-c1")
        insert_event(conn, 1_000_000, 1, "disconnected")
        insert_event(conn, 1_200_000, 1, "connected")
        insert_snapshot(conn, 0, 1, "c1", "yes-c1", 0.50, 0.02, 0.50, 100)
        insert_snapshot(conn, 60_000, 1, "c1", "yes-c1", 0.52, 0.04, 0.52, 300)
        insert_snapshot(conn, 120_000, 1, "c1", "yes-c1", 0.52, 0.04, 0.52, 200)
        insert_snapshot(conn, 1_200_000, 1, "c1", "yes-c1", 0.60, 0.04, 0.60, 400)
        insert_trade(conn, 10_000, 1, "c1", "yes-c1", 0.50, 10)
        insert_trade(conn, 20_000, 1, "c1", "no-c1", 0.40, 5)
        insert_rate(conn, 0, "c1", 20)
    return market


def test_build_report_on_small_database():
    conn = connect(":memory:")
    seed_small_database(conn)

    report = build_report(conn, Settings(_env_file=None), hours=1, capital=200, now_ms=3_600_000)

    assert report.window_start_ms == 0
    assert report.window_end_ms == 3_600_000
    assert report.overall_uptime_pct == pytest.approx(88.8888889, abs=1e-4)
    assert len(report.rows) == 1
    row = report.rows[0]
    assert (row.condition_id, row.question, row.slug) == (
        "c1",
        "Question c1?",
        "market-c1",
    )
    assert row.recorded_hours == pytest.approx(0.5)
    assert row.observed_hours == pytest.approx(240_000 / 3_600_000)
    assert row.uptime_pct == pytest.approx(88.8888889, abs=1e-4)
    assert row.disconnects == 1
    assert row.resyncs == 1
    assert row.snapshots == 4
    assert row.trades == 2
    assert row.traded_usd == pytest.approx(7.0)
    assert row.mean_spread_cents == pytest.approx(3.5)
    assert row.median_spread_cents == pytest.approx(4.0)
    assert row.midpoint_changes_per_minute == pytest.approx(0.25)
    assert (
        row.jumps_2c_5s,
        row.jumps_2c_30s,
        row.jumps_2c_60s,
        row.jumps_5c_5s,
        row.jumps_5c_30s,
        row.jumps_5c_60s,
    ) == (0, 0, 0, 0, 0, 0)
    assert row.jumps_2c_per_day == 0
    assert row.jumps_5c_per_day == 0
    assert row.mean_competing_usd == pytest.approx(250.0)
    assert row.mean_reward_rate_usd == pytest.approx(20.0)
    assert row.mean_adjusted_midpoint == pytest.approx(0.535)
    assert row.eligible
    assert row.quote_bid == pytest.approx(0.515)
    assert row.quote_ask == pytest.approx(0.555)
    assert row.bid_shares == pytest.approx(20000 / 103)
    assert row.ask_shares == pytest.approx(20000 / 89)
    assert row.our_score == pytest.approx(5000 / 103)
    assert row.competition_score == pytest.approx(10.0)
    assert row.share == pytest.approx(500 / 603)
    assert row.reward_daily_usd == pytest.approx(10000 / 603)
    assert row.yield_pct == pytest.approx(5000 / 603)
    assert not row.below_min_payout
    assert row.min_capital_usd == pytest.approx(10.3)
    assert row.usd_share == pytest.approx(4 / 9)
    assert row.verdict == "insufficient_data"
    assert row.reasons == ("observed 0.07 h, need 12 h",)


def test_report_verdicts_and_sort_order():
    conn = connect(":memory:")
    markets = [
        make_market("c_cand_low", 20.0),
        make_market("c_neutral", 1.0),
        make_market("c_risky", 20.0),
        make_market("c_insuff", 20.0),
        make_market("c_cand_high", 40.0),
    ]
    condition_ids = [market.condition_id for market in markets]
    with conn:
        upsert_markets(conn, markets, now_ms=0)
        insert_session(conn, 1, 0, 1_800_000, 1_800_000, condition_ids)
        insert_event(conn, 0, 1, "connected")
        insert_event(conn, 1_000_000, 1, "disconnected")
        insert_event(conn, 1_200_000, 1, "connected")
        for market in markets:
            insert_rate(conn, 0, market.condition_id, market.reward_daily_usd)
        for condition_id in ("c_cand_low", "c_neutral", "c_cand_high"):
            token = f"yes-{condition_id}"
            for ts, mid, spread, adj, eligible in [
                (0, 0.50, 0.02, 0.50, 100),
                (60_000, 0.52, 0.04, 0.52, 300),
                (120_000, 0.52, 0.04, 0.52, 200),
                (1_200_000, 0.60, 0.04, 0.60, 400),
            ]:
                insert_snapshot(conn, ts, 1, condition_id, token, mid, spread, adj, eligible)
        for ts, mid in [(0, 0.50), (60_000, 0.56), (120_000, 0.56), (1_200_000, 0.62)]:
            insert_snapshot(conn, ts, 1, "c_risky", "yes-c_risky", mid, 0.04, mid, 100)
        for ts in (0, 36_000):
            insert_snapshot(conn, ts, 1, "c_insuff", "yes-c_insuff", 0.50, 0.02, 0.50, 100)

    settings = Settings(_env_file=None, min_hours_observed=0.05)
    report = build_report(conn, settings, hours=1, capital=200, now_ms=3_600_000)

    assert [row.condition_id for row in report.rows] == [
        "c_cand_high",
        "c_cand_low",
        "c_neutral",
        "c_risky",
        "c_insuff",
    ]
    by_id = {row.condition_id: row for row in report.rows}
    assert by_id["c_cand_high"].verdict == "candidate"
    assert by_id["c_cand_low"].verdict == "candidate"
    assert by_id["c_cand_high"].yield_pct > by_id["c_cand_low"].yield_pct
    assert by_id["c_neutral"].verdict == "neutral"
    assert by_id["c_neutral"].below_min_payout
    assert any("1 USD" in reason for reason in by_id["c_neutral"].reasons)
    assert by_id["c_risky"].verdict == "risky"
    assert by_id["c_risky"].jumps_5c_per_day >= settings.risky_jumps_5c_per_day
    assert any("5c jumps" in reason for reason in by_id["c_risky"].reasons)
    assert by_id["c_insuff"].verdict == "insufficient_data"


def test_exports_create_parent_directories_and_flat_rows(tmp_path):
    conn = connect(":memory:")
    seed_small_database(conn)
    report = build_report(conn, Settings(_env_file=None), hours=1, capital=200, now_ms=3_600_000)

    csv_path = tmp_path / "nested" / "dir" / "report.csv"
    export_csv(report, csv_path)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 1
    assert csv_rows[0]["condition_id"] == "c1"
    assert csv_rows[0]["verdict"] == "insufficient_data"
    assert csv_rows[0]["eligible"] == "True"
    assert float(csv_rows[0]["yield_pct"]) == pytest.approx(5000 / 603)
    assert "observed 0.07 h" in csv_rows[0]["reasons"]

    json_path = tmp_path / "other" / "dir" / "report.json"
    export_json(report, json_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["parameters"]["hours"] == 1.0
    assert payload["parameters"]["capital_usd"] == 200.0
    assert payload["parameters"]["min_hours_observed"] == 12.0
    assert payload["window_start_ms"] == 0
    assert payload["window_end_ms"] == 3_600_000
    assert len(payload["rows"]) == 1
    row = payload["rows"][0]
    assert row["condition_id"] == "c1"
    assert row["yield_pct"] == pytest.approx(5000 / 603)
    assert isinstance(row["reasons"], list)
    assert row["reasons"] == ["observed 0.07 h, need 12 h"]


def test_format_time_handles_pre_epoch_timestamp():
    assert _format_time(-1_000) == "1969-12-31 23:59 UTC"


def test_empty_database_report_and_render():
    conn = connect(":memory:")
    report = build_report(conn, Settings(_env_file=None), hours=24, capital=200, now_ms=1_000_000)

    assert report.rows == ()
    assert report.overall_uptime_pct == 0
    output = StringIO()
    Console(file=output, width=120, force_terminal=False).print(render_report(report))
    text = output.getvalue()
    assert "No recorded market data" in text
    assert "yield is not profit" in text


def test_render_report_fits_120_columns():
    conn = connect(":memory:")
    seed_small_database(conn)
    report = build_report(conn, Settings(_env_file=None), hours=1, capital=200, now_ms=3_600_000)

    output = StringIO()
    Console(file=output, width=120, force_terminal=False).print(render_report(report))
    text = output.getvalue()
    lines = text.splitlines()
    assert "Window:" in text
    assert "Capital:" in text
    assert "Overall uptime:" in text
    assert "Market quality" in text
    assert "Reward estimate" in text
    assert "yield is not profit" in text
    assert max(len(line) for line in lines) <= 120


def test_reward_rate_weights_observed_time_not_window_tail():
    conn = connect(":memory:")
    market = make_market("c1", 10.0)
    with conn:
        upsert_markets(conn, [market], 0)
        insert_session(conn, 1, 0, 7_200_000, 7_200_000, ["c1"])
        insert_event(conn, 0, 1, "connected")
        for ts_ms in range(0, 7_200_000, 60_000):
            insert_snapshot(conn, ts_ms, 1, "c1", "yes-c1", 0.50, 0.02, 0.50, 100)
        insert_rate(conn, 0, "c1", 10)
        insert_rate(conn, 3_600_000, "c1", 40)

    now_ms = 7_200_000 + 20 * 3_600_000
    report = build_report(conn, Settings(_env_file=None), 24, 200, now_ms=now_ms)

    row = report.rows[0]
    assert row.observed_hours == pytest.approx(2.0)
    assert row.mean_reward_rate_usd == pytest.approx(25.0)


def test_reward_rate_includes_row_before_window():
    conn = connect(":memory:")
    markets = [make_market("c1", 20.0), make_market("c2", 20.0)]
    with conn:
        upsert_markets(conn, markets, 0)
        insert_session(conn, 1, 0, 3_600_000, 3_600_000, ["c1", "c2"])
        insert_event(conn, 0, 1, "connected")
        for ts_ms in range(0, 3_600_000, 60_000):
            for condition_id in ("c1", "c2"):
                insert_snapshot(
                    conn, ts_ms, 1, condition_id, f"yes-{condition_id}", 0.50, 0.02, 0.50, 100
                )
        insert_rate(conn, -1_800_000, "c1", 10)
        insert_rate(conn, 1_800_000, "c1", 40)
        insert_rate(conn, -1_800_000, "c2", 10)

    report = build_report(conn, Settings(_env_file=None), 1, 200, now_ms=3_600_000)
    rows = {row.condition_id: row for row in report.rows}

    assert rows["c1"].mean_reward_rate_usd == pytest.approx(25.0)
    assert rows["c2"].mean_reward_rate_usd == pytest.approx(10.0)


def test_config_change_uses_only_snapshots_after_new_config():
    conn = connect(":memory:")
    market = make_market("c1", 20.0)
    with conn:
        upsert_markets(conn, [market], 0)
        insert_session(conn, 1, 0, 360_000, 360_000, ["c1"])
        insert_event(conn, 0, 1, "connected")
        for ts_ms in (0, 60_000, 120_000):
            insert_snapshot(conn, ts_ms, 1, "c1", "yes-c1", 0.50, 0.02, 0.50, 100, 10, 10)
        for ts_ms in (180_000, 240_000, 300_000):
            insert_snapshot(conn, ts_ms, 1, "c1", "yes-c1", 0.60, 0.04, 0.60, 400, 20, 20)
        insert_rate(conn, 0, "c1", 10, min_size=10, max_spread=0.04)
        insert_rate(conn, 180_000, "c1", 30, min_size=50, max_spread=0.02)

    settings = Settings(_env_file=None, min_hours_observed=0.05)
    report = build_report(conn, settings, 1, 200, now_ms=3_600_000)
    row = report.rows[0]

    assert row.mean_spread_cents == pytest.approx(3.0)
    assert row.jumps_5c_60s == 1
    assert row.mean_competing_usd == pytest.approx(400.0)
    assert row.mean_adjusted_midpoint == pytest.approx(0.60)
    assert row.competition_score == pytest.approx(20.0)
    assert row.mean_reward_rate_usd == pytest.approx(30.0)
    assert row.quote_distance == pytest.approx(0.01)
    assert row.quote_bid == pytest.approx(0.59)
    assert row.quote_ask == pytest.approx(0.61)
    assert row.min_capital_usd == pytest.approx(59.0)


def test_config_falls_back_when_latest_has_no_snapshot():
    conn = connect(":memory:")
    market = make_market("c1", 20.0)
    with conn:
        upsert_markets(conn, [market], 0)
        insert_session(conn, 1, 0, 360_000, 360_000, ["c1"])
        insert_event(conn, 0, 1, "connected")
        for ts_ms in (0, 60_000, 120_000):
            insert_snapshot(conn, ts_ms, 1, "c1", "yes-c1", 0.50, 0.02, 0.50, 100, 10, 10)
        for ts_ms in (180_000, 240_000, 300_000):
            insert_snapshot(conn, ts_ms, 1, "c1", "yes-c1", 0.60, 0.04, 0.60, 400, 20, 20)
        insert_rate(conn, 0, "c1", 10, min_size=10, max_spread=0.04)
        insert_rate(conn, 180_000, "c1", 30, min_size=50, max_spread=0.02)
        insert_rate(conn, 330_000, "c1", 50, min_size=99, max_spread=0.10)

    settings = Settings(_env_file=None, min_hours_observed=0.05)
    report = build_report(conn, settings, 1, 200, now_ms=3_600_000)
    row = report.rows[0]

    assert row.mean_competing_usd == pytest.approx(400.0)
    assert row.mean_reward_rate_usd == pytest.approx(30.0)
    assert row.quote_distance == pytest.approx(0.01)
    assert row.quote_bid == pytest.approx(0.59)
    assert row.min_capital_usd == pytest.approx(59.0)


def test_clean_stop_is_not_counted_as_disconnect():
    conn = connect(":memory:")
    market = make_market("c1")
    with conn:
        upsert_markets(conn, [market], 0)
        insert_session(conn, 1, 0, 100_000, 100_000, ["c1"])
        insert_event(conn, 0, 1, "connected")
        insert_event(conn, 50_000, 1, "disconnected")
        insert_event(conn, 60_000, 1, "connected")
        insert_event(conn, 90_000, 1, "disconnected", detail="stopped")
        insert_snapshot(conn, 0, 1, "c1", "yes-c1", 0.50, 0.02, 0.50, 100)

    report = build_report(conn, Settings(_env_file=None), 1, 200, now_ms=3_600_000)

    assert report.rows[0].disconnects == 1


def test_zero_daily_reward_is_below_min_payout_on_eligible_path():
    estimate = estimate_reward(
        capital_usd=200,
        quote_distance_fraction=0.5,
        midpoint=0.50,
        min_incentive_size=10,
        max_incentive_spread=0.04,
        competition_score=100,
        reward_daily_usd=0,
        eligible_usd=0,
    )

    assert estimate.eligible
    assert estimate.reward_daily_usd == 0
    assert estimate.below_min_payout


def test_zero_reward_is_not_candidate_even_with_zero_min_yield():
    conn = connect(":memory:")
    seed_small_database(conn)
    with conn:
        conn.execute("UPDATE reward_rates SET reward_daily_usd = 0")
        conn.execute("UPDATE markets SET reward_daily_usd = 0")
    settings = Settings(_env_file=None, min_hours_observed=0.05, candidate_min_yield_pct=0)

    report = build_report(conn, settings, 1, 200, now_ms=3_600_000)
    row = report.rows[0]

    assert row.eligible
    assert row.reward_daily_usd == 0
    assert row.below_min_payout
    assert row.verdict == "neutral"
    assert any("1 USD" in reason for reason in row.reasons)


def test_report_command_uses_readonly_connection(tmp_path, monkeypatch):
    db_path = tmp_path / "report.db"
    now_ms = int(time.time() * 1000)
    conn = connect(db_path)
    market = make_market("c1")
    with conn:
        upsert_markets(conn, [market], now_ms)
        insert_session(conn, 1, now_ms - 300_000, now_ms - 60_000, now_ms - 60_000, ["c1"])
        insert_event(conn, now_ms - 300_000, 1, "connected")
        insert_snapshot(conn, now_ms - 300_000, 1, "c1", "yes-c1", 0.50, 0.02, 0.50, 100)
        insert_rate(conn, now_ms - 300_000, "c1", 20)
    writer = connect(db_path)
    writer.execute("BEGIN IMMEDIATE")
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("COLUMNS", "200")

    def fail_connect(*args, **kwargs):
        raise AssertionError("report must not call connect")

    monkeypatch.setattr(cli_module, "connect", fail_connect)
    try:
        result = CliRunner().invoke(cli_module.app, ["report", "--hours", "1", "--capital", "200"])
    finally:
        writer.rollback()
        writer.close()
        conn.close()

    assert result.exit_code == 0, result.output
    assert "Market quality" in result.output


def test_csv_escapes_formula_strings_but_not_negative_numbers(tmp_path):
    conn = connect(":memory:")
    seed_small_database(conn)
    report = build_report(conn, Settings(_env_file=None), 1, 200, now_ms=3_600_000)
    base = report.rows[0]
    prefixes = ["=", "+", "-", "@", "\t", "\r"]
    rows = [
        replace(
            base,
            condition_id=f"id{index}",
            question=f"{prefix}question",
            slug=f"{prefix}slug",
            reasons=(f"{prefix}reason",),
            traded_usd=-12.5 if index == 0 else base.traded_usd,
        )
        for index, prefix in enumerate(prefixes)
    ]
    changed = replace(report, rows=tuple(rows))
    path = tmp_path / "escaped.csv"

    export_csv(changed, path)
    raw = path.read_text(encoding="utf-8")
    with path.open(encoding="utf-8", newline="") as handle:
        data = list(csv.DictReader(handle))

    assert len(data) == 6
    for index, prefix in enumerate(prefixes):
        row = data[index]
        assert row["condition_id"] == f"id{index}"
        assert row["question"] == "'" + prefix + "question"
        assert row["slug"] == "'" + prefix + "slug"
        assert row["reasons"] == "'" + prefix + "reason"
    assert " '-12.5" not in raw
    assert "'-12.5" not in raw
    assert float(data[0]["traded_usd"]) == pytest.approx(-12.5)
    assert data[0]["eligible"] == "True"


def test_report_render_shows_api_text_literally():
    conn = connect(":memory:")
    seed_small_database(conn)
    report = build_report(conn, Settings(_env_file=None), 1, 200, now_ms=3_600_000)
    base = report.rows[0]
    title = "[/red] a [b]"
    rows = (
        replace(base, condition_id="id1", slug=title, question="safe"),
        replace(base, condition_id="id2", slug="", question=title),
        replace(base, condition_id="[b]cid[/b]", slug="", question=""),
    )
    changed = replace(report, rows=rows)

    output = StringIO()
    Console(file=output, width=200, force_terminal=False).print(render_report(changed))
    text = output.getvalue()

    assert text.count(title) == 14
    assert text.count("[b]cid[/b]") == 7


def test_cli_report_survives_cp1252_redirect_with_emoji_title(tmp_path):
    db_path = tmp_path / "emoji.db"
    now_ms = int(time.time() * 1000)
    conn = connect(db_path)
    market = replace(make_market("c1"), question="Café 😀 [b]", slug="😀market")
    with conn:
        upsert_markets(conn, [market], now_ms)
        insert_session(conn, 1, now_ms - 300_000, now_ms - 60_000, now_ms - 60_000, ["c1"])
        insert_event(conn, now_ms - 300_000, 1, "connected")
        insert_snapshot(conn, now_ms - 300_000, 1, "c1", "yes-c1", 0.50, 0.02, 0.50, 100)
        insert_rate(conn, now_ms - 300_000, "c1", 20)
    conn.close()
    output_path = tmp_path / "report.txt"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252"
    env["PYTHONUTF8"] = "0"
    env["DB_PATH"] = str(db_path)
    env["COLUMNS"] = "160"
    with output_path.open("wb") as output:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "polymarket_mm.cli",
                "report",
                "--hours",
                "1",
                "--capital",
                "200",
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=Path(__file__).resolve().parents[1],
            timeout=60,
        )

    assert result.returncode == 0
    text = output_path.read_text(encoding="utf-8")
    assert "😀market" in text


def test_render_report_fits_80_and_120_with_large_numbers_and_long_slug():
    conn = connect(":memory:")
    seed_small_database(conn)
    report = build_report(conn, Settings(_env_file=None), 1, 200, now_ms=3_600_000)
    base = report.rows[0]
    long_title = "A very long market title with many words that should be clipped in tables"
    long_slug = "a-very-long-report-slug-" * 8
    rows = (
        replace(
            base,
            condition_id="id_candidate",
            question=long_title,
            slug=long_slug,
            reward_daily_usd=1234.56,
            mean_competing_usd=987654.0,
            mean_reward_rate_usd=4321.0,
            share=0.2051,
            yield_pct=45.5,
            our_score=47.0,
            competition_score=336.3,
            verdict="candidate",
            eligible=True,
            reason=None,
            below_min_payout=False,
        ),
        replace(
            base,
            condition_id="id_neutral",
            question="Neutral market",
            slug="neutral-market",
            verdict="neutral",
            eligible=True,
            reason=None,
            below_min_payout=True,
        ),
        replace(
            base,
            condition_id="id_risky",
            question="Risky market",
            slug="risky-market",
            verdict="risky",
            eligible=False,
            reason="below_min_size",
        ),
        replace(
            base,
            condition_id="id_insufficient",
            question="Insufficient market",
            slug="insufficient-market",
            verdict="insufficient_data",
            eligible=False,
            reason="price_out_of_range",
        ),
    )
    changed = replace(report, rows=rows)
    expected_numbers = [
        "1,234.56",
        "987,654.00",
        "4,321.00",
        "336.30",
        "20.5",
        "45.50",
    ]
    expected_verdicts = ["candidate", "neutral", "risky", "insufficient_data"]
    expected_statuses = [
        "eligible",
        "eligible, < $1/day",
        "below min size",
        "price out of range",
    ]

    for width in (80, 120):
        output = StringIO()
        Console(file=output, width=width, force_terminal=False).print(
            render_report(changed), soft_wrap=True
        )
        text = output.getvalue()
        lines = text.splitlines()

        for expected in expected_numbers + expected_verdicts + expected_statuses:
            assert expected in text
        assert long_slug in lines
        assert long_title not in text
        assert "insufficient_..." not in text
        money_line = next(line for line in lines if "$1,234.56" in line)
        assert "$987,654.00" in money_line
        table_lines = [line for line in lines if line != long_slug]
        assert max(len(line) for line in table_lines) <= width
