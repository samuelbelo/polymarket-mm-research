import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from polymarket_mm import cli as cli_module
from polymarket_mm.analytics import oracle as oracle_module
from polymarket_mm.analytics import oracle_data as oracle_data_module
from polymarket_mm.analytics.oracle import (
    LatencyMetrics,
    OracleReportConfig,
    build_oracle_report,
    decide_verdict,
    export_oracle_json,
    render_oracle_report,
)
from polymarket_mm.analytics.oracle_calibration import (
    calibration_stats,
    implied_sigma_digital,
    resolve_outcome,
    summarize_iv_diagnostic,
)
from polymarket_mm.analytics.oracle_data import (
    AssetData,
    OracleMarketInfo,
    evaluate_fair,
    fair_check_for_market,
    fair_series_for_market,
    load_asset_data,
    load_market_base,
    lookup_spot_with_heartbeat,
)
from polymarket_mm.analytics.oracle_pnl import build_sim_config
from polymarket_mm.oracle.fair import (
    SECONDS_PER_YEAR,
    digital_above,
    digital_above_array,
    digital_delta,
    ewma_realized_vol,
    fair_probability,
    year_fraction,
)
from polymarket_mm.storage.db import connect_readonly
from polymarket_mm.storage.oracle_db import connect_oracle

DAY_MS = 86_400_000
GRID_MS = 100
T0_DAY = (1_800_000_000_000 // DAY_MS) * DAY_MS
SYNTH_START = T0_DAY - 240_000
SYNTH_SPAN = 480_000
SIGMA0 = 0.6


def _spot_path(
    start_ms: int, span_ms: int, seed: int, sigma: float = SIGMA0
) -> tuple[np.ndarray, np.ndarray]:
    count = span_ms // GRID_MS + 1
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, sigma * math.sqrt(GRID_MS / 1000.0 / SECONDS_PER_YEAR), count)
    log_path = np.cumsum(steps)
    log_path -= log_path[0]
    spot = 46_000.0 * np.exp(log_path)
    grid = start_ms + np.arange(count, dtype=np.int64) * GRID_MS
    return grid, spot


def build_synthetic_db(
    path: Path,
    *,
    start_ms: int = SYNTH_START,
    span_ms: int = SYNTH_SPAN,
    snapshot_ms: int = 200,
    seed: int = 11,
    market_overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    conn = connect_oracle(path)
    try:
        grid, spot = _spot_path(start_ms, span_ms, seed)
        count = grid.size
        end_ms = int(grid[-1])
        rng = np.random.default_rng(seed + 1)
        expiry_ms = end_ms + 7_200_000
        spot0 = float(spot[0])
        specs = market_overrides or [
            {
                "condition_id": "m-yes",
                "slug": "bitcoin-above-yes",
                "strike": spot0 * 1.0005,
                "resolved_outcome": "yes",
                "binance_close": spot0 * 1.01,
            },
            {
                "condition_id": "m-close",
                "slug": "bitcoin-above-close",
                "strike": spot0 * 0.9995,
                "resolved_outcome": None,
                "binance_close": spot0 * 0.99,
            },
        ]
        n_grid = count
        t_years = (expiry_ms - grid).astype(np.float64) / 1000.0 / SECONDS_PER_YEAR
        derivative_expiry = expiry_ms + DAY_MS
        symbol = "BTCUSDT"

        with conn:
            conn.execute(
                "INSERT INTO sessions (id, started_ms, last_seen_ms, ended_ms) VALUES (?, ?, ?, ?)",
                (1, start_ms, end_ms, end_ms),
            )
            book_rows = []
            for index in range(n_grid):
                ts = int(grid[index])
                bid = float(spot[index] - 0.05)
                ask = float(spot[index] + 0.05)
                book_rows.append(
                    (
                        ts * 1_000_000,
                        ts,
                        symbol,
                        "book",
                        bid,
                        ask,
                        1.0,
                        1.0,
                        index + 1,
                    )
                )
            conn.executemany(
                "INSERT INTO binance_ticks (recv_ns, event_ms, symbol, kind, "
                "bid, ask, bid_qty, ask_qty, update_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                book_rows,
            )
            trade_rows = []
            for index in range(0, n_grid, 50):
                ts = int(grid[index])
                trade_rows.append(
                    (
                        ts * 1_000_000,
                        ts,
                        symbol,
                        "trade",
                        float(spot[index]),
                        1.0,
                        1,
                        ts,
                        index + 1,
                        1,
                    )
                )
            conn.executemany(
                "INSERT INTO binance_ticks (recv_ns, event_ms, symbol, kind, price, qty, "
                "is_buyer_maker, trade_ms, agg_id, trade_count) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                trade_rows,
            )
            kline_rows = []
            close_level = float(spot[0])
            kline_rng = np.random.default_rng(seed + 2)
            opens = [start_ms - (240 - index) * 60_000 for index in range(240)]
            for open_ms in opens:
                close_level *= float(math.exp(kline_rng.normal(0.0, 0.0004)))
                kline_rows.append(
                    (
                        start_ms * 1_000_000,
                        open_ms,
                        symbol,
                        "kline",
                        open_ms,
                        close_level,
                        close_level,
                        close_level,
                        close_level,
                        1.0,
                        1,
                    )
                )
            conn.executemany(
                "INSERT INTO binance_ticks (recv_ns, event_ms, symbol, kind, kline_open_ms, "
                "kline_open, kline_high, kline_low, kline_close, kline_volume, kline_closed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                kline_rows,
            )
            lot_times = list(range(start_ms - (start_ms % 10_000), end_ms + 1, 10_000))
            strikes = sorted({round(float(spec["strike"]), 2) for spec in specs})
            deribit_rows = []
            for lot_ts in lot_times:
                lot_index = int(np.clip((lot_ts - start_ms) // GRID_MS, 0, n_grid - 1))
                forward = float(spot[lot_index])
                for strike in strikes:
                    deribit_rows.append(
                        (
                            lot_ts * 1_000_000,
                            lot_ts,
                            "btc",
                            f"BTC-EXP-{strike}-C",
                            derivative_expiry,
                            strike,
                            "C",
                            60.0,
                            forward,
                            forward,
                        )
                    )
            conn.executemany(
                "INSERT INTO deribit_iv (recv_ns, ts_ms, asset, instrument_name, expiry_ts_ms, "
                "strike, option_type, mark_iv, underlying_price, index_price) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                deribit_rows,
            )
            for spec in specs:
                condition_id = str(spec["condition_id"])
                slug = str(spec["slug"])
                strike = round(float(spec["strike"]), 2)
                yes_token = f"yes-{condition_id}"
                no_token = f"no-{condition_id}"
                conn.execute(
                    "INSERT INTO oracle_markets (condition_id, asset, kind, strike, "
                    "expiry_ts_ms, event_slug, slug, question, yes_token, no_token, tick_size, "
                    "min_order_size, fee_rate, fee_exponent, fee_taker_only, reward_daily_usd, "
                    "rewards_min_size, rewards_max_spread, discovered_ms, updated_ms, "
                    "resolved_outcome, resolved_ms, binance_close) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        condition_id,
                        "btc",
                        "above",
                        strike,
                        expiry_ms,
                        slug,
                        slug,
                        f"Will Bitcoin be above {strike}?",
                        yes_token,
                        no_token,
                        0.001,
                        5.0,
                        0.01,
                        1.0,
                        1,
                        10.0,
                        5.0,
                        0.05,
                        start_ms,
                        start_ms,
                        spec.get("resolved_outcome"),
                        start_ms if spec.get("resolved_outcome") else None,
                        spec.get("binance_close"),
                    ),
                )
                p_true = digital_above_array(spot, strike, SIGMA0, t_years)
                delayed = np.concatenate((np.full(5, p_true[0]), p_true[:-5]))
                noise = rng.normal(0.0, 3e-4, n_grid)
                pm_series = np.clip(delayed + noise, 0.01, 0.99)
                snapshot_rows = []
                for ts in range(start_ms, end_ms + 1, snapshot_ms):
                    index = (ts - start_ms) // GRID_MS
                    if index >= n_grid:
                        break
                    mid = float(pm_series[index])
                    bid = max(0.001, mid - 0.01)
                    ask = min(0.999, mid + 0.01)
                    snapshot_rows.append(
                        (
                            ts,
                            ts,
                            1,
                            condition_id,
                            yes_token,
                            "mid",
                            bid,
                            ask,
                            mid,
                            ask - bid,
                            mid,
                            0.0,
                            0.0,
                            200.0,
                            200.0,
                            json.dumps([[bid, 100.0], [max(0.001, bid - 0.01), 100.0]]),
                            json.dumps([[ask, 100.0], [min(0.999, ask + 0.01), 100.0]]),
                        )
                    )
                conn.executemany(
                    "INSERT INTO book_snapshots (ts_ms, exchange_ts_ms, session_id, condition_id, "
                    "asset_id, reason, best_bid, best_ask, midpoint, spread, adjusted_midpoint, "
                    "eligible_bid_usd, eligible_ask_usd, q_bid, q_ask, top_bids, top_asks) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    snapshot_rows,
                )
                fair_rows = []
                for ts in range(start_ms, end_ms + 1, 5_000):
                    index = (ts - start_ms) // GRID_MS
                    if index >= n_grid:
                        break
                    spot_value = float(spot[index])
                    remaining = expiry_ms - ts
                    p_fair = digital_above(
                        spot_value,
                        strike,
                        SIGMA0,
                        remaining / 1000.0 / SECONDS_PER_YEAR,
                    )
                    mid = float(pm_series[index])
                    fair_rows.append(
                        (
                            ts,
                            ts * 1_000_000,
                            condition_id,
                            "btc",
                            spot_value,
                            strike,
                            remaining / 1000.0 / SECONDS_PER_YEAR,
                            SIGMA0,
                            "deribit",
                            p_fair,
                            mid - 0.01,
                            mid + 0.01,
                            mid,
                        )
                    )
                conn.executemany(
                    "INSERT INTO fair_values (ts_ms, recv_ns, condition_id, asset, spot, strike, "
                    "t_years, sigma, sigma_source, p_fair, pm_bid, pm_ask, pm_mid) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    fair_rows,
                )
                trade_rows_pm = []
                trade_seq = 0
                for ts in range(start_ms + 5_000, end_ms, 15_000):
                    index = (ts - start_ms) // GRID_MS
                    if index >= n_grid:
                        break
                    p_value = float(p_true[index])
                    for side, price in (
                        ("SELL", max(0.01, p_value - 0.08)),
                        ("BUY", min(0.99, p_value + 0.08)),
                    ):
                        trade_seq += 1
                        trade_rows_pm.append(
                            (
                                ts + trade_seq % 7,
                                ts,
                                1,
                                condition_id,
                                yes_token,
                                price,
                                30.0,
                                side,
                                0.0,
                                f"{condition_id}-tx-{trade_seq}",
                            )
                        )
                conn.executemany(
                    "INSERT INTO trades (ts_ms, exchange_ts_ms, session_id, condition_id, "
                    "asset_id, price, size, side, fee_rate_bps, transaction_hash) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    trade_rows_pm,
                )
        return {
            "grid": grid,
            "spot": spot,
            "expiry_ms": expiry_ms,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "strikes": [round(float(spec["strike"]), 2) for spec in specs],
            "condition_ids": [str(spec["condition_id"]) for spec in specs],
        }
    finally:
        conn.close()


# ---- loader -----------------------------------------------------------


def test_loader_recalculates_fair_and_respects_iv_scale(tmp_path):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path)
    conn = connect_readonly(path)
    try:
        row = conn.execute("SELECT * FROM oracle_markets WHERE condition_id = 'm-yes'").fetchone()
        info = OracleMarketInfo.from_row(row)
        asset = load_asset_data(conn, "btc")
        base = load_market_base(conn, info, asset)
        assert base is not None
        assert base.grid_ts_ms.shape == meta["grid"].shape
        evaluation, p_sim = fair_series_for_market(base, asset, 1.0)
        assert np.all(np.isfinite(p_sim)) or np.count_nonzero(np.isfinite(p_sim)) > 1000
        # Compare against the scalar formula at sampled points.
        indices = [0, 17, 250, base.grid_ts_ms.size // 2, base.grid_ts_ms.size - 1]
        for index in indices:
            spot_value = float(base.spot[index])
            sigma = float(evaluation.sigma[index])
            t_years = year_fraction(int(base.grid_ts_ms[index]), info.expiry_ts_ms)
            expected = digital_above(spot_value, info.strike, sigma, t_years)
            assert float(evaluation.p_fair[index]) == pytest.approx(expected, abs=1e-9)
            expected_delta = digital_delta(spot_value, info.strike, sigma, t_years)
            assert float(evaluation.delta[index]) == pytest.approx(expected_delta, rel=1e-9)
        assert (
            float(
                np.max(
                    np.abs(
                        evaluation.p_fair
                        - digital_above_array(
                            base.spot,
                            info.strike,
                            evaluation.sigma,
                            np.maximum(info.expiry_ts_ms - base.grid_ts_ms, 0)
                            / 1000.0
                            / SECONDS_PER_YEAR,
                        )
                    )
                )
            )
            < 1e-9
        )

        evaluation_scaled, _ = fair_series_for_market(base, asset, 0.9)
        mask = np.isfinite(evaluation.sigma)
        assert np.allclose(evaluation_scaled.sigma[mask], evaluation.sigma[mask] * 0.9, rtol=1e-12)
        assert (
            float(np.diff(evaluation_scaled.p_fair[np.isfinite(evaluation_scaled.p_fair)]).std())
            >= 0.0
        )
        scaled_value = float(evaluation_scaled.p_fair[indices[2]])
        base_value = float(evaluation.p_fair[indices[2]])
        assert abs(scaled_value - base_value) > 1e-6
        assert np.all(evaluation.from_deribit[mask])
    finally:
        conn.close()


def test_loader_spot_validity_deribit_fallback_and_book_gap(tmp_path):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path, span_ms=300_000)
    conn = connect_oracle(path)
    try:
        start = meta["start_ms"]
        # Spot gap from start + 60 s to start + 80 s: no book and no trade, a dead feed.
        conn.execute(
            "DELETE FROM binance_ticks WHERE symbol = 'BTCUSDT' AND kind IN ('book', 'trade') "
            "AND recv_ns >= ? AND recv_ns < ?",
            ((start + 60_000) * 1_000_000, (start + 80_000) * 1_000_000),
        )
        # Deribit gap from start + 120 s to start + 280 s (160 s > 120 s validity).
        conn.execute(
            "DELETE FROM deribit_iv WHERE asset = 'btc' AND ts_ms >= ? AND ts_ms < ?",
            (start + 120_000, start + 280_000),
        )
        # Book gap from start + 40 s to start + 110 s (70 s > 60 s gap).
        conn.execute(
            "DELETE FROM book_snapshots WHERE asset_id = 'yes-m-yes' AND ts_ms >= ? AND ts_ms < ?",
            (start + 40_000, start + 110_000),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM oracle_markets WHERE condition_id = 'm-yes'").fetchone()
        info = OracleMarketInfo.from_row(row)
        asset = load_asset_data(conn, "btc")
        base = load_market_base(conn, info, asset)
        assert base is not None
        grid = base.grid_ts_ms
        index = {int(ts): i for i, ts in enumerate(grid.tolist())}
        # Spot is valid up to 5 s after the last tick and then becomes NaN.
        assert math.isfinite(base.spot[index[start + 64_900]])
        assert math.isnan(base.spot[index[start + 65_100]])
        evaluation, p_sim = fair_series_for_market(base, asset, 1.0)
        assert math.isnan(evaluation.p_fair[index[start + 65_100]])
        assert math.isnan(p_sim[index[start + 65_100]])
        # Deribit valid before the gap, realized after 120 s without a lot.
        before = index[start + 50_000]
        after = index[start + 250_000]
        assert evaluation.from_deribit[before]
        assert not evaluation.from_deribit[after]
        closes = [
            float(r[0])
            for r in conn.execute(
                "SELECT kline_close FROM binance_ticks WHERE symbol = 'BTCUSDT' "
                "AND kind = 'kline' AND kline_open_ms + 60000 <= ? ORDER BY kline_open_ms",
                (int(grid[after]),),
            )
        ]
        expected_realized = ewma_realized_vol(closes)
        assert expected_realized is not None
        assert float(evaluation.sigma[after]) == pytest.approx(expected_realized, rel=1e-9)
        # Book gap more than 60 s: pm_mid NaN and p_fair_sim NaN, raw p_fair stays finite.
        in_gap = index[start + 100_000]
        assert not base.pm_valid[in_gap]
        assert math.isnan(base.pm_mid[in_gap])
        assert math.isnan(p_sim[in_gap])
        assert math.isfinite(evaluation.p_fair[in_gap])
        # After the next snapshot, the mid comes back.
        after_gap = index[start + 111_000]
        assert base.pm_valid[after_gap]
    finally:
        conn.close()


def test_lookup_spot_with_heartbeat_keeps_book_mid_while_trades_arrive():
    book_ts = np.array([0, 10_000], dtype=np.int64)
    book_mid = np.array([100.0, 110.0], dtype=np.float64)
    trade_ts = np.array([4_000, 9_000], dtype=np.int64)
    query = np.array([3_000, 5_000, 7_000, 9_500, 9_999, 10_000, 16_000], dtype=np.int64)
    got = lookup_spot_with_heartbeat(query, book_ts, book_mid, trade_ts, max_age_ms=5_000)
    # Book alone is fresh enough up to 5 s.
    assert got[0] == 100.0
    assert got[1] == 100.0
    # Book is 7 s old but the trade at 4 s is a heartbeat: keep the book mid.
    assert got[2] == 100.0
    # Trade at 9 s keeps the feed alive. The value is still the old book mid,
    # the book at 10 s is in the future and must not leak in.
    assert got[3] == 100.0
    assert got[4] == 100.0
    assert got[5] == 110.0
    # Last book 6 s ago, last trade 7 s ago: dead feed.
    assert math.isnan(got[6])


def test_lookup_spot_with_heartbeat_without_recent_tick_or_book_is_nan():
    book_ts = np.array([1_000], dtype=np.int64)
    book_mid = np.array([100.0], dtype=np.float64)
    # Neither book nor trade in the last 5 s. The trade at 9_600 is after the
    # query at 9_500 and must not count.
    trade_ts = np.array([4_000, 9_600], dtype=np.int64)
    query = np.array([0, 9_500, 9_600], dtype=np.int64)
    got = lookup_spot_with_heartbeat(query, book_ts, book_mid, trade_ts, max_age_ms=5_000)
    # No book at or before the query: NaN even though nothing is stale yet.
    assert math.isnan(got[0])
    assert math.isnan(got[1])
    assert got[2] == 100.0
    # Without trades it degrades to the plain forward fill with age limit.
    no_trades = lookup_spot_with_heartbeat(
        query, book_ts, book_mid, np.zeros(0, dtype=np.int64), max_age_ms=5_000
    )
    assert math.isnan(no_trades[0])
    assert math.isnan(no_trades[1])
    assert math.isnan(no_trades[2])
    empty = lookup_spot_with_heartbeat(
        query,
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.float64),
        trade_ts,
        max_age_ms=5_000,
    )
    assert np.all(np.isnan(empty))


def test_loader_quiet_book_stays_valid_while_binance_trades_arrive(tmp_path):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path, span_ms=300_000)
    conn = connect_oracle(path)
    try:
        start = meta["start_ms"]
        # The book ticker goes quiet from start + 60 s to start + 80 s, trades
        # keep arriving every 5 s.
        conn.execute(
            "DELETE FROM binance_ticks WHERE symbol = 'BTCUSDT' AND kind = 'book' "
            "AND recv_ns >= ? AND recv_ns < ?",
            ((start + 60_000) * 1_000_000, (start + 80_000) * 1_000_000),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM oracle_markets WHERE condition_id = 'm-yes'").fetchone()
        info = OracleMarketInfo.from_row(row)
        asset = load_asset_data(conn, "btc")
        base = load_market_base(conn, info, asset)
        assert base is not None
        index = {int(ts): i for i, ts in enumerate(base.grid_ts_ms.tolist())}
        last_pos = int(np.searchsorted(asset.spot_ts_ms, start + 59_900, side="right")) - 1
        assert int(asset.spot_ts_ms[last_pos]) == start + 59_900
        last_mid = float(asset.spot_mid[last_pos])
        for ts in (start + 65_100, start + 70_000, start + 79_900):
            assert float(base.spot[index[ts]]) == pytest.approx(last_mid)
        evaluation, p_sim = fair_series_for_market(base, asset, 1.0)
        assert math.isfinite(evaluation.p_fair[index[start + 65_100]])
        assert math.isfinite(p_sim[index[start + 65_100]])
        # The book mid at start + 80 s is used again as soon as it arrives.
        assert float(base.spot[index[start + 80_000]]) != pytest.approx(last_mid)
        # fair_check uses the same liveness rule, so every fair_values row compares.
        alive = fair_check_for_market(base, asset)
        assert alive["n"] == int(base.fair_ts_ms.size)

        # Without the trade heartbeat the same window is a dead feed.
        conn.execute(
            "DELETE FROM binance_ticks WHERE symbol = 'BTCUSDT' AND kind = 'trade' "
            "AND recv_ns >= ? AND recv_ns < ?",
            ((start + 60_000) * 1_000_000, (start + 80_000) * 1_000_000),
        )
        conn.commit()
        asset_dead = load_asset_data(conn, "btc")
        base_dead = load_market_base(conn, info, asset_dead)
        assert base_dead is not None
        assert math.isnan(base_dead.spot[index[start + 65_100]])
        dead = fair_check_for_market(base_dead, asset_dead)
        assert dead["n"] == alive["n"] - 3
    finally:
        conn.close()


def test_report_hedge_defaults_use_perp_taker_fee_and_50_usd_rebalance():
    report_config = OracleReportConfig()
    assert report_config.hedge_fee_rate == 0.0005
    assert report_config.hedge_rebalance_usd == 50.0
    sim_config = build_sim_config(
        capital=150.0,
        latency_ms=100,
        half_spread=0.01,
        hedge=True,
        queue_mode="conservative",
        reward_multiplier=1.0,
        markout_horizons_ms=(5_000,),
    )
    assert sim_config.hedge_fee_rate == 0.0005
    assert sim_config.hedge_rebalance_usd == 50.0


def test_loader_deribit_lot_available_only_at_recv_time(tmp_path):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path, span_ms=120_000)
    conn = connect_oracle(path)
    try:
        start = meta["start_ms"]
        lot_ts = start + 50_000
        available_ms = start + 50_500
        conn.execute(
            "UPDATE deribit_iv SET mark_iv = 90.0, recv_ns = ? WHERE asset = 'btc' AND ts_ms = ?",
            (available_ms * 1_000_000, lot_ts),
        )
        conn.commit()
    finally:
        conn.close()
    conn = connect_readonly(path)
    try:
        asset = load_asset_data(conn, "btc")
        assert start + 50_000 not in asset.lots_ts_ms.tolist()
        assert start + 50_500 in asset.lots_ts_ms.tolist()
        query = np.array([start + 50_200, start + 50_500], dtype=np.int64)
        evaluation = evaluate_fair(
            query,
            np.array([46_000.0, 46_000.0]),
            asset,
            46_000.0,
            meta["expiry_ms"],
            1.0,
        )
        assert evaluation.from_deribit.tolist() == [True, True]
        assert float(evaluation.sigma[0]) == pytest.approx(0.6, rel=1e-9)
        assert float(evaluation.sigma[1]) == pytest.approx(0.9, rel=1e-9)
    finally:
        conn.close()


def test_evaluate_fair_builds_each_vol_surface_once_per_asset(tmp_path, monkeypatch):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path, span_ms=120_000)
    conn = connect_readonly(path)
    try:
        asset = load_asset_data(conn, "btc")
    finally:
        conn.close()
    query = meta["start_ms"] + np.arange(20_000, 100_000, 5_000, dtype=np.int64)
    spot = np.full(query.shape, 46_000.0)
    expiry = meta["expiry_ms"]
    built: list[int] = []
    original = oracle_data_module._surface_from_lot

    def counting(points, as_of_ms):
        built.append(as_of_ms)
        return original(points, as_of_ms)

    monkeypatch.setattr(oracle_data_module, "_surface_from_lot", counting)
    # An explicit cache keeps the evaluation isolated from the asset.
    isolated = evaluate_fair(query, spot, asset, 46_000.0, expiry, 1.0, {})
    assert built
    assert asset.surface_cache == {}
    built.clear()
    shared = evaluate_fair(query, spot, asset, 46_000.0, expiry, 1.0)
    assert bool(np.any(shared.from_deribit))
    assert len(built) == len(asset.surface_cache) > 0
    built.clear()
    # Another strike and IV scale of the same asset rebuild nothing.
    other_shared = evaluate_fair(query, spot, asset, 47_000.0, expiry, 0.9)
    assert built == []
    other_isolated = evaluate_fair(query, spot, asset, 47_000.0, expiry, 0.9, {})
    for cached, fresh in ((shared, isolated), (other_shared, other_isolated)):
        assert np.array_equal(cached.sigma, fresh.sigma, equal_nan=True)
        assert np.array_equal(cached.p_fair, fresh.p_fair, equal_nan=True)
        assert np.array_equal(cached.delta, fresh.delta, equal_nan=True)
        assert cached.from_deribit.tolist() == fresh.from_deribit.tolist()


def test_worker_asset_cache_drops_older_cycle_tokens(monkeypatch):
    loaded: list[str] = []

    def fake_load(conn, asset):
        loaded.append(asset)
        return object()

    monkeypatch.setattr(oracle_module, "load_asset_data", fake_load)
    monkeypatch.setattr(oracle_module, "_WORKER_ASSETS", {})
    first = oracle_module._worker_asset(None, "db", "btc", "cycle-1")
    assert oracle_module._worker_asset(None, "db", "btc", "cycle-1") is first
    oracle_module._worker_asset(None, "db", "eth", "cycle-1")
    oracle_module._worker_asset(None, "other-db", "btc", "cycle-1")
    assert loaded == ["btc", "eth", "btc"]
    # A new cycle token frees the older cycle of that database only.
    oracle_module._worker_asset(None, "db", "btc", "cycle-2")
    assert set(oracle_module._WORKER_ASSETS) == {
        ("other-db", "btc", "cycle-1"),
        ("db", "btc", "cycle-2"),
    }


def test_evaluate_fair_at_expiry_does_not_require_sigma():
    expiry = 1_800_000_000_000
    asset = AssetData(
        asset="btc",
        spot_ts_ms=np.zeros(0, dtype=np.int64),
        spot_mid=np.zeros(0, dtype=np.float64),
        valid_close_ts_ms=np.zeros(0, dtype=np.int64),
        vol_by_count=np.full(1, np.nan, dtype=np.float64),
        trade_ts_ms=np.array([expiry - 5_000, expiry - 4_000], dtype=np.int64),
        trade_price=np.array([99.0, 101.0], dtype=np.float64),
        lots_ts_ms=np.zeros(0, dtype=np.int64),
        lots_points=[],
    )
    query = np.array([expiry, expiry + 1_000, expiry - 1_000], dtype=np.int64)
    spot = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    evaluation = evaluate_fair(query, spot, asset, 100.0, expiry, 1.0)
    assert float(evaluation.p_fair[0]) == 1.0
    assert float(evaluation.p_fair[1]) == 1.0
    assert math.isnan(float(evaluation.p_fair[2]))
    # Without any trade the indicator falls back to spot.
    no_trade_asset = AssetData(
        asset="btc",
        spot_ts_ms=asset.spot_ts_ms,
        spot_mid=asset.spot_mid,
        valid_close_ts_ms=asset.valid_close_ts_ms,
        vol_by_count=asset.vol_by_count,
        trade_ts_ms=np.zeros(0, dtype=np.int64),
        trade_price=np.zeros(0, dtype=np.float64),
        lots_ts_ms=asset.lots_ts_ms,
        lots_points=[],
    )
    below = evaluate_fair(
        np.array([expiry], dtype=np.int64),
        np.array([99.0]),
        no_trade_asset,
        100.0,
        expiry,
        1.0,
    )
    assert float(below.p_fair[0]) == 0.0


def _asset_with_realized_vol(sigma: float, since_ms: int) -> AssetData:
    return AssetData(
        asset="btc",
        spot_ts_ms=np.zeros(0, dtype=np.int64),
        spot_mid=np.zeros(0, dtype=np.float64),
        valid_close_ts_ms=np.array([since_ms], dtype=np.int64),
        vol_by_count=np.array([np.nan, sigma], dtype=np.float64),
        trade_ts_ms=np.zeros(0, dtype=np.int64),
        trade_price=np.zeros(0, dtype=np.float64),
        lots_ts_ms=np.zeros(0, dtype=np.int64),
        lots_points=[],
    )


def test_evaluate_fair_delta_is_nan_on_spot_gap_not_zero():
    expiry = 1_800_000_000_000
    start = expiry - 6 * 3_600_000
    asset = _asset_with_realized_vol(SIGMA0, start - 1)
    query = np.array([start, start + 100, start + 200], dtype=np.int64)
    spot = np.array([100.0, math.nan, 100.0], dtype=np.float64)
    evaluation = evaluate_fair(query, spot, asset, 100.0, expiry, 1.0)
    assert float(evaluation.delta[0]) > 0.0
    assert math.isnan(float(evaluation.delta[1]))
    assert float(evaluation.delta[2]) == pytest.approx(float(evaluation.delta[0]), rel=1e-4)


def test_evaluate_fair_delta_is_nan_without_sigma_before_expiry():
    expiry = 1_800_000_000_000
    start = expiry - 6 * 3_600_000
    no_vol_asset = AssetData(
        asset="btc",
        spot_ts_ms=np.zeros(0, dtype=np.int64),
        spot_mid=np.zeros(0, dtype=np.float64),
        valid_close_ts_ms=np.zeros(0, dtype=np.int64),
        vol_by_count=np.full(1, np.nan, dtype=np.float64),
        trade_ts_ms=np.zeros(0, dtype=np.int64),
        trade_price=np.zeros(0, dtype=np.float64),
        lots_ts_ms=np.zeros(0, dtype=np.int64),
        lots_points=[],
    )
    query = np.array([start, start + 100], dtype=np.int64)
    spot = np.array([100.0, 101.0], dtype=np.float64)
    evaluation = evaluate_fair(query, spot, no_vol_asset, 100.0, expiry, 1.0)
    assert np.all(np.isnan(evaluation.sigma))
    assert np.all(np.isnan(evaluation.delta))


def test_evaluate_fair_delta_is_zero_at_and_after_expiry():
    expiry = 1_800_000_000_000
    asset = _asset_with_realized_vol(SIGMA0, expiry - DAY_MS)
    query = np.array([expiry - 100, expiry, expiry + 100], dtype=np.int64)
    spot = np.array([100.0, 100.0, math.nan], dtype=np.float64)
    evaluation = evaluate_fair(query, spot, asset, 100.0, expiry, 1.0)
    assert float(evaluation.delta[0]) > 0.0
    assert float(evaluation.delta[1]) == 0.0
    # After expiry the hedge target is zero even without spot.
    assert float(evaluation.delta[2]) == 0.0


def test_loader_klines_dedupe_by_open_keeps_highest_recv_ns(tmp_path):
    path = tmp_path / "oracle.db"
    conn = connect_oracle(path)
    try:
        base_open = 1_800_000_000_000
        open_times = [base_open + index * 60_000 for index in range(4)]
        rows = [
            # Higher recv_ns first, then lower recv_ns with a bogus close.
            (2_000_000, open_times[0], 105.0),
            (1_000_000, open_times[0], 999.0),
            (2_000_000, open_times[1], 110.0),
            (2_000_000, open_times[2], 120.0),
            (2_000_000, open_times[3], 130.0),
        ]
        with conn:
            conn.executemany(
                "INSERT INTO binance_ticks (recv_ns, event_ms, symbol, kind, "
                "kline_open_ms, kline_open, kline_high, kline_low, kline_close, "
                "kline_volume, kline_closed) "
                "VALUES (?, ?, 'BTCUSDT', 'kline', ?, 100.0, 100.0, 100.0, ?, 1.0, 1)",
                [(recv, open_ms, open_ms, close) for recv, open_ms, close in rows],
            )
    finally:
        conn.close()
    conn = connect_readonly(path)
    try:
        asset = load_asset_data(conn, "btc")
        query_ts = np.array([open_times[-1] + 60_000], dtype=np.int64)
        got = float(asset.realized_vol_at(query_ts)[0])
        expected = ewma_realized_vol([105.0, 110.0, 120.0, 130.0])
        wrong = ewma_realized_vol([999.0, 110.0, 120.0, 130.0])
        assert expected is not None and wrong is not None
        assert got == pytest.approx(expected, rel=1e-12)
        assert got != pytest.approx(wrong, rel=1e-6)
    finally:
        conn.close()


def test_loader_last_candle_regime_uses_last_trade_and_realized_vol(tmp_path):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path, span_ms=180_000)
    conn = connect_oracle(path)
    try:
        expiry = meta["start_ms"] + 170_000
        conn.execute(
            "UPDATE oracle_markets SET expiry_ts_ms = ? WHERE condition_id = 'm-yes'",
            (expiry,),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM oracle_markets WHERE condition_id = 'm-yes'").fetchone()
        info = OracleMarketInfo.from_row(row)
        asset = load_asset_data(conn, "btc")
        base = load_market_base(conn, info, asset)
        assert base is not None
        assert int(base.grid_ts_ms[-1]) == expiry
        evaluation, _ = fair_series_for_market(base, asset, 1.0)
        grid = base.grid_ts_ms.tolist()
        for ts_target in (expiry - 55_000, expiry - 10_000, expiry):
            index = grid.index(ts_target)
            spot_value = float(base.spot[index])
            trade_pos = int(np.searchsorted(asset.trade_ts_ms, ts_target, side="right")) - 1
            last_price = float(asset.trade_price[trade_pos])
            closes = [
                float(r[0])
                for r in conn.execute(
                    "SELECT kline_close FROM binance_ticks WHERE symbol = 'BTCUSDT' "
                    "AND kind = 'kline' AND kline_open_ms + 60000 <= ? ORDER BY kline_open_ms",
                    (ts_target,),
                )
            ]
            realized = ewma_realized_vol(closes)
            assert realized is not None
            expected = fair_probability(
                spot_value,
                info.strike,
                ts_target,
                expiry,
                float(evaluation.sigma[index]),
                sigma_short=realized,
                last_price=last_price,
            )
            assert float(evaluation.p_fair[index]) == pytest.approx(expected, abs=1e-12)
        # Just outside the last minute, the digital model is used.
        index_before = grid.index(expiry - 61_000)
        t_years = year_fraction(expiry - 61_000, expiry)
        expected_before = digital_above(
            float(base.spot[index_before]),
            info.strike,
            float(evaluation.sigma[index_before]),
            t_years,
        )
        assert float(evaluation.p_fair[index_before]) == pytest.approx(expected_before, abs=1e-9)
    finally:
        conn.close()


def test_loader_disconnected_to_sync_and_one_sided_book(tmp_path):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path, span_ms=180_000)
    conn = connect_oracle(path)
    try:
        start = meta["start_ms"]
        conn.execute(
            "INSERT INTO feed_events (ts_ms, session_id, event, asset_id, detail) "
            "VALUES (?, 1, 'disconnected', NULL, 'stale')",
            (start + 30_000,),
        )
        # The snapshot at start + 51 s is the next sync snapshot.
        conn.execute(
            "UPDATE book_snapshots SET reason = 'sync' WHERE asset_id = 'yes-m-yes' AND ts_ms = ?",
            (start + 51_000,),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM oracle_markets WHERE condition_id = 'm-yes'").fetchone()
        info = OracleMarketInfo.from_row(row)
        asset = load_asset_data(conn, "btc")
        base = load_market_base(conn, info, asset)
        assert base is not None
        index = {int(ts): i for i, ts in enumerate(base.grid_ts_ms.tolist())}
        assert base.pm_valid[index[start + 29_000]]
        assert not base.pm_valid[index[start + 35_000]]
        assert not base.pm_valid[index[start + 50_900]]
        assert base.pm_valid[index[start + 51_000]]
        # A market whose only snapshots are one sided has no usable book.
        conn.execute("UPDATE book_snapshots SET top_asks = '[]' WHERE asset_id = 'yes-m-close'")
        conn.commit()
        row_close = conn.execute(
            "SELECT * FROM oracle_markets WHERE condition_id = 'm-close'"
        ).fetchone()
        info_close = OracleMarketInfo.from_row(row_close)
        base_close = load_market_base(conn, info_close, asset)
        assert base_close is not None
        assert not base_close.has_book
        assert not np.any(base_close.pm_valid)
        config = OracleReportConfig(workers=1, show_progress=False)
        report = build_oracle_report(conn, config)
        assert report.markets_without_book == 1
        close_market = next(m for m in report.markets if m["condition_id"] == "m-close")
        assert close_market["has_book"] is False
        assert close_market["leadlag"]["sufficient"] is False
        assert close_market["leadlag"]["reason"] == "no_book"
        data = report.to_dict()
        close_report = next(m for m in data["markets"] if m["condition_id"] == "m-close")
        for by_half in close_report["pnl"].values():
            for result in by_half.values():
                assert result["quoted_ms"] == 0
                assert result["fills_count"] == 0
    finally:
        conn.close()


def test_loader_trade_no_conversion_and_dedupe(tmp_path):
    path = tmp_path / "oracle.db"
    meta = build_synthetic_db(path, span_ms=120_000)
    conn = connect_oracle(path)
    try:
        start = meta["start_ms"]
        with conn:
            conn.execute("DELETE FROM trades WHERE condition_id = 'm-yes'")
            conn.executemany(
                "INSERT INTO trades (ts_ms, exchange_ts_ms, session_id, condition_id, "
                "asset_id, price, size, side, fee_rate_bps, transaction_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        start + 1_000,
                        start + 1_000,
                        1,
                        "m-yes",
                        "yes-m-yes",
                        0.55,
                        10.0,
                        "BUY",
                        0.0,
                        "tx1",
                    ),
                    (
                        start + 1_000,
                        start + 1_000,
                        1,
                        "m-yes",
                        "no-m-yes",
                        0.45,
                        10.0,
                        "SELL",
                        0.0,
                        "tx1",
                    ),
                    (
                        start + 2_000,
                        start + 2_000,
                        1,
                        "m-yes",
                        "no-m-yes",
                        0.40,
                        25.0,
                        "BUY",
                        0.0,
                        "tx2",
                    ),
                    (
                        start + 2_000,
                        start + 2_000,
                        1,
                        "m-yes",
                        "yes-m-yes",
                        0.60,
                        25.0,
                        "SELL",
                        0.0,
                        "tx3",
                    ),
                ],
            )
        row = conn.execute("SELECT * FROM oracle_markets WHERE condition_id = 'm-yes'").fetchone()
        info = OracleMarketInfo.from_row(row)
        asset = load_asset_data(conn, "btc")
        base = load_market_base(conn, info, asset)
        assert base is not None
        trades = [(t.ts_ms, round(t.price, 6), t.size, t.taker_side) for t in base.trades]
        assert trades == [
            (start + 1_000, 0.55, 10.0, "BUY"),
            (start + 2_000, 0.6, 25.0, "SELL"),
            (start + 2_000, 0.6, 25.0, "SELL"),
        ]
    finally:
        conn.close()


# ---- lead-lag / calibration / verdict / report ------------------------


def test_leadlag_pure_recover_delay_and_negative():
    from polymarket_mm.analytics.oracle_leadlag import analyze_leadlag

    rng = np.random.default_rng(3)
    count = 12_000
    fair = np.empty(count)
    fair[0] = 0.5
    fair[1:] = 0.5 + np.cumsum(rng.normal(0.0, 0.002, count - 1))
    fair = np.clip(fair, 0.1, 0.9)
    grid = np.arange(count, dtype=np.int64) * 100
    spot = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 1e-4, count)))
    # Delayed PM: pm(t) = fair(t - 500 ms) + small noise.
    delayed = np.concatenate((np.full(5, fair[0]), fair[:-5])) + rng.normal(0, 1e-5, count)
    result = analyze_leadlag(grid, spot, fair, delayed, pm_changes=1000)
    assert result.sufficient
    assert result.hundred_ms.peak_lag_ms is not None
    assert abs(result.hundred_ms.peak_lag_ms - 500) <= 100
    assert result.one_sec.peak_lag_ms is not None
    assert abs(result.one_sec.peak_lag_ms - 500) <= 200
    assert len(result.hundred_ms.curve) == 201
    assert len(result.one_sec.curve) == 201
    assert result.regression.r2 is not None and result.regression.r2 > 0.7
    assert result.regression.beta is not None and result.regression.beta > 0.5
    # No delay.
    aligned = fair + rng.normal(0, 1e-5, count)
    zero_result = analyze_leadlag(grid, spot, fair, aligned, pm_changes=1000)
    assert zero_result.hundred_ms.peak_lag_ms == pytest.approx(0.0, abs=100)
    # PM leads by 500 ms.
    leading = np.concatenate((fair[5:], np.full(5, fair[-1]))) + rng.normal(0, 1e-5, count)
    lead_result = analyze_leadlag(grid, spot, fair, leading, pm_changes=1000)
    assert lead_result.hundred_ms.peak_lag_ms is not None
    assert abs(lead_result.hundred_ms.peak_lag_ms + 500) <= 100


def test_reach_time_matches_synthetic_delay():
    from polymarket_mm.analytics.oracle_leadlag import reach_analysis

    count = 1_500
    grid = np.arange(count, dtype=np.int64) * 100
    spot = np.full(count, 100.0)
    spot[300:] = 100.3
    fair = np.full(count, 0.4)
    fair[300:] = 0.6
    pm = np.concatenate((np.full(5, fair[0]), fair[:-5]))
    result = reach_analysis(grid, spot, fair, pm)
    assert result.events == 1
    assert result.censored == 0
    assert len(result.reached_ms) == 1
    assert result.reached_ms[0] == pytest.approx(500.0, abs=100.0)
    # A second jump less than 60 s after the first is deduplicated.
    spot2 = spot.copy()
    spot2[600:] = 100.8
    fair2 = fair.copy()
    fair2[600:] = 0.75
    pm2 = np.concatenate((np.full(5, fair2[0]), fair2[:-5]))
    result2 = reach_analysis(grid, spot2, fair2, pm2)
    assert result2.events == 1
    # A jump well after 60 s counts as another event.
    spot3 = np.full(count, 100.0)
    spot3[300:] = 100.3
    spot3[1_100:] = 100.6
    fair3 = np.full(count, 0.4)
    fair3[300:] = 0.6
    fair3[1_100:] = 0.8
    pm3 = np.concatenate((np.full(5, fair3[0]), fair3[:-5]))
    result3 = reach_analysis(grid, spot3, fair3, pm3)
    assert result3.events == 2


def test_aggregate_leadlag_pools_sufficient_markets():
    from polymarket_mm.analytics.oracle_leadlag import aggregate_leadlag, analyze_leadlag

    results = []
    for seed in (5, 6):
        rng = np.random.default_rng(seed)
        count = 8_000
        fair = np.empty(count)
        fair[0] = 0.5
        fair[1:] = 0.5 + np.cumsum(rng.normal(0.0, 0.002, count - 1))
        fair = np.clip(fair, 0.1, 0.9)
        grid = np.arange(count, dtype=np.int64) * 100
        spot = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 1e-4, count)))
        delayed = np.concatenate((np.full(5, fair[0]), fair[:-5]))
        pm = delayed + rng.normal(0.0, 1e-5, count)
        results.append(analyze_leadlag(grid, spot, fair, pm, pm_changes=800))
    pooled = aggregate_leadlag(results)
    assert pooled["markets_included"] == 2
    assert pooled["markets_excluded"] == 0
    assert len(pooled["curve"]) == 201
    assert pooled["peak_lag_ms"] == pytest.approx(500.0, abs=100.0)
    assert pooled["r2"] is not None and pooled["r2"] > 0.7
    rng = np.random.default_rng(9)
    grid = np.arange(4_000, dtype=np.int64) * 100
    fair = np.full(4_000, 0.5)
    spot = np.full(4_000, 100.0)
    small = analyze_leadlag(grid, spot, fair, fair, pm_changes=10)
    pooled_small = aggregate_leadlag([small])
    assert pooled_small["markets_included"] == 0
    assert pooled_small["markets_excluded"] == 1
    assert pooled_small["peak_lag_ms"] is None


def test_calibration_stats_hand_computed():
    y = 1.0
    expiry = 10_000_000
    samples = [
        (expiry - 25_000, 0.9, 0.5),
        (expiry - 30_000, 0.7, 0.6),
        (expiry - 5_000, 0.2, 0.8),
    ]
    stats = calibration_stats(samples, y, expiry)
    assert stats["samples"] == 3
    brier_fair = ((0.9 - 1) ** 2 + (0.7 - 1) ** 2 + (0.2 - 1) ** 2) / 3
    brier_pm = ((0.5 - 1) ** 2 + (0.6 - 1) ** 2 + (0.8 - 1) ** 2) / 3
    assert stats["brier_fair"] == pytest.approx(brier_fair)
    assert stats["brier_pm"] == pytest.approx(brier_pm)
    assert stats["logloss_fair"] == pytest.approx(
        -math.log(0.9) / 3 - math.log(0.7) / 3 - math.log(0.2) / 3
    )
    assert stats["logloss_pm"] == pytest.approx(
        -math.log(0.5) / 3 - math.log(0.6) / 3 - math.log(0.8) / 3
    )
    assert stats["buckets"]["<10min"]["samples"] == 3
    assert stats["buckets"][">6h"]["samples"] == 0
    # Clip at 1e-4.
    clipped = calibration_stats([(expiry - 5_000, 1.0, 0.0)], 1.0, expiry)
    assert clipped["logloss_fair"] == pytest.approx(-math.log(1.0 - 1e-4), rel=1e-3)
    assert clipped["logloss_pm"] == pytest.approx(-math.log(1e-4), rel=1e-9)


def test_resolution_fallback_and_mismatch(tmp_path):
    assert resolve_outcome(None, 101.0, 100.0) == (1.0, "binance_close", False)
    assert resolve_outcome(None, 99.0, 100.0) == (0.0, "binance_close", False)
    assert resolve_outcome("yes", 101.0, 100.0) == (1.0, "resolved", False)
    assert resolve_outcome("yes", 99.0, 100.0) == (1.0, "resolved", True)
    assert resolve_outcome("no", 99.0, 100.0) == (0.0, "resolved", False)
    assert resolve_outcome(None, None, 100.0) == (None, None, False)

    path = tmp_path / "oracle.db"
    build_synthetic_db(
        path,
        span_ms=120_000,
        market_overrides=[
            {
                "condition_id": "m-mismatch",
                "slug": "bitcoin-above-mismatch",
                "strike": 46_000.0,
                "resolved_outcome": "yes",
                "binance_close": 45_000.0,
            }
        ],
    )
    conn = connect_readonly(path)
    try:
        report = build_oracle_report(conn, OracleReportConfig(workers=1, show_progress=False))
        data = report.to_dict()
        assert data["calibration"] is not None
        mismatch = data["calibration"]["resolution_mismatch"]
        assert len(mismatch) == 1
        assert mismatch[0]["condition_id"] == "m-mismatch"
        market = data["markets"][0]
        assert market["resolution"]["resolution_source"] == "resolved"
    finally:
        conn.close()


def test_calibration_ignores_markets_without_analyzed_data(tmp_path):
    path = tmp_path / "oracle.db"
    build_synthetic_db(path, span_ms=30_000, snapshot_ms=1_000)
    conn = connect_oracle(path)
    try:
        with conn:
            conn.execute(
                "INSERT INTO oracle_markets (condition_id, asset, kind, strike, "
                "expiry_ts_ms, event_slug, slug, question, yes_token, no_token, "
                "tick_size, min_order_size, fee_rate, fee_exponent, fee_taker_only, "
                "reward_daily_usd, rewards_min_size, rewards_max_spread, discovered_ms, "
                "updated_ms, resolved_outcome, resolved_ms, binance_close) "
                "SELECT 'm-extra', asset, kind, strike, expiry_ts_ms, event_slug, "
                "'m-extra-slug', question, 'yes-extra', 'no-extra', tick_size, "
                "min_order_size, fee_rate, fee_exponent, fee_taker_only, reward_daily_usd, "
                "rewards_min_size, rewards_max_spread, discovered_ms, updated_ms, 'yes', "
                "resolved_ms, strike - 100 FROM oracle_markets WHERE condition_id = 'm-yes'"
            )
    finally:
        conn.close()
    conn = connect_readonly(path)
    try:
        report = build_oracle_report(
            conn,
            OracleReportConfig(
                workers=1,
                show_progress=False,
                latencies=(100,),
                half_spreads=(0.01,),
            ),
        )
        data = report.to_dict()
        assert data["markets_total"] == 2
        assert data["calibration"] is not None
        assert data["calibration"]["markets_resolved"] == 2
        assert data["calibration"]["resolution_mismatch"] == []
    finally:
        conn.close()


def test_implied_sigma_recovers_sigma_and_handles_no_root():
    from polymarket_mm.oracle.fair import norm_cdf

    spot, strike, t_years = 46_000.0, 45_500.0, 2.0 / 24.0 / 365.0
    for sigma in (0.3, 0.6, 1.0):
        price = digital_above(spot, strike, sigma, t_years)
        if price <= 0.02 or price >= 0.98:
            continue
        recovered = implied_sigma_digital(price, spot, strike, t_years)
        assert recovered == pytest.approx(sigma, rel=1e-5)
    # Out of the money strike with price above the maximum has no root.
    otm_spot, otm_strike = 45_000.0, 46_000.0
    k = math.log(otm_spot / otm_strike)
    max_d2 = -math.sqrt(2.0 * abs(k))
    no_root_price = min(0.94, norm_cdf(max_d2) + 0.05)
    assert implied_sigma_digital(no_root_price, otm_spot, otm_strike, t_years) is None
    # Out-of-the-money strike with two roots returns the smaller sigma branch.
    near_otm_spot = 45_900.0
    near_otm_strike = 46_000.0
    small_sigma = 0.6
    price = digital_above(near_otm_spot, near_otm_strike, small_sigma, t_years)
    recovered = implied_sigma_digital(price, near_otm_spot, near_otm_strike, t_years)
    assert recovered == pytest.approx(small_sigma, rel=1e-5)
    near_k = math.log(near_otm_spot / near_otm_strike)
    assert recovered <= math.sqrt(2.0 * abs(near_k)) / math.sqrt(t_years) + 1e-12


def test_iv_diagnostic_summary_medians():
    samples = [
        {"asset": "btc", "bucket": "1h-6h", "sigma_pm": 0.7, "sigma_model": 0.5, "realized": 0.4},
        {"asset": "btc", "bucket": "1h-6h", "sigma_pm": 0.6, "sigma_model": 0.5, "realized": 0.3},
        {"asset": "eth", "bucket": "<10min", "sigma_pm": 0.9, "sigma_model": 0.6, "realized": 0.5},
    ]
    summary = summarize_iv_diagnostic(samples)
    assert summary["total"]["samples"] == 3
    assert summary["total"]["sigma_pm_median"] == pytest.approx(0.7)
    assert summary["total"]["ratio_median"] == pytest.approx(1.4)
    bucket = summary["_by_bucket"]["1h-6h"]
    assert bucket["samples"] == 2
    assert bucket["sigma_pm_median"] == pytest.approx(0.65)
    assert bucket["realized_median"] == pytest.approx(0.35)
    assert bucket["by_asset"]["btc"]["samples"] == 2
    assert summary["by_asset"]["eth"]["samples"] == 1


def _metrics(**overrides: Any) -> LatencyMetrics:
    values: dict[str, Any] = {
        "net_pnl_usd": 12.0,
        "markout_30s_per_share": 0.002,
        "positive_days": 2,
        "quoted_markets": 3,
        "positive_markets": 3,
        "filled_markets": 3,
        "markets_total": 3,
    }
    values.update(overrides)
    return LatencyMetrics(**values)


def test_decide_verdict_cases():
    # insufficient_data with provisional go.
    result = decide_verdict(
        observed_hours=24.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(),
        metrics_15=_metrics(),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "insufficient_data"
    assert result.provisional_verdict == "go"
    assert any("insuficientes" in reason for reason in result.reasons)

    # no_go by lag <= 0.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=0.0,
        metrics_100=_metrics(),
        metrics_15=_metrics(),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert any("Lag" in reason for reason in result.reasons)

    # no_go by negative 15 ms P&L.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(),
        metrics_15=_metrics(net_pnl_usd=-0.5),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert any("15 ms" in reason for reason in result.reasons)

    # go.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(),
        metrics_15=_metrics(),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "go"

    # go_conditional_aws: 100 ms fails markout, 15 ms passes.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(markout_30s_per_share=-0.001),
        metrics_15=_metrics(markout_30s_per_share=0.002),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "go_conditional_aws"
    assert any("AWS eu-west-1" in reason for reason in result.reasons)
    assert any("PrivateLink" in reason for reason in result.reasons)

    # calibration failure.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(),
        metrics_15=_metrics(),
        fair_brier=0.15,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert result.criteria["100"]["calibration_brier_fair_le_pm"]["pass"] is False

    # missing calibration fails.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(),
        metrics_15=_metrics(),
        fair_brier=None,
        pm_brier=None,
    )
    assert result.verdict == "no_go"
    assert any("Calibração ausente" in reason for reason in result.reasons)

    # days failure.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(positive_days=1),
        metrics_15=_metrics(positive_days=1),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert any("dias UTC" in reason for reason in result.reasons)

    # positive markets fraction failure.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(quoted_markets=5, positive_markets=2),
        metrics_15=_metrics(quoted_markets=5, positive_markets=2),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert any("mercados cotados" in reason for reason in result.reasons)

    # More than 3 UTC days uses 2/3 of days.
    result = decide_verdict(
        observed_hours=120.0,
        observed_utc_days=6,
        lag_ms=500.0,
        metrics_100=_metrics(positive_days=4),
        metrics_15=_metrics(positive_days=4),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "go"
    result = decide_verdict(
        observed_hours=120.0,
        observed_utc_days=6,
        lag_ms=500.0,
        metrics_100=_metrics(positive_days=3),
        metrics_15=_metrics(positive_days=3),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"

    # Zero observed UTC days cannot approve the days criterion.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=0,
        lag_ms=500.0,
        metrics_100=_metrics(positive_days=2),
        metrics_15=_metrics(positive_days=2),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert result.criteria["100"]["positive_days"]["pass"] is False
    assert any("Sem dias UTC" in reason for reason in result.reasons)

    # positive_days cannot exceed observed_utc_days.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(positive_days=4),
        metrics_15=_metrics(positive_days=4),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert result.criteria["100"]["positive_days"]["pass"] is False

    # Missing 30 s markout fails and explains the missing data.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(markout_30s_per_share=None),
        metrics_15=_metrics(markout_30s_per_share=None),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert result.criteria["100"]["markout_30s_per_share"]["pass"] is False
    assert any("ausente" in reason for reason in result.reasons)

    # Zero net P&L does not trigger the 15 ms negative gate but does not pass.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=500.0,
        metrics_100=_metrics(net_pnl_usd=0.0),
        metrics_15=_metrics(net_pnl_usd=0.0),
        fair_brier=0.10,
        pm_brier=0.12,
    )
    assert result.verdict == "no_go"
    assert result.criteria["15"]["net_pnl_usd"]["pass"] is False
    assert not any("15 ms negativo" in reason for reason in result.reasons)
    assert any("não é positivo" in reason for reason in result.reasons)

    # Null lag and null calibration fail by lack of data.
    result = decide_verdict(
        observed_hours=100.0,
        observed_utc_days=3,
        lag_ms=None,
        metrics_100=_metrics(),
        metrics_15=_metrics(),
        fair_brier=None,
        pm_brier=None,
    )
    assert result.verdict == "no_go"
    assert result.criteria["100"]["peak_lag_ms"]["pass"] is False
    assert result.criteria["100"]["calibration_brier_fair_le_pm"]["pass"] is False


def test_full_report_grid_sums_stress_and_export(tmp_path):
    path = tmp_path / "oracle.db"
    build_synthetic_db(path)
    conn = connect_readonly(path)
    try:
        started = time.perf_counter()
        config = OracleReportConfig(workers=1, show_progress=False)
        report = build_oracle_report(conn, config)
        elapsed = time.perf_counter() - started
        assert report.markets_total == 2
        assert report.observed_hours == pytest.approx(SYNTH_SPAN / 3_600_000.0, abs=0.01)
        assert report.runtime_sec > 0.0
        assert report.verdict == "insufficient_data"
        assert report.provisional_verdict is not None
        data = report.to_dict()
        assert data["runtime_sec"] == pytest.approx(report.runtime_sec)
        # P&L grid: 2 latencies x 4 spreads = 8 rows.
        assert len(data["pnl"]["scenarios"]) == 8
        lat_h = {(row["latency_ms"], row["half_spread"]) for row in data["pnl"]["scenarios"]}
        assert lat_h == {(lat, h) for lat in (100, 15) for h in (0.005, 0.01, 0.02, 0.03)}
        # Sum per day matches the sum of the per-market daily maps.
        for row in data["pnl"]["scenarios"]:
            assert sum(row["daily_pnl"].values()) == pytest.approx(row["pnl_marked"], abs=1e-6)
            assert len(row["daily_pnl"]) == 2
        # Total across markets matches sum of per-market results.
        for row in data["pnl"]["scenarios"]:
            latency = str(row["latency_ms"])
            half_key = f"{row['half_spread']:g}"
            market_sum = sum(
                market["pnl"][latency][half_key]["pnl_net_hedged"] for market in data["markets"]
            )
            assert row["pnl_net_hedged"] == pytest.approx(market_sum, abs=1e-6)
        # Stress has five scenarios for each latency.
        for latency in ("100", "15"):
            section = data["stress"][latency]
            names = [entry["name"] for entry in section["scenarios"]]
            assert names == ["reward_zero", "latency_x2", "queue_worse", "iv_low", "iv_high"]
            assert section["best_h_in_sample"] is True
            assert section["worst"]["pnl_net_hedged"] is not None
        # reward multiplier zero changes nothing when the market reward is zero.
        # (Covered in a dedicated test without reward.)
        # fair check matches the stored fair values.
        assert data["fair_check"]["n"] > 0
        assert data["fair_check"]["max_abs_diff"] < 1e-9
        # calibration present, both resolutions, no mismatch.
        assert data["calibration"] is not None
        assert data["calibration"]["markets_resolved"] == 2
        assert data["calibration"]["resolution_mismatch"] == []
        sources = {m["condition_id"]: m["resolution"]["resolution_source"] for m in data["markets"]}
        assert sources == {"m-yes": "resolved", "m-close": "binance_close"}
        assert data["calibration"]["iv_diagnostic"]["total"]["samples"] > 0
        # JSON export has no NaN and parses cleanly.
        out = tmp_path / "nested" / "report.json"
        export_oracle_json(report, out)
        raw = out.read_text(encoding="utf-8")
        assert "NaN" not in raw and "Infinity" not in raw
        parsed = json.loads(raw)
        assert parsed["verdict"] == "insufficient_data"
        # Rich render works at 80 columns without ellipsis in any header cell.
        from rich.console import Console

        console = Console(record=True, width=80)
        console.print(render_oracle_report(report))
        text = console.export_text()
        assert "Oracle Report" in text
        assert "Lead-lag" in text
        assert "Calibracao" in text
        assert "Estresse" in text
        assert "Veredito" in text
        assert "…" not in text
        assert elapsed < 120.0
    finally:
        conn.close()


def test_stress_reward_zero_is_identical_when_no_reward(tmp_path):
    path = tmp_path / "oracle.db"
    build_synthetic_db(
        path,
        span_ms=120_000,
        market_overrides=[
            {
                "condition_id": "m-no-reward",
                "slug": "bitcoin-above-no-reward",
                "strike": 46_000.0,
                "resolved_outcome": "yes",
                "binance_close": 46_500.0,
            }
        ],
    )
    conn = connect_oracle(path)
    try:
        conn.execute("UPDATE oracle_markets SET reward_daily_usd = 0.0")
        conn.commit()
    finally:
        conn.close()
    conn = connect_readonly(path)
    try:
        config = OracleReportConfig(
            workers=1,
            show_progress=False,
            latencies=(100,),
            half_spreads=(0.01,),
        )
        report = build_oracle_report(conn, config)
        data = report.to_dict()
        section = data["stress"]["100"]
        base = section["base_pnl_net_hedged"]
        reward_zero = next(e for e in section["scenarios"] if e["name"] == "reward_zero")
        assert reward_zero["pnl_net_hedged"] == pytest.approx(base, abs=1e-12)
        assert reward_zero["delta_vs_base"] == pytest.approx(0.0, abs=1e-12)
    finally:
        conn.close()


def test_cli_oracle_report_runs_and_writes_json(tmp_path):
    path = tmp_path / "oracle.db"
    build_synthetic_db(path, span_ms=60_000, snapshot_ms=500)
    out = tmp_path / "out" / "oracle_report.json"
    started = time.perf_counter()
    result = CliRunner().invoke(
        cli_module.app,
        [
            "oracle-report",
            "--db",
            str(path),
            "--out",
            str(out),
            "--workers",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["verdict"] == "insufficient_data"
    assert data["runtime_sec"] > 0.0
    assert data["hedge"] is False
    assert "markets" in data
    combined_output = result.output + getattr(result, "stderr", "")
    assert "Base mercado 1 de 2" in combined_output
    assert "Estresse mercado 1 de 2" in combined_output
    assert time.perf_counter() - started < 120.0


def test_parallel_workers_match_sequential(tmp_path):
    path = tmp_path / "oracle.db"
    build_synthetic_db(path, span_ms=60_000, snapshot_ms=1_000)
    conn = connect_readonly(path)
    try:
        common = {
            "latencies": (100,),
            "half_spreads": (0.01,),
            "show_progress": False,
        }
        sequential = build_oracle_report(conn, OracleReportConfig(workers=1, **common))
        parallel = build_oracle_report(conn, OracleReportConfig(workers=2, **common))
        seq_data = sequential.to_dict()
        par_data = parallel.to_dict()
        assert seq_data["verdict"] == par_data["verdict"]
        assert seq_data["markets_total"] == par_data["markets_total"]
        assert par_data["pnl"]["scenarios"][0]["pnl_net_hedged"] == pytest.approx(
            seq_data["pnl"]["scenarios"][0]["pnl_net_hedged"]
        )
        assert par_data["stress"]["100"]["base_pnl_net_hedged"] == pytest.approx(
            seq_data["stress"]["100"]["base_pnl_net_hedged"]
        )
    finally:
        conn.close()


def test_report_missing_markout_and_zero_fills_fail_criteria(tmp_path):
    path = tmp_path / "oracle.db"
    build_synthetic_db(path, span_ms=30_000, snapshot_ms=1_000)
    conn = connect_readonly(path)
    try:
        no_horizon = build_oracle_report(
            conn,
            OracleReportConfig(
                workers=1,
                show_progress=False,
                latencies=(100,),
                half_spreads=(0.01,),
                markout_horizons_ms=(),
            ),
        )
        criteria = no_horizon.to_dict()["criteria"]["100"]
        assert criteria["markout_30s_per_share"]["value"] is None
        assert criteria["markout_30s_per_share"]["pass"] is False
    finally:
        conn.close()
    conn = connect_oracle(path)
    try:
        with conn:
            conn.execute("DELETE FROM book_snapshots")
            conn.execute("DELETE FROM trades")
    finally:
        conn.close()
    conn = connect_readonly(path)
    try:
        no_fills = build_oracle_report(
            conn,
            OracleReportConfig(
                workers=1,
                show_progress=False,
                latencies=(100,),
                half_spreads=(0.01,),
            ),
        )
        data = no_fills.to_dict()
        criteria = data["criteria"]["100"]
        assert criteria["markout_30s_per_share"]["value"] is None
        assert criteria["markout_30s_per_share"]["pass"] is False
        assert criteria["net_pnl_usd"]["value"] == pytest.approx(0.0)
        assert criteria["net_pnl_usd"]["pass"] is False
        assert any("ausente" in reason for reason in data["reasons"])
        assert any("não é positivo" in reason for reason in data["reasons"])
    finally:
        conn.close()


def test_render_80_columns_with_hedge_has_no_ellipsis(tmp_path):
    from rich.console import Console

    path = tmp_path / "oracle.db"
    build_synthetic_db(path, span_ms=30_000, snapshot_ms=2_000)
    conn = connect_readonly(path)
    try:
        report = build_oracle_report(
            conn,
            OracleReportConfig(
                workers=1,
                show_progress=False,
                hedge=True,
                latencies=(100,),
                half_spreads=(0.01,),
            ),
        )
        console = Console(record=True, width=80)
        console.print(render_oracle_report(report))
        text = console.export_text()
        assert "…" not in text
        assert "P&L de market making" in text
        assert "Hedge (Binance)" in text
        assert "Net c/ hedge $" in text or "Net c/" in text
    finally:
        conn.close()


def test_market_filter_and_max_markets(tmp_path):
    path = tmp_path / "oracle.db"
    build_synthetic_db(path, span_ms=30_000, snapshot_ms=1_000)
    conn = connect_readonly(path)
    try:
        filtered = build_oracle_report(
            conn,
            OracleReportConfig(
                workers=1,
                show_progress=False,
                markets=["bitcoin-above-close"],
                latencies=(100,),
                half_spreads=(0.01,),
            ),
        )
        assert filtered.markets_total == 1
        assert filtered.markets[0]["condition_id"] == "m-close"
        limited = build_oracle_report(
            conn,
            OracleReportConfig(
                workers=1,
                show_progress=False,
                max_markets=1,
                latencies=(100,),
                half_spreads=(0.01,),
            ),
        )
        assert limited.markets_total == 1
    finally:
        conn.close()


def test_empty_database_report_and_render(tmp_path):
    path = tmp_path / "empty.db"
    conn = connect_oracle(path)
    try:
        report = build_oracle_report(
            conn,
            OracleReportConfig(workers=1, show_progress=False),
        )
        assert report.verdict == "insufficient_data"
        assert report.message is not None
        assert report.markets_total == 0
        assert report.calibration is None
        assert report.provisional_verdict is not None
        data = report.to_dict()
        assert data["verdict"] == "insufficient_data"
        assert data["leadlag"]["peak_lag_ms"] is None
        from rich.console import Console

        console = Console(record=True, width=200)
        console.print(render_oracle_report(report))
        text = console.export_text()
        assert "Oracle Report" in text
        assert "insufficient_data" in text
    finally:
        conn.close()
