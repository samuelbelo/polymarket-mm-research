import importlib
import importlib.util
import json
import os
import random
import signal
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from polymarket_mm.analytics.oracle import (
    OracleReportConfig,
    _run_phase_stress,
    assemble_oracle_report,
    build_oracle_report,
    compute_market_base,
    observed_window,
    scan_markets,
)
from polymarket_mm.dashboard import money as money_module
from polymarket_mm.dashboard.money import (
    LiveMoney,
    MoneyEngine,
    _diagnosis_action,
    _diagnosis_best,
    _diagnosis_leak,
    _fmt_cents,
    _fmt_hours,
    _fmt_usd,
    _format_br,
    _format_decimal,
    _hedge_worsening_sentence,
    without_hedge_result,
)
from polymarket_mm.oracle.types import FeeSchedule
from polymarket_mm.simulator.fees import taker_fee_usd
from polymarket_mm.simulator.oracle_sim import (
    BookTick,
    FairSeries,
    OracleSimConfig,
    SimMarket,
    TradeTick,
    run_market,
)
from polymarket_mm.storage.db import connect_readonly
from polymarket_mm.storage.oracle_db import connect_oracle

_spec = importlib.util.spec_from_file_location(
    "test_oracle_report_fixture",
    Path(__file__).with_name("test_oracle_report.py"),
)
_fixture = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(_fixture)
build_synthetic_db = _fixture.build_synthetic_db

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
TICK = 0.001
RECORDER_PIDS = {52436, 62232}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return int(code.value) == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate_test_pid(pid: int) -> None:
    if pid in RECORDER_PIDS:
        raise AssertionError(f"refusing to kill recorder pid {pid}")
    if pid <= 0 or not _pid_alive(pid):
        return
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x0001, False, int(pid))
        if handle:
            try:
                kernel32.TerminateProcess(handle, 1)
            finally:
                kernel32.CloseHandle(handle)
        return
    os.kill(pid, signal.SIGKILL)


# ---- simulator bucket invariants --------------------------------------


def _sim_market(expiry_ts_ms: int = 10_000_000_000) -> SimMarket:
    return SimMarket(
        condition_id="c1",
        tick_size=TICK,
        min_order_size=5.0,
        fee=FeeSchedule(0.01, 1.0, True),
        expiry_ts_ms=expiry_ts_ms,
        reward_daily_usd=864.0,
        rewards_min_size=5.0,
        rewards_max_spread=0.04,
    )


def _sim_config(*, hedge: bool) -> OracleSimConfig:
    return OracleSimConfig(
        half_spread=0.01,
        inventory_skew=0.01,
        order_notional_usd=25.0,
        max_inventory_usd=50.0,
        latency_ms=100,
        requote_ticks=2.0,
        min_requote_interval_ms=200,
        min_edge_price=0.02,
        stop_before_expiry_ms=0,
        queue_mode="conservative",
        reward_multiplier=1.0,
        markout_horizons_ms=(5_000, 30_000, 300_000),
        hedge=hedge,
        hedge_fee_rate=0.001,
        hedge_rebalance_usd=5.0,
    )


def _multi_day_scenario(resolution: float | None) -> dict[str, Any]:
    day_start = (1_800_000_000_000 // DAY_MS) * DAY_MS
    start = day_start + 23 * HOUR_MS
    end = start + 2 * HOUR_MS
    step_ms = 5_000
    count = (end - start) // step_ms + 1
    ts = start + np.arange(count, dtype=np.int64) * step_ms
    p_fair = np.full(count, 0.5, dtype=np.float64)
    spot = 100.0 + 2.0 * (ts - start).astype(np.float64) / float(end - start)
    delta = np.full(count, 0.05, dtype=np.float64)
    fair = FairSeries(ts_ms=ts, p_fair=p_fair, spot=spot, delta=delta)
    books = [
        BookTick(
            ts_ms=int(ts_ms),
            bids=((0.48, 100.0),),
            asks=((0.52, 100.0),),
            q_bid=0.0,
            q_ask=0.0,
        )
        for ts_ms in range(start, end + 1, 60_000)
    ]
    trades: list[TradeTick] = []
    for ts_ms in range(start + 30_000, end, 120_000):
        trades.append(TradeTick(ts_ms=ts_ms, price=0.49, size=100.0, taker_side="SELL"))
        trades.append(TradeTick(ts_ms=ts_ms + 100, price=0.51, size=100.0, taker_side="BUY"))
    return {
        "start": start,
        "end": end,
        "fair": fair,
        "books": books,
        "trades": trades,
        "resolution": resolution,
        "market": _sim_market(expiry_ts_ms=end + DAY_MS),
    }


def _utc_day(ts_ms: int) -> str:
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")


def test_pnl_buckets_invariants_and_option_is_additive():
    scenario = _multi_day_scenario(resolution=None)
    market = scenario["market"]
    fair = scenario["fair"]
    books = scenario["books"]
    trades = scenario["trades"]
    start = scenario["start"]
    end = scenario["end"]

    plain = run_market(
        market,
        _sim_config(hedge=True),
        fair,
        books,
        trades,
        start_ms=start,
        end_ms=end,
        resolution=None,
    )
    bucketed = run_market(
        market,
        _sim_config(hedge=True),
        fair,
        books,
        trades,
        start_ms=start,
        end_ms=end,
        resolution=None,
        pnl_bucket_ms=30 * 60_000,
    )
    assert plain.pnl_buckets == ()
    assert bucketed.to_dict() == plain.to_dict()
    bucket_ms = 30 * 60_000
    assert len(bucketed.pnl_buckets) == end // bucket_ms - start // bucket_ms + 1
    assert bucketed.fills_count > 0
    assert bucketed.hedge_trades > 0
    assert bucketed.reward_usd > 0.0
    bucket_sums = bucketed.pnl_buckets
    assert sum(item.pnl for item in bucket_sums) == pytest.approx(bucketed.pnl_net, abs=1e-6)
    assert sum(item.pnl + item.hedge_pnl for item in bucket_sums) == pytest.approx(
        bucketed.pnl_net_hedged,
        abs=1e-6,
    )
    assert sum(item.spread_captured for item in bucket_sums) == pytest.approx(
        bucketed.spread_captured_usd,
        abs=1e-6,
    )
    for horizon, expected in bucketed.markout_usd.items():
        assert sum(item.markout[horizon] for item in bucket_sums) == pytest.approx(
            expected,
            abs=1e-6,
        )
    assert sum(item.fills for item in bucket_sums) == bucketed.fills_count
    assert sum(item.volume_usd for item in bucket_sums) == pytest.approx(
        bucketed.volume_usd,
        abs=1e-6,
    )
    # Daily aggregation matches daily_pnl once the liquidation adjustment is isolated.
    for day_label, expected in bucketed.daily_pnl.items():
        day_buckets = [item for item in bucket_sums if _utc_day(item.ts_ms) == day_label]
        adjustment = sum(item.liquidation_adjustment for item in day_buckets)
        assert sum(item.pnl for item in day_buckets) - adjustment == pytest.approx(
            expected,
            abs=1e-6,
        )
    adjustments = [item.liquidation_adjustment for item in bucket_sums]
    assert adjustments[-1] == pytest.approx(bucketed.pnl_net - bucketed.pnl_marked, abs=1e-9)
    assert all(value == 0.0 for value in adjustments[:-1])
    # No new key leaked into the serialized simulator result.
    assert "pnl_buckets" not in bucketed.to_dict()
    assert json.loads(json.dumps(bucketed.to_dict(), allow_nan=False))["pnl_net"] == pytest.approx(
        bucketed.pnl_net
    )

    resolved = _multi_day_scenario(resolution=1.0)
    resolved_result = run_market(
        resolved["market"],
        _sim_config(hedge=False),
        resolved["fair"],
        scenario["books"],
        scenario["trades"],
        start_ms=resolved["start"],
        end_ms=resolved["end"],
        resolution=1.0,
        pnl_bucket_ms=30 * 60_000,
    )
    assert all(item.liquidation_adjustment == 0.0 for item in resolved_result.pnl_buckets)
    assert sum(item.pnl for item in resolved_result.pnl_buckets) == pytest.approx(
        resolved_result.pnl_net,
        abs=1e-6,
    )
    for day_label, expected in resolved_result.daily_pnl.items():
        day_sum = sum(
            item.pnl for item in resolved_result.pnl_buckets if _utc_day(item.ts_ms) == day_label
        )
        assert day_sum == pytest.approx(expected, abs=1e-6)


def test_hedge_does_not_change_fills_or_pnl_net():
    scenario = _multi_day_scenario(resolution=0.0)
    unhedged = run_market(
        scenario["market"],
        _sim_config(hedge=False),
        scenario["fair"],
        scenario["books"],
        scenario["trades"],
        start_ms=scenario["start"],
        end_ms=scenario["end"],
        resolution=0.0,
    )
    hedged = run_market(
        scenario["market"],
        _sim_config(hedge=True),
        scenario["fair"],
        scenario["books"],
        scenario["trades"],
        start_ms=scenario["start"],
        end_ms=scenario["end"],
        resolution=0.0,
        pnl_bucket_ms=30 * 60_000,
    )
    assert hedged.hedge_trades > 0
    assert [(f.ts_ms, f.side, f.price, f.shares, f.reason) for f in hedged.fills] == [
        (f.ts_ms, f.side, f.price, f.shares, f.reason) for f in unhedged.fills
    ]
    assert hedged.pnl_net == pytest.approx(unhedged.pnl_net, abs=1e-12)
    assert hedged.pnl_liquidated == pytest.approx(unhedged.pnl_liquidated, abs=1e-12)
    assert unhedged.hedge_pnl == 0.0
    assert unhedged.pnl_net_hedged == unhedged.pnl_net
    assert hedged.pnl_net_hedged == pytest.approx(
        hedged.pnl_net + hedged.hedge_pnl - hedged.hedge_fees
    )


# ---- report refactor equivalence --------------------------------------


def _db_only(tmp_path: Path, name: str) -> Path:
    return tmp_path / name


def test_assemble_matches_build_and_buckets_do_not_leak(tmp_path):
    db_path = _db_only(tmp_path, "oracle.db")
    build_synthetic_db(db_path, span_ms=120_000, snapshot_ms=1_000)
    config = OracleReportConfig(
        capital=150.0,
        hedge=True,
        show_progress=False,
        latencies=(100, 15),
        half_spreads=(0.01, 0.02),
    )
    conn = connect_readonly(db_path)
    try:
        official = build_oracle_report(conn, config)
        info_list = scan_markets(conn, config)
        start_ms, end_ms = observed_window(conn)
        results = []
        analyzed_infos = []
        for info in info_list:
            result = compute_market_base(
                str(db_path),
                info,
                config,
                pnl_bucket_ms=60_000,
            )
            if result is not None:
                results.append(result)
                analyzed_infos.append(info)
        observed_hours = (
            max(0.0, (end_ms - start_ms) / 3_600_000.0)
            if start_ms is not None and end_ms is not None
            else 0.0
        )
        assert any(result.pnl_buckets for result in results)
        no_stress = assemble_oracle_report(
            config,
            window_start_ms=start_ms,
            window_end_ms=end_ms,
            observed_hours=observed_hours,
            infos=info_list,
            base_results=results,
            stress_results=None,
        )
        assert no_stress.stress == {}
        best_h = {
            str(lat): float(official.pnl["best"][str(lat)]["half_spread"])
            for lat in config.latencies
        }
        stress_results = _run_phase_stress(conn, analyzed_infos, config, best_h)
        assembled = assemble_oracle_report(
            config,
            window_start_ms=start_ms,
            window_end_ms=end_ms,
            observed_hours=observed_hours,
            infos=info_list,
            base_results=results,
            stress_results=stress_results,
        )
    finally:
        conn.close()
    official_dict = official.to_dict()
    assembled_dict = assembled.to_dict()
    for data in (official_dict, assembled_dict):
        data.pop("runtime_sec", None)
    assert assembled_dict == official_dict
    assert "pnl_buckets" not in json.dumps(official_dict, allow_nan=False)
    assert "pnl_buckets" not in json.dumps(
        assemble_oracle_report(
            config,
            window_start_ms=start_ms,
            window_end_ms=end_ms,
            observed_hours=observed_hours,
            infos=info_list,
            base_results=results,
            stress_results=None,
        ).to_dict(),
        allow_nan=False,
    )
    assert official.verdict == assembled.verdict
    assert official.provisional_verdict == assembled.provisional_verdict
    assert official.reasons == assembled.reasons


# ---- MoneyEngine payload contract -------------------------------------


def _make_db(tmp_path: Path, name: str = "oracle.db", **kwargs: Any) -> Path:
    path = tmp_path / name
    build_synthetic_db(path, **kwargs)
    return path


_CACHE_SPEC = [
    {
        "condition_id": "m-cache",
        "slug": "bitcoin-above-cache",
        "strike": 46_020.0,
        "resolved_outcome": "yes",
        "binance_close": 46_500.0,
    }
]


def _scenario_row(report: Any, latency_key: str, half_spread: float) -> dict[str, Any]:
    for row in report.pnl["scenarios"]:
        if (
            int(row["latency_ms"]) == int(latency_key)
            and abs(float(row["half_spread"]) - float(half_spread)) < 1e-12
        ):
            return row
    raise AssertionError(f"scenario row not found for {latency_key} {half_spread}")


def _expected_light(report: Any) -> str:
    official = str(report.verdict)
    provisional = report.provisional_verdict
    effective = provisional if official == "insufficient_data" and provisional else official
    return {
        "go": "go",
        "go_conditional_aws": "attention",
        "no_go": "no_go",
    }.get(str(effective), "unknown")


def test_money_engine_matches_standard_report_and_hedged_metrics(tmp_path):
    db_path = _make_db(tmp_path, span_ms=60_000, snapshot_ms=1_000)
    conn = connect_readonly(db_path)
    try:
        official = build_oracle_report(
            conn,
            OracleReportConfig(capital=150.0, hedge=False, show_progress=False),
        )
        official_hedged = build_oracle_report(
            conn,
            OracleReportConfig(capital=150.0, hedge=True, show_progress=False),
        )
    finally:
        conn.close()
    now_ms = 1_799_971_100_000
    engine = MoneyEngine(
        db_path,
        capital=150.0,
        workers=0,
        bucket_ms=60_000,
        now_ms=lambda: now_ms,
    )
    payload = engine.run_once()
    assert payload["status"] == "ready"
    assert payload["capital"] == pytest.approx(150.0)
    assert payload["pending_capital"] is None
    assert payload["progress"] is None
    assert payload["error"] is None
    assert payload["data_end_ms"] == official.window_end_ms
    assert payload["window"]["required_hours"] == pytest.approx(72.0)
    assert payload["window"]["observed_hours"] == pytest.approx(official.observed_hours)
    verdict = payload["verdict"]
    assert verdict["official"] == official.verdict
    assert verdict["provisional"] == official.provisional_verdict
    assert verdict["is_provisional"] is (official.verdict == "insufficient_data")
    assert verdict["reasons"] == official.reasons
    assert verdict["light"] == _expected_light(official)
    assert len(verdict["criteria"]) == 6
    for item in verdict["criteria"]:
        assert set(item) == {"key", "label", "value", "threshold", "pass_100", "pass_15"}
    verdict_hedged = payload["verdict_hedged"]
    assert set(verdict_hedged) == {"light", "official", "provisional", "is_provisional"}
    assert verdict_hedged["official"] == official_hedged.verdict
    assert verdict_hedged["provisional"] == official_hedged.provisional_verdict
    assert verdict_hedged["is_provisional"] is (official_hedged.verdict == "insufficient_data")
    assert verdict_hedged["light"] == _expected_light(official_hedged)
    assert payload["default_latency"] == "100"
    assert set(payload["scenarios"]) == {"100", "15"}
    for latency_key in ("100", "15"):
        scenario = payload["scenarios"][latency_key]
        best = official.pnl["best"][latency_key]
        chosen_h = float(best["half_spread"])
        no_hedge_row = _scenario_row(official, latency_key, chosen_h)
        hedged_row = _scenario_row(official_hedged, latency_key, chosen_h)
        assert scenario["latency_ms"] == int(latency_key)
        assert scenario["half_spread"] == pytest.approx(chosen_h)
        assert scenario["net_usd"] == pytest.approx(best["pnl_net"], abs=1e-6)
        assert scenario["net_usd"] == pytest.approx(no_hedge_row["pnl_net"], abs=1e-6)
        assert scenario["net_hedged_usd"] == pytest.approx(
            hedged_row["pnl_net_hedged"],
            abs=1e-6,
        )
        assert scenario["hedge_usd"] == pytest.approx(
            scenario["net_hedged_usd"] - scenario["net_usd"],
            abs=1e-6,
        )
        assert scenario["gross_edge_usd"] == pytest.approx(
            no_hedge_row["spread_captured_usd"],
            abs=1e-6,
        )
        assert scenario["adverse_selection_usd"] == pytest.approx(
            no_hedge_row["adverse_selection_usd"]["30000"],
            abs=1e-6,
        )
        adverse_by_horizon = scenario["adverse_selection_by_horizon"]
        assert set(adverse_by_horizon) == {"5000", "30000", "300000"}
        for horizon in ("5000", "30000", "300000"):
            assert adverse_by_horizon[horizon] == pytest.approx(
                no_hedge_row["adverse_selection_usd"][horizon],
                abs=1e-6,
            )
        expected_fees = -float(no_hedge_row["maker_fees_usd"])
        assert scenario["fees_usd"] == pytest.approx(expected_fees, abs=1e-6)
        assert scenario["reward_usd"] == pytest.approx(no_hedge_row["reward_usd"], abs=1e-6)
        expected_marked = float(no_hedge_row["pnl_marked"])
        expected_liquidation = float(no_hedge_row["pnl_net"]) - expected_marked
        assert scenario["marked_usd"] == pytest.approx(expected_marked, abs=1e-6)
        assert scenario["liquidation_usd"] == pytest.approx(expected_liquidation, abs=1e-6)
        assert scenario["marked_usd"] + scenario["liquidation_usd"] == pytest.approx(
            scenario["net_usd"],
            abs=1e-6,
        )
        assert scenario["fills"] == best["fills_count"] == no_hedge_row["fills_count"]
        assert scenario["volume_usd"] == pytest.approx(no_hedge_row["volume_usd"], abs=1e-6)
        assert scenario["markets_total"] == official.markets_total
        assert scenario["markets_quoted"] == best["quoted_markets"]
        assert scenario["markets_filled"] == best["filled_markets"]
        assert (
            scenario["markets_positive"]
            == official.criteria[latency_key]["positive_markets_fraction"]["positive_markets"]
        )
        expected_open_markets = 0
        expected_open_shares = 0.0
        half_key = f"{chosen_h:g}"
        for market in official.markets:
            market_row = market["pnl"].get(latency_key, {}).get(half_key)
            if not isinstance(market_row, dict):
                continue
            inventory = float(market_row.get("inventory_end") or 0.0)
            if not bool(market_row.get("resolved")) and abs(inventory) > 1e-9:
                expected_open_markets += 1
                expected_open_shares += abs(inventory)
        assert scenario["open_inventory_markets"] == expected_open_markets
        assert scenario["inventory_end_shares"] == pytest.approx(expected_open_shares, abs=1e-9)
        assert scenario["gross_edge_usd"] + scenario["adverse_selection_usd"] + scenario[
            "fees_usd"
        ] + scenario["reward_usd"] + scenario["other_usd"] == pytest.approx(
            scenario["marked_usd"],
            abs=1e-6,
        )
        assert scenario["net_usd"] + scenario["hedge_usd"] == pytest.approx(
            scenario["net_hedged_usd"],
            abs=1e-6,
        )
        assert len(scenario["candidates"]) == 4
        for candidate in scenario["candidates"]:
            assert set(candidate) == {"half_spread", "net_usd", "net_hedged_usd"}
            candidate_plain = _scenario_row(official, latency_key, candidate["half_spread"])
            candidate_hedged = _scenario_row(official_hedged, latency_key, candidate["half_spread"])
            assert candidate["net_usd"] == pytest.approx(candidate_plain["pnl_net"], abs=1e-6)
            assert candidate["net_hedged_usd"] == pytest.approx(
                candidate_hedged["pnl_net_hedged"],
                abs=1e-6,
            )
        assert scenario["fees_usd"] <= 0.0
        expected_markout = official.criteria[latency_key]["markout_30s_per_share"]["value"]
        if expected_markout is None:
            assert scenario["markout_30s_per_share"] is None
        else:
            assert scenario["markout_30s_per_share"] == pytest.approx(
                expected_markout,
                abs=1e-12,
            )
    pnl_rows = payload["pnl_rows"]
    assert pnl_rows["bucket_ms"] == 60_000
    columns = pnl_rows["columns"]
    assert set(columns) == set(money_module.PNL_COLUMNS)
    json.dumps(pnl_rows, allow_nan=False)
    lengths = {len(values) for values in columns.values()}
    assert len(lengths) == 1
    row_count = lengths.pop()
    unique_ts = len(set(columns["ts"]))
    unique_assets = len(set(columns["ativo"]))
    unique_faixas = len(set(columns["faixa"]))
    latencies = set(columns["latencia_ms"])
    assert row_count == unique_ts * unique_assets * unique_faixas * len(latencies)
    for lat_key in ("100", "15"):
        indices = [i for i, lat in enumerate(columns["latencia_ms"]) if lat == int(lat_key)]
        assert sum(columns["pnl_usd"][i] for i in indices) == pytest.approx(
            payload["scenarios"][lat_key]["net_usd"],
            abs=1e-6,
        )
        assert sum(columns["pnl_hedge_usd"][i] for i in indices) == pytest.approx(
            payload["scenarios"][lat_key]["hedge_usd"],
            abs=1e-6,
        )
        assert sum(columns["liquidacao_usd"][i] for i in indices) == pytest.approx(
            payload["scenarios"][lat_key]["liquidation_usd"],
            abs=1e-6,
        )
        assert sum(columns["pnl_marcado_usd"][i] for i in indices) == pytest.approx(
            payload["scenarios"][lat_key]["marked_usd"],
            abs=1e-6,
        )
        for i in indices:
            assert columns["pnl_marcado_usd"][i] == pytest.approx(
                columns["pnl_usd"][i] - columns["liquidacao_usd"][i],
                abs=1e-9,
            )
        assert sum(columns["ganho_bruto_usd"][i] for i in indices) == pytest.approx(
            payload["scenarios"][lat_key]["gross_edge_usd"],
            abs=1e-6,
        )
        assert sum(columns["selecao_adversa_usd"][i] for i in indices) == pytest.approx(
            payload["scenarios"][lat_key]["adverse_selection_usd"],
            abs=1e-6,
        )
        assert sum(columns["fills"][i] for i in indices) == payload["scenarios"][lat_key]["fills"]
        assert sum(columns["volume_usd"][i] for i in indices) == pytest.approx(
            payload["scenarios"][lat_key]["volume_usd"],
            abs=1e-6,
        )
        max_ts = max(columns["ts"])
        last_rows = [i for i in indices if columns["ts"][i] == max_ts]
        assert sum(columns["pnl_acum_usd"][i] for i in last_rows) == pytest.approx(
            payload["scenarios"][lat_key]["net_usd"],
            abs=1e-6,
        )
        assert sum(columns["pnl_acum_hedge_usd"][i] for i in last_rows) == pytest.approx(
            payload["scenarios"][lat_key]["net_hedged_usd"],
            abs=1e-6,
        )
        assert sum(columns["pnl_marcado_acum_usd"][i] for i in last_rows) == pytest.approx(
            payload["scenarios"][lat_key]["marked_usd"],
            abs=1e-6,
        )
        assert sum(columns["pnl_marcado_acum_hedge_usd"][i] for i in last_rows) == pytest.approx(
            payload["scenarios"][lat_key]["marked_usd"]
            + payload["scenarios"][lat_key]["hedge_usd"],
            abs=1e-6,
        )
        assert all(columns["ativo"][i].isupper() for i in indices)
        assert all(columns["faixa"][i] in ("<1h", "1h-6h", ">6h") for i in indices)
    diagnosis = payload["diagnosis"]
    assert [item["key"] for item in diagnosis] == ["best", "leak", "action"]
    for item in diagnosis:
        assert set(item) == {"key", "title", "text", "tone"}
        assert item["tone"] in ("good", "warn", "bad", "neutral")
        assert 0 < len(item["text"]) <= 240
        assert "\u2014" not in item["text"] and "\x3b" not in item["text"]
        for banned in ("leverage", "robust", "seamless", "comprehensive", "crucial"):
            assert banned not in item["text"].lower()
    notes_text = " ".join(payload["notes"])
    assert "residual" in notes_text
    assert "marcado a preço justo" in notes_text
    assert "relatório padrão sem hedge" in notes_text
    assert "mesmo half-spread" in notes_text
    generated_texts = (
        [item["text"] for item in diagnosis]
        + [item["title"] for item in diagnosis]
        + list(payload["notes"])
        + [item["label"] for item in verdict["criteria"]]
    )
    for text in generated_texts:
        assert "_" not in text
        for internal in (
            "other_usd",
            "gross_edge",
            "adverse_selection",
            "fees_usd",
            "reward_usd",
            "hedge_usd",
            "net_usd",
            "pnl_usd",
            "p_fair",
            "min_edge",
            "edge_liquido",
        ):
            assert internal not in text.lower()
    scenario_100 = payload["scenarios"]["100"]
    if scenario_100["hedge_usd"] < 0.0 and abs(scenario_100["hedge_usd"]) > abs(
        scenario_100["net_usd"]
    ):
        hedge_visible = diagnosis[1]["text"] + " " + notes_text
        assert "O hedge simulado custa" in hedge_visible
        assert "hoje piora o resultado" in hedge_visible
    json.dumps(payload, allow_nan=False)
    snapshot = engine.snapshot()
    assert snapshot["status"] == "ready"
    assert snapshot["verdict"] == payload["verdict"]
    assert snapshot["verdict_hedged"] == payload["verdict_hedged"]


def test_without_hedge_view_matches_standard_report(tmp_path):
    db_path = _make_db(tmp_path, name="equivalence.db", span_ms=60_000, snapshot_ms=1_000)
    config_hedged = OracleReportConfig(capital=150.0, hedge=True, show_progress=False)
    config_plain = OracleReportConfig(capital=150.0, hedge=False, show_progress=False)
    conn = connect_readonly(db_path)
    try:
        official = build_oracle_report(conn, config_plain).to_dict()
        infos = scan_markets(conn, config_hedged)
        start_ms, end_ms = observed_window(conn)
        observed_hours = (
            max(0.0, (end_ms - start_ms) / 3_600_000.0)
            if start_ms is not None and end_ms is not None
            else 0.0
        )
        hedged_results = []
        for info in infos:
            result = compute_market_base(
                str(db_path),
                info,
                config_hedged,
                pnl_bucket_ms=60_000,
            )
            if result is not None:
                hedged_results.append(result)
        assert hedged_results
        assert any(
            int(row.get("hedge_trades", 0) or 0) > 0
            for result in hedged_results
            for by_half in result.pnl.values()
            for row in by_half.values()
        )
        no_hedge_results = [without_hedge_result(result) for result in hedged_results]
        assembled = assemble_oracle_report(
            config_plain,
            window_start_ms=start_ms,
            window_end_ms=end_ms,
            observed_hours=observed_hours,
            infos=infos,
            base_results=no_hedge_results,
            stress_results=None,
        ).to_dict()
    finally:
        conn.close()
    # Excluded keys: runtime_sec varies between runs. stress is not computed by
    # the money engine, so both sides drop it and all other fields must match.
    for data in (official, assembled):
        data.pop("runtime_sec", None)
        data.pop("stress", None)
    assert assembled == official


def test_money_engine_cache_finalized_signature_and_capital(tmp_path):
    db_path = _make_db(
        tmp_path,
        name="cache.db",
        span_ms=60_000,
        snapshot_ms=1_000,
        market_overrides=_CACHE_SPEC,
    )
    # Synthetic expiry is end_ms + 2h. Pick now 20 minutes past expiry.
    expiry_ms = 1_800_000_000_000 // DAY_MS * DAY_MS - 240_000 + 60_000 + 7_200_000
    now_ms = expiry_ms + 20 * 60_000
    calls = {"count": 0}
    original = money_module.compute_market_base

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        return original(*args, **kwargs)

    engine = MoneyEngine(
        db_path,
        capital=100.0,
        workers=0,
        now_ms=lambda: now_ms,
    )
    try:
        money_module.compute_market_base = counting
        first = engine.run_once()
        assert first["status"] == "ready"
        assert calls["count"] == 1
        calls["count"] = 0
        second = engine.run_once()
        assert calls["count"] == 0
        assert second["scenarios"] == first["scenarios"]
        assert second["pnl_rows"] == first["pnl_rows"]
        # Signature changes when resolution data changes.
        writable = connect_oracle(db_path)
        try:
            with writable:
                writable.execute(
                    "UPDATE oracle_markets SET binance_close = ? WHERE condition_id = ?",
                    (45_000.0, "m-cache"),
                )
        finally:
            writable.close()
        calls["count"] = 0
        changed = engine.run_once()
        assert calls["count"] == 1
        assert changed["status"] == "ready"
        # Capital changes use a separate cache key.
        calls["count"] = 0
        engine.set_capital(250.0)
        seen_pending = engine.snapshot()
        assert seen_pending["capital"] == pytest.approx(100.0)
        assert seen_pending["pending_capital"] == pytest.approx(250.0)
        third = engine.run_once()
        assert calls["count"] == 1
        assert third["capital"] == pytest.approx(250.0)
        assert third["pending_capital"] is None
        # Cache keeps only the two most recent capitals.
        engine.set_capital(400.0)
        calls["count"] = 0
        engine.run_once()
        assert calls["count"] == 1
        engine.set_capital(100.0)
        calls["count"] = 0
        engine.run_once()
        assert calls["count"] == 1
    finally:
        money_module.compute_market_base = original
        engine.stop()


def test_money_engine_pool_matches_inline(tmp_path):
    db_path = _make_db(tmp_path, name="pool.db", span_ms=60_000, snapshot_ms=1_000)
    now_ms = 1_799_971_100_000
    inline = MoneyEngine(db_path, capital=120.0, workers=0, now_ms=lambda: now_ms)
    inline_payload = inline.run_once()
    engine = MoneyEngine(db_path, capital=120.0, workers=2, now_ms=lambda: now_ms)
    try:
        pool_payload = engine.run_once()
        assert pool_payload["status"] == "ready"
        assert pool_payload["verdict"] == inline_payload["verdict"]
        assert pool_payload["scenarios"] == inline_payload["scenarios"]
        assert pool_payload["pnl_rows"] == inline_payload["pnl_rows"]
        json.dumps(pool_payload, allow_nan=False)
    finally:
        engine.stop()


def test_money_engine_snapshot_computing_callbacks_and_stop(tmp_path):
    db_path = _make_db(tmp_path, name="thread.db", span_ms=60_000, snapshot_ms=1_000)
    now_ms = 1_799_971_100_000
    engine = MoneyEngine(
        db_path,
        capital=100.0,
        workers=0,
        min_interval_sec=60.0,
        now_ms=lambda: now_ms,
    )
    original = money_module.compute_market_base
    entered = threading.Event()
    release = threading.Event()
    call_count = {"n": 0}

    def slow(*args: Any, **kwargs: Any) -> Any:
        call_count["n"] += 1
        if call_count["n"] == 1:
            entered.set()
            release.wait(timeout=5.0)
        return original(*args, **kwargs)

    updates: list[dict[str, Any]] = []
    callback_threads: list[int] = []

    def on_update(payload: dict[str, Any]) -> None:
        updates.append(payload)
        callback_threads.append(threading.get_ident())

    try:
        first = engine.run_once()
        assert first["status"] == "ready"
        money_module.compute_market_base = slow
        engine.start(on_update=on_update)
        assert entered.wait(timeout=3.0)
        during = engine.snapshot()
        assert during["status"] == "computing"
        assert during["progress"] is not None
        assert during["progress"]["total"] >= 1
        assert during["capital"] == pytest.approx(100.0)
        assert during["pending_capital"] is None
        assert during["computed_ms"] == first["computed_ms"]
        assert during["verdict"] == first["verdict"]
        assert during["scenarios"] == first["scenarios"]
        assert during["pnl_rows"] == first["pnl_rows"]
        engine.set_capital(175.0)
        during_cap = engine.snapshot()
        assert during_cap["pending_capital"] == pytest.approx(175.0)
        assert during_cap["capital"] == pytest.approx(100.0)
        assert during_cap["verdict"] == first["verdict"]
        assert during_cap["scenarios"] == first["scenarios"]
        assert during_cap["window"] == first["window"]
        release.set()
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            snap = engine.snapshot()
            if snap["status"] == "ready" and snap["capital"] == pytest.approx(175.0):
                break
            time.sleep(0.02)
        assert snap["status"] == "ready"
        assert snap["capital"] == pytest.approx(175.0)
        assert snap["pending_capital"] is None
        assert updates
        assert all(thread_id != threading.get_ident() for thread_id in callback_threads)
        assert any(item["status"] in ("computing", "ready") for item in updates)
        started_stop = time.perf_counter()
        engine.stop()
        assert time.perf_counter() - started_stop < 2.0
    finally:
        release.set()
        money_module.compute_market_base = original
        engine.stop()


def _expected_pending_verdict() -> dict[str, Any]:
    return {
        "light": "unknown",
        "official": "pending",
        "provisional": None,
        "is_provisional": False,
        "reasons": [],
        "criteria": [],
    }


def _expected_pending_verdict_hedged() -> dict[str, Any]:
    return {
        "light": "unknown",
        "official": "pending",
        "provisional": None,
        "is_provisional": False,
    }


def _assert_pending_payload(payload: dict[str, Any], bucket_ms: int = 900_000) -> None:
    assert payload["computed_ms"] is None
    assert payload["verdict"] == _expected_pending_verdict()
    assert payload["verdict_hedged"] == _expected_pending_verdict_hedged()
    assert payload["scenarios"] == {}
    assert payload["diagnosis"] == []
    assert payload["notes"] == []
    assert payload["pnl_rows"]["bucket_ms"] == bucket_ms
    assert payload["pnl_rows"]["columns"] == {name: [] for name in money_module.PNL_COLUMNS}
    assert payload["window"]["required_hours"] == pytest.approx(72.0)
    json.dumps(payload, allow_nan=False)


def test_money_engine_empty_and_error_states(tmp_path, monkeypatch):
    missing = tmp_path / "missing.db"
    engine_missing = MoneyEngine(missing, workers=0)
    initial = engine_missing.snapshot()
    assert initial["status"] == "empty"
    _assert_pending_payload(initial)
    payload = engine_missing.run_once()
    assert payload["status"] == "empty"
    assert payload["capital"] == pytest.approx(200.0)
    assert payload["error"] is None
    _assert_pending_payload(payload)
    assert payload["window"]["start_ms"] is None
    assert payload["window"]["end_ms"] is None
    assert payload["window"]["observed_hours"] == 0.0

    empty_db = tmp_path / "empty.db"
    conn = connect_oracle(empty_db)
    conn.close()
    engine_empty = MoneyEngine(empty_db, workers=0)
    empty_payload = engine_empty.run_once()
    assert empty_payload["status"] == "empty"
    _assert_pending_payload(empty_payload)
    empty_snapshot = engine_empty.snapshot()
    assert empty_snapshot["status"] == "empty"
    _assert_pending_payload(empty_snapshot)

    db_path = _make_db(tmp_path, name="error.db", span_ms=60_000, snapshot_ms=1_000)
    engine = MoneyEngine(db_path, workers=0)
    original = money_module.compute_market_base

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(money_module, "compute_market_base", broken)
    failed = engine.run_once()
    assert failed["status"] == "error"
    assert failed["error"] is not None
    assert len(failed["error"]) <= 200
    assert "RuntimeError" in failed["error"] or "boom" in failed["error"]
    assert failed["next_run_ms"] is not None
    _assert_pending_payload(failed)
    assert failed["window"]["start_ms"] is not None
    assert failed["window"]["end_ms"] is not None
    assert failed["window"]["observed_hours"] > 0.0
    monkeypatch.setattr(money_module, "compute_market_base", original)
    recovered = engine.run_once()
    assert recovered["status"] == "ready"
    assert recovered["error"] is None
    assert recovered["computed_ms"] is not None
    assert recovered["verdict"]["official"] != "pending"
    assert set(recovered["scenarios"]) == {"100", "15"}
    assert len(recovered["diagnosis"]) == 3
    assert recovered["notes"]


def test_money_engine_first_cycle_publishes_real_window_without_fake_verdict(tmp_path):
    db_path = _make_db(tmp_path, name="first-cycle.db", span_ms=60_000, snapshot_ms=1_000)
    conn = connect_readonly(db_path)
    try:
        start_ms, end_ms = observed_window(conn)
    finally:
        conn.close()
    assert start_ms is not None and end_ms is not None
    expected_hours = (end_ms - start_ms) / 3_600_000.0
    now_ms = 1_799_971_100_000
    engine = MoneyEngine(
        db_path,
        capital=200.0,
        workers=0,
        min_interval_sec=3600.0,
        now_ms=lambda: now_ms,
    )
    original = money_module.compute_market_base
    entered = threading.Event()
    release = threading.Event()

    def blocking(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(timeout=5.0)
        return original(*args, **kwargs)

    try:
        money_module.compute_market_base = blocking
        engine.start()
        assert entered.wait(timeout=3.0)
        snapshot = engine.snapshot()
        assert snapshot["status"] == "computing"
        assert snapshot["progress"] is not None
        assert snapshot["progress"]["total"] >= 1
        assert snapshot["capital"] == pytest.approx(200.0)
        assert snapshot["pending_capital"] is None
        _assert_pending_payload(snapshot)
        assert snapshot["window"]["start_ms"] == start_ms
        assert snapshot["window"]["end_ms"] == end_ms
        assert snapshot["window"]["observed_hours"] == pytest.approx(expected_hours)
        release.set()
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            ready = engine.snapshot()
            if ready["status"] == "ready":
                break
            time.sleep(0.02)
        assert ready["status"] == "ready"
        assert ready["computed_ms"] is not None
        assert ready["verdict"]["official"] != "pending"
        assert ready["verdict"]["light"] != "unknown"
        assert set(ready["scenarios"]) == {"100", "15"}
        assert len(ready["diagnosis"]) == 3
        assert ready["notes"]
        assert ready["window"]["start_ms"] == start_ms
        assert ready["window"]["end_ms"] == end_ms
        json.dumps(ready, allow_nan=False)
    finally:
        release.set()
        money_module.compute_market_base = original
        engine.stop()


def test_money_engine_no_data_markets_after_full_cycle_uses_official_report(tmp_path):
    db_path = _make_db(tmp_path, name="no-data.db", span_ms=60_000, snapshot_ms=1_000)
    writable = connect_oracle(db_path)
    try:
        with writable:
            for table in (
                "fair_values",
                "book_snapshots",
                "trades",
                "binance_ticks",
                "deribit_iv",
                "sessions",
            ):
                writable.execute(f"DELETE FROM {table}")
    finally:
        writable.close()
    config = OracleReportConfig(capital=200.0, hedge=False, show_progress=False)
    conn = connect_readonly(db_path)
    try:
        official = build_oracle_report(conn, config)
    finally:
        conn.close()
    engine = MoneyEngine(
        db_path,
        capital=200.0,
        workers=0,
        now_ms=lambda: 1_800_000_000_000,
    )
    payload = engine.run_once()
    assert payload["status"] == "empty"
    assert payload["computed_ms"] is not None
    assert payload["verdict"]["official"] == official.verdict
    assert payload["verdict"]["official"] != "pending"
    assert payload["verdict"]["provisional"] == official.provisional_verdict
    assert payload["verdict"]["is_provisional"] is (official.verdict == "insufficient_data")
    assert payload["verdict"]["reasons"] == official.reasons
    assert set(payload["scenarios"]) == {"100", "15"}
    assert len(payload["diagnosis"]) == 3
    assert payload["notes"]
    json.dumps(payload, allow_nan=False)


def test_format_helpers_pt_br():
    assert _format_br(-3518.62) == "-3.518,62"
    assert _format_br(1234567.891, 2) == "1.234.567,89"
    assert _format_br(70.16, 1) == "70,2"
    assert _format_br(0.0, 2) == "0,00"
    assert _format_br(None) == "n/d"
    assert _fmt_usd(-3518.62) == "US$ -3.518,62"
    assert _fmt_usd(0.0) == "US$ 0,00"
    assert _fmt_hours(70.2) == "70,2 h"
    assert _fmt_cents(0.031) == "3,1c"
    assert _format_decimal(0.02) == "0,02"
    assert _format_decimal(200.0) == "200"
    assert _format_decimal(0.005) == "0,005"


def _diagnosis_pnl_rows(items: list[tuple[Any, ...]]) -> dict[str, Any]:
    columns: dict[str, list[Any]] = {name: [] for name in money_module.PNL_COLUMNS}
    for index, item in enumerate(items):
        asset, faixa, pnl, fills = item[:4]
        marked = item[4] if len(item) > 4 else pnl
        columns["ts"].append(index * 60_000)
        columns["ativo"].append(asset)
        columns["faixa"].append(faixa)
        columns["latencia_ms"].append(100)
        columns["pnl_usd"].append(pnl)
        columns["fills"].append(fills)
        columns["liquidacao_usd"].append(pnl - marked)
        columns["pnl_marcado_usd"].append(marked)
    return {"bucket_ms": 60_000, "columns": columns}


def test_diagnosis_best_only_uses_filled_combinations():
    no_fills = _diagnosis_pnl_rows([("BTC", ">6h", 100.0, 0), ("ETH", "<1h", 50.0, 0)])
    item = _diagnosis_best(no_fills, "100")
    assert "Ainda não há fills simulados para comparar" in item["text"]
    assert item["tone"] == "neutral"
    all_negative = _diagnosis_pnl_rows(
        [
            ("BTC", ">6h", 100.0, 0),
            ("BTC", "<1h", -10.0, 1),
            ("ETH", ">6h", -20.0, 2),
        ]
    )
    item = _diagnosis_best(all_negative, "100")
    assert "Nenhuma combinação está positiva no resultado marcado a preço justo." in item["text"]
    assert "menos perde é BTC <1h com US$ -10,00" in item["text"]
    assert "mais sangra é ETH >6h com US$ -20,00" in item["text"]
    assert "100,00" not in item["text"]
    assert item["tone"] == "bad"
    has_positive = _diagnosis_pnl_rows(
        [
            ("BTC", ">6h", 100.0, 0),
            ("BTC", "<1h", 5.0, 1),
            ("ETH", ">6h", -20.0, 2),
        ]
    )
    item = _diagnosis_best(has_positive, "100")
    assert "No resultado marcado a preço justo, a melhor combinação é BTC <1h" in item["text"]
    assert "a pior é ETH >6h com US$ -20,00" in item["text"]
    assert item["tone"] == "good"
    # Marked beats net even when liquidation turns the net negative.
    marked_beats_net = _diagnosis_pnl_rows(
        [
            ("BTC", ">6h", -134.0, 1, 5.0),
            ("ETH", "<1h", -50.0, 1, -20.0),
        ]
    )
    item = _diagnosis_best(marked_beats_net, "100")
    assert "melhor combinação é BTC >6h com US$ 5,00" in item["text"]
    assert "US$ -134,00" not in item["text"]


def test_diagnosis_leak_priorities_and_hedge_warning():
    report = SimpleNamespace(iv_diagnostic={"by_bucket": {}})
    scenarios = {
        "100": {
            "gross_edge_usd": 72.08,
            "adverse_selection_usd": -1.89,
            "fees_usd": -1.14,
            "other_usd": -176.69,
            "marked_usd": -107.64,
            "liquidation_usd": 0.0,
            "net_usd": -107.64,
            "hedge_usd": -3410.98,
            "open_inventory_markets": 0,
            "markets_quoted": 30,
            "markets_filled": 5,
            "fills": 37,
        },
        "15": {"net_usd": -107.51},
    }
    leak = _diagnosis_leak(report, scenarios, "100")
    assert "Inventário: a posição perdeu US$ 176,69" in leak["text"]
    assert "other_usd" not in leak["text"]
    assert "_" not in leak["text"]
    assert leak["tone"] == "bad"
    assert (
        _hedge_worsening_sentence(scenarios["100"])
        == "O hedge simulado custa US$ 3.410,98, hoje piora o resultado."
    )
    assert _hedge_worsening_sentence({**scenarios["100"], "hedge_usd": -50.0}) is None
    special = {
        "gross_edge_usd": 85.0,
        "adverse_selection_usd": -2.0,
        "fees_usd": -1.0,
        "other_usd": -68.11,
        "marked_usd": 13.89,
        "liquidation_usd": -134.40,
        "net_usd": -120.51,
        "hedge_usd": 0.0,
        "open_inventory_markets": 6,
        "inventory_end_shares": 900.0,
        "markets_quoted": 30,
        "markets_filled": 6,
        "fills": 38,
    }
    special_leak = _diagnosis_leak(report, {"100": special, "15": {"net_usd": -120.0}}, "100")
    assert special_leak["text"] == (
        "Marcado a preço justo o resultado é US$ 13,89. Zerar agora as posições abertas "
        "em 6 mercados custaria US$ 134,40, e é isso que leva o líquido a US$ -120,51."
    )
    assert special_leak["tone"] == "bad"
    liquidation_only = {
        **special,
        "marked_usd": -10.0,
        "liquidation_usd": -5.0,
        "net_usd": -15.0,
        "open_inventory_markets": 2,
        "other_usd": 0.0,
        "gross_edge_usd": 0.0,
        "adverse_selection_usd": 0.0,
        "fees_usd": 0.0,
    }
    liquidation_leak = _diagnosis_leak(
        report,
        {"100": liquidation_only, "15": {"net_usd": -15.0}},
        "100",
    )
    assert liquidation_leak["text"] == (
        "Custo de zerar o inventário aberto em 2 mercados: US$ 5,00."
    )
    zero_scenario = {
        "gross_edge_usd": 0.0,
        "adverse_selection_usd": 0.0,
        "fees_usd": 0.0,
        "other_usd": 0.0,
        "marked_usd": 0.0,
        "liquidation_usd": 0.0,
        "net_usd": 0.0,
        "hedge_usd": 0.0,
        "open_inventory_markets": 0,
        "markets_quoted": 30,
        "markets_filled": 5,
        "fills": 5,
    }
    few = _diagnosis_leak(report, {"100": zero_scenario, "15": {"net_usd": 0.0}}, "100")
    assert "Poucos fills" in few["text"]
    assert "5 de 30" in few["text"]
    assert "% sem fill" in few["text"]
    vol_report = SimpleNamespace(
        iv_diagnostic={
            "by_bucket": {
                "<10min": {"ratio_median": 1.35},
                "10min-1h": {"ratio_median": None},
            }
        }
    )
    vol_scenario = {
        **zero_scenario,
        "net_usd": 1.0,
        "markets_quoted": 10,
        "markets_filled": 8,
        "fills": 8,
    }
    vol = _diagnosis_leak(vol_report, {"100": vol_scenario, "15": {"net_usd": 1.0}}, "100")
    assert "razão PM/modelo 1,35" in vol["text"]
    assert "<10min" in vol["text"]


def test_diagnosis_action_wording_and_hours():
    verdict = {
        "official": "insufficient_data",
        "provisional": "no_go",
        "is_provisional": True,
        "criteria": [
            {"key": "peak_lag_ms", "pass_100": False, "pass_15": False},
            {"key": "markout_30s_per_share", "pass_100": True, "pass_15": True},
            {"key": "positive_days", "pass_100": False, "pass_15": False},
            {"key": "positive_markets_fraction", "pass_100": False, "pass_15": False},
        ],
    }
    config = OracleReportConfig(capital=200.0, min_observed_hours=72.0, show_progress=False)
    report = SimpleNamespace(observed_hours=1.82, capital=200.0)
    action = _diagnosis_action(report, verdict, config)
    assert action["text"] == (
        "Ainda não vale testar dinheiro real. Faltam 70,2 h para o veredito oficial "
        "e hoje falham: lag de pico, dias positivos, mercados positivos."
    )
    assert action["tone"] == "bad"
    go_verdict = {
        "official": "go",
        "provisional": None,
        "is_provisional": False,
        "criteria": [],
    }
    go_action = _diagnosis_action(report, go_verdict, config)
    assert "Vale testar com dinheiro real" in go_action["text"]
    assert "US$ 200, 3 mercados, post-only" in go_action["text"]
    assert go_action["tone"] == "good"


def test_money_engine_schedule_uses_fixed_interval(tmp_path):
    fixed_now = 1_000_000
    engine = MoneyEngine(
        tmp_path / "missing-schedule.db",
        workers=0,
        min_interval_sec=0.0,
        now_ms=lambda: fixed_now,
    )
    payload = engine.run_once()
    assert payload["computed_ms"] is None
    assert payload["runtime_sec"] > 0.0
    # The wait is the configured interval and does not grow with the runtime.
    assert payload["next_run_ms"] == fixed_now
    engine_custom = MoneyEngine(
        tmp_path / "missing-schedule-custom.db",
        workers=0,
        min_interval_sec=300.0,
        now_ms=lambda: fixed_now,
    )
    payload_custom = engine_custom.run_once()
    assert payload_custom["computed_ms"] is None
    assert payload_custom["next_run_ms"] - fixed_now == 300_000
    engine_default = MoneyEngine(
        tmp_path / "missing-schedule-default.db",
        workers=0,
        now_ms=lambda: fixed_now,
    )
    payload_default = engine_default.run_once()
    assert payload_default["computed_ms"] is None
    assert payload_default["next_run_ms"] - fixed_now == 600_000


def test_worker_watchdog_exits_after_parent_forced_kill(tmp_path):
    pid_file = tmp_path / "worker_pids.txt"
    script_path = tmp_path / "orphan_parent.py"
    src_root = Path(money_module.__file__).resolve().parents[2]
    script_template = """
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, __SRC_ROOT__)

from polymarket_mm.dashboard.money import _init_worker


def long_job(pid_file):
    with open(pid_file, "a", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()}\\n")
        handle.flush()
    time.sleep(120.0)


def main():
    pid_file = sys.argv[1]
    pool = ProcessPoolExecutor(
        max_workers=2,
        initializer=_init_worker,
        initargs=(os.getpid(),),
    )
    pool.submit(long_job, pid_file)
    pool.submit(long_job, pid_file)
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
"""
    script_path.write_text(
        textwrap.dedent(script_template).lstrip().replace("__SRC_ROOT__", repr(str(src_root))),
        encoding="utf-8",
    )
    parent = subprocess.Popen(
        [sys.executable, str(script_path), str(pid_file)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    worker_pids: list[int] = []
    try:
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if parent.poll() is not None:
                break
            if pid_file.exists():
                try:
                    raw_lines = pid_file.read_text(encoding="utf-8").splitlines()
                except OSError:
                    raw_lines = []
                unique = sorted({int(line) for line in raw_lines if line.strip().isdigit()})
                if len(unique) >= 2:
                    worker_pids = unique
                    break
            time.sleep(0.05)
        assert len(worker_pids) == 2, f"workers did not start: {worker_pids}"
        assert all(_pid_alive(pid) for pid in worker_pids)
        assert all(pid not in RECORDER_PIDS for pid in worker_pids)
        parent.kill()
        parent.wait(timeout=5.0)
        started = time.monotonic()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and any(_pid_alive(pid) for pid in worker_pids):
            time.sleep(0.05)
        elapsed = time.monotonic() - started
        assert all(not _pid_alive(pid) for pid in worker_pids), f"orphans: {worker_pids}"
        assert elapsed < 6.0
    finally:
        if parent.poll() is None:
            parent.kill()
            try:
                parent.wait(timeout=5.0)
            except Exception:
                pass
        for pid in worker_pids:
            if pid not in RECORDER_PIDS and _pid_alive(pid):
                _terminate_test_pid(pid)


def test_stop_during_long_pool_task_is_bounded_and_kills_workers(tmp_path, monkeypatch):
    module_name = f"slow_money_task_{time.time_ns()}"
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(
        textwrap.dedent(
            """
            import os
            import time


            def slow_compute(*args, **kwargs):
                pid_file = os.environ.get("MONEY_TEST_PID_FILE")
                if pid_file:
                    with open(pid_file, "a", encoding="utf-8") as handle:
                        handle.write(f"{os.getpid()}\\n")
                        handle.flush()
                time.sleep(60.0)
                return None
            """
        ).lstrip(),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    slow_module = importlib.import_module(module_name)
    pid_file = tmp_path / "stop_worker_pids.txt"
    monkeypatch.setenv("MONEY_TEST_PID_FILE", str(pid_file))
    db_path = _make_db(tmp_path, name="stop.db", span_ms=60_000, snapshot_ms=1_000)
    engine = MoneyEngine(
        db_path,
        capital=100.0,
        workers=2,
        min_interval_sec=3600.0,
        now_ms=lambda: 1_799_971_100_000,
    )
    original = money_module.compute_market_base
    worker_pids: list[int] = []
    try:
        money_module.compute_market_base = slow_module.slow_compute
        engine.start()
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if pid_file.exists():
                try:
                    raw_lines = pid_file.read_text(encoding="utf-8").splitlines()
                except OSError:
                    raw_lines = []
                unique = sorted({int(line) for line in raw_lines if line.strip().isdigit()})
                if len(unique) >= 2:
                    worker_pids = unique
                    break
            time.sleep(0.05)
        assert len(worker_pids) == 2, f"workers did not start: {worker_pids}"
        assert all(_pid_alive(pid) for pid in worker_pids)
        assert all(pid not in RECORDER_PIDS for pid in worker_pids)
        started = time.monotonic()
        engine.stop()
        elapsed = time.monotonic() - started
        assert elapsed < 5.0, f"stop took {elapsed:.2f}s"
        assert all(not _pid_alive(pid) for pid in worker_pids)
    finally:
        money_module.compute_market_base = original
        engine.stop()
        for pid in worker_pids:
            if pid not in RECORDER_PIDS and _pid_alive(pid):
                _terminate_test_pid(pid)


# ---- LiveMoney --------------------------------------------------------


def _market(
    *,
    cid: str = "m1",
    asset: str = "btc",
    expiry: int = 2_000_000,
    strike: float = 50_000.0,
    min_order_size: float = 5.0,
    fee_rate: float = 0.01,
    fee_exponent: float = 1.0,
) -> dict[str, Any]:
    return {
        "condition_id": cid,
        "asset": asset,
        "kind": "above",
        "strike": strike,
        "expiry_ts_ms": expiry,
        "event_slug": "bitcoin-above",
        "slug": f"bitcoin-above-{cid}",
        "question": f"Will Bitcoin be above {strike}?",
        "yes_token": f"yes-{cid}",
        "no_token": f"no-{cid}",
        "tick_size": 0.001,
        "min_order_size": min_order_size,
        "fee_rate": fee_rate,
        "fee_exponent": fee_exponent,
        "fee_taker_only": True,
        "reward_daily_usd": 0.0,
        "rewards_min_size": 5.0,
        "rewards_max_spread": 0.04,
        "resolved_outcome": None,
        "binance_close": None,
    }


def _book(
    ts_ms: int,
    bid: float,
    ask: float,
    bid_size: float = 100.0,
    ask_size: float = 100.0,
) -> dict[str, Any]:
    return {
        "ts_ms": ts_ms,
        "best_bid": bid,
        "best_ask": ask,
        "bids": [[bid, bid_size]],
        "asks": [[ask, ask_size]],
    }


def _fair_row(
    cid: str,
    ts_ms: int,
    p_fair: float,
    pm_bid: float,
    pm_ask: float,
    spot: float = 50_000.0,
) -> dict[str, Any]:
    return {
        "condition_id": cid,
        "ts_ms": ts_ms,
        "p_fair": p_fair,
        "pm_bid": pm_bid,
        "pm_ask": pm_ask,
        "spot": spot,
    }


def _live_setup(
    *,
    capital: float = 200.0,
    min_edge: float = 0.01,
    expiry: int = 2_000_000,
    min_order_size: float = 5.0,
    fee_rate: float = 0.01,
):
    lm = LiveMoney(capital=capital, min_edge=min_edge)
    lm.set_markets([_market(expiry=expiry, min_order_size=min_order_size, fee_rate=fee_rate)])
    return lm


def test_live_money_buy_yes_buy_no_fee_and_capital():
    lm = _live_setup(capital=200.0)
    lm.on_fair(_fair_row("m1", 1_000_000, 0.60, 0.50, 0.55))
    lm.on_book("m1", _book(1_000_000, 0.50, 0.55, bid_size=1000.0, ask_size=1000.0))
    payload = lm.payload(1_001_000)
    row = payload["rows"][0]
    expected_fee = taker_fee_usd(FeeSchedule(0.01, 1.0, True), 1.0, 0.55)
    assert row["acao"] == "BUY YES"
    assert row["acionavel"] is True
    assert row["preco_pm"] == pytest.approx(0.55)
    assert row["preco_justo"] == pytest.approx(0.60)
    assert row["edge_bruto"] == pytest.approx(0.05)
    assert row["taxa"] == pytest.approx(expected_fee)
    edge = 0.05 - expected_fee
    assert row["edge_liquido"] == pytest.approx(edge)
    assert row["edge_liquido_pct"] == pytest.approx(edge / 0.55 * 100.0)
    assert row["liquidez_topo"] == pytest.approx(1000.0)
    assert row["tamanho"] == pytest.approx(363.63)
    assert row["custo_usd"] == pytest.approx(0.55 * 363.63)
    assert row["ganho_esperado_usd"] == pytest.approx(edge * 363.63)
    assert row["pm_bid"] == pytest.approx(0.50)
    assert row["pm_ask"] == pytest.approx(0.55)
    assert row["spot"] == pytest.approx(50_000.0)
    assert row["idade_fair_ms"] == 1_000
    assert row["idade_book_ms"] == 1_000
    assert set(row) == set(money_module.LIVE_ROW_KEYS)

    lm_no = _live_setup(capital=200.0)
    lm_no.on_fair(_fair_row("m1", 1_000_000, 0.40, 0.55, 0.60))
    lm_no.on_book("m1", _book(1_000_000, 0.55, 0.60, bid_size=100.0, ask_size=500.0))
    row_no = lm_no.payload(1_001_000)["rows"][0]
    expected_fee_no = taker_fee_usd(FeeSchedule(0.01, 1.0, True), 1.0, 0.45)
    assert row_no["acao"] == "BUY NO"
    assert row_no["preco_pm"] == pytest.approx(0.45)
    assert row_no["preco_justo"] == pytest.approx(0.60)
    assert row_no["edge_liquido"] == pytest.approx(0.15 - expected_fee_no)
    assert row_no["tamanho"] == pytest.approx(100.0)
    assert row_no["acionavel"] is True

    # Capital limits the size and rounds down to 2 decimals.
    lm_small = _live_setup(capital=10.0)
    lm_small.on_fair(_fair_row("m1", 1_000_000, 0.60, 0.50, 0.30))
    lm_small.on_book("m1", _book(1_000_000, 0.50, 0.30, ask_size=1000.0))
    row_small = lm_small.payload(1_001_000)["rows"][0]
    assert row_small["tamanho"] == pytest.approx(33.33)
    assert row_small["liquidez_topo"] == pytest.approx(1000.0)
    lm_small.set_capital(20.0)
    row_small2 = lm_small.payload(1_001_000)["rows"][0]
    assert row_small2["tamanho"] == pytest.approx(66.66)


def test_live_money_min_size_borders_and_expiry_window():
    lm = _live_setup(capital=200.0, min_order_size=500.0)
    lm.on_fair(_fair_row("m1", 1_000_000, 0.60, 0.50, 0.55))
    lm.on_book("m1", _book(1_000_000, 0.50, 0.55, ask_size=1000.0))
    row = lm.payload(1_001_000)["rows"][0]
    assert row["acao"] == "BUY YES"
    assert row["acionavel"] is False
    assert row["tamanho"] == pytest.approx(363.63)

    lm_border = _live_setup(capital=200.0, min_edge=0.001)
    lm_border.on_fair(_fair_row("m1", 1_000_000, 0.015, 0.004, 0.005))
    lm_border.on_book("m1", _book(1_000_000, 0.004, 0.005, ask_size=1000.0))
    row_border = lm_border.payload(1_001_000)["rows"][0]
    assert row_border["edge_liquido"] > 0.001
    assert row_border["acionavel"] is False

    expiry = 2_000_000
    lm_time = _live_setup(capital=200.0, expiry=expiry)
    lm_time.on_fair(_fair_row("m1", expiry - 100_000, 0.60, 0.50, 0.55))
    lm_time.on_book("m1", _book(expiry - 100_000, 0.50, 0.55, ask_size=1000.0))
    row_time = lm_time.payload(expiry - 100_000 + 1_000)["rows"][0]
    assert row_time["acionavel"] is False
    lm_time.on_fair(_fair_row("m1", expiry - 122_000, 0.60, 0.50, 0.55))
    lm_time.on_book("m1", _book(expiry - 122_000, 0.50, 0.55, ask_size=1000.0))
    row_time2 = lm_time.payload(expiry - 122_000 + 1_000)["rows"][0]
    assert row_time2["acionavel"] is True

    # Expired markets leave rows.
    expired_payload = lm_time.payload(expiry + 1)
    assert expired_payload["rows"] == []


def test_live_money_stale_data_rules():
    lm = _live_setup()
    lm.on_fair(_fair_row("m1", 1_000_000, 0.60, 0.50, 0.55))
    lm.on_book("m1", _book(1_000_000, 0.50, 0.55))
    derived = (
        "acao",
        "preco_pm",
        "preco_justo",
        "edge_bruto",
        "taxa",
        "edge_liquido",
        "edge_liquido_pct",
        "liquidez_topo",
        "tamanho",
        "custo_usd",
        "ganho_esperado_usd",
    )
    fresh_boundary = lm.payload(1_000_000 + 35_000)["rows"][0]
    assert fresh_boundary["acionavel"] is True
    stale_fair = lm.payload(1_000_000 + 35_001)["rows"][0]
    assert stale_fair["acionavel"] is False
    assert stale_fair["idade_fair_ms"] == 35_001
    assert stale_fair["p_fair"] == pytest.approx(0.60)
    assert stale_fair["pm_ask"] == pytest.approx(0.55)
    for key in derived:
        assert stale_fair[key] is None

    lm2 = _live_setup()
    lm2.on_fair(_fair_row("m1", 1_000_000, 0.60, 0.50, 0.55))
    lm2.on_book("m1", _book(1_000_000, 0.50, 0.55))
    # Refresh only the fair row, so the book becomes stale.
    lm2.on_fair(_fair_row("m1", 1_000_000 + 40_000, 0.60, 0.50, 0.55))
    stale_book = lm2.payload(1_000_000 + 40_000 + 25_001)["rows"][0]
    assert stale_book["acionavel"] is False
    assert stale_book["idade_book_ms"] == 65_001
    for key in derived:
        assert stale_book[key] is None
    fresh_book = lm2.payload(1_000_000 + 40_000 + 25_000)["rows"][0]
    assert fresh_book["acionavel"] is True
    # No book and no fair yield a row with empty derived fields.
    lm3 = _live_setup()
    empty_row = lm3.payload(500_000)["rows"][0]
    assert empty_row["acao"] is None
    assert empty_row["acionavel"] is False
    assert empty_row["p_fair"] is None
    assert empty_row["idade_fair_ms"] is None


def test_live_money_episodes_last_hour_and_bounded_memory():
    lm = _live_setup(capital=200.0, min_edge=0.01)
    assert lm.payload(1_000_000)["opportunities"]["backfill_done"] is False
    lm.mark_backfill_done()
    t0 = 1_000_000
    # BUY YES opens.
    lm.on_fair(_fair_row("m1", t0, 0.60, 0.50, 0.55))
    opp = lm.payload(t0)["opportunities"]
    assert opp["backfill_done"] is True
    assert opp["since_ms"] == t0
    assert opp["total"] == 1
    assert opp["open"] == 1
    assert opp["by_asset"] == {"BTC": 1}
    assert opp["by_action"] == {"buy_yes": 1, "buy_no": 0}
    expected_edge = 0.05 - taker_fee_usd(FeeSchedule(0.01, 1.0, True), 1.0, 0.55)
    assert opp["median_edge_net"] == pytest.approx(expected_edge)
    # Same open episode is not counted again.
    lm.on_fair(_fair_row("m1", t0 + 10_000, 0.60, 0.50, 0.55))
    assert lm.payload(t0 + 10_000)["opportunities"]["total"] == 1
    assert lm.payload(t0 + 10_000)["opportunities"]["open"] == 1
    # Edge below zero closes it.
    lm.on_fair(_fair_row("m1", t0 + 20_000, 0.50, 0.50, 0.55))
    assert lm.payload(t0 + 20_000)["opportunities"]["open"] == 0
    assert lm.payload(t0 + 20_000)["opportunities"]["total"] == 1
    # High edge reopens and counts again.
    lm.on_fair(_fair_row("m1", t0 + 30_000, 0.60, 0.50, 0.55))
    opp = lm.payload(t0 + 30_000)["opportunities"]
    assert opp["total"] == 2
    assert opp["open"] == 1
    assert opp["by_action"]["buy_yes"] == 2
    # More than 60 s without a line closes the open episode.
    lm.on_fair(_fair_row("m1", t0 + 30_000 + 61_000, 0.50, 0.50, 0.55))
    opp = lm.payload(t0 + 30_000 + 61_000)["opportunities"]
    assert opp["open"] == 0
    assert opp["total"] == 2
    # BUY NO opens on the opposite side.
    lm.on_fair(_fair_row("m1", t0 + 100_000, 0.40, 0.55, 0.60))
    opp = lm.payload(t0 + 100_000)["opportunities"]
    assert opp["open"] == 1
    assert opp["total"] == 3
    assert opp["by_action"] == {"buy_yes": 2, "buy_no": 1}
    assert opp["by_asset"] == {"BTC": 3}
    # Last hour is relative to now_ms.
    assert opp["last_hour"] == 3
    later = lm.payload(t0 + 100_000 + 3_600_001)["opportunities"]
    assert later["last_hour"] == 0
    # Expiry closes open episodes.
    lm.on_fair(_fair_row("m1", 2_000_000, 0.40, 0.55, 0.60))
    assert lm.payload(2_000_000)["opportunities"]["open"] == 0
    assert lm.payload(2_000_001)["rows"] == []

    # Bounded state over many rows and many hours.
    lm_many = _live_setup(capital=200.0, min_edge=0.01, expiry=100 * HOUR_MS)
    lm_many.set_markets([_market(cid="m2", expiry=100 * DAY_MS)])
    t = HOUR_MS
    for index in range(4_000):
        high = index % 2 == 0
        p_fair = 0.60 if high else 0.50
        lm_many.on_fair(_fair_row("m2", t, p_fair, 0.50, 0.55))
        t += 5_000
    assert len(lm_many._edge_samples) <= money_module.MEDIAN_SAMPLE_MAX
    assert len(lm_many._openings) <= 721  # one hour at 5 s spacing
    payload = lm_many.payload(t)
    assert payload["opportunities"]["total"] > 100
    assert payload["opportunities"]["median_edge_net"] is not None
    json.dumps(payload, allow_nan=False)


def test_live_money_opportunity_totals_are_deterministic_under_payload_calls():
    base = 10 * HOUR_MS
    lines: list[tuple[str, int, float, float, float]] = []
    for index in range(60):
        ts = base + index * 5_000
        cid = "m1" if index % 2 == 0 else "m2"
        phase = index % 12
        if phase < 6:
            p_fair = 0.60
        elif phase < 8:
            p_fair = 0.50
        else:
            p_fair = 0.60
        lines.append((cid, ts, p_fair, 0.50, 0.55))
    markets = [
        _market(cid="m1", asset="btc", expiry=base + 20 * HOUR_MS),
        _market(cid="m2", asset="eth", expiry=base + 20 * HOUR_MS, strike=3_000.0),
    ]

    def run(mode: str) -> dict[str, Any]:
        live = LiveMoney(capital=200.0, min_edge=0.01)
        live.set_markets(markets)
        rng = random.Random(7)
        for cid, ts, p_fair, bid, ask in lines:
            live.on_fair(_fair_row(cid, ts, p_fair, bid, ask))
            if mode == "every-line":
                live.payload(ts + 10 * HOUR_MS)
            elif mode == "random" and rng.random() < 0.6:
                live.payload(ts + rng.randint(0, 10 * HOUR_MS))
        return live.payload(lines[-1][1] + 5_000)["opportunities"]

    baseline = run("none")
    every_line = run("every-line")
    random_calls = run("random")
    assert baseline["total"] > 0
    for observed in (every_line, random_calls):
        assert observed["total"] == baseline["total"]
        assert observed["by_asset"] == baseline["by_asset"]
        assert observed["by_action"] == baseline["by_action"]
        assert observed["median_edge_net"] == baseline["median_edge_net"]


def test_live_money_payload_open_is_pure_and_does_not_change_next_line():
    expiry = 10 * HOUR_MS
    lm = _live_setup(capital=200.0, min_edge=0.01, expiry=expiry)
    t0 = 1_000_000
    lm.on_fair(_fair_row("m1", t0, 0.60, 0.50, 0.55))
    first = lm.payload(t0)["opportunities"]
    second = lm.payload(t0)["opportunities"]
    assert first["open"] == 1
    assert second["open"] == 1
    assert first == second
    # Reading with a much later wall clock must not close the episode.
    assert lm.payload(t0 + 2 * HOUR_MS)["opportunities"]["open"] == 0
    assert lm.payload(t0)["opportunities"]["open"] == 1
    lm.on_fair(_fair_row("m1", t0 + 10_000, 0.60, 0.50, 0.55))
    opp = lm.payload(t0 + 10_000)["opportunities"]
    assert opp["total"] == 1
    assert opp["open"] == 1
    lm.on_fair(_fair_row("m1", t0 + 20_000, 0.50, 0.50, 0.55))
    assert lm.payload(t0 + 20_000)["opportunities"]["open"] == 0
    assert lm.payload(t0 + 20_000)["opportunities"]["total"] == 1


def test_live_money_open_counts_expiry_stale_age_and_same_episode_recovery():
    expiry = 10 * HOUR_MS
    lm = _live_setup(capital=200.0, min_edge=0.01, expiry=expiry)
    t0 = 1_000_000
    lm.on_fair(_fair_row("m1", t0, 0.60, 0.50, 0.55))
    assert lm.payload(t0)["opportunities"]["open"] == 1
    assert lm.payload(t0 + 60_001)["opportunities"]["open"] == 0
    # A new line inside the 60 s line-time gap stays in the same episode.
    lm.on_fair(_fair_row("m1", t0 + 55_000, 0.60, 0.50, 0.55))
    opp = lm.payload(t0 + 55_000)["opportunities"]
    assert opp["total"] == 1
    assert opp["open"] == 1
    # Payload never closed it, so a later line past the line gap opens a new one.
    lm.on_fair(_fair_row("m1", t0 + 55_000 + 60_001, 0.60, 0.50, 0.55))
    opp = lm.payload(t0 + 55_000 + 60_001)["opportunities"]
    assert opp["total"] == 2
    assert opp["open"] == 1

    lm_exp = _live_setup(capital=200.0, min_edge=0.01, expiry=t0 + 1_000)
    lm_exp.on_fair(_fair_row("m1", t0, 0.60, 0.50, 0.55))
    assert lm_exp.payload(t0)["opportunities"]["open"] == 1
    assert lm_exp.payload(t0 + 999)["opportunities"]["open"] == 1
    assert lm_exp.payload(t0 + 1_000)["opportunities"]["open"] == 0
    assert lm_exp.payload(t0 + 1_000)["opportunities"]["total"] == 1


def test_live_money_set_markets_with_many_expired_preserves_state_and_counters():
    expiry = 10 * HOUR_MS
    t0 = 1_000_000
    live_market = _market(cid="m1", asset="btc", expiry=expiry)
    lm = LiveMoney(capital=200.0, min_edge=0.01)
    lm.set_markets([live_market])
    lm.on_fair(_fair_row("m1", t0, 0.60, 0.50, 0.55))
    lm.on_fair(_fair_row("m1", t0 + 10_000, 0.50, 0.50, 0.55))
    lm.on_fair(_fair_row("m1", t0 + 20_000, 0.60, 0.50, 0.55))
    before = lm.payload(t0 + 20_000)["opportunities"]
    expired = [
        _market(
            cid=f"old-{index}",
            asset="eth" if index % 2 else "btc",
            expiry=t0 - 1_000 - index,
            strike=3_000.0 + index,
        )
        for index in range(500)
    ]
    lm.set_markets([live_market, *expired])
    started = time.perf_counter()
    payload = lm.payload(t0 + 20_000)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5
    assert len(payload["rows"]) == 1
    after = payload["opportunities"]
    assert after == before
    assert after["total"] == 2
    assert after["by_asset"] == {"BTC": 2}
    assert after["by_action"] == {"buy_yes": 2, "buy_no": 0}
    assert after["open"] == 1
    # Refreshing markets again keeps episode state and counters.
    lm.set_markets([live_market])
    again = lm.payload(t0 + 20_000)["opportunities"]
    assert again == before
    lm.on_fair(_fair_row("m1", t0 + 30_000, 0.60, 0.50, 0.55))
    after_line = lm.payload(t0 + 30_000)["opportunities"]
    assert after_line["total"] == 2
    assert after_line["open"] == 1
    lm.on_fair(_fair_row("m1", t0 + 40_000, 0.50, 0.50, 0.55))
    assert lm.payload(t0 + 40_000)["opportunities"]["open"] == 0


def test_live_money_expired_open_episode_is_pruned_by_line_time():
    t0 = 1_000_000
    m1 = _market(cid="m1", asset="btc", expiry=t0 + 1_000)
    m2 = _market(cid="m2", asset="eth", expiry=10 * HOUR_MS, strike=3_000.0)
    lm = LiveMoney(capital=200.0, min_edge=0.01)
    lm.set_markets([m1, m2])
    lm.on_fair(_fair_row("m1", t0, 0.60, 0.50, 0.55))
    assert "m1" in lm._open_sides
    assert lm.payload(t0)["opportunities"]["total"] == 1
    lm.on_fair(_fair_row("m2", t0 + 2_000, 0.50, 0.50, 0.55))
    assert "m1" not in lm._open_sides
    opp = lm.payload(t0 + 2_000)["opportunities"]
    assert opp["total"] == 1
    assert opp["open"] == 0
    # Unknown market lines remain ignored for episode accounting.
    lm.on_fair(_fair_row("desconhecido", t0 + 3_000, 0.60, 0.50, 0.55))
    assert lm.payload(t0 + 3_000)["opportunities"]["total"] == 1


def test_live_money_short_market_label_pergunta_and_slug():
    expiry = int(
        datetime(2026, 12, 26, 12, 0, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1000
    )
    question = "Will the price of Ethereum be above $1,400 on December 26?"
    slug = "ethereum-above-1400-on-december-26"
    market = _market(cid="eth-dec", asset="eth", expiry=expiry, strike=1400.0)
    market["question"] = question
    market["slug"] = slug
    lm = LiveMoney()
    lm.set_markets([market])
    row = lm.payload(expiry - 1_000_000)["rows"][0]
    assert row["mercado"] == "ETH > 1.400 · 26/12"
    assert row["pergunta"] == question
    assert row["slug"] == slug
    assert set(row) == set(money_module.LIVE_ROW_KEYS)
    fractional = _market(cid="eth-frac", asset="eth", expiry=expiry, strike=1400.5)
    lm.set_markets([fractional])
    row_frac = lm.payload(expiry - 1_000_000)["rows"][0]
    assert row_frac["mercado"] == "ETH > 1.400,5 · 26/12"


def test_live_money_payload_definition_and_capital_change():
    lm = _live_setup(capital=100.0, min_edge=0.02)
    payload = lm.payload(1_000_000)
    assert payload["capital"] == pytest.approx(100.0)
    assert payload["min_edge"] == pytest.approx(0.02)
    definition = payload["definition"].lower()
    assert "spread" in definition
    assert "taxa de taker" in definition
    assert "0,02" in definition
    assert "_" not in payload["definition"]
    assert "\u2014" not in payload["definition"] and "\x3b" not in payload["definition"]
    lm.set_capital(50.0)
    assert lm.payload(1_000_000)["capital"] == pytest.approx(50.0)
    with pytest.raises(ValueError):
        lm.set_capital(0.0)
