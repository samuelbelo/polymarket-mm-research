import sqlite3
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from polymarket_mm import cli as cli_module
from polymarket_mm.oracle.types import ASSETS, NO_FEE, CryptoMarket, FeeSchedule, parse_assets
from polymarket_mm.storage.oracle_db import (
    connect_oracle,
    load_oracle_markets,
    upsert_oracle_markets,
)
from polymarket_mm.storage.writer import BatchWriter

PHASE1_TABLES = {
    "markets",
    "scans",
    "scan_results",
    "sessions",
    "session_markets",
    "reward_rates",
    "book_snapshots",
    "trades",
    "feed_events",
}
ORACLE_TABLES = {"oracle_markets", "binance_ticks", "deribit_iv", "fair_values"}


def make_market(**overrides) -> CryptoMarket:
    base = CryptoMarket(
        condition_id="0xabc",
        asset="btc",
        kind="above",
        strike=100000.0,
        expiry_ts_ms=1_800_000_000_000,
        event_slug="bitcoin-above-on-december-25-2026",
        slug="bitcoin-above-on-december-25-2026",
        question="Will Bitcoin be above $100,000 on December 25?",
        yes_token="yes-token",
        no_token="no-token",
        tick_size=0.01,
        min_order_size=5.0,
        fee=FeeSchedule(rate=0.07, exponent=1.5, taker_only=True),
        reward_daily_usd=12.5,
        rewards_min_size=50.0,
        rewards_max_spread=0.045,
    )
    return replace(base, **overrides)


def table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {row["name"] for row in rows}


def test_connect_oracle_creates_phase1_and_oracle_tables_and_is_idempotent(tmp_path):
    path = tmp_path / "oracle.db"
    conn = connect_oracle(path)
    try:
        assert PHASE1_TABLES <= table_names(conn)
        assert ORACLE_TABLES <= table_names(conn)
    finally:
        conn.close()

    again = connect_oracle(path)
    try:
        assert PHASE1_TABLES <= table_names(again)
        assert ORACLE_TABLES <= table_names(again)
    finally:
        again.close()


def test_upsert_and_load_roundtrip_preserves_discovery_and_resolution(tmp_path):
    conn = connect_oracle(tmp_path / "oracle.db")
    try:
        market = make_market()
        upsert_oracle_markets(conn, [market], now_ms=1000)
        assert load_oracle_markets(conn) == [market]

        conn.execute(
            "UPDATE oracle_markets SET resolved_outcome = 'yes', resolved_ms = 1500, "
            "binance_close = 101000.0 WHERE condition_id = ?",
            (market.condition_id,),
        )
        conn.commit()
        updated = replace(market, reward_daily_usd=99.0, question="Updated question?")
        upsert_oracle_markets(conn, [updated], now_ms=2000)

        assert load_oracle_markets(conn) == [updated]
        row = conn.execute(
            "SELECT discovered_ms, updated_ms, resolved_outcome, resolved_ms, binance_close "
            "FROM oracle_markets WHERE condition_id = ?",
            (market.condition_id,),
        ).fetchone()
        assert row["discovered_ms"] == 1000
        assert row["updated_ms"] == 2000
        assert row["resolved_outcome"] == "yes"
        assert row["resolved_ms"] == 1500
        assert row["binance_close"] == 101000.0

        phase1 = conn.execute(
            "SELECT question, reward_daily_usd, end_ts_ms, min_incentive_size, "
            "max_incentive_spread FROM markets WHERE condition_id = ?",
            (market.condition_id,),
        ).fetchone()
        assert phase1["question"] == "Updated question?"
        assert phase1["reward_daily_usd"] == 99.0
        assert phase1["end_ts_ms"] == market.expiry_ts_ms
        assert phase1["min_incentive_size"] == market.rewards_min_size
        assert phase1["max_incentive_spread"] == market.rewards_max_spread
    finally:
        conn.close()


def test_parse_assets_keeps_order_and_drops_duplicates():
    specs = parse_assets(" btc, eth ,btc,sol ")
    assert [spec.asset for spec in specs] == ["btc", "eth", "sol"]
    assert specs[0] is ASSETS["btc"]
    assert specs[2].binance_symbol == "SOLUSDT"
    assert specs[2].deribit_currency == "USDC"
    assert specs[2].deribit_prefix == "SOL_USDC"
    assert NO_FEE == FeeSchedule(0.0, 1.0, True)


def test_parse_assets_rejects_unknown_asset():
    with pytest.raises(ValueError, match="doge"):
        parse_assets("btc,doge")


async def test_batch_writer_uses_custom_connect_fn(tmp_path):
    path = tmp_path / "oracle.db"
    writer = BatchWriter(path, max_rows=10, flush_sec=60, connect_fn=connect_oracle)
    await writer.start()
    writer.add(
        "binance_ticks",
        {
            "recv_ns": 1_000,
            "event_ms": 900,
            "symbol": "BTCUSDT",
            "kind": "book",
            "bid": 100.0,
            "ask": 101.0,
        },
    )
    await writer.close()

    conn = connect_oracle(path)
    try:
        rows = conn.execute(
            "SELECT recv_ns, event_ms, symbol, kind, bid, ask FROM binance_ticks"
        ).fetchall()
    finally:
        conn.close()
    assert [tuple(row) for row in rows] == [(1_000, 900, "BTCUSDT", "book", 100.0, 101.0)]


def test_oracle_commands_help():
    runner = CliRunner()
    for command in ("oracle-record", "oracle-report"):
        result = runner.invoke(cli_module.app, [command, "--help"])
        assert result.exit_code == 0, result.output
        assert command in result.output


def test_oracle_report_missing_database_exits_one(tmp_path):
    missing = tmp_path / "missing.db"
    result = CliRunner().invoke(cli_module.app, ["oracle-report", "--db", str(missing)])
    assert result.exit_code == 1
    assert "No database" in result.output
    assert not missing.exists()
