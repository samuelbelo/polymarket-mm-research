"""Oracle database schema and helpers. Times are epoch milliseconds unless noted."""

import sqlite3
from collections.abc import Iterable
from pathlib import Path

from polymarket_mm.oracle.types import CryptoMarket
from polymarket_mm.storage.db import connect
from polymarket_mm.storage.markets import upsert_markets

ORACLE_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS oracle_markets (
        condition_id TEXT PRIMARY KEY,
        asset TEXT NOT NULL,
        kind TEXT NOT NULL,
        strike REAL NOT NULL,
        expiry_ts_ms INTEGER NOT NULL,
        event_slug TEXT NOT NULL,
        slug TEXT NOT NULL,
        question TEXT NOT NULL,
        yes_token TEXT NOT NULL,
        no_token TEXT NOT NULL,
        tick_size REAL NOT NULL,
        min_order_size REAL NOT NULL,
        fee_rate REAL NOT NULL,
        fee_exponent REAL NOT NULL,
        fee_taker_only INTEGER NOT NULL,
        reward_daily_usd REAL NOT NULL,
        rewards_min_size REAL NOT NULL,
        rewards_max_spread REAL NOT NULL,
        discovered_ms INTEGER NOT NULL,
        updated_ms INTEGER NOT NULL,
        resolved_outcome TEXT,
        resolved_ms INTEGER,
        binance_close REAL
    )""",
    """CREATE TABLE IF NOT EXISTS binance_ticks (
        recv_ns INTEGER NOT NULL,
        event_ms INTEGER,
        symbol TEXT NOT NULL,
        kind TEXT NOT NULL,
        bid REAL,
        ask REAL,
        bid_qty REAL,
        ask_qty REAL,
        update_id INTEGER,
        price REAL,
        qty REAL,
        is_buyer_maker INTEGER,
        trade_ms INTEGER,
        agg_id INTEGER,
        trade_count INTEGER,
        kline_open_ms INTEGER,
        kline_open REAL,
        kline_high REAL,
        kline_low REAL,
        kline_close REAL,
        kline_volume REAL,
        kline_closed INTEGER
    )""",
    """CREATE TABLE IF NOT EXISTS deribit_iv (
        recv_ns INTEGER NOT NULL,
        ts_ms INTEGER NOT NULL,
        asset TEXT NOT NULL,
        instrument_name TEXT NOT NULL,
        expiry_ts_ms INTEGER NOT NULL,
        strike REAL NOT NULL,
        option_type TEXT NOT NULL,
        mark_iv REAL NOT NULL,
        underlying_price REAL NOT NULL,
        index_price REAL,
        mark_price REAL,
        bid_price REAL,
        ask_price REAL,
        open_interest REAL
    )""",
    """CREATE TABLE IF NOT EXISTS fair_values (
        ts_ms INTEGER NOT NULL,
        recv_ns INTEGER NOT NULL,
        condition_id TEXT NOT NULL,
        asset TEXT NOT NULL,
        spot REAL NOT NULL,
        strike REAL NOT NULL,
        t_years REAL NOT NULL,
        sigma REAL NOT NULL,
        sigma_source TEXT NOT NULL,
        p_fair REAL NOT NULL,
        pm_bid REAL,
        pm_ask REAL,
        pm_mid REAL
    )""",
    "CREATE INDEX IF NOT EXISTS ix_binance_ticks ON binance_ticks(symbol, kind, recv_ns)",
    "CREATE INDEX IF NOT EXISTS ix_deribit_iv ON deribit_iv(asset, ts_ms)",
    "CREATE INDEX IF NOT EXISTS ix_fair_values ON fair_values(condition_id, ts_ms)",
)

_COLUMNS = (
    "condition_id",
    "asset",
    "kind",
    "strike",
    "expiry_ts_ms",
    "event_slug",
    "slug",
    "question",
    "yes_token",
    "no_token",
    "tick_size",
    "min_order_size",
    "fee_rate",
    "fee_exponent",
    "fee_taker_only",
    "reward_daily_usd",
    "rewards_min_size",
    "rewards_max_spread",
    "discovered_ms",
    "updated_ms",
)
_UPDATE_COLUMNS = tuple(c for c in _COLUMNS if c not in ("condition_id", "discovered_ms"))
_UPSERT = (
    f"INSERT INTO oracle_markets ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join(':' + c for c in _COLUMNS)}) "
    "ON CONFLICT(condition_id) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in _UPDATE_COLUMNS)
)


def connect_oracle(path: Path | str) -> sqlite3.Connection:
    """Open the oracle database and create both phase 1 and phase 3 tables."""
    conn = connect(path)
    with conn:
        for statement in ORACLE_SCHEMA:
            conn.execute(statement)
    return conn


def upsert_oracle_markets(
    conn: sqlite3.Connection, markets: Iterable[CryptoMarket], now_ms: int
) -> None:
    """Upsert crypto markets, preserving discovery time and resolution fields."""
    items = list(markets)
    if not items:
        return
    with conn:
        conn.executemany(_UPSERT, [market.to_row(now_ms) for market in items])
        upsert_markets(conn, [market.to_market() for market in items], now_ms)


def load_oracle_markets(conn: sqlite3.Connection) -> list[CryptoMarket]:
    rows = conn.execute(
        "SELECT * FROM oracle_markets ORDER BY expiry_ts_ms, condition_id"
    ).fetchall()
    return [CryptoMarket.from_row(row) for row in rows]
