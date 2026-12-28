"""SQLite schema and connection. Times are epoch milliseconds, spreads are in price units."""

import sqlite3
from pathlib import Path

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS markets (
        condition_id TEXT PRIMARY KEY,
        question TEXT NOT NULL,
        slug TEXT NOT NULL,
        yes_token TEXT NOT NULL,
        no_token TEXT NOT NULL,
        end_ts_ms INTEGER,
        reward_daily_usd REAL NOT NULL,
        min_incentive_size REAL NOT NULL,
        max_incentive_spread REAL NOT NULL,
        liquidity_usd REAL NOT NULL,
        volume_24h_usd REAL NOT NULL,
        updated_ms INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS scans (
        id INTEGER PRIMARY KEY,
        ts_ms INTEGER NOT NULL,
        rewarded_count INTEGER NOT NULL,
        kept_count INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS scan_results (
        scan_id INTEGER NOT NULL REFERENCES scans(id),
        rank INTEGER NOT NULL,
        condition_id TEXT NOT NULL REFERENCES markets(condition_id),
        reward_daily_usd REAL NOT NULL,
        min_incentive_size REAL NOT NULL,
        max_incentive_spread REAL NOT NULL,
        midpoint REAL NOT NULL,
        spread REAL NOT NULL,
        eligible_bid_usd REAL NOT NULL,
        eligible_ask_usd REAL NOT NULL,
        competing_usd REAL NOT NULL,
        score REAL NOT NULL,
        volume_24h_usd REAL NOT NULL,
        hours_to_expiry REAL NOT NULL,
        PRIMARY KEY (scan_id, rank)
    )""",
    """CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY,
        started_ms INTEGER NOT NULL,
        last_seen_ms INTEGER NOT NULL,
        ended_ms INTEGER
    )""",
    """CREATE TABLE IF NOT EXISTS session_markets (
        session_id INTEGER NOT NULL REFERENCES sessions(id),
        condition_id TEXT NOT NULL REFERENCES markets(condition_id),
        PRIMARY KEY (session_id, condition_id)
    )""",
    """CREATE TABLE IF NOT EXISTS reward_rates (
        ts_ms INTEGER NOT NULL,
        condition_id TEXT NOT NULL,
        reward_daily_usd REAL NOT NULL,
        min_incentive_size REAL NOT NULL,
        max_incentive_spread REAL NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS book_snapshots (
        ts_ms INTEGER NOT NULL,
        exchange_ts_ms INTEGER NOT NULL,
        session_id INTEGER NOT NULL,
        condition_id TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        reason TEXT NOT NULL,
        best_bid REAL NOT NULL,
        best_ask REAL NOT NULL,
        midpoint REAL NOT NULL,
        spread REAL NOT NULL,
        adjusted_midpoint REAL NOT NULL,
        eligible_bid_usd REAL NOT NULL,
        eligible_ask_usd REAL NOT NULL,
        q_bid REAL NOT NULL,
        q_ask REAL NOT NULL,
        top_bids TEXT NOT NULL,
        top_asks TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS trades (
        ts_ms INTEGER NOT NULL,
        exchange_ts_ms INTEGER NOT NULL,
        session_id INTEGER NOT NULL,
        condition_id TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        price REAL NOT NULL,
        size REAL NOT NULL,
        side TEXT NOT NULL,
        fee_rate_bps REAL,
        transaction_hash TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS feed_events (
        ts_ms INTEGER NOT NULL,
        session_id INTEGER NOT NULL,
        event TEXT NOT NULL,
        asset_id TEXT,
        detail TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS ix_scans_ts ON scans(ts_ms)",
    "CREATE INDEX IF NOT EXISTS ix_rates ON reward_rates(condition_id, ts_ms)",
    "CREATE INDEX IF NOT EXISTS ix_snapshots ON book_snapshots(asset_id, ts_ms)",
    "CREATE INDEX IF NOT EXISTS ix_trades ON trades(condition_id, ts_ms)",
    "CREATE INDEX IF NOT EXISTS ix_feed_events ON feed_events(session_id, ts_ms)",
)


def connect(path: Path | str) -> sqlite3.Connection:
    """Open the database in WAL mode and create missing tables."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    with conn:
        for statement in SCHEMA:
            conn.execute(statement)
    return conn


def connect_readonly(path: Path | str) -> sqlite3.Connection:
    """Open an existing database for reading only, next to a live recorder.

    mode=ro never creates the file, takes no write lock and cannot change the journal
    mode. WAL readers do not block the writer and the writer does not block them.
    """
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn
