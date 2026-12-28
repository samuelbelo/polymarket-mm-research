"""Market metadata shared by the scanner, the recorder and the report."""

import sqlite3
from collections.abc import Iterable
from dataclasses import asdict, fields

from polymarket_mm.models import Market

_COLUMNS = [f.name for f in fields(Market)]
_UPSERT = (
    f"INSERT INTO markets ({', '.join(_COLUMNS)}, updated_ms) "
    f"VALUES ({', '.join(':' + c for c in _COLUMNS)}, :updated_ms) "
    "ON CONFLICT(condition_id) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in [*_COLUMNS[1:], "updated_ms"])
)


def upsert_markets(conn: sqlite3.Connection, markets: Iterable[Market], now_ms: int) -> None:
    """The caller owns the transaction."""
    conn.executemany(_UPSERT, [{**asdict(m), "updated_ms": now_ms} for m in markets])


def market_from_row(row: sqlite3.Row) -> Market:
    return Market(**{c: row[c] for c in _COLUMNS})
