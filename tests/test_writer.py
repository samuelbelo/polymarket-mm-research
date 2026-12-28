import asyncio
import logging
import sqlite3
import time

import pytest

from polymarket_mm.storage import writer as writer_module
from polymarket_mm.storage.db import connect
from polymarket_mm.storage.writer import BatchWriter, BufferLimitError


def fetch_events(path) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT ts_ms, session_id, event, asset_id, detail FROM feed_events ORDER BY ts_ms"
        ).fetchall()
    finally:
        conn.close()


def event_row(ts_ms: int, event: str, **extra) -> dict:
    return {"ts_ms": ts_ms, "session_id": 1, "event": event, **extra}


async def wait_until(predicate, limit: float = 2.0) -> None:
    deadline = time.monotonic() + limit
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def test_writer_batches_groups_columns_and_close_flushes(tmp_path):
    path = tmp_path / "batch.db"
    writer = BatchWriter(path, max_rows=4, flush_sec=60)
    await writer.start()
    writer.add("feed_events", event_row(1, "a", detail="first"))
    writer.add("feed_events", {"ts_ms": 2, "session_id": 1, "event": "b"})
    writer.add("feed_events", event_row(3, "c"))
    assert writer.pending_rows == 3
    await writer.flush()
    assert writer.pending_rows == 0
    assert [(row[0], row[2], row[4]) for row in fetch_events(path)] == [
        (1, "a", "first"),
        (2, "b", None),
        (3, "c", None),
    ]

    for ts_ms in range(4, 8):
        writer.add("feed_events", event_row(ts_ms, f"e{ts_ms}"))
    await wait_until(lambda: writer.pending_rows == 0)
    assert len(fetch_events(path)) == 7

    writer.add("feed_events", event_row(8, "late"))
    await asyncio.sleep(0.05)
    assert len(fetch_events(path)) == 7
    await writer.close()
    assert len(fetch_events(path)) == 8


async def test_writer_background_timer_flushes(tmp_path):
    path = tmp_path / "timer.db"
    writer = BatchWriter(path, max_rows=100, flush_sec=0.05)
    await writer.start()
    writer.add("feed_events", event_row(1, "a"))
    await wait_until(lambda: len(fetch_events(path)) == 1)
    await writer.close()


async def test_writer_run_uses_the_writer_thread(tmp_path):
    path = tmp_path / "run.db"
    writer = BatchWriter(path, max_rows=10, flush_sec=60)
    await writer.start()
    session_id = await writer.run(
        lambda conn: (
            conn.execute("INSERT INTO sessions (started_ms, last_seen_ms) VALUES (1, 1)").lastrowid
        )
    )
    assert session_id == 1
    with pytest.raises(RuntimeError):
        await writer.run(lambda conn: (_ for _ in ()).throw(RuntimeError("boom")))
    await writer.close()
    conn = connect(path)
    try:
        rows = conn.execute("SELECT id FROM sessions").fetchall()
    finally:
        conn.close()
    assert [row["id"] for row in rows] == [1]


async def test_writer_skips_bad_row_and_saves_good_rows(tmp_path, caplog):
    path = tmp_path / "badrow.db"
    conn = connect(path)
    conn.execute(
        "CREATE TRIGGER fail_boom BEFORE INSERT ON feed_events "
        "WHEN NEW.detail = 'boom' BEGIN SELECT RAISE(ABORT, 'boom'); END"
    )
    conn.commit()
    conn.close()

    writer = BatchWriter(path, max_rows=10, flush_sec=60)
    await writer.start()
    writer.add("feed_events", event_row(1, "ok1", detail="fine"))
    writer.add("feed_events", event_row(2, "bad", detail="boom"))
    writer.add("feed_events", event_row(3, "ok2", detail="fine"))
    with caplog.at_level(logging.WARNING, logger="polymarket_mm.storage.writer"):
        await writer.flush()
    assert writer.pending_rows == 0
    assert [(row[0], row[2]) for row in fetch_events(path)] == [(1, "ok1"), (3, "ok2")]
    skipped = [record for record in caplog.records if record.getMessage() == "db_row_skipped"]
    assert len(skipped) == 1
    assert skipped[0].table == "feed_events"
    assert "boom" in skipped[0].error

    writer.add("feed_events", event_row(4, "ok3", detail="fine"))
    await writer.flush()
    assert [(row[0], row[2]) for row in fetch_events(path)] == [
        (1, "ok1"),
        (3, "ok2"),
        (4, "ok3"),
    ]
    await writer.close()


async def test_writer_requeues_operational_error_without_duplicates(tmp_path, monkeypatch):
    path = tmp_path / "retry.db"
    writer = BatchWriter(path, max_rows=10, flush_sec=60)
    await writer.start()
    original = writer._write_rows
    calls = {"count": 0}

    def flaky(rows):
        calls["count"] += 1
        if calls["count"] == 1:
            raise sqlite3.OperationalError("database is locked")
        original(rows)

    monkeypatch.setattr(writer, "_write_rows", flaky)
    writer.add("feed_events", event_row(1, "ok1", detail="fine"))
    writer.add("feed_events", event_row(2, "ok2", detail="fine"))
    await writer.flush()
    assert writer.pending_rows == 2
    assert fetch_events(path) == []
    await writer.flush()
    assert writer.pending_rows == 0
    assert [(row[0], row[2]) for row in fetch_events(path)] == [(1, "ok1"), (2, "ok2")]
    await writer.flush()
    assert len(fetch_events(path)) == 2
    assert calls["count"] == 2
    assert writer.error is None
    await writer.close()


async def test_writer_buffer_cap_raises_and_logs(tmp_path, caplog):
    writer = BatchWriter(tmp_path / "cap.db", max_rows=100, flush_sec=60, max_pending_rows=2)
    await writer.start()
    writer.add("feed_events", event_row(1, "a"))
    writer.add("feed_events", event_row(2, "b"))
    with caplog.at_level(logging.ERROR, logger="polymarket_mm.storage.writer"):
        with pytest.raises(BufferLimitError):
            writer.add("feed_events", event_row(3, "c"))
    assert writer.pending_rows == 2
    assert isinstance(writer.error, BufferLimitError)
    assert any(record.getMessage() == "writer_buffer_full" for record in caplog.records)
    await writer.close()


async def test_writer_uses_module_cap_when_not_passed(tmp_path, monkeypatch):
    monkeypatch.setattr(writer_module, "MAX_PENDING_ROWS", 1)
    writer = BatchWriter(tmp_path / "module_cap.db", max_rows=100, flush_sec=60)
    await writer.start()
    writer.add("feed_events", event_row(1, "a"))
    with pytest.raises(BufferLimitError):
        writer.add("feed_events", event_row(2, "b"))
    assert writer.pending_rows == 1
    await writer.close()


async def test_writer_close_retries_then_raises(tmp_path, monkeypatch):
    path = tmp_path / "close.db"
    writer = BatchWriter(path, max_rows=10, flush_sec=60)
    await writer.start()
    calls = {"count": 0}

    def locked(rows):
        calls["count"] += 1
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(writer, "_write_rows", locked)
    writer.add("feed_events", event_row(1, "never"))
    with pytest.raises(sqlite3.OperationalError):
        await writer.close()
    assert calls["count"] >= 2
    assert fetch_events(path) == []
