"""Buffered async SQLite writer. One background thread owns the connection."""

import asyncio
import logging
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from polymarket_mm.storage.db import connect

log = logging.getLogger(__name__)

T = TypeVar("T")
CLOSE_RETRIES = 5
CLOSE_RETRY_DELAY_SEC = 0.05
ERROR_CLOSE_TIMEOUT_SEC = 0.5
MAX_PENDING_ROWS = 200_000
ROW_ERRORS = (
    sqlite3.DataError,
    sqlite3.IntegrityError,
    sqlite3.InterfaceError,
    sqlite3.ProgrammingError,
)


class BufferLimitError(RuntimeError):
    """The writer buffer reached its row cap while writes were failing."""


class _ConnectionHolder:
    """Created, used and closed only on the writer thread."""

    def __init__(
        self,
        path: Path | str,
        connect_fn: Callable[[Path | str], sqlite3.Connection] = connect,
    ) -> None:
        self._path = path
        self._connect = connect_fn
        self.conn: sqlite3.Connection | None = None

    def get(self) -> sqlite3.Connection:
        if self.conn is None:
            self.conn = self._connect(self._path)
        return self.conn

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None


class BatchWriter:
    def __init__(
        self,
        db_path: Path | str,
        max_rows: int,
        flush_sec: float,
        *,
        max_pending_rows: int | None = None,
        connect_fn: Callable[[Path | str], sqlite3.Connection] | None = None,
    ) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be >= 1")
        if flush_sec <= 0:
            raise ValueError("flush_sec must be > 0")
        limit = MAX_PENDING_ROWS if max_pending_rows is None else max_pending_rows
        if limit < 1:
            raise ValueError("max_pending_rows must be >= 1")
        self._max_rows = max_rows
        self._flush_sec = flush_sec
        self._max_pending_rows = limit
        self._holder = _ConnectionHolder(db_path, connect_fn or connect)
        self._buffer: list[tuple[str, dict[str, Any]]] = []
        self._inflight: list[tuple[str, dict[str, Any]]] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._wake = asyncio.Event()
        self._flush_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._closing = False
        self._failure = asyncio.Event()
        self._error: Exception | None = None

    @property
    def pending_rows(self) -> int:
        inflight = len(self._inflight) if self._inflight is not None else 0
        return len(self._buffer) + inflight

    @property
    def error(self) -> Exception | None:
        return self._error

    async def wait_error(self) -> Exception:
        await self._failure.wait()
        if self._error is None:
            raise RuntimeError("writer failure event set without an error")
        return self._error

    async def start(self) -> None:
        if self._executor is not None:
            return
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite-writer")
        self._executor = executor
        try:
            await self._run_in_thread(self._holder.get)
        except BaseException:
            executor.shutdown(wait=True)
            self._executor = None
            raise
        self._task = asyncio.create_task(self._flush_loop())

    def add(self, table: str, row: dict[str, Any]) -> None:
        if self._closing:
            raise RuntimeError("writer is closed")
        if self._error is not None:
            raise self._error
        if not table.isidentifier():
            raise ValueError(f"invalid table name: {table!r}")
        if not row:
            raise ValueError("row cannot be empty")
        if self.pending_rows >= self._max_pending_rows:
            error = BufferLimitError(
                f"writer buffer full: {self.pending_rows} pending rows, "
                f"limit {self._max_pending_rows}"
            )
            self._error = error
            log.error(
                "writer_buffer_full",
                extra={
                    "pending_rows": self.pending_rows,
                    "max_pending_rows": self._max_pending_rows,
                },
            )
            self._failure.set()
            raise error
        self._buffer.append((table, dict(row)))
        if len(self._buffer) >= self._max_rows:
            self._wake.set()

    async def flush(self) -> None:
        await self._flush_once(raise_errors=False)

    async def close(self) -> None:
        if self._executor is None:
            return
        if self._error is not None:
            await self._close_after_error()
            return
        self._closing = True
        self._wake.set()
        if self._task is not None:
            try:
                await self._task
            except Exception as exc:
                log.warning("flush_loop_failed", extra={"error": repr(exc)})
            self._task = None
        error: Exception | None = None
        for attempt in range(CLOSE_RETRIES):
            try:
                await self._flush_once(raise_errors=True)
                error = None
                break
            except Exception as exc:
                error = exc
                if attempt + 1 < CLOSE_RETRIES:
                    await asyncio.sleep(CLOSE_RETRY_DELAY_SEC)
        try:
            await self._run_in_thread(self._holder.close)
        except Exception as exc:
            if error is None:
                error = exc
        finally:
            executor = self._executor
            self._executor = None
            if executor is not None:
                executor.shutdown(wait=True)
        if error is not None:
            raise error

    async def _close_after_error(self) -> None:
        self._closing = True
        self._wake.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        try:
            await asyncio.wait_for(
                self._run_in_thread(self._holder.close), timeout=ERROR_CLOSE_TIMEOUT_SEC
            )
        except Exception as exc:
            log.warning("writer_close_failed", extra={"error": repr(exc)})
        finally:
            executor = self._executor
            self._executor = None
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)

    async def run(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        def execute() -> T:
            conn = self._holder.get()
            with conn:
                return fn(conn)

        return await self._run_in_thread(execute)

    async def _run_in_thread(self, fn: Callable[[], T]) -> T:
        if self._executor is None:
            raise RuntimeError("writer is not started")
        return await asyncio.get_running_loop().run_in_executor(self._executor, fn)

    async def _flush_loop(self) -> None:
        while not self._closing:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self._flush_sec)
            except TimeoutError:
                pass
            self._wake.clear()
            if self._buffer:
                await self._flush_once(raise_errors=False)

    async def _flush_once(self, *, raise_errors: bool) -> bool:
        async with self._flush_lock:
            if not self._buffer:
                return True
            batch = self._buffer
            self._buffer = []
            self._inflight = batch
            try:
                await self._run_in_thread(lambda: self._write_rows(batch))
            except Exception as exc:
                self._buffer[:0] = batch
                self._inflight = None
                log.warning("db_write_failed", extra={"rows": len(batch), "error": repr(exc)})
                if raise_errors:
                    raise
                return False
            self._inflight = None
            return True

    def _write_rows(self, rows: list[tuple[str, dict[str, Any]]]) -> None:
        conn = self._holder.get()
        try:
            self._write_grouped(conn, rows)
        except ROW_ERRORS as exc:
            log.warning("db_batch_row_error", extra={"rows": len(rows), "error": repr(exc)})
            self._write_row_by_row(conn, rows)

    def _write_grouped(
        self, conn: sqlite3.Connection, rows: list[tuple[str, dict[str, Any]]]
    ) -> None:
        groups: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
        for table, row in rows:
            groups[(table, tuple(sorted(row)))].append(row)
        with conn:
            for (table, columns), group in groups.items():
                conn.executemany(
                    _insert_sql(table, columns),
                    ([row[column] for column in columns] for row in group),
                )

    def _write_row_by_row(
        self, conn: sqlite3.Connection, rows: list[tuple[str, dict[str, Any]]]
    ) -> None:
        skipped = 0
        with conn:
            for table, row in rows:
                columns = tuple(sorted(row))
                try:
                    conn.execute(_insert_sql(table, columns), [row[column] for column in columns])
                except ROW_ERRORS as exc:
                    skipped += 1
                    log.warning(
                        "db_row_skipped",
                        extra={"table": table, "error": repr(exc)},
                    )
        if skipped:
            log.warning("db_rows_skipped", extra={"rows": skipped, "total": len(rows)})


def _insert_sql(table: str, columns: tuple[str, ...]) -> str:
    quoted_table = f'"{table}"'
    quoted_columns = ", ".join(f'"{column}"' for column in columns)
    placeholders = ", ".join("?" for _ in columns)
    return f"INSERT INTO {quoted_table} ({quoted_columns}) VALUES ({placeholders})"
