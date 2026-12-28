"""Time series helpers: session timing, snapshot segments and weighted statistics."""

import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

Interval = tuple[int, int]
RowLike = Sequence[int | float]


@dataclass(frozen=True, slots=True)
class Session:
    id: int
    started_ms: int
    last_seen_ms: int
    ended_ms: int | None

    @property
    def end_ms(self) -> int:
        # A crash leaves ended_ms NULL, so last_seen_ms is the last known moment.
        return self.ended_ms if self.ended_ms is not None else self.last_seen_ms


@dataclass(frozen=True, slots=True)
class SnapshotPoint:
    ts_ms: int
    duration_ms: int
    midpoint: float
    spread: float
    adjusted_midpoint: float
    eligible_usd: float
    q_bid: float
    q_ask: float


def clip_interval(
    start_ms: int, end_ms: int, window_start_ms: int, window_end_ms: int
) -> Interval | None:
    clipped_start = max(start_ms, window_start_ms)
    clipped_end = min(end_ms, window_end_ms)
    if clipped_end <= clipped_start:
        return None
    return (clipped_start, clipped_end)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted((start, end) for start, end in intervals if end > start)
    merged: list[Interval] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def total_ms(intervals: Iterable[Interval]) -> int:
    return sum(end - start for start, end in intervals)


def session_span(session: Session, window_start_ms: int, window_end_ms: int) -> Interval | None:
    return clip_interval(session.started_ms, session.end_ms, window_start_ms, window_end_ms)


def recorded_intervals(
    sessions: Iterable[Session], window_start_ms: int, window_end_ms: int
) -> list[Interval]:
    spans = (session_span(session, window_start_ms, window_end_ms) for session in sessions)
    return merge_intervals(span for span in spans if span is not None)


def session_connected_intervals(
    conn: sqlite3.Connection,
    session: Session,
    window_start_ms: int,
    window_end_ms: int,
) -> list[Interval]:
    span = session_span(session, window_start_ms, window_end_ms)
    if span is None:
        return []
    lo, hi = span
    events = conn.execute(
        "SELECT ts_ms, event FROM feed_events "
        "WHERE session_id = ? AND event IN ('connected', 'disconnected') "
        "ORDER BY ts_ms, rowid",
        (session.id,),
    )
    intervals: list[Interval] = []
    open_ts: int | None = None
    for ts_ms, event in events:
        if event == "connected":
            if open_ts is None:
                open_ts = int(ts_ms)
        elif open_ts is not None:
            clipped = clip_interval(open_ts, int(ts_ms), lo, hi)
            if clipped is not None:
                intervals.append(clipped)
            open_ts = None
    if open_ts is not None:
        clipped = clip_interval(open_ts, session.end_ms, lo, hi)
        if clipped is not None:
            intervals.append(clipped)
    return merge_intervals(intervals)


def connected_intervals_for_sessions(
    conn: sqlite3.Connection,
    sessions: Iterable[Session],
    window_start_ms: int,
    window_end_ms: int,
) -> list[Interval]:
    pieces: list[Interval] = []
    for session in sessions:
        pieces.extend(session_connected_intervals(conn, session, window_start_ms, window_end_ms))
    return merge_intervals(pieces)


def time_weighted_mean(pairs: Iterable[tuple[float, float]]) -> float | None:
    total_weight = 0.0
    weighted_sum = 0.0
    for value, weight in pairs:
        if weight <= 0:
            continue
        total_weight += weight
        weighted_sum += value * weight
    if total_weight <= 0:
        return None
    return weighted_sum / total_weight


def time_weighted_median(pairs: Iterable[tuple[float, float]]) -> float | None:
    """Lower weighted median: the first value whose cumulative weight reaches half."""
    items = sorted((value, weight) for value, weight in pairs if weight > 0)
    total_weight = sum(weight for _, weight in items)
    if total_weight <= 0:
        return None
    half = total_weight / 2
    cumulative = 0.0
    for value, weight in items:
        cumulative += weight
        if cumulative >= half:
            return value
    return items[-1][0]


def _point(ts_ms: int, duration_ms: int, row: RowLike) -> SnapshotPoint:
    return SnapshotPoint(
        ts_ms=ts_ms,
        duration_ms=duration_ms,
        midpoint=float(row[1]),
        spread=float(row[2]),
        adjusted_midpoint=float(row[3]),
        eligible_usd=float(row[4]),
        q_bid=float(row[5]),
        q_ask=float(row[6]),
    )


def build_segments(
    rows: Iterable[RowLike],
    intervals: Sequence[Interval],
    max_gap_ms: int,
) -> list[list[SnapshotPoint]]:
    """Split ordered snapshot rows into contiguous periods of valid data.

    Each row expects (ts_ms, midpoint, spread, adjusted_midpoint, eligible_usd,
    q_bid, q_ask). A row holds until the next row, capped at the end of its
    connected interval and at max_gap_ms. A gap over the cap or a reconnect starts
    a new segment. The first row in the window starts a segment, the state before
    the window is not carried in.
    """
    if not intervals:
        return []
    segments: list[list[SnapshotPoint]] = []
    current: list[SnapshotPoint] = []
    interval_i = 0
    interval_count = len(intervals)
    pending_ts = 0
    pending_row: RowLike | None = None
    pending_end = 0
    pending_interval = -1

    def flush_pending(duration_ms: int, same_segment: bool) -> None:
        nonlocal current
        point = _point(pending_ts, max(0, duration_ms), pending_row)  # type: ignore[arg-type]
        if same_segment:
            current.append(point)
            return
        if current or point.duration_ms > 0:
            current.append(point)
            segments.append(current)
        current = []

    for row in rows:
        ts_ms = int(row[0])
        while interval_i < interval_count and intervals[interval_i][1] <= ts_ms:
            interval_i += 1
        if interval_i >= interval_count:
            break
        start, end = intervals[interval_i]
        if ts_ms < start:
            continue
        if pending_row is not None:
            gap = ts_ms - pending_ts
            same = pending_interval == interval_i and gap <= max_gap_ms
            duration = gap if same else min(pending_end - pending_ts, max_gap_ms)
            flush_pending(duration, same)
        pending_ts = ts_ms
        pending_row = row
        pending_end = end
        pending_interval = interval_i

    if pending_row is not None:
        duration = min(pending_end - pending_ts, max_gap_ms)
        flush_pending(duration, True)
    if current:
        segments.append(current)
    return segments
