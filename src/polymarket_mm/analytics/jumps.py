"""Midpoint jump counter for one contiguous segment of snapshots."""

from bisect import bisect_right
from collections import deque
from collections.abc import Sequence

THRESHOLDS = (0.02, 0.05)
WINDOWS_MS = (5_000, 30_000, 60_000)
_TOL = 1e-9
_FIND_CHUNK = 256


def count_jumps(
    points: Sequence[tuple[int, float]],
    window_ms: int,
    threshold: float,
) -> int:
    """Count midpoint moves larger than threshold inside the last window_ms.

    Points are a step function of (ts_ms, midpoint) ordered by time. A move counts
    when the new midpoint differs by more than threshold from any value in force
    during the last window_ms, including the value in force at the window start.
    After a counted move the reference restarts at the current point, so one move
    is not counted many times. Both directions count.
    """
    if len(points) < 2:
        return 0
    max_queue: deque[int] = deque([0])
    min_queue: deque[int] = deque([0])
    left = 0
    jumps = 0

    for i in range(1, len(points)):
        ts_ms, value = points[i]
        cutoff = ts_ms - window_ms
        # A point j is in force during [cutoff, ts_ms) when j is the latest point
        # before ts_ms or its successor starts after cutoff. After a jump, older
        # points are dropped by the reset of left.
        while left < i - 1 and points[left + 1][0] <= cutoff:
            left += 1
        while max_queue and max_queue[0] < left:
            max_queue.popleft()
        while min_queue and min_queue[0] < left:
            min_queue.popleft()

        max_value = points[max_queue[0]][1]
        min_value = points[min_queue[0]][1]
        if value - min_value > threshold + _TOL or max_value - value > threshold + _TOL:
            jumps += 1
            max_queue.clear()
            min_queue.clear()
            max_queue.append(i)
            min_queue.append(i)
            left = i
            continue

        while max_queue and points[max_queue[-1]][1] <= value:
            max_queue.pop()
        max_queue.append(i)
        while min_queue and points[min_queue[-1]][1] >= value:
            min_queue.pop()
        min_queue.append(i)

    return jumps


def find_jumps(
    points: Sequence[tuple[int, float]],
    window_ms: int,
    threshold: float,
) -> list[int]:
    """Indices of the moves count_jumps counts, in order.

    count_jumps looks back window_ms at most and restarts its reference at every
    counted move. So a slice that starts at the point in force window_ms before index
    i, or at the last counted move when that is later, decides every index from i on
    exactly as the full series does. The scan asks count_jumps about one chunk at a
    time and bisects a chunk that holds a move.
    """
    times = [ts_ms for ts_ms, _ in points]
    total = len(points)
    jumps: list[int] = []
    reference = 0
    i = 1
    while i < total:
        in_force = bisect_right(times, times[i] - window_ms) - 1
        base = max(reference, in_force)
        end = min(total, i + _FIND_CHUNK)
        if count_jumps(points[base:end], window_ms, threshold) == 0:
            i = end
            continue
        low, high = i, end - 1
        while low < high:
            middle = (low + high) // 2
            if count_jumps(points[base : middle + 1], window_ms, threshold) > 0:
                high = middle
            else:
                low = middle + 1
        jumps.append(low)
        reference = low
        i = low + 1
    return jumps
