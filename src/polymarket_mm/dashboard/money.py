"""Live money engine and cheap per-market quote evaluator for the oracle dashboard.

LiveMoney runs on the tailer thread with no database access. MoneyEngine runs a
background thread that computes the official oracle report in below-normal
priority worker processes and derives the dashboard payload from that report.
"""

from __future__ import annotations

import math
import os
import statistics
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from polymarket_mm.analytics.oracle import (
    MarketBaseResult,
    OracleReport,
    OracleReportConfig,
    assemble_oracle_report,
    compute_market_base,
    observed_window,
    scan_markets,
)
from polymarket_mm.analytics.oracle_calibration import resolve_outcome
from polymarket_mm.analytics.oracle_data import market_data_range
from polymarket_mm.analytics.oracle_pnl import aggregate_scenario_rows
from polymarket_mm.oracle.types import FeeSchedule
from polymarket_mm.simulator.fees import taker_fee_usd
from polymarket_mm.simulator.sizing import round_shares
from polymarket_mm.storage.db import connect_readonly

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
SIX_HOURS_MS = 6 * HOUR_MS
LAST_HOUR_MS = HOUR_MS
MIN_EDGE_PRICE = 0.02
MIN_TIME_TO_EXPIRY_MS = 120_000
FAIR_MAX_AGE_MS = 35_000
BOOK_MAX_AGE_MS = 65_000
OPPORTUNITY_GAP_MS = 60_000
FINALIZED_AGE_MS = 15 * 60_000
MEDIAN_SAMPLE_MAX = 4096
DEFAULT_BUCKET_MS = 900_000
SHORT_IV_BUCKETS = ("<10min", "10min-1h")
IV_RATIO_ALERT = 1.1
TEXT_LIMIT = 240
ADVERSE_HORIZONS = (5000, 30000, 300000)
_ET = ZoneInfo("America/New_York")
LIGHT_MAP = {
    "go": "go",
    "go_conditional_aws": "attention",
    "no_go": "no_go",
}
CRITERIA_ORDER = (
    "peak_lag_ms",
    "markout_30s_per_share",
    "positive_days",
    "positive_markets_fraction",
    "calibration_brier_fair_le_pm",
    "net_pnl_usd",
)
CRITERIA_LABELS = {
    "peak_lag_ms": "Lag de pico (ms)",
    "markout_30s_per_share": "Markout 30 s/ação",
    "positive_days": "Dias positivos",
    "positive_markets_fraction": "Mercados positivos (%)",
    "calibration_brier_fair_le_pm": "Brier oráculo <= PM",
    "net_pnl_usd": "P&L líquido total",
}
CRITERIA_SHORT = {
    "peak_lag_ms": "lag de pico",
    "markout_30s_per_share": "markout de 30 s",
    "positive_days": "dias positivos",
    "positive_markets_fraction": "mercados positivos",
    "calibration_brier_fair_le_pm": "calibração Brier",
    "net_pnl_usd": "P&L líquido",
}
PNL_COLUMNS = (
    "ts",
    "ativo",
    "faixa",
    "latencia_ms",
    "pnl_usd",
    "pnl_hedge_usd",
    "pnl_acum_usd",
    "pnl_acum_hedge_usd",
    "ganho_bruto_usd",
    "selecao_adversa_usd",
    "markout_30s_usd",
    "fills",
    "volume_usd",
    "liquidacao_usd",
    "pnl_marcado_usd",
    "pnl_marcado_acum_usd",
    "pnl_marcado_acum_hedge_usd",
)
LIVE_ROW_KEYS = (
    "market_id",
    "mercado",
    "pergunta",
    "slug",
    "ativo",
    "strike",
    "vencimento_ms",
    "horizonte",
    "acao",
    "acionavel",
    "p_fair",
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
    "pm_bid",
    "pm_ask",
    "spot",
    "idade_fair_ms",
    "idade_book_ms",
)


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _number(value: Any, default: float = 0.0) -> float:
    result = _as_float(value)
    return default if result is None else result


def _clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _num_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def _bool_or_none(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _bool_pass(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _half_key(value: float) -> str:
    return f"{float(value):g}"


def _time_bucket(tte_ms: int) -> str:
    if tte_ms > SIX_HOURS_MS:
        return ">6h"
    if tte_ms > HOUR_MS:
        return "1h-6h"
    return "<1h"


def _format_br(value: float | None, decimals: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "n/d"
    number = float(value)
    sign = "-" if number < 0.0 else ""
    body = f"{abs(number):,.{decimals}f}"
    translated = body.translate(str.maketrans({",": ".", ".": ","}))
    return f"{sign}{translated}"


def _fmt_usd(value: float | None, decimals: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "US$ n/d"
    return f"US$ {_format_br(value, decimals)}"


def _fmt_hours(value: float | None, decimals: int = 1) -> str:
    if value is None or not math.isfinite(value):
        return "n/d h"
    return f"{_format_br(value, decimals)} h"


def _fmt_cents(value: float | None, decimals: int = 1) -> str:
    if value is None or not math.isfinite(value):
        return "n/dc"
    return f"{_format_br(float(value) * 100.0, decimals)}c"


def _format_decimal(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/d"
    number = float(value)
    for decimals in range(0, 9):
        if abs(round(number, decimals) - number) <= 1e-12:
            return _format_br(number, decimals)
    return _format_br(number, 9)


def _market_label(ativo: str, strike: float, expiry_ts_ms: int) -> str:
    try:
        day = datetime.fromtimestamp(expiry_ts_ms / 1000.0, tz=_ET)
        date_text = day.strftime("%d/%m")
    except (OSError, OverflowError, ValueError):
        date_text = "--/--"
    return f"{ativo} > {_format_decimal(strike)} · {date_text}"


def _clip(text: str, limit: int = TEXT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def without_hedge_result(result: MarketBaseResult) -> MarketBaseResult:
    """Return the exact per-market result a hedge=False run would produce."""
    pnl: dict[str, dict[str, dict[str, Any]]] = {}
    for latency_key, by_half in result.pnl.items():
        pnl[latency_key] = {}
        for half_key, row in by_half.items():
            clean_row = dict(row)
            clean_row["hedge_pnl"] = 0.0
            clean_row["hedge_fees"] = 0.0
            clean_row["hedge_trades"] = 0
            clean_row["pnl_net_hedged"] = clean_row.get("pnl_net", 0.0)
            pnl[latency_key][half_key] = clean_row
    buckets: dict[str, dict[str, tuple[Any, ...]]] = {}
    for latency_key, by_half in result.pnl_buckets.items():
        buckets[latency_key] = {}
        for half_key, items in by_half.items():
            buckets[latency_key][half_key] = tuple(
                replace(bucket, hedge_pnl=0.0) for bucket in items
            )
    return replace(result, pnl=pnl, pnl_buckets=buckets)


def _trade_fee_schedule(row: Mapping[str, Any]) -> FeeSchedule:
    rate = _number(row.get("fee_rate"), 0.0)
    exponent = _number(row.get("fee_exponent"), 1.0)
    if exponent <= 0:
        exponent = 1.0
    taker_only = row.get("fee_taker_only", True)
    if isinstance(taker_only, str):
        taker_only = taker_only.strip().lower() not in ("0", "false", "no", "")
    return FeeSchedule(rate=max(0.0, rate), exponent=exponent, taker_only=bool(taker_only))


def _taker_fee_per_share(fee: FeeSchedule, price: float) -> float:
    if not (0.0 < price < 1.0):
        return 0.0
    return taker_fee_usd(fee, 1.0, price)


def _parse_levels(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, (list, tuple)):
        return []
    levels: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        price = _as_float(item[0])
        size = _as_float(item[1])
        if price is None or size is None:
            continue
        if not (0.0 < price < 1.0) or size <= 0.0:
            continue
        levels.append((price, size))
    return levels


def _best_level(
    levels: Sequence[tuple[float, float]],
    fallback: float | None,
    *,
    is_bid: bool,
) -> tuple[float | None, float | None]:
    if levels:
        best_price = (
            max(price for price, _ in levels) if is_bid else min(price for price, _ in levels)
        )
        best_size = sum(size for price, size in levels if abs(price - best_price) <= 1e-12)
        return float(best_price), float(best_size)
    if fallback is not None and 0.0 < fallback < 1.0:
        return float(fallback), None
    return None, None


def _lower_worker_priority() -> None:
    try:
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
        elif hasattr(os, "nice"):
            current = os.nice(0)
            os.nice(min(19, int(current) + 5))
    except Exception:
        pass


def _windows_parent_watchdog(parent_pid: int) -> None:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x00100000, False, int(parent_pid))
    if not handle:
        os._exit(0)
    try:
        kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
    finally:
        try:
            kernel32.CloseHandle(handle)
        except Exception:
            pass
    os._exit(0)


def _parent_watchdog(parent_pid: int) -> None:
    try:
        if sys.platform == "win32":
            _windows_parent_watchdog(parent_pid)
            return
        while True:
            if os.getppid() != parent_pid:
                os._exit(0)
            time.sleep(1.0)
    except Exception:
        os._exit(0)


def _init_worker(parent_pid: int | None = None) -> None:
    _lower_worker_priority()
    if parent_pid is None:
        parent_pid = os.getppid()
    try:
        thread = threading.Thread(
            target=_parent_watchdog,
            args=(int(parent_pid),),
            name="oracle-money-parent-watchdog",
            daemon=True,
        )
        thread.start()
    except Exception:
        os._exit(0)


class LiveMoney:
    """Cheap live quote evaluator and opportunity episode counter."""

    def __init__(self, capital: float = 200.0, min_edge: float = 0.01) -> None:
        cap = _as_float(capital)
        edge = _as_float(min_edge)
        if cap is None or cap <= 0.0:
            raise ValueError("capital must be positive and finite")
        if edge is None or edge < 0.0:
            raise ValueError("min_edge must be non-negative and finite")
        self._capital = float(cap)
        self._min_edge = float(edge)
        self._markets: dict[str, dict[str, Any]] = {}
        self._last_fair: dict[str, dict[str, Any]] = {}
        self._last_book: dict[str, dict[str, Any]] = {}
        self._last_fair_ts: dict[str, int] = {}
        self._open_sides: dict[str, set[str]] = {}
        self._open_count = 0
        self._total = 0
        self._by_asset: dict[str, int] = {}
        self._by_action: dict[str, int] = {"buy_yes": 0, "buy_no": 0}
        self._openings: deque[int] = deque()
        self._edge_samples: deque[float] = deque(maxlen=MEDIAN_SAMPLE_MAX)
        self._backfill_done = False
        self._since_ms: int | None = None
        self._last_event_ts: int | None = None

    def set_capital(self, capital: float) -> None:
        cap = _as_float(capital)
        if cap is None or cap <= 0.0:
            raise ValueError("capital must be positive and finite")
        self._capital = float(cap)

    def set_markets(self, markets: Sequence[Mapping[str, Any]]) -> None:
        updated: dict[str, dict[str, Any]] = {}
        for row in markets:
            cid_raw = row.get("condition_id")
            if cid_raw is None:
                continue
            cid = str(cid_raw)
            asset = str(row.get("asset") or "").strip().lower()
            expiry = _as_int(row.get("expiry_ts_ms"))
            if expiry is None:
                continue
            question_raw = row.get("question")
            question = "" if question_raw is None else str(question_raw)
            slug_raw = row.get("slug")
            slug = "" if slug_raw is None else str(slug_raw)
            strike = _number(row.get("strike"), 0.0)
            min_size = _number(row.get("min_order_size"), 0.0)
            ativo = asset.upper() if asset else "?"
            updated[cid] = {
                "condition_id": cid,
                "asset": asset,
                "ativo": ativo,
                "mercado": _market_label(ativo, float(strike), int(expiry)),
                "pergunta": question,
                "slug": slug,
                "strike": float(strike),
                "expiry_ts_ms": int(expiry),
                "min_order_size": float(min_size),
                "fee": _trade_fee_schedule(row),
            }
        self._markets = updated
        if self._last_event_ts is not None:
            self._prune_expired_open(int(self._last_event_ts))

    def on_fair(self, row: Mapping[str, Any]) -> None:
        cid_raw = row.get("condition_id")
        if cid_raw is None:
            cid_raw = row.get("market_id")
        if cid_raw is None:
            return
        cid = str(cid_raw)
        ts_ms = _as_int(row.get("ts_ms"))
        if ts_ms is None:
            return
        p_fair = _as_float(row.get("p_fair"))
        pm_bid = _as_float(row.get("pm_bid"))
        pm_ask = _as_float(row.get("pm_ask"))
        spot = _as_float(row.get("spot"))
        self._last_fair[cid] = {
            "ts_ms": ts_ms,
            "p_fair": p_fair,
            "pm_bid": pm_bid,
            "pm_ask": pm_ask,
            "spot": spot,
        }
        if self._since_ms is None or ts_ms < self._since_ms:
            self._since_ms = ts_ms
        if self._last_event_ts is None or ts_ms > self._last_event_ts:
            self._last_event_ts = ts_ms
        self._prune_expired_open(ts_ms)
        cutoff = ts_ms - LAST_HOUR_MS
        while self._openings and self._openings[0] < cutoff:
            self._openings.popleft()
        previous_ts = self._last_fair_ts.get(cid)
        if previous_ts is not None and ts_ms - previous_ts > OPPORTUNITY_GAP_MS:
            self._close_market_episodes(cid)
        self._last_fair_ts[cid] = ts_ms
        info = self._markets.get(cid)
        if info is None:
            return
        if ts_ms >= info["expiry_ts_ms"]:
            self._close_market_episodes(cid)
            return
        if p_fair is None or pm_bid is None or pm_ask is None:
            return
        fee = info["fee"]
        asset = info["ativo"]
        edges: dict[str, float] = {}
        if 0.0 < pm_ask < 1.0:
            edge_yes = p_fair - pm_ask - _taker_fee_per_share(fee, pm_ask)
            if math.isfinite(edge_yes):
                edges["buy_yes"] = edge_yes
        if 0.0 < pm_bid < 1.0:
            price_no = 1.0 - pm_bid
            if 0.0 < price_no < 1.0:
                edge_no = (1.0 - p_fair) - price_no - _taker_fee_per_share(fee, price_no)
                if math.isfinite(edge_no):
                    edges["buy_no"] = edge_no
        for side, edge in edges.items():
            open_sides = self._open_sides.get(cid)
            is_open = open_sides is not None and side in open_sides
            if not is_open:
                if edge > self._min_edge:
                    self._open_sides.setdefault(cid, set()).add(side)
                    self._open_count += 1
                    self._total += 1
                    self._by_asset[asset] = self._by_asset.get(asset, 0) + 1
                    self._by_action[side] = self._by_action.get(side, 0) + 1
                    self._openings.append(ts_ms)
                    self._edge_samples.append(edge)
            elif edge < 0.0:
                self._close_episode(cid, side)

    def on_book(self, condition_id: str, book: Mapping[str, Any]) -> None:
        cid = str(condition_id)
        ts_ms = _as_int(book.get("ts_ms"))
        if ts_ms is None:
            return
        bids = _parse_levels(book.get("bids"))
        asks = _parse_levels(book.get("asks"))
        bid_field = _as_float(book.get("best_bid"))
        ask_field = _as_float(book.get("best_ask"))
        best_bid, bid_size = _best_level(bids, bid_field, is_bid=True)
        best_ask, ask_size = _best_level(asks, ask_field, is_bid=False)
        self._last_book[cid] = {
            "ts_ms": ts_ms,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "bid_size": bid_size,
            "ask_size": ask_size,
        }

    def mark_backfill_done(self) -> None:
        self._backfill_done = True

    def _close_episode(self, condition_id: str, side: str) -> None:
        sides = self._open_sides.get(condition_id)
        if sides is None or side not in sides:
            return
        sides.discard(side)
        if not sides:
            self._open_sides.pop(condition_id, None)
        self._open_count = max(0, self._open_count - 1)

    def _close_market_episodes(self, condition_id: str) -> None:
        sides = self._open_sides.pop(condition_id, None)
        if sides:
            self._open_count = max(0, self._open_count - len(sides))

    def _prune_expired_open(self, ts_ms: int) -> None:
        expired: list[str] = []
        for cid in self._open_sides:
            info = self._markets.get(cid)
            if info is not None and int(info["expiry_ts_ms"]) <= ts_ms:
                expired.append(cid)
        for cid in expired:
            self._close_market_episodes(cid)

    def _count_open_episodes(self, now_ms: int) -> int:
        count = 0
        for cid, sides in self._open_sides.items():
            if not sides:
                continue
            info = self._markets.get(cid)
            if info is None:
                continue
            if int(info["expiry_ts_ms"]) <= now_ms:
                continue
            last_ts = self._last_fair_ts.get(cid)
            if last_ts is None or now_ms - last_ts > OPPORTUNITY_GAP_MS:
                continue
            count += len(sides)
        return count

    def _evaluate_row(self, cid: str, info: Mapping[str, Any], now_ms: int) -> dict[str, Any]:
        expiry = int(info["expiry_ts_ms"])
        tte = expiry - now_ms
        row: dict[str, Any] = {
            "market_id": cid,
            "mercado": str(info["mercado"]),
            "pergunta": str(info["pergunta"]),
            "slug": str(info["slug"]),
            "ativo": str(info["ativo"]),
            "strike": float(info["strike"]),
            "vencimento_ms": expiry,
            "horizonte": _time_bucket(tte),
            "acao": None,
            "acionavel": False,
            "p_fair": None,
            "preco_pm": None,
            "preco_justo": None,
            "edge_bruto": None,
            "taxa": None,
            "edge_liquido": None,
            "edge_liquido_pct": None,
            "liquidez_topo": None,
            "tamanho": None,
            "custo_usd": None,
            "ganho_esperado_usd": None,
            "pm_bid": None,
            "pm_ask": None,
            "spot": None,
            "idade_fair_ms": None,
            "idade_book_ms": None,
        }
        fair = self._last_fair.get(cid)
        book = self._last_book.get(cid)
        if fair is not None:
            row["p_fair"] = fair["p_fair"]
            row["spot"] = fair["spot"]
            fair_ts = int(fair["ts_ms"])
            row["idade_fair_ms"] = now_ms - fair_ts
            row["pm_bid"] = fair["pm_bid"]
            row["pm_ask"] = fair["pm_ask"]
        if book is not None:
            book_ts = int(book["ts_ms"])
            row["idade_book_ms"] = now_ms - book_ts
            if book["best_bid"] is not None:
                row["pm_bid"] = book["best_bid"]
            if book["best_ask"] is not None:
                row["pm_ask"] = book["best_ask"]
        if fair is None or book is None:
            return row
        age_fair = now_ms - int(fair["ts_ms"])
        age_book = now_ms - int(book["ts_ms"])
        fair_fresh = (
            0 <= age_fair <= FAIR_MAX_AGE_MS
            and fair["p_fair"] is not None
            and 0.0 <= float(fair["p_fair"]) <= 1.0
        )
        book_fresh = 0 <= age_book <= BOOK_MAX_AGE_MS
        if not fair_fresh or not book_fresh:
            return row
        p_fair = float(fair["p_fair"])
        fee = info["fee"]
        sides: list[dict[str, Any]] = []
        best_ask = book["best_ask"]
        ask_size = book["ask_size"]
        if best_ask is not None and ask_size is not None and 0.0 < float(best_ask) < 1.0:
            price_pm = float(best_ask)
            price_fair = p_fair
            fee_share = _taker_fee_per_share(fee, price_pm)
            edge_bruto = price_fair - price_pm
            edge_liq = edge_bruto - fee_share
            sides.append(
                {
                    "side": "BUY YES",
                    "price_pm": price_pm,
                    "price_fair": price_fair,
                    "edge_bruto": edge_bruto,
                    "fee": fee_share,
                    "edge_liquido": edge_liq,
                    "liquidez": float(ask_size),
                }
            )
        best_bid = book["best_bid"]
        bid_size = book["bid_size"]
        if best_bid is not None and bid_size is not None and 0.0 < float(best_bid) < 1.0:
            price_pm = 1.0 - float(best_bid)
            price_fair = 1.0 - p_fair
            fee_share = _taker_fee_per_share(fee, price_pm)
            edge_bruto = price_fair - price_pm
            edge_liq = edge_bruto - fee_share
            sides.append(
                {
                    "side": "BUY NO",
                    "price_pm": price_pm,
                    "price_fair": price_fair,
                    "edge_bruto": edge_bruto,
                    "fee": fee_share,
                    "edge_liquido": edge_liq,
                    "liquidez": float(bid_size),
                }
            )
        if not sides:
            return row
        chosen = max(
            sides,
            key=lambda item: (float(item["edge_liquido"]), 1 if item["side"] == "BUY YES" else 0),
        )
        price_pm = float(chosen["price_pm"])
        liquidity = float(chosen["liquidez"])
        cap_shares = self._capital / price_pm
        if not math.isfinite(cap_shares):
            cap_shares = liquidity
        size = round_shares(min(liquidity, cap_shares))
        edge_liq = float(chosen["edge_liquido"])
        edge_pct = (edge_liq / price_pm * 100.0) if price_pm > 0.0 else None
        row.update(
            {
                "acao": chosen["side"],
                "preco_pm": price_pm,
                "preco_justo": float(chosen["price_fair"]),
                "edge_bruto": float(chosen["edge_bruto"]),
                "taxa": float(chosen["fee"]),
                "edge_liquido": edge_liq,
                "edge_liquido_pct": edge_pct,
                "liquidez_topo": liquidity,
                "tamanho": size,
                "custo_usd": price_pm * size,
                "ganho_esperado_usd": edge_liq * size,
            }
        )
        actionable = (
            edge_liq >= self._min_edge
            and size >= float(info["min_order_size"])
            and MIN_EDGE_PRICE <= p_fair <= 1.0 - MIN_EDGE_PRICE
            and tte > MIN_TIME_TO_EXPIRY_MS
        )
        row["acionavel"] = bool(actionable)
        return row

    def _definition(self) -> str:
        edge = _format_decimal(self._min_edge)
        return (
            f"Oportunidade acionável: comprar o lado mais barato cruzando o spread, pagar "
            f"a taxa de taker e ainda sobrar pelo menos {edge} por ação, com tamanho "
            "mínimo e mais de 120 s para o vencimento."
        )

    def payload(self, now_ms: int) -> dict[str, Any]:
        now = int(now_ms)
        live_markets = [
            (cid, info) for cid, info in self._markets.items() if int(info["expiry_ts_ms"]) > now
        ]
        live_markets.sort(
            key=lambda item: (
                int(item[1]["expiry_ts_ms"]),
                str(item[1]["ativo"]),
                float(item[1]["strike"]),
                item[0],
            )
        )
        rows = [self._evaluate_row(cid, info, now) for cid, info in live_markets]
        lookback = now - LAST_HOUR_MS
        last_hour = sum(1 for ts in self._openings if lookback <= ts <= now)
        median_edge = float(statistics.median(self._edge_samples)) if self._edge_samples else None
        payload = {
            "capital": float(self._capital),
            "min_edge": float(self._min_edge),
            "definition": self._definition(),
            "rows": rows,
            "opportunities": {
                "backfill_done": bool(self._backfill_done),
                "since_ms": self._since_ms,
                "total": int(self._total),
                "last_hour": int(last_hour),
                "open": int(self._count_open_episodes(now)),
                "median_edge_net": median_edge,
                "by_asset": {key: int(self._by_asset[key]) for key in sorted(self._by_asset)},
                "by_action": {
                    "buy_yes": int(self._by_action.get("buy_yes", 0)),
                    "buy_no": int(self._by_action.get("buy_no", 0)),
                },
            },
        }
        return _clean(payload)


def _criteria_threshold(
    key: str,
    raw: Any,
    report: OracleReport,
    config: OracleReportConfig,
    observed_days: int,
) -> float | int | None:
    numeric = _num_or_none(raw)
    if numeric is not None:
        return numeric
    if key == "positive_days":
        params = report.parameters or {}
        if observed_days <= 3:
            return _num_or_none(params.get("min_positive_days_of_three"))
        return _num_or_none(params.get("min_positive_days_fraction"))
    return None


def _hedged_totals_by_key(
    hedged_results: Sequence[MarketBaseResult],
    config: OracleReportConfig,
) -> dict[tuple[int, str], dict[str, Any]]:
    totals: dict[tuple[int, str], dict[str, Any]] = {}
    for latency_raw in config.latencies:
        latency = int(latency_raw)
        latency_key = str(latency)
        for half_spread in config.half_spreads:
            half_key = _half_key(float(half_spread))
            rows: list[Mapping[str, Any]] = []
            for result in hedged_results:
                by_latency = result.pnl.get(latency_key)
                if not isinstance(by_latency, Mapping):
                    continue
                row = by_latency.get(half_key)
                if row is not None:
                    rows.append(row)
            totals[(latency, half_key)] = aggregate_scenario_rows(rows)
    return totals


def _horizon_value(mapping: Any, horizon: int) -> float:
    if isinstance(mapping, Mapping):
        if str(horizon) in mapping:
            return _number(mapping.get(str(horizon)), 0.0)
        if horizon in mapping:
            return _number(mapping.get(horizon), 0.0)
    return 0.0


def _derive_scenarios(
    report: OracleReport,
    config: OracleReportConfig,
    hedged_results: Sequence[MarketBaseResult] = (),
) -> dict[str, Any]:
    report_pnl = report.pnl or {}
    scenario_rows = list(report_pnl.get("scenarios", []))
    best = report_pnl.get("best", {})
    rows_by_key: dict[tuple[int, str], Mapping[str, Any]] = {}
    for row in scenario_rows:
        latency = _as_int(row.get("latency_ms"))
        if latency is None:
            continue
        half = _number(row.get("half_spread"), 0.0)
        rows_by_key[(latency, _half_key(half))] = row
    hedged_totals = _hedged_totals_by_key(hedged_results, config)
    criteria = report.criteria or {}
    scenarios: dict[str, Any] = {}
    for latency_raw in config.latencies:
        latency = int(latency_raw)
        latency_key = str(latency)
        best_entry = best.get(latency_key)
        if best_entry is None:
            continue
        chosen_h = _number(best_entry.get("half_spread"), 0.0)
        chosen_key = _half_key(chosen_h)
        row = rows_by_key.get((latency, chosen_key))
        if row is None:
            row = {}
        candidates = []
        for other in scenario_rows:
            if _as_int(other.get("latency_ms")) != latency:
                continue
            other_h = _number(other.get("half_spread"), 0.0)
            other_key = _half_key(other_h)
            hedged_total = hedged_totals.get((latency, other_key), {})
            candidates.append(
                {
                    "half_spread": other_h,
                    "net_usd": _number(other.get("pnl_net"), 0.0),
                    "net_hedged_usd": _number(hedged_total.get("pnl_net_hedged"), 0.0),
                }
            )
        gross = _number(row.get("spread_captured_usd"), 0.0)
        adverse_map = row.get("adverse_selection_usd", {})
        adverse_by_horizon = {
            str(horizon): _horizon_value(adverse_map, horizon) for horizon in ADVERSE_HORIZONS
        }
        adverse = adverse_by_horizon["30000"]
        maker_fees = _number(row.get("maker_fees_usd"), 0.0)
        fees = 0.0 if maker_fees == 0.0 else -maker_fees
        reward = _number(row.get("reward_usd"), 0.0)
        net_usd = _number(row.get("pnl_net"), 0.0)
        marked_usd = _number(row.get("pnl_marked"), net_usd)
        liquidation_usd = net_usd - marked_usd
        chosen_hedged = hedged_totals.get((latency, chosen_key), {})
        net_hedged = _number(chosen_hedged.get("pnl_net_hedged"), 0.0)
        hedge_usd = net_hedged - net_usd
        other = marked_usd - (gross + adverse + fees + reward)
        open_inventory_markets = 0
        inventory_end_shares = 0.0
        for result in hedged_results:
            by_latency = result.pnl.get(latency_key)
            if not isinstance(by_latency, Mapping):
                continue
            result_row = by_latency.get(chosen_key)
            if not isinstance(result_row, Mapping):
                continue
            inventory = _number(result_row.get("inventory_end"), 0.0)
            resolved = bool(result_row.get("resolved"))
            if not resolved and abs(inventory) > 1e-9:
                open_inventory_markets += 1
                inventory_end_shares += abs(inventory)
        crit = criteria.get(latency_key, {}) if isinstance(criteria, Mapping) else {}
        pmf = crit.get("positive_markets_fraction", {}) if isinstance(crit, Mapping) else {}
        markout_crit = crit.get("markout_30s_per_share", {}) if isinstance(crit, Mapping) else {}
        markout_per_share = _num_or_none(
            markout_crit.get("value") if isinstance(markout_crit, Mapping) else None
        )
        scenarios[latency_key] = {
            "latency_ms": latency,
            "half_spread": chosen_h,
            "candidates": candidates,
            "gross_edge_usd": gross,
            "adverse_selection_usd": adverse,
            "adverse_selection_by_horizon": adverse_by_horizon,
            "fees_usd": fees,
            "reward_usd": reward,
            "other_usd": other,
            "marked_usd": marked_usd,
            "liquidation_usd": liquidation_usd,
            "net_usd": net_usd,
            "hedge_usd": hedge_usd,
            "net_hedged_usd": net_hedged,
            "open_inventory_markets": int(open_inventory_markets),
            "inventory_end_shares": float(inventory_end_shares),
            "fills": int(_number(row.get("fills_count"), 0.0)),
            "volume_usd": _number(row.get("volume_usd"), 0.0),
            "markets_total": int(_number(pmf.get("markets_total"), 0.0))
            if isinstance(pmf, Mapping)
            else 0,
            "markets_quoted": int(_number(pmf.get("quoted_markets"), 0.0))
            if isinstance(pmf, Mapping)
            else 0,
            "markets_filled": int(_number(pmf.get("filled_markets"), 0.0))
            if isinstance(pmf, Mapping)
            else 0,
            "markets_positive": int(_number(pmf.get("positive_markets"), 0.0))
            if isinstance(pmf, Mapping)
            else 0,
            "markout_30s_per_share": markout_per_share,
        }
    return scenarios


def _derive_verdict(report: OracleReport, config: OracleReportConfig) -> dict[str, Any]:
    official = str(report.verdict)
    provisional = report.provisional_verdict
    is_provisional = official == "insufficient_data"
    effective = provisional if is_provisional and provisional is not None else official
    light = LIGHT_MAP.get(str(effective), "unknown")
    criteria = report.criteria or {}
    c100 = criteria.get("100", {}) if isinstance(criteria, Mapping) else {}
    c15 = criteria.get("15", {}) if isinstance(criteria, Mapping) else {}
    observed_days = 0
    if isinstance(c100, Mapping):
        days = c100.get("positive_days", {})
        if isinstance(days, Mapping):
            observed_days = int(_number(days.get("observed_days"), 0.0))
    items: list[dict[str, Any]] = []
    for key in CRITERIA_ORDER:
        left = c100.get(key, {}) if isinstance(c100, Mapping) else {}
        right = c15.get(key, {}) if isinstance(c15, Mapping) else {}
        if not isinstance(left, Mapping):
            left = {}
        if not isinstance(right, Mapping):
            right = {}
        threshold = _criteria_threshold(key, left.get("threshold"), report, config, observed_days)
        items.append(
            {
                "key": key,
                "label": CRITERIA_LABELS.get(key, key),
                "value": _num_or_none(left.get("value")),
                "threshold": threshold,
                "pass_100": _bool_or_none(left.get("pass")),
                "pass_15": _bool_or_none(right.get("pass")),
            }
        )
    return {
        "light": light,
        "official": official,
        "provisional": provisional if isinstance(provisional, str) else None,
        "is_provisional": bool(is_provisional),
        "reasons": [str(item) for item in report.reasons],
        "criteria": items,
    }


def _derive_pnl_rows(
    report: OracleReport,
    base_results: Sequence[MarketBaseResult],
    config: OracleReportConfig,
    bucket_ms: int,
) -> dict[str, Any]:
    report_pnl = report.pnl or {}
    best = report_pnl.get("best", {})
    latencies = [int(value) for value in config.latencies]
    increments: dict[int, dict[tuple[int, str, str], dict[str, Any]]] = {}
    all_ts: set[int] = set()
    all_assets: set[str] = set()
    all_faixas: set[str] = set()
    for latency in latencies:
        latency_key = str(latency)
        best_entry = best.get(latency_key)
        if best_entry is None:
            increments[latency] = {}
            continue
        half_key = _half_key(_number(best_entry.get("half_spread"), 0.0))
        bucket_map: dict[tuple[int, str, str], dict[str, Any]] = {}
        for result in base_results:
            buckets = result.pnl_buckets.get(latency_key, {}).get(half_key, ())
            asset = str(result.asset).upper()
            expiry = int(result.expiry_ts_ms)
            for bucket in buckets:
                ts_ms = int(bucket.ts_ms)
                faixa = _time_bucket(expiry - ts_ms)
                key = (ts_ms, asset, faixa)
                all_ts.add(ts_ms)
                all_assets.add(asset)
                all_faixas.add(faixa)
                rec = bucket_map.get(key)
                if rec is None:
                    rec = {
                        "pnl": 0.0,
                        "hedge": 0.0,
                        "spread": 0.0,
                        "markout30": 0.0,
                        "fills": 0,
                        "volume": 0.0,
                        "liquidacao": 0.0,
                    }
                    bucket_map[key] = rec
                rec["pnl"] += _number(bucket.pnl, 0.0)
                rec["hedge"] += _number(bucket.hedge_pnl, 0.0)
                rec["spread"] += _number(bucket.spread_captured, 0.0)
                rec["markout30"] += _number(bucket.markout.get(30000), 0.0)
                rec["fills"] += int(bucket.fills)
                rec["volume"] += _number(bucket.volume_usd, 0.0)
                rec["liquidacao"] += _number(bucket.liquidation_adjustment, 0.0)
        increments[latency] = bucket_map
    columns: dict[str, list[Any]] = {name: [] for name in PNL_COLUMNS}
    sorted_ts = sorted(all_ts)
    sorted_pairs = [(asset, faixa) for asset in sorted(all_assets) for faixa in sorted(all_faixas)]
    running: dict[tuple[int, str, str], tuple[float, float, float, float]] = {}
    for latency in latencies:
        bucket_map = increments.get(latency, {})
        for ts_ms in sorted_ts:
            for asset, faixa in sorted_pairs:
                rec = bucket_map.get((ts_ms, asset, faixa))
                if rec is None:
                    pnl = 0.0
                    hedge = 0.0
                    spread = 0.0
                    markout30 = 0.0
                    fills = 0
                    volume = 0.0
                    liquidacao = 0.0
                else:
                    pnl = _number(rec["pnl"], 0.0)
                    hedge = _number(rec["hedge"], 0.0)
                    spread = _number(rec["spread"], 0.0)
                    markout30 = _number(rec["markout30"], 0.0)
                    fills = int(rec["fills"])
                    volume = _number(rec["volume"], 0.0)
                    liquidacao = _number(rec["liquidacao"], 0.0)
                pnl_marked = pnl - liquidacao
                run_key = (latency, asset, faixa)
                prev_pnl, prev_hedged, prev_marked, prev_marked_hedged = running.get(
                    run_key,
                    (0.0, 0.0, 0.0, 0.0),
                )
                accum_pnl = prev_pnl + pnl
                accum_hedged = prev_hedged + pnl + hedge
                accum_marked = prev_marked + pnl_marked
                accum_marked_hedged = prev_marked_hedged + pnl_marked + hedge
                running[run_key] = (
                    accum_pnl,
                    accum_hedged,
                    accum_marked,
                    accum_marked_hedged,
                )
                columns["ts"].append(int(ts_ms))
                columns["ativo"].append(asset)
                columns["faixa"].append(faixa)
                columns["latencia_ms"].append(int(latency))
                columns["pnl_usd"].append(pnl)
                columns["pnl_hedge_usd"].append(hedge)
                columns["pnl_acum_usd"].append(accum_pnl)
                columns["pnl_acum_hedge_usd"].append(accum_hedged)
                columns["ganho_bruto_usd"].append(spread)
                columns["selecao_adversa_usd"].append(markout30 - spread)
                columns["markout_30s_usd"].append(markout30)
                columns["fills"].append(fills)
                columns["volume_usd"].append(volume)
                columns["liquidacao_usd"].append(liquidacao)
                columns["pnl_marcado_usd"].append(pnl_marked)
                columns["pnl_marcado_acum_usd"].append(accum_marked)
                columns["pnl_marcado_acum_hedge_usd"].append(accum_marked_hedged)
    return {"bucket_ms": int(bucket_ms), "columns": columns}


def _failed_criteria_labels(verdict: Mapping[str, Any], latency: str) -> list[str]:
    pass_key = "pass_100" if latency == "100" else "pass_15"
    labels: list[str] = []
    for item in verdict.get("criteria", []):
        if item.get(pass_key) is False:
            labels.append(CRITERIA_SHORT.get(str(item.get("key")), str(item.get("key"))))
    return labels


def _diagnosis_best(
    pnl_rows: Mapping[str, Any],
    default_latency: str,
) -> dict[str, Any]:
    columns = pnl_rows.get("columns", {})
    ts_list = columns.get("ts", [])
    marked_values = columns.get("pnl_marcado_usd")
    liquidation_values = columns.get("liquidacao_usd", [])
    totals: dict[tuple[str, str], float] = {}
    pair_fills: dict[tuple[str, str], int] = {}
    for index in range(len(ts_list)):
        if str(columns.get("latencia_ms", [])[index]) != default_latency:
            continue
        pair = (str(columns["ativo"][index]), str(columns["faixa"][index]))
        if isinstance(marked_values, list) and index < len(marked_values):
            value = _number(marked_values[index], 0.0)
        else:
            liquidacao = (
                _number(liquidation_values[index], 0.0) if index < len(liquidation_values) else 0.0
            )
            value = _number(columns["pnl_usd"][index], 0.0) - liquidacao
        totals[pair] = totals.get(pair, 0.0) + value
        pair_fills[pair] = pair_fills.get(pair, 0) + int(_number(columns["fills"][index], 0.0))
    filled_totals = {pair: value for pair, value in totals.items() if pair_fills.get(pair, 0) > 0}
    if not filled_totals:
        return {
            "key": "best",
            "title": "Melhor e pior combinação",
            "text": "Ainda não há fills simulados para comparar combinações ativo e faixa.",
            "tone": "neutral",
        }
    best_pair, best_value = max(filled_totals.items(), key=lambda item: item[1])
    worst_pair, worst_value = min(filled_totals.items(), key=lambda item: item[1])
    if best_value > 0.0:
        if best_pair == worst_pair:
            text = (
                "No resultado marcado a preço justo, a melhor combinação é "
                f"{best_pair[0]} {best_pair[1]} com {_fmt_usd(best_value)}."
            )
        else:
            text = (
                "No resultado marcado a preço justo, a melhor combinação é "
                f"{best_pair[0]} {best_pair[1]} com {_fmt_usd(best_value)}, a pior é "
                f"{worst_pair[0]} {worst_pair[1]} com {_fmt_usd(worst_value)}."
            )
        tone = "good"
    else:
        if best_pair == worst_pair:
            text = (
                "Nenhuma combinação está positiva no resultado marcado a preço justo. "
                f"A única com fills é {best_pair[0]} {best_pair[1]} com {_fmt_usd(best_value)}."
            )
        else:
            text = (
                "Nenhuma combinação está positiva no resultado marcado a preço justo. "
                f"A que menos perde é {best_pair[0]} {best_pair[1]} com "
                f"{_fmt_usd(best_value)}, a que mais sangra é {worst_pair[0]} "
                f"{worst_pair[1]} com {_fmt_usd(worst_value)}."
            )
        tone = "bad"
    return {
        "key": "best",
        "title": "Melhor e pior combinação",
        "text": _clip(text),
        "tone": tone,
    }


def _diagnosis_leak(
    report: OracleReport,
    scenarios: Mapping[str, Any],
    default_latency: str,
) -> dict[str, Any]:
    scenario = scenarios.get(default_latency)
    if not isinstance(scenario, Mapping):
        return {
            "key": "leak",
            "title": "Maior vazamento",
            "text": "Sem cenário calculado para medir vazamentos.",
            "tone": "neutral",
        }
    gross = _number(scenario.get("gross_edge_usd"), 0.0)
    adverse = _number(scenario.get("adverse_selection_usd"), 0.0)
    fees = _number(scenario.get("fees_usd"), 0.0)
    other = _number(scenario.get("other_usd"), 0.0)
    net_usd = _number(scenario.get("net_usd"), 0.0)
    marked = _number(scenario.get("marked_usd"), net_usd)
    liquidation = _number(scenario.get("liquidation_usd"), net_usd - marked)
    open_inventory_markets = int(_number(scenario.get("open_inventory_markets"), 0.0))
    if marked > 0.0 and net_usd < 0.0 and liquidation < 0.0:
        if open_inventory_markets > 0:
            count_word = "mercado" if open_inventory_markets == 1 else "mercados"
            open_text = f"em {open_inventory_markets} {count_word}"
        else:
            open_text = "nas posições abertas"
        text = (
            f"Marcado a preço justo o resultado é {_fmt_usd(marked)}. Zerar agora as "
            f"posições abertas {open_text} custaria {_fmt_usd(abs(liquidation))}, e é "
            f"isso que leva o líquido a {_fmt_usd(net_usd)}."
        )
        return {
            "key": "leak",
            "title": "Maior vazamento",
            "text": _clip(text),
            "tone": "bad",
        }
    candidates: list[tuple[float, str, str]] = []
    if other < -1e-12:
        text = (
            f"Inventário: a posição perdeu {_fmt_usd(abs(other))} depois do fill, na "
            "variação do preço justo e na marcação final."
        )
        candidates.append((abs(other), "bad", text))
    if liquidation < -1e-12:
        if open_inventory_markets > 0:
            count_word = "mercado" if open_inventory_markets == 1 else "mercados"
            open_text = f"em {open_inventory_markets} {count_word}"
        else:
            open_text = "nas posições abertas"
        text = f"Custo de zerar o inventário aberto {open_text}: {_fmt_usd(abs(liquidation))}."
        candidates.append((abs(liquidation), "bad", text))
    if adverse < -1e-12:
        text = f"Seleção adversa de 30 s: {_fmt_usd(adverse)} (ganho bruto {_fmt_usd(gross)})."
        candidates.append((abs(adverse), "bad", text))
    if fees < -1e-12:
        text = f"Taxas de maker custam {_fmt_usd(abs(fees))} em 100 ms."
        candidates.append((abs(fees), "warn", text))
    other_scenario = scenarios.get("15")
    if isinstance(other_scenario, Mapping) and default_latency == "100":
        net_15 = _number(other_scenario.get("net_usd"), 0.0)
        diff = net_15 - net_usd
        if abs(diff) > 1e-12:
            if diff > 0.0:
                text = f"Latência: 100 ms rende {_fmt_usd(diff)} menos que 15 ms, sem hedge."
            else:
                text = f"Latência: 15 ms rende {_fmt_usd(abs(diff))} menos que 100 ms, sem hedge."
            candidates.append((abs(diff), "warn", text))
    if candidates:
        _, tone, text = max(candidates, key=lambda item: item[0])
        return {
            "key": "leak",
            "title": "Maior vazamento",
            "text": _clip(text),
            "tone": tone,
        }
    quoted = int(_number(scenario.get("markets_quoted"), 0.0))
    filled = int(_number(scenario.get("markets_filled"), 0.0))
    fills = int(_number(scenario.get("fills"), 0.0))
    if quoted <= 0:
        return {
            "key": "leak",
            "title": "Maior vazamento",
            "text": "Sem mercados cotados para medir vazamento em 100 ms.",
            "tone": "neutral",
        }
    unfilled_fraction = (quoted - filled) / quoted
    if unfilled_fraction >= 0.5:
        if filled == 0 or fills == 0:
            text = f"Poucos fills: nenhum dos {quoted} mercados cotados teve fill em 100 ms."
        else:
            percent = _format_br(unfilled_fraction * 100.0, 0)
            text = (
                f"Poucos fills: só {filled} de {quoted} mercados cotados tiveram fill "
                f"em 100 ms ({percent}% sem fill)."
            )
        return {
            "key": "leak",
            "title": "Maior vazamento",
            "text": _clip(text),
            "tone": "warn",
        }
    diagnostic = report.iv_diagnostic or {}
    by_bucket = diagnostic.get("by_bucket", {}) if isinstance(diagnostic, Mapping) else {}
    ratios: list[tuple[str, float]] = []
    if isinstance(by_bucket, Mapping):
        for label in SHORT_IV_BUCKETS:
            bucket = by_bucket.get(label, {})
            if not isinstance(bucket, Mapping):
                continue
            ratio = _num_or_none(bucket.get("ratio_median"))
            if ratio is not None and ratio > IV_RATIO_ALERT:
                ratios.append((label, ratio))
    if ratios:
        label, ratio = max(ratios, key=lambda item: item[1])
        text = (
            "Vol da PM subestimada perto do vencimento: razão PM/modelo "
            f"{_format_br(ratio, 2)} na faixa {label}."
        )
        return {
            "key": "leak",
            "title": "Maior vazamento",
            "text": _clip(text),
            "tone": "warn",
        }
    text = (
        f"Sem vazamento dominante em 100 ms: ganho bruto {_fmt_usd(gross)}, "
        f"seleção adversa {_fmt_usd(adverse)}, taxas {_fmt_usd(fees)} e "
        f"inventário {_fmt_usd(other)}."
    )
    return {
        "key": "leak",
        "title": "Maior vazamento",
        "text": _clip(text),
        "tone": "good" if net_usd > 0.0 else "neutral",
    }


def _hedge_worsening_sentence(scenario: Mapping[str, Any] | None) -> str | None:
    if not isinstance(scenario, Mapping):
        return None
    hedge = _number(scenario.get("hedge_usd"), 0.0)
    net_usd = _number(scenario.get("net_usd"), 0.0)
    if hedge < 0.0 and abs(hedge) > abs(net_usd):
        return f"O hedge simulado custa {_fmt_usd(abs(hedge))}, hoje piora o resultado."
    return None


def _diagnosis_action(
    report: OracleReport,
    verdict: Mapping[str, Any],
    config: OracleReportConfig,
) -> dict[str, Any]:
    official = str(verdict.get("official", "insufficient_data"))
    provisional = verdict.get("provisional")
    is_provisional = bool(verdict.get("is_provisional"))
    effective = (
        str(provisional)
        if is_provisional and isinstance(provisional, str) and provisional
        else official
    )
    observed_hours = _number(report.observed_hours, 0.0)
    required_hours = float(config.min_observed_hours)
    remaining = max(0.0, required_hours - observed_hours)
    failed = _failed_criteria_labels(verdict, "100") or _failed_criteria_labels(verdict, "15")
    failed_text = ", ".join(failed[:3]) if failed else "critérios do veredito não atendidos"
    capital_text = _format_decimal(float(report.capital))
    hours_text = _fmt_hours(remaining)
    if effective == "go":
        if is_provisional:
            text = (
                f"Ainda não há veredito oficial. Faltam {hours_text} e o provisório é "
                f"favorável: teste pequeno com dinheiro real (US$ {capital_text}, "
                "3 mercados, post-only)."
            )
            tone = "warn"
        else:
            text = (
                f"Vale testar com dinheiro real em escala pequena (US$ {capital_text}, "
                "3 mercados, post-only)."
            )
            tone = "good"
    elif effective == "go_conditional_aws":
        if is_provisional:
            text = (
                f"Ainda não há veredito oficial. Faltam {hours_text} e o provisório só "
                "passa com 15 ms: usar AWS eu-west-1 com PrivateLink."
            )
        else:
            text = (
                "Só vale em AWS eu-west-1 com PrivateLink. Rodar teste pequeno com dinheiro real."
            )
        tone = "warn"
    elif effective == "no_go":
        if is_provisional:
            text = (
                "Ainda não vale testar dinheiro real. "
                f"Faltam {hours_text} para o veredito oficial e hoje falham: {failed_text}."
            )
        else:
            text = f"Ainda não vale testar dinheiro real. Hoje falham: {failed_text}."
        tone = "bad"
    else:
        text = "Ainda não há dados suficientes para recomendar ação."
        tone = "neutral"
    return {
        "key": "action",
        "title": "Próxima ação",
        "text": _clip(text),
        "tone": tone,
    }


def _build_diagnosis(
    report: OracleReport,
    scenarios: Mapping[str, Any],
    pnl_rows: Mapping[str, Any],
    verdict: Mapping[str, Any],
    config: OracleReportConfig,
) -> tuple[list[dict[str, Any]], str | None]:
    leak = _diagnosis_leak(report, scenarios, "100")
    extra_note: str | None = None
    hedge_sentence = _hedge_worsening_sentence(scenarios.get("100"))
    if hedge_sentence is not None:
        combined = f"{leak['text']} {hedge_sentence}"
        if len(combined) <= TEXT_LIMIT:
            leak["text"] = combined
        else:
            extra_note = hedge_sentence
    diagnosis = [
        _diagnosis_best(pnl_rows, "100"),
        leak,
        _diagnosis_action(report, verdict, config),
    ]
    return diagnosis, extra_note


def _build_notes(
    report: OracleReport,
    scenarios: Mapping[str, Any],
    extra_note: str | None = None,
) -> list[str]:
    notes = [str(item) for item in report.notes]
    half_parts = []
    for latency_key in ("100", "15"):
        scenario = scenarios.get(latency_key)
        if isinstance(scenario, Mapping):
            half_parts.append(
                f"{latency_key} ms {_fmt_cents(_number(scenario.get('half_spread'), 0.0))}"
            )
    half_desc = ", ".join(half_parts) if half_parts else "sem cenários"
    notes.append(
        "Veredito e half-spread seguem o relatório padrão sem hedge, e o resultado com "
        f"hedge é mostrado no mesmo half-spread ({half_desc})."
    )
    notes.append(
        "O resultado líquido é o resultado marcado a preço justo mais o custo de liquidação "
        "do inventário aberto, que inclui a taxa de taker."
    )
    notes.append(
        "Em cada cenário, o ganho bruto é o spread capturado, a seleção adversa é o ganho "
        "a 30 s menos o spread, as taxas são só de maker com sinal negativo, o reward é o "
        "estimado e o residual fecha o resultado marcado: variação do inventário depois de "
        "30 s e marcação final no preço justo ou na resolução."
    )
    notes.append(
        "O resultado com hedge é o resultado sem hedge mais o resultado do hedge menos as "
        "taxas do hedge. As linhas do gráfico são incrementos por intervalo e o acumulado "
        "é por ativo, faixa e latência."
    )
    if extra_note:
        notes.append(extra_note)
    return notes


def _build_money_payload(
    report: OracleReport,
    base_results: Sequence[MarketBaseResult],
    config: OracleReportConfig,
    bucket_ms: int,
    status: str,
    *,
    report_hedged: OracleReport | None = None,
) -> dict[str, Any]:
    verdict = _derive_verdict(report, config)
    hedged_report = report if report_hedged is None else report_hedged
    hedged_verdict_full = _derive_verdict(hedged_report, config)
    verdict_hedged = {
        key: hedged_verdict_full[key]
        for key in ("light", "official", "provisional", "is_provisional")
    }
    scenarios = _derive_scenarios(report, config, base_results)
    pnl_rows = _derive_pnl_rows(report, base_results, config, bucket_ms)
    diagnosis, extra_note = _build_diagnosis(
        report,
        scenarios,
        pnl_rows,
        verdict,
        config,
    )
    payload = {
        "status": status,
        "progress": None,
        "error": None,
        "capital": float(report.capital),
        "pending_capital": None,
        "computed_ms": None,
        "runtime_sec": None,
        "data_end_ms": None,
        "next_run_ms": None,
        "window": {
            "start_ms": report.window_start_ms,
            "end_ms": report.window_end_ms,
            "observed_hours": _number(report.observed_hours, 0.0),
            "required_hours": float(config.min_observed_hours),
        },
        "verdict": verdict,
        "verdict_hedged": verdict_hedged,
        "default_latency": "100",
        "scenarios": scenarios,
        "pnl_rows": pnl_rows,
        "diagnosis": diagnosis,
        "notes": _build_notes(report, scenarios, extra_note),
    }
    return _clean(payload)


def _pending_verdict() -> dict[str, Any]:
    return {
        "light": "unknown",
        "official": "pending",
        "provisional": None,
        "is_provisional": False,
        "reasons": [],
        "criteria": [],
    }


def _pending_verdict_hedged() -> dict[str, Any]:
    return {
        "light": "unknown",
        "official": "pending",
        "provisional": None,
        "is_provisional": False,
    }


def _pending_payload(
    capital: float,
    bucket_ms: int,
    required_hours: float,
    window: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if window is None:
        window_data = {
            "start_ms": None,
            "end_ms": None,
            "observed_hours": 0.0,
            "required_hours": float(required_hours),
        }
    else:
        window_data = dict(window)
    payload = {
        "status": "empty",
        "progress": None,
        "error": None,
        "capital": float(capital),
        "pending_capital": None,
        "computed_ms": None,
        "runtime_sec": None,
        "data_end_ms": None,
        "next_run_ms": None,
        "window": window_data,
        "verdict": _pending_verdict(),
        "verdict_hedged": _pending_verdict_hedged(),
        "default_latency": "100",
        "scenarios": {},
        "pnl_rows": {
            "bucket_ms": int(bucket_ms),
            "columns": {name: [] for name in PNL_COLUMNS},
        },
        "diagnosis": [],
        "notes": [],
    }
    return _clean(payload)


def _market_signature(
    info: Any,
    bounds: tuple[int, int] | None,
) -> tuple[Any, ...]:
    if bounds is None:
        start_ms: int | None = None
        end_ms: int | None = None
    else:
        start_ms, end_ms = int(bounds[0]), int(bounds[1])
    return (
        start_ms,
        end_ms,
        info.resolved_outcome,
        info.binance_close,
        info.asset,
        info.kind,
        info.strike,
        info.expiry_ts_ms,
        info.tick_size,
        info.min_order_size,
        info.fee_rate,
        info.fee_exponent,
        info.fee_taker_only,
        info.reward_daily_usd,
        info.rewards_min_size,
        info.rewards_max_spread,
        info.yes_token,
        info.no_token,
    )


def _short_error(exc: BaseException) -> str:
    name = type(exc).__name__
    message = str(exc).strip()
    text = f"{name}: {message}" if message else name
    return _clip(text, 200)


class MoneyEngine:
    """Background scheduler and cache for the oracle money payload."""

    def __init__(
        self,
        db_path: Path,
        *,
        capital: float = 200.0,
        workers: int = 2,
        min_interval_sec: float = 600.0,
        bucket_ms: int = DEFAULT_BUCKET_MS,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        cap = _as_float(capital)
        if cap is None or cap <= 0.0:
            raise ValueError("capital must be positive and finite")
        interval = _as_float(min_interval_sec)
        if interval is None or interval < 0.0:
            raise ValueError("min_interval_sec must be non-negative and finite")
        bucket = _as_int(bucket_ms)
        if bucket is None or bucket <= 0:
            raise ValueError("bucket_ms must be a positive integer")
        self.db_path = Path(db_path)
        self._workers = max(0, int(workers))
        self._min_interval_sec = float(interval)
        self._bucket_ms = int(bucket)
        self._now_ms: Callable[[], int] = (
            now_ms if now_ms is not None else (lambda: int(time.time() * 1000))
        )
        self._lock = threading.RLock()
        self._cycle_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._on_update: Callable[[dict[str, Any]], None] | None = None
        self._pool: ProcessPoolExecutor | None = None
        self._requested_capital = float(cap)
        self._shown_capital = float(cap)
        self._capital_dirty = False
        self._computing = False
        self._progress_done = 0
        self._progress_total = 0
        self._last_status = "empty"
        self._last_error: str | None = None
        self._runtime_sec: float | None = None
        self._computed_ms: int | None = None
        self._next_run_ms: int | None = None
        self._cache_by_capital: dict[float, dict[str, tuple[tuple[Any, ...], Any]]] = {}
        self._cycle_seq = 0
        config_primary = OracleReportConfig(capital=float(cap), hedge=False, show_progress=False)
        self._last_result_payload = _pending_payload(
            float(cap),
            self._bucket_ms,
            config_primary.min_observed_hours,
        )

    def _capital_cache(self, capital: float) -> dict[str, tuple[tuple[Any, ...], Any]]:
        key = float(capital)
        with self._lock:
            cache = self._cache_by_capital.get(key)
            if cache is None:
                cache = {}
                self._cache_by_capital[key] = cache
                while len(self._cache_by_capital) > 2:
                    oldest = next(iter(self._cache_by_capital))
                    del self._cache_by_capital[oldest]
            else:
                self._cache_by_capital[key] = self._cache_by_capital.pop(key)
            return cache

    def _ensure_pool(self, *, respect_stop: bool = False) -> ProcessPoolExecutor | None:
        with self._lock:
            if respect_stop and self._stop_event.is_set():
                return None
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=max(1, self._workers),
                    initializer=_init_worker,
                    initargs=(os.getpid(),),
                )
            return self._pool

    def _shutdown_pool(self) -> None:
        with self._lock:
            pool = self._pool
            self._pool = None
        if pool is None:
            return
        processes: list[Any] = []
        try:
            mapping = getattr(pool, "_processes", None)
            if mapping:
                processes = [process for process in list(mapping.values()) if process is not None]
        except Exception:
            processes = []
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        deadline = time.monotonic() + 2.0
        for process in processes:
            try:
                remaining = deadline - time.monotonic()
                if remaining > 0.0 and process.is_alive():
                    process.join(timeout=remaining)
            except Exception:
                pass
        for process in processes:
            try:
                if process.is_alive():
                    process.terminate()
            except Exception:
                pass
        deadline = time.monotonic() + 1.0
        for process in processes:
            try:
                remaining = deadline - time.monotonic()
                if remaining > 0.0 and process.is_alive():
                    process.join(timeout=remaining)
            except Exception:
                pass

    def _set_progress(self, done: int, total: int) -> None:
        with self._lock:
            self._progress_done = int(done)
            self._progress_total = int(total)

    def _publish_pending_window(
        self,
        start_ms: int | None,
        end_ms: int | None,
        observed_hours: float,
        required_hours: float,
    ) -> bool:
        new_window = {
            "start_ms": start_ms,
            "end_ms": end_ms,
            "observed_hours": float(observed_hours),
            "required_hours": float(required_hours),
        }
        with self._lock:
            if self._computed_ms is not None:
                return False
            if self._last_result_payload.get("window") == new_window:
                return False
            base = dict(self._last_result_payload)
            base["window"] = new_window
            self._last_result_payload = base
            return True

    def _emit(self, payload: dict[str, Any]) -> None:
        callback: Callable[[dict[str, Any]], None] | None = None
        with self._lock:
            callback = self._on_update
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            pass

    def _next_run_ms_for(self, now_ms: int) -> int:
        # Fixed wait after each cycle. Scaling it with the cycle runtime left the
        # panel stale for hours once the database grew.
        return int(now_ms) + int(round(self._min_interval_sec * 1000.0))

    def _compute_pending(
        self,
        pending: Sequence[tuple[int, Any, tuple[Any, ...], bool]],
        results: list[MarketBaseResult | None],
        config: OracleReportConfig,
        cache_for_capital: dict[str, tuple[tuple[Any, ...], Any]],
        respect_stop: bool,
        cache_token: str,
    ) -> bool:
        total = len(pending)
        self._set_progress(0, total)
        if not pending:
            return True
        db_key = str(self.db_path)
        if self._workers <= 1:
            done = 0
            for index, info, signature, finalized in pending:
                if respect_stop and self._stop_event.is_set():
                    return False
                result = compute_market_base(
                    db_key,
                    info,
                    config,
                    pnl_bucket_ms=self._bucket_ms,
                    cache_token=cache_token,
                )
                results[index] = result
                if finalized and result is not None:
                    cache_for_capital[info.condition_id] = (signature, result)
                done += 1
                self._set_progress(done, total)
            return True
        pool = self._ensure_pool(respect_stop=respect_stop)
        if pool is None:
            return False
        futures: dict[Any, tuple[int, Any, tuple[Any, ...], bool]] = {}
        for index, info, signature, finalized in pending:
            future = pool.submit(
                compute_market_base,
                db_key,
                info,
                config,
                pnl_bucket_ms=self._bucket_ms,
                cache_token=cache_token,
            )
            futures[future] = (index, info, signature, finalized)
        remaining = set(futures)
        done = 0
        while remaining:
            if respect_stop and self._stop_event.is_set():
                for future in remaining:
                    future.cancel()
                return False
            finished, remaining = wait(
                remaining,
                timeout=0.1,
                return_when=FIRST_COMPLETED,
            )
            for future in finished:
                index, info, signature, finalized = futures[future]
                try:
                    result = future.result()
                except Exception:
                    for other in remaining:
                        other.cancel()
                    raise
                results[index] = result
                if finalized and result is not None:
                    cache_for_capital[info.condition_id] = (signature, result)
                done += 1
                self._set_progress(done, total)
                if respect_stop and self._stop_event.is_set():
                    for other in remaining:
                        other.cancel()
                    return False
        return True

    def _run_cycle_work(
        self,
        cycle_capital: float,
        cycle_started: float,
        respect_stop: bool,
    ) -> bool:
        config_hedge = OracleReportConfig(
            capital=float(cycle_capital),
            hedge=True,
            show_progress=False,
        )
        config_primary = OracleReportConfig(
            capital=float(cycle_capital),
            hedge=False,
            show_progress=False,
        )
        window_start_ms: int | None = None
        window_end_ms: int | None = None
        observed_hours = 0.0
        infos: list[Any] = []
        results: list[MarketBaseResult | None] = []
        pending: list[tuple[int, Any, tuple[Any, ...], bool]] = []
        cache_for_capital = self._capital_cache(cycle_capital)
        db_available = False
        try:
            db_available = self.db_path.is_file() and self.db_path.stat().st_size > 0
        except OSError:
            db_available = False
        if db_available:
            conn = connect_readonly(self.db_path)
            try:
                window_start_ms, window_end_ms = observed_window(conn)
                if window_start_ms is not None and window_end_ms is not None:
                    observed_hours = max(
                        0.0,
                        (window_end_ms - window_start_ms) / 3_600_000.0,
                    )
                published_window = self._publish_pending_window(
                    window_start_ms,
                    window_end_ms,
                    observed_hours,
                    float(config_primary.min_observed_hours),
                )
                if published_window:
                    self._emit(self.snapshot())
                infos = scan_markets(conn, config_primary)
                results = [None] * len(infos)
                if infos:
                    now_cycle = int(self._now_ms())
                    for index, info in enumerate(infos):
                        bounds = market_data_range(conn, info)
                        signature = _market_signature(info, bounds)
                        known_resolution = (
                            resolve_outcome(
                                info.resolved_outcome,
                                info.binance_close,
                                info.strike,
                            )[0]
                            is not None
                        )
                        finalized = (
                            now_cycle - info.expiry_ts_ms > FINALIZED_AGE_MS and known_resolution
                        )
                        if finalized:
                            cached = cache_for_capital.get(info.condition_id)
                            if cached is not None and cached[0] == signature:
                                results[index] = cached[1]
                                continue
                        pending.append((index, info, signature, finalized))
            finally:
                conn.close()
        else:
            published_window = self._publish_pending_window(
                None,
                None,
                0.0,
                float(config_primary.min_observed_hours),
            )
            if published_window:
                self._emit(self.snapshot())
        if respect_stop and self._stop_event.is_set():
            return False
        self._cycle_seq += 1
        cache_token = f"{self._cycle_seq}-{cycle_started:.9f}"
        completed = self._compute_pending(
            pending,
            results,
            config_hedge,
            cache_for_capital,
            respect_stop,
            cache_token,
        )
        if not completed:
            return False
        base_results = [result for result in results if result is not None]
        if not base_results and not infos:
            runtime_sec = time.perf_counter() - cycle_started
            now_empty = int(self._now_ms())
            next_run_ms = self._next_run_ms_for(now_empty)
            pending_payload = _pending_payload(
                cycle_capital,
                self._bucket_ms,
                float(config_primary.min_observed_hours),
                window={
                    "start_ms": window_start_ms,
                    "end_ms": window_end_ms,
                    "observed_hours": float(observed_hours),
                    "required_hours": float(config_primary.min_observed_hours),
                },
            )
            with self._lock:
                self._last_result_payload = pending_payload
                self._last_status = "empty"
                self._last_error = None
                self._shown_capital = float(cycle_capital)
                self._computed_ms = None
                self._runtime_sec = runtime_sec
                self._next_run_ms = next_run_ms
            return True
        no_hedge_results = [without_hedge_result(result) for result in base_results]
        report = assemble_oracle_report(
            config_primary,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            observed_hours=observed_hours,
            infos=infos,
            base_results=no_hedge_results,
            stress_results=None,
            started_at=cycle_started,
        )
        report_hedged = assemble_oracle_report(
            config_hedge,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            observed_hours=observed_hours,
            infos=infos,
            base_results=base_results,
            stress_results=None,
            started_at=cycle_started,
        )
        status = "ready" if base_results else "empty"
        payload = _build_money_payload(
            report,
            base_results,
            config_primary,
            self._bucket_ms,
            status,
            report_hedged=report_hedged,
        )
        runtime_sec = time.perf_counter() - cycle_started
        computed_ms = int(self._now_ms())
        next_run_ms = self._next_run_ms_for(computed_ms)
        data_end_ms: int | None = None
        if report.window_end_ms is not None:
            data_end_ms = int(report.window_end_ms)
        elif base_results:
            data_end_ms = max(int(result.end_ms) for result in base_results)
        payload.update(
            {
                "status": status,
                "progress": None,
                "error": None,
                "capital": float(cycle_capital),
                "pending_capital": None,
                "computed_ms": computed_ms,
                "runtime_sec": runtime_sec,
                "data_end_ms": data_end_ms,
                "next_run_ms": next_run_ms,
            }
        )
        payload = _clean(payload)
        with self._lock:
            self._last_result_payload = payload
            self._last_status = status
            self._last_error = None
            self._shown_capital = float(cycle_capital)
            self._runtime_sec = runtime_sec
            self._computed_ms = computed_ms
            self._next_run_ms = next_run_ms
        return True

    def _execute_cycle(
        self,
        cycle_capital: float,
        *,
        respect_stop: bool,
        notify_start: bool,
    ) -> bool:
        with self._cycle_lock:
            cycle_started = time.perf_counter()
            with self._lock:
                self._computing = True
                self._progress_done = 0
                self._progress_total = 0
                self._next_run_ms = None
            if notify_start:
                self._emit(self.snapshot())
            try:
                return self._run_cycle_work(cycle_capital, cycle_started, respect_stop)
            except Exception as exc:
                if respect_stop and self._stop_event.is_set():
                    return False
                elapsed = time.perf_counter() - cycle_started
                with self._lock:
                    now_ms = int(self._now_ms())
                    self._last_status = "error"
                    self._last_error = _short_error(exc)
                    self._runtime_sec = elapsed
                    self._next_run_ms = self._next_run_ms_for(now_ms)
                return True
            finally:
                with self._lock:
                    self._computing = False
                if respect_stop and self._stop_event.is_set():
                    self._shutdown_pool()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                self._wake_event.clear()
                cycle_capital = float(self._requested_capital)
                self._capital_dirty = False
            completed = self._execute_cycle(
                cycle_capital,
                respect_stop=True,
                notify_start=True,
            )
            if self._stop_event.is_set():
                break
            if completed:
                self._emit(self.snapshot())
            with self._lock:
                immediate = self._capital_dirty or float(self._requested_capital) != cycle_capital
                interval = self._min_interval_sec
            if immediate:
                continue
            wait_sec = interval if interval > 0.0 else 0.01
            self._wake_event.wait(timeout=wait_sec)
            if self._stop_event.is_set():
                break

    def start(self, on_update: Callable[[dict[str, Any]], None] | None = None) -> None:
        with self._lock:
            self._on_update = on_update
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._capital_dirty = False
            if self._workers > 1 and self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=max(1, self._workers),
                    initializer=_init_worker,
                    initargs=(os.getpid(),),
                )
            thread = threading.Thread(
                target=self._loop,
                name="oracle-money",
                daemon=True,
            )
            self._thread = thread
        thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            thread = self._thread
        self._shutdown_pool()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.8)
            if thread.is_alive():
                thread.join(timeout=0.2)
        with self._lock:
            if thread is None or not thread.is_alive():
                self._thread = None
            self._computing = False

    def set_capital(self, capital: float) -> None:
        cap = _as_float(capital)
        if cap is None or cap <= 0.0:
            raise ValueError("capital must be positive and finite")
        with self._lock:
            self._requested_capital = float(cap)
            self._capital_dirty = True
            self._wake_event.set()

    def run_once(self) -> dict[str, Any]:
        with self._lock:
            cycle_capital = float(self._requested_capital)
            self._capital_dirty = False
            self._wake_event.clear()
        self._execute_cycle(cycle_capital, respect_stop=False, notify_start=False)
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            base = self._last_result_payload
            out = dict(base)
            requested = float(self._requested_capital)
            shown = float(self._shown_capital)
            out["capital"] = shown
            out["pending_capital"] = requested if requested != shown else None
            out["computed_ms"] = self._computed_ms
            out["runtime_sec"] = self._runtime_sec
            out["next_run_ms"] = self._next_run_ms
            if self._computing:
                out["status"] = "computing"
                out["progress"] = {
                    "done": int(self._progress_done),
                    "total": int(self._progress_total),
                }
                out["error"] = None
            elif self._last_status == "error":
                out["status"] = "error"
                out["progress"] = None
                out["error"] = self._last_error
            else:
                out["status"] = self._last_status
                out["progress"] = None
                out["error"] = None
            return out
