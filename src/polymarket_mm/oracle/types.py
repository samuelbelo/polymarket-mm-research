"""Shared types for the phase 3 oracle: fee schedule, asset specs and crypto markets."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from polymarket_mm.models import Market


@dataclass(frozen=True, slots=True)
class FeeSchedule:
    rate: float  # fd.r
    exponent: float  # fd.e
    taker_only: bool  # fd.to


NO_FEE = FeeSchedule(0.0, 1.0, True)


@dataclass(frozen=True, slots=True)
class AssetSpec:
    asset: str  # "btc" | "eth" | "sol"
    gamma_tag: str  # "bitcoin" | "ethereum" | "solana"
    slug_prefix: str  # event slug "<prefix>-above-on-<month>-<day>-<year>"
    binance_symbol: str  # "BTCUSDT" | "ETHUSDT" | "SOLUSDT"
    deribit_currency: str  # currency param of get_book_summary_by_currency
    deribit_prefix: str  # instrument_name prefix before the first "-"
    deribit_index: str  # index name for public/get_index_price


ASSETS: dict[str, AssetSpec] = {
    "btc": AssetSpec(
        asset="btc",
        gamma_tag="bitcoin",
        slug_prefix="bitcoin",
        binance_symbol="BTCUSDT",
        deribit_currency="BTC",
        deribit_prefix="BTC",
        deribit_index="btc_usd",
    ),
    "eth": AssetSpec(
        asset="eth",
        gamma_tag="ethereum",
        slug_prefix="ethereum",
        binance_symbol="ETHUSDT",
        deribit_currency="ETH",
        deribit_prefix="ETH",
        deribit_index="eth_usd",
    ),
    "sol": AssetSpec(
        asset="sol",
        gamma_tag="solana",
        slug_prefix="solana",
        binance_symbol="SOLUSDT",
        deribit_currency="USDC",
        deribit_prefix="SOL_USDC",
        deribit_index="sol_usdc",
    ),
}


def parse_assets(raw: str) -> list[AssetSpec]:
    """Parse a comma separated asset list, preserving order and dropping duplicates."""
    specs: list[AssetSpec] = []
    seen: set[str] = set()
    for token in raw.split(","):
        name = token.strip().lower()
        if not name or name in seen:
            continue
        spec = ASSETS.get(name)
        if spec is None:
            raise ValueError(f"unknown asset: {name!r}")
        seen.add(name)
        specs.append(spec)
    return specs


@dataclass(frozen=True, slots=True)
class CryptoMarket:
    condition_id: str
    asset: str  # "btc" | "eth" | "sol"
    kind: str  # "above" in this phase
    strike: float
    expiry_ts_ms: int  # 12:00 ET of the date, in UTC milliseconds
    event_slug: str
    slug: str
    question: str
    yes_token: str
    no_token: str
    tick_size: float  # mts
    min_order_size: float  # mos, in shares
    fee: FeeSchedule
    reward_daily_usd: float = 0.0
    rewards_min_size: float = 0.0  # shares
    rewards_max_spread: float = 0.0  # price units (0.045 is 4.5 cents)

    def to_row(self, now_ms: int) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "asset": self.asset,
            "kind": self.kind,
            "strike": self.strike,
            "expiry_ts_ms": self.expiry_ts_ms,
            "event_slug": self.event_slug,
            "slug": self.slug,
            "question": self.question,
            "yes_token": self.yes_token,
            "no_token": self.no_token,
            "tick_size": self.tick_size,
            "min_order_size": self.min_order_size,
            "fee_rate": self.fee.rate,
            "fee_exponent": self.fee.exponent,
            "fee_taker_only": int(self.fee.taker_only),
            "reward_daily_usd": self.reward_daily_usd,
            "rewards_min_size": self.rewards_min_size,
            "rewards_max_spread": self.rewards_max_spread,
            "discovered_ms": now_ms,
            "updated_ms": now_ms,
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "CryptoMarket":
        return cls(
            condition_id=row["condition_id"],
            asset=row["asset"],
            kind=row["kind"],
            strike=float(row["strike"]),
            expiry_ts_ms=int(row["expiry_ts_ms"]),
            event_slug=row["event_slug"],
            slug=row["slug"],
            question=row["question"],
            yes_token=row["yes_token"],
            no_token=row["no_token"],
            tick_size=float(row["tick_size"]),
            min_order_size=float(row["min_order_size"]),
            fee=FeeSchedule(
                rate=float(row["fee_rate"]),
                exponent=float(row["fee_exponent"]),
                taker_only=bool(row["fee_taker_only"]),
            ),
            reward_daily_usd=float(row["reward_daily_usd"]),
            rewards_min_size=float(row["rewards_min_size"]),
            rewards_max_spread=float(row["rewards_max_spread"]),
        )

    def to_market(self) -> Market:
        return Market(
            condition_id=self.condition_id,
            question=self.question,
            slug=self.slug,
            yes_token=self.yes_token,
            no_token=self.no_token,
            end_ts_ms=self.expiry_ts_ms,
            reward_daily_usd=self.reward_daily_usd,
            min_incentive_size=self.rewards_min_size,
            max_incentive_spread=self.rewards_max_spread,
        )
