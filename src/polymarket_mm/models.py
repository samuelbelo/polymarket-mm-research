"""API payload models plus the Market type shared by every module.

Field names were checked against real responses, see docs/contracts.md.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _json_list(value: Any) -> Any:
    """Gamma sends some lists as JSON encoded strings."""
    return json.loads(value) if isinstance(value, str) else value


def _to_datetime(value: Any) -> Any:
    """Gamma mixes '2026-12-22T00:00:00Z' and '2026-12-22 00:00:00+00'."""
    if isinstance(value, str):
        if not value:
            return None
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return value


JsonList = Annotated[list[str], BeforeValidator(_json_list)]
LooseDatetime = Annotated[datetime | None, BeforeValidator(_to_datetime)]


class _Payload(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True, allow_inf_nan=False)


class GammaSeries(_Payload):
    slug: str = ""
    recurrence: str | None = None


class GammaEvent(_Payload):
    slug: str = ""
    series: list[GammaSeries] = []


class GammaMarket(_Payload):
    condition_id: str = Field(alias="conditionId")
    question: str = ""
    slug: str = ""
    end_date: LooseDatetime = Field(None, alias="endDate")
    game_start_time: LooseDatetime = Field(None, alias="gameStartTime")
    active: bool = False
    closed: bool = False
    accepting_orders: bool = Field(False, alias="acceptingOrders")
    enable_order_book: bool = Field(False, alias="enableOrderBook")
    clob_token_ids: JsonList = Field([], alias="clobTokenIds")
    liquidity_usd: float = Field(0, alias="liquidityNum")
    volume_24h_usd: float = Field(0, alias="volume24hr")
    events: list[GammaEvent] = []


class RewardConfig(_Payload):
    """One item of GET /rewards/markets/current."""

    condition_id: str
    rewards_max_spread: float = 0  # cents
    rewards_min_size: float = 0  # shares
    total_daily_rate: float = 0  # USD per day, native plus sponsored


class Level(_Payload):
    price: float = Field(ge=0.0, le=1.0)
    size: float = Field(ge=0.0)


class BookPayload(_Payload):
    """REST /book and the WebSocket book event share this shape. REST has no epoch or seq."""

    asset_id: str
    market: str = ""
    timestamp: int = 0
    bids: list[Level] = []
    asks: list[Level] = []
    epoch: str | None = None
    seq: int | None = None


@dataclass(frozen=True, slots=True)
class Market:
    """A market with rewards. Spreads are in price units (0.045 is 4.5 cents)."""

    condition_id: str
    question: str
    slug: str
    yes_token: str  # first outcome, "Yes" or the first team
    no_token: str
    end_ts_ms: int | None  # earliest of endDate and gameStartTime
    reward_daily_usd: float
    min_incentive_size: float  # shares
    max_incentive_spread: float
    liquidity_usd: float = 0.0
    volume_24h_usd: float = 0.0

    @classmethod
    def from_payloads(cls, gamma: GammaMarket, reward: RewardConfig) -> "Market":
        dates = [d for d in (gamma.end_date, gamma.game_start_time) if d is not None]
        yes_token, no_token = gamma.clob_token_ids
        return cls(
            condition_id=gamma.condition_id,
            question=gamma.question,
            slug=gamma.slug,
            yes_token=yes_token,
            no_token=no_token,
            end_ts_ms=int(min(dates).timestamp() * 1000) if dates else None,
            reward_daily_usd=reward.total_daily_rate,
            min_incentive_size=reward.rewards_min_size,
            max_incentive_spread=reward.rewards_max_spread / 100,
            liquidity_usd=gamma.liquidity_usd,
            volume_24h_usd=gamma.volume_24h_usd,
        )

    def hours_to_expiry(self, now_ms: int) -> float | None:
        return None if self.end_ts_ms is None else (self.end_ts_ms - now_ms) / 3_600_000
