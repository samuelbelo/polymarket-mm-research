"""Simulator configuration and stress scenarios."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

ONE_DAY_MS = 86_400_000


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Parameters of one offline market making backtest run."""

    capital: float = 200.0
    hours: float | None = None
    market: str | None = None
    top: int = 20
    spread_fraction: float = 0.5
    requote_ticks: float = 1.0
    latency_ms: int = 500
    max_inventory_pct: float = 0.5
    min_edge_price: float = 0.05
    queue_capture_ratio: float = 0.25
    inventory_skew: float = 0.5
    max_drawdown_pct: float = 0.10
    end_buffer_hours: float = 24.0
    stress: bool = False
    max_snapshot_gap_ms: int = 60_000
    min_hours_observed: float = 12.0
    name: str = "base"
    competition_multiplier: float = 1.0

    def __post_init__(self) -> None:
        float_fields = (
            ("capital", self.capital),
            ("spread_fraction", self.spread_fraction),
            ("requote_ticks", self.requote_ticks),
            ("max_inventory_pct", self.max_inventory_pct),
            ("min_edge_price", self.min_edge_price),
            ("queue_capture_ratio", self.queue_capture_ratio),
            ("inventory_skew", self.inventory_skew),
            ("max_drawdown_pct", self.max_drawdown_pct),
            ("end_buffer_hours", self.end_buffer_hours),
            ("min_hours_observed", self.min_hours_observed),
            ("competition_multiplier", self.competition_multiplier),
        )
        for field_name, value in float_fields:
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
        if self.hours is not None and not math.isfinite(self.hours):
            raise ValueError("hours must be finite")
        if self.capital <= 0:
            raise ValueError("capital must be greater than 0")
        if self.hours is not None and self.hours <= 0:
            raise ValueError("hours must be greater than 0")
        if self.top < 1:
            raise ValueError("top must be at least 1")
        if not 0 <= self.spread_fraction < 1:
            raise ValueError("spread_fraction must be between 0 (inclusive) and 1 (exclusive)")
        if self.requote_ticks <= 0:
            raise ValueError("requote_ticks must be greater than 0")
        if self.latency_ms < 0:
            raise ValueError("latency_ms cannot be negative")
        if not 0 < self.max_inventory_pct <= 1:
            raise ValueError("max_inventory_pct must be greater than 0 and at most 1")
        if not 0 <= self.min_edge_price < 0.5:
            raise ValueError("min_edge_price must be between 0 and 0.5")
        if not 0 <= self.queue_capture_ratio <= 1:
            raise ValueError("queue_capture_ratio must be between 0 and 1")
        if not 0 <= self.inventory_skew <= 1:
            raise ValueError("inventory_skew must be between 0 and 1")
        if not 0 < self.max_drawdown_pct <= 1:
            raise ValueError("max_drawdown_pct must be greater than 0 and at most 1")
        if self.end_buffer_hours < 0:
            raise ValueError("end_buffer_hours cannot be negative")
        if self.max_snapshot_gap_ms <= 0:
            raise ValueError("max_snapshot_gap_ms must be greater than 0")
        if self.min_hours_observed < 0:
            raise ValueError("min_hours_observed cannot be negative")
        if self.competition_multiplier <= 0:
            raise ValueError("competition_multiplier must be greater than 0")


STRESS_LOW_NAME = "stress_queue_halved"
STRESS_HIGH_NAME = "stress_queue_doubled"


def build_scenarios(config: SimConfig) -> tuple[SimConfig, ...]:
    """Return the base scenario and, when enabled, the two stress scenarios."""
    base = replace(config, name="base", competition_multiplier=config.competition_multiplier)
    if not config.stress:
        return (base,)
    shared = {
        "latency_ms": config.latency_ms * 2,
        "competition_multiplier": 2.0,
    }
    low = replace(
        config,
        name=STRESS_LOW_NAME,
        queue_capture_ratio=config.queue_capture_ratio * 0.5,
        **shared,
    )
    high = replace(
        config,
        name=STRESS_HIGH_NAME,
        queue_capture_ratio=min(1.0, config.queue_capture_ratio * 2),
        **shared,
    )
    return (base, low, high)
