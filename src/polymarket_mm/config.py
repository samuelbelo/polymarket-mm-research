"""Central configuration, read from the environment and from .env."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Endpoints
    gamma_url: str = "https://gamma-api.polymarket.com"
    clob_url: str = "https://clob.polymarket.com"
    ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

    # Storage and logs
    db_path: Path = Path("data/polymarket.db")
    log_level: str = "INFO"

    # HTTP
    http_timeout_sec: float = Field(30, gt=0)
    http_max_retries: int = Field(6, ge=0)
    http_concurrency: int = Field(5, ge=1)
    backoff_base_sec: float = Field(1, gt=0)
    backoff_max_sec: float = Field(60, gt=0)

    # Scanner
    top_n_markets: int = Field(20, ge=1)
    min_hours_to_expiry: float = Field(48, ge=0)
    min_reward_daily_usd: float = Field(0, ge=0)
    min_liquidity_usd: float = Field(1000, ge=0)
    scan_max_age_min: float = Field(60, ge=0)
    max_spread_multiple: float = Field(1, gt=0)
    min_volume_24h_usd: float = Field(500, ge=0)

    # Recorder
    snapshot_interval_sec: float = Field(1, gt=0)
    snapshot_heartbeat_sec: float = Field(30, gt=0)
    record_both_tokens: bool = False
    batch_max_rows: int = Field(500, ge=1)
    batch_flush_sec: float = Field(2, gt=0)
    ping_interval_sec: float = Field(10, gt=0)
    stale_feed_sec: float = Field(30, gt=0)
    rewards_refresh_sec: float = Field(3600, gt=0)

    # Report
    capital_usd: float = Field(200, gt=0)
    quote_distance_fraction: float = Field(0.5, ge=0, lt=1)
    min_hours_observed: float = Field(12, ge=0)
    candidate_min_yield_pct: float = Field(0.5, ge=0)
    candidate_max_jumps_2c_per_day: float = Field(6, ge=0)
    risky_jumps_5c_per_day: float = Field(2, ge=0)

    # Oracle (phase 3)
    oracle_db_path: Path = Path("data/oracle.db")
    binance_ws_url: str = "wss://stream.binance.com:9443"
    binance_rest_url: str = "https://api.binance.com"
    deribit_url: str = "https://www.deribit.com/api/v2"
    deribit_poll_sec: float = Field(10, gt=0)
    binance_sample_ms: int = Field(100, ge=0)
    oracle_rediscover_sec: float = Field(900, gt=0)
    oracle_top_depth: int = Field(10, ge=1)
