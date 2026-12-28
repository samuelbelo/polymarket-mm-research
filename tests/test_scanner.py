import json
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from rich.console import Console

from polymarket_mm.config import Settings
from polymarket_mm.models import BookPayload, GammaMarket, Market, RewardConfig
from polymarket_mm.orderbook import OrderBook
from polymarket_mm.rewards import BookMetrics, compute_metrics
from polymarket_mm.scanner.filters import (
    exclusion_reason,
    is_ultra_short_crypto,
    top_n_exclusion,
)
from polymarket_mm.scanner.selection import MarketSelectionError, resolve_markets
from polymarket_mm.scanner.service import (
    ScanOutcome,
    ScanRow,
    attractiveness_score,
    render_scan,
    run_scan,
    save_scan,
)
from polymarket_mm.storage.db import connect
from polymarket_mm.storage.markets import market_from_row

NOW = 1_800_000_000_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000


def make_settings(**overrides) -> Settings:
    values = {
        "db_path": ":memory:",
        "min_hours_to_expiry": 48,
        "min_reward_daily_usd": 0,
        "min_liquidity_usd": 1000,
        "max_spread_multiple": 1,
        "min_volume_24h_usd": 500,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def isolated_default_settings(monkeypatch) -> Settings:
    for name in (
        "MAX_SPREAD_MULTIPLE",
        "MIN_VOLUME_24H_USD",
        "max_spread_multiple",
        "min_volume_24h_usd",
    ):
        monkeypatch.delenv(name, raising=False)
    return Settings(_env_file=None)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def gamma_time(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S+00")


def make_gamma(condition_id: str, **overrides) -> GammaMarket:
    fields = {
        "conditionId": condition_id,
        "question": f"Will {condition_id} happen?",
        "slug": f"market-{condition_id}",
        "endDate": iso_ms(NOW + 10 * DAY_MS),
        "active": True,
        "closed": False,
        "acceptingOrders": True,
        "enableOrderBook": True,
        "clobTokenIds": json.dumps([f"{condition_id}-yes", f"{condition_id}-no"]),
        "liquidityNum": 5000,
        "volume24hr": 10000,
    }
    fields.update(overrides)
    return GammaMarket.model_validate(fields)


def make_reward(condition_id: str, rate: float = 50, **overrides) -> RewardConfig:
    fields = {
        "condition_id": condition_id,
        "rewards_max_spread": 4.5,
        "rewards_min_size": 100,
        "total_daily_rate": rate,
    }
    fields.update(overrides)
    return RewardConfig.model_validate(fields)


def make_book_payload(asset_id: str, bids, asks, ts_ms: int = NOW) -> BookPayload:
    return BookPayload.model_validate(
        {
            "asset_id": asset_id,
            "timestamp": ts_ms,
            "bids": [{"price": price, "size": size} for price, size in bids],
            "asks": [{"price": price, "size": size} for price, size in asks],
        }
    )


def make_metrics(bids=((0.49, 100),), asks=((0.51, 100),)) -> BookMetrics:
    book = OrderBook("yes")
    book.apply_snapshot(list(bids), list(asks), NOW)
    metrics = compute_metrics(book, min_size=10, max_spread=0.04)
    assert metrics is not None
    return metrics


def make_market(condition_id: str, end_ts_ms: int) -> Market:
    return Market(
        condition_id=condition_id,
        question=f"Will {condition_id} happen?",
        slug=f"slug-{condition_id}",
        yes_token=f"{condition_id}-yes",
        no_token=f"{condition_id}-no",
        end_ts_ms=end_ts_ms,
        reward_daily_usd=100,
        min_incentive_size=10,
        max_incentive_spread=0.04,
        liquidity_usd=5000,
        volume_24h_usd=10000,
    )


def make_row(
    market: Market,
    score: float = 1.0,
    hours: float = 240.0,
    metrics: BookMetrics | None = None,
) -> ScanRow:
    return ScanRow(
        market=market,
        metrics=metrics if metrics is not None else make_metrics(),
        score=score,
        hours_to_expiry=hours,
    )


class FakeClient:
    def __init__(self, rewards=(), markets=(), books=None, slugs=None) -> None:
        self.rewards = list(rewards)
        self.markets = {market.condition_id: market for market in markets}
        self.books = dict(books or {})
        self.slugs = dict(slugs or {})
        self.reward_calls = 0
        self.market_requests: list[list[str]] = []
        self.book_requests: list[list[str]] = []
        self.slug_requests: list[str] = []

    async def fetch_reward_configs(self) -> list[RewardConfig]:
        self.reward_calls += 1
        return list(self.rewards)

    async def fetch_markets(self, condition_ids) -> list[GammaMarket]:
        self.market_requests.append(list(condition_ids))
        wanted = set(condition_ids)
        return [market for cid, market in self.markets.items() if cid in wanted]

    async def fetch_market_by_slug(self, slug: str) -> GammaMarket | None:
        self.slug_requests.append(slug)
        return self.slugs.get(slug)

    async def fetch_books(self, token_ids) -> dict[str, BookPayload]:
        self.book_requests.append(list(token_ids))
        return {token: self.books[token] for token in token_ids if token in self.books}


def test_ultra_short_crypto_matches_market_and_event_slugs():
    assert is_ultra_short_crypto(make_gamma("0x1", slug="btc-updown-15m-1797895800"))
    assert is_ultra_short_crypto(
        make_gamma(
            "0x2",
            events=[{"slug": "eth-updown-5m-1797895800", "series": []}],
        )
    )
    assert not is_ultra_short_crypto(make_gamma("0x3", slug="btc-above-100k"))


@pytest.mark.parametrize("recurrence", ["5m", "15m", "hourly", "4h"])
def test_ultra_short_crypto_series_recurrence(recurrence):
    gamma = make_gamma(
        "0x1",
        slug="bitcoin-up-or-down",
        events=[
            {
                "slug": "bitcoin-up-or-down",
                "series": [{"slug": "bitcoin-up-or-down", "recurrence": recurrence}],
            }
        ],
    )

    assert is_ultra_short_crypto(gamma)


@pytest.mark.parametrize("recurrence", ["weekly", "daily"])
def test_weekly_or_daily_crypto_series_is_kept(recurrence):
    gamma = make_gamma(
        "0x1",
        slug="bitcoin-up-or-down-weekly",
        events=[
            {
                "slug": "bitcoin-up-or-down-weekly",
                "series": [{"slug": "bitcoin-up-or-down", "recurrence": recurrence}],
            }
        ],
    )

    assert not is_ultra_short_crypto(gamma)
    assert exclusion_reason(gamma, make_reward("0x1"), make_settings(), NOW) is None


def test_updown_15m_market_is_excluded():
    gamma = make_gamma("0x1", slug="btc-updown-15m-1797895800")

    assert exclusion_reason(gamma, make_reward("0x1"), make_settings(), NOW) == "ultra_short_crypto"


def test_no_reward_reason_checks_zero_and_minimum():
    settings = make_settings(min_reward_daily_usd=10)
    gamma = make_gamma("0x1")

    assert exclusion_reason(gamma, make_reward("0x1", rate=0), settings, NOW) == "no_reward"
    assert exclusion_reason(gamma, make_reward("0x1", rate=5), settings, NOW) == "no_reward"
    assert exclusion_reason(gamma, make_reward("0x1", rate=10), settings, NOW) is None


def test_no_reward_wins_over_other_reasons():
    gamma = make_gamma("0x1", active=False, clobTokenIds="[]", endDate=None, liquidityNum=0)

    reason = exclusion_reason(gamma, make_reward("0x1", rate=0), make_settings(), NOW)

    assert reason == "no_reward"


@pytest.mark.parametrize(
    "overrides",
    [
        {"active": False},
        {"closed": True},
        {"acceptingOrders": False},
        {"enableOrderBook": False},
    ],
)
def test_inactive_reason(overrides):
    gamma = make_gamma("0x1", **overrides)

    assert exclusion_reason(gamma, make_reward("0x1"), make_settings(), NOW) == "inactive"


@pytest.mark.parametrize("tokens", ["[]", '["11"]', '["11","22","33"]'])
def test_bad_tokens_reason(tokens):
    gamma = make_gamma("0x1", clobTokenIds=tokens)

    assert exclusion_reason(gamma, make_reward("0x1"), make_settings(), NOW) == "bad_tokens"


def test_no_incentive_band_reason():
    reward = make_reward("0x1", rewards_max_spread=0)

    assert exclusion_reason(make_gamma("0x1"), reward, make_settings(), NOW) == "no_incentive_band"


def test_no_end_date_reason():
    gamma = make_gamma("0x1", endDate=None)

    assert exclusion_reason(gamma, make_reward("0x1"), make_settings(), NOW) == "no_end_date"


def test_expires_soon_reason_checks_end_date():
    gamma = make_gamma("0x1", endDate=iso_ms(NOW + 10 * HOUR_MS))

    assert exclusion_reason(gamma, make_reward("0x1"), make_settings(), NOW) == "expires_soon"


def test_sports_game_start_time_counts_as_expiry():
    gamma = make_gamma(
        "0xsport",
        endDate=iso_ms(NOW + 10 * DAY_MS),
        gameStartTime=gamma_time(NOW + 10 * HOUR_MS),
    )

    assert exclusion_reason(gamma, make_reward("0xsport"), make_settings(), NOW) == "expires_soon"


def test_expiry_boundary_is_inclusive():
    gamma = make_gamma("0x1", endDate=iso_ms(NOW + 48 * HOUR_MS))

    assert exclusion_reason(gamma, make_reward("0x1"), make_settings(), NOW) is None


def test_low_liquidity_reason():
    settings = make_settings()

    low = make_gamma("0x1", liquidityNum=999)
    enough = make_gamma("0x2", liquidityNum=1000)

    assert exclusion_reason(low, make_reward("0x1"), settings, NOW) == "low_liquidity"
    assert exclusion_reason(enough, make_reward("0x2"), settings, NOW) is None


def test_attractiveness_score_floors_competing_liquidity_at_one_dollar():
    assert attractiveness_score(50, 100) == pytest.approx(0.5)
    assert attractiveness_score(50, 1) == pytest.approx(50.0)
    assert attractiveness_score(50, 0.25) == pytest.approx(50.0)
    assert attractiveness_score(50, 0) == pytest.approx(50.0)


def test_top_n_no_competition_requires_positive_competing_usd():
    settings = make_settings()

    assert top_n_exclusion(0, 0.02, 0.04, 10000, settings) == "no_competition"
    assert top_n_exclusion(-5, 0.02, 0.04, 10000, settings) == "no_competition"
    assert top_n_exclusion(0.01, 0.02, 0.04, 10000, settings) is None


def test_top_n_wide_spread_boundary_is_inclusive_with_tolerance():
    settings = make_settings(max_spread_multiple=2)

    assert top_n_exclusion(100, 0.0801, 0.04, 10000, settings) == "wide_spread"
    assert top_n_exclusion(100, 0.08, 0.04, 10000, settings) is None
    assert top_n_exclusion(100, 0.08 + 5e-10, 0.04, 10000, settings) is None


def test_default_settings_use_one_x_max_spread_and_500_volume(monkeypatch):
    settings = isolated_default_settings(monkeypatch)

    assert settings.max_spread_multiple == 1
    assert settings.min_volume_24h_usd == 500


def test_default_settings_wide_spread_between_one_and_two_x(monkeypatch):
    settings = isolated_default_settings(monkeypatch)
    max_spread = 0.06

    assert top_n_exclusion(20.0, 0.09, max_spread, 500.0, settings) == "wide_spread"
    assert top_n_exclusion(20.0, max_spread, max_spread, 500.0, settings) is None


def test_top_n_low_volume_boundary_is_inclusive():
    settings = make_settings()

    assert top_n_exclusion(100, 0.02, 0.04, 499.99, settings) == "low_volume"
    assert top_n_exclusion(100, 0.02, 0.04, 500, settings) is None
    assert top_n_exclusion(100, 0.02, 0.04, 501, settings) is None


def test_top_n_reason_order():
    settings = make_settings()

    assert top_n_exclusion(0, 1.0, 0.04, 0, settings) == "no_competition"
    assert top_n_exclusion(1, 1.0, 0.04, 0, settings) == "wide_spread"
    assert top_n_exclusion(1, 0.02, 0.04, 0, settings) == "low_volume"


def test_top_n_settings_change_the_boundaries():
    settings = make_settings(max_spread_multiple=3, min_volume_24h_usd=100)

    assert top_n_exclusion(100, 0.09, 0.04, 100, settings) is None
    assert top_n_exclusion(100, 0.121, 0.04, 100, settings) == "wide_spread"
    assert top_n_exclusion(100, 0.02, 0.04, 99.99, settings) == "low_volume"


async def test_run_scan_ranks_markets_and_counts_exclusions():
    settings = make_settings(min_reward_daily_usd=10)
    rewards = [
        make_reward("0xgood1", rate=100, rewards_max_spread=4, rewards_min_size=10),
        make_reward("0xgood2", rate=60, rewards_max_spread=4, rewards_min_size=10),
        make_reward("0xzero", rate=0),
        make_reward("0xbelow", rate=5),
        make_reward("0xmissing", rate=50),
        make_reward("0xexpired", rate=50),
        make_reward("0xinactive", rate=50),
        make_reward("0xnobook", rate=50),
        make_reward("0xonesided", rate=50),
        make_reward("0xcrossed", rate=50),
    ]
    gammas = [
        make_gamma("0xgood1", clobTokenIds=json.dumps(["y1", "n1"])),
        make_gamma("0xgood2", clobTokenIds=json.dumps(["y2", "n2"])),
        make_gamma("0xexpired", endDate=iso_ms(NOW + 10 * HOUR_MS)),
        make_gamma("0xinactive", closed=True),
        make_gamma("0xnobook", clobTokenIds=json.dumps(["y_nobook", "n_nobook"])),
        make_gamma("0xonesided", clobTokenIds=json.dumps(["y_one", "n_one"])),
        make_gamma("0xcrossed", clobTokenIds=json.dumps(["y_cross", "n_cross"])),
    ]
    books = {
        "y1": make_book_payload("y1", [(0.49, 100)], [(0.51, 100)]),
        "y2": make_book_payload("y2", [(0.48, 200)], [(0.52, 100)]),
        "y_one": make_book_payload("y_one", [(0.49, 100)], []),
        "y_cross": make_book_payload("y_cross", [(0.52, 100)], [(0.51, 100)]),
    }
    client = FakeClient(rewards, gammas, books)

    outcome = await run_scan(settings, client, now_ms=NOW)

    assert outcome.ts_ms == NOW
    assert outcome.rewarded_count == 10
    assert [row.market.condition_id for row in outcome.rows] == ["0xgood1", "0xgood2"]
    assert len(client.market_requests) == 1
    assert set(client.market_requests[0]) == {
        "0xgood1",
        "0xgood2",
        "0xmissing",
        "0xexpired",
        "0xinactive",
        "0xnobook",
        "0xonesided",
        "0xcrossed",
    }
    assert len(client.book_requests) == 1
    assert client.book_requests[0] == ["y1", "y2", "y_nobook", "y_one", "y_cross"]

    first, second = outcome.rows
    assert first.hours_to_expiry == pytest.approx(240.0)
    assert first.metrics.eligible_bid_usd == pytest.approx(49.0)
    assert first.metrics.eligible_ask_usd == pytest.approx(51.0)
    assert first.metrics.eligible_usd == pytest.approx(100.0)
    assert first.score == pytest.approx(1.0)
    assert second.metrics.eligible_bid_usd == pytest.approx(96.0)
    assert second.metrics.eligible_ask_usd == pytest.approx(52.0)
    assert second.metrics.eligible_usd == pytest.approx(148.0)
    assert second.score == pytest.approx(60 / 148)
    assert dict(outcome.excluded) == {
        "no_reward": 2,
        "not_in_gamma": 1,
        "expires_soon": 1,
        "inactive": 1,
        "no_two_sided_book": 2,
        "crossed_book": 1,
    }


async def test_run_scan_saves_every_base_row_and_keeps_score_formula():
    settings = make_settings(max_spread_multiple=1)
    rewards = [
        make_reward("0xgood", rate=100, rewards_max_spread=4, rewards_min_size=10),
        make_reward("0xlowvol", rate=90, rewards_max_spread=4, rewards_min_size=10),
        make_reward("0xwide", rate=80, rewards_max_spread=4, rewards_min_size=10),
    ]
    gammas = [
        make_gamma("0xgood", clobTokenIds=json.dumps(["yg", "ng"])),
        make_gamma("0xlowvol", volume24hr=100, clobTokenIds=json.dumps(["yl", "nl"])),
        make_gamma("0xwide", clobTokenIds=json.dumps(["yw", "nw"])),
    ]
    books = {
        "yg": make_book_payload("yg", [(0.49, 100)], [(0.51, 100)]),
        "yl": make_book_payload("yl", [(0.49, 100)], [(0.51, 100)]),
        "yw": make_book_payload("yw", [(0.47, 100)], [(0.53, 100)]),
    }
    client = FakeClient(rewards, gammas, books)

    outcome = await run_scan(settings, client, now_ms=NOW)

    assert [row.market.condition_id for row in outcome.rows] == [
        "0xgood",
        "0xlowvol",
        "0xwide",
    ]
    assert outcome.rows[0].score == pytest.approx(100 / 100)
    assert outcome.rows[1].score == pytest.approx(90 / 100)
    assert outcome.rows[2].metrics.spread == pytest.approx(0.06)
    assert outcome.rows[2].metrics.eligible_usd == pytest.approx(100.0)
    assert outcome.rows[2].score == pytest.approx(80 / 100)
    conn = connect(":memory:")
    try:
        save_scan(conn, outcome)

        assert conn.execute("SELECT kept_count FROM scans").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM scan_results").fetchone()[0] == 3
    finally:
        conn.close()


def test_save_scan_stores_markets_and_ranked_results():
    conn = connect(":memory:")
    try:
        market_a = make_market("0xa", NOW + 10 * DAY_MS)
        market_b = make_market("0xb", NOW + 5 * DAY_MS)
        row_a = ScanRow(
            market=market_a,
            metrics=make_metrics([(0.49, 100)], [(0.51, 100)]),
            score=1.0,
            hours_to_expiry=240.0,
        )
        row_b = ScanRow(
            market=market_b,
            metrics=make_metrics([(0.48, 200)], [(0.52, 100)]),
            score=0.4,
            hours_to_expiry=120.0,
        )
        outcome = ScanOutcome(
            ts_ms=NOW,
            rewarded_count=5,
            rows=[row_a, row_b],
            excluded=Counter({"no_two_sided_book": 3}),
        )

        scan_id = save_scan(conn, outcome)

        assert scan_id == 1
        scan = conn.execute("SELECT * FROM scans").fetchone()
        assert (scan["id"], scan["ts_ms"], scan["rewarded_count"], scan["kept_count"]) == (
            1,
            NOW,
            5,
            2,
        )
        results = conn.execute("SELECT * FROM scan_results ORDER BY rank").fetchall()
        assert [row["rank"] for row in results] == [1, 2]
        assert [row["condition_id"] for row in results] == ["0xa", "0xb"]
        first = results[0]
        assert first["reward_daily_usd"] == pytest.approx(100.0)
        assert first["min_incentive_size"] == pytest.approx(10.0)
        assert first["max_incentive_spread"] == pytest.approx(0.04)
        assert first["midpoint"] == pytest.approx(0.50)
        assert first["spread"] == pytest.approx(0.02)
        assert first["eligible_bid_usd"] == pytest.approx(49.0)
        assert first["eligible_ask_usd"] == pytest.approx(51.0)
        assert first["competing_usd"] == pytest.approx(100.0)
        assert first["score"] == pytest.approx(1.0)
        assert first["volume_24h_usd"] == pytest.approx(10000.0)
        assert first["hours_to_expiry"] == pytest.approx(240.0)
        second = results[1]
        assert second["competing_usd"] == pytest.approx(148.0)
        assert second["score"] == pytest.approx(0.4)
        stored = {
            row["condition_id"]: market_from_row(row)
            for row in conn.execute("SELECT * FROM markets").fetchall()
        }
        assert stored == {"0xa": market_a, "0xb": market_b}
    finally:
        conn.close()


async def test_resolve_markets_reuses_fresh_scan_and_skips_expiring_soon():
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        settings = make_settings(scan_max_age_min=60)
        market_a = make_market("0xa", now + 10 * DAY_MS)
        market_expiring = make_market("0xold", now + HOUR_MS)
        market_b = make_market("0xb", now + 10 * DAY_MS)
        outcome = ScanOutcome(
            ts_ms=now - 5 * 60_000,
            rewarded_count=3,
            rows=[
                make_row(market_a, score=3.0),
                make_row(market_expiring, score=2.0),
                make_row(market_b, score=1.0),
            ],
            excluded=Counter(),
        )
        save_scan(conn, outcome)
        client = FakeClient()

        chosen = await resolve_markets(settings, client, conn, top=10, wanted=[])

        assert [market.condition_id for market in chosen] == ["0xa", "0xb"]
        assert client.reward_calls == 0
        assert client.market_requests == []

        top_only = await resolve_markets(settings, client, conn, top=1, wanted=[])

        assert [market.condition_id for market in top_only] == ["0xa"]
        assert client.reward_calls == 0
    finally:
        conn.close()


async def test_resolve_markets_rescans_when_latest_scan_is_old():
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        settings = make_settings(scan_max_age_min=60, min_liquidity_usd=0)
        old_market = make_market("0xold", now + 10 * DAY_MS)
        save_scan(
            conn,
            ScanOutcome(
                ts_ms=now - 2 * HOUR_MS,
                rewarded_count=1,
                rows=[make_row(old_market)],
                excluded=Counter(),
            ),
        )
        new_market_gamma = make_gamma(
            "0xnew",
            endDate=iso_ms(now + 10 * DAY_MS),
            clobTokenIds=json.dumps(["ynew", "nnew"]),
        )
        client = FakeClient(
            rewards=[make_reward("0xnew", rate=80, rewards_max_spread=4, rewards_min_size=10)],
            markets=[new_market_gamma],
            books={"ynew": make_book_payload("ynew", [(0.49, 100)], [(0.51, 100)])},
        )

        chosen = await resolve_markets(settings, client, conn, top=5, wanted=[])

        assert [market.condition_id for market in chosen] == ["0xnew"]
        assert client.reward_calls == 1
        scans = conn.execute("SELECT * FROM scans ORDER BY id").fetchall()
        assert len(scans) == 2
        assert scans[-1]["kept_count"] == 1
        assert scans[-1]["ts_ms"] > scans[0]["ts_ms"]
    finally:
        conn.close()


async def test_resolve_markets_accepts_wanted_ids_and_slugs_without_extra_filters():
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        gamma = make_gamma(
            "0xwanted",
            slug="wanted-market",
            endDate=iso_ms(now + HOUR_MS),
            active=False,
            liquidityNum=0,
            volume24hr=0,
        )
        reward = make_reward("0xwanted", rate=25)
        client = FakeClient(rewards=[reward], markets=[gamma], slugs={"wanted-market": gamma})

        chosen = await resolve_markets(
            make_settings(), client, conn, top=5, wanted=["0xwanted", "wanted-market", "0xwanted"]
        )

        assert [market.condition_id for market in chosen] == ["0xwanted"]
        assert chosen[0].reward_daily_usd == pytest.approx(25.0)
        assert client.market_requests == [["0xwanted"]]
        assert client.slug_requests == ["wanted-market"]
        stored = market_from_row(conn.execute("SELECT * FROM markets").fetchone())
        assert stored == chosen[0]
    finally:
        conn.close()


async def test_resolve_markets_unknown_slug_raises_naming_the_slug():
    conn = connect(":memory:")
    try:
        client = FakeClient()

        with pytest.raises(MarketSelectionError, match="does-not-exist"):
            await resolve_markets(make_settings(), client, conn, top=5, wanted=["does-not-exist"])
    finally:
        conn.close()


async def test_resolve_markets_reports_every_bad_wanted_item():
    conn = connect(":memory:")
    try:
        client = FakeClient(
            rewards=[
                make_reward("0xclosed"),
                make_reward("0xnotokens"),
                make_reward("0xnoreward", rate=0),
            ],
            markets=[
                make_gamma("0xclosed", closed=True),
                make_gamma("0xnotokens", clobTokenIds='["only-one"]'),
                make_gamma("0xnoreward"),
            ],
        )

        with pytest.raises(MarketSelectionError) as excinfo:
            await resolve_markets(
                make_settings(),
                client,
                conn,
                top=5,
                wanted=["0xclosed", "0xnotokens", "0xnoreward", "0xgone"],
            )

        message = str(excinfo.value)
        assert "0xclosed: closed" in message
        assert "0xnotokens: needs 2 tokens" in message
        assert "0xnoreward: no active reward" in message
        assert "0xgone: not found" in message
    finally:
        conn.close()


async def test_resolve_markets_raises_when_nothing_is_left():
    conn = connect(":memory:")
    try:
        client = FakeClient()

        with pytest.raises(MarketSelectionError) as excinfo:
            await resolve_markets(make_settings(), client, conn, top=5, wanted=[])

        message = str(excinfo.value)
        assert "MAX_SPREAD_MULTIPLE" in message
        assert "MIN_VOLUME_24H_USD" in message
        assert "--include-wide" in message
        assert client.reward_calls == 1
    finally:
        conn.close()


async def test_resolve_markets_saved_scan_skips_filtered_market_before_top_n():
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        settings = make_settings(scan_max_age_min=60)
        filtered_market = replace(make_market("0xfiltered", now + 10 * DAY_MS), volume_24h_usd=100)
        valid_market = make_market("0xvalid", now + 10 * DAY_MS)
        save_scan(
            conn,
            ScanOutcome(
                ts_ms=now - 5 * 60_000,
                rewarded_count=2,
                rows=[
                    make_row(filtered_market, score=10.0),
                    make_row(valid_market, score=1.0),
                ],
                excluded=Counter(),
            ),
        )
        client = FakeClient()

        chosen = await resolve_markets(settings, client, conn, top=1, wanted=[])

        assert [market.condition_id for market in chosen] == ["0xvalid"]
        assert client.reward_calls == 0

        wide_choice = await resolve_markets(
            settings, client, conn, top=1, wanted=[], include_wide=True
        )

        assert [market.condition_id for market in wide_choice] == ["0xfiltered"]
        assert client.reward_calls == 0
    finally:
        conn.close()


async def test_resolve_markets_saved_scan_skips_expired_before_top_n():
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        settings = make_settings(scan_max_age_min=60)
        expired_market = make_market("0xexpired", now + HOUR_MS)
        valid_market = make_market("0xvalid", now + 10 * DAY_MS)
        save_scan(
            conn,
            ScanOutcome(
                ts_ms=now - 5 * 60_000,
                rewarded_count=2,
                rows=[
                    make_row(expired_market, score=10.0),
                    make_row(valid_market, score=1.0),
                ],
                excluded=Counter(),
            ),
        )

        chosen = await resolve_markets(settings, FakeClient(), conn, top=1, wanted=[])

        assert [market.condition_id for market in chosen] == ["0xvalid"]
    finally:
        conn.close()


async def test_resolve_markets_none_passing_names_settings_and_flag():
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        low_market = replace(make_market("0xlow", now + 10 * DAY_MS), volume_24h_usd=10)
        save_scan(
            conn,
            ScanOutcome(
                ts_ms=now - 5 * 60_000,
                rewarded_count=1,
                rows=[make_row(low_market)],
                excluded=Counter(),
            ),
        )
        client = FakeClient()

        with pytest.raises(MarketSelectionError) as excinfo:
            await resolve_markets(
                make_settings(scan_max_age_min=60), client, conn, top=5, wanted=[]
            )

        message = str(excinfo.value)
        assert "MAX_SPREAD_MULTIPLE" in message
        assert "MIN_VOLUME_24H_USD" in message
        assert "--include-wide" in message
        assert client.reward_calls == 0
    finally:
        conn.close()


async def test_include_wide_saves_all_rows_and_default_selection_still_filters():
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        settings = make_settings(scan_max_age_min=60, min_liquidity_usd=0)
        low_volume_gamma = make_gamma(
            "0xlowvol",
            volume24hr=100,
            endDate=iso_ms(now + 10 * DAY_MS),
            clobTokenIds=json.dumps(["ylow", "nlow"]),
        )
        valid_gamma = make_gamma(
            "0xvalid",
            volume24hr=10000,
            endDate=iso_ms(now + 10 * DAY_MS),
            clobTokenIds=json.dumps(["yvalid", "nvalid"]),
        )
        client = FakeClient(
            rewards=[
                make_reward("0xlowvol", rate=100, rewards_max_spread=4, rewards_min_size=10),
                make_reward("0xvalid", rate=50, rewards_max_spread=4, rewards_min_size=10),
            ],
            markets=[low_volume_gamma, valid_gamma],
            books={
                "ylow": make_book_payload("ylow", [(0.49, 100)], [(0.51, 100)]),
                "yvalid": make_book_payload("yvalid", [(0.49, 100)], [(0.51, 100)]),
            },
        )

        wide_choice = await resolve_markets(
            settings, client, conn, top=1, wanted=[], include_wide=True
        )

        assert [market.condition_id for market in wide_choice] == ["0xlowvol"]
        assert client.reward_calls == 1
        assert conn.execute("SELECT kept_count FROM scans").fetchone()[0] == 2

        default_choice = await resolve_markets(settings, client, conn, top=1, wanted=[])

        assert [market.condition_id for market in default_choice] == ["0xvalid"]
        assert client.reward_calls == 1
    finally:
        conn.close()


async def test_resolve_markets_default_settings_drop_spread_between_one_and_two_x(monkeypatch):
    settings = isolated_default_settings(monkeypatch)
    conn = connect(":memory:")
    try:
        now = int(time.time() * 1000)
        max_spread = 0.06
        wide_market = replace(
            make_market("0xwide", now + 10 * DAY_MS), max_incentive_spread=max_spread
        )
        ok_market = replace(make_market("0xok", now + 10 * DAY_MS), max_incentive_spread=max_spread)
        wide_metrics = replace(
            make_metrics(), spread=0.09, eligible_bid_usd=50.0, eligible_ask_usd=50.0
        )
        ok_metrics = replace(
            make_metrics(), spread=max_spread, eligible_bid_usd=50.0, eligible_ask_usd=50.0
        )
        save_scan(
            conn,
            ScanOutcome(
                ts_ms=now - 5 * 60_000,
                rewarded_count=2,
                rows=[
                    make_row(wide_market, score=2.0, metrics=wide_metrics),
                    make_row(ok_market, score=1.0, metrics=ok_metrics),
                ],
                excluded=Counter(),
            ),
        )

        chosen = await resolve_markets(settings, FakeClient(), conn, top=10, wanted=[])

        assert [market.condition_id for market in chosen] == ["0xok"]
    finally:
        conn.close()


def render_scan_text(outcome, top: int, settings, width: int, include_wide: bool = False) -> str:
    console = Console(record=True, width=width, force_terminal=False)
    with console.capture() as capture:
        console.print(
            render_scan(outcome, top=top, settings=settings, include_wide=include_wide),
            soft_wrap=True,
        )
    return capture.get()


def test_render_scan_shows_caption_and_keeps_full_slug_copyable():
    long_question = "Will this very long market question be cut to about forty five characters?"
    market = replace(
        make_market("0x1", NOW + 10 * DAY_MS),
        question=long_question,
        slug="a-long-market-slug",
    )
    valid = make_row(market)
    wide_market = make_market("0xwide", NOW + 10 * DAY_MS)
    wide = make_row(wide_market, metrics=replace(make_metrics(), spread=0.2))
    low_market = replace(make_market("0xlow", NOW + 10 * DAY_MS), volume_24h_usd=100)
    low = make_row(low_market)
    outcome = ScanOutcome(
        ts_ms=NOW,
        rewarded_count=4,
        rows=[valid, wide, low],
        excluded=Counter({"no_reward": 2, "no_two_sided_book": 1}),
    )
    settings = make_settings()

    rendered = render_scan_text(outcome, 10, settings, 80)

    assert "4 rewarded" in rendered
    assert "3 passed base filters" in rendered
    assert "1 in Top N pool" in rendered
    assert "no_reward=2" in rendered
    assert "wide_spread=1" in rendered
    assert "low_volume=1" in rendered
    assert long_question not in rendered
    assert long_question[:23].rstrip() + "..." in rendered
    assert "1 a-long-market-slug" in rendered.splitlines()

    wide_rendered = render_scan_text(outcome, 2, settings, 80, include_wide=True)

    assert "3 in Top N pool" in wide_rendered
    assert "Top N filters off" in wide_rendered
    assert "1 a-long-market-slug" in wide_rendered.splitlines()
    assert "2 slug-0xwide" in wide_rendered.splitlines()


def test_render_scan_fits_80_and_120_with_large_numbers_and_long_slug():
    long_title = "A very long market title with many words that will be shortened in the table"
    long_slug = "a-very-long-market-slug-" * 8
    market = replace(
        make_market("0x1", NOW + 10 * DAY_MS),
        question=long_title,
        slug=long_slug,
        reward_daily_usd=1234.56,
        min_incentive_size=1000,
        max_incentive_spread=0.045,
        volume_24h_usd=1_234_567,
    )
    metrics = replace(
        make_metrics(),
        midpoint=0.1234,
        spread=0.0123,
        eligible_bid_usd=500_000.0,
        eligible_ask_usd=487_654.0,
    )
    row = make_row(market, score=0.3456, hours=240.0, metrics=metrics)
    outcome = ScanOutcome(
        ts_ms=NOW,
        rewarded_count=10,
        rows=[row],
        excluded=Counter({"no_reward": 2}),
    )
    settings = make_settings()

    for width in (80, 120):
        rendered = render_scan_text(outcome, 10, settings, width)
        lines = rendered.splitlines()

        assert long_title not in rendered
        assert long_title[:23].rstrip() + "..." in rendered
        assert f"1 {long_slug}" in lines
        reward_values = ["1,234.56", "1,000", "4.50", "10.0d"]
        for value in reward_values:
            assert value in rendered
        reward_line = next(line for line in lines if "1,234.56" in line)
        for value in reward_values:
            assert value in reward_line
        book_values = ["12.34", "1.23", "987,654.00", "0.3456", "1,234,567"]
        for value in book_values:
            assert value in rendered
        book_line = next(line for line in lines if "987,654.00" in line)
        for value in book_values:
            assert value in book_line


def test_render_scan_shows_market_markup_literally():
    title = "[/red] a [b]"
    market = replace(make_market("0x1", NOW + 10 * DAY_MS), question=title, slug=title)
    outcome = ScanOutcome(
        ts_ms=NOW,
        rewarded_count=1,
        rows=[make_row(market)],
        excluded=Counter(),
    )
    settings = make_settings()

    for width in (80, 120):
        rendered = render_scan_text(outcome, 10, settings, width)
        assert rendered.count(title) == 2
