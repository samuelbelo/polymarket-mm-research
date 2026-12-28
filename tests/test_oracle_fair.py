import math
from itertools import pairwise

import numpy as np
import pytest

from polymarket_mm.oracle.fair import (
    LAST_CANDLE_SEC,
    SECONDS_PER_YEAR,
    VolPoint,
    VolSurface,
    d2,
    digital_above,
    digital_above_array,
    digital_delta,
    digital_delta_array,
    ewma_realized_vol,
    fair_probability,
    last_candle_probability,
    norm_cdf,
    norm_cdf_array,
    one_touch,
    resolve_sigma,
    surface_sigma_array,
    year_fraction,
)

DAY_MS = 86_400_000
AS_OF_MS = 1_800_000_000_000
EXP_1 = AS_OF_MS + 7 * DAY_MS
EXP_2 = AS_OF_MS + 30 * DAY_MS
EXP_3 = AS_OF_MS + 60 * DAY_MS


def test_norm_cdf_known_values_and_symmetry():
    assert norm_cdf(0.0) == 0.5
    assert norm_cdf(1.959964) == pytest.approx(0.975, abs=1e-5)
    assert norm_cdf(-1.959964) == pytest.approx(0.025, abs=1e-5)
    for x in (0.1, 1.0, 2.5, 4.0, 7.0):
        assert norm_cdf(x) + norm_cdf(-x) == pytest.approx(1.0, abs=1e-14)
    assert norm_cdf(-8.0) > 0.0
    assert norm_cdf(8.0) == pytest.approx(1.0, abs=1e-14)


def test_norm_cdf_array_matches_scalar():
    grid = np.linspace(-8.0, 8.0, 1601)
    values = norm_cdf_array(grid)
    expected = np.array([norm_cdf(float(v)) for v in grid])
    assert values.shape == grid.shape
    assert float(np.max(np.abs(values - expected))) < 1e-7
    assert norm_cdf_array(np.array([-8.0, 0.0, 8.0])) == pytest.approx(
        [norm_cdf(-8.0), 0.5, norm_cdf(8.0)], abs=1e-12
    )
    assert norm_cdf_array(np.array([])).shape == (0,)


def test_year_fraction_utc_noon_et():
    # 2026-12-23 17:00 UTC and 2026-12-24 17:00 UTC (12:00 ET in December).
    now_ms = 1_798_045_200_000
    expiry_ms = 1_798_131_600_000
    assert year_fraction(now_ms, expiry_ms) == pytest.approx(1.0 / 365.0, rel=1e-12)
    assert year_fraction(now_ms, now_ms + 12 * 3600 * 1000) == pytest.approx(0.5 / 365.0, rel=1e-12)
    assert year_fraction(now_ms, now_ms) == 0.0
    assert year_fraction(expiry_ms, now_ms) == 0.0


def test_d2_and_digital_above_hand_computed():
    spot, strike, sigma, t_years = 46500.0, 46000.0, 0.6, 1.0 / 365.0
    expected_d2 = (math.log(spot / strike) - 0.5 * sigma * sigma * t_years) / (
        sigma * math.sqrt(t_years)
    )
    assert d2(spot, strike, sigma, t_years) == pytest.approx(expected_d2, rel=1e-12, abs=1e-12)
    expected_p = 0.5 * math.erfc(-expected_d2 / math.sqrt(2.0))
    assert digital_above(spot, strike, sigma, t_years) == pytest.approx(
        expected_p, rel=1e-12, abs=1e-12
    )
    assert digital_above(spot, strike, sigma, t_years) == pytest.approx(0.628746, abs=1e-6)


def test_digital_above_atm_below_half():
    sigma, t_years = 0.5, 0.25
    p_atm = digital_above(100.0, 100.0, sigma, t_years)
    assert 0.0 < p_atm < 0.5
    d2_atm = -0.5 * sigma * math.sqrt(t_years)
    expected = 0.5 * math.erfc(-d2_atm / math.sqrt(2.0))
    assert p_atm == pytest.approx(expected, rel=1e-12)


def test_digital_above_monotonic_in_spot_and_strike():
    sigma, t_years = 0.6, 1.0 / 30.0
    spots = [44000.0, 45000.0, 46000.0, 47000.0, 48000.0]
    spot_probs = [digital_above(s, 46000.0, sigma, t_years) for s in spots]
    assert all(a < b for a, b in pairwise(spot_probs))
    strikes = [44000.0, 45000.0, 46000.0, 47000.0, 48000.0]
    strike_probs = [digital_above(46000.0, k, sigma, t_years) for k in strikes]
    assert all(a > b for a, b in pairwise(strike_probs))


def test_digital_above_limits_and_errors():
    assert digital_above(101.0, 100.0, 0.5, 0.0) == 1.0
    assert digital_above(100.0, 100.0, 0.5, 0.0) == 0.0
    assert digital_above(99.0, 100.0, 0.5, 0.0) == 0.0
    assert digital_above(101.0, 100.0, 0.0, 1.0) == 1.0
    assert digital_above(100.0, 100.0, 0.0, 1.0) == 0.0
    assert digital_above(99.0, 100.0, 0.0, 1.0) == 0.0
    assert digital_above(101.0, 100.0, 0.5, -0.1) == 1.0
    assert digital_above(99.0, 100.0, 0.5, -0.1) == 0.0

    low_sigma = digital_above(46500.0, 46000.0, 0.05, 1.0 / 365.0)
    high_sigma = digital_above(46500.0, 46000.0, 5.0, 1.0 / 365.0)
    assert low_sigma > 0.99
    assert 0.4 < high_sigma < 0.5
    assert abs(high_sigma - 0.5) < abs(low_sigma - 0.5)

    for spot, strike in ((0.0, 100.0), (-1.0, 100.0), (100.0, 0.0), (100.0, -5.0)):
        with pytest.raises(ValueError):
            digital_above(spot, strike, 0.5, 0.1)
        with pytest.raises(ValueError):
            d2(spot, strike, 0.5, 0.1)
    with pytest.raises(ValueError):
        d2(100.0, 100.0, 0.0, 0.1)
    with pytest.raises(ValueError):
        d2(100.0, 100.0, 0.5, 0.0)


def test_digital_above_array_matches_scalar():
    spots = np.array([90.0, 100.0, 110.0, 46500.0])
    sigmas = np.array([0.5, 0.6, 0.7, 0.0])
    times = np.array([1.0 / 365.0, 0.0, 0.2, 0.1])
    strike = 100.0
    got = digital_above_array(spots, strike, sigmas, times)
    expected = np.array(
        [
            digital_above(float(s), strike, float(v), float(t))
            for s, v, t in zip(spots, sigmas, times, strict=True)
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)
    assert got[1] == 0.0
    assert got[3] == 1.0

    strike = 100.0
    grid_spots = np.linspace(90.0, 110.0, 11)
    grid_times = np.array([0.0, 0.01])
    broadcast = digital_above_array(grid_spots[:, None], strike, 0.6, grid_times[None, :])
    assert broadcast.shape == (11, 2)
    for row, spot in enumerate(grid_spots):
        for col, t_years in enumerate(grid_times):
            assert broadcast[row, col] == pytest.approx(
                digital_above(float(spot), strike, 0.6, float(t_years)), abs=1e-12
            )

    tied = digital_above_array(np.array([100.0]), 100.0, 0.5, np.array([0.0]))
    assert tied.tolist() == [0.0]

    with pytest.raises(ValueError):
        digital_above_array(np.array([100.0, 0.0]), 100.0, 0.5, np.array([0.1, 0.1]))
    with pytest.raises(ValueError):
        digital_above_array(np.array([100.0]), 0.0, 0.5, np.array([0.1]))


def test_digital_delta_matches_finite_difference():
    spot, strike, sigma, t_years = 46500.0, 46000.0, 0.6, 1.0 / 365.0
    bump = spot * 1e-6
    up = digital_above(spot + bump, strike, sigma, t_years)
    down = digital_above(spot - bump, strike, sigma, t_years)
    numeric = (up - down) / (2.0 * bump)
    delta = digital_delta(spot, strike, sigma, t_years)
    assert delta > 0.0
    assert delta == pytest.approx(numeric, rel=1e-5, abs=1e-9)
    assert digital_delta(spot, strike, sigma, 0.0) == 0.0
    assert digital_delta(spot, strike, 0.0, t_years) == 0.0
    assert digital_delta(spot, strike, sigma, -0.1) == 0.0
    with pytest.raises(ValueError):
        digital_delta(0.0, strike, sigma, t_years)
    with pytest.raises(ValueError):
        digital_delta(spot, 0.0, sigma, t_years)


def test_vol_surface_recovers_node_and_interpolates_smile():
    points = [
        VolPoint(EXP_1, 90.0, 100.0, 0.70),
        VolPoint(EXP_1, 100.0, 100.0, 0.60),
        VolPoint(EXP_1, 110.0, 100.0, 0.65),
    ]
    surface = VolSurface(points, AS_OF_MS)
    assert not surface.empty
    assert surface.sigma(100.0, 100.0, AS_OF_MS, EXP_1) == pytest.approx(0.60, abs=1e-12)

    k_low = math.log(90.0 / 100.0)
    k_mid = 0.0
    k_high = math.log(110.0 / 100.0)
    strike_1 = 100.0 * math.exp(0.5 * (k_low + k_mid))
    strike_2 = 100.0 * math.exp(0.5 * (k_mid + k_high))
    assert surface.sigma(strike_1, 100.0, AS_OF_MS, EXP_1) == pytest.approx(0.65, abs=1e-12)
    assert surface.sigma(strike_2, 100.0, AS_OF_MS, EXP_1) == pytest.approx(0.625, abs=1e-12)


def test_vol_surface_flat_extrapolation_and_duplicates():
    points = [
        VolPoint(EXP_1, 90.0, 100.0, 0.70),
        VolPoint(EXP_1, 100.0, 100.0, 0.60),
        VolPoint(EXP_1, 110.0, 100.0, 0.65),
    ]
    surface = VolSurface(points, AS_OF_MS)
    assert surface.sigma(50.0, 100.0, AS_OF_MS, EXP_1) == pytest.approx(0.70, abs=1e-12)
    assert surface.sigma(200.0, 100.0, AS_OF_MS, EXP_1) == pytest.approx(0.65, abs=1e-12)

    duplicates = VolSurface(
        [
            VolPoint(EXP_1, 100.0, 100.0, 0.50),
            VolPoint(EXP_1, 100.0, 100.0, 0.70),
        ],
        AS_OF_MS,
    )
    assert duplicates.sigma(100.0, 100.0, AS_OF_MS, EXP_1) == pytest.approx(0.60, abs=1e-12)


def test_vol_surface_filters_invalid_points_and_handles_empty():
    invalid = [
        VolPoint(EXP_1, 100.0, 100.0, 0.0),
        VolPoint(EXP_1, 100.0, 100.0, -0.2),
        VolPoint(EXP_1, 100.0, 0.0, 0.5),
        VolPoint(EXP_1, 100.0, -1.0, 0.5),
        VolPoint(EXP_1, 0.0, 100.0, 0.5),
        VolPoint(AS_OF_MS, 100.0, 100.0, 0.5),
        VolPoint(AS_OF_MS - 1, 100.0, 100.0, 0.5),
    ]
    surface = VolSurface(invalid, AS_OF_MS)
    assert surface.empty
    assert surface.sigma(100.0, 100.0, AS_OF_MS, EXP_1) is None
    assert VolSurface([], AS_OF_MS).sigma(100.0, 100.0, AS_OF_MS, EXP_1) is None

    valid = VolSurface([VolPoint(EXP_1, 100.0, 100.0, 0.6)], AS_OF_MS)
    assert not valid.empty
    assert valid.sigma(100.0, 100.0, AS_OF_MS, AS_OF_MS) is None
    assert valid.sigma(100.0, 100.0, AS_OF_MS, AS_OF_MS - 1) is None


def test_vol_surface_total_variance_interpolates_in_time():
    points = [
        VolPoint(EXP_1, 100.0, 100.0, 0.5),
        VolPoint(EXP_2, 100.0, 100.0, 0.8),
    ]
    surface = VolSurface(points, AS_OF_MS)
    target = AS_OF_MS + 15 * DAY_MS
    t_1 = 7.0 * DAY_MS / 1000.0 / SECONDS_PER_YEAR
    t_2 = 30.0 * DAY_MS / 1000.0 / SECONDS_PER_YEAR
    t_target = 15.0 * DAY_MS / 1000.0 / SECONDS_PER_YEAR
    w_1 = 0.5 * 0.5 * t_1
    w_2 = 0.8 * 0.8 * t_2
    weight = (t_target - t_1) / (t_2 - t_1)
    expected = math.sqrt((w_1 + (w_2 - w_1) * weight) / t_target)
    got = surface.sigma(100.0, 100.0, AS_OF_MS, target)
    assert got == pytest.approx(expected, rel=1e-12)
    # Total variance interpolation differs from linear-in-vol interpolation.
    linear_vol = 0.5 + (0.8 - 0.5) * weight
    assert abs(got - linear_vol) > 0.1

    assert surface.sigma(100.0, 100.0, AS_OF_MS, AS_OF_MS + 2 * DAY_MS) == pytest.approx(
        0.5, abs=1e-12
    )
    assert surface.sigma(100.0, 100.0, AS_OF_MS, EXP_2) == pytest.approx(0.8, abs=1e-12)
    assert surface.sigma(100.0, 100.0, AS_OF_MS, AS_OF_MS + 45 * DAY_MS) == pytest.approx(
        0.8, abs=1e-12
    )

    multi = VolSurface(
        [
            VolPoint(EXP_1, 100.0, 100.0, 0.5),
            VolPoint(EXP_2, 100.0, 100.0, 0.8),
            VolPoint(EXP_3, 100.0, 100.0, 0.9),
        ],
        AS_OF_MS,
    )
    assert multi.sigma(100.0, 100.0, AS_OF_MS, EXP_2) == pytest.approx(0.8, abs=1e-12)
    assert multi.sigma(100.0, 100.0, AS_OF_MS, EXP_3) == pytest.approx(0.9, abs=1e-12)


def test_vol_surface_scale_and_negative_forward_variance():
    surface = VolSurface(
        [
            VolPoint(EXP_1, 100.0, 100.0, 0.5),
            VolPoint(EXP_2, 100.0, 100.0, 0.8),
        ],
        AS_OF_MS,
    )
    target = AS_OF_MS + 15 * DAY_MS
    base = surface.sigma(100.0, 100.0, AS_OF_MS, target)
    stressed = surface.sigma(100.0, 100.0, AS_OF_MS, target, scale=1.1)
    assert base is not None
    assert stressed == pytest.approx(base * 1.1, rel=1e-12)
    assert surface.sigma(100.0, 100.0, AS_OF_MS, AS_OF_MS + 2 * DAY_MS, scale=1.1) == pytest.approx(
        0.55, abs=1e-12
    )

    arbitrage = VolSurface(
        [
            VolPoint(EXP_1, 100.0, 100.0, 0.9),
            VolPoint(EXP_2, 100.0, 100.0, 0.3),
        ],
        AS_OF_MS,
    )
    # w1 = 0.81 * 7 days exceeds w2 = 0.09 * 30 days, so forward variance is negative.
    closer_to_first = arbitrage.sigma(100.0, 100.0, AS_OF_MS, AS_OF_MS + 15 * DAY_MS)
    closer_to_second = arbitrage.sigma(100.0, 100.0, AS_OF_MS, AS_OF_MS + 25 * DAY_MS)
    assert closer_to_first == pytest.approx(0.9, abs=1e-12)
    assert closer_to_second == pytest.approx(0.3, abs=1e-12)


def test_ewma_realized_vol_constant_returns():
    growth = 1.001
    closes = [100.0 * growth**i for i in range(12)]
    expected = abs(math.log(growth)) * math.sqrt(SECONDS_PER_YEAR / 60.0)
    assert ewma_realized_vol(closes) == pytest.approx(expected, rel=1e-12)
    expected_five_minutes = abs(math.log(growth)) * math.sqrt(SECONDS_PER_YEAR / 300.0)
    got_five_minutes = ewma_realized_vol(closes, bar_sec=300.0)
    assert got_five_minutes == pytest.approx(expected_five_minutes, rel=1e-12)

    falling = [100.0 / growth**i for i in range(12)]
    assert ewma_realized_vol(falling) == pytest.approx(expected, rel=1e-12)


def test_ewma_realized_vol_weights_recent_and_skips_invalid():
    big_late = [100.0, 100.0 * math.exp(0.001), 100.0 * math.exp(0.001 + 0.02)]
    big_early = [100.0, 100.0 * math.exp(0.02), 100.0 * math.exp(0.02 + 0.001)]
    assert ewma_realized_vol(big_late) > ewma_realized_vol(big_early)

    assert ewma_realized_vol([]) is None
    assert ewma_realized_vol([100.0]) is None
    assert ewma_realized_vol([100.0, 101.0]) is None
    with_invalid = [0.0, -1.0, 100.0, 101.0, 102.0]
    clean = [100.0, 101.0, 102.0]
    assert ewma_realized_vol(with_invalid) == pytest.approx(ewma_realized_vol(clean), rel=1e-12)
    with pytest.raises(ValueError):
        ewma_realized_vol(clean, bar_sec=0.0)
    with pytest.raises(ValueError):
        ewma_realized_vol(clean, halflife_bars=-1.0)


def test_resolve_sigma_preference_order():
    surface = VolSurface([VolPoint(EXP_1, 100.0, 100.0, 0.6)], AS_OF_MS)
    result = resolve_sigma(surface, 0.9, 100.0, 100.0, AS_OF_MS, EXP_1)
    assert result is not None
    assert result[0] == pytest.approx(0.6, abs=1e-12)
    assert result[1] == "deribit"

    scaled = resolve_sigma(surface, 0.9, 100.0, 100.0, AS_OF_MS, EXP_1, scale=1.1)
    assert scaled is not None
    assert scaled[0] == pytest.approx(0.66, abs=1e-12)
    assert scaled[1] == "deribit"

    empty = VolSurface([], AS_OF_MS)
    fallback = resolve_sigma(empty, 0.9, 100.0, 100.0, AS_OF_MS, EXP_1, scale=1.1)
    assert fallback is not None
    assert fallback[0] == pytest.approx(0.99, abs=1e-12)
    assert fallback[1] == "realized"

    no_surface = resolve_sigma(None, 0.9, 100.0, 100.0, AS_OF_MS, EXP_1)
    assert no_surface is not None
    assert no_surface[0] == pytest.approx(0.9, abs=1e-12)
    assert no_surface[1] == "realized"

    expired = resolve_sigma(surface, 0.9, 100.0, 100.0, EXP_1, EXP_1)
    assert expired is not None
    assert expired[0] == pytest.approx(0.9, abs=1e-12)
    assert expired[1] == "realized"

    assert resolve_sigma(None, None, 100.0, 100.0, AS_OF_MS, EXP_1) is None
    assert resolve_sigma(empty, None, 100.0, 100.0, AS_OF_MS, EXP_1) is None


def test_last_candle_probability_formula_and_limits():
    assert last_candle_probability(100.0, 100.0, 30.0, 0.6) == pytest.approx(0.5, abs=1e-12)

    last_price, strike, seconds, sigma, half_spread = 101.0, 100.0, 20.0, 0.8, 0.001
    deviation = math.sqrt(sigma * sigma * seconds / SECONDS_PER_YEAR + half_spread * half_spread)
    z = math.log(last_price / strike) / deviation
    expected = 0.5 * math.erfc(-z / math.sqrt(2.0))
    got = last_candle_probability(last_price, strike, seconds, sigma, half_spread_frac=half_spread)
    assert got == pytest.approx(expected, rel=1e-12)

    assert last_candle_probability(101.0, 100.0, 30.0, 0.0) == 1.0
    assert last_candle_probability(99.0, 100.0, 30.0, 0.0) == 0.0
    assert last_candle_probability(100.0, 100.0, 30.0, 0.0) == 0.0
    assert last_candle_probability(101.0, 100.0, 0.0, 0.6) == 1.0
    assert last_candle_probability(100.0, 100.0, 0.0, 0.6) == 0.0
    assert last_candle_probability(99.0, 100.0, -5.0, 0.6) == 0.0
    assert last_candle_probability(101.0, 100.0, -5.0, 0.6) == 1.0

    no_spread = last_candle_probability(100.1, 100.0, 0.0, 0.6)
    narrow = last_candle_probability(100.1, 100.0, 0.0, 0.6, half_spread_frac=0.001)
    wide = last_candle_probability(100.1, 100.0, 0.0, 0.6, half_spread_frac=0.01)
    assert no_spread == 1.0
    assert 0.5 < wide < narrow < no_spread
    assert last_candle_probability(100.0, 100.0, 0.0, 0.6, half_spread_frac=0.002) == (
        pytest.approx(0.5, abs=1e-12)
    )
    expired_with_spread = last_candle_probability(100.1, 100.0, -5.0, 0.6, half_spread_frac=0.001)
    assert expired_with_spread == pytest.approx(narrow, rel=1e-12)

    with pytest.raises(ValueError):
        last_candle_probability(0.0, 100.0, 30.0, 0.6)
    with pytest.raises(ValueError):
        last_candle_probability(100.0, 0.0, 30.0, 0.6)


def test_fair_probability_switches_at_sixty_seconds():
    spot, strike, sigma = 46500.0, 46000.0, 0.6
    now_ms = 1_798_045_200_000

    far_expected = digital_above(spot, strike, sigma, 120.0 / SECONDS_PER_YEAR)
    far = fair_probability(
        spot,
        strike,
        now_ms,
        now_ms + 120_000,
        sigma,
        sigma_short=1.2,
        last_price=100.0,
        half_spread_frac=0.01,
    )
    assert far == pytest.approx(far_expected, rel=1e-12)

    assert LAST_CANDLE_SEC == 60.0
    boundary = fair_probability(spot, strike, now_ms, now_ms + 60_000, sigma)
    assert boundary == pytest.approx(
        digital_above(spot, strike, sigma, 60.0 / SECONDS_PER_YEAR), rel=1e-12
    )

    near_expected = last_candle_probability(46510.0, strike, 59.999, 1.1, half_spread_frac=0.002)
    near = fair_probability(
        spot,
        strike,
        now_ms,
        now_ms + 59_999,
        sigma,
        sigma_short=1.1,
        last_price=46510.0,
        half_spread_frac=0.002,
    )
    assert near == pytest.approx(near_expected, rel=1e-12)

    defaults = fair_probability(spot, strike, now_ms, now_ms + 59_999, sigma)
    assert defaults == pytest.approx(
        last_candle_probability(spot, strike, 59.999, sigma), rel=1e-12
    )

    assert fair_probability(spot, strike, now_ms, now_ms, sigma, last_price=46001.0) == 1.0
    assert fair_probability(spot, strike, now_ms, now_ms, sigma, last_price=46000.0) == 0.0
    assert fair_probability(spot, strike, now_ms, now_ms - 1000, sigma, last_price=45999.0) == 0.0
    assert fair_probability(46001.0, 46000.0, now_ms, now_ms, sigma) == 1.0
    assert fair_probability(46000.0, 46000.0, now_ms, now_ms, sigma) == 0.0

    with pytest.raises(ValueError):
        fair_probability(0.0, strike, now_ms, now_ms + 120_000, sigma)
    with pytest.raises(ValueError):
        fair_probability(spot, strike, now_ms, now_ms + 120_000, sigma, last_price=0.0)


def test_one_touch_already_touched_and_expired_limits():
    assert one_touch(100.0, 110.0, 0.6, 0.1, direction="up", running_extreme=110.0) == 1.0
    assert one_touch(100.0, 110.0, 0.6, 0.1, direction="up", running_extreme=112.0) == 1.0
    assert one_touch(100.0, 90.0, 0.6, 0.1, direction="down", running_extreme=90.0) == 1.0
    assert one_touch(100.0, 90.0, 0.6, 0.1, direction="down", running_extreme=88.0) == 1.0
    assert one_touch(100.0, 110.0, 0.0, 0.0, direction="up", running_extreme=112.0) == 1.0
    assert one_touch(100.0, 90.0, 0.0, 0.0, direction="down", running_extreme=88.0) == 1.0
    assert one_touch(110.0, 110.0, 0.6, 0.1, direction="up") == 1.0
    assert one_touch(115.0, 110.0, 0.6, 0.1, direction="up") == 1.0
    assert one_touch(90.0, 90.0, 0.6, 0.1, direction="down") == 1.0
    assert one_touch(85.0, 90.0, 0.6, 0.1, direction="down") == 1.0

    assert one_touch(100.0, 110.0, 0.6, 0.0, direction="up") == 0.0
    assert one_touch(100.0, 110.0, 0.6, -0.1, direction="up") == 0.0
    assert one_touch(100.0, 110.0, 0.0, 0.1, direction="up") == 0.0
    assert one_touch(100.0, 90.0, 0.6, 0.0, direction="down") == 0.0
    assert one_touch(100.0, 90.0, 0.0, 0.1, direction="down") == 0.0
    short_of_barrier = one_touch(100.0, 110.0, 0.6, 0.1, direction="up", running_extreme=105.0)
    assert 0.0 < short_of_barrier < 1.0

    with pytest.raises(ValueError):
        one_touch(0.0, 110.0, 0.6, 0.1, direction="up")
    with pytest.raises(ValueError):
        one_touch(100.0, 0.0, 0.6, 0.1, direction="down")
    with pytest.raises(ValueError):
        one_touch(100.0, 110.0, 0.6, 0.1, direction="sideways")


def test_one_touch_matches_reflection_formula():
    spot, sigma, t_years = 100.0, 0.5, 0.05
    vol_sqrt_t = sigma * math.sqrt(t_years)
    half_var = 0.5 * sigma * sigma * t_years

    barrier_up = 108.0
    b_up = math.log(barrier_up / spot)
    expected_up = 0.5 * math.erfc(-((-b_up - half_var) / vol_sqrt_t) / math.sqrt(2.0))
    expected_up += (
        math.exp(-b_up) * 0.5 * math.erfc(-((-b_up + half_var) / vol_sqrt_t) / math.sqrt(2.0))
    )
    assert one_touch(spot, barrier_up, sigma, t_years, direction="up") == pytest.approx(
        expected_up, rel=1e-12
    )

    barrier_down = 92.0
    b_down = math.log(barrier_down / spot)
    expected_down = 0.5 * math.erfc(-((b_down + half_var) / vol_sqrt_t) / math.sqrt(2.0))
    expected_down += (
        (spot / barrier_down)
        * 0.5
        * math.erfc(-((b_down - half_var) / vol_sqrt_t) / math.sqrt(2.0))
    )
    assert one_touch(spot, barrier_down, sigma, t_years, direction="down") == pytest.approx(
        expected_down, rel=1e-12
    )


def test_one_touch_monotonic_and_bounds():
    sigma, t_years = 0.6, 0.05
    up_probs = [
        one_touch(spot, 110.0, sigma, t_years, direction="up")
        for spot in (100.0, 102.0, 104.0, 106.0, 108.0)
    ]
    assert all(a < b for a, b in pairwise(up_probs))
    down_probs = [
        one_touch(spot, 90.0, sigma, t_years, direction="down")
        for spot in (100.0, 98.0, 96.0, 94.0, 92.0)
    ]
    assert all(a < b for a, b in pairwise(down_probs))
    for prob in up_probs + down_probs:
        assert 0.0 <= prob <= 1.0
    assert one_touch(100.0, 110.0, 0.6, 1e-8, direction="up") < 1e-9
    assert one_touch(100.0, 90.0, 0.6, 1e-8, direction="down") < 1e-9


def test_one_touch_at_least_digital_probability():
    spot, sigma, t_years = 100.0, 0.6, 1.0 / 52.0
    up = one_touch(spot, 108.0, sigma, t_years, direction="up")
    up_digital = digital_above(spot, 108.0, sigma, t_years)
    assert up > up_digital
    down = one_touch(spot, 93.0, sigma, t_years, direction="down")
    down_digital = 1.0 - digital_above(spot, 93.0, sigma, t_years)
    assert down > down_digital


def _monte_carlo_touch(
    spot: float,
    barrier: float,
    sigma: float,
    t_years: float,
    direction: str,
    *,
    steps: int,
    paths: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    dt = t_years / steps
    drift = -0.5 * sigma * sigma * dt
    shock = sigma * math.sqrt(dt)
    log_path = np.zeros(paths, dtype=np.float64)
    hit = np.zeros(paths, dtype=bool)
    log_barrier = math.log(barrier / spot)
    for _ in range(steps):
        log_path += drift + shock * rng.standard_normal(paths)
        if direction == "up":
            hit |= log_path >= log_barrier
        else:
            hit |= log_path <= log_barrier
    return float(hit.mean())


def test_one_touch_matches_monte_carlo():
    spot, sigma, t_years = 100.0, 0.6, 1.0 / 52.0
    spread = math.exp(1.5 * sigma * math.sqrt(t_years))
    up_barrier = spot * spread
    down_barrier = spot / spread
    up_sim = _monte_carlo_touch(
        spot, up_barrier, sigma, t_years, "up", steps=600, paths=25_000, seed=20261224
    )
    down_sim = _monte_carlo_touch(
        spot, down_barrier, sigma, t_years, "down", steps=600, paths=25_000, seed=20261225
    )
    assert one_touch(spot, up_barrier, sigma, t_years, direction="up") == pytest.approx(
        up_sim, abs=0.02
    )
    assert one_touch(spot, down_barrier, sigma, t_years, direction="down") == pytest.approx(
        down_sim, abs=0.02
    )


def test_digital_delta_array_matches_scalar_and_limits():
    spots = np.array([90.0, 100.0, 110.0, 46500.0])
    sigmas = np.array([0.5, 0.6, 0.7, 0.0])
    times = np.array([1.0 / 365.0, 0.0, 0.2, 0.1])
    strike = 100.0
    got = digital_delta_array(spots, strike, sigmas, times)
    expected = np.array(
        [
            digital_delta(float(s), strike, float(v), float(t))
            for s, v, t in zip(spots, sigmas, times, strict=True)
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    assert got[1] == 0.0
    assert got[3] == 0.0

    grid_spots = np.linspace(90.0, 110.0, 11)
    grid_times = np.array([0.0, 0.01])
    broadcast = digital_delta_array(grid_spots[:, None], strike, 0.6, grid_times[None, :])
    assert broadcast.shape == (11, 2)
    for row, spot in enumerate(grid_spots):
        for col, t_years in enumerate(grid_times):
            assert broadcast[row, col] == pytest.approx(
                digital_delta(float(spot), strike, 0.6, float(t_years)), abs=1e-12
            )
    with pytest.raises(ValueError):
        digital_delta_array(np.array([100.0, 0.0]), 100.0, 0.5, np.array([0.1, 0.1]))
    with pytest.raises(ValueError):
        digital_delta_array(np.array([100.0]), 0.0, 0.5, np.array([0.1]))


def test_surface_sigma_array_matches_scalar():
    points = [
        VolPoint(EXP_1, 90.0, 100.0, 0.70),
        VolPoint(EXP_1, 100.0, 100.0, 0.60),
        VolPoint(EXP_1, 110.0, 100.0, 0.65),
        VolPoint(EXP_2, 90.0, 100.0, 0.80),
        VolPoint(EXP_2, 100.0, 100.0, 0.75),
        VolPoint(EXP_2, 110.0, 100.0, 0.78),
    ]
    surface = VolSurface(points, AS_OF_MS)
    spots = np.array([88.0, 95.0, 100.0, 104.0, 112.0])
    for expiry in (EXP_1, AS_OF_MS + 15 * DAY_MS, EXP_2, EXP_3):
        for scale in (1.0, 0.9, 1.1):
            got = surface_sigma_array(surface, 100.0, spots, AS_OF_MS, expiry, scale=scale)
            expected = np.array(
                [surface.sigma(100.0, float(spot), AS_OF_MS, expiry, scale=scale) for spot in spots]
            )
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    arbitrage_points = [
        VolPoint(EXP_1, 100.0, 100.0, 1.0),
        VolPoint(EXP_2, 100.0, 100.0, 0.2),
    ]
    arbitrage = VolSurface(arbitrage_points, AS_OF_MS)
    target = AS_OF_MS + 15 * DAY_MS
    got = surface_sigma_array(arbitrage, 100.0, spots, AS_OF_MS, target)
    expected = np.array([arbitrage.sigma(100.0, float(spot), AS_OF_MS, target) for spot in spots])
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    empty = VolSurface([], AS_OF_MS)
    assert np.all(np.isnan(surface_sigma_array(empty, 100.0, spots, AS_OF_MS, EXP_1)))
    expired = surface_sigma_array(surface, 100.0, spots, AS_OF_MS, AS_OF_MS)
    assert np.all(np.isnan(expired))
    with pytest.raises(ValueError):
        surface_sigma_array(surface, 100.0, np.array([0.0]), AS_OF_MS, EXP_1)
    with pytest.raises(ValueError):
        surface_sigma_array(surface, 0.0, spots, AS_OF_MS, EXP_1)
