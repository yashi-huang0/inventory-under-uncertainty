from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from invopt import data
from invopt.forecast import FACTORIES, History, assert_no_lookahead, build_forecaster
from invopt.forecast.classical import (
    classical,
    croston_rate,
    daily_sigma,
    moving_average_rate,
    seasonal_naive_totals,
    tsb_rate,
    weekday_window_factor,
    window_totals,
)

TAUS = (0.5, 0.9, 0.99)
SERIES = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 6.0, 0.0])[:, None]


def make_history(demand: np.ndarray, depts: list[str] | None = None) -> History:
    demand = np.asarray(demand, dtype=float)
    n_days, n_items = demand.shape
    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")
    items = pd.DataFrame({"dept_id": depts or ["FOODS_1"] * n_items})
    return History(demand, np.ones_like(demand), dates, pd.DataFrame(index=dates), items)


def negbin_demand(seed: int, n_days: int, means: list[float], ratio: float) -> np.ndarray:
    """Independent negative binomial days with the given means and variance-to-mean ratio."""
    rng = np.random.default_rng(seed)
    mean = np.asarray(means, dtype=float)
    return rng.negative_binomial(mean / (ratio - 1.0), 1.0 / ratio, size=(n_days, mean.size)) * 1.0


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    raw = data.make_synthetic_m5(
        tmp_path_factory.mktemp("raw"),
        n_items=10,
        n_days=240,
        seed=7,
        dept_ids=("FOODS_1", "FOODS_2"),
    )
    return History.from_subset(data.load_m5(raw))


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_every_registered_forecaster_keeps_the_interface_and_reads_no_future(name, history):
    forecaster = build_forecaster(name)
    quantiles = forecaster(history, 200, 3, TAUS)

    assert quantiles.shape == (len(TAUS), 40, 10)
    assert np.isfinite(quantiles).all()
    assert (quantiles >= 0).all()
    assert (np.diff(quantiles, axis=0) >= -1e-9).all()  # higher level, higher quantile
    assert quantiles[-1].sum() > 0
    assert_no_lookahead(forecaster, history, 200, 3, TAUS)


def test_moving_average_and_sigma_start_at_the_first_sale():
    rng = np.random.default_rng(0)
    demand = rng.poisson(4.0, size=(60, 2)).astype(float) + 1.0
    demand[:20, 1] = 0.0  # item 1 launches on day 20

    rate = moving_average_rate(demand, window=28)
    np.testing.assert_allclose(rate[0], 0.0)
    np.testing.assert_allclose(rate[40, 0], demand[12:40, 0].mean())
    np.testing.assert_allclose(rate[40, 1], demand[20:40, 1].mean())  # 20 active days, not 28
    np.testing.assert_allclose(rate[10, 1], 0.0)

    sigma = daily_sigma(demand, window=28)
    np.testing.assert_allclose(sigma[40, 0], demand[12:40, 0].std(ddof=1))
    np.testing.assert_allclose(sigma[40, 1], demand[20:40, 1].std(ddof=1))
    np.testing.assert_allclose(sigma[21, 1], 0.0)  # one active day so far


def test_croston_by_hand():
    rate = croston_rate(SERIES, alpha=0.5)[:, 0]
    # First sale of 4 on day 2: one sale in 1, 2, 3 days. Second sale of 2 on day 5 fixes the
    # interval at 3 and smooths the size to 3. Third sale of 6 on day 7: interval 2.5, size 4.5.
    np.testing.assert_allclose(rate, [0, 0, 0, 4, 2, 4 / 3, 1, 1, 4.5 / 2.5])


def test_tsb_by_hand():
    rate = tsb_rate(SERIES, alpha=0.5, beta=0.5)[:, 0]
    # Probability: 1 after the first sale, halved on each day without one, pulled halfway to 1
    # on a day with one. Size as in Croston.
    np.testing.assert_allclose(rate, [0, 0, 0, 4, 2, 1, 3 * 0.625, 3 * 0.3125, 4.5 * 0.65625])


def test_tsb_decays_through_a_run_of_zeros_and_croston_does_not():
    demand = np.r_[np.tile([3.0, 0.0], 40), np.zeros(60)][:, None]
    croston, tsb = croston_rate(demand)[:, 0], tsb_rate(demand)[:, 0]

    assert croston[80] == pytest.approx(1.5, rel=0.05)  # 3 units every second day
    assert tsb[80] == pytest.approx(1.5, rel=0.1)
    assert croston[-1] == croston[80]
    assert tsb[-1] < 0.01 * tsb[80]
    for bad in ({"alpha": 0.0}, {"alpha": 1.5}):
        with pytest.raises(ValueError, match="alpha"):
            croston_rate(demand, **bad)
    with pytest.raises(ValueError, match="beta"):
        tsb_rate(demand, beta=0.0)


def test_seasonal_naive_totals_take_the_latest_week_with_those_weekdays():
    demand = np.arange(1.0, 31.0)[:, None] * np.array([[1.0, 10.0]])
    demand[:5, 1] = 0.0  # item 1 launches on day 5

    short = seasonal_naive_totals(demand, horizon=3)
    np.testing.assert_allclose(short[20], demand[13:16].sum(axis=0))
    assert np.isnan(short[6, 0])  # days -1 to 1 are not all in the data
    assert np.isfinite(short[7, 0]) and np.isnan(short[11, 1])  # day 4 is before the launch
    assert np.isfinite(short[12, 1])

    long = seasonal_naive_totals(demand, horizon=9)
    # Steps 0 to 6 come from one week back, steps 7 and 8 from two weeks back: all before day 20.
    expected = demand[13:20].sum(axis=0) + demand[13:15].sum(axis=0)
    np.testing.assert_allclose(long[20], expected)

    totals = window_totals(demand, 3)
    np.testing.assert_allclose(totals[27], demand[27:30].sum(axis=0))
    assert np.isnan(totals[28:]).all()


def test_weekday_factor_recovers_a_planted_department_pattern():
    pattern_a = np.array([2.0, 1.5, 1.0, 0.5, 0.5, 0.5, 1.0])
    pattern_b = np.ones(7)
    n_days, test_start, horizon = 140, 112, 3
    weekday = np.arange(n_days) % 7
    demand = np.column_stack(
        [10 * pattern_a[weekday], 4 * pattern_a[weekday], 7 * pattern_b[weekday]]
    )
    history = make_history(demand, ["FOODS_1", "FOODS_1", "FOODS_2"])

    factor = weekday_window_factor(history, test_start, horizon, weeks=8)
    assert factor.shape == (n_days, 3)
    for day in (0, 50, test_start, n_days - 1):  # the last window runs past the data
        days = (day + np.arange(horizon)) % 7
        np.testing.assert_allclose(factor[day, :2], pattern_a[days].sum() / pattern_a.mean())
        np.testing.assert_allclose(factor[day, 2], horizon)

    # With the index, a moving average forecasts this demand exactly.
    exact = classical("moving_average", "poisson", weekday_index=True)
    plain = classical("moving_average", "poisson")
    actual = window_totals(np.vstack([demand, demand[:7]]), horizon)[test_start:n_days]
    assert np.abs(exact(history, test_start, horizon, [0.5])[0] - actual).max() <= 1.0
    assert np.abs(plain(history, test_start, horizon, [0.5])[0] - actual)[:, 0].max() > 5.0

    too_short = weekday_window_factor(history, 21, horizon, weeks=8)
    np.testing.assert_allclose(too_short, horizon)


def test_quantile_rules_match_their_definitions():
    demand = negbin_demand(seed=3, n_days=200, means=[1.0, 6.0, 20.0], ratio=3.0) + 0.0
    demand[0] = 1.0  # every item sells on day 0
    history = make_history(demand)
    test_start, horizon, day, window = 180, 3, 190, 60
    taus = np.array(TAUS)
    z = np.array([NormalDist().inv_cdf(tau) for tau in taus])[:, None]

    mean = moving_average_rate(demand, 28) * horizon
    errors = (window_totals(demand, horizon) - mean)[day - horizon - window + 1 : day - horizon + 1]
    past_mean = mean[day - horizon - window + 1 : day - horizon + 1]
    row = day - test_start

    def run(rule: str) -> np.ndarray:
        forecaster = classical("moving_average", rule, error_window=window)
        return forecaster(history, test_start, horizon, taus)[:, row]

    sigma = demand[day - window : day].std(axis=0, ddof=1) * np.sqrt(horizon)
    np.testing.assert_allclose(run("normal"), np.clip(mean[day] + z * sigma, 0, None))
    rmse = np.sqrt((errors**2).mean(axis=0))
    np.testing.assert_allclose(run("normal_rmse"), np.clip(mean[day] + z * rmse, 0, None))
    np.testing.assert_allclose(
        run("residual"), np.clip(mean[day] + np.quantile(errors, taus, axis=0), 0, None)
    )
    np.testing.assert_allclose(run("poisson"), stats.poisson.ppf(taus[:, None], mean[day]))
    ratio = (errors**2).sum(axis=0) / past_mean.sum(axis=0)
    assert (ratio > 1.5).all()
    expected = stats.nbinom.ppf(taus[:, None], mean[day] / (ratio - 1), 1 / ratio)
    np.testing.assert_allclose(run("negbin"), expected)


def test_negative_binomial_rule_covers_overdispersed_demand_and_poisson_does_not():
    demand = negbin_demand(seed=11, n_days=500, means=[0.4, 1.5, 5.0, 12.0], ratio=4.0)
    demand[0] = 1.0
    history = make_history(demand)
    test_start, horizon = 300, 3
    actual = window_totals(demand, horizon)[test_start:-horizon]

    coverage = {}
    for rule in ("poisson", "negbin"):
        quantiles = classical("moving_average", rule)(history, test_start, horizon, [0.95])[0]
        coverage[rule] = float((actual <= quantiles[: len(actual)]).mean())
    assert 0.93 <= coverage["negbin"] <= 0.99
    assert coverage["poisson"] < coverage["negbin"] - 0.05


def test_an_item_without_history_gets_zero_and_no_nan():
    demand = negbin_demand(seed=5, n_days=120, means=[3.0, 3.0], ratio=2.0)
    demand[:, 1] = 0.0  # never sells
    demand[:110, 0] = 0.0
    demand[110, 0] = 5.0  # launches ten days before the end
    history = make_history(demand)
    for name in sorted(FACTORIES):
        quantiles = build_forecaster(name)(history, 100, 3, TAUS)
        assert np.isfinite(quantiles).all(), name
        np.testing.assert_allclose(quantiles[:, :, 1], 0.0, err_msg=name)
        np.testing.assert_allclose(quantiles[:, :10, 0], 0.0, err_msg=name)  # before the launch


def test_classical_rejects_bad_settings():
    with pytest.raises(ValueError, match="level"):
        classical("holt_winters")
    with pytest.raises(ValueError, match="rule"):
        classical("croston", "lognormal")
    with pytest.raises(ValueError, match="aligned by weekday"):
        classical("seasonal_naive", "residual", weekday_index=True)
    with pytest.raises(ValueError, match="error_window"):
        classical(error_window=1)
    history = make_history(np.ones((30, 2)))
    with pytest.raises(ValueError, match="taus"):
        classical()(history, 20, 3, [0.5, 1.0])
    with pytest.raises(ValueError, match="test_start"):
        classical()(history, 2, 3, [0.5])
    with pytest.raises(ValueError, match="window"):
        moving_average_rate(np.ones((5, 1)), window=0)
