import numpy as np
import pytest

from invopt.forecast.daily import (
    seasonal_naive_daily,
    weekday_mean_daily,
    weekday_quantile_daily,
)

TAUS = (0.1, 0.5, 0.9)


def make_demand(seed: int = 0, n_days: int = 120, n_items: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    demand = rng.poisson(rng.uniform(0.5, 6.0, size=n_items), size=(n_days, n_items))
    return demand.astype(float) + 1.0  # every item sells from day 0


FORECASTERS = {
    "seasonal_naive": lambda demand, start, horizon: seasonal_naive_daily(demand, start, horizon),
    "weekday_mean": lambda demand, start, horizon: weekday_mean_daily(demand, start, horizon),
    "weekday_quantile": lambda demand, start, horizon: weekday_quantile_daily(
        demand, start, horizon, TAUS
    ),
}


@pytest.mark.parametrize("name", FORECASTERS)
def test_daily_forecast_never_reads_the_future(name):
    demand = make_demand()
    test_start, horizon = 84, 28
    base = FORECASTERS[name](demand, test_start, horizon)

    changed = demand.copy()
    changed[test_start:] += 1000.0  # rewrite the first forecast day and everything after it
    np.testing.assert_allclose(FORECASTERS[name](changed, test_start, horizon), base)
    # The history is what drives the forecast.
    changed = demand.copy()
    changed[test_start - 7 : test_start] += 1000.0
    assert not np.allclose(FORECASTERS[name](changed, test_start, horizon), base)


def test_daily_forecasts_match_a_direct_calculation():
    demand = make_demand(seed=1)
    test_start, horizon = 70, 10

    naive = seasonal_naive_daily(demand, test_start, horizon)
    assert naive.shape == (horizon, demand.shape[1])
    np.testing.assert_allclose(naive[0], demand[63])
    np.testing.assert_allclose(naive[8], demand[64])  # step 8 is the weekday of step 1

    same_weekday = demand[[43, 50, 57, 64]]  # the last four days on the weekday of step 8
    mean = weekday_mean_daily(demand, test_start, horizon, weeks=4)
    np.testing.assert_allclose(mean[8], same_weekday.mean(axis=0))
    np.testing.assert_allclose(mean[1], mean[8])

    quantiles = weekday_quantile_daily(demand, test_start, horizon, TAUS, weeks=4)
    assert quantiles.shape == (len(TAUS), horizon, demand.shape[1])
    np.testing.assert_allclose(quantiles[:, 8], np.quantile(same_weekday, TAUS, axis=0))
    assert (np.diff(quantiles, axis=0) >= 0).all()


def test_days_before_the_first_sale_are_not_demand():
    demand = make_demand(seed=2, n_days=84, n_items=3)
    demand[:60, 0] = 0.0  # item 0 launches on day 60
    demand[:, 1] = 0.0  # item 1 never sells

    mean = weekday_mean_daily(demand, 84, 7, weeks=8)
    # Step 0 falls on the weekday of days 63, 70 and 77; day 56 is before the launch.
    np.testing.assert_allclose(mean[0, 0], demand[[63, 70, 77], 0].mean())
    np.testing.assert_allclose(mean[:, 1], 0.0)

    quantiles = weekday_quantile_daily(demand, 84, 7, TAUS, weeks=8)
    np.testing.assert_allclose(quantiles[:, 0, 0], np.quantile(demand[[63, 70, 77], 0], TAUS))
    np.testing.assert_allclose(quantiles[:, :, 1], 0.0)
    assert np.isfinite(quantiles).all()


def test_a_short_history_uses_the_weeks_it_has():
    demand = make_demand(seed=3, n_days=30)
    short = weekday_mean_daily(demand, 16, 7, weeks=8)  # only two full weeks before day 16
    np.testing.assert_allclose(short[0], demand[[2, 9]].mean(axis=0))


def test_daily_forecasts_reject_bad_arguments():
    demand = make_demand()
    with pytest.raises(ValueError, match="one season"):
        seasonal_naive_daily(demand, 3, 28)
    with pytest.raises(ValueError, match="shape"):
        seasonal_naive_daily(demand[:, 0], 50, 28)
    with pytest.raises(ValueError, match="horizon"):
        weekday_mean_daily(demand, 50, 0)
    with pytest.raises(ValueError, match="weeks"):
        weekday_mean_daily(demand, 50, 28, weeks=0)
    with pytest.raises(ValueError, match="taus"):
        weekday_quantile_daily(demand, 50, 28, [0.5, 1.0])
