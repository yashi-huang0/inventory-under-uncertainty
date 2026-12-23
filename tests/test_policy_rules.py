import numpy as np
import pandas as pd
import pytest

from invopt.forecast import RULE_METHODS, History, assert_no_lookahead, build_forecaster
from invopt.forecast.classical import moving_average_rate
from invopt.policy.rules import DEFAULT_COVER_FACTORS, days_of_cover

TAUS = (0.7, 0.8, 0.9)


def make_history(demand: np.ndarray) -> History:
    dates = pd.date_range("2015-01-05", periods=demand.shape[0], freq="D")
    items = pd.DataFrame({"dept_id": ["FOODS_1"] * demand.shape[1]})
    return History(demand.astype(float), None, dates, pd.DataFrame(index=dates), items)


def test_the_level_is_a_multiple_of_mean_demand_over_the_protection_interval():
    demand = np.zeros((40, 3))
    demand[:, 0] = 2.0  # sells two a day
    demand[:, 1] = np.arange(40)  # rises by one a day
    demand[30:, 2] = 6.0  # launches on day 30
    rule = days_of_cover([1.0, 1.5, 3.0], window=10)
    levels = rule(make_history(demand), 35, 4, TAUS)

    assert levels.shape == (3, 5, 3)
    # Item 0: 4 days of 2 units, times the factor.
    np.testing.assert_allclose(levels[:, :, 0], [[8.0] * 5, [12.0] * 5, [24.0] * 5])
    # Item 1 on day 35: the mean of days 25 to 34 is 29.5.
    np.testing.assert_allclose(levels[:, 0, 1], np.array([1.0, 1.5, 3.0]) * 4 * 29.5)
    # Item 2: the days before its first sale are not demand, so the mean is 6 at once.
    np.testing.assert_allclose(levels[0, :, 2], 24.0)
    np.testing.assert_allclose(levels[0], 4 * moving_average_rate(demand, 10)[35:])
    # The same factor for every item: the level per unit of mean demand does not vary.
    mean = moving_average_rate(demand, 10)[35:]
    np.testing.assert_allclose(levels[1] / mean, 1.5 * 4)


def test_the_rule_never_reads_the_day_it_orders_for():
    rng = np.random.default_rng(0)
    demand = rng.poisson(3.0, (120, 6)).astype(float)
    assert_no_lookahead(days_of_cover([0.5, 1.0, 2.0]), make_history(demand), 90, 3, TAUS)


def test_one_factor_per_service_level_and_rising():
    demand = np.ones((30, 2))
    with pytest.raises(ValueError, match="must be as many"):
        days_of_cover([1.0, 2.0])(make_history(demand), 20, 3, TAUS)
    with pytest.raises(ValueError, match="must rise"):
        days_of_cover([1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        days_of_cover([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        days_of_cover([])
    with pytest.raises(ValueError, match="at least `horizon` days"):
        days_of_cover([1.0, 2.0, 3.0])(make_history(demand), 2, 3, TAUS)


def test_the_rule_is_built_by_name_from_the_config():
    assert "ma_cover" in RULE_METHODS
    demand = np.full((60, 2), 5.0)
    history = make_history(demand)
    six = tuple(np.linspace(0.7, 0.95, len(DEFAULT_COVER_FACTORS)))

    default = build_forecaster("ma_cover")(history, 40, 3, six)
    np.testing.assert_allclose(default[:, 0, 0], np.array(DEFAULT_COVER_FACTORS) * 15.0)
    ours = build_forecaster("ma_cover", {"cover_factors": [1.0, 2.0, 4.0], "ma_window_days": 7})
    np.testing.assert_allclose(ours(history, 40, 3, TAUS)[:, 0, 0], [15.0, 30.0, 60.0])
