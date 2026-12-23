import numpy as np
import pytest

from invopt import evaluate
from invopt.forecast.baselines import empirical_quantile_forecast
from invopt.policy.base_stock import (
    critical_ratio,
    levels_from_quantiles,
    oracle_order_up_to,
    protection_interval,
)
from invopt.simulate import simulate


def make_demand(seed: int = 0, n_days: int = 120, n_items: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.poisson(rng.uniform(0.3, 5.0, size=n_items), size=(n_days, n_items)).astype(float)


def test_forecast_never_reads_the_future():
    demand = make_demand()
    test_start, horizon = 80, 3
    base = empirical_quantile_forecast(demand, test_start, horizon, tau=0.9, window=28)

    for t in (test_start, test_start + 7, demand.shape[0] - 1):
        changed = demand.copy()
        changed[t:] += 1000.0  # rewrite day t and everything after it
        other = empirical_quantile_forecast(changed, test_start, horizon, tau=0.9, window=28)
        np.testing.assert_allclose(other[: t - test_start + 1], base[: t - test_start + 1])


def test_forecast_matches_a_direct_calculation():
    demand = make_demand(seed=1)
    test_start, horizon, window, tau = 60, 4, 21, 0.8
    out = empirical_quantile_forecast(demand, test_start, horizon, tau, window)

    t = test_start + 5
    totals = [demand[e - horizon + 1 : e + 1].sum(axis=0) for e in range(t - window, t)]
    np.testing.assert_allclose(out[5], np.quantile(np.array(totals), tau, axis=0))


def test_forecast_shape_and_monotone_in_tau():
    demand = make_demand(seed=2)
    low = empirical_quantile_forecast(demand, 90, 3, tau=0.5)
    high = empirical_quantile_forecast(demand, 90, 3, tau=0.95)

    assert low.shape == (30, demand.shape[1])
    assert (high >= low).all()


def test_forecast_rejects_bad_arguments():
    demand = make_demand()
    with pytest.raises(ValueError):
        empirical_quantile_forecast(demand, test_start=2, horizon=3, tau=0.9)
    with pytest.raises(ValueError):
        empirical_quantile_forecast(demand, test_start=80, horizon=3, tau=1.0)


def test_oracle_levels_equal_protection_interval_demand():
    demand = make_demand(seed=3, n_days=10, n_items=2)
    levels = oracle_order_up_to(demand, lead_time=2, review_period=1)

    np.testing.assert_allclose(levels[0], demand[0:3].sum(axis=0))
    np.testing.assert_allclose(levels[4], demand[4:7].sum(axis=0))
    np.testing.assert_allclose(levels[9], demand[9:].sum(axis=0))  # truncated at the end
    assert protection_interval(2, 1) == 3


def test_critical_ratio_and_rounding():
    assert critical_ratio(9.0, 1.0) == pytest.approx(0.9)
    np.testing.assert_allclose(levels_from_quantiles(np.array([-0.5, 0.0, 2.1, 3.0])), [0, 0, 3, 3])
    with pytest.raises(ValueError):
        critical_ratio(-1.0, 1.0)


def test_pinball_loss_and_coverage():
    actual = np.array([10.0, 10.0])
    forecast = np.array([8.0, 13.0])
    # Under-forecast by 2 costs tau * 2; over-forecast by 3 costs (1 - tau) * 3.
    assert evaluate.pinball_loss(actual, forecast, tau=0.9) == pytest.approx((1.8 + 0.3) / 2)
    assert evaluate.coverage(actual, forecast) == pytest.approx(0.5)


def test_horizon_totals():
    demand = np.arange(10, dtype=float).reshape(5, 2)
    totals = evaluate.horizon_totals(demand, horizon=2)

    assert totals.shape == (4, 2)
    np.testing.assert_allclose(totals[0], demand[0] + demand[1])
    np.testing.assert_allclose(totals[-1], demand[3] + demand[4])


def test_summarize_costs_by_hand():
    demand = np.array([[3.0], [4.0], [1.0], [6.0]])
    result = simulate(demand, np.full_like(demand, 5.0), lead_time=1)
    # From the hand-worked simulator example: end stock 2, 0, 2, 0 and lost sales 0, 2, 0, 2.
    summary = evaluate.summarize(
        result, unit_price=10.0, holding_rate_per_day=0.01, stockout_margin=0.3
    )

    assert summary["fill_rate"] == pytest.approx(10 / 14)
    assert summary["stockout_free_days"] == pytest.approx(0.5)
    assert summary["avg_on_hand"] == pytest.approx(1.0)
    assert summary["holding_cost"] == pytest.approx(4 * 10 * 0.01)
    assert summary["stockout_cost"] == pytest.approx(4 * 10 * 0.3)
    assert summary["total_cost"] == pytest.approx(0.4 + 12.0)
