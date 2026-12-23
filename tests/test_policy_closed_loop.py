import dataclasses

import numpy as np
import pandas as pd
import pytest

from invopt import data
from invopt.forecast import History, build_fitted_once, build_forecaster, checked_forecast
from invopt.forecast.censored import ARMS, IN_PLACE, SHOWN, reading
from invopt.policy.base_stock import levels_from_quantiles, protection_interval
from invopt.policy.closed_loop import ForecastOnTheDay, closed_loop
from invopt.simulate import simulate

START = 200
FIELDS = [field.name for field in dataclasses.fields(simulate(np.ones((2, 1)), np.ones((2, 1)), 0))]


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    raw = data.make_synthetic_m5(tmp_path_factory.mktemp("raw"), n_items=12, n_days=260, seed=3)
    return History.from_subset(data.load_m5(raw, store_id="CA_1", cat_id="FOODS"))


def recording(base, calls: list):
    """``base``, with a copy of every record it is given."""

    def forecast(history, test_start, horizon, taus):
        marks = None if history.sold_out is None else history.sold_out.copy()
        prices = None if history.prices is None else history.prices.copy()
        calls.append((test_start, history.demand.copy(), marks, prices))
        return base(history, test_start, horizon, taus)

    return forecast


@pytest.mark.parametrize("name", ["tsb_negbin", "ma_negbin", "empirical_quantile", "ma_normal"])
@pytest.mark.parametrize("lead_time,review_period", [(2, 1), (0, 1), (1, 3), (3, 7)])
def test_shown_the_demand_the_closed_loop_is_the_backtest(history, name, lead_time, review_period):
    tau, horizon = 0.85, protection_interval(lead_time, review_period)
    forecaster = build_forecaster(name)
    quantiles = checked_forecast(forecaster, history, START, horizon, (tau,))[0]
    expected = simulate(
        history.demand[START:], levels_from_quantiles(quantiles), lead_time, review_period
    )

    result, used = closed_loop(
        history,
        START,
        forecaster,
        tau,
        lead_time=lead_time,
        review_period=review_period,
        shown="demand",
    )

    for field in FIELDS:
        np.testing.assert_array_equal(getattr(result, field), getattr(expected, field), field)
    review = np.arange(history.n_days - START) % review_period == 0
    np.testing.assert_array_equal(used[review], quantiles[review])
    assert np.isnan(used[~review]).all()


@pytest.mark.parametrize("name", ["lgbm_negbin", "glm_negbin"])
@pytest.mark.parametrize("lead_time,review_period", [(2, 1), (1, 3)])
def test_shown_the_demand_a_model_fitted_once_is_the_backtest(
    history, name, lead_time, review_period
):
    # The backtest fits the model in one call for the whole period. The closed loop calls
    # it once a day; the model of the first day stands for the days after it.
    tau, horizon = 0.85, protection_interval(lead_time, review_period)
    quantiles = checked_forecast(build_forecaster(name), history, START, horizon, (tau,))[0]
    expected = simulate(
        history.demand[START:], levels_from_quantiles(quantiles), lead_time, review_period
    )

    result, used = closed_loop(
        history,
        START,
        build_fitted_once(name),
        tau,
        lead_time=lead_time,
        review_period=review_period,
        shown="demand",
    )

    for field in FIELDS:
        np.testing.assert_array_equal(getattr(result, field), getattr(expected, field), field)
    review = np.arange(history.n_days - START) % review_period == 0
    np.testing.assert_array_equal(used[review], quantiles[review])


@pytest.mark.parametrize("arm", IN_PLACE)
def test_an_order_of_a_model_fitted_once_does_not_move_with_later_demand(history, arm):
    # One forecaster for all runs: what it keeps of a run must not reach the next one.
    forecaster = reading(build_fitted_once("lgbm_negbin"), arm)
    settings = {"lead_time": 2, "shown": SHOWN[arm]}
    result, quantiles = closed_loop(history, START, forecaster, 0.8, **settings)
    fresh, same = closed_loop(
        history, START, reading(build_fitted_once("lgbm_negbin"), arm), 0.8, **settings
    )
    np.testing.assert_array_equal(fresh.orders, result.orders)
    np.testing.assert_array_equal(same, quantiles)
    rng = np.random.default_rng(1)

    for day in (0, 17, 44):
        demand = history.demand.copy()
        demand[START + day :] += rng.integers(1, 30, size=demand[START + day :].shape)
        other, changed = closed_loop(
            dataclasses.replace(history, demand=demand), START, forecaster, 0.8, **settings
        )
        np.testing.assert_array_equal(other.orders[: day + 1], result.orders[: day + 1])
        np.testing.assert_array_equal(changed[: day + 1], quantiles[: day + 1])
        assert not np.array_equal(other.orders, result.orders)


def test_a_model_fitted_once_reads_its_own_sales_and_is_not_fitted_again(history, monkeypatch):
    from invopt.forecast import ml as ml_module

    fits: list = []
    fit_mean = ml_module.fit_mean
    monkeypatch.setattr(
        ml_module, "fit_mean", lambda *args, **kw: fits.append(1) or fit_mean(*args, **kw)
    )
    oracle, _ = closed_loop(
        history, START, build_fitted_once("lgbm_negbin"), 0.7, lead_time=2, shown="demand"
    )
    naive, _ = closed_loop(
        history, START, build_fitted_once("lgbm_negbin"), 0.7, lead_time=2, shown="sales"
    )

    assert len(fits) == 2  # one per run, for 60 days each
    assert (oracle.lost_sales > 0).any()
    assert naive.sales.sum() < oracle.sales.sum()
    assert naive.on_hand_end.sum() < oracle.on_hand_end.sum()


def test_stock_that_never_runs_out_gives_the_same_run_under_every_arm():
    # Constant demand: the forecast is exact and its 0.95 quantile lies above it.
    per_day = np.array([2.0, 3.0, 5.0, 9.0])
    demand = np.tile(per_day, (150, 1))
    dates = pd.date_range("2011-01-29", periods=150, freq="D")
    items = pd.DataFrame({"dept_id": ["FOODS_1"] * 4})
    history = History(demand, np.ones_like(demand), dates, pd.DataFrame(index=dates), items)
    base = build_forecaster("tsb_negbin")

    runs = {
        arm: closed_loop(history, 100, reading(base, arm), 0.95, lead_time=2, shown=SHOWN[arm])
        for arm in ARMS
    }

    oracle, quantiles = runs["oracle"]
    assert (oracle.on_hand_end > 0).all() and (oracle.lost_sales == 0).all()
    for arm in ARMS:
        result, used = runs[arm]
        for field in FIELDS:
            np.testing.assert_array_equal(getattr(result, field), getattr(oracle, field), field)
        np.testing.assert_array_equal(used, quantiles)


@pytest.mark.parametrize("shown", ["demand", "sales", "sales_flag"])
def test_the_record_holds_what_was_sold_and_never_more_than_the_stock_of_the_day(history, shown):
    calls: list = []
    forecaster = recording(build_forecaster("tsb_negbin"), calls)
    result, _ = closed_loop(history, START, forecaster, 0.7, lead_time=2, shown=shown)
    n_days = history.n_days - START
    available = result.on_hand_start + result.received

    assert (result.lost_sales > 0).any()  # the stock did run out, so the test bites
    assert [call[0] for call in calls] == [START + t for t in range(n_days)]
    for t, (row, seen, marks, _) in enumerate(calls):
        assert seen.shape[0] == row + 1 and (seen[-1] == 0).all()  # the day itself is open
        np.testing.assert_array_equal(seen[:START], history.demand[:START])
        if shown == "demand":
            np.testing.assert_array_equal(seen[START:row], history.demand[START:row])
        else:
            np.testing.assert_array_equal(seen[START:row], result.sales[:t])
            assert (seen[START:row] <= available[:t]).all()
        if shown == "sales_flag":
            assert not marks[:START].any() and not marks[-1].any()
            np.testing.assert_array_equal(marks[START:row], result.on_hand_end[:t] <= 0)
        else:
            assert marks is None


@pytest.mark.parametrize("arm", ARMS)
def test_an_order_does_not_move_when_demand_of_its_day_or_later_changes(history, arm):
    forecaster = reading(build_forecaster("ma_negbin"), arm)
    settings = {"lead_time": 2, "shown": SHOWN[arm]}
    result, quantiles = closed_loop(history, START, forecaster, 0.8, **settings)
    rng = np.random.default_rng(1)

    for day in (0, 17, 44):
        demand = history.demand.copy()
        demand[START + day :] += rng.integers(1, 30, size=demand[START + day :].shape)
        other, changed = closed_loop(
            dataclasses.replace(history, demand=demand), START, forecaster, 0.8, **settings
        )
        np.testing.assert_array_equal(other.orders[: day + 1], result.orders[: day + 1])
        np.testing.assert_array_equal(changed[: day + 1], quantiles[: day + 1])
        assert not np.array_equal(other.orders, result.orders)


def test_the_price_of_the_day_is_not_on_the_record(history):
    calls: list = []
    before = history.prices.copy()
    closed_loop(history, START, recording(build_forecaster("tsb_negbin"), calls), 0.8, lead_time=2)

    np.testing.assert_array_equal(history.prices, before)
    for row, _, _, prices in calls:
        np.testing.assert_array_equal(prices[:row], before[:row])
        np.testing.assert_array_equal(prices[row], before[row - 1])
    assert prices.shape[0] == history.n_days


def test_taking_sales_as_demand_holds_less_stock_and_serves_less(history):
    base = build_forecaster("tsb_negbin")
    oracle, _ = closed_loop(history, START, base, 0.7, lead_time=2, shown="demand")
    naive, _ = closed_loop(history, START, base, 0.7, lead_time=2, shown="sales")

    assert naive.on_hand_end.mean() < oracle.on_hand_end.mean()
    assert naive.sales.sum() < oracle.sales.sum()


def test_a_level_of_zero_is_left_only_with_stock():
    # An item sold, stopped for 200 days and sells again in the period. Its forecast has
    # decayed to nothing, so it starts the period with no stock.
    demand = np.zeros((400, 2))
    demand[:100, 0] = 3.0
    demand[300:, 0] = 3.0
    demand[:, 1] = 2.0
    dates = pd.date_range("2011-01-29", periods=400, freq="D")
    items = pd.DataFrame({"dept_id": ["FOODS_1"] * 2})
    history = History(demand, np.ones_like(demand), dates, pd.DataFrame(index=dates), items)
    base = build_forecaster("tsb_negbin")

    runs = {
        arm: closed_loop(history, 300, reading(base, arm), 0.85, lead_time=2, shown=SHOWN[arm])[0]
        for arm in ("oracle", "naive", "skip_empty", "impute", "floor", "impute_floor")
    }

    # Shown the demand the forecast comes back. Fed its own sales the item never sells
    # again, and no reading of an empty shelf changes that.
    assert runs["oracle"].sales[-30:, 0].sum() > 60
    for arm in ("naive", "skip_empty", "impute"):
        assert runs[arm].sales[:, 0].sum() == 0, arm
    # One unit on the shelf sells, the sale is on the record, and the forecast comes back.
    for arm in ("floor", "impute_floor"):
        assert runs[arm].sales[-30:, 0].sum() > 60, arm
    for run in runs.values():  # the item that never ran dry is untouched
        np.testing.assert_array_equal(run.sales[:, 1], runs["oracle"].sales[:, 1])


def test_bad_settings_are_rejected(history):
    base = build_forecaster("tsb_negbin")
    with pytest.raises(ValueError, match="shown"):
        ForecastOnTheDay(base, history, START, 3, 0.8, shown="stock")
    with pytest.raises(ValueError, match="tau"):
        ForecastOnTheDay(base, history, START, 3, 1.0)
    with pytest.raises(ValueError, match="test_start"):
        ForecastOnTheDay(base, history, history.n_days, 3, 0.8)
    with pytest.raises(ValueError, match="test_start"):
        ForecastOnTheDay(base, history, 2, 3, 0.8)
