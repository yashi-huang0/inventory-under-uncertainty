import dataclasses

import numpy as np
import pandas as pd
import pytest

from invopt.forecast import (
    ML_FITTED_ONCE,
    ML_METHODS,
    History,
    assert_no_lookahead,
    build_fitted_once,
    build_forecaster,
)
from invopt.forecast import ml as ml_module
from invopt.forecast.classical import classical
from invopt.forecast.features import build_features
from invopt.forecast.ml import default_params, ml_forecaster

TAUS = (0.5, 0.9, 0.99)
START = pd.Timestamp("2011-01-29")  # a Saturday, the first M5 date


def make_history(
    demand: np.ndarray,
    prices: np.ndarray | None = None,
    calendar: pd.DataFrame | None = None,
    states: list[str] | None = None,
    depts: list[str] | None = None,
) -> History:
    demand = np.asarray(demand, dtype=float)
    n_days, n_items = demand.shape
    dates = pd.date_range(START, periods=n_days, freq="D")
    items = pd.DataFrame(
        {"dept_id": depts or ["FOODS_1"] * n_items, "state_id": states or ["CA"] * n_items}
    )
    if calendar is None:
        calendar = pd.DataFrame(index=dates)
    return History(demand, prices, dates, calendar, items)


def column(table, name: str) -> np.ndarray:
    return table.values[:, :, table.names.index(name)]


def weekend_demand(seed: int, n_days: int, n_items: int) -> np.ndarray:
    """Poisson demand that is three times as high on Saturdays and Sundays."""
    rng = np.random.default_rng(seed)
    weekday = pd.date_range(START, periods=n_days, freq="D").day_of_week.to_numpy()
    factor = np.where(weekday >= 5, 3.0, 1.0)[:, None]
    base = rng.uniform(2.0, 6.0, size=n_items)[None, :]
    return rng.poisson(base * factor).astype(float)


def test_demand_features_match_direct_arithmetic():
    rng = np.random.default_rng(0)
    demand = rng.poisson(3.0, size=(60, 2)).astype(float) + 1.0
    demand[:20, 1] = 0.0  # item 1 launches on day 20
    table = build_features(make_history(demand), horizon=3)

    assert table.values.shape == (60, 2, len(table.names))
    assert table.values.dtype == np.float32
    assert np.isfinite(table.values).all()
    day = 40
    np.testing.assert_allclose(column(table, "lag_1")[day], demand[day - 1])
    np.testing.assert_allclose(column(table, "lag_7")[day], demand[day - 7])
    np.testing.assert_allclose(column(table, "lag_28")[day], demand[day - 28])
    np.testing.assert_allclose(column(table, "mean_7")[day], demand[33:40].mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(column(table, "mean_28")[day, 0], demand[12:40, 0].mean(), rtol=1e-6)
    # Item 1 has 20 days on sale before day 40, so its long means cover those only.
    np.testing.assert_allclose(column(table, "mean_91")[day, 1], demand[20:40, 1].mean(), rtol=1e-6)
    np.testing.assert_allclose(column(table, "age")[day], [40.0, 20.0])
    np.testing.assert_allclose(column(table, "same_window_1w")[day], demand[33:36].sum(axis=0))
    np.testing.assert_allclose(
        column(table, "same_window_4w")[day],
        np.mean([demand[40 - 7 * k : 43 - 7 * k].sum(axis=0) for k in (1, 2, 3, 4)], axis=0),
        rtol=1e-6,
    )
    np.testing.assert_allclose(column(table, "lag_3")[2], 0.0)  # before the start of the data

    np.testing.assert_allclose(table.target[day], demand[40:43].sum(axis=0))
    assert np.isnan(table.target[-2:]).all() and np.isfinite(table.target[:-2]).all()
    # A cell is usable once the item has sold on an earlier day.
    assert table.usable[:, 0].tolist() == [False] + [True] * 59
    assert table.usable[:, 1].tolist() == [False] * 21 + [True] * 39


def test_intermittent_features_count_zero_days_and_days_since_the_last_sale():
    demand = np.zeros((40, 1))
    demand[[5, 9, 30], 0] = [2.0, 1.0, 4.0]
    table = build_features(make_history(demand), horizon=3)

    since = column(table, "days_since_sale")[:, 0]
    assert since[5] == 0.0  # nothing sold before day 5
    assert since[6] == 1.0 and since[9] == 4.0 and since[10] == 1.0 and since[30] == 21.0
    # On day 30 the item has been on sale for 25 days, with sales on two of them.
    np.testing.assert_allclose(column(table, "zero_share_28")[30, 0], 23 / 25)
    np.testing.assert_allclose(column(table, "zero_share_91")[10, 0], 3 / 5)
    assert column(table, "zero_share_28")[5, 0] == 0.0


def test_calendar_features_read_the_window_and_the_week_after():
    n_days = 30
    dates = pd.date_range(START, periods=n_days, freq="D")
    calendar = pd.DataFrame(
        {
            "event_name_1": [None] * n_days,
            "event_type_1": [None] * n_days,
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": 0,
            "snap_TX": 0,
        },
        index=dates,
    )
    calendar.loc[dates[10], ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    calendar.loc[dates[20], ["event_name_1", "event_type_1"]] = ["Christmas", "National"]
    calendar.loc[dates[20], ["event_name_2", "event_type_2"]] = ["Other", "Religious"]
    calendar.loc[dates[3:6], "snap_CA"] = 1
    calendar.loc[dates[4], "snap_TX"] = 1
    history = make_history(np.ones((n_days, 2)), calendar=calendar, states=["CA", "TX"])
    table = build_features(history, horizon=3)

    sporting = column(table, "event_sporting")[:, 0]
    assert sporting[8:11].tolist() == [1.0, 1.0, 1.0] and sporting[7] == 0.0 == sporting[11]
    assert column(table, "event_national")[20, 0] == 1.0
    assert column(table, "event_religious")[18, 0] == 1.0
    assert column(table, "closed_days")[18:21, 0].tolist() == [1.0, 1.0, 1.0]
    assert column(table, "closed_days")[10, 0] == 0.0
    # For a window that starts on day 2, the week after it is days 5 to 11.
    next_week = column(table, "events_next_week")[:, 0]
    assert next_week[0:8].tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert next_week[8] == 0.0
    # SNAP days are counted for the item's own state.
    assert column(table, "snap_days")[2:5, 0].tolist() == [2.0, 3.0, 2.0]
    assert column(table, "snap_days")[2:5, 1].tolist() == [1.0, 1.0, 1.0]
    # Day 0 is a Saturday.
    assert column(table, "weekday_sat")[[0, 7, 1], 0].tolist() == [1.0, 1.0, 0.0]
    weekdays = np.stack(
        [column(table, f"weekday_{d}")[:, 0] for d in "mon tue wed thu fri sat sun".split()]
    )
    np.testing.assert_allclose(weekdays.sum(axis=0), 1.0)
    # The last windows reach past the calendar: no events there, and no error.
    assert column(table, "events_next_week")[-1, 0] == 0.0


def test_price_features_compare_yesterday_with_the_long_run_mean():
    demand = np.ones((30, 2))
    prices = np.full((30, 2), 2.0)
    prices[20:, 0] = 1.0  # a cut on day 20
    prices[:10, 1] = np.nan  # no price before day 10
    table = build_features(make_history(demand, prices=prices), horizon=3)

    ratio, log_price = column(table, "price_ratio"), column(table, "log_price")
    np.testing.assert_allclose(ratio[20, 0], 1.0)  # the cut is not seen on its own day
    np.testing.assert_allclose(ratio[21, 0], 1.0 / ((20 * 2.0 + 1.0) / 21))
    np.testing.assert_allclose(log_price[21, 0], 0.0, atol=1e-7)
    np.testing.assert_allclose(log_price[20, 0], np.log(2.0), rtol=1e-6)
    np.testing.assert_allclose(ratio[:11, 1], 1.0)
    np.testing.assert_allclose(log_price[:11, 1], 0.0)
    np.testing.assert_allclose(log_price[11, 1], np.log(2.0), rtol=1e-6)

    without = build_features(make_history(demand), horizon=3)
    np.testing.assert_allclose(column(without, "price_ratio"), 1.0)


def test_features_of_a_day_do_not_read_that_day_or_later():
    rng = np.random.default_rng(1)
    demand = rng.poisson(2.0, size=(80, 3)).astype(float)
    prices = rng.uniform(1.0, 5.0, size=(80, 3))
    base = build_features(make_history(demand, prices=prices), horizon=3)
    for day in (10, 45, 79):
        changed_demand, changed_prices = demand.copy(), prices.copy()
        changed_demand[day:] += 500.0
        changed_prices[day:] *= 4.0
        changed = build_features(make_history(changed_demand, prices=changed_prices), horizon=3)
        np.testing.assert_array_equal(changed.values[: day + 1], base.values[: day + 1])
        np.testing.assert_array_equal(changed.usable[: day + 1], base.usable[: day + 1])


def test_first_row_only_drops_rows():
    demand = weekend_demand(seed=2, n_days=90, n_items=3)
    history = make_history(demand, depts=["FOODS_1", "FOODS_2", "FOODS_2"])
    whole = build_features(history, horizon=3)
    part = build_features(history, horizon=3, first_row=50)

    assert part.first_row == 50 and part.names == whole.names
    np.testing.assert_array_equal(part.values, whole.values[50:])
    np.testing.assert_array_equal(part.target, whole.target[50:])
    np.testing.assert_array_equal(part.values[part.rows(60, 62)], whole.values[60:62])
    assert column(whole, "dept_FOODS_2")[0].tolist() == [0.0, 1.0, 1.0]
    assert whole.is_count[whole.names.index("lag_1")] and not whole.is_count[-1]
    with pytest.raises(ValueError, match="not in the table"):
        part.rows(40, 60)
    with pytest.raises(ValueError, match="first_row"):
        build_features(history, horizon=3, first_row=90)


@pytest.mark.parametrize("name", sorted(ML_METHODS))
def test_every_model_learns_a_weekend_effect(name):
    demand = weekend_demand(seed=3, n_days=420, n_items=12)
    history = make_history(demand)
    test_start = 364
    median = build_forecaster(name)(history, test_start, 3, (0.5,))[0]

    weekday = history.dates[test_start:].day_of_week.to_numpy()
    over_weekend = median[np.isin(weekday, [4, 5])].mean()  # Friday or Saturday start
    midweek = median[np.isin(weekday, [0, 1])].mean()  # Monday or Tuesday start
    # The true ratio of the window means is 7 to 3.
    assert over_weekend > 1.6 * midweek, name
    # A moving average cannot see it.
    flat = classical("moving_average", "negbin")(history, test_start, 3, (0.5,))[0]
    assert flat[np.isin(weekday, [4, 5])].mean() < 1.2 * flat[np.isin(weekday, [0, 1])].mean()


def test_negbin_route_keeps_the_error_window_out_of_the_fit(monkeypatch):
    demand = weekend_demand(seed=4, n_days=200, n_items=4)
    seen = {}

    def fake_fit_mean(model, params, x, y, is_count, seed=0, n_jobs=None):
        seen["rows"], seen["params"] = len(y), dict(params)
        return lambda values: np.full(len(values), 9.0)

    monkeypatch.setattr(ml_module, "fit_mean", fake_fit_mean)
    forecaster = ml_forecaster("glm", "negbin", {"alpha": 0.5}, train_days=60, error_window=30)
    quantiles = forecaster(make_history(demand), 150, 3, TAUS)

    # Errors from day 150 - 3 + 1 - 30 = 118 on feed the first test day, so the fit may
    # use windows that end before day 118: those starting on days 56 to 115.
    assert seen["rows"] == 60 * 4
    assert seen["params"] == {"alpha": 0.5}
    assert quantiles.shape == (3, 50, 4)
    assert (np.diff(quantiles, axis=0) >= 0).all() and (quantiles[1] >= 9.0).all()


def test_quantile_route_fits_up_to_the_test_start_and_sorts_the_levels(monkeypatch):
    demand = weekend_demand(seed=5, n_days=120, n_items=3)
    demand[:, 2] = 0.0  # never sells
    seen = {}

    def fake_fit_quantiles(model, params, x, y, taus, seed=0, n_jobs=None):
        seen["rows"] = len(y)
        # Crossing quantiles, and negative ones: level k gets the value -1, 5, 3.
        return lambda values: np.repeat([[-1.0], [5.0], [3.0]], len(values), axis=1)

    monkeypatch.setattr(ml_module, "fit_quantiles", fake_fit_quantiles)
    forecaster = ml_forecaster("lightgbm", "quantile", train_days=50, min_rows=50)
    quantiles = forecaster(make_history(demand), 100, 3, TAUS)

    assert seen["rows"] == 50 * 2  # windows starting on days 48 to 97, two items on sale
    np.testing.assert_allclose(
        quantiles[:, :, :2], np.array([0.0, 3.0, 5.0])[:, None, None] * np.ones((1, 20, 2))
    )
    np.testing.assert_allclose(quantiles[:, :, 2], 0.0)

    # Levels given out of order come back in the order given.
    shuffled = forecaster(make_history(demand), 100, 3, (0.99, 0.5, 0.9))
    np.testing.assert_allclose(shuffled[:, 0, 0], [5.0, 0.0, 3.0])


def test_too_little_history_falls_back_to_the_moving_average():
    demand = weekend_demand(seed=6, n_days=40, n_items=2)
    history = make_history(demand)
    expected = classical("moving_average", "negbin")(history, 30, 3, TAUS)
    for name in sorted(ML_METHODS):
        np.testing.assert_allclose(build_forecaster(name)(history, 30, 3, TAUS), expected)


def test_tuned_settings_reach_the_model_through_the_config(monkeypatch):
    demand = weekend_demand(seed=7, n_days=200, n_items=4)
    seen = {}

    def fake_fit_mean(model, params, x, y, is_count, seed=0, n_jobs=None):
        seen.update(model=model, params=dict(params), rows=len(y), seed=seed, n_jobs=n_jobs)
        return lambda values: np.ones(len(values))

    monkeypatch.setattr(ml_module, "fit_mean", fake_fit_mean)
    config = {
        "ml_params": {"rf_negbin": {"max_depth": 3}, "glm_negbin": {"alpha": 7.0}},
        "ml_train_days": 60,
        "error_window_days": 10,
        "ml_seed": 5,
        "ml_threads": 2,
    }
    build_forecaster("rf_negbin", config)(make_history(demand), 150, 3, TAUS)

    assert seen["model"] == "random_forest"
    assert seen["params"] == {**default_params("random_forest", "negbin"), "max_depth": 3}
    assert seen["rows"] == 60 * 4 and seen["seed"] == 5 and seen["n_jobs"] == 2


def test_ml_forecaster_rejects_bad_settings():
    with pytest.raises(ValueError, match="model"):
        ml_forecaster("svm")
    with pytest.raises(ValueError, match="route"):
        ml_forecaster("lightgbm", "normal")
    with pytest.raises(ValueError, match="pinball"):
        ml_forecaster("glm", "quantile")
    with pytest.raises(ValueError, match="Unknown hyperparameters"):
        ml_forecaster("glm", "negbin", {"depth": 3})
    with pytest.raises(ValueError, match="Unknown hyperparameters"):
        ml_forecaster("lightgbm", "quantile", {"tweedie_variance_power": 1.3})
    with pytest.raises(ValueError, match="train_days"):
        ml_forecaster("glm", "negbin", train_days=0)
    forecaster = ml_forecaster("glm", "negbin")
    history = make_history(np.ones((50, 1)))
    with pytest.raises(ValueError, match="taus"):
        forecaster(history, 40, 3, (0.5, 1.0))
    with pytest.raises(ValueError, match="test_start"):
        forecaster(history, 2, 3, TAUS)
    with pytest.raises(ValueError, match="pinball"):
        ml_forecaster("lasso", "quantile")
    assert "tweedie_variance_power" in default_params("xgboost", "negbin")
    assert "tweedie_variance_power" not in default_params("xgboost", "quantile")


def test_lasso_drops_features_that_ridge_keeps():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(400, 6)).astype(np.float32)
    y = 5.0 + 3.0 * x[:, 0] + rng.normal(scale=0.1, size=400)  # only the first feature matters
    is_count = np.zeros(6, dtype=bool)

    probe = np.zeros((7, 6), dtype=np.float32)
    probe[1:] = np.eye(6) * 2.0  # one feature moved at a time

    def effects(model: str, alpha: float) -> np.ndarray:
        predicted = ml_module.fit_mean(model, {"alpha": alpha}, x, y, is_count)(probe)
        return predicted[1:] - predicted[0]

    lasso, ridge = effects("lasso", 0.3), effects("ridge", 1.0)
    assert lasso[0] > 4.0 and ridge[0] > 5.0  # the true effect of two units is 6
    np.testing.assert_allclose(lasso[1:], 0.0, atol=1e-6)  # the L1 penalty sets them to zero
    assert (np.abs(ridge[1:]) > 1e-6).all()  # the L2 penalty only shrinks
    # A linear forecast below zero is cut off at zero.
    low = ml_module.fit_mean("ridge", {"alpha": 1.0}, x, y, is_count)(np.full((1, 6), -9.0))
    assert low[0] == 0.0


def day_by_day(forecaster, history: History, test_start: int, record: np.ndarray) -> np.ndarray:
    """Call ``forecaster`` as the closed loop does: once a day, on the record up to that day.

    The last row of a call is the day to forecast: nothing is on record for it yet, and
    the price of the day before stands in for its price.
    """
    out = []
    for row in range(test_start, history.n_days):
        demand = record[: row + 1].copy()
        demand[row] = 0.0
        prices = None
        if history.prices is not None:
            prices = history.prices[: row + 1].copy()
            prices[row] = prices[row - 1]
        cut = History(demand, prices, history.dates[: row + 1], history.calendar, history.items)
        out.append(forecaster(cut, row, 3, TAUS)[:, 0])
    return np.stack(out, axis=1)


def counting_fits(monkeypatch) -> list:
    fits: list = []
    fit_mean = ml_module.fit_mean

    def counted(*args, **kwargs):
        fits.append(len(args[3]))
        return fit_mean(*args, **kwargs)

    monkeypatch.setattr(ml_module, "fit_mean", counted)
    return fits


def priced_history(seed: int, n_days: int = 300, n_items: int = 8) -> History:
    demand = weekend_demand(seed=seed, n_days=n_days, n_items=n_items)
    demand[:40, 1] = 0.0  # item 1 launches on day 40
    prices = np.full((n_days, n_items), 4.0)
    prices[:40, 1] = np.nan
    prices[250:, :3] = 3.0  # a price cut inside the test period
    return make_history(demand, prices)


@pytest.mark.parametrize("name", ["lgbm_negbin", "glm_negbin"])
def test_fitted_once_the_first_call_is_the_forecaster_itself(name, monkeypatch):
    fits = counting_fits(monkeypatch)
    history = priced_history(seed=11)
    model, route = ML_METHODS[name]
    expected = ml_forecaster(model, route)(history, 240, 3, TAUS)

    forecaster = build_fitted_once(name)
    np.testing.assert_array_equal(forecaster(history, 240, 3, TAUS), expected)
    # The same call again, and one that starts later, fit nothing.
    np.testing.assert_array_equal(forecaster(history, 240, 3, TAUS), expected)
    np.testing.assert_array_equal(forecaster(history, 270, 3, TAUS), expected[:, 30:])
    assert len(fits) == 2  # one for the forecaster without `fit_once`, one for this one


@pytest.mark.parametrize("name", ["lgbm_negbin", "glm_negbin"])
def test_fitted_once_called_day_by_day_gives_the_forecasts_of_one_call(name, monkeypatch):
    fits = counting_fits(monkeypatch)
    history = priced_history(seed=12)
    model, route = ML_METHODS[name]
    expected = ml_forecaster(model, route)(history, 240, 3, TAUS)

    quantiles = day_by_day(build_fitted_once(name), history, 240, history.demand)

    np.testing.assert_array_equal(quantiles, expected)
    assert len(fits) == 2  # 60 days were forecast from one fit


def test_fitted_once_forecasts_from_the_record_it_is_given(monkeypatch):
    fits = counting_fits(monkeypatch)
    history = priced_history(seed=13)
    record = history.demand.copy()
    record[240:] = np.floor(record[240:] / 3.0)  # sales far below the demand
    shown = dataclasses.replace(history, demand=record)
    expected = ml_forecaster("lightgbm", "negbin")(shown, 240, 3, TAUS)
    on_demand = ml_forecaster("lightgbm", "negbin")(history, 240, 3, TAUS)

    quantiles = day_by_day(build_fitted_once("lgbm_negbin"), history, 240, record)

    # The model is the one fitted before the period; its features read the record.
    np.testing.assert_array_equal(quantiles, expected)
    np.testing.assert_array_equal(quantiles[:, 0], on_demand[:, 0])
    assert quantiles[0, 40:].mean() < 0.8 * on_demand[0, 40:].mean()  # the medians
    assert len(fits) == 3


def test_fitted_once_forecasts_a_day_again_when_a_row_before_it_changed(monkeypatch):
    fits = counting_fits(monkeypatch)
    history = priced_history(seed=14)
    forecaster = build_fitted_once("lgbm_negbin")
    first = forecaster(history, 240, 3, TAUS)
    demand = history.demand.copy()
    demand[260] += 40.0
    prices = history.prices.copy()
    prices[270:] = 2.0
    other = dataclasses.replace(history, demand=demand, prices=prices)

    changed = forecaster(other, 240, 3, TAUS)

    assert len(fits) == 1
    np.testing.assert_array_equal(changed, ml_forecaster("lightgbm", "negbin")(other, 240, 3, TAUS))
    np.testing.assert_array_equal(changed[:, :21], first[:, :21])  # days 240 to 260
    assert not np.array_equal(changed[:, 21:], first[:, 21:])
    # Back on the first record nothing of the second one is left.
    np.testing.assert_array_equal(forecaster(history, 240, 3, TAUS), first)
    assert len(fits) == 2


def test_fitted_once_fits_again_only_when_the_fit_itself_is_out_of_date(monkeypatch):
    fits = counting_fits(monkeypatch)
    history = priced_history(seed=15)
    forecaster = build_fitted_once("lgbm_negbin")
    forecaster(history, 240, 3, TAUS)
    assert len(fits) == 1

    # A row before the test start of the fit has changed.
    demand = history.demand.copy()
    demand[200] += 5.0
    other = dataclasses.replace(history, demand=demand)
    again = forecaster(other, 240, 3, TAUS)
    assert len(fits) == 2
    np.testing.assert_array_equal(again, ml_forecaster("lightgbm", "negbin")(other, 240, 3, TAUS))
    assert len(fits) == 3

    # An earlier test start, another window, another calendar.
    forecaster(other, 230, 3, TAUS)
    forecaster(other, 235, 3, TAUS)  # later than the fit: kept
    assert len(fits) == 4
    forecaster(other, 235, 2, TAUS)
    assert len(fits) == 5
    forecaster(dataclasses.replace(other, calendar=other.calendar.copy()), 240, 2, TAUS)
    assert len(fits) == 6


def test_fitted_once_never_reads_the_future():
    history = priced_history(seed=16, n_days=280)
    for name in ("lgbm_negbin", "glm_negbin"):
        # One forecaster for every call of the check: what it keeps must not leak.
        assert_no_lookahead(build_fitted_once(name), history, 240, 3, TAUS)
        assert_no_lookahead(build_fitted_once(name), history, 240, 3, TAUS, days=[240, 241, 279])


def test_fitted_once_with_too_little_history_keeps_the_moving_average():
    demand = weekend_demand(seed=6, n_days=60, n_items=2)
    history = make_history(demand)
    fallback = classical("moving_average", "negbin")
    forecaster = build_fitted_once("lgbm_negbin")

    np.testing.assert_allclose(forecaster(history, 30, 3, TAUS), fallback(history, 30, 3, TAUS))
    np.testing.assert_allclose(
        day_by_day(forecaster, history, 30, history.demand), fallback(history, 30, 3, TAUS)
    )


def test_only_a_model_of_the_mean_can_be_fitted_once():
    assert set(ML_FITTED_ONCE) == {name for name in ML_METHODS if name.endswith("_negbin")}
    with pytest.raises(ValueError, match="fit_once needs"):
        ml_forecaster("lightgbm", "quantile", fit_once=True)
    with pytest.raises(ValueError, match="cannot be fitted once"):
        build_fitted_once("lgbm_quantile")
    with pytest.raises(ValueError, match="cannot be fitted once"):
        build_fitted_once("tsb_negbin")
