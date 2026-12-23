import numpy as np
import pandas as pd
import pytest

from invopt.forecast import History
from invopt.forecast.daily import weekday_mean_daily, weekday_quantile_daily
from invopt.forecast.daily_ml import (
    MIN_HISTORY,
    SERIES_FEATURES,
    TARGET_DAY_FEATURES,
    calendar_features,
    lgbm_daily,
    lgbm_quantile_daily,
    origin_features,
    training_table,
)

TAUS = (0.1, 0.5, 0.9)
FAST = {"params": {"n_estimators": 60}, "n_jobs": 1}
START = pd.Timestamp("2011-01-29")  # a Saturday, the first M5 date


def weekly_demand(seed: int = 0, n_days: int = 400, n_items: int = 12) -> np.ndarray:
    """Poisson demand that is three times as high on two days of the week."""
    rng = np.random.default_rng(seed)
    shape = np.where(np.arange(n_days) % 7 < 2, 3.0, 1.0)
    return rng.poisson(rng.uniform(1.0, 8.0, size=n_items) * shape[:, None]).astype(float)


def feature(table: np.ndarray, name: str) -> np.ndarray:
    return table[:, SERIES_FEATURES.index(name)]


def test_origin_features_match_a_direct_calculation():
    rng = np.random.default_rng(1)
    history = rng.poisson(4.0, size=(150, 3)).astype(float) + 1.0
    history[:140, 1] = 0.0  # series 1 launches on day 140
    history[:, 2] = 0.0  # series 2 never sells
    history[128:130, 0] = 0.0
    prices = np.full((150, 3), 2.0)
    prices[129:, 0] = 1.0  # one day at half price before the origin
    origin = 130

    scale, table, profile = origin_features(history, origin, prices)
    assert table.shape == (3, len(SERIES_FEATURES)) and profile.shape == (3, 7, 3)
    recent = history[102:130, 0]
    assert scale[0] == pytest.approx(recent.mean())
    assert scale[1] == 0.0 and scale[2] == 0.0  # nothing sold before the origin
    assert feature(table, "log_scale")[0] == pytest.approx(np.log1p(recent.mean()))
    assert feature(table, "mean_28")[0] == pytest.approx(1.0)
    assert feature(table, "mean_7")[0] == pytest.approx(history[123:130, 0].mean() / scale[0])
    assert feature(table, "mean_91")[0] == pytest.approx(history[39:130, 0].mean() / scale[0])
    assert feature(table, "mean_364")[0] == pytest.approx(history[:130, 0].mean() / scale[0])
    assert feature(table, "sigma_28")[0] == pytest.approx(recent.std() / scale[0])
    assert feature(table, "zero_share_28")[0] == pytest.approx(2 / 28)
    assert feature(table, "zero_share_91")[0] == pytest.approx(2 / 91)
    assert feature(table, "days_since_sale")[0] == 3.0  # days 128 and 129 are zero
    assert feature(table, "age")[0] == 130.0
    reference = (129 * 2.0 + 1.0) / 130
    assert feature(table, "price_ratio")[0] == pytest.approx(1.0 / reference)
    # Step h of a forecast from day 130 falls on the weekday of days 123 + h, 116 + h, ...
    step = 3
    np.testing.assert_allclose(profile[0, step % 7, 0], history[126, 0] / scale[0])
    np.testing.assert_allclose(
        profile[1, step % 7, 0], history[[77, 84, 91, 98, 105, 112, 119, 126], 0].mean() / scale[0]
    )
    same_weekday = history[np.arange(126, -1, -7), 0]  # 19 weeks: all there are
    np.testing.assert_allclose(profile[2, step % 7, 0], same_weekday.mean() / scale[0])

    # Ten days after its launch, series 1 is measured from the launch on.
    scale, table, profile = origin_features(history, 150, prices)
    assert scale[1] == pytest.approx(history[140:150, 1].mean())
    assert feature(table, "age")[1] == 10.0
    assert feature(table, "mean_7")[1] == pytest.approx(history[143:150, 1].mean() / scale[1])
    assert feature(table, "zero_share_28")[1] == 0.0
    np.testing.assert_allclose(profile[1, 1, 1], history[144, 1] / scale[1])  # one such day so far
    assert profile[1, 6, 2] == 1.0 and feature(table, "price_ratio")[2] == 1.0


def test_a_series_with_no_recent_sale_takes_a_longer_scale():
    history = np.zeros((400, 3))
    history[0] = 1.0  # every series is on sale from the first day
    history[330, 0] = 6.0  # a sale 70 days before the origin: not in the latest 28
    history[100, 1] = 5.0  # a sale 300 days before it
    history[10, 2] = 4.0  # more than 364 days before it
    scale, table, _ = origin_features(history, 400)
    np.testing.assert_allclose(scale, [6.0 / 91, 5.0 / 364, 0.0])
    np.testing.assert_allclose(feature(table, "mean_28"), 0.0)
    np.testing.assert_allclose(feature(table, "days_since_sale"), [70.0, 91.0, 91.0])


def test_origin_features_never_read_the_origin_day_or_later():
    rng = np.random.default_rng(2)
    history = rng.poisson(3.0, size=(200, 4)).astype(float)
    prices = rng.uniform(1.0, 3.0, size=(200, 4))
    base = origin_features(history, 120, prices)
    changed, dearer = history.copy(), prices.copy()
    changed[120:] += 1000.0
    dearer[120:] *= 50.0
    for one, other in zip(base, origin_features(changed, 120, dearer), strict=True):
        np.testing.assert_array_equal(one, other)
    for one, other in zip(base, origin_features(history[:120], 120, prices[:120]), strict=True):
        np.testing.assert_array_equal(one, other)


def test_training_rows_pair_an_origin_with_the_days_after_it():
    n_days, horizon = 90, 14
    history = np.arange(1.0, n_days + 1)[:, None] * np.ones((1, 2))  # day t sells t + 1
    day_features = np.arange(n_days + horizon, dtype=float)[:, None]  # the day itself
    static = np.array([[7.0], [9.0]])
    x, y, scale = training_table(history, horizon, day_features, static)

    origins = np.arange(MIN_HISTORY, n_days - horizon + 1)
    assert x.shape == (origins.size * horizon * 2, len(SERIES_FEATURES) + 5 + 1 + 1)
    n_own = len(SERIES_FEATURES) + len(TARGET_DAY_FEATURES)
    step = x[:, n_own - 2]
    target_day = x[:, n_own]
    # The scale is the mean of the 28 days before the origin, so it gives the origin away.
    origin = scale + 13.5
    np.testing.assert_allclose(target_day, origin + step)
    np.testing.assert_allclose(y * scale, target_day + 1.0)  # the demand of the target day
    np.testing.assert_allclose(x[:, n_own - 1], target_day % 7)
    assert set(x[:, -1]) == {7.0, 9.0}
    assert target_day.max() == n_days - 1  # no target lies past the end of the history


def test_training_rows_are_capped_by_a_seeded_draw_of_series():
    history = weekly_demand(seed=3, n_days=200, n_items=40)
    x, y, _ = training_table(history, 28, max_rows=20_000)
    origins = 200 - 28 - MIN_HISTORY + 1
    assert len(y) == origins * 28 * (20_000 // (origins * 28))  # the same count at every origin
    again, _, _ = training_table(history, 28, max_rows=20_000)
    np.testing.assert_array_equal(x, again)
    other, _, _ = training_table(history, 28, max_rows=20_000, seed=1)
    assert not np.array_equal(x, other)
    full, _, _ = training_table(history, 28)
    assert len(full) == origins * 28 * 40
    assert len(training_table(history[:30], 28)[1]) == 0  # no origin has 28 days after it


@pytest.mark.parametrize("kind", ["point", "quantile"])
def test_daily_lightgbm_never_reads_the_future(kind):
    demand = weekly_demand(seed=4, n_days=260, n_items=8)
    rng = np.random.default_rng(4)
    prices = rng.uniform(1.0, 3.0, size=demand.shape)
    test_start, horizon = 232, 28

    def run(units: np.ndarray, price: np.ndarray) -> np.ndarray:
        if kind == "point":
            return lgbm_daily(units, test_start, horizon, prices=price, **FAST)
        return lgbm_quantile_daily(units, test_start, horizon, TAUS, prices=price, **FAST)

    base = run(demand, prices)
    changed, dearer = demand.copy(), prices.copy()
    changed[test_start:] += 1000.0  # rewrite the first forecast day and everything after it
    dearer[test_start:] *= 50.0
    np.testing.assert_array_equal(run(changed, dearer), base)
    np.testing.assert_array_equal(run(demand[:test_start], prices[:test_start]), base)
    # The history is what drives the forecast.
    changed = demand.copy()
    changed[test_start - 28 : test_start] *= 3.0
    assert not np.allclose(run(changed, prices), base)


def test_daily_lightgbm_learns_the_week_and_each_series_level():
    demand = weekly_demand(seed=5, n_days=428, n_items=12)
    demand[:, 0] *= 500.0  # one series far larger than every other
    demand[:, 1] = 0.0  # never sells
    demand[30:, 2] = 0.0  # no sale in the latest 364 days
    test_start, horizon = 400, 28
    forecast = lgbm_daily(demand, test_start, horizon, **FAST)
    assert forecast.shape == (horizon, 12) and (forecast >= 0).all()
    np.testing.assert_array_equal(forecast[:, 1:3], 0.0)

    actual = demand[test_start:]
    busy = (test_start + np.arange(horizon)) % 7 < 2
    sellers = np.r_[0, 3:12]
    ratio = forecast[busy][:, sellers].mean(axis=0) / forecast[~busy][:, sellers].mean(axis=0)
    assert (ratio > 2.2).all() and (ratio < 3.8).all()  # the truth is 3
    assert forecast[:, 0].mean() == pytest.approx(actual[:, 0].mean(), rel=0.1)
    # It is at least as close as the mean of the same weekday, which knows the week too.
    simple = weekday_mean_daily(demand, test_start, horizon)
    error = np.sqrt(((forecast - actual)[:, 3:] ** 2).mean())
    assert error < 1.05 * np.sqrt(((simple - actual)[:, 3:] ** 2).mean())


def test_daily_lightgbm_uses_what_is_known_about_the_day_and_the_series():
    rng = np.random.default_rng(6)
    n_days, n_items, test_start, horizon = 428, 10, 400, 28
    event = rng.random(n_days) < 0.15  # a day known in advance on which half the items sell double
    affected = np.arange(n_items) < 5
    lift = np.where(event[:, None] & affected[None], 2.0, 1.0)
    demand = rng.poisson(6.0 * lift).astype(float)
    day_features = event.astype(float)[:, None]
    series_features = affected.astype(float)[:, None]

    forecast = lgbm_daily(
        demand,
        test_start,
        horizon,
        day_features=day_features,
        series_features=series_features,
        **FAST,
    )
    on = event[test_start:]
    assert on.any() and not on.all()
    lifted = forecast[on].mean(axis=0) / forecast[~on].mean(axis=0)
    assert (lifted[affected] > 1.6).all() and (lifted[~affected] < 1.25).all()
    blind = lgbm_daily(demand, test_start, horizon, **FAST)
    assert (blind[on].mean(axis=0) / blind[~on].mean(axis=0) < 1.25).all()


def test_daily_quantiles_are_ordered_and_cover_their_level():
    rng = np.random.default_rng(7)
    n_days, n_items, test_start, horizon = 428, 30, 400, 28
    level = rng.uniform(5.0, 50.0, size=n_items)
    demand = rng.gamma(4.0, level / 4.0, size=(n_days, n_items))  # no ties, one law every day
    settings = {"max_rows": 60_000, **FAST}
    quantiles = lgbm_quantile_daily(demand, test_start, horizon, TAUS, **settings)
    assert quantiles.shape == (len(TAUS), horizon, n_items)
    assert (quantiles >= 0).all() and (np.diff(quantiles, axis=0) >= 0).all()
    coverage = (demand[test_start:][None] <= quantiles).mean(axis=(1, 2))
    np.testing.assert_allclose(coverage, TAUS, atol=0.06)
    # Levels given out of order come back in the order asked for.
    flipped = lgbm_quantile_daily(demand, test_start, horizon, TAUS[::-1], **settings)
    np.testing.assert_allclose(flipped, quantiles[::-1])


def test_a_short_history_falls_back_to_the_weekday_forecasts():
    demand = weekly_demand(seed=8, n_days=60, n_items=3)
    # Days 28 to 32 can be origins: 5 origins x 28 steps x 3 series is 420 rows.
    point = lgbm_daily(demand, 60, 28, min_rows=421, **FAST)
    np.testing.assert_allclose(point, weekday_mean_daily(demand, 60, 28))
    quantiles = lgbm_quantile_daily(demand, 60, 28, TAUS, min_rows=421, **FAST)
    np.testing.assert_allclose(quantiles, weekday_quantile_daily(demand, 60, 28, TAUS))
    model = lgbm_daily(demand, 60, 28, min_rows=420, **FAST)
    assert model.shape == (28, 3) and not np.allclose(model, point)


def test_daily_lightgbm_rejects_bad_arguments():
    demand = weekly_demand(seed=9, n_days=120, n_items=3)
    with pytest.raises(ValueError, match="shape"):
        lgbm_daily(demand[:, 0], 92, 28)
    with pytest.raises(ValueError, match="one season"):
        lgbm_daily(demand, 3, 28)
    with pytest.raises(ValueError, match="at least 1"):
        lgbm_daily(demand, 92, 0)
    with pytest.raises(ValueError, match="Unknown hyperparameters"):
        lgbm_daily(demand, 92, 28, params={"depth": 3})
    with pytest.raises(ValueError, match="day_features"):
        lgbm_daily(demand, 92, 28, day_features=np.zeros((100, 2)))  # 120 days are needed
    with pytest.raises(ValueError, match="series_features"):
        lgbm_daily(demand, 92, 28, series_features=np.zeros((4, 1)))
    with pytest.raises(ValueError, match="prices"):
        lgbm_daily(demand, 92, 28, prices=np.ones((120, 2)))
    with pytest.raises(ValueError, match="taus"):
        lgbm_quantile_daily(demand, 92, 28, [0.5, 1.0])
    with pytest.raises(ValueError, match="origin"):
        origin_features(demand, 0)


def test_calendar_features_describe_each_day_ahead_of_time():
    n_days = 40
    dates = pd.date_range(START, periods=n_days, freq="D")
    calendar = pd.DataFrame(
        {
            "event_name_1": [None] * n_days,
            "event_type_1": [None] * n_days,
            "snap_CA": (dates.day <= 10).astype(int),
            "snap_TX": (dates.day % 2).astype(int),
        },
        index=dates,
    )
    calendar.loc[dates[9], ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    calendar.loc[dates[20], ["event_name_1", "event_type_1"]] = ["Christmas", "National"]
    items = pd.DataFrame({"dept_id": ["FOODS_1"] * 2, "state_id": ["CA"] * 2})
    history = History(np.zeros((n_days, 2)), None, dates, calendar, items)

    values, names = calendar_features(history)
    assert values.shape == (n_days, len(names))
    assert "snap_CA" in names and "snap_TX" not in names  # no series is in Texas
    column = dict(zip(names, values.T, strict=True))
    np.testing.assert_array_equal(column["day_of_month"], dates.day)
    np.testing.assert_array_equal(column["snap_CA"], dates.day <= 10)
    assert column["event_sporting"].sum() == 1 and column["event_sporting"][9] == 1
    assert column["event_national"][20] == 1 and column["closed"].sum() == 1
    assert column["closed"][20] == 1
    np.testing.assert_array_equal(np.flatnonzero(column["event_tomorrow"]), [8, 19])
    np.testing.assert_array_equal(np.flatnonzero(column["event_yesterday"]), [10, 21])
    assert column["events_next_week"][2] == 1 and column["events_next_week"][9] == 0
    assert column["events_next_week"][13] == 1 and np.isfinite(values).all()
