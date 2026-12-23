import numpy as np
import pandas as pd
import pytest

from invopt.eda import seasonality as se


def daily_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2011-01-29", periods=n, name="date")


def test_acf_of_a_weekly_signal_peaks_at_lag_seven():
    rng = np.random.default_rng(0)
    n = 700
    x = np.tile([5.0, 4.0, 1.0, 1.0, 1.0, 2.0, 3.0], n // 7) + rng.normal(0, 0.2, size=n)
    rho = se.acf(x, max_lag=10)
    assert rho[0] == 1.0
    assert int(np.argmax(rho[1:])) + 1 == 7
    assert rho[7] > 0.9
    assert rho[3] == pytest.approx(np.corrcoef(x[:-3], x[3:])[0, 1], abs=0.02)
    assert np.isnan(se.acf(np.ones(20), 3)).all()  # a constant has no autocorrelation


def test_pacf_of_an_ar1_cuts_off_after_lag_one():
    rng = np.random.default_rng(1)
    noise = rng.normal(size=6000)
    x = np.zeros(6000)
    for t in range(1, 6000):
        x[t] = 0.7 * x[t - 1] + noise[t]
    partial = se.pacf(x, max_lag=6)
    assert partial[1] == pytest.approx(0.7, abs=0.03)
    assert np.abs(partial[2:]).max() < 0.06
    # The plain autocorrelation decays instead of cutting off.
    assert se.acf(x, 2)[2] == pytest.approx(0.49, abs=0.05)


def test_series_acf_starts_at_the_first_sale():
    rng = np.random.default_rng(2)
    n = 500
    x = np.tile([6.0, 5.0, 2.0, 1.0, 1.0, 2.0, 4.0], n // 7 + 1)[:n] + rng.poisson(1.0, size=n)
    demand = pd.DataFrame({"full": x, "late": np.r_[np.zeros(300), x[:200]]}, index=daily_index(n))
    table = se.series_acf(demand, lags=(1, 7))
    direct = se.acf(x[:200], 7)
    assert table.loc["late", "lag_7"] == pytest.approx(direct[7])
    assert table.loc["late", "n"] == 200
    assert table.loc["late", "band"] == pytest.approx(1.96 / np.sqrt(200))
    assert table.loc["full", "lag_7"] > table.loc["full", "band"]


def test_periodogram_finds_the_cycle_length():
    steps = np.arange(700)
    x = 10.0 + 0.01 * steps + 3.0 * np.sin(2 * np.pi * steps / 7.0)
    spectrum = se.periodogram(x)
    top = spectrum.loc[spectrum["power"].idxmax()]
    assert top["period"] == pytest.approx(7.0)
    assert top["share"] > 0.95
    assert spectrum["share"].sum() == pytest.approx(1.0)


def test_stl_components_add_back_and_strength_separates_signal_from_noise():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(3)
    n = 52 * 5
    steps = np.arange(n)
    seasonal = pd.Series(
        100.0 + 20.0 * np.sin(2 * np.pi * steps / 52.0) + rng.normal(0, 0.5, size=n),
        index=pd.date_range("2011-01-29", periods=n, freq="7D"),
    )
    parts = se.stl_components(seasonal, period=52)
    np.testing.assert_allclose(
        parts["trend"] + parts["seasonal"] + parts["remainder"], parts["observed"]
    )
    assert se.strength(parts)["seasonal"] > 0.95

    noise = pd.Series(rng.normal(100.0, 5.0, size=n), index=seasonal.index)
    assert se.strength(se.stl_components(noise, period=52))["seasonal"] < 0.5


def test_series_strength_needs_two_full_periods():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(4)
    n = 52 * 4
    steps = np.arange(n)
    signal = 50.0 + 15.0 * np.sin(2 * np.pi * steps / 52.0) + rng.normal(0, 1.0, size=n)
    weekly = pd.DataFrame(
        {"long": signal, "short": np.r_[np.zeros(n - 60), signal[:60]]},
        index=pd.date_range("2011-01-29", periods=n, freq="7D"),
    )
    table = se.series_strength(weekly, period=52)
    assert table.loc["long", "seasonal_strength"] > 0.9
    assert np.isnan(table.loc["short", "seasonal_strength"])
    assert table.loc["short", "n"] == 60


def test_rolling_and_yearly_level():
    dates = pd.date_range("2012-01-01", "2013-12-31", name="date")
    total = pd.Series(np.where(dates.year == 2012, 100.0, 150.0), index=dates)

    yearly = se.yearly_level(total)
    assert yearly["n_days"].tolist() == [366, 365]
    assert yearly["daily_mean"].tolist() == [100.0, 150.0]
    assert yearly.loc[2013, "yoy"] == pytest.approx(0.5)
    by_group = se.yearly_level(pd.DataFrame({"a": total, "b": 2 * total}))
    assert by_group.loc[2013].tolist() == [150.0, 300.0]

    rolling = se.rolling_level(total, window=31)
    assert rolling["mean"].iloc[100] == pytest.approx(100.0)
    assert rolling["cv"].iloc[100] == pytest.approx(0.0)
    assert rolling["mean"].iloc[:15].isna().all()  # no full window yet


def test_level_shift_is_two_when_the_rate_doubles():
    n = 900
    doubled = np.r_[np.full(450, 3.0), np.full(450, 6.0)]
    demand = pd.DataFrame(
        {
            "doubled": doubled,
            "late_and_short": np.r_[np.zeros(700), np.full(200, 2.0)],
            "late_doubled": np.r_[np.zeros(100), np.full(400, 1.0), np.full(400, 2.0)],
        },
        index=daily_index(n),
    )
    shift = se.level_shift(demand, split_days=365)
    assert shift["doubled"] == pytest.approx(2.0)
    assert np.isnan(shift["late_and_short"])  # fewer than two years of active days
    assert shift["late_doubled"] == pytest.approx(2.0)


def test_unit_root_tests_tell_noise_from_a_random_walk():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(5)
    noise = rng.normal(size=1000)
    walk = np.cumsum(rng.normal(size=1000))

    stationary = se.stationarity_tests(noise)
    assert stationary["adf_p"] < 0.01
    assert stationary["kpss_p"] > 0.05

    wandering = se.stationarity_tests(walk)
    assert wandering["adf_p"] > 0.05
    assert wandering["kpss_p"] < 0.05

    differenced = se.stationarity_tests(walk, diff=1)
    assert differenced["adf_p"] < 0.01

    weekly = np.tile([5.0, 4.0, 1.0, 1.0, 1.0, 2.0, 3.0], 150) + np.cumsum(
        rng.normal(0, 0.05, 1050)
    )
    assert se.stationarity_tests(weekly, seasonal_diff=7)["adf_p"] < 0.01


def test_taylor_slope_recovers_the_power():
    mean = np.linspace(0.5, 50.0, 40)
    fit = se.taylor_slope(mean, 3.0 * mean**1.5)
    assert fit["slope"] == pytest.approx(1.5)
    assert fit["intercept"] == pytest.approx(np.log(3.0))
    with_bad = se.taylor_slope(np.r_[mean, 0.0, np.nan], np.r_[3.0 * mean**1.5, 1.0, 1.0])
    assert with_bad["n"] == 40
