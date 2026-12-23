"""Autocorrelation, seasonal and trend strength, level changes and stationarity tests."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from invopt.eda._util import require


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelation at lags 0 to ``max_lag``. Entry 0 is 1."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    out = np.full(max_lag + 1, np.nan)
    denom = float(x @ x)
    if denom == 0:
        return out
    out[0] = 1.0
    for lag in range(1, min(max_lag, x.size - 1) + 1):
        out[lag] = float(x[:-lag] @ x[lag:]) / denom
    return out


def pacf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Partial autocorrelation at lags 0 to ``max_lag``, by the Durbin-Levinson recursion."""
    rho = acf(x, max_lag)
    out = np.full(max_lag + 1, np.nan)
    out[0] = 1.0
    if max_lag < 1 or not np.isfinite(rho[1]):
        return out
    phi = np.zeros((max_lag + 1, max_lag + 1))
    phi[1, 1] = out[1] = rho[1]
    for k in range(2, max_lag + 1):
        if not np.isfinite(rho[k]):
            break
        previous = phi[k - 1, 1:k]
        denom = 1.0 - float(previous @ rho[1:k])
        if denom == 0:
            break
        phi[k, k] = (rho[k] - float(previous @ rho[k - 1 : 0 : -1])) / denom
        phi[k, 1:k] = previous - phi[k, k] * previous[::-1]
        out[k] = phi[k, k]
    return out


def series_acf(demand: pd.DataFrame, lags: tuple[int, ...] = (1, 7, 14, 28, 364)) -> pd.DataFrame:
    """Autocorrelation of each series at the given lags, on its active days.

    Returns one column per lag (``lag_7`` and so on), ``n`` (active days) and ``band``,
    the 95% band ``1.96 / sqrt(n)`` that an uncorrelated series stays inside.
    """
    values = demand.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    out = np.full((values.shape[1], len(lags)), np.nan)
    n_active = active.sum(axis=0)
    for j in range(values.shape[1]):
        x = values[active[:, j], j]
        if x.size < 3:
            continue
        x = x - x.mean()
        denom = float(x @ x)
        if denom == 0:
            continue
        for i, lag in enumerate(lags):
            if lag < x.size:
                out[j, i] = float(x[:-lag] @ x[lag:]) / denom
    table = pd.DataFrame(out, index=demand.columns, columns=[f"lag_{lag}" for lag in lags])
    table["n"] = n_active
    with np.errstate(divide="ignore"):
        table["band"] = 1.96 / np.sqrt(n_active)
    return table


def periodogram(x: np.ndarray | pd.Series) -> pd.DataFrame:
    """Spectral power by cycle length, after removing a straight-line trend.

    Returns ``frequency`` (cycles per observation), ``period`` (observations per cycle),
    ``power`` and ``share`` (of total power), from the longest cycle to the shortest.
    """
    values = np.asarray(x, dtype=float)
    steps = np.arange(values.size)
    values = values - np.polyval(np.polyfit(steps, values, 1), steps)
    power = np.abs(np.fft.rfft(values))[1:] ** 2
    frequency = np.fft.rfftfreq(values.size)[1:]
    total = power.sum()
    return pd.DataFrame(
        {
            "frequency": frequency,
            "period": 1.0 / frequency,
            "power": power,
            "share": power / total if total > 0 else np.nan,
        }
    )


def stl_components(x: pd.Series, period: int, robust: bool = True) -> pd.DataFrame:
    """STL decomposition into ``trend``, ``seasonal`` and ``remainder``, plus ``observed``."""
    seasonal = require("statsmodels.tsa.seasonal", "STL decomposition")
    fit = seasonal.STL(x.to_numpy(dtype=float), period=period, robust=robust).fit()
    return pd.DataFrame(
        {
            "observed": x.to_numpy(dtype=float),
            "trend": fit.trend,
            "seasonal": fit.seasonal,
            "remainder": fit.resid,
        },
        index=x.index,
    )


def strength(components: pd.DataFrame) -> dict[str, float]:
    """Strength of trend and of seasonality from an STL decomposition, each in [0, 1].

    ``max(0, 1 - Var(remainder) / Var(component + remainder))``, as defined in Hyndman and
    Athanasopoulos, Forecasting: Principles and Practice (3rd ed., section 4.3), following
    Wang, Smith and Hyndman (2006). Near 1 means the component dominates the noise.
    """
    remainder = components["remainder"].to_numpy(dtype=float)
    var_remainder = remainder.var()
    out = {}
    for name in ("trend", "seasonal"):
        var_both = (components[name].to_numpy(dtype=float) + remainder).var()
        out[name] = max(0.0, 1.0 - var_remainder / var_both) if var_both > 0 else 0.0
    return out


def series_strength(frame: pd.DataFrame, period: int = 52) -> pd.DataFrame:
    """Trend and seasonal strength of every column, each from its first nonzero row onward.

    Meant for weekly totals with ``period=52``. A series needs more than two full periods
    of history; shorter ones get NaN.
    """
    values = frame.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    out = np.full((values.shape[1], 2), np.nan)
    for j in range(values.shape[1]):
        x = values[active[:, j], j]
        if x.size <= 2 * period or x.var() == 0:
            continue
        result = strength(stl_components(pd.Series(x), period, robust=False))
        out[j] = result["trend"], result["seasonal"]
    table = pd.DataFrame(out, index=frame.columns, columns=["trend_strength", "seasonal_strength"])
    table["n"] = active.sum(axis=0)
    return table


def rolling_level(total: pd.Series, window: int = 91) -> pd.DataFrame:
    """Centred rolling ``mean``, ``std`` and ``cv`` (std over mean) of a daily total."""
    rolling = total.rolling(window, center=True, min_periods=window)
    table = pd.DataFrame({"mean": rolling.mean(), "std": rolling.std()})
    table["cv"] = table["std"] / table["mean"]
    return table


def yearly_level(total: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Mean daily demand by calendar year.

    For a Series: ``n_days``, ``daily_mean`` and ``yoy`` (change on the year before). The
    daily mean keeps partial first and last years comparable, though their mix of seasons
    differs. For a table: daily mean per year, one column per input column.
    """
    years = total.index.year
    if isinstance(total, pd.DataFrame):
        return total.groupby(years).mean()
    table = pd.DataFrame(
        {"n_days": total.groupby(years).size(), "daily_mean": total.groupby(years).mean()}
    )
    table["yoy"] = table["daily_mean"].pct_change()
    return table


def level_shift(demand: pd.DataFrame, split_days: int = 365) -> pd.Series:
    """Mean demand in a series' last ``split_days`` active days over its first ``split_days``.

    2.0 means the item sells twice as fast at the end as at the start. NaN when the series
    has fewer than ``2 * split_days`` active days.
    """
    values = demand.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    out = np.full(values.shape[1], np.nan)
    for j in range(values.shape[1]):
        x = values[active[:, j], j]
        if x.size >= 2 * split_days and x[:split_days].mean() > 0:
            out[j] = x[-split_days:].mean() / x[:split_days].mean()
    return pd.Series(out, index=demand.columns, name="level_shift")


def stationarity_tests(
    x: np.ndarray | pd.Series, diff: int = 0, seasonal_diff: int = 0
) -> dict[str, float]:
    """ADF and KPSS tests on a series, optionally after differencing.

    The two tests have opposite null hypotheses. ADF: the series has a unit root, so a
    small ``adf_p`` is evidence of stationarity. KPSS: the series is stationary around a
    constant, so a small ``kpss_p`` is evidence against it. statsmodels reports KPSS
    p-values only between 0.01 and 0.1.

    Args:
        x: The series.
        diff: Number of first differences to take.
        seasonal_diff: Lag of one seasonal difference to take first, for example 7.
    """
    stattools = require("statsmodels.tsa.stattools", "Stationarity tests")
    values = np.asarray(x, dtype=float)
    if seasonal_diff > 0:
        values = values[seasonal_diff:] - values[:-seasonal_diff]
    for _ in range(diff):
        values = np.diff(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, *_ = stattools.adfuller(values, autolag="AIC")
        kpss_stat, kpss_p, *_ = stattools.kpss(values, regression="c", nlags="auto")
    return {
        "adf_stat": float(adf_stat),
        "adf_p": float(adf_p),
        "kpss_stat": float(kpss_stat),
        "kpss_p": float(kpss_p),
    }


def taylor_slope(mean: np.ndarray | pd.Series, var: np.ndarray | pd.Series) -> dict[str, float]:
    """Slope of log variance on log mean across series (Taylor's law).

    A slope of 1 is what Poisson demand gives. A slope near 2 means the standard deviation
    grows in proportion to the mean, which is the case a log transform stabilises.
    """
    mean = np.asarray(mean, dtype=float)
    var = np.asarray(var, dtype=float)
    keep = np.isfinite(mean) & np.isfinite(var) & (mean > 0) & (var > 0)
    slope, intercept = np.polyfit(np.log(mean[keep]), np.log(var[keep]), 1)
    return {"slope": float(slope), "intercept": float(intercept), "n": int(keep.sum())}
