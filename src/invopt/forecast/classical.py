"""Classical baselines: a level method combined with a rule for the quantiles.

A baseline here is built from two parts.

The **level** says how much an item sells per day, or over a window, as seen from the
days before:

* :func:`moving_average_rate`: mean of the last few weeks;
* :func:`croston_rate`: Croston (1972), smoothed demand size over smoothed interval;
* :func:`tsb_rate`: Teunter, Syntetos and Babai (2011), smoothed demand probability times
  smoothed size, which decays through a run of zeros where Croston stays flat;
* :func:`seasonal_naive_totals`: the same weekdays one week earlier.

The **quantile rule** turns the mean of the window total into quantiles:

* ``"normal"``: mean plus ``z`` times the standard deviation of daily demand times the
  square root of the horizon. The textbook safety stock.
* ``"normal_rmse"``: mean plus ``z`` times the root mean squared error of the method's own
  recent forecasts of the window total.
* ``"poisson"``: a Poisson count with that mean.
* ``"negbin"``: a negative binomial count with that mean and a variance-to-mean ratio
  estimated from the method's own recent squared errors.
* ``"residual"``: mean plus the empirical quantile of the method's own recent errors.

Days before an item's first sale are not demand and are left out everywhere. Every array
indexed by day ``s`` is computed from rows before ``s``.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy import stats

from invopt.forecast.base import Forecaster, History

LEVELS = ("moving_average", "croston", "tsb", "seasonal_naive")
RULES = ("normal", "normal_rmse", "poisson", "negbin", "residual")


def _as_demand(demand: np.ndarray) -> np.ndarray:
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2:
        raise ValueError("demand must have shape (days, items).")
    return demand


def _active(demand: np.ndarray) -> np.ndarray:
    """True from each item's first sale on."""
    return np.maximum.accumulate(demand > 0, axis=0)


def _trailing(values: np.ndarray, counted: np.ndarray, window: int) -> tuple[np.ndarray, ...]:
    """Sum of ``values`` and number of ``counted`` rows over the ``window`` rows before each row."""
    n_days = values.shape[0]
    zero = np.zeros((1, values.shape[1]))
    total = np.vstack([zero, np.cumsum(np.where(counted, values, 0.0), axis=0)])
    count = np.vstack([zero, np.cumsum(counted, axis=0)])
    stop = np.arange(n_days)
    start = np.maximum(stop - window, 0)
    return total[stop] - total[start], count[stop] - count[start]


def moving_average_rate(demand: np.ndarray, window: int = 28) -> np.ndarray:
    """Mean daily demand over the ``window`` days before each day, shape (days, items).

    Only days from the item's first sale on are averaged. Zero before the first sale.
    """
    demand = _as_demand(demand)
    if window < 1:
        raise ValueError("window must be at least 1.")
    total, count = _trailing(demand, _active(demand), window)
    return np.where(count > 0, total / np.maximum(count, 1), 0.0)


def daily_sigma(demand: np.ndarray, window: int = 91) -> np.ndarray:
    """Standard deviation of daily demand over the ``window`` days before each day.

    Only days from the item's first sale on are used. Zero with fewer than two such days.
    """
    demand = _as_demand(demand)
    if window < 2:
        raise ValueError("window must be at least 2.")
    active = _active(demand)
    total, count = _trailing(demand, active, window)
    squares, _ = _trailing(demand**2, active, window)
    mean = total / np.maximum(count, 1)
    variance = (squares - count * mean**2) / np.maximum(count - 1, 1)
    return np.where(count > 1, np.sqrt(np.clip(variance, 0.0, None)), 0.0)


def croston_rate(demand: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Croston's forecast of demand per day, shape (days, items).

    The size of a sale and the interval between sales are smoothed separately, each only
    on days with a sale. The rate is size over interval and stays flat between sales. It
    starts at an item's first sale; until the second sale the interval is the number of
    days seen so far. Zero before the first sale.
    """
    demand = _as_demand(demand)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must lie in (0, 1].")
    n_days, n_items = demand.shape
    rate = np.zeros((n_days, n_items))
    size = np.zeros(n_items)
    interval = np.ones(n_items)
    since = np.zeros(n_items)  # days since the last sale
    n_sales = np.zeros(n_items, dtype=int)
    for day in range(n_days):
        seen = np.where(n_sales >= 2, interval, since + 1.0)
        rate[day] = np.where(n_sales >= 1, size / seen, 0.0)

        today = demand[day]
        sold = today > 0
        since = np.where(n_sales >= 1, since + 1.0, 0.0)
        first, second, later = sold & (n_sales == 0), sold & (n_sales == 1), sold & (n_sales >= 2)
        size = np.where(first, today, np.where(sold, size + alpha * (today - size), size))
        interval = np.where(
            second, since, np.where(later, interval + alpha * (since - interval), interval)
        )
        since = np.where(sold, 0.0, since)
        n_sales = n_sales + sold
    return rate


def tsb_rate(demand: np.ndarray, alpha: float = 0.1, beta: float = 0.1) -> np.ndarray:
    """The TSB forecast of demand per day, shape (days, items).

    The probability of a sale is smoothed every day with ``beta`` and the size of a sale
    on days with a sale with ``alpha``. The rate is their product, so it falls through a
    run of days without sales. It starts at an item's first sale. Zero before it.
    """
    demand = _as_demand(demand)
    if not (0.0 < alpha <= 1.0 and 0.0 < beta <= 1.0):
        raise ValueError("alpha and beta must lie in (0, 1].")
    n_days, n_items = demand.shape
    rate = np.zeros((n_days, n_items))
    size = np.zeros(n_items)
    probability = np.zeros(n_items)
    started = np.zeros(n_items, dtype=bool)
    for day in range(n_days):
        rate[day] = probability * size

        today = demand[day]
        sold = today > 0
        first = sold & ~started
        size = np.where(first, today, np.where(sold, size + alpha * (today - size), size))
        probability = np.where(
            first, 1.0, np.where(started, probability + beta * (sold - probability), probability)
        )
        started = started | sold
    return rate


def window_totals(demand: np.ndarray, horizon: int) -> np.ndarray:
    """Demand over days ``s, ..., s + horizon - 1`` for every ``s``. NaN where days are missing."""
    demand = _as_demand(demand)
    n_days = demand.shape[0]
    cumulative = np.vstack([np.zeros((1, demand.shape[1])), np.cumsum(demand, axis=0)])
    stop = np.minimum(np.arange(n_days) + horizon, n_days)
    totals = cumulative[stop] - cumulative[:n_days]
    totals[np.arange(n_days) + horizon > n_days] = np.nan
    return totals


def seasonal_naive_totals(demand: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """For every day ``s``, the demand of the window's weekdays in the latest week before ``s``.

    Shape (days, items). NaN while that week lies before the start of the data or before
    the item's first sale.
    """
    demand = _as_demand(demand)
    if horizon < 1 or season < 1:
        raise ValueError("horizon and season must be at least 1.")
    n_days = demand.shape[0]
    days = np.arange(n_days)
    active = _active(demand)
    totals = np.zeros_like(demand)
    known = np.ones_like(demand, dtype=bool)
    for step in range(horizon):
        source = days + step - season * (step // season + 1)
        inside = source >= 0
        rows = np.where(inside, source, 0)
        totals += np.where(inside[:, None], demand[rows], 0.0)
        known &= inside[:, None] & active[rows]
    return np.where(known, totals, np.nan)


def weekday_window_factor(
    history: History, test_start: int, horizon: int, weeks: int = 52
) -> np.ndarray:
    """What to multiply a daily rate by to get the window total, given the weekdays in it.

    A weekday index is estimated per department from its total sales over the ``weeks``
    weeks before ``test_start``: sales on that weekday over sales on an average day. The
    factor for day ``s`` is the sum of the index over days ``s, ..., s + horizon - 1``, so
    it is ``horizon`` when weekdays do not matter. Shape (days, items).
    """
    demand = history.demand
    n_days, n_items = demand.shape
    n_weeks = min(weeks, test_start // 7)
    if n_weeks < 4:
        return np.full((n_days, n_items), float(horizon))
    codes, _ = pd.factorize(history.items["dept_id"].to_numpy())
    sample = demand[test_start - 7 * n_weeks : test_start]
    by_dept = np.stack([sample[:, codes == code].sum(axis=1) for code in range(codes.max() + 1)])
    weekly = by_dept.reshape(by_dept.shape[0], n_weeks, 7).mean(axis=1)  # (departments, 7)
    overall = weekly.mean(axis=1, keepdims=True)
    index = np.where(overall > 0, weekly / np.where(overall > 0, overall, 1.0), 1.0)

    # Position 0 of ``sample`` is a whole number of weeks before ``test_start``.
    position = (np.arange(n_days + horizon) - test_start) % 7
    per_day = index[:, position]  # (departments, days + horizon)
    running = np.concatenate([np.zeros((index.shape[0], 1)), np.cumsum(per_day, axis=1)], axis=1)
    factor = running[:, horizon : horizon + n_days] - running[:, :n_days]
    return factor[codes].T


def _mean_of_window(
    history: History,
    test_start: int,
    horizon: int,
    level: str,
    weekday_index: bool,
    settings: dict,
) -> np.ndarray:
    """The level method's forecast of the window total for every day. NaN where it has none."""
    demand = history.demand
    if level == "seasonal_naive":
        return seasonal_naive_totals(demand, horizon)
    if level == "moving_average":
        rate = moving_average_rate(demand, settings["ma_window"])
    elif level == "croston":
        rate = croston_rate(demand, settings["alpha"])
    else:
        rate = tsb_rate(demand, settings["alpha"], settings["beta"])
    factor = float(horizon)
    if weekday_index:
        factor = weekday_window_factor(history, test_start, horizon, settings["weekday_weeks"])
    seen_before = np.vstack([np.zeros((1, demand.shape[1]), dtype=bool), _active(demand)[:-1]])
    return np.where(seen_before, rate * factor, np.nan)


def count_quantiles(mean: np.ndarray, ratio: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Quantiles of counts with the given mean and variance-to-mean ratio, shape (taus, items).

    A ratio of one, or below, gives a Poisson; above one a negative binomial.
    """
    level = taus[:, None]
    positive = mean > 0
    safe_mean = np.where(positive, mean, 1.0)
    out = stats.poisson.ppf(level, safe_mean[None])
    spread = ratio > 1.001
    if spread.any():
        safe_ratio = np.where(spread, ratio, 2.0)
        wide = stats.nbinom.ppf(
            level, (safe_mean / (safe_ratio - 1.0))[None], (1.0 / safe_ratio)[None]
        )
        out = np.where(spread[None], wide, out)
    return np.where(positive[None], out, 0.0)


def _recent_errors(day: int, horizon: int, error_window: int) -> slice:
    """The rows of the latest forecasts whose windows have ended before ``day``.

    A forecast made on day s is checked against days s to s + horizon - 1, so on ``day``
    the latest error that is known belongs to day - horizon.
    """
    stop = day - horizon + 1
    return slice(max(stop - error_window, 0), max(stop, 0))


def _negbin_ratio(
    errors: np.ndarray, mean: np.ndarray, recent: slice, unseen: np.ndarray | None = None
) -> np.ndarray:
    """Variance-to-mean ratio of the window total from a method's own recent errors.

    ``unseen`` adds variance of the window totals that their errors do not show, same
    shape as ``errors``.
    """
    known = np.isfinite(errors[recent])
    squares = np.where(known, errors[recent] ** 2, 0.0).sum(axis=0)
    if unseen is not None:
        squares = squares + np.where(known, unseen[recent], 0.0).sum(axis=0)
    expected = np.where(known, mean[recent], 0.0).sum(axis=0)
    return np.where(expected > 0, squares / np.where(expected > 0, expected, 1.0), 1.0)


def quantiles_from_mean(
    demand: np.ndarray,
    mean: np.ndarray,
    test_start: int,
    horizon: int,
    taus: Sequence[float],
    rule: str = "negbin",
    error_window: int = 91,
) -> np.ndarray:
    """Turn forecasts of the mean of each window into quantiles, with one of ``RULES``.

    Args:
        demand: Unit sales, shape (days, items).
        mean: For every day ``s`` the forecast of the demand over ``s, ..., s + horizon - 1``,
            made from rows before ``s``. NaN where there is no forecast: the quantiles are
            then zero, and the day is left out of the error statistics.
        test_start: First day to return quantiles for.
        horizon: Days in a window.
        taus: Quantile levels, strictly between 0 and 1.
        rule: How the spread is set, see the module docstring.
        error_window: How many of the latest known errors of ``mean``, or for ``"normal"``
            how many recent days, the spread is estimated from.

    Returns:
        Quantiles of shape (len(taus), days - test_start, items), not below zero. The
        quantiles for day ``t`` use errors of forecasts made up to day ``t - horizon``,
        the latest whose windows have ended.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}.")
    if error_window < 2:
        raise ValueError("error_window must be at least 2.")
    levels = np.asarray(taus, dtype=float)
    if levels.ndim != 1 or np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("taus must lie strictly between 0 and 1.")
    demand = _as_demand(demand)
    n_days, n_items = demand.shape
    if not horizon <= test_start <= n_days:
        raise ValueError("test_start must leave at least `horizon` days of history.")
    errors = window_totals(demand, horizon) - mean
    z = np.array([NormalDist().inv_cdf(tau) for tau in levels])[:, None]
    sigma = daily_sigma(demand, error_window) * np.sqrt(horizon) if rule == "normal" else None

    out = np.empty((levels.size, n_days - test_start, n_items))
    for i, day in enumerate(range(test_start, n_days)):
        center = np.nan_to_num(mean[day], nan=0.0)
        recent = _recent_errors(day, horizon, error_window)
        known = np.isfinite(errors[recent])
        if rule == "normal":
            out[:, i] = center + z * sigma[day]
        elif rule == "poisson":
            out[:, i] = count_quantiles(center, np.ones(n_items), levels)
        elif rule == "normal_rmse":
            squares = np.where(known, errors[recent] ** 2, 0.0).sum(axis=0)
            out[:, i] = center + z * np.sqrt(squares / np.maximum(known.sum(axis=0), 1))
        elif rule == "negbin":
            out[:, i] = count_quantiles(center, _negbin_ratio(errors, mean, recent), levels)
        else:
            filled = np.where(known.any(axis=0), errors[recent], 0.0)
            spread = np.nanquantile(filled, levels, axis=0) if filled.shape[0] else 0.0
            out[:, i] = center + spread
    return np.clip(out, 0.0, None)


def classical(
    level: str = "moving_average",
    rule: str = "negbin",
    weekday_index: bool = False,
    ma_window: int = 28,
    error_window: int = 91,
    alpha: float = 0.1,
    beta: float = 0.1,
    weekday_weeks: int = 52,
) -> Forecaster:
    """Build a baseline forecaster from a level method and a quantile rule.

    Args:
        level: One of ``LEVELS``.
        rule: One of ``RULES``.
        weekday_index: Scale the window total by a department weekday index. Not for
            ``seasonal_naive``, which is aligned by weekday already.
        ma_window: Days averaged by the moving average.
        error_window: How many of the method's own recent forecasts, or for ``"normal"``
            how many recent days, the spread is estimated from.
        alpha: Smoothing of the demand size in Croston and TSB, and of Croston's interval.
        beta: Smoothing of the demand probability in TSB.
        weekday_weeks: Weeks of history behind the weekday index.

    Returns:
        A forecaster with the interface of ``invopt.forecast.base``. With the ``"negbin"``
        rule it carries ``moments``: the mean and the variance-to-mean ratio behind its
        quantiles, which ``invopt.forecast.censored`` reads.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}.")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}.")
    if weekday_index and level == "seasonal_naive":
        raise ValueError("seasonal_naive is aligned by weekday already.")
    if error_window < 2:
        raise ValueError("error_window must be at least 2.")
    settings = {
        "ma_window": ma_window,
        "alpha": alpha,
        "beta": beta,
        "weekday_weeks": weekday_weeks,
    }

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        if not horizon <= test_start <= history.n_days:
            raise ValueError("test_start must leave at least `horizon` days of history.")
        mean = _mean_of_window(history, test_start, horizon, level, weekday_index, settings)
        return quantiles_from_mean(
            history.demand, mean, test_start, horizon, taus, rule, error_window
        )

    def moments(
        history: History, test_start: int, horizon: int, unseen: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The mean of each window total and its variance-to-mean ratio.

        Both of shape (days - test_start, items). The quantiles of ``forecast`` are
        ``count_quantiles`` of the two. ``unseen`` is variance per day and item that the
        demand rows do not show, shape (days, items): it is added, summed over each
        window, to the squared errors behind the ratio.
        """
        if not horizon <= test_start <= history.n_days:
            raise ValueError("test_start must leave at least `horizon` days of history.")
        mean = _mean_of_window(history, test_start, horizon, level, weekday_index, settings)
        errors = window_totals(history.demand, horizon) - mean
        hidden = None if unseen is None else window_totals(np.asarray(unseen, float), horizon)
        days = range(test_start, history.n_days)
        ratio = [
            _negbin_ratio(errors, mean, _recent_errors(day, horizon, error_window), hidden)
            for day in days
        ]
        shape = (len(days), history.demand.shape[1])
        return (
            np.nan_to_num(mean[test_start:], nan=0.0),
            np.array(ratio, dtype=float).reshape(shape),
        )

    if rule == "negbin":
        forecast.moments = moments
    return forecast
