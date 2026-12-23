"""Simple forecasts of each of the next ``horizon`` days, made from one origin.

These serve the M5-style side evaluation in ``invopt.m5_score``. They differ from
``invopt.forecast.baselines`` in what they forecast: there, one number per test day for
the total over the protection interval; here, one number per day ahead, all from the
data before ``test_start``.

Every function reads rows before ``test_start`` only, and returns the day-ahead axis
first: row ``h`` is the forecast for day ``test_start + h``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _history(demand: np.ndarray, test_start: int, horizon: int, season: int) -> np.ndarray:
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2:
        raise ValueError("demand must have shape (days, items).")
    if horizon < 1 or season < 1:
        raise ValueError("horizon and season must be at least 1.")
    if not season <= test_start <= demand.shape[0]:
        raise ValueError("test_start must leave at least one season of history.")
    return demand[:test_start]


def _season_samples(history: np.ndarray, weeks: int, season: int) -> np.ndarray:
    """The last ``weeks`` seasons of history, shape (weeks, season, items).

    Position ``j`` along the season axis lines up with forecast steps ``h`` where
    ``h % season == j``. Days before an item's first sale are NaN: they are not demand.
    An item with no sale in the window gets zeros.
    """
    if weeks < 1:
        raise ValueError("weeks must be at least 1.")
    n_weeks = min(weeks, history.shape[0] // season)
    start = history.shape[0] - n_weeks * season
    active = np.maximum.accumulate(history > 0, axis=0)[start:]
    block = np.where(active, history[start:], np.nan).reshape(n_weeks, season, -1)
    empty = ~np.isfinite(block).any(axis=0, keepdims=True)
    return np.where(empty, 0.0, block)


def _tile(per_position: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Repeat values along the season axis (second to last) out to ``horizon`` days."""
    return np.take(per_position, np.arange(horizon) % season, axis=-2)


def seasonal_naive_daily(
    demand: np.ndarray, test_start: int, horizon: int, season: int = 7
) -> np.ndarray:
    """Each day repeats the same weekday of the last week before ``test_start``.

    This is the sNaive benchmark of the M5 competition.

    Args:
        demand: Demand history, shape (days, items). Rows from ``test_start`` on are never read.
        test_start: Index of the first day to forecast.
        horizon: Number of days to forecast.
        season: Length of the cycle in days.

    Returns:
        Point forecasts, shape (horizon, items).
    """
    history = _history(demand, test_start, horizon, season)
    return _tile(history[-season:], horizon, season)


def weekday_mean_daily(
    demand: np.ndarray, test_start: int, horizon: int, weeks: int = 8, season: int = 7
) -> np.ndarray:
    """Each day gets the mean of the same weekday over the last ``weeks`` weeks.

    Fewer weeks are used if the history is shorter, and an item's days before its first
    sale are left out. Arguments as in :func:`seasonal_naive_daily`.

    Returns:
        Point forecasts, shape (horizon, items).
    """
    history = _history(demand, test_start, horizon, season)
    return _tile(np.nanmean(_season_samples(history, weeks, season), axis=0), horizon, season)


def weekday_quantile_daily(
    demand: np.ndarray,
    test_start: int,
    horizon: int,
    taus: Sequence[float],
    weeks: int = 26,
    season: int = 7,
) -> np.ndarray:
    """Each day gets the empirical quantiles of the same weekday over the last ``weeks`` weeks.

    With ``weeks`` observations per weekday the extreme levels are close to the smallest
    and largest value seen. Other arguments as in :func:`seasonal_naive_daily`.

    Returns:
        Quantile forecasts, shape (len(taus), horizon, items).
    """
    levels = np.asarray(taus, dtype=float)
    if levels.ndim != 1 or levels.size == 0 or np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("taus must be a list of levels strictly between 0 and 1.")
    history = _history(demand, test_start, horizon, season)
    samples = _season_samples(history, weeks, season)
    return _tile(np.nanquantile(samples, levels, axis=0), horizon, season)
