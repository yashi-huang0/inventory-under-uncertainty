"""Simple baseline forecasts of protection-interval demand.

Every forecaster here answers the same question for each day ``t`` in the test
period: what is the ``tau`` quantile of total demand over days
``t, ..., t + horizon - 1``, using only data from before day ``t``?
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from invopt.forecast.base import Forecaster, History


def empirical_quantile(window: int = 56) -> Forecaster:
    """The empirical-quantile baseline in the shared forecaster interface."""

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        return np.stack(
            [
                empirical_quantile_forecast(history.demand, test_start, horizon, tau, window)
                for tau in taus
            ]
        )

    return forecast


def empirical_quantile_forecast(
    demand: np.ndarray,
    test_start: int,
    horizon: int,
    tau: float,
    window: int = 56,
) -> np.ndarray:
    """Quantile of recent ``horizon``-day demand totals, per item.

    For day ``t`` the forecast is the ``tau`` quantile of the totals of every
    ``horizon``-day stretch that ended within the ``window`` days before ``t``.

    Args:
        demand: Full demand history, shape (days, items). Rows from ``test_start`` on
            are the test period; the forecast for day ``t`` never reads row ``t`` or later.
        test_start: Index of the first test day.
        horizon: Length of the protection interval in days.
        tau: Quantile level in (0, 1).
        window: How many recent stretch end-days to use.

    Returns:
        Forecast quantiles, shape (days - test_start, items).
    """
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2:
        raise ValueError("demand must have shape (days, items).")
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must be strictly between 0 and 1.")
    if horizon < 1 or window < 1:
        raise ValueError("horizon and window must be at least 1.")
    n_days, n_items = demand.shape
    if not horizon <= test_start <= n_days:
        raise ValueError("test_start must leave at least `horizon` days of history.")

    # totals[e] = total demand over the `horizon` days ending on day e (inclusive)
    cumulative = np.vstack([np.zeros((1, n_items)), np.cumsum(demand, axis=0)])
    totals = np.full((n_days, n_items), np.nan)
    totals[horizon - 1 :] = cumulative[horizon:] - cumulative[: n_days - horizon + 1]

    out = np.empty((n_days - test_start, n_items))
    for i, t in enumerate(range(test_start, n_days)):
        first_end = max(horizon - 1, t - window)
        out[i] = np.quantile(totals[first_end:t], tau, axis=0)
    return out
