"""Ordering rules that set the order-up-to level without a demand distribution.

The forecasters of ``invopt.forecast`` return quantiles of demand over the protection
interval, and the order-up-to level is the quantile at the service level. A rule of thumb
skips the distribution: it holds a fixed number of days of average demand for every item.
It is the reference for what a forecast of the spread is worth.

The textbook safety stock, mean plus ``z`` standard deviations, is a forecaster: see the
``"normal"`` rule of ``invopt.forecast.classical``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from invopt.forecast.base import Forecaster, History
from invopt.forecast.classical import moving_average_rate

# One factor per setting of the sweep; with a protection interval of 3 days these are
# 2.25 to 9 days of cover.
DEFAULT_COVER_FACTORS = (0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def days_of_cover(factors: Sequence[float] = DEFAULT_COVER_FACTORS, window: int = 28) -> Forecaster:
    """Fixed days of cover: the level is a multiple of average demand, the same for all items.

    Setting ``k`` of the sweep orders up to ``factors[k]`` times the mean demand over the
    protection interval, where the mean daily demand is a moving average over the
    ``window`` days before the day. That is ``factors[k] * horizon`` days of cover.

    The result has the interface of a forecaster so that the backtest can run it: shape
    (settings, test days, items), one setting where a forecaster has one quantile level.
    The values are levels, not quantiles, and are not to be scored as a forecast.

    Args:
        factors: Rising multiples of mean demand over the protection interval. There must
            be as many as the sweep has service levels.
        window: Days in the moving average.
    """
    factors = np.asarray(factors, dtype=float)
    if factors.ndim != 1 or not len(factors) or (factors <= 0).any():
        raise ValueError("factors must be positive numbers.")
    if (np.diff(factors) <= 0).any():
        raise ValueError("factors must rise, as the service levels of the sweep do.")

    def levels(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        if len(taus) != len(factors):
            raise ValueError(
                f"The sweep has {len(taus)} service levels and the rule {len(factors)} cover "
                "factors (`forecast.cover_factors`): they must be as many."
            )
        if not horizon <= test_start <= history.n_days:
            raise ValueError("test_start must leave at least `horizon` days of history.")
        mean = horizon * moving_average_rate(history.demand, window)[test_start:]
        return factors[:, None, None] * mean[None]

    return levels
