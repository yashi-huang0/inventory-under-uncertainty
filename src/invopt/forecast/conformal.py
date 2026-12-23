"""Conformal calibration: move a forecaster's quantiles by its own recent misses.

A quantile forecast at level ``tau`` is calibrated when the outcome is at or below it in a
share ``tau`` of the cases. No forecaster here promises that: a negative binomial can have
the wrong shape, and a model trained on the pinball loss is only as calibrated as its fit.
Conformal calibration repairs it after the fact, without assuming a distribution.

The **score** of a past forecast is the outcome minus the quantile: positive when the
quantile was too low. For a forecast at level ``tau`` the calibrated quantile is the base
quantile plus the ``k``-th smallest of the ``n`` scores in the calibration set, with
``k = ceil((n + 1) * tau)``. If the scores and the new case are exchangeable, the outcome is
at or below the result with probability at least ``tau``. This is the one-sided form of
conformalized quantile regression (Romano, Patterson and Candès 2019).

The **calibration set** of day ``t`` holds the scores of the ``window`` latest days whose
outcome is known before ``t``, so it rolls forward through the test period. Which scores
are put together is the variant:

* ``"pooled"``: the scores of all items together, one shift per level. The plain method.
  It promises the level over all items together, not for each item.
* ``"scaled"``: the same after dividing each score by the item's scale, the standard
  deviation of its recent demand, and multiplying the shift by that scale again. The
  locally weighted form of Lei, G'Sell, Rinaldo, Tibshirani and Wasserman
  (arXiv:1604.04173), with a scale per item.
* ``"item"``: each item on its own scores, so the level is aimed at for every item.
* ``"adaptive"``: as ``"item"``, and the level asked of the scores moves against the
  item's own recent misses: ``alpha <- alpha + gamma * (target - miss)`` after every known
  outcome, with ``alpha`` one minus the level. This is adaptive conformal inference
  (Gibbs and Candès 2021, arXiv:2106.00170), which holds the long-run share of misses at
  the target even when demand shifts.

* ``"split"``: the scores as in ``"scaled"``, with the three sets kept apart as in the
  textbook, see below.

Demand here is a count with many zeros, so no method can hit a low level exactly: where an
item sells nothing in 80% of the windows, every quantile covers at least 80%.

**Which days are used for what.** In the four variants above the base forecaster is called
twice: once for the test period, and once on the history cut at ``test_start`` for the
``window + horizon - 1`` days before it, which gives the first calibration set. The second
call fits its model earlier than the first, so those scores come from an older fit, and the
model of the test period has those days in its training data. From the first test day on,
the scores of the test forecasts themselves join, and after ``window`` days they are the
whole set. The test forecasts being calibrated are exactly those of the base method.

``"split"`` is split conformal prediction as it is usually stated. The base forecaster is
called once, with its test period moved back by ``window + horizon - 1`` days, so one model
is fitted on the days before the calibration days, forecasts them, and forecasts the test
period. The calibration set is those days and nothing else: it does not roll, and no test
day ever enters it. Training, calibration and test days do not overlap. The price is a
model that is that much older than the base method's, and a shift that stays as it was
at ``test_start`` however long the test period is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from invopt.forecast.base import Forecaster, History
from invopt.forecast.classical import daily_sigma, window_totals

VARIANTS = ("pooled", "scaled", "item", "adaptive", "split")


def conformal_shift(scores: np.ndarray, level: float | np.ndarray) -> np.ndarray:
    """The ``k``-th smallest score of each column, ``k = ceil((n + 1) * level)``.

    Args:
        scores: Shape (rows, columns). NaN marks a missing score.
        level: The quantile level, one for all columns or one per column.

    Returns:
        One value per column, where ``n`` is the number of scores in it. Plus infinity
        where ``k > n``: that few scores cannot promise the level. Minus infinity where
        ``k < 1``.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        raise ValueError("scores must have shape (rows, columns).")
    n = np.isfinite(scores).sum(axis=0)
    level = np.broadcast_to(np.asarray(level, dtype=float), n.shape)
    k = np.ceil((n + 1) * level - 1e-9).astype(int)  # the tolerance guards products like 20 * 0.95
    if scores.shape[0] == 0:
        return np.where(k < 1, -np.inf, np.inf)
    ordered = np.sort(scores, axis=0)  # missing scores go last
    index = np.clip(k, 1, np.maximum(n, 1)) - 1
    value = np.take_along_axis(ordered, index[None], axis=0)[0]
    return np.where(k > n, np.inf, np.where(k < 1, -np.inf, value))


def _extreme(scores: np.ndarray, largest: bool) -> np.ndarray:
    """The largest or smallest score of each column, zero for a column without scores."""
    known = np.isfinite(scores)
    fill = -np.inf if largest else np.inf
    reduce = np.max if largest else np.min
    out = reduce(np.where(known, scores, fill), axis=0, initial=fill)
    return np.where(known.any(axis=0), out, 0.0)


def conformal(
    base: Forecaster, variant: str = "item", window: int = 91, gamma: float = 0.005
) -> Forecaster:
    """Wrap ``base`` so that its quantiles are calibrated on its own recent misses.

    Args:
        base: Any forecaster with the interface of ``invopt.forecast.base``.
        variant: One of ``VARIANTS``: which scores are put together, and for ``"split"``
            which days they come from, see the module docstring.
        window: Days of scores in a calibration set, the latest whose outcome is known.
            For ``"split"`` the latest whose outcome is known before ``test_start``.
        gamma: ``"adaptive"`` only: the step of the level after each known outcome. The
            default is the value used by Gibbs and Candès (2021).

    Returns:
        A forecaster with the same interface. Cells of items that have not sold yet keep
        the base forecast. An item with too few scores of its own for a level (fewer than
        19 at 0.95) gets the pooled shift at that level.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}.")
    if window < 2:
        raise ValueError("window must be at least 2.")
    if not 0.0 < gamma < 1.0:
        raise ValueError("gamma must lie strictly between 0 and 1.")

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        levels = np.asarray(taus, dtype=float)
        if levels.ndim != 1 or np.any((levels <= 0) | (levels >= 1)):
            raise ValueError("taus must lie strictly between 0 and 1.")
        demand = history.demand
        n_days, n_items = demand.shape
        if not horizon <= test_start <= n_days:
            raise ValueError("test_start must leave at least `horizon` days of history.")

        # Base forecasts from ``start`` on. For "split" one call gives them all, from a
        # model fitted before ``start``. Otherwise the days before the test period come
        # from a second call, which is given no row of the test period at all.
        start = max(test_start - (window + horizon - 1), horizon)
        fixed = variant == "split"
        quantiles = np.full((levels.size, n_days, n_items), np.nan)
        if fixed and start < test_start:
            quantiles[:, start:] = base(history, start, horizon, taus)
        else:
            quantiles[:, test_start:] = base(history, test_start, horizon, taus)
        if not fixed and start < test_start:
            prices = None if history.prices is None else history.prices[:test_start]
            before = replace(
                history,
                demand=demand[:test_start],
                prices=prices,
                dates=history.dates[:test_start],
            )
            quantiles[:, start:test_start] = base(before, start, horizon, taus)

        outcome = window_totals(demand, horizon)  # NaN where the window is not complete
        sold = np.maximum.accumulate(demand > 0, axis=0)
        seen = np.vstack([np.zeros((1, n_items), dtype=bool), sold[:-1]])  # a sale before the day
        scale = np.ones((n_days, n_items))
        if variant in ("scaled", "split"):
            scale = np.maximum(np.sqrt(horizon) * daily_sigma(demand, window), 1.0)
        scores = np.where(seen[None], (outcome[None] - quantiles) / scale[None], np.nan)

        by_item = variant in ("item", "adaptive")
        adaptive = variant == "adaptive"
        alpha = np.repeat((1.0 - levels)[:, None], n_items, axis=1)  # the level asked, per item
        out = quantiles.copy()
        kept: dict[int, float] = {}
        for day in range(start if adaptive else test_start, n_days):
            # A forecast made on day s is checked against days s to s + horizon - 1, so on
            # ``day`` the latest score that is known belongs to day - horizon. For "split"
            # the set is the one of the first test day throughout.
            stop = (test_start if fixed else day) - horizon + 1
            first = max(stop - window, start)
            if adaptive and stop - 1 >= start:
                known = stop - 1  # the day whose outcome has just become known
                miss = (outcome[known][None] > out[:, known]).astype(float)
                counted = seen[known] & np.isfinite(outcome[known])
                step = gamma * ((1.0 - levels)[:, None] - miss)
                alpha = np.where(counted[None], alpha + step, alpha)
            if stop <= first:
                continue  # no score is known yet: the base forecast stands
            for k, tau in enumerate(levels):
                recent = scores[k, first:stop]
                pooled = None
                if by_item:
                    shift = conformal_shift(recent, tau)
                    few = ~np.isfinite(shift)
                    if adaptive:
                        asked = np.clip(1.0 - alpha[k], 0.0, 1.0)
                        moved = conformal_shift(recent, asked)
                        moved = np.where(np.isposinf(moved), _extreme(recent, True), moved)
                        moved = np.where(np.isneginf(moved), _extreme(recent, False), moved)
                        shift = np.where(few, shift, moved)
                    if few.any():
                        if (few & seen[day]).any():
                            pooled = conformal_shift(recent.reshape(-1, 1), tau)[0]
                        fallback = pooled if pooled is not None and np.isfinite(pooled) else 0.0
                        shift = np.where(few, fallback, shift)
                else:
                    if not fixed or k not in kept:  # a fixed set is sorted once per level
                        kept[k] = conformal_shift(recent.reshape(-1, 1), tau)[0]
                    pooled = kept[k]
                    shift = np.full(n_items, pooled if np.isfinite(pooled) else 0.0)
                moved = np.clip(quantiles[k, day] + shift * scale[day], 0.0, None)
                out[k, day] = np.where(seen[day], moved, quantiles[k, day])

        result = out[:, test_start:]
        order = np.argsort(levels)
        ordered = np.empty_like(result)
        ordered[order] = np.sort(result, axis=0)  # a higher level never gets a lower quantile
        return ordered

    return forecast
