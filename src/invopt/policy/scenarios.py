"""Scenarios of daily demand for the days ahead, built from forecasts of totals.

A forecast in this repo is a set of quantiles of the demand of one item over the next ``H``
days together. A program that plans day by day needs demand per day. This module turns
forecasts at the horizons ``H = 1, 2, ..., T``, all made on the same day, into ``K`` paths
of daily demand per item:

1. At each horizon the quantiles at the levels ``(k + 0.5) / K`` are the ``K`` values the
   running total takes there, one per scenario, each with the same weight.
2. Which of those values belong to the same scenario is set by ranks. A scenario with rank
   ``r`` at horizon ``H`` has the value number ``r`` there, counted from the smallest.
3. The daily demand of a scenario is the step of its running total from one horizon to
   the next.

So at every horizon the scenarios have the distribution of the forecast, whatever the
ranks are. The ranks only say how the days hang together. Two choices:

* the same rank at every horizon: a scenario that is high over one day is as high over
  seven. This is the strongest dependence there can be between the days.
* the ranks of the item's own past: ``K`` windows of recorded demand, ranked by their
  running totals (:func:`path_ranks`). The scenarios then rise and fall together over the
  days as the item's demand did. This is the Schaake shuffle (Clark et al. 2004), applied
  to running totals.

A running total cannot fall. Where the ranks make it fall, it is held at the value before,
so the daily demand is never negative.

An item's scenarios say nothing about another item. The program of ``invopt.policy.saa``
does not need that: its orders are the same in every scenario and its cost is a sum over
items, so only the paths of each item alone enter.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def scenario_quantiles(
    quantiles: np.ndarray, taus: Sequence[float], n_scenarios: int
) -> np.ndarray:
    """The quantiles at the levels ``(k + 0.5) / n_scenarios``, read from stored levels.

    Args:
        quantiles: Stored quantiles, the first axis is the level, rising with it.
        taus: The stored levels, rising, strictly between 0 and 1.
        n_scenarios: Number of scenarios ``K``.

    Returns:
        Shape (n_scenarios, ...). Between two stored levels the value lies on the straight
        line between them. Below the first stored level the line starts from zero at level
        zero. Above the last stored level the value is the one stored there.
    """
    table = np.asarray(quantiles, dtype=np.float32)
    levels = np.asarray(taus, dtype=float)
    if levels.ndim != 1 or levels.size != table.shape[0]:
        raise ValueError("taus must have one level per row of the quantiles.")
    if np.any((levels <= 0) | (levels >= 1)) or np.any(np.diff(levels) <= 0):
        raise ValueError("taus must rise and lie strictly between 0 and 1.")
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be at least 1.")
    wanted = (np.arange(n_scenarios) + 0.5) / n_scenarios
    grid = np.concatenate([[0.0], levels])
    out = np.empty((n_scenarios, *table.shape[1:]), dtype=np.float32)
    for k, level in enumerate(wanted):
        upper = int(np.searchsorted(grid, level, side="left"))
        if upper >= grid.size:
            out[k] = table[-1]
            continue
        share = (level - grid[upper - 1]) / (grid[upper] - grid[upper - 1])
        below = table[upper - 2] if upper >= 2 else 0.0
        out[k] = below + share * (table[upper - 1] - below)
    return out


def path_ranks(windows: np.ndarray) -> np.ndarray:
    """Ranks of recorded windows of demand, by their running totals.

    Args:
        windows: Daily demand, shape (windows, days, items): each window is a stretch of
            consecutive days of the items' own past.

    Returns:
        Whole numbers of the same shape. Entry ``[k, d, i]`` is the rank of window ``k``
        among all windows of item ``i`` by the total of its days ``0`` to ``d``, from 0 for
        the smallest. Equal totals are ordered by the total of the whole window, then by
        the order of the windows, so that ties cross as little as possible from one day to
        the next.
    """
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 3:
        raise ValueError("windows must have shape (windows, days, items).")
    running = np.cumsum(windows, axis=1)
    whole = np.broadcast_to(running[:, -1:, :], running.shape)
    order = np.lexsort((whole, running), axis=0)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(order.shape[0])[:, None, None], axis=0)
    return ranks


def weekday_ranks(history: np.ndarray, n_scenarios: int, n_days: int) -> np.ndarray:
    """:func:`path_ranks` of the latest windows of ``history``, for each day of the week.

    Args:
        history: Daily demand before the period, shape (days, items). Nothing after its
            last row is read.
        n_scenarios: Number of windows ``K`` per day of the week.
        n_days: Length of a window ``T``.

    Returns:
        Shape (7, n_scenarios, n_days, items). Entry ``w`` is for a window that starts
        ``w`` days after the end of ``history``, or any number of weeks later: its windows
        start on the same day of the week, a week apart, the latest ones that end inside
        ``history``.
    """
    history = np.asarray(history, dtype=float)
    if history.ndim != 2:
        raise ValueError("history must have shape (days, items).")
    end = history.shape[0]
    out = []
    for w in range(7):
        first = -(-(w + n_days) // 7)  # weeks back of the latest window that ends in time
        starts = end + w - 7 * (first + np.arange(n_scenarios))
        if starts.min() < 0:
            raise ValueError(
                f"history has {end} days; {n_scenarios} windows of {n_days} days a week apart "
                f"need {end - int(starts.min())}."
            )
        out.append(path_ranks(np.stack([history[s : s + n_days] for s in starts])))
    return np.stack(out)


def demand_paths(totals: np.ndarray, ranks: np.ndarray | None = None) -> np.ndarray:
    """Paths of daily demand from the values of the running total at each horizon.

    Args:
        totals: Shape (days, scenarios, items): row ``d`` holds the values the total of
            days ``0`` to ``d`` takes, rising along the second axis, as
            :func:`scenario_quantiles` gives them for the forecast at horizon ``d + 1``.
        ranks: Shape (scenarios, days, items), from :func:`path_ranks`: which value each
            scenario takes at each horizon. Default: the same rank at every horizon.

    Returns:
        Daily demand, shape (scenarios, days, items), not negative.
    """
    totals = np.asarray(totals, dtype=float)
    if totals.ndim != 3:
        raise ValueError("totals must have shape (days, scenarios, items).")
    by_scenario = np.swapaxes(totals, 0, 1)
    if ranks is not None:
        ranks = np.asarray(ranks)
        if ranks.shape != by_scenario.shape:
            raise ValueError("ranks must have shape (scenarios, days, items).")
        by_scenario = np.take_along_axis(by_scenario, ranks, axis=0)
    running = np.maximum.accumulate(np.clip(by_scenario, 0.0, None), axis=1)
    return np.diff(running, axis=1, prepend=0.0)
