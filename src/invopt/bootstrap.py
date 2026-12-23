"""Confidence intervals for backtest metrics, by a two-way block bootstrap.

One backtest gives one number per method and metric. How far that number would move
with another draw of items and of weeks is estimated here by resampling, with no model
fitted again:

* **items** are drawn with replacement, because the items in the data are a sample of
  what a store could carry;
* **blocks of days** are drawn with replacement, by default whole weeks, because all items
  share the weather, the holidays and the pay days of a week. A block keeps the days of a
  week together, so the weekly pattern and most of the day-to-day carry-over of stock
  stay intact.

Both are drawn independently in every replicate. Resampling the rows and the columns of
a table this way is the pigeonhole bootstrap of Owen (2007, Annals of Applied Statistics
1(2), 386-411), who shows that it errs towards intervals that are too wide, not too narrow.

Every metric is a ratio or a sum of totals over (day, item) cells, so the harness keeps
those totals by block and item (``invopt.backtest.block_sums``) and a replicate is a
weighted sum of them. All methods are scored on the same cells and get the same
replicates. The difference between two methods is therefore taken replicate by replicate
(a paired comparison), which removes what the two have in common and is much sharper
than comparing two separate intervals.

What the intervals do not cover: the randomness of fitting a model (its seed), and how a
method would do in a different year.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

# Totals kept per method, each of shape (levels, blocks, items).
METHOD_SUMS = (
    "pinball",
    "covered",
    "holding_value",
    "lost_value",
    "sales",
    "on_hand",
    "stockout_days",
)
# Totals that do not depend on the method, each of shape (blocks, items).
SHARED_SUMS = ("scored", "measured", "demand")
# Metrics with one value per quantile level, and whether lower is better.
LEVEL_METRICS = {
    "pinball_loss": True,
    "coverage": False,
    "fill_rate": False,
    "stockout_free_days": False,
    "avg_on_hand": True,
    "days_of_supply": True,
    "holding_cost": True,
    "stockout_cost": True,
    "total_cost": True,
}


def resample_weights(
    n_blocks: int, n_items: int, n_boot: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """How often each block and each item is drawn in each replicate.

    Returns two integer arrays of shape (n_boot, n_blocks) and (n_boot, n_items). Every row
    sums to the number of blocks, or of items. They depend only on the arguments, so two
    runs with the same data layout get the same replicates.
    """
    if min(n_blocks, n_items, n_boot) < 1:
        raise ValueError("n_blocks, n_items and n_boot must be positive.")
    rng = np.random.default_rng(seed)
    blocks = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot)
    items = rng.multinomial(n_items, np.full(n_items, 1.0 / n_items), size=n_boot)
    return blocks, items


def weighted_totals(sums: np.ndarray, weights: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The total of ``sums`` in every replicate.

    ``sums`` has shape (blocks, items) or (levels, blocks, items). The result has shape
    (n_boot,) or (n_boot, levels). A cell drawn ``a`` times as a block and ``b`` times as
    an item counts ``a * b`` times.
    """
    blocks, items = (np.asarray(w, dtype=float) for w in weights)
    sums = np.asarray(sums, dtype=float)
    if sums.ndim == 2:
        return np.einsum("rb,bi,ri->r", blocks, sums, items, optimize=True)
    if sums.ndim == 3:
        return np.einsum("rb,kbi,ri->rk", blocks, sums, items, optimize=True)
    raise ValueError("sums must have shape (blocks, items) or (levels, blocks, items).")


def metrics_from_totals(
    totals: Mapping[str, np.ndarray], holding_rate_per_day: float, stockout_margin: float
) -> dict[str, np.ndarray]:
    """Turn totals into the metrics of ``LEVEL_METRICS``, plus ``mean_pinball``.

    ``totals`` maps the names in ``METHOD_SUMS`` to arrays whose last axis is the quantile
    level, and those in ``SHARED_SUMS`` to arrays without that axis. Any leading axes
    (replicates) are kept. ``mean_pinball`` is the mean of ``pinball_loss`` over the levels.
    """

    def shared(name: str) -> np.ndarray:
        return np.asarray(totals[name], dtype=float)[..., None]

    def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
        return np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)

    holding = holding_rate_per_day * np.asarray(totals["holding_value"], dtype=float)
    stockout = stockout_margin * np.asarray(totals["lost_value"], dtype=float)
    pinball = ratio(np.asarray(totals["pinball"], dtype=float), shared("scored"))
    return {
        "pinball_loss": pinball,
        "coverage": ratio(np.asarray(totals["covered"], dtype=float), shared("scored")),
        "fill_rate": ratio(np.asarray(totals["sales"], dtype=float), shared("demand")),
        "stockout_free_days": 1.0
        - ratio(np.asarray(totals["stockout_days"], dtype=float), shared("measured")),
        "avg_on_hand": ratio(np.asarray(totals["on_hand"], dtype=float), shared("measured")),
        "days_of_supply": ratio(np.asarray(totals["on_hand"], dtype=float), shared("demand")),
        "holding_cost": holding,
        "stockout_cost": stockout,
        "total_cost": holding + stockout,
        "mean_pinball": pinball.mean(axis=-1),
    }


def _check_sums(method: Mapping[str, np.ndarray]) -> None:
    missing = [name for name in METHOD_SUMS if name not in method]
    if missing:
        raise ValueError(
            f"The totals lack {missing}: they were written by an earlier version. "
            "Run `invopt backtest` again to write them anew."
        )


def point_metrics(
    shared: Mapping[str, np.ndarray],
    method: Mapping[str, np.ndarray],
    holding_rate_per_day: float,
    stockout_margin: float,
) -> dict[str, np.ndarray]:
    """The metrics on the data as it is: every block and every item once."""
    _check_sums(method)
    totals = {name: np.asarray(shared[name], dtype=float).sum() for name in SHARED_SUMS}
    totals.update(
        {name: np.asarray(method[name], dtype=float).sum(axis=(1, 2)) for name in METHOD_SUMS}
    )
    return metrics_from_totals(totals, holding_rate_per_day, stockout_margin)


def replicate_metrics(
    shared: Mapping[str, np.ndarray],
    method: Mapping[str, np.ndarray],
    weights: tuple[np.ndarray, np.ndarray],
    holding_rate_per_day: float,
    stockout_margin: float,
) -> dict[str, np.ndarray]:
    """The metrics in every replicate, each with the replicates on the first axis."""
    _check_sums(method)
    totals = {name: weighted_totals(shared[name], weights) for name in SHARED_SUMS}
    totals.update({name: weighted_totals(method[name], weights) for name in METHOD_SUMS})
    return metrics_from_totals(totals, holding_rate_per_day, stockout_margin)


def at_fill_rate(fill_rate: np.ndarray, values: np.ndarray, target: float) -> np.ndarray:
    """Read ``values`` at the point of the sweep where the fill rate reaches ``target``.

    Both arrays have the service levels on the last axis, in rising order; any leading
    axes (replicates) are kept. The value is interpolated linearly between the last level
    below the target and the first level at or above it. This puts methods side by side at
    the same service, whatever nominal level each needs to get there.

    The result is NaN where the target lies outside what the sweep reached: above the fill
    rate of the highest level, or at or below that of the lowest. Nothing is extrapolated.
    """
    if not 0.0 < target <= 1.0:
        raise ValueError("target must be a fill rate in (0, 1].")
    fill = np.asarray(fill_rate, dtype=float)
    values = np.broadcast_to(np.asarray(values, dtype=float), fill.shape)
    if fill.shape[-1] < 2:
        raise ValueError("At least two service levels are needed to interpolate.")
    above = fill >= target
    first = np.argmax(above, axis=-1)  # the first level at or above the target
    inside = above.any(axis=-1) & (first > 0)
    upper = np.where(inside, first, 1)[..., None]
    lower = upper - 1
    f0, f1 = (np.take_along_axis(fill, k, axis=-1)[..., 0] for k in (lower, upper))
    v0, v1 = (np.take_along_axis(values, k, axis=-1)[..., 0] for k in (lower, upper))
    step = f1 - f0
    weight = np.divide(target - f0, step, out=np.ones_like(step), where=step > 0)
    return np.where(inside, v0 + weight * (v1 - v0), np.nan)


def percentile_interval(samples: np.ndarray, confidence: float = 0.95) -> tuple:
    """The central ``confidence`` share of ``samples`` along the first axis, as (lower, upper)."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1.")
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.nanquantile(np.asarray(samples, dtype=float), [tail, 1.0 - tail], axis=0)
    return lower, upper
