"""Scoring in the style of the M5 competition. A side evaluation, not the main one.

The inventory pipeline forecasts total demand over the protection interval, because that
is what an order has to cover. The M5 competition asked for something else: one forecast
per day for the next 28 days, scored over twelve levels of aggregation. This module
scores such daily forecasts with the two M5 measures, so that a forecaster in this
repository can be put next to published M5 results:

* WRMSSE, the weighted root mean squared scaled error of the accuracy track;
* WSPL, the weighted scaled pinball loss of the uncertainty track, over nine quantiles.

Both follow Makridakis, Spiliotis and Assimakopoulos (2022). Each series is scaled by the
in-sample one-step change from its first sale onward, weighted within its level by its
dollar sales over the last 28 training days, and the levels count equally.

On a subset of M5 several of the twelve levels group the series the same way. Those are
counted once (see :func:`distinct_levels`), and the result is then not the leaderboard
measure. Only a run on all stores and categories is.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from invopt.eda.hierarchy import LEVELS, aggregate_level

HORIZON = 28
# The nine levels of the M5 uncertainty track: the median and the ends of the central
# 50%, 67%, 95% and 99% prediction intervals.
QUANTILES: tuple[float, ...] = (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)

# What a group of series can have in common besides the item, see :func:`group_attributes`.
ATTRIBUTES: tuple[str, ...] = ("state_id", "store_id", "cat_id", "dept_id")

Levels = Mapping[int, Sequence[str]]
QuantileForecaster = Callable[[np.ndarray], np.ndarray]


def _active_changes(train: np.ndarray) -> np.ndarray:
    """One-step changes of each column, NaN where the earlier day is before the first sale."""
    values = np.asarray(train, dtype=float)
    if values.ndim != 2:
        raise ValueError("train must have shape (days, series).")
    active = np.maximum.accumulate(values > 0, axis=0)
    return np.where(active[:-1], np.diff(values, axis=0), np.nan)


def _mean_of_changes(train: np.ndarray, power: int) -> np.ndarray:
    changes = np.abs(_active_changes(train)) ** power
    count = np.isfinite(changes).sum(axis=0)
    mean = np.nansum(changes, axis=0) / np.maximum(count, 1)
    return np.where((count > 0) & (mean > 0), mean, np.nan)


def squared_scale(train: np.ndarray) -> np.ndarray:
    """Mean squared one-step change of each series from its first sale on. The RMSSE scale.

    NaN for a series that never sells or never changes, which cannot be scaled.
    """
    return _mean_of_changes(train, 2)


def absolute_scale(train: np.ndarray) -> np.ndarray:
    """Mean absolute one-step change of each series from its first sale on. The SPL scale."""
    return _mean_of_changes(train, 1)


def rmsse(actual: np.ndarray, forecast: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Root mean squared scaled error per series.

    Args:
        actual: Outcomes, shape (horizon, series).
        forecast: Point forecasts, same shape.
        train: History before the forecast origin, shape (days, series).
    """
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape:
        raise ValueError("actual and forecast must have the same shape.")
    return np.sqrt(np.mean((actual - forecast) ** 2, axis=0) / squared_scale(train))


def scaled_pinball_loss(
    actual: np.ndarray, forecast: np.ndarray, taus: Sequence[float], train: np.ndarray
) -> np.ndarray:
    """Scaled pinball loss per quantile level and series, shape (len(taus), series).

    Args:
        actual: Outcomes, shape (horizon, series).
        forecast: Quantile forecasts, shape (len(taus), horizon, series).
        taus: Quantile levels, each in (0, 1).
        train: History before the forecast origin, shape (days, series).
    """
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    levels = np.asarray(taus, dtype=float)
    if forecast.shape != (levels.size, *actual.shape):
        raise ValueError("forecast must have shape (len(taus), horizon, series).")
    if np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("taus must lie strictly between 0 and 1.")
    diff = actual[None] - forecast
    tau = levels[:, None, None]
    loss = np.maximum(tau * diff, (tau - 1.0) * diff).mean(axis=1)
    return loss / absolute_scale(train)[None]


def dollar_sales(train: pd.DataFrame, prices: pd.DataFrame, days: int = 28) -> pd.Series:
    """Units times price over the last ``days`` rows of ``train``, per series.

    Days without a price add nothing. These are the M5 weights before they are summed
    within a group and normalised within a level.
    """
    units = train.iloc[-days:]
    price = prices.loc[units.index, units.columns]
    return (units * price).sum(axis=0)


def distinct_levels(
    items: pd.DataFrame, levels: Levels | None = None
) -> dict[int, tuple[str, ...]]:
    """The levels that group the series of ``items`` differently from every earlier level.

    For the whole of M5 this returns all twelve. For one store and one category it returns
    three: the total, the departments and the single series.
    """
    seen: set[bytes] = set()
    kept: dict[int, tuple[str, ...]] = {}
    for level, keys in (LEVELS if levels is None else levels).items():
        if keys:
            labels = items[list(keys)].astype(str).agg("|".join, axis=1)
            codes = pd.factorize(labels)[0]
        else:
            codes = np.zeros(len(items), dtype=np.int64)
        signature = codes.astype(np.int64).tobytes()
        if signature not in seen:
            seen.add(signature)
            kept[level] = tuple(keys)
    return kept


def group_codes(items: pd.DataFrame, keys: Sequence[str] | None) -> np.ndarray:
    """The group of each series: the position of its column in ``aggregate_level``.

    With ``keys`` None every series is its own group, in the order of ``items``.
    """
    if keys is None:
        return np.arange(len(items))
    if not keys:
        return np.zeros(len(items), dtype=np.int64)
    labels = items[keys[0]].astype(str)
    for key in keys[1:]:
        labels = labels + "_" + items[key].astype(str)
    return pd.factorize(labels.to_numpy(), sort=True)[0]


def group_attributes(items: pd.DataFrame, keys: Sequence[str] | None = None) -> pd.DataFrame:
    """Indicator columns for what all series of a group have in common.

    An attribute (state, store, category, department) gets its indicators where every
    group has one value of it and the groups do not all have the same one. The total has
    none; an item in a store has all four. A forecaster that pools the series of a level
    can use them to tell the series apart.

    Returns:
        One row per group, in the column order of ``aggregate_level``, or per series in the
        order of ``items`` if ``keys`` is None. No columns if nothing qualifies.
    """
    codes = group_codes(items, keys)
    n_groups = int(codes.max()) + 1 if codes.size else 0
    frames = []
    for name in ATTRIBUTES:
        if name not in items:
            continue
        by_group = pd.Series(items[name].astype(str).to_numpy()).groupby(codes)
        if (by_group.nunique() > 1).any():
            continue
        value = by_group.first()
        if value.nunique() > 1:
            frames.append(pd.get_dummies(value, prefix=name, dtype=float))
    if not frames:
        return pd.DataFrame(index=pd.RangeIndex(n_groups))
    return pd.concat(frames, axis=1)


def _level_weights(dollars: pd.Series, items: pd.DataFrame, keys: Sequence[str]) -> np.ndarray:
    grouped = aggregate_level(dollars.to_frame().T, items, keys).to_numpy(dtype=float)[0]
    return grouped / grouped.sum() if grouped.sum() > 0 else np.full(grouped.size, np.nan)


def _weighted(errors: np.ndarray, weights: np.ndarray) -> tuple[float, int]:
    """Weighted mean of ``errors`` over the series that can be scored, and how many cannot.

    A series that carries weight but has no scale is left out and the rest are reweighted.
    """
    carries = weights > 0
    scored = carries & np.isfinite(errors)
    if not scored.any():
        return float("nan"), int(carries.sum())
    score = float(np.sum(weights[scored] * errors[scored]) / weights[scored].sum())
    return score, int((carries & ~scored).sum())


def _describe(keys: Sequence[str]) -> str:
    return " x ".join(key.removesuffix("_id") for key in keys) or "total"


def wrmsse(
    train: pd.DataFrame,
    test: pd.DataFrame,
    forecast: pd.DataFrame,
    prices: pd.DataFrame,
    items: pd.DataFrame,
    levels: Levels | None = None,
) -> tuple[float, pd.DataFrame]:
    """Weighted RMSSE of bottom-level point forecasts, summed up to every level.

    Args:
        train: Demand before the forecast origin, shape (days, series).
        test: Demand over the forecast horizon, shape (horizon, series).
        forecast: Point forecasts for ``test``, same shape and columns.
        prices: Daily prices covering at least the last 28 days of ``train``.
        items: The ``items`` table from ``load_m5``.
        levels: Aggregation levels to score. Default: :func:`distinct_levels` of ``items``.

    Returns:
        The score (the plain mean over levels) and one row per level with ``defined_by``,
        ``n_series``, ``n_unscored`` and ``score``.
    """
    if not (test.columns.equals(train.columns) and forecast.columns.equals(train.columns)):
        raise ValueError("train, test and forecast must have the same columns.")
    if forecast.shape != test.shape:
        raise ValueError("forecast and test must have the same shape.")
    levels = distinct_levels(items) if levels is None else levels
    dollars = dollar_sales(train, prices)
    rows = []
    for level, keys in levels.items():
        history = aggregate_level(train, items, keys)
        errors = rmsse(
            aggregate_level(test, items, keys).to_numpy(),
            aggregate_level(forecast, items, keys).to_numpy(),
            history.to_numpy(),
        )
        score, unscored = _weighted(errors, _level_weights(dollars, items, keys))
        rows.append(
            {
                "level": level,
                "defined_by": _describe(keys),
                "n_series": history.shape[1],
                "n_unscored": unscored,
                "score": score,
            }
        )
    table = pd.DataFrame(rows).set_index("level")
    return float(table["score"].mean()), table


def forecast_levels(
    train: pd.DataFrame,
    items: pd.DataFrame,
    forecaster: QuantileForecaster,
    levels: Levels | None = None,
) -> dict[int, np.ndarray]:
    """Run ``forecaster`` on the training series of every level.

    Quantiles of a sum are not the sum of quantiles, so the uncertainty track needs a
    forecast made at each level. ``forecaster`` takes a history of shape (days, series)
    and returns quantiles of shape (levels, horizon, series).
    """
    levels = distinct_levels(items) if levels is None else levels
    return {
        level: forecaster(aggregate_level(train, items, keys).to_numpy(dtype=float))
        for level, keys in levels.items()
    }


def wspl(
    train: pd.DataFrame,
    test: pd.DataFrame,
    forecasts: Mapping[int, np.ndarray],
    prices: pd.DataFrame,
    items: pd.DataFrame,
    taus: Sequence[float] = QUANTILES,
) -> tuple[float, pd.DataFrame]:
    """Weighted scaled pinball loss of quantile forecasts made at every level.

    Args:
        train: Demand before the forecast origin, shape (days, series).
        test: Demand over the forecast horizon, shape (horizon, series).
        forecasts: For each level, quantile forecasts of shape (len(taus), horizon,
            series at that level), with series in the column order of
            ``aggregate_level``. :func:`forecast_levels` builds this.
        prices: Daily prices covering at least the last 28 days of ``train``.
        items: The ``items`` table from ``load_m5``.
        taus: The quantile levels of the forecasts.

    Returns:
        The score (the mean over levels of the mean over quantiles) and one row per level
        with ``defined_by``, ``n_series``, ``n_unscored``, the loss at each quantile level
        and ``score``.
    """
    if not test.columns.equals(train.columns):
        raise ValueError("train and test must have the same columns.")
    dollars = dollar_sales(train, prices)
    rows = []
    for level, forecast in forecasts.items():
        keys = LEVELS[level]
        history = aggregate_level(train, items, keys)
        losses = scaled_pinball_loss(
            aggregate_level(test, items, keys).to_numpy(), forecast, taus, history.to_numpy()
        )
        weights = _level_weights(dollars, items, keys)
        by_tau = [_weighted(loss, weights) for loss in losses]
        rows.append(
            {
                "level": level,
                "defined_by": _describe(keys),
                "n_series": history.shape[1],
                "n_unscored": by_tau[0][1],
                **{f"q{tau:g}": score for tau, (score, _) in zip(taus, by_tau, strict=True)},
                "score": float(np.mean([score for score, _ in by_tau])),
            }
        )
    table = pd.DataFrame(rows).set_index("level")
    return float(table["score"].mean()), table
