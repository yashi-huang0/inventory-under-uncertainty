"""Rolling-origin backtest: one harness for every forecaster.

A fold is a block of consecutive test days. Inside a fold the forecast is renewed every
day, as the ordering policy needs: the forecast for day ``t`` covers the demand of days
``t, ..., t + horizon - 1`` and reads only rows before ``t``. Each forecaster is scored
twice on the same folds:

* as a forecast, by pinball loss and coverage of its protection-interval quantiles;
* as a decision, by replaying the fold through the simulator with order-up-to levels
  set from those quantiles, and adding up cost and service.

The folds lie before a final hold-out period that they never touch, so that methods can
be chosen and tuned on the folds and reported once on the hold-out
(:func:`holdout_fold`).

Results are broken down by segment: the demand class of each item as known at the start
of the fold, and the cells outside suspected stockouts (``unflagged``). The stockout flag
labels outcomes and is never shown to a forecaster.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import evaluate
from invopt.data import M5Subset
from invopt.eda.series_profile import demand_classes, zero_run_mask
from invopt.forecast.base import Forecaster, History, checked_forecast
from invopt.policy.base_stock import (
    levels_from_quantiles,
    oracle_order_up_to,
    protection_interval,
)
from invopt.simulate import SimulationResult, simulate

PATTERNS = ("smooth", "erratic", "intermittent", "lumpy", "too_sparse")
SEGMENTS = ("all", *PATTERNS, "unflagged")
POOLED = "pooled"


@dataclass(frozen=True)
class Fold:
    """One test period, as row positions in the demand table.

    Attributes:
        name: Label used in the result tables.
        test_start: First test day.
        test_end: One past the last test day.
        score_end: A forecast is scored only if its whole window lies before this row.
            For the validation folds this is the start of the hold-out period.
    """

    name: str
    test_start: int
    test_end: int
    score_end: int

    @property
    def n_days(self) -> int:
        return self.test_end - self.test_start


def make_folds(
    n_days: int,
    n_folds: int = 6,
    fold_days: int = 28,
    step_days: int = 56,
    holdout_days: int = 84,
    min_train_days: int = 364,
) -> list[Fold]:
    """Validation folds, placed backwards from the start of the hold-out period.

    Args:
        n_days: Number of days in the data.
        n_folds: Number of folds.
        fold_days: Test days per fold.
        step_days: Days from the start of one fold to the start of the next. Equal to
            ``fold_days`` the folds are contiguous; larger values spread them over more
            of the year.
        holdout_days: Days at the end of the data kept out of every fold.
        min_train_days: History required before the first fold.

    Returns:
        The folds, earliest first, named ``fold_1`` to ``fold_n``.
    """
    if min(n_folds, fold_days, min_train_days) < 1 or holdout_days < 0:
        raise ValueError("n_folds, fold_days and min_train_days must be positive.")
    if step_days < fold_days:
        raise ValueError("step_days must be at least fold_days, or the folds would overlap.")
    limit = n_days - holdout_days
    first = limit - fold_days - (n_folds - 1) * step_days
    if first < min_train_days:
        needed = min_train_days + fold_days + (n_folds - 1) * step_days + holdout_days
        raise ValueError(
            f"The folds need {needed} days of data and there are {n_days}. Lower n_folds, "
            "step_days or min_train_days in the backtest settings, or use more data."
        )
    starts = [first + k * step_days for k in range(n_folds)]
    return [Fold(f"fold_{k + 1}", s, s + fold_days, limit) for k, s in enumerate(starts)]


def holdout_fold(n_days: int, holdout_days: int = 84, min_train_days: int = 364) -> Fold:
    """The final test period: the last ``holdout_days`` days, as a single fold."""
    if holdout_days < 1:
        raise ValueError("holdout_days must be positive.")
    if n_days - holdout_days < min_train_days:
        raise ValueError(
            f"The hold-out needs {min_train_days + holdout_days} days of data "
            f"and there are {n_days}."
        )
    return Fold("holdout", n_days - holdout_days, n_days, n_days)


@dataclass(frozen=True)
class FoldForecast:
    """The forecasts of one method on one fold, kept for analysis by item and day.

    Attributes:
        quantiles: Shape (len(taus), fold days, items).
        actual: Realised totals over each window, shape (fold days, items). NaN where the
            window is not scored.
    """

    method: str
    fold: Fold
    taus: tuple[float, ...]
    quantiles: np.ndarray
    actual: np.ndarray


@dataclass(frozen=True)
class CellSums:
    """Totals by block of days and item, over all folds: what ``invopt.bootstrap`` resamples.

    Attributes:
        taus: The quantile levels, which are also the service levels.
        block_days: Days per block. The blocks of each fold start at its first day, and
            the folds follow each other along the block axis.
        shared: Totals that are the same for every method, each of shape (blocks, items):
            ``scored`` (windows with a known outcome), ``measured`` (days counted in the
            decision metrics) and ``demand`` (units asked for on those days).
        methods: Per method, totals of shape (levels, blocks, items): ``pinball`` and
            ``covered`` over the scored windows; ``holding_value`` (stock at the end of the
            day times price), ``lost_value`` (lost units times price), ``sales``,
            ``on_hand`` and ``stockout_days`` (days on which an item lost a sale) over the
            measured days.
    """

    taus: tuple[float, ...]
    block_days: int
    shared: dict[str, np.ndarray]
    methods: dict[str, dict[str, np.ndarray]]


def save_cells(cells: CellSums, path: str | Path) -> None:
    """Write ``cells`` to a compressed ``.npz`` file, in single precision."""
    arrays = {
        "taus": np.asarray(cells.taus, dtype=float),
        "block_days": np.asarray(cells.block_days),
    }
    for name, values in cells.shared.items():
        arrays[f"shared/{name}"] = values.astype(np.float32)
    for method, sums in cells.methods.items():
        for name, values in sums.items():
            arrays[f"method/{method}/{name}"] = values.astype(np.float32)
    np.savez_compressed(path, **arrays)


def load_cells(path: str | Path) -> CellSums:
    """Read what :func:`save_cells` wrote."""
    shared: dict[str, np.ndarray] = {}
    methods: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as stored:
        for key in stored.files:
            kind, _, rest = key.partition("/")
            if kind == "shared":
                shared[rest] = stored[key].astype(float)
            elif kind == "method":
                method, _, name = rest.partition("/")
                methods.setdefault(method, {})[name] = stored[key].astype(float)
        taus = tuple(float(tau) for tau in stored["taus"])
        block_days = int(stored["block_days"])
    return CellSums(taus, block_days, shared, methods)


@dataclass(frozen=True)
class BacktestResult:
    """Output of :func:`backtest`.

    Attributes:
        forecast: One row per method, fold, quantile level and segment with ``n_cells``,
            ``pinball_loss`` and ``coverage``.
        decision: One row per method, fold, service level and segment with ``n_cells`` and
            the metrics of ``evaluate.summarize``. The ``oracle`` rows have no service level.
        details: The raw forecasts, one entry per method and fold.
        cells: Totals by block of days and item over all items, for confidence intervals.

    With more than one fold, both tables also hold rows with fold ``pooled``: all folds
    taken together, cell by cell.
    """

    forecast: pd.DataFrame
    decision: pd.DataFrame
    details: list[FoldForecast]
    cells: CellSums | None = None


def block_sums(
    values: np.ndarray, block_days: int = 7, mask: np.ndarray | None = None
) -> np.ndarray:
    """Add up ``values`` over consecutive blocks of days.

    Args:
        values: Shape (days, items). NaN counts as zero.
        block_days: Days per block. The last block is shorter if the days do not divide.
        mask: Cells to count, same shape. Default: all.

    Returns:
        Shape (blocks, items).
    """
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)
    if values.ndim != 2 or block_days < 1:
        raise ValueError("values must have shape (days, items) and block_days be positive.")
    if mask is not None:
        values = np.where(mask, values, 0.0)
    starts = np.arange(0, values.shape[0], block_days)
    return np.add.reduceat(values, starts, axis=0)


def window_totals(demand: np.ndarray, fold: Fold, horizon: int) -> np.ndarray:
    """Demand over ``t, ..., t + horizon - 1`` for each test day ``t`` of ``fold``.

    Shape (fold days, items). NaN for windows that reach ``fold.score_end`` or beyond.
    """
    demand = np.asarray(demand, dtype=float)
    cumulative = np.vstack([np.zeros((1, demand.shape[1])), np.cumsum(demand, axis=0)])
    days = np.arange(fold.test_start, fold.test_end)
    ends = np.minimum(days + horizon, demand.shape[0])
    totals = cumulative[ends] - cumulative[days]
    totals[days + horizon > min(fold.score_end, demand.shape[0])] = np.nan
    return totals


def unit_price(prices: np.ndarray) -> np.ndarray:
    """One price per item: its mean over the given days, or the median item's if it has none."""
    prices = np.asarray(prices, dtype=float)
    known = np.isfinite(prices)
    mean = np.where(known, prices, 0.0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    mean = np.where(known.any(axis=0), mean, np.nan)
    if np.isnan(mean).all():
        raise ValueError("No prices in the test period.")
    return np.where(np.isnan(mean), np.nanmedian(mean), mean)


def _segment_masks(
    data: M5Subset, fold: Fold, horizon: int, flagged: np.ndarray, warmup_days: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Cell masks of shape (fold days, items) per segment, for forecasts and for decisions."""
    shape = (fold.n_days, data.demand.shape[1])
    pattern = demand_classes(data.demand.iloc[: fold.test_start])["pattern"].to_numpy()

    days = np.arange(fold.test_start, fold.test_end)
    running = np.vstack([np.zeros((1, shape[1]), dtype=int), np.cumsum(flagged, axis=0)])
    ends = np.minimum(days + horizon, flagged.shape[0])
    window_clear = (running[ends] - running[days]) == 0
    day_clear = ~flagged[fold.test_start : fold.test_end]
    measured = np.zeros(shape, dtype=bool)
    measured[warmup_days:] = True

    forecast_masks = {"all": np.ones(shape, dtype=bool), "unflagged": window_clear}
    decision_masks = {"all": measured, "unflagged": measured & day_clear}
    for name in PATTERNS:
        members = np.broadcast_to(pattern == name, shape)
        forecast_masks[name] = members
        decision_masks[name] = measured & members
    return forecast_masks, decision_masks


def _stack(results: Sequence[SimulationResult]) -> SimulationResult:
    return SimulationResult(
        **{
            field.name: np.concatenate([getattr(result, field.name) for result in results])
            for field in fields(SimulationResult)
        }
    )


def _forecast_rows(
    method: str, fold: str, tau: float, actual: np.ndarray, quantile: np.ndarray, masks: Mapping
) -> list[dict]:
    rows = []
    scored = np.isfinite(actual)
    for segment in SEGMENTS:
        keep = scored & masks[segment]
        if not keep.any():
            continue
        rows.append(
            {
                "method": method,
                "fold": fold,
                "tau": tau,
                "segment": segment,
                "n_cells": int(keep.sum()),
                "pinball_loss": evaluate.pinball_loss(actual[keep], quantile[keep], tau),
                "coverage": evaluate.coverage(actual[keep], quantile[keep]),
            }
        )
    return rows


def _decision_rows(
    method: str,
    fold: str,
    service_level: float,
    result: SimulationResult,
    price: np.ndarray,
    masks: Mapping,
    costs: tuple[float, float],
) -> list[dict]:
    rows = []
    for segment in SEGMENTS:
        if not masks[segment].any():
            continue
        rows.append(
            {
                "method": method,
                "fold": fold,
                "service_level": service_level,
                "segment": segment,
                "n_cells": int(masks[segment].sum()),
                **evaluate.summarize(result, price, *costs, mask=masks[segment]),
            }
        )
    return rows


def backtest(
    data: M5Subset,
    forecasters: Mapping[str, Forecaster],
    folds: Sequence[Fold],
    *,
    lead_time: int,
    review_period: int = 1,
    taus: Sequence[float],
    holding_rate_per_day: float,
    stockout_margin: float,
    warmup_days: int = 0,
    zero_run_alpha: float = 0.01,
    block_days: int = 7,
) -> BacktestResult:
    """Score every forecaster on every fold, as a forecast and as an ordering decision.

    Args:
        data: Demand, prices, calendar and items from ``load_m5``.
        forecasters: Name to forecaster, see ``invopt.forecast.base``.
        folds: Test periods from :func:`make_folds` or :func:`holdout_fold`.
        lead_time: Days between placing and receiving an order.
        review_period: Days between ordering decisions.
        taus: Quantile levels to forecast. Each one is also used as a service level: the
            order-up-to level is that quantile, rounded up to whole units.
        holding_rate_per_day: Holding cost per unit per day as a fraction of price.
        stockout_margin: Cost of one lost unit as a fraction of price.
        warmup_days: Days at the start of each fold left out of the decision metrics.
            Each fold starts with stock at the first order-up-to level and nothing on
            order, which is not where a running system would be.
        zero_run_alpha: Significance level of the zero-run flag behind ``unflagged``.
        block_days: Days per block in the totals kept for confidence intervals.

    A forecaster sees the rows before the end of the fold and nothing later.
    """
    if data.prices is None:
        raise ValueError("The backtest needs prices: load the data with load_prices=True.")
    if not folds or not forecasters:
        raise ValueError("At least one fold and one forecaster are required.")
    if "oracle" in forecasters:
        raise ValueError("The name 'oracle' is taken by the perfect-foresight benchmark.")
    taus = tuple(float(tau) for tau in taus)
    demand = data.demand.to_numpy(dtype=float)
    prices = data.prices.to_numpy(dtype=float)
    n_items = demand.shape[1]
    horizon = protection_interval(lead_time, review_period)
    costs = (holding_rate_per_day, stockout_margin)
    flagged = zero_run_mask(data.demand, zero_run_alpha).to_numpy()
    for fold in folds:
        if not horizon <= fold.test_start < fold.test_end <= demand.shape[0]:
            raise ValueError(f"{fold.name} does not fit in the data.")
        if not 0 <= warmup_days < fold.n_days:
            raise ValueError("warmup_days must be shorter than a fold.")

    names = [fold.name for fold in folds]
    pool = len(folds) > 1
    actual, price, forecast_masks, decision_masks, test_demand = {}, {}, {}, {}, {}
    for fold in folds:
        rows = slice(fold.test_start, fold.test_end)
        actual[fold.name] = window_totals(demand, fold, horizon)
        price[fold.name] = np.broadcast_to(unit_price(prices[rows]), (fold.n_days, n_items))
        test_demand[fold.name] = demand[rows]
        forecast_masks[fold.name], decision_masks[fold.name] = _segment_masks(
            data, fold, horizon, flagged, warmup_days
        )

    def joined(table: Mapping) -> np.ndarray:
        return np.concatenate([table[name] for name in names])

    def joined_masks(table: Mapping) -> dict[str, np.ndarray]:
        return {
            segment: np.concatenate([table[name][segment] for name in names])
            for segment in SEGMENTS
        }

    forecast_rows, decision_rows, details = [], [], []

    def by_block(table: Mapping, masks: Mapping) -> np.ndarray:
        """Block totals of a per-fold table over the cells of ``masks``, folds end to end."""
        return np.concatenate(
            [block_sums(table[name], block_days, masks[name]["all"]) for name in names]
        )

    scored = {name: np.isfinite(actual[name]) for name in names}
    scored_masks = {name: {"all": scored[name]} for name in names}
    shared_sums = {
        "scored": by_block({name: scored[name].astype(float) for name in names}, scored_masks),
        "measured": by_block(
            {name: decision_masks[name]["all"].astype(float) for name in names}, decision_masks
        ),
        "demand": by_block(test_demand, decision_masks),
    }
    method_sums: dict[str, dict[str, np.ndarray]] = {}

    def add_decisions(method: str, service_level: float, results: Mapping) -> None:
        for name in names:
            decision_rows.extend(
                _decision_rows(
                    method,
                    name,
                    service_level,
                    results[name],
                    price[name],
                    decision_masks[name],
                    costs,
                )
            )
        if pool:
            decision_rows.extend(
                _decision_rows(
                    method,
                    POOLED,
                    service_level,
                    _stack([results[name] for name in names]),
                    joined(price),
                    joined_masks(decision_masks),
                    costs,
                )
            )

    for method, forecaster in forecasters.items():
        quantiles = {}
        for fold in folds:
            history = History.from_subset(data, end=fold.test_end)
            forecast = checked_forecast(forecaster, history, fold.test_start, horizon, taus)
            quantiles[fold.name] = forecast
            details.append(FoldForecast(method, fold, taus, forecast, actual[fold.name]))
        kept: dict[str, list[np.ndarray]] = {
            key: []
            for key in (
                "pinball",
                "covered",
                "holding_value",
                "lost_value",
                "sales",
                "on_hand",
                "stockout_days",
            )
        }
        for k, tau in enumerate(taus):
            for name in names:
                forecast_rows.extend(
                    _forecast_rows(
                        method, name, tau, actual[name], quantiles[name][k], forecast_masks[name]
                    )
                )
            if pool:
                forecast_rows.extend(
                    _forecast_rows(
                        method,
                        POOLED,
                        tau,
                        joined(actual),
                        np.concatenate([quantiles[name][k] for name in names]),
                        joined_masks(forecast_masks),
                    )
                )
            results = {
                name: simulate(
                    test_demand[name],
                    levels_from_quantiles(quantiles[name][k]),
                    lead_time,
                    review_period,
                )
                for name in names
            }
            add_decisions(method, tau, results)

            gap = {name: actual[name] - quantiles[name][k] for name in names}
            pinball = {name: np.maximum(tau * gap[name], (tau - 1.0) * gap[name]) for name in names}
            covered = {name: (gap[name] <= 0).astype(float) for name in names}
            kept["pinball"].append(by_block(pinball, scored_masks))
            kept["covered"].append(by_block(covered, scored_masks))
            for key, values in (
                ("holding_value", lambda r, name: r.on_hand_end * price[name]),
                ("lost_value", lambda r, name: r.lost_sales * price[name]),
                ("sales", lambda r, name: r.sales),
                ("on_hand", lambda r, name: r.on_hand_end),
                ("stockout_days", lambda r, name: (r.lost_sales > 0).astype(float)),
            ):
                table = {name: values(results[name], name) for name in names}
                kept[key].append(by_block(table, decision_masks))
        method_sums[method] = {key: np.stack(parts) for key, parts in kept.items()}

    oracle = {
        name: simulate(
            test_demand[name],
            oracle_order_up_to(test_demand[name], lead_time, review_period),
            lead_time,
            review_period,
        )
        for name in names
    }
    add_decisions("oracle", float("nan"), oracle)

    cells = CellSums(taus, block_days, shared_sums, method_sums)
    return BacktestResult(pd.DataFrame(forecast_rows), pd.DataFrame(decision_rows), details, cells)
