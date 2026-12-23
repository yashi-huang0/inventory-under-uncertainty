"""Ordering under a shared limit: stored forecasts, the limit, and the grid of runs.

The arms of ``invopt.policy.allocate`` replay one forecast many times, at several limits.
So the forecast is made once, on a fine grid of quantile levels, and kept in a file
(:func:`stored_forecast`). A run is then one pass of ``simulate_policy`` and fits no model.

The **limit** is a scenario setting, like the costs: M5 records no capacity. It caps what
is ordered on a day, counted in units or in value, and is stated as a multiple ``theta``
of a **base**: what the reference method orders on an average day of the validation part
with no limit (:func:`capacity_base`). The base is the same number for every method and
for both parts, so a limit is known before the period it is used in.

:func:`run_grid` runs every forecast with every arm at every limit and returns one row of
service and cost per run, with the totals of each run by week and item.

From those totals :func:`resample_runs` draws replicates, and the tables are read from
them: every paired comparison of the grid (:func:`differences`), the fill rate inside
groups of items (:func:`segment_table`) and the limit by day of the week
(:func:`weekday_table`).
"""

from __future__ import annotations

import hashlib
import json
import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import bootstrap, compare, evaluate, frontier
from invopt.backtest import CellSums, block_sums
from invopt.compare import label_of
from invopt.forecast import RULE_METHODS, build_forecaster
from invopt.forecast.base import History, _fingerprint, checked_forecast
from invopt.policy.allocate import ARMS, Allocation, levels_at, whole_units
from invopt.policy.base_stock import levels_from_quantiles, protection_interval
from invopt.policy.saa import FixedOrders, RollingProgram, foresight_plan
from invopt.policy.scenarios import scenario_quantiles
from invopt.simulate import SimulationResult, simulate, simulate_policy

LIMITS = ("units", "value")
# Arms whose orders are worked out by a program before the grid is run, and kept.
PLANNED_ARMS = ("program", "foresight")
ALL_ARMS = (*ARMS, *PLANNED_ARMS)
# What names a run of the grid.
RUN_KEYS = ["limit", "method", "arm", "theta"]
# How a run used the limit: columns of :func:`summarize_run` kept with the totals.
RUN_USE = [
    "units_per_day",
    "binding_days",
    "capacity_used",
    "asked_over_base",
    "asked_peak_over_base",
]
# Totals kept per run, each of shape (runs, blocks, items), over the measured days.
RUN_SUMS = ("sales", "sales_value", "lost_value", "holding_value", "on_hand", "stockout_days")
# Totals that are the same for every run, each of shape (blocks, items).
RUN_SHARED = ("measured", "demand", "demand_value")
# Metrics of a run that get an interval. Costs are per day, summed over the items.
METRICS = (
    "fill_rate",
    "fill_rate_value",
    "cost",
    "holding_cost",
    "stockout_cost",
    "days_of_supply",
    "stockout_free_days",
)


def level_grid(step: float = 0.01) -> tuple[float, ...]:
    """Quantile levels from ``step`` to ``1 - step`` in steps of ``step``."""
    if not 0.0 < step <= 0.25:
        raise ValueError("step must be positive and at most 0.25.")
    count = round(1.0 / step) - 1
    if abs(step * (count + 1) - 1.0) > 1e-9:
        raise ValueError("step must divide 1.")
    return tuple(float(level) for level in np.round(step * np.arange(1, count + 1), 9))


def interval_level(
    holding_rate_per_day: float, stockout_margin: float, lead_time: int, review_period: int = 1
) -> float:
    """The service level ``ratio / (ratio + protection interval)``.

    ``ratio`` is the cost of a lost unit over the cost of holding a unit for a day. Under a
    daily review this is the cheapest level of an order-up-to policy with lost sales, as
    measured in section 7 of ``reports/frontier.md``. A unit left over is charged the
    holding cost of the whole protection interval, not of one day.
    """
    if holding_rate_per_day <= 0 or stockout_margin <= 0:
        raise ValueError("Both costs must be positive.")
    ratio = stockout_margin / holding_rate_per_day
    return ratio / (ratio + protection_interval(lead_time, review_period))


def known_price(prices: np.ndarray, before: int) -> np.ndarray:
    """One price per item as known before row ``before``: its latest price on record.

    An item with no price yet gets the median of the others. This is the price an ordering
    rule may use; the outcome of a period is valued at the prices of the period itself.
    """
    prices = np.asarray(prices, dtype=float)[:before]
    if prices.ndim != 2 or not prices.shape[0]:
        raise ValueError("prices must have shape (days, items) with a row before `before`.")
    known = np.isfinite(prices)
    last = prices.shape[0] - 1 - np.argmax(known[::-1], axis=0)
    latest = np.where(known.any(axis=0), prices[last, np.arange(prices.shape[1])], np.nan)
    if np.isnan(latest).all():
        raise ValueError("No prices before the period.")
    return np.where(np.isnan(latest), np.nanmedian(latest), latest)


@dataclass(frozen=True)
class StoredForecast:
    """The quantiles of one method for one period, on a grid of levels.

    Attributes:
        method: Name of the forecaster.
        taus: The levels, rising.
        test_start: Row of the first day of the period.
        horizon: Days of demand a quantile covers.
        quantiles: Whole units, shape (levels, days, items), never falling with the level.
        key: A digest of the data and settings the forecast was made from.
    """

    method: str
    taus: tuple[float, ...]
    test_start: int
    horizon: int
    quantiles: np.ndarray
    key: str


def save_forecast(forecast: StoredForecast, path: str | Path) -> None:
    """Write ``forecast`` to a compressed ``.npz`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        method=np.asarray(forecast.method),
        taus=np.asarray(forecast.taus, dtype=float),
        test_start=np.asarray(forecast.test_start),
        horizon=np.asarray(forecast.horizon),
        quantiles=forecast.quantiles.astype(np.float32),
        key=np.asarray(forecast.key),
    )


def load_forecast(path: str | Path) -> StoredForecast:
    """Read what :func:`save_forecast` wrote."""
    with np.load(path) as stored:
        return StoredForecast(
            method=str(stored["method"]),
            taus=tuple(float(tau) for tau in stored["taus"]),
            test_start=int(stored["test_start"]),
            horizon=int(stored["horizon"]),
            quantiles=stored["quantiles"],
            key=str(stored["key"]),
        )


def forecast_key(
    history: History,
    method: str,
    test_start: int,
    horizon: int,
    taus: Sequence[float],
    forecast_cfg: Mapping | None,
) -> str:
    """A digest of everything a stored forecast depends on: data, method, period, settings."""
    settings = json.dumps(forecast_cfg or {}, sort_keys=True, default=str)
    levels = [round(float(tau), 9) for tau in taus]
    text = repr((_fingerprint(history), method, int(test_start), int(horizon), levels, settings))
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def stored_forecast(
    history: History,
    method: str,
    test_start: int,
    horizon: int,
    taus: Sequence[float],
    forecast_cfg: Mapping | None = None,
    path: str | Path | None = None,
) -> StoredForecast:
    """The quantiles of ``method`` for the days from ``test_start`` on, from file if it has them.

    Args:
        history: The data up to the end of the period, as the backtest gives it.
        method: A forecaster of ``invopt.forecast``. Not an ordering rule: it must return
            quantiles.
        test_start: First day of the period.
        horizon: Days in the protection interval.
        taus: The quantile levels to store, rising.
        forecast_cfg: The ``forecast`` section of the config.
        path: Where the forecast is kept. With a file there that was made from the same
            data, period, levels and settings, no forecast is made. Otherwise it is made
            and written. None keeps nothing.
    """
    if method in RULE_METHODS:
        raise ValueError(f"{method!r} is an ordering rule and returns no quantiles.")
    key = forecast_key(history, method, test_start, horizon, taus, forecast_cfg)
    if path is not None and Path(path).is_file():
        kept = load_forecast(path)
        if kept.key == key:
            return kept
    forecaster = build_forecaster(method, forecast_cfg)
    quantiles = checked_forecast(forecaster, history, test_start, horizon, taus)
    forecast = StoredForecast(
        method,
        tuple(float(tau) for tau in taus),
        int(test_start),
        int(horizon),
        whole_units(quantiles),
        key,
    )
    if path is not None:
        save_forecast(forecast, path)
    return forecast


def kept_forecast(
    history: History,
    method: str,
    test_start: int,
    horizon: int,
    taus: Sequence[float],
    forecast_cfg: Mapping | None = None,
    path: str | Path | None = None,
) -> StoredForecast | None:
    """The forecast on file at ``path``, or None: nothing is made here.

    None when there is no file, or when the file was made from other data, another period,
    other levels or other settings than the arguments name (:func:`forecast_key`). For a
    command that fits no model and so must not fall back to :func:`stored_forecast`.
    """
    if path is None or not Path(path).is_file():
        return None
    kept = load_forecast(path)
    key = forecast_key(history, method, test_start, horizon, taus, forecast_cfg)
    return kept if kept.key == key else None


def level_cells(
    demand: np.ndarray,
    price: np.ndarray,
    forecasts: Mapping[str, StoredForecast],
    levels: Sequence[float],
    *,
    lead_time: int,
    review_period: int = 1,
    warmup_days: int = 0,
    block_days: int = 7,
) -> CellSums:
    """Each stored forecast as an order-up-to policy at each of ``levels``, with no limit.

    The decision part of the backtest on a finer sweep: the order-up-to level of a day is
    the stored quantile at the level, stock starts at the level of the first day, and the
    totals are those the backtest keeps by block and item, over the days after the
    warm-up. At a level the backtest also ran, with the same forecast, the totals are the
    same. No model is fitted and no forecast is scored: ``pinball`` and ``covered`` are
    zero and no window counts as scored, so the pinball loss of these totals is NaN.

    Args:
        demand: The days of the period, shape (days, items).
        price: Price per item the outcome is valued at, as ``backtest.unit_price`` gives it.
        forecasts: Stored forecasts for those days, by method, all on the same levels.
        levels: Service levels to run, rising. Each must be a level the forecasts store.
        lead_time: Days between placing and receiving an order.
        review_period: Days between ordering decisions.
        warmup_days: Days at the start left out of the totals.
        block_days: Days per block.
    """
    demand = np.asarray(demand, dtype=float)
    n_days, n_items = demand.shape
    levels = [float(level) for level in levels]
    if not levels or any(b <= a for a, b in zip(levels, levels[1:], strict=False)):
        raise ValueError("levels must rise and name at least one level.")
    if not forecasts:
        raise ValueError("At least one stored forecast is required.")
    if not 0 <= warmup_days < n_days:
        raise ValueError("warmup_days must be shorter than the period.")
    price = np.broadcast_to(np.asarray(price, dtype=float), demand.shape)
    mask = np.broadcast_to((np.arange(n_days) >= warmup_days)[:, None], demand.shape)

    def blocks(values: np.ndarray) -> np.ndarray:
        return block_sums(values, block_days, mask)

    methods: dict[str, dict[str, np.ndarray]] = {}
    for method, forecast in forecasts.items():
        if forecast.quantiles.shape[1:] != demand.shape:
            raise ValueError("The stored forecast does not cover the days and items of demand.")
        stored = np.asarray(forecast.taus, dtype=float)
        kept: dict[str, list[np.ndarray]] = {name: [] for name in bootstrap.METHOD_SUMS}
        for level in levels:
            at = np.flatnonzero(np.isclose(stored, level, atol=1e-9))
            if not len(at):
                raise ValueError(f"The forecast of {method!r} stores no level {level:g}.")
            order_up_to = levels_from_quantiles(forecast.quantiles[int(at[0])])
            result = simulate(demand, order_up_to, lead_time, review_period)
            kept["pinball"].append(np.zeros_like(blocks(demand)))
            kept["covered"].append(np.zeros_like(blocks(demand)))
            kept["holding_value"].append(blocks(result.on_hand_end * price))
            kept["lost_value"].append(blocks(result.lost_sales * price))
            kept["sales"].append(blocks(result.sales))
            kept["on_hand"].append(blocks(result.on_hand_end))
            kept["stockout_days"].append(blocks((result.lost_sales > 0).astype(float)))
        methods[method] = {name: np.stack(parts) for name, parts in kept.items()}
    shared = {
        "scored": np.zeros_like(blocks(demand)),
        "measured": blocks(np.ones_like(demand)),
        "demand": blocks(demand),
    }
    return CellSums(tuple(levels), int(block_days), shared, methods)


def capacity_weight(limit: str, price: np.ndarray) -> np.ndarray:
    """What one unit of each item takes of the limit: one, or its price."""
    if limit not in LIMITS:
        raise ValueError(f"limit must be one of {LIMITS}.")
    price = np.asarray(price, dtype=float)
    return np.ones_like(price) if limit == "units" else price


def replay(
    demand: np.ndarray,
    forecast: StoredForecast,
    arm: str,
    *,
    target: float,
    lead_time: int,
    review_period: int = 1,
    limit: float = np.inf,
    weight: np.ndarray | None = None,
    lost_cost: np.ndarray | None = None,
) -> tuple[SimulationResult, Allocation]:
    """Run one arm on one stored forecast through the simulator.

    ``demand`` holds the days of the period, shape (days, items). Stock starts at the
    order-up-to level of the first day with no limit and nothing is on order, as in the
    backtest. Returns the run and the policy, which has logged the capacity asked for and
    used on each day.
    """
    demand = np.asarray(demand, dtype=float)
    if forecast.quantiles.shape[1:] != demand.shape:
        raise ValueError("The stored forecast does not cover the days and items of demand.")
    policy = Allocation(
        arm,
        forecast.quantiles,
        forecast.taus,
        target,
        limit=limit,
        weight=weight,
        lost_cost=lost_cost,
        prepared=True,
    )
    start = levels_at(forecast.quantiles[:, 0], forecast.taus, target)
    result = simulate_policy(demand, policy, lead_time, review_period, initial_on_hand=start)
    return result, policy


def capacity_base(
    demand: np.ndarray,
    forecast: StoredForecast,
    weight: np.ndarray,
    *,
    target: float,
    lead_time: int,
    review_period: int = 1,
    warmup_days: int = 0,
) -> float:
    """What ``forecast`` orders on an average day with no limit, in the units of ``weight``.

    The mean is over the days after the warm-up, as the metrics are. Days without an order
    decision count as zero.
    """
    timing = {"lead_time": lead_time, "review_period": review_period}
    result, _ = replay(demand, forecast, "no_limit", target=target, **timing)
    return float((result.orders[warmup_days:] @ weight).mean())


def summarize_run(
    result: SimulationResult,
    policy: Allocation,
    price: np.ndarray,
    holding_rate_per_day: float,
    stockout_margin: float,
    warmup_days: int = 0,
    base: float | None = None,
) -> dict[str, float]:
    """Service, cost and use of the limit of one run, over the days after the warm-up.

    Adds to ``evaluate.summarize``: the fill rate in value, the units ordered per day, the
    share of order days on which more was asked for than the limit (``binding_days``), the
    share of the limit that was used on an average order day (``capacity_used``), and with
    ``base`` the capacity asked for on an average day and on the highest day over it.

    A policy that plans its orders does not say what it would order with no limit. It
    marks the days on which its plan used the whole limit (``tight``) instead: those are
    its ``binding_days``, and the two columns on what was asked for are empty.
    """
    n_days = result.demand.shape[0]
    measured = np.arange(n_days) >= warmup_days
    price = np.broadcast_to(np.asarray(price, dtype=float), result.demand.shape)
    row = evaluate.summarize(
        result, price, holding_rate_per_day, stockout_margin, mask=measured[:, None]
    )
    asked_for = (result.demand * price)[measured].sum()
    row["fill_rate_value"] = (
        float((result.sales * price)[measured].sum() / asked_for) if asked_for > 0 else 1.0
    )
    row["units_per_day"] = float(result.orders[measured].sum() / measured.sum())
    tight = getattr(policy, "tight", None)
    decided = measured & np.isfinite(policy.used if tight is not None else policy.asked)
    asked, used, limit = policy.asked[decided], policy.used[decided], policy.limit[decided]
    finite = np.isfinite(limit)
    if tight is not None:
        row["binding_days"] = float(np.asarray(tight, dtype=bool)[decided].mean())
    else:
        row["binding_days"] = float((asked > limit * (1.0 + 1e-9) + 1e-9).mean())
    row["capacity_used"] = (
        float(used[finite].sum() / limit[finite].sum()) if limit[finite].sum() > 0 else np.nan
    )
    if base:
        planned = tight is not None
        row["asked_over_base"] = np.nan if planned else float(asked.mean() / base)
        row["asked_peak_over_base"] = np.nan if planned else float(asked.max() / base)
    return row


@dataclass(frozen=True)
class PlannedRun:
    """The orders of one run of the grid, worked out before the grid is run.

    Attributes:
        limit: What the limit counts, a name of ``LIMITS``.
        method: The forecast the orders were planned with.
        arm: A name of ``PLANNED_ARMS``.
        theta: The limit over its base. Infinite: no limit.
        orders: Units to order, shape (days, items). Fractions of a unit are rounded when
            the run is replayed, inside the limit.
        tight: Per day, whether the plan used the whole limit of that day.
        seconds: Per day, the time the plan of that day took. NaN where no plan was made.
    """

    limit: str
    method: str
    arm: str
    theta: float
    orders: np.ndarray
    tight: np.ndarray
    seconds: np.ndarray

    @property
    def key(self) -> tuple[str, str, str, float]:
        return self.limit, self.method, self.arm, float(self.theta)


def save_planned(runs: Sequence[PlannedRun], settings: Mapping, path: str | Path) -> None:
    """Write planned runs and the settings they were made under to an ``.npz`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "settings": np.asarray(json.dumps(dict(settings), sort_keys=True, default=str)),
        "limit": np.asarray([run.limit for run in runs]),
        "method": np.asarray([run.method for run in runs]),
        "arm": np.asarray([run.arm for run in runs]),
        "theta": np.asarray([run.theta for run in runs], dtype=float),
    }
    for k, run in enumerate(runs):
        arrays[f"orders/{k}"] = np.asarray(run.orders, dtype=np.float32)
        arrays[f"tight/{k}"] = np.asarray(run.tight, dtype=bool)
        arrays[f"seconds/{k}"] = np.asarray(run.seconds, dtype=np.float32)
    np.savez_compressed(path, **arrays)


def load_planned(path: str | Path) -> tuple[list[PlannedRun], dict]:
    """Read what :func:`save_planned` wrote: the runs and their settings."""
    with np.load(path) as stored:
        runs = [
            PlannedRun(
                str(stored["limit"][k]),
                str(stored["method"][k]),
                str(stored["arm"][k]),
                float(stored["theta"][k]),
                stored[f"orders/{k}"].astype(float),
                stored[f"tight/{k}"],
                stored[f"seconds/{k}"].astype(float),
            )
            for k in range(stored["theta"].size)
        ]
        return runs, json.loads(str(stored["settings"]))


@dataclass(frozen=True)
class GridCells:
    """Totals by block of days and item for every run of a grid: what the bootstrap resamples.

    Attributes:
        runs: One row per run with ``limit``, ``method``, ``arm``, ``theta``, ``capacity``,
            ``base`` and the columns of ``RUN_USE``, in the order of the first axis of ``sums``.
        block_days: Days per block. Blocks start at the first day of the period.
        shared: Totals that are the same for every run, each of shape (blocks, items), over
            the days after the warm-up: the names of ``RUN_SHARED``.
        sums: Totals per run, each of shape (runs, blocks, items): the names of ``RUN_SUMS``.
            Values are at the prices the outcome is valued at.
        asked: Capacity asked for per run and day, shape (runs, days). NaN on days without an
            order decision, and on every day of a run whose orders were planned.
        used: Capacity used, same shape.
        weekday: Day of the week of each day of the period, Monday is 0.
        measured: Which days count in the metrics: those after the warm-up.
        labels: Groupings of the items by name, each of shape (items,).
        meta: Settings of the run: the level with no limit, costs, bases and dates.
    """

    runs: pd.DataFrame
    block_days: int
    shared: dict[str, np.ndarray]
    sums: dict[str, np.ndarray]
    asked: np.ndarray
    used: np.ndarray
    weekday: np.ndarray
    measured: np.ndarray
    labels: dict[str, np.ndarray]
    meta: dict


def save_grid(cells: GridCells, path: str | Path) -> None:
    """Write ``cells`` to a compressed ``.npz`` file, totals in single precision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "block_days": np.asarray(cells.block_days),
        "asked": cells.asked,
        "used": cells.used,
        "weekday": cells.weekday,
        "measured": cells.measured,
        "meta": np.asarray(json.dumps(cells.meta, default=str)),
    }
    for name in cells.runs.columns:
        values = cells.runs[name].to_numpy()
        arrays[f"runs/{name}"] = values.astype(str) if values.dtype == object else values
    for name, values in cells.shared.items():
        arrays[f"shared/{name}"] = values.astype(np.float32)
    for name, values in cells.sums.items():
        arrays[f"sums/{name}"] = values.astype(np.float32)
    for name, values in cells.labels.items():
        arrays[f"labels/{name}"] = np.asarray(values).astype(str)
    np.savez_compressed(path, **arrays)


def load_grid(path: str | Path) -> GridCells:
    """Read what :func:`save_grid` wrote."""
    groups: dict[str, dict[str, np.ndarray]] = {"runs": {}, "shared": {}, "sums": {}, "labels": {}}
    with np.load(path) as stored:
        for key in stored.files:
            kind, _, name = key.partition("/")
            if kind in groups:
                values = stored[key]
                groups[kind][name] = values.astype(float) if kind in ("shared", "sums") else values
        runs = pd.DataFrame(
            {
                name: values.astype(str).astype(object) if values.dtype.kind == "U" else values
                for name, values in groups["runs"].items()
            }
        )
        return GridCells(
            runs=runs,
            block_days=int(stored["block_days"]),
            shared=groups["shared"],
            sums=groups["sums"],
            asked=stored["asked"],
            used=stored["used"],
            weekday=stored["weekday"],
            measured=stored["measured"],
            labels={name: values.astype(str) for name, values in groups["labels"].items()},
            meta=json.loads(str(stored["meta"])),
        )


def run_grid(
    demand: np.ndarray,
    forecasts: Mapping[str, StoredForecast],
    *,
    arms: Sequence[str],
    thetas: Sequence[float],
    bases: Mapping[str, float],
    target: float,
    decision_price: np.ndarray,
    outcome_price: np.ndarray,
    lead_time: int,
    review_period: int = 1,
    holding_rate_per_day: float,
    stockout_margin: float,
    warmup_days: int = 0,
    block_days: int = 7,
    weekday: np.ndarray | None = None,
    labels: Mapping[str, np.ndarray] | None = None,
    meta: Mapping | None = None,
    planned: Sequence[PlannedRun] = (),
) -> tuple[pd.DataFrame, GridCells]:
    """Every forecast with every arm at every limit: one row of service and cost per run.

    Args:
        demand: The days of the period, shape (days, items).
        forecasts: Stored forecasts for those days, by method.
        arms: Arms of ``invopt.policy.allocate.ARMS`` to run under a limit.
        thetas: The limits, as multiples of the base.
        bases: Per kind of limit (``"units"``, ``"value"``), what the reference orders on an
            average day with no limit, from :func:`capacity_base`.
        target: The service level every item takes with no limit.
        decision_price: Price per item as known before the period (:func:`known_price`).
            It sets what a unit takes of a limit in value and what a lost unit costs.
        outcome_price: Price per item the outcome is valued at.
        lead_time: Days between placing and receiving an order.
        review_period: Days between ordering decisions.
        holding_rate_per_day: Holding cost per unit per day as a fraction of price.
        stockout_margin: Cost of one lost unit as a fraction of price.
        warmup_days: Days at the start left out of the metrics.
        block_days: Days per block in the totals kept for confidence intervals.
        weekday: Day of the week of each day, Monday 0. Default: the first day is a Monday.
        labels: Groupings of the items to keep with the totals, each of shape (items,).
        meta: Anything else to keep with the totals, such as the dates of the period.
        planned: Runs whose orders were worked out before, as :func:`plan_rolling` and
            :func:`plan_foresight` give them. Each is replayed from the same stock as the
            arms of its forecast and gets a row of its own, after those arms.

    Returns:
        A table with ``limit``, ``method``, ``arm``, ``theta``, ``capacity`` and the metrics
        of :func:`summarize_run`, and the totals of every run by block and item. The arm
        ``no_limit`` has one row per method and kind of limit, with ``theta`` infinite: what
        the method asks for when nothing holds it back.
    """
    unknown = [arm for arm in arms if arm not in ARMS or arm == "no_limit"]
    if unknown:
        raise ValueError(f"{unknown} are not arms that share a limit. Known: {ARMS[1:]}.")
    if any(theta <= 0 for theta in thetas):
        raise ValueError("thetas must be positive.")
    demand = np.asarray(demand, dtype=float)
    n_days, n_items = demand.shape
    for run in planned:
        if run.limit not in bases or run.method not in forecasts or run.arm not in PLANNED_ARMS:
            raise ValueError(f"The planned run {run.key} does not belong to this grid.")
        if run.orders.ndim != 2 or run.orders.shape[1] != n_items or len(run.orders) > n_days:
            raise ValueError(f"The orders of the planned run {run.key} do not fit the period.")
    decision_price = np.asarray(decision_price, dtype=float)
    price = np.broadcast_to(np.asarray(outcome_price, dtype=float), demand.shape)
    lost_cost = stockout_margin * decision_price
    timing = {"lead_time": lead_time, "review_period": review_period}
    costs = (holding_rate_per_day, stockout_margin, warmup_days)
    measured = np.arange(n_days) >= warmup_days
    mask = np.broadcast_to(measured[:, None], demand.shape)

    def blocks(values: np.ndarray) -> np.ndarray:
        return block_sums(values, block_days, mask)

    rows, asked, used = [], [], []
    kept: dict[str, list[np.ndarray]] = {name: [] for name in RUN_SUMS}

    def keep(key: tuple, limit: float, base: float, result: SimulationResult, policy) -> None:
        names = dict(zip(RUN_KEYS, key, strict=True))
        summary = summarize_run(result, policy, price, *costs, base=base)
        rows.append({**names, "capacity": limit, "base": base, **summary})
        asked.append(policy.asked)
        used.append(policy.used)
        kept["sales"].append(blocks(result.sales))
        kept["sales_value"].append(blocks(result.sales * price))
        kept["lost_value"].append(blocks(result.lost_sales * price))
        kept["holding_value"].append(blocks(result.on_hand_end * price))
        kept["on_hand"].append(blocks(result.on_hand_end))
        kept["stockout_days"].append(blocks((result.lost_sales > 0).astype(float)))

    for kind, base in bases.items():
        weight = capacity_weight(kind, decision_price)
        for method, forecast in forecasts.items():
            cells = [("no_limit", np.inf)]
            cells += [(arm, float(theta)) for arm in arms for theta in thetas]
            for arm, theta in cells:
                limit = theta * base
                result, policy = replay(
                    demand,
                    forecast,
                    arm,
                    target=target,
                    limit=limit,
                    weight=weight,
                    lost_cost=lost_cost,
                    **timing,
                )
                keep((kind, method, arm, theta), limit, base, result, policy)
            start = levels_at(forecast.quantiles[:, 0], forecast.taus, target)
            for run in planned:
                if (run.limit, run.method) != (kind, method):
                    continue
                limit = float(run.theta) * base
                policy = FixedOrders(run.orders, limit, weight, n_days=n_days)
                result = simulate_policy(demand, policy, initial_on_hand=start, **timing)
                policy.tight = np.zeros(n_days, dtype=bool)
                policy.tight[: len(run.tight)] = run.tight
                keep(run.key, limit, base, result, policy)
    table = pd.DataFrame(rows)
    cells = GridCells(
        runs=table[[*RUN_KEYS, "capacity", "base", *RUN_USE]].copy(),
        block_days=int(block_days),
        shared={
            "measured": blocks(np.ones_like(demand)),
            "demand": blocks(demand),
            "demand_value": blocks(demand * price),
        },
        sums={name: np.stack(parts) for name, parts in kept.items()},
        asked=np.stack(asked),
        used=np.stack(used),
        weekday=np.arange(n_days) % 7 if weekday is None else np.asarray(weekday, dtype=int),
        measured=measured,
        labels={name: np.asarray(values).astype(str) for name, values in (labels or {}).items()},
        meta=dict(meta or {}),
    )
    return table.drop(columns="base"), cells


# Orders planned by a program
# ----------------------------------------------------------------------------------------


def horizon_totals(forecasts: Sequence[StoredForecast], n_scenarios: int) -> np.ndarray:
    """What the scenarios of the program are built from: running totals at each horizon.

    Args:
        forecasts: Stored forecasts of one method for the same days, at the horizons
            1, 2, ... in this order: quantiles of the demand of the next 1, 2, ... days.
        n_scenarios: Number of scenarios ``K``.

    Returns:
        Shape (horizons, n_scenarios, days, items), in single precision: per horizon the
        quantiles at the levels ``(k + 0.5) / K``, as ``RollingProgram`` takes them.
    """
    if not forecasts:
        raise ValueError("No forecast was given.")
    first = forecasts[0]
    out = []
    for horizon, forecast in enumerate(forecasts, start=1):
        if forecast.horizon != horizon:
            raise ValueError(f"Forecast number {horizon} has the horizon {forecast.horizon}.")
        if forecast.quantiles.shape != first.quantiles.shape or forecast.taus != first.taus:
            raise ValueError("The forecasts differ in days, items or levels.")
        if (forecast.method, forecast.test_start) != (first.method, first.test_start):
            raise ValueError("The forecasts are not of one method and one period.")
        out.append(scenario_quantiles(forecast.quantiles, forecast.taus, n_scenarios))
    return np.stack(out)


def plan_rolling(
    demand: np.ndarray,
    totals: np.ndarray,
    ranks: np.ndarray | None,
    start: np.ndarray,
    *,
    limit: float,
    weight: np.ndarray,
    holding_cost: np.ndarray,
    lost_cost: np.ndarray,
    lead_time: int,
    review_period: int = 1,
    solver: str = "highs",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the rolling program through the period and return what it ordered.

    ``demand`` is what the simulator sells against. The program is shown the stock of each
    day and nothing of ``demand``. ``totals`` and ``ranks`` are its scenarios, see
    ``invopt.policy.saa.RollingProgram``. Stock starts at ``start`` with nothing on order.

    Returns:
        The orders in whole units, shape (days, items), whether the plan of each day used
        the whole limit, and the seconds each plan took.
    """
    policy = RollingProgram(
        totals,
        ranks,
        lead_time=lead_time,
        review_period=review_period,
        holding_cost=holding_cost,
        lost_cost=lost_cost,
        limit=limit,
        weight=weight,
        method=solver,
    )
    result = simulate_policy(demand, policy, lead_time, review_period, initial_on_hand=start)
    return result.orders, policy.tight, policy.seconds


def plan_foresight(
    demand: np.ndarray,
    start: np.ndarray,
    *,
    limit: float,
    weight: np.ndarray,
    holding_cost: np.ndarray,
    lost_cost: np.ndarray,
    lead_time: int,
    review_period: int = 1,
    warmup_days: int = 0,
    solver: str = "highs",
) -> tuple[np.ndarray, np.ndarray, float]:
    """The orders of the perfect-foresight program for the period, and its cost.

    The program sees all of ``demand``. No policy can do that, so this is a bound and not
    an arm: see ``invopt.policy.saa.foresight_plan``.

    Returns:
        The orders, not rounded, shape (days, items), with nothing on the last days, whose
        orders would arrive after the period; whether each day used its whole limit; and
        the cost of the plan over the days after the warm-up, which no policy can beat.
    """
    demand = np.asarray(demand, dtype=float)
    n_days, n_items = demand.shape
    plan = foresight_plan(
        demand,
        start,
        lead_time=lead_time,
        holding_cost=holding_cost,
        lost_cost=lost_cost,
        limit=limit,
        weight=weight,
        warmup_days=warmup_days,
        review_period=review_period,
        method=solver,
    )
    orders = np.zeros((n_days, n_items))
    orders[plan.order_days] = plan.orders
    tight = np.zeros(n_days, dtype=bool)
    tight[plan.order_days] = plan.orders @ weight >= limit * (1.0 - 1e-6) - 1e-6
    return orders, tight, plan.cost


# Intervals
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunReplicates:
    """The metrics of every run, on the data and in every bootstrap replicate.

    Attributes:
        runs: One row per run, as in :class:`GridCells`.
        point: Metric of ``METRICS`` -> value per run.
        draws: The same in every replicate, shape (n_boot, runs), with items and blocks of
            days drawn.
        week_draws: The same with only the blocks of days drawn and every item kept once.
        confidence: Coverage of the intervals read from the draws.
    """

    runs: pd.DataFrame
    point: dict[str, np.ndarray]
    draws: dict[str, np.ndarray]
    week_draws: dict[str, np.ndarray]
    confidence: float


def _metrics(
    totals: Mapping[str, np.ndarray], n_items: int, holding_rate: float, stockout_margin: float
) -> dict[str, np.ndarray]:
    """The metrics of ``METRICS`` from totals whose last axis is the run."""

    def shared(name: str) -> np.ndarray:
        return np.asarray(totals[name], dtype=float)[..., None]

    def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
        bottom = np.broadcast_to(bottom, top.shape)
        return np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)

    days = shared("measured") / n_items
    holding = ratio(holding_rate * totals["holding_value"], days)
    stockout = ratio(stockout_margin * totals["lost_value"], days)
    return {
        "fill_rate": ratio(totals["sales"], shared("demand")),
        "fill_rate_value": ratio(totals["sales_value"], shared("demand_value")),
        "cost": holding + stockout,
        "holding_cost": holding,
        "stockout_cost": stockout,
        "days_of_supply": ratio(totals["on_hand"], shared("demand")),
        "stockout_free_days": 1.0 - ratio(totals["stockout_days"], shared("measured")),
    }


def resample_runs(
    cells: GridCells,
    holding_rate_per_day: float,
    stockout_margin: float,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    keep: np.ndarray | None = None,
) -> RunReplicates:
    """Resample the runs of a grid: items and weeks together, and weeks alone.

    All runs get the same replicates, so a difference between two runs is paired. Costs are
    per day, summed over the items. With ``keep``, a flag per item, only those items count.

    Under a shared limit the items are not separate: another draw of items would have met
    another limit. The two-way intervals treat the limit as it was and are kept for
    comparison with the rest of the repo. ``week_draws`` leaves the items as they are and
    draws the weeks only.
    """
    shared, sums = cells.shared, cells.sums
    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (shared["measured"].shape[1],) or not keep.any():
            raise ValueError("keep must mark at least one of the items, one flag per item.")
        shared = {name: values[:, keep] for name, values in shared.items()}
        sums = {name: values[:, :, keep] for name, values in sums.items()}
    n_blocks, n_items = shared["measured"].shape
    block_draws, item_draws = bootstrap.resample_weights(n_blocks, n_items, n_boot, seed)
    block_draws = block_draws.astype(float)
    item_draws = item_draws.astype(float).T  # (items, n_boot)

    def both(values: np.ndarray) -> np.ndarray:
        per_block = values @ item_draws  # (..., blocks, n_boot)
        return np.einsum("...br,rb->r...", per_block, block_draws)

    def weeks(values: np.ndarray) -> np.ndarray:
        return np.einsum("...b,rb->r...", values.sum(axis=-1), block_draws)

    def metrics(total) -> dict[str, np.ndarray]:
        totals = {name: total(shared[name]) for name in RUN_SHARED}
        totals.update({name: total(sums[name]) for name in RUN_SUMS})
        return _metrics(totals, n_items, holding_rate_per_day, stockout_margin)

    point = metrics(lambda values: values.sum(axis=(-2, -1)))
    return RunReplicates(cells.runs, point, metrics(both), metrics(weeks), confidence)


def _interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    if not np.isfinite(samples).any():
        return float("nan"), float("nan")
    low, high = bootstrap.percentile_interval(samples, confidence)
    return float(low), float(high)


def _position(runs: pd.DataFrame) -> dict[tuple, int]:
    """Row number of each run by (limit, method, arm, theta)."""
    keys = zip(runs["limit"], runs["method"], runs["arm"], runs["theta"], strict=True)
    return {
        (kind, method, arm, float(theta)): k for k, (kind, method, arm, theta) in enumerate(keys)
    }


def run_table(replicates: RunReplicates) -> pd.DataFrame:
    """Every run with each metric of ``METRICS`` and its interval from items and weeks."""
    table = replicates.runs.reset_index(drop=True).copy()
    for name in METRICS:
        table[name] = replicates.point[name]
        bounds = [
            _interval(replicates.draws[name][:, k], replicates.confidence) for k in table.index
        ]
        table[f"{name}_lower"] = [low for low, _ in bounds]
        table[f"{name}_upper"] = [high for _, high in bounds]
    return table


def _compare(
    replicates: RunReplicates, metric: str, first: int, second: int, points: bool = False
) -> dict[str, float]:
    """Run ``first`` against run ``second``: in percent, or in points of a share."""

    def gap(values: np.ndarray) -> np.ndarray:
        a, b = values[..., first], values[..., second]
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * (a - b) if points else 100.0 * (a / b - 1.0)

    low, high = _interval(gap(replicates.draws[metric]), replicates.confidence)
    week_low, week_high = _interval(gap(replicates.week_draws[metric]), replicates.confidence)
    return {
        "value": float(gap(replicates.point[metric])),
        "value_lower": low,
        "value_upper": high,
        "weeks_lower": week_low,
        "weeks_upper": week_high,
    }


def differences(replicates: RunReplicates, reference: str, metric: str = "cost") -> pd.DataFrame:
    """Every paired comparison of the grid, in percent of ``metric``.

    One row per comparison with ``value`` and two intervals: ``value_lower`` and
    ``value_upper`` from items and weeks, ``weeks_lower`` and ``weeks_upper`` from weeks
    alone. The run is given by ``limit``, ``theta``, ``method`` and ``arm``, what it is set
    against by ``against_method`` and ``against_arm``. The kinds, in ``comparison``:

    * ``limit``: a run against the same forecast with no limit. What the limit costs.
    * ``rule``: an arm against another arm, same forecast and limit. The arms stand in
      the order of ``ALL_ARMS``, and each is set against those before it.
    * ``forecast``: a forecast against the reference, same arm and limit, and with no limit.
    * ``corner``: a forecast and an arm against the reference with ``pro_rata``, same limit.
      The corners show a better forecast, a better rule, and both, side by side.
    * ``forecast_change``: the ``forecast`` difference at a limit minus the same with no
      limit, in percentage points. Below zero: the forecast is worth more under the limit.
    """
    runs = replicates.runs
    where = _position(runs)
    rows = []

    def add(comparison: str, key: tuple, other: tuple, values: dict[str, float]) -> None:
        rows.append(
            {
                "comparison": comparison,
                "limit": key[0],
                "theta": key[3],
                "method": key[1],
                "arm": key[2],
                "against_method": other[1],
                "against_arm": other[2],
                **values,
            }
        )

    def forecast_gap(values: np.ndarray, key: tuple, base: tuple) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * (values[..., where[key]] / values[..., where[base]] - 1.0)

    arms = [arm for arm in ALL_ARMS if arm in set(runs["arm"]) and arm != "no_limit"]
    for key, k in where.items():
        kind, method, arm, theta = key
        free = (kind, method, "no_limit", np.inf)
        if arm != "no_limit":
            add("limit", key, free, _compare(replicates, metric, k, where[free]))
            for other in arms[: arms.index(arm)]:
                base = (kind, method, other, theta)
                if base in where:
                    add("rule", key, base, _compare(replicates, metric, k, where[base]))
        if method != reference and (kind, reference, arm, theta) in where:
            base = (kind, reference, arm, theta)
            add("forecast", key, base, _compare(replicates, metric, k, where[base]))
            if arm != "no_limit":
                free_base = (kind, reference, "no_limit", np.inf)

                def change(values: np.ndarray, key=key, base=base, free=free, other=free_base):
                    return forecast_gap(values, key, base) - forecast_gap(values, free, other)

                low, high = _interval(change(replicates.draws[metric]), replicates.confidence)
                week = _interval(change(replicates.week_draws[metric]), replicates.confidence)
                values = {
                    "value": float(change(replicates.point[metric])),
                    "value_lower": low,
                    "value_upper": high,
                    "weeks_lower": week[0],
                    "weeks_upper": week[1],
                }
                add("forecast_change", key, base, values)
        corner = (kind, reference, "pro_rata" if arm != "no_limit" else "no_limit", theta)
        if key != corner and corner in where:
            add("corner", key, corner, _compare(replicates, metric, k, where[corner]))
    return pd.DataFrame(rows)


def segment_table(
    cells: GridCells,
    labels: np.ndarray,
    holding_rate_per_day: float,
    stockout_margin: float,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    order: Sequence[str] | None = None,
    against: str = "common_level",
) -> pd.DataFrame:
    """Which items go short: the fill rate of every run inside each group of items.

    Args:
        cells: The totals of a grid.
        labels: The group of each item, shape (items,).
        holding_rate_per_day: Holding cost per unit per day as a fraction of price.
        stockout_margin: Cost of one lost unit as a fraction of price.
        n_boot: Replicates. Each group is resampled by itself.
        seed: Seed of the replicates.
        confidence: Coverage of the intervals.
        order: The groups to report, in this order. Default: as they first appear.
        against: The arm the other arms are set against.

    Returns:
        One row per group and run with ``n_items``, ``demand_share`` (of units),
        ``fill_rate`` and ``fill_rate_value``, and two paired differences in points of the
        fill rate, each with ``_lower`` and ``_upper``: ``drop`` against the same forecast
        with no limit, and ``vs_arm`` against the arm ``against`` at the same limit.
    """
    labels = np.asarray(labels).astype(str)
    if labels.shape != (cells.shared["demand"].shape[1],):
        raise ValueError("labels must have one entry per item.")
    names = [name for name in (order or dict.fromkeys(labels.tolist())) if (labels == name).any()]
    total = cells.shared["demand"].sum()
    frames = []
    for name in names:
        keep = labels == name
        replicates = resample_runs(
            cells, holding_rate_per_day, stockout_margin, n_boot, seed, confidence, keep
        )
        where = _position(cells.runs)
        table = cells.runs[RUN_KEYS].reset_index(drop=True).copy()
        table.insert(0, "segment", name)
        table["n_items"] = int(keep.sum())
        table["demand_share"] = float(cells.shared["demand"][:, keep].sum() / total)
        table["fill_rate"] = replicates.point["fill_rate"]
        table["fill_rate_value"] = replicates.point["fill_rate_value"]
        gaps: dict[str, list[float]] = {
            f"{column}{suffix}": []
            for column in ("drop", "vs_arm")
            for suffix in ("", "_lower", "_upper")
        }
        for (kind, method, arm, theta), k in where.items():
            pairs = {
                "drop": (kind, method, "no_limit", np.inf),
                "vs_arm": (kind, method, against, theta),
            }
            for column, other in pairs.items():
                if arm in ("no_limit", other[2]) or other not in where:
                    values = {"value": np.nan, "value_lower": np.nan, "value_upper": np.nan}
                else:
                    values = _compare(replicates, "fill_rate", k, where[other], points=True)
                gaps[column].append(values["value"])
                gaps[f"{column}_lower"].append(values["value_lower"])
                gaps[f"{column}_upper"].append(values["value_upper"])
        frames.append(table.assign(**gaps))
    return pd.concat(frames, ignore_index=True)


def weekday_table(cells: GridCells) -> pd.DataFrame:
    """By day of the week: how often the limit binds and how much capacity is asked for.

    One row per run and weekday (Monday is 0) over the measured days with an order
    decision: ``binding_days``, the share of those days on which more was asked for than
    the limit, and ``asked_over_base`` and ``used_over_base``, the capacity asked for and
    used on an average such day over the base of the limit. A run whose orders were
    planned has only the capacity used.
    """
    rows = []
    for k, run in cells.runs.reset_index(drop=True).iterrows():
        planned = run["arm"] in PLANNED_ARMS
        decided = cells.measured & np.isfinite(cells.used[k] if planned else cells.asked[k])
        limit = float(run["capacity"])
        for day in range(7):
            days = decided & (cells.weekday == day)
            if not days.any():
                continue
            asked, used = cells.asked[k, days], cells.used[k, days]
            binding = float((asked > limit * (1.0 + 1e-9) + 1e-9).mean())
            rows.append(
                {
                    **{name: run[name] for name in RUN_KEYS},
                    "weekday": day,
                    "binding_days": np.nan if planned else binding,
                    "asked_over_base": np.nan if planned else float(asked.mean() / run["base"]),
                    "used_over_base": float(used.mean() / run["base"]),
                }
            )
    return pd.DataFrame(rows)


# The report
# ----------------------------------------------------------------------------------------

ARM_LABELS = {
    "no_limit": "No limit",
    "pro_rata": "Pro rata",
    "common_level": "Common level",
    "marginal": "Marginal analysis",
    "program": "Program over scenarios",
    "foresight": "Perfect foresight",
}
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
PRICE_THIRDS = ("low price", "middle price", "high price")
COMPARISONS = {
    "limit": "A limit against no limit",
    "rule": "A rule against another rule",
    "forecast": "A forecast against the reference",
    "forecast_change": "Change of the forecast difference",
    "corner": "Forecast and rule against the reference with pro rata",
}


def _wrap(text: str, bullet: bool = False) -> list[str]:
    """A paragraph as lines of about 95 characters, or as one list item.

    A piece of code between backticks stays on one line: a line that began inside it with
    ``*`` or ``-`` would be read as a list item.
    """
    held = re.sub(r"`[^`]*`", lambda match: match.group(0).replace(" ", "\x00"), text)
    lines = textwrap.wrap(
        held, 95, initial_indent="- " if bullet else "", subsequent_indent="  " if bullet else ""
    )
    return [line.replace("\x00", " ") for line in lines]


def price_thirds(price: np.ndarray) -> np.ndarray:
    """Each item as ``low price``, ``middle price`` or ``high price``: thirds of the items."""
    price = np.asarray(price, dtype=float)
    low, high = np.quantile(price, [1.0 / 3.0, 2.0 / 3.0])
    return np.select([price <= low, price <= high], PRICE_THIRDS[:2], PRICE_THIRDS[2])


def analyse(
    cells: GridCells,
    reference: str,
    holding_rate_per_day: float,
    stockout_margin: float,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    orders: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Every table of the report for one part, from the totals of its grid.

    Returns ``runs`` (:func:`run_table`), ``differences`` (:func:`differences` of the cost),
    ``segments`` (:func:`segment_table` for every grouping of ``cells.labels``, named in
    ``grouping``) and ``weekdays`` (:func:`weekday_table`). ``orders`` gives the order of
    the groups of a grouping.
    """
    boot = (holding_rate_per_day, stockout_margin, n_boot, seed, confidence)
    replicates = resample_runs(cells, *boot)
    segments = []
    for grouping, labels in cells.labels.items():
        table = segment_table(cells, labels, *boot, order=(orders or {}).get(grouping))
        table.insert(0, "grouping", grouping)
        segments.append(table)
    return {
        "runs": run_table(replicates),
        "differences": differences(replicates, reference, "cost"),
        "segments": pd.concat(segments, ignore_index=True) if segments else pd.DataFrame(),
        "weekdays": weekday_table(cells),
    }


def _where(frame: pd.DataFrame, **equal) -> pd.DataFrame:
    keep = np.ones(len(frame), dtype=bool)
    for name, value in equal.items():
        keep &= (frame[name] == value).to_numpy()
    return frame[keep]


def _thetas(frame: pd.DataFrame) -> list[float]:
    """The limits of a table from loose to tight, the run with no limit left out."""
    return sorted({float(t) for t in frame["theta"] if np.isfinite(t)}, reverse=True)


def _across(frame: pd.DataFrame, thetas: Sequence[float], text) -> list[str]:
    """One cell per limit: ``text`` of the row of ``frame`` at that limit, or nothing."""
    cells = []
    for theta in thetas:
        row = frame[frame["theta"] == theta]
        cells.append(text(row.iloc[0]) if len(row) else "")
    return cells


def _percent(row: pd.Series) -> str:
    return frontier._percent(row, "value")


def _points(row: pd.Series, name: str = "value", digits: int = 1) -> str:
    """A difference in points with its interval, in italics when the interval holds zero."""
    if not np.isfinite(row[name]):
        return ""
    low, high = row[f"{name}_lower"], row[f"{name}_upper"]
    text = f"{row[name]:+.{digits}f} ({low:+.{digits}f} to {high:+.{digits}f})"
    return text if low > 0 or high < 0 else f"*{text}*"


def _arms(frame: pd.DataFrame) -> list[str]:
    return [arm for arm in ARMS if arm != "no_limit" and arm in set(frame["arm"])]


def _methods(frame: pd.DataFrame, reference: str) -> list[str]:
    """The forecasts of a table, the reference first."""
    methods = list(dict.fromkeys(frame["method"]))
    return [m for m in methods if m == reference] + [m for m in methods if m != reference]


def _binding_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    reference, arm = settings["reference"], settings["main_arm"]
    runs = _where(tables["runs"], limit=settings["limit"])
    thetas, methods = _thetas(runs), _methods(runs, reference)
    free = _where(runs, arm="no_limit").set_index("method")
    lines = ["What is asked for with no limit, over the base of the limit:", ""]
    lines += frontier._table(
        ["Forecast", "Average day", "Highest day"],
        [
            [
                label_of(m),
                f"{free.loc[m, 'asked_over_base']:.2f}",
                f"{free.loc[m, 'asked_peak_over_base']:.2f}",
            ]
            for m in methods
        ],
    )
    lines += [
        "",
        "Share of days on which more is asked for than the limit, under "
        f"{ARM_LABELS[arm].lower()}, by `theta`:",
        "",
    ]
    lines += frontier._table(
        ["Forecast"] + [f"{theta:g}" for theta in thetas],
        [
            [label_of(m)]
            + _across(
                _where(runs, method=m, arm=arm), thetas, lambda r: f"{100 * r['binding_days']:.0f}%"
            )
            for m in methods
        ],
    )
    week = _where(tables["weekdays"], limit=settings["limit"])
    days = [day for day in range(7) if (week["weekday"] == day).any()]
    lines += [
        "",
        "By day of the week, what each forecast asks for with no limit, over the base. The "
        "order of a day is first on the shelf after the lead time.",
        "",
    ]
    lines += frontier._table(
        ["Day"] + [label_of(m) for m in methods],
        [
            [WEEKDAYS[day]]
            + [
                f"{row['asked_over_base'].iloc[0]:.2f}" if len(row) else ""
                for row in (_where(week, method=m, arm="no_limit", weekday=day) for m in methods)
            ]
            for day in days
        ],
    )
    for method in methods:
        mine = _where(week, method=method, arm=arm)
        lines += [
            "",
            f"**{label_of(method)}**, share of each day of the week on which the limit binds, "
            f"under {ARM_LABELS[arm].lower()}, by `theta`:",
            "",
        ]
        lines += frontier._table(
            ["Day"] + [f"{theta:g}" for theta in thetas],
            [
                [WEEKDAYS[day]]
                + _across(
                    _where(mine, weekday=day), thetas, lambda r: f"{100 * r['binding_days']:.0f}%"
                )
                for day in days
            ],
        )
    return lines


def _limit_matrix(
    tables: Mapping[str, pd.DataFrame], kind: str, method: str, thetas: Sequence[float]
) -> list[str]:
    """Rules down, limits across: the cost of a run against the same forecast with no limit."""
    frame = _where(tables["differences"], comparison="limit", limit=kind, method=method)
    return frontier._table(
        ["Rule"] + [f"{theta:g}" for theta in thetas],
        [
            [ARM_LABELS[arm]] + _across(_where(frame, arm=arm), thetas, _percent)
            for arm in _arms(frame)
        ],
    )


def _rule_matrix(
    tables: Mapping[str, pd.DataFrame], kind: str, method: str, thetas: Sequence[float]
) -> list[str]:
    """Pairs of rules down, limits across: the cost of the first against the second."""
    frame = _where(tables["differences"], comparison="rule", limit=kind, method=method)
    rows = []
    for arm, other in dict.fromkeys(zip(frame["arm"], frame["against_arm"], strict=True)):
        pair = _where(frame, arm=arm, against_arm=other)
        rows.append(
            [f"{ARM_LABELS[arm]} against {ARM_LABELS[other].lower()}"]
            + _across(pair, thetas, _percent)
        )
    return frontier._table(["Rules"] + [f"{theta:g}" for theta in thetas], rows)


def _cost_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    kind = settings["limit"]
    runs = _where(tables["runs"], limit=kind)
    thetas, methods = _thetas(runs), _methods(runs, settings["reference"])
    free = _where(runs, arm="no_limit").set_index("method")
    lines = ["With no limit:", ""]
    lines += frontier._table(
        ["Forecast", "Cost per day", "Holding", "Lost margin", "Fill rate", "In value", "Supply"],
        [
            [
                label_of(m),
                compare._with_interval(free.loc[m], "cost", ",.1f"),
                f"{free.loc[m, 'holding_cost']:,.1f}",
                f"{free.loc[m, 'stockout_cost']:,.1f}",
                f"{100 * free.loc[m, 'fill_rate']:.1f}%",
                f"{100 * free.loc[m, 'fill_rate_value']:.1f}%",
                f"{free.loc[m, 'days_of_supply']:.2f} days",
            ]
            for m in methods
        ],
    )
    for method in methods:
        lines += ["", f"**{label_of(method)}**, cost against no limit, by `theta`:", ""]
        lines += _limit_matrix(tables, kind, method, thetas)
    return lines


def _rule_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    kind = settings["limit"]
    runs = _where(tables["runs"], limit=kind)
    thetas, methods = _thetas(runs), _methods(runs, settings["reference"])
    lines = []
    for method in methods:
        lines += ["", f"**{label_of(method)}**, cost of one rule against another, by `theta`:", ""]
        lines += _rule_matrix(tables, kind, method, thetas)
        mine = _where(runs, method=method)
        free = _where(mine, arm="no_limit").iloc[0]
        lines += [
            "",
            "Share of demand that is sold, in units and in value. With no limit: "
            f"{100 * free['fill_rate']:.1f}% and {100 * free['fill_rate_value']:.1f}%.",
            "",
        ]
        lines += frontier._table(
            ["Rule"] + [f"{theta:g}" for theta in thetas],
            [
                [ARM_LABELS[arm]]
                + _across(
                    _where(mine, arm=arm),
                    thetas,
                    lambda r: f"{100 * r['fill_rate']:.1f}% / {100 * r['fill_rate_value']:.1f}%",
                )
                for arm in _arms(mine)
            ],
        )
    return lines[1:]


def _forecast_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    kind, reference = settings["limit"], settings["reference"]
    frame = _where(tables["differences"], limit=kind)
    runs = _where(tables["runs"], limit=kind)
    thetas, arms = _thetas(runs), _arms(runs)
    head = [f"{theta:g}" for theta in thetas]
    lines = []
    for method in _methods(runs, reference)[1:]:
        gap = _where(frame, comparison="forecast", method=method)
        free = _where(gap, arm="no_limit")
        lines += [
            "",
            f"**{label_of(method)} against {label_of(reference)}**, cost under the same rule "
            "and limit:",
            "",
        ]
        lines += frontier._table(
            ["Rule", "No limit", *head],
            [
                [ARM_LABELS[arm], _percent(free.iloc[0]) if len(free) else ""]
                + _across(_where(gap, arm=arm), thetas, _percent)
                for arm in arms
            ],
        )
        change = _where(frame, comparison="forecast_change", method=method)
        lines += [
            "",
            "The same difference less the difference with no limit, in points. Above zero: "
            "the better forecast is worth less under the limit.",
            "",
        ]
        lines += frontier._table(
            ["Rule", *head],
            [[ARM_LABELS[arm]] + _across(_where(change, arm=arm), thetas, _points) for arm in arms],
        )
    corner = _where(frame, comparison="corner")
    corner = corner[corner["arm"] != "no_limit"]
    pairs = list(dict.fromkeys(zip(corner["method"], corner["arm"], strict=True)))
    if pairs:
        lines += [
            "",
            f"**Forecast and rule against {label_of(reference)} with pro rata**, cost at the "
            "same limit:",
            "",
        ]
        lines += frontier._table(
            ["Forecast", "Rule", *head],
            [
                [label_of(method), ARM_LABELS[arm]]
                + _across(_where(corner, method=method, arm=arm), thetas, _percent)
                for method, arm in pairs
            ],
        )
    return lines[1:]


def _segment_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    kind, theta, against = settings["limit"], settings["segment_theta"], "common_level"
    segments = tables["segments"]
    if not len(segments):
        return ["No grouping of the items was kept with the runs."]
    segments = _where(segments, limit=kind)
    arms = _arms(segments)
    others = [arm for arm in arms if arm != against] if against in arms else []
    lines = []
    for grouping in dict.fromkeys(segments["grouping"]):
        for method in _methods(segments, settings["reference"]):
            mine = _where(segments, grouping=grouping, method=method)
            head = ["Group", "Items", "Share of units", "Fill rate, no limit"]
            head += [f"{ARM_LABELS[arm]}" for arm in arms]
            head += [f"{ARM_LABELS[arm]} against {ARM_LABELS[against].lower()}" for arm in others]
            rows = []
            for name in dict.fromkeys(mine["segment"]):
                group = _where(mine, segment=name)
                free = _where(group, arm="no_limit").iloc[0]
                at = _where(group, theta=theta)
                cells = [
                    name,
                    f"{int(free['n_items']):,}",
                    f"{100 * free['demand_share']:.0f}%",
                    f"{100 * free['fill_rate']:.1f}%",
                ]
                for arm in arms:
                    row = _where(at, arm=arm)
                    cells.append(_points(row.iloc[0], "drop") if len(row) else "")
                for arm in others:
                    row = _where(at, arm=arm)
                    cells.append(_points(row.iloc[0], "vs_arm") if len(row) else "")
                rows.append(cells)
            lines += ["", f"**{label_of(method)}, by {grouping}**:", ""]
            lines += frontier._table(head, rows)
    return lines[1:]


def _control_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    kind = settings["control"]
    runs = _where(tables["runs"], limit=kind)
    thetas, methods = _thetas(runs), _methods(runs, settings["reference"])
    lines = []
    both = [arm for arm in ("common_level", "marginal") if arm in set(runs["arm"])]
    if len(both) == 2:
        first, second = (
            _where(runs, arm=arm).sort_values(["method", "theta"])[list(METRICS)].to_numpy()
            for arm in both
        )
        same = first.shape == second.shape and np.array_equal(first, second)
        lines += [
            "Marginal analysis and the common level give "
            + ("the same runs, to the last digit." if same else "different runs."),
        ]
    for method in methods:
        lines += ["", f"**{label_of(method)}**, cost against no limit, by `theta`:", ""]
        lines += _limit_matrix(tables, kind, method, thetas)
        lines += ["", "Cost of one rule against another:", ""]
        lines += _rule_matrix(tables, kind, method, thetas)
    return lines


def _program_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    program = settings.get("program") or {}
    kind = program.get("limit", settings["limit"])
    runs = _where(tables["runs"], limit=kind)
    gaps = _where(tables["differences"], limit=kind)
    planned = _where(runs, arm="program")
    if not len(planned):
        return ["No runs of the program are kept for this part."]
    main = settings["main_arm"]
    methods = [m for m in _methods(runs, settings["reference"]) if m in set(planned["method"])]
    thetas = _thetas(planned)
    head = [f"{theta:g}" for theta in thetas]

    def cost(row: pd.Series) -> str:
        return compare._with_interval(row, "cost", ",.1f")

    lines = []
    free = planned[~np.isfinite(planned["theta"])].set_index("method")
    rule = _where(runs, arm="no_limit").set_index("method")
    if len(free):
        against = gaps[
            (gaps["comparison"] == "limit")
            & (gaps["arm"] == "program")
            & ~np.isfinite(gaps["theta"])
        ].set_index("method")
        lines += [
            "With no limit. The rule orders every item up to its level. The program is given "
            "no level: it weighs holding against lost margin over its scenarios.",
            "",
        ]
        lines += frontier._table(
            ["Forecast", "", "Cost per day", "Against the rule", "Fill rate", "Supply"],
            [
                row
                for m in methods
                if m in free.index
                for row in (
                    [
                        label_of(m),
                        "Rule",
                        cost(rule.loc[m]),
                        "",
                        f"{100 * rule.loc[m, 'fill_rate']:.1f}%",
                        f"{rule.loc[m, 'days_of_supply']:.2f} days",
                    ],
                    [
                        "",
                        "Program",
                        cost(free.loc[m]),
                        _percent(against.loc[m]),
                        f"{100 * free.loc[m, 'fill_rate']:.1f}%",
                        f"{free.loc[m, 'days_of_supply']:.2f} days",
                    ],
                )
            ],
        )
    for method in methods:
        mine = _where(gaps, method=method, arm="program")
        rows = [
            [f"Against {ARM_LABELS[other].lower()}"]
            + _across(_where(mine, comparison="rule", against_arm=other), thetas, _percent)
            for other in [main] + [arm for arm in _arms(runs) if arm != main]
        ]
        rows.append(
            ["Against the rule with no limit"]
            + _across(_where(mine, comparison="limit"), thetas, _percent)
        )
        lines += ["", f"**{label_of(method)}**, cost of the program, by `theta`:", ""]
        lines += frontier._table(["The program", *head], rows)
        both = [(main, _where(runs, method=method, arm=main))]
        both.append(("program", _where(planned, method=method)))
        lines += [
            "",
            "Share of demand sold in units and in value, and share of the limit used:",
            "",
        ]
        lines += frontier._table(
            ["", *head],
            [
                [ARM_LABELS[arm]]
                + _across(
                    frame,
                    thetas,
                    lambda r: (
                        f"{100 * r['fill_rate']:.1f}% / {100 * r['fill_rate_value']:.1f}% / "
                        f"{100 * r['capacity_used']:.0f}%"
                    ),
                )
                for arm, frame in both
            ],
        )
    bound = _where(runs, arm="foresight")
    if len(bound):
        lines += [
            "",
            "Perfect foresight: the same program, given the demand that was recorded and solved "
            "once for the whole period. No policy can cost less. It knows the demand of every "
            "day, so the distance to it is the cost of not knowing demand together with the "
            "cost of a poor plan, and it bounds the second only loosely. Its orders are "
            "replayed in whole units. Cost per day, and the cost of the program and of "
            f"{ARM_LABELS[main].lower()} over it:",
            "",
        ]
        rows = []
        for method in methods:
            mine = _where(bound, method=method)
            if not len(mine):
                continue
            rows.append([label_of(method), "Perfect foresight", *_across(mine, thetas, cost)])
            for arm in (main, "program"):
                pair = _where(
                    gaps, comparison="rule", method=method, arm="foresight", against_arm=arm
                )
                rows.append(
                    [
                        "",
                        f"{ARM_LABELS[arm]}, times the bound",
                        *_across(pair, thetas, lambda r: f"{1 / (1 + r['value'] / 100):.1f}"),
                    ]
                )
        lines += frontier._table(["Forecast", "", *head], rows)
    days = tables["weekdays"]
    theta = settings["segment_theta"]
    if len(days) and theta in thetas:
        days = _where(days, limit=kind, theta=theta)
        lines += [
            "",
            f"What is ordered by day of the week at `theta` = {theta:g}, over the base of the "
            f"limit: {ARM_LABELS[main].lower()}, then the program.",
            "",
        ]
        rows = []
        for method in methods:
            cells = []
            for day in range(7):
                pair = [
                    _where(days, method=method, arm=arm, weekday=day) for arm in (main, "program")
                ]
                cells.append(
                    " / ".join(f"{f['used_over_base'].iloc[0]:.2f}" if len(f) else "" for f in pair)
                )
            rows.append([label_of(method), *cells])
        lines += frontier._table(["Forecast", *WEEKDAYS], rows)
    return lines


def interval_check(differences: pd.DataFrame) -> pd.DataFrame:
    """How the two sets of intervals of :func:`differences` agree, per kind of comparison.

    Columns: ``comparisons``, how many of them have an interval clear of zero under both
    sets (``both``), under items and weeks only (``two_way_only``), under weeks alone only
    (``weeks_only``) and under neither, and ``width_ratio``: the median width of the interval
    from weeks alone over that from items and weeks.
    """
    rows = []
    for kind, frame in differences.groupby("comparison", sort=False):
        two_way = (frame["value_lower"] > 0) | (frame["value_upper"] < 0)
        weeks = (frame["weeks_lower"] > 0) | (frame["weeks_upper"] < 0)
        width = frame["value_upper"] - frame["value_lower"]
        ratio = (frame["weeks_upper"] - frame["weeks_lower"])[width > 0] / width[width > 0]
        rows.append(
            {
                "comparison": kind,
                "comparisons": len(frame),
                "both": int((two_way & weeks).sum()),
                "two_way_only": int((two_way & ~weeks).sum()),
                "weeks_only": int((~two_way & weeks).sum()),
                "neither": int((~two_way & ~weeks).sum()),
                "width_ratio": float(ratio.median()) if len(ratio) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _weeks_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping) -> list[str]:
    frame = _where(tables["differences"], limit=settings["limit"])
    check = interval_check(frame)
    lines = frontier._table(
        [
            "Comparison",
            "Number",
            "Clear of zero in both",
            "Items and weeks only",
            "Weeks only",
            "Neither",
            "Width, weeks alone over items and weeks",
        ],
        [
            [
                COMPARISONS.get(row["comparison"], row["comparison"]),
                f"{row['comparisons']}",
                f"{row['both']}",
                f"{row['two_way_only']}",
                f"{row['weeks_only']}",
                f"{row['neither']}",
                f"{row['width_ratio']:.2f}" if np.isfinite(row["width_ratio"]) else "",
            ]
            for _, row in check.iterrows()
        ],
    )
    rule = _where(frame, comparison="rule", arm="marginal", against_arm="common_level")
    if len(rule):
        thetas = _thetas(rule)
        weeks = rule.drop(columns=["value_lower", "value_upper"]).rename(
            columns={"weeks_lower": "value_lower", "weeks_upper": "value_upper"}
        )
        lines += [
            "",
            "Marginal analysis against the common level with both intervals, by `theta`:",
            "",
        ]
        rows = []
        for method in _methods(rule, settings["reference"]):
            rows.append(
                [label_of(method), "items and weeks"]
                + _across(_where(rule, method=method), thetas, _percent)
            )
            rows.append(
                [label_of(method), "weeks alone"]
                + _across(_where(weeks, method=method), thetas, _percent)
            )
        lines += frontier._table(
            ["Forecast", "Interval"] + [f"{theta:g}" for theta in thetas], rows
        )
    return lines


def _rules_only(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The tables of a part without the runs whose orders were planned by a program."""
    out = {}
    for name, frame in tables.items():
        keep = np.ones(len(frame), dtype=bool)
        for column in ("arm", "against_arm"):
            if column in frame:
                keep &= ~frame[column].isin(PLANNED_ARMS).to_numpy()
        out[name] = frame[keep]
    return out


def write_report(
    path: str | Path,
    results: Mapping[str, Mapping[str, pd.DataFrame]],
    settings: Mapping,
    figures: Mapping[str, str] | None = None,
) -> None:
    """Write the report on ordering under a shared limit as Markdown.

    Args:
        path: Where to write it.
        results: Part (``"validation"``, ``"test"``) -> the tables of :func:`analyse`.
        settings: ``reference``, ``target``, ``bases`` (kind of limit -> base), ``limit``
            (the kind the sections are about), ``control`` (the other kind, or None),
            ``main_arm``, ``segment_theta``, ``costs`` (``holding_rate`` and
            ``stockout_margin``), ``protection`` (days), ``periods`` (part -> dates),
            ``n_boot``, ``confidence``, ``block_days`` and ``left_out`` (notes on parts
            that are not in the report). With ``program``, the settings the program runs
            were planned under (``limit``, ``thetas``, ``look_ahead``, ``scenarios``,
            ``ranks``, ``foresight``), the report has a section on them, and
            ``program_seconds`` gives the time of one plan by part.
        figures: Name (``cost``, ``levers``) -> path of the figure relative to the report.
    """
    figures = dict(figures or {})
    reference, kind = settings["reference"], settings["limit"]
    costs = settings["costs"]
    ratio = costs["stockout_margin"] / costs["holding_rate"]
    percent = f"{100 * settings['confidence']:g}%"
    parts = [part for part in frontier.PARTS if part in results]
    bases = settings["bases"]
    base_text = " and ".join(
        f"{base:,.1f} in {'units' if name == 'units' else 'value at the prices known before'}"
        for name, base in bases.items()
    )
    bullets = [
        f"With nothing to hold it back, every item is ordered up to the {settings['target']:.4f} "
        "quantile of its demand over the protection interval: `ratio / (ratio + protection "
        f"interval)`, with a lost unit at {ratio:g} days of holding and an interval of "
        f"{settings['protection']} days.",
        f"**The limit** caps what is ordered on one day, summed over the items, in {kind}. M5 "
        "records no capacity, so the limit is a scenario setting: `theta` times the **base**, "
        f"which is what {label_of(reference)} orders on an average day of the validation part "
        f"with no limit ({base_text}). Every forecast and both parts get the same numbers.",
        "**Three rules** cut the orders of a day that asks for more than the limit. **Pro rata** "
        "takes the same fraction of every order. **Common level** takes the units in rising "
        "order of the service level at which each is first wanted, so every item ends at one "
        "level. **Marginal analysis** takes them in falling order of the expected gain per unit "
        "of the limit, `lost cost * (1 - level / target)`.",
        "**Cost** is holding plus lost margin per day, summed over the items. The **fill rate** "
        "is the share of units asked for that were sold; **in value** each unit counts with "
        "its price.",
        f"Intervals are {percent}, from {settings['n_boot']:,} replicates that draw items and "
        f"{settings['block_days']}-day blocks with replacement. Every difference is paired: both "
        "sides are scored on the same replicates. A difference in *italics* has an interval "
        "that includes zero, so the two are not ranked.",
        "Under a shared limit the items are not separate: another draw of items would have met "
        "another limit. Section 7 sets the intervals next to those from the blocks of days "
        "alone.",
        "Rules, limits and forecasts are chosen on the validation part. Only the test period "
        "is a result.",
    ]
    lines = [
        "# Ordering under a shared limit",
        "",
        *_wrap(
            "Written by `invopt constrained` from the runs it keeps for each part. A run replays "
            "a stored forecast through the simulator; no model is fitted here. Do not edit by "
            "hand."
        ),
        "",
        "## How to read it",
        "",
    ]
    for bullet in bullets:
        lines += _wrap(bullet, bullet=True)
    lines.append("")
    lines += [f"- **{frontier.PARTS[part]}**: {settings['periods'][part]}" for part in parts]
    for note in settings.get("left_out", []):
        lines += _wrap(note, bullet=True)

    def section(
        title: str, intro: str, body, figure: str | None = None, planned: bool = False
    ) -> None:
        lines.extend(["", f"## {title}", "", *_wrap(intro)])
        if figure in figures:
            lines.extend(["", f"![{title}]({figures[figure]})"])
        for part in parts:
            tables = results[part] if planned else _rules_only(results[part])
            lines.extend(["", f"### {frontier.PARTS[part]}", "", *body(tables, settings)])

    section(
        "1. When the limit binds",
        "How often a day asks for more than the limit, and on which days of the week. A limit "
        "that binds on the same days every week can be met by ordering earlier, which no rule "
        "here does.",
        _binding_lines,
    )
    section(
        "2. What the limit costs",
        "Each run against the same forecast with no limit. While the limit covers an average "
        "day (`theta` of 1 or more), a policy that orders earlier could in the best case order "
        "everything the forecast asks for, some of it too early. So this cost is roughly the "
        "most that planning ahead could win back.",
        _cost_lines,
        "cost",
    )
    section(
        "3. The rules against each other",
        "The same forecast and the same limit, one rule against another.",
        _rule_lines,
    )
    section(
        "4. The forecast and the rule",
        "Is a better forecast worth more or less once the items share a limit, and how does it "
        "compare with a better rule?",
        _forecast_lines,
        "levers",
    )
    section(
        "5. Which items go short",
        f"The fill rate inside groups of items at `theta` = {settings['segment_theta']:g}. The "
        "column of a rule is the change against the same forecast with no limit, in points of "
        "the fill rate. Demand patterns are as known before the part. Price groups are thirds "
        "of the items by the price known before it. Each group is resampled by itself.",
        _segment_lines,
    )
    if settings.get("control"):
        section(
            f"6. The control: a limit in {settings['control']}",
            "With a limit in value, a unit takes its price from the limit and its lost margin "
            "is a fixed share of that price. So the expected gain per unit of the limit depends "
            "on the level alone, and marginal analysis must order as the common level does.",
            _control_lines,
        )
    section(
        "7. Intervals from weeks alone",
        f"Every comparison of sections 2 to 4 with two {percent} intervals: one from items and "
        "blocks of days, one from blocks of days alone with every item kept once.",
        _weeks_lines,
    )
    program = settings.get("program")
    if program:
        days = settings["protection"] + int(program["look_ahead"])
        ranks = (
            "Which of them belong to one scenario follows the ranks of the item's own past "
            "weeks, so the days of a scenario hang together as its demand did"
            if program["ranks"] == "history"
            else "A scenario takes the same level at every horizon"
        )
        seconds = [
            f"{value:.1f} seconds on the {frontier.PARTS[part].lower()}"
            for part, value in (settings.get("program_seconds") or {}).items()
            if part in parts and value is not None
        ]
        took = f" One plan took {' and '.join(seconds)} on average." if seconds else ""
        section(
            "8. A program over several days",
            "The rules look at one day. A day that asks for more than the limit is cut, even "
            "when the day before had room. The program plans ahead: each day it sets the orders "
            f"of that day and of the days after it, for the next {days} days of demand, so that "
            f"the expected cost over {program['scenarios']} scenarios is lowest and no day "
            "orders more than the limit. The orders of the first day are placed, in whole "
            "units, and the next day it plans again. The scenarios come from the forecast of "
            f"the same method for the demand of the next 1, 2, ... {days} days: at each horizon "
            f"the scenarios take the quantiles at {program['scenarios']} evenly spaced levels. "
            f"{ranks}. The program is run with a limit in {program['limit']}.{took}",
            _program_lines,
            planned=True,
        )
    # Captions of the sections are written as one line each: wrap the long ones.
    kept = ("|", "!", "#", "- ", "  ")
    text = []
    for line in lines:
        text += _wrap(line) if len(line) > 99 and not line.startswith(kept) else [line]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


# Figures
# ----------------------------------------------------------------------------------------

ARM_COLOURS = dict(zip([*ARMS[1:], "program"], frontier.LINE_COLOURS, strict=False))


def plot_by_limit(
    frame: pd.DataFrame,
    path: str | Path,
    methods: Sequence[str],
    title: str,
    ylabel: str,
    xlabel: str,
    free: pd.DataFrame | None = None,
    zero_labels: Mapping[str, str] | None = None,
    tick_notes: Mapping[str, Mapping[float, str]] | None = None,
    zero_at_left: bool = False,
    arms: Sequence[str] | None = None,
) -> None:
    """Small multiples: one panel per forecast, one line per rule, limits from loose to tight.

    A dot is the estimate and the line through it the interval of the paired difference.

    Args:
        frame: Rows of :func:`differences` of one kind and one kind of limit: ``theta``,
            ``method``, ``arm`` and ``value`` with ``value_lower`` and ``value_upper``.
        path: Where to save the PNG.
        methods: The forecasts, one panel each, left to right.
        title: The figure title.
        ylabel: What the vertical axis measures.
        xlabel: What the horizontal axis measures. It is wrapped under each panel.
        free: Rows for the position ``No limit`` at the left, by ``method``. Default: no
            such position.
        zero_labels: Forecast -> what the zero line of its panel stands for.
        tick_notes: Forecast -> limit -> a second line under the tick of that limit.
        zero_at_left: Write the label of the zero line under its left end, not over its
            right end.
        arms: The arms to draw, in this order. Default: the rule arms of ``frame``.
    """
    plt = frontier._pyplot()
    from matplotlib.lines import Line2D

    frame = frame[np.isfinite(frame["theta"]) | (frame["arm"] == "no_limit")]
    thetas = _thetas(frame)
    shift = 0 if free is None else 1
    position = {theta: k + shift for k, theta in enumerate(thetas)}
    arms = _arms(frame) if arms is None else list(arms)
    offsets = np.linspace(-0.16, 0.16, len(arms)) if len(arms) > 1 else np.zeros(1)
    with plt.rc_context(frontier.STYLE):
        fig, axes = plt.subplots(
            1,
            len(methods),
            figsize=(1.2 + 5.6 * len(methods), 5.4),
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for ax, method in zip(axes[0], methods, strict=True):
            ax.yaxis.grid(True)
            ax.axhline(0.0, color=compare.INK_SECONDARY, linewidth=1.0, zorder=1)
            mine = _where(frame, method=method)
            for arm, offset in zip(arms, offsets, strict=True):
                rows = _where(mine, arm=arm).sort_values("theta", ascending=False)
                if not len(rows):
                    continue
                x = np.array([position[theta] for theta in rows["theta"]]) + offset
                colour = ARM_COLOURS[arm]
                ax.plot(x, rows["value"], color=colour, linewidth=2.0, zorder=2)
                ax.vlines(x, rows["value_lower"], rows["value_upper"], color=colour, linewidth=2.0)
                ax.scatter(
                    x, rows["value"], s=40, color=colour, edgecolors="white", linewidths=1, zorder=3
                )
            at_free = _where(free, method=method) if free is not None else []
            if len(at_free):
                row = at_free.iloc[0]
                ax.vlines(0, row["value_lower"], row["value_upper"], color=compare.INK, linewidth=2)
                ax.scatter(
                    0,
                    row["value"],
                    s=40,
                    color=compare.INK,
                    edgecolors="white",
                    linewidths=1,
                    zorder=3,
                )
            notes = (tick_notes or {}).get(method, {})
            ticks = [
                f"{theta:g}" + (f"\n{notes[theta]}" if theta in notes else "") for theta in thetas
            ]
            ax.set_xticks(np.arange(len(thetas) + shift), (["No limit"] if shift else []) + ticks)
            ax.set_xlim(-0.5, len(thetas) + shift - 0.5)
            ax.set_title(label_of(method), loc="left", fontsize=10.5, fontweight="semibold")
            ax.yaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
            zero = (zero_labels or {}).get(method)
            if zero:
                ax.annotate(
                    zero,
                    xy=(0.0 if zero_at_left else 1.0, 0.0),
                    xycoords=("axes fraction", "data"),
                    xytext=(4, -4) if zero_at_left else (-2, 3),
                    textcoords="offset points",
                    ha="left" if zero_at_left else "right",
                    va="top" if zero_at_left else "bottom",
                    fontsize=8.5,
                    color=compare.INK_SECONDARY,
                )
            ax.set_xlabel("\n".join(textwrap.wrap(xlabel, 88)))
        axes[0, 0].set_ylabel(ylabel)
        handles = [
            Line2D([], [], color=ARM_COLOURS[arm], marker="o", markersize=6, linewidth=2)
            for arm in arms
        ]
        labels = [ARM_LABELS[arm] for arm in arms]
        if free is not None and len(free):
            handles.append(Line2D([], [], color=compare.INK, marker="o", markersize=6, linewidth=2))
            labels.append("No limit: every rule orders the same")
        fig.legend(handles, labels, loc="outside lower left", ncols=len(handles))
        fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
        frontier._save(fig, path)
        plt.close(fig)


def plot_report(
    tables: Mapping[str, pd.DataFrame],
    folder: str | Path,
    settings: Mapping,
    part: str,
) -> dict[str, Path]:
    """Draw the two figures of the report for one part and return their paths by name.

    ``cost``: what the limit costs each forecast under each rule, and under the program
    over scenarios when its runs are in the tables. ``levers``: every forecast and rule
    against the reference with pro rata, with the position ``No limit`` at the left.
    """
    folder = Path(folder)
    kind, reference = settings["limit"], settings["reference"]
    period = settings["periods"][part].rstrip(".")
    percent = f"{100 * settings['confidence']:g}%"
    where = f"{frontier.PARTS[part].lower()} {period}"
    frame = _where(tables["differences"], limit=kind)
    runs = _where(tables["runs"], limit=kind)
    methods = _methods(runs, reference)
    arm = settings["main_arm"]
    notes = {
        method: {
            float(row["theta"]): f"binds {100 * row['binding_days']:.0f}%"
            for _, row in _where(runs, method=method, arm=arm).iterrows()
        }
        for method in methods
    }
    xlabel = (
        f"Limit on a day's orders in {kind}, as a multiple of what {label_of(reference)} "
        "orders on an average day with no limit"
    )
    paths = {"cost": folder / "constrained.png", "levers": folder / "constrained_levers.png"}
    plot_by_limit(
        _where(frame, comparison="limit"),
        paths["cost"],
        methods,
        f"What a shared limit costs, {where}\n"
        f"Cost per day against the same forecast with no limit; lines are {percent} intervals "
        "of the paired difference",
        "Cost against no limit; lower is better",
        xlabel + f". Under each limit: the share of days on which it binds, under "
        f"{ARM_LABELS[arm].lower()}",
        zero_labels={method: "no limit" for method in methods},
        tick_notes=notes,
        arms=_arms(frame) + [name for name in ("program",) if name in set(frame["arm"])],
    )
    corner = _where(frame, comparison="corner")
    plot_by_limit(
        corner[corner["arm"] != "no_limit"],
        paths["levers"],
        methods,
        f"A better forecast and a better rule under a shared limit, {where}\n"
        f"Cost per day against {label_of(reference)} with pro rata at the same limit; lines "
        f"are {percent} intervals of the paired difference",
        "Cost against the reference with pro rata; lower is better",
        xlabel,
        free=_where(corner, arm="no_limit"),
        zero_labels={method: f"{label_of(reference)} with pro rata" for method in methods},
        zero_at_left=True,
    )
    return paths
