"""Demand censored by the policy's own stockouts: the closed loop, scored and compared.

``invopt backtest`` shows every forecaster the true demand of earlier days. A retailer has
the sales, and demand above the stock of a day is not among them. Here each forecaster
runs through the period in a closed loop (``invopt.policy.closed_loop``): the forecast
for a day is made on that day from what its own orders let the store sell before. Each
arm of ``invopt.forecast.censored`` reads that record in its own way, and the ``oracle``
arm, which is shown the demand, is the backtest.

A run is one method, arm and service level. Its totals are kept by week and item in the
layout of the backtest (``invopt.backtest.CellSums``), under the name ``<method>+<arm>``,
so the replicates of ``invopt compare`` serve unchanged and every comparison is paired:

* an arm against the oracle of the same method: what censoring costs;
* a correcting arm against the naive one: how much of that cost it wins back;
* one method against another under the same arm: whether the ranking holds.

A machine learning method is run too (``ml_methods`` of :func:`run_grid`): fitted once, on
the days before the period, and under the arms that leave every row of the record on its
own day. It is compared under those arms only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import bootstrap, compare, frontier
from invopt.backtest import CellSums, Fold, block_sums, unit_price, window_totals
from invopt.forecast import (
    FACTORIES,
    ML_FITTED_ONCE,
    ML_METHODS,
    History,
    build_fitted_once,
    build_forecaster,
)
from invopt.forecast.censored import ARMS, FLOORED, IMPUTING, IN_PLACE, SHOWN, reading
from invopt.policy.base_stock import levels_from_quantiles, protection_interval
from invopt.policy.closed_loop import closed_loop

SEP = "+"
ORACLE, NAIVE, FLOOR, ORACLE_FLOOR = "oracle", "naive", "floor", "oracle_floor"
# Totals kept per run next to those of the backtest, each of shape (levels, blocks, items):
# days that ended with an empty shelf, days with nothing to sell, and the order-up-to level.
EXTRA_SUMS = ("sold_out_days", "empty_days", "level")
ARM_LABELS = {
    "oracle": "shown demand",
    "naive": "sales as demand",
    "skip": "days sold out left out",
    "skip_empty": "days with nothing to sell left out",
    "floor": "sales as demand, at least one unit",
    "impute": "sold-out days imputed",
    "moments": "sold-out days imputed, with their spread",
    "impute_floor": "sold-out days imputed, at least one unit",
    "moments_floor": "sold-out days imputed, with their spread, at least one unit",
    "oracle_floor": "shown demand, at least one unit",
}
ARM_NOTES = {
    "oracle": "The forecaster reads the true demand of earlier days. This is the backtest.",
    "naive": "The forecaster reads what was sold and takes it as demand.",
    "skip": "Every day that ended with an empty shelf is left out of the record.",
    "skip_empty": "Only days with no sale and an empty shelf are left out of the record.",
    "floor": (
        "Sales are taken as demand, and an item that has sold before keeps an order-up-to "
        "level of at least one unit."
    ),
    "impute": (
        "A day that sold out after some sales enters the record with the demand to expect "
        "given that it was at least the sales, under the method's own negative binomial. A "
        "day with nothing to sell is left out."
    ),
    "moments": (
        "As the arm before, and the variance of that demand is added to the squared errors "
        "behind the method's spread: one step a day of the likelihood in which a sold-out "
        'day counts as "at least the sales".'
    ),
    "impute_floor": "Sold-out days imputed, and a level of at least one unit.",
    "moments_floor": "Sold-out days imputed with their spread, and a level of at least one unit.",
    "oracle_floor": (
        "The forecaster reads the true demand, and the level is at least one unit. It shows "
        "what the floor does by itself."
    ),
}


def run_name(method: str, arm: str) -> str:
    """The name of a method read by an arm, as kept in the totals."""
    return f"{method}{SEP}{arm}"


def split_name(name: str) -> tuple[str, str]:
    """The method and the arm of a name from :func:`run_name`."""
    method, _, arm = name.rpartition(SEP)
    return method, arm


@dataclass(frozen=True)
class World:
    """What every run of a grid shares.

    Attributes:
        history: The data to the end of the period.
        fold: The period.
        forecast_cfg: The ``forecast`` section of the config.
        lead_time: Days between placing and receiving an order.
        review_period: Days between ordering decisions.
        warmup_days: Days at the start left out of the decision metrics.
        block_days: Days per block of the totals.
    """

    history: History
    fold: Fold
    forecast_cfg: Mapping
    lead_time: int
    review_period: int = 1
    warmup_days: int = 0
    block_days: int = 7

    @property
    def horizon(self) -> int:
        return protection_interval(self.lead_time, self.review_period)


def _masks(world: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The realised window totals, the windows that are scored and the days measured."""
    fold = world.fold
    actual = window_totals(world.history.demand, fold, world.horizon)
    review = (np.arange(fold.n_days) % world.review_period == 0)[:, None]
    scored = np.isfinite(actual) & review
    measured = np.broadcast_to((np.arange(fold.n_days) >= world.warmup_days)[:, None], scored.shape)
    return actual, scored, measured


def shared_sums(world: World) -> dict[str, np.ndarray]:
    """The totals that are the same for every run: those of ``invopt.backtest.CellSums``."""
    _, scored, measured = _masks(world)
    demand = world.history.demand[world.fold.test_start : world.fold.test_end]
    days = world.block_days
    return {
        "scored": block_sums(scored.astype(float), days),
        "measured": block_sums(measured.astype(float), days),
        "demand": block_sums(demand, days, measured),
    }


def one_run(job: tuple[str, str, float], world: World | None = None) -> dict[str, np.ndarray]:
    """One method, arm and service level through the closed loop: totals by block and item.

    Returns the totals of ``bootstrap.METHOD_SUMS`` and of ``EXTRA_SUMS``, each of shape
    (blocks, items). Forecasts are scored against the true demand, whatever the arm read.
    """
    world = _WORLD if world is None else world
    if world is None:
        raise ValueError("No world was given.")
    method, arm, tau = job
    fold = world.fold
    # A machine learning method keeps the fit of its first call, which is the first day.
    build = build_fitted_once if method in ML_METHODS else build_forecaster
    forecaster = reading(build(method, world.forecast_cfg), arm)
    result, quantiles = closed_loop(
        world.history,
        fold.test_start,
        forecaster,
        tau,
        lead_time=world.lead_time,
        review_period=world.review_period,
        shown=SHOWN[arm],
    )
    actual, scored, measured = _masks(world)
    price = unit_price(world.history.prices[fold.test_start : fold.test_end])
    gap = actual - quantiles
    empty = result.on_hand_end <= 0
    # A level is held until the next review day.
    levels = pd.DataFrame(levels_from_quantiles(np.nan_to_num(quantiles, nan=-1.0)))
    levels = levels.where(np.isfinite(quantiles)).ffill().to_numpy()
    days = world.block_days
    return {
        "pinball": block_sums(np.maximum(tau * gap, (tau - 1.0) * gap), days, scored),
        "covered": block_sums((gap <= 0).astype(float), days, scored),
        "holding_value": block_sums(result.on_hand_end * price, days, measured),
        "lost_value": block_sums(result.lost_sales * price, days, measured),
        "sales": block_sums(result.sales, days, measured),
        "on_hand": block_sums(result.on_hand_end, days, measured),
        "stockout_days": block_sums((result.lost_sales > 0).astype(float), days, measured),
        "sold_out_days": block_sums(empty.astype(float), days, measured),
        "empty_days": block_sums((empty & (result.sales <= 0)).astype(float), days, measured),
        "level": block_sums(levels, days, measured),
    }


# The world of a worker process, set once when the process starts.
_WORLD: World | None = None


def _set_world(world: World) -> None:
    global _WORLD
    _WORLD = world


def run_grid(
    world: World,
    methods: Sequence[str],
    arms: Sequence[str],
    taus: Sequence[float],
    workers: int = 1,
    echo: Callable[[str], None] | None = None,
    ml_methods: Sequence[str] = (),
    ml_arms: Sequence[str] | None = None,
) -> CellSums:
    """Every method under every arm at every service level, each in a closed loop.

    Args:
        world: The data, the period and the settings of the simulation.
        methods: Forecasters of ``invopt.forecast.FACTORIES`` that read past demand only
            (``invopt.forecast.censored.without_days``): no machine learning method.
        arms: Names from ``invopt.forecast.censored.ARMS``. ``oracle`` must be among them:
            every comparison is against it.
        taus: The service levels, rising.
        workers: Runs side by side, each in a process of its own.
        echo: Called with a line of text per finished method and arm.
        ml_methods: Machine learning methods of ``invopt.forecast.ML_FITTED_ONCE``. Each
            is fitted once per run, at the first day of the period, on the days before
            it, and forecasts every later day from the features of the record.
        ml_arms: The arms of ``ml_methods``, from ``invopt.forecast.censored.IN_PLACE``
            and with ``oracle``: the features read the calendar and the price by date,
            so no arm that moves the rows of an item. Default: all of ``IN_PLACE``.

    Returns:
        Totals by block and item, one entry per method and arm named by :func:`run_name`.
        The methods come first, then the machine learning methods.
    """
    methods, arms = list(methods), list(arms)
    ml_methods = list(ml_methods)
    ml_arms = list(IN_PLACE if ml_arms is None else ml_arms)
    taus = tuple(float(tau) for tau in taus)
    unknown = [name for name in methods if name not in FACTORIES]
    if unknown:
        raise ValueError(f"{unknown} are not forecasters. Known: {sorted(FACTORIES)}.")
    refitted = [name for name in methods if name in ML_METHODS]
    if refitted:
        raise ValueError(
            f"{refitted} would be fitted again on every day of the period: "
            "list machine learning methods under ml_methods."
        )
    unfit = [name for name in ml_methods if name not in ML_FITTED_ONCE]
    if unfit:
        raise ValueError(f"ml_methods must be names from {ML_FITTED_ONCE}, not {unfit}.")
    if ml_methods and (ORACLE not in ml_arms or set(ml_arms) - set(IN_PLACE)):
        raise ValueError(f"ml_arms must be names from {IN_PLACE} and include {ORACLE!r}.")
    if any(SEP in name for name in methods):
        raise ValueError(f"A method name must not contain {SEP!r}.")
    if not methods or not taus:
        raise ValueError("At least one method and one service level are required.")
    bad = [arm for arm in arms if arm not in ARMS]
    if bad or ORACLE not in arms:
        raise ValueError(f"arms must be names from {ARMS} and include {ORACLE!r}.")
    if any(arm in IMPUTING for arm in arms):
        without = [
            name
            for name in methods
            if not hasattr(build_forecaster(name, world.forecast_cfg), "moments")
        ]
        if without:
            raise ValueError(
                f"{without} carry no mean and spread of their own, which the imputing arms "
                "need: use classical baselines with the negative binomial."
            )
    if world.history.prices is None:
        raise ValueError("The runs are valued at prices: load the data with prices.")
    fold = world.fold
    if not world.horizon <= fold.test_start < fold.test_end == world.history.n_days:
        raise ValueError("The history must end where the period ends.")
    if not 0 <= world.warmup_days < fold.n_days:
        raise ValueError("warmup_days must be shorter than the period.")

    pairs = [(method, arm) for method in methods for arm in arms]
    pairs += [(method, arm) for method in ml_methods for arm in ml_arms]
    jobs = [(method, arm, tau) for method, arm in pairs for tau in taus]
    workers = max(1, min(int(workers), len(jobs)))
    pool = None
    if workers == 1:
        results = (one_run(job, world) for job in jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_set_world, initargs=(world,))
        results = pool.map(one_run, jobs)
    runs: dict[str, dict[str, np.ndarray]] = {}
    shared = shared_sums(world)
    try:
        for method, arm in pairs:
            parts = [next(results) for _ in taus]
            runs[run_name(method, arm)] = {
                key: np.stack([part[key] for part in parts]) for key in parts[0]
            }
            if echo is not None:
                sums = runs[run_name(method, arm)]
                fill = sums["sales"].sum(axis=(1, 2)) / shared["demand"].sum()
                shown = ", ".join(f"{value:.1%}" for value in fill)
                echo(f"  {method}, {arm}: fill rate {shown}")
    finally:
        if pool is not None:
            pool.shutdown()
    return CellSums(taus, world.block_days, shared, runs)


def _interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    if not np.isfinite(samples).any():
        return float("nan"), float("nan")
    lower, upper = bootstrap.percentile_interval(samples, confidence)
    return float(lower), float(upper)


def _against(
    name: str, value: float, base: float, draws: np.ndarray, base_draws: np.ndarray, level: float
) -> dict[str, float]:
    """A paired difference to a base in percent, with its interval."""
    nan = float("nan")
    if not (np.isfinite(value) and np.isfinite(base)) or base == 0:
        return {name: nan, f"{name}_lower": nan, f"{name}_upper": nan}
    relative = 100.0 * (draws / base_draws - 1.0)
    lower, upper = _interval(relative, level)
    return {name: 100.0 * (value / base - 1.0), f"{name}_lower": lower, f"{name}_upper": upper}


def _points(
    name: str, value: float, base: float, draws: np.ndarray, base_draws: np.ndarray, level: float
) -> dict[str, float]:
    """A paired difference to a base in points of a share, with its interval."""
    lower, upper = _interval(100.0 * (draws - base_draws), level)
    return {name: 100.0 * (value - base), f"{name}_lower": lower, f"{name}_upper": upper}


def chosen_levels(cells: CellSums, holding_rate_per_day: float, stockout_margin: float) -> dict:
    """For every run the position of the service level at which it is cheapest."""
    costs = (holding_rate_per_day, stockout_margin)
    return {
        name: int(np.nanargmin(bootstrap.point_metrics(cells.shared, sums, *costs)["total_cost"]))
        for name, sums in cells.methods.items()
    }


def analyse(
    cells: CellSums,
    *,
    holding_rate_per_day: float,
    stockout_margin: float,
    reference: str | None = None,
    fill_rates: Sequence[float] = (0.90, 0.95),
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    chosen: Mapping[str, int] | None = None,
    min_reached: float = 0.9,
    n_parts: int = 4,
) -> dict[str, pd.DataFrame]:
    """Every comparison of a grid of closed-loop runs, with intervals from items and weeks.

    Args:
        cells: From :func:`run_grid`.
        holding_rate_per_day: Holding cost per unit per day as a fraction of price.
        stockout_margin: Cost of one lost unit as a fraction of price.
        reference: The method the others are ranked against under each arm. Default: the
            first one.
        fill_rates: Fill rates at which the stock of the runs is compared.
        n_boot: Replicates; each draws items and blocks of days with replacement.
        seed: Seed of the replicates.
        confidence: Coverage of the intervals.
        chosen: The service level of each run, as a position in the sweep. Default: where
            the run is cheapest in ``cells``. Give the levels of the validation part when
            ``cells`` is the test period.
        min_reached: A run has no value at a fill rate that its sweep contains in fewer
            than this share of the replicates.
        n_parts: The period is cut into this many stretches of whole blocks for ``parts``.

    Returns:
        Five tables. Costs are per day of the period.

        * ``levels``: one row per run and service level, with the difference to the oracle
          of the same method.
        * ``best``: one row per run at its chosen level, with the difference to the oracle
          and, for a correcting arm, the share of the naive arm's loss it wins back.
        * ``matched``: one row per run and fill rate: the stock for that service.
        * ``ranking``: one row per arm, method and measure: the method against the
          reference under the same arm.
        * ``parts``: the fill rate by stretch of the period. Its intervals are from items
          alone, since a stretch is a fixed set of weeks.
    """
    costs = (holding_rate_per_day, stockout_margin)
    replicates = compare.resample(cells, *costs, n_boot=n_boot, seed=seed, confidence=confidence)
    point, draws, taus = replicates.point, replicates.draws, replicates.taus
    names = list(cells.methods)
    methods = list(dict.fromkeys(split_name(name)[0] for name in names))
    reference = methods[0] if reference not in methods else reference
    n_blocks, n_items = cells.shared["measured"].shape
    weights = bootstrap.resample_weights(n_blocks, n_items, n_boot, seed)
    n_days = float(cells.shared["measured"].sum() / n_items)
    measured = cells.shared["measured"].sum()
    measured_draws = bootstrap.weighted_totals(cells.shared["measured"], weights)
    chosen = dict(chosen) if chosen else chosen_levels(cells, *costs)

    def oracle_of(name: str) -> str:
        return run_name(split_name(name)[0], ORACLE)

    def share(name: str, key: str) -> np.ndarray:
        return cells.methods[name][key].sum(axis=(1, 2)) / measured

    level_rows = []
    for name in names:
        method, arm = split_name(name)
        base = oracle_of(name)
        for k, tau in enumerate(taus):
            row: dict[str, object] = {"method": method, "arm": arm, "level": tau}
            for metric in ("fill_rate", "coverage", "pinball_loss", "avg_on_hand"):
                row[metric] = float(point[name][metric][k])
            row["fill_rate_lower"], row["fill_rate_upper"] = _interval(
                draws[name]["fill_rate"][:, k], confidence
            )
            for metric, column in (
                ("total_cost", "cost"),
                ("holding_cost", "holding_cost"),
                ("stockout_cost", "stockout_cost"),
            ):
                row[column] = float(point[name][metric][k]) / n_days
            lower, upper = _interval(draws[name]["total_cost"][:, k], confidence)
            row["cost_lower"], row["cost_upper"] = lower / n_days, upper / n_days
            row["sold_out"] = float(share(name, "sold_out_days")[k])
            row["nothing_to_sell"] = float(share(name, "empty_days")[k])
            row["mean_level"] = float(share(name, "level")[k])
            if arm != ORACLE:
                for metric, column in (("total_cost", "cost"), ("avg_on_hand", "stock")):
                    row.update(
                        _against(
                            f"{column}_vs_oracle",
                            point[name][metric][k],
                            point[base][metric][k],
                            draws[name][metric][:, k],
                            draws[base][metric][:, k],
                            confidence,
                        )
                    )
                row.update(
                    _points(
                        "fill_vs_oracle",
                        point[name]["fill_rate"][k],
                        point[base]["fill_rate"][k],
                        draws[name]["fill_rate"][:, k],
                        draws[base]["fill_rate"][:, k],
                        confidence,
                    )
                )
                sold = bootstrap.weighted_totals(cells.methods[name]["sold_out_days"][k], weights)
                sold_base = bootstrap.weighted_totals(
                    cells.methods[base]["sold_out_days"][k], weights
                )
                row.update(
                    _points(
                        "sold_out_vs_oracle",
                        row["sold_out"],
                        float(share(base, "sold_out_days")[k]),
                        sold / measured_draws,
                        sold_base / measured_draws,
                        confidence,
                    )
                )
            level_rows.append(row)

    def at_level(name: str, metric: str) -> tuple[float, np.ndarray]:
        k = chosen[name]
        return float(point[name][metric][k]), draws[name][metric][:, k]

    best_rows = []
    for name in names:
        method, arm = split_name(name)
        k = chosen[name]
        cost, cost_draws = at_level(name, "total_cost")
        lower, upper = _interval(cost_draws, confidence)
        fill, fill_draws = at_level(name, "fill_rate")
        row = {
            "method": method,
            "arm": arm,
            "level": taus[k],
            "at_edge": k in (0, len(taus) - 1),
            "cost": cost / n_days,
            "cost_lower": lower / n_days,
            "cost_upper": upper / n_days,
            "fill_rate": fill,
            "mean_pinball": float(point[name]["mean_pinball"]),
        }
        row["fill_rate_lower"], row["fill_rate_upper"] = _interval(fill_draws, confidence)
        if arm != ORACLE:
            base_cost, base_draws = at_level(oracle_of(name), "total_cost")
            row.update(
                _against("cost_vs_oracle", cost, base_cost, cost_draws, base_draws, confidence)
            )
            base_fill, base_fill_draws = at_level(oracle_of(name), "fill_rate")
            row.update(
                _points("fill_vs_oracle", fill, base_fill, fill_draws, base_fill_draws, confidence)
            )
            row.update(
                _against(
                    "pinball_vs_oracle",
                    float(point[name]["mean_pinball"]),
                    float(point[oracle_of(name)]["mean_pinball"]),
                    draws[name]["mean_pinball"],
                    draws[oracle_of(name)]["mean_pinball"],
                    confidence,
                )
            )
            with_floor = run_name(method, ORACLE_FLOOR)
            if arm in FLOORED and arm != ORACLE_FLOOR and with_floor in point:
                floor_cost, floor_draws = at_level(with_floor, "total_cost")
                row.update(
                    _against(
                        "cost_vs_oracle_floor",
                        cost,
                        floor_cost,
                        cost_draws,
                        floor_draws,
                        confidence,
                    )
                )
            alone = run_name(method, FLOOR)
            if arm in FLOORED and arm in IMPUTING and alone in point:
                alone_cost, alone_draws = at_level(alone, "total_cost")
                row.update(
                    _against("cost_vs_floor", cost, alone_cost, cost_draws, alone_draws, confidence)
                )
            naive = run_name(method, NAIVE)
            if arm != NAIVE and naive in point:
                naive_cost, naive_draws = at_level(naive, "total_cost")
                row.update(
                    _against("cost_vs_naive", cost, naive_cost, cost_draws, naive_draws, confidence)
                )
                loss = naive_cost - base_cost
                with np.errstate(divide="ignore", invalid="ignore"):
                    won = (naive_draws - cost_draws) / (naive_draws - base_draws)
                row["won_back"] = (naive_cost - cost) / loss if loss != 0 else float("nan")
                row["won_back_lower"], row["won_back_upper"] = _interval(
                    np.where(np.isfinite(won), won, np.nan), confidence
                )
        best_rows.append(row)

    def at_fill(name: str, metric: str, target: float) -> tuple[float, np.ndarray, float]:
        value = float(bootstrap.at_fill_rate(point[name]["fill_rate"], point[name][metric], target))
        sample = bootstrap.at_fill_rate(draws[name]["fill_rate"], draws[name][metric], target)
        reached = float(np.isfinite(sample).mean())
        if not np.isfinite(value) or reached < min_reached:
            return float("nan"), np.full(sample.shape, np.nan), reached
        return value, sample, reached

    matched_rows = []
    for target in fill_rates:
        for name in names:
            method, arm = split_name(name)
            stock, stock_draws, reached = at_fill(name, "holding_cost", target)
            lower, upper = _interval(stock_draws, confidence)
            level = float(
                bootstrap.at_fill_rate(point[name]["fill_rate"], np.asarray(taus), target)
            )
            row = {
                "target": target,
                "method": method,
                "arm": arm,
                "reached": reached,
                "level": level if np.isfinite(stock) else float("nan"),
                "holding_cost": stock / n_days,
                "holding_cost_lower": lower / n_days,
                "holding_cost_upper": upper / n_days,
            }
            if arm != ORACLE:
                base, base_draws, _ = at_fill(oracle_of(name), "holding_cost", target)
                row.update(
                    _against("stock_vs_oracle", stock, base, stock_draws, base_draws, confidence)
                )
            matched_rows.append(row)

    ranking_rows = []
    arms = list(dict.fromkeys(split_name(name)[1] for name in names))
    for arm in arms:
        base = run_name(reference, arm)
        if base not in point:
            continue
        for method in methods:
            name = run_name(method, arm)
            if method == reference or name not in point:
                continue
            measures = {
                "cost at the chosen level": (
                    at_level(name, "total_cost"),
                    at_level(base, "total_cost"),
                ),
                "pinball loss": (
                    (float(point[name]["mean_pinball"]), draws[name]["mean_pinball"]),
                    (float(point[base]["mean_pinball"]), draws[base]["mean_pinball"]),
                ),
            }
            for target in fill_rates:
                measures[f"stock for a {target:.0%} fill rate"] = (
                    at_fill(name, "holding_cost", target)[:2],
                    at_fill(base, "holding_cost", target)[:2],
                )
            for measure, ((value, sample), (other, other_sample)) in measures.items():
                ranking_rows.append(
                    {
                        "arm": arm,
                        "method": method,
                        "reference": reference,
                        "measure": measure,
                        **_against("diff", value, other, sample, other_sample, confidence),
                    }
                )

    part_rows = []
    groups = [group for group in np.array_split(np.arange(n_blocks), n_parts) if group.size]
    for number, group in enumerate(groups, start=1):
        inside = np.zeros(n_blocks)
        inside[group] = 1.0
        part_weights = (np.tile(inside, (n_boot, 1)), weights[1])
        demand = cells.shared["demand"][group].sum()
        demand_draws = bootstrap.weighted_totals(cells.shared["demand"], part_weights)
        for name in names:
            method, arm = split_name(name)
            sales = cells.methods[name]["sales"]
            sales_draws = bootstrap.weighted_totals(sales, part_weights)
            base_sales = cells.methods[oracle_of(name)]["sales"]
            base_draws = bootstrap.weighted_totals(base_sales, part_weights)
            for k, tau in enumerate(taus):
                row = {
                    "part": number,
                    "first_block": int(group[0]) + 1,
                    "last_block": int(group[-1]) + 1,
                    "method": method,
                    "arm": arm,
                    "level": tau,
                    "fill_rate": float(sales[k, group].sum() / demand),
                }
                if arm != ORACLE:
                    row.update(
                        _points(
                            "fill_vs_oracle",
                            row["fill_rate"],
                            float(base_sales[k, group].sum() / demand),
                            sales_draws[:, k] / demand_draws,
                            base_draws[:, k] / demand_draws,
                            confidence,
                        )
                    )
                part_rows.append(row)

    return {
        "levels": pd.DataFrame(level_rows),
        "best": pd.DataFrame(best_rows),
        "matched": pd.DataFrame(matched_rows),
        "ranking": pd.DataFrame(ranking_rows),
        "parts": pd.DataFrame(part_rows),
    }


def _with(row: pd.Series, name: str, fmt: str = "+.1f", unit: str = "%") -> str:
    """A difference with its interval, or a dash."""
    value = row.get(name)
    if value is None or not np.isfinite(value):
        return "-"
    lower, upper = row[f"{name}_lower"], row[f"{name}_upper"]
    return f"{value:{fmt}}{unit} ({lower:{fmt}} to {upper:{fmt}})"


def _apart(row: pd.Series, name: str) -> bool:
    """Whether the interval of a difference is clear of zero."""
    lower, upper = row.get(f"{name}_lower"), row.get(f"{name}_upper")
    return bool(np.isfinite(lower) and np.isfinite(upper) and (lower > 0 or upper < 0))


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return [*lines, ""]


def _part_lines(tables: Mapping[str, pd.DataFrame], settings: Mapping, title: str) -> list[str]:
    levels, best, matched = tables["levels"], tables["best"], tables["matched"]
    ranking, parts = tables["ranking"], tables["parts"]
    methods = list(dict.fromkeys(levels["method"]))
    arms = list(dict.fromkeys(levels["arm"]))
    others = [arm for arm in arms if arm != ORACLE]
    label = settings.get("labels", {})

    def named(method: str) -> str:
        return label.get(method, compare.label_of(method))

    lines = [f"## {title}", ""]
    lines.append(
        f"{settings['first_day']} to {settings['last_day']}, {settings['days']} days, of which "
        f"the first {settings['warmup_days']} are left out of cost and service. Lead time "
        f"{settings['lead_time']} days, review every {settings['review_period']}. Costs are "
        "per day of the period. Intervals are "
        f"{settings['confidence']:.0%}, from {settings['n_boot']:,} replicates of items and "
        "7-day blocks; every difference is paired."
    )
    lines.append("")

    lines += ["### What censoring does at each service level", ""]
    lines.append(
        "Each arm against the oracle of the same method at the same nominal level. A lower "
        "fill rate with less stock is the trace of forecasts pulled down by censored sales."
    )
    lines.append("")
    for method in methods:
        for arm in others:
            rows = levels[(levels["method"] == method) & (levels["arm"] == arm)]
            if rows.empty:
                continue
            base = levels[(levels["method"] == method) & (levels["arm"] == ORACLE)]
            base = base.set_index("level")
            lines += [f"{named(method)}, {ARM_LABELS[arm]}:", ""]
            body = []
            for _, row in rows.iterrows():
                oracle = base.loc[row["level"]]
                body.append(
                    [
                        f"{row['level']:.2f}",
                        f"{oracle['fill_rate']:.1%}",
                        f"{row['fill_rate']:.1%}",
                        _with(row, "fill_vs_oracle", "+.1f", ""),
                        _with(row, "stock_vs_oracle"),
                        _with(row, "cost_vs_oracle"),
                        f"{oracle['sold_out']:.1%}",
                        f"{row['sold_out']:.1%}",
                    ]
                )
            lines += _table(
                [
                    "Level",
                    "Fill rate, oracle",
                    "Fill rate",
                    "Points",
                    "Stock",
                    "Cost",
                    "Days sold out, oracle",
                    "Days sold out",
                ],
                body,
            )

    lines += ["### Each run at its cheapest service level", ""]
    where = settings.get("chosen_on", "this part")
    lines.append(
        f"The level is the one that is cheapest on {where}, so an arm may answer censoring "
        "by asking for a higher level. `Cost against oracle` is what censoring costs once "
        "that is allowed. A level at the edge of the sweep is marked with a star: the "
        "cheapest level may lie outside."
    )
    lines.append("")
    body = []
    for _, row in best.iterrows():
        star = "*" if row["at_edge"] else ""
        body.append(
            [
                named(row["method"]),
                ARM_LABELS[row["arm"]],
                f"{row['level']:.2f}{star}",
                f"{row['fill_rate']:.1%}",
                f"{row['cost']:,.1f} ({row['cost_lower']:,.1f} to {row['cost_upper']:,.1f})",
                _with(row, "cost_vs_oracle"),
                _with(row, "pinball_vs_oracle"),
            ]
        )
    lines += _table(
        [
            "Method",
            "Arm",
            "Level",
            "Fill rate",
            "Cost",
            "Cost against oracle",
            "Pinball loss against oracle",
        ],
        body,
    )

    lines += ["### Stock for the same fill rate", ""]
    lines.append(
        "Each run read where its own sweep reaches the fill rate. A dash: the sweep does "
        "not contain it, in the data or in enough replicates."
    )
    lines.append("")
    targets = list(dict.fromkeys(matched["target"]))
    body = []
    for method in methods:
        for arm in arms:
            of_run = matched[(matched["method"] == method) & (matched["arm"] == arm)]
            if of_run.empty:  # a machine learning method is not run under every arm
                continue
            cells_ = [named(method), ARM_LABELS[arm]]
            for target in targets:
                row = of_run[of_run["target"] == target].iloc[0]
                if not np.isfinite(row["holding_cost"]):
                    cells_ += ["-", "-"]
                    continue
                cells_.append(f"{row['level']:.3f}")
                cells_.append(
                    f"{row['holding_cost']:,.1f}"
                    if arm == ORACLE
                    else _with(row, "stock_vs_oracle")
                )
            body.append(cells_)
    header = ["Method", "Arm"]
    for target in targets:
        header += [f"Level for {target:.0%}", f"Holding cost at {target:.0%}, or against oracle"]
    lines += _table(header, body)

    fixes = [arm for arm in others if arm != NAIVE]
    if fixes and "won_back" in best:
        lines += ["### What a correction wins back", ""]
        lines.append(
            "Each run at its cheapest level. `Won back` is the share of the naive arm's loss "
            "against the oracle that the arm recovers: 100% is the oracle, 0% the naive arm, "
            "and a negative share is worse than doing nothing."
        )
        floors = "cost_vs_oracle_floor" in best
        if floors:
            lines.append(
                "A level of at least one unit changes the run with the demand shown as well. "
                "The last column sets an arm with that floor against the oracle with it: what "
                "censoring still costs once the floor is the rule for both."
            )
        beyond = "cost_vs_floor" in best
        if beyond:
            lines.append(
                "`Against the floor alone` sets an arm that imputes and keeps the floor against "
                "the arm with the floor only: what the estimate adds once no item is at zero."
            )
        lines.append("")
        body = []
        for _, row in best[best["arm"].isin(fixes)].iterrows():
            won = "-"
            if np.isfinite(row.get("won_back", np.nan)):
                won = (
                    f"{row['won_back']:.0%} ({row['won_back_lower']:.0%} to "
                    f"{row['won_back_upper']:.0%})"
                )
            body.append(
                [
                    named(row["method"]),
                    ARM_LABELS[row["arm"]],
                    _with(row, "cost_vs_naive"),
                    _with(row, "cost_vs_oracle"),
                    won,
                    *([_with(row, "cost_vs_oracle_floor")] if floors else []),
                    *([_with(row, "cost_vs_floor")] if beyond else []),
                ]
            )
        header = ["Method", "Arm", "Cost against naive", "Cost against oracle", "Won back"]
        header += ["Cost against oracle with the floor"] if floors else []
        lines += _table([*header, *(["Against the floor alone"] if beyond else [])], body)

    lines += ["### Over the weeks of the period", ""]
    shown_level = settings.get("part_level")
    lines.append(
        f"The fill rate at the {shown_level:.2f} level against the oracle, in points, by "
        "stretch of the period. A gap that widens is a spiral: low stock censors sales, "
        "and censored sales lower the stock. Intervals here are from items alone."
    )
    lines.append("")
    at = parts[np.isclose(parts["level"], shown_level)]
    numbers = sorted(at["part"].unique())
    body = []
    for method in methods:
        for arm in others:
            rows = at[(at["method"] == method) & (at["arm"] == arm)].set_index("part")
            if rows.empty:
                continue
            body.append(
                [named(method), ARM_LABELS[arm]]
                + [_with(rows.loc[number], "fill_vs_oracle", "+.1f", "") for number in numbers]
            )
    spans = at.drop_duplicates("part").set_index("part")
    header = ["Method", "Arm"] + [
        f"Weeks {spans.loc[n, 'first_block']} to {spans.loc[n, 'last_block']}" for n in numbers
    ]
    lines += _table(header, body)

    if not ranking.empty:
        reference = ranking["reference"].iloc[0]
        lines += ["### Does the ranking of the methods hold", ""]
        lines.append(
            f"Each method against {named(reference)} under the same arm. Below zero the "
            "method is better. A difference whose interval includes zero does not rank the two."
        )
        lines.append("")
        measures = list(dict.fromkeys(ranking["measure"]))
        body = []
        for method in [m for m in methods if m != reference]:
            for arm in arms:
                rows = ranking[(ranking["method"] == method) & (ranking["arm"] == arm)]
                rows = rows.set_index("measure")
                if rows.empty:
                    continue
                body.append(
                    [named(method), ARM_LABELS[arm]]
                    + [_with(rows.loc[measure], "diff") for measure in measures]
                )
        lines += _table(["Method", "Arm", *[m.capitalize() for m in measures]], body)

    lines += ["### In one paragraph", ""]
    for method in methods:
        naive = best[(best["method"] == method) & (best["arm"] == NAIVE)]
        if naive.empty:
            continue
        row = naive.iloc[0]
        told = "clear of zero" if _apart(row, "cost_vs_oracle") else "not told apart from zero"
        lines.append(
            f"- {named(method)}: taking sales as demand costs {_with(row, 'cost_vs_oracle')} "
            f"against the oracle, each at its cheapest level ({told})."
        )
        fixed = best[(best["method"] == method) & best["arm"].isin(fixes)]
        fixed = fixed[fixed["arm"] != ORACLE_FLOOR]
        if "won_back" in fixed and fixed["won_back"].notna().any():
            most = fixed.loc[fixed["won_back"].idxmax()]
            share = (
                f"{most['won_back']:.0%} ({most['won_back_lower']:.0%} to "
                f"{most['won_back_upper']:.0%})"
            )
            if most["won_back_lower"] > 0:
                lines.append(
                    f"  The largest share of that loss is won back by the arm "
                    f'"{ARM_LABELS[most["arm"]]}": {share}.'
                )
            else:
                lines.append(
                    f"  No arm wins back a share of that loss whose interval is clear of zero; "
                    f"the largest is {share}."
                )
    lines.append("")
    return lines


def write_report(
    parts: Mapping[str, Mapping[str, pd.DataFrame]],
    settings: Mapping[str, Mapping],
    path: str | Path,
) -> Path:
    """Write ``reports/censored.md`` from the tables of :func:`analyse`, one section per part.

    ``parts`` maps ``validation`` and ``holdout`` to their tables and ``settings`` the same
    names to what the runs were made under: dates, days, timing, replicates and the level
    of the table by stretch of the period.
    """
    first = next(iter(settings.values()))
    lines = ["# Demand censored by the policy's own stockouts", ""]
    lines.append(
        "Written by `invopt censored`. In `invopt backtest` every forecaster reads the true "
        "demand of earlier days. Here each forecast is made on its day, in a closed loop, "
        "from what the forecaster's own orders let the store sell before. Demand above the "
        "stock of a day is not on that record. The demand itself is the recorded M5 sales, "
        "replayed as the reference demand as everywhere in the repo, and every run is scored "
        "against it. It is not the demand nobody recorded: where the M5 record is itself cut "
        "by a stockout, no arm sees more. The arm that is shown the demand is a benchmark of "
        "information, not a bound on cost."
    )
    lines.append("")
    lines += ["The arms:", ""]
    for arm in first["arms"]:
        lines.append(f"- **{ARM_LABELS[arm]}** (`{arm}`). {ARM_NOTES[arm]}")
    lines.append("")
    lines.append(
        "Rows before the period are the data as recorded for every arm. A run is one method, "
        "arm and service level. The service levels are "
        + ", ".join(f"{tau:g}" for tau in first.get("service_levels", []))
        + ". An arm does not reach the fill rate its level names, so the sweep may go higher "
        "than the one of the backtest (`censored.service_levels`)."
    )
    lines.append("")
    fitted_once = list(first.get("ml_methods") or [])
    if fitted_once:
        names = ", ".join(f"`{name}`" for name in fitted_once)
        ml_arms = ", ".join(f"`{arm}`" for arm in first.get("ml_arms") or [])
        lines.append(
            f"A machine learning method ({names}) is fitted once, on the first day of the "
            "period and on the days before it, as `invopt backtest --ml --validation` fits "
            "it. On each later day it forecasts from the features of the record as it "
            "stands: its lags, its recent means and its days since the last sale are those "
            "of the arm's record, and the model is not fitted again on that record. Its "
            f"features read the calendar and the price by date, so it is run only under the "
            f"arms that leave every row of the record on its own day ({ml_arms}). Its runs "
            "say nothing on the arms that leave days out or put a value in for them."
        )
        lines.append("")
    titles = {"validation": "Validation part", "holdout": "Test period"}
    for part, tables in parts.items():
        lines += _part_lines(tables, settings[part], titles.get(part, part))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


# The figure
# ----------------------------------------------------------------------------------------

# The arms of the figure, top to bottom, and whether each keeps a level of at least one unit.
FIGURE_ARMS = {NAIVE: False, "impute": False, FLOOR: True, "impute_floor": True}
FIGURE_LABELS = {
    NAIVE: "Sales taken as demand",
    "impute": "Sold-out days imputed",
    FLOOR: "Sales as demand,\nat least one unit kept",
    "impute_floor": "Imputed,\nat least one unit kept",
}


def plot_report(
    best: pd.DataFrame, path: str | Path, settings: Mapping, where: str = "Test period"
) -> Path:
    """Draw what each reading of a store's own record costs against the demand shown.

    One panel per method. A dot is the cost of an arm against the oracle arm of the same
    method, each at its cheapest service level, and the line through it the interval of
    the paired difference. Arms that keep a level of at least one unit have their own
    colour.

    Args:
        best: The table ``best`` of :func:`analyse` for one part.
        path: Where to save the PNG.
        settings: What the runs were made under: ``first_day``, ``last_day`` and
            ``confidence``.
        where: The name of the part, for the title.
    """
    plt = frontier._pyplot()
    from matplotlib.lines import Line2D

    methods = list(dict.fromkeys(best["method"]))
    arms = [arm for arm in FIGURE_ARMS if arm in set(best["arm"])]
    plain, kept = frontier.LINE_COLOURS[1], frontier.LINE_COLOURS[2]
    percent = f"{100 * float(settings.get('confidence', 0.95)):g}%"
    with plt.rc_context(frontier.STYLE):
        fig, axes = plt.subplots(
            1,
            len(methods),
            figsize=(2.6 + 3.4 * len(methods), 1.6 + 0.62 * len(arms)),
            sharex=True,
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for ax, method in zip(axes[0], methods, strict=True):
            ax.xaxis.grid(True)
            ax.axvline(0.0, color=compare.INK_SECONDARY, linewidth=1.0, zorder=1)
            rows = best[best["method"] == method].set_index("arm")
            for position, arm in enumerate(arms):
                if arm not in rows.index or not np.isfinite(rows.loc[arm, "cost_vs_oracle"]):
                    continue
                row, colour = rows.loc[arm], kept if FIGURE_ARMS[arm] else plain
                ax.hlines(
                    position,
                    row["cost_vs_oracle_lower"],
                    row["cost_vs_oracle_upper"],
                    color=colour,
                    linewidth=2.0,
                )
                ax.scatter(
                    row["cost_vs_oracle"],
                    position,
                    s=46,
                    color=colour,
                    edgecolors="white",
                    linewidths=1,
                    zorder=3,
                )
                ax.annotate(
                    f"{row['cost_vs_oracle']:+.1f}%",
                    xy=(row["cost_vs_oracle_upper"], position),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=compare.INK,
                )
            ax.set_title(compare.label_of(method), loc="left", fontsize=10.5, fontweight="semibold")
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
            ax.set_xlabel("Cost against the same method shown the demand")
            ax.margins(x=0.16)
        axes[0, 0].set_yticks(np.arange(len(arms)), [FIGURE_LABELS[arm] for arm in arms])
        axes[0, 0].set_ylim(len(arms) - 0.5, -0.5)
        axes[0, 0].tick_params(axis="y", labelcolor=compare.INK)
        handles = [
            Line2D([], [], color=plain, marker="o", markersize=6, linewidth=2),
            Line2D([], [], color=kept, marker="o", markersize=6, linewidth=2),
        ]
        labels = [
            "No floor: an item at a level of zero sells nothing and stays there",
            "An item that has sold before keeps a level of at least one unit",
        ]
        fig.legend(handles, labels, loc="outside lower left", ncols=2)
        fig.suptitle(
            "A forecaster fed its own sales, simulated: what the censoring costs and what a "
            f"floor wins back\n{where} {settings['first_day']} to {settings['last_day']}; "
            f"each run at the service level that is cheapest on validation; lines are "
            f"{percent} intervals of the paired difference",
            x=0.01,
            ha="left",
            fontsize=11.5,
            fontweight="semibold",
        )
        frontier._save(fig, path)
        plt.close(fig)
    return Path(path)
