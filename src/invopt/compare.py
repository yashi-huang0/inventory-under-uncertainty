"""Model comparison with confidence intervals: one table and one figure.

``invopt backtest`` keeps, next to its result tables, the totals of every method by week
and item (``CellSums``). This module resamples them (``invopt.bootstrap``) and reports,
for each method:

* the pinball loss averaged over the quantile levels, and the total cost at the service
  level where the method is cheapest, each with a confidence interval;
* the same two as a difference to a reference method and to the best method, in percent,
  with the interval of that paired difference.

An interval of a paired difference that leaves out zero means the two methods differ by
more than the draw of items and weeks explains. It fits no model: every number is read
from the totals of a backtest run. Costs are computed here, so another cost setting
needs no new run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import bootstrap
from invopt.backtest import CellSums
from invopt.forecast import CONFORMAL_METHODS, ML_METHODS

GROUPS = ("classical", "negbin", "quantile", "conformal")
GROUP_LABELS = {
    "classical": "Classical baseline",
    "negbin": "Machine learning: mean, then negative binomial",
    "quantile": "Machine learning: pinball loss",
    "conformal": "Conformal calibration of a method",
}
# How a conformal method is named after its base method: variant -> words.
CONFORMAL_LABELS = {
    "pooled": "conformal, pooled",
    "scaled": "conformal, scaled",
    "item": "conformal, per item",
    "adaptive": "conformal, adaptive",
    "split": "conformal, split",
}
LABELS = {
    "empirical_quantile": "Empirical quantile",
    "seasonal_naive": "Seasonal naive, own errors",
    "ma_normal": "Moving average, textbook normal",
    "ma_normal_rmse": "Moving average, normal on own errors",
    "ma_poisson": "Moving average, Poisson",
    "ma_negbin": "Moving average, negative binomial",
    "ma_negbin_weekday": "Moving average, neg. binomial, weekday index",
    "croston_negbin": "Croston, negative binomial",
    "tsb_negbin": "TSB, negative binomial",
    "ridge_negbin": "Ridge regression, negative binomial",
    "lasso_negbin": "Lasso regression, negative binomial",
    "glm_negbin": "Poisson regression, negative binomial",
    "rf_negbin": "Random forest, negative binomial",
    "mlp_negbin": "Neural network, negative binomial",
    "lgbm_negbin": "LightGBM, negative binomial",
    "xgb_negbin": "XGBoost, negative binomial",
    "lgbm_quantile": "LightGBM, pinball loss",
    "xgb_quantile": "XGBoost, pinball loss",
}
# The two headline metrics: name in the summary table -> what it is.
HEADLINES = {"pinball": "pinball loss, mean of the quantile levels", "cost": "total cost"}
# What is read at a matched fill rate: name in the table -> column heading.
MATCHED = {"holding_cost": "Holding cost", "total_cost": "Total cost"}
# Categorical colours in the fixed order of ``notebooks/eda_style.py``.
COLOURS = {
    "classical": "#257de0",
    "negbin": "#f47230",
    "quantile": "#00b894",
    "conformal": "#f2a600",
}
INK, INK_SECONDARY, GRID, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def group_of(method: str) -> str:
    """Which of ``GROUPS`` a method belongs to."""
    if method in CONFORMAL_METHODS:
        return "conformal"
    return ML_METHODS[method][1] if method in ML_METHODS else "classical"


def label_of(method: str) -> str:
    if method in CONFORMAL_METHODS:
        base, variant = CONFORMAL_METHODS[method]
        return f"{LABELS.get(base, base)} + {CONFORMAL_LABELS[variant]}"
    return LABELS.get(method, method)


@dataclass(frozen=True)
class Replicates:
    """The metrics of every method, on the data and in every bootstrap replicate.

    Attributes:
        taus: The quantile levels.
        point: Method -> metric -> value per level (a single value for ``mean_pinball``).
        draws: The same with the replicates on the first axis.
        confidence: Coverage of the intervals read from the draws.
    """

    taus: tuple[float, ...]
    point: dict[str, dict[str, np.ndarray]]
    draws: dict[str, dict[str, np.ndarray]]
    confidence: float


def resample(
    cells: CellSums,
    holding_rate_per_day: float,
    stockout_margin: float,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Replicates:
    """Resample items and blocks of days and recompute every metric of every method.

    All methods get the same replicates, so they can be compared pair by pair.
    """
    n_blocks, n_items = cells.shared["scored"].shape
    weights = bootstrap.resample_weights(n_blocks, n_items, n_boot, seed)
    costs = (holding_rate_per_day, stockout_margin)
    point = {m: bootstrap.point_metrics(cells.shared, s, *costs) for m, s in cells.methods.items()}
    draws = {
        m: bootstrap.replicate_metrics(cells.shared, s, weights, *costs)
        for m, s in cells.methods.items()
    }
    return Replicates(tuple(cells.taus), point, draws, confidence)


def _percent(draws: np.ndarray, base: np.ndarray, value: float, base_value: float) -> tuple:
    """Difference to a base in percent, with the interval of the paired difference."""
    relative = 100.0 * (draws / base - 1.0)
    return 100.0 * (value / base_value - 1.0), relative


def interval_table(replicates: Replicates, reference: str | None = None) -> pd.DataFrame:
    """Every metric at every level with its interval, one row per method, metric and level.

    Columns: ``estimate``, ``lower``, ``upper``, and with a ``reference`` method the paired
    difference to it: ``diff``, ``diff_lower``, ``diff_upper`` in the metric's own unit.
    ``mean_pinball`` has no level.
    """
    if reference is not None and reference not in replicates.point:
        raise ValueError(f"The reference {reference!r} is not among the methods.")
    rows = []
    for method, point in replicates.point.items():
        for metric, value in point.items():
            draws = replicates.draws[method][metric]
            lower, upper = bootstrap.percentile_interval(draws, replicates.confidence)
            columns = {
                "estimate": np.atleast_1d(value),
                "lower": np.atleast_1d(lower),
                "upper": np.atleast_1d(upper),
            }
            if reference is not None:
                gap = draws - replicates.draws[reference][metric]
                low, high = bootstrap.percentile_interval(gap, replicates.confidence)
                columns["diff"] = np.atleast_1d(value - replicates.point[reference][metric])
                columns["diff_lower"], columns["diff_upper"] = (
                    np.atleast_1d(low),
                    np.atleast_1d(high),
                )
            levels = replicates.taus if np.ndim(value) else (float("nan"),)
            for k, level in enumerate(levels):
                rows.append(
                    {
                        "method": method,
                        "group": group_of(method),
                        "metric": metric,
                        "level": level,
                        **{name: float(values[k]) for name, values in columns.items()},
                    }
                )
    return pd.DataFrame(rows)


def summarize(replicates: Replicates, reference: str | None = None) -> pd.DataFrame:
    """One row per method with the two headline metrics and their intervals.

    ``pinball`` is the pinball loss averaged over the levels. ``cost`` is the total cost at
    the service level where the method's cost is lowest (``cost_level``), with the fill
    rate there. For each, ``*_vs_reference`` and ``*_vs_best`` give the difference in
    percent to the reference method and to the best method, with ``_lower`` and ``_upper``
    for the interval of that paired difference. Sorted by cost, cheapest first.
    """
    methods = list(replicates.point)
    if reference is not None and reference not in methods:
        raise ValueError(f"The reference {reference!r} is not among the methods.")
    level = {m: int(np.nanargmin(replicates.point[m]["total_cost"])) for m in methods}
    value = {
        "pinball": {m: float(replicates.point[m]["mean_pinball"]) for m in methods},
        "cost": {m: float(replicates.point[m]["total_cost"][level[m]]) for m in methods},
    }
    draws = {
        "pinball": {m: replicates.draws[m]["mean_pinball"] for m in methods},
        "cost": {m: replicates.draws[m]["total_cost"][:, level[m]] for m in methods},
    }
    rows = []
    for m in methods:
        row: dict[str, object] = {"method": m, "group": group_of(m)}
        for name in HEADLINES:
            low, high = bootstrap.percentile_interval(draws[name][m], replicates.confidence)
            row.update(
                {name: value[name][m], f"{name}_lower": float(low), f"{name}_upper": float(high)}
            )
            bases = {"best": min(value[name], key=value[name].get)}
            if reference is not None:
                bases["reference"] = reference
            for kind, base in bases.items():
                estimate, relative = _percent(
                    draws[name][m], draws[name][base], value[name][m], value[name][base]
                )
                low, high = bootstrap.percentile_interval(relative, replicates.confidence)
                row.update(
                    {
                        f"{name}_vs_{kind}": estimate,
                        f"{name}_vs_{kind}_lower": float(low),
                        f"{name}_vs_{kind}_upper": float(high),
                    }
                )
        fill = replicates.draws[m]["fill_rate"][:, level[m]]
        low, high = bootstrap.percentile_interval(fill, replicates.confidence)
        row.update(
            {
                "cost_level": replicates.taus[level[m]],
                "fill_rate": float(replicates.point[m]["fill_rate"][level[m]]),
                "fill_rate_lower": float(low),
                "fill_rate_upper": float(high),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).set_index("method").sort_values("cost", kind="stable")


def rank_agreement(table: pd.DataFrame) -> float:
    """Spearman rank correlation between pinball loss and cost across methods."""
    return float(table["pinball"].rank().corr(table["cost"].rank()))


def matched_agreement(table: pd.DataFrame, at: pd.DataFrame) -> tuple[int, float, float]:
    """Whether the forecast ranking carries over to the stock needed for the same service.

    Args:
        table: From :func:`summarize`.
        at: From :func:`matched`, for the same methods.

    Returns:
        The number of methods with a value at the matched fill rate, and across those
        methods the Spearman rank correlation of pinball loss with the holding cost at that
        fill rate and, for comparison, with the cost at the method's best service level.
    """
    held = at["holding_cost"].dropna()
    pinball = table.loc[held.index, "pinball"].rank()
    with_stock = float(pinball.corr(held.rank()))
    with_cost = float(pinball.corr(table.loc[held.index, "cost"].rank()))
    return len(held), with_stock, with_cost


def matched(
    replicates: Replicates, target: float, reference: str | None = None, min_reached: float = 0.9
) -> pd.DataFrame:
    """Every method at the same fill rate: what each of them holds and pays to reach it.

    At one nominal service level the methods reach different fill rates, so their costs are
    not like for like. Here each method is read at the point of its own sweep where its fill
    rate reaches ``target`` (``invopt.bootstrap.at_fill_rate``), in the data and in every
    replicate.

    One row per method, sorted by holding cost, with ``level`` (the nominal level it needs),
    ``holding_cost`` and ``total_cost`` with ``_lower`` and ``_upper``, and for both the
    difference in percent to the reference and to the best method (``_vs_reference``,
    ``_vs_best``) with the interval of the paired difference. ``reached`` is the share of
    replicates in which the sweep of the method contains the target. A method whose sweep
    does not contain it in the data, or in fewer than ``min_reached`` of the replicates, has
    no values: nothing is extrapolated.
    """
    methods = list(replicates.point)
    if reference is not None and reference not in methods:
        raise ValueError(f"The reference {reference!r} is not among the methods.")
    taus = np.asarray(replicates.taus, dtype=float)
    names = ("level", *MATCHED)
    value: dict[str, dict[str, float]] = {name: {} for name in names}
    draws: dict[str, dict[str, np.ndarray]] = {name: {} for name in names}
    reached: dict[str, float] = {}
    for m in methods:
        point, sample = replicates.point[m], replicates.draws[m]
        for name in names:
            read = taus if name == "level" else point[name]
            value[name][m] = float(bootstrap.at_fill_rate(point["fill_rate"], read, target))
            read = taus if name == "level" else sample[name]
            draws[name][m] = bootstrap.at_fill_rate(sample["fill_rate"], read, target)
        reached[m] = float(np.isfinite(draws["level"][m]).mean())
    usable = {m: np.isfinite(value["level"][m]) and reached[m] >= min_reached for m in methods}

    def interval(samples: np.ndarray) -> tuple[float, float]:
        low, high = bootstrap.percentile_interval(samples, replicates.confidence)
        return float(low), float(high)

    nan = float("nan")
    rows = []
    for m in methods:
        row: dict[str, object] = {
            "method": m,
            "group": group_of(m),
            "target": target,
            "reached": reached[m],
            "level": value["level"][m] if usable[m] else nan,
        }
        for name in MATCHED:
            within = {k: v for k, v in value[name].items() if usable[k]}
            bases = {"best": min(within, key=within.get) if within else None}
            if reference is not None:
                bases["reference"] = reference
            low, high = interval(draws[name][m]) if usable[m] else (nan, nan)
            row.update(
                {
                    name: value[name][m] if usable[m] else nan,
                    f"{name}_lower": low,
                    f"{name}_upper": high,
                }
            )
            for kind, base in bases.items():
                estimate = low = high = nan
                if usable[m] and base is not None and usable[base]:
                    estimate, relative = _percent(
                        draws[name][m], draws[name][base], value[name][m], value[name][base]
                    )
                    low, high = interval(relative)
                row.update(
                    {
                        f"{name}_vs_{kind}": estimate,
                        f"{name}_vs_{kind}_lower": low,
                        f"{name}_vs_{kind}_upper": high,
                    }
                )
        rows.append(row)
    table = pd.DataFrame(rows).set_index("method")
    return table.sort_values("holding_cost", kind="stable", na_position="last")


def calibration(replicates: Replicates, targets: tuple[float, ...] = ()) -> pd.DataFrame:
    """Every conformal method against the method it calibrates, as paired differences.

    One row per conformal method whose base method is among the methods, in their order:

    * ``gap`` and ``gap_base``: the calibration error, the distance between coverage and
      the quantile level averaged over the levels, in percentage points; ``gap_diff`` is
      the method minus its base, with ``_lower`` and ``_upper``;
    * ``pinball_vs_base`` and ``cost_vs_base``: the pinball loss averaged over the levels
      and the total cost at each one's cheapest service level, in percent of the base;
    * ``holding_at_<target>_vs_base`` for every fill rate of ``targets``: the holding cost
      at that fill rate in percent of the base, from :func:`matched`. NaN where either
      of the two has no value there.

    The frame is empty, without columns, if no conformal method has its base in the run.
    """
    taus = np.asarray(replicates.taus, dtype=float)

    def interval(samples: np.ndarray) -> tuple[float, float]:
        low, high = bootstrap.percentile_interval(samples, replicates.confidence)
        return float(low), float(high)

    def gap(metrics: Mapping[str, np.ndarray]) -> np.ndarray:
        return 100.0 * np.abs(metrics["coverage"] - taus).mean(axis=-1)

    def cheapest(method: str) -> tuple[float, np.ndarray]:
        level = int(np.nanargmin(replicates.point[method]["total_cost"]))
        point = float(replicates.point[method]["total_cost"][level])
        return point, replicates.draws[method]["total_cost"][:, level]

    at: dict[tuple[float, str], pd.DataFrame] = {}
    rows = []
    for method in replicates.point:
        if method not in CONFORMAL_METHODS or CONFORMAL_METHODS[method][0] not in replicates.point:
            continue
        base, variant = CONFORMAL_METHODS[method]
        point, draws = replicates.point, replicates.draws
        row: dict[str, object] = {"method": method, "base": base, "variant": variant}
        row["gap"], row["gap_base"] = float(gap(point[method])), float(gap(point[base]))
        row["gap_lower"], row["gap_upper"] = interval(gap(draws[method]))
        row["gap_diff"] = row["gap"] - row["gap_base"]
        row["gap_diff_lower"], row["gap_diff_upper"] = interval(
            gap(draws[method]) - gap(draws[base])
        )
        pairs = {
            "pinball": (
                (float(point[method]["mean_pinball"]), draws[method]["mean_pinball"]),
                (float(point[base]["mean_pinball"]), draws[base]["mean_pinball"]),
            ),
            "cost": (cheapest(method), cheapest(base)),
        }
        for name, ((value, sample), (base_value, base_sample)) in pairs.items():
            estimate, relative = _percent(sample, base_sample, value, base_value)
            row[f"{name}_vs_base"] = estimate
            row[f"{name}_vs_base_lower"], row[f"{name}_vs_base_upper"] = interval(relative)
        for target in targets:
            if (target, base) not in at:
                at[target, base] = matched(replicates, target, reference=base)
            read = at[target, base].loc[method]
            name = f"holding_at_{100.0 * target:g}_vs_base"
            row[name] = read["holding_cost_vs_reference"]
            row[f"{name}_lower"] = read["holding_cost_vs_reference_lower"]
            row[f"{name}_upper"] = read["holding_cost_vs_reference_upper"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("method") if rows else pd.DataFrame()


def _calibration_lines(table: pd.DataFrame) -> list[str]:
    targets = [
        name[len("holding_at_") : -len("_vs_base")]
        for name in table.columns
        if name.startswith("holding_at_") and name.endswith("_vs_base")
    ]
    head = ["Method", "Coverage gap of the base", "Coverage gap", "Change"]
    head += ["Pinball loss vs base", "Total cost vs base"]
    head += [f"Stock for a {target}% fill rate vs base" for target in targets]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for method, row in table.iterrows():

        def same(name: str, row: pd.Series = row) -> bool:
            """The method equals its base on the data and in every replicate."""
            return all(row[f"{name}{end}"] == 0.0 for end in ("", "_lower", "_upper"))

        low, high = row["gap_diff_lower"], row["gap_diff_upper"]
        change = f"{row['gap_diff']:+.2f} ({low:+.2f} to {high:+.2f})"
        change = change if low > 0 or high < 0 else f"*{change}*"
        cells = [label_of(method), f"{row['gap_base']:.2f}", f"{row['gap']:.2f}"]
        cells += ["no change" if same("gap_diff") else change]
        for name in ("pinball", "cost", *[f"holding_at_{target}" for target in targets]):
            name = f"{name}_vs_base"
            text = _difference(row, name, method, row["base"]) or "outside the sweep"
            cells += ["no change" if same(name) else text]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _with_interval(row: pd.Series, name: str, fmt: str) -> str:
    return f"{row[name]:{fmt}} ({row[f'{name}_lower']:{fmt}} to {row[f'{name}_upper']:{fmt}})"


def _difference(row: pd.Series, name: str, method: str, base: str | None) -> str:
    if base is None:
        return ""
    if method == base:
        return "–"
    if not np.isfinite(row[name]):
        return ""
    text = f"{row[name]:+.1f}% ({row[f'{name}_lower']:+.1f} to {row[f'{name}_upper']:+.1f})"
    apart = row[f"{name}_lower"] > 0 or row[f"{name}_upper"] < 0
    return text if apart else f"*{text}*"


def _summary_lines(table: pd.DataFrame, reference: str | None) -> list[str]:
    best = {name: table[name].idxmin() for name in HEADLINES}
    versus = [("reference", reference)] if reference is not None else []
    head = ["Method", "Pinball loss"]
    head += [f"vs {label_of(reference)}"] * bool(versus) + ["vs best"]
    head += ["Total cost", "at level"]
    head += [f"vs {label_of(reference)}"] * bool(versus) + ["vs best", "Fill rate"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for method, row in table.iterrows():
        cells = [label_of(method), _with_interval(row, "pinball", ".4f")]
        cells += [_difference(row, "pinball_vs_reference", method, base) for _, base in versus]
        cells += [_difference(row, "pinball_vs_best", method, best["pinball"])]
        cells += [_with_interval(row, "cost", ",.0f"), f"{row['cost_level']:g}"]
        cells += [_difference(row, "cost_vs_reference", method, base) for _, base in versus]
        cells += [_difference(row, "cost_vs_best", method, best["cost"])]
        low, high = 100.0 * row["fill_rate_lower"], 100.0 * row["fill_rate_upper"]
        cells += [f"{100.0 * row['fill_rate']:.1f}% ({low:.1f} to {high:.1f})"]
        for name, column in (("pinball", 1), ("cost", 3 + len(versus))):
            if method == best[name]:
                cells[column] = f"**{cells[column]}**"
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _matched_lines(table: pd.DataFrame, reference: str | None) -> list[str]:
    best = table["holding_cost"].idxmin() if table["holding_cost"].notna().any() else None
    versus = [("reference", reference)] if reference is not None else []
    head = ["Method", "Nominal level needed", "Holding cost"]
    head += [f"vs {label_of(reference)}"] * bool(versus) + ["vs best", "Total cost"]
    head += [f"vs {label_of(reference)}"] * bool(versus)
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for method, row in table.iterrows():
        if not np.isfinite(row["holding_cost"]):
            why = f"outside the sweep (inside it in {row['reached']:.0%} of replicates)"
            cells = [label_of(method), "", why] + [""] * (len(head) - 3)
            lines.append("| " + " | ".join(cells) + " |")
            continue
        holding = _with_interval(row, "holding_cost", ",.0f")
        cells = [label_of(method), f"{row['level']:.3f}"]
        cells += [f"**{holding}**" if method == best else holding]
        cells += [_difference(row, "holding_cost_vs_reference", method, b) for _, b in versus]
        cells += [_difference(row, "holding_cost_vs_best", method, best)]
        cells += [_with_interval(row, "total_cost", ",.0f")]
        cells += [_difference(row, "total_cost_vs_reference", method, b) for _, b in versus]
        if round(100.0 * row["reached"]) < 100:  # its interval rests on those replicates only
            cells[1] += f" (inside the sweep in {row['reached']:.0%} of replicates)"
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _level_lines(intervals: pd.DataFrame, metric: str, order: list[str], fmt: str) -> list[str]:
    wide = intervals[intervals["metric"] == metric].pivot(
        index="method", columns="level", values="estimate"
    )
    lines = [
        "| Method | " + " | ".join(f"{level:g}" for level in wide.columns) + " |",
        "|---|" + "---:|" * wide.shape[1],
    ]
    for method in order:
        values = " | ".join(format(value, fmt) for value in wide.loc[method])
        lines.append(f"| {label_of(method)} | {values} |")
    return lines


def write_report(
    path: Path,
    summaries: Mapping[str, pd.DataFrame],
    intervals: Mapping[str, pd.DataFrame],
    periods: Mapping[str, str],
    settings: Mapping[str, object],
    tuned: Mapping[str, Mapping] | None = None,
    figure: Path | None = None,
    matched: Mapping[str, Mapping[float, pd.DataFrame]] | None = None,
    calibration: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Write the comparison as a Markdown file.

    Args:
        path: Where to write.
        summaries: Tables from :func:`summarize`, keyed by ``"validation"`` and ``"test"``.
        intervals: Tables from :func:`interval_table`, with the same keys.
        periods: One line per part of the split saying which days it covers.
        settings: ``reference``, ``n_boot``, ``confidence``, ``block_days``,
            ``holding_rate_per_day`` and ``stockout_margin``, as used. Optionally
            ``resampled``: per part, the number of blocks and of items that were drawn from.
        tuned: The chosen hyperparameters per method, if there are any to show.
        figure: Path of the figure, to link it from the file.
        matched: Per part, tables from :func:`matched` keyed by the target fill rate.
        calibration: Per part, the table from :func:`calibration`, if there are conformal
            methods to show.
    """
    calibration = {name: table for name, table in (calibration or {}).items() if len(table)}
    titles = {"validation": "Validation part", "test": "Test period"}
    reference = settings.get("reference")
    share = f"{100 * float(settings['confidence']):g}%"
    lines = [
        "# Model comparison",
        "",
        "Written by `invopt compare` from the totals kept by `invopt backtest --ml --validation`",
        "and `invopt backtest --ml --holdout`. Do not edit by hand.",
        "",
        "## The split",
        "",
        *[f"- **{name.capitalize()}**: {text}" for name, text in periods.items()],
        "",
        "Hyperparameters are chosen on the validation part by `invopt tune`, from one fit on",
        "the train part. The validation tables repeat that: every model is fitted once on the",
        "train part and forecasts each validation day. For the test tables every model is",
        "fitted again, on the days before the test period, with the chosen hyperparameters.",
        "The classical baselines have nothing to fit and are scored on the same days.",
        "",
        "## How to read the tables",
        "",
        "- **Pinball loss** is per item and day, for demand over the protection interval,",
        "  averaged over the quantile levels.",
        "- **Total cost** is holding cost plus the cost of lost sales, at the service level",
        "  where it is lowest for that method. Holding costs "
        f"{float(settings['holding_rate_per_day']):g} of the price per unit and day",
        f"  and a lost sale {float(settings['stockout_margin']):g} of the price. Other values"
        " need only `invopt compare` again.",
        f"- **Intervals** are {share} confidence intervals from {int(settings['n_boot']):,}"
        " bootstrap replicates. Each replicate",
        f"  draws items and blocks of {int(settings['block_days'])} days with replacement,"
        " and all methods share the replicates.",
        "- **vs** columns give the difference to another method in percent, negative for"
        " better, with the",
        "  interval of the paired difference. In *italics* the interval includes zero: the"
        " two methods are",
        "  not told apart by this data. The best value of a column is in bold.",
        "- The intervals cover the draw of items and weeks. They do not cover the seed of a"
        " model or another year.",
        "",
    ]
    if matched:
        lines[-1:] = [
            "- **At a matched fill rate** every method is read where its own sweep reaches the"
            " same fill rate, by",
            "  linear interpolation between service levels. At one nominal level the methods"
            " reach different fill",
            "  rates, and the one that holds more stock looks cheaper whenever lost sales cost"
            " much more than",
            "  stock. Holding cost at a matched fill rate is the stock a method needs for the"
            " same service, and",
            "  its ranking does not depend on the cost setting. A method whose sweep does not"
            " contain the fill",
            "  rate has no value there: nothing is extrapolated.",
            "",
        ]
    if calibration:
        lines += [
            "- **Conformal** methods take the quantiles of the method they are named after and"
            " move each one by that",
            "  method's own recent misses, so that the share of outcomes at or below a"
            " quantile matches its level",
            "  (`invopt.forecast.conformal`). The scores behind a shift are those of all items"
            " together (pooled),",
            "  the same divided by the item's spread (scaled), or the item's own (per item)."
            " Adaptive is per item",
            "  with a level that moves against the item's recent misses. In these four the"
            " scores are those of the",
            "  latest days with a known outcome, so they roll through the period, and the"
            " forecasts calibrated are",
            "  those of the base method. Split is scaled with training, calibration and"
            " scored days kept apart: one",
            "  model, fitted before the calibration days, and scores from the days before the"
            " period only.",
            "  **Coverage gap** is the distance between coverage and the quantile level,"
            " averaged over the levels,",
            "  in percentage points. Demand is a count with many zeros, so low levels are"
            " overshot by every method",
            "  and the gap cannot reach zero.",
            "",
        ]
    if figure is not None:
        relative = Path(figure).relative_to(path.parent).as_posix()
        lines += [f"![Model comparison on the test period]({relative})", ""]
    resampled = settings.get("resampled") or {}
    for name, table in summaries.items():
        order = list(table.index)
        lines += [f"## {titles.get(name, name)}", ""]
        if name in resampled:
            n_blocks, n_items = resampled[name]
            lines += [
                f"Resampled from {int(n_items):,} items and {int(n_blocks)} blocks of days. With"
                " few blocks an interval is itself",
                "uncertain, so read it as a rough range.",
                "",
            ]
        lines += [*_summary_lines(table, reference), ""]
        lines += [
            "Rank correlation between pinball loss and cost across these methods: "
            f"{rank_agreement(table):.2f}.",
            "",
        ]
        for target, frame in (matched or {}).get(name, {}).items():
            lines += [
                f"### {titles.get(name, name)}: at a matched fill rate of {100.0 * target:g}%",
                "",
                *_matched_lines(frame, reference),
                "",
            ]
            count, with_stock, with_cost = matched_agreement(table, frame)
            if count >= 3:
                lines += [
                    f"Rank correlation between pinball loss and holding cost at this fill rate,"
                    f" across the {count} methods that reach it: {with_stock:.2f}.",
                    "Between pinball loss and cost at the best service level, across the same"
                    f" methods: {with_cost:.2f}.",
                    "",
                ]
        if name in calibration:
            lines += [
                f"### {titles.get(name, name)}: conformal calibration against the base method",
                "",
                *_calibration_lines(calibration[name]),
                "",
            ]
        lines += [
            f"### {titles.get(name, name)}: fill rate by service level",
            "",
            *_level_lines(intervals[name], "fill_rate", order, ".1%"),
            "",
            f"### {titles.get(name, name)}: total cost by service level",
            "",
            *_level_lines(intervals[name], "total_cost", order, ",.0f"),
            "",
            f"### {titles.get(name, name)}: coverage by quantile level",
            "",
            *_level_lines(intervals[name], "coverage", order, ".1%"),
            "",
        ]
    if tuned:
        lines += ["## Chosen hyperparameters", "", "| Method | Setting |", "|---|---|"]
        for method, params in tuned.items():
            setting = ", ".join(f"`{key}` {value}" for key, value in params.items())
            lines.append(f"| {label_of(method)} | {setting} |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def off_scale(lower: np.ndarray, upper: np.ndarray) -> int | None:
    """The one method to draw at the edge of a panel, or None.

    A method is taken off the scale when its whole interval lies beyond every other
    method's and reaches more than twice as far from zero. Left on the axis, it would
    squeeze all other intervals into a corner.
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if len(upper) < 3:
        return None
    worst = int(np.argmax(upper))
    others = np.delete(upper, worst).max()
    if lower[worst] > others and upper[worst] > 2.0 * max(others, 0.0):
        return worst
    return None


def plot(
    table: pd.DataFrame,
    path: Path,
    period: str,
    reference: str,
    confidence: float,
    matched: pd.DataFrame | None = None,
) -> None:
    """Draw each method's difference to the reference with its interval, and save the figure.

    Two panels, pinball loss and total cost, in percent of the reference, and a third for
    the holding cost at a matched fill rate when ``matched`` is given. A dot is the estimate
    and the line through it the interval of the paired difference. A method far worse than
    all others (:func:`off_scale`) is written at the right edge instead, and so is one that
    has no value at the matched fill rate.

    Args:
        table: From :func:`summarize` with that ``reference``. Methods are drawn in its order.
        path: Where to save the PNG.
        period: The days the table covers, for the title.
        reference: The method every other one is compared with.
        confidence: Coverage of the intervals, for the caption.
        matched: From :func:`matched` with the same ``reference``, for the third panel.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "matplotlib is needed for the figure. Install it with: pip install -e '.[ml]'"
        ) from error

    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
    }
    panels = [
        (table, "pinball_vs_reference", "Forecast: pinball loss, mean of the quantile levels"),
        (table, "cost_vs_reference", "Decision: total cost at the method's best service level"),
    ]
    if matched is not None:
        target = float(matched["target"].iloc[0])
        title = f"Decision: stock held to reach a {100.0 * target:g}% fill rate"
        panels.append((matched.reindex(table.index), "holding_cost_vs_reference", title))
    methods = list(table.index)
    position = np.arange(len(methods))[::-1]  # first row at the top
    colours = [COLOURS[group] for group in table["group"]]
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(2.3 + 4.6 * len(panels), 0.36 * len(methods) + 2.2),
            sharey=True,
            layout="constrained",
        )
        for ax, (frame, column, title) in zip(axes, panels, strict=True):
            values = frame[column].to_numpy(dtype=float)
            lower = frame[f"{column}_lower"].to_numpy(dtype=float)
            upper = frame[f"{column}_upper"].to_numpy(dtype=float)
            ax.axvline(0.0, color=INK_SECONDARY, linewidth=1.0, zorder=1)
            known = np.isfinite(values)
            outside = off_scale(lower[known], upper[known])
            if outside is not None:
                outside = int(np.flatnonzero(known)[outside])
            shown = known & (np.arange(len(methods)) != outside)
            reached = frame["reached"].to_numpy(dtype=float) if "reached" in frame else None
            for missing in np.flatnonzero(~known):
                note = "does not reach it in this sweep"
                if reached is not None and reached[missing] >= 0.5:
                    note = f"reaches it in {reached[missing]:.0%} of replicates only"
                ax.annotate(
                    note,
                    xy=(0.995, position[missing]),
                    xycoords=("axes fraction", "data"),
                    ha="right",
                    va="center",
                    fontsize=9,
                    color=INK_SECONDARY,
                )
            ax.hlines(
                position[shown],
                lower[shown],
                upper[shown],
                colors=[c for c, keep in zip(colours, shown, strict=True) if keep],
                linewidth=2.0,
                zorder=2,
            )
            ax.scatter(
                values[shown],
                position[shown],
                s=42,
                c=[c for c, keep in zip(colours, shown, strict=True) if keep],
                zorder=3,
                edgecolors="white",
                linewidths=1,
            )
            if outside is not None:
                ax.annotate(
                    f"{values[outside]:+.0f}% ({lower[outside]:+.0f} to {upper[outside]:+.0f}),"
                    " off the scale →",
                    xy=(0.995, position[outside]),
                    xycoords=("axes fraction", "data"),
                    ha="right",
                    va="center",
                    fontsize=9,
                    color=INK,
                )
            ax.set_title(title, loc="left", fontsize=10.5, fontweight="semibold")
            ax.xaxis.grid(True)
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.set_yticks(position, [label_of(method) for method in methods])
            ax.tick_params(axis="x", labelsize=9)
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
            # With no method to draw (none reaches the fill rate) the axis is a plain one.
            left, right = (lower[shown].min(), upper[shown].max()) if shown.any() else (-1.0, 1.0)
            span = max(right - left, 1e-9)
            ax.set_xlim(left - 0.04 * span, right + 0.16 * span)
            # Label the best of each group, not every dot.
            for group in dict.fromkeys(table["group"]):
                member = np.flatnonzero((table["group"] == group).to_numpy() & known)
                if not len(member):
                    continue
                best = member[np.argmin(values[member])]
                if methods[best] == reference or best == outside:
                    continue
                ax.annotate(
                    f"{values[best]:+.1f}%",
                    xy=(upper[best], position[best]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                    zorder=4,
                )
            ax.set_xlabel(
                f"Difference to {label_of(reference)}; left of zero is better",
                fontsize=9,
                color=INK_SECONDARY,
            )
        present = [group for group in GROUPS if group in set(table["group"])]
        handles = [
            Line2D(
                [],
                [],
                color=COLOURS[g],
                marker="o",
                markersize=6,
                linewidth=2,
                label=GROUP_LABELS[g],
            )
            for g in present
        ]
        fig.legend(
            handles=handles, loc="outside lower left", ncols=len(present), frameon=False, fontsize=9
        )
        fig.suptitle(
            f"Each method against {label_of(reference)}, test period {period}\n"
            f"Dots are estimates, lines are {100 * confidence:g}% intervals of the paired "
            "difference (items and weeks resampled)",
            x=0.01,
            ha="left",
            fontsize=11.5,
            fontweight="semibold",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)
