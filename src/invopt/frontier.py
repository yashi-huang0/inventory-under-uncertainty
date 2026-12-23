"""Cost against service: how the methods compare as ordering decisions.

``invopt compare`` ranks the methods at one fill rate. This module reads the same backtest
totals (``CellSums``) for the whole trade-off and for what moves it:

* the **frontier**: the stock each method holds at every fill rate its sweep reaches
  (:func:`curves`), with the fixed days-of-cover rule as the reference without a forecast;
* the **cost ratio**: for a range of stockout to holding cost ratios, the service level
  that is cheapest for each method, chosen on one part and paid for on another
  (:func:`cost_sweep`), and how far the newsvendor level is from it;
* the **demand pattern**: the same comparison inside each demand class (:func:`by_segment`),
  and a method chosen per class (:func:`choose_by_segment`, :func:`with_composite`);
* the **scenario**: other lead times and review periods (:func:`scenario_table`);
* the **service level**: the level each method takes at a cost ratio, against two
  rules that name one without a search (:func:`level_rules`, :func:`level_summary`).
* **service fixed in advance**: the level at which a method reaches a fill rate on one
  part, kept for another part, and the fill rate it reaches there
  (:func:`fixed_service`). The frontier reads a fill rate after the fact; this does not.

No model is fitted here. Every number comes with an interval from the two-way block
bootstrap of ``invopt.bootstrap``, and every difference between two methods is paired.

Units. Stock and lost sales are valued at shelf price and given per day: ``stock_value``
is the value of the stock on hand at the end of an average day, ``lost_value`` the sales
value lost on an average day, both summed over the items. The cost at a ratio ``r`` is
``stock_value + r * lost_value`` in units of the daily holding rate.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import bootstrap, compare
from invopt.backtest import CellSums
from invopt.compare import Replicates
from invopt.forecast import RULE_METHODS

RULE_LABELS = {"ma_cover": "Fixed days of cover (no forecast of the spread)"}
COMPOSITE = "by_pattern"
COMPOSITE_LABEL = "Best method of each demand pattern"
# What is read off a sweep at a fill rate: the first is the one methods are ranked by.
READ = ("stock_value", "days_of_supply", "stockout_free_days")


def group_of(method: str) -> str:
    """A group of ``invopt.compare``, ``rule`` for an ordering rule, ``composite``."""
    if method in RULE_METHODS:
        return "rule"
    return "composite" if method == COMPOSITE else compare.group_of(method)


def label_of(method: str) -> str:
    if method == COMPOSITE:
        return COMPOSITE_LABEL
    return RULE_LABELS.get(method) or compare.label_of(method)


def is_forecast(method: str) -> bool:
    """Whether the method has a forecast score: every method but the ordering rules."""
    return method not in RULE_METHODS


def select_items(cells: CellSums, keep: np.ndarray) -> CellSums:
    """The totals of the items where ``keep`` is true."""
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (cells.shared["scored"].shape[1],) or not keep.any():
        raise ValueError("keep must mark at least one of the items, one flag per item.")
    shared = {name: values[:, keep] for name, values in cells.shared.items()}
    methods = {
        method: {name: values[:, :, keep] for name, values in sums.items()}
        for method, sums in cells.methods.items()
    }
    return dataclasses.replace(cells, shared=shared, methods=methods)


def resample(
    cells: CellSums, n_boot: int = 2000, seed: int = 0, confidence: float = 0.95
) -> Replicates:
    """Resample items and weeks, with stock and lost sales in value per day.

    The metrics are those of ``invopt.bootstrap`` with both cost rates at one, and two more
    per level: ``stock_value`` and ``lost_value``, see the module docstring.
    """
    n_blocks, n_items = cells.shared["scored"].shape
    weights = bootstrap.resample_weights(n_blocks, n_items, n_boot, seed)
    days = cells.shared["measured"].sum() / n_items
    day_draws = bootstrap.weighted_totals(cells.shared["measured"], weights) / n_items
    point, draws = {}, {}
    for method, sums in cells.methods.items():
        on_data = bootstrap.point_metrics(cells.shared, sums, 1.0, 1.0)
        on_draws = bootstrap.replicate_metrics(cells.shared, sums, weights, 1.0, 1.0)
        on_data["stock_value"] = on_data["holding_cost"] / days
        on_data["lost_value"] = on_data["stockout_cost"] / days
        on_draws["stock_value"] = on_draws["holding_cost"] / day_draws[:, None]
        on_draws["lost_value"] = on_draws["stockout_cost"] / day_draws[:, None]
        point[method], draws[method] = on_data, on_draws
    return Replicates(tuple(cells.taus), point, draws, confidence)


def _interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    if not np.isfinite(samples).any():
        return float("nan"), float("nan")
    low, high = bootstrap.percentile_interval(samples, confidence)
    return float(low), float(high)


def _relative(
    draws: np.ndarray, base: np.ndarray, value: float, base_value: float, confidence: float
) -> tuple[float, float, float]:
    """Difference to a base in percent, with the interval of the paired difference."""
    low, high = _interval(100.0 * (draws / base - 1.0), confidence)
    return 100.0 * (value / base_value - 1.0), low, high


def read_at(
    replicates: Replicates,
    target: float,
    reference: str | None = None,
    names: Sequence[str] = READ,
    min_reached: float = 0.9,
) -> pd.DataFrame:
    """Every method at the fill rate ``target``: what it holds there.

    Each method is read where its own sweep reaches the target
    (``invopt.bootstrap.at_fill_rate``), in the data and in every replicate. One row per
    method, sorted by the first of ``names``, with ``level`` (the nominal level needed),
    each of ``names`` with ``_lower`` and ``_upper``, and for the first of them the
    difference in percent to the reference and to the best method (``_vs_reference``,
    ``_vs_best``) with the interval of the paired difference. ``reached`` is the share of
    replicates whose sweep contains the target. A method whose sweep does not contain it in
    the data, or in fewer than ``min_reached`` of the replicates, has no values.
    """
    methods = list(replicates.point)
    if reference is not None and reference not in methods:
        raise ValueError(f"The reference {reference!r} is not among the methods.")
    taus = np.asarray(replicates.taus, dtype=float)
    main = names[0]
    value: dict[str, dict[str, float]] = {}
    draws: dict[str, dict[str, np.ndarray]] = {}
    usable: dict[str, bool] = {}
    reached: dict[str, float] = {}
    for m in methods:
        point, sample = replicates.point[m], replicates.draws[m]
        value[m] = {"level": float(bootstrap.at_fill_rate(point["fill_rate"], taus, target))}
        draws[m] = {"level": bootstrap.at_fill_rate(sample["fill_rate"], taus, target)}
        for name in names:
            value[m][name] = float(bootstrap.at_fill_rate(point["fill_rate"], point[name], target))
            draws[m][name] = bootstrap.at_fill_rate(sample["fill_rate"], sample[name], target)
        reached[m] = float(np.isfinite(draws[m]["level"]).mean())
        usable[m] = bool(np.isfinite(value[m]["level"]) and reached[m] >= min_reached)
    within = {m: value[m][main] for m in methods if usable[m]}
    bases = {"best": min(within, key=within.get) if within else None}
    if reference is not None:
        bases["reference"] = reference

    nan = float("nan")
    rows = []
    for m in methods:
        row: dict[str, object] = {
            "method": m,
            "group": group_of(m),
            "target": target,
            "reached": reached[m],
            "level": value[m]["level"] if usable[m] and is_forecast(m) else nan,
        }
        for name in names:
            low, high = (
                _interval(draws[m][name], replicates.confidence) if usable[m] else (nan,) * 2
            )
            row.update(
                {
                    name: value[m][name] if usable[m] else nan,
                    f"{name}_lower": low,
                    f"{name}_upper": high,
                }
            )
        for kind, base in bases.items():
            estimate = low = high = nan
            if usable[m] and base is not None and usable[base]:
                estimate, low, high = _relative(
                    draws[m][main],
                    draws[base][main],
                    value[m][main],
                    value[base][main],
                    replicates.confidence,
                )
            row.update(
                {
                    f"{main}_vs_{kind}": estimate,
                    f"{main}_vs_{kind}_lower": low,
                    f"{main}_vs_{kind}_upper": high,
                }
            )
        rows.append(row)
    table = pd.DataFrame(rows).set_index("method")
    return table.sort_values(main, kind="stable", na_position="last")


def curves(
    replicates: Replicates,
    grid: Sequence[float],
    reference: str | None = None,
    min_reached: float = 0.9,
) -> pd.DataFrame:
    """The frontier: :func:`read_at` at every fill rate of ``grid``, a row per method and rate."""
    frames = [read_at(replicates, float(t), reference, READ, min_reached) for t in grid]
    return pd.concat([frame.reset_index() for frame in frames], ignore_index=True)


def pinball_table(replicates: Replicates, reference: str | None = None) -> pd.DataFrame:
    """Pinball loss averaged over the levels, per forecasting method, with intervals.

    Columns ``pinball`` with ``_lower`` and ``_upper`` and, with a reference, the difference
    to it in percent (``pinball_vs_reference``) with the interval of the paired difference.
    """
    methods = [m for m in replicates.point if is_forecast(m)]
    rows = []
    for m in methods:
        value, draws = (
            float(replicates.point[m]["mean_pinball"]),
            replicates.draws[m]["mean_pinball"],
        )
        low, high = _interval(draws, replicates.confidence)
        row = {"method": m, "pinball": value, "pinball_lower": low, "pinball_upper": high}
        if reference is not None and reference in methods:
            estimate, low, high = _relative(
                draws,
                replicates.draws[reference]["mean_pinball"],
                value,
                float(replicates.point[reference]["mean_pinball"]),
                replicates.confidence,
            )
            row.update(
                {
                    "pinball_vs_reference": estimate,
                    "pinball_vs_reference_lower": low,
                    "pinball_vs_reference_upper": high,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def _cost(metrics: Mapping[str, np.ndarray], ratio: float) -> np.ndarray:
    return metrics["stock_value"] + ratio * metrics["lost_value"]


def cost_sweep(
    choose: Replicates,
    score: Replicates,
    ratios: Sequence[float],
    reference: str | None = None,
) -> pd.DataFrame:
    """For each cost ratio, each method at the service level that was cheapest on ``choose``.

    A ratio is the cost of one lost unit over the cost of holding one unit for a day. For
    every ratio and method the level with the lowest cost on ``choose`` is taken and paid
    for on ``score``, so with two different parts the choice is made before the outcome is
    known. Pass the same replicates twice for the choice in hindsight.

    One row per ratio and method:

    * ``critical_ratio``: ``ratio / (1 + ratio)``, the level the newsvendor rule names;
    * ``level``: the level chosen; ``at_edge`` if it is the lowest or highest of the sweep,
      so the cheapest level may lie outside it;
    * ``cost`` with ``_lower`` and ``_upper``, in units of the daily holding rate, and
      ``fill_rate`` at that level;
    * ``cost_vs_reference`` and ``cost_vs_best``: the difference in percent, each method at
      its own level, with the interval of the paired difference;
    * ``hindsight_gap``: how much dearer the chosen level is than the level that turned out
      cheapest on ``score``, in percent;
    * ``newsvendor_gap``: how much dearer the level named by the newsvendor rule is than the
      chosen one, in percent with an interval. Only where that level is one of the sweep.
    """
    methods = [m for m in choose.point if m in score.point]
    if reference is not None and reference not in methods:
        raise ValueError(f"The reference {reference!r} is not among the methods.")
    if tuple(choose.taus) != tuple(score.taus):
        raise ValueError("Both parts must have the same service levels.")
    taus = np.asarray(score.taus, dtype=float)
    nan = float("nan")
    rows = []
    for ratio in ratios:
        ratio = float(ratio)
        if ratio <= 0:
            raise ValueError("A cost ratio must be positive.")
        critical = ratio / (1.0 + ratio)
        named = np.flatnonzero(np.isclose(taus, critical, atol=1e-3))
        level = {m: int(np.nanargmin(_cost(choose.point[m], ratio))) for m in methods}
        value = {m: float(_cost(score.point[m], ratio)[level[m]]) for m in methods}
        draws = {m: _cost(score.draws[m], ratio)[:, level[m]] for m in methods}
        bases = {"best": min(value, key=value.get)}
        if reference is not None:
            bases["reference"] = reference
        for m in methods:
            on_score = _cost(score.point[m], ratio)
            all_draws = _cost(score.draws[m], ratio)
            low, high = _interval(draws[m], score.confidence)
            row: dict[str, object] = {
                "ratio": ratio,
                "critical_ratio": critical,
                "method": m,
                "group": group_of(m),
                "level": float(taus[level[m]]) if is_forecast(m) else nan,
                "setting": level[m],
                "at_edge": level[m] in (0, len(taus) - 1),
                "cost": value[m],
                "cost_lower": low,
                "cost_upper": high,
                "fill_rate": float(score.point[m]["fill_rate"][level[m]]),
            }
            for kind, base in bases.items():
                estimate, low, high = _relative(
                    draws[m], draws[base], value[m], value[base], score.confidence
                )
                row.update(
                    {
                        f"cost_vs_{kind}": estimate,
                        f"cost_vs_{kind}_lower": low,
                        f"cost_vs_{kind}_upper": high,
                    }
                )
            best = int(np.nanargmin(on_score))
            row["hindsight_gap"] = 100.0 * (value[m] / float(on_score[best]) - 1.0)
            gap = (nan, nan, nan)
            if len(named) and is_forecast(m):
                k = int(named[0])
                gap = _relative(
                    all_draws[:, k], draws[m], float(on_score[k]), value[m], score.confidence
                )
            row["newsvendor_gap"], row["newsvendor_gap_lower"], row["newsvendor_gap_upper"] = gap
            rows.append(row)
    return pd.DataFrame(rows)


def fixed_service(
    choose: Replicates,
    score: Replicates,
    targets: Sequence[float],
    holding_rate: float,
    stockout_margin: float,
    reference: str | None = None,
) -> pd.DataFrame:
    """Each method at the level that reaches a fill rate on ``choose``, scored on ``score``.

    :func:`read_at` reads a method where its sweep reaches a fill rate on the part it is
    scored on: a look back. Here the level is named before the period. For every target and
    method the lowest level of the sweep whose fill rate on ``choose`` is at least the
    target is taken, in the data as it is, and kept for ``score``. Nothing of ``score``
    chooses anything, so with two different parts the fill rate reached may miss the
    target either way. Pass the same replicates twice for the choice in hindsight.

    The intervals cover the draw of items and weeks of ``score`` with the level held
    fixed. They do not cover the choice: another draw of ``choose`` could name another
    level.

    One row per target and method:

    * ``chosen``: whether a level of the sweep reaches the target on ``choose``. Without
      one the row has no values: nothing is extrapolated;
    * ``level`` (NaN for an ordering rule) and ``setting``, its position in the sweep;
      ``at_edge`` if it is the lowest level of the sweep, so a lower one might do;
    * ``fill_rate_chosen``: the fill rate at that level on ``choose``;
    * ``fill_rate`` on ``score``, with ``_lower`` and ``_upper``;
    * ``fill_rate_vs_target``: that fill rate less the target, in points, with its
      interval. Below zero the target was missed;
    * ``stock_value``, ``days_of_supply`` and ``cost``, each with an interval. The cost
      is ``holding_rate`` times the stock value plus ``stockout_margin`` times the lost
      sales value, per day;
    * ``level_needed``: the level at which the sweep of ``score`` reaches the target, by
      interpolation. Known after the fact only, and NaN outside the sweep;
    * with a reference, at each method's own level and paired: ``fill_rate_vs_reference``
      in points, ``stock_value_vs_reference`` and ``cost_vs_reference`` in percent.
    """
    methods = [m for m in choose.point if m in score.point]
    if reference is not None and reference not in methods:
        raise ValueError(f"The reference {reference!r} is not among the methods.")
    if tuple(choose.taus) != tuple(score.taus):
        raise ValueError("Both parts must have the same service levels.")
    if holding_rate <= 0 or stockout_margin <= 0:
        raise ValueError("Both cost rates must be positive.")
    taus = np.asarray(score.taus, dtype=float)
    nan = float("nan")

    def cost(metrics: Mapping[str, np.ndarray]) -> np.ndarray:
        return holding_rate * metrics["stock_value"] + stockout_margin * metrics["lost_value"]

    rows = []
    for target in targets:
        target = float(target)
        if not 0.0 < target <= 1.0:
            raise ValueError("A target must be a fill rate in (0, 1].")
        level: dict[str, int | None] = {}
        for m in methods:
            reaches = np.flatnonzero(choose.point[m]["fill_rate"] >= target)
            level[m] = int(reaches[0]) if len(reaches) else None
        for m in methods:
            k = level[m]
            row: dict[str, object] = {
                "target": target,
                "method": m,
                "group": group_of(m),
                "chosen": k is not None,
                "level": float(taus[k]) if k is not None and is_forecast(m) else nan,
                "setting": k if k is not None else -1,
                "at_edge": k == 0,
                "fill_rate_chosen": float(choose.point[m]["fill_rate"][k])
                if k is not None
                else nan,
            }
            point, draws = score.point[m], score.draws[m]
            values = {
                "fill_rate": (point["fill_rate"], draws["fill_rate"]),
                "stock_value": (point["stock_value"], draws["stock_value"]),
                "days_of_supply": (point["days_of_supply"], draws["days_of_supply"]),
                "cost": (cost(point), cost(draws)),
            }
            for name, (on_data, on_draws) in values.items():
                low, high = (
                    _interval(on_draws[:, k], score.confidence) if k is not None else (nan,) * 2
                )
                row.update(
                    {
                        name: float(on_data[k]) if k is not None else nan,
                        f"{name}_lower": low,
                        f"{name}_upper": high,
                    }
                )
            for edge in ("", "_lower", "_upper"):
                row[f"fill_rate_vs_target{edge}"] = 100.0 * (row[f"fill_rate{edge}"] - target)
            needed = float(bootstrap.at_fill_rate(point["fill_rate"], taus, target))
            row["level_needed"] = needed if is_forecast(m) else nan
            if reference is not None:
                base = level[reference]
                both = k is not None and base is not None
                estimate = low = high = nan
                if both:
                    other, other_draws = score.point[reference], score.draws[reference]
                    gap = draws["fill_rate"][:, k] - other_draws["fill_rate"][:, base]
                    estimate = 100.0 * float(point["fill_rate"][k] - other["fill_rate"][base])
                    low, high = (100.0 * edge for edge in _interval(gap, score.confidence))
                row.update(
                    {
                        "fill_rate_vs_reference": estimate,
                        "fill_rate_vs_reference_lower": low,
                        "fill_rate_vs_reference_upper": high,
                    }
                )
                for name in ("stock_value", "cost"):
                    estimate = low = high = nan
                    if both:
                        on_data, on_draws = values[name]
                        base_data = cost(other) if name == "cost" else other[name]
                        base_draws = cost(other_draws) if name == "cost" else other_draws[name]
                        estimate, low, high = _relative(
                            on_draws[:, k],
                            base_draws[:, base],
                            float(on_data[k]),
                            float(base_data[base]),
                            score.confidence,
                        )
                    row.update(
                        {
                            f"{name}_vs_reference": estimate,
                            f"{name}_vs_reference_lower": low,
                            f"{name}_vs_reference_upper": high,
                        }
                    )
            rows.append(row)
    return pd.DataFrame(rows)


RULES = ("newsvendor", "interval")  # the rules of :func:`level_rules`


def holding_days(ratio: float, level):
    """The days of holding per unit left over at which the newsvendor rule names ``level``.

    The newsvendor rule with ``days`` of holding names ``ratio / (ratio + days)``. This is
    its inverse, ``ratio * (1 - level) / level``.
    """
    level = np.asarray(level, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        days = ratio * (1.0 - level) / level
    return float(days) if days.ndim == 0 else days


def _level_pieces(
    choose: Replicates,
    score: Replicates,
    ratios: Sequence[float],
    lead_time: int,
    review_period: int,
    methods: Sequence[str] | None,
):
    """What :func:`level_rules` and :func:`level_summary` share: per ratio and method, the
    level chosen, the fitted level, and each rule's level of the sweep with its cost gap."""
    known = [m for m in choose.point if m in score.point and is_forecast(m)]
    methods = known if methods is None else [m for m in methods if m in known]
    if not methods:
        raise ValueError("No forecasting method is in both parts.")
    if tuple(choose.taus) != tuple(score.taus):
        raise ValueError("Both parts must have the same service levels.")
    if lead_time < 0 or review_period < 1:
        raise ValueError("The lead time cannot be negative and the review period is at least 1.")
    taus = np.asarray(score.taus, dtype=float)
    protection = int(lead_time) + int(review_period)
    # A rule is inside the sweep up to half a step beyond its first and last level.
    low_edge = taus[0] - 0.5 * (taus[1] - taus[0])
    high_edge = taus[-1] + 0.5 * (taus[-1] - taus[-2])
    for ratio in ratios:
        ratio = float(ratio)
        if ratio <= 0:
            raise ValueError("A cost ratio must be positive.")
        named = {"newsvendor": ratio / (1.0 + ratio), "interval": ratio / (ratio + protection)}
        for m in methods:
            on_choose = _cost(choose.point[m], ratio)
            chosen = int(np.nanargmin(on_choose))
            on_score, draws = _cost(score.point[m], ratio), _cost(score.draws[m], ratio)
            piece = {
                "taus": taus,
                "protection": protection,
                "named": named,
                "chosen": chosen,
                "fitted": float(fitted_level(taus, on_choose)),
                "fitted_draws": fitted_level(taus, _cost(choose.draws[m], ratio)),
                "step": {},
                "gap": {},
                "gap_draws": {},
            }
            for name, level in named.items():
                inside = low_edge <= level <= high_edge
                k = int(np.argmin(np.abs(taus - level))) if inside else None
                piece["step"][name] = k
                if k is not None:
                    piece["gap"][name] = 100.0 * (float(on_score[k] / on_score[chosen]) - 1.0)
                    piece["gap_draws"][name] = 100.0 * (draws[:, k] / draws[:, chosen] - 1.0)
            yield ratio, m, piece


def fitted_level(taus: Sequence[float], cost: np.ndarray) -> np.ndarray:
    """The cheapest level between the levels of a sweep.

    ``cost`` has the levels on its last axis. A parabola is put through the cheapest level
    and its two neighbours, and the level where it is lowest is returned: at most half a
    step from the cheapest level. NaN where the cheapest level is the first or the last of
    the sweep, since the cost may fall further outside it.
    """
    taus = np.asarray(taus, dtype=float)
    cost = np.asarray(cost, dtype=float)
    if len(taus) < 3 or cost.shape[-1] != len(taus):
        raise ValueError("cost needs one value per level, for at least three levels.")
    cheapest = np.nanargmin(cost, axis=-1)
    inside = (cheapest > 0) & (cheapest < len(taus) - 1)
    k = np.where(inside, cheapest, 1)

    def at(index: np.ndarray) -> np.ndarray:
        return np.take_along_axis(cost, index[..., None], axis=-1)[..., 0]

    left, right = taus[k] - taus[k - 1], taus[k] - taus[k + 1]
    down_left, down_right = at(k) - at(k - 1), at(k) - at(k + 1)
    top = left**2 * down_right - right**2 * down_left
    bottom = left * down_right - right * down_left
    with np.errstate(divide="ignore", invalid="ignore"):
        vertex = taus[k] - 0.5 * top / bottom
    return np.where(inside & (bottom != 0), vertex, np.nan)


def level_rules(
    choose: Replicates,
    score: Replicates,
    ratios: Sequence[float],
    lead_time: int,
    review_period: int = 1,
    methods: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The service level each method takes at a cost ratio, next to two rules that name one.

    The newsvendor rule names ``ratio / (1 + ratio)``: a unit left over costs one day of
    holding. It is exact for one period with no lead time, and for backorders. With lost
    sales and a lead time the cost of an order-up-to level lies between the costs of two
    backorder systems (Huh, Janakiraman, Muckstadt and Rusmevichientong 2009, lemma 5). The
    lower of the two has its cheapest level at ``ratio / (ratio + lead time + 1)``. With a
    daily review that is ``ratio / (ratio + protection interval)``, the **interval rule**
    here: a unit left over costs one day of holding for every day of the protection
    interval. It is a rule to test, not a result of that paper.

    Args:
        choose: The replicates of the part on which each level is chosen.
        score: The replicates of the part on which the rules are paid for.
        ratios: Costs of a lost unit over the cost of holding a unit for a day.
        lead_time: Days between an order and its arrival.
        review_period: Days between two orders.
        methods: Forecasting methods to report. Default: all of both parts.

    One row per ratio and method:

    * ``newsvendor`` and ``interval_rule``: the level each rule names;
    * ``level``: the level of the sweep that is cheapest on ``choose``, ``at_edge`` if it
      is the first or last one, and ``coverage`` and ``stockout_days``: the share of
      forecasts not exceeded and the share of item-days with a lost sale at that level;
    * ``fitted_level`` (:func:`fitted_level`) with ``_lower`` and ``_upper``, and
      ``inside``: the share of replicates whose cheapest level is not at an edge;
    * ``holding_days`` with ``_lower`` and ``_upper``: the days of holding a unit left
      over would have to cost for the newsvendor rule to name the fitted level,
      ``ratio * (1 - level) / level``. The newsvendor rule says 1, the interval rule the
      protection interval;
    * ``newsvendor_step`` and ``interval_step``: the level of the sweep nearest to each
      rule, NaN where the rule lies more than half a step outside the sweep;
    * ``newsvendor_gap`` and ``interval_gap`` with ``_lower`` and ``_upper``: how much
      dearer that level is on ``score`` than the level chosen on ``choose``, in percent
      with the interval of the paired difference. Zero where the two are the same level.
    """
    rows = []
    for ratio, m, piece in _level_pieces(choose, score, ratios, lead_time, review_period, methods):
        taus, chosen = piece["taus"], piece["chosen"]
        low, high = _interval(piece["fitted_draws"], choose.confidence)
        fitted = piece["fitted"]
        row: dict[str, object] = {
            "ratio": ratio,
            "method": m,
            "group": group_of(m),
            "protection_interval": piece["protection"],
            "newsvendor": piece["named"]["newsvendor"],
            "interval_rule": piece["named"]["interval"],
            "level": float(taus[chosen]),
            "at_edge": chosen in (0, len(taus) - 1),
            "coverage": float(choose.point[m]["coverage"][chosen]),
            "stockout_days": 1.0 - float(choose.point[m]["stockout_free_days"][chosen]),
            "fitted_level": fitted,
            "fitted_level_lower": low,
            "fitted_level_upper": high,
            "inside": float(np.isfinite(piece["fitted_draws"]).mean()),
            "holding_days": holding_days(ratio, fitted),
            # A higher level means fewer days, so the ends of the interval swap.
            "holding_days_lower": holding_days(ratio, high),
            "holding_days_upper": holding_days(ratio, low),
        }
        for name in RULES:
            k = piece["step"][name]
            gap = (float("nan"),) * 3
            if k is not None:
                gap = _interval(piece["gap_draws"][name], score.confidence)
                gap = (piece["gap"][name], *gap)
            row[f"{name}_step"] = float("nan") if k is None else float(taus[k])
            row[f"{name}_gap"], row[f"{name}_gap_lower"], row[f"{name}_gap_upper"] = gap
        rows.append(row)
    return pd.DataFrame(rows)


def level_summary(
    choose: Replicates,
    score: Replicates,
    ratios: Sequence[float],
    lead_time: int,
    review_period: int = 1,
    methods: Sequence[str] | None = None,
) -> pd.DataFrame:
    """:func:`level_rules` over all the ratios: one row per method.

    * ``holding_days`` with ``_lower`` and ``_upper``: the median, over the ratios whose
      cheapest level on ``choose`` is not at an edge of the sweep, of the days of holding
      the level implies; ``fitted_ratios`` is how many ratios that is. In a replicate the
      median is over the ratios that are inside the sweep there.
    * ``newsvendor_gap`` and ``interval_gap`` with ``_lower`` and ``_upper``: the mean,
      over the ratios at which the rule lies inside the sweep, of how much dearer its level
      is on ``score`` than the level chosen on ``choose``, in percent. ``newsvendor_ratios``
      and ``interval_ratios`` are how many ratios that is. The two rules are inside the
      sweep at different ratios, so their gaps are not means over the same cases.
    """
    collected: dict[str, dict[str, list]] = {}
    protection = 0
    for ratio, m, piece in _level_pieces(choose, score, ratios, lead_time, review_period, methods):
        own = collected.setdefault(m, {"days": [], "day_draws": [], **{n: [] for n in RULES}})
        protection = piece["protection"]
        own["days"].append(holding_days(ratio, piece["fitted"]))
        own["day_draws"].append(holding_days(ratio, piece["fitted_draws"]))
        for name in RULES:
            if piece["step"][name] is not None:
                own[name].append((piece["gap"][name], piece["gap_draws"][name]))
    nan = float("nan")
    rows = []
    for m, own in collected.items():
        days = np.asarray(own["days"], dtype=float)
        fitted = int(np.isfinite(days).sum())
        row: dict[str, object] = {
            "method": m,
            "group": group_of(m),
            "protection_interval": protection,
            "fitted_ratios": fitted,
            "holding_days": nan,
            "holding_days_lower": nan,
            "holding_days_upper": nan,
        }
        if fitted:
            draws = np.stack(own["day_draws"], axis=1)
            some = np.isfinite(draws).any(axis=1)
            low, high = _interval(np.nanmedian(draws[some], axis=1), choose.confidence)
            row.update(
                holding_days=float(np.nanmedian(days)),
                holding_days_lower=low,
                holding_days_upper=high,
            )
        for name in RULES:
            cases = own[name]
            gap = (nan, nan, nan)
            if cases:
                mean_draws = np.mean([draws for _, draws in cases], axis=0)
                gap = (float(np.mean([value for value, _ in cases])),)
                gap += _interval(mean_draws, score.confidence)
            row[f"{name}_ratios"] = len(cases)
            row[f"{name}_gap"], row[f"{name}_gap_lower"], row[f"{name}_gap_upper"] = gap
        rows.append(row)
    return pd.DataFrame(rows)


def tradeoff(
    replicates: Replicates,
    holding_rate: float,
    stockout_margin: float,
    choose: Replicates | None = None,
) -> pd.DataFrame:
    """Every method at every service level: the fill rate it reaches and its cost per day.

    The cost is ``holding_rate`` times the stock value plus ``stockout_margin`` times the
    lost sales value, per day. The rows of one method, in the order of its levels, are its
    trade-off curve: a higher level holds more stock and loses fewer sales.

    Args:
        replicates: From :func:`resample`.
        holding_rate: Cost of holding a unit for a day, as a fraction of its price.
        stockout_margin: Cost of a lost unit, as a fraction of its price.
        choose: The replicates of the part on which each method's level is chosen.
            Default: ``replicates``, so the choice is made in hindsight.

    Returns:
        One row per method and level: ``method``, ``group``, ``level`` (NaN for an ordering
        rule), ``setting`` (the position in the sweep), ``fill_rate`` and ``cost``, each
        with ``_lower`` and ``_upper``, ``holding_cost`` and ``lost_cost`` (the two parts of
        the cost), ``cheapest`` (the level with the lowest cost here) and ``chosen`` (the
        level with the lowest cost on ``choose``).
    """
    if holding_rate <= 0 or stockout_margin <= 0:
        raise ValueError("Both cost rates must be positive.")
    choose = replicates if choose is None else choose
    if tuple(choose.taus) != tuple(replicates.taus):
        raise ValueError("Both parts must have the same service levels.")
    taus = np.asarray(replicates.taus, dtype=float)

    def cost(metrics: Mapping[str, np.ndarray]) -> np.ndarray:
        return holding_rate * metrics["stock_value"] + stockout_margin * metrics["lost_value"]

    rows = []
    for method, point in replicates.point.items():
        draws = replicates.draws[method]
        value, value_draws = cost(point), cost(draws)
        cheapest = int(np.nanargmin(value))
        chosen = int(np.nanargmin(cost(choose.point[method]))) if method in choose.point else -1
        for k, tau in enumerate(taus):
            low, high = _interval(value_draws[:, k], replicates.confidence)
            fill_low, fill_high = _interval(draws["fill_rate"][:, k], replicates.confidence)
            rows.append(
                {
                    "method": method,
                    "group": group_of(method),
                    "level": float(tau) if is_forecast(method) else float("nan"),
                    "setting": k,
                    "fill_rate": float(point["fill_rate"][k]),
                    "fill_rate_lower": fill_low,
                    "fill_rate_upper": fill_high,
                    "cost": float(value[k]),
                    "cost_lower": low,
                    "cost_upper": high,
                    "holding_cost": float(holding_rate * point["stock_value"][k]),
                    "lost_cost": float(stockout_margin * point["lost_value"][k]),
                    "cheapest": k == cheapest,
                    "chosen": k == chosen,
                }
            )
    return pd.DataFrame(rows)


def spearman(first: pd.Series, second: pd.Series) -> tuple[int, float]:
    """How many methods have both values, and the rank correlation of the two across them."""
    both = pd.concat([first, second], axis=1, join="inner").dropna()
    if len(both) < 3:
        return len(both), float("nan")
    return len(both), float(both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank()))


def rank_agreement(
    pinball: pd.DataFrame, frontier: pd.DataFrame, sweep: pd.DataFrame
) -> pd.DataFrame:
    """Whether the forecast ranking carries over to the decision, along the frontier and the costs.

    Spearman rank correlation, across the forecasting methods, of the pinball loss with the
    stock held at each fill rate of ``frontier`` and with the cost at each ratio of ``sweep``.
    """
    loss = pinball["pinball"]
    rows = []
    for target, frame in frontier.groupby("target"):
        n, rho = spearman(loss, frame.set_index("method")["stock_value"])
        rows.append(
            {"against": "stock at a fill rate", "at": float(target), "methods": n, "rho": rho}
        )
    for ratio, frame in sweep.groupby("ratio"):
        n, rho = spearman(loss, frame.set_index("method")["cost"])
        rows.append({"against": "cost at a ratio", "at": float(ratio), "methods": n, "rho": rho})
    return pd.DataFrame(rows)


def by_segment(
    cells: CellSums,
    labels: Sequence[str],
    target: float | None = None,
    reference: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    min_reached: float = 0.9,
    order: Sequence[str] | None = None,
    at_level: float = 0.85,
) -> pd.DataFrame:
    """The comparison inside each segment of items, such as a demand pattern.

    Args:
        cells: Totals of a backtest run.
        labels: The segment of each item, in the order of the items of ``cells``.
        target: The fill rate, reached inside the segment, at which stock is compared.
            Default: in each segment the fill rate the reference reaches there at the
            service level nearest ``at_level``. One fill rate for all segments rarely works:
            at the same service level a smooth item is served far better than a lumpy one,
            so a rate inside the sweep of one segment lies outside that of another.
        reference: The method the others are compared with.
        order: Segments to report, in this order. Default: all, sorted.
        at_level: See ``target``.

    One row per segment and method with ``n_items``, ``demand_share`` (the segment's share
    of units asked for), the columns of :func:`read_at` and those of :func:`pinball_table`.
    Items and weeks are resampled inside the segment.
    """
    labels = np.asarray(labels)
    if labels.shape != (cells.shared["scored"].shape[1],):
        raise ValueError("labels must have one entry per item.")
    if target is None and reference is None:
        raise ValueError("Give a target fill rate, or a reference method to take it from.")
    middle = int(np.argmin(np.abs(np.asarray(cells.taus, dtype=float) - at_level)))
    total = cells.shared["demand"].sum()
    frames = []
    for segment in order if order is not None else sorted(set(labels.tolist())):
        keep = labels == segment
        if not keep.any():
            continue
        part = select_items(cells, keep)
        replicates = resample(part, n_boot, seed, confidence)
        aim = target
        if aim is None:
            aim = float(replicates.point[reference]["fill_rate"][middle])
            if not np.isfinite(aim):
                continue  # no demand in the segment: the reference reaches no fill rate there
        table = read_at(replicates, aim, reference, READ, min_reached)
        table = table.join(pinball_table(replicates, reference))
        table.insert(
            0, "demand_share", part.shared["demand"].sum() / total if total > 0 else np.nan
        )
        table.insert(0, "n_items", int(keep.sum()))
        table.insert(0, "segment", segment)
        frames.append(table.reset_index())
    if not frames:
        raise ValueError("No segment has demand in the scored days.")
    return pd.concat(frames, ignore_index=True)


def choose_by_segment(
    cells: CellSums, labels: Sequence[str], candidates: Sequence[str] | None = None
) -> dict[str, str]:
    """The candidate with the lowest mean pinball loss in each segment of items.

    Returns segment -> method. ``candidates`` defaults to every forecasting method of
    ``cells``. A segment where no candidate has a score gets the best method over all items.
    """
    labels = np.asarray(labels)
    candidates = [m for m in (candidates or cells.methods) if m in cells.methods and is_forecast(m)]
    if not candidates:
        raise ValueError("No forecasting method to choose from.")

    def loss(part: CellSums) -> dict[str, float]:
        scored = part.shared["scored"].sum()
        return {
            m: float((part.methods[m]["pinball"].sum(axis=(1, 2)) / scored).mean())
            if scored > 0
            else float("nan")
            for m in candidates
        }

    overall = loss(cells)
    fallback = min(overall, key=overall.get)
    choice = {}
    for segment in sorted(set(labels.tolist())):
        inside = loss(select_items(cells, labels == segment))
        known = {m: value for m, value in inside.items() if np.isfinite(value)}
        choice[segment] = min(known, key=known.get) if known else fallback
    return choice


def with_composite(
    cells: CellSums, labels: Sequence[str], choice: Mapping[str, str], name: str = COMPOSITE
) -> CellSums:
    """``cells`` with one more method: for each item, the method ``choice`` names for its segment.

    A segment that ``choice`` does not know raises an error: the choice has to be made
    before the items are seen.
    """
    labels = np.asarray(labels)
    missing = sorted(set(labels.tolist()) - set(choice))
    if missing:
        raise ValueError(f"No method chosen for the segments {missing}.")
    template = next(iter(cells.methods.values()))
    sums = {key: np.zeros_like(values) for key, values in template.items()}
    for segment, method in choice.items():
        keep = labels == segment
        for key in sums:
            sums[key][:, :, keep] = cells.methods[method][key][:, :, keep]
    return dataclasses.replace(cells, methods={**cells.methods, name: sums})


def scenario_table(
    replicates: Mapping[str, Replicates],
    protection: Mapping[str, int],
    target: float,
    reference: str | None = None,
    base: str | None = None,
    min_reached: float = 0.9,
) -> pd.DataFrame:
    """The comparison at one fill rate in every scenario, such as another lead time.

    Args:
        replicates: Scenario -> replicates of its backtest run.
        protection: Scenario -> days in its protection interval (lead time plus review period).
        target: The fill rate at which stock is compared.
        reference: The method the others are compared with.
        base: The scenario every other one is set against. Default: the first.

    One row per scenario and method with the columns of :func:`read_at` and of
    :func:`pinball_table`, and ``stock_vs_base``: the stock of the method over its stock in
    the base scenario. ``sqrt_rule`` is what the square root of the protection interval
    would give for that ratio.
    """
    names = list(replicates)
    base = names[0] if base is None else base
    if base not in replicates:
        raise ValueError(f"The base scenario {base!r} is not among the scenarios.")
    tables = {}
    for name in names:
        table = read_at(replicates[name], target, reference, READ, min_reached)
        tables[name] = table.join(pinball_table(replicates[name], reference))
    frames = []
    for name in names:
        table = tables[name].copy()
        table["stock_vs_base"] = table["stock_value"] / tables[base]["stock_value"].reindex(
            table.index
        )
        table.insert(0, "sqrt_rule", float(np.sqrt(protection[name] / protection[base])))
        table.insert(0, "protection_interval", int(protection[name]))
        table.insert(0, "scenario", name)
        frames.append(table.reset_index())
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------------------------

PARTS = {"test": "Test period", "validation": "Validation part"}


def _percent(row: pd.Series, name: str, digits: int = 1) -> str:
    """A difference in percent with its interval, in italics when the interval holds zero."""
    if not np.isfinite(row[name]):
        return ""
    low, high = row[f"{name}_lower"], row[f"{name}_upper"]
    text = f"{row[name]:+.{digits}f}% ({low:+.{digits}f} to {high:+.{digits}f})"
    return text if low > 0 or high < 0 else f"*{text}*"


def _points(row: pd.Series, name: str, digits: int = 2) -> str:
    """A difference in points with its interval, in italics when the interval holds zero."""
    if not np.isfinite(row[name]):
        return ""
    low, high = row[f"{name}_lower"], row[f"{name}_upper"]
    text = f"{row[name]:+.{digits}f} ({low:+.{digits}f} to {high:+.{digits}f})"
    return text if low > 0 or high < 0 else f"*{text}*"


def _share(row: pd.Series, name: str) -> str:
    """A share as a percent with its interval."""
    return (
        f"{100 * row[name]:.1f}% ({100 * row[f'{name}_lower']:.1f} to"
        f" {100 * row[f'{name}_upper']:.1f})"
    )


def _service_lines(
    results: Mapping[str, object], settings: Mapping[str, object], section: int
) -> list[str]:
    """The section on a service level fixed on the validation part."""
    service, fine = results.get("service") or {}, results.get("service_fine") or {}
    reference = settings.get("reference")
    scored = "test" if "test" in service else next(iter(service))
    lines = [f"## {section}. Service fixed in advance", ""]
    lines += [
        "Section 1 reads each method where its own sweep reaches a fill rate on the period it",
        "is scored on. That is a look back: it says how much stock two forecasts need for the",
        "same service, not that a planner who names a target before the period would have",
        "reached it. Here the level is fixed on the validation part: the lowest level at which",
        "the method reaches the target there. It is kept for the test period, and nothing of",
        "the test period chooses anything.",
        "",
        "- **Fill rate on validation** is what the level gave where it was chosen: at or above",
        "  the target by construction.",
        "- **Against the target** is the fill rate on the test period less the target, in",
        "  points. Below zero the target was missed. In *italics* the interval includes zero:",
        "  the level is not shown to miss the target or to exceed it.",
        "- The intervals cover the draw of items and weeks of the test period with the level",
        "  held fixed. They do not cover the choice of the level.",
        "- At a level fixed in advance the methods reach different fill rates, so the stock",
        "  here is not stock for the same service. That is section 1.",
        "- A level marked (edge) is the lowest of its sweep: a lower one might reach the",
        "  target too.",
        "",
    ]
    table = service[scored]
    for target in dict.fromkeys(table["target"]):
        at = table[table["target"] == target]
        lines += [
            f"### {PARTS[scored]}: the level that reaches a {100 * target:g}% fill rate on the"
            " validation part",
            "",
        ]
        head = ["Method", "Level fixed", "Fill rate on validation", f"Fill rate on {scored}"]
        head += ["Against the target, points", "Stock on hand, value", "Cost per day"]
        rows = []
        for _, row in at.iterrows():
            if not row["chosen"]:
                why = "no level of the sweep reaches it on validation"
                rows.append([label_of(row["method"]), "", why] + [""] * (len(head) - 3))
                continue
            level = f"{row['level']:.2f}" if np.isfinite(row["level"]) else "–"
            rows.append(
                [
                    label_of(row["method"]),
                    level + (" (edge)" if row["at_edge"] else ""),
                    f"{100 * row['fill_rate_chosen']:.1f}%",
                    _share(row, "fill_rate"),
                    _points(row, "fill_rate_vs_target"),
                    compare._with_interval(row, "stock_value", ",.0f"),
                    compare._with_interval(row, "cost", ",.0f"),
                ]
            )
        lines += _table(head, rows) + [""]
        with_level = at[at["chosen"]]
        short = int((with_level["fill_rate_vs_target_upper"] < 0).sum())
        over = int((with_level["fill_rate_vs_target_lower"] > 0).sum())
        lines += [
            f"Of the {len(with_level)} methods with a level, {short} miss the target with an"
            f" interval clear of zero, {over} exceed it and"
            f" {len(with_level) - short - over} are not told apart from it.",
            "",
        ]
    if fine:
        table = fine[scored]
        low, high = settings.get("fine_levels") or (float("nan"),) * 2
        lines += [
            "### On a finer sweep",
            "",
            "The sweep of the backtest has few levels, so the level above can overshoot the",
            "target where it is chosen. The forecasts that `invopt constrained` stores on a",
            "fine grid of levels are replayed here with no limit, as order-up-to levels as in",
            f"the backtest, at every stored level from {low:.2f} to {high:.2f}. The level fixed"
            " is the lowest of",
            "them that reaches the target on the validation part. **Level needed** is the level",
            f"at which the same sweep reaches the target on the {PARTS[scored].lower()}: known"
            " after the fact.",
            "",
        ]
        head = ["Target", "Method", "Level fixed", "Fill rate on validation"]
        head += [f"Fill rate on {scored}"]
        head += ["Against the target, points", "Level needed", "Stock on hand, value"]
        head += ["Cost per day"]
        rows = []
        for _, row in table.iterrows():
            cells = [f"{100 * row['target']:g}%", label_of(row["method"])]
            if not row["chosen"]:
                cells += ["", "no level reaches it on validation"] + [""] * (len(head) - 4)
                rows.append(cells)
                continue
            needed = f"{row['level_needed']:.3f}" if np.isfinite(row["level_needed"]) else "–"
            cells += [
                f"{row['level']:.2f}" + (" (edge)" if row["at_edge"] else ""),
                f"{100 * row['fill_rate_chosen']:.2f}%",
                _share(row, "fill_rate"),
                _points(row, "fill_rate_vs_target"),
                needed,
                compare._with_interval(row, "stock_value", ",.0f"),
                compare._with_interval(row, "cost", ",.0f"),
            ]
            rows.append(cells)
        lines += _table(head, rows) + [""]
        others = table[table["chosen"] & (table["method"] != reference)]
        if reference is not None and "fill_rate_vs_reference" in table and len(others):
            lines += [
                f"Against {label_of(reference)}, each at its own level fixed on validation. The"
                " two aim at the same target",
                "and need not reach the same fill rate:",
                "",
            ]
            head = ["Target", "Method", "Fill rate, points", "Stock on hand", "Cost per day"]
            rows = [
                [
                    f"{100 * row['target']:g}%",
                    label_of(row["method"]),
                    _points(row, "fill_rate_vs_reference"),
                    _percent(row, "stock_value_vs_reference"),
                    _percent(row, "cost_vs_reference"),
                ]
                for _, row in others.iterrows()
            ]
            lines += _table(head, rows) + [""]
    return lines


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _frontier_lines(table: pd.DataFrame, reference: str | None) -> list[str]:
    """One fill rate of the frontier: every method, by the stock it holds there."""
    best = table["stock_value"].idxmin() if table["stock_value"].notna().any() else None
    head = ["Method", "Nominal level needed", "Stock on hand, value"]
    head += [f"vs {label_of(reference)}"] * (reference is not None)
    head += ["vs best", "Days of supply", "Days without a stockout"]
    rows = []
    for method, row in table.iterrows():
        if not np.isfinite(row["stock_value"]):
            why = f"outside the sweep (inside it in {row['reached']:.0%} of replicates)"
            rows.append([label_of(method), "", why] + [""] * (len(head) - 3))
            continue
        stock = compare._with_interval(row, "stock_value", ",.0f")
        cells = [label_of(method), f"{row['level']:.3f}" if np.isfinite(row["level"]) else "–"]
        cells += [f"**{stock}**" if method == best else stock]
        if reference is not None:
            cells += ["–" if method == reference else _percent(row, "stock_value_vs_reference")]
        cells += ["–" if method == best else _percent(row, "stock_value_vs_best")]
        cells += [f"{row['days_of_supply']:.2f}", f"{100.0 * row['stockout_free_days']:.1f}%"]
        rows.append(cells)
    return _table(head, rows)


def _matrix_lines(
    frame: pd.DataFrame,
    by: str,
    column: str,
    methods: Sequence[str],
    order: Sequence,
    digits: int = 1,
    heads: Mapping | None = None,
) -> list[str]:
    """Methods down, the values of ``by`` across, one difference with its interval per cell."""
    order = [value for value in order if value in set(frame[by])]
    head = ["Method"] + [
        (heads or {}).get(value) or (f"{value:g}" if isinstance(value, float) else str(value))
        for value in order
    ]
    rows = []
    for method in methods:
        cells = [label_of(method)]
        for value in order:
            row = frame[(frame[by] == value) & (frame["method"] == method)]
            cells.append(_percent(row.iloc[0], column, digits) if len(row) else "")
        rows.append(cells)
    return _table(head, rows)


def _not_apart(frame: pd.DataFrame, column: str) -> list[str]:
    """The methods whose paired difference to the best has an interval that holds zero."""
    low, high = frame[f"{column}_lower"], frame[f"{column}_upper"]
    tied = frame[(low <= 0) & (high >= 0) & (frame[column] != 0)]
    return [label_of(method) for method in tied["method"]]


def _tied_text(names: Sequence[str]) -> str:
    if not names:
        return "none"
    return "; ".join(names) if len(names) <= 3 else f"{len(names)} methods"


def write_report(
    path,
    results: Mapping[str, object],
    settings: Mapping[str, object],
    figures: Mapping[str, object] | None = None,
) -> None:
    """Write the decision comparison as a Markdown file.

    Args:
        path: Where to write.
        results: What ``invopt frontier`` computed. Per part (``"test"``, ``"validation"``):
            ``at`` (target -> :func:`read_at`), ``sweep`` (:func:`cost_sweep`), ``ranks``
            (:func:`rank_agreement`), ``segments`` (:func:`by_segment`), ``composite``
            (:func:`read_at` with the composite method against the single best one) and
            ``composite_pinball``, and optionally ``tradeoff`` (:func:`tradeoff`) with
            ``tradeoff_best`` (:func:`cost_sweep` at the cost ratio of ``costs``); and for
            all parts ``choice`` (segment -> method),
            ``single`` (the method the composite is set against), ``scenarios`` (part ->
            :func:`scenario_table`), and ``levels`` and ``level_summary`` (part ->
            :func:`level_rules` and :func:`level_summary` of every scenario, with a
            ``scenario`` column), and ``service`` and ``service_fine`` (part ->
            :func:`fixed_service`, on the sweep of the backtest and on a finer one).
        settings: ``reference``, ``n_boot``, ``confidence``, ``block_days``, ``targets``,
            ``segment_level``, ``highlight``, ``periods`` (part -> days), ``scenarios``
            (name -> description), ``protection`` (scenario -> days in its protection
            interval), ``oracle`` (part -> a sentence), and for the trade-off ``taus`` and
            ``costs`` (``holding_rate`` and ``stockout_margin``), and ``fine_levels``, the
            lowest and highest level of the finer sweep.
        figures: Name -> path of a figure, to link it from the file.
    """
    figures = dict(figures or {})
    reference = settings.get("reference")
    share = f"{100 * float(settings['confidence']):g}%"
    highlight = list(settings.get("highlight") or [])
    parts = [part for part in PARTS if part in results]
    main = float(settings["targets"][-1])
    lines = [
        "# Cost against service",
        "",
        "Written by `invopt frontier` from the totals kept by `invopt backtest --ml --conformal`",
        "with `--validation` and `--holdout`, and by the same runs with `--scenario`. No model",
        "is fitted here. Do not edit by hand.",
        "",
        "## How to read it",
        "",
        "- Every method is replayed through the same simulator at six service levels. A higher",
        "  level means more stock and fewer lost sales. The points of one method trace its",
        "  trade-off between stock and service.",
        "- **Stock on hand, value** is the stock at the end of an average day, at shelf price,",
        "  summed over the items. **Days of supply** is units on hand over units asked for per",
        "  day. **Days without a stockout** is the share of item-days on which no sale was lost.",
        "- Methods are set side by side at the same fill rate, read from each method's own sweep",
        "  by linear interpolation. Nothing is extrapolated: a method whose sweep does not",
        "  contain the fill rate has no value.",
        f"- Intervals are {share}, from {int(settings['n_boot']):,} replicates that draw items"
        f" and {settings['block_days']}-day blocks",
        "  with replacement. A difference between two methods is paired: both are scored on the",
        "  same replicates. A difference in *italics* has an interval that includes zero, so the",
        "  two methods are not ranked.",
        "- Anything chosen here (the service level for a cost ratio, the method for a demand",
        "  pattern) is chosen on the validation part and paid for on the test period.",
        "",
        *[f"- **{PARTS[part]}**: {settings['periods'][part]}" for part in parts],
        "",
    ]

    lines += ["## 1. The frontier: stock against fill rate", ""]
    if "frontier" in figures:
        lines += [f"![Stock against fill rate]({figures['frontier']})", ""]
    for part in parts:
        for target, table in results[part]["at"].items():
            lines += [f"### {PARTS[part]}: every method at a {100 * target:g}% fill rate", ""]
            lines += _frontier_lines(table, reference) + [""]
        if (settings.get("oracle") or {}).get(part):
            lines += [settings["oracle"][part], ""]

    costs = settings.get("costs") or {}
    if all("tradeoff" in results[part] for part in parts) and costs:
        rate, margin = float(costs["holding_rate"]), float(costs["stockout_margin"])
        lines += ["## 2. Total cost against fill rate, across the service levels", ""]
        lines += [
            "Each method at each of its six service levels: the fill rate it reaches and what it",
            "costs per day, holding cost plus the cost of lost sales. The cost setting is that of",
            f"the config: holding a unit for a day costs {100 * rate:g}% of its price and a lost"
            f" unit {100 * margin:g}%,",
            f"so a lost unit costs {margin / rate:g} times a day of holding. Section 3 varies that"
            " ratio.",
            "A higher level moves a method to the right: fewer lost sales, more stock. Where the",
            "curve turns upward the extra stock costs more than the sales it saves.",
            "",
        ]
        if "tradeoff" in figures:
            lines += [f"![Total cost against fill rate]({figures['tradeoff']})", ""]
        for part in parts:
            frame = results[part]["tradeoff"]
            levels = [f"{tau:.2f}" for tau in settings["taus"]]
            lines += [f"### {PARTS[part]}: fill rate and cost per day at each service level", ""]
            lines += [
                "In each cell: fill rate, then cost per day. In bold the level that is cheapest on",
                "the validation part. For the rule without a forecast the six columns are its six",
                "settings of cover, not service levels.",
                "",
            ]
            rows = []
            for method in highlight:
                own = frame[frame["method"] == method].sort_values("setting")
                cells = [label_of(method)]
                for _, row in own.iterrows():
                    text = f"{100 * row['fill_rate']:.1f}% · {row['cost']:,.0f}"
                    cells.append(f"**{text}**" if row["chosen"] else text)
                rows.append(cells)
            lines += _table(["Method", *levels], rows) + [""]

            best = results[part].get("tradeoff_best")
            if best is None:
                continue
            best = best.sort_values("cost")
            first = best.iloc[0]["method"]
            lines += [
                f"### {PARTS[part]}: every method at the level that is cheapest on the"
                " validation part",
                "",
            ]
            head = ["Method", "Level", "Fill rate", "Cost per day"]
            head += [f"vs {label_of(reference)}"] * (reference is not None)
            head += ["vs cheapest"]
            rows = []
            for _, row in best.iterrows():
                method = row["method"]
                level = f"{row['level']:.2f}" if np.isfinite(row["level"]) else "–"
                level += " (edge)" if row["at_edge"] else ""
                scaled = pd.Series(
                    {name: rate * row[name] for name in ("cost", "cost_lower", "cost_upper")}
                )
                cost = compare._with_interval(scaled, "cost", ",.0f")
                cells = [label_of(method), level, f"{100 * row['fill_rate']:.1f}%"]
                cells += [f"**{cost}**" if method == first else cost]
                if reference is not None:
                    cells += ["–" if method == reference else _percent(row, "cost_vs_reference")]
                cells += ["–" if method == first else _percent(row, "cost_vs_best")]
                rows.append(cells)
            lines += _table(head, rows) + [""]
        number = 3
    else:
        number = 2

    lines += [f"## {number}. The cost ratio", ""]
    lines += [
        "A cost ratio is the cost of one lost unit over the cost of holding one unit for a day.",
        "For each ratio every method takes the service level that was cheapest on the validation",
        "part. The cost is stock value plus the ratio times lost sales value, per day.",
        "",
    ]
    if "cost_ratio" in figures:
        lines += [f"![Cost against the cost ratio]({figures['cost_ratio']})", ""]
    for part in parts:
        sweep = results[part]["sweep"]
        chosen = "validation part" if part == "test" else "same part, so in hindsight"
        lines += [f"### {PARTS[part]}: the cheapest method at each ratio", ""]
        lines += [f"The service level of each method was chosen on the {chosen}.", ""]
        head = ["Ratio", "Newsvendor level", "Cheapest method", "Its level", "Fill rate"]
        head += [f"vs {label_of(reference)}"] * (reference is not None)
        head += ["Not told apart from it"]
        rows = []
        for ratio, frame in sweep.groupby("ratio"):
            best = frame.loc[frame["cost"].idxmin()]
            cells = [f"{ratio:g}", f"{best['critical_ratio']:.3f}", label_of(best["method"])]
            level = f"{best['level']:.2f}" if np.isfinite(best["level"]) else "–"
            cells += [level + (" (edge of the sweep)" if best["at_edge"] else "")]
            cells += [f"{100 * best['fill_rate']:.1f}%"]
            if reference is not None:
                cells += [_percent(best, "cost_vs_reference")]
            cells += [_tied_text(_not_apart(frame, "cost_vs_best"))]
            rows.append(cells)
        lines += _table(head, rows) + [""]
        if reference is not None and highlight:
            lines += [f"Cost against {label_of(reference)}, each method at its own level:", ""]
            shown = [m for m in highlight if m != reference]
            order = sorted(set(sweep["ratio"]))
            lines += _matrix_lines(sweep, "ratio", "cost_vs_reference", shown, order) + [""]
            lines += ["The service level each method takes:", ""]
            head = ["Method"] + [f"{ratio:g}" for ratio in order]
            rows = []
            for method in [m for m in highlight if is_forecast(m)]:
                frame = sweep[sweep["method"] == method].set_index("ratio")
                rows.append([label_of(method)] + [f"{frame.loc[r, 'level']:.2f}" for r in order])
            lines += _table(head, rows) + [""]
        named = sweep[sweep["newsvendor_gap"].notna()]
        if len(named) and highlight:
            lines += [
                "How much dearer the level named by the newsvendor rule is than the level the",
                "method takes. Zero where the two are the same level:",
                "",
            ]
            shown = [m for m in highlight if is_forecast(m)]
            order = sorted(set(named["ratio"]))
            lines += _matrix_lines(named, "ratio", "newsvendor_gap", shown, order) + [""]
        if part == "test":
            gap = sweep.groupby("method")["hindsight_gap"].max()
            lines += [
                "Choosing the level on the validation part costs little: against the level that",
                "turned out cheapest on the test period, the dearest case over all methods and"
                f" ratios is +{gap.max():.1f}%.",
                "",
            ]

    lines += [f"## {number + 1}. Does the forecast ranking carry over to the decision?", ""]
    lines += [
        "Spearman rank correlation, across the forecasting methods, of the pinball loss with",
        "the stock held at a fill rate and with the cost at a ratio. One is full agreement.",
        "",
    ]
    for part in parts:
        lines += [f"### {PARTS[part]}", ""]
        rows = []
        for _, row in results[part]["ranks"].iterrows():
            at = f"{100 * row['at']:g}%" if row["at"] < 1 else f"{row['at']:g} to 1"
            rho = f"{row['rho']:.2f}" if np.isfinite(row["rho"]) else ""
            rows.append([f"{row['against']}: {at}", f"{int(row['methods'])}", rho])
        lines += _table(["Pinball loss against", "Methods", "Rank correlation"], rows) + [""]

    level = float(settings.get("segment_level", 0.85))
    lines += [f"## {number + 2}. By demand pattern", ""]
    lines += [
        "Items are classed by their history before the part starts (Syntetos, Boylan and",
        "Croston: smooth, erratic, intermittent, lumpy). Items and weeks are resampled inside",
        "each class. At one service level a smooth item is served far better than a lumpy one,",
        "so no single fill rate lies inside the sweep of every class. Stock is compared at the"
        f" fill rate that {label_of(reference)} reaches in the class at the {level:g} level.",
        "",
    ]
    if "patterns" in figures:
        lines += [f"![By demand pattern]({figures['patterns']})", ""]
    for part in parts:
        segments = results[part]["segments"]
        order = list(dict.fromkeys(segments["segment"]))
        sizes = segments.drop_duplicates("segment").set_index("segment")
        lines += [f"### {PARTS[part]}", ""]
        rows = [
            [
                s,
                f"{int(sizes.loc[s, 'n_items']):,}",
                f"{100 * sizes.loc[s, 'demand_share']:.1f}%",
                f"{100 * sizes.loc[s, 'target']:.1f}%",
            ]
            for s in order
        ]
        head = ["Pattern", "Items", "Share of units asked for", "Fill rate compared at"]
        lines += _table(head, rows) + [""]
        shown = [m for m in highlight if m != reference]
        if reference is not None:
            lines += [f"Pinball loss against {label_of(reference)}:", ""]
            forecasts = [m for m in shown if is_forecast(m)]
            lines += _matrix_lines(segments, "segment", "pinball_vs_reference", forecasts, order)
            lines += ["", f"Stock at that fill rate against {label_of(reference)}."]
            lines += ["An empty cell means that the sweep of the method does not contain it:", ""]
            lines += _matrix_lines(segments, "segment", "stock_value_vs_reference", shown, order)
            lines += [""]
    if results.get("choice"):
        single = results.get("single")
        lines += ["### One method for all items, or one per pattern?", ""]
        lines += [
            "For each pattern the method with the lowest pinball loss on the validation part:",
            "",
        ]
        rows = [[segment, label_of(method)] for segment, method in results["choice"].items()]
        lines += _table(["Pattern", "Method chosen"], rows) + [""]
        lines += [
            "Against the single method with the lowest pinball loss on validation,"
            f" {label_of(single)}:",
            "",
        ]
        head = ["Part", "Pinball loss", f"Stock at a {100 * main:g}% fill rate"]
        rows = []
        for part in parts:
            if "composite" not in results[part]:
                continue
            loss = results[part]["composite_pinball"].loc[COMPOSITE]
            stock = results[part]["composite"].loc[COMPOSITE]
            rows.append(
                [
                    PARTS[part] + (" (chosen on it)" if part == "validation" else ""),
                    _percent(loss, "pinball_vs_reference", 2),
                    _percent(stock, "stock_value_vs_reference", 2),
                ]
            )
        lines += _table(head, rows) + [""]

    scenarios = results.get("scenarios") or {}
    if scenarios:
        lines += [f"## {number + 3}. Lead time and review period", ""]
        lines += [
            "The same methods, fitted anew for another protection interval (lead time plus",
            "review period) with the hyperparameters tuned for the default one. Stock is",
            f"compared at a {100 * main:g}% fill rate.",
            "",
            *[f"- **{name}**: {text}" for name, text in settings.get("scenarios", {}).items()],
            "",
        ]
        if "scenarios" in figures:
            lines += [f"![Lead time and review period]({figures['scenarios']})", ""]
        for part in parts:
            if part not in scenarios:
                continue
            table = scenarios[part]
            order = list(dict.fromkeys(table["scenario"]))
            lines += [f"### {PARTS[part]}", ""]
            head = ["Scenario", "Protection interval", "Method with the least stock"]
            head += [f"vs {label_of(reference)}"] * (reference is not None)
            head += ["Not told apart from it", "Rank correlation, pinball loss and stock"]
            if reference is not None:
                head += [f"{label_of(reference)}: days of supply", "its stock against the default"]
                head += ["square-root rule"]
            rows = []
            for name in order:
                frame = table[table["scenario"] == name]
                held = frame[frame["stock_value"].notna()]
                days = f"{int(frame['protection_interval'].iloc[0])} days"
                if not len(held):
                    rows.append([name, days, "none reaches it"] + [""] * (len(head) - 3))
                    continue
                best = held.loc[held["stock_value"].idxmin()]
                cells = [name, days, label_of(best["method"])]
                if reference is not None:
                    cells += [_percent(best, "stock_value_vs_reference")]
                cells += [_tied_text(_not_apart(held, "stock_value_vs_best"))]
                scored = held[held["pinball"].notna()].set_index("method")
                cells += [f"{spearman(scored['pinball'], scored['stock_value'])[1]:.2f}"]
                if reference is not None:
                    own = frame[frame["method"] == reference].iloc[0]
                    known = np.isfinite(own["stock_value"])
                    cells += [f"{own['days_of_supply']:.2f}" if known else ""]
                    cells += [f"× {own['stock_vs_base']:.2f}" if known else ""]
                    cells += [f"× {own['sqrt_rule']:.2f}"]
                rows.append(cells)
            lines += _table(head, rows) + [""]
            if reference is not None and highlight:
                shown = [m for m in highlight if m != reference]
                lines += [f"Stock against {label_of(reference)}:", ""]
                lines += _matrix_lines(table, "scenario", "stock_value_vs_reference", shown, order)
                lines += ["", f"Pinball loss against {label_of(reference)}:", ""]
                forecasts = [m for m in shown if is_forecast(m)]
                lines += _matrix_lines(table, "scenario", "pinball_vs_reference", forecasts, order)
                lines += [""]

    levels, summary = results.get("levels") or {}, results.get("level_summary") or {}
    if levels and summary:
        section = number + (4 if scenarios else 3)
        spans = dict(settings.get("protection") or {})
        names = list(dict.fromkeys(summary[parts[0]]["scenario"]))
        names = sorted(names, key=lambda name: spans.get(name, 0))  # stable: ties keep their order
        heads = {name: f"{name}: {spans[name]} days" if name in spans else name for name in names}
        lines += [f"## {section}. The service level under lost sales", ""]
        lines += [
            "Which service level is cheapest at a cost ratio, and can a formula name it? Two",
            "rules are set against the level each method takes on the validation part.",
            "",
            "- The **newsvendor rule** names `ratio / (1 + ratio)`: a unit left over costs one day",
            "  of holding. It is the rule for backorders, and for one period with no lead time.",
            "- The **interval rule** names `ratio / (ratio + protection interval)`: a unit left",
            "  over costs one day of holding for every day of the protection interval. With lost",
            "  sales and a lead time the cost of an order-up-to level lies between the costs of",
            "  two backorder systems (Huh, Janakiraman, Muckstadt and Rusmevichientong 2009,",
            "  lemma 5). Under a daily review this rule names the cheapest level of the lower of",
            "  the two. That it names the cheapest level here is a claim to test, not a result of",
            "  that paper, and the argument does not cover a review period of several days.",
            "",
            "**Days of holding implied.** For each ratio the cheapest level is located between the",
            "levels of the sweep, with a parabola through the cheapest level and its two",
            "neighbours. `ratio * (1 - level) / level` is then the days of holding per unit left",
            "over at which the newsvendor formula would name that level. The newsvendor rule says",
            "1, the interval rule the protection interval, given in the head of each column. Each",
            "cell is the median over the ratios whose cheapest level on the validation part is",
            "not at an edge of the sweep, with their number in brackets:",
            "",
        ]
        if "levels" in figures:
            lines += [f"![Days of holding implied by the level taken]({figures['levels']})", ""]
        table = summary[parts[0]]
        rows = []
        for method in dict.fromkeys(table["method"]):
            cells = [label_of(method)]
            for name in names:
                row = table[(table["scenario"] == name) & (table["method"] == method)]
                if not len(row) or not np.isfinite(row.iloc[0]["holding_days"]):
                    cells.append("")
                    continue
                row = row.iloc[0]
                cells.append(
                    f"{row['holding_days']:.1f} ({row['holding_days_lower']:.1f} to"
                    f" {row['holding_days_upper']:.1f}) [{int(row['fitted_ratios'])}]"
                )
            rows.append(cells)
        lines += _table(["Method", *heads.values()], rows) + [""]
        if reference is not None and (levels[parts[0]]["method"] == reference).any():
            own = levels[parts[0]]
            own = own[own["method"] == reference]
            lines += [
                f"The level {label_of(reference)} takes at each ratio on the validation part. In"
                " each cell: the level the",
                "interval rule names, then the level of the sweep that is cheapest:",
                "",
            ]
            rows = []
            for ratio in sorted(set(own["ratio"])):
                at = own[own["ratio"] == ratio].set_index("scenario")
                cells = [f"{ratio:g}", f"{at['newsvendor'].iloc[0]:.3f}"]
                for name in names:
                    if name not in at.index:
                        cells.append("")
                        continue
                    row = at.loc[name]
                    edge = " (edge)" if row["at_edge"] else ""
                    cells.append(f"{row['interval_rule']:.3f} · {row['level']:.2f}{edge}")
                rows.append(cells)
            lines += _table(["Ratio", "Newsvendor rule", *heads.values()], rows) + [""]
        lines += [
            "**What each rule costs.** Each rule is rounded to the nearest level of the sweep and",
            "paid for on the part named, against the level chosen on the validation part. Each",
            "cell is the mean over the ratios at which the rule lies inside the sweep; the two",
            "rules are inside it at different ratios. Below zero the rule was cheaper than the",
            "search. On the validation part no rule can be cheaper, since the level was chosen",
            "there.",
            "",
        ]
        for part in parts:
            shown = list(dict.fromkeys(summary[part]["method"]))
            for rule, label in (("interval", "interval rule"), ("newsvendor", "newsvendor rule")):
                lines += [f"{PARTS[part]}, the {label} against the level chosen on validation:", ""]
                lines += _matrix_lines(
                    summary[part], "scenario", f"{rule}_gap", shown, names, 2, heads
                )
                lines += [""]
        lines += [
            "A rule is tested only where it names a level inside the sweep, and to the nearest",
            "of its six levels. The level a rule names is a stated level: a method that misses",
            "its stated level by a different amount takes a different one.",
            "",
        ]

    if results.get("service"):
        section = number + 3 + bool(scenarios) + bool(levels and summary)
        lines += _service_lines(results, settings, section)

    lines += [
        "## What the intervals do not cover",
        "",
        "One store and one category, one year of validation and twelve weeks of test. The",
        "intervals cover the draw of items and weeks, not a model's seed or another year. The",
        "simulator replays recorded sales as demand, so demand lost to a real stockout is not",
        "in it. Costs are scenario parameters: the data has none.",
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


# ----------------------------------------------------------------------------------------
# The figures
# ----------------------------------------------------------------------------------------

# Categorical colours in the fixed order of ``notebooks/eda_style.py``.
LINE_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
GROUP_COLOURS = {**compare.COLOURS, "rule": "#666666", "composite": "#191919"}
GROUP_LABELS = {**compare.GROUP_LABELS, "rule": "Ordering rule without a forecast of the spread"}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": compare.INK,
    "axes.edgecolor": compare.MUTED,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.labelcolor": compare.INK_SECONDARY,
    "axes.labelsize": 9.5,
    "xtick.color": compare.INK_SECONDARY,
    "ytick.color": compare.INK_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": compare.GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9,
}


def line_colours(methods: Sequence[str]) -> dict[str, str]:
    """One colour per method, in the fixed order of the palette: at most five methods.

    Build it once and pass it to every figure, so that a method keeps its colour.
    """
    methods = list(dict.fromkeys(methods))
    if len(methods) > len(LINE_COLOURS):
        raise ValueError(f"At most {len(LINE_COLOURS)} methods can be told apart by colour.")
    return dict(zip(methods, LINE_COLOURS, strict=False))


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "matplotlib is needed for the figures. Install it with: pip install -e '.[ml]'"
        ) from error
    return plt


def _save(fig, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")


def plot_frontier(
    frontier: pd.DataFrame,
    path,
    methods: Sequence[str],
    reference: str,
    period: str,
    confidence: float = 0.95,
    colours: Mapping[str, str] | None = None,
) -> None:
    """Draw stock against fill rate: one line per method of ``methods``, the others in grey.

    Left, the stock each method holds. Right, the same as a difference to the reference in
    percent, which is paired and so far sharper. Bands are the intervals.

    Args:
        frontier: From :func:`curves` with that ``reference``.
        path: Where to save the PNG.
        methods: The methods to draw in colour, the reference among them.
        reference: The method of the zero line in the right panel.
        period: The days the table covers, for the title.
        confidence: Coverage of the bands, for the caption.
        colours: Method -> colour, from :func:`line_colours`. Default: by order of ``methods``.
    """
    plt = _pyplot()
    from matplotlib.lines import Line2D

    colour = dict(colours or line_colours(methods))
    colour = {method: colour[method] for method in methods}
    panels = [
        ("stock_value", "Stock on hand at the end of the day, at shelf price", 1e-3),
        ("stock_value_vs_reference", f"The same, against {label_of(reference)}", 1.0),
    ]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), layout="constrained")
        for ax, (column, title, scale) in zip(axes, panels, strict=True):
            ax.grid(True)
            for method, frame in frontier.groupby("method", sort=False):
                frame = frame.sort_values("target")
                x, y = 100.0 * frame["target"], scale * frame[column]
                if method not in colour:
                    ax.plot(x, y, color=compare.MUTED, linewidth=1.0, zorder=1)
                    continue
                if not (column.endswith("_vs_reference") and method == reference):
                    ax.fill_between(
                        x,
                        scale * frame[f"{column}_lower"],
                        scale * frame[f"{column}_upper"],
                        color=colour[method],
                        alpha=0.15,
                        linewidth=0,
                        zorder=2,
                    )
                ax.plot(x, y, color=colour[method], linewidth=2.0, zorder=3, label=label_of(method))
            ax.set_title(title, loc="left", fontsize=10.5, fontweight="semibold")
            ax.set_xlabel("Fill rate: share of units asked for that were sold")
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}%")
        axes[0].set_ylabel("Thousand dollars; lower is better")
        axes[1].set_ylabel("Difference in percent; below zero is less stock")
        axes[1].yaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
        handles, labels = axes[0].get_legend_handles_labels()
        handles.append(Line2D([], [], color=compare.MUTED, linewidth=1.0))
        labels.append("Every other method")
        fig.legend(handles, labels, loc="outside lower left", ncols=3)
        fig.suptitle(
            f"Stock needed for a fill rate, test period {period}\n"
            f"Bands are {100 * confidence:g}% intervals (items and weeks resampled); in the right"
            " panel of the paired difference",
            x=0.01,
            ha="left",
            fontsize=11.5,
            fontweight="semibold",
        )
        _save(fig, path)
        plt.close(fig)


def plot_level_rules(
    summary: pd.DataFrame,
    path,
    methods: Sequence[str],
    period: str,
    confidence: float = 0.95,
    colours: Mapping[str, str] | None = None,
    titles: Mapping[str, str] | None = None,
) -> None:
    """Draw the days of holding the chosen level implies, per scenario, against the two rules.

    One group of dots per scenario, one dot per method with its interval. A dark bar marks
    the protection interval of the scenario, which is what the interval rule says. The
    dashed line at one day is the newsvendor rule.

    Args:
        summary: From :func:`level_summary` of every scenario, with a ``scenario`` column.
        path: Where to save the PNG.
        methods: The methods to draw.
        period: The days the levels were chosen on, for the title.
        confidence: Coverage of the intervals, for the caption.
        colours: Method -> colour, from :func:`line_colours`. Default: by order of ``methods``.
        titles: Scenario -> the text under its group. Default: its name.
    """
    plt = _pyplot()
    methods = [m for m in methods if m in set(summary["method"])]
    colours = dict(colours or line_colours(methods))
    spans = summary.drop_duplicates("scenario").set_index("scenario")["protection_interval"]
    names = list(spans.sort_values(kind="stable").index)
    position = np.arange(len(names))
    width = 0.15
    reach = 0.5 * width * (len(methods) + 1)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9.5, 5.4), layout="constrained")
        ax.yaxis.grid(True)
        ax.axhline(1.0, color=compare.INK_SECONDARY, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        ax.hlines(
            spans.loc[names].to_numpy(dtype=float),
            position - reach,
            position + reach,
            color=compare.INK,
            linewidth=2.0,
            zorder=2,
        )
        for k, method in enumerate(methods):
            frame = summary[summary["method"] == method].set_index("scenario").reindex(names)
            x = position + (k - (len(methods) - 1) / 2) * width
            ax.vlines(
                x,
                frame["holding_days_lower"],
                frame["holding_days_upper"],
                color=colours[method],
                linewidth=2.0,
                zorder=3,
            )
            ax.scatter(
                x,
                frame["holding_days"],
                s=42,
                color=colours[method],
                edgecolors="white",
                linewidths=1,
                zorder=4,
                label=label_of(method),
            )
        # Under the bar of the longest interval: the dots of the short ones sit on their bars.
        ax.annotate(
            "Interval rule:\nthe protection interval",
            (position[-1] + reach, float(spans.loc[names[-1]])),
            xytext=(0, -5),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=9,
            color=compare.INK,
        )
        ax.annotate(
            "Newsvendor rule: one day",
            (position[-1] + reach, 1.0),
            xytext=(0, 5),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=compare.INK_SECONDARY,
        )
        ax.set_ylim(bottom=0.0)
        ax.set_xlim(position[0] - 0.5, position[-1] + 0.5)
        ax.set_xticks(position, [(titles or {}).get(name, name) for name in names])
        ax.set_ylabel("Days of holding per unit left over that the level taken implies")
        fig.legend(loc="outside lower left", ncols=2)
        fig.suptitle(
            "The cheapest service level, read as days of holding per unit left over\n"
            f"Levels chosen on the validation part, {period}. Dots are the median over the cost"
            f" ratios, lines {100 * confidence:g}% intervals",
            x=0.01,
            ha="left",
            fontsize=11.5,
            fontweight="semibold",
        )
        _save(fig, path)
        plt.close(fig)


def plot_cost_ratio(
    sweep: pd.DataFrame,
    path,
    methods: Sequence[str],
    reference: str,
    period: str,
    confidence: float = 0.95,
    colours: Mapping[str, str] | None = None,
) -> None:
    """Draw the cost of each method of ``methods`` against the reference, by cost ratio.

    Args:
        sweep: From :func:`cost_sweep` with that ``reference``.
        path: Where to save the PNG.
        methods: The methods to draw, the reference left out.
        reference: The method of the zero line.
        period: The days the table covers, for the title.
        confidence: Coverage of the intervals, for the caption.
        colours: Method -> colour, from :func:`line_colours`. Default: by order of ``methods``.
    """
    plt = _pyplot()
    methods = [m for m in methods if m != reference]
    colours = dict(colours or line_colours(methods))
    ratios = sorted(set(sweep["ratio"]))
    position = np.arange(len(ratios))
    width = 0.16
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9.5, 5.2), layout="constrained")
        ax.yaxis.grid(True)
        ax.axhline(0.0, color=compare.INK_SECONDARY, linewidth=1.0, zorder=1)
        for k, method in enumerate(methods):
            colour = colours[method]
            frame = sweep[sweep["method"] == method].set_index("ratio").loc[ratios]
            x = position + (k - (len(methods) - 1) / 2) * width
            ax.vlines(
                x,
                frame["cost_vs_reference_lower"],
                frame["cost_vs_reference_upper"],
                color=colour,
                linewidth=2.0,
                zorder=2,
            )
            ax.scatter(
                x,
                frame["cost_vs_reference"],
                s=42,
                color=colour,
                edgecolors="white",
                linewidths=1,
                zorder=3,
                label=label_of(method),
            )
        ax.set_xticks(position, [f"{ratio:g} to 1" for ratio in ratios])
        ax.set_xlabel("Cost of one lost unit over the cost of holding one unit for a day")
        ax.set_ylabel(f"Cost against {label_of(reference)}; below zero is cheaper")
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
        fig.legend(loc="outside lower left", ncols=2)
        fig.suptitle(
            f"Cost at each cost ratio, test period {period}\n"
            "Each method at the service level that was cheapest on the validation part; "
            f"lines are {100 * confidence:g}% intervals of the paired difference",
            x=0.01,
            ha="left",
            fontsize=11.5,
            fontweight="semibold",
        )
        _save(fig, path)
        plt.close(fig)


def plot_tradeoff(
    frames: Mapping[str, pd.DataFrame],
    path,
    methods: Sequence[str],
    title: str,
    confidence: float = 0.95,
    colours: Mapping[str, str] | None = None,
) -> None:
    """Draw total cost against fill rate: one curve per method, one point per service level.

    One panel per entry of ``frames``. The methods of ``methods`` are in colour, every other
    forecasting method is a grey line. The ringed point of a curve is the level marked
    ``chosen``, with the intervals of its fill rate and of its cost.

    Args:
        frames: Panel title -> table from :func:`tradeoff`.
        path: Where to save the PNG.
        methods: The methods to draw in colour.
        title: Title of the figure.
        confidence: Coverage of the intervals, for the legend.
        colours: Method -> colour, from :func:`line_colours`. Default: by order of ``methods``.
    """
    plt = _pyplot()
    from matplotlib.lines import Line2D

    colour = dict(colours or line_colours(methods))
    colour = {method: colour[method] for method in methods}
    # The axes are set by the forecasting methods in colour; a rule can run far outside.
    inside = pd.concat(
        [f[f["method"].isin(colour) & f["method"].map(is_forecast)] for f in frames.values()]
    )
    if inside.empty:
        inside = pd.concat(list(frames.values()))
    left, right = 100.0 * inside["fill_rate"].min() - 1.5, 100.0 * inside["fill_rate"].max() + 1.0
    span = inside["cost"].max() - inside["cost"].min()
    low, high = inside["cost"].min() - 0.12 * span, inside["cost"].max() + 0.12 * span
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(frames), figsize=(6.3 * len(frames), 5.8), layout="constrained", squeeze=False
        )
        for ax, (name, frame) in zip(axes[0], frames.items(), strict=True):
            ax.grid(True)
            for method, own in frame.groupby("method", sort=False):
                own = own.sort_values("setting")
                x, y = 100.0 * own["fill_rate"], own["cost"]
                if method not in colour:
                    if is_forecast(method):
                        ax.plot(x, y, color=compare.MUTED, linewidth=1.0, zorder=1)
                    continue
                ax.plot(
                    x,
                    y,
                    color=colour[method],
                    linewidth=2.0,
                    marker="o",
                    markersize=5.5,
                    markeredgecolor="white",
                    markeredgewidth=1.0,
                    zorder=3,
                    label=label_of(method),
                )
                mark = own[own["chosen"]]
                if len(mark):
                    row = mark.iloc[0]
                    ax.errorbar(
                        100.0 * row["fill_rate"],
                        row["cost"],
                        xerr=[
                            [100.0 * (row["fill_rate"] - row["fill_rate_lower"])],
                            [100.0 * (row["fill_rate_upper"] - row["fill_rate"])],
                        ],
                        yerr=[[row["cost"] - row["cost_lower"]], [row["cost_upper"] - row["cost"]]],
                        color=colour[method],
                        linewidth=1.2,
                        alpha=0.75,
                        zorder=2,
                    )
                    ax.scatter(
                        100.0 * row["fill_rate"],
                        row["cost"],
                        s=120,
                        facecolors="white",
                        edgecolors=colour[method],
                        linewidths=2.0,
                        zorder=4,
                    )
                if is_forecast(method) and method == next(iter(colour)):
                    for _, row in own.iterrows():
                        ax.annotate(
                            f"{row['level']:.2f}",
                            (100.0 * row["fill_rate"], row["cost"]),
                            textcoords="offset points",
                            xytext=(0, 9),
                            ha="center",
                            fontsize=8,
                            color=compare.INK_SECONDARY,
                            zorder=5,
                        )
            ax.set_xlim(left, right)
            ax.set_ylim(low, high)
            ax.set_title(name, loc="left", fontsize=10.5, fontweight="semibold")
            ax.set_xlabel("Fill rate: share of units asked for that were sold")
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}%")
            ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
        axes[0][0].set_ylabel("Total cost per day, dollars; lower is better")
        drawn = dict(zip(*axes[0][0].get_legend_handles_labels()[::-1], strict=True))
        labels = [label_of(method) for method in colour if label_of(method) in drawn]
        handles = [drawn[label] for label in labels]
        handles.append(Line2D([], [], color=compare.MUTED, linewidth=1.0))
        labels.append("Every other forecasting method")
        handles.append(
            Line2D(
                [],
                [],
                color=compare.INK_SECONDARY,
                linewidth=1.2,
                marker="o",
                markersize=9,
                markerfacecolor="white",
                markeredgewidth=2.0,
            )
        )
        labels.append(
            f"Level that is cheapest on the validation part, with {100 * confidence:g}% intervals"
        )
        fig.legend(handles, labels, loc="outside lower left", ncols=2)
        fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
        _save(fig, path)
        plt.close(fig)


def plot_panels(
    frame: pd.DataFrame,
    path,
    by: str,
    column: str,
    methods: Sequence[str],
    reference: str,
    title: str,
    panel_titles: Mapping[str, str] | None = None,
) -> None:
    """Small multiples: one panel per value of ``by``, each method's difference to the reference.

    A dot is the estimate and the line through it the interval of the paired difference.
    A method without a value in a panel is said so in words.

    Args:
        frame: Long table with ``by``, ``method`` and ``column`` with ``_lower`` and
            ``_upper``: from :func:`by_segment` or :func:`scenario_table`.
        path: Where to save the PNG.
        by: The column that splits the panels.
        column: The difference to draw, in percent.
        methods: The methods to draw, top to bottom, the reference left out.
        reference: The method of the zero line.
        title: The figure title.
        panel_titles: Value of ``by`` -> title of its panel. Default: the value.
    """
    plt = _pyplot()
    from matplotlib.lines import Line2D

    methods = [m for m in methods if m != reference]
    values = list(dict.fromkeys(frame[by]))
    position = np.arange(len(methods))[::-1]
    colours = [GROUP_COLOURS[group_of(m)] for m in methods]
    with plt.rc_context({**STYLE, "ytick.color": compare.INK}):
        fig, axes = plt.subplots(
            1,
            len(values),
            figsize=(3.4 + 2.5 * len(values), 0.42 * len(methods) + 2.5),
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for ax, value in zip(axes[0], values, strict=True):
            part = frame[frame[by] == value].set_index("method").reindex(methods)
            ax.axvline(0.0, color=compare.INK_SECONDARY, linewidth=1.0, zorder=1)
            ax.xaxis.grid(True)
            known = part[column].notna().to_numpy()
            for k in np.flatnonzero(known):
                ax.hlines(
                    position[k],
                    part[f"{column}_lower"].iloc[k],
                    part[f"{column}_upper"].iloc[k],
                    color=colours[k],
                    linewidth=2.0,
                    zorder=2,
                )
                ax.scatter(
                    part[column].iloc[k],
                    position[k],
                    s=42,
                    color=colours[k],
                    edgecolors="white",
                    linewidths=1,
                    zorder=3,
                )
            for k in np.flatnonzero(~known):
                ax.annotate(
                    "not reached",
                    xy=(0.5, position[k]),
                    xycoords=("axes fraction", "data"),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=compare.INK_SECONDARY,
                    bbox={"facecolor": ax.get_facecolor(), "edgecolor": "none", "pad": 2.0},
                    zorder=4,
                )
            ax.set_title((panel_titles or {}).get(value, str(value)), loc="left", fontsize=10)
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.set_yticks(position, [label_of(m) for m in methods])
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
            ax.spines["left"].set_visible(False)
        present = list(dict.fromkeys(group_of(m) for m in methods))
        handles = [
            Line2D([], [], color=GROUP_COLOURS[g], marker="o", markersize=6, linewidth=2)
            for g in present
        ]
        fig.legend(handles, [GROUP_LABELS[g] for g in present], loc="outside lower left", ncols=2)
        # Not a supxlabel: that is centred and runs into a legend placed outside the axes.
        fig.text(
            0.995,
            0.02,
            f"Difference to {label_of(reference)}; left of zero is better",
            ha="right",
            va="bottom",
            fontsize=9,
            color=compare.INK_SECONDARY,
        )
        fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
        _save(fig, path)
        plt.close(fig)
