"""The advisor's tools: plain functions over a :class:`~invopt.agent.workspace.Workspace`.

Every tool takes the workspace and keyword arguments and returns a small dict that goes to
the model as JSON. No tool fits a model, and none reads the test period unless the
workspace allows it. Numbers are rounded here, in the form they should be quoted in:
shares as percent, money per day.

:data:`TOOLS` holds one definition per tool (name, description, input schema, function).
:func:`call` checks the arguments against the schema, runs the tool and turns a
:class:`ToolError` into a result the model can act on. :func:`advise` runs the tools in a
fixed order: the rule the agent is judged against, and what the app shows without a key.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from invopt import bootstrap, compare, constrained
from invopt.agent.workspace import PARTS, ToolError, Workspace
from invopt.backtest import PATTERNS, unit_price
from invopt.eda import series_profile
from invopt.evaluate import summarize
from invopt.forecast import CONFORMAL_METHODS, RULE_METHODS
from invopt.policy.allocate import ARMS, Allocation, allocate, levels_at, unit_levels
from invopt.simulate import StockState, simulate, simulate_policy

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
# Quantile levels a forecast is shown at.
SHOWN_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.85, 0.90, 0.95, 0.99)
# Levels tried when a fill rate is asked for one item.
SWEEP_LEVELS = tuple(round(0.50 + 0.01 * k, 2) for k in range(50))
MAX_METHODS = 8
MAX_ROWS = 40
# Share of replicates in which a fill rate must lie inside a sweep, as in ``invopt compare``.
MIN_REACHED = 0.90

HOW = {
    "empirical_quantile": "Quantile of the item's own 3-day totals over the last 56 days.",
    "seasonal_naive": "Same days one week earlier, spread from its own past errors.",
    "ma_normal": "28-day moving average with the textbook normal safety stock.",
    "ma_normal_rmse": "28-day moving average, normal spread from its own past errors.",
    "ma_poisson": "28-day moving average as the mean of a Poisson count.",
    "ma_negbin": "28-day moving average as the mean of a negative binomial count.",
    "ma_negbin_weekday": "The same with the department's weekday pattern.",
    "croston_negbin": "Croston's method for intermittent demand, negative binomial spread.",
    "tsb_negbin": "TSB (Teunter, Syntetos, Babai): a smoothed chance of a sale times a "
    "smoothed size, negative binomial spread. The best classical baseline here.",
    "ridge_negbin": "Ridge regression on the shared feature table, pooled over items.",
    "lasso_negbin": "Lasso regression on the shared feature table, pooled over items.",
    "glm_negbin": "Poisson regression on the shared feature table, pooled over items.",
    "rf_negbin": "Random forest on the shared feature table, pooled over items.",
    "mlp_negbin": "Neural network on the shared feature table, pooled over items.",
    "lgbm_negbin": "LightGBM forecast of the mean, negative binomial on its own errors.",
    "xgb_negbin": "XGBoost forecast of the mean, negative binomial on its own errors.",
    "lgbm_quantile": "LightGBM trained on the pinball loss, one model per level.",
    "xgb_quantile": "XGBoost trained on the pinball loss, one model per level.",
    "ma_cover": "No forecast: a fixed multiple of mean demand for every item. Its six "
    "slots are multiples (0.75 to 3.0), not service levels.",
}


# ---- small helpers ------------------------------------------------------------------------


def _num(value: float, digits: int = 2) -> float | None:
    """A float rounded for display, or None where there is no value."""
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _pct(value: float, digits: int = 1) -> float | None:
    return _num(100.0 * float(value), digits)


def _spread(value: float, samples: np.ndarray, digits: int = 2, scale: float = 1.0) -> dict:
    """A value with the interval of its replicates."""
    lower, upper = bootstrap.percentile_interval(np.asarray(samples, dtype=float) * scale)
    return {
        "value": _num(value * scale, digits),
        "lower": _num(lower, digits),
        "upper": _num(upper, digits),
    }


def _date(stamp) -> str:
    return pd.Timestamp(stamp).date().isoformat()


def _known_methods(ws: Workspace, part: str) -> list[str]:
    return list(ws.cells(part).methods)


def _check_method(ws: Workspace, part: str, method: str) -> str:
    known = _known_methods(ws, part)
    if method not in known:
        raise ToolError(f"No method {method!r}. Known methods: {', '.join(known)}.")
    return method


@dataclass(frozen=True)
class _Scope:
    """The items a score is taken over."""

    mask: np.ndarray
    label: str
    key: str
    single: bool

    @property
    def n_items(self) -> int:
        return int(self.mask.sum())


def _scope(ws: Workspace, part: str, item_id: str | None, segment: str | None) -> _Scope:
    """One item, or a segment: all items, a department, or a demand class."""
    if item_id and segment:
        raise ToolError("Give item_id or segment, not both.")
    if item_id:
        column = ws.series(item_id)
        mask = np.zeros(ws.n_items, dtype=bool)
        mask[column] = True
        return _Scope(mask, f"item {ws.item_id(column)}", f"item:{column}", True)
    segment = segment or "all"
    departments = sorted(ws.subset.items["dept_id"].unique())
    if segment == "all":
        mask = np.ones(ws.n_items, dtype=bool)
        label = "all items"
    elif segment in departments:
        mask = (ws.subset.items["dept_id"] == segment).to_numpy()
        label = f"department {segment}"
    elif segment in PATTERNS:
        mask = ws.patterns(part) == segment
        label = f"{segment} items (class as known before the {part} part)"
    else:
        raise ToolError(
            f"segment must be 'all', a department ({', '.join(departments)}) or a demand "
            f"class ({', '.join(PATTERNS)}), not {segment!r}."
        )
    if not mask.any():
        raise ToolError(f"No item is in the segment {segment!r}.")
    return _Scope(mask, label, f"segment:{segment}", False)


def _measured_days(ws: Workspace, part: str, scope: _Scope) -> float:
    """Days counted in the decision metrics, which is the same number for every item."""
    return float(ws.cells(part).shared["measured"][:, scope.mask][:, 0].sum())


def _metrics(ws: Workspace, part: str, scope: _Scope, method: str) -> tuple[dict, dict]:
    """The metrics of one method over a scope: on the data, and in every replicate.

    All methods of a scope share the replicates, so differences are paired. For one item
    only the weeks are drawn.
    """
    kept = ws._kept.setdefault("metrics", {})
    if (part, scope.key, method) not in kept:
        cells = ws.cells(part)
        settings = ws.config.get("compare") or {}
        n_blocks = cells.shared["scored"].shape[0]
        weights_key = (part, scope.key, "weights")
        if weights_key not in kept:
            kept[weights_key] = bootstrap.resample_weights(
                n_blocks,
                scope.n_items,
                int(settings.get("n_boot", 2000)),
                int(settings.get("seed", 0)),
            )
        shared = {name: values[:, scope.mask] for name, values in cells.shared.items()}
        sums = {name: values[:, :, scope.mask] for name, values in cells.methods[method].items()}
        costs = (ws.holding_rate, ws.stockout_margin)
        kept[part, scope.key, method] = (
            bootstrap.point_metrics(shared, sums, *costs),
            bootstrap.replicate_metrics(shared, sums, kept[weights_key], *costs),
        )
    return kept[part, scope.key, method]


def _interval_note(scope: _Scope) -> str:
    if scope.single:
        return (
            "Intervals are 95% from resampling weeks only: one item's weeks are few, so they "
            "are wide. Prefer the item's demand class when an interval here is wide."
        )
    return "Intervals are 95% from resampling items and weeks (2,000 replicates), paired."


# ---- the tools -----------------------------------------------------------------------------


def find_items(
    ws: Workspace,
    department: str | None = None,
    demand_class: str | None = None,
    min_units_per_day: float | None = None,
    max_units_per_day: float | None = None,
    sort_by: str = "units_per_day",
    descending: bool = True,
    limit: int = 10,
) -> dict:
    """Items by attribute. Item ids are anonymised, so there is no search by product name."""
    table = ws.profile
    keep = np.ones(len(table), dtype=bool)
    if department is not None:
        departments = sorted(table["dept_id"].unique())
        if department not in departments:
            raise ToolError(f"department must be one of {', '.join(departments)}.")
        keep &= (table["dept_id"] == department).to_numpy()
    if demand_class is not None:
        if demand_class not in PATTERNS:
            raise ToolError(f"demand_class must be one of {', '.join(PATTERNS)}.")
        keep &= (table["pattern"] == demand_class).to_numpy()
    if min_units_per_day is not None:
        keep &= (table["mean"] >= min_units_per_day).to_numpy()
    if max_units_per_day is not None:
        keep &= (table["mean"] <= max_units_per_day).to_numpy()
    columns = {
        "units_per_day": "mean",
        "zero_share": "zero_share",
        "flagged_share": "flagged_share",
    }
    if sort_by not in columns:
        raise ToolError(f"sort_by must be one of {', '.join(columns)}.")
    limit = max(1, min(int(limit), MAX_ROWS))
    chosen = table[keep].sort_values(columns[sort_by], ascending=not descending).head(limit)
    rows = [
        {
            "item_id": ws.item_id(ws.series(series_id)),
            "department": row["dept_id"],
            "demand_class": row["pattern"],
            "units_per_day": _num(row["mean"]),
            "zero_days_pct": _pct(row["zero_share"]),
            "flagged_zero_run_pct": _pct(row["flagged_share"]),
        }
        for series_id, row in chosen.iterrows()
    ]
    return {
        "matched": int(keep.sum()),
        "shown": len(rows),
        "items": rows,
        "notes": [
            "units_per_day and zero_days_pct are over the days since the item's first sale.",
            "Item ids are anonymised: nothing says what a product is.",
        ],
    }


def profile_item(ws: Workspace, item_id: str) -> dict:
    """What is known about one item before any forecast: history, pattern, price, zero runs."""
    column = ws.series(item_id)
    series_id = ws.subset.demand.columns[column]
    row = ws.profile.loc[series_id]
    demand = ws.visible_demand.iloc[:, column]
    prices = ws.visible_prices.iloc[:, column]
    kept = ws._kept.setdefault("classes", {})
    for period in (ws.horizon, 7):
        if period not in kept:
            kept[period] = series_profile.demand_classes(ws.visible_demand, period=period)
    year = demand.iloc[-364:]
    by_weekday = year.groupby(year.index.day_of_week).mean()
    level = float(year.mean())
    index = {
        WEEKDAYS[day]: _num(by_weekday.get(day, np.nan) / level) if level > 0 else None
        for day in range(7)
    }
    known = prices.dropna()
    changes = int((known.diff().abs() > 1e-9).sum())
    recent_price = known.iloc[-364:] if len(known) else known
    runs = _flagged_runs(ws, series_id)
    result = {
        "item_id": ws.item_id(column),
        "department": row["dept_id"],
        "data_until": _date(demand.index[-1]),
        "first_sale": _date(row["launch_date"]),
        "days_on_sale": int(row["history_days"]),
        "units_per_day": {
            "since_first_sale": _num(row["mean"]),
            "last_364_days": _num(year.mean()),
            "last_28_days": _num(demand.iloc[-28:].mean()),
        },
        "zero_days_pct": _pct(row["zero_share"]),
        "variance_to_mean": _num(row["vmr"]),
        "demand_class": {
            "daily": row["pattern"],
            f"{ws.horizon}_day_totals": kept[ws.horizon].loc[series_id, "pattern"],
            "weekly_totals": kept[7].loc[series_id, "pattern"],
        },
        "weekday_index_last_364_days": index,
        "price": {
            "latest": _num(known.iloc[-1]) if len(known) else None,
            "lowest_last_364_days": _num(recent_price.min()) if len(known) else None,
            "highest_last_364_days": _num(recent_price.max()) if len(known) else None,
            "changes_since_first_sale": changes,
        },
        "flagged_zero_runs": runs,
        "notes": [
            "A flagged zero run is a run of days without a sale that is too long to be chance "
            "at the item's own rate. It may be a stockout or a delisting; M5 does not say. "
            "Demand in such a run may be understated.",
            "A weekday index of 1.0 is the item's average day.",
        ],
    }
    return result


def _flagged_runs(ws: Workspace, series_id: str) -> dict:
    if "runs" not in ws._kept:
        ws._kept["runs"] = series_profile.zero_runs(ws.visible_demand)
    summary, runs = ws._kept["runs"]
    own = runs[runs["series_id"] == series_id].sort_values("start")
    latest = None
    if len(own):
        last = own.iloc[-1]
        latest = {
            "start": _date(last["start"]),
            "days": int(last["length"]),
            "still_running_at_data_end": bool(last["open_ended"]),
        }
    return {
        "share_of_days_pct": _pct(summary.loc[series_id, "flagged_share"]),
        "runs": int(len(own)),
        "longest_days": int(summary.loc[series_id, "longest_run"]),
        "latest": latest,
    }


def list_methods(ws: Workspace) -> dict:
    """The forecasting methods with stored scores, and which of them have a stored forecast."""
    part = "validation"
    stored = set(ws.stored_methods(part))
    rows = []
    for method in _known_methods(ws, part):
        rule = method in RULE_METHODS
        base = CONFORMAL_METHODS.get(method)
        how = HOW.get(method)
        if base:
            how = f"{base[0]} with its quantiles shifted by its own recent misses ({base[1]})."
        rows.append(
            {
                "method": method,
                "label": compare.label_of(method),
                "family": "Ordering rule, no forecast"
                if rule
                else compare.GROUP_LABELS[compare.group_of(method)],
                "how": how,
                "stored_forecast": method in stored,
            }
        )
    rules = sum(row["family"].startswith("Ordering rule") for row in rows)
    return {
        "methods": rows,
        "counts": {
            "all": len(rows),
            "forecasting_methods": len(rows) - rules,
            "ordering_rules": rules,
            "with_a_stored_forecast": sum(row["stored_forecast"] for row in rows),
        },
        "reference": ws.reference,
        "notes": [
            "Every method has stored scores (score_methods, compare_methods).",
            "get_forecast, simulate_item, recommend_level and optimize_allocation need a "
            "stored forecast: only methods with stored_forecast true.",
            f"A forecast is of total demand over {ws.horizon} days: lead time {ws.lead_time} "
            f"plus review period {ws.review_period}.",
        ],
    }


def score_methods(
    ws: Workspace,
    methods: Sequence[str],
    item_id: str | None = None,
    segment: str | None = None,
    part: str = "validation",
) -> dict:
    """Forecast and decision scores of methods at every service level, for an item or a segment."""
    ws.check_part(part)
    methods = list(dict.fromkeys(methods))
    if not 1 <= len(methods) <= MAX_METHODS:
        raise ToolError(f"Give 1 to {MAX_METHODS} methods.")
    scope = _scope(ws, part, item_id, segment)
    days = _measured_days(ws, part, scope)
    taus = ws.cells(part).taus
    rows = []
    for method in methods:
        _check_method(ws, part, method)
        point, draws = _metrics(ws, part, scope, method)
        rule = method in RULE_METHODS
        cheapest = int(np.nanargmin(point["total_cost"]))
        levels = [
            {
                "service_level": tau,
                "coverage_pct": None if rule else _pct(point["coverage"][k]),
                "fill_rate_pct": _pct(point["fill_rate"][k]),
                "holding_per_day": _num(point["holding_cost"][k] / days),
                "lost_margin_per_day": _num(point["stockout_cost"][k] / days),
                "cost_per_day": _num(point["total_cost"][k] / days),
            }
            for k, tau in enumerate(taus)
        ]
        rows.append(
            {
                "method": method,
                "label": compare.label_of(method),
                "mean_pinball_loss": None
                if rule
                else _spread(point["mean_pinball"], draws["mean_pinball"], digits=4),
                "by_service_level": levels,
                "cheapest_level": {
                    "service_level": taus[cheapest],
                    "at_edge_of_sweep": cheapest in (0, len(taus) - 1),
                    "cost_per_day": _spread(
                        point["total_cost"][cheapest],
                        draws["total_cost"][:, cheapest],
                        scale=1.0 / days,
                    ),
                    "fill_rate_pct": _pct(point["fill_rate"][cheapest]),
                },
            }
        )
    return {
        "scope": scope.label,
        "items": scope.n_items,
        "part": part,
        "days": int(days),
        "cost_setting": _cost_words(ws, ws.cost_ratio),
        "methods": rows,
        "notes": [
            _interval_note(scope),
            "coverage_pct is the share of outcomes at or below the forecast quantile: it "
            "should be near the service level. Lower pinball loss is a better forecast.",
            "At one service level the methods reach different fill rates. Compare cost at "
            "each method's own cheapest level, or stock at the same fill rate "
            "(compare_methods), not cost at a shared level.",
            "The cheapest level is found on the same days it is scored on.",
        ],
    }


def _cost_words(ws: Workspace, ratio: float) -> str:
    return (
        f"Holding {100 * ws.holding_rate:g}% of the price per unit per day; a lost unit costs "
        f"{ratio:g} times that. Money is in dollars at shelf prices."
    )


def compare_methods(
    ws: Workspace,
    method_a: str,
    method_b: str,
    metric: str = "pinball",
    item_id: str | None = None,
    segment: str | None = None,
    service_level: float | None = None,
    fill_rate: float | None = None,
    part: str = "validation",
) -> dict:
    """The paired difference between two methods, with its interval and what it allows to say."""
    ws.check_part(part)
    scope = _scope(ws, part, item_id, segment)
    days = _measured_days(ws, part, scope)
    taus = ws.cells(part).taus
    values, samples = {}, {}
    for name in (method_a, method_b):
        _check_method(ws, part, name)
        point, draws = _metrics(ws, part, scope, name)
        if metric == "pinball":
            if name in RULE_METHODS:
                raise ToolError(f"{name} is an ordering rule: it has no forecast to score.")
            values[name], samples[name] = point["mean_pinball"], draws["mean_pinball"]
            what, unit, digits = "mean pinball loss over the service levels", "units", 4
        elif metric == "cost":
            if service_level is None:
                k = int(np.nanargmin(point["total_cost"]))
            else:
                near = [k for k, tau in enumerate(taus) if abs(tau - service_level) < 1e-9]
                if not near:
                    raise ToolError(f"service_level must be one of {list(taus)}.")
                k = near[0]
            values[name] = point["total_cost"][k] / days
            samples[name] = draws["total_cost"][:, k] / days
            what = (
                "cost per day, each method at its own cheapest level"
                if service_level is None
                else f"cost per day at the nominal service level {service_level:g}"
            )
            unit, digits = "dollars per day", 2
        elif metric == "stock_at_fill_rate":
            if fill_rate is None or not 0.0 < fill_rate < 1.0:
                raise ToolError("Give fill_rate between 0 and 1, for example 0.95.")
            reached = bootstrap.at_fill_rate(draws["fill_rate"], draws["holding_cost"], fill_rate)
            here = bootstrap.at_fill_rate(point["fill_rate"], point["holding_cost"], fill_rate)
            if not np.isfinite(here) or np.isfinite(reached).mean() < MIN_REACHED:
                low, high = point["fill_rate"].min(), point["fill_rate"].max()
                raise ToolError(
                    f"{name} does not reach a fill rate of {100 * fill_rate:g}% inside its "
                    f"sweep on {scope.label}: its levels give {_pct(low)}% to {_pct(high)}%. "
                    "Nothing is extrapolated. Try a fill rate inside that range."
                )
            values[name], samples[name] = here / days, reached / days
            what = f"holding cost per day at a fill rate of {100 * fill_rate:g}%"
            unit, digits = "dollars per day", 2
        else:
            raise ToolError("metric must be 'pinball', 'cost' or 'stock_at_fill_rate'.")
    relative = 100.0 * (samples[method_a] / samples[method_b] - 1.0)
    lower, upper = bootstrap.percentile_interval(relative)
    percent = 100.0 * (values[method_a] / values[method_b] - 1.0)
    if not (np.isfinite(lower) and np.isfinite(upper)):
        verdict = "No interval: the difference is not defined in the replicates."
    elif lower <= 0.0 <= upper:
        verdict = (
            "Not told apart: the interval includes zero. Do not rank the two; prefer the "
            "simpler method."
        )
    else:
        better = method_a if upper < 0 else method_b
        verdict = f"{better} is lower, and lower is better. The interval is clear of zero."
    notes = [_interval_note(scope)]
    if metric == "cost" and service_level is not None:
        notes.append(
            "At one nominal level the two methods reach different fill rates, so this is not "
            "a like-for-like comparison. Use 'stock_at_fill_rate', or 'cost' with no level."
        )
    if metric == "cost" and service_level is None:
        notes.append("Each method's level is the cheapest on these same days.")
    return {
        "scope": scope.label,
        "items": scope.n_items,
        "part": part,
        "metric": what,
        "unit": unit,
        method_a: _num(values[method_a], digits),
        method_b: _num(values[method_b], digits),
        "difference_pct": {
            "of": f"{method_a} against {method_b}",
            "value": _num(percent),
            "lower": _num(lower),
            "upper": _num(upper),
        },
        "verdict": verdict,
        "notes": notes,
    }


def _day_row(ws: Workspace, part: str, date: str | None) -> int:
    """The row of a day inside a part. With no date: its last day."""
    dates = ws.dates(part)
    if date is None:
        return len(dates) - 1
    try:
        stamp = pd.Timestamp(date)
    except (ValueError, TypeError) as error:
        raise ToolError(f"date must look like 2016-02-01, not {date!r}.") from error
    if stamp not in dates:
        raise ToolError(
            f"The {part} part runs from {_date(dates[0])} to {_date(dates[-1])}; "
            f"{date} is outside it."
        )
    return int(dates.get_loc(stamp))


def get_forecast(
    ws: Workspace, item_id: str, method: str, date: str | None = None, part: str | None = None
) -> dict:
    """The stored quantiles of demand over the protection interval, for one item and day."""
    part = ws.check_part(part or ws.latest_part)
    column = ws.series(item_id)
    forecast = ws.forecast(part, method)
    dates = ws.dates(part)
    row = _day_row(ws, part, date)
    taus = np.asarray(forecast.taus)
    quantiles = {}
    for level in SHOWN_LEVELS:
        k = int(np.argmin(np.abs(taus - level)))
        if abs(taus[k] - level) < 1e-9:
            quantiles[f"{level:.2f}"] = int(forecast.quantiles[k, row, column])
    start = ws.fold(part).test_start + row
    end = start + forecast.horizon
    demand = ws.subset.demand.iloc[:, column]
    actual = int(demand.iloc[start:end].sum()) if end <= ws.visible_end else None
    before = demand.iloc[max(0, start - 28) : start]
    return {
        "item_id": ws.item_id(column),
        "method": method,
        "part": part,
        "first_day": _date(dates[row]),
        "days_covered": forecast.horizon,
        "quantiles_of_total_demand": quantiles,
        "actual_total": actual,
        "mean_of_prior_28_days_times_days_covered": _num(before.mean() * forecast.horizon),
        "notes": [
            "The forecast for a day reads only rows before that day.",
            "A quantile at level 0.90 is the order-up-to level of a 0.90 service level.",
        ],
    }


def _replay(
    ws: Workspace, part: str, method: str, column: int, levels: np.ndarray, ratio: float
) -> dict:
    """One item through the simulator at the given order-up-to levels, as in the backtest."""
    fold = ws.fold(part)
    rows = slice(fold.test_start, fold.test_end)
    demand = ws.subset.demand.to_numpy(dtype=float)[rows, column][:, None]
    prices = ws.subset.prices.to_numpy(dtype=float)[rows]
    price = float(unit_price(prices)[column])
    result = simulate(demand, levels[:, None], ws.lead_time, ws.review_period)
    measured = (np.arange(demand.shape[0]) >= ws.warmup_days)[:, None]
    totals = summarize(result, price, ws.holding_rate, ratio * ws.holding_rate, mask=measured)
    days = int(measured.sum())
    return {
        "fill_rate_pct": _pct(totals["fill_rate"]),
        "days_without_a_lost_sale_pct": _pct(totals["stockout_free_days"]),
        "units_asked_for": int(demand[measured[:, 0]].sum()),
        "units_lost": int(result.lost_sales[measured[:, 0]].sum()),
        "stock_at_day_end_units": _num(totals["avg_on_hand"]),
        "days_of_supply": _num(totals["days_of_supply"]),
        "mean_order_up_to_units": _num(levels.mean()),
        "holding_per_day": _num(totals["holding_cost"] / days, 3),
        "lost_margin_per_day": _num(totals["stockout_cost"] / days, 3),
        "cost_per_day": _num(totals["total_cost"] / days, 3),
        "price": _num(price),
        "days": days,
    }


def _levels(forecast, column: int, service_level: float) -> np.ndarray:
    """Order-up-to level of one item on every day of a stored forecast."""
    if not forecast.taus[0] <= service_level <= forecast.taus[-1]:
        raise ToolError(
            f"service_level must lie between {forecast.taus[0]:g} and {forecast.taus[-1]:g}."
        )
    return levels_at(forecast.quantiles[:, :, [column]], forecast.taus, service_level)[:, 0]


def simulate_item(
    ws: Workspace,
    item_id: str,
    method: str,
    service_level: float,
    cost_ratio: float | None = None,
    part: str = "validation",
) -> dict:
    """Run the simulator for one item at one service level, from the stored forecast."""
    ws.check_part(part)
    column = ws.series(item_id)
    ratio = ws.cost_ratio if cost_ratio is None else float(cost_ratio)
    if ratio <= 0:
        raise ToolError("cost_ratio must be positive.")
    forecast = ws.forecast(part, method)
    outcome = _replay(ws, part, method, column, _levels(forecast, column, service_level), ratio)
    dates = ws.dates(part)
    return {
        "item_id": ws.item_id(column),
        "method": method,
        "service_level": service_level,
        "part": part,
        "period": f"{_date(dates[0])} to {_date(dates[-1])}",
        "cost_setting": _cost_words(ws, ratio),
        "outcome": outcome,
        "notes": [
            f"Lead time {ws.lead_time} days, review every {ws.review_period} day(s), unmet "
            "demand is lost. The stored forecasts are for this protection interval only: "
            "another lead time needs a refit. For lead times of 1, 3 and 7 days and a "
            "weekly review, see portfolio_results with topic 'lead_time_and_review'.",
            f"The first {ws.warmup_days} days are left out of the outcome.",
            "One item over one period: a single run, with no interval.",
        ],
    }


def recommend_level(
    ws: Workspace,
    item_id: str,
    method: str,
    target: str = "cost_ratio",
    value: float | None = None,
) -> dict:
    """The service level and order-up-to level of one item for a target.

    ``target`` is ``cost_ratio`` (the level ``ratio / (ratio + protection interval)``),
    ``service_level`` (taken as given) or ``fill_rate`` (the lowest level that reached it
    for this item on validation).
    """
    column = ws.series(item_id)
    notes = []
    ratio = ws.cost_ratio
    validation = ws.forecast("validation", method)
    if target == "cost_ratio":
        ratio = ws.cost_ratio if value is None else float(value)
        if ratio <= 0:
            raise ToolError("A cost ratio must be positive.")
        if ws.review_period != 1:
            raise ToolError(
                "The rule ratio / (ratio + protection interval) holds for a daily review "
                "only. Under another review period, search the level with score_methods."
            )
        level = ratio / (ratio + ws.horizon)
        basis = (
            f"cost ratio {ratio:g} over (cost ratio + {ws.horizon} days of protection "
            "interval). On the test period this rule costs within 0.5% of a search over "
            "levels under a daily review (reports/frontier.md, section 7)."
        )
        low, high = validation.taus[0], validation.taus[-1]
        if not low <= level <= high:
            level = min(max(level, low), high)
            notes.append(f"The rule's level lies outside the stored levels and is set to {level}.")
    elif target == "service_level":
        if value is None:
            raise ToolError("Give the service level as value, for example 0.90.")
        level = float(value)
        basis = "the service level asked for."
    elif target == "fill_rate":
        if value is None or not 0.0 < value < 1.0:
            raise ToolError("Give the fill rate as value, between 0 and 1.")
        level, reached = _level_for_fill_rate(ws, method, column, float(value))
        if level is None:
            raise ToolError(
                f"No level up to {SWEEP_LEVELS[-1]:g} reaches a fill rate of {100 * value:g}% "
                f"for this item on validation; the highest reached is {_pct(reached)}%."
            )
        basis = (
            f"the lowest level from {SWEEP_LEVELS[0]:g} to {SWEEP_LEVELS[-1]:g} whose "
            f"validation fill rate for this item is at least {100 * value:g}%."
        )
        notes.append(
            "The level is found on the same validation days it is then scored on, for one "
            "item: it is optimistic. A fill rate over many items is steadier; see "
            "portfolio_results with topic 'stock_at_fill_rate'."
        )
    else:
        raise ToolError("target must be 'cost_ratio', 'service_level' or 'fill_rate'.")
    level = round(float(level), 4)
    outcome = _replay(ws, "validation", method, column, _levels(validation, column, level), ratio)
    latest = ws.forecast(ws.latest_part, method)
    dates = ws.dates(ws.latest_part)
    order_up_to = int(levels_at(latest.quantiles[:, -1, [column]], latest.taus, level)[0])
    return {
        "item_id": ws.item_id(column),
        "method": method,
        "target": target,
        "service_level": level,
        "basis": basis,
        "order_up_to": {
            "units": order_up_to,
            "for_an_order_placed_on": _date(dates[-1]),
            "meaning": "Order the difference between this and stock on hand plus on order.",
        },
        "on_validation_at_this_level": outcome,
        "cost_setting": _cost_words(ws, ratio),
        "notes": [
            *notes,
            f"The order-up-to level is the forecast quantile of demand over {ws.horizon} "
            "days at the service level, in whole units. It moves from day to day.",
            "The validation outcome is one item over one period: a single run, no interval.",
        ],
    }


def _level_for_fill_rate(
    ws: Workspace, method: str, column: int, target: float
) -> tuple[float | None, float]:
    """The lowest swept level that reaches ``target`` on validation, and the best fill rate."""
    forecast = ws.forecast("validation", method)
    taus = np.asarray(forecast.taus)
    fold = ws.fold("validation")
    demand = ws.subset.demand.to_numpy(dtype=float)[fold.test_start : fold.test_end, column]
    measured = np.arange(len(demand)) >= ws.warmup_days
    asked = demand[measured].sum()
    best = 0.0
    for level in SWEEP_LEVELS:
        k = int(np.argmin(np.abs(taus - level)))
        if abs(taus[k] - level) > 1e-9:
            continue
        # At a stored level the order-up-to level is the stored quantile itself.
        levels = forecast.quantiles[k, :, column].astype(float)
        result = simulate(demand[:, None], levels[:, None], ws.lead_time, ws.review_period)
        fill = result.sales[measured, 0].sum() / asked if asked > 0 else 1.0
        best = max(best, float(fill))
        if fill >= target:
            return float(level), float(fill)
    return None, best


# ---- stored report tables ---------------------------------------------------------------------

TOPICS: dict[str, dict] = {
    "stock_at_fill_rate": {
        "file": "{stem}_matched.csv",
        "about": "Every method read where its own sweep reaches the same fill rate (target). "
        "holding_cost is the holding cost over the whole part, in dollars; *_vs_reference "
        "is the paired difference to the reference method in percent. level is the "
        "nominal service level the method needs to get there.",
        "columns": [
            "method",
            "target",
            "level",
            "holding_cost",
            "holding_cost_lower",
            "holding_cost_upper",
            "holding_cost_vs_reference",
            "holding_cost_vs_reference_lower",
            "holding_cost_vs_reference_upper",
        ],
    },
    "cost_ratio": {
        "file": "frontier_cost_ratio.csv",
        "about": "Each method at the service level that is cheapest on validation for a cost "
        "ratio (a lost unit over a day of holding). cost is stock value plus ratio times "
        "lost sales value per day, in units of the daily holding rate. at_edge: the level "
        "is at the edge of the sweep, so the cheapest level may lie outside. "
        "newsvendor_gap: percent the level ratio / (1 + ratio) costs more.",
        "columns": [
            "ratio",
            "method",
            "level",
            "at_edge",
            "cost",
            "fill_rate",
            "cost_vs_reference",
            "cost_vs_reference_lower",
            "cost_vs_reference_upper",
            "newsvendor_gap",
        ],
    },
    "lead_time_and_review": {
        "file": "frontier_scenarios.csv",
        "about": "Stock needed for the same fill rate (target) under other lead times and a "
        "weekly review; each scenario is a full refit. stock_value is the value of stock "
        "at the end of an average day, in dollars. Compare stock across scenarios, never "
        "cost at a nominal level. Scenarios: default (lead time 2), lead_1, lead_3, "
        "lead_7, weekly_review.",
        "columns": [
            "scenario",
            "protection_interval",
            "method",
            "target",
            "level",
            "stock_value",
            "days_of_supply",
            "stock_value_vs_reference",
            "stock_value_vs_reference_lower",
            "stock_value_vs_reference_upper",
            "stock_vs_base",
        ],
    },
    "demand_patterns": {
        "file": "frontier_patterns.csv",
        "about": "Methods inside each demand class (segment), each class read at the fill "
        "rate the reference reaches there (target). stock_value in dollars at the end of "
        "an average day; *_vs_reference in percent, paired.",
        "columns": [
            "segment",
            "n_items",
            "method",
            "target",
            "stock_value",
            "stock_value_vs_reference",
            "stock_value_vs_reference_lower",
            "stock_value_vs_reference_upper",
            "pinball_vs_reference",
            "pinball_vs_reference_lower",
            "pinball_vs_reference_upper",
        ],
    },
    "service_level_rules": {
        "file": "frontier_level_summary.csv",
        "about": "The service level each method takes on validation, against two rules. "
        "holding_days: the level read back as days of holding per unit left over. "
        "interval_gap and newsvendor_gap: percent each rule costs more than the search.",
        "columns": [
            "scenario",
            "protection_interval",
            "method",
            "holding_days",
            "interval_gap",
            "interval_gap_lower",
            "interval_gap_upper",
            "newsvendor_gap",
            "newsvendor_gap_lower",
            "newsvendor_gap_upper",
        ],
    },
    "shared_limit": {
        "file": "constrained_differences.csv",
        "about": "Ordering under a limit on what all items may order on a day. theta is the "
        "limit over what the reference orders on an average validation day. value is a "
        "paired difference in cost in percent (for comparison 'forecast_change': points). "
        "Comparisons: 'limit' (a rule against no limit), 'rule' (against another rule), "
        "'forecast' (a forecast against the reference under the same rule), 'corner' "
        "(against the reference with pro rata). Arms: pro_rata, common_level, marginal, "
        "program (a linear program over scenarios), foresight (a bound, not a policy).",
        "columns": [
            "comparison",
            "limit",
            "theta",
            "method",
            "arm",
            "against_method",
            "against_arm",
            "value",
            "value_lower",
            "value_upper",
        ],
    },
    "shared_limit_runs": {
        "file": "constrained_runs.csv",
        "about": "One run per limit, forecast, rule and theta. binding_days: share of days "
        "on which the limit binds. cost in dollars per day. fill_rate in units, "
        "fill_rate_value in sales value.",
        "columns": [
            "limit",
            "method",
            "arm",
            "theta",
            "binding_days",
            "fill_rate",
            "fill_rate_value",
            "cost",
            "cost_lower",
            "cost_upper",
            "days_of_supply",
        ],
    },
}


def _round_cell(value):
    """Five significant digits for floats; other values as plain Python types."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            return None if math.isnan(value) else ("no limit" if value > 0 else None)
        if value == 0:
            return 0.0
        return round(float(value), 4 - int(math.floor(math.log10(abs(value)))))
    return None if value is None or value is pd.NA else str(value)


def portfolio_results(
    ws: Workspace,
    topic: str,
    methods: Sequence[str] | None = None,
    where: Mapping[str, object] | None = None,
    part: str = "validation",
) -> dict:
    """Rows of a stored report table: results over all items, with intervals."""
    ws.check_part(part)
    if topic not in TOPICS:
        raise ToolError(f"topic must be one of {', '.join(TOPICS)}.")
    spec = TOPICS[topic]
    path = ws.reports_dir / spec["file"].format(stem=PARTS[part])
    if not path.is_file():
        command = "invopt constrained" if topic.startswith("shared_limit") else "invopt frontier"
        command = "invopt compare" if topic == "stock_at_fill_rate" else command
        raise ToolError(f"{path.name} is missing. The user writes it with `{command}`.")
    table = pd.read_csv(path)
    if "part" in table:
        table = table[table["part"] == part]
        if table.empty:
            raise ToolError(f"{path.name} has no rows for the {part} part.")
    columns = [name for name in spec["columns"] if name in table]
    table = table[columns]
    if methods is None and "method" in table:
        default = (ws.config.get("frontier") or {}).get("highlight") or [ws.reference]
        methods = [name for name in default if name in set(table["method"])]
    if methods and "method" in table:
        unknown = [name for name in methods if name not in set(table["method"])]
        if unknown:
            raise ToolError(
                f"No rows for {unknown}. Methods in this table: "
                f"{', '.join(sorted(set(table['method'])))}."
            )
        table = table[table["method"].isin(list(methods))]
    for column, wanted in (where or {}).items():
        if column not in table:
            raise ToolError(f"where: no column {column!r}. Columns: {', '.join(columns)}.")
        values = table[column]
        if pd.api.types.is_numeric_dtype(values) and not isinstance(wanted, str):
            match = np.isclose(values.to_numpy(dtype=float), float(wanted))
        else:
            match = (values.astype(str) == str(wanted)).to_numpy()
        if not match.any():
            options = sorted(set(values.dropna().tolist()), key=str)[:20]
            raise ToolError(f"where: {column} is never {wanted!r}. It takes: {options}.")
        table = table[match]
    rows = [
        {name: _round_cell(value) for name, value in row.items()}
        for row in table.head(MAX_ROWS).to_dict(orient="records")
    ]
    result = {
        "topic": topic,
        "part": part,
        "about": spec["about"],
        "reference_method": ws.reference,
        "rows_matched": int(len(table)),
        "rows_shown": len(rows),
        "rows": rows,
        "notes": [
            "Intervals (_lower, _upper) are 95%, from resampling items and weeks. A "
            "difference whose interval includes zero does not rank the two.",
        ],
    }
    if len(table) > MAX_ROWS:
        result["notes"].append(
            f"Only the first {MAX_ROWS} rows are shown. Narrow with methods or where "
            f"(columns: {', '.join(columns)})."
        )
    return result


# ---- orders under a limit the items share ---------------------------------------------------

# The rules that share a limit: every arm of ``policy.allocate`` but the one with no limit.
ALLOCATION_RULES = ARMS[1:]
RULE_WORDS = {
    "pro_rata": "every order cut by the same fraction",
    "common_level": "one service level for all items, as high as fits",
    "marginal": "marginal analysis: the units with the highest expected gain per unit of "
    "the limit come first",
}
LIMIT_UNITS = {"units": "units a day", "value": "dollars a day"}


def _limit_of_a_day(
    ws: Workspace, limit_in: str, amount: float | None, theta: float | None
) -> tuple[float, str]:
    """A limit in units or dollars a day, and whether it was stated as an amount or as theta."""
    if limit_in not in constrained.LIMITS:
        raise ToolError(f"limit_in must be one of {list(constrained.LIMITS)}.")
    if (amount is None) == (theta is None):
        raise ToolError(
            "State the limit once: as amount (units or dollars a day, as limit_in says) or as "
            "theta (a multiple of what the reference method orders on an average validation "
            "day with no limit)."
        )
    if amount is not None:
        if not math.isfinite(amount) or amount < 0:
            raise ToolError("amount must be zero or more.")
        return float(amount), "amount"
    if not math.isfinite(theta) or theta <= 0:
        raise ToolError("theta must be positive: 1.0 is an average day of the reference method.")
    return float(theta) * ws.limit_base(limit_in), "theta"


class _Watched:
    """A policy that keeps the stock position it was shown on each day."""

    def __init__(self, policy: Allocation, n_days: int, n_items: int) -> None:
        self.policy = policy
        self.position = np.full((n_days, n_items), np.nan)

    def __call__(self, state: StockState) -> np.ndarray:
        self.position[state.day] = state.position
        return self.policy(state)


def _replayed_positions(
    ws: Workspace, part: str, method: str, rule: str, limit_in: str, capacity: float
) -> np.ndarray:
    """The stock position of every item on every order day of a part, under a rule and a limit.

    One replay of the part as ``constrained.replay`` runs it, kept for the session. Row
    ``t`` depends on the demand of days before ``t`` only. NaN on a day with no order.
    """
    kept = ws._kept.setdefault("positions", {})
    key = (part, method, rule, limit_in, round(capacity, 6))
    if key not in kept:
        forecast = ws.forecast(part, method)
        fold = ws.fold(part)
        demand = ws.subset.demand.to_numpy(dtype=float)[fold.test_start : fold.test_end]
        price = ws.decision_price(part)
        policy = Allocation(
            rule,
            forecast.quantiles,
            forecast.taus,
            ws.shared_level,
            limit=capacity,
            weight=constrained.capacity_weight(limit_in, price),
            lost_cost=ws.stockout_margin * price,
            prepared=True,
        )
        watched = _Watched(policy, *demand.shape)
        start = levels_at(forecast.quantiles[:, 0], forecast.taus, ws.shared_level)
        simulate_policy(demand, watched, ws.lead_time, ws.review_period, initial_on_hand=start)
        kept[key] = watched.position
    return kept[key]


def _given_stock(ws: Workspace, stock: Mapping[str, object]) -> tuple[np.ndarray, np.ndarray]:
    """Columns and stock positions of the items a user gave stock for."""
    if not stock:
        raise ToolError("stock names no item. Leave it out to take the stock of the replay.")
    columns, position = [], []
    for name, units in stock.items():
        column = ws.series(name)
        if isinstance(units, bool) or not isinstance(units, (int, float)):
            raise ToolError(f"stock of {name} must be a number of units, not {units!r}.")
        if not math.isfinite(units) or units < 0:
            raise ToolError(f"stock of {name} must be zero or more, not {units}.")
        if column in columns:
            raise ToolError(f"stock names {ws.item_id(column)} twice.")
        columns.append(column)
        position.append(float(units))
    return np.asarray(columns, dtype=int), np.asarray(position)


def optimize_allocation(
    ws: Workspace,
    method: str,
    limit_in: str,
    amount: float | None = None,
    theta: float | None = None,
    rule: str = "marginal",
    date: str | None = None,
    part: str | None = None,
    stock: Mapping[str, object] | None = None,
    items: Sequence[str] | None = None,
    rows: int = 10,
) -> dict:
    """The orders of one day under a limit the items share, from the stored forecast.

    The stock each item has is that of a replay of the part under the same rule and limit,
    or the positions the user gives (``stock``), which then are the only items that share
    the limit. The rule is one of ``policy.allocate``; nothing is fitted and nothing is
    searched beyond what that rule does.
    """
    part = ws.check_part(part or ws.latest_part)
    if rule not in ALLOCATION_RULES:
        raise ToolError(f"rule must be one of {list(ALLOCATION_RULES)}.")
    forecast = ws.forecast(part, method)
    target = ws.shared_level
    if not forecast.taus[0] <= target <= forecast.taus[-1]:
        raise ToolError(f"The level with no limit ({target:g}) lies outside the stored levels.")
    row = _day_row(ws, part, date)
    capacity, stated_as = _limit_of_a_day(ws, limit_in, amount, theta)
    price = ws.decision_price(part)
    if stock is not None:
        if stated_as == "theta":
            raise ToolError(
                "With stock of your own, state the limit as amount. theta is a share of what "
                f"all {ws.n_items} items order, not of the items you list."
            )
        columns, position = _given_stock(ws, stock)
    else:
        columns = np.arange(ws.n_items)
        position = _replayed_positions(ws, part, method, rule, limit_in, capacity)[row]
        if np.isnan(position).any():
            raise ToolError(
                f"No order is placed on that day: orders are placed every {ws.review_period} "
                "days, counted from the first day of the part."
            )
    n_items = len(columns)
    weight = constrained.capacity_weight(limit_in, price)[columns]
    table = forecast.quantiles[:, row][:, columns]
    unit_item, unit_level = unit_levels(table, forecast.taus, position, target)
    wanted = np.bincount(unit_item, minlength=n_items).astype(float)
    orders = allocate(
        rule,
        unit_item,
        unit_level,
        n_items,
        capacity,
        weight,
        ws.stockout_margin * price[columns],
        target,
    )
    cut = wanted - orders
    if items:
        place = {int(column): k for k, column in enumerate(columns)}
        chosen = []
        for name in items:
            column = ws.series(name)
            if column not in place:
                raise ToolError(f"{name} is not among the items you gave stock for.")
            chosen.append(place[column])
        shown = "the items asked for"
    else:
        count = max(1, min(int(rows), MAX_ROWS))
        chosen = list(np.lexsort((-orders, -cut))[:count])
        shown = f"the {len(chosen)} items with the largest cut, then the largest order"
    dates = ws.dates(part)
    base = ws.limit_base(limit_in) if stock is None else None
    limit = {
        "counted_in": limit_in,
        "stated_as": stated_as,
        "per_day": _num(capacity),
        "unit": LIMIT_UNITS[limit_in],
    }
    if base:
        limit["theta"] = float(theta) if stated_as == "theta" else _num(capacity / base, 4)
        limit["base_per_day"] = _num(base)
        limit["base_is"] = (
            f"what {ws.limit_reference} orders on an average day of the validation part with "
            "no limit; theta is the limit over this number"
        )
    return {
        "method": method,
        "rule": rule,
        "rule_is": RULE_WORDS[rule],
        "part": part,
        "day": _date(dates[row]),
        "limit": limit,
        "level_with_no_limit": _num(target, 4),
        "stock_from": "given" if stock is not None else "replay",
        "items": n_items,
        "totals": {
            "units_wanted": int(wanted.sum()),
            "units_ordered": int(orders.sum()),
            "units_cut": int(cut.sum()),
            "value_wanted": _num(float(price[columns] @ wanted)),
            "value_ordered": _num(float(price[columns] @ orders)),
            "limit_used_pct": _pct(float(weight @ orders) / capacity) if capacity > 0 else None,
            "limit_binds": bool(float(weight @ wanted) > capacity * (1.0 + 1e-9) + 1e-9),
            "items_with_an_order": int((orders > 0).sum()),
            "items_cut": int((cut > 0).sum()),
        },
        "orders_shown": shown,
        "orders": [
            {
                "item_id": ws.item_id(int(columns[k])),
                "stock_position_units": int(position[k]),
                "wanted_units": int(wanted[k]),
                "order_units": int(orders[k]),
                "price": _num(price[columns[k]]),
            }
            for k in chosen
        ],
        "notes": [
            "wanted is what an item orders with no limit: up to its forecast quantile at the "
            "level with no limit, less its stock on hand and on order. order is what the "
            "rule leaves of it. Orders are whole units.",
            (
                "The stock positions are the ones given. Only these items share the limit."
                if stock is not None
                else "The stock of each item is that of a replay of the part under this rule "
                "and this limit from its first day, so it reads demand of earlier days only."
            ),
            "Value is at the latest price on record before the part, which is the price the "
            "rule may use.",
            "These are the orders of one day, not a result over a period: no cost, no fill "
            "rate and no interval. What a rule costs over the part is in portfolio_results, "
            "topics 'shared_limit' and 'shared_limit_runs', for the limits that were run.",
            f"The stored forecasts are for a lead time of {ws.lead_time} days and a review "
            f"every {ws.review_period} day(s). No limit was run under another lead time.",
        ],
    }


def _scenario_scored(ws: Workspace, scenario: str) -> bool:
    """Whether ``invopt frontier`` has rows of a scenario of lead time and review."""
    path = ws.reports_dir / "frontier_scenarios.csv"
    if not path.is_file():
        return False
    table = pd.read_csv(path, usecols=["scenario"])
    return bool((table["scenario"].astype(str) == scenario).any())


def verify_recommendation(
    ws: Workspace,
    method: str | None = None,
    part: str | None = None,
    scenario: str | None = None,
    service_level: float | None = None,
    orders: Mapping[str, object] | None = None,
    limit_in: str | None = None,
    amount: float | None = None,
    theta: float | None = None,
) -> dict:
    """Whether a recommendation can be carried out with what the repository holds.

    One verdict per thing that was given: the part, the scenario, the method, the service
    level, the orders, the limit. A check that cannot be made counts as not passed and
    says why. It judges no recommendation as good or bad.
    """
    given = (method, part, scenario, service_level, orders, limit_in, amount, theta)
    if all(value is None for value in given):
        raise ToolError(
            "Give what is to be checked: a method, a scenario, a service level, orders "
            "(item id to units), and a limit with limit_in and amount or theta."
        )
    has_limit = limit_in is not None or amount is not None or theta is not None
    if has_limit and orders is None:
        raise ToolError("A limit is checked against orders: give orders (item id to units).")
    if has_limit and limit_in is None:
        raise ToolError("Say what the limit counts: limit_in is 'units' or 'value'.")
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    part = part or ws.latest_part
    try:
        ws.check_part(part)
        allowed = True
        add("part", True, f"The {part} part may be read.")
    except ToolError as error:
        allowed = False
        add("part", False, str(error))

    known = ["default", *(ws.config.get("scenarios") or {})]
    scenario = scenario or "default"
    default = scenario == "default"
    needs_forecast = service_level is not None or orders is not None
    timing = f"lead time {ws.lead_time} days, review every {ws.review_period} day(s)"
    if scenario not in known:
        add("scenario", False, f"No scenario {scenario!r}. The repository has: {', '.join(known)}.")
    elif default:
        add(
            "scenario",
            True,
            f"The default scenario ({timing}). The stored forecasts and every run under a "
            "limit are of this scenario.",
        )
    elif not _scenario_scored(ws, scenario):
        add(
            "scenario",
            False,
            f"Scenario {scenario} has no stored result. The user runs `invopt backtest --ml "
            f"--conformal --validation --scenario {scenario}`, the same with `--holdout`, "
            "and then `invopt frontier`.",
        )
    elif needs_forecast:
        add(
            "scenario",
            False,
            f"Scenario {scenario} has scores only (portfolio_results, topic "
            "'lead_time_and_review'). It has no stored forecast and no run under a limit, "
            "so no level, order or limit can be taken from the repository for it, and the "
            "results of the default scenario do not carry over to it.",
        )
    else:
        add(
            "scenario",
            True,
            f"Scenario {scenario} has scores (portfolio_results, topic "
            "'lead_time_and_review'). No level or order can be computed for it.",
        )

    if method is not None:
        scored = _known_methods(ws, "validation")
        if method not in scored:
            add("method", False, f"No method {method!r}. Known methods: {', '.join(scored)}.")
        elif method in RULE_METHODS:
            add("method", False, f"{method} is an ordering rule with no forecast to store.")
        elif not default:
            add("method", False, f"{method} has no stored forecast under scenario {scenario}.")
        else:
            try:
                ws.forecast(part if allowed else "validation", method)
                add("method", True, f"{method} is scored and has a stored forecast.")
            except ToolError as error:
                add("method", False, str(error))

    if service_level is not None:
        taus = constrained.level_grid(
            float((ws.config.get("capacity") or {}).get("level_step", 0.01))
        )
        inside = taus[0] <= service_level <= taus[-1]
        add(
            "service_level",
            inside,
            f"Forecasts are stored on levels from {taus[0]:g} to {taus[-1]:g}"
            + ("." if inside else f"; {service_level:g} lies outside them."),
        )

    columns: list[int] = []
    units: list[float] = []
    orders_valid = False
    if orders is not None:
        wrong = [] if orders else ["no order was given"]
        for name, value in orders.items():
            try:
                column = ws.series(name)
            except ToolError as error:
                wrong.append(str(error).split(" Use find_items")[0])
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                wrong.append(f"{name}: {value!r} is not a number of units")
            elif not math.isfinite(value) or value < 0:
                wrong.append(f"{name}: an order cannot be below zero ({value})")
            elif abs(value - round(value)) > 1e-9:
                wrong.append(f"{name}: orders are whole units ({value})")
            elif column in columns:
                wrong.append(f"{name}: the item is named twice")
            else:
                columns.append(column)
                units.append(float(value))
        orders_valid = not wrong
        more = f"; and {len(wrong) - 5} more" if len(wrong) > 5 else ""
        add(
            "orders",
            orders_valid,
            f"{len(columns)} orders, each a whole number of units and none below zero."
            if orders_valid
            else "; ".join(wrong[:5]) + more + ".",
        )

    result: dict = {}
    if has_limit:
        if not orders_valid:
            add("limit", False, "Not checked: the orders are not valid.")
        elif not allowed:
            add("limit", False, "Not checked: the part is locked.")
        elif theta is not None and not default:
            add(
                "limit",
                False,
                "Not checked: theta is a share of what the reference orders under the "
                f"default scenario. Under scenario {scenario} no such number was measured.",
            )
        else:
            capacity, stated_as = _limit_of_a_day(ws, limit_in, amount, theta)
            weight = constrained.capacity_weight(limit_in, ws.decision_price(part))
            used = float(weight[columns] @ np.asarray(units))
            kept = used <= capacity * (1.0 + 1e-9) + 1e-9
            result["limit"] = {
                "counted_in": limit_in,
                "stated_as": stated_as,
                "per_day": _num(capacity),
                "used": _num(used),
                "used_pct": _pct(used / capacity) if capacity > 0 else None,
                "unit": LIMIT_UNITS[limit_in],
            }
            add(
                "limit",
                kept,
                f"The orders take {_num(used)} of a limit of {_num(capacity)} "
                f"{LIMIT_UNITS[limit_in]}" + ("." if kept else ": more than the limit."),
            )
    return {
        "can_be_carried_out": all(check["ok"] for check in checks),
        "checks": checks,
        **result,
        "notes": [
            "A check that passes says the recommendation can be carried out with what the "
            "repository holds: a part that may be read, a scenario that was run, a method "
            "with a stored forecast, whole orders, a limit that is kept. It does not say "
            "that the recommendation is a good one.",
            "A check that could not be made counts as not passed, and its detail says why.",
            "Orders are not set against stock: an order above what an item wants at its "
            "level is not flagged. optimize_allocation gives the orders of a rule.",
        ],
    }


# ---- the registry ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tool:
    """One tool as the model sees it, and the function behind it."""

    name: str
    description: str
    input_schema: dict
    function: Callable[..., dict]


def _schema(properties: dict, required: Sequence[str] = ()) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


_ITEM = {"type": "string", "description": "Item id, for example FOODS_3_090."}
_PART = {
    "type": "string",
    "enum": ["validation", "test"],
    "description": "Part of the data. 'test' is locked unless the user asked for a final report.",
}
_SEGMENT = {
    "type": "string",
    "description": "Instead of one item: 'all', a department (FOODS_1, FOODS_2, FOODS_3) or a "
    "demand class (smooth, erratic, intermittent, lumpy, too_sparse).",
}
_METHOD = {"type": "string", "description": "A method name from list_methods."}
_AMOUNT = {
    "type": "number",
    "description": "The limit per day, in units or in dollars as limit_in says.",
}
_LIMIT_IN = {
    "type": "string",
    "enum": list(constrained.LIMITS),
    "description": "What the limit counts: units ordered a day, or their value in dollars.",
}

TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "find_items",
            "Search items by attribute: department, demand class, units sold per day. Use it "
            "when the user describes an item instead of naming one, or names an id that does "
            "not exist. Item ids are anonymised, so there is no search by product name.",
            _schema(
                {
                    "department": {"type": "string", "description": "FOODS_1, FOODS_2 or FOODS_3."},
                    "demand_class": {"type": "string", "enum": list(PATTERNS)},
                    "min_units_per_day": {"type": "number"},
                    "max_units_per_day": {"type": "number"},
                    "sort_by": {
                        "type": "string",
                        "enum": ["units_per_day", "zero_share", "flagged_share"],
                    },
                    "descending": {"type": "boolean"},
                    "limit": {
                        "type": "integer",
                        "description": f"Rows to return, up to {MAX_ROWS}.",
                    },
                }
            ),
            find_items,
        ),
        Tool(
            "profile_item",
            "Profile one item before choosing anything for it: first sale, units per day, share "
            "of zero days, demand class on daily, protection-interval and weekly totals, weekday "
            "pattern, price, and zero runs that may be stockouts or delistings.",
            _schema({"item_id": _ITEM}, ["item_id"]),
            profile_item,
        ),
        Tool(
            "list_methods",
            "List the forecasting methods: name, family, how each works, and which have a stored "
            "forecast (needed by get_forecast, simulate_item, recommend_level and "
            "optimize_allocation).",
            _schema({}),
            list_methods,
        ),
        Tool(
            "score_methods",
            "Scores of up to 8 methods for one item or a segment: mean pinball loss with its "
            "interval, and at each service level the coverage, fill rate and cost per day. Use "
            "it to see how methods do; use compare_methods to decide between two.",
            _schema(
                {
                    "methods": {"type": "array", "items": {"type": "string"}},
                    "item_id": _ITEM,
                    "segment": _SEGMENT,
                    "part": _PART,
                },
                ["methods"],
            ),
            score_methods,
        ),
        Tool(
            "compare_methods",
            "The paired difference between two methods with its 95% interval and a verdict. "
            "metric 'pinball' compares the forecasts; 'stock_at_fill_rate' (give fill_rate) "
            "compares the stock each needs for the same service, the fair decision comparison; "
            "'cost' compares cost per day, each at its own cheapest level or at service_level.",
            _schema(
                {
                    "method_a": _METHOD,
                    "method_b": _METHOD,
                    "metric": {
                        "type": "string",
                        "enum": ["pinball", "cost", "stock_at_fill_rate"],
                    },
                    "item_id": _ITEM,
                    "segment": _SEGMENT,
                    "service_level": {"type": "number"},
                    "fill_rate": {"type": "number", "description": "Between 0 and 1."},
                    "part": _PART,
                },
                ["method_a", "method_b"],
            ),
            compare_methods,
        ),
        Tool(
            "get_forecast",
            "The stored forecast of one item for one day: quantiles of total demand over the "
            "protection interval, with the actual total where it is known. Defaults to the "
            "latest day on record.",
            _schema(
                {
                    "item_id": _ITEM,
                    "method": _METHOD,
                    "date": {"type": "string", "description": "First day covered, as YYYY-MM-DD."},
                    "part": _PART,
                },
                ["item_id", "method"],
            ),
            get_forecast,
        ),
        Tool(
            "simulate_item",
            "Run the inventory simulator for one item at one service level from the stored "
            "forecast: fill rate, stock, and holding and lost-margin cost per day. Use it for "
            "what-if questions on the service level or the cost ratio. It cannot change the "
            "lead time.",
            _schema(
                {
                    "item_id": _ITEM,
                    "method": _METHOD,
                    "service_level": {"type": "number", "description": "Between 0.01 and 0.99."},
                    "cost_ratio": {
                        "type": "number",
                        "description": "Cost of a lost unit over a day of holding one. "
                        "Default: the config's.",
                    },
                    "part": _PART,
                },
                ["item_id", "method", "service_level"],
            ),
            simulate_item,
        ),
        Tool(
            "recommend_level",
            "The service level and the order-up-to level of one item for a target: 'cost_ratio' "
            "(value is the ratio; default the config's), 'service_level' (value is the level) "
            "or 'fill_rate' (value between 0 and 1). Returns what that level did on validation.",
            _schema(
                {
                    "item_id": _ITEM,
                    "method": _METHOD,
                    "target": {
                        "type": "string",
                        "enum": ["cost_ratio", "service_level", "fill_rate"],
                    },
                    "value": {"type": "number"},
                },
                ["item_id", "method"],
            ),
            recommend_level,
        ),
        Tool(
            "portfolio_results",
            "Rows of a stored report table: results over all items, with intervals. Topics: "
            "'stock_at_fill_rate' (methods at the same fill rate), 'cost_ratio' (other cost "
            "settings), 'lead_time_and_review' (lead times of 1, 3, 7 days and a weekly "
            "review), 'demand_patterns' (by demand class), 'service_level_rules', "
            "'shared_limit' and 'shared_limit_runs' (a cap on what all items may order). "
            "Narrow with methods and with where, a map of column to value.",
            _schema(
                {
                    "topic": {"type": "string", "enum": list(TOPICS)},
                    "methods": {"type": "array", "items": {"type": "string"}},
                    "where": {
                        "type": "object",
                        "description": 'Column to value, for example {"scenario": "lead_7"}.',
                    },
                    "part": _PART,
                },
                ["topic"],
            ),
            portfolio_results,
        ),
        Tool(
            "optimize_allocation",
            "The orders of one day when all items share a limit on what may be ordered, from "
            "the stored forecast of a method. State the limit with its unit: limit_in says "
            "what it counts ('units' or 'value' in dollars), and either amount gives it per "
            "day or theta gives it as a multiple of what the reference method orders on an "
            "average validation day. The rule is marginal analysis unless another is asked "
            "for. Stock is that of a replay of the part under the same rule and limit, or "
            "the positions you pass in stock. Returns the totals and the orders of the items "
            "cut most. It gives the orders of a day, not a cost or a fill rate.",
            _schema(
                {
                    "method": _METHOD,
                    "limit_in": _LIMIT_IN,
                    "amount": _AMOUNT,
                    "theta": {
                        "type": "number",
                        "description": "The limit as a multiple of the base: 1.0 is what the "
                        "reference method orders on an average validation day with no limit.",
                    },
                    "rule": {"type": "string", "enum": list(ALLOCATION_RULES)},
                    "date": {
                        "type": "string",
                        "description": "The day of the order, as YYYY-MM-DD. Default: the "
                        "latest day on record.",
                    },
                    "part": _PART,
                    "stock": {
                        "type": "object",
                        "description": "Item id to stock on hand plus on order, in units. "
                        "With it only these items share the limit, and the limit is an "
                        'amount. Example: {"FOODS_3_090": 12, "FOODS_3_120": 0}.',
                    },
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Item ids whose orders to show, instead of the items "
                        "cut most.",
                    },
                    "rows": {
                        "type": "integer",
                        "description": f"Orders to show, up to {MAX_ROWS}.",
                    },
                },
                ["method", "limit_in"],
            ),
            optimize_allocation,
        ),
        Tool(
            "verify_recommendation",
            "Check whether a recommendation can be carried out with what the repository "
            "holds, before you give it: the part may be read, the scenario was run, the "
            "method has a stored forecast, the service level is one a forecast is stored "
            "at, the orders are whole and none is below zero, and the orders keep a limit. "
            "Pass only what the recommendation has. Returns one verdict per check, with the "
            "reason. It does not say whether the recommendation is a good one.",
            _schema(
                {
                    "method": _METHOD,
                    "part": _PART,
                    "scenario": {
                        "type": "string",
                        "description": "default, lead_1, lead_3, lead_7 or weekly_review.",
                    },
                    "service_level": {"type": "number"},
                    "orders": {
                        "type": "object",
                        "description": 'Item id to units to order, for example {"FOODS_3_090": 8}.',
                    },
                    "limit_in": _LIMIT_IN,
                    "amount": _AMOUNT,
                    "theta": {
                        "type": "number",
                        "description": "The limit as a multiple of what the reference method "
                        "orders on an average validation day with no limit.",
                    },
                }
            ),
            verify_recommendation,
        ),
    )
}

_TYPES = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def check_arguments(tool: Tool, arguments: object) -> str | None:
    """What is wrong with ``arguments`` for ``tool``, or None if they fit its schema."""
    if not isinstance(arguments, dict):
        return "The arguments must be an object."
    properties = tool.input_schema["properties"]
    unknown = [name for name in arguments if name not in properties]
    if unknown:
        return f"Unknown arguments {unknown}. Known: {sorted(properties)}."
    missing = [name for name in tool.input_schema["required"] if name not in arguments]
    if missing:
        return f"Missing arguments {missing}."
    for name, value in arguments.items():
        spec = properties[name]
        kind = _TYPES[spec["type"]]
        if isinstance(value, bool) and spec["type"] in ("number", "integer"):
            return f"{name} must be a {spec['type']}."
        if not isinstance(value, kind):
            return f"{name} must be a {spec['type']}."
        if "enum" in spec and value not in spec["enum"]:
            return f"{name} must be one of {spec['enum']}."
        if spec["type"] == "array" and not all(isinstance(entry, str) for entry in value):
            return f"{name} must be a list of strings."
    return None


def call(ws: Workspace, name: str, arguments: object) -> tuple[str, bool]:
    """Run a tool. Returns the result as JSON text and whether it is an error.

    An unknown tool, arguments that do not fit, a request the workspace refuses and a
    failure inside a tool all come back as a message, never as an exception: the model
    reads it and decides what to do next.
    """
    if name not in TOOLS:
        return f"No tool {name!r}. Tools: {', '.join(TOOLS)}.", True
    tool = TOOLS[name]
    problem = check_arguments(tool, arguments)
    if problem:
        return problem, True
    try:
        result = tool.function(ws, **arguments)
    except ToolError as error:
        return str(error), True
    except Exception as error:  # noqa: BLE001 - a tool failure is a result, not a crash
        return (
            f"The tool failed ({type(error).__name__}: {error}). Report this; do not guess.",
            True,
        )
    return json.dumps(result, ensure_ascii=False), False


def api_tools() -> list[dict]:
    """The tool definitions in the shape the Messages API takes."""
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.input_schema,
            "eager_input_streaming": True,
        }
        for tool in TOOLS.values()
    ]


# ---- the fixed pipeline -----------------------------------------------------------------------


def advise(
    ws: Workspace,
    item_id: str,
    target: str = "cost_ratio",
    value: float | None = None,
) -> dict:
    """A recommendation for one item by a fixed rule, with no language model.

    The method is the one with the lowest mean pinball loss on validation in the item's
    demand class, among the methods with a stored forecast. When its paired difference to
    the reference method includes zero, the reference is kept: it is the simpler one. The
    level then comes from :func:`recommend_level`.
    """
    profile = profile_item(ws, item_id)
    column = ws.series(item_id)
    pattern = str(ws.patterns("validation")[column])
    stored = [
        name for name in ws.stored_methods("validation") if name in ws.cells("validation").methods
    ]
    if not stored:
        raise ToolError("No method has a stored forecast. Run `invopt constrained` first.")
    reference = ws.reference if ws.reference in stored else stored[0]
    candidates = [reference, *[name for name in stored if name != reference]]
    scores = score_methods(ws, candidates, segment=pattern)
    losses = {row["method"]: row["mean_pinball_loss"]["value"] for row in scores["methods"]}
    best = min(candidates, key=lambda name: losses[name])
    comparison = None
    chosen, reason = reference, "It is the only method with a stored forecast."
    if best != reference:
        comparison = compare_methods(ws, best, reference, metric="pinball", segment=pattern)
        if comparison["difference_pct"]["upper"] < 0:
            chosen = best
            reason = (
                f"{best} has the lower pinball loss on {pattern} items on validation, and "
                "the interval of the paired difference is clear of zero."
            )
        else:
            reason = (
                f"{best} has the lower pinball loss on {pattern} items, but the interval of "
                f"the paired difference includes zero, so the simpler {reference} is kept."
            )
    elif len(candidates) > 1:
        reason = f"{reference} has the lowest pinball loss on {pattern} items on validation."
    level = recommend_level(ws, item_id, chosen, target=target, value=value)
    return {
        "item_id": profile["item_id"],
        "demand_class": pattern,
        "method": chosen,
        "reason": reason,
        "profile": profile,
        "class_scores": scores,
        "comparison": comparison,
        "recommendation": level,
    }


def describe_advice(advice: Mapping) -> str:
    """The result of :func:`advise` as a few lines of text."""
    level = advice["recommendation"]
    outcome = level["on_validation_at_this_level"]
    order = level["order_up_to"]
    runs = advice["profile"]["flagged_zero_runs"]
    lines = [
        f"Item {advice['item_id']} ({advice['demand_class']} demand, "
        f"{advice['profile']['units_per_day']['last_364_days']} units a day over the last year).",
        f"Method: {compare.label_of(advice['method'])} ({advice['method']}). {advice['reason']}",
        f"Service level: {level['service_level']}, from {level['basis']}",
        f"Order-up-to level: {order['units']} units for an order placed on "
        f"{order['for_an_order_placed_on']}.",
        f"On validation at this level: fill rate {outcome['fill_rate_pct']}%, "
        f"{outcome['days_of_supply']} days of supply, cost {outcome['cost_per_day']} dollars a "
        f"day (holding {outcome['holding_per_day']}, lost margin "
        f"{outcome['lost_margin_per_day']}).",
    ]
    if (runs["share_of_days_pct"] or 0) >= 5:
        lines.append(
            f"Caution: {runs['share_of_days_pct']}% of its days lie in zero runs too long to be "
            "chance. They may be stockouts or delistings, so demand may be understated."
        )
    return "\n".join(lines)
