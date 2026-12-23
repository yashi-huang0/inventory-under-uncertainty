"""Monitoring: the input files, demand, the forecasts of a bundle and a replay of the window."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import invopt
from invopt import constrained, data, evaluate
from invopt.forecast import History
from invopt.policy.allocate import whole_units
from invopt.serving.bundle import (
    Bundle,
    ServingError,
    check_bundle,
    config_hash,
    date_of,
    forecast_days,
    iso,
    measured,
    number,
    options,
    row_of,
    utc_now,
)
from invopt.serving.orders import decision_settings

STATUSES = ("ok", "warn", "fail")
SALES_NOTE = "measured against recorded sales, which understate demand where a shelf was empty"
REPLAY_NOTE = (
    "a simulated replay of the window: recorded sales are replayed as demand, and the "
    "order-up-to policy is driven by the bundle's forecasts. No store's stock was read"
)
UNOBSERVABLE_NOTE = (
    "needs the demand behind an empty shelf, which exists here only because recorded "
    "sales are replayed as demand in a simulation"
)


# ---- monitoring ----------------------------------------------------------------------------


def _entry(check: str, status: str, **numbers) -> dict:
    return {"check": check, "status": status, **numbers}


def _worst(statuses: Sequence[str]) -> str:
    return max(statuses, key=STATUSES.index, default="ok")


def inspect_raw(
    raw_dir: str | Path,
    store_id: str | Sequence[str] | None,
    cat_id: str | None,
    known_ids: Sequence[str] | None = None,
) -> list[dict]:
    """Checks of the input files as they are, before ``data.load_m5`` reads them.

    ``load_m5`` refuses a record with a gap, a NaN or a negative sale, and reads a
    repeated item as a second series. These checks count such things instead, so that a
    report can say what is wrong: days with no date or missing between the first and the
    last, dates that occur twice, item rows that occur twice, cells that are no number,
    negative or no whole number, and with ``known_ids`` the items a bundle does not know.
    """
    raw_dir = Path(raw_dir)
    lacking = [name for name in data.REQUIRED_FILES if not (raw_dir / name).is_file()]
    if lacking:
        return [_entry("files", "fail", missing=lacking)]
    sales_file = raw_dir / data.SALES_FILE
    with open(sales_file, newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), [])
    sales = pd.read_csv(sales_file)
    calendar = pd.read_csv(raw_dir / data.CALENDAR_FILE, parse_dates=["date"])
    keep = pd.Series(True, index=sales.index)
    if store_id is not None:
        keep &= sales["store_id"].isin([store_id] if isinstance(store_id, str) else list(store_id))
    if cat_id is not None:
        keep &= sales["cat_id"] == cat_id
    sales = sales.loc[keep].reset_index(drop=True)
    if sales.empty:
        return [_entry("files", "fail", missing=[f"series of {store_id!r} / {cat_id!r}"])]

    labels = [name for name in header if name.startswith("d_")]
    repeated = len(labels) - len(set(labels))
    by_label = calendar.drop_duplicates("d").set_index("d")["date"]
    dates = [by_label.get(label) for label in dict.fromkeys(labels)]
    undated = sum(date is None or pd.isna(date) for date in dates)
    dated = pd.DatetimeIndex([date for date in dates if date is not None and not pd.isna(date)])
    span = (dated.max() - dated.min()).days + 1 if len(dated) else 0
    absent = span - dated.nunique() + undated
    twice = len(dated) - dated.nunique() + repeated
    steps = np.diff(dated.to_numpy()) / np.timedelta64(1, "D") if len(dated) > 1 else np.array([])
    out = [
        _entry(
            "missing_dates",
            "fail" if absent else "ok",
            count=int(absent),
            days_with_no_date=int(undated),
            first=iso(dated[:-1][steps > 1][0] + pd.Timedelta(days=1))
            if (steps > 1).any()
            else None,
        ),
        _entry(
            "duplicate_dates",
            "fail" if twice or (steps < 0).any() else "ok",
            count=int(twice),
            out_of_order=bool((steps < 0).any()),
        ),
    ]

    rows = sales.duplicated(["item_id", "store_id"])
    first = sales.loc[rows, "item_id"].iloc[0] if rows.any() else None
    out.append(
        _entry(
            "duplicate_item_rows",
            "fail" if rows.any() else "ok",
            count=int(rows.sum()),
            first=first,
        )
    )

    columns = [name for name in sales.columns if name.startswith("d_")]
    cells = sales[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(cells)
    kinds = {
        "missing_sales": (~finite, "fail"),
        "negative_sales": (finite & (cells < 0), "fail"),
        "non_integer_sales": (finite & (cells != np.round(cells)), "warn"),
    }
    for check, (bad, status) in kinds.items():
        series = sales.loc[bad.any(axis=1), "item_id"]
        out.append(
            _entry(
                check,
                status if bad.any() else "ok",
                cells=int(bad.sum()),
                series=int(len(series)),
                first=series.iloc[0] if len(series) else None,
            )
        )

    if known_ids is not None:
        ids = list(sales["item_id"].astype(str) + "_" + sales["store_id"].astype(str))
        new = [name for name in dict.fromkeys(ids) if name not in set(known_ids)]
        gone = [name for name in known_ids if name not in set(ids)]
        same_order = list(dict.fromkeys(ids)) == list(known_ids)
        out.append(
            _entry(
                "items_of_the_bundle",
                "ok" if same_order else "fail",
                unknown_items=len(new),
                items_not_there=len(gone),
                first=(new or gone or [None])[0],
            )
        )
    return out


def _change(now: float, reference: float | None) -> float | None:
    if reference is None or not reference:
        return None
    return (now - reference) / reference


def _drift(check: str, now: float, reference: float | None, settings: Mapping) -> dict:
    change = _change(now, reference)
    status = "ok"
    if change is None:
        status = "warn"
    elif abs(change) >= float(settings["drift_fail"]):
        status = "fail"
    elif abs(change) >= float(settings["drift_warn"]):
        status = "warn"
    return _entry(
        check,
        status,
        value=number(now),
        reference=reference,
        relative_change=None if change is None else number(change),
        warn_at=float(settings["drift_warn"]),
        fail_at=float(settings["drift_fail"]),
    )


def _forecast_checks(
    demand: np.ndarray,
    quantiles: np.ndarray,
    mean: np.ndarray,
    taus: Sequence[float],
    levels: Sequence[float],
    horizon: int,
    settings: Mapping,
) -> list[dict]:
    """Bias, pinball loss and coverage over the windows of the period that have ended."""
    if demand.shape[0] < horizon:
        return [
            _entry("forecast", "warn", note="The window is shorter than the protection interval.")
        ]
    actual = evaluate.horizon_totals(demand, horizon)
    scored = actual.shape[0]
    sold, expected = float(actual.sum()), float(mean[:scored].sum())
    bias = _change(expected, sold)
    limit = float(settings["bias_warn"])
    out = [
        _entry(
            "bias",
            "warn" if bias is None or abs(bias) >= limit else "ok",
            value=None if bias is None else number(bias),
            forecast_units=number(expected),
            sold_units=number(sold),
            windows=int(scored),
            warn_at=limit,
        )
    ]
    stored = np.asarray(taus, dtype=float)
    pinball, covered = {}, {}
    for level in levels:
        at = np.flatnonzero(np.isclose(stored, float(level), atol=1e-9))
        if len(at):
            forecast = quantiles[int(at[0]), :scored]
            pinball[f"{float(level):g}"] = evaluate.pinball_loss(actual, forecast, float(level))
            covered[f"{float(level):g}"] = evaluate.coverage(actual, forecast)
    if not pinball:
        return out
    short = max(float(level) - share for level, share in covered.items())
    limit = float(settings["coverage_warn"])
    out.append(
        _entry(
            "pinball_loss",
            "ok",
            value=number(np.mean(list(pinball.values()))),
            by_level={level: number(loss) for level, loss in pinball.items()},
            note="The mean over the service levels; lower is better. No threshold is set.",
        )
    )
    out.append(
        _entry(
            "coverage",
            "warn" if short >= limit else "ok",
            by_level={level: number(share) for level, share in covered.items()},
            largest_shortfall=number(max(short, 0.0)),
            warn_at=limit,
        )
    )
    return out


def _inventory_checks(
    demand: np.ndarray, quantiles: np.ndarray, price: np.ndarray, setup: Mapping, settings: Mapping
) -> list[dict]:
    """The window replayed with the order-up-to policy at the level with no limit."""
    forecast = constrained.StoredForecast(
        "bundle", tuple(setup["taus"]), 0, setup["horizon"], whole_units(quantiles), ""
    )
    result, _ = constrained.replay(
        demand,
        forecast,
        "no_limit",
        target=setup["target"],
        lead_time=setup["lead_time"],
        review_period=setup["review_period"],
    )
    warmup = min(setup["warmup_days"], demand.shape[0] - 1)
    counted = (np.arange(demand.shape[0]) >= warmup)[:, None]
    scores = evaluate.summarize(
        result, price, setup["holding_rate"], setup["stockout_margin"], mask=counted
    )
    days = slice(warmup, None)
    empty = float((result.on_hand_end[days] <= 0).mean())
    limit = float(settings["empty_shelf_warn"])
    return [
        _entry(
            "stock_value",
            "ok",
            observable=True,
            value=number((result.on_hand_end[days] * price).sum(axis=1).mean()),
            days_of_supply=number(scores["days_of_supply"]),
            note="Stock at the end of an average day, at the price known before the window.",
        ),
        _entry(
            "empty_shelf_share",
            "warn" if empty >= limit else "ok",
            observable=True,
            value=number(empty),
            warn_at=limit,
            note="Share of item-days that end with no stock.",
        ),
        _entry(
            "fill_rate",
            "ok",
            observable=False,
            value=number(scores["fill_rate"]),
            note=UNOBSERVABLE_NOTE,
        ),
        _entry(
            "lost_sales",
            "ok",
            observable=False,
            units=number(result.lost_sales[days].sum()),
            value=number((result.lost_sales[days] * price).sum()),
            note=UNOBSERVABLE_NOTE,
        ),
    ]


def monitor(
    bundle: Bundle, config: Mapping, date: str | None = None, window: int | None = None
) -> dict:
    """The monitoring report for the ``window`` days before ``date``.

    Four groups of checks, each with a status (``ok``, ``warn`` or ``fail``) and the
    numbers behind it: the input files, demand against the training window of the
    bundle, the bundle's forecasts against recorded sales, and a replay of the window
    through the simulator. When the input files fail, the other groups are left out:
    the data cannot be loaded.

    Args:
        bundle: The model. No model is fitted.
        config: The config; ``serving`` holds the window and the thresholds.
        date: The day after the window. Default: the day after the last on record.
        window: Days in the window. Default: ``serving.window_days``.
    """
    settings = options(config)
    window = int(settings["window_days"] if window is None else window)
    setup = decision_settings(config)
    if window < max(setup["horizon"], 2):
        raise ServingError("The window must hold at least a protection interval, and two days.")
    source = config["data"]
    report = {
        **bundle.describe(),
        "config_matches_bundle": config_hash(config, bundle.model)
        == bundle.manifest["config_hash"],
        "status": "ok",
        "date": None,
        "window": {"days": window},
        "groups": {},
        "package_version": invopt.__version__,
        "created_utc": utc_now(),
    }
    groups = report["groups"]
    quality = inspect_raw(
        source["raw_dir"], source["store_id"], source["cat_id"], bundle.manifest["items"]["ids"]
    )
    groups["data_quality"] = {
        "note": "The input files as they are, whole record.",
        "checks": quality,
    }
    subset = None
    if _worst([entry["status"] for entry in quality]) != "fail":
        try:
            subset = data.load_m5(source["raw_dir"], source["store_id"], source["cat_id"])
        except (ValueError, KeyError, FileNotFoundError) as error:
            quality.append(_entry("loads", "fail", error=str(error)))
    if subset is None:
        report["status"] = "fail"
        report["left_out"] = (
            "demand, forecast and inventory: the input files failed, see data_quality"
        )
        return report

    history = History.from_subset(subset)
    no_price = (history.demand > 0) & ~np.isfinite(history.prices)
    quality.append(
        _entry("sales_without_price", "warn" if no_price.any() else "ok", cells=int(no_price.sum()))
    )
    cutoff = check_bundle(bundle, history, setup["horizon"])
    stop = row_of(history, date)
    start = stop - window
    if start < cutoff:
        raise ServingError(
            f"The {window} days before {iso(date_of(history, stop))} start before the training "
            f"cutoff of the bundle, {iso(date_of(history, cutoff))}. It forecasts later days only."
        )
    report["date"] = iso(date_of(history, stop))
    report["window"].update(first=iso(history.dates[start]), last=iso(history.dates[stop - 1]))
    demand = history.demand[start:stop]
    reference = bundle.manifest["reference"]
    groups["demand"] = {
        "note": f"The window against the {reference['days']} days the model was trained on.",
        "checks": [
            _drift(
                "mean_daily_units",
                demand.sum(axis=1).mean(),
                reference["mean_daily_units"],
                settings,
            ),
            _drift("zero_share", (demand == 0).mean(), reference["zero_share"], settings),
        ],
    }

    taus = setup["taus"]
    (quantiles, mean), seconds, peak = measured(
        lambda: forecast_days(bundle, history, cutoff, start, stop, taus)
    )
    report["predict"] = {
        "seconds": round(seconds, 3),
        "peak_memory_mb": round(peak, 1),
        "memory_counted": "Python and numpy allocations (tracemalloc); not LightGBM's own",
        "days": int(window),
        "items": int(demand.shape[1]),
        "levels": len(taus),
    }
    groups["forecast"] = {
        "note": f"Forecasts made day by day from the rows before each day; {SALES_NOTE}.",
        "checks": _forecast_checks(
            demand,
            quantiles,
            mean,
            taus,
            config["forecast"]["service_levels"],
            setup["horizon"],
            settings,
        ),
    }
    groups["inventory"] = {
        "note": f"{REPLAY_NOTE}. Level {setup['target']:.4f}, the first {setup['warmup_days']} "
        "day(s) left out.",
        "checks": _inventory_checks(
            demand, quantiles, constrained.known_price(history.prices, start), setup, settings
        ),
    }
    report["status"] = _worst(
        [entry["status"] for group in groups.values() for entry in group["checks"]]
    )
    return report


def _shown(value: object) -> str:
    """A number of a report as the table prints it."""
    if isinstance(value, dict):
        return " ".join(f"{key}:{_shown(entry)}" for key, entry in value.items())
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    return str(value)


def format_monitor(report: Mapping) -> str:
    """A monitoring report as a short table: one line per check."""
    lines = [
        f"Bundle {report['bundle_id']} ({report['model']}, cutoff {report['training_cutoff']}), "
        f"config hash {str(report['config_hash'])[:12]}"
        + ("" if report["config_matches_bundle"] else " (the config has changed since)"),
    ]
    window = report["window"]
    if "first" in window:
        lines.append(f"Window: {window['days']} days, {window['first']} to {window['last']}")
    lines.append(f"{'group':<14}{'check':<22}{'status':<8}numbers")
    for name, group in report["groups"].items():
        for entry in group["checks"]:
            shown = []
            for key, value in entry.items():
                if key not in ("check", "status", "note") and value is not None:
                    shown.append(f"{key}={_shown(value)}")
            lines.append(f"{name:<14}{entry['check']:<22}{entry['status']:<8}{', '.join(shown)}")
    if "left_out" in report:
        lines.append(f"Left out: {report['left_out']}")
    if "predict" in report:
        took = report["predict"]
        lines.append(
            f"Predict step: {took['seconds']} s, peak {took['peak_memory_mb']} MB "
            f"({took['days']} days, {took['items']} items, {took['levels']} levels)"
        )
    lines.append(f"Status: {report['status']}")
    return "\n".join(lines)
