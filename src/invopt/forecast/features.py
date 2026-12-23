"""Features for the machine learning forecasters.

One row of features describes one item on one day ``d`` and is used to forecast that
item's demand over days ``d, ..., d + horizon - 1``. Demand and price enter through rows
before ``d`` only. The calendar is known in advance, so weekdays, SNAP days and events are
read for the window itself and for the week after it.

The choices follow the exploratory analysis: recent levels at several lengths because
item levels shift, the same weekdays in earlier weeks, the share of zero days and the
time since the last sale for intermittent items, SNAP days by state, events by type with
the days that follow them, and price as a level against the item's own long-run mean.
No feature is missing: where a quantity is not known yet it is zero, or one for a ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invopt.forecast.base import History
from invopt.forecast.classical import (
    _active,
    _trailing,
    daily_sigma,
    moving_average_rate,
    seasonal_naive_totals,
    tsb_rate,
    window_totals,
)

LAGS = (1, 2, 3, 7, 14, 28)
MEAN_WINDOWS = (7, 28, 91, 364)
SIGMA_WINDOWS = (28, 91)
ZERO_WINDOWS = (28, 91)
EVENT_TYPES = ("Sporting", "Cultural", "National", "Religious")
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
CLOSED_EVENTS = ("Christmas",)  # the stores are shut
MAX_SINCE_SALE = 91
MAX_AGE = 728
PRICE_REFERENCE_DAYS = 364


@dataclass(frozen=True)
class FeatureTable:
    """Features and targets for the windows that start on rows ``first_row`` and later.

    Attributes:
        values: Shape (rows, items, features), float32.
        names: One name per feature.
        is_count: True for features measured in units sold or in days. A linear model or
            a network takes these in logs.
        target: Demand over each window, shape (rows, items). NaN where the window runs
            past the end of the data.
        usable: True where the item has sold before the row, shape (rows, items). Other
            cells are not demand yet: they are neither trained on nor forecast.
        first_row: The day of row 0.
    """

    values: np.ndarray
    names: tuple[str, ...]
    is_count: np.ndarray
    target: np.ndarray
    usable: np.ndarray
    first_row: int

    def rows(self, start: int, stop: int) -> slice:
        """The slice of this table that holds days ``start`` to ``stop - 1``."""
        if not self.first_row <= start <= stop <= self.first_row + self.values.shape[0]:
            raise ValueError("The days asked for are not in the table.")
        return slice(start - self.first_row, stop - self.first_row)


def _shifted(values: np.ndarray, lag: int) -> np.ndarray:
    """Row ``d`` holds row ``d - lag`` of ``values``; zero where that is before the start."""
    out = np.zeros_like(values, dtype=float)
    if lag < values.shape[0]:
        out[lag:] = values[: values.shape[0] - lag]
    return out


def _since_last_sale(demand: np.ndarray, cap: int) -> np.ndarray:
    """Days from the latest sale before each day to that day, capped. Zero before any sale."""
    n_days = demand.shape[0]
    day = np.arange(n_days)[:, None]
    last = np.maximum.accumulate(np.where(demand > 0, day, -1), axis=0)
    last_before = np.vstack([np.full((1, demand.shape[1]), -1), last[:-1]])
    return np.where(last_before >= 0, np.minimum(day - last_before, cap), 0.0)


def _same_window_mean(demand: np.ndarray, horizon: int, weeks: int) -> np.ndarray:
    """Mean over the last ``weeks`` weeks of the demand on the window's weekdays.

    Weeks that reach before the start of the data are left out. Zero if none is left.
    """
    n_days = demand.shape[0]
    days = np.arange(n_days)
    total = np.zeros_like(demand)
    count = np.zeros(n_days)
    for week in range(weeks):
        part = np.zeros_like(demand)
        inside = np.ones(n_days, dtype=bool)
        for step in range(horizon):
            source = days + step - 7 * (step // 7 + 1 + week)
            inside &= source >= 0
            part += demand[np.where(source >= 0, source, 0)]
        total += np.where(inside[:, None], part, 0.0)
        count += inside
    return total / np.maximum(count, 1)[:, None]


def _window_count(flag: np.ndarray, n_days: int, offset: int, length: int) -> np.ndarray:
    """For each day ``d``: the sum of ``flag`` over ``length`` days from ``d + offset``."""
    running = np.concatenate([[0.0], np.cumsum(flag, dtype=float)])
    start = np.arange(n_days) + offset
    return running[start + length] - running[start]


def _calendar_columns(
    history: History, horizon: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Calendar features per day, and SNAP days in the window per state, shape (days,) each."""
    n_days = history.n_days
    reach = n_days + horizon + 7
    dates = history.dates[0] + pd.to_timedelta(np.arange(reach), unit="D")
    calendar = history.calendar.reindex(dates)

    def text(name: str) -> pd.Series:
        if name in calendar:
            return calendar[name]
        return pd.Series([None] * reach, index=dates, dtype=object)

    def flag(mask: pd.Series) -> np.ndarray:
        return mask.fillna(False).to_numpy(dtype=bool)

    names = [text("event_name_1"), text("event_name_2")]
    types = [text("event_type_1"), text("event_type_2")]
    out: dict[str, np.ndarray] = {}
    weekday = dates.day_of_week.to_numpy()[:n_days]
    for code, label in enumerate(WEEKDAYS):
        out[f"weekday_{label}"] = (weekday == code).astype(float)
    angle = 2.0 * np.pi * dates.day_of_year.to_numpy()[:n_days] / 365.25
    out["year_sin"], out["year_cos"] = np.sin(angle), np.cos(angle)
    for kind in EVENT_TYPES:
        of_kind = flag(types[0].eq(kind)) | flag(types[1].eq(kind))
        out[f"event_{kind.lower()}"] = _window_count(of_kind, n_days, 0, horizon)
    any_event = flag(names[0].notna()) | flag(names[1].notna())
    out["events_next_week"] = _window_count(any_event, n_days, horizon, 7)
    closed = flag(names[0].isin(CLOSED_EVENTS)) | flag(names[1].isin(CLOSED_EVENTS))
    out["closed_days"] = _window_count(closed, n_days, 0, horizon)

    snap: dict[str, np.ndarray] = {}
    for name in calendar.columns:
        if str(name).startswith("snap_"):
            days = np.nan_to_num(calendar[name].to_numpy(dtype=float))
            snap[str(name)[5:]] = _window_count(days, n_days, 0, horizon)
    return out, snap


def build_features(history: History, horizon: int, first_row: int = 0) -> FeatureTable:
    """Features and targets for every item and every day from ``first_row`` on.

    Args:
        history: The data a forecaster is given.
        horizon: Days in the window to forecast.
        first_row: First day to build a row for. Earlier days are still read as history.

    Returns:
        A :class:`FeatureTable`. The features of day ``d`` read demand and price rows
        before ``d`` only, and the calendar up to a week past the window.
    """
    demand = np.asarray(history.demand, dtype=float)
    n_days, n_items = demand.shape
    if horizon < 1 or not 0 <= first_row < n_days:
        raise ValueError("horizon must be positive and first_row a day in the data.")
    active = _active(demand)
    keep = slice(first_row, n_days)
    columns: list[np.ndarray] = []
    names: list[str] = []
    is_count: list[bool] = []

    def add(name: str, values: np.ndarray, count: bool = False) -> None:
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:  # one value per day, the same for every item
            values = np.broadcast_to(values[:, None], (n_days, n_items))
        columns.append(values[keep].astype(np.float32))
        names.append(name)
        is_count.append(count)

    for lag in LAGS:
        add(f"lag_{lag}", _shifted(demand, lag), count=True)
    for window in MEAN_WINDOWS:
        add(f"mean_{window}", moving_average_rate(demand, window), count=True)
    for window in SIGMA_WINDOWS:
        add(f"sigma_{window}", daily_sigma(demand, window), count=True)
    last_week = seasonal_naive_totals(demand, horizon)
    add("same_window_1w", np.nan_to_num(last_week, nan=0.0), count=True)
    add("same_window_4w", _same_window_mean(demand, horizon, 4), count=True)
    add("tsb", tsb_rate(demand) * horizon, count=True)
    for window in ZERO_WINDOWS:
        zeros, days = _trailing((demand == 0).astype(float), active, window)
        add(f"zero_share_{window}", np.where(days > 0, zeros / np.maximum(days, 1), 0.0))
    add("days_since_sale", _since_last_sale(demand, MAX_SINCE_SALE), count=True)
    age = np.vstack([np.zeros((1, n_items)), np.cumsum(active, axis=0)[:-1]])
    add("age", np.minimum(age, MAX_AGE), count=True)

    if history.prices is None:
        add("log_price", np.zeros((n_days, n_items)))
        add("price_ratio", np.ones((n_days, n_items)))
    else:
        prices = np.asarray(history.prices, dtype=float)
        known = np.isfinite(prices) & (prices > 0)
        total, count = _trailing(np.where(known, prices, 0.0), known, PRICE_REFERENCE_DAYS)
        reference = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        latest = np.vstack([np.full((1, n_items), np.nan), np.where(known, prices, np.nan)[:-1]])
        seen = np.isfinite(latest) & np.isfinite(reference)
        add("log_price", np.where(seen, np.log(np.where(seen, latest, 1.0)), 0.0))
        add("price_ratio", np.where(seen, latest / np.where(seen, reference, 1.0), 1.0))

    by_day, snap = _calendar_columns(history, horizon)
    for name, values in by_day.items():
        add(name, values)
    states = history.items["state_id"].to_numpy() if "state_id" in history.items else None
    snap_days = np.zeros((n_days, n_items))
    if states is not None:
        for state, values in snap.items():
            snap_days[:, states == state] = values[:, None]
    add("snap_days", snap_days)
    if "dept_id" in history.items:
        codes, labels = pd.factorize(history.items["dept_id"].to_numpy(), sort=True)
        for code, label in enumerate(labels):
            add(f"dept_{label}", np.broadcast_to((codes == code).astype(float), (n_days, n_items)))

    seen_before = np.vstack([np.zeros((1, n_items), dtype=bool), active[:-1]])
    return FeatureTable(
        values=np.stack(columns, axis=-1),
        names=tuple(names),
        is_count=np.array(is_count),
        target=window_totals(demand, horizon)[keep],
        usable=seen_before[keep],
        first_row=first_row,
    )
