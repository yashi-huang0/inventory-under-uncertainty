"""Calendar effects on demand: weekday, month, SNAP days and special events.

The functions work on a daily total (a Series indexed by date) or on a table of daily
totals with one column per group, and on the ``calendar`` table from ``load_m5``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from invopt.eda._util import group_sum, ols

WEEKDAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
EVENT_SLOTS = (("event_name_1", "event_type_1"), ("event_name_2", "event_type_2"))


def aggregate_demand(
    demand: pd.DataFrame, items: pd.DataFrame | None = None, by: str | list[str] | None = None
) -> pd.Series | pd.DataFrame:
    """Daily total over all series, or one column of daily totals per group.

    Args:
        demand: Daily demand, shape (days, series).
        items: The ``items`` table from ``load_m5``. Needed when ``by`` is given.
        by: Column or columns of ``items`` to group by, for example ``"dept_id"`` or
            ``["state_id", "cat_id"]``. Several keys are joined with an underscore.
    """
    if by is None:
        return demand.sum(axis=1).rename("total")
    if items is None:
        raise ValueError("items is required when grouping.")
    keys = [by] if isinstance(by, str) else list(by)
    labels = items.loc[demand.columns, keys[0]].astype(str)
    for key in keys[1:]:
        labels = labels + "_" + items.loc[demand.columns, key].astype(str)
    return group_sum(demand, labels.to_numpy())


def weekday_profile(total: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Mean demand on each weekday divided by the overall mean. Saturday first, as in M5."""
    profile = total.groupby(total.index.day_name()).mean() / total.mean()
    return profile.reindex(WEEKDAYS)


def monthly_profile(
    total: pd.Series | pd.DataFrame, full_years_only: bool = True
) -> pd.Series | pd.DataFrame:
    """Mean demand in each calendar month divided by the overall mean.

    With ``full_years_only`` the first and last partial years are dropped, so a trend does
    not masquerade as a monthly pattern. If no year is complete, all the data is used.
    """
    if full_years_only:
        days = pd.Series(1, index=total.index).groupby(total.index.year).sum()
        full_years = days.index[days >= 365]
        if len(full_years) > 0:
            total = total[total.index.year.isin(full_years)]
    return total.groupby(total.index.month).mean() / total.mean()


def snap_uplift(total: pd.Series, snap: pd.Series | np.ndarray) -> pd.Series:
    """Demand on SNAP days relative to other days.

    ``raw`` is the plain ratio of means. ``weekday_adjusted`` takes the ratio within each
    weekday and averages the seven ratios, so an uneven mix of weekdays cannot drive it.
    SNAP days fall early in the month, so the effect cannot be told apart from any other
    start-of-month effect.
    """
    snap = np.asarray(snap).astype(bool)
    values = total.to_numpy(dtype=float)
    weekday = total.index.day_of_week.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = values[snap].mean() / values[~snap].mean() if snap.any() else np.nan
        ratios = []
        for day in range(7):
            on, off = values[snap & (weekday == day)], values[~snap & (weekday == day)]
            if on.size and off.size and off.mean() > 0:
                ratios.append(on.mean() / off.mean())
    return pd.Series(
        {
            "raw": raw,
            "weekday_adjusted": float(np.mean(ratios)) if ratios else np.nan,
            "snap_days": int(snap.sum()),
        }
    )


def event_days(calendar: pd.DataFrame) -> pd.DataFrame:
    """Long table of events: one row per date and event, with ``event_name`` and ``event_type``."""
    frames = []
    for name_col, type_col in EVENT_SLOTS:
        if name_col not in calendar:
            continue
        part = calendar[[name_col, type_col]].dropna(subset=[name_col])
        part = part.rename(columns={name_col: "event_name", type_col: "event_type"})
        frames.append(part.rename_axis("date").reset_index())
    if not frames:
        return pd.DataFrame(columns=["date", "event_name", "event_type"])
    return pd.concat(frames, ignore_index=True).sort_values(
        "date", kind="stable", ignore_index=True
    )


def weekday_baseline(total: pd.Series, n_weeks: int = 4) -> pd.Series:
    """Typical demand for each day: the median of the same weekday in the weeks around it.

    Uses the ``n_weeks`` weeks before and the ``n_weeks`` weeks after, not the day itself.
    The median keeps one unusual neighbouring week from moving the baseline.
    """
    shifts = [total.shift(7 * k) for k in range(-n_weeks, n_weeks + 1) if k != 0]
    return pd.concat(shifts, axis=1).median(axis=1).rename("baseline")


def event_study(
    total: pd.Series, calendar: pd.DataFrame, window: int = 7, by: str = "event_type"
) -> pd.DataFrame:
    """Demand around events, as a ratio to the weekday baseline.

    Returns a table indexed by day offset from ``-window`` to ``window`` (0 is the event
    day), one column per event type or event name, holding the mean ratio over all
    occurrences. 1.0 means a normal day.
    """
    baseline = weekday_baseline(total).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(baseline > 0, total.to_numpy(dtype=float) / baseline, np.nan)
    position = pd.Series(np.arange(len(total)), index=total.index)
    offsets = np.arange(-window, window + 1)
    columns = {}
    for group, part in event_days(calendar).groupby(by):
        at = position.reindex(pd.DatetimeIndex(part["date"])).dropna().to_numpy(dtype=int)
        if at.size == 0:
            continue
        index = at[:, None] + offsets[None, :]
        inside = (index >= 0) & (index < len(total))
        values = np.where(inside, ratio[np.clip(index, 0, len(total) - 1)], np.nan)
        counts = np.isfinite(values).sum(axis=0)
        columns[group] = np.where(
            counts > 0, np.nansum(values, axis=0) / np.maximum(counts, 1), np.nan
        )
    return pd.DataFrame(columns, index=pd.Index(offsets, name="offset"))


def event_uplift(total: pd.Series, calendar: pd.DataFrame) -> pd.DataFrame:
    """Each named event's demand ratio the day before, on the day, and the day after.

    One row per event name with ``event_type``, ``n`` (occurrences in the data) and the
    three ratios to the weekday baseline, sorted by the ratio on the day.
    """
    events = event_days(calendar)
    events = events[events["date"].isin(total.index)]
    study = event_study(total, calendar, window=1, by="event_name").T
    study.columns = ["day_before", "on_day", "day_after"]
    info = events.groupby("event_name").agg(event_type=("event_type", "first"), n=("date", "size"))
    return info.join(study).sort_values("on_day")


def calendar_regression(
    total: pd.Series,
    calendar: pd.DataFrame,
    snap_col: str | None = None,
    drop_closed: bool = True,
) -> tuple[pd.DataFrame, float]:
    """Regress log(1 + demand) on weekday, month, year, SNAP and event type.

    Each effect is adjusted for the others, which the raw profiles are not. Reference
    levels are Saturday, the first month present and the first year present.

    Args:
        total: Daily demand total, indexed by date.
        calendar: The ``calendar`` table from ``load_m5``.
        snap_col: SNAP column to include, for example ``"snap_CA"``.
        drop_closed: Leave out days with zero demand (store closures such as Christmas),
            which would otherwise dominate a log regression.

    Returns:
        ``effects``: one row per term with ``group``, ``term``, ``coef``, ``se`` and
        ``effect`` (``exp(coef)``, the multiplicative effect on demand).
        ``r2``: share of the variance of log demand the calendar explains.
    """
    cal = calendar.loc[total.index]
    names: list[tuple[str, str]] = [("intercept", "intercept")]
    columns = [np.ones(len(total))]

    def add_dummies(group: str, labels: np.ndarray, levels: list) -> None:
        for level in levels[1:]:
            names.append((group, str(level)))
            columns.append((labels == level).astype(float))

    weekday = total.index.day_name().to_numpy()
    add_dummies("weekday", weekday, [day for day in WEEKDAYS if day in set(weekday)])
    add_dummies("month", total.index.month.to_numpy(), sorted(set(total.index.month)))
    add_dummies("year", total.index.year.to_numpy(), sorted(set(total.index.year)))
    if snap_col is not None:
        names.append(("snap", snap_col))
        columns.append(cal[snap_col].to_numpy(dtype=float))
    events = event_days(cal)
    for event_type in sorted(events["event_type"].dropna().unique()):
        dates = events.loc[events["event_type"] == event_type, "date"]
        names.append(("event", str(event_type)))
        columns.append(total.index.isin(dates).astype(float))

    design = np.column_stack(columns)
    target = np.log1p(total.to_numpy(dtype=float))
    keep = total.to_numpy() > 0 if drop_closed else np.ones(len(total), dtype=bool)
    fit = ols(design[keep], target[keep])
    effects = pd.DataFrame(
        {
            "group": [group for group, _ in names],
            "term": [term for _, term in names],
            "coef": fit["coef"],
            "se": fit["se"],
            "effect": np.exp(fit["coef"]),
        }
    )
    return effects, float(fit["r2"])
