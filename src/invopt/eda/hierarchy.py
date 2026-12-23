"""The M5 hierarchy: aggregation levels and comovement across stores, states and departments.

Everything here works on sums of series. Three questions are covered: how noisy demand is
at each level of the hierarchy, how much stores and departments move together once the
movement they all share is removed, and whether the same item behaves alike in two stores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from invopt.eda._util import aggregate_time, ols
from invopt.eda.calendar_effects import aggregate_demand, snap_uplift
from invopt.eda.series_profile import demand_classes

# The twelve aggregation levels of the M5 competition, by the item columns that define them.
LEVELS: dict[int, tuple[str, ...]] = {
    1: (),
    2: ("state_id",),
    3: ("store_id",),
    4: ("cat_id",),
    5: ("dept_id",),
    6: ("state_id", "cat_id"),
    7: ("state_id", "dept_id"),
    8: ("store_id", "cat_id"),
    9: ("store_id", "dept_id"),
    10: ("item_id",),
    11: ("item_id", "state_id"),
    12: ("item_id", "store_id"),
}


def aggregate_level(demand: pd.DataFrame, items: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Daily totals of the series that share ``keys``. No keys gives one ``total`` column."""
    if not keys:
        return demand.sum(axis=1).to_frame("total")
    return aggregate_demand(demand, items, list(keys))


def level_summary(
    demand: pd.DataFrame, items: pd.DataFrame, levels: Mapping[int, Sequence[str]] | None = None
) -> pd.DataFrame:
    """How sparse and how variable demand is at each aggregation level.

    Returns one row per level with ``n_series``, ``zero_share`` (zero cells over active
    cells), the median ``adi`` and ``cv2``, the share of series in each demand class, and
    ``weekly_cv``: the median coefficient of variation of weekly sales.
    """
    rows = []
    for level, keys in (LEVELS if levels is None else levels).items():
        totals = aggregate_level(demand, items, keys)
        values = totals.to_numpy(dtype=float)
        active = np.maximum.accumulate(values > 0, axis=0)
        classes = demand_classes(totals)
        shares = classes["pattern"].value_counts(normalize=True)
        weekly = aggregate_time(totals, 7).to_numpy(dtype=float)
        rows.append(
            {
                "level": level,
                "defined_by": " x ".join(key.removesuffix("_id") for key in keys) or "total",
                "n_series": totals.shape[1],
                "zero_share": ((values == 0) & active).sum() / max(int(active.sum()), 1),
                "adi": classes["adi"].median(),
                "cv2": classes["cv2"].median(),
                **{name: float(shares.get(name, 0.0)) for name in _CLASSES},
                "weekly_cv": float(np.nanmedian(_active_cv(weekly))),
            }
        )
    return pd.DataFrame(rows).set_index("level")


_CLASSES = ("smooth", "erratic", "intermittent", "lumpy")


def _active_cv(values: np.ndarray) -> np.ndarray:
    """Coefficient of variation of each column from its first nonzero row onward."""
    active = np.maximum.accumulate(values > 0, axis=0)
    n = active.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(active, values, 0.0).sum(axis=0) / n
        var = np.where(active, (values - mean) ** 2, 0.0).sum(axis=0) / n
        return np.where((n > 1) & (mean > 0), np.sqrt(var) / mean, np.nan)


def weekly_log_changes(totals: pd.DataFrame | pd.Series, period: int = 7) -> pd.DataFrame:
    """Period-over-period log change of each column's total. NaN around a period with no sales."""
    weekly = aggregate_time(totals, period)
    logs = np.log(weekly.where(weekly > 0))
    return logs.diff().iloc[1:]


def residual_changes(totals: pd.DataFrame, period: int = 7) -> pd.DataFrame:
    """Log changes of each group with the movement common to all groups taken out.

    Each column's weekly log change is regressed on the log change of the grand total (all
    columns summed) and the residual is returned. Trend, seasonality, holidays and anything
    else that hits every group in the same week go into the common factor.
    """
    changes = weekly_log_changes(totals, period)
    factor = weekly_log_changes(totals.sum(axis=1).rename("total"), period)
    out = pd.DataFrame(np.nan, index=changes.index, columns=changes.columns)
    for name in changes.columns:
        ok = (changes[name].notna() & factor.notna()).to_numpy()
        if ok.sum() < 3:
            continue
        design = np.column_stack([np.ones(ok.sum()), factor.to_numpy()[ok]])
        out.loc[ok, name] = ols(design, changes[name].to_numpy()[ok])["resid"]
    return out


def comovement(totals: pd.DataFrame, period: int = 7) -> dict[str, pd.DataFrame]:
    """Correlation between groups, measured three ways.

    * ``levels``: correlation of weekly totals. A shared trend or season inflates it.
    * ``changes``: correlation of week-over-week log changes. The trend is gone; shared
      seasonal and calendar swings remain.
    * ``residual``: correlation of :func:`residual_changes`. What is left is comovement
      beyond the common factor. The groups add up to that factor, so with ``n`` groups of
      similar size unrelated residuals average about ``-1 / (n - 1)``, not zero.
    """
    return {
        "levels": aggregate_time(totals, period).corr(),
        "changes": weekly_log_changes(totals, period).corr(),
        "residual": residual_changes(totals, period).corr(),
    }


def lagged_correlation(frame: pd.DataFrame, max_lag: int = 4) -> pd.DataFrame:
    """Correlation of every pair of columns at lags from ``-max_lag`` to ``max_lag``.

    The entry for column ``a | b`` at lag ``k`` is the correlation of ``a`` in period ``t``
    with ``b`` in period ``t + k``. A peak at a positive lag means ``a`` leads ``b``.
    """
    names = list(frame.columns)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            out[f"{a} | {b}"] = [frame[a].corr(frame[b].shift(-lag)) for lag in _lags(max_lag)]
    return pd.DataFrame(out, index=pd.Index(_lags(max_lag), name="lag"))


def _lags(max_lag: int) -> list[int]:
    return list(range(-max_lag, max_lag + 1))


def item_store_panel(
    frame: pd.DataFrame, items: pd.DataFrame
) -> tuple[np.ndarray, pd.Index, pd.Index]:
    """Rearrange (rows, series) into (rows, items, stores). NaN where an item is not stocked."""
    info = items.loc[frame.columns]
    item_codes, item_ids = pd.factorize(info["item_id"], sort=True)
    store_codes, store_ids = pd.factorize(info["store_id"], sort=True)
    panel = np.full((len(frame), len(item_ids), len(store_ids)), np.nan)
    panel[:, item_codes, store_codes] = frame.to_numpy(dtype=float)
    return panel, pd.Index(item_ids, name="item_id"), pd.Index(store_ids, name="store_id")


def same_item_correlation(
    demand: pd.DataFrame,
    items: pd.DataFrame,
    period: int = 7,
    min_periods: int = 52,
    mismatch_seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlation of the same item's sales in two stores, for every pair of stores.

    ``raw`` correlates weekly sales over the periods in which both series are active.
    ``adjusted`` first removes from each series what its own store and department total
    explains, so a season or trend shared by the whole department does not count.

    Args:
        demand: Daily demand, shape (days, series), for two or more stores.
        items: The ``items`` table from ``load_m5``.
        period: Days per period.
        min_periods: Fewest periods both series must be active for a pair to count.
        mismatch_seed: If given, each item in the second store is replaced by a different,
            randomly chosen item of the same department. That is the benchmark: what two
            unrelated items of one department look like.

    Returns:
        ``pairs``: one row per pair of stores with ``same_state``, the median ``raw`` and
        ``adjusted`` correlation over items, and ``n_items``.
        ``per_item``: one row per item with its mean ``raw`` and ``adjusted`` correlation
        over the pairs of stores, and its ``dept_id``.
    """
    weekly = aggregate_time(demand, period)
    values = weekly.to_numpy(dtype=float)
    sales = np.where(np.maximum.accumulate(values > 0, axis=0), values, np.nan)
    info = items.loc[weekly.columns]
    group_keys = (info["store_id"].astype(str) + "_" + info["dept_id"].astype(str)).to_numpy()
    group_totals = aggregate_demand(weekly, items, ["store_id", "dept_id"])
    adjusted = _residual_on(sales, group_totals[group_keys].to_numpy(dtype=float))

    raw_panel, item_ids, store_ids = item_store_panel(
        pd.DataFrame(sales, index=weekly.index, columns=weekly.columns), items
    )
    adj_panel, _, _ = item_store_panel(
        pd.DataFrame(adjusted, index=weekly.index, columns=weekly.columns), items
    )
    dept = info.drop_duplicates("item_id").set_index("item_id")["dept_id"].reindex(item_ids)
    state = info.drop_duplicates("store_id").set_index("store_id")["state_id"]
    partner = np.arange(len(item_ids))
    if mismatch_seed is not None:
        partner = _other_item_same_group(dept.to_numpy(), np.random.default_rng(mismatch_seed))

    rows, raw_all, adj_all = [], [], []
    for a in range(len(store_ids)):
        for b in range(a + 1, len(store_ids)):
            raw = _column_corr(raw_panel[:, :, a], raw_panel[:, partner, b], min_periods)
            adj = _column_corr(adj_panel[:, :, a], adj_panel[:, partner, b], min_periods)
            raw_all.append(raw)
            adj_all.append(adj)
            rows.append(
                {
                    "store_a": store_ids[a],
                    "store_b": store_ids[b],
                    "same_state": state[store_ids[a]] == state[store_ids[b]],
                    "raw": _nan_stat(np.nanmedian, raw),
                    "adjusted": _nan_stat(np.nanmedian, adj),
                    "n_items": int(np.isfinite(raw).sum()),
                }
            )
    per_item = pd.DataFrame(
        {
            "dept_id": dept.to_numpy(),
            "raw": _nan_stat(np.nanmean, np.array(raw_all), axis=0),
            "adjusted": _nan_stat(np.nanmean, np.array(adj_all), axis=0),
        },
        index=item_ids,
    )
    return pd.DataFrame(rows), per_item


def _nan_stat(function, values: np.ndarray, axis: int | None = None):
    """``nanmean`` or ``nanmedian`` without the warning for an all-NaN slice."""
    values = np.asarray(values, dtype=float)
    if axis is None:
        return float(function(values)) if np.isfinite(values).any() else np.nan
    out = np.full(values.shape[1 - axis], np.nan)
    keep = np.isfinite(values).any(axis=axis)
    picked = values[:, keep] if axis == 0 else values[keep]
    out[keep] = function(picked, axis=axis)
    return out


def _other_item_same_group(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each position, the index of a different member of its group (itself if alone)."""
    partner = np.arange(groups.shape[0])
    for group in pd.unique(groups):
        members = rng.permutation(np.flatnonzero(groups == group))
        partner[members] = np.roll(members, 1)
    return partner


def _residual_on(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Column by column, the residual of ``y`` on an intercept and ``x``. NaN is skipped."""
    ok = np.isfinite(y) & np.isfinite(x)
    n = np.maximum(ok.sum(axis=0), 1)
    x_centred = np.where(ok, x - np.where(ok, x, 0.0).sum(axis=0) / n, 0.0)
    y_centred = np.where(ok, y - np.where(ok, y, 0.0).sum(axis=0) / n, 0.0)
    spread = (x_centred**2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(spread > 0, (x_centred * y_centred).sum(axis=0) / spread, 0.0)
    return np.where(ok, y_centred - slope * x_centred, np.nan)


def _column_corr(x: np.ndarray, y: np.ndarray, min_periods: int) -> np.ndarray:
    """Correlation of matching columns of ``x`` and ``y`` over rows where both are finite."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = ok.sum(axis=0)
    safe = np.maximum(n, 1)
    x_centred = np.where(ok, x - np.where(ok, x, 0.0).sum(axis=0) / safe, 0.0)
    y_centred = np.where(ok, y - np.where(ok, y, 0.0).sum(axis=0) / safe, 0.0)
    denom = np.sqrt((x_centred**2).sum(axis=0) * (y_centred**2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (x_centred * y_centred).sum(axis=0) / denom
    return np.where((n >= min_periods) & (denom > 0), corr, np.nan)


def price_dispersion(
    prices: pd.DataFrame, items: pd.DataFrame, period: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Whether the same item costs the same in every store in the same week.

    Returns:
        ``per_item``: for each item, ``n_periods`` in which two or more stores had a price,
        the ``share_identical`` of those periods in which all the prices were equal, and
        ``mean_range``: the mean of (highest - lowest) / lowest.
        ``agreement``: a (stores, stores) table with the share of item-periods in which the
        two stores charged the same price.
    """
    weekly = aggregate_time(prices, period, how="mean")
    panel, item_ids, store_ids = item_store_panel(weekly, items)
    priced = np.isfinite(panel)
    compared = priced.sum(axis=2) >= 2
    highest = np.where(priced, panel, -np.inf).max(axis=2)
    lowest = np.where(priced, panel, np.inf).min(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.where(compared, (highest - lowest) / lowest, np.nan)
    n_periods = compared.sum(axis=0)
    safe = np.maximum(n_periods, 1)
    per_item = pd.DataFrame(
        {
            "n_periods": n_periods,
            "share_identical": np.where(
                n_periods > 0, (compared & (spread < 1e-9)).sum(axis=0) / safe, np.nan
            ),
            "mean_range": np.where(n_periods > 0, np.nansum(spread, axis=0) / safe, np.nan),
        },
        index=item_ids,
    )
    agreement = pd.DataFrame(1.0, index=store_ids, columns=store_ids)
    for a in range(len(store_ids)):
        for b in range(a + 1, len(store_ids)):
            both = priced[:, :, a] & priced[:, :, b]
            same = both & (np.abs(panel[:, :, a] - panel[:, :, b]) < 1e-9)
            share = same.sum() / both.sum() if both.any() else np.nan
            agreement.iloc[a, b] = agreement.iloc[b, a] = share
    return per_item, agreement


def snap_by_state(
    demand: pd.DataFrame, items: pd.DataFrame, calendar: pd.DataFrame, by: str = "cat_id"
) -> pd.DataFrame:
    """Weekday-adjusted SNAP uplift for each state and group, using that state's SNAP days.

    SNAP benefits are paid on different days in each state, so each state's sales are
    compared against its own ``snap_<state>`` column of the calendar.
    """
    info = items.loc[demand.columns]
    table = {}
    for state in sorted(info["state_id"].unique()):
        columns = info.index[info["state_id"] == state]
        totals = aggregate_demand(demand[columns], items, by)
        snap = calendar.loc[demand.index, f"snap_{state}"]
        table[state] = {
            name: snap_uplift(totals[name], snap)["weekday_adjusted"] for name in totals.columns
        }
    return pd.DataFrame(table).T.rename_axis("state_id")
