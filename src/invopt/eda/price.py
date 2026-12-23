"""Price dynamics, a promotion proxy, promotion uplift and own-price elasticity.

M5 has no promotion flag. The proxy used here is a price cut relative to the item's own
recent price: the price divided by its trailing median. It will miss promotions that do
not change the shelf price (displays, multi-buy offers) and it cannot tell a promotion
from a permanent price cut until the trailing median catches up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from invopt.eda._util import aggregate_time


def relative_price(
    prices: pd.DataFrame, window_days: int = 56, min_periods: int = 28
) -> pd.DataFrame:
    """Price divided by the median price of the previous ``window_days`` days.

    The reference for day ``t`` uses days before ``t`` only, so the value for day ``t``
    never depends on a later price. NaN until ``min_periods`` earlier prices exist.
    """
    reference = prices.rolling(window_days, min_periods=min_periods).median().shift(1)
    return prices / reference


def promotion_flags(relative: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """True where the relative price is at or below ``threshold``. Unknown prices are False."""
    return relative <= threshold


def price_change_summary(prices: pd.DataFrame) -> pd.DataFrame:
    """How often and how much each series' price changes.

    Returns ``priced_days``, ``n_changes``, ``changes_per_year``, ``median_abs_change``
    (median size of a change, as a fraction of the old price), ``price_cv`` and
    ``price_growth`` (last price over first price, minus one).
    """
    values = prices.to_numpy(dtype=float)
    previous, current = values[:-1], values[1:]
    both = np.isfinite(previous) & np.isfinite(current)
    changed = both & (current != previous)
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.where(changed, np.abs(current / previous - 1.0), np.nan)
    priced = np.isfinite(values)
    priced_days = priced.sum(axis=0)
    n_changes = changed.sum(axis=0)
    median_change = np.full(values.shape[1], np.nan)
    has_change = n_changes > 0
    if has_change.any():
        median_change[has_change] = np.nanmedian(size[:, has_change], axis=0)
    first = values[priced.argmax(axis=0), np.arange(values.shape[1])]
    last = values[values.shape[0] - 1 - priced[::-1].argmax(axis=0), np.arange(values.shape[1])]
    filled = np.where(priced, values, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = filled.sum(axis=0) / priced_days
        var = (np.where(priced, (values - mean) ** 2, 0.0)).sum(axis=0) / priced_days
        table = pd.DataFrame(
            {
                "priced_days": priced_days,
                "n_changes": n_changes,
                "changes_per_year": n_changes / priced_days * 365.25,
                "median_abs_change": median_change,
                "price_cv": np.sqrt(var) / mean,
                "price_growth": last / first - 1.0,
            },
            index=prices.columns,
        )
    return table


def price_cuts(
    prices: pd.DataFrame, min_cut: float = 0.05, tolerance: float = 0.03
) -> pd.DataFrame:
    """Every price cut, and how long it lasted.

    A cut is a day whose price is at least ``min_cut`` below the day before. It has
    reverted on the first later day whose price is back within ``tolerance`` of the price
    before the cut. A short promotion reverts within days or weeks; a lasting price change
    never does.

    Returns:
        One row per cut with ``series_id``, ``date``, ``depth`` (fraction off the old
        price), ``days`` until reverted (NaN if it never reverted in the data) and
        ``days_observed`` (days of price data from the cut to the end).
    """
    values = prices.to_numpy(dtype=float)
    rows = []
    for j, series_id in enumerate(prices.columns):
        x = values[:, j]
        with np.errstate(invalid="ignore"):
            cut_days = np.flatnonzero(x[1:] <= (1.0 - min_cut) * x[:-1]) + 1
        for t in cut_days:
            later = x[t:]
            with np.errstate(invalid="ignore"):
                back = np.flatnonzero(later >= (1.0 - tolerance) * x[t - 1])
            rows.append(
                (
                    series_id,
                    prices.index[t],
                    1.0 - x[t] / x[t - 1],
                    float(back[0]) if back.size else np.nan,
                    int(np.isfinite(later).sum()),
                )
            )
    return pd.DataFrame(rows, columns=["series_id", "date", "depth", "days", "days_observed"])


def promotion_uplift(
    demand: pd.DataFrame, relative: pd.DataFrame, threshold: float = 0.95, min_days: int = 14
) -> tuple[pd.DataFrame, float]:
    """Sales on promotion days relative to regular days, per series and pooled.

    Only active days with a known relative price count. A series needs at least
    ``min_days`` promotion days and ``min_days`` regular days to get an uplift.

    Returns:
        ``table``: one row per series with ``promo_days``, ``regular_days``,
        ``mean_promo``, ``mean_regular`` and ``uplift``.
        ``pooled``: units sold on promotion days divided by what the same days would have
        sold at each series' regular rate. This weights series by volume and is not
        distorted by which items get promoted.
    """
    values = demand.to_numpy(dtype=float)
    rel = relative.to_numpy(dtype=float)
    known = np.maximum.accumulate(values > 0, axis=0) & np.isfinite(rel)
    promo = known & (rel <= threshold)
    regular = known & ~promo
    promo_days, regular_days = promo.sum(axis=0), regular.sum(axis=0)
    promo_units = (values * promo).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_promo = promo_units / promo_days
        mean_regular = (values * regular).sum(axis=0) / regular_days
        enough = (promo_days >= min_days) & (regular_days >= min_days) & (mean_regular > 0)
        uplift = np.where(enough, mean_promo / mean_regular, np.nan)
        expected = (promo_days * mean_regular)[enough].sum()
        pooled = float(promo_units[enough].sum() / expected) if expected > 0 else float("nan")
    table = pd.DataFrame(
        {
            "promo_days": promo_days,
            "regular_days": regular_days,
            "mean_promo": mean_promo,
            "mean_regular": mean_regular,
            "uplift": uplift,
        },
        index=demand.columns,
    )
    return table, pooled


def price_elasticity(
    demand: pd.DataFrame,
    relative: pd.DataFrame,
    groups: pd.Series | None = None,
    period: int = 7,
    min_obs: int = 52,
    asymmetric: bool = False,
    detrend: bool = False,
) -> pd.DataFrame:
    """Own-price elasticity from a pooled regression with a fixed effect per series.

    Regresses log(1 + sales) on log(relative price) over ``period``-day totals, after
    subtracting each series' own means. The slope is the percentage change in sales for a
    one percent change in price relative to the item's usual price. log(1 + sales) flattens
    the response of slow sellers, so the estimate is biased toward zero for them.

    This is a description of how sales and price move together, not a demand curve:
    retailers change prices in response to demand, and nothing here controls for that.

    Args:
        demand: Daily demand, shape (days, series).
        relative: Output of :func:`relative_price`.
        groups: Optional label per series (index = series ids) to estimate one elasticity
            per group, for example the department.
        period: Days per observation.
        min_obs: A series needs this many valid periods, and some price variation, to
            enter the regression.
        asymmetric: Estimate separate slopes for prices below the usual price (cuts) and
            above it (increases), in one regression. Fitting the two sides in separate
            regressions would bias both, because each would absorb the other's effect.
        detrend: Also remove a straight-line trend from each series' sales and price, so
            a product growing or fading over its life does not drive the estimate.

    Returns:
        One row per group (``"all"`` without groups) with ``elasticity``, ``se``,
        ``n_obs`` and ``n_series``. With ``asymmetric`` the first two columns are replaced
        by ``elasticity_cuts``, ``se_cuts``, ``elasticity_increases`` and ``se_increases``.
    """
    sales = aggregate_time(demand, period).to_numpy(dtype=float)
    rel = aggregate_time(relative, period, how="mean").to_numpy(dtype=float)
    valid = np.maximum.accumulate(sales > 0, axis=0) & np.isfinite(rel) & (rel > 0)
    n = valid.sum(axis=0)

    def centre(values: np.ndarray) -> np.ndarray:
        return np.where(valid, values - np.where(valid, values, 0.0).sum(axis=0) / n, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_rel = np.log(np.where(valid, rel, 1.0))
        raw = [np.minimum(log_rel, 0.0), np.maximum(log_rel, 0.0)] if asymmetric else [log_rel]
        regressors = [centre(values) for values in raw]
        y = centre(np.log1p(sales))
        if detrend:
            steps = centre(
                np.broadcast_to(np.arange(sales.shape[0], dtype=float)[:, None], y.shape)
            )
            stt = (steps * steps).sum(axis=0)

            def remove_trend(values: np.ndarray) -> np.ndarray:
                return values - steps * np.where(stt > 0, (steps * values).sum(axis=0) / stt, 0.0)

            regressors = [remove_trend(values) for values in regressors]
            y = remove_trend(y)

    k = len(regressors)
    gram = np.array(
        [[(a * b).sum(axis=0) for b in regressors] for a in regressors]
    )  # (k, k, series)
    cross = np.array([(a * y).sum(axis=0) for a in regressors])  # (k, series)
    syy = (y * y).sum(axis=0)
    usable = (n >= min_obs) & (gram[np.arange(k), np.arange(k)].sum(axis=0) > 1e-12)
    params_per_series = 2 if detrend else 1
    names = ["cuts", "increases"] if asymmetric else [""]

    labels = (
        np.full(demand.shape[1], "all", dtype=object)
        if groups is None
        else groups.reindex(demand.columns).to_numpy(dtype=object)
    )
    rows = {}
    for label in pd.unique(labels):
        cols = usable & (labels == label)
        if not cols.any():
            continue
        xtx, xty = gram[:, :, cols].sum(axis=2), cross[:, cols].sum(axis=1)
        inverse = np.linalg.pinv(xtx)
        beta = inverse @ xty
        rss = max(float(syy[cols].sum() - beta @ xty), 0.0)
        n_obs, n_series = int(n[cols].sum()), int(cols.sum())
        dof = max(n_obs - params_per_series * n_series - k, 1)
        se = np.sqrt(np.clip(np.diag(inverse) * rss / dof, 0.0, None))
        row = {}
        for i, name in enumerate(names):
            suffix = f"_{name}" if name else ""
            row[f"elasticity{suffix}"] = float(beta[i])
            row[f"se{suffix}"] = float(se[i])
        rows[label] = {**row, "n_obs": n_obs, "n_series": n_series}
    return pd.DataFrame.from_dict(rows, orient="index")


def price_event_study(
    demand: pd.DataFrame,
    prices: pd.DataFrame,
    direction: str = "cut",
    min_change: float = 0.05,
    weeks_before: int = 8,
    weeks_after: int = 12,
) -> pd.DataFrame:
    """Weekly sales around price changes, relative to the weeks before the change.

    An event is a day whose price is at least ``min_change`` below (``"cut"``) or above
    (``"increase"``) the day before. Week 0 starts on the event day. Each event's weekly
    sales are compared with its own mean over the ``weeks_before`` weeks before it. Sales
    that already rise or fall before the event are a sign that the price responded to
    demand, not the other way round.

    Returns:
        One row per week offset from ``-weeks_before`` to ``weeks_after - 1`` with
        ``pooled`` (all events' sales that week over their baseline sales, which weights
        events by volume), ``median`` (the median event's ratio) and ``n_events``.
    """
    if direction not in ("cut", "increase"):
        raise ValueError("direction must be 'cut' or 'increase'.")
    values = demand.to_numpy(dtype=float)
    price = prices.to_numpy(dtype=float)
    n_days = values.shape[0]
    active = np.maximum.accumulate(values > 0, axis=0)
    offsets = np.arange(-weeks_before, weeks_after)
    rows = []
    for j in range(values.shape[1]):
        x = price[:, j]
        with np.errstate(invalid="ignore"):
            change = x[1:] / x[:-1] - 1.0
            hit = change <= -min_change if direction == "cut" else change >= min_change
        if not hit.any():
            continue
        first_active = int(active[:, j].argmax())
        cumulative = np.r_[0.0, np.cumsum(values[:, j])]
        for t in np.flatnonzero(hit) + 1:
            start, stop = t - 7 * weeks_before, t + 7 * weeks_after
            if start < first_active or stop > n_days:
                continue
            edges = start + 7 * np.arange(len(offsets) + 1)
            rows.append(cumulative[edges[1:]] - cumulative[edges[:-1]])
    out = pd.DataFrame(
        index=pd.Index(offsets, name="week"), columns=["pooled", "median"], dtype=float
    )
    out["n_events"] = 0
    if not rows:
        return out
    weekly = np.array(rows)
    baseline = weekly[:, :weeks_before].mean(axis=1)
    weekly, baseline = weekly[baseline > 0], baseline[baseline > 0]
    out["pooled"] = weekly.sum(axis=0) / baseline.sum()
    out["median"] = np.median(weekly / baseline[:, None], axis=0)
    out["n_events"] = len(baseline)
    return out
