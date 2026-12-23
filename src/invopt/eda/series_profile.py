"""Per-series profile: launches, zeros, demand classes, concentration, count fits, zero runs.

Every statistic uses "active" days only: from the day of a series' first sale onward.
Many M5 items were introduced years into the data, and the zeros before a launch are not
demand. Counting them would make every late item look intermittent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from invopt.data import M5Subset
from invopt.eda._util import aggregate_time, require
from invopt.evaluate import horizon_totals

# Cutoffs of the Syntetos-Boylan-Croston demand classification (JORS 2005).
ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
PATTERNS = ("smooth", "erratic", "intermittent", "lumpy", "too_sparse")


def launch_dates(demand: pd.DataFrame) -> pd.Series:
    """Date of the first sale of each series. NaT for a series that never sold."""
    sold = demand.to_numpy() > 0
    first = sold.argmax(axis=0)
    dates = pd.Series(demand.index.to_numpy()[first], index=demand.columns, name="launch_date")
    return dates.where(sold.any(axis=0))


def active_mask(demand: pd.DataFrame) -> pd.DataFrame:
    """Boolean (days, series) table: True from a series' first sale onward."""
    active = np.maximum.accumulate(demand.to_numpy() > 0, axis=0)
    return pd.DataFrame(active, index=demand.index, columns=demand.columns)


def zero_share(demand: pd.DataFrame) -> pd.Series:
    """Share of active days with zero sales, per series. NaN for a series that never sold."""
    values = demand.to_numpy()
    active = np.maximum.accumulate(values > 0, axis=0)
    n_active = active.sum(axis=0)
    zeros = ((values == 0) & active).sum(axis=0)
    share = np.where(n_active > 0, zeros / np.maximum(n_active, 1), np.nan)
    return pd.Series(share, index=demand.columns, name="zero_share")


def demand_classes(demand: pd.DataFrame, period: int = 1) -> pd.DataFrame:
    """Classify each series as smooth, erratic, intermittent or lumpy.

    ADI is the average interval between periods with a sale: active periods divided by
    periods with a sale. CV2 is the squared coefficient of variation of the sizes of the
    nonzero sales. Low ADI and low CV2 is smooth; high ADI alone is intermittent; high CV2
    alone is erratic; both high is lumpy.

    Args:
        demand: Daily demand, shape (days, series).
        period: Classify on totals over this many days instead of daily values, for
            example 7 for weekly demand.

    Returns:
        One row per series with ``adi``, ``cv2``, ``n_nonzero`` and ``pattern``. Series
        with fewer than two sales are ``too_sparse``.
    """
    frame = demand if period == 1 else aggregate_time(demand, period)
    values = frame.to_numpy(dtype=float)
    nonzero = values > 0
    n_active = np.maximum.accumulate(nonzero, axis=0).sum(axis=0)
    n_nonzero = nonzero.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        adi = n_active / n_nonzero
        mean_size = values.sum(axis=0) / n_nonzero
        var_size = (values**2).sum(axis=0) / n_nonzero - mean_size**2
        cv2 = np.clip(var_size, 0.0, None) / mean_size**2
    low_adi, low_cv2 = adi < ADI_CUTOFF, cv2 < CV2_CUTOFF
    pattern = np.select(
        [n_nonzero < 2, low_adi & low_cv2, low_adi & ~low_cv2, ~low_adi & low_cv2],
        ["too_sparse", "smooth", "erratic", "intermittent"],
        default="lumpy",
    )
    return pd.DataFrame(
        {"adi": adi, "cv2": cv2, "n_nonzero": n_nonzero, "pattern": pattern},
        index=demand.columns,
    )


def launch_summary(demand: pd.DataFrame, min_history_days: int = 365) -> pd.DataFrame:
    """Launch date, days of history, and whether the series launched late.

    ``late_launch`` is True when the first sale came more than ``min_history_days`` after
    the first date in the data.
    """
    launch = launch_dates(demand)
    history = active_mask(demand).to_numpy().sum(axis=0)
    cutoff = demand.index[0] + pd.Timedelta(days=min_history_days)
    return pd.DataFrame(
        {"launch_date": launch, "history_days": history, "late_launch": launch > cutoff},
        index=demand.columns,
    )


def price_coverage(prices: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    """How well the price table covers the sales, per series.

    Returns ``priced_share`` (share of active days with a price),
    ``units_sold_without_price`` (should be zero) and ``priced_days_before_launch`` (days
    the item had a price but had not sold yet).
    """
    priced = prices.notna().to_numpy()
    active = active_mask(demand).to_numpy()
    n_active = active.sum(axis=0)
    return pd.DataFrame(
        {
            "priced_share": np.where(
                n_active > 0, (priced & active).sum(axis=0) / np.maximum(n_active, 1), np.nan
            ),
            "units_sold_without_price": np.where(priced, 0.0, demand.to_numpy()).sum(axis=0),
            "priced_days_before_launch": (priced & ~active).sum(axis=0),
        },
        index=demand.columns,
    )


def concentration(demand: pd.DataFrame, prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """Units and revenue per series, sorted from largest to smallest, with ABC classes.

    Sorted by revenue when prices are given, otherwise by units. Class A holds the series
    that make up the first 80% of the sorted total, B the next 15%, C the rest.
    """
    units = demand.sum(axis=0)
    table = pd.DataFrame({"units": units})
    key = "units"
    if prices is not None:
        table["revenue"] = (demand.to_numpy() * np.nan_to_num(prices.to_numpy())).sum(axis=0)
        key = "revenue"
    table = table.sort_values(key, ascending=False, kind="stable")
    total = table[key].sum()
    table["share"] = table[key] / total if total > 0 else np.nan
    table["cum_share"] = table["share"].cumsum()
    before = table["cum_share"] - table["share"]
    table["abc"] = np.select([before < 0.80, before < 0.95], ["A", "B"], default="C")
    return table


def dispersion(demand: pd.DataFrame) -> pd.DataFrame:
    """Mean, variance and variance-to-mean ratio of daily demand on active days.

    A Poisson series has a variance-to-mean ratio of 1. Values well above 1 mean the
    demand is overdispersed and Poisson safety stock would be too thin.
    """
    values = demand.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    n = active.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (values * active).sum(axis=0) / n
        var = ((values - mean) ** 2 * active).sum(axis=0) / (n - 1)
        vmr = var / mean
    return pd.DataFrame({"mean": mean, "var": var, "vmr": vmr}, index=demand.columns)


def count_fit(demand: pd.DataFrame) -> pd.DataFrame:
    """Fit a Poisson and a negative binomial to each series' active-day demand.

    The negative binomial has mean ``mean`` and variance ``mean + mean**2 / nb_size``. Both
    are fitted by maximum likelihood and compared by AIC. Days are treated as independent
    draws, which ignores the weekly pattern; this is a description, not a forecast.

    Returns one row per series with ``n``, ``mean``, ``vmr``, ``nb_size``, ``aic_poisson``,
    ``aic_nb`` and ``best`` ("poisson" or "negbin").
    """
    special = require("scipy.special", "Fitting count distributions")
    optimize = require("scipy.optimize", "Fitting count distributions")
    values = demand.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    rows = []
    for j in range(values.shape[1]):
        x = values[active[:, j], j]
        if x.size < 2:
            rows.append((x.size, np.nan, np.nan, np.nan, np.nan, np.nan, None))
            continue
        counts, freq = np.unique(x, return_counts=True)
        mean = float(x.mean())
        log_fact = special.gammaln(counts + 1.0)
        ll_poisson = float((freq * (counts * np.log(mean) - mean - log_fact)).sum())

        def negative_ll(log_size, counts=counts, freq=freq, mean=mean, log_fact=log_fact):
            size = np.exp(log_size)
            ll = (
                special.gammaln(counts + size)
                - special.gammaln(size)
                - log_fact
                + size * np.log(size / (size + mean))
                + counts * np.log(mean / (size + mean))
            )
            return -float((freq * ll).sum())

        fit = optimize.minimize_scalar(negative_ll, bounds=(-7.0, 12.0), method="bounded")
        aic_poisson = 2.0 - 2.0 * ll_poisson
        aic_nb = 4.0 + 2.0 * float(fit.fun)
        rows.append(
            (
                x.size,
                mean,
                float(x.var(ddof=1) / mean),
                float(np.exp(fit.x)),
                aic_poisson,
                aic_nb,
                "negbin" if aic_nb < aic_poisson else "poisson",
            )
        )
    columns = ["n", "mean", "vmr", "nb_size", "aic_poisson", "aic_nb", "best"]
    return pd.DataFrame(rows, columns=columns, index=demand.columns)


def tail_coverage(
    demand: pd.DataFrame,
    fits: pd.DataFrame,
    horizon: int = 3,
    taus: tuple[float, ...] = (0.95, 0.99),
) -> pd.DataFrame:
    """Share of ``horizon``-day demand totals covered by each model's ``tau`` quantile.

    For every series the Poisson, negative binomial and normal distributions implied by
    its daily mean and variance (days treated as independent) give a ``tau`` quantile of
    the ``horizon``-day total. The result is how often the actual totals fall at or below
    that quantile. A well-specified model covers about ``tau``; less means stockouts.

    Args:
        demand: Daily demand, shape (days, series).
        fits: Output of :func:`count_fit` for the same series.
        horizon: Length of the protection interval in days.
        taus: Quantile levels to check.

    Returns:
        One row per series, one column per model and level, named like ``poisson_0.95``.
    """
    stats = require("scipy.stats", "Checking tail coverage")
    values = demand.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    columns = [f"{model}_{tau}" for tau in taus for model in ("poisson", "negbin", "normal")]
    out = np.full((values.shape[1], len(columns)), np.nan)
    for j in range(values.shape[1]):
        x = values[active[:, j], j]
        if x.size < horizon + 1 or not np.isfinite(fits["mean"].iloc[j]):
            continue
        totals = horizon_totals(x[:, None], horizon)[:, 0]
        mean, size = float(x.mean()), float(fits["nb_size"].iloc[j])
        sd = float(x.std(ddof=1))
        k = 0
        for tau in taus:
            q_poisson = stats.poisson.ppf(tau, horizon * mean)
            q_negbin = stats.nbinom.ppf(tau, horizon * size, size / (size + mean))
            q_normal = horizon * mean + stats.norm.ppf(tau) * np.sqrt(horizon) * sd
            for q in (q_poisson, q_negbin, q_normal):
                out[j, k] = np.mean(totals <= q)
                k += 1
    return pd.DataFrame(out, index=demand.columns, columns=columns)


def quantile_additivity(demand: pd.DataFrame, horizon: int = 3, tau: float = 0.95) -> pd.DataFrame:
    """Compare ``horizon`` times the daily ``tau`` quantile with the quantile of totals.

    Quantiles do not add: stacking daily safety margins overstates what the total needs.
    Returns ``sum_of_daily``, ``of_total`` and their ``ratio`` per series, on active days.
    """
    values = demand.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    out = np.full((values.shape[1], 2), np.nan)
    for j in range(values.shape[1]):
        x = values[active[:, j], j]
        if x.size < horizon + 1:
            continue
        out[j, 0] = horizon * np.quantile(x, tau)
        out[j, 1] = np.quantile(horizon_totals(x[:, None], horizon)[:, 0], tau)
    table = pd.DataFrame(out, index=demand.columns, columns=["sum_of_daily", "of_total"])
    with np.errstate(divide="ignore", invalid="ignore"):
        table["ratio"] = np.where(table["of_total"] > 0, out[:, 0] / out[:, 1], np.nan)
    return table


def zero_runs(demand: pd.DataFrame, alpha: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find runs of zero sales too long to be chance, given each series' own zero rate.

    If a series has zero sales on a share ``p_zero`` of its ``n`` active days and days are
    independent, the expected number of zero runs of length ``k`` or more in the whole
    series is about ``n * (1 - p_zero) * p_zero ** k``. A run is flagged when that
    expected count is at or below ``alpha``, so a series with ordinary demand gets a
    flagged run with probability of about ``alpha`` at most. Flagged runs are candidates
    for stockouts or delistings, which M5 does not record. Long true stockouts raise
    ``p_zero`` itself, so the test errs on the side of flagging too little.

    Returns:
        ``summary``: one row per series with ``p_zero``, ``min_run`` (shortest run that
        would be flagged), ``n_runs``, ``flagged_days``, ``flagged_share`` (of active days)
        and ``longest_run``.
        ``runs``: one row per flagged run with ``series_id``, ``start``, ``length`` and
        ``open_ended`` (the run lasts to the final day of the data).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1.")
    values = demand.to_numpy(dtype=float)
    active = np.maximum.accumulate(values > 0, axis=0)
    n_days = values.shape[0]
    summary, runs = [], []
    for j, series_id in enumerate(demand.columns):
        first = int(active[:, j].argmax()) if active[:, j].any() else n_days
        zero = values[first:, j] == 0
        n_active = zero.size
        if n_active == 0:
            summary.append((np.nan, np.nan, 0, 0, np.nan, 0))
            continue
        p_zero = float(zero.mean())
        edges = np.diff(np.r_[0, zero.astype(np.int8), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        lengths = ends - starts
        if p_zero == 0:
            min_run = np.inf
        else:
            per_start = alpha / (n_active * (1.0 - p_zero))
            min_run = max(1.0, float(np.ceil(np.log(per_start) / np.log(p_zero))))
        flagged = lengths >= min_run
        for start, length in zip(starts[flagged], lengths[flagged], strict=True):
            runs.append(
                (
                    series_id,
                    demand.index[first + start],
                    int(length),
                    first + start + length == n_days,
                )
            )
        flagged_days = int(lengths[flagged].sum())
        summary.append(
            (
                p_zero,
                min_run,
                int(flagged.sum()),
                flagged_days,
                flagged_days / n_active,
                int(lengths.max()) if lengths.size else 0,
            )
        )
    summary_table = pd.DataFrame(
        summary,
        index=demand.columns,
        columns=["p_zero", "min_run", "n_runs", "flagged_days", "flagged_share", "longest_run"],
    )
    runs_table = pd.DataFrame(runs, columns=["series_id", "start", "length", "open_ended"])
    return summary_table, runs_table


def zero_run_mask(demand: pd.DataFrame, alpha: float = 0.01) -> pd.DataFrame:
    """True on every day inside a flagged zero run of :func:`zero_runs`. Same shape as ``demand``.

    The flags are judged on the whole table, so the flag of a day depends on later days.
    That is right for labelling outcomes. For anything a forecast reads, pass only the
    rows before the forecast origin.
    """
    _, runs = zero_runs(demand, alpha)
    mask = np.zeros(demand.shape, dtype=bool)
    columns = demand.columns.get_indexer(runs["series_id"])
    starts = demand.index.get_indexer(runs["start"])
    for column, start, length in zip(columns, starts, runs["length"], strict=True):
        mask[start : start + length, column] = True
    return pd.DataFrame(mask, index=demand.index, columns=demand.columns)


def summarize_series(subset: M5Subset) -> pd.DataFrame:
    """One row per series joining launch, zero share, demand class, dispersion and ABC class."""
    demand = subset.demand
    table = launch_summary(demand)
    table["zero_share"] = zero_share(demand)
    table = table.join(demand_classes(demand))
    table = table.join(dispersion(demand))
    abc = concentration(demand, subset.prices)
    table["units"] = abc["units"]
    if "revenue" in abc:
        table["revenue"] = abc["revenue"]
    table["abc"] = abc["abc"]
    if subset.prices is not None:
        table = table.join(price_coverage(subset.prices, demand))
    return table.join(subset.items[["dept_id", "cat_id", "store_id", "state_id"]])
