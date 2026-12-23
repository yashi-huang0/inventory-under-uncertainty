"""Dependence between items: residual correlation, common factors, substitutes, cannibalisation.

M5 item ids are anonymous, so nothing here can name a substitute. What the functions do is
find pairs of items whose sales move against or with each other once shared movements are
removed, test how many such pairs are more than chance, and check candidates against price.

The usual input is a table of weekly sales of regularly selling items (:func:`weekly_panel`),
turned into residuals by :func:`residualize`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from invopt.eda._util import aggregate_time, ols, require


def weekly_panel(
    demand: pd.DataFrame,
    period: int = 7,
    n_periods: int = 156,
    min_mean: float = 10.0,
    max_zero_share: float = 0.05,
) -> pd.DataFrame:
    """Sales per period over the last ``n_periods``, for series that sell regularly.

    A series is kept if it first sold before the window starts, sells at least ``min_mean``
    units a period on average in the window, and has no sales in at most ``max_zero_share``
    of the periods. Correlations between slow or intermittent series are mostly noise.
    """
    weekly = aggregate_time(demand, period)
    if len(weekly) < n_periods:
        raise ValueError(f"Only {len(weekly)} periods of data; {n_periods} were asked for.")
    window = weekly.iloc[-n_periods:]
    sold_before = (weekly.iloc[: len(weekly) - n_periods] > 0).any(axis=0)
    started = sold_before | (window.iloc[0] > 0)
    keep = started & (window.mean() >= min_mean) & ((window == 0).mean() <= max_zero_share)
    return window.loc[:, keep.to_numpy()]


def residualize(
    weekly: pd.DataFrame, groups: pd.Series | np.ndarray | list | None = None
) -> pd.DataFrame:
    """Remove from each item what trend, time of year and its own group explain.

    Each column of ``log(1 + sales)`` is regressed on an intercept, a linear trend, month
    indicators and, if ``groups`` is given, the log total of the other items in its group.
    The item's own sales are left out of that total so it cannot explain itself. The
    residuals are what is specific to the item.
    """
    logs = np.log1p(weekly.to_numpy(dtype=float))
    n_rows, n_items = logs.shape
    months = weekly.index.month.to_numpy()
    dummies = [(months == month).astype(float) for month in np.unique(months)[1:]]
    base = np.column_stack([np.ones(n_rows), np.linspace(-1.0, 1.0, n_rows), *dummies])
    if n_rows <= base.shape[1] + 2:
        raise ValueError("Too few periods to remove trend and month effects.")
    if groups is None:
        coef, *_ = np.linalg.lstsq(base, logs, rcond=None)
        return pd.DataFrame(logs - base @ coef, index=weekly.index, columns=weekly.columns)

    labels = np.asarray(groups)
    if labels.shape[0] != n_items:
        raise ValueError("groups must have one entry per column of weekly.")
    values = weekly.to_numpy(dtype=float)
    resid = np.empty_like(logs)
    for label in pd.unique(labels):
        members = np.flatnonzero(labels == label)
        group_total = values[:, members].sum(axis=1)
        for j in members:
            others = np.log1p(group_total - values[:, j])
            design = base if len(members) == 1 else np.column_stack([base, others])
            coef, *_ = np.linalg.lstsq(design, logs[:, j], rcond=None)
            resid[:, j] = logs[:, j] - design @ coef
    return pd.DataFrame(resid, index=weekly.index, columns=weekly.columns)


def _upper(matrix: np.ndarray) -> np.ndarray:
    """Entries above the diagonal, row by row."""
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def _shifted(values: np.ndarray, rng: np.random.Generator, min_shift: int) -> np.ndarray:
    """Rotate each column in time by its own random amount."""
    n_rows, n_cols = values.shape
    shifts = rng.integers(min_shift, n_rows - min_shift + 1, size=n_cols)
    rows = (np.arange(n_rows)[:, None] - shifts[None, :]) % n_rows
    return values[rows, np.arange(n_cols)[None, :]]


def pair_table(
    residuals: pd.DataFrame, n_draws: int = 20, seed: int = 0, min_shift: int = 4
) -> tuple[pd.DataFrame, np.ndarray]:
    """Correlation of every pair of items, with a p-value against a no-dependence benchmark.

    The benchmark rotates every item's residuals in time by a different random amount.
    That breaks any link between two items in the same week and keeps each item's own
    autocorrelation, which a plain shuffle would destroy. The correlations of all pairs
    over ``n_draws`` such rotations form the null distribution.

    Returns:
        ``pairs``: one row per pair with ``a``, ``b``, ``corr`` and a two-sided ``p_value``,
        sorted from the most negative correlation to the most positive.
        ``null``: the sorted benchmark correlations, for plotting.
    """
    values = residuals.to_numpy(dtype=float)
    if values.shape[0] <= 2 * min_shift:
        raise ValueError("Too few periods for the shifted benchmark.")
    rng = np.random.default_rng(seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = _upper(np.corrcoef(values, rowvar=False))
        null = np.concatenate(
            [
                _upper(np.corrcoef(_shifted(values, rng, min_shift), rowvar=False))
                for _ in range(n_draws)
            ]
        )
    null = np.sort(null[np.isfinite(null)])
    null_abs = np.sort(np.abs(null))
    as_extreme = null_abs.size - np.searchsorted(null_abs, np.abs(corr), side="left")
    rows, cols = np.triu_indices(values.shape[1], k=1)
    pairs = pd.DataFrame(
        {
            "a": residuals.columns[rows],
            "b": residuals.columns[cols],
            "corr": corr,
            "p_value": np.where(np.isfinite(corr), (1 + as_extreme) / (1 + null_abs.size), np.nan),
        }
    )
    return pairs.sort_values("corr", ignore_index=True), null


def benjamini_hochberg(p_values: np.ndarray | pd.Series, q: float = 0.1) -> np.ndarray:
    """Benjamini-Hochberg selection: True where a p-value is a discovery at rate ``q``.

    Among the selected hypotheses the expected share of false ones is at most ``q``.
    NaN p-values are never selected.
    """
    p = np.asarray(p_values, dtype=float)
    selected = np.zeros(p.shape, dtype=bool)
    finite = np.flatnonzero(np.isfinite(p))
    if finite.size == 0:
        return selected
    order = finite[np.argsort(p[finite])]
    passed = p[order] <= q * np.arange(1, order.size + 1) / order.size
    if passed.any():
        selected[order[: np.flatnonzero(passed).max() + 1]] = True
    return selected


def factor_structure(
    residuals: pd.DataFrame, n_components: int = 10, n_draws: int = 5, seed: int = 0
) -> pd.DataFrame:
    """Share of variance on the leading principal components, against a benchmark.

    Columns are standardised first. With more items than periods even unrelated items put
    visible variance on the first components, so ``null_share`` gives the same quantity
    after rotating every item in time by a different amount (see :func:`pair_table`).
    """
    values = residuals.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    k = min(n_components, min(values.shape) - 1)
    shares = _variance_shares(values)[:k]
    null = np.mean([_variance_shares(_shifted(values, rng, 4))[:k] for _ in range(n_draws)], axis=0)
    return pd.DataFrame(
        {"share": shares, "null_share": null, "cumulative": np.cumsum(shares)},
        index=pd.RangeIndex(1, k + 1, name="component"),
    )


def _variance_shares(values: np.ndarray) -> np.ndarray:
    spread = values.std(axis=0)
    kept = values[:, spread > 0]
    standard = (kept - kept.mean(axis=0)) / kept.std(axis=0)
    singular = np.linalg.svd(standard, compute_uv=False)
    return singular**2 / (singular**2).sum()


def pooling_ratio(frame: pd.DataFrame) -> pd.Series:
    """How much variability is left when items are added together.

    ``actual`` is the standard deviation of the total over the sum of the items' standard
    deviations: 1 if the items move in step, lower the more they offset each other.
    ``if_independent`` is the same ratio if the items were uncorrelated. Safety stock held
    against the total scales with ``actual``, so the gap between the two is the cost of
    correlation.
    """
    values = frame.to_numpy(dtype=float)
    spread = values.std(axis=0)
    total = spread.sum()
    return pd.Series(
        {
            "actual": values.sum(axis=1).std() / total if total > 0 else np.nan,
            "if_independent": np.sqrt((spread**2).sum()) / total if total > 0 else np.nan,
            "n_items": values.shape[1],
        }
    )


def recent_cut_flags(
    weekly_prices: pd.DataFrame, min_cut: float = 0.05, n_periods: int = 8
) -> pd.DataFrame:
    """True for the ``n_periods`` periods starting with a price cut of ``min_cut`` or more.

    A cut is a period whose price is at least ``min_cut`` below the period before. Only
    past and current prices are read.
    """
    prices = weekly_prices.to_numpy(dtype=float)
    cut = np.zeros(prices.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        cut[1:] = prices[1:] <= (1.0 - min_cut) * prices[:-1]
    flags = np.zeros(prices.shape, dtype=bool)
    for lag in range(n_periods):
        flags[lag:] |= cut[: len(cut) - lag]
    return pd.DataFrame(flags, index=weekly_prices.index, columns=weekly_prices.columns)


def cross_price_effect(
    weekly: pd.DataFrame, weekly_prices: pd.DataFrame, pairs: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    """Does the price of item ``a`` move the sales of item ``b``?

    For each pair, ``log(1 + sales of b)`` is regressed on an intercept, a linear trend,
    the log of b's own price and the log of a's price. ``cross_elasticity`` is the last
    coefficient: positive means b sells more when a is dearer, as a substitute would;
    negative means they sell together, as complements would. The result is NaN when a's
    price does not change in the window.
    """
    n_rows = len(weekly)
    trend = np.linspace(-1.0, 1.0, n_rows)
    rows = []
    for a, b in pairs:
        log_a = np.log(weekly_prices[a].to_numpy(dtype=float))
        log_b = np.log(weekly_prices[b].to_numpy(dtype=float))
        ok = np.isfinite(log_a) & np.isfinite(log_b)
        row = {"a": a, "b": b, "cross_elasticity": np.nan, "se": np.nan, "t": np.nan}
        row["a_price_changes"] = int((np.diff(log_a[np.isfinite(log_a)]) != 0).sum())
        if ok.sum() > 10 and np.ptp(log_a[ok]) > 0:
            columns = [np.ones(ok.sum()), trend[ok]]
            if np.ptp(log_b[ok]) > 0:
                columns.append(log_b[ok])
            columns.append(log_a[ok])
            fit = ols(np.column_stack(columns), np.log1p(weekly[b].to_numpy(dtype=float))[ok])
            row["cross_elasticity"], row["se"] = fit["coef"][-1], fit["se"][-1]
            row["t"] = row["cross_elasticity"] / row["se"] if row["se"] > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def competing_cut_effect(
    weekly: pd.DataFrame, flags: pd.DataFrame, groups: pd.Series | np.ndarray | list
) -> pd.DataFrame:
    """Do price cuts on other items of the same group take sales from an item?

    A pooled regression of ``log(1 + sales)`` on ``own_cut`` (the item's own flag),
    ``competing_share`` (the share of the other items of its group that are flagged in the
    same period), a linear trend and month indicators, with a fixed effect for each item.
    Standard errors are clustered by period, because every item shares the period's shocks.
    A negative ``competing_share`` coefficient is cannibalisation: it is the log change in
    an item's sales if all other items of its group went from no cut to a cut.
    """
    labels = np.asarray(groups)
    y = np.log1p(weekly.to_numpy(dtype=float))
    own = flags[weekly.columns].to_numpy(dtype=float)
    n_rows, n_items = y.shape
    if labels.shape[0] != n_items:
        raise ValueError("groups must have one entry per column of weekly.")
    share = np.zeros_like(own)
    for label in pd.unique(labels):
        members = np.flatnonzero(labels == label)
        if len(members) > 1:
            others = own[:, members].sum(axis=1, keepdims=True) - own[:, members]
            share[:, members] = others / (len(members) - 1)

    months = weekly.index.month.to_numpy()
    controls = [np.linspace(-1.0, 1.0, n_rows)]
    controls += [(months == month).astype(float) for month in np.unique(months)[1:]]
    columns = [own, share] + [np.repeat(c[:, None], n_items, axis=1) for c in controls]
    design = np.column_stack([(c - c.mean(axis=0)).ravel() for c in columns])
    target = (y - y.mean(axis=0)).ravel()
    keep = design.std(axis=0) > 0
    keep[:2] = True
    design = design[:, keep]

    bread = np.linalg.pinv(design.T @ design)
    coef = bread @ design.T @ target
    resid = target - design @ coef
    # Rows are stacked period by period, so each block of n_items rows is one cluster.
    scores = (design * resid[:, None]).reshape(n_rows, n_items, -1).sum(axis=1)
    cov = bread @ (scores.T @ scores) @ bread * n_rows / max(n_rows - 1, 1)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        table = pd.DataFrame(
            {"coef": coef[:2], "se": se[:2], "t": coef[:2] / se[:2]},
            index=["own_cut", "competing_share"],
        )
    table.attrs["n_obs"] = int(target.size)
    return table


def cluster_items(corr: pd.DataFrame, n_clusters: int) -> pd.Series:
    """Group items by average-linkage clustering on the distance ``1 - correlation``."""
    hierarchy = require("scipy.cluster.hierarchy", "Clustering")
    values = np.nan_to_num(corr.to_numpy(dtype=float), nan=0.0)
    distance = np.clip(1.0 - _upper((values + values.T) / 2.0), 0.0, 2.0)
    tree = hierarchy.linkage(distance, method="average")
    labels = hierarchy.fcluster(tree, t=n_clusters, criterion="maxclust")
    return pd.Series(labels, index=corr.index, name="cluster")


def adjusted_rand(first: Sequence, second: Sequence) -> float:
    """Adjusted Rand index of two groupings: 1 if identical, about 0 if unrelated."""
    table = pd.crosstab(np.asarray(first), np.asarray(second)).to_numpy(dtype=float)

    def pairs(counts: np.ndarray) -> float:
        return float((counts * (counts - 1) / 2).sum())

    together = pairs(table)
    by_first, by_second = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = by_first * by_second / max(pairs(np.array([table.sum()])), 1.0)
    largest = (by_first + by_second) / 2
    return (together - expected) / (largest - expected) if largest != expected else 1.0


def pair_replication(corrs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Do the same pairs of items correlate the same way in different stores?

    ``corrs`` maps a store to its item-by-item residual correlation matrix, labelled by
    item id. For each two stores, the correlation is taken between their pair correlations
    over the pairs of items present in both. Each store's matrix is estimated from its own
    sales, so agreement well above zero means the pair structure belongs to the products.
    """
    names = list(corrs)
    out = pd.DataFrame(1.0, index=names, columns=names)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = corrs[first].index.intersection(corrs[second].index)
            agreement = np.nan
            if len(shared) > 2:
                x = _upper(corrs[first].loc[shared, shared].to_numpy(dtype=float))
                y = _upper(corrs[second].loc[shared, shared].to_numpy(dtype=float))
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() > 2 and x[ok].std() > 0 and y[ok].std() > 0:
                    agreement = float(np.corrcoef(x[ok], y[ok])[0, 1])
            out.loc[first, second] = out.loc[second, first] = agreement
    return out


def pairs_across_stores(
    corrs: Mapping[str, pd.DataFrame], pairs: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    """The correlation of each given pair of items in every store that carries both."""
    table = {}
    for name, corr in corrs.items():
        table[name] = [
            corr.at[a, b] if a in corr.index and b in corr.index else np.nan for a, b in pairs
        ]
    return pd.DataFrame(table, index=pd.MultiIndex.from_tuples(list(pairs), names=["a", "b"]))


def pair_features(
    weekly: pd.DataFrame, weekly_prices: pd.DataFrame, pairs: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    """Two facts about each pair that help explain why its items move together.

    ``shared_zero_periods`` counts the periods in which neither item sold, a sign of a
    shared supply gap. ``same_price`` is True if the two items had the same price in every
    period, as variants of one product usually do.
    """
    zero = weekly.to_numpy(dtype=float) == 0
    prices = weekly_prices[weekly.columns].to_numpy(dtype=float)
    position = {name: i for i, name in enumerate(weekly.columns)}
    rows = []
    for a, b in pairs:
        i, j = position[a], position[b]
        priced = np.isfinite(prices[:, i]) & np.isfinite(prices[:, j])
        same = bool(priced.any() and np.allclose(prices[priced, i], prices[priced, j]))
        rows.append((a, b, int((zero[:, i] & zero[:, j]).sum()), same))
    return pd.DataFrame(rows, columns=["a", "b", "shared_zero_periods", "same_price"])
