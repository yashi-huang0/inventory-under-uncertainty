"""Small helpers shared by the EDA modules."""

from __future__ import annotations

import importlib
from types import ModuleType

import numpy as np
import pandas as pd


def require(module: str, purpose: str) -> ModuleType:
    """Import an optional dependency, with a clear message if it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        package = module.split(".")[0]
        raise RuntimeError(
            f'{purpose} needs {package}. Install it with `pip install -e ".[notebooks]"`.'
        ) from exc


def aggregate_time(
    frame: pd.DataFrame | pd.Series, period: int, how: str = "sum"
) -> pd.DataFrame | pd.Series:
    """Combine consecutive blocks of ``period`` rows, counted from the first row.

    The trailing partial block is dropped. M5 starts on a Saturday, so ``period=7`` gives
    Walmart weeks (Saturday to Friday). ``how`` is ``"sum"`` or ``"mean"``; the mean
    ignores NaN. The result is indexed by the first date of each block.
    """
    if period < 1:
        raise ValueError("period must be at least 1.")
    if how not in ("sum", "mean"):
        raise ValueError("how must be 'sum' or 'mean'.")
    is_series = isinstance(frame, pd.Series)
    table = frame.to_frame() if is_series else frame
    n_rows = (len(table) // period) * period
    blocks = table.to_numpy(dtype=float)[:n_rows].reshape(-1, period, table.shape[1])
    if how == "sum":
        values = blocks.sum(axis=1)
    else:
        counts = np.isfinite(blocks).sum(axis=1)
        totals = np.nansum(blocks, axis=1)
        values = np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)
    out = pd.DataFrame(values, index=table.index[:n_rows:period], columns=table.columns)
    return out.iloc[:, 0].rename(frame.name) if is_series else out


def group_sum(frame: pd.DataFrame, labels: pd.Series | np.ndarray | list) -> pd.DataFrame:
    """Sum the columns of ``frame`` that share a label. Returns (rows, groups)."""
    labels = np.asarray(labels)
    if labels.shape[0] != frame.shape[1]:
        raise ValueError("labels must have one entry per column of frame.")
    codes, uniques = pd.factorize(labels, sort=True)
    order = np.argsort(codes, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(codes[order]) != 0])
    values = np.add.reduceat(frame.to_numpy(dtype=float)[:, order], starts, axis=1)
    return pd.DataFrame(values, index=frame.index, columns=pd.Index(uniques))


def ols(design: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray | float]:
    """Least squares with classical standard errors.

    Returns a dict with ``coef``, ``se``, ``resid`` and ``r2``. ``design`` must already
    contain the intercept column if one is wanted.
    """
    design = np.asarray(design, dtype=float)
    target = np.asarray(target, dtype=float)
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    dof = max(design.shape[0] - design.shape[1], 1)
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.pinv(design.T @ design)
    centred = target - target.mean()
    total = float(centred @ centred)
    r2 = 1.0 - float(resid @ resid) / total if total > 0 else float("nan")
    return {"coef": coef, "se": np.sqrt(np.clip(np.diag(cov), 0.0, None)), "resid": resid, "r2": r2}


def permute_active(frame: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Shuffle each column's values from its first nonzero row onward.

    Rows before a column's first nonzero value stay zero. Shuffling keeps the values but
    destroys their order, so it gives a no-seasonality, no-trend benchmark for a statistic.
    """
    rng = np.random.default_rng(seed)
    values = frame.to_numpy(dtype=float).copy()
    active = np.maximum.accumulate(values > 0, axis=0)
    for j in range(values.shape[1]):
        rows = np.flatnonzero(active[:, j])
        values[rows, j] = rng.permutation(values[rows, j])
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def within_across(corr: pd.DataFrame, labels: pd.Series | np.ndarray | list) -> pd.Series:
    """Mean correlation of pairs that share a label, and of pairs that do not.

    ``corr`` is a square correlation matrix and ``labels`` has one entry per row. Each
    unordered pair is counted once; the diagonal and NaN entries are ignored.
    """
    labels = np.asarray(labels)
    values = corr.to_numpy(dtype=float)
    if labels.shape[0] != values.shape[0]:
        raise ValueError("labels must have one entry per row of corr.")
    upper = np.triu(np.ones(values.shape, dtype=bool), k=1) & np.isfinite(values)
    same = labels[:, None] == labels[None, :]
    within, across = values[upper & same], values[upper & ~same]
    return pd.Series(
        {
            "within": float(within.mean()) if within.size else np.nan,
            "across": float(across.mean()) if across.size else np.nan,
            "n_within": int(within.size),
            "n_across": int(across.size),
        }
    )
