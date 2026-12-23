"""The interface every forecaster shares, and a leakage check for it.

A forecaster is a function::

    forecaster(history, test_start, horizon, taus) -> quantiles

``history`` holds the data up to the end of one test period. The result has shape
``(len(taus), history.n_days - test_start, items)``. Entry ``[k, i, j]`` is the
``taus[k]`` quantile of the demand of item ``j`` summed over days ``t, ..., t + horizon - 1``,
where ``t = test_start + i``.

The rule every forecaster must keep: the forecast for day ``t`` reads demand and price
rows before ``t`` only. The calendar is known in advance and may be read for any day.
A model that needs fitting fits on rows before ``test_start``.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from invopt.data import M5Subset


@dataclass(frozen=True)
class History:
    """What a forecaster is given for one test period.

    Attributes:
        demand: Unit sales, shape (days, items). The last row is the last test day.
        prices: Daily prices, same shape, NaN before an item's launch. None if not loaded.
        dates: The date of each demand row.
        calendar: One row per date with event and SNAP columns. It can cover more dates
            than ``demand``.
        items: One row per item with department, category, store and state.
        sold_out: True where the day ended with an empty shelf, same shape as ``demand``.
            On such a day ``demand`` holds what was sold, which is a lower bound of what
            was asked for. None when the record has no stock, as in M5. Only the methods
            of ``invopt.forecast.censored`` read it, and like demand only in rows before
            the day of the forecast.
    """

    demand: np.ndarray
    prices: np.ndarray | None
    dates: pd.DatetimeIndex
    calendar: pd.DataFrame
    items: pd.DataFrame
    sold_out: np.ndarray | None = None

    @property
    def n_days(self) -> int:
        return self.demand.shape[0]

    @classmethod
    def from_subset(cls, subset: M5Subset, end: int | None = None) -> History:
        """The rows of ``subset`` before ``end``, copied so a forecaster cannot alter the data."""
        end = subset.demand.shape[0] if end is None else int(end)
        if not 0 < end <= subset.demand.shape[0]:
            raise ValueError("end must lie within the data.")
        prices = None if subset.prices is None else subset.prices.to_numpy(dtype=float)[:end].copy()
        return cls(
            demand=subset.demand.to_numpy(dtype=float)[:end].copy(),
            prices=prices,
            dates=subset.demand.index[:end],
            calendar=subset.calendar,
            items=subset.items,
        )


Forecaster = Callable[[History, int, int, Sequence[float]], np.ndarray]


# Forecasts kept by :func:`memoized`, the latest used last.
_MEMO: OrderedDict[tuple, np.ndarray] = OrderedDict()
MEMO_BYTES = 256 * 1024**2


def _fingerprint(history: History) -> str:
    """A digest of what a forecaster may read from ``history``."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(memoryview(np.ascontiguousarray(history.demand)).cast("B"))
    if history.prices is not None:
        digest.update(memoryview(np.ascontiguousarray(history.prices)).cast("B"))
    if history.sold_out is not None:
        digest.update(np.ascontiguousarray(history.sold_out, dtype=np.uint8).tobytes())
    marks = (history.demand.shape, history.dates[0], len(history.calendar))
    digest.update(repr((marks, tuple(history.items.index))).encode())
    return digest.hexdigest()


def memoized(forecaster: Forecaster, key: Hashable) -> Forecaster:
    """Keep the latest results of ``forecaster``, so that the same call is not fitted twice.

    A conformal method needs the forecasts of its base method, which the backtest has
    usually just computed. ``key`` names the forecaster and its settings: two forecasters
    with the same key must give the same forecasts. A result is reused only for the same
    demand, prices, ``test_start``, ``horizon`` and ``taus``. At most ``MEMO_BYTES`` are
    kept, over all forecasters.
    """

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        levels = tuple(float(tau) for tau in taus)
        call = (key, _fingerprint(history), int(test_start), int(horizon), levels)
        if call in _MEMO:
            _MEMO.move_to_end(call)
            return _MEMO[call].copy()
        result = np.asarray(forecaster(history, test_start, horizon, taus), dtype=float)
        _MEMO[call] = result.copy()
        while len(_MEMO) > 1 and sum(kept.nbytes for kept in _MEMO.values()) > MEMO_BYTES:
            _MEMO.popitem(last=False)
        return result

    return forecast


def checked_forecast(
    forecaster: Forecaster, history: History, test_start: int, horizon: int, taus: Sequence[float]
) -> np.ndarray:
    """Call ``forecaster`` and check that the result has the agreed shape and no NaN."""
    quantiles = np.asarray(forecaster(history, test_start, horizon, taus), dtype=float)
    expected = (len(taus), history.n_days - test_start, history.demand.shape[1])
    if quantiles.shape != expected:
        raise ValueError(f"Forecast has shape {quantiles.shape}, expected {expected}.")
    if not np.isfinite(quantiles).all():
        raise ValueError("Forecast contains NaN or infinite values.")
    return quantiles


def assert_no_lookahead(
    forecaster: Forecaster,
    history: History,
    test_start: int,
    horizon: int,
    taus: Sequence[float],
    days: Sequence[int] | None = None,
    bump: float = 1000.0,
) -> None:
    """Raise AssertionError if a forecast depends on the day it is for, or on a later day.

    For each day ``t`` in ``days``, demand and prices from row ``t`` on are rewritten and
    the forecasts for days up to ``t`` must not move. If the history marks the days that
    sold out, the marks from row ``t`` on are turned over as well. By default the first, a
    middle and the last test day are tried. Use this as the leakage test of every new
    forecaster.
    """
    base = checked_forecast(forecaster, history, test_start, horizon, taus)
    if days is None:
        days = sorted({test_start, (test_start + history.n_days - 1) // 2, history.n_days - 1})
    for t in days:
        if not test_start <= t < history.n_days:
            raise ValueError("days must lie in the test period.")
        demand = history.demand.copy()
        demand[t:] += bump
        prices = history.prices
        if prices is not None:
            prices = prices.copy()
            prices[t:] = np.where(np.isfinite(prices[t:]), prices[t:] * 3.0, bump)
        sold_out = history.sold_out
        if sold_out is not None:
            sold_out = np.asarray(sold_out, dtype=bool).copy()
            sold_out[t:] = ~sold_out[t:]
        other = replace(history, demand=demand, prices=prices, sold_out=sold_out)
        changed = checked_forecast(forecaster, other, test_start, horizon, taus)
        upto = t - test_start + 1
        if not np.allclose(changed[:, :upto], base[:, :upto]):
            raise AssertionError(
                f"The forecast for a day up to row {t} changed when rows from {t} on changed."
            )
