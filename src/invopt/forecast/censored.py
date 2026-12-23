"""Forecasts from sales that the stock has censored.

When an item sells out, what was sold that day is a lower bound of what was asked for. A
forecaster that takes those sales as demand is too low, the stock that follows it is too
low, and the next record is censored again. In the backtest every forecaster reads the
true demand of earlier days. Here it reads what a store's own records hold: the sales,
and with a stock record the days that ended with an empty shelf (``History.sold_out``).

An **arm** says how a forecaster reads such a record:

* ``oracle``: it is shown the demand itself. This is the backtest, and a bound: no
  retailer has it.
* ``naive``: sales are taken as demand.
* ``skip``: every day that ended with an empty shelf is left out, as if it had not been.
* ``skip_empty``: only the days with nothing to sell are left out, which are the days
  with no sale and an empty shelf. A day that sold out after some sales stays in, with
  its sales as demand.

Leaving out the days that sold out removes the days of high demand, so ``skip`` has a
bias of its own: the mean of demand below the stock is lower than the mean of sales. A
day with nothing to sell says nothing about demand, so ``skip_empty`` drops no
information. Both are kept, to see which of the two effects is the larger.

Neither of the two uses what a day that sold out does say: demand was at least the sales.
The arms that do:

* ``impute``: on a day that sold out after some sales, the sales are replaced by the
  demand to expect given that it was at least the sales, under the method's own negative
  binomial for that day (Nahmias 1994; Agrawal and Smith 1996). A day with nothing to
  sell says only that demand was at least zero, and is left out as in ``skip_empty``.
* ``moments``: as ``impute``, and the variance of the demand given that it was at least
  the sales is added to the squared errors behind the method's spread. A value put in
  for a day has no spread of its own, so ``impute`` alone makes the method too sure. For
  a fixed window and a fixed spread, repeating the two steps until nothing moves is the
  EM algorithm of the likelihood in which such a day enters as "at least the sales";
  here one step is taken per day, with the forecast the method had made for that day.
* ``floor``: sales are taken as demand, and an item that has sold before keeps an
  order-up-to level of at least one unit. No estimate brings an item back from a level
  of zero: with no stock it sells nothing and its record says nothing. Only stock does.
* ``impute_floor``, ``moments_floor``: the two together.
* ``oracle_floor``: the floor with the demand shown. It says what the floor does by
  itself, so that a gain of a floored arm is not put down to the censoring it repairs.

``naive`` and ``floor`` need sales only. The other arms that read sales need the stock
record as well. The imputing arms need a method that carries its mean and spread
(``moments``), which the classical baselines with a negative binomial do.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
from scipy import stats

from invopt.forecast.base import Forecaster, History
from invopt.forecast.classical import count_quantiles

ARMS = (
    "oracle",
    "naive",
    "skip",
    "skip_empty",
    "floor",
    "impute",
    "moments",
    "impute_floor",
    "moments_floor",
    "oracle_floor",
)
# What an arm is shown of the days already simulated: the demand, the sales, or the sales
# with the marks of the days that sold out.
SHOWN = {
    "oracle": "demand",
    "naive": "sales",
    "skip": "sales_flag",
    "skip_empty": "sales_flag",
    "floor": "sales",
    "impute": "sales_flag",
    "moments": "sales_flag",
    "impute_floor": "sales_flag",
    "moments_floor": "sales_flag",
    "oracle_floor": "demand",
}
SKIPPING = ("skip", "skip_empty")
IMPUTING = ("impute", "moments", "impute_floor", "moments_floor")
WITH_SPREAD = ("moments", "moments_floor")
FLOORED = ("floor", "impute_floor", "moments_floor", "oracle_floor")
# The arms that leave every row of the record on its own day. Only these suit a forecaster
# that reads the calendar or the price of a day.
IN_PLACE = tuple(arm for arm in ARMS if arm not in SKIPPING + IMPUTING)


def left_out(sales: np.ndarray, sold_out: np.ndarray, arm: str) -> np.ndarray:
    """The days a skipping arm leaves out, shape (days, items)."""
    sold_out = np.asarray(sold_out, dtype=bool)
    if arm == "skip":
        return sold_out
    if arm == "skip_empty":
        return sold_out & (np.asarray(sales, dtype=float) <= 0)
    raise ValueError(f"arm must be one of {SKIPPING}.")


def _packed(values: np.ndarray, keep: np.ndarray, end: int) -> np.ndarray:
    """Rows before ``end`` with the days not kept taken out of each column, and one zero row.

    What a column keeps moves to its end, in order, behind one zero row per day taken out.
    """
    keep = keep[:end]
    order = np.argsort(keep, axis=0, kind="stable")  # the days taken out first
    packed = np.take_along_axis(np.where(keep, values[:end], 0.0), order, axis=0)
    return np.vstack([packed, np.zeros((1, values.shape[1]))])


def without_days(history: History, leave_out: np.ndarray, end: int) -> History:
    """The rows before ``end`` with the marked days of each item taken out, and one open row.

    The days an item keeps move to the end of its column, in their order, and one zero row
    per day taken out is put in front of them. Every level method of
    ``invopt.forecast.classical`` starts an item at its first sale, so those rows in front
    change nothing: the result is the method run on the series with the days removed.
    The last row is the day to forecast and holds zeros.

    The rows of an item no longer line up with the dates, so prices are dropped and the
    calendar must not be read. This is for forecasters that read past demand only.
    """
    demand = np.asarray(history.demand, dtype=float)
    if not 0 < end < demand.shape[0] + 1:
        raise ValueError("end must lie within the history.")
    keep = ~np.asarray(leave_out, dtype=bool)[:end]
    if keep.shape != demand[:end].shape:
        raise ValueError("leave_out must cover the rows before `end`.")
    packed = _packed(demand, keep, end)
    dates = history.dates[: end + 1]
    if len(dates) < end + 1:
        dates = dates.append(dates[-1:] + (dates[-1] - dates[-2]))
    return History(packed, None, dates, history.calendar, history.items)


def skipping(base: Forecaster, arm: str = "skip") -> Forecaster:
    """``base`` on a record from which the days of ``arm`` are left out.

    The history must mark the days that sold out. The forecast for day ``t`` takes the
    rows before ``t``, removes for each item the days :func:`left_out` names, and asks
    ``base`` for that one day. ``base`` must read past demand only: see
    :func:`without_days`.
    """
    if arm not in SKIPPING:
        raise ValueError(f"arm must be one of {SKIPPING}.")

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        if history.sold_out is None:
            raise ValueError(f"The arm {arm!r} needs a history that marks the days sold out.")
        if not horizon <= test_start <= history.n_days:
            raise ValueError("test_start must leave at least `horizon` days of history.")
        marks = left_out(history.demand, history.sold_out, arm)
        out = np.empty((len(taus), history.n_days - test_start, history.demand.shape[1]))
        for i, day in enumerate(range(test_start, history.n_days)):
            packed = without_days(history, marks, day)
            out[:, i] = np.asarray(base(packed, day, horizon, taus), dtype=float)[:, 0]
        return out

    return forecast


def expected_at_least(
    sales: np.ndarray, mean: np.ndarray, ratio: np.ndarray, most: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of a count, given that it is at least ``sales``.

    The count has the given mean and variance-to-mean ratio: a Poisson for a ratio of one
    or below and a negative binomial above, as in the quantile rule of the classical
    baselines. With ``most`` it is also given to be at most that, or at most the sales
    where they are higher. With no mean to go by, the answer is the sales themselves with
    no variance. The mean is never below the sales.
    """
    sales, mean, ratio = (np.asarray(values, dtype=float) for values in (sales, mean, ratio))
    top = np.inf if most is None else np.maximum(np.asarray(most, dtype=float), sales)
    sales, mean, ratio, top = np.broadcast_arrays(sales, mean, ratio, top)
    positive = mean > 0
    safe = np.where(positive, mean, 1.0)

    def between(shift: float, sf: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """P(sales - shift <= count <= top - shift)."""
        return sf(sales - shift - 1.0) - sf(top - shift)

    # E[D 1(s <= D <= t)] = m P(s - 1 <= D' <= t - 1), and E[D (D - 1) 1(s <= D <= t)] =
    # c P(s - 2 <= D'' <= t - 2), with D' and D'' the same Poisson, or the negative binomial
    # with its size raised by one and by two.
    tail = between(0.0, lambda k: stats.poisson.sf(k, safe))
    first = safe * between(1.0, lambda k: stats.poisson.sf(k, safe))
    second = safe**2 * between(2.0, lambda k: stats.poisson.sf(k, safe))
    wide = ratio > 1.001
    if wide.any():
        chance = 1.0 / np.where(wide, ratio, 2.0)
        size = safe * chance / (1.0 - chance)
        tail = np.where(wide, between(0.0, lambda k: stats.nbinom.sf(k, size, chance)), tail)
        once = safe * between(1.0, lambda k: stats.nbinom.sf(k, size + 1.0, chance))
        twice = between(2.0, lambda k: stats.nbinom.sf(k, size + 2.0, chance))
        first = np.where(wide, once, first)
        second = np.where(wide, safe**2 * (size + 1.0) / size * twice, second)
    known = positive & (tail > 1e-250) & (top > sales)
    tail = np.where(known, tail, 1.0)
    expected = np.where(known, np.clip(first / tail, sales, top), sales)
    square = np.where(known, second / tail, 0.0) + expected
    variance = np.where(known, np.clip(square - expected**2, 0.0, None), 0.0)
    return expected, variance


def imputing(base: Forecaster, spread: bool = False) -> Forecaster:
    """``base`` on a record in which a day that sold out counts as "at least the sales".

    The days are gone through in order. For each one the mean and the spread of ``base``
    are computed from the record so far; a day that sold out after some sales then enters
    the record with the demand to expect given that it was at least the sales
    (:func:`expected_at_least`, for one day of the window, with the ratio of the window).
    With ``spread`` the variance of that demand enters the squared errors of ``base``
    too. A day with nothing to sell is left out, as in ``skip_empty``.

    The demand of a day is taken to be at most the most the item has sold in a day before
    it. Without that bound the arm can feed on itself: the spread of ``base`` comes from
    its own errors, a value put in above the sales adds to them, and for an item with a
    small mean and a large spread the next value is larger still.

    ``base`` must carry ``moments`` and read past demand only (:func:`without_days`). The
    record filled in so far is kept between calls and used again when the next call has
    the same rows: in a closed loop each call adds one day. The result is the same as
    without it.
    """
    moments = getattr(base, "moments", None)
    if moments is None:
        raise ValueError(
            "An imputing arm needs a method that carries its mean and spread: a classical "
            "baseline with the negative binomial rule."
        )
    kept: dict[str, object] = {}

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        if history.sold_out is None:
            raise ValueError("An imputing arm needs a history that marks the days sold out.")
        if not horizon <= test_start <= history.n_days:
            raise ValueError("test_start must leave at least `horizon` days of history.")
        levels = np.asarray(taus, dtype=float)
        sales = np.asarray(history.demand, dtype=float)
        marks = np.asarray(history.sold_out, dtype=bool)
        n_days, n_items = sales.shape
        cut = marks & (sales > 0)  # sold out after some sales: at least the sales
        keep = ~(marks & (sales <= 0))  # nothing to sell: the day says nothing
        with_cut = np.flatnonzero(cut.any(axis=1))
        start = min(int(with_cut[0]) if with_cut.size else n_days, test_start)

        most = np.maximum.accumulate(sales, axis=0)  # row d: the most sold up to day d
        filled, unseen = sales.copy(), np.zeros(sales.shape)
        ahead = None  # the mean and the ratio of day `start`, if they are kept
        rows = kept.get("rows")
        if (
            rows is not None
            and kept["horizon"] == horizon
            and kept["sales"].shape[1] == n_items
            and start <= rows <= test_start
            and np.array_equal(kept["sales"], sales[:rows])
            and np.array_equal(kept["marks"], marks[:rows])
        ):
            filled[:rows], unseen[:rows] = kept["filled"], kept["unseen"]
            start, ahead = rows, kept["ahead"]

        def at(day: int) -> tuple[np.ndarray, np.ndarray]:
            packed = without_days(replace(history, demand=filled), ~keep, day)
            hidden = _packed(unseen, keep, day) if spread else None
            mean, ratio = moments(packed, day, horizon, hidden)
            return mean[0], ratio[0]

        out = np.empty((levels.size, n_days - test_start, n_items))
        mean = ratio = None
        for day in range(start, n_days):
            some = cut[day].any()
            if day < test_start and not some:
                continue
            mean, ratio = ahead if day == start and ahead is not None else at(day)
            if day >= test_start:
                out[:, day - test_start] = count_quantiles(mean, ratio, levels)
            if some:
                here = cut[day]
                expected, variance = expected_at_least(
                    sales[day, here], mean[here] / horizon, ratio[here], most[day - 1, here]
                )
                filled[day, here], unseen[day, here] = expected, variance
        last = n_days - 1
        if last >= test_start:
            kept.update(
                rows=last,
                horizon=horizon,
                sales=sales[:last].copy(),
                marks=marks[:last].copy(),
                filled=filled[:last].copy(),
                unseen=unseen[:last].copy(),
                ahead=(mean, ratio),
            )
        return out

    return forecast


def floored(base: Forecaster) -> Forecaster:
    """``base``, with a quantile of at least one unit for an item that has sold before.

    The order-up-to level of such an item is then one unit or more. An item with no sale
    on the record before the day keeps the quantile of ``base``.
    """

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        quantiles = np.asarray(base(history, test_start, horizon, taus), dtype=float)
        sold = np.maximum.accumulate(np.asarray(history.demand, dtype=float) > 0, axis=0)
        before = sold[test_start - 1 : history.n_days - 1]
        return np.where(before[None], np.maximum(quantiles, 1.0), quantiles)

    return forecast


def reading(base: Forecaster, arm: str) -> Forecaster:
    """``base`` as ``arm`` reads the record.

    ``oracle`` and ``naive`` differ in what they are shown (``SHOWN``), not in the
    forecaster.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}.")
    forecaster = base
    if arm in SKIPPING:
        forecaster = skipping(base, arm)
    elif arm in IMPUTING:
        forecaster = imputing(base, spread=arm in WITH_SPREAD)
    return floored(forecaster) if arm in FLOORED else forecaster
