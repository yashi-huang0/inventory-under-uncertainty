"""A LightGBM forecast of each of the next ``horizon`` days, made from one origin.

This is the daily version of the machine learning model, for the M5-style side evaluation
in ``invopt.m5_score``. The main model (``invopt.forecast.ml``) forecasts the total over the
protection interval one day ahead. Here one origin has to serve 28 days, so nothing known
after the origin may enter a feature except the calendar.

**Rows.** One row is one series, one origin ``o`` and one step ahead ``h``. Its target is
the demand of day ``o + h``. One model serves all steps and takes the step as a feature:
the direct strategy with a pooled model. Training origins are all days of the latest
``train_days`` whose 28 targets lie before ``test_start``. Where that gives more than
``max_rows`` rows, a random subset of the series is drawn at each origin.

**Scale.** Every series is divided by its own recent level, the mean of its latest 28 days
(or of 91 or 364 days where that is zero). Targets and level features are ratios to that
scale, so one model can serve series of any size: a single item in one store, or the total
of all stores. A series with no sale in 364 days is forecast at zero.

**Loss.** Each row is weighted so that the loss is the one in units sold: the Tweedie
deviance for the point forecast, which makes the model a Tweedie regression with the log
of the scale as an offset, and the pinball loss for the quantiles, one model per level.

**Features.** As known at the origin: the level over 7, 28, 91 and 364 days, the spread,
the share of zero days, the days since the last sale, the age, the price against its own
yearly mean. For the target day: the step, the weekday, the mean of the same weekday over
the latest 1, 8 and 26 weeks, and whatever the caller passes as known in advance for that
day (:func:`calendar_features`). Per series: whatever the caller passes, for example
indicators of state and department.

Rows from ``test_start`` on are never read, in demand or in prices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from invopt.forecast.base import History
from invopt.forecast.daily import weekday_mean_daily, weekday_quantile_daily
from invopt.forecast.features import EVENT_TYPES, _calendar_columns
from invopt.forecast.ml import _lightgbm, default_params

SEASON = 7
LOOKBACK = 364  # days before an origin that its features may read
MEAN_WINDOWS = (7, 28, 91, 364)
SCALE_WINDOWS = (28, 91, 364)  # the scale is the first of these means that is positive
ZERO_WINDOWS = (28, 91)
WEEKDAY_WEEKS = (1, 8, 26)
MAX_SINCE_SALE = 91
MAX_AGE = 728
MIN_HISTORY = 28  # days before the first training origin

SERIES_FEATURES: tuple[str, ...] = (
    "log_scale",
    *(f"mean_{window}" for window in MEAN_WINDOWS),
    "sigma_28",
    *(f"zero_share_{window}" for window in ZERO_WINDOWS),
    "days_since_sale",
    "age",
    "price_ratio",
)
TARGET_DAY_FEATURES: tuple[str, ...] = (
    *(f"same_weekday_{weeks}w" for weeks in WEEKDAY_WEEKS),
    "step",
    "weekday",
)


def calendar_features(history: History) -> tuple[np.ndarray, tuple[str, ...]]:
    """What is known in advance about each day of ``history``, shape (days, features).

    The day of the month, the time of year, events by type on the day, whether the day
    before or after has an event, the number of events in the week after, whether the
    stores are shut, and the SNAP days of each state that ``history.items`` contains.
    """
    by_day, snap = _calendar_columns(history, 1)
    columns: dict[str, np.ndarray] = {
        "day_of_month": history.dates.day.to_numpy(dtype=float),
        "year_sin": by_day["year_sin"],
        "year_cos": by_day["year_cos"],
    }
    event = np.zeros(history.n_days, dtype=bool)
    for kind in EVENT_TYPES:
        name = f"event_{kind.lower()}"
        columns[name] = by_day[name]
        event |= by_day[name] > 0
    columns["event_tomorrow"] = np.r_[event[1:], False].astype(float)
    columns["event_yesterday"] = np.r_[False, event[:-1]].astype(float)
    columns["events_next_week"] = by_day["events_next_week"]
    columns["closed"] = by_day["closed_days"]
    states = set(history.items["state_id"]) if "state_id" in history.items else set(snap)
    for state in sorted(snap):
        if state in states:
            columns[f"snap_{state}"] = snap[state]
    return np.column_stack(list(columns.values())), tuple(columns)


def first_sales(history: np.ndarray) -> np.ndarray:
    """The day of each series' first sale; the number of days for a series that never sold."""
    sold = history > 0
    return np.where(sold.any(axis=0), sold.argmax(axis=0), history.shape[0])


def origin_features(
    history: np.ndarray,
    origin: int,
    prices: np.ndarray | None = None,
    columns: np.ndarray | None = None,
    first_sale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What is known about each series at the start of day ``origin``.

    Args:
        history: Demand, shape (days, series). Rows from ``origin`` on are never read.
        origin: The first day to forecast from here.
        prices: Daily prices, same shape, or None. Rows from ``origin`` on are never read.
        columns: The series to describe. Default: all.
        first_sale: The result of :func:`first_sales`, to save computing it again. Only
            first sales before ``origin`` are used.

    Returns:
        Three arrays for the ``m`` series asked for. The scale, shape (m,): zero where the
        series has no sale in the latest 364 days. The features named in
        ``SERIES_FEATURES``, shape (m, features). The mean of each position in the week
        over the latest 1, 8 and 26 weeks as a ratio to the scale, shape (3, 7, m), where
        position ``h % 7`` belongs to day ``origin + h``; one where there is no such day yet.
    """
    if not 1 <= origin <= history.shape[0]:
        raise ValueError("origin must leave at least one day of history.")
    columns = np.arange(history.shape[1]) if columns is None else np.asarray(columns)
    if first_sale is None:
        first_sale = first_sales(history[:origin])
    first = first_sale[columns]
    low = max(origin - LOOKBACK, 0)
    length = origin - low
    window = history[low:origin][:, columns]
    age = np.clip(origin - first, 0, None).astype(float)  # days since the first sale

    def total(values: np.ndarray, days: int) -> np.ndarray:
        return values[max(length - days, 0) :].sum(axis=0)

    def mean(values: np.ndarray, days: int) -> np.ndarray:
        # Days before the first sale are zero in ``values`` and are not counted.
        count = np.minimum(days, age)
        return np.where(count > 0, total(values, days) / np.maximum(count, 1), 0.0)

    means = {days: mean(window, days) for days in sorted({*MEAN_WINDOWS, *SCALE_WINDOWS})}
    scale = np.zeros(columns.size)
    for days in reversed(SCALE_WINDOWS):
        scale = np.where(means[days] > 0, means[days], scale)
    unit = np.where(scale > 0, scale, 1.0)

    features: dict[str, np.ndarray] = {"log_scale": np.log1p(scale)}
    for days in MEAN_WINDOWS:
        features[f"mean_{days}"] = means[days] / unit
    variance = np.clip(mean(window**2, 28) - means[28] ** 2, 0.0, None)
    features["sigma_28"] = np.sqrt(variance) / unit
    sold = window > 0
    for days in ZERO_WINDOWS:
        count = np.minimum(days, age)
        zeros = count - total(sold, days)
        features[f"zero_share_{days}"] = np.where(count > 0, zeros / np.maximum(count, 1), 0.0)
    recent = sold[max(length - MAX_SINCE_SALE, 0) :]
    since = np.argmax(recent[::-1], axis=0) + 1.0  # 1 if the last sale was the day before
    features["days_since_sale"] = np.where(recent.any(axis=0), since, MAX_SINCE_SALE)
    features["age"] = np.minimum(age, MAX_AGE)
    if prices is None:
        features["price_ratio"] = np.ones(columns.size)
    else:
        price = prices[low:origin][:, columns]
        known = np.isfinite(price) & (price > 0)
        reference = np.where(known, price, 0.0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
        priced = known[-1]  # the day before the origin has a price
        ratio = np.where(priced, price[-1], 1.0) / np.where(priced, reference, 1.0)
        features["price_ratio"] = np.where(priced, ratio, 1.0)

    weeks = max(WEEKDAY_WEEKS)
    span = weeks * SEASON
    take = min(span, length)
    days_taken = np.arange(origin - take, origin)[:, None]
    live = np.zeros((span, columns.size), dtype=bool)
    live[span - take :] = days_taken >= first[None]
    block = np.zeros((span, columns.size))
    block[span - take :] = window[length - take :]
    block = np.where(live, block, 0.0).reshape(weeks, SEASON, -1)
    live = live.reshape(weeks, SEASON, -1)
    profile = np.ones((len(WEEKDAY_WEEKS), SEASON, columns.size))
    for k, n_weeks in enumerate(WEEKDAY_WEEKS):
        count = live[weeks - n_weeks :].sum(axis=0)
        level = block[weeks - n_weeks :].sum(axis=0) / np.maximum(count, 1) / unit[None]
        profile[k] = np.where(count > 0, level, 1.0)

    table = np.column_stack([features[name] for name in SERIES_FEATURES])
    return scale, table, profile


def _rows(
    table: np.ndarray,
    profile: np.ndarray,
    origin: int,
    horizon: int,
    day_features: np.ndarray | None,
    series_features: np.ndarray | None,
) -> np.ndarray:
    """One row per step ahead and series, steps first. Shape (horizon * m, features)."""
    m = table.shape[0]
    steps = np.arange(horizon)
    parts = [
        np.broadcast_to(table[None], (horizon, *table.shape)),
        np.moveaxis(profile[:, steps % SEASON, :], 0, -1),
        np.broadcast_to(steps[:, None, None], (horizon, m, 1)),
        np.broadcast_to(((origin + steps) % SEASON)[:, None, None], (horizon, m, 1)),
    ]
    if day_features is not None:
        days = day_features[origin : origin + horizon]
        parts.append(np.broadcast_to(days[:, None, :], (horizon, m, days.shape[1])))
    if series_features is not None:
        parts.append(np.broadcast_to(series_features[None], (horizon, *series_features.shape)))
    return np.concatenate(parts, axis=-1).astype(np.float32).reshape(horizon * m, -1)


def training_table(
    history: np.ndarray,
    horizon: int,
    day_features: np.ndarray | None = None,
    series_features: np.ndarray | None = None,
    prices: np.ndarray | None = None,
    train_days: int = 728,
    max_rows: int = 1_000_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, targets as ratios to the scale, and the scale of each row.

    ``history`` holds the days before the forecast origin and nothing else. Every origin
    whose ``horizon`` targets lie inside it is used, the latest ``train_days`` of them.
    """
    last = history.shape[0] - horizon
    origins = np.arange(max(last - train_days + 1, MIN_HISTORY), last + 1)
    empty = np.zeros((0, 0), dtype=np.float32), np.zeros(0), np.zeros(0)
    if origins.size == 0:
        return empty
    first_sale = first_sales(history)
    per_origin = max(max_rows // (origins.size * horizon), 1)
    rng = np.random.default_rng(seed)
    x, y, scales = [], [], []
    for origin in origins:
        columns = np.flatnonzero(first_sale < origin)
        if columns.size > per_origin:
            columns = np.sort(rng.choice(columns, size=per_origin, replace=False))
        if columns.size == 0:
            continue
        scale, table, profile = origin_features(history, origin, prices, columns, first_sale)
        keep = scale > 0
        if not keep.any():
            continue
        columns, scale = columns[keep], scale[keep]
        static = None if series_features is None else series_features[columns]
        x.append(_rows(table[keep], profile[:, :, keep], origin, horizon, day_features, static))
        y.append((history[origin : origin + horizon][:, columns] / scale[None]).ravel())
        scales.append(np.broadcast_to(scale[None], (horizon, scale.size)).ravel())
    if not x:
        return empty
    return np.concatenate(x), np.concatenate(y), np.concatenate(scales)


def _forecast(
    demand: np.ndarray,
    test_start: int,
    horizon: int,
    taus: np.ndarray | None,
    day_features: np.ndarray | None,
    series_features: np.ndarray | None,
    prices: np.ndarray | None,
    params: Mapping | None,
    train_days: int,
    max_rows: int,
    min_rows: int,
    seed: int,
    n_jobs: int | None,
) -> np.ndarray | None:
    """Fit and forecast. Point forecasts if ``taus`` is None. None if the history is too short."""
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2:
        raise ValueError("demand must have shape (days, items).")
    if horizon < 1 or train_days < 1 or max_rows < 1 or min_rows < 1:
        raise ValueError("horizon, train_days, max_rows and min_rows must be at least 1.")
    if not SEASON <= test_start <= demand.shape[0]:
        raise ValueError("test_start must leave at least one season of history.")
    history = demand[:test_start]
    n_series = history.shape[1]
    if day_features is not None:
        day_features = np.asarray(day_features, dtype=float)
        if day_features.ndim != 2 or day_features.shape[0] < test_start + horizon:
            raise ValueError("day_features must have one row per day up to the last forecast day.")
    if series_features is not None:
        series_features = np.asarray(series_features, dtype=float)
        if series_features.ndim != 2 or series_features.shape[0] != n_series:
            raise ValueError("series_features must have one row per series.")
    if prices is not None:
        prices = np.asarray(prices, dtype=float)
        if prices.ndim != 2 or prices.shape[1] != n_series or prices.shape[0] < test_start:
            raise ValueError("prices must have the shape of demand.")
        prices = prices[:test_start]

    route = "negbin" if taus is None else "quantile"
    settings = default_params("lightgbm", route)
    unknown = set(params or {}) - set(settings)
    if unknown:
        raise ValueError(f"Unknown hyperparameters: {sorted(unknown)}.")
    settings.update(params or {})

    x, y, row_scale = training_table(
        history, horizon, day_features, series_features, prices, train_days, max_rows, seed
    )
    if len(y) < min_rows:
        return None
    scale, table, profile = origin_features(history, test_start, prices)
    new = _rows(table, profile, test_start, horizon, day_features, series_features)

    def weights(power: float) -> np.ndarray:
        weight = row_scale**power
        return weight / weight.mean()

    if taus is None:
        # In ratios with these weights the deviance equals the one in units sold.
        power = 2.0 - float(settings["tweedie_variance_power"])
        model = _lightgbm(settings, seed, n_jobs, objective="tweedie")
        model.fit(x, y, sample_weight=weights(power))
        ratio = model.predict(new).reshape(horizon, n_series)
    else:
        fitted = [
            _lightgbm(settings, seed, n_jobs, objective="quantile", alpha=float(tau)).fit(
                x, y, sample_weight=weights(1.0)
            )
            for tau in taus
        ]
        raw = np.stack([one.predict(new).reshape(horizon, n_series) for one in fitted])
        order = np.argsort(taus)
        ratio = np.empty_like(raw)
        ratio[order] = np.sort(raw, axis=0)  # a higher level never gets a lower quantile
    return np.clip(ratio, 0.0, None) * scale  # zero where the series has no scale


def lgbm_daily(
    demand: np.ndarray,
    test_start: int,
    horizon: int,
    day_features: np.ndarray | None = None,
    series_features: np.ndarray | None = None,
    prices: np.ndarray | None = None,
    params: Mapping | None = None,
    train_days: int = 728,
    max_rows: int = 1_000_000,
    min_rows: int = 200,
    seed: int = 0,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Point forecasts of the next ``horizon`` days from a LightGBM with a Tweedie loss.

    Args:
        demand: Demand history, shape (days, items). Rows from ``test_start`` on are never read.
        test_start: Index of the first day to forecast.
        horizon: Number of days to forecast.
        day_features: What is known in advance about each day, shape (days, features), with
            rows up to the last forecast day. See :func:`calendar_features`.
        series_features: What is fixed about each series, shape (items, features).
        prices: Daily prices, shape of ``demand``. Rows from ``test_start`` on are never read.
        params: Hyperparameters that replace the starting values of
            ``invopt.forecast.ml.default_params``.
        train_days: Days of training origins, the latest available.
        max_rows: Most training rows. Beyond it a random subset of series is drawn per origin.
        min_rows: With fewer training rows the forecast is :func:`weekday_mean_daily`.
        seed: Random seed of the model and of the draw of rows.
        n_jobs: Threads. None leaves the choice to the library.

    Returns:
        Point forecasts, shape (horizon, items).
    """
    out = _forecast(
        demand,
        test_start,
        horizon,
        None,
        day_features,
        series_features,
        prices,
        params,
        train_days,
        max_rows,
        min_rows,
        seed,
        n_jobs,
    )
    return weekday_mean_daily(demand, test_start, horizon) if out is None else out


def lgbm_quantile_daily(
    demand: np.ndarray,
    test_start: int,
    horizon: int,
    taus: Sequence[float],
    day_features: np.ndarray | None = None,
    series_features: np.ndarray | None = None,
    prices: np.ndarray | None = None,
    params: Mapping | None = None,
    train_days: int = 728,
    max_rows: int = 1_000_000,
    min_rows: int = 200,
    seed: int = 0,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Quantile forecasts of the next ``horizon`` days from LightGBM with the pinball loss.

    One model is fitted per level of ``taus``. Other arguments as in :func:`lgbm_daily`.
    With fewer than ``min_rows`` training rows the forecast is :func:`weekday_quantile_daily`.

    Returns:
        Quantile forecasts, shape (len(taus), horizon, items).
    """
    levels = np.asarray(taus, dtype=float)
    if levels.ndim != 1 or levels.size == 0 or np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("taus must be a list of levels strictly between 0 and 1.")
    out = _forecast(
        demand,
        test_start,
        horizon,
        levels,
        day_features,
        series_features,
        prices,
        params,
        train_days,
        max_rows,
        min_rows,
        seed,
        n_jobs,
    )
    return weekday_quantile_daily(demand, test_start, horizon, taus) if out is None else out
