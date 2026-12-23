"""Machine learning forecasters of demand over the protection interval.

Seven model families, all trained on the same features (``invopt.forecast.features``) with
one row per item and day, pooled over items:

* ``"ridge"`` and ``"lasso"``: linear regression with an L2 or an L1 penalty. The features
  enter as they are, scaled to unit variance, so the forecast is a weighted sum of recent
  levels and lags plus calendar terms;
* ``"glm"``: a Poisson regression with a log link and an L2 penalty, on the logs of the
  count features, so the effects multiply;
* ``"random_forest"``: a random forest;
* ``"mlp"``: a small feed-forward neural network;
* ``"lightgbm"`` and ``"xgboost"``: gradient-boosted trees.

A model reaches the quantiles by one of two routes.

* ``"negbin"``: the model forecasts the mean of the window total. The quantiles are those
  of a negative binomial with that mean and a variance-to-mean ratio estimated per item
  from the model's own recent errors, exactly as for the classical baselines. So that
  those errors are out of sample, the model is fitted without the last ``error_window``
  days before the test period.
* ``"quantile"``: the model is trained with the pinball loss, once per quantile level
  (LightGBM) or for all levels together (XGBoost). Only the boosted trees offer this.
  XGBoost moves each forecast by at most the learning rate per tree, and from above by
  only ``1 - tau`` of that. Left to start at the quantile of all items together it is
  still far too high for most items after hundreds of trees, so here it starts at zero
  and its default learning rate is higher than for the other boosted models.

A model is fitted once per call, on windows that end before ``test_start``, and then
forecasts every test day from the features of that day. Cells of items that have not sold
yet are neither trained on nor forecast: their quantiles are zero.

With ``fit_once`` a forecaster of the ``"negbin"`` route keeps the model of its first call.
That is for the closed loop (``invopt.policy.closed_loop``), which calls a forecaster once
a day on a record that grows by a day: a fit per day would refit the model on the days it
is scored on, and would take a quarter of a minute each time. A later call fits nothing.
It forecasts the days whose rows are new or have changed since the call before, from their
own features, and keeps the means of the days before them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from invopt.forecast.base import Forecaster, History
from invopt.forecast.classical import classical, quantiles_from_mean
from invopt.forecast.features import FeatureTable, build_features

MODELS = ("ridge", "lasso", "glm", "random_forest", "mlp", "lightgbm", "xgboost")
ROUTES = ("negbin", "quantile")
QUANTILE_MODELS = ("lightgbm", "xgboost")

# Starting values. ``invopt tune`` searches around them, see ``invopt.tune``.
DEFAULT_PARAMS: dict[str, dict] = {
    "ridge": {"alpha": 1.0},
    "lasso": {"alpha": 0.01},
    "glm": {"alpha": 1e-3},
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_leaf": 20,
        "max_features": 0.5,
        "max_samples": 0.2,
    },
    "mlp": {
        "hidden": [64, 32],
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
        "batch_size": 1024,
        "max_iter": 40,
    },
    "lightgbm": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    "xgboost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 7,
        "min_child_weight": 20.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
}
# The mean of the boosted trees is fitted with a Tweedie loss, which suits counts with
# many zeros. A power of 1 is a Poisson, 2 a gamma.
TWEEDIE_POWER = 1.2
# Where a route needs another starting value, see the module docstring.
ROUTE_DEFAULTS: dict[tuple[str, str], dict] = {("xgboost", "quantile"): {"learning_rate": 0.2}}

Predictor = Callable[[np.ndarray], np.ndarray]


def default_params(model: str, route: str) -> dict:
    """The starting hyperparameters of ``model`` on ``route``."""
    _check(model, route)
    params = {**DEFAULT_PARAMS[model], **ROUTE_DEFAULTS.get((model, route), {})}
    if route == "negbin" and model in QUANTILE_MODELS:
        params["tweedie_variance_power"] = TWEEDIE_POWER
    return params


def _check(model: str, route: str) -> None:
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}.")
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}.")
    if route == "quantile" and model not in QUANTILE_MODELS:
        raise ValueError(f"Only {QUANTILE_MODELS} can be trained on the pinball loss here.")


def _need(package: str):
    """Import a modelling library, with a hint on how to install it."""
    try:
        return __import__(package)
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"{package} is needed for this forecaster. Install it with: pip install -e '.[ml]'"
        ) from error


def _scaler(
    x: np.ndarray, is_count: np.ndarray, take_logs: bool = True
) -> Callable[[np.ndarray], np.ndarray]:
    """Every feature to mean 0 and variance 1, after taking logs of the count features."""

    def logs(values: np.ndarray) -> np.ndarray:
        out = np.array(values, dtype=np.float64)
        if take_logs:
            out[:, is_count] = np.log1p(np.clip(out[:, is_count], 0.0, None))
        return out

    logged = logs(x)
    center = logged.mean(axis=0)
    spread = logged.std(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    return lambda values: (logs(values) - center) / spread


def fit_mean(
    model: str,
    params: Mapping,
    x: np.ndarray,
    y: np.ndarray,
    is_count: np.ndarray,
    seed: int = 0,
    n_jobs: int | None = None,
) -> Predictor:
    """Fit ``model`` to the mean of ``y`` and return a function from features to that mean."""
    params = dict(params)
    if model in ("ridge", "lasso"):
        _need("sklearn")
        from sklearn.linear_model import Lasso, Ridge

        scale = _scaler(x, is_count, take_logs=False)
        if model == "ridge":
            linear = Ridge(alpha=float(params["alpha"]), random_state=seed)
        else:
            linear = Lasso(alpha=float(params["alpha"]), max_iter=5000, random_state=seed)
        linear.fit(scale(x), y)
        return lambda values: np.clip(linear.predict(scale(values)), 0.0, None)
    if model == "glm":
        _need("sklearn")
        from sklearn.linear_model import PoissonRegressor

        scale = _scaler(x, is_count)
        fitted = PoissonRegressor(
            alpha=float(params["alpha"]), solver="newton-cholesky", max_iter=200
        ).fit(scale(x), y)
        return lambda values: fitted.predict(scale(values))
    if model == "mlp":
        _need("sklearn")
        from sklearn.neural_network import MLPRegressor

        scale = _scaler(x, is_count)
        unit = float(y.std()) or 1.0
        fitted = MLPRegressor(
            hidden_layer_sizes=tuple(int(size) for size in params["hidden"]),
            alpha=float(params["alpha"]),
            learning_rate_init=float(params["learning_rate_init"]),
            batch_size=min(int(params["batch_size"]), max(len(y) // 2, 1)),
            max_iter=int(params["max_iter"]),
            early_stopping=len(y) >= 100,
            n_iter_no_change=5,
            random_state=seed,
        ).fit(scale(x), y / unit)
        return lambda values: np.clip(fitted.predict(scale(values)) * unit, 0.0, None)
    if model == "random_forest":
        _need("sklearn")
        from sklearn.ensemble import RandomForestRegressor

        fitted = RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=min(int(params["min_samples_leaf"]), max(len(y) // 20, 1)),
            max_features=float(params["max_features"]),
            max_samples=float(params["max_samples"]),
            n_jobs=-1 if n_jobs is None else n_jobs,
            random_state=seed,
        ).fit(x, y)
        return fitted.predict
    if model == "lightgbm":
        fitted = _lightgbm(params, seed, n_jobs, objective="tweedie").fit(x, y)
        return fitted.predict
    if model == "xgboost":
        fitted = _xgboost(params, seed, n_jobs, objective="reg:tweedie").fit(x, y)
        return fitted.predict
    raise ValueError(f"model must be one of {MODELS}.")


def fit_quantiles(
    model: str,
    params: Mapping,
    x: np.ndarray,
    y: np.ndarray,
    taus: Sequence[float],
    seed: int = 0,
    n_jobs: int | None = None,
) -> Predictor:
    """Fit ``model`` with the pinball loss. The result maps features to shape (taus, rows)."""
    params = dict(params)
    levels = [float(tau) for tau in taus]
    if model == "lightgbm":
        fitted = [
            _lightgbm(params, seed, n_jobs, objective="quantile", alpha=tau).fit(x, y)
            for tau in levels
        ]
        return lambda values: np.stack([one.predict(values) for one in fitted])
    if model == "xgboost":
        one = _xgboost(
            params, seed, n_jobs, objective="reg:quantileerror", quantile_alpha=np.array(levels)
        ).fit(x, y)
        return lambda values: one.predict(values).reshape(len(values), len(levels)).T
    raise ValueError(f"Only {QUANTILE_MODELS} can be trained on the pinball loss here.")


def _lightgbm(params: dict, seed: int, n_jobs: int | None, **objective):
    lightgbm = _need("lightgbm")
    if objective["objective"] == "tweedie":
        objective["tweedie_variance_power"] = float(
            params.get("tweedie_variance_power", TWEEDIE_POWER)
        )
    return lightgbm.LGBMRegressor(
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        num_leaves=int(params["num_leaves"]),
        min_child_samples=int(params["min_child_samples"]),
        subsample=float(params["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(params["colsample_bytree"]),
        reg_lambda=float(params["reg_lambda"]),
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=n_jobs,
        verbose=-1,
        **objective,
    )


def _xgboost(params: dict, seed: int, n_jobs: int | None, **objective):
    xgboost = _need("xgboost")
    if objective["objective"] == "reg:tweedie":
        objective["tweedie_variance_power"] = float(
            params.get("tweedie_variance_power", TWEEDIE_POWER)
        )
    if objective["objective"] == "reg:quantileerror":
        objective["base_score"] = 0.0  # start from zero, see the module docstring
    return xgboost.XGBRegressor(
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_child_weight=float(params["min_child_weight"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        reg_lambda=float(params["reg_lambda"]),
        tree_method="hist",
        random_state=seed,
        n_jobs=n_jobs,
        **objective,
    )


def lightgbm_text(predictor: Predictor) -> str:
    """The LightGBM model behind a predictor of :func:`fit_mean`, in LightGBM's text format."""
    booster = getattr(getattr(predictor, "__self__", None), "booster_", None)
    if booster is None:
        raise ValueError("The predictor is not a fitted LightGBM model.")
    return booster.model_to_string()


def lightgbm_from_text(text: str) -> Predictor:
    """A predictor from what :func:`lightgbm_text` gave: the same model, with no fit."""
    return _need("lightgbm").Booster(model_str=text).predict


def fit_window(
    test_start: int,
    horizon: int,
    train_days: int = 728,
    error_window: int = 91,
    route: str = "negbin",
) -> tuple[int, int, int]:
    """Where a fit for ``test_start`` stops, and the first and one past the last day it trains on.

    The model may use windows that end before the first number. On the ``"negbin"`` route
    that is ``error_window`` days and a window before ``test_start``, so that the errors
    behind the spread are out of sample.
    """
    held_back = min(error_window, test_start // 2) + horizon - 1 if route == "negbin" else 0
    fit_stop = test_start - held_back
    last = fit_stop - horizon + 1  # one past the last day whose window ends in time
    return fit_stop, max(last - train_days, 0), last


def _training_rows(table: FeatureTable, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Features and targets of the usable cells on days ``start`` to ``stop - 1``."""
    rows = table.rows(start, stop)
    keep = table.usable[rows] & np.isfinite(table.target[rows])
    return table.values[rows][keep], table.target[rows][keep]


def _predict(predictor: Predictor, table: FeatureTable, start: int, stop: int) -> np.ndarray:
    """Run ``predictor`` on days ``start`` to ``stop - 1``. Shape (..., days, items)."""
    block = table.values[table.rows(start, stop)]
    flat = predictor(block.reshape(-1, block.shape[-1]))
    return np.asarray(flat, dtype=float).reshape(*flat.shape[:-1], *block.shape[:2])


def _mean_rows(predictor: Predictor, table: FeatureTable, start: int, stop: int) -> np.ndarray:
    """The forecast mean of days ``start`` to ``stop - 1``, NaN where an item has not sold yet."""
    predicted = np.clip(_predict(predictor, table, start, stop), 0.0, None)
    return np.where(table.usable[table.rows(start, stop)], predicted, np.nan)


def _first_change(old: np.ndarray | None, new: np.ndarray | None) -> int:
    """The first row in which two arrays differ, or the number of rows they share."""
    if old is None or new is None:
        return 0 if (old is None) != (new is None) else np.iinfo(np.int64).max
    rows = min(len(old), len(new))
    same = (old[:rows] == new[:rows]) | (np.isnan(old[:rows]) & np.isnan(new[:rows]))
    changed = np.flatnonzero(~same.all(axis=1))
    return int(changed[0]) if changed.size else rows


@dataclass
class _Kept:
    """What a forecaster that is fitted once keeps between two calls.

    Attributes:
        test_start: The ``test_start`` of the call that fitted the model.
        horizon: Days in a window.
        predictor: The fitted model. None when there was too little history for a fit:
            the fallback stands in then, at every later call too.
        demand: The demand rows the means were made from.
        prices: The price rows the means were made from, or None.
        calendar: The calendar the features were built with.
        mean: The forecast mean of every day of ``demand``, NaN before the first day the
            model forecasts. The mean of a day reads rows before that day only.
    """

    test_start: int
    horizon: int
    predictor: Predictor | None
    demand: np.ndarray
    prices: np.ndarray | None
    calendar: object
    mean: np.ndarray

    def unchanged_rows(self, history: History, test_start: int, horizon: int) -> int:
        """How many leading rows of ``history`` are those the means were made from.

        Zero when the model itself does not stand for this call: another window, other
        items, another calendar, an earlier ``test_start``, or a change in a row before
        the ``test_start`` of the fit.
        """
        demand = np.asarray(history.demand, dtype=float)
        if (
            horizon != self.horizon
            or test_start < self.test_start
            or demand.shape[1] != self.demand.shape[1]
            or history.calendar is not self.calendar
        ):
            return 0
        prices = None if history.prices is None else np.asarray(history.prices, dtype=float)
        rows = min(_first_change(self.demand, demand), _first_change(self.prices, prices))
        return rows if rows >= self.test_start else 0


def ml_forecaster(
    model: str = "lightgbm",
    route: str = "quantile",
    params: Mapping | None = None,
    train_days: int = 728,
    error_window: int = 91,
    min_rows: int = 200,
    seed: int = 0,
    n_jobs: int | None = None,
    fit_once: bool = False,
) -> Forecaster:
    """Build a machine learning forecaster.

    Args:
        model: One of ``MODELS``.
        route: One of ``ROUTES``: how the quantiles are reached, see the module docstring.
        params: Hyperparameters that replace the entries of :func:`default_params`.
        train_days: Days of windows the model is fitted on, the latest available.
        error_window: ``"negbin"`` only: how many of the model's latest known errors the
            variance-to-mean ratio is estimated from. The same number of days before the
            test period is kept out of the fit.
        min_rows: With fewer training rows than this the forecast falls back to the
            28-day moving average with a negative binomial.
        seed: Random seed of the model.
        n_jobs: Threads. None leaves the choice to the library.
        fit_once: ``"negbin"`` only. Keep the model of the first call, see the module
            docstring. The first call gives what the forecaster without it gives. The
            model is fitted again only when a row before the ``test_start`` of its fit
            has changed, or ``test_start`` lies before it.

    Returns:
        A forecaster with the interface of ``invopt.forecast.base``. With ``fit_once`` it
        has two attributes, for ``invopt.serving``: ``kept``, the list that holds the fit
        of the first call once there is one, and ``restore``, which puts a model fitted
        elsewhere in its place.
    """
    _check(model, route)
    if fit_once and route != "negbin":
        raise ValueError('fit_once needs the "negbin" route: the model is kept as a mean.')
    if train_days < 1 or error_window < 2 or min_rows < 1:
        raise ValueError("train_days and min_rows must be positive, error_window at least 2.")
    settings = default_params(model, route)
    unknown = set(params or {}) - set(settings)
    if unknown:
        raise ValueError(f"Unknown hyperparameters for {model}: {sorted(unknown)}.")
    settings.update(params or {})
    fallback = classical("moving_average", "negbin", error_window=error_window)
    kept: list[_Kept] = []  # the fit of the first call, with `fit_once`

    def window(test_start: int, horizon: int) -> tuple[int, int, int]:
        """Where the fit stops, and the first and one past the last day it trains on."""
        return fit_window(test_start, horizon, train_days, error_window, route)

    def fitted(history: History, test_start: int, horizon: int) -> _Kept:
        """Fit the model as a call without ``fit_once`` does, and forecast every day."""
        n_days, n_items = history.demand.shape
        fit_stop, first, last = window(test_start, horizon)
        predictor = None
        mean = np.full((n_days, n_items), np.nan)
        if last > first:
            table = build_features(history, horizon, first_row=first)
            x, y = _training_rows(table, first, last)
            if len(y) >= min_rows:
                predictor = fit_mean(model, settings, x, y, table.is_count, seed, n_jobs)
                mean[fit_stop:] = _mean_rows(predictor, table, fit_stop, n_days)
        return _Kept(
            test_start=test_start,
            horizon=horizon,
            predictor=predictor,
            demand=np.array(history.demand, dtype=float),
            prices=None if history.prices is None else np.array(history.prices, dtype=float),
            calendar=history.calendar,
            mean=mean,
        )

    def from_one_fit(
        history: History, test_start: int, horizon: int, levels: np.ndarray
    ) -> np.ndarray:
        """The quantiles from the kept model; only days with new rows are forecast anew."""
        n_days = history.n_days
        state = kept[0] if kept else None
        valid = 0 if state is None else state.unchanged_rows(history, test_start, horizon)
        if state is None or valid == 0:
            state = fitted(history, test_start, horizon)
            kept[:] = [state]
        elif state.predictor is not None:
            # The mean of a day reads rows before it, so it stands up to the first row
            # that changed, that row included.
            known = min(valid + 1, len(state.mean))
            if known < n_days:
                table = build_features(history, horizon, first_row=known)
                fresh = _mean_rows(state.predictor, table, known, n_days)
                state.mean = np.concatenate([state.mean[:known], fresh])
                state.demand = np.array(history.demand, dtype=float)
                if history.prices is not None:
                    state.prices = np.array(history.prices, dtype=float)
        if state.predictor is None:
            return fallback(history, test_start, horizon, levels)
        return quantiles_from_mean(
            history.demand, state.mean[:n_days], test_start, horizon, levels, "negbin", error_window
        )

    def forecast(
        history: History, test_start: int, horizon: int, taus: Sequence[float]
    ) -> np.ndarray:
        levels = np.asarray(taus, dtype=float)
        if levels.ndim != 1 or np.any((levels <= 0) | (levels >= 1)):
            raise ValueError("taus must lie strictly between 0 and 1.")
        n_days, n_items = history.demand.shape
        if not horizon <= test_start <= n_days:
            raise ValueError("test_start must leave at least `horizon` days of history.")
        if fit_once:
            return from_one_fit(history, test_start, horizon, levels)
        fit_stop, first, last = window(test_start, horizon)
        if last <= first:
            return fallback(history, test_start, horizon, taus)
        table = build_features(history, horizon, first_row=first)
        x, y = _training_rows(table, first, last)
        if len(y) < min_rows:
            return fallback(history, test_start, horizon, taus)

        if route == "quantile":
            predictor = fit_quantiles(model, settings, x, y, levels, seed, n_jobs)
            raw = _predict(predictor, table, test_start, n_days)
            order = np.argsort(levels)
            quantiles = np.empty_like(raw)
            quantiles[order] = np.sort(raw, axis=0)  # a higher level never gets a lower quantile
            usable = table.usable[table.rows(test_start, n_days)]
            return np.where(usable[None], np.clip(quantiles, 0.0, None), 0.0)

        predictor = fit_mean(model, settings, x, y, table.is_count, seed, n_jobs)
        mean = np.full((n_days, n_items), np.nan)
        mean[fit_stop:] = _mean_rows(predictor, table, fit_stop, n_days)
        return quantiles_from_mean(
            history.demand, mean, test_start, horizon, levels, "negbin", error_window
        )

    def restore(predictor: Predictor, history: History, test_start: int, horizon: int) -> None:
        """Take a model fitted elsewhere as the fit of a first call at ``test_start``.

        ``predictor`` has to be the model such a call would have fitted, for example one
        read from file (:func:`lightgbm_from_text`). The rows of ``history`` before
        ``test_start`` are taken as those it was fitted on, and no mean is kept: the
        next call forecasts every day from where the fit stopped, and fits nothing.
        """
        fit_stop = window(test_start, horizon)[0]
        prices = history.prices
        kept[:] = [
            _Kept(
                test_start=test_start,
                horizon=horizon,
                predictor=predictor,
                demand=np.array(history.demand[:test_start], dtype=float),
                prices=None if prices is None else np.array(prices[:test_start], dtype=float),
                calendar=history.calendar,
                mean=np.full((fit_stop, history.demand.shape[1]), np.nan),
            )
        ]

    if fit_once:
        # For ``invopt.serving``, which writes the kept model to file and reads it back.
        forecast.kept = kept
        forecast.restore = restore
    return forecast
