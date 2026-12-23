"""Hyperparameter search for the machine learning forecasters.

The data is split by time into three parts:

* **train**: every day before the first validation fold;
* **validation**: from the first validation fold to the start of the hold-out period;
* **test**: the hold-out period, the last days of the data.

A candidate setting is fitted on the train part and forecasts every validation day from
that one fit, through the same harness as every other forecaster (``invopt.backtest``).
The setting with the lowest pinball loss, averaged over the quantile levels, is kept.
The test part is never read here. It is scored afterwards with ``invopt backtest --holdout``,
with each model fitted again on the days before it.

The search is random (Bergstra and Bengio, 2012), from a fixed seed, and the first
candidate is always the default setting, so tuning cannot do worse than not tuning on the
validation part.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from invopt.backtest import Fold, backtest, make_folds
from invopt.data import M5Subset
from invopt.forecast import ML_METHODS
from invopt.forecast.base import Forecaster
from invopt.forecast.ml import default_params, ml_forecaster

# Each entry is a list of values to choose from, or ("uniform" | "loguniform", low, high).
_TREES = [100, 200, 300, 500]
SEARCH_SPACES: dict[str, dict[str, object]] = {
    "ridge": {"alpha": [1.0, 1e4, 1e5, 1e6, 3e6, 1e7, 1e8]},
    "lasso": {"alpha": [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]},
    "glm": {"alpha": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]},
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, 16, 24],
        "min_samples_leaf": [5, 10, 20, 50, 100],
        "max_features": [0.3, 0.5, 0.7],
        "max_samples": [0.1, 0.2, 0.3],
    },
    "mlp": {
        "hidden": [[32], [64], [64, 32], [128, 64], [128, 64, 32]],
        "alpha": ("loguniform", 1e-6, 1e-2),
        "learning_rate_init": ("loguniform", 3e-4, 1e-2),
        "batch_size": [512, 1024, 2048],
    },
    "lightgbm": {
        "n_estimators": _TREES,
        "learning_rate": ("loguniform", 0.02, 0.2),
        "num_leaves": [15, 31, 63, 127, 255],
        "min_child_samples": [20, 50, 100, 200, 500],
        "subsample": ("uniform", 0.5, 1.0),
        "colsample_bytree": ("uniform", 0.5, 1.0),
        "reg_lambda": ("loguniform", 1e-2, 1e2),
    },
    "xgboost": {
        "n_estimators": _TREES,
        "learning_rate": ("loguniform", 0.02, 0.2),
        "max_depth": [4, 6, 8, 10, 12],
        "min_child_weight": ("loguniform", 1.0, 300.0),
        "subsample": ("uniform", 0.5, 1.0),
        "colsample_bytree": ("uniform", 0.5, 1.0),
        "reg_lambda": ("loguniform", 1e-2, 1e2),
    },
}
TWEEDIE_RANGE = ("uniform", 1.05, 1.6)  # the mean of the boosted trees only
# XGBoost needs larger steps on the pinball loss, see ``invopt.forecast.ml``.
ROUTE_SPACES: dict[tuple[str, str], dict[str, object]] = {
    ("xgboost", "quantile"): {"learning_rate": ("loguniform", 0.05, 0.5)}
}


def search_space(model: str, route: str) -> dict[str, object]:
    """What the search may change for ``model`` on ``route``."""
    space = {**SEARCH_SPACES[model], **ROUTE_SPACES.get((model, route), {})}
    if "tweedie_variance_power" in default_params(model, route):
        space["tweedie_variance_power"] = TWEEDIE_RANGE
    return space


def _draw(spec: object, rng: np.random.Generator) -> object:
    if isinstance(spec, tuple):
        kind, low, high = spec
        if kind == "uniform":
            return round(float(rng.uniform(low, high)), 4)
        if kind == "loguniform":
            return float(f"{np.exp(rng.uniform(np.log(low), np.log(high))):.4g}")
        raise ValueError(f"Unknown distribution {kind!r}.")
    return spec[int(rng.integers(len(spec)))]


def candidates(model: str, route: str, n_trials: int, seed: int = 0) -> list[dict]:
    """The settings to try: the default first, then random draws, none of them twice."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    rng = np.random.default_rng(seed)
    space = search_space(model, route)
    out = [default_params(model, route)]
    seen = {json.dumps(out[0], sort_keys=True)}
    attempts = 0
    while len(out) < n_trials and attempts < 50 * n_trials:
        attempts += 1
        params = {**out[0], **{name: _draw(spec, rng) for name, spec in space.items()}}
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(params)
    return out


def validation_fold(
    n_days: int,
    n_folds: int = 6,
    fold_days: int = 28,
    step_days: int = 56,
    holdout_days: int = 84,
    min_train_days: int = 364,
) -> Fold:
    """The validation part as one fold: from the first validation fold to the hold-out."""
    folds = make_folds(n_days, n_folds, fold_days, step_days, holdout_days, min_train_days)
    return Fold("validation", folds[0].test_start, n_days - holdout_days, n_days - holdout_days)


def _timed(forecaster: Forecaster, seconds: dict, key: str) -> Forecaster:
    def run(history, test_start, horizon, taus):
        begin = time.perf_counter()
        out = forecaster(history, test_start, horizon, taus)
        seconds[key] = time.perf_counter() - begin
        return out

    return run


def tune_method(
    data: M5Subset,
    method: str,
    validation: Fold,
    *,
    n_trials: int,
    seed: int = 0,
    forecaster_settings: Mapping | None = None,
    **backtest_settings,
) -> pd.DataFrame:
    """Score ``n_trials`` settings of one method on the validation part.

    Args:
        data: Demand, prices, calendar and items from ``load_m5``.
        method: A name from ``invopt.forecast.ML_METHODS``.
        validation: From :func:`validation_fold`.
        n_trials: Settings to try, the default included.
        seed: Seed of the random search.
        forecaster_settings: Passed to ``ml_forecaster``: ``train_days``, ``error_window``,
            ``seed``, ``n_jobs``.
        **backtest_settings: Passed to ``invopt.backtest.backtest``: lead time, quantile
            levels, costs, warm-up.

    Returns:
        One row per setting, best first, with the hyperparameters as JSON in ``params``,
        the pinball loss per level and its mean, coverage per level, the lowest total
        cost over the service levels, and the seconds one fit and forecast took.
    """
    if method not in ML_METHODS:
        raise ValueError(f"{method!r} is not a machine learning method: {sorted(ML_METHODS)}.")
    model, route = ML_METHODS[method]
    trials = candidates(model, route, n_trials, seed)
    seconds: dict[str, float] = {}
    forecasters = {
        f"{method}#{k}": _timed(
            ml_forecaster(model, route, params, **dict(forecaster_settings or {})),
            seconds,
            f"{method}#{k}",
        )
        for k, params in enumerate(trials)
    }
    result = backtest(data, forecasters, [validation], **backtest_settings)
    forecast = result.forecast[result.forecast["segment"] == "all"]
    decision = result.decision[result.decision["segment"] == "all"]
    rows = []
    for k, params in enumerate(trials):
        key = f"{method}#{k}"
        scores = forecast[forecast["method"] == key].set_index("tau")
        costs = decision[decision["method"] == key].set_index("service_level")["total_cost"]
        row = {
            "method": method,
            "trial": k,
            "mean_pinball": float(scores["pinball_loss"].mean()),
            "lowest_cost": float(costs.min()),
            "service_level_of_lowest_cost": float(costs.idxmin()),
            "seconds": round(seconds[key], 1),
            "params": json.dumps(params, sort_keys=True),
        }
        for tau, score in scores.iterrows():
            row[f"pinball_{tau:g}"] = float(score["pinball_loss"])
            row[f"coverage_{tau:g}"] = float(score["coverage"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_pinball", kind="stable").reset_index(drop=True)


def tune(
    data: M5Subset,
    methods: Sequence[str],
    validation: Fold,
    *,
    n_trials: int,
    seed: int = 0,
    forecaster_settings: Mapping | None = None,
    on_method: Callable[[pd.DataFrame], None] | None = None,
    **backtest_settings,
) -> pd.DataFrame:
    """Run :func:`tune_method` for every method and stack the tables.

    ``on_method`` is called with the table so far after each method, so that a long
    search can save what it has.
    """
    tables: list[pd.DataFrame] = []
    for method in methods:
        tables.append(
            tune_method(
                data,
                method,
                validation,
                n_trials=n_trials,
                seed=seed,
                forecaster_settings=forecaster_settings,
                **backtest_settings,
            )
        )
        if on_method is not None:
            on_method(pd.concat(tables, ignore_index=True))
    return pd.concat(tables, ignore_index=True)


def best_params(trials: pd.DataFrame) -> dict[str, dict]:
    """The setting with the lowest mean pinball loss for each method in a tuning table."""
    best = trials.loc[trials.groupby("method", sort=False)["mean_pinball"].idxmin()]
    return {row["method"]: json.loads(row["params"]) for _, row in best.iterrows()}
