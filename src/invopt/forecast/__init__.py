"""Forecasts of demand over the protection interval.

``build_forecaster`` turns a method name and the ``forecast`` section of the config into
a function with the interface described in ``invopt.forecast.base``. A new method is
added to ``FACTORIES`` once it has a leakage test.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping

from invopt.forecast.base import (
    Forecaster,
    History,
    assert_no_lookahead,
    checked_forecast,
    memoized,
)
from invopt.forecast.baselines import empirical_quantile
from invopt.forecast.classical import classical
from invopt.forecast.conformal import VARIANTS, conformal
from invopt.forecast.ml import ml_forecaster


def _classical(
    level: str, rule: str, weekday_index: bool = False
) -> Callable[[Mapping], Forecaster]:
    """A factory that reads the settings shared by the classical baselines from the config."""

    def build(cfg: Mapping) -> Forecaster:
        return classical(
            level,
            rule,
            weekday_index=weekday_index,
            ma_window=int(cfg.get("ma_window_days", 28)),
            error_window=int(cfg.get("error_window_days", 91)),
            alpha=float(cfg.get("smoothing_alpha", 0.1)),
            beta=float(cfg.get("smoothing_beta", 0.1)),
            weekday_weeks=int(cfg.get("weekday_index_weeks", 52)),
        )

    return build


# Machine learning methods: name -> (model, route), see ``invopt.forecast.ml``.
ML_METHODS: dict[str, tuple[str, str]] = {
    "ridge_negbin": ("ridge", "negbin"),
    "lasso_negbin": ("lasso", "negbin"),
    "glm_negbin": ("glm", "negbin"),
    "rf_negbin": ("random_forest", "negbin"),
    "mlp_negbin": ("mlp", "negbin"),
    "lgbm_negbin": ("lightgbm", "negbin"),
    "xgb_negbin": ("xgboost", "negbin"),
    "lgbm_quantile": ("lightgbm", "quantile"),
    "xgb_quantile": ("xgboost", "quantile"),
}
# Those that can keep one fit over many calls: see ``build_fitted_once``.
ML_FITTED_ONCE = tuple(name for name, (_, route) in ML_METHODS.items() if route == "negbin")


def _ml_settings(name: str, cfg: Mapping) -> dict:
    """The settings of a machine learning method. Tuned ones come in as ``ml_params``."""
    return {
        "params": (cfg.get("ml_params") or {}).get(name),
        "train_days": int(cfg.get("ml_train_days", 728)),
        "error_window": int(cfg.get("error_window_days", 91)),
        "seed": int(cfg.get("ml_seed", 0)),
        "n_jobs": cfg.get("ml_threads"),
    }


def _ml(name: str) -> Callable[[Mapping], Forecaster]:
    """A factory for a machine learning method. Tuned settings come in as ``ml_params``."""
    model, route = ML_METHODS[name]

    def build(cfg: Mapping) -> Forecaster:
        settings = _ml_settings(name, cfg)
        # A fit is costly, and a conformal method asks for the forecasts of its base again.
        key = (name, json.dumps(settings, sort_keys=True, default=str))
        return memoized(ml_forecaster(model, route, **settings), key)

    return build


def _conformal(name: str) -> Callable[[Mapping], Forecaster]:
    """A factory for a conformal method: a base method of ``FACTORIES`` and a variant."""
    base, variant = CONFORMAL_METHODS[name]

    def build(cfg: Mapping) -> Forecaster:
        return conformal(
            FACTORIES[base](cfg),
            variant,
            window=int(cfg.get("conformal_window_days", 91)),
            gamma=float(cfg.get("conformal_gamma", 0.005)),
        )

    return build


# Name -> factory taking the ``forecast`` section of the config. The classical names read
# as level method, then quantile rule; see ``invopt.forecast.classical``.
FACTORIES: dict[str, Callable[[Mapping], Forecaster]] = {
    "empirical_quantile": lambda cfg: empirical_quantile(window=int(cfg.get("window_days", 56))),
    "seasonal_naive": _classical("seasonal_naive", "residual"),
    "ma_normal": _classical("moving_average", "normal"),
    "ma_normal_rmse": _classical("moving_average", "normal_rmse"),
    "ma_poisson": _classical("moving_average", "poisson"),
    "ma_negbin": _classical("moving_average", "negbin"),
    "ma_negbin_weekday": _classical("moving_average", "negbin", weekday_index=True),
    "croston_negbin": _classical("croston", "negbin"),
    "tsb_negbin": _classical("tsb", "negbin"),
    **{name: _ml(name) for name in ML_METHODS},
}
# Conformal methods: name -> (base method, variant), see ``invopt.forecast.conformal``.
# Every method of ``FACTORIES`` can be calibrated, for example ``tsb_negbin_conformal_item``.
# They are kept apart from ``FACTORIES``, which lists the methods that forecast by themselves.
CONFORMAL_METHODS: dict[str, tuple[str, str]] = {
    f"{base}_conformal_{variant}": (base, variant) for base in FACTORIES for variant in VARIANTS
}


def _days_of_cover(cfg: Mapping) -> Forecaster:
    # Imported here: ``invopt.policy.rules`` builds on the classical forecasts of this package.
    from invopt.policy.rules import DEFAULT_COVER_FACTORS, days_of_cover

    return days_of_cover(
        cfg.get("cover_factors", DEFAULT_COVER_FACTORS), window=int(cfg.get("ma_window_days", 28))
    )


# Ordering rules that need no demand distribution: name -> factory, see ``invopt.policy.rules``.
# They run through the backtest like a forecaster, with one setting of the rule per service
# level, and are scored as decisions only. They are not in ``FACTORIES``.
RULE_METHODS: dict[str, Callable[[Mapping], Forecaster]] = {"ma_cover": _days_of_cover}


def build_forecaster(name: str, forecast_cfg: Mapping | None = None) -> Forecaster:
    """Build the forecaster called ``name`` from the ``forecast`` section of the config.

    ``name`` is a method of ``FACTORIES``, one of ``CONFORMAL_METHODS`` (a method of
    ``FACTORIES`` followed by ``_conformal_`` and a variant), or one of ``RULE_METHODS``.
    """
    if name in CONFORMAL_METHODS:
        return _conformal(name)(forecast_cfg or {})
    if name in RULE_METHODS:
        return RULE_METHODS[name](forecast_cfg or {})
    if name not in FACTORIES:
        raise ValueError(
            f"Unknown forecaster {name!r}. Known: {sorted(FACTORIES)}, and each of them"
            f" followed by _conformal_ and one of {VARIANTS}."
        )
    return FACTORIES[name](forecast_cfg or {})


def build_fitted_once(name: str, forecast_cfg: Mapping | None = None) -> Forecaster:
    """The machine learning method ``name`` as a forecaster that keeps its first fit.

    For the closed loop, which calls a forecaster once a day: see ``fit_once`` of
    ``invopt.forecast.ml.ml_forecaster``. Only a method that forecasts the mean
    (``ML_FITTED_ONCE``) can be built so. Every call of this function gives a forecaster
    with no fit yet.
    """
    if name not in ML_FITTED_ONCE:
        raise ValueError(
            f"{name!r} cannot be fitted once. Methods that can: {list(ML_FITTED_ONCE)}."
        )
    model, route = ML_METHODS[name]
    return ml_forecaster(model, route, **_ml_settings(name, forecast_cfg or {}), fit_once=True)


__all__ = [
    "CONFORMAL_METHODS",
    "FACTORIES",
    "ML_FITTED_ONCE",
    "ML_METHODS",
    "RULE_METHODS",
    "Forecaster",
    "History",
    "assert_no_lookahead",
    "build_fitted_once",
    "build_forecaster",
    "checked_forecast",
    "memoized",
]
