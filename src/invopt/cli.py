"""Command line entry point.

invopt download    # fetch M5 from Kaggle into data/raw
invopt synthetic   # write a small synthetic dataset in the M5 layout into data/synthetic;
                   # `--synthetic` on another command reads it and writes to reports/synthetic
invopt run         # baseline forecast -> ordering policy -> simulation -> metrics
invopt backtest    # every forecaster on the rolling-origin validation folds
invopt tune        # hyperparameter search for the machine learning forecasters
invopt compare     # model comparison table and figure from the backtest results
invopt frontier    # cost against service: frontier, cost ratios, demand patterns, scenarios,
                   # and the service level against two rules that name one
invopt constrained # ordering under a limit the items share: three rules at several limits
invopt stores      # other stores with every procedure frozen (`--store NAME` on backtest
                   # and constrained), set next to the first store
invopt censored    # the backtest as a closed loop: each forecaster sees only what its own
                   # orders let the store sell; `--ml` adds LightGBM, fitted once
invopt m5          # side evaluation: 28-day daily baselines scored the M5 way;
                   # `--ml` adds the daily LightGBM
invopt agent       # the advisor: `--item ID` for the rule with no model, `--ask TEXT` for
                   # the agent on the Claude API, `--replay FILE` for a saved session
invopt app         # the same in a browser page
invopt train       # fit one model on the days before a cutoff and keep it as a bundle
invopt predict     # the forecast of one day from a bundle, with no fit
invopt replenish   # the orders of one day under a shared limit, from a bundle
invopt monitor     # input files, demand, forecasts and a replay of the latest days
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from invopt import (
    censored,
    compare,
    constrained,
    data,
    evaluate,
    frontier,
    m5_score,
    serving,
    stores,
    tune,
)
from invopt.backtest import (
    PATTERNS,
    POOLED,
    BacktestResult,
    CellSums,
    Fold,
    backtest,
    holdout_fold,
    load_cells,
    make_folds,
    save_cells,
    unit_price,
)
from invopt.eda.hierarchy import aggregate_level
from invopt.eda.series_profile import demand_classes
from invopt.forecast import (
    CONFORMAL_METHODS,
    ML_METHODS,
    RULE_METHODS,
    History,
    build_forecaster,
)
from invopt.forecast.baselines import empirical_quantile_forecast
from invopt.forecast.censored import ARMS as CENSORED_ARMS
from invopt.forecast.censored import IN_PLACE as CENSORED_ML_ARMS
from invopt.forecast.daily import (
    seasonal_naive_daily,
    weekday_mean_daily,
    weekday_quantile_daily,
)
from invopt.forecast.daily_ml import calendar_features, lgbm_daily, lgbm_quantile_daily
from invopt.policy.allocate import levels_at
from invopt.policy.base_stock import (
    levels_from_quantiles,
    oracle_order_up_to,
    protection_interval,
)
from invopt.policy.scenarios import weekday_ranks
from invopt.simulate import simulate

DEFAULT_CONFIG = "configs/default.yaml"


def load_config(path: str | Path) -> dict:
    """Read a config file, and the tuned hyperparameters it points to if they exist."""
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    params_file = Path(config.get("tuning", {}).get("params_file", ""))
    if params_file.is_file():
        with open(params_file, encoding="utf-8") as handle:
            config["forecast"]["ml_params"] = yaml.safe_load(handle) or {}
    return config


def run_baseline(config: dict) -> pd.DataFrame:
    """Run the empirical-quantile baseline and the oracle through the simulator."""
    subset = data.load_m5(
        config["data"]["raw_dir"],
        store_id=config["data"]["store_id"],
        cat_id=config["data"]["cat_id"],
    )
    sim_cfg, cost_cfg, fc_cfg = config["simulation"], config["costs"], config["forecast"]

    demand = subset.demand.to_numpy()
    n_days = demand.shape[0]
    test_days = int(sim_cfg["test_days"])
    lead_time, review_period = int(sim_cfg["lead_time"]), int(sim_cfg["review_period"])
    horizon = protection_interval(lead_time, review_period)
    test_start = n_days - test_days
    if test_start < horizon:
        raise ValueError("Not enough history before the test period.")
    test_demand = demand[test_start:]

    # One price per item: its mean over the test period, falling back to the overall median.
    price = subset.prices.iloc[test_start:].mean(axis=0).to_numpy()
    price = np.where(np.isnan(price), np.nanmedian(price), price)

    actual_totals = evaluate.horizon_totals(test_demand, horizon)
    n_scored = actual_totals.shape[0]
    rows = []

    for tau in fc_cfg["service_levels"]:
        quantiles = empirical_quantile_forecast(
            demand, test_start, horizon, tau, window=int(fc_cfg["window_days"])
        )
        result = simulate(test_demand, levels_from_quantiles(quantiles), lead_time, review_period)
        rows.append(
            {
                "method": "empirical_quantile",
                "service_level": tau,
                "pinball_loss": evaluate.pinball_loss(actual_totals, quantiles[:n_scored], tau),
                "coverage": evaluate.coverage(actual_totals, quantiles[:n_scored]),
                **evaluate.summarize(
                    result, price, cost_cfg["holding_rate_per_day"], cost_cfg["stockout_margin"]
                ),
            }
        )

    oracle = simulate(
        test_demand,
        oracle_order_up_to(test_demand, lead_time, review_period),
        lead_time,
        review_period,
    )
    rows.append(
        {
            "method": "oracle",
            "service_level": np.nan,
            "pinball_loss": np.nan,
            "coverage": np.nan,
            **evaluate.summarize(
                oracle, price, cost_cfg["holding_rate_per_day"], cost_cfg["stockout_margin"]
            ),
        }
    )
    return pd.DataFrame(rows)


def apply_scenario(config: dict, name: str) -> dict:
    """The config of scenario ``name``: other settings of ``simulation``, its own reports folder.

    A scenario of the ``scenarios`` section overrides keys of ``simulation``, such as the
    lead time or the review period. The warm-up becomes the lead time unless the scenario
    sets ``warmup_days``, and results go to ``scenarios/<name>`` under the reports folder.
    """
    scenarios = config.get("scenarios") or {}
    if name not in scenarios:
        raise ValueError(f"Unknown scenario {name!r}. Known: {sorted(scenarios)}.")
    changed = copy.deepcopy(config)
    overrides = dict(scenarios[name] or {})
    warmup = overrides.pop("warmup_days", None)
    unknown = set(overrides) - set(changed["simulation"])
    if unknown:
        raise ValueError(f"Scenario {name!r} sets {sorted(unknown)}, which `simulation` lacks.")
    changed["simulation"].update(overrides)
    changed.setdefault("backtest", {})["warmup_days"] = int(
        changed["simulation"]["lead_time"] if warmup is None else warmup
    )
    changed["output"]["reports_dir"] = str(
        Path(config["output"]["reports_dir"]) / "scenarios" / name
    )
    return changed


SYNTHETIC_DIR = "data/synthetic"


def synthetic_dir(config: dict) -> str:
    """Where `invopt synthetic` writes: ``data.synthetic_dir``, never the folder of M5."""
    return str(config["data"].get("synthetic_dir") or SYNTHETIC_DIR)


def apply_synthetic(config: dict) -> dict:
    """The config of a run on synthetic data: its own data folder and its own reports.

    Data is read from ``data.synthetic_dir`` and results go to ``synthetic`` under the
    reports folder, so a run on synthetic data touches neither the M5 files nor a result
    made from them. Nothing else of the config changes.
    """
    changed = copy.deepcopy(config)
    changed["data"]["raw_dir"] = synthetic_dir(config)
    changed["output"]["reports_dir"] = str(Path(config["output"]["reports_dir"]) / "synthetic")
    return changed


def keep_previous(path: Path, methods: Sequence[str], *others: Path) -> Path | None:
    """Set aside stored totals that a new run is about to replace with fewer methods.

    A run with fewer options (no ``--ml``, say) writes the same file as the full run,
    which may have taken hours. When the file at ``path`` holds a method the new run does
    not, it is renamed to ``<name>.previous.npz`` before the new one is written, and so
    are the ``others`` that belong to it. Returns the new place of ``path``, or None when
    nothing had to be kept.
    """
    if not path.is_file():
        return None
    try:
        dropped = set(load_cells(path).methods) - set(methods)
    except (OSError, ValueError, KeyError):
        return None  # not a file of totals this code wrote: nothing to compare
    if not dropped:
        return None
    for file in (path, *others):
        if file.is_file():
            file.replace(file.with_name(f"{file.stem}.previous{file.suffix}"))
    kept = path.with_name(f"{path.stem}.previous{path.suffix}")
    print(
        f"{path} held {len(dropped)} method(s) this run does not have "
        f"({', '.join(sorted(dropped)[:4])}{', ...' if len(dropped) > 4 else ''}). "
        f"The earlier file is kept as {kept.name}."
    )
    return kept


STORE_OPTIONS = {
    "check": ["TX_1", "WI_1"],
    "methods": ["tsb_negbin"],
    "ml_methods": ["lgbm_negbin"],
}


def apply_store(config: dict, name: str) -> dict:
    """The config of the check on store ``name``: the reduced comparison, its own folder.

    A store of ``stores.check`` is run with every procedure of the config as it is: the
    features, the tuned hyperparameters, the costs, the level rule, the rules that share a
    limit. Only the store changes, and the methods are cut to ``stores.methods`` and
    ``stores.ml_methods``, with no conformal method and no ordering rule. Results go to
    ``stores/<name>`` under the reports folder.
    """
    options = {**STORE_OPTIONS, **(config.get("stores") or {})}
    if name not in options["check"]:
        raise ValueError(f"Unknown store {name!r}. `stores.check` has {list(options['check'])}.")
    changed = copy.deepcopy(config)
    changed["data"]["store_id"] = name
    settings = changed.setdefault("backtest", {})
    settings["methods"] = list(options["methods"])
    settings["ml_methods"] = list(options["ml_methods"])
    settings["conformal_methods"] = []
    settings["rule_methods"] = []
    changed["output"]["reports_dir"] = str(Path(config["output"]["reports_dir"]) / "stores" / name)
    return changed


def backtest_folds(
    config: dict, n_days: int, holdout: bool = False, validation: bool = False
) -> list[Fold]:
    """The validation folds of the config, or its hold-out period as a single fold."""
    settings = config.get("backtest", {})
    holdout_days = int(config["simulation"]["test_days"])
    min_train_days = int(settings.get("min_train_days", 364))
    if holdout and validation:
        raise ValueError("Choose the hold-out or the validation part, not both.")
    if holdout:
        return [holdout_fold(n_days, holdout_days, min_train_days)]
    if validation:
        return [_validation_fold(config, n_days)]
    return make_folds(
        n_days,
        n_folds=int(settings.get("n_folds", 6)),
        fold_days=int(settings.get("fold_days", 28)),
        step_days=int(settings.get("step_days", 56)),
        holdout_days=holdout_days,
        min_train_days=min_train_days,
    )


def run_backtest(
    config: dict,
    holdout: bool = False,
    ml: bool = False,
    validation: bool = False,
    conformal: bool = False,
) -> tuple[BacktestResult, pd.DataFrame]:
    """Run the forecasters of the config through the backtest harness.

    By default on the validation folds, which end where the hold-out period starts. With
    ``holdout`` on the hold-out period itself: use that for final results only. With
    ``validation`` on the whole validation part as one fold, so that a model is fitted once
    on the train part, as in ``invopt tune``. With ``ml`` the machine learning methods of
    the config are added; each is fitted once per fold. With ``conformal`` the conformal
    methods of the config are added, each right after its base method if that is in the
    run, so that the forecasts of the base are computed once. The ordering rules of the
    config (``backtest.rule_methods``) always run; they appear in the decision results only.

    Returns the result and a table with the dates of each fold.
    """
    subset = data.load_m5(
        config["data"]["raw_dir"],
        store_id=config["data"]["store_id"],
        cat_id=config["data"]["cat_id"],
    )
    sim_cfg, cost_cfg, fc_cfg = config["simulation"], config["costs"], config["forecast"]
    settings = config.get("backtest", {})
    folds = backtest_folds(config, subset.demand.shape[0], holdout, validation)
    methods = list(settings.get("methods", ["empirical_quantile"]))
    if ml:
        methods += [name for name in settings.get("ml_methods", []) if name not in methods]
    if conformal:
        for name in settings.get("conformal_methods", []):
            if name not in CONFORMAL_METHODS:
                raise ValueError(f"{name!r} is not a conformal method.")
            if name in methods:
                continue
            base = CONFORMAL_METHODS[name][0]
            related = [
                i
                for i, method in enumerate(methods)
                if base in (method, CONFORMAL_METHODS.get(method, ("", ""))[0])
            ]
            methods.insert(related[-1] + 1 if related else len(methods), name)
    rules = [name for name in settings.get("rule_methods", []) if name not in methods]
    unknown = [name for name in rules if name not in RULE_METHODS]
    if unknown:
        raise ValueError(f"{unknown} are not ordering rules. Known: {sorted(RULE_METHODS)}.")
    methods += rules
    result = backtest(
        subset,
        {name: build_forecaster(name, fc_cfg) for name in methods},
        folds,
        lead_time=int(sim_cfg["lead_time"]),
        review_period=int(sim_cfg["review_period"]),
        taus=fc_cfg["service_levels"],
        holding_rate_per_day=cost_cfg["holding_rate_per_day"],
        stockout_margin=cost_cfg["stockout_margin"],
        warmup_days=int(settings.get("warmup_days", 0)),
    )
    # A rule returns order-up-to levels, not quantiles: it has no forecast score.
    scored = result.forecast[~result.forecast["method"].isin(RULE_METHODS)]
    result = dataclasses.replace(result, forecast=scored.reset_index(drop=True))
    dates = subset.demand.index
    fold_table = pd.DataFrame(
        {
            "fold": [fold.name for fold in folds],
            "first_day": [dates[fold.test_start].date() for fold in folds],
            "last_day": [dates[fold.test_end - 1].date() for fold in folds],
            "days": [fold.n_days for fold in folds],
        }
    )
    return result, fold_table


def _backtest_settings(config: dict) -> dict:
    """The arguments of ``backtest`` that come from the config."""
    sim_cfg, cost_cfg = config["simulation"], config["costs"]
    return {
        "lead_time": int(sim_cfg["lead_time"]),
        "review_period": int(sim_cfg["review_period"]),
        "taus": config["forecast"]["service_levels"],
        "holding_rate_per_day": cost_cfg["holding_rate_per_day"],
        "stockout_margin": cost_cfg["stockout_margin"],
        "warmup_days": int(config.get("backtest", {}).get("warmup_days", 0)),
    }


def _validation_fold(config: dict, n_days: int) -> Fold:
    settings = config.get("backtest", {})
    return tune.validation_fold(
        n_days,
        n_folds=int(settings.get("n_folds", 6)),
        fold_days=int(settings.get("fold_days", 28)),
        step_days=int(settings.get("step_days", 56)),
        holdout_days=int(config["simulation"]["test_days"]),
        min_train_days=int(settings.get("min_train_days", 364)),
    )


def run_tune(
    config: dict, methods: list[str] | None = None, n_trials: int | None = None
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Search the hyperparameters of the machine learning methods on the validation part.

    Every trial is saved to ``ml_tuning.csv`` in the reports folder and the best setting
    of each method to the ``tuning.params_file`` of the config. Methods that are not
    tuned in this call keep what those files already hold for them.

    Returns the table of trials and the best setting per method.
    """
    subset = data.load_m5(
        config["data"]["raw_dir"],
        store_id=config["data"]["store_id"],
        cat_id=config["data"]["cat_id"],
    )
    fc_cfg, settings = config["forecast"], config.get("tuning", {})
    methods = list(methods or config.get("backtest", {}).get("ml_methods", list(ML_METHODS)))
    reports_dir = Path(config["output"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    trials_path = reports_dir / "ml_tuning.csv"

    def save(table: pd.DataFrame) -> pd.DataFrame:
        # Read the file again each time, so that two searches for different methods can
        # run side by side.
        if trials_path.is_file():
            earlier = pd.read_csv(trials_path)
            table = pd.concat([earlier[~earlier["method"].isin(methods)], table])
        table.to_csv(trials_path, index=False)
        return table.reset_index(drop=True)

    trials = save(
        tune.tune(
            subset,
            methods,
            _validation_fold(config, subset.demand.shape[0]),
            n_trials=int(n_trials or settings.get("n_trials", 8)),
            seed=int(settings.get("seed", 0)),
            forecaster_settings={
                "train_days": int(fc_cfg.get("ml_train_days", 728)),
                "error_window": int(fc_cfg.get("error_window_days", 91)),
                "seed": int(fc_cfg.get("ml_seed", 0)),
                "n_jobs": fc_cfg.get("ml_threads"),
            },
            on_method=save,
            **_backtest_settings(config),
        )
    )
    params_file = Path(settings.get("params_file", "configs/ml_tuned.yaml"))
    params_file.parent.mkdir(parents=True, exist_ok=True)
    kept = {}
    if params_file.is_file():
        kept = yaml.safe_load(params_file.read_text(encoding="utf-8")) or {}
    ours = tune.best_params(trials[trials["method"].isin(methods)])
    best = {**kept, **ours}
    header = (
        "# Hyperparameters chosen by `invopt tune` on the validation part. Do not edit by hand.\n"
    )
    params_file.write_text(header + yaml.safe_dump(best, sort_keys=True), encoding="utf-8")
    return trials, best


def without_rules(cells: CellSums) -> CellSums:
    """``cells`` without the ordering rules, which have no forecast to compare."""
    kept = {name: sums for name, sums in cells.methods.items() if name not in RULE_METHODS}
    return dataclasses.replace(cells, methods=kept)


def run_compare(config: dict) -> tuple[dict[str, pd.DataFrame], Path, Path | None]:
    """Write the model comparison with confidence intervals, and the figure for the test part.

    Reads the totals written by ``invopt backtest --validation`` and ``invopt backtest
    --holdout`` (with ``--ml`` to have the machine learning methods in them), resamples
    them, and writes one table of intervals per part next to the report. Costs are taken
    from the config now, not from the backtest run. With ``compare.fill_rates`` set, the
    methods are also compared at those fill rates (``{stem}_matched.csv``), and the figure
    shows the last of them. Conformal methods are also compared with the method each of
    them calibrates (``{stem}_calibration.csv``).

    Returns the summary tables per part, the path of the Markdown file and of the figure.
    """
    reports_dir = Path(config["output"]["reports_dir"])
    settings = {"reference": "tsb_negbin", "n_boot": 2000, "seed": 0, "confidence": 0.95}
    settings["fill_rates"] = [0.90, 0.95]
    settings.update(config.get("compare") or {})
    costs = config["costs"]
    summaries: dict[str, pd.DataFrame] = {}
    intervals: dict[str, pd.DataFrame] = {}
    matched: dict[str, dict[float, pd.DataFrame]] = {}
    calibration: dict[str, pd.DataFrame] = {}
    targets = [float(rate) for rate in settings.get("fill_rates") or []]
    for part, stem in (("validation", "validation"), ("test", "holdout")):
        file = reports_dir / f"{stem}_cells.npz"
        if not file.is_file():
            continue
        cells = without_rules(load_cells(file))
        reference = settings["reference"] if settings["reference"] in cells.methods else None
        replicates = compare.resample(
            cells,
            costs["holding_rate_per_day"],
            costs["stockout_margin"],
            n_boot=int(settings["n_boot"]),
            seed=int(settings["seed"]),
            confidence=float(settings["confidence"]),
        )
        summaries[part] = compare.summarize(replicates, reference)
        intervals[part] = compare.interval_table(replicates, reference)
        intervals[part].to_csv(reports_dir / f"{stem}_intervals.csv", index=False)
        if targets:
            matched[part] = {t: compare.matched(replicates, t, reference) for t in targets}
            pd.concat([frame.reset_index() for frame in matched[part].values()]).to_csv(
                reports_dir / f"{stem}_matched.csv", index=False
            )
        calibration[part] = compare.calibration(replicates, tuple(targets))
        if len(calibration[part]):
            calibration[part].to_csv(reports_dir / f"{stem}_calibration.csv")
        settings["block_days"] = cells.block_days
        settings.setdefault("resampled", {})[part] = cells.shared["scored"].shape
    if not summaries:
        raise FileNotFoundError(
            "No results to compare. Run `invopt backtest --ml --validation` and "
            "`invopt backtest --ml --holdout` first."
        )
    reference = settings["reference"]
    if any("cost_vs_reference" not in table for table in summaries.values()):
        reference = None

    subset = data.load_m5(
        config["data"]["raw_dir"],
        store_id=config["data"]["store_id"],
        cat_id=config["data"]["cat_id"],
        load_prices=False,
    )
    days = subset.demand.index
    n_days = len(days)
    validation = _validation_fold(config, n_days)

    def span(first: int, last: int) -> str:
        return f"{days[first].date()} to {days[last].date()}"

    periods = {
        "train": f"{span(0, validation.test_start - 1)}.",
        "validation": f"{span(validation.test_start, validation.test_end - 1)}.",
        "test": f"{span(validation.test_end, n_days - 1)}, the hold-out.",
    }
    figure = None
    if "test" in summaries and reference is not None:
        figure = reports_dir / "figures" / "model_comparison.png"
        compare.plot(
            summaries["test"],
            figure,
            span(validation.test_end, n_days - 1),
            reference,
            float(settings["confidence"]),
            matched["test"][targets[-1]] if targets else None,
        )
    shown = set().union(*(table.index for table in summaries.values()))
    tuned = {k: v for k, v in config["forecast"].get("ml_params", {}).items() if k in shown}
    report = reports_dir / "model_comparison.md"
    compare.write_report(
        report,
        summaries,
        intervals,
        periods,
        {**settings, **costs, "reference": reference},
        tuned,
        figure,
        matched,
        calibration,
    )
    return summaries, report, figure


def _scenario_words(simulation: dict) -> str:
    lead, review = int(simulation["lead_time"]), int(simulation["review_period"])
    often = "every day" if review == 1 else f"every {review} days"
    return f"lead time {lead} day{'s' if lead != 1 else ''}, an order {often}"


def _fine_cells(
    config: dict, subset: data.M5Subset, methods: list[str], span: list[float]
) -> dict[str, CellSums] | None:
    """Stored forecasts replayed with no limit at every stored level in ``span``, per part.

    The forecasts are those ``invopt constrained`` keeps on a fine grid of levels. Nothing
    is fitted: None unless every method has a forecast on file for both parts that was
    made from the data and the settings of the config.
    """
    if not methods or subset.prices is None:
        return None
    sim_cfg = config["simulation"]
    lead_time, review_period = int(sim_cfg["lead_time"]), int(sim_cfg["review_period"])
    horizon = protection_interval(lead_time, review_period)
    step = float((config.get("capacity") or {}).get("level_step", 0.01))
    taus = constrained.level_grid(step)
    low, high = (float(edge) for edge in span)
    levels = [tau for tau in taus if low - 1e-9 <= tau <= high + 1e-9]
    if len(levels) < 2:
        return None
    demand = subset.demand.to_numpy(dtype=float)
    prices = subset.prices.to_numpy(dtype=float)
    n_days = demand.shape[0]
    folds = {
        "validation": _validation_fold(config, n_days),
        "holdout": backtest_folds(config, n_days, holdout=True)[0],
    }
    folder = Path(config["output"]["reports_dir"]) / "forecasts"
    cells = {}
    for part, stem in (("validation", "validation"), ("test", "holdout")):
        fold = folds[stem]
        history = History.from_subset(subset, end=fold.test_end)
        forecasts = {}
        for method in methods:
            forecasts[method] = constrained.kept_forecast(
                history,
                method,
                fold.test_start,
                horizon,
                taus,
                config["forecast"],
                folder / f"{stem}_{method}.npz",
            )
            if forecasts[method] is None:
                return None
        rows = slice(fold.test_start, fold.test_end)
        cells[part] = constrained.level_cells(
            demand[rows],
            unit_price(prices[rows]),
            forecasts,
            levels,
            lead_time=lead_time,
            review_period=review_period,
            warmup_days=int(config.get("backtest", {}).get("warmup_days", 0)),
        )
    return cells


def run_frontier(config: dict) -> tuple[Path, dict[str, Path]]:
    """Write the decision comparison: frontier, cost ratios, patterns, scenarios, level rules.

    Reads the totals written by ``invopt backtest --validation`` and ``--holdout`` (with
    ``--ml --conformal`` to have every method in them) and, for each scenario of the config
    that has been run with ``--scenario``, the totals in its folder. Fits no model. Writes
    ``frontier.md``, one CSV per analysis and, when matplotlib is installed, six figures.

    The last section is the service a level fixed on validation gives on the test period
    (``frontier.fixed_service``). Where ``invopt constrained`` has stored the forecasts of
    ``frontier.fine_methods`` for both parts, they are replayed on a finer sweep too
    (``frontier.fine_levels``); without them that table is left out.

    Returns the path of the Markdown file and the paths of the figures by name.
    """
    reports_dir = Path(config["output"]["reports_dir"])
    settings = {"reference": "tsb_negbin", "n_boot": 2000, "seed": 0, "confidence": 0.95}
    settings["fill_rates"] = [0.90, 0.95]
    settings.update(config.get("compare") or {})
    options = {
        "grid": [0.84, 0.97],
        "cost_ratios": [4, 9, 19, 30, 50, 100, 300],
        "highlight": [
            "ma_cover",
            "ma_normal",
            "tsb_negbin",
            "glm_negbin",
            "lgbm_negbin",
            "lgbm_quantile",
        ],
        "segment_level": 0.85,
        "level_ratios": [4, 6, 9, 13, 19, 25, 30, 40, 50, 70, 100, 150, 300],
        "fine_levels": [0.50, 0.99],
        "fine_methods": list((config.get("capacity") or {}).get("methods") or []),
    }
    options.update(config.get("frontier") or {})
    boot = (int(settings["n_boot"]), int(settings["seed"]), float(settings["confidence"]))
    targets = [float(rate) for rate in settings["fill_rates"]]
    stems = {"validation": "validation", "test": "holdout"}
    files = {part: reports_dir / f"{stem}_cells.npz" for part, stem in stems.items()}
    if not all(file.is_file() for file in files.values()):
        raise FileNotFoundError(
            "The frontier needs both parts. Run `invopt backtest --ml --conformal --validation`"
            " and `invopt backtest --ml --conformal --holdout` first."
        )
    cells = {part: load_cells(file) for part, file in files.items()}
    shared = [m for m in cells["validation"].methods if m in cells["test"].methods]
    cells = {
        part: dataclasses.replace(c, methods={m: c.methods[m] for m in shared})
        for part, c in cells.items()
    }
    reference = settings["reference"] if settings["reference"] in shared else None
    highlight = [m for m in options["highlight"] if m in shared]

    subset = data.load_m5(
        config["data"]["raw_dir"],
        store_id=config["data"]["store_id"],
        cat_id=config["data"]["cat_id"],
    )
    days = subset.demand.index
    validation = _validation_fold(config, len(days))
    starts = {"validation": validation.test_start, "test": validation.test_end}
    ends = {"validation": validation.test_end, "test": len(days)}
    periods = {
        part: f"{days[starts[part]].date()} to {days[ends[part] - 1].date()}." for part in stems
    }
    labels = {
        part: demand_classes(subset.demand.iloc[: starts[part]])["pattern"].to_numpy()
        for part in stems
    }

    replicates = {part: frontier.resample(cells[part], *boot) for part in stems}
    holding_rate = float(config["costs"]["holding_rate_per_day"])
    stockout_margin = float(config["costs"]["stockout_margin"])
    low, high = (float(edge) for edge in options["grid"])
    grid = np.round(np.arange(low, high + 1e-9, 0.01), 2)
    results: dict[str, object] = {}
    oracle = {}
    for part, stem in stems.items():
        at = {t: frontier.read_at(replicates[part], t, reference) for t in targets}
        sweep = frontier.cost_sweep(
            replicates["validation"], replicates[part], options["cost_ratios"], reference
        )
        pinball = frontier.pinball_table(replicates[part], reference)
        own_ratio = stockout_margin / holding_rate
        reached = pd.concat([table.reset_index() for table in at.values()], ignore_index=True)
        results[part] = {
            "at": at,
            "curves": frontier.curves(replicates[part], grid, reference),
            "sweep": sweep,
            "tradeoff": frontier.tradeoff(
                replicates[part], holding_rate, stockout_margin, replicates["validation"]
            ),
            "tradeoff_best": frontier.cost_sweep(
                replicates["validation"], replicates[part], [own_ratio], reference
            ),
            "ranks": frontier.rank_agreement(pinball, reached, sweep),
            "segments": frontier.by_segment(
                cells[part],
                labels[part],
                None,
                reference,
                *boot,
                order=PATTERNS,
                at_level=float(options["segment_level"]),
            ),
        }
        decision_file = reports_dir / f"{stem}_decision.csv"
        if decision_file.is_file():
            decision = pd.read_csv(decision_file)
            perfect = decision[(decision["method"] == "oracle") & (decision["segment"] == "all")]
            if len(perfect):
                row = perfect.iloc[-1]
                oracle[part] = (
                    "With perfect foresight of demand the same policy sells "
                    f"{100 * row['fill_rate']:.1f}% of the units with "
                    f"{row['days_of_supply']:.2f} days of supply."
                )

    # One method per demand pattern, chosen on validation, against the single best one.
    forecasts = [m for m in shared if frontier.is_forecast(m)]
    loss = frontier.pinball_table(replicates["validation"])["pinball"]
    single = str(loss.loc[forecasts].idxmin())
    choice = frontier.choose_by_segment(cells["validation"], labels["validation"], forecasts)
    for part in stems:
        full = {**dict.fromkeys(set(labels[part].tolist()), single), **choice}
        kept = {m: cells[part].methods[m] for m in dict.fromkeys([single, *choice.values()])}
        few = dataclasses.replace(cells[part], methods=kept)
        with_choice = frontier.resample(frontier.with_composite(few, labels[part], full), *boot)
        results[part]["composite"] = frontier.read_at(with_choice, targets[-1], single)
        results[part]["composite_pinball"] = frontier.pinball_table(with_choice, single)
    results["choice"], results["single"] = choice, single

    # Other lead times and review periods, where their runs exist.
    described = {"default": _scenario_words(config["simulation"])}
    protection = {
        "default": protection_interval(
            int(config["simulation"]["lead_time"]), int(config["simulation"]["review_period"])
        )
    }
    timing = {
        "default": (
            int(config["simulation"]["lead_time"]),
            int(config["simulation"]["review_period"]),
        )
    }
    by_scenario = {part: {"default": replicates[part]} for part in stems}
    for name in config.get("scenarios") or {}:
        changed = apply_scenario(config, name)
        folder = Path(changed["output"]["reports_dir"])
        paths = {part: folder / f"{stem}_cells.npz" for part, stem in stems.items()}
        if not all(path.is_file() for path in paths.values()):
            continue
        described[name] = _scenario_words(changed["simulation"])
        protection[name] = protection_interval(
            int(changed["simulation"]["lead_time"]), int(changed["simulation"]["review_period"])
        )
        timing[name] = (
            int(changed["simulation"]["lead_time"]),
            int(changed["simulation"]["review_period"]),
        )
        for part, path in paths.items():
            by_scenario[part][name] = frontier.resample(load_cells(path), *boot)
    if len(described) > 1:
        results["scenarios"] = {
            part: frontier.scenario_table(
                by_scenario[part], protection, targets[-1], reference, "default"
            )
            for part in stems
        }

    # The service level under lost sales: the level taken at a ratio, against two rules.
    forecasts_shown = [m for m in highlight if frontier.is_forecast(m)]
    if forecasts_shown:
        for key, function in (
            ("levels", frontier.level_rules),
            ("level_summary", frontier.level_summary),
        ):
            results[key] = {
                part: pd.concat(
                    [
                        function(
                            by_scenario["validation"][name],
                            by_scenario[part][name],
                            options["level_ratios"],
                            *timing[name],
                            forecasts_shown,
                        ).assign(scenario=name)
                        for name in timing
                    ],
                    ignore_index=True,
                )
                for part in stems
            }

    # Service fixed in advance: the level that reaches a fill rate on validation, kept for
    # the test period. On the sweep of the backtest, and on a finer one where forecasts
    # are stored on many levels.
    rates = (holding_rate, stockout_margin, reference)
    results["service"] = {
        part: frontier.fixed_service(replicates["validation"], replicates[part], targets, *rates)
        for part in stems
    }
    routes = {"sweep": results["service"]}
    fine_methods = [m for m in options["fine_methods"] if frontier.is_forecast(m)]
    fine = _fine_cells(config, subset, fine_methods, options["fine_levels"])
    if fine is not None:
        finer = {part: frontier.resample(fine[part], *boot) for part in stems}
        own = reference if reference in fine_methods else None
        results["service_fine"] = {
            part: frontier.fixed_service(
                finer["validation"], finer[part], targets, holding_rate, stockout_margin, own
            )
            for part in stems
        }
        routes["fine"] = results["service_fine"]

    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [
            table[part].assign(part=part, route=route)
            for route, table in routes.items()
            for part in stems
        ],
        ignore_index=True,
    ).to_csv(reports_dir / "frontier_service.csv", index=False)
    for name, key in (
        ("curves", "curves"),
        ("cost_ratio", "sweep"),
        ("tradeoff", "tradeoff"),
        ("ranks", "ranks"),
        ("patterns", "segments"),
    ):
        frames = [results[part][key].assign(part=part) for part in stems]
        pd.concat(frames, ignore_index=True).to_csv(
            reports_dir / f"frontier_{name}.csv", index=False
        )
    for name, key in (
        ("scenarios", "scenarios"),
        ("levels", "levels"),
        ("level_summary", "level_summary"),
    ):
        if key in results:
            frames = [results[key][part].assign(part=part) for part in stems]
            pd.concat(frames, ignore_index=True).to_csv(
                reports_dir / f"frontier_{name}.csv", index=False
            )

    figures: dict[str, Path] = {}
    if reference is not None:
        ranked = results["validation"]["at"][targets[-1]]
        ranked = ranked[ranked["stock_value"].notna()]
        leaders = [m for m in ranked.index if frontier.is_forecast(m) and m != reference]
        drawn = [reference, *leaders[:1]]
        drawn += [m for m in ("ma_normal", "ma_cover") if m in shared and m not in drawn]
        costed = drawn + [m for m in ("glm_negbin",) if m in shared and m not in drawn]
        colours = frontier.line_colours(costed)  # a method keeps its colour in every figure
        period = periods["test"].rstrip(".")
        level = float(options["segment_level"])
        try:
            folder = reports_dir / "figures"
            frontier.plot_frontier(
                results["test"]["curves"],
                folder / "frontier.png",
                drawn,
                reference,
                period,
                boot[2],
                colours,
            )
            figures["frontier"] = folder / "frontier.png"
            frontier.plot_cost_ratio(
                results["test"]["sweep"],
                folder / "frontier_cost_ratio.png",
                costed,
                reference,
                period,
                boot[2],
                colours,
            )
            figures["cost_ratio"] = folder / "frontier_cost_ratio.png"
            frontier.plot_tradeoff(
                {
                    f"{frontier.PARTS[part]}, {periods[part].rstrip('.')}": results[part][
                        "tradeoff"
                    ]
                    for part in ("validation", "test")
                },
                folder / "frontier_tradeoff.png",
                costed,
                "Total cost against fill rate, one point per service level from "
                f"{min(cells['test'].taus):.2f} to {max(cells['test'].taus):.2f}\n"
                f"Holding a unit for a day costs {100 * holding_rate:g}% of its price, a lost "
                f"unit {100 * stockout_margin:g}%: {stockout_margin / holding_rate:g} to 1",
                boot[2],
                colours,
            )
            figures["tradeoff"] = folder / "frontier_tradeoff.png"
            sizes = results["test"]["segments"].drop_duplicates("segment").set_index("segment")
            frontier.plot_panels(
                results["test"]["segments"],
                folder / "frontier_patterns.png",
                "segment",
                "stock_value_vs_reference",
                highlight,
                reference,
                f"Stock for the same fill rate by demand pattern, test period {period}\n"
                f"At the fill rate {frontier.label_of(reference)} reaches in the pattern at the "
                f"{level:g} level; lines are {100 * boot[2]:g}% intervals of the paired difference",
                {
                    s: f"{s}: {int(sizes.loc[s, 'n_items']):,} items, "
                    f"{100 * sizes.loc[s, 'demand_share']:.0f}% of units,\n"
                    f"at a {100 * sizes.loc[s, 'target']:.0f}% fill rate"
                    for s in sizes.index
                },
            )
            figures["patterns"] = folder / "frontier_patterns.png"
            if "scenarios" in results:
                frontier.plot_panels(
                    results["scenarios"]["test"],
                    folder / "frontier_scenarios.png",
                    "scenario",
                    "stock_value_vs_reference",
                    highlight,
                    reference,
                    f"Stock for a {100 * targets[-1]:g}% fill rate by lead time and review "
                    f"period, test period {period}\n"
                    f"Dots are estimates, lines are {100 * boot[2]:g}% intervals of the paired "
                    "difference",
                    {
                        name: f"{name}:\n" + text.replace(", ", ",\n")
                        for name, text in described.items()
                    },
                )
                figures["scenarios"] = folder / "frontier_scenarios.png"
            if "level_summary" in results:
                frontier.plot_level_rules(
                    results["level_summary"]["validation"],
                    folder / "frontier_levels.png",
                    [m for m in costed if m in forecasts_shown],
                    periods["validation"].rstrip("."),
                    boot[2],
                    colours,
                    {
                        name: f"{name}:\n" + text.replace(", ", ",\n")
                        for name, text in described.items()
                    },
                )
                figures["levels"] = folder / "frontier_levels.png"
        except ImportError:
            figures = {}

    report = reports_dir / "frontier.md"
    frontier.write_report(
        report,
        results,
        {
            **settings,
            "reference": reference,
            "targets": targets,
            "segment_level": float(options["segment_level"]),
            "highlight": highlight,
            "periods": periods,
            "scenarios": described if len(described) > 1 else {},
            "protection": protection,
            "oracle": oracle,
            "taus": list(cells["test"].taus),
            "fine_levels": [fine["test"].taus[0], fine["test"].taus[-1]] if fine else None,
            "costs": {"holding_rate": holding_rate, "stockout_margin": stockout_margin},
            "block_days": cells["test"].block_days,
        },
        {name: path.relative_to(reports_dir).as_posix() for name, path in figures.items()},
    )
    return report, figures


PROGRAM_OPTIONS = {
    "limit": "units",
    "thetas": [1.1, 1.0, 0.9],
    "look_ahead": 2,
    "scenarios": 20,
    "ranks": "same",
    "foresight": True,
    "workers": 1,
    "solver": "highs",
}
# The settings of the program that two parts must share, and that the report states.
PROGRAM_SHARED = ("limit", "thetas", "look_ahead", "scenarios", "ranks", "foresight")


def _constrained_setup(config: dict, holdout: bool) -> dict:
    """What `invopt constrained` needs before a run: data, period, level, limit, forecasts."""
    subset = data.load_m5(
        config["data"]["raw_dir"],
        store_id=config["data"]["store_id"],
        cat_id=config["data"]["cat_id"],
    )
    sim_cfg, cost_cfg, fc_cfg = config["simulation"], config["costs"], config["forecast"]
    options = {
        "limits": ["units", "value"],
        "thetas": [1.4, 1.25, 1.1, 1.0, 0.9],
        "methods": ["tsb_negbin", "lgbm_negbin"],
        "arms": ["pro_rata", "common_level", "marginal"],
        "level": None,
        "level_step": 0.01,
    }
    options.update(config.get("capacity") or {})
    program = {**PROGRAM_OPTIONS, **(options.get("program") or {})}
    lead_time, review_period = int(sim_cfg["lead_time"]), int(sim_cfg["review_period"])
    timing = {"lead_time": lead_time, "review_period": review_period}
    horizon = protection_interval(lead_time, review_period)
    holding_rate = float(cost_cfg["holding_rate_per_day"])
    stockout_margin = float(cost_cfg["stockout_margin"])
    taus = constrained.level_grid(float(options["level_step"]))
    target = options.get("level")
    if target is None:
        target = constrained.interval_level(holding_rate, stockout_margin, **timing)
    methods = list(options["methods"])
    if not methods:
        raise ValueError("`capacity.methods` names no forecast.")
    reference = (config.get("compare") or {}).get("reference", "tsb_negbin")
    reference = reference if reference in methods else methods[0]

    demand = subset.demand.to_numpy(dtype=float)
    prices = subset.prices.to_numpy(dtype=float)
    n_days = demand.shape[0]
    validation = _validation_fold(config, n_days)
    part = "holdout" if holdout else "validation"
    fold = backtest_folds(config, n_days, holdout=True)[0] if holdout else validation
    reports_dir = Path(config["output"]["reports_dir"])
    kept: dict[tuple[str, str, int], constrained.StoredForecast] = {}

    def history(period: Fold) -> History:
        return History.from_subset(subset, end=period.test_end)

    def forecast_file(stem: str, method: str, days: int) -> Path:
        # The forecast over the protection interval keeps the name it has had so far.
        suffix = "" if days == horizon else f"_h{days}"
        return reports_dir / "forecasts" / f"{stem}_{method}{suffix}.npz"

    def forecast(
        stem: str, period: Fold, method: str, days: int = horizon
    ) -> constrained.StoredForecast:
        if (stem, method, days) not in kept:
            kept[stem, method, days] = constrained.stored_forecast(
                history(period),
                method,
                period.test_start,
                days,
                taus,
                fc_cfg,
                forecast_file(stem, method, days),
            )
        return kept[stem, method, days]

    # The limit: a multiple of what the reference orders per day on validation with no limit.
    warmup_days = int(config.get("backtest", {}).get("warmup_days", 0))
    known = constrained.known_price(prices, validation.test_start)
    bases = {
        kind: constrained.capacity_base(
            demand[validation.test_start : validation.test_end],
            forecast("validation", validation, reference),
            constrained.capacity_weight(kind, known),
            target=float(target),
            warmup_days=warmup_days,
            **timing,
        )
        for kind in options["limits"]
    }
    return {
        "subset": subset,
        "demand": demand,
        "prices": prices,
        "fold": fold,
        "rows": slice(fold.test_start, fold.test_end),
        "part": part,
        "options": options,
        "program": program,
        "timing": timing,
        "horizon": horizon,
        "holding_rate": holding_rate,
        "stockout_margin": stockout_margin,
        "warmup_days": warmup_days,
        "taus": taus,
        "target": float(target),
        "methods": methods,
        "reference": reference,
        "bases": bases,
        "decision_price": constrained.known_price(prices, fold.test_start),
        "outcome_price": unit_price(prices[fold.test_start : fold.test_end]),
        "forecast": forecast,
        "history": history,
        "forecast_cfg": fc_cfg,
        "reports_dir": reports_dir,
    }


def _program_settings(setup: dict) -> dict:
    """Everything the kept program runs of a part depend on, in a form that can be stored."""
    program, fold = setup["program"], setup["fold"]
    kind = program["limit"]
    if kind not in setup["bases"]:
        raise ValueError(f"`capacity.program.limit` is {kind!r}, not one of `capacity.limits`.")
    days = setup["horizon"] + int(program["look_ahead"])
    history = setup["history"](fold)
    settings = {
        "part": setup["part"],
        "limit": kind,
        "base": setup["bases"][kind],
        "thetas": [float(theta) for theta in program["thetas"]],
        "look_ahead": int(program["look_ahead"]),
        "scenarios": int(program["scenarios"]),
        "ranks": str(program["ranks"]),
        "foresight": bool(program["foresight"]),
        "target": setup["target"],
        "holding_rate": setup["holding_rate"],
        "stockout_margin": setup["stockout_margin"],
        "warmup_days": setup["warmup_days"],
        **setup["timing"],
        "forecasts": {
            method: [
                constrained.forecast_key(
                    history, method, fold.test_start, h, setup["taus"], setup["forecast_cfg"]
                )
                for h in range(1, days + 1)
            ]
            for method in setup["methods"]
        },
    }
    return json.loads(json.dumps(settings, sort_keys=True))


def _plan(job: tuple[str, dict]) -> tuple:
    """One planned run, in a process of its own: the rolling program or perfect foresight."""
    kind, settings = job
    started = time.perf_counter()
    if kind == "program":
        orders, tight, seconds = constrained.plan_rolling(**settings)
        return orders, tight, seconds, time.perf_counter() - started
    orders, tight, cost = constrained.plan_foresight(**settings)
    return orders, tight, np.full(len(orders), np.nan), time.perf_counter() - started


def run_program(
    config: dict, holdout: bool = False, echo=None
) -> tuple[list[constrained.PlannedRun], dict]:
    """Plan the orders of the program arms and keep them for `invopt constrained`.

    Settings come from ``capacity.program`` in the config. For every forecast of
    ``capacity.methods`` the rolling program of ``invopt.policy.saa`` is run through the
    period with no limit and at each of its ``thetas``. Its scenarios come from forecasts
    of the same method at every horizon from one day to the protection interval plus
    ``look_ahead``; those are made once and kept with the other stored forecasts. With
    ``foresight`` the perfect-foresight program is solved at the same limits: the bound.

    The runs are slow, one program per day of the period, so the orders are written to
    ``<part>_program.npz`` in the reports folder. :func:`run_constrained` replays them
    next to the rule arms as long as the settings have not changed. ``workers`` runs
    several of them side by side. ``echo`` is called with a line of text per finished run.

    Returns the planned runs and the settings they were made under.
    """
    setup = _constrained_setup(config, holdout)
    program, fold, timing = setup["program"], setup["fold"], setup["timing"]
    settings = _program_settings(setup)
    kind, base = settings["limit"], settings["base"]
    if program["ranks"] not in ("history", "same"):
        raise ValueError("`capacity.program.ranks` must be `history` or `same`.")
    n_scen = settings["scenarios"]
    days = setup["horizon"] + settings["look_ahead"]
    demand = setup["demand"][setup["rows"]]
    weight = constrained.capacity_weight(kind, setup["decision_price"])
    ranks = None
    if program["ranks"] == "history":
        ranks = weekday_ranks(setup["demand"][: fold.test_start], n_scen, days)
    costs = {
        name: {
            "holding_cost": setup["holding_rate"] * setup[name],
            "lost_cost": setup["stockout_margin"] * setup[name],
        }
        for name in ("decision_price", "outcome_price")
    }

    jobs, keys = [], []
    for method in setup["methods"]:
        forecasts = [setup["forecast"](setup["part"], fold, method, h) for h in range(1, days + 1)]
        totals = constrained.horizon_totals(forecasts, n_scen)
        main = forecasts[setup["horizon"] - 1]
        start = levels_at(main.quantiles[:, 0], main.taus, setup["target"])
        shared = {"demand": demand, "start": start, "weight": weight, **timing}
        shared["solver"] = str(program["solver"])
        for theta in [np.inf, *settings["thetas"]]:
            keys.append((kind, method, "program", float(theta)))
            rolling = {"totals": totals, "ranks": ranks, "limit": theta * base}
            jobs.append(("program", {**shared, **rolling, **costs["decision_price"]}))
        for theta in settings["thetas"] if settings["foresight"] else []:
            keys.append((kind, method, "foresight", float(theta)))
            bound = {"limit": theta * base, "warmup_days": setup["warmup_days"]}
            jobs.append(("foresight", {**shared, **bound, **costs["outcome_price"]}))

    workers = max(1, min(int(program["workers"]), len(jobs)))
    if workers == 1:
        results = map(_plan, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_plan, jobs)
    runs = []
    for key, (orders, tight, seconds, total) in zip(keys, results, strict=True):
        runs.append(constrained.PlannedRun(*key, orders, tight, seconds))
        if echo is not None:
            echo(f"  {key[1]}, {key[2]}, theta {key[3]:g}: {total:,.0f} seconds")
    if workers > 1:
        pool.shutdown()
    reports_dir = setup["reports_dir"]
    constrained.save_planned(runs, settings, reports_dir / f"{setup['part']}_program.npz")
    return runs, settings


def run_constrained(
    config: dict, holdout: bool = False
) -> tuple[pd.DataFrame, constrained.GridCells]:
    """Run the arms that share a limit on the validation part, or on the hold-out.

    Settings come from the ``capacity`` section of the config. The forecasts of its methods
    are made once on a grid of quantile levels and kept under ``forecasts`` in the reports
    folder; a later run with the same data and settings fits no model. The limit is a
    multiple of what the reference method orders on an average day of the validation part
    with no limit, for both parts. With ``holdout`` the test period is run: use that for
    final results only.

    Orders that :func:`run_program` planned and kept for the part are replayed next to
    the rule arms, as the arms ``program`` and ``foresight``, when they were made under
    the settings of this run. Otherwise they are left out and ``meta`` says so.

    Returns one row per kind of limit, method, arm and limit, and the totals of every run
    by week and item. Their ``meta`` holds the settings of the run: the service level with
    no limit (``target``), the ``reference``, the base of each kind of limit (``bases``)
    and the names of ``CONSTRAINED_SETTINGS``.
    """
    setup = _constrained_setup(config, holdout)
    subset, fold, rows = setup["subset"], setup["fold"], setup["rows"]
    options, methods = setup["options"], setup["methods"]
    days = subset.demand.index
    decision_price = setup["decision_price"]
    thetas = [float(theta) for theta in options["thetas"]]

    planned: list[constrained.PlannedRun] = []
    program, program_left_out, seconds = None, False, None
    planned_file = setup["reports_dir"] / f"{setup['part']}_program.npz"
    if planned_file.is_file():
        kept_runs, kept_settings = constrained.load_planned(planned_file)
        if kept_settings == _program_settings(setup):
            planned = kept_runs
            program = {name: kept_settings[name] for name in PROGRAM_SHARED}
            taken = [run.seconds for run in planned if run.arm == "program"]
            seconds = float(np.nanmean(np.concatenate(taken))) if taken else None
        else:
            program_left_out = True

    meta = {
        "part": "test" if holdout else "validation",
        "period": f"{days[fold.test_start].date()} to {days[fold.test_end - 1].date()}.",
        "target": setup["target"],
        "reference": setup["reference"],
        "bases": setup["bases"],
        "limits": list(options["limits"]),
        "thetas": thetas,
        "methods": methods,
        "arms": list(options["arms"]),
        "holding_rate": setup["holding_rate"],
        "stockout_margin": setup["stockout_margin"],
        "warmup_days": setup["warmup_days"],
        "program": program,
        "program_left_out": program_left_out,
        "program_seconds": seconds,
        **setup["timing"],
    }
    table, cells = constrained.run_grid(
        setup["demand"][rows],
        {method: setup["forecast"](setup["part"], fold, method) for method in methods},
        arms=list(options["arms"]),
        thetas=thetas,
        bases=setup["bases"],
        target=setup["target"],
        decision_price=decision_price,
        outcome_price=setup["outcome_price"],
        holding_rate_per_day=setup["holding_rate"],
        stockout_margin=setup["stockout_margin"],
        warmup_days=setup["warmup_days"],
        weekday=days[rows].day_of_week.to_numpy(),
        labels={
            "demand pattern": demand_classes(subset.demand.iloc[: fold.test_start])[
                "pattern"
            ].to_numpy(),
            "price": constrained.price_thirds(decision_price),
        },
        meta=meta,
        planned=planned,
        **setup["timing"],
    )
    table.insert(0, "part", meta["part"])
    return table, cells


# Settings two parts must share to stand in one report on ordering under a limit.
CONSTRAINED_SETTINGS = (
    "target",
    "reference",
    "bases",
    "limits",
    "thetas",
    "methods",
    "arms",
    "holding_rate",
    "stockout_margin",
    "warmup_days",
    "lead_time",
    "review_period",
    "program",
)
CONSTRAINED_STEMS = {"validation": "validation", "test": "holdout"}


def run_constrained_report(
    config: dict, current: str = "validation"
) -> tuple[Path, dict[str, Path], list[str]]:
    """Write the report on ordering under a shared limit from the runs kept for each part.

    Reads ``validation_constrained_cells.npz`` and ``holdout_constrained_cells.npz`` in the
    reports folder, as far as they are there. The part ``current`` sets the settings; the
    other part is left out when it was run with other settings. Runs nothing. Writes
    ``constrained.md``, four ``constrained_*.csv`` and, when matplotlib is installed, two
    figures. Intervals take ``n_boot``, ``seed`` and ``confidence`` from ``compare``.

    Returns the path of the report, the paths of the figures by name, and a note on each
    part that was left out.
    """
    reports_dir = Path(config["output"]["reports_dir"])
    settings = {"n_boot": 2000, "seed": 0, "confidence": 0.95}
    settings.update(config.get("compare") or {})
    boot = (int(settings["n_boot"]), int(settings["seed"]), float(settings["confidence"]))
    files = {
        part: reports_dir / f"{stem}_constrained_cells.npz"
        for part, stem in CONSTRAINED_STEMS.items()
    }
    cells = {part: constrained.load_grid(file) for part, file in files.items() if file.is_file()}
    if current not in cells:
        raise FileNotFoundError(f"No runs are kept for the {current} part: {files[current]}.")
    meta = cells[current].meta
    left_out = []
    for part in [part for part in cells if part != current]:
        if any(cells[part].meta.get(key) != meta.get(key) for key in CONSTRAINED_SETTINGS):
            del cells[part]
            left_out.append(
                f"The {frontier.PARTS[part].lower()} was run with other settings and is left "
                "out. Run it again to have it here."
            )
    results = {
        part: constrained.analyse(
            part_cells,
            meta["reference"],
            float(meta["holding_rate"]),
            float(meta["stockout_margin"]),
            *boot,
            orders={"demand pattern": PATTERNS, "price": constrained.PRICE_THIRDS},
        )
        for part, part_cells in cells.items()
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    for name in ("runs", "differences", "segments", "weekdays"):
        frames = []
        for part, tables in results.items():
            frame = tables[name].copy()
            frame.insert(0, "part", part)
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(
            reports_dir / f"constrained_{name}.csv", index=False
        )

    limits, arms = list(meta["limits"]), list(meta["arms"])
    wanted = float((config.get("capacity") or {}).get("segment_theta", 1.0))
    report_settings = {
        "reference": meta["reference"],
        "target": float(meta["target"]),
        "bases": meta["bases"],
        "limit": limits[0],
        "control": limits[1] if len(limits) > 1 else None,
        "main_arm": "marginal" if "marginal" in arms else arms[-1],
        "segment_theta": min(meta["thetas"], key=lambda theta: abs(theta - wanted)),
        "costs": {
            "holding_rate": float(meta["holding_rate"]),
            "stockout_margin": float(meta["stockout_margin"]),
        },
        "protection": protection_interval(int(meta["lead_time"]), int(meta["review_period"])),
        "periods": {part: part_cells.meta["period"] for part, part_cells in cells.items()},
        "n_boot": boot[0],
        "confidence": boot[2],
        "block_days": cells[current].block_days,
        "left_out": left_out,
        "program": meta.get("program"),
        "program_seconds": {
            part: part_cells.meta.get("program_seconds") for part, part_cells in cells.items()
        },
    }
    shown = "test" if "test" in results else "validation"
    try:
        figures = constrained.plot_report(
            results[shown], reports_dir / "figures", report_settings, shown
        )
    except ImportError:
        figures = {}
    report = reports_dir / "constrained.md"
    constrained.write_report(
        report,
        results,
        report_settings,
        {name: path.relative_to(reports_dir).as_posix() for name, path in figures.items()},
    )
    return report, figures, left_out


def run_stores(config: dict) -> tuple[Path, dict[str, pd.DataFrame], list[str]]:
    """Write the report on the stores of the check, next to the store of the config.

    Reads, for the store of the config and for each store of ``stores.check``, the totals
    of ``invopt backtest --ml --validation`` and ``--holdout`` and the tables of ``invopt
    constrained``, the latter with ``--store``. Fits nothing. A store without a validation
    run is left out, and a store whose runs under a limit were made with other settings
    than the first store's is left out of that section. Writes ``stores.md`` and one
    ``stores_<table>.csv`` per table.

    Returns the path of the report, the tables and a note on everything that was left out.
    """
    options = {**STORE_OPTIONS, **(config.get("stores") or {})}
    settings = {"reference": "tsb_negbin", "n_boot": 2000, "seed": 0, "confidence": 0.95}
    settings["fill_rates"] = [0.90, 0.95]
    settings.update(config.get("compare") or {})
    reference = settings["reference"]
    methods = list(dict.fromkeys([*options["methods"], *options["ml_methods"]]))
    if reference not in methods:
        raise ValueError(f"The reference {reference!r} is not among the methods of `stores`.")
    boot = (int(settings["n_boot"]), int(settings["seed"]), float(settings["confidence"]))
    segment_level = float((config.get("frontier") or {}).get("segment_level", 0.85))
    costs = config["costs"]
    ratio = float(costs["stockout_margin"]) / float(costs["holding_rate_per_day"])
    home = config["data"]["store_id"]
    names = [home, *[name for name in options["check"] if name != home]]
    stems = {"validation": "validation", "test": "holdout"}
    horizon = protection_interval(
        int(config["simulation"]["lead_time"]), int(config["simulation"]["review_period"])
    )
    by_store: dict[str, dict[str, pd.DataFrame]] = {}
    limit_meta: dict[str, dict] = {}
    left_out: list[str] = []
    for name in names:
        store_config = config if name == home else apply_store(config, name)
        folder = Path(store_config["output"]["reports_dir"])
        files = {part: folder / f"{stem}_cells.npz" for part, stem in stems.items()}
        if not files["validation"].is_file():
            left_out.append(
                f"`{name}` has no validation run and is left out. Run `invopt backtest --ml "
                f"--validation --store {name}`."
            )
            continue
        cells = {part: load_cells(file) for part, file in files.items() if file.is_file()}
        if "test" not in cells:
            left_out.append(f"`{name}` has no run of the test period: its rows are validation.")
        subset = data.load_m5(
            config["data"]["raw_dir"], store_id=name, cat_id=config["data"]["cat_id"]
        )
        days = subset.demand.index
        validation = _validation_fold(config, len(days))
        starts = {"validation": validation.test_start, "test": validation.test_end}
        ends = {"validation": validation.test_end, "test": len(days)}
        labels = {
            part: demand_classes(subset.demand.iloc[: starts[part]])["pattern"].to_numpy()
            for part in cells
        }
        tables = stores.forecast_tables(
            cells,
            labels,
            methods,
            reference,
            ratio,
            settings["fill_rates"],
            segment_level,
            *boot,
            patterns=PATTERNS,
        )
        rows = []
        for part, part_cells in cells.items():
            n_items = part_cells.shared["measured"].shape[1]
            measured = part_cells.shared["measured"].sum() / n_items
            row = {
                "part": part,
                "period": f"{days[starts[part]].date()} to {days[ends[part] - 1].date()}.",
                "items": n_items,
                "days": ends[part] - starts[part],
                "units_per_day": float(part_cells.shared["demand"].sum() / measured),
            }
            for pattern in PATTERNS:
                row[f"share_{pattern}"] = float((labels[part] == pattern).mean())
            rows.append(row)
        tables["stores"] = pd.DataFrame(rows)
        tables["prices"] = pd.DataFrame(
            [
                stores.price_check(
                    subset,
                    validation.test_end,
                    horizon,
                    int(config["forecast"].get("ml_train_days", 728)),
                )
            ]
        )
        under_limit = stores.limit_tables(folder)
        grid_file = folder / "validation_constrained_cells.npz"
        if under_limit is not None and grid_file.is_file():
            limit_meta[name] = constrained.load_grid(grid_file).meta
            tables.update(under_limit)
        elif name != home:
            left_out.append(
                f"`{name}` was not run under a limit: `invopt constrained --store {name}`."
            )
        by_store[name] = tables
    if home not in by_store:
        raise FileNotFoundError(
            f"No results for {home}. Run `invopt backtest --ml --validation` and "
            "`invopt backtest --ml --holdout` first."
        )
    # A store whose limits were set otherwise than the first store's does not stand next to it.
    shared = [key for key in CONSTRAINED_SETTINGS if key not in ("bases", "program")]
    for name in [name for name in limit_meta if name != home]:
        if home not in limit_meta or any(
            limit_meta[name].get(key) != limit_meta[home].get(key) for key in shared
        ):
            for table in ("runs", "differences"):
                del by_store[name][table]
            left_out.append(
                f"The runs of `{name}` under a limit were made with other settings than those "
                f"of `{home}` and are left out of section 6."
            )
    tables = stores.collect(by_store)
    reports_dir = Path(config["output"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(reports_dir / f"stores_{name}.csv", index=False)
    limits = list((config.get("capacity") or {}).get("limits", ["units", "value"]))
    report = stores.write_report(
        reports_dir / "stores.md",
        tables,
        {
            "home": home,
            "stores": list(by_store),
            "reference": reference,
            "methods": methods,
            "fill_rates": [float(rate) for rate in settings["fill_rates"]],
            "cost_ratio": ratio,
            "segment_level": segment_level,
            "patterns": list(PATTERNS),
            "n_boot": boot[0],
            "confidence": boot[2],
            "limit": limits[0],
            "left_out": left_out,
        },
    )
    return report, tables, left_out


CENSORED_OPTIONS = {
    "methods": ["tsb_negbin", "ma_negbin"],
    "arms": list(CENSORED_ARMS),
    "ml_methods": ["lgbm_negbin"],
    "ml_arms": list(CENSORED_ML_ARMS),
    "service_levels": None,
    "part_level": None,
    "workers": 1,
}
CENSORED_STEMS = {"validation": "validation", "holdout": "holdout"}


def run_censored(
    config: dict, holdout: bool = False, echo=None, ml: bool = False
) -> tuple[CellSums, dict]:
    """Run the forecasters of ``censored.methods`` in a closed loop, under every arm.

    Each forecast is made on its day from what the forecaster's own orders let the store
    sell before (``invopt.policy.closed_loop``), at every service level of the backtest.
    The arms of ``censored.arms`` say what a forecaster is shown and how it reads it; the
    ``oracle`` arm is shown the demand and is the backtest. By default the validation part
    is run, with ``holdout`` the test period: use that for final results only. ``workers``
    runs several of them side by side. ``echo`` is called with a line per method and arm.

    With ``ml`` the machine learning methods of ``censored.ml_methods`` are added, under
    the arms of ``censored.ml_arms``. Each is fitted once per run, on the days before the
    period, and is not fitted again on what it sold.

    Returns the totals by week and item, one entry per method and arm, and what the runs
    were made under.
    """
    subset = data.load_m5(
        config["data"]["raw_dir"],
        store_id=config["data"]["store_id"],
        cat_id=config["data"]["cat_id"],
    )
    options = {**CENSORED_OPTIONS, **(config.get("censored") or {})}
    sim_cfg = config["simulation"]
    n_days = subset.demand.shape[0]
    fold = _validation_fold(config, n_days)
    if holdout:
        fold = backtest_folds(config, n_days, holdout=True)[0]
    world = censored.World(
        History.from_subset(subset, end=fold.test_end),
        fold,
        config["forecast"],
        lead_time=int(sim_cfg["lead_time"]),
        review_period=int(sim_cfg["review_period"]),
        warmup_days=int(config.get("backtest", {}).get("warmup_days", 0)),
    )
    levels = options.get("service_levels") or config["forecast"]["service_levels"]
    taus = sorted(float(tau) for tau in levels)
    ml_methods = list(options["ml_methods"] or []) if ml else []
    ml_arms = list(options["ml_arms"] or CENSORED_ML_ARMS) if ml_methods else []
    cells = censored.run_grid(
        world,
        options["methods"],
        options["arms"],
        taus,
        int(options["workers"]),
        echo,
        ml_methods=ml_methods,
        ml_arms=ml_arms or None,
    )
    dates = subset.demand.index
    meta = {
        "part": "holdout" if holdout else "validation",
        "first_day": str(dates[fold.test_start].date()),
        "last_day": str(dates[fold.test_end - 1].date()),
        "days": fold.n_days,
        "warmup_days": world.warmup_days,
        "lead_time": world.lead_time,
        "review_period": world.review_period,
        "methods": list(options["methods"]),
        "arms": list(options["arms"]),
        "ml_methods": ml_methods,
        "ml_arms": ml_arms,
        "service_levels": taus,
        "items": int(subset.demand.shape[1]),
    }
    return cells, meta


def run_censored_report(config: dict) -> tuple[Path, dict[str, dict[str, pd.DataFrame]]]:
    """Write ``censored.md`` and its tables from the kept totals of `invopt censored`.

    No run is made. Costs, the replicates and the fill rates come from the config
    (``costs``, ``compare``), so a change of costs needs this step only. Each run is read
    at the service level that is cheapest on the validation part; the test period takes
    those levels when both parts hold the same runs.

    When matplotlib is installed it also draws ``figures/censored.png``: the test period
    when it was run, the validation part otherwise.

    Returns the path of the report and the tables of each part.
    """
    reports_dir = Path(config["output"]["reports_dir"])
    options = {**CENSORED_OPTIONS, **(config.get("censored") or {})}
    cost_cfg, settings, sim_cfg = config["costs"], config.get("compare", {}), config["simulation"]
    costs = {
        "holding_rate_per_day": float(cost_cfg["holding_rate_per_day"]),
        "stockout_margin": float(cost_cfg["stockout_margin"]),
    }
    boot = {
        "n_boot": int(settings.get("n_boot", 2000)),
        "seed": int(settings.get("seed", 0)),
        "confidence": float(settings.get("confidence", 0.95)),
    }
    tables: dict[str, dict[str, pd.DataFrame]] = {}
    metas: dict[str, dict] = {}
    validation: tuple[tuple, dict] | None = None
    for part, stem in CENSORED_STEMS.items():
        files = (reports_dir / f"{stem}_censored_cells.npz", reports_dir / f"{stem}_censored.json")
        if not all(file.is_file() for file in files):
            continue
        cells = load_cells(files[0])
        meta = json.loads(files[1].read_text(encoding="utf-8"))
        chosen = censored.chosen_levels(cells, **costs)
        chosen_on = "this part"
        if part == "validation":
            validation = (cells.taus, chosen)
        elif validation and validation[0] == cells.taus and set(validation[1]) == set(chosen):
            chosen, chosen_on = validation[1], "the validation part"
        level = options.get("part_level")
        if level is None:
            level = constrained.interval_level(
                **costs,
                lead_time=int(sim_cfg["lead_time"]),
                review_period=int(sim_cfg["review_period"]),
            )
        level = min(cells.taus, key=lambda tau: abs(tau - float(level)))
        tables[part] = censored.analyse(
            cells,
            **costs,
            **boot,
            reference=settings.get("reference"),
            fill_rates=[float(rate) for rate in settings.get("fill_rates", [0.90, 0.95])],
            chosen=chosen,
        )
        metas[part] = {**meta, **boot, "part_level": level, "chosen_on": chosen_on}
    if not tables:
        raise FileNotFoundError(
            f"No closed-loop totals in {reports_dir}. Run `invopt censored` first."
        )
    report = censored.write_report(tables, metas, reports_dir / "censored.md")
    for name in next(iter(tables.values())):
        joined = pd.concat(
            [part_tables[name].assign(part=part) for part, part_tables in tables.items()]
        )
        joined.to_csv(reports_dir / f"censored_{name}.csv", index=False)
    shown = "holdout" if "holdout" in tables else next(iter(tables))
    try:
        censored.plot_report(
            tables[shown]["best"],
            reports_dir / "figures" / "censored.png",
            metas[shown],
            "Test period" if shown == "holdout" else "Validation part",
        )
    except ImportError:
        pass  # no matplotlib: the report and its tables are complete without the figure
    return report, tables


def _print_backtest(result: BacktestResult, fold_table: pd.DataFrame) -> None:
    """Print the fold dates and the headline tables: all folds together, all items."""
    which = POOLED if len(fold_table) > 1 else fold_table["fold"].iloc[0]
    forecast = result.forecast[result.forecast["fold"] == which]
    decision = result.decision[result.decision["fold"] == which]
    overall = decision[decision["segment"] == "all"].drop(columns=["fold", "segment"])
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(fold_table.to_string(index=False))
        print(f"\nForecast, {which}: coverage by segment and quantile level")
        print(
            forecast.pivot(index=["method", "segment"], columns="tau", values="coverage")
            .round(3)
            .to_string()
        )
        print(f"\nForecast, {which}: pinball loss by segment and quantile level")
        print(
            forecast.pivot(index=["method", "segment"], columns="tau", values="pinball_loss")
            .round(3)
            .to_string()
        )
        print(f"\nDecision, {which}, all items")
        print(overall.round(3).to_string(index=False))


def run_m5_side_evaluation(
    config: dict, all_stores: bool = False, ml: bool = False
) -> pd.DataFrame:
    """Score 28-day daily forecasts the M5 way on the last 28 days of the data.

    With ``all_stores`` the whole dataset is used and all twelve M5 levels are scored;
    otherwise the store and category of the config, where the levels that coincide are
    counted once. With ``ml`` the daily LightGBM is scored next to the simple forecasts.

    Returns one row per method and level, plus a row with level ``all`` for each method.
    """
    data_cfg = config["data"]
    subset = data.load_m5(
        data_cfg["raw_dir"],
        store_id=None if all_stores else data_cfg["store_id"],
        cat_id=None if all_stores else data_cfg["cat_id"],
    )
    settings = None
    if ml:
        forecast_cfg = config["forecast"]
        settings = {
            "train_days": int(forecast_cfg.get("ml_train_days", 728)),
            "quantile_train_days": config.get("m5", {}).get("quantile_train_days"),
            "max_rows": int(config.get("m5", {}).get("max_rows", 1_000_000)),
            "seed": int(forecast_cfg.get("ml_seed", 0)),
            "n_jobs": forecast_cfg.get("ml_threads"),
        }
    return m5_side_evaluation(subset, settings)


def m5_side_evaluation(subset: data.M5Subset, ml_settings: dict | None = None) -> pd.DataFrame:
    """Score every daily forecaster on the last 28 days of ``subset``.

    Point forecasts are made per series and summed up the hierarchy for WRMSSE. Quantile
    forecasts are made at every level for WSPL.

    Args:
        subset: The data. Its last 28 days are scored and never shown to a forecaster.
        ml_settings: Keyword arguments of ``lgbm_daily`` (``train_days``, ``max_rows``,
            ``seed``, ``n_jobs``, ``params``), and ``quantile_train_days`` for the quantile
            models, where None is every day. None leaves the LightGBM methods out.
    """
    demand, items = subset.demand, subset.items
    horizon = m5_score.HORIZON
    test_start = demand.shape[0] - horizon
    if test_start < 2 * horizon:
        raise ValueError("Not enough history before the last 28 days.")
    train, test = demand.iloc[:test_start], demand.iloc[test_start:]
    prices = subset.prices.iloc[test_start - horizon : test_start]
    values = demand.to_numpy()
    levels = m5_score.distinct_levels(items)

    frames = []
    point = {
        "seasonal_naive": seasonal_naive_daily(values, test_start, horizon),
        "weekday_mean": weekday_mean_daily(values, test_start, horizon),
    }
    by_level = {
        "weekday_quantile": m5_score.forecast_levels(
            train,
            items,
            lambda history: weekday_quantile_daily(
                history, history.shape[0], horizon, m5_score.QUANTILES
            ),
            levels,
        )
    }
    if ml_settings is not None:
        point["lgbm_daily"], by_level["lgbm_quantile_daily"] = _m5_lgbm(
            subset, levels, test_start, horizon, ml_settings
        )
    for name, forecast in point.items():
        frame = pd.DataFrame(forecast, index=test.index, columns=test.columns)
        score, table = m5_score.wrmsse(train, test, frame, prices, items, levels)
        frames.append(_m5_rows(name, "wrmsse", score, table))
    for name, quantiles in by_level.items():
        score, table = m5_score.wspl(train, test, quantiles, prices, items)
        frames.append(_m5_rows(name, "wspl", score, table))
    return pd.concat(frames, ignore_index=True)


def _m5_lgbm(
    subset: data.M5Subset, levels: dict, test_start: int, horizon: int, settings: dict
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Daily LightGBM forecasts: points per series, and quantiles at every level.

    The models are given the days before ``test_start`` only, and the calendar. Price is
    used where a series is a single item; a sum of items has no one price. The quantile
    models are fitted per level, and a level with one series has only as many different
    target days as there are training days, so they take a longer history than the points.
    """
    settings = dict(settings)
    quantile_days = settings.pop("quantile_train_days", None)
    quantile_settings = {**settings, "train_days": int(quantile_days or test_start)}
    items = subset.items
    train = subset.demand.iloc[:test_start]
    # Only the dates and the calendar are read here, for every day including the scored ones.
    days = History(subset.demand.to_numpy(), None, subset.demand.index, subset.calendar, items)
    day_features, _ = calendar_features(days)
    prices = None if subset.prices is None else subset.prices.to_numpy(dtype=float)[:test_start]

    def attributes(keys: tuple[str, ...] | None) -> np.ndarray | None:
        table = m5_score.group_attributes(items, keys)
        return table.to_numpy(dtype=float) if table.shape[1] else None

    point = lgbm_daily(
        train.to_numpy(dtype=float),
        test_start,
        horizon,
        day_features=day_features,
        series_features=attributes(None),
        prices=prices,
        **settings,
    )
    quantiles = {}
    for level, keys in levels.items():
        totals = aggregate_level(train, items, keys).to_numpy(dtype=float)
        level_prices = None
        if prices is not None and totals.shape[1] == len(items):  # every group is one series
            level_prices = prices[:, np.argsort(m5_score.group_codes(items, keys), kind="stable")]
        quantiles[level] = lgbm_quantile_daily(
            totals,
            test_start,
            horizon,
            m5_score.QUANTILES,
            day_features=day_features,
            series_features=attributes(keys),
            prices=level_prices,
            **quantile_settings,
        )
    return point, quantiles


def _m5_rows(method: str, measure: str, score: float, table: pd.DataFrame) -> pd.DataFrame:
    """Per-level scores of one method, with the overall score as a first row."""
    overall = pd.DataFrame(
        {
            "level": ["all"],
            "defined_by": [f"mean of {len(table)} levels"],
            "n_series": [int(table["n_series"].sum())],
            "n_unscored": [int(table["n_unscored"].sum())],
            "score": [score],
        }
    )
    rows = pd.concat([overall, table.reset_index()], ignore_index=True)
    rows.insert(0, "measure", measure)
    rows.insert(0, "method", method)
    return rows


def run_agent(config: dict, args: argparse.Namespace) -> None:
    """The advisor on the command line: the fixed rule for an item, or the agent."""
    from invopt.agent import loop, replay, tools
    from invopt.agent.workspace import ToolError, Workspace

    workspace = Workspace.from_config(config, allow_test=args.final_report)
    if args.item:
        target, value = "cost_ratio", args.cost_ratio
        if args.fill_rate is not None:
            target, value = "fill_rate", args.fill_rate
        try:
            print(tools.describe_advice(tools.advise(workspace, args.item, target, value)))
        except ToolError as error:
            raise SystemExit(str(error)) from error
        return
    try:
        session = loop.Session(workspace, loop.make_client(), loop.Settings.from_config(config))
    except loop.AgentError as error:
        raise SystemExit(str(error)) from error

    def show(event: dict) -> None:
        if event["type"] not in ("user", "text"):
            print("\n".join(replay.describe(event, result_chars=300)), flush=True)

    questions = [args.ask] if args.ask else iter(lambda: input("\nYou: ").strip(), "")
    if not args.ask:
        print("Ask the advisor. An empty line ends the session.")
    try:
        for question in questions:
            print("\nAdvisor: ", end="", flush=True)
            session.ask(
                question, on_event=show, on_text=lambda text: print(text, end="", flush=True)
            )
            print()
    except (EOFError, KeyboardInterrupt):
        print()
    except loop.AgentError as error:
        print(f"\n{error}")
    # A session in which the client failed is kept too: the error is part of the record.
    if session.answered or any(event["type"] == "error" for event in session.events):
        folder = Path(config["output"]["reports_dir"]) / "agent_sessions"
        print("\n" + "\n".join(replay.summary(session.transcript())))
        print(f"\nCost ${session.cost_usd:.4f}. Session saved to {session.save(folder)}")


def run_agent_eval(config: dict, args: argparse.Namespace) -> None:
    """The behaviour benchmark of the advisor: check the cases, run them, score, report.

    With no `--max-usd` no model is called: the cases are checked against the data, the
    rule is run, and the report is written from the runs that are saved.
    """
    from invopt.agent import benchmark, loop
    from invopt.agent.workspace import Workspace

    workspace = Workspace.from_config(config, allow_test=False)
    settings = loop.Settings.from_config(config)
    try:
        cases = [case for case in benchmark.load_cases(args.cases) if case.set == args.set]
        if not cases:
            raise benchmark.CaseError(f"No case of the {args.set} set in {args.cases}.")
        unknown = sorted(set(args.only or []) - {case.id for case in cases})
        if unknown:
            raise benchmark.CaseError(f"No case {', '.join(unknown)} in the {args.set} set.")
        # Every figure of every case has to be one the tools give, before anything is paid.
        for case in cases:
            benchmark.expected_records(workspace, case)
    except benchmark.CaseError as error:
        raise SystemExit(str(error)) from error
    version = benchmark.version_of(workspace, settings, cases)
    reports = Path(config["output"]["reports_dir"])
    folder = reports / "agent_evaluation" / args.set / version
    systems = args.systems or list(benchmark.SYSTEMS)
    agents = [system for system in systems if system != "rule"]
    # The version and the report are of the whole set; --only picks what is run now.
    chosen = [case for case in cases if not args.only or case.id in args.only]
    print(
        f"{len(chosen)} cases of the {args.set} set, version {version}. "
        f"Up to {len(chosen) * len(agents) * args.repeats} sessions of an agent"
        + (f", stopped at ${args.max_usd:.2f}." if args.max_usd else ": none, no --max-usd given.")
    )
    try:
        done = benchmark.run_cases(
            workspace,
            chosen,
            folder,
            settings,
            systems=systems,
            repeats=args.repeats,
            max_usd=args.max_usd,
            make_client=loop.make_client if args.max_usd else None,
        )
    except loop.AgentError as error:
        raise SystemExit(str(error)) from error
    runs = benchmark.score_folder(workspace, cases, folder)
    name = "agent_evaluation" if args.set == "frozen" else f"agent_evaluation_{args.set}"
    about = {
        "set": args.set,
        "version": version,
        "cases_hash": benchmark.cases_hash(cases),
        "model": settings.model,
        "effort": settings.effort,
        "max_usd": args.max_usd,
        **done,
    }
    table = runs.drop(columns=["answer"], errors="ignore")
    # The report of a version lies next to its sessions. The report of the set in the
    # reports folder is the one that is quoted: a version no agent has run yet (a new
    # prompt, a new case, checked with no `--max-usd`) does not take its place.
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "runs.csv", index=False)
    report = benchmark.write_report(runs, cases, folder / "report.md", about)
    quoted = reports / f"{name}.md"
    of_an_agent = not runs.empty and bool((runs["system"] != "rule").any())
    if of_an_agent or not quoted.is_file():
        table.to_csv(reports / f"{name}.csv", index=False)
        report = benchmark.write_report(runs, cases, quoted, about)
    else:
        print(f"No agent has run version {version}: {quoted} is kept as it is.")
    print(
        f"Ran {done['ran']}, kept {done['kept']} from before, left out {done['left_out']}. "
        f"Spent ${done['spent_usd']:.2f}. Sessions in {folder}."
    )
    if not runs.empty:
        for system, part in runs.groupby("system", sort=False):
            print(f"  {system}: {int(part['passed'].sum())} of {len(part)} runs pass")
    print(f"Wrote {report}")


def run_app(config_path: str, final_report: bool = False) -> int:
    """Open the browser page of the advisor. Returns the exit code of Streamlit."""
    import importlib.util
    import os
    import subprocess
    import sys

    if importlib.util.find_spec("streamlit") is None:
        raise SystemExit('The app needs Streamlit: pip install -e ".[agent]"')
    page = Path(__file__).parent / "agent" / "app.py"
    env = {**os.environ, "INVOPT_CONFIG": str(config_path)}
    env["INVOPT_FINAL_REPORT"] = "1" if final_report else ""
    # On this machine only: the page can spend the credentials it finds.
    command = [sys.executable, "-m", "streamlit", "run", str(page), "--server.address", "localhost"]
    return subprocess.run(command, env=env).returncode


SERVING_COMMANDS = ("train", "predict", "replenish", "monitor")


def run_serving(config: dict, args: argparse.Namespace) -> bool:
    """One of the commands of ``invopt.serving``. True when a monitoring report has failed.

    Bundles are kept in ``--model-dir``, else in ``serving.model_dir``; outputs go to
    ``serving`` under the reports folder. With ``--synthetic`` both lie under the
    synthetic reports. Only `train` fits a model.
    """
    model_dir, out_dir = serving.serving_dirs(config, args.synthetic, args.model_dir)
    if args.command == "train":
        bundle = serving.run_train(config, args.model, args.cutoff, model_dir)
        training = bundle.manifest["training"]
        print(f"Bundle {bundle.id} of {bundle.model} written to {bundle.path}")
        print(
            f"Trained on windows from {training['first_day']} to {training['last_day']}; "
            f"forecasts from {training['cutoff']} on."
        )
    elif args.command == "predict":
        path, summary = serving.run_predict(config, model_dir, out_dir, args.date, args.bundle)
        print(
            f"Forecast of {summary['date']} for {summary['items']} items from bundle "
            f"{summary['bundle_id']}, no fit ({summary['seconds']} s). Saved to {path}"
        )
    elif args.command == "replenish":
        if args.capacity is None:
            raise serving.ServingError("`invopt replenish` needs --capacity, the limit of the day.")
        path, summary = serving.run_replenish(
            config,
            model_dir,
            out_dir,
            args.capacity,
            args.date,
            args.stock,
            args.rule,
            args.capacity_in,
            args.assume_zero,
            args.bundle,
        )
        totals, limit = summary["totals"], summary["limit"]
        print(
            f"Orders of {summary['date']} by {summary['rule']} under {limit['per_day']:g} "
            f"{limit['unit']} (stock from {summary['stock_from']}): {totals['order_units']} of "
            f"{totals['wanted_units']} units wanted, {summary['items_cut']} of "
            f"{summary['items']} items cut. Saved to {path}"
        )
    else:
        path, report = serving.run_monitor(
            config, model_dir, out_dir, args.date, args.window, args.bundle
        )
        print(serving.format_monitor(report))
        print(f"Saved to {path}")
        return report["status"] == "fail"
    return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="invopt", description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=[
            "download",
            "synthetic",
            "run",
            "backtest",
            "tune",
            "compare",
            "frontier",
            "constrained",
            "stores",
            "censored",
            "m5",
            "agent",
            "agent-eval",
            "app",
            *SERVING_COMMANDS,
        ],
    )
    parser.add_argument(
        "--ml",
        action="store_true",
        help="backtest: add the machine learning methods; each is fitted once per fold. "
        "m5: add the daily LightGBM. censored: add the methods of censored.ml_methods, "
        "each fitted once per run, before the period.",
    )
    parser.add_argument(
        "--conformal",
        action="store_true",
        help="backtest: add the conformal methods; each calibrates one of the other methods.",
    )
    parser.add_argument(
        "--methods", nargs="+", default=None, help="tune: only these methods, by name."
    )
    parser.add_argument("--trials", type=int, default=None, help="tune: settings per method.")
    parser.add_argument(
        "--validation",
        action="store_true",
        help="backtest: score the whole validation part as one fold, as `invopt tune` does.",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="backtest: score the final hold-out period instead of the validation folds. "
        "constrained, censored: run the hold-out period instead of the validation part.",
    )
    parser.add_argument(
        "--program",
        action="store_true",
        help="constrained: first plan the orders of the program over scenarios and of "
        "perfect foresight, and keep them. Slow: one program per day of the period.",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="backtest: run a scenario of the config, such as another lead time. "
        "Results go to scenarios/NAME under the reports folder.",
    )
    parser.add_argument(
        "--store",
        default=None,
        help="backtest, compare, frontier, constrained: the same command on a store of "
        "`stores.check`, with every procedure of the config as it is and the methods cut to "
        "the reduced comparison. Results go to stores/NAME under the reports folder.",
    )
    parser.add_argument(
        "--all-stores",
        action="store_true",
        help="m5: score every store and category on all twelve M5 levels.",
    )
    parser.add_argument(
        "--item", default=None, help="agent: recommend for this item by the fixed rule, no model."
    )
    parser.add_argument(
        "--fill-rate", type=float, default=None, help="agent --item: aim at this fill rate."
    )
    parser.add_argument(
        "--cost-ratio",
        type=float,
        default=None,
        help="agent --item: a lost unit over a day of holding, in place of the config's.",
    )
    parser.add_argument(
        "--ask",
        default=None,
        help="agent: one question for the agent on the Claude API. Needs credentials "
        "(`ant auth login` or ANTHROPIC_API_KEY) and is billed to that account.",
    )
    parser.add_argument("--replay", default=None, help="agent: play back a saved session file.")
    parser.add_argument(
        "--cases", default="tests/agent_cases.yaml", help="agent-eval: the file of cases."
    )
    parser.add_argument(
        "--set",
        default="development",
        choices=["development", "frozen"],
        help="agent-eval: the set of cases. The frozen set is run once per version of the "
        "prompt, the tools and the cases, and is the one that is reported.",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=None,
        choices=["rule", "agent", "agent_validated"],
        help="agent-eval: which systems to run. Default: all three.",
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="agent-eval: runs of an agent per case."
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=0.0,
        help="agent-eval: stop starting sessions once this call has spent so much. Checked "
        "between model calls. Without it no model is called and nothing is billed.",
    )
    parser.add_argument(
        "--only", nargs="+", default=None, help="agent-eval: only these cases, by id."
    )
    parser.add_argument(
        "--final-report",
        action="store_true",
        help="agent, app: unlock the test period. For reported results only.",
    )
    parser.add_argument(
        "--model", default=None, help="train: the method to fit and keep. Default: serving.model."
    )
    parser.add_argument(
        "--cutoff",
        default=None,
        help="train: the first day the model does not see, YYYY-MM-DD. Default: the first "
        "of the last `simulation.test_days` days.",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="train, predict, replenish, monitor: the folder of the bundles. Default: "
        "serving.model_dir, and with --synthetic a folder under the synthetic reports.",
    )
    parser.add_argument(
        "--bundle",
        default=None,
        help="predict, replenish, monitor: the folder of one bundle. Default: the one "
        "written last in the folder of the bundles.",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="predict, replenish: the day to forecast or to order on, YYYY-MM-DD, from the "
        "cutoff of the bundle on. monitor: the day after the window. Default: the day "
        "after the last on record.",
    )
    parser.add_argument(
        "--capacity", type=float, default=None, help="replenish: the limit on the day's orders."
    )
    parser.add_argument(
        "--capacity-in",
        default="units",
        choices=list(constrained.LIMITS),
        help="replenish: what the limit counts, units or their value.",
    )
    parser.add_argument(
        "--stock",
        default=None,
        help="replenish: a CSV with item_id, on_hand and on_order. Without it the stock is "
        "that of a simulated replay of the days before.",
    )
    parser.add_argument(
        "--assume-zero",
        action="store_true",
        help="replenish --stock: an item with no row has no stock, and a row for an item "
        "the data does not have is left out. Without it both are errors.",
    )
    parser.add_argument(
        "--rule",
        default="marginal",
        choices=list(serving.RULES),
        help="replenish: how the limit is shared, a rule of invopt.policy.allocate.",
    )
    parser.add_argument(
        "--window", type=int, default=None, help="monitor: days before the date. Default: 28."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to a YAML config file.")
    parser.add_argument("--n-items", type=int, default=30, help="Synthetic data: number of items.")
    parser.add_argument("--n-days", type=int, default=364, help="Synthetic data: number of days.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="synthetic: replace synthetic data that is already there. Files that are not "
        "synthetic are never replaced.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Any command that reads data: read the files of `invopt synthetic` "
        "(data.synthetic_dir) and write to the `synthetic` folder under the reports.",
    )
    args = parser.parse_args(argv)
    if args.command == "agent" and args.replay:
        from invopt.agent import replay

        replay.play(args.replay)
        return
    if args.command == "app":
        raise SystemExit(run_app(args.config, args.final_report))
    config = load_config(args.config)
    if args.synthetic:
        if args.command in ("download", "synthetic"):
            parser.error(f"--synthetic does not go with `{args.command}`.")
        config = apply_synthetic(config)
    raw_dir = config["data"]["raw_dir"]
    if args.store:
        if args.command not in ("backtest", "compare", "frontier", "constrained"):
            parser.error(f"--store does not go with `{args.command}`.")
        if args.scenario or args.program:
            parser.error("--store runs the default scenario and the rules, not a program.")
        config = apply_store(config, args.store)

    if args.command == "download":
        print(f"M5 files are in {data.download_m5(raw_dir)}")
    elif args.command == "synthetic":
        try:
            path = data.make_synthetic_m5(
                synthetic_dir(config),
                n_items=args.n_items,
                n_days=args.n_days,
                overwrite=args.overwrite,
            )
        except FileExistsError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Synthetic M5-style files written to {path}")
        print("Add `--synthetic` to a command to run it on them, for example:")
        print("  invopt run --synthetic")
    elif args.command == "backtest":
        if args.scenario:
            config = apply_scenario(config, args.scenario)
        result, fold_table = run_backtest(
            config,
            holdout=args.holdout,
            ml=args.ml,
            validation=args.validation,
            conformal=args.conformal,
        )
        reports_dir = Path(config["output"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        stem = "holdout" if args.holdout else "validation" if args.validation else "backtest"
        result.forecast.to_csv(reports_dir / f"{stem}_forecast.csv", index=False)
        result.decision.to_csv(reports_dir / f"{stem}_decision.csv", index=False)
        keep_previous(reports_dir / f"{stem}_cells.npz", result.cells.methods)
        save_cells(result.cells, reports_dir / f"{stem}_cells.npz")
        _print_backtest(result, fold_table)
        print(f"\nSaved to {reports_dir / stem}_forecast.csv and {stem}_decision.csv")
    elif args.command == "tune":
        trials, best = run_tune(config, methods=args.methods, n_trials=args.trials)
        shown = ["method", "trial", "mean_pinball", "lowest_cost", "seconds", "params"]
        with pd.option_context("display.width", 250, "display.max_colwidth", 150):
            print(trials[shown].round(4).to_string(index=False))
        print(f"\nBest settings written to {config['tuning']['params_file']}")
    elif args.command == "compare":
        parts, report, figure = run_compare(config)
        shown = ["pinball", "pinball_lower", "pinball_upper", "cost", "cost_lower", "cost_upper"]
        shown += ["cost_level", "fill_rate"]
        with pd.option_context("display.width", 200, "display.max_columns", None):
            for part, table in parts.items():
                print(f"\n{part}")
                print(table[shown].round(4).to_string())
        print(f"\nSaved to {report}" + (f" and {figure}" if figure else ""))
    elif args.command == "frontier":
        report, figures = run_frontier(config)
        print(f"Saved to {report}")
        for figure in figures.values():
            print(f"  and {figure}")
    elif args.command == "constrained":
        if args.program:
            print("Planning the orders of the program arms:", flush=True)
            runs, _ = run_program(
                config, holdout=args.holdout, echo=lambda line: print(line, flush=True)
            )
            print(f"Kept {len(runs)} planned runs.")
        table, cells = run_constrained(config, holdout=args.holdout)
        used = cells.meta
        if used.get("program_left_out"):
            print(
                "The planned runs on file were made under other settings and are left out. "
                "`invopt constrained --program` makes them again."
            )
        reports_dir = Path(config["output"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        stem = CONSTRAINED_STEMS[used["part"]]
        out_path = reports_dir / f"{stem}_constrained.csv"
        table.to_csv(out_path, index=False)
        constrained.save_grid(cells, reports_dir / f"{stem}_constrained_cells.npz")
        print(
            f"Service level with no limit: {used['target']:.4f}. The limit is theta times what "
            f"{used['reference']} orders per day on validation with no limit: "
            + ", ".join(f"{base:,.1f} in {kind}" for kind, base in used["bases"].items())
        )
        free = table[table["arm"] == "no_limit"].set_index(["limit", "method"])
        shown = ["fill_rate", "total_cost", "asked_over_base", "asked_peak_over_base"]
        limited = table[table["arm"] != "no_limit"]
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print("\nNo limit")
            print(free[shown].round(3).to_string())
            for name in ("fill_rate", "total_cost", "binding_days"):
                print(f"\n{name} by theta")
                print(
                    limited.pivot(index=["limit", "method", "arm"], columns="theta", values=name)
                    .sort_index(axis=1, ascending=False)
                    .round(3)
                    .to_string()
                )
        print(f"\nSaved to {out_path}")
        report, figures, left_out = run_constrained_report(config, used["part"])
        for note in left_out:
            print(note)
        print(f"Report with intervals: {report}")
        for figure in figures.values():
            print(f"  and {figure}")
    elif args.command == "stores":
        report, tables, left_out = run_stores(config)
        for note in left_out:
            print(note)
        shown = ["store", "part", "method", "target", "level", "stock_value_vs_reference"]
        shown += ["stock_value_vs_reference_lower", "stock_value_vs_reference_upper"]
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print("\nStock for the same fill rate, against the reference (%)")
            print(tables["matched"][shown].round(3).to_string(index=False))
        print(f"\nSaved to {report}")
    elif args.command == "censored":
        print("Closed-loop runs. Fill rate at each service level:", flush=True)
        cells, meta = run_censored(
            config, holdout=args.holdout, echo=lambda line: print(line, flush=True), ml=args.ml
        )
        reports_dir = Path(config["output"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        stem = CENSORED_STEMS[meta["part"]]
        keep_previous(
            reports_dir / f"{stem}_censored_cells.npz",
            cells.methods,
            reports_dir / f"{stem}_censored.json",
        )
        save_cells(cells, reports_dir / f"{stem}_censored_cells.npz")
        (reports_dir / f"{stem}_censored.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        report, tables = run_censored_report(config)
        shown = ["method", "arm", "level", "fill_rate", "cost", "cost_vs_oracle"]
        shown += ["cost_vs_oracle_lower", "cost_vs_oracle_upper"]
        best = tables[meta["part"]]["best"]
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print("\nEach run at its cheapest service level")
            print(best[[name for name in shown if name in best]].round(3).to_string(index=False))
        print(f"\nSaved to {reports_dir / stem}_censored_cells.npz")
        print(f"Report with intervals: {report}")
    elif args.command in SERVING_COMMANDS:
        try:
            failed = run_serving(config, args)
        except serving.ServingError as exc:
            raise SystemExit(str(exc)) from exc
        if failed:
            raise SystemExit(1)
    elif args.command == "agent-eval":
        run_agent_eval(config, args)
    elif args.command == "agent":
        run_agent(config, args)
    elif args.command == "m5":
        results = run_m5_side_evaluation(config, all_stores=args.all_stores, ml=args.ml)
        reports_dir = Path(config["output"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_all_stores" if args.all_stores else ""
        out_path = reports_dir / f"m5_side_evaluation{suffix}.csv"
        results.to_csv(out_path, index=False)
        core = ["method", "measure", "level", "defined_by", "n_series", "n_unscored", "score"]
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(results[core].round(3).to_string(index=False))
        print(f"\nSaved to {out_path}")
    else:
        results = run_baseline(config)
        reports_dir = Path(config["output"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_path = reports_dir / "baseline_results.csv"
        results.to_csv(out_path, index=False)
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(results.round(3).to_string(index=False))
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
