import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import cli, data, tune
from invopt.backtest import make_folds
from invopt.forecast import ML_METHODS
from invopt.forecast.ml import default_params

REPO_ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "lead_time": 2,
    "taus": (0.8, 0.95),
    "holding_rate_per_day": 0.001,
    "stockout_margin": 0.3,
}


def write_config(tmp_path: Path, raw_dir: Path, **backtest_settings) -> tuple[dict, Path]:
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw_dir)
    config["simulation"]["test_days"] = 28
    config["backtest"].update(backtest_settings)
    config["forecast"].pop("ml_params", None)
    config["forecast"]["ml_train_days"] = 150
    config["tuning"]["params_file"] = str(tmp_path / "tuned.yaml")
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config, path


@pytest.mark.parametrize("name", sorted(ML_METHODS))
def test_candidates_start_from_the_default_and_do_not_repeat(name):
    model, route = ML_METHODS[name]
    trials = tune.candidates(model, route, n_trials=10, seed=3)

    assert trials[0] == default_params(model, route)
    assert len({json.dumps(trial, sort_keys=True) for trial in trials}) == len(trials)
    assert trials == tune.candidates(model, route, n_trials=10, seed=3)
    assert all(set(trial) == set(trials[0]) for trial in trials)
    space = tune.search_space(model, route)
    for trial in trials[1:]:
        for key, spec in space.items():
            if isinstance(spec, tuple):
                assert spec[1] <= trial[key] <= spec[2], (key, trial[key])
            else:
                assert trial[key] in spec, (key, trial[key])
    if model not in ("ridge", "lasso", "glm"):  # those have a grid of seven values
        assert len(trials) == 10
        assert trials[1:] != tune.candidates(model, route, n_trials=10, seed=4)[1:]


def test_candidates_stop_when_a_grid_is_used_up():
    trials = tune.candidates("glm", "negbin", n_trials=50)
    assert len(trials) == len(tune.SEARCH_SPACES["glm"]["alpha"])
    assert tune.candidates("glm", "negbin", n_trials=1) == [default_params("glm", "negbin")]
    with pytest.raises(ValueError, match="n_trials"):
        tune.candidates("glm", "negbin", n_trials=0)


def test_validation_fold_runs_from_the_first_fold_to_the_holdout():
    folds = make_folds(1941)
    fold = tune.validation_fold(1941)

    assert fold.test_start == folds[0].test_start == 1549
    assert fold.test_end == fold.score_end == 1941 - 84
    short = tune.validation_fold(
        300, n_folds=3, fold_days=14, step_days=28, holdout_days=28, min_train_days=100
    )
    assert (short.test_start, short.test_end) == (202, 272)


def test_tune_method_scores_every_trial_on_the_validation_part(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=10, n_days=300, seed=2)
    subset = data.load_m5(raw)
    fold = tune.validation_fold(
        300, n_folds=3, fold_days=14, step_days=28, holdout_days=28, min_train_days=100
    )
    seen = []
    table = tune.tune(
        subset,
        ["glm_negbin"],
        fold,
        n_trials=3,
        seed=0,
        forecaster_settings={"train_days": 150},
        on_method=lambda so_far: seen.append(len(so_far)),
        **SETTINGS,
    )

    assert seen == [3]
    assert table["method"].tolist() == ["glm_negbin"] * 3
    assert sorted(table["trial"]) == [0, 1, 2]
    assert table["mean_pinball"].is_monotonic_increasing
    np.testing.assert_allclose(
        table["mean_pinball"], table[["pinball_0.8", "pinball_0.95"]].mean(axis=1)
    )
    assert table[["coverage_0.8", "coverage_0.95"]].stack().between(0, 1).all()
    assert (table["lowest_cost"] > 0).all() and (table["seconds"] >= 0).all()
    assert set(table["service_level_of_lowest_cost"]) <= {0.8, 0.95}
    default = table[table["trial"] == 0].iloc[0]
    assert json.loads(default["params"]) == default_params("glm", "negbin")

    best = tune.best_params(table)
    assert best == {"glm_negbin": json.loads(table.iloc[0]["params"])}
    with pytest.raises(ValueError, match="machine learning method"):
        tune.tune_method(subset, "tsb_negbin", fold, n_trials=1, **SETTINGS)


def test_best_params_takes_the_lowest_pinball_loss_per_method():
    trials = pd.DataFrame(
        {
            "method": ["a", "a", "b", "b"],
            "mean_pinball": [0.5, 0.4, 0.2, 0.3],
            "params": ['{"x": 1}', '{"x": 2}', '{"y": 3}', '{"y": 4}'],
        }
    )
    assert tune.best_params(trials) == {"a": {"x": 2}, "b": {"y": 3}}


def test_tune_backtest_and_compare_commands_run_end_to_end(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=10, n_days=300, seed=4)
    config, config_path = write_config(
        tmp_path,
        raw,
        n_folds=3,
        fold_days=14,
        step_days=28,
        min_train_days=100,
        methods=["tsb_negbin"],
        ml_methods=["glm_negbin", "lgbm_quantile"],
    )
    reports = tmp_path / "reports"

    cli.main(["tune", "--config", str(config_path), "--methods", "glm_negbin", "--trials", "2"])
    assert "Best settings written" in capsys.readouterr().out
    trials = pd.read_csv(reports / "ml_tuning.csv")
    assert trials["method"].tolist() == ["glm_negbin"] * 2
    tuned = yaml.safe_load((tmp_path / "tuned.yaml").read_text(encoding="utf-8"))
    assert tuned == {"glm_negbin": json.loads(trials.iloc[0]["params"])}
    # The tuned settings are read back with the config.
    assert cli.load_config(config_path)["forecast"]["ml_params"] == tuned

    # Tuning another method keeps the first one's results.
    cli.main(["tune", "--config", str(config_path), "--methods", "lgbm_quantile", "--trials", "1"])
    assert set(pd.read_csv(reports / "ml_tuning.csv")["method"]) == {"glm_negbin", "lgbm_quantile"}
    tuned = yaml.safe_load((tmp_path / "tuned.yaml").read_text(encoding="utf-8"))
    assert set(tuned) == {"glm_negbin", "lgbm_quantile"}

    cli.main(["backtest", "--config", str(config_path)])
    assert set(pd.read_csv(reports / "backtest_forecast.csv")["method"]) == {"tsb_negbin"}
    cli.main(["backtest", "--config", str(config_path), "--ml"])
    cli.main(["backtest", "--config", str(config_path), "--ml", "--validation"])
    cli.main(["backtest", "--config", str(config_path), "--ml", "--holdout"])
    everything = {"tsb_negbin", "glm_negbin", "lgbm_quantile"}
    assert set(pd.read_csv(reports / "backtest_forecast.csv")["method"]) == everything
    assert set(pd.read_csv(reports / "holdout_forecast.csv")["method"]) == everything
    # One fit on the train part, scored as in the search: the same pinball loss.
    scored = pd.read_csv(reports / "validation_forecast.csv")
    assert set(scored["fold"]) == {"validation"} and set(scored["method"]) == everything
    again = scored[(scored["method"] == "glm_negbin") & (scored["segment"] == "all")]
    assert again["pinball_loss"].mean() == pytest.approx(trials["mean_pinball"].min())
    with pytest.raises(ValueError, match="not both"):
        cli.main(["backtest", "--config", str(config_path), "--validation", "--holdout"])

    capsys.readouterr()
    cli.main(["compare", "--config", str(config_path)])
    printed = capsys.readouterr().out
    assert "validation" in printed and "test" in printed
    text = (reports / "model_comparison.md").read_text(encoding="utf-8")
    assert "LightGBM, pinball loss" in text and "Poisson regression, negative binomial" in text
    assert "## Chosen hyperparameters" in text and "2011-01-29 to" in text
    assert "vs TSB, negative binomial" in text and "bootstrap replicates" in text
    assert (reports / "figures" / "model_comparison.png").stat().st_size > 10_000
    # The totals behind the intervals are kept per part, and the intervals are written out.
    for stem in ("validation", "holdout"):
        assert (reports / f"{stem}_cells.npz").is_file()
        intervals = pd.read_csv(reports / f"{stem}_intervals.csv")
        assert set(intervals["method"]) == everything
        assert (intervals["lower"] <= intervals["upper"]).all()
        # Every method at each fill rate of `compare.fill_rates`, with or without a value.
        at = pd.read_csv(reports / f"{stem}_matched.csv")
        assert set(at["method"]) == everything and sorted(set(at["target"])) == [0.9, 0.95]
        assert {"level", "reached", "holding_cost", "holding_cost_vs_reference"} <= set(at)
    assert text.count("at a matched fill rate of 95%") == 2  # validation and test

    # Another cost setting needs the comparison again and no model fit.
    index = ["method", "metric", "level"]
    before = pd.read_csv(reports / "holdout_intervals.csv").set_index(index)
    config["costs"]["stockout_margin"] = 0.6
    summaries, _, _ = cli.run_compare(config)
    after = pd.read_csv(reports / "holdout_intervals.csv").set_index(index)
    key = ("tsb_negbin", "stockout_cost", 0.95)
    assert after.loc[key, "estimate"] == pytest.approx(2 * before.loc[key, "estimate"])
    key = ("tsb_negbin", "fill_rate", 0.95)
    assert after.loc[key, "estimate"] == pytest.approx(before.loc[key, "estimate"])
    assert set(summaries) == {"validation", "test"}


def test_compare_needs_backtest_results(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=4, n_days=300, seed=4)
    config, _ = write_config(tmp_path, raw)
    with pytest.raises(FileNotFoundError, match="invopt backtest --ml --validation"):
        cli.run_compare(config)
