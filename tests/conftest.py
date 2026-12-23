"""Fixtures shared by the tests of the advisor."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from invopt import cli, data
from invopt.backtest import save_cells

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_METHODS = ("tsb_negbin", "ma_negbin")


@pytest.fixture(scope="session")
def agent_world(tmp_path_factory):
    """Synthetic data with everything the advisor reads: stored scores and stored forecasts.

    Two forecasting methods and one ordering rule are scored on a validation part of 56
    days and a test period of 84 days, and both methods have a forecast on 99 levels for
    both parts. Nothing of it touches the real data or the reports of the repo.
    """
    folder = tmp_path_factory.mktemp("advisor")
    raw = data.make_synthetic_m5(
        folder / "raw", n_items=12, n_days=364, seed=3, dept_ids=("FOODS_1", "FOODS_2")
    )
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw)
    config["tuning"]["params_file"] = str(folder / "none.yaml")
    config["forecast"].pop("ml_params", None)
    config["backtest"].update(
        {
            "n_folds": 2,
            "step_days": 28,
            "min_train_days": 150,
            "methods": list(AGENT_METHODS),
            "rule_methods": ["ma_cover"],
        }
    )
    config["capacity"].update({"methods": list(AGENT_METHODS), "level_step": 0.01})
    config["compare"]["n_boot"] = 200
    reports = folder / "reports"
    reports.mkdir()
    config["output"]["reports_dir"] = str(reports)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    decisions = {}
    for part, stem in (("validation", "validation"), ("test", "holdout")):
        holdout = part == "test"
        result, _ = cli.run_backtest(config, holdout=holdout, validation=not holdout)
        save_cells(result.cells, reports / f"{stem}_cells.npz")
        decisions[part] = result.decision
        setup = cli._constrained_setup(config, holdout=holdout)
        for method in AGENT_METHODS:
            setup["forecast"](stem, setup["fold"], method)
    return SimpleNamespace(
        config=config, config_path=path, reports=reports, folder=folder, decisions=decisions
    )


@pytest.fixture
def agent_config(agent_world):
    """A copy of the config of ``agent_world`` that a test may change."""
    return copy.deepcopy(agent_world.config)
