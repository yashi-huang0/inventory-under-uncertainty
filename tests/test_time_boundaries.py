"""The audit of the boundaries in time (`docs/TIME_BOUNDARIES.md`).

Every forecaster has the leakage test of `invopt.forecast.assert_no_lookahead`. The tests
here are for boundaries that test does not state by itself: which windows a model is
trained on, which scores a conformal shift reads, what a search over settings and a demand
class may read, and that the flag judged on the whole record stays out of the forecasters.
"""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from invopt import cli, data, tune
from invopt.backtest import PATTERNS, Fold, _segment_masks
from invopt.eda.series_profile import zero_run_mask
from invopt.forecast import History
from invopt.forecast import ml as ml_module
from invopt.forecast.classical import window_totals
from invopt.forecast.conformal import conformal, conformal_shift
from invopt.forecast.ml import ml_forecaster
from invopt.policy.base_stock import protection_interval

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "src" / "invopt"
TAUS = (0.7, 0.9)
HORIZON = 3


def make_history(demand: np.ndarray, prices: np.ndarray | None = None) -> History:
    demand = np.asarray(demand, dtype=float)
    n_days, n_items = demand.shape
    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")
    items = pd.DataFrame({"dept_id": ["FOODS_1"] * n_items, "state_id": ["CA"] * n_items})
    return History(demand, prices, dates, pd.DataFrame(index=dates), items)


def changed_from(history: History, row: int) -> History:
    """The same history with demand and prices rewritten from ``row`` on."""
    demand, prices = history.demand.copy(), history.prices.copy()
    demand[row:] += 500.0
    prices[row:] *= 4.0
    return replace(history, demand=demand, prices=prices)


@pytest.mark.parametrize(
    ("model", "route", "last_label_day"),
    [
        # Pinball loss: the fit may use every window that ends before the first test day.
        ("lightgbm", "quantile", lambda test_start, error_window: test_start - 1),
        # Negative binomial: the windows behind the first error statistics are held back too.
        (
            "glm",
            "negbin",
            lambda test_start, error_window: test_start - (error_window + HORIZON - 1) - 1,
        ),
    ],
)
def test_a_model_is_trained_on_windows_that_end_before_the_forecast_day(
    model, route, last_label_day, monkeypatch
):
    rng = np.random.default_rng(0)
    history = make_history(
        rng.poisson(4.0, size=(200, 4)).astype(float) + 1.0, rng.uniform(1.0, 5.0, size=(200, 4))
    )
    test_start, error_window = 150, 30
    seen = {}

    def fake_fit_mean(model, params, x, y, is_count, seed=0, n_jobs=None):
        seen["x"], seen["y"] = x.copy(), y.copy()
        return lambda values: np.full(len(values), 9.0)

    def fake_fit_quantiles(model, params, x, y, taus, seed=0, n_jobs=None):
        seen["x"], seen["y"] = x.copy(), y.copy()
        return lambda values: np.ones((len(taus), len(values)))

    monkeypatch.setattr(ml_module, "fit_mean", fake_fit_mean)
    monkeypatch.setattr(ml_module, "fit_quantiles", fake_fit_quantiles)
    forecaster = ml_forecaster(model, route, train_days=60, error_window=error_window)

    def training_set(given: History) -> tuple[np.ndarray, np.ndarray]:
        forecaster(given, test_start, HORIZON, TAUS)
        return seen["x"], seen["y"]

    x, y = training_set(history)
    # Nothing the model is fitted on moves when the test period is rewritten.
    after_x, after_y = training_set(changed_from(history, test_start))
    np.testing.assert_array_equal(after_x, x)
    np.testing.assert_array_equal(after_y, y)

    # The boundary is tight: the latest label ends on `last`, the day before the first row
    # that the fit is kept away from. Rewriting from `last` on moves the labels and no
    # feature, and rewriting from the next day on moves nothing.
    last = last_label_day(test_start, error_window)
    moved_x, moved_y = training_set(changed_from(history, last))
    np.testing.assert_array_equal(moved_x, x)
    assert not np.array_equal(moved_y, y)
    still_x, still_y = training_set(changed_from(history, last + 1))
    np.testing.assert_array_equal(still_x, x)
    np.testing.assert_array_equal(still_y, y)


def test_a_conformal_shift_reads_only_scores_whose_whole_window_is_known():
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    lead_time = int(config["simulation"]["lead_time"])
    horizon = protection_interval(lead_time, config["simulation"]["review_period"])
    window = int(config["forecast"]["conformal_window_days"])
    # With a daily review the days of scores before the period are the window plus the
    # lead time: 91 + 2 = 93 with the default settings.
    reach = window + horizon - 1
    assert (window, horizon, reach) == (91, 3, 93) and reach == window + lead_time

    rng = np.random.default_rng(1)
    demand = rng.gamma(2.0, 1.0, size=(260, 3)) * np.array([1.0, 3.0, 8.0])
    history = make_history(demand, np.ones_like(demand))
    test_start = 150
    calls = []

    def flat(past, first_day, horizon, taus):
        calls.append((past.n_days, first_day))
        return np.zeros((len(taus), past.n_days - first_day, past.demand.shape[1]))

    quantiles = conformal(flat, "pooled", window=window)(history, test_start, horizon, TAUS)
    # The first scores come from a call that is given no row of the period.
    assert calls == [(260, test_start), (test_start, test_start - reach)]

    outcome = window_totals(demand, horizon)
    for day in (test_start, test_start + 1, test_start + 40, 259):
        # On `day` the latest window that has ended started on day - horizon. The set is
        # the `window` days up to it: for the first test day, days -93 to -3.
        first, last = day - horizon - window + 1, day - horizon
        assert last + horizon - 1 == day - 1 and last - first + 1 == window
        scores = outcome[first : last + 1].reshape(-1, 1)
        assert np.isfinite(scores).all()
        for k, tau in enumerate(TAUS):
            expected = conformal_shift(scores, tau)[0]
            np.testing.assert_allclose(quantiles[k, day - test_start], expected)

    # A score whose window has not ended is not in the set: demand of the day itself and
    # of later days does not reach the forecast of the day.
    for day in (test_start, test_start + 40):
        later = demand.copy()
        later[day:] *= 10.0
        moved = conformal(flat, "pooled", window=window)(
            make_history(later, np.ones_like(later)), test_start, horizon, TAUS
        )
        upto = day - test_start + 1
        np.testing.assert_array_equal(moved[:, :upto], quantiles[:, :upto])
        assert not np.array_equal(moved[:, upto + horizon :], quantiles[:, upto + horizon :])


def test_a_search_over_settings_reads_nothing_of_the_test_period(tmp_path):
    pytest.importorskip("sklearn")
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=10, n_days=300, seed=2)
    subset = data.load_m5(raw)
    fold = tune.validation_fold(
        300, n_folds=3, fold_days=14, step_days=28, holdout_days=28, min_train_days=100
    )
    assert fold.test_end == fold.score_end == 300 - 28

    def search(given: data.M5Subset) -> pd.DataFrame:
        table = tune.tune(
            given,
            ["glm_negbin"],
            fold,
            n_trials=2,
            seed=0,
            forecaster_settings={"train_days": 150},
            lead_time=2,
            taus=(0.8, 0.95),
            holding_rate_per_day=0.001,
            stockout_margin=0.3,
        )
        return table.drop(columns="seconds")

    demand, prices = subset.demand.copy(), subset.prices.copy()
    demand.iloc[fold.test_end :] = demand.iloc[fold.test_end :] * 7.0 + 40.0
    prices.iloc[fold.test_end :] = prices.iloc[fold.test_end :] * 3.0
    other = data.M5Subset(demand, prices, subset.calendar, subset.items)

    # Every score and cost of every trial is the same, so the setting that is kept is too.
    pd.testing.assert_frame_equal(search(other), search(subset))


def test_the_demand_class_of_a_fold_is_fixed_before_it(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=300, seed=5)
    subset = data.load_m5(raw)
    fold = Fold("part", 200, 260, 260)
    demand = subset.demand.copy()
    rng = np.random.default_rng(3)
    demand.iloc[fold.test_start :] = rng.poisson(30.0, size=demand.iloc[fold.test_start :].shape)
    other = data.M5Subset(demand, subset.prices, subset.calendar, subset.items)

    def class_masks(given: data.M5Subset) -> dict[str, np.ndarray]:
        flagged = zero_run_mask(given.demand).to_numpy()
        forecast, decision = _segment_masks(given, fold, HORIZON, flagged, warmup_days=2)
        return {name: np.stack([forecast[name], decision[name]]) for name in PATTERNS}

    before, after = class_masks(subset), class_masks(other)
    assert sum(mask[0, 0].sum() for mask in before.values()) == subset.demand.shape[1]
    for name in PATTERNS:
        np.testing.assert_array_equal(after[name], before[name])


def test_the_flag_judged_on_the_whole_record_stays_out_of_forecasters_and_policies():
    """A flagged zero run is known only once it has ended: it may label, not predict."""
    offenders = []
    for folder in ("forecast", "policy"):
        for path in sorted((SOURCE / folder).glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] + [
                        f"{node.module}.{alias.name}" for alias in node.names
                    ]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                if any(name.startswith("invopt.eda") for name in names):
                    offenders.append(f"{folder}/{path.name}")
    assert offenders == []
    assert (SOURCE / "eda" / "series_profile.py").is_file()  # where the flag lives
