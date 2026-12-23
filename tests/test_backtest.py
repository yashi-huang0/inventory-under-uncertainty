from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import bootstrap, cli, data, evaluate
from invopt.backtest import (
    PATTERNS,
    POOLED,
    Fold,
    backtest,
    block_sums,
    holdout_fold,
    load_cells,
    make_folds,
    save_cells,
    unit_price,
    window_totals,
)
from invopt.eda.series_profile import zero_run_mask, zero_runs
from invopt.forecast import (
    FACTORIES,
    ML_METHODS,
    RULE_METHODS,
    History,
    assert_no_lookahead,
    build_forecaster,
    checked_forecast,
)
from invopt.forecast.baselines import empirical_quantile, empirical_quantile_forecast
from invopt.simulate import simulate

REPO_ROOT = Path(__file__).resolve().parents[1]
TAUS = (0.8, 0.95)
SETTINGS = {
    "lead_time": 2,
    "review_period": 1,
    "taus": TAUS,
    "holding_rate_per_day": 0.001,
    "stockout_margin": 0.3,
}
FOLDS = {"n_folds": 3, "fold_days": 14, "step_days": 28, "holdout_days": 28, "min_train_days": 100}


@pytest.fixture(scope="module")
def subset(tmp_path_factory):
    raw = data.make_synthetic_m5(
        tmp_path_factory.mktemp("raw"), n_items=12, n_days=280, seed=4, dept_ids=("FOODS_1",)
    )
    return data.load_m5(raw)


def perfect(full_demand: np.ndarray):
    """A forecaster that cheats: it returns the realised total of every window."""

    def forecast(history, test_start, horizon, taus):
        cumulative = np.vstack(
            [np.zeros((1, full_demand.shape[1])), np.cumsum(full_demand, axis=0)]
        )
        days = np.arange(test_start, history.n_days)
        ends = np.minimum(days + horizon, full_demand.shape[0])
        return np.stack([cumulative[ends] - cumulative[days]] * len(taus))

    return forecast


def test_folds_sit_before_the_holdout_and_do_not_overlap():
    folds = make_folds(1941)
    assert [fold.name for fold in folds] == [f"fold_{k}" for k in range(1, 7)]
    assert [fold.test_start for fold in folds] == [1549, 1605, 1661, 1717, 1773, 1829]
    assert all(fold.n_days == 28 for fold in folds)
    assert folds[-1].test_end == 1941 - 84
    assert all(fold.score_end == 1941 - 84 for fold in folds)
    assert all(a.test_end <= b.test_start for a, b in zip(folds, folds[1:], strict=False))

    contiguous = make_folds(400, n_folds=4, fold_days=28, step_days=28, min_train_days=100)
    assert all(a.test_end == b.test_start for a, b in zip(contiguous, contiguous[1:], strict=False))

    final = holdout_fold(1941)
    assert (final.test_start, final.test_end, final.score_end) == (1857, 1941, 1941)


def test_fold_settings_that_cannot_work_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        make_folds(1941, fold_days=28, step_days=14)
    with pytest.raises(ValueError, match="need 756 days"):
        make_folds(700)
    with pytest.raises(ValueError, match="positive"):
        make_folds(1941, n_folds=0)
    with pytest.raises(ValueError, match="hold-out needs"):
        holdout_fold(300)


def test_window_totals_stop_at_the_scoring_limit():
    demand = np.arange(20, dtype=float).reshape(10, 2)
    fold = Fold("f", test_start=4, test_end=8, score_end=9)
    totals = window_totals(demand, fold, horizon=3)

    assert totals.shape == (4, 2)
    np.testing.assert_allclose(totals[0], demand[4:7].sum(axis=0))
    np.testing.assert_allclose(totals[2], demand[6:9].sum(axis=0))
    assert np.isnan(totals[3]).all()  # days 7 to 9 reach the limit at row 9


def test_unit_price_averages_known_prices_and_fills_gaps():
    prices = np.array([[1.0, np.nan, 4.0], [3.0, np.nan, np.nan]])
    np.testing.assert_allclose(unit_price(prices), [2.0, 3.0, 4.0])  # median of 2 and 4 is 3
    with pytest.raises(ValueError, match="No prices"):
        unit_price(np.full((2, 2), np.nan))


def test_history_is_cut_at_the_end_and_cannot_alter_the_data(subset):
    history = History.from_subset(subset, end=200)
    assert history.n_days == 200
    assert history.prices.shape == history.demand.shape == (200, 12)
    assert history.dates[-1] == subset.demand.index[199]

    before = subset.demand.to_numpy().copy()
    history.demand[:] = -1.0
    np.testing.assert_array_equal(subset.demand.to_numpy(), before)
    with pytest.raises(ValueError, match="within the data"):
        History.from_subset(subset, end=10_000)


def test_empirical_quantile_adapter_matches_the_function_and_passes_the_leakage_check(subset):
    history = History.from_subset(subset, end=240)
    forecaster = build_forecaster("empirical_quantile", {"window_days": 28})
    quantiles = checked_forecast(forecaster, history, 200, 3, TAUS)

    assert quantiles.shape == (2, 40, 12)
    for row, tau in enumerate(TAUS):
        direct = empirical_quantile_forecast(history.demand, 200, 3, tau, window=28)
        np.testing.assert_allclose(quantiles[row], direct)
    assert_no_lookahead(forecaster, history, 200, 3, TAUS)
    assert_no_lookahead(empirical_quantile(), history, 200, 3, TAUS, days=[200, 215, 239])

    with pytest.raises(ValueError, match="Unknown forecaster"):
        build_forecaster("crystal_ball")


def test_the_leakage_check_catches_forecasters_that_peek(subset):
    history = History.from_subset(subset, end=240)

    def reads_today(history, test_start, horizon, taus):
        return np.stack([history.demand[test_start:]] * len(taus))

    def reads_todays_price(history, test_start, horizon, taus):
        return np.stack([np.nan_to_num(history.prices[test_start:])] * len(taus))

    def reads_yesterday(history, test_start, horizon, taus):
        return np.stack([history.demand[test_start - 1 : -1]] * len(taus))

    for cheat in (reads_today, reads_todays_price):
        with pytest.raises(AssertionError, match="changed"):
            assert_no_lookahead(cheat, history, 200, 3, TAUS)
    assert_no_lookahead(reads_yesterday, history, 200, 3, TAUS)


def test_checked_forecast_rejects_wrong_shapes_and_nan(subset):
    history = History.from_subset(subset, end=240)
    with pytest.raises(ValueError, match="shape"):
        checked_forecast(lambda h, s, n, taus: np.zeros((1, 40, 12)), history, 200, 3, TAUS)
    with pytest.raises(ValueError, match="NaN"):
        checked_forecast(lambda h, s, n, taus: np.full((2, 40, 12), np.nan), history, 200, 3, TAUS)


def test_a_forecaster_never_sees_past_the_end_of_its_fold(subset):
    folds = make_folds(len(subset.demand), **FOLDS)
    seen = []

    def spy(history, test_start, horizon, taus):
        seen.append((test_start, history.n_days, history.prices.shape[0], len(history.dates)))
        return np.ones((len(taus), history.n_days - test_start, history.demand.shape[1]))

    backtest(subset, {"spy": spy}, folds, **SETTINGS)
    assert seen == [
        (fold.test_start, fold.test_end, fold.test_end, fold.test_end) for fold in folds
    ]


def test_backtest_tables_are_complete_and_consistent(subset):
    folds = make_folds(len(subset.demand), **FOLDS)
    result = backtest(
        subset, {"eq": empirical_quantile(window=28)}, folds, warmup_days=2, **SETTINGS
    )
    forecast, decision = result.forecast, result.decision
    n_items = subset.demand.shape[1]

    assert set(forecast["fold"]) == {"fold_1", "fold_2", "fold_3", POOLED}
    assert set(forecast["tau"]) == set(TAUS)
    assert set(decision["method"]) == {"eq", "oracle"}
    assert decision.loc[decision["method"] == "oracle", "service_level"].isna().all()

    # The last fold ends at the hold-out, so its last two windows are not scored.
    overall = forecast[(forecast["segment"] == "all") & (forecast["tau"] == 0.8)].set_index("fold")
    assert overall.loc["fold_1", "n_cells"] == 14 * n_items
    assert overall.loc["fold_3", "n_cells"] == 12 * n_items
    assert np.isnan(result.details[2].actual[-2:]).all()
    assert np.isfinite(result.details[0].actual).all()

    # Pooled rows are the folds taken together, cell by cell.
    per_fold = overall.drop(index=POOLED)
    assert overall.loc[POOLED, "n_cells"] == per_fold["n_cells"].sum()
    for column in ("pinball_loss", "coverage"):
        weighted = np.average(per_fold[column], weights=per_fold["n_cells"])
        assert overall.loc[POOLED, column] == pytest.approx(weighted)

    costs = decision[
        (decision["method"] == "eq")
        & (decision["segment"] == "all")
        & (decision["service_level"] == 0.95)
    ].set_index("fold")
    assert costs.loc["fold_1", "n_cells"] == (14 - 2) * n_items  # warm-up days left out
    for column in ("holding_cost", "stockout_cost", "total_cost"):
        assert costs.loc[POOLED, column] == pytest.approx(costs.drop(index=POOLED)[column].sum())

    # The demand classes split the items: their cells add up to all cells.
    for table, key in ((forecast, "tau"), (decision[decision["method"] == "eq"], "service_level")):
        counts = table[table["fold"] == POOLED].pivot(
            index=key, columns="segment", values="n_cells"
        )
        classes = [name for name in PATTERNS if name in counts]
        assert (counts[classes].sum(axis=1) == counts["all"]).all()

    # A higher service level holds more stock and fills more demand.
    pooled = costs.loc[POOLED]
    lower = decision[
        (decision["method"] == "eq")
        & (decision["segment"] == "all")
        & (decision["service_level"] == 0.8)
        & (decision["fold"] == POOLED)
    ].iloc[0]
    assert pooled["avg_on_hand"] > lower["avg_on_hand"]
    assert pooled["fill_rate"] >= lower["fill_rate"]


def test_block_sums_add_up_whole_blocks_of_days():
    values = np.arange(20.0).reshape(10, 2)
    values[3, 1] = np.nan
    weeks = block_sums(values, block_days=7)

    assert weeks.shape == (2, 2)  # seven days, then the three that are left
    np.testing.assert_allclose(weeks[:, 0], [values[:7, 0].sum(), values[7:, 0].sum()])
    np.testing.assert_allclose(weeks[0, 1], np.nansum(values[:7, 1]))  # NaN counts as zero
    np.testing.assert_allclose(block_sums(values, 1), np.nan_to_num(values))
    np.testing.assert_allclose(block_sums(values, 30), np.nansum(values, axis=0)[None, :])

    mask = np.zeros((10, 2), dtype=bool)
    mask[:2] = True
    np.testing.assert_allclose(block_sums(values, 7, mask), [[2.0, 4.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="block_days"):
        block_sums(values, 0)
    with pytest.raises(ValueError, match="shape"):
        block_sums(np.ones(5))


@pytest.mark.parametrize("pooled", [True, False])
def test_block_totals_reproduce_the_result_tables(subset, tmp_path, pooled):
    folds = make_folds(len(subset.demand), **FOLDS)
    if not pooled:
        folds = folds[-1:]
    methods = {"eq": empirical_quantile(window=28), "eq_short": empirical_quantile(window=14)}
    result = backtest(subset, methods, folds, warmup_days=2, **SETTINGS)
    cells = result.cells
    n_items = subset.demand.shape[1]

    assert cells.taus == TAUS and cells.block_days == 7 and set(cells.methods) == set(methods)
    n_blocks = 2 * len(folds)  # two weeks per fold, folds end to end
    assert cells.shared["scored"].shape == (n_blocks, n_items)
    assert cells.methods["eq"]["pinball"].shape == (len(TAUS), n_blocks, n_items)
    # The first week of a fold has two warm-up days; the last fold ends on unscored windows.
    assert (cells.shared["measured"][0::2] == 5).all() and (
        cells.shared["measured"][1::2] == 7
    ).all()
    assert (cells.shared["scored"][-1] == 5).all() and (cells.shared["scored"][:-1] == 7).all()

    fold_name = POOLED if pooled else folds[0].name
    for method in methods:
        point = bootstrap.point_metrics(
            cells.shared,
            cells.methods[method],
            SETTINGS["holding_rate_per_day"],
            SETTINGS["stockout_margin"],
        )
        forecast = result.forecast[
            (result.forecast["method"] == method)
            & (result.forecast["fold"] == fold_name)
            & (result.forecast["segment"] == "all")
        ].set_index("tau")
        decision = result.decision[
            (result.decision["method"] == method)
            & (result.decision["fold"] == fold_name)
            & (result.decision["segment"] == "all")
        ].set_index("service_level")
        for k, tau in enumerate(TAUS):
            for name in ("pinball_loss", "coverage"):
                assert point[name][k] == pytest.approx(forecast.loc[tau, name])
            for name in (
                "fill_rate",
                "stockout_free_days",
                "avg_on_hand",
                "days_of_supply",
                "holding_cost",
                "stockout_cost",
                "total_cost",
            ):
                assert point[name][k] == pytest.approx(decision.loc[tau, name])
        assert point["mean_pinball"] == pytest.approx(forecast["pinball_loss"].mean())

    # Other block lengths cut the same cells differently.
    days = backtest(subset, methods, folds, warmup_days=2, block_days=1, **SETTINGS).cells
    assert days.shared["scored"].shape[0] == 14 * len(folds)
    np.testing.assert_allclose(
        days.methods["eq"]["lost_value"].sum(), cells.methods["eq"]["lost_value"].sum()
    )

    # Saving keeps single precision, which is far more than the intervals need.
    save_cells(cells, tmp_path / "cells.npz")
    stored = load_cells(tmp_path / "cells.npz")
    assert stored.taus == cells.taus and stored.block_days == 7
    assert set(stored.shared) == set(cells.shared) and set(stored.methods) == set(cells.methods)
    for name, values in cells.shared.items():
        np.testing.assert_allclose(stored.shared[name], values, rtol=1e-6)
    for name, values in cells.methods["eq_short"].items():
        np.testing.assert_allclose(stored.methods["eq_short"][name], values, rtol=1e-6, atol=1e-6)


def test_a_perfect_forecast_loses_no_sales(subset):
    folds = make_folds(len(subset.demand), **FOLDS)
    result = backtest(subset, {"perfect": perfect(subset.demand.to_numpy())}, folds, **SETTINGS)

    rows = result.decision[result.decision["method"] == "perfect"]
    assert rows["fill_rate"].min() == pytest.approx(1.0)
    assert rows["stockout_cost"].max() == pytest.approx(0.0)
    assert result.forecast["pinball_loss"].max() == pytest.approx(0.0)
    assert result.forecast["coverage"].min() == pytest.approx(1.0)


def test_suspected_stockouts_are_left_out_of_the_unflagged_segment(subset):
    demand = subset.demand.copy()
    fast = demand.mean().idxmax()
    folds = make_folds(len(demand), **FOLDS)
    first = folds[0]
    demand.iloc[first.test_start + 3 : first.test_start + 13, demand.columns.get_loc(fast)] = 0.0
    changed = data.M5Subset(demand, subset.prices, subset.calendar, subset.items)

    mask = zero_run_mask(demand)
    summary, _ = zero_runs(demand)
    assert mask[fast].iloc[first.test_start + 3 : first.test_start + 13].all()
    assert (mask.sum() == summary["flagged_days"]).all()

    result = backtest(changed, {"eq": empirical_quantile(window=28)}, [first], **SETTINGS)
    flagged_days = int(mask.iloc[first.test_start : first.test_end].to_numpy().sum())
    assert flagged_days >= 10
    cells = result.decision[result.decision["method"] == "eq"].pivot(
        index="service_level", columns="segment", values="n_cells"
    )
    assert (cells["all"] - cells["unflagged"] == flagged_days).all()
    # A window is flagged if any of its days is: more forecast cells drop out than days.
    windows = result.forecast.pivot(index="tau", columns="segment", values="n_cells")
    assert (windows["all"] - windows["unflagged"] >= flagged_days).all()
    # One fold only: no pooled rows.
    assert set(result.decision["fold"]) == {"fold_1"}


def test_backtest_rejects_bad_input(subset):
    folds = make_folds(len(subset.demand), **FOLDS)
    forecasters = {"eq": empirical_quantile(window=28)}
    with pytest.raises(ValueError, match="needs prices"):
        no_prices = data.M5Subset(subset.demand, None, subset.calendar, subset.items)
        backtest(no_prices, forecasters, folds, **SETTINGS)
    with pytest.raises(ValueError, match="At least one"):
        backtest(subset, {}, folds, **SETTINGS)
    with pytest.raises(ValueError, match="oracle"):
        backtest(subset, {"oracle": forecasters["eq"]}, folds, **SETTINGS)
    with pytest.raises(ValueError, match="warmup_days"):
        backtest(subset, forecasters, folds, warmup_days=14, **SETTINGS)
    with pytest.raises(ValueError, match="does not fit"):
        backtest(subset, forecasters, [Fold("late", 270, 300, 300)], **SETTINGS)


def test_summarize_counts_only_the_masked_cells():
    demand = np.array([[2.0, 1.0], [3.0, 0.0], [1.0, 4.0]])
    levels = np.array([[3.0, 1.0], [3.0, 1.0], [3.0, 1.0]])
    result = simulate(demand, levels, lead_time=0)
    price = np.array([[10.0, 2.0], [10.0, 2.0], [20.0, 2.0]])
    mask = np.array([[True, False], [True, True], [False, True]])

    summary = evaluate.summarize(result, price, 0.1, 0.5, mask=mask)
    held = (result.on_hand_end * price)[mask].sum()
    lost = (result.lost_sales * price)[mask].sum()
    assert summary["holding_cost"] == pytest.approx(0.1 * held)
    assert summary["stockout_cost"] == pytest.approx(0.5 * lost)
    assert summary["fill_rate"] == pytest.approx(result.sales[mask].sum() / demand[mask].sum())
    assert summary["avg_on_hand"] == pytest.approx(result.on_hand_end[mask].mean())
    assert summary["stockout_free_days"] == pytest.approx((result.lost_sales[mask] == 0).mean())

    everything = evaluate.summarize(result, price, 0.1, 0.5)
    assert everything == evaluate.summarize(result, price, 0.1, 0.5, mask=np.ones((3, 2), bool))
    nothing = evaluate.summarize(result, price, 0.1, 0.5, mask=np.zeros((3, 2), bool))
    assert all(np.isnan(value) for value in nothing.values())


def write_config(tmp_path: Path, raw_dir: Path, **backtest_settings) -> tuple[dict, Path]:
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw_dir)
    config["simulation"]["test_days"] = 28
    config["backtest"].update(backtest_settings)
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config, path


def test_holdout_backtest_reproduces_invopt_run(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=280, seed=4)
    config, _ = write_config(
        tmp_path, raw, warmup_days=0, min_train_days=100, methods=["empirical_quantile"]
    )

    result, fold_table = cli.run_backtest(config, holdout=True)
    reference = cli.run_baseline(config).set_index("service_level")
    assert fold_table["fold"].tolist() == ["holdout"]
    assert fold_table["days"].tolist() == [28]

    forecast = result.forecast[result.forecast["segment"] == "all"].set_index("tau")
    decision = result.decision[result.decision["segment"] == "all"]
    ours = decision[decision["method"] == "empirical_quantile"].set_index("service_level")
    oracle = decision[decision["method"] == "oracle"].iloc[0]
    for tau in config["forecast"]["service_levels"]:
        for column in ("pinball_loss", "coverage"):
            assert forecast.loc[tau, column] == pytest.approx(reference.loc[tau, column])
        for column in ("fill_rate", "avg_on_hand", "holding_cost", "stockout_cost", "total_cost"):
            assert ours.loc[tau, column] == pytest.approx(reference.loc[tau, column])
    old_oracle = reference[reference.index.isna()].iloc[0]
    assert oracle["total_cost"] == pytest.approx(old_oracle["total_cost"])


def test_backtest_command_runs_end_to_end(tmp_path, capsys):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=280, seed=4)
    _, config_path = write_config(
        tmp_path, raw, n_folds=3, fold_days=14, step_days=28, min_train_days=100
    )

    cli.main(["backtest", "--config", str(config_path)])
    printed = capsys.readouterr().out
    assert "fold_3" in printed and "pooled" in printed
    forecast = pd.read_csv(tmp_path / "reports" / "backtest_forecast.csv")
    decision = pd.read_csv(tmp_path / "reports" / "backtest_decision.csv")
    # The default config runs every registered forecaster but the machine learning ones,
    # which need `--ml`.
    assert set(forecast["method"]) == set(FACTORIES) - set(ML_METHODS)
    # The ordering rules of the config run too, as decisions only.
    assert set(decision["method"]) == {*FACTORIES, *RULE_METHODS, "oracle"} - set(ML_METHODS)
    assert forecast["coverage"].between(0, 1).all()
    assert decision["fill_rate"].between(0, 1).all()

    cli.main(["backtest", "--config", str(config_path), "--holdout"])
    final = pd.read_csv(tmp_path / "reports" / "holdout_decision.csv")
    assert set(final["fold"]) == {"holdout"}

    _, short_path = write_config(tmp_path, raw, n_folds=6, step_days=56, min_train_days=364)
    with pytest.raises(ValueError, match="Lower n_folds"):
        cli.main(["backtest", "--config", str(short_path)])


def test_conformal_methods_are_added_after_their_base_method(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=8, n_days=280, seed=4)
    chosen = [
        "empirical_quantile_conformal_pooled",  # its base is not in the run: it goes last
        "ma_poisson_conformal_item",
        "tsb_negbin_conformal_adaptive",
        "ma_poisson_conformal_pooled",
    ]
    config, config_path = write_config(
        tmp_path,
        raw,
        min_train_days=100,
        methods=["ma_poisson", "tsb_negbin"],
        conformal_methods=chosen,
    )

    plain, _ = cli.run_backtest(config, holdout=True)
    assert plain.forecast["method"].unique().tolist() == ["ma_poisson", "tsb_negbin"]
    result, _ = cli.run_backtest(config, holdout=True, conformal=True)
    assert result.forecast["method"].unique().tolist() == [
        "ma_poisson",
        "ma_poisson_conformal_item",
        "ma_poisson_conformal_pooled",
        "tsb_negbin",
        "tsb_negbin_conformal_adaptive",
        "empirical_quantile_conformal_pooled",
    ]
    # The base methods are scored as without the flag.
    both = result.forecast[result.forecast["method"].isin(["ma_poisson", "tsb_negbin"])]
    pd.testing.assert_frame_equal(both.reset_index(drop=True), plain.forecast)

    cli.main(["backtest", "--config", str(config_path), "--holdout", "--conformal"])
    written = pd.read_csv(tmp_path / "reports" / "holdout_forecast.csv")
    assert set(chosen) <= set(written["method"])
    config["backtest"]["conformal_methods"] = ["tsb_negbin"]
    with pytest.raises(ValueError, match="not a conformal method"):
        cli.run_backtest(config, holdout=True, conformal=True)


def test_a_scenario_changes_the_simulation_and_writes_to_its_own_folder(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=280, seed=4)
    config, config_path = write_config(
        tmp_path, raw, min_train_days=100, methods=["empirical_quantile"]
    )
    assert set(config["scenarios"]) >= {"lead_1", "lead_3", "lead_7", "weekly_review"}

    longer = cli.apply_scenario(config, "lead_7")
    assert longer["simulation"]["lead_time"] == 7 and longer["simulation"]["review_period"] == 1
    assert longer["backtest"]["warmup_days"] == 7  # the days the first order is on its way
    assert Path(longer["output"]["reports_dir"]) == tmp_path / "reports" / "scenarios" / "lead_7"
    weekly = cli.apply_scenario(config, "weekly_review")
    assert weekly["simulation"]["review_period"] == 7 and weekly["backtest"]["warmup_days"] == 2
    # The config it was made from is left as it was.
    assert config["simulation"]["lead_time"] == 2 and config["backtest"]["warmup_days"] == 2
    assert Path(config["output"]["reports_dir"]) == tmp_path / "reports"

    with pytest.raises(ValueError, match="Unknown scenario"):
        cli.apply_scenario(config, "lead_99")
    config["scenarios"]["odd"] = {"lead_days": 3}
    with pytest.raises(ValueError, match="lead_days"):
        cli.apply_scenario(config, "odd")
    config["scenarios"]["quiet"] = {"lead_time": 3, "warmup_days": 0}
    assert cli.apply_scenario(config, "quiet")["backtest"]["warmup_days"] == 0

    cli.main(["backtest", "--holdout", "--config", str(config_path), "--scenario", "lead_7"])
    folder = tmp_path / "reports" / "scenarios" / "lead_7"
    assert (folder / "holdout_cells.npz").is_file() and not list(
        (tmp_path / "reports").glob("*.npz")
    )
    decision = pd.read_csv(folder / "holdout_decision.csv")
    assert (decision["n_cells"][decision["segment"] == "all"] == (28 - 7) * 12).all()

    default, _ = cli.run_backtest(config, holdout=True)
    slow, _ = cli.run_backtest(longer, holdout=True)
    weekly_run, _ = cli.run_backtest(weekly, holdout=True)

    def stock(result):
        rows = result.decision[
            (result.decision["method"] == "empirical_quantile")
            & (result.decision["segment"] == "all")
        ]
        return rows.set_index("service_level")["days_of_supply"]

    # A longer wait for an order, or between orders, needs more stock at every level.
    assert (stock(slow) > stock(default)).all() and (stock(weekly_run) > stock(default)).all()


def test_an_ordering_rule_is_scored_as_a_decision_only(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=280, seed=4)
    config, _ = write_config(tmp_path, raw, min_train_days=100, methods=["empirical_quantile"])
    assert config["backtest"]["rule_methods"] == ["ma_cover"]

    result, _ = cli.run_backtest(config, holdout=True)
    assert set(result.forecast["method"]) == {"empirical_quantile"}
    assert set(result.decision["method"]) == {"empirical_quantile", "ma_cover", "oracle"}
    assert set(result.cells.methods) == {"empirical_quantile", "ma_cover"}
    rule = result.decision[
        (result.decision["method"] == "ma_cover") & (result.decision["segment"] == "all")
    ].sort_values("service_level")
    # More cover holds more stock and loses fewer sales.
    assert rule["days_of_supply"].is_monotonic_increasing
    assert rule["fill_rate"].is_monotonic_increasing
    # The stored totals count the days on which a sale was lost.
    lost_days = result.cells.methods["ma_cover"]["stockout_days"].sum(axis=(1, 2))
    measured = result.cells.shared["measured"].sum()
    np.testing.assert_allclose(1.0 - lost_days / measured, rule["stockout_free_days"])

    assert set(cli.without_rules(result.cells).methods) == {"empirical_quantile"}
    config["backtest"]["rule_methods"] = ["tsb_negbin"]
    with pytest.raises(ValueError, match="not ordering rules"):
        cli.run_backtest(config, holdout=True)


def test_a_smaller_run_sets_the_earlier_totals_aside(tmp_path, capsys):
    """Totals that took a long run are not lost to a run with fewer methods."""
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=8, n_days=280, seed=4)
    settings = {"n_folds": 2, "fold_days": 14, "step_days": 28, "min_train_days": 100}
    both = ["empirical_quantile", "tsb_negbin"]
    _, config_path = write_config(tmp_path, raw, methods=both, rule_methods=[], **settings)
    stored = tmp_path / "reports" / "backtest_cells.npz"
    earlier = tmp_path / "reports" / "backtest_cells.previous.npz"

    cli.main(["backtest", "--config", str(config_path)])
    cli.main(["backtest", "--config", str(config_path)])  # the same methods: nothing to keep
    assert not earlier.exists()
    capsys.readouterr()

    one = ["empirical_quantile"]
    _, config_path = write_config(tmp_path, raw, methods=one, rule_methods=[], **settings)
    cli.main(["backtest", "--config", str(config_path)])

    assert "tsb_negbin" in capsys.readouterr().out
    assert set(load_cells(earlier).methods) == set(both)
    assert set(load_cells(stored).methods) == set(one)
