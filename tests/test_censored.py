import json

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import bootstrap, censored, cli, data
from invopt.backtest import CellSums, Fold, backtest, load_cells
from invopt.forecast import History, build_forecaster
from invopt.forecast.censored import ARMS, IN_PLACE

TAUS = (0.70, 0.85, 0.95)
COSTS = {"holding_rate_per_day": 0.015, "stockout_margin": 0.30}
METHODS = ["tsb_negbin", "ma_negbin"]
FOLD = Fold("part", 200, 270, 270)


@pytest.fixture(scope="module")
def subset(tmp_path_factory):
    raw = data.make_synthetic_m5(tmp_path_factory.mktemp("raw"), n_items=20, n_days=300, seed=5)
    return data.load_m5(raw, store_id="CA_1", cat_id="FOODS")


@pytest.fixture(scope="module")
def world(subset):
    history = History.from_subset(subset, end=FOLD.test_end)
    return censored.World(history, FOLD, {}, lead_time=2, warmup_days=2)


@pytest.fixture(scope="module")
def cells(world):
    return censored.run_grid(world, METHODS, ARMS, TAUS)


def test_a_run_is_named_by_its_method_and_arm():
    assert censored.run_name("tsb_negbin", "naive") == "tsb_negbin+naive"
    assert censored.split_name("lgbm_negbin+skip_empty") == ("lgbm_negbin", "skip_empty")
    assert set(censored.ARM_LABELS) == set(censored.ARM_NOTES) == set(ARMS)


def test_the_oracle_arm_gives_the_totals_of_the_backtest(subset, world, cells):
    expected = backtest(
        subset,
        {name: build_forecaster(name) for name in METHODS},
        [FOLD],
        lead_time=2,
        taus=TAUS,
        warmup_days=2,
        **COSTS,
    ).cells

    assert cells.taus == expected.taus and cells.block_days == expected.block_days
    assert list(cells.methods) == [censored.run_name(m, arm) for m in METHODS for arm in ARMS]
    for name in bootstrap.SHARED_SUMS:
        np.testing.assert_array_equal(cells.shared[name], expected.shared[name], name)
    for method in METHODS:
        run = cells.methods[censored.run_name(method, "oracle")]
        for name in bootstrap.METHOD_SUMS:
            if name.endswith("_value"):
                # The mean price of an item is added up in another order: equal to rounding.
                np.testing.assert_allclose(run[name], expected.methods[method][name], rtol=1e-12)
            else:
                np.testing.assert_array_equal(run[name], expected.methods[method][name], name)


def test_what_a_run_keeps_next_to_the_totals_of_the_backtest(world, cells):
    n_blocks = -(-FOLD.n_days // 7)
    for name, run in cells.methods.items():
        assert set(run) == {*bootstrap.METHOD_SUMS, *censored.EXTRA_SUMS}, name
        for key, values in run.items():
            assert values.shape == (len(TAUS), n_blocks, 20), (name, key)
            assert (values >= 0).all()
        # A lost sale leaves the shelf empty, and a day with nothing to sell ended empty.
        assert (run["stockout_days"] <= run["sold_out_days"]).all()
        assert (run["empty_days"] <= run["sold_out_days"]).all()
        assert (run["sold_out_days"] <= cells.shared["measured"]).all()
    # Sales taken as demand pull the levels down, and with them the service.
    for method in METHODS:
        oracle = cells.methods[censored.run_name(method, "oracle")]
        naive = cells.methods[censored.run_name(method, "naive")]
        assert naive["level"].sum() < oracle["level"].sum()
        assert naive["sales"].sum() < oracle["sales"].sum()
        assert naive["sold_out_days"].sum() > oracle["sold_out_days"].sum()


def test_one_run_scores_the_forecast_against_the_demand_whatever_the_arm_read(world):
    sums = censored.one_run(("tsb_negbin", "naive", 0.85), world)
    oracle = censored.one_run(("tsb_negbin", "oracle", 0.85), world)
    shared = censored.shared_sums(world)

    # The naive arm read sales, so its quantiles lie lower and cover the demand less often.
    assert 0 < sums["covered"].sum() < oracle["covered"].sum() < shared["scored"].sum()
    assert sums["pinball"].sum() > oracle["pinball"].sum()
    assert 0 < sums["sales"].sum() < oracle["sales"].sum() < shared["demand"].sum()
    # Windows that reach past the end of the period are not scored; the warm-up is not measured.
    assert shared["scored"].sum() == (FOLD.n_days - 2) * 20
    assert shared["measured"].sum() == (FOLD.n_days - 2) * 20
    with pytest.raises(ValueError, match="No world"):
        censored.one_run(("tsb_negbin", "naive", 0.85))


def test_runs_side_by_side_give_the_same_totals(world, cells):
    lines: list[str] = []
    again = censored.run_grid(
        world, METHODS[:1], ["oracle", "naive"], TAUS[:2], workers=2, echo=lines.append
    )

    assert len(lines) == 2 and "tsb_negbin, naive: fill rate" in lines[1]
    for name, run in again.methods.items():
        for key, values in run.items():
            np.testing.assert_array_equal(values, cells.methods[name][key][:2], (name, key))


@pytest.fixture(scope="module")
def ml_cells(world):
    return censored.run_grid(
        world, METHODS[:1], ["oracle", "naive", "skip"], TAUS, ml_methods=["lgbm_negbin"]
    )


def test_a_machine_learning_method_runs_under_the_arms_that_leave_rows_in_place(
    subset, world, ml_cells
):
    assert IN_PLACE == ("oracle", "naive", "floor", "oracle_floor")
    assert list(ml_cells.methods) == [
        "tsb_negbin+oracle",
        "tsb_negbin+naive",
        "tsb_negbin+skip",
        *[f"lgbm_negbin+{arm}" for arm in IN_PLACE],
    ]
    # Shown the demand it is the backtest, which fits the model once for the period.
    expected = backtest(
        subset,
        {"lgbm_negbin": build_forecaster("lgbm_negbin")},
        [FOLD],
        lead_time=2,
        taus=TAUS,
        warmup_days=2,
        **COSTS,
    ).cells
    run = ml_cells.methods["lgbm_negbin+oracle"]
    for name in bootstrap.METHOD_SUMS:
        if name.endswith("_value"):
            np.testing.assert_allclose(run[name], expected.methods["lgbm_negbin"][name], rtol=1e-12)
        else:
            np.testing.assert_array_equal(run[name], expected.methods["lgbm_negbin"][name], name)
    naive = ml_cells.methods["lgbm_negbin+naive"]
    assert naive["sales"].sum() < run["sales"].sum()
    floor = ml_cells.methods["lgbm_negbin+floor"]
    assert floor["level"].sum() >= naive["level"].sum()


def test_a_method_with_fewer_arms_is_compared_where_it_was_run(ml_cells, tmp_path):
    tables = censored.analyse(ml_cells, **COSTS, n_boot=100, reference="tsb_negbin")

    best = tables["best"].set_index(["method", "arm"])
    assert len(best) == 7 and ("lgbm_negbin", "skip") not in best.index
    assert np.isfinite(best.loc[("lgbm_negbin", "naive"), "cost_vs_oracle"])
    assert np.isfinite(best.loc[("lgbm_negbin", "floor"), "cost_vs_oracle_floor"])
    assert np.isfinite(best.loc[("lgbm_negbin", "floor"), "won_back_lower"])
    # The methods are ranked under the arms both were run under.
    ranking = tables["ranking"]
    assert set(ranking["method"]) == {"lgbm_negbin"} and set(ranking["reference"]) == {"tsb_negbin"}
    assert set(ranking["arm"]) == {"oracle", "naive"}

    settings = {
        "first_day": "2011-08-17",
        "last_day": "2011-10-25",
        "days": 70,
        "warmup_days": 2,
        "lead_time": 2,
        "review_period": 1,
        "arms": ["oracle", "naive", "skip"],
        "ml_methods": ["lgbm_negbin"],
        "ml_arms": list(IN_PLACE),
        "n_boot": 100,
        "confidence": 0.95,
        "part_level": 0.85,
        "chosen_on": "this part",
    }
    path = censored.write_report(
        {"validation": tables}, {"validation": settings}, tmp_path / "c.md"
    )
    text = path.read_text(encoding="utf-8")

    assert "(`lgbm_negbin`) is fitted once" in text
    assert "(`oracle`, `naive`, `floor`, `oracle_floor`)" in text
    assert "| LightGBM, negative binomial | sales as demand |" in text
    assert "### Does the ranking of the methods hold" in text
    assert "nan" not in text.lower()


def test_bad_grids_are_rejected(world, subset):
    with pytest.raises(ValueError, match="fitted again on every day"):
        censored.run_grid(world, ["tsb_negbin", "lgbm_negbin"], ARMS, TAUS)
    with pytest.raises(ValueError, match="ml_methods must be names from"):
        censored.run_grid(world, METHODS, ARMS, TAUS, ml_methods=["lgbm_quantile"])
    with pytest.raises(ValueError, match="ml_arms must be names from"):
        censored.run_grid(
            world, METHODS, ARMS, TAUS, ml_methods=["lgbm_negbin"], ml_arms=["oracle", "skip"]
        )
    with pytest.raises(ValueError, match="ml_arms must be names from"):
        censored.run_grid(world, METHODS, ARMS, TAUS, ml_methods=["lgbm_negbin"], ml_arms=["naive"])
    with pytest.raises(ValueError, match="not forecasters"):
        censored.run_grid(world, ["nonsense"], ARMS, TAUS)
    with pytest.raises(ValueError, match="include 'oracle'"):
        censored.run_grid(world, METHODS, ["naive"], TAUS)
    with pytest.raises(ValueError, match="include 'oracle'"):
        censored.run_grid(world, METHODS, ["oracle", "nonsense"], TAUS)
    with pytest.raises(ValueError, match="carry no mean and spread"):
        censored.run_grid(world, ["empirical_quantile"], ["oracle", "impute"], TAUS)
    censored.run_grid(world, ["empirical_quantile"], ["oracle", "floor"], TAUS[:1])
    with pytest.raises(ValueError, match="At least one"):
        censored.run_grid(world, METHODS, ARMS, [])
    longer = censored.World(History.from_subset(subset), FOLD, {}, lead_time=2)
    with pytest.raises(ValueError, match="end where the period ends"):
        censored.run_grid(longer, METHODS, ARMS, TAUS)


def hand_cells(seed: int = 0, n_blocks: int = 8, n_items: int = 5) -> CellSums:
    """Two methods under three arms. For method ``a`` the naive arm equals the oracle."""
    rng = np.random.default_rng(seed)
    shape = (len(TAUS), n_blocks, n_items)
    shared = {
        "scored": np.full((n_blocks, n_items), 7.0),
        "measured": np.full((n_blocks, n_items), 7.0),
        "demand": rng.uniform(20.0, 40.0, size=(n_blocks, n_items)),
    }

    def run(scale: float) -> dict[str, np.ndarray]:
        served = np.array([0.80, 0.90, 0.97])[:, None, None] * scale
        return {
            "pinball": rng.uniform(1.0, 2.0, size=shape) / scale,
            "covered": rng.uniform(3.0, 6.0, size=shape),
            "holding_value": rng.uniform(50.0, 90.0, size=shape) * served,
            "lost_value": (1.0 - served) * shared["demand"] * 3.0,
            "sales": served * shared["demand"],
            "on_hand": rng.uniform(20.0, 40.0, size=shape) * served,
            "stockout_days": rng.uniform(0.0, 2.0, size=shape),
            "sold_out_days": rng.uniform(2.0, 4.0, size=shape),
            "empty_days": rng.uniform(0.0, 2.0, size=shape),
            "level": rng.uniform(30.0, 60.0, size=shape),
        }

    oracle_a = run(1.0)
    runs = {
        "a+oracle": oracle_a,
        "a+naive": {key: values.copy() for key, values in oracle_a.items()},
        "a+skip": run(0.9),
        "b+oracle": run(1.0),
        "b+naive": run(0.8),
        "b+skip": run(0.9),
    }
    return CellSums(TAUS, 7, shared, runs)


def test_every_comparison_is_paired_and_per_day():
    cells = hand_cells()
    tables = censored.analyse(cells, **COSTS, n_boot=200, fill_rates=[0.85, 0.99], n_parts=4)
    levels, best, matched = tables["levels"], tables["best"], tables["matched"]
    n_days = 8 * 7.0

    assert len(levels) == 6 * 3 and len(best) == 6 and len(matched) == 6 * 2
    assert len(tables["parts"]) == 4 * 6 * 3
    assert len(tables["ranking"]) == 3 * 1 * 4 and set(tables["ranking"]["reference"]) == {"a"}

    def cost(name: str, k: int) -> float:
        run = cells.methods[name]
        return (0.015 * run["holding_value"][k].sum() + 0.30 * run["lost_value"][k].sum()) / n_days

    row = levels[(levels["method"] == "b") & (levels["arm"] == "naive")].iloc[1]
    assert row["level"] == 0.85 and row["cost"] == pytest.approx(cost("b+naive", 1))
    assert row["cost_lower"] < row["cost"] < row["cost_upper"]
    assert row["cost_vs_oracle"] == pytest.approx(
        100.0 * (cost("b+naive", 1) / cost("b+oracle", 1) - 1.0)
    )
    assert row["cost_vs_oracle_lower"] < row["cost_vs_oracle"] < row["cost_vs_oracle_upper"]
    fill = cells.methods["b+naive"]["sales"][1].sum() / cells.shared["demand"].sum()
    assert row["fill_rate"] == pytest.approx(fill) and fill == pytest.approx(0.9 * 0.8)
    assert row["fill_vs_oracle"] == pytest.approx(100.0 * (0.72 - 0.90))
    sold = cells.methods["b+naive"]["sold_out_days"][1].sum() / cells.shared["measured"].sum()
    assert row["sold_out"] == pytest.approx(sold)

    # The oracle is compared with nothing. An arm equal to it differs by exactly zero.
    oracle = levels[levels["arm"] == "oracle"]
    assert oracle["cost_vs_oracle"].isna().all() and oracle["fill_vs_oracle"].isna().all()
    same = levels[(levels["method"] == "a") & (levels["arm"] == "naive")]
    for name in ("cost_vs_oracle", "stock_vs_oracle", "fill_vs_oracle", "sold_out_vs_oracle"):
        assert (same[[name, f"{name}_lower", f"{name}_upper"]] == 0).all().all(), name

    # Each run at the level where it is cheapest, and the share of the loss won back.
    chosen = censored.chosen_levels(cells, **COSTS)
    picked = best.set_index(["method", "arm"])
    for name, k in chosen.items():
        key = censored.split_name(name)
        assert k == int(np.argmin([cost(name, j) for j in range(3)]))
        assert picked.loc[key, "level"] == TAUS[k] and picked.loc[key, "at_edge"] == (k != 1)
        assert picked.loc[key, "cost"] == pytest.approx(cost(name, k))
    at = {name: cost(name, k) for name, k in chosen.items()}
    won = (at["b+naive"] - at["b+skip"]) / (at["b+naive"] - at["b+oracle"])
    assert picked.loc[("b", "skip"), "won_back"] == pytest.approx(won)
    assert picked.loc[("b", "skip"), "cost_vs_naive"] == pytest.approx(
        100.0 * (at["b+skip"] / at["b+naive"] - 1.0)
    )
    assert np.isnan(picked.loc[("b", "naive"), "won_back"])
    assert np.isnan(picked.loc[("a", "skip"), "won_back"])  # the naive arm lost nothing

    # A level given from outside is used as it is.
    fixed = censored.analyse(cells, **COSTS, n_boot=50, chosen={name: 0 for name in chosen})
    assert set(fixed["best"]["level"]) == {0.70} and fixed["best"]["at_edge"].all()

    # A fill rate outside a sweep gives no value: nothing is extrapolated.
    high = matched[matched["target"] == 0.99].set_index(["method", "arm"])
    assert high["holding_cost"].isna().all()
    low = matched[matched["target"] == 0.85].set_index(["method", "arm"])
    assert np.isfinite(low.loc[("a", "oracle"), "holding_cost"])
    assert 0.70 < low.loc[("a", "oracle"), "level"] < 0.85
    assert np.isnan(low.loc[("b", "naive"), "holding_cost"])  # it reaches 78% at most
    assert low.loc[("a", "naive"), "stock_vs_oracle"] == 0

    # The stretches of the period: the fill rate of each from its own blocks.
    part = tables["parts"]
    row = part[(part["part"] == 3) & (part["method"] == "b") & (part["arm"] == "skip")].iloc[2]
    blocks = [4, 5]
    assert (row["first_block"], row["last_block"]) == (5, 6)
    expected = (
        cells.methods["b+skip"]["sales"][2, blocks].sum() / cells.shared["demand"][blocks].sum()
    )
    assert row["fill_rate"] == pytest.approx(expected)
    assert row["fill_vs_oracle_lower"] <= row["fill_vs_oracle"] <= row["fill_vs_oracle_upper"]


def test_a_floored_arm_is_also_set_against_the_oracle_with_the_floor(cells):
    best = censored.analyse(cells, **COSTS, n_boot=100)["best"].set_index(["method", "arm"])
    chosen = censored.chosen_levels(cells, **COSTS)

    def cost(name: str) -> float:
        run, k = cells.methods[name], chosen[name]
        return 0.015 * run["holding_value"][k].sum() + 0.30 * run["lost_value"][k].sum()

    for arm in ("floor", "impute_floor", "moments_floor"):
        row = best.loc[("tsb_negbin", arm)]
        expected = 100.0 * (cost(f"tsb_negbin+{arm}") / cost("tsb_negbin+oracle_floor") - 1.0)
        assert row["cost_vs_oracle_floor"] == pytest.approx(expected)
        assert row["cost_vs_oracle_floor_lower"] <= expected <= row["cost_vs_oracle_floor_upper"]
    for arm in ("oracle", "naive", "impute", "moments", "oracle_floor"):
        assert np.isnan(best.loc[("tsb_negbin", arm), "cost_vs_oracle_floor"]), arm
    # What the estimate adds to the floor: only for the arms that have both.
    for arm in ("impute_floor", "moments_floor"):
        row = best.loc[("tsb_negbin", arm)]
        expected = 100.0 * (cost(f"tsb_negbin+{arm}") / cost("tsb_negbin+floor") - 1.0)
        assert row["cost_vs_floor"] == pytest.approx(expected)
        assert row["cost_vs_floor_lower"] <= expected <= row["cost_vs_floor_upper"]
    for arm in ("oracle", "naive", "floor", "impute", "oracle_floor"):
        assert np.isnan(best.loc[("tsb_negbin", arm), "cost_vs_floor"]), arm
    # Without the oracle with the floor there is nothing to set them against.
    few = CellSums(
        cells.taus,
        cells.block_days,
        cells.shared,
        {name: run for name, run in cells.methods.items() if "oracle_floor" not in name},
    )
    assert "cost_vs_oracle_floor" not in censored.analyse(few, **COSTS, n_boot=50)["best"]


def test_the_report_is_written_from_the_tables(cells, tmp_path):
    tables = censored.analyse(cells, **COSTS, n_boot=100, reference="tsb_negbin")
    settings = {
        "first_day": "2011-08-17",
        "last_day": "2011-10-25",
        "days": 70,
        "warmup_days": 2,
        "lead_time": 2,
        "review_period": 1,
        "arms": list(ARMS),
        "n_boot": 100,
        "confidence": 0.95,
        "part_level": 0.85,
        "chosen_on": "this part",
    }

    path = censored.write_report(
        {"validation": tables}, {"validation": settings}, tmp_path / "out" / "censored.md"
    )
    text = path.read_text(encoding="utf-8")

    assert text.startswith("# Demand censored by the policy's own stockouts")
    assert "## Validation part" in text and "## Test period" not in text
    for heading in (
        "What censoring does at each service level",
        "Each run at its cheapest service level",
        "Stock for the same fill rate",
        "What a correction wins back",
        "Over the weeks of the period",
        "Does the ranking of the methods hold",
    ):
        assert f"### {heading}" in text, heading
    assert "100 replicates" in text and "cheapest on this part" in text
    assert "TSB" in text and "sales as demand" in text and "(`skip_empty`)" in text
    assert "(`moments_floor`)" in text and "Cost against oracle with the floor" in text
    assert "Against the floor alone" in text and "of that loss" in text
    assert "nan" not in text.lower()


def test_censored_command_runs_both_parts_and_writes_the_report(tmp_path, capsys, monkeypatch):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=15, n_days=364, seed=2)
    config = cli.load_config(cli.DEFAULT_CONFIG)
    config["data"]["raw_dir"] = str(raw)
    config["tuning"]["params_file"] = str(tmp_path / "none.yaml")
    config["forecast"].pop("ml_params", None)
    config["forecast"]["service_levels"] = [0.70, 0.85, 0.95]
    config["backtest"].update({"n_folds": 3, "step_days": 28, "min_train_days": 150})
    config["censored"].update(
        {
            "methods": ["tsb_negbin", "ma_negbin"],
            "arms": ["oracle", "naive"],
            "service_levels": [0.97, 0.70, 0.85],  # its own sweep, in any order
        }
    )
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    config["compare"]["n_boot"] = 100
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    reports = tmp_path / "reports"

    cli.main(["censored", "--config", str(path)])
    printed = capsys.readouterr().out

    assert "tsb_negbin, naive: fill rate" in printed and "Report with intervals" in printed
    assert "lgbm_negbin" not in printed  # the machine learning methods need `--ml`
    kept = load_cells(reports / "validation_censored_cells.npz")
    assert list(kept.methods) == [
        "tsb_negbin+oracle",
        "tsb_negbin+naive",
        "ma_negbin+oracle",
        "ma_negbin+naive",
    ]
    meta = json.loads((reports / "validation_censored.json").read_text(encoding="utf-8"))
    assert meta["part"] == "validation" and meta["days"] == 84 and meta["items"] == 15
    assert meta["ml_methods"] == [] and meta["ml_arms"] == []
    assert kept.taus == (0.70, 0.85, 0.97) and meta["service_levels"] == [0.70, 0.85, 0.97]
    report = (reports / "censored.md").read_text(encoding="utf-8")
    assert "## Validation part" in report and "## Test period" not in report
    assert "The service levels are 0.7, 0.85, 0.97." in report
    assert "What a correction wins back" not in report  # no correcting arm was run
    best = pd.read_csv(reports / "censored_best.csv")
    assert set(best["part"]) == {"validation"} and len(best) == 4
    for name in ("levels", "matched", "ranking", "parts"):
        assert len(pd.read_csv(reports / f"censored_{name}.csv")), name

    # The test period takes the service levels chosen on the validation part.
    cli.main(["censored", "--holdout", "--config", str(path)])
    report = (reports / "censored.md").read_text(encoding="utf-8")
    assert "## Validation part" in report and "## Test period" in report
    assert "cheapest on the validation part" in report
    best = pd.read_csv(reports / "censored_best.csv")
    assert set(best["part"]) == {"validation", "holdout"}
    by_part = best.pivot(index=["method", "arm"], columns="part", values="level")
    np.testing.assert_array_equal(by_part["validation"], by_part["holdout"])

    # A change of costs needs the report only: no run is made.
    def no_run(*args, **kwargs):
        raise AssertionError("a closed loop was run again")

    monkeypatch.setattr(censored, "run_grid", no_run)
    config["costs"]["stockout_margin"] = 0.9
    _, tables = cli.run_censored_report(config)
    dearer = tables["validation"]["best"]
    first = best[best["part"] == "validation"]
    assert (dearer["cost"].to_numpy() > first["cost"].to_numpy()).all()
    with pytest.raises(FileNotFoundError):
        config["output"]["reports_dir"] = str(tmp_path / "empty")
        cli.run_censored_report(config)


def test_censored_command_adds_the_machine_learning_methods_on_request(tmp_path, capsys):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=15, n_days=364, seed=2)
    config = cli.load_config(cli.DEFAULT_CONFIG)
    config["data"]["raw_dir"] = str(raw)
    config["tuning"]["params_file"] = str(tmp_path / "none.yaml")
    config["forecast"].pop("ml_params", None)
    config["backtest"].update({"n_folds": 3, "step_days": 28, "min_train_days": 150})
    config["censored"].update(
        {"methods": ["tsb_negbin"], "arms": ["oracle", "naive"], "service_levels": [0.70, 0.90]}
    )
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    config["compare"]["n_boot"] = 100
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    reports = tmp_path / "reports"

    cli.main(["censored", "--ml", "--config", str(path)])
    printed = capsys.readouterr().out

    assert "lgbm_negbin, oracle_floor: fill rate" in printed
    kept = load_cells(reports / "validation_censored_cells.npz")
    assert list(kept.methods) == [
        "tsb_negbin+oracle",
        "tsb_negbin+naive",
        *[f"lgbm_negbin+{arm}" for arm in IN_PLACE],
    ]
    meta = json.loads((reports / "validation_censored.json").read_text(encoding="utf-8"))
    assert meta["ml_methods"] == ["lgbm_negbin"] and meta["ml_arms"] == list(IN_PLACE)
    report = (reports / "censored.md").read_text(encoding="utf-8")
    assert "(`lgbm_negbin`) is fitted once" in report
    ranking = pd.read_csv(reports / "censored_ranking.csv")
    assert set(ranking["method"]) == {"lgbm_negbin"} and set(ranking["arm"]) == {"oracle", "naive"}


def test_the_figure_shows_each_arm_against_the_demand_shown(tmp_path):
    pytest.importorskip("matplotlib")
    rows = []
    for method in ("tsb_negbin", "ma_negbin"):
        rows.append({"method": method, "arm": "oracle", "cost_vs_oracle": np.nan})
        for arm, cost in (("naive", 20.0), ("floor", 3.0), ("skip", 30.0)):
            rows.append(
                {
                    "method": method,
                    "arm": arm,
                    "cost_vs_oracle": cost,
                    "cost_vs_oracle_lower": cost - 2,
                    "cost_vs_oracle_upper": cost + 2,
                }
            )
    best = pd.DataFrame(rows)
    settings = {"first_day": "2016-02-29", "last_day": "2016-05-22", "confidence": 0.95}

    path = censored.plot_report(best, tmp_path / "figures" / "censored.png", settings)

    assert path.is_file() and path.stat().st_size > 10_000
    # Only the arms of the figure are drawn, and an arm that was not run is left out.
    assert [arm for arm in censored.FIGURE_ARMS if arm in set(best["arm"])] == ["naive", "floor"]
