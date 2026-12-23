"""The check on other stores: the store option, the tables, the report."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import cli, data, frontier, stores
from invopt.backtest import load_cells

REPO_ROOT = Path(__file__).resolve().parents[1]
STORES = ("CA_1", "TX_1", "WI_1")
METHODS = ("tsb_negbin", "ma_negbin")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Three synthetic stores, each run as the commands run it, and the report on them."""
    folder = tmp_path_factory.mktemp("stores")
    raw = data.make_synthetic_m5(
        folder / "raw",
        n_items=12,
        n_days=364,
        seed=5,
        store_ids=STORES,
        dept_ids=("FOODS_1", "FOODS_2"),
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
            "methods": [*METHODS, "seasonal_naive"],
            "rule_methods": ["ma_cover"],
        }
    )
    config["stores"] = {"check": ["TX_1", "WI_1"], "methods": list(METHODS), "ml_methods": []}
    config["capacity"].update({"methods": list(METHODS), "thetas": [1.2, 1.0, 0.8]})
    config["compare"]["n_boot"] = 100
    reports = folder / "reports"
    config["output"]["reports_dir"] = str(reports)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    for store in STORES:
        where = [] if store == "CA_1" else ["--store", store]
        for part in ("--validation", "--holdout"):
            cli.main(["backtest", part, "--config", str(path), *where])
        cli.main(["constrained", "--config", str(path), *where])
        cli.main(["constrained", "--holdout", "--config", str(path), *where])
    report, tables, left_out = cli.run_stores(config)
    return SimpleNamespace(
        config=config, path=path, reports=reports, report=report, tables=tables, left_out=left_out
    )


def test_a_store_of_the_check_changes_the_store_the_methods_and_the_folder_only(world):
    changed = cli.apply_store(world.config, "TX_1")
    assert changed["data"]["store_id"] == "TX_1"
    assert changed["backtest"]["methods"] == list(METHODS)
    assert changed["backtest"]["ml_methods"] == []
    assert changed["backtest"]["conformal_methods"] == []
    assert changed["backtest"]["rule_methods"] == []
    assert Path(changed["output"]["reports_dir"]) == world.reports / "stores" / "TX_1"
    # Everything a result depends on is the first store's.
    for section in ("simulation", "costs", "forecast", "capacity", "compare", "frontier", "tuning"):
        assert changed[section] == world.config[section]
    frozen = {k: v for k, v in changed["backtest"].items() if not k.endswith("methods")}
    assert frozen == {
        k: v for k, v in world.config["backtest"].items() if not k.endswith("methods")
    }
    assert world.config["data"]["store_id"] == "CA_1"  # the config given is not altered


def test_a_store_that_is_not_of_the_check_is_refused(world):
    with pytest.raises(ValueError, match="Unknown store"):
        cli.apply_store(world.config, "CA_3")


@pytest.mark.parametrize(
    "arguments",
    [["censored", "--store", "TX_1"], ["backtest", "--store", "TX_1", "--scenario", "lead_7"]]
    + [["constrained", "--store", "TX_1", "--program"]],
)
def test_the_store_option_goes_with_the_reduced_comparison_only(world, arguments):
    with pytest.raises(SystemExit):
        cli.main([*arguments, "--config", str(world.path)])


def test_a_store_run_reads_the_series_of_that_store(world):
    cells = load_cells(world.reports / "stores" / "TX_1" / "validation_cells.npz")
    assert set(cells.methods) == set(METHODS)
    subset = data.load_m5(world.config["data"]["raw_dir"], store_id="TX_1", cat_id="FOODS")
    fold = cli._validation_fold(world.config, subset.demand.shape[0])
    warmup = int(world.config["backtest"]["warmup_days"])
    asked = subset.demand.to_numpy()[fold.test_start + warmup : fold.test_end].sum()
    assert cells.shared["demand"].sum() == pytest.approx(asked)


def test_the_first_store_reads_as_in_its_own_comparison(world):
    # Its totals hold more methods than the reduced comparison; a paired difference of
    # two methods does not depend on the others in the run.
    cells = load_cells(world.reports / "holdout_cells.npz")
    assert set(cells.methods) > set(METHODS)
    full = frontier.read_at(frontier.resample(cells, 100, 0, 0.95), 0.9, "tsb_negbin")
    row = stores._where(
        world.tables["matched"], store="CA_1", part="test", method="ma_negbin", target=0.9
    ).iloc[0]
    for name in ("stock_value", "stock_value_vs_reference", "stock_value_vs_reference_lower"):
        assert row[name] == pytest.approx(full.loc["ma_negbin", name], nan_ok=True)


def test_the_level_of_a_store_is_chosen_on_its_own_validation_part(world):
    cost = world.tables["cost"]
    for store in STORES:
        folder = world.reports if store == "CA_1" else world.reports / "stores" / store
        cells = load_cells(folder / "validation_cells.npz")
        ratio = (
            world.config["costs"]["stockout_margin"] / world.config["costs"]["holding_rate_per_day"]
        )
        for method in METHODS:
            sums = cells.methods[method]
            total = sums["holding_value"].sum(axis=(1, 2)) + ratio * sums["lost_value"].sum(
                axis=(1, 2)
            )
            cheapest = cells.taus[int(np.argmin(total))]
            for part in ("validation", "test"):
                row = stores._where(cost, store=store, part=part, method=method).iloc[0]
                assert row["level"] == pytest.approx(cheapest)


def test_the_limit_of_a_store_is_a_multiple_of_its_own_base(world):
    runs = world.tables["runs"]
    bases = {}
    for store in STORES:
        of_store = runs[(runs["store"] == store) & (runs["limit"] == "units")]
        assert of_store["base"].nunique() == 1  # the same number for both parts
        bases[store] = float(of_store["base"].iloc[0])
        limited = of_store[np.isfinite(of_store["theta"])]
        assert np.allclose(limited["capacity"], limited["theta"] * bases[store])
    assert len(set(bases.values())) == 3  # later stores of the synthetic data are busier
    assert set(runs["arm"]) == {"no_limit", "pro_rata", "common_level", "marginal"}


def test_the_tables_have_every_store_and_part(world):
    for name in ("pinball", "matched", "cost", "patterns", "stores", "differences", "runs"):
        table = world.tables[name]
        assert set(table["store"]) == set(STORES), name
        assert set(table["part"]) == {"validation", "test"}, name
        assert (world.reports / f"stores_{name}.csv").is_file()
    assert set(world.tables["prices"]["store"]) == set(STORES)
    assert world.left_out == []


def test_the_report_sets_the_stores_side_by_side_and_counts_them(world):
    text = world.report.read_text(encoding="utf-8")
    for heading in (
        "## 1. The stores",
        "### The price features",
        "## 2. The forecast",
        "## 3. Stock for the same fill rate",
        "## 4. Cost at the service level chosen on validation",
        "## 5. By demand pattern",
        "## 6. Under a limit that the items share",
        "### Rule against forecast: the better rule alone",
        "### Rule against forecast: both",
        "## 7. Do the stores agree",
    ):
        assert heading in text
    for store in STORES:
        assert f"| {store} |" in text
    assert "| **Stores** |" in text
    assert "Stores of the check (2)" in text
    assert "No number is pooled over stores" in text
    assert "simulated gains" in text


def test_a_store_that_was_not_run_is_left_out_and_said_so(world, tmp_path):
    config = copy.deepcopy(world.config)
    config["stores"]["check"] = ["TX_1", "CA_2"]
    config["output"]["reports_dir"] = str(world.reports)
    report, tables, left_out = cli.run_stores(config)
    try:
        assert set(tables["matched"]["store"]) == {"CA_1", "TX_1"}
        assert any("`CA_2` has no validation run" in note for note in left_out)
        assert "`CA_2` has no validation run" in report.read_text(encoding="utf-8")
    finally:
        cli.run_stores(world.config)  # the files of the module are written again


def test_limits_set_otherwise_than_the_first_stores_are_left_out(world):
    file = world.reports / "stores" / "WI_1" / "validation_constrained_cells.npz"
    kept = file.read_bytes()
    grid = cli.constrained.load_grid(file)
    grid.meta["target"] = 0.5
    cli.constrained.save_grid(grid, file)
    try:
        _, tables, left_out = cli.run_stores(world.config)
        assert set(tables["differences"]["store"]) == {"CA_1", "TX_1"}
        assert set(tables["matched"]["store"]) == set(STORES)
        assert any("`WI_1`" in note and "other settings" in note for note in left_out)
    finally:
        file.write_bytes(kept)
        cli.run_stores(world.config)


def test_a_verdict_is_the_sign_of_an_interval_clear_of_zero():
    assert stores.verdict(-3.0, -5.0, -1.0) == "below"
    assert stores.verdict(3.0, 1.0, 5.0) == "above"
    assert stores.verdict(-3.0, -5.0, 0.5) == "not apart"
    assert stores.verdict(np.nan, np.nan, np.nan) == "no value"
    rows = pd.DataFrame(
        {
            "value": [-3.0, -2.0, 1.0, np.nan],
            "value_lower": [-5.0, -4.0, 0.5, np.nan],
            "value_upper": [-1.0, 0.1, 2.0, np.nan],
        }
    )
    assert stores.agreement(rows) == {"below": 1, "not apart": 1, "above": 1, "no value": 1}
    assert stores._agreement_words(rows.iloc[:2]) == "below zero in 1, not told apart in 1 of 2"


def test_a_finding_by_limit_names_the_limits_at_which_the_stores_show_it():
    frame = pd.DataFrame(
        {
            "store": ["A", "B", "A", "B", "A", "B"],
            "theta": [1.1, 1.1, 1.0, 1.0, 0.9, 0.9],
            "value": [0.5, -0.2, -2.0, -1.0, -6.0, -5.0],
            "value_lower": [-0.5, -1.0, -3.0, -2.5, -8.0, -7.0],
            "value_upper": [1.5, 0.6, -1.0, 0.5, -4.0, -3.0],
        }
    )
    words = stores._by_limit_words(frame, ["A", "B"], [1.1, 1.0, 0.9], "below")
    assert words == "in 2 of 2 at 0.9; in 1 of 2 at 1; in 0 of 2 at 1.1"
    assert stores._by_limit_words(frame, ["A"], [1.1, 1.0, 0.9], "below") == (
        "in 1 of 1 at 1, 0.9; in 0 of 1 at 1.1"
    )
    assert stores._by_limit_words(frame, [], [1.0], "below") == "-"
    # In percentage points the sign and the interval stay, the percent sign goes.
    assert stores._cell(frame.iloc[[4]], "value", points=True) == "-6.0 (-8.0 to -4.0)"


def _priced_subset(prices: np.ndarray, demand: np.ndarray) -> data.M5Subset:
    days = pd.date_range("2015-01-01", periods=demand.shape[0], freq="D")
    ids = [f"FOODS_1_{k:03d}_TX_1" for k in range(demand.shape[1])]
    items = pd.DataFrame(
        {
            "item_id": [name[:11] for name in ids],
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": "TX_1",
            "state_id": "TX",
        },
        index=pd.Index(ids, name="series_id"),
    )
    calendar = pd.DataFrame(index=days)
    return data.M5Subset(
        demand=pd.DataFrame(demand, index=days, columns=ids),
        prices=pd.DataFrame(prices, index=days, columns=ids),
        calendar=calendar,
        items=items,
    )


def test_the_price_check_counts_what_the_features_meet():
    rng = np.random.default_rng(0)
    demand = rng.poisson(3.0, size=(200, 3)).astype(float)
    demand[:20, 1] = 0.0  # the second item is launched on day 20
    prices = np.full((200, 3), 2.0)
    prices[:20, 1] = np.nan
    prices[90:, 0] = 1.5  # one lasting cut of 25%, with 12 weeks of sales after it
    prices[50:53, 2] = np.nan  # three days on sale with no price
    subset = _priced_subset(prices, demand)
    check = stores.price_check(subset, end=180, horizon=3, train_days=100)
    active = 180 * 3 - 20
    assert check["active_days_without_price"] == pytest.approx(3 / active)
    assert check["units_without_price"] == pytest.approx(demand[50:53, 2].sum())
    assert check["features_not_finite"] == 0
    assert check["price_cuts"] == 1
    priced_years = (180 * 3 - 23) / 365.25
    assert check["price_changes_per_year"] == pytest.approx(1 / priced_years)
    assert check["ratio_p05"] < 1.0 <= check["ratio_p95"]


def test_the_price_check_reads_no_row_from_its_end_on():
    rng = np.random.default_rng(1)
    demand = rng.poisson(3.0, size=(200, 3)).astype(float)
    prices = np.full((200, 3), 2.0)
    prices[100:, 0] = 1.5
    first = stores.price_check(_priced_subset(prices, demand), end=180, horizon=3, train_days=100)
    later_prices, later_demand = prices.copy(), demand.copy()
    later_prices[180:] = 9.0
    later_demand[180:] = 99.0
    second = stores.price_check(
        _priced_subset(later_prices, later_demand), end=180, horizon=3, train_days=100
    )
    assert first == second


def test_only_the_rules_are_read_from_the_runs_under_a_limit(tmp_path):
    assert stores.limit_tables(tmp_path) is None
    runs = pd.DataFrame({"part": "test", "arm": ["no_limit", "marginal", "program"], "cost": 1.0})
    differences = pd.DataFrame(
        {
            "part": "test",
            "arm": ["marginal", "program", "marginal"],
            "against_arm": ["pro_rata", "marginal", "foresight"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    runs.to_csv(tmp_path / "constrained_runs.csv", index=False)
    differences.to_csv(tmp_path / "constrained_differences.csv", index=False)
    tables = stores.limit_tables(tmp_path)
    assert list(tables["runs"]["arm"]) == ["no_limit", "marginal"]
    assert list(tables["differences"]["value"]) == [1.0]


def test_the_comparison_needs_the_validation_part_and_the_reference(world):
    cells = {"test": load_cells(world.reports / "holdout_cells.npz")}
    labels = {"test": np.array(["smooth"] * 12)}
    with pytest.raises(ValueError, match="validation part"):
        stores.forecast_tables(cells, labels, METHODS, "tsb_negbin", 20.0, [0.9])
    cells = {"validation": load_cells(world.reports / "validation_cells.npz")}
    labels = {"validation": np.array(["smooth"] * 12)}
    with pytest.raises(ValueError, match="reference"):
        stores.forecast_tables(cells, labels, ["ma_negbin"], "tsb_negbin", 20.0, [0.9])
