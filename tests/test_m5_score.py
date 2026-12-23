from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import cli, data, evaluate, m5_score

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_panel(n_days: int = 70, horizon: int = 28, seed: int = 0):
    """Four series: two items in two departments of one store, with prices."""
    rng = np.random.default_rng(seed)
    ids = ["A_CA_1", "B_CA_1", "C_CA_1", "D_CA_1"]
    index = pd.date_range("2011-01-29", periods=n_days, freq="D")
    demand = pd.DataFrame(
        rng.poisson([2.0, 5.0, 9.0, 1.0], size=(n_days, 4)).astype(float) + 1.0,
        index=index,
        columns=ids,
    )
    prices = pd.DataFrame(np.tile([1.0, 2.0, 0.5, 4.0], (n_days, 1)), index=index, columns=ids)
    items = pd.DataFrame(
        {
            "item_id": ["A", "B", "C", "D"],
            "dept_id": ["FOODS_1", "FOODS_1", "FOODS_2", "FOODS_2"],
            "cat_id": "FOODS",
            "store_id": "CA_1",
            "state_id": "CA",
        },
        index=ids,
    )
    split = n_days - horizon
    return demand.iloc[:split], demand.iloc[split:], prices, items


def test_scales_start_at_the_first_sale():
    train = np.array(
        [
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 3.0],
            [2.0, 0.0, 3.0],
            [4.0, 0.0, 3.0],
            [1.0, 0.0, 3.0],
        ]
    )
    # Column 0: changes after the first sale are +2 and -3. The jump from 0 to 2 is not counted.
    np.testing.assert_allclose(m5_score.squared_scale(train)[0], (4.0 + 9.0) / 2)
    np.testing.assert_allclose(m5_score.absolute_scale(train)[0], (2.0 + 3.0) / 2)
    # A series that never sells, and one that never changes, cannot be scaled.
    assert np.isnan(m5_score.squared_scale(train)[1:]).all()
    assert np.isnan(m5_score.absolute_scale(train)[1:]).all()


def test_rmsse_and_scaled_pinball_by_hand():
    train = np.array([[1.0], [3.0], [2.0], [6.0]])  # changes 2, -1, 4
    actual = np.array([[4.0], [8.0]])
    forecast = np.array([[5.0], [5.0]])  # errors -1 and 3

    expected = np.sqrt(((1.0 + 9.0) / 2) / ((4.0 + 1.0 + 16.0) / 3))
    np.testing.assert_allclose(m5_score.rmsse(actual, forecast, train), [expected])
    np.testing.assert_allclose(m5_score.rmsse(actual, actual, train), [0.0])

    taus = (0.25, 0.9)
    quantiles = np.stack([forecast, forecast + 2.0])
    losses = m5_score.scaled_pinball_loss(actual, quantiles, taus, train)
    assert losses.shape == (2, 1)
    scale = (2.0 + 1.0 + 4.0) / 3
    for row, tau in enumerate(taus):
        plain = evaluate.pinball_loss(actual, quantiles[row], tau)
        np.testing.assert_allclose(losses[row, 0], plain / scale)

    with pytest.raises(ValueError, match="same shape"):
        m5_score.rmsse(actual, forecast[:1], train)
    with pytest.raises(ValueError, match="shape"):
        m5_score.scaled_pinball_loss(actual, forecast, taus, train)
    with pytest.raises(ValueError, match="between 0 and 1"):
        m5_score.scaled_pinball_loss(actual, quantiles, (0.5, 1.0), train)


def test_dollar_sales_use_the_last_28_days_and_skip_missing_prices():
    train, _, prices, _ = make_panel()
    prices = prices.copy()
    prices.iloc[20, 0] = np.nan  # inside the last 28 training days (rows 14 to 41)

    dollars = m5_score.dollar_sales(train, prices)
    kept = train.iloc[-28:].drop(index=train.index[20])
    np.testing.assert_allclose(dollars["A_CA_1"], kept["A_CA_1"].sum() * 1.0)
    np.testing.assert_allclose(dollars["D_CA_1"], train["D_CA_1"].iloc[-28:].sum() * 4.0)


def test_distinct_levels_drops_levels_that_coincide(tmp_path):
    _, _, _, items = make_panel()
    assert list(m5_score.distinct_levels(items)) == [1, 5, 10]

    raw = data.make_synthetic_m5(
        tmp_path / "raw",
        n_items=6,
        n_days=70,
        store_ids=("CA_1", "CA_2", "TX_1"),
        dept_ids=("FOODS_1", "FOODS_2", "HOBBIES_1"),
    )
    everything = data.load_m5(raw, store_id=None, cat_id=None, load_prices=False)
    assert list(m5_score.distinct_levels(everything.items)) == list(range(1, 13))


def test_groups_and_what_their_series_share(tmp_path):
    raw = data.make_synthetic_m5(
        tmp_path / "raw",
        n_items=6,
        n_days=70,
        store_ids=("CA_1", "CA_2", "TX_1"),
        dept_ids=("FOODS_1", "FOODS_2", "HOBBIES_1"),
    )
    subset = data.load_m5(raw, store_id=None, cat_id=None, load_prices=False)
    items, demand = subset.items, subset.demand

    for keys in m5_score.LEVELS.values():
        totals = m5_score.aggregate_level(demand, items, keys)
        codes = m5_score.group_codes(items, keys)
        assert codes.max() + 1 == totals.shape[1]
        for group in (0, totals.shape[1] - 1):  # the code is the column of the group's total
            np.testing.assert_allclose(
                demand.loc[:, codes == group].sum(axis=1), totals.iloc[:, group]
            )
        assert len(m5_score.group_attributes(items, keys)) == totals.shape[1]
    np.testing.assert_array_equal(m5_score.group_codes(items, None), np.arange(len(items)))

    assert m5_score.group_attributes(items, ()).shape == (1, 0)  # the total shares nothing
    by_state = m5_score.group_attributes(items, ("state_id",))
    assert list(by_state.columns) == ["state_id_CA", "state_id_TX"]  # stores differ within CA
    np.testing.assert_array_equal(by_state.to_numpy(), np.eye(2))
    by_store = m5_score.group_attributes(items, ("store_id",))
    assert [name.split("_id_")[0] for name in by_store.columns] == ["state"] * 2 + ["store"] * 3
    by_dept = m5_score.group_attributes(items, ("dept_id",))
    assert [name.split("_id_")[0] for name in by_dept.columns] == ["cat"] * 2 + ["dept"] * 3

    # A single series has all four, in the order of the series.
    own = m5_score.group_attributes(items)
    assert own.shape == (len(items), 2 + 3 + 2 + 3)
    np.testing.assert_array_equal(own["store_id_CA_2"] == 1, items["store_id"] == "CA_2")
    np.testing.assert_array_equal(own["dept_id_HOBBIES_1"] == 1, items["dept_id"] == "HOBBIES_1")
    # In one store and one category only the department tells series apart.
    food = items[(items["store_id"] == "CA_1") & (items["cat_id"] == "FOODS")]
    assert list(m5_score.group_attributes(food).columns) == ["dept_id_FOODS_1", "dept_id_FOODS_2"]


def test_wrmsse_matches_a_direct_calculation():
    train, test, prices, items = make_panel()
    rng = np.random.default_rng(5)
    forecast = test + rng.normal(0.0, 2.0, size=test.shape)

    score, table = m5_score.wrmsse(train, test, forecast, prices, items)

    dollars = (train.iloc[-28:] * prices.iloc[14:42]).sum()
    groups = {
        1: [["A_CA_1", "B_CA_1", "C_CA_1", "D_CA_1"]],
        5: [["A_CA_1", "B_CA_1"], ["C_CA_1", "D_CA_1"]],
        10: [["A_CA_1"], ["B_CA_1"], ["C_CA_1"], ["D_CA_1"]],
    }
    expected = {}
    for level, members in groups.items():
        total = 0.0
        for group in members:
            history = train[group].sum(axis=1).to_numpy()
            error = (test[group].sum(axis=1) - forecast[group].sum(axis=1)).to_numpy()
            scaled = np.sqrt(np.mean(error**2) / np.mean(np.diff(history) ** 2))
            total += dollars[group].sum() / dollars.sum() * scaled
        expected[level] = total

    assert list(table.index) == [1, 5, 10]
    assert table["n_series"].tolist() == [1, 2, 4]
    assert table["defined_by"].tolist() == ["total", "dept", "item"]
    np.testing.assert_allclose(table["score"], list(expected.values()))
    np.testing.assert_allclose(score, np.mean(list(expected.values())))

    perfect, _ = m5_score.wrmsse(train, test, test, prices, items)
    assert perfect == pytest.approx(0.0)

    with pytest.raises(ValueError, match="same columns"):
        m5_score.wrmsse(train, test, forecast.iloc[:, ::-1], prices, items)
    with pytest.raises(ValueError, match="same shape"):
        m5_score.wrmsse(train, test, forecast.iloc[:5], prices, items)


def test_weights_follow_dollar_sales_not_units():
    train, test, prices, items = make_panel()
    wrong_on_c = test.copy()
    wrong_on_c["C_CA_1"] += 5.0  # the high-volume item
    levels = {10: ("item_id",)}

    cheap, _ = m5_score.wrmsse(train, test, wrong_on_c, prices, items, levels)
    dear_prices = prices.copy()
    dear_prices["C_CA_1"] = 50.0
    dear, _ = m5_score.wrmsse(train, test, wrong_on_c, dear_prices, items, levels)
    assert dear > 3 * cheap

    # An error on a series that earns nothing does not count.
    free_prices = prices.copy()
    free_prices["C_CA_1"] = 0.0
    free, _ = m5_score.wrmsse(train, test, wrong_on_c, free_prices, items, levels)
    assert free == pytest.approx(0.0)


def test_a_series_without_a_scale_is_reported_and_left_out():
    train, test, prices, items = make_panel()
    train = train.copy()
    train["D_CA_1"] = 3.0  # constant: no in-sample change to scale by
    forecast = test + 1.0
    levels = {10: ("item_id",)}

    score, table = m5_score.wrmsse(train, test, forecast, prices, items, levels)
    assert table.loc[10, "n_unscored"] == 1
    others = ["A_CA_1", "B_CA_1", "C_CA_1"]
    reference, _ = m5_score.wrmsse(
        train[others], test[others], forecast[others], prices[others], items.loc[others], levels
    )
    assert score == pytest.approx(reference)


def test_wspl_matches_a_direct_calculation():
    train, test, prices, items = make_panel(seed=3)
    taus = (0.1, 0.5, 0.9)
    horizon = len(test)

    def last_week_spread(history: np.ndarray) -> np.ndarray:
        return np.quantile(history[-28:], taus, axis=0)[:, None, :].repeat(horizon, axis=1)

    forecasts = m5_score.forecast_levels(train, items, last_week_spread)
    assert {level: f.shape for level, f in forecasts.items()} == {
        1: (3, horizon, 1),
        5: (3, horizon, 2),
        10: (3, horizon, 4),
    }
    # Each level is forecast from its own summed history, not from summed quantiles.
    np.testing.assert_allclose(
        forecasts[1][:, 0, 0], np.quantile(train.sum(axis=1).to_numpy()[-28:], taus)
    )

    score, table = m5_score.wspl(train, test, forecasts, prices, items, taus)

    dollars = (train.iloc[-28:] * prices.iloc[14:42]).sum()
    item_level = 0.0
    for position, series in enumerate(train.columns):
        scale = np.mean(np.abs(np.diff(train[series].to_numpy())))
        losses = [
            evaluate.pinball_loss(test[series].to_numpy(), forecasts[10][row, :, position], tau)
            for row, tau in enumerate(taus)
        ]
        item_level += dollars[series] / dollars.sum() * np.mean(losses) / scale
    np.testing.assert_allclose(table.loc[10, "score"], item_level)
    np.testing.assert_allclose(
        table["score"], table[["q0.1", "q0.5", "q0.9"]].mean(axis=1).to_numpy()
    )
    np.testing.assert_allclose(score, table["score"].mean())

    exact = {
        level: np.broadcast_to(
            m5_score.aggregate_level(test, items, m5_score.LEVELS[level]).to_numpy(),
            forecasts[level].shape,
        )
        for level in forecasts
    }
    assert m5_score.wspl(train, test, exact, prices, items, taus)[0] == pytest.approx(0.0)


def write_config(tmp_path: Path, raw_dir: Path) -> Path:
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw_dir)
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_m5_command_scores_the_daily_lightgbm(tmp_path):
    raw = data.make_synthetic_m5(
        tmp_path / "raw",
        n_items=12,
        n_days=168,
        seed=2,
        store_ids=("CA_1", "CA_2", "TX_1"),
        dept_ids=("FOODS_1", "FOODS_2", "HOBBIES_1"),
    )
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw)
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    config["forecast"]["ml_threads"] = 1
    config["m5"]["max_rows"] = 6000  # few rows, so that the nine quantile models are quick
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    cli.main(["m5", "--config", str(path), "--ml"])
    subset = pd.read_csv(tmp_path / "reports" / "m5_side_evaluation.csv")
    by_method = subset.groupby("method")["measure"].first().to_dict()
    assert by_method == {
        "seasonal_naive": "wrmsse",
        "weekday_mean": "wrmsse",
        "lgbm_daily": "wrmsse",
        "weekday_quantile": "wspl",
        "lgbm_quantile_daily": "wspl",
    }
    assert set(subset["level"]) == {"all", "1", "5", "10"}
    assert (subset["n_unscored"] == 0).all()
    assert np.isfinite(subset["score"]).all() and (subset["score"] > 0).all()
    overall = subset[subset["level"] == "all"].set_index("method")["score"]
    # The model is given the weekday means among its features: it is not far behind them.
    assert overall["lgbm_daily"] < 1.3 * overall["weekday_mean"]
    assert overall["lgbm_quantile_daily"] < 1.3 * overall["weekday_quantile"]

    # Without the flag the model is not fitted, on any number of stores.
    everything = data.load_m5(raw, store_id=None, cat_id=None)
    plain = cli.m5_side_evaluation(everything)
    assert set(plain["method"]) == {"seasonal_naive", "weekday_mean", "weekday_quantile"}
    full = cli.m5_side_evaluation(
        everything, {"max_rows": 6000, "n_jobs": 1, "params": {"n_estimators": 30}}
    )
    assert set(full["level"]) == {"all", *range(1, 13)}
    scored = full[(full["method"] == "lgbm_quantile_daily") & (full["level"] != "all")]
    assert list(scored["n_series"]) == [1, 2, 3, 2, 3, 4, 6, 6, 9, 12, 24, 36]
    assert np.isfinite(full["score"]).all()


def test_m5_command_runs_end_to_end(tmp_path):
    raw = data.make_synthetic_m5(
        tmp_path / "raw",
        n_items=12,
        n_days=140,
        seed=1,
        store_ids=("CA_1", "CA_2", "TX_1"),
        dept_ids=("FOODS_1", "FOODS_2", "HOBBIES_1"),
    )
    config_path = write_config(tmp_path, raw)

    cli.main(["m5", "--config", str(config_path)])
    subset = pd.read_csv(tmp_path / "reports" / "m5_side_evaluation.csv")
    assert set(subset["method"]) == {"seasonal_naive", "weekday_mean", "weekday_quantile"}
    assert set(subset["measure"]) == {"wrmsse", "wspl"}
    # CA_1 / FOODS has two departments: total, department and item are the distinct levels.
    assert set(subset["level"]) == {"all", "1", "5", "10"}
    assert (subset["n_unscored"] == 0).all()
    assert np.isfinite(subset["score"]).all() and (subset["score"] > 0).all()

    cli.main(["m5", "--config", str(config_path), "--all-stores"])
    full = pd.read_csv(tmp_path / "reports" / "m5_side_evaluation_all_stores.csv")
    assert set(full["level"]) == {"all", *map(str, range(1, 13))}
    bottom = full[full["level"] == "12"].set_index("method")
    assert bottom.loc["weekday_mean", "n_series"] == 36
    # Averaging eight weeks beats repeating one week on stationary data.
    assert bottom.loc["weekday_mean", "score"] < bottom.loc["seasonal_naive", "score"]
    overall = full[full["level"] == "all"].set_index("method")
    per_level = full[(full["method"] == "weekday_mean") & (full["level"] != "all")]
    assert overall.loc["weekday_mean", "score"] == pytest.approx(per_level["score"].mean())
