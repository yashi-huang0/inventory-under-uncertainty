import dataclasses

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import bootstrap, cli, constrained, data, evaluate
from invopt.backtest import backtest, holdout_fold, unit_price
from invopt.forecast import History, build_forecaster
from invopt.policy.allocate import levels_at
from invopt.policy.scenarios import weekday_ranks
from invopt.simulate import simulate

TAUS = constrained.level_grid(0.05)
TARGET = constrained.interval_level(0.015, 0.30, lead_time=2)
PERIOD = 84
BOOT = (0.015, 0.30, 200, 0)  # costs, replicates, seed


@pytest.fixture(scope="module")
def subset(tmp_path_factory):
    raw = data.make_synthetic_m5(tmp_path_factory.mktemp("raw"), n_items=30, n_days=300, seed=5)
    return data.load_m5(raw, store_id="CA_1", cat_id="FOODS")


@pytest.fixture(scope="module")
def case(subset):
    """The last 84 days: demand, two stored forecasts, and the two prices per item."""
    history = History.from_subset(subset)
    start = history.n_days - PERIOD
    forecasts = {
        method: constrained.stored_forecast(history, method, start, 3, TAUS)
        for method in ("tsb_negbin", "ma_negbin")
    }
    prices = subset.prices.to_numpy(dtype=float)
    return {
        "demand": history.demand[start:],
        "forecasts": forecasts,
        "known": constrained.known_price(prices, start),
        "outcome": unit_price(prices[start:]),
    }


def grid(
    case,
    thetas,
    arms=("pro_rata", "common_level", "marginal"),
    limits=("units", "value"),
    **kept,
):
    timing = {"lead_time": 2, "review_period": 1}
    bases = {
        kind: constrained.capacity_base(
            case["demand"],
            case["forecasts"]["tsb_negbin"],
            constrained.capacity_weight(kind, case["known"]),
            target=TARGET,
            warmup_days=2,
            **timing,
        )
        for kind in limits
    }
    table, cells = constrained.run_grid(
        case["demand"],
        case["forecasts"],
        arms=arms,
        thetas=thetas,
        bases=bases,
        target=TARGET,
        decision_price=case["known"],
        outcome_price=case["outcome"],
        holding_rate_per_day=0.015,
        stockout_margin=0.30,
        warmup_days=2,
        **timing,
        **kept,
    )
    return table, cells, bases


def test_the_grid_of_levels_and_the_level_with_no_limit():
    fine = constrained.level_grid()
    assert len(fine) == 99 and fine[0] == 0.01 and fine[84] == 0.85 and fine[-1] == 0.99
    assert TAUS == tuple(round(0.05 * k, 2) for k in range(1, 20))
    for step in (0.03, 0.0, 0.5):
        with pytest.raises(ValueError):
            constrained.level_grid(step)

    # A lost unit costs 20 days of holding; a unit left over is charged 3 days of it.
    assert TARGET == pytest.approx(20 / 23)
    assert constrained.interval_level(0.015, 0.30, lead_time=7) == pytest.approx(20 / 28)
    assert constrained.interval_level(0.01, 0.30, 2, review_period=7) == pytest.approx(30 / 39)
    with pytest.raises(ValueError):
        constrained.interval_level(0.0, 0.30, 2)


def test_the_price_known_before_a_period_is_the_latest_on_record():
    prices = np.array([[np.nan, 1.0, np.nan], [2.0, np.nan, np.nan], [3.0, 5.0, np.nan]])

    # The item with no price yet gets the median of the others.
    np.testing.assert_allclose(constrained.known_price(prices, 2), [2.0, 1.0, 1.5])
    np.testing.assert_allclose(constrained.known_price(prices, 3), [3.0, 5.0, 4.0])
    np.testing.assert_allclose(constrained.capacity_weight("units", prices[2, :2]), 1.0)
    np.testing.assert_allclose(constrained.capacity_weight("value", prices[2, :2]), [3.0, 5.0])
    with pytest.raises(ValueError):
        constrained.known_price(prices, 0)
    with pytest.raises(ValueError):
        constrained.known_price(prices[:1, :1], 1)
    with pytest.raises(ValueError):
        constrained.capacity_weight("weight", prices[2])


def test_a_stored_forecast_is_made_once_and_kept(subset, tmp_path, monkeypatch):
    history = History.from_subset(subset)
    start = history.n_days - PERIOD
    path = tmp_path / "forecasts" / "validation_tsb_negbin.npz"
    made = []

    def counting(name, cfg=None):
        made.append(name)
        return build_forecaster(name, cfg)

    monkeypatch.setattr(constrained, "build_forecaster", counting)
    first = constrained.stored_forecast(history, "tsb_negbin", start, 3, TAUS, {}, path)
    again = constrained.stored_forecast(history, "tsb_negbin", start, 3, TAUS, {}, path)

    assert made == ["tsb_negbin"] and path.is_file()
    assert again.key == first.key and again.taus == TAUS == first.taus
    assert (again.method, again.test_start, again.horizon) == ("tsb_negbin", start, 3)
    np.testing.assert_array_equal(again.quantiles, first.quantiles)
    # It holds the forecaster's quantiles in whole units, for every day of the period.
    direct = build_forecaster("tsb_negbin")(history, start, 3, TAUS)
    assert first.quantiles.shape == (len(TAUS), PERIOD, 30)
    np.testing.assert_array_equal(first.quantiles, np.ceil(direct))

    # Other settings, another period or other data: the file is not used, and is replaced.
    constrained.stored_forecast(
        history, "tsb_negbin", start, 3, TAUS, {"smoothing_alpha": 0.3}, path
    )
    constrained.stored_forecast(history, "tsb_negbin", start + 1, 3, TAUS, {}, path)
    shorter = History.from_subset(subset, end=history.n_days - 1)
    constrained.stored_forecast(shorter, "tsb_negbin", start, 3, TAUS, {}, path)
    assert len(made) == 4
    assert constrained.load_forecast(path).quantiles.shape[1] == PERIOD - 1
    with pytest.raises(ValueError, match="ordering rule"):
        constrained.stored_forecast(history, "ma_cover", start, 3, TAUS)


def test_a_forecast_on_file_is_read_and_nothing_is_made(subset, tmp_path, monkeypatch):
    history = History.from_subset(subset)
    start = history.n_days - PERIOD
    path = tmp_path / "forecasts" / "validation_tsb_negbin.npz"
    assert constrained.kept_forecast(history, "tsb_negbin", start, 3, TAUS, {}, path) is None
    assert constrained.kept_forecast(history, "tsb_negbin", start, 3, TAUS, {}) is None
    made = constrained.stored_forecast(history, "tsb_negbin", start, 3, TAUS, {}, path)
    written = path.read_bytes()

    def no_fit(name, cfg=None):
        raise AssertionError(f"{name} was forecast again")

    monkeypatch.setattr(constrained, "build_forecaster", no_fit)
    kept = constrained.kept_forecast(history, "tsb_negbin", start, 3, TAUS, {}, path)
    assert kept.key == made.key
    np.testing.assert_array_equal(kept.quantiles, made.quantiles)
    # Other settings, another period, other levels, other data or another method: the file
    # is not the forecast asked for. Nothing is made in its place and the file stays.
    shorter = History.from_subset(subset, end=history.n_days - 1)
    for other in (
        (history, "tsb_negbin", start, 3, TAUS, {"smoothing_alpha": 0.3}),
        (history, "tsb_negbin", start + 1, 3, TAUS, {}),
        (history, "tsb_negbin", start, 4, TAUS, {}),
        (history, "tsb_negbin", start, 3, constrained.level_grid(0.1), {}),
        (shorter, "tsb_negbin", start, 3, TAUS, {}),
        (history, "ma_negbin", start, 3, TAUS, {}),
    ):
        assert constrained.kept_forecast(*other, path) is None
    assert path.read_bytes() == written


def test_stored_levels_with_no_limit_give_the_decision_totals_of_the_backtest(subset, case):
    # The backtest at three levels that the forecasts store, on the same 84 days.
    levels = (0.7, 0.85, 0.95)
    fold = holdout_fold(subset.demand.shape[0], PERIOD, min_train_days=150)
    ran = backtest(
        subset,
        {method: build_forecaster(method) for method in case["forecasts"]},
        [fold],
        lead_time=2,
        taus=levels,
        holding_rate_per_day=0.015,
        stockout_margin=0.30,
        warmup_days=2,
    ).cells

    cells = constrained.level_cells(
        case["demand"], case["outcome"], case["forecasts"], levels, lead_time=2, warmup_days=2
    )

    assert cells.taus == levels and cells.block_days == ran.block_days == 7
    assert list(cells.methods) == list(case["forecasts"])
    for name in ("measured", "demand"):
        np.testing.assert_array_equal(cells.shared[name], ran.shared[name])
    for method in case["forecasts"]:
        for name in ("holding_value", "lost_value", "sales", "on_hand", "stockout_days"):
            np.testing.assert_allclose(
                cells.methods[method][name], ran.methods[method][name], rtol=1e-12, atol=1e-12
            )
    assert cells.methods["tsb_negbin"]["sales"].shape == (3, PERIOD // 7, 30)
    # A higher level sells at least as much, and the warm-up is left out.
    sold = cells.methods["tsb_negbin"]["sales"].sum(axis=(1, 2))
    assert sold[0] < sold[1] < sold[2] <= case["demand"][2:].sum()
    assert cells.shared["measured"].sum() == (PERIOD - 2) * 30
    # No forecast is scored: the metrics of a decision are there, the pinball loss is not.
    metrics = bootstrap.point_metrics(cells.shared, cells.methods["tsb_negbin"], 0.015, 0.30)
    assert np.isnan(metrics["pinball_loss"]).all() and np.isfinite(metrics["fill_rate"]).all()
    assert not cells.shared["scored"].any()

    with pytest.raises(ValueError, match="stores no level"):
        constrained.level_cells(
            case["demand"], case["outcome"], case["forecasts"], (0.7, 0.72), lead_time=2
        )
    with pytest.raises(ValueError, match="must rise"):
        constrained.level_cells(
            case["demand"], case["outcome"], case["forecasts"], (0.9, 0.7), lead_time=2
        )
    with pytest.raises(ValueError, match="does not cover"):
        constrained.level_cells(
            case["demand"][1:], case["outcome"], case["forecasts"], levels, lead_time=2
        )
    with pytest.raises(ValueError, match="At least one"):
        constrained.level_cells(case["demand"], case["outcome"], {}, levels, lead_time=2)


def test_with_no_limit_the_replay_is_the_order_up_to_policy(case):
    forecast = case["forecasts"]["tsb_negbin"]
    levels = levels_at(forecast.quantiles, TAUS, TARGET)
    expected = simulate(case["demand"], levels, lead_time=2)

    result, policy = constrained.replay(
        case["demand"], forecast, "no_limit", target=TARGET, lead_time=2
    )

    np.testing.assert_array_equal(result.orders, expected.orders)
    np.testing.assert_array_equal(result.on_hand_end, expected.on_hand_end)
    np.testing.assert_allclose(policy.used, expected.orders.sum(axis=1))
    base = constrained.capacity_base(
        case["demand"], forecast, np.ones(30), target=TARGET, lead_time=2, warmup_days=2
    )
    assert base == pytest.approx(expected.orders[2:].sum() / (PERIOD - 2))
    with pytest.raises(ValueError, match="does not cover"):
        constrained.replay(case["demand"][1:], forecast, "no_limit", target=TARGET, lead_time=2)


def test_the_grid_has_a_row_per_forecast_arm_and_limit(case):
    table, _, bases = grid(case, thetas=[50.0, 0.8])
    keys = ["limit", "method", "arm", "theta"]

    assert len(table) == 2 * 2 * (1 + 3 * 2) and not table.duplicated(keys).any()
    assert set(table["limit"]) == {"units", "value"}
    assert set(table["method"]) == {"tsb_negbin", "ma_negbin"}
    free = table[table["arm"] == "no_limit"].set_index(["limit", "method"])
    assert np.isinf(free["theta"]).all() and (free["binding_days"] == 0).all()
    assert free["capacity_used"].isna().all()
    # The base is what the reference asks for on an average day with no limit.
    np.testing.assert_allclose(free.xs("tsb_negbin", level="method")["asked_over_base"], 1.0)
    assert (free["asked_peak_over_base"] > 1.0).all()

    # The row with no limit is the order-up-to policy, valued at the prices of the period.
    forecast = case["forecasts"]["tsb_negbin"]
    run = simulate(case["demand"], levels_at(forecast.quantiles, TAUS, TARGET), lead_time=2)
    mask = (np.arange(PERIOD) >= 2)[:, None]
    expected = evaluate.summarize(run, case["outcome"], 0.015, 0.30, mask=mask)
    for name, value in expected.items():
        assert free.loc[("units", "tsb_negbin"), name] == pytest.approx(value), name
    assert free.loc[("units", "tsb_negbin"), "units_per_day"] == pytest.approx(bases["units"])

    metrics = [*expected, "fill_rate_value", "units_per_day"]
    for (kind, method), reference in free.iterrows():
        mine = table[(table["limit"] == kind) & (table["method"] == method)]
        loose = mine[mine["theta"] == 50.0]
        tight = mine[mine["theta"] == 0.8]
        # A limit that never binds changes nothing.
        assert len(loose) == 3 and (loose["binding_days"] == 0).all()
        for name in metrics:
            np.testing.assert_allclose(loose[name], reference[name], err_msg=name)
        np.testing.assert_allclose(loose["capacity"], 50.0 * bases[kind])
        # A limit below what is asked for binds on most days, is never exceeded, and costs sales.
        assert (tight["binding_days"] > 0.5).all()
        assert (tight["capacity_used"] <= 1.0 + 1e-9).all() and (tight["capacity_used"] > 0.9).all()
        assert (tight["fill_rate"] < reference["fill_rate"]).all()
        assert (tight["stockout_cost"] > reference["stockout_cost"]).all()

    # With a limit in value, marginal analysis is the common level.
    by_arm = table[(table["limit"] == "value") & (table["theta"] == 0.8)].set_index(
        ["method", "arm"]
    )
    for method in ("tsb_negbin", "ma_negbin"):
        for name in metrics:
            assert (
                by_arm.loc[(method, "marginal"), name] == by_arm.loc[(method, "common_level"), name]
            )
    # In units they differ, and marginal analysis loses less value.
    by_arm = table[(table["limit"] == "units") & (table["theta"] == 0.8)].set_index(
        ["method", "arm"]
    )
    marginal = by_arm.xs("marginal", level="arm")
    common = by_arm.xs("common_level", level="arm")
    assert (marginal["fill_rate"] != common["fill_rate"]).all()
    assert (marginal["fill_rate_value"] > common["fill_rate_value"]).all()


def test_bad_grid_settings_are_rejected(case):
    with pytest.raises(ValueError, match="not arms"):
        grid(case, thetas=[1.0], arms=["no_limit"])
    with pytest.raises(ValueError, match="not arms"):
        grid(case, thetas=[1.0], arms=["fair_share"])
    with pytest.raises(ValueError, match="positive"):
        grid(case, thetas=[0.0])


def hand_cells(n_runs=2, n_blocks=3, n_items=4, seed=0):
    """Totals made up by hand: sales below demand, everything else positive."""
    rng = np.random.default_rng(seed)
    demand = rng.uniform(5.0, 20.0, size=(n_blocks, n_items))
    price = rng.uniform(1.0, 4.0, size=n_items)
    sold = rng.uniform(0.5, 1.0, size=(n_runs, n_blocks, n_items))
    sums = {
        "sales": sold * demand,
        "sales_value": sold * demand * price,
        "lost_value": (1.0 - sold) * demand * price,
        "holding_value": rng.uniform(10.0, 30.0, size=sold.shape),
        "on_hand": rng.uniform(5.0, 15.0, size=sold.shape),
        "stockout_days": rng.integers(0, 4, size=sold.shape).astype(float),
    }
    runs = pd.DataFrame(
        {
            "limit": "units",
            "method": "tsb_negbin",
            "arm": ["no_limit", "pro_rata", "common_level", "marginal"][:n_runs],
            "theta": [np.inf] + [1.0] * (n_runs - 1),
            "capacity": [np.inf] + [10.0] * (n_runs - 1),
            "base": 10.0,
        }
    )
    return constrained.GridCells(
        runs=runs,
        block_days=7,
        shared={
            "measured": np.full((n_blocks, n_items), 7.0),
            "demand": demand,
            "demand_value": demand * price,
        },
        sums=sums,
        asked=np.full((n_runs, 7 * n_blocks), 12.0),
        used=np.full((n_runs, 7 * n_blocks), 10.0),
        weekday=np.arange(7 * n_blocks) % 7,
        measured=np.ones(7 * n_blocks, dtype=bool),
        labels={},
        meta={},
    )


def test_a_replicate_counts_each_cell_as_often_as_its_block_and_item_are_drawn():
    cells = hand_cells()
    blocks, items = bootstrap.resample_weights(3, 4, 50, seed=1)

    replicates = constrained.resample_runs(cells, 0.01, 0.2, n_boot=50, seed=1)

    assert replicates.runs is cells.runs and replicates.confidence == 0.95
    for name in constrained.METRICS:
        assert replicates.point[name].shape == (2,)
        assert replicates.draws[name].shape == replicates.week_draws[name].shape == (50, 2)
    for kind, item_weights in (("draws", items), ("week_draws", np.ones_like(items))):
        draws = getattr(replicates, kind)
        for r in (0, 7, 49):
            weight = blocks[r][:, None] * item_weights[r][None, :]

            def total(values, weight=weight):
                return (values * weight).sum(axis=(-2, -1))

            days = total(cells.shared["measured"]) / 4
            holding = 0.01 * total(cells.sums["holding_value"]) / days
            lost = 0.2 * total(cells.sums["lost_value"]) / days
            expected = {
                "fill_rate": total(cells.sums["sales"]) / total(cells.shared["demand"]),
                "fill_rate_value": total(cells.sums["sales_value"])
                / total(cells.shared["demand_value"]),
                "cost": holding + lost,
                "holding_cost": holding,
                "stockout_cost": lost,
                "days_of_supply": total(cells.sums["on_hand"]) / total(cells.shared["demand"]),
                "stockout_free_days": 1.0
                - total(cells.sums["stockout_days"]) / total(cells.shared["measured"]),
            }
            for name, value in expected.items():
                np.testing.assert_allclose(draws[name][r], value, err_msg=f"{kind} {name}")
    # On the data every cell counts once, and a cost is per day.
    np.testing.assert_allclose(
        replicates.point["cost"],
        (0.01 * cells.sums["holding_value"] + 0.2 * cells.sums["lost_value"]).sum(axis=(1, 2)) / 21,
    )

    # Only the items that are kept count.
    keep = np.array([True, False, True, False])
    part = constrained.resample_runs(cells, 0.01, 0.2, n_boot=50, seed=1, keep=keep)
    np.testing.assert_allclose(
        part.point["fill_rate"],
        cells.sums["sales"][:, :, keep].sum(axis=(1, 2)) / cells.shared["demand"][:, keep].sum(),
    )
    np.testing.assert_allclose(
        part.point["holding_cost"],
        0.01 * cells.sums["holding_value"][:, :, keep].sum(axis=(1, 2)) / 21,
    )
    for bad in (np.zeros(4, dtype=bool), np.ones(3, dtype=bool)):
        with pytest.raises(ValueError, match="keep"):
            constrained.resample_runs(cells, 0.01, 0.2, n_boot=5, keep=bad)


def test_the_totals_kept_by_the_grid_give_back_its_metrics(case, tmp_path):
    half = np.where(np.arange(30) < 12, "first", "second")
    table, cells, bases = grid(case, thetas=[1.0, 0.8], labels={"half": half}, meta={"a": [1.5]})
    days = PERIOD - 2

    assert list(cells.runs.columns) == [
        *constrained.RUN_KEYS,
        "capacity",
        "base",
        *constrained.RUN_USE,
    ]
    pd.testing.assert_frame_equal(cells.runs[constrained.RUN_KEYS], table[constrained.RUN_KEYS])
    assert "base" not in table and set(cells.runs["base"]) == set(bases.values())
    assert cells.block_days == 7 and cells.measured.sum() == days
    for name in constrained.RUN_SUMS:
        assert cells.sums[name].shape == (len(table), 12, 30)
    for name in constrained.RUN_SHARED:
        assert cells.shared[name].shape == (12, 30)
    np.testing.assert_allclose(cells.shared["measured"].sum(axis=0), days)
    np.testing.assert_allclose(cells.shared["demand"].sum(), case["demand"][2:].sum())
    assert cells.asked.shape == cells.used.shape == (len(table), PERIOD)
    np.testing.assert_array_equal(cells.weekday, np.arange(PERIOD) % 7)

    replicates = constrained.resample_runs(cells, *BOOT)
    point = replicates.point
    for name in ("fill_rate", "fill_rate_value", "days_of_supply", "stockout_free_days"):
        np.testing.assert_allclose(point[name], table[name], err_msg=name)
    for name, column in (("cost", "total_cost"), ("holding_cost", "holding_cost")):
        np.testing.assert_allclose(point[name] * days, table[column], err_msg=name)
    np.testing.assert_allclose(point["stockout_cost"] * days, table["stockout_cost"])

    runs = constrained.run_table(replicates)
    assert len(runs) == len(table)
    for name in constrained.METRICS:
        np.testing.assert_allclose(runs[name], point[name])
        assert (runs[f"{name}_lower"] <= runs[f"{name}_upper"]).all()
    assert (runs["cost_lower"] < runs["cost"]).all() and (runs["cost"] < runs["cost_upper"]).all()
    np.testing.assert_allclose(runs["binding_days"], table["binding_days"])

    # The totals come back from a file, in single precision.
    path = tmp_path / "kept" / "cells.npz"
    constrained.save_grid(cells, path)
    kept = constrained.load_grid(path)
    pd.testing.assert_frame_equal(kept.runs, cells.runs, check_dtype=False)
    assert kept.block_days == 7 and kept.meta == {"a": [1.5]}
    np.testing.assert_array_equal(kept.labels["half"], half)
    for name in ("asked", "used", "weekday", "measured"):
        np.testing.assert_array_equal(getattr(kept, name), getattr(cells, name))
    for group in ("shared", "sums"):
        assert set(getattr(kept, group)) == set(getattr(cells, group))
        for name, values in getattr(cells, group).items():
            np.testing.assert_allclose(getattr(kept, group)[name], values, rtol=1e-6)
    again = constrained.resample_runs(kept, *BOOT)
    np.testing.assert_allclose(again.point["cost"], point["cost"], rtol=1e-5)


def test_every_comparison_of_the_grid_is_paired_and_has_two_intervals(case):
    table, cells, _ = grid(case, thetas=[50.0, 0.8])
    replicates = constrained.resample_runs(cells, *BOOT)
    cost = table.set_index(constrained.RUN_KEYS)["total_cost"]

    frame = constrained.differences(replicates, "tsb_negbin")

    kinds = frame.groupby("comparison").size()
    # 2 kinds of limit, 2 forecasts, 3 rules, 2 limits.
    assert kinds["limit"] == 2 * 2 * 3 * 2 and kinds["rule"] == 2 * 2 * 3 * 2
    assert kinds["forecast"] == 2 * (1 + 3 * 2) and kinds["forecast_change"] == 2 * 3 * 2
    # Against the reference with pro rata: two rules of the reference and three of the
    # other forecast at each limit, and the other forecast with no limit.
    assert kinds["corner"] == 2 * (5 * 2 + 1)
    assert (frame["value_lower"] <= frame["value_upper"]).all()
    assert (frame["weeks_lower"] <= frame["weeks_upper"]).all()

    def value(comparison, **where):
        rows = frame[frame["comparison"] == comparison]
        for name, wanted in where.items():
            rows = rows[rows[name] == wanted]
        assert len(rows) == 1, (comparison, where)
        return rows.iloc[0]

    def percent(key, other):
        return 100.0 * (cost[key] / cost[other] - 1.0)

    for kind in ("units", "value"):
        for method in ("tsb_negbin", "ma_negbin"):
            free = (kind, method, "no_limit", np.inf)
            for arm in ("pro_rata", "common_level", "marginal"):
                at = {"limit": kind, "method": method, "arm": arm}
                tight = value("limit", theta=0.8, **at)
                assert tight["value"] == pytest.approx(percent((kind, method, arm, 0.8), free))
                assert tight["against_arm"] == "no_limit" and tight["against_method"] == method
                assert tight["value_lower"] > 0 and tight["weeks_lower"] > 0
                # A limit that never binds costs nothing, in every replicate.
                loose = value("limit", theta=50.0, **at)
                assert loose[["value", "value_lower", "value_upper", "weeks_upper"]].eq(0).all()
            rule = value(
                "rule", limit=kind, method=method, arm="marginal", theta=0.8, against_arm="pro_rata"
            )
            assert rule["value"] == pytest.approx(
                percent((kind, method, "marginal", 0.8), (kind, method, "pro_rata", 0.8))
            )
        # The other forecast against the reference: same rule, same limit.
        for arm, theta in (("no_limit", np.inf), ("marginal", 0.8)):
            gap = value("forecast", limit=kind, method="ma_negbin", arm=arm, theta=theta)
            assert gap["against_method"] == "tsb_negbin" and gap["against_arm"] == arm
            assert gap["value"] == pytest.approx(
                percent((kind, "ma_negbin", arm, theta), (kind, "tsb_negbin", arm, theta))
            )
        free_gap = value("forecast", limit=kind, method="ma_negbin", arm="no_limit")["value"]
        change = value("forecast_change", limit=kind, method="ma_negbin", arm="marginal", theta=0.8)
        assert change["value"] == pytest.approx(gap["value"] - free_gap)
        loose = value("forecast_change", limit=kind, method="ma_negbin", arm="marginal", theta=50.0)
        assert loose["value"] == pytest.approx(0.0, abs=1e-9)
        # The corners: a better rule alone, another forecast alone, and both.
        for method, arm in (
            ("tsb_negbin", "marginal"),
            ("ma_negbin", "pro_rata"),
            ("ma_negbin", "marginal"),
        ):
            corner = value("corner", limit=kind, method=method, arm=arm, theta=0.8)
            assert corner["against_method"] == "tsb_negbin" and corner["against_arm"] == "pro_rata"
            assert corner["value"] == pytest.approx(
                percent((kind, method, arm, 0.8), (kind, "tsb_negbin", "pro_rata", 0.8))
            )
        assert value("corner", limit=kind, method="ma_negbin", arm="no_limit")["value"] == (
            pytest.approx(free_gap)
        )
    assert not len(
        frame[
            (frame["comparison"] == "corner")
            & (frame["method"] == "tsb_negbin")
            & (frame["arm"] == "pro_rata")
        ]
    )
    # With a limit in value, marginal analysis is the common level in every replicate.
    same = value(
        "rule",
        limit="value",
        method="tsb_negbin",
        arm="marginal",
        theta=0.8,
        against_arm="common_level",
    )
    assert same[["value", "value_lower", "value_upper", "weeks_lower", "weeks_upper"]].eq(0).all()

    # Another metric, and how the two sets of intervals agree.
    fill = constrained.differences(replicates, "tsb_negbin", metric="fill_rate")
    tight = fill[(fill["comparison"] == "limit") & (fill["theta"] == 0.8)]
    assert (tight["value_upper"] < 0).all()
    check = constrained.interval_check(frame).set_index("comparison")
    assert list(check.index) == list(dict.fromkeys(frame["comparison"]))
    np.testing.assert_array_equal(check["comparisons"], kinds[check.index])
    counted = check[["both", "two_way_only", "weeks_only", "neither"]].sum(axis=1)
    np.testing.assert_array_equal(counted, check["comparisons"])
    assert (check["width_ratio"] > 0).all()


def test_interval_check_counts_which_intervals_are_clear_of_zero():
    frame = pd.DataFrame(
        {
            "comparison": ["rule", "rule", "rule", "rule", "limit"],
            "value_lower": [1.0, -3.0, -1.0, -1.0, 0.0],
            "value_upper": [3.0, -1.0, 1.0, 1.0, 0.0],
            "weeks_lower": [0.5, -1.0, 0.5, -2.0, 0.0],
            "weeks_upper": [1.5, 1.0, 1.5, 2.0, 0.0],
        }
    )

    check = constrained.interval_check(frame).set_index("comparison")

    assert check.loc[
        "rule", ["comparisons", "both", "two_way_only", "weeks_only", "neither"]
    ].tolist() == [4, 1, 1, 1, 1]
    assert check.loc["rule", "width_ratio"] == pytest.approx(0.75)  # median of 0.5, 1, 0.5, 2
    assert check.loc["limit", "neither"] == 1 and np.isnan(check.loc["limit", "width_ratio"])


def test_the_fill_rate_inside_groups_of_items(case):
    half = np.where(np.arange(30) < 12, "first", "second")
    table, cells, _ = grid(case, thetas=[50.0, 0.8], limits=("units",))

    by_half = constrained.segment_table(cells, half, *BOOT, order=["second", "first", "third"])

    assert list(dict.fromkeys(by_half["segment"])) == ["second", "first"]
    assert len(by_half) == 2 * len(table)
    for name, keep in (("first", half == "first"), ("second", half == "second")):
        rows = by_half[by_half["segment"] == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[constrained.RUN_KEYS], table[constrained.RUN_KEYS])
        assert (rows["n_items"] == keep.sum()).all()
        demand = cells.shared["demand"][:, keep].sum()
        np.testing.assert_allclose(rows["demand_share"], demand / cells.shared["demand"].sum())
        np.testing.assert_allclose(
            rows["fill_rate"], cells.sums["sales"][:, :, keep].sum(axis=(1, 2)) / demand
        )
        free = rows[rows["arm"] == "no_limit"].set_index("method")["fill_rate"]
        limited = rows[rows["arm"] != "no_limit"]
        # Against the same forecast with no limit, in points; nothing for the run itself.
        assert rows.loc[rows["arm"] == "no_limit", ["drop", "vs_arm"]].isna().all().all()
        np.testing.assert_allclose(
            limited["drop"], 100.0 * (limited["fill_rate"] - limited["method"].map(free).to_numpy())
        )
        assert (
            (limited.loc[limited["theta"] == 50.0, ["drop", "drop_lower", "drop_upper"]] == 0)
            .all()
            .all()
        )
        assert (limited["drop_lower"] <= limited["drop"]).all()
        # Against the common level at the same limit.
        assert limited.loc[limited["arm"] == "common_level", "vs_arm"].isna().all()
        common = limited[limited["arm"] == "common_level"].set_index(["method", "theta"])[
            "fill_rate"
        ]
        other = limited[limited["arm"] == "marginal"]
        np.testing.assert_allclose(
            other["vs_arm"],
            100.0
            * (
                other["fill_rate"]
                - common.loc[list(zip(other["method"], other["theta"], strict=True))].to_numpy()
            ),
        )
    # One group of all items is the table of the grid.
    whole = constrained.segment_table(cells, np.full(30, "all"), *BOOT)
    np.testing.assert_allclose(whole["fill_rate"], table["fill_rate"])
    np.testing.assert_allclose(whole["fill_rate_value"], table["fill_rate_value"])
    assert (whole["demand_share"] == 1.0).all()
    with pytest.raises(ValueError, match="one entry per item"):
        constrained.segment_table(cells, half[:-1], *BOOT)

    np.testing.assert_array_equal(
        constrained.price_thirds(np.array([5.0, 1.0, 9.0, 2.0, 8.0, 4.0])),
        ["middle price", "low price", "high price", "low price", "high price", "middle price"],
    )


def test_the_limit_by_day_of_the_week(case):
    weekday = (np.arange(PERIOD) + 3) % 7
    table, cells, bases = grid(case, thetas=[1.0], limits=("units",), weekday=weekday)

    by_day = constrained.weekday_table(cells)

    assert len(by_day) == 7 * len(table) and set(by_day["weekday"]) == set(range(7))
    days = np.bincount(weekday[2:], minlength=7)
    for k, run in table.iterrows():
        rows = by_day[
            (by_day["method"] == run["method"]) & (by_day["arm"] == run["arm"])
        ].set_index("weekday")
        # The days of the week add up to the run.
        assert (rows["binding_days"] * days).sum() / days.sum() == pytest.approx(
            run["binding_days"]
        )
        assert (rows["asked_over_base"] * days).sum() / days.sum() == pytest.approx(
            run["asked_over_base"]
        )
        for day in (0, 4):
            mine = (weekday == day) & (np.arange(PERIOD) >= 2)
            assert rows.loc[day, "asked_over_base"] == pytest.approx(
                cells.asked[k, mine].mean() / bases["units"]
            )
            assert rows.loc[day, "used_over_base"] == pytest.approx(
                cells.used[k, mine].mean() / bases["units"]
            )
        if run["arm"] == "no_limit":
            assert (rows["binding_days"] == 0).all()
            np.testing.assert_allclose(rows["used_over_base"], rows["asked_over_base"])
        else:
            assert (rows["used_over_base"] <= 1.0 + 1e-9).all()


def test_the_report_and_its_figures_are_written_from_the_tables(case, tmp_path):
    half = np.where(np.arange(30) < 12, "first", "second")
    _, cells, bases = grid(case, thetas=[1.1, 0.8], labels={"half": half})
    tables = constrained.analyse(cells, "tsb_negbin", *BOOT, orders={"half": ["second", "first"]})

    assert set(tables) == {"runs", "differences", "segments", "weekdays"}
    assert set(tables["segments"]["grouping"]) == {"half"}
    assert list(dict.fromkeys(tables["segments"]["segment"])) == ["second", "first"]
    assert set(tables["differences"]["comparison"]) == set(constrained.COMPARISONS)

    settings = {
        "reference": "tsb_negbin",
        "target": TARGET,
        "bases": bases,
        "limit": "units",
        "control": "value",
        "main_arm": "marginal",
        "segment_theta": 0.8,
        "costs": {"holding_rate": 0.015, "stockout_margin": 0.30},
        "protection": 3,
        "periods": {"validation": "2015-04-27 to 2016-02-28."},
        "n_boot": 200,
        "confidence": 0.95,
        "block_days": 7,
        "left_out": ["The test period is left out."],
    }
    path = tmp_path / "out" / "constrained.md"
    constrained.write_report(
        path, {"validation": tables}, settings, {"cost": "figures/constrained.png"}
    )
    report = path.read_text(encoding="utf-8")

    for title in (
        "# Ordering under a shared limit",
        "## 1. When the limit binds",
        "## 2. What the limit costs",
        "## 3. The rules against each other",
        "## 4. The forecast and the rule",
        "## 5. Which items go short",
        "## 6. The control: a limit in value",
        "## 7. Intervals from weeks alone",
    ):
        assert title in report, title
    assert report.count("### Validation part") == 7 and "### Test period" not in report
    assert "![2. What the limit costs](figures/constrained.png)" in report
    assert "constrained_levers.png" not in report
    assert "0.8696 quantile" in report and "200 replicates" in report
    assert "- **Validation part**: 2015-04-27 to 2016-02-28." in report
    assert "- The test period is left out." in report
    assert "**TSB, negative binomial, by half**" in report
    assert "give the same runs, to the last digit" in report
    assert "| Monday |" in report and "| Marginal analysis against common level |" in report
    assert "nan" not in report.lower()
    # Prose is wrapped, and a piece of code is never broken over two lines.
    assert "`lost cost * (1 - level / target)`" in report
    assert not any(line.lstrip().startswith("* ") for line in report.splitlines())
    prose = [line for line in report.splitlines() if not line.startswith(("|", "!"))]
    assert max(len(line) for line in prose) <= 110

    # With one kind of limit there is no control section, and both parts get their tables.
    settings["control"] = None
    constrained.write_report(
        path,
        {"validation": tables, "test": tables},
        {**settings, "periods": {"validation": "a.", "test": "b."}},
    )
    report = path.read_text(encoding="utf-8")
    assert "## 6." not in report and report.count("### Test period") == 6
    assert report.index("### Test period") < report.index("### Validation part")

    pytest.importorskip("matplotlib")
    figures = constrained.plot_report(tables, tmp_path / "figures", settings, "validation")
    assert set(figures) == {"cost", "levers"}
    for figure in figures.values():
        assert figure.is_file() and figure.stat().st_size > 10_000


@pytest.fixture(scope="module")
def planned(subset, case):
    """The rolling program and the perfect-foresight plan for TSB, with a limit in units."""
    history = History.from_subset(subset)
    start = history.n_days - PERIOD
    forecasts = [
        constrained.stored_forecast(history, "tsb_negbin", start, days, TAUS)
        for days in (1, 2, 3, 4, 5)
    ]
    totals = constrained.horizon_totals(forecasts, 6)
    ranks = weekday_ranks(history.demand[:start], 6, 5)
    unit = np.ones(30)
    base = constrained.capacity_base(
        case["demand"], forecasts[2], unit, target=TARGET, warmup_days=2, lead_time=2
    )
    first = levels_at(forecasts[2].quantiles[:, 0], TAUS, TARGET)
    shared = {"start": first, "weight": unit, "lead_time": 2}
    runs, bounds = [], {}
    for theta in (np.inf, 0.9):
        orders, tight, seconds = constrained.plan_rolling(
            case["demand"],
            totals,
            ranks,
            limit=theta * base,
            holding_cost=0.015 * case["known"],
            lost_cost=0.30 * case["known"],
            **shared,
        )
        key = ("units", "tsb_negbin", "program", theta)
        runs.append(constrained.PlannedRun(*key, orders, tight, seconds))
    orders, tight, bounds[0.9] = constrained.plan_foresight(
        case["demand"],
        limit=0.9 * base,
        holding_cost=0.015 * case["outcome"],
        lost_cost=0.30 * case["outcome"],
        warmup_days=2,
        **shared,
    )
    nothing = np.full(PERIOD, np.nan)
    runs.append(
        constrained.PlannedRun("units", "tsb_negbin", "foresight", 0.9, orders, tight, nothing)
    )
    return {"runs": runs, "bounds": bounds, "base": base, "totals": totals}


def test_the_running_totals_of_the_program_come_from_forecasts_at_every_horizon(subset, planned):
    history = History.from_subset(subset)
    start = history.n_days - PERIOD
    totals = planned["totals"]

    assert totals.shape == (5, 6, PERIOD, 30) and totals.dtype == np.float32
    # The demand of more days is never less, level by level.
    assert (np.diff(totals, axis=0) >= -1e-6).mean() > 0.99
    one, two = (
        constrained.stored_forecast(history, "tsb_negbin", start, days, TAUS) for days in (1, 2)
    )
    with pytest.raises(ValueError, match="has the horizon 2"):
        constrained.horizon_totals([two], 6)
    with pytest.raises(ValueError, match="No forecast"):
        constrained.horizon_totals([], 6)
    other = constrained.stored_forecast(history, "ma_negbin", start, 2, TAUS)
    with pytest.raises(ValueError, match="one method"):
        constrained.horizon_totals([one, other], 6)


def test_planned_runs_stand_in_the_grid_next_to_the_arms(case, planned, tmp_path):
    runs, base = planned["runs"], planned["base"]
    table, cells, bases = grid(case, thetas=[0.9], limits=("units",), planned=runs)

    assert bases["units"] == pytest.approx(base)
    assert len(table) == 2 * (1 + 3) + 3
    by_run = table.set_index(["method", "arm", "theta"])
    program = by_run.loc[("tsb_negbin", "program", 0.9)]
    free = by_run.loc[("tsb_negbin", "program", np.inf)]
    foresight = by_run.loc[("tsb_negbin", "foresight", 0.9)]
    # The rows come after the arms of their forecast and are replays of the kept orders.
    assert list(table["arm"][:7]) == [
        "no_limit",
        "pro_rata",
        "common_level",
        "marginal",
        "program",
        "program",
        "foresight",
    ]
    assert program["units_per_day"] == pytest.approx(runs[1].orders[2:].sum() / (PERIOD - 2))
    assert program["capacity"] == pytest.approx(0.9 * base)
    assert program["capacity_used"] <= 1.0 + 1e-9 and program["binding_days"] > 0.3
    assert program["binding_days"] == pytest.approx(runs[1].tight[2:].mean())
    assert free["binding_days"] == 0.0 and np.isnan(free["capacity_used"])
    assert np.isnan(program["asked_over_base"]) and np.isnan(program["asked_peak_over_base"])
    k = int(np.flatnonzero((cells.runs["arm"] == "program").to_numpy())[1])
    assert np.isnan(cells.asked[k]).all()
    np.testing.assert_array_equal(cells.used[k], runs[1].orders.sum(axis=1))

    # Perfect foresight: no run of the same forecast and limit costs less than its bound,
    # and its own plan, rounded to whole units, stays close to it.
    bound = planned["bounds"][0.9] / (PERIOD - 2)
    limited = table[(table["method"] == "tsb_negbin") & (table["theta"] == 0.9)]
    assert (limited["total_cost"] / (PERIOD - 2) >= bound - 1e-6).all()
    assert foresight["total_cost"] / (PERIOD - 2) == pytest.approx(bound, rel=0.05)
    others = limited[limited["arm"] != "foresight"]
    assert foresight["total_cost"] < 0.8 * others["total_cost"].min()

    # Every planned run is compared with the arms before it and with no limit.
    replicates = constrained.resample_runs(cells, *BOOT)
    gaps = constrained.differences(replicates, "tsb_negbin")
    mine = gaps[gaps["arm"].isin(constrained.PLANNED_ARMS)]
    rule = mine[mine["comparison"] == "rule"]
    assert set(rule[rule["arm"] == "program"]["against_arm"]) == {
        "pro_rata",
        "common_level",
        "marginal",
    }
    assert set(rule[rule["arm"] == "foresight"]["against_arm"]) == {
        "pro_rata",
        "common_level",
        "marginal",
        "program",
    }
    limit = mine[mine["comparison"] == "limit"]
    assert len(limit) == 3 and (limit["against_arm"] == "no_limit").all()
    assert (rule[rule["arm"] == "foresight"]["value_upper"] < 0).all()
    assert mine[["value", "value_lower", "value_upper", "weeks_lower"]].notna().all().all()

    # By day of the week a planned run has what it used and nothing on what it asked for.
    weekdays = constrained.weekday_table(cells)
    mine = weekdays[weekdays["arm"] == "program"]
    assert len(mine) == 2 * 7 and mine["used_over_base"].notna().all()
    assert mine["binding_days"].isna().all() and mine["asked_over_base"].isna().all()

    # Kept and read back, the runs give the same grid.
    path = tmp_path / "validation_program.npz"
    constrained.save_planned(runs, {"scenarios": 6, "thetas": [0.9]}, path)
    kept, settings = constrained.load_planned(path)
    assert settings == {"scenarios": 6, "thetas": [0.9]}
    assert [run.key for run in kept] == [run.key for run in runs]
    again, _, _ = grid(case, thetas=[0.9], limits=("units",), planned=kept)
    pd.testing.assert_frame_equal(again, table)


def test_a_planned_run_must_belong_to_the_grid(case, planned):
    run = planned["runs"][0]
    for change in (
        {"limit": "value"},
        {"method": "croston"},
        {"arm": "marginal"},
        {"orders": run.orders[:, :5]},
        {"orders": np.vstack([run.orders, run.orders])},
    ):
        with pytest.raises(ValueError, match="planned run"):
            grid(
                case, thetas=[0.9], limits=("units",), planned=[dataclasses.replace(run, **change)]
            )


def test_constrained_command_stores_forecasts_and_writes_the_grid(tmp_path, capsys, monkeypatch):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=25, n_days=364, seed=2)
    config = cli.load_config(cli.DEFAULT_CONFIG)
    config["data"]["raw_dir"] = str(raw)
    config["tuning"]["params_file"] = str(tmp_path / "none.yaml")
    config["forecast"].pop("ml_params", None)
    config["backtest"].update({"n_folds": 3, "step_days": 28, "min_train_days": 150})
    config["capacity"].update(
        {"methods": ["ma_negbin", "tsb_negbin"], "thetas": [1.2, 0.9], "level_step": 0.05}
    )
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    config["compare"]["n_boot"] = 100
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    reports = tmp_path / "reports"

    cli.main(["constrained", "--config", str(path)])
    printed = capsys.readouterr().out

    assert "Service level with no limit: 0.8696" in printed
    assert (
        "theta times what tsb_negbin orders" in printed and "validation_constrained.csv" in printed
    )
    table = pd.read_csv(reports / "validation_constrained.csv")
    assert len(table) == 2 * 2 * (1 + 3 * 2) and set(table["part"]) == {"validation"}
    assert set(table["arm"]) == {"no_limit", "pro_rata", "common_level", "marginal"}
    for method in ("ma_negbin", "tsb_negbin"):
        assert (reports / "forecasts" / f"validation_{method}.npz").is_file()
    assert (
        constrained.load_forecast(reports / "forecasts" / "validation_tsb_negbin.npz").taus == TAUS
    )
    limited = table[table["arm"] != "no_limit"]
    assert (limited["capacity_used"] <= 1.0 + 1e-9).all()

    # A second run makes no forecast: the files are there.
    def no_fit(name, cfg=None):
        raise AssertionError(f"{name} was forecast again")

    monkeypatch.setattr(constrained, "build_forecaster", no_fit)
    again, cells = cli.run_constrained(config)
    pd.testing.assert_frame_equal(again, table, check_dtype=False)
    used = cells.meta
    assert used["reference"] == "tsb_negbin" and used["target"] == pytest.approx(20 / 23)
    assert used["part"] == "validation" and set(cells.labels) == {"demand pattern", "price"}
    monkeypatch.undo()

    # The runs are kept by week and item, and the report is written from them.
    kept = constrained.load_grid(reports / "validation_constrained_cells.npz")
    assert kept.meta == used and len(kept.runs) == len(table)
    assert kept.weekday[0] == pd.Timestamp(used["period"][:10]).day_of_week
    assert "Report with intervals" in printed and "constrained.md" in printed
    report = (reports / "constrained.md").read_text(encoding="utf-8")
    assert "### Validation part" in report and "### Test period" not in report
    assert "100 replicates" in report and "by demand pattern" in report
    runs = pd.read_csv(reports / "constrained_runs.csv")
    assert set(runs["part"]) == {"validation"} and len(runs) == len(table)
    np.testing.assert_allclose(runs["fill_rate"], table["fill_rate"])
    for name in ("differences", "segments", "weekdays"):
        assert len(pd.read_csv(reports / f"constrained_{name}.csv"))

    # The hold-out takes its limits from the validation part.
    cli.main(["constrained", "--holdout", "--config", str(path)])
    test = pd.read_csv(reports / "holdout_constrained.csv")
    assert set(test["part"]) == {"test"} and len(test) == len(table)
    keys = ["limit", "method", "arm", "theta"]
    both = table.merge(test, on=keys, suffixes=("_validation", "_test"))
    assert len(both) == len(table)
    finite = np.isfinite(both["capacity_validation"])
    np.testing.assert_allclose(
        both.loc[finite, "capacity_validation"], both.loc[finite, "capacity_test"]
    )
    assert not np.allclose(both["fill_rate_validation"], both["fill_rate_test"])
    assert (reports / "forecasts" / "holdout_tsb_negbin.npz").is_file()

    # With both parts run under the same settings the report has both.
    report = (reports / "constrained.md").read_text(encoding="utf-8")
    assert "### Validation part" in report and "### Test period" in report
    assert set(pd.read_csv(reports / "constrained_runs.csv")["part"]) == {"validation", "test"}
    capsys.readouterr()

    # A level set in the config replaces the rule. The other part, run under the old
    # level, is then left out of the report.
    config["capacity"]["level"] = 0.85
    _, cells = cli.run_constrained(config)
    assert cells.meta["target"] == 0.85
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cli.main(["constrained", "--config", str(path)])
    assert "test period was run with other settings" in capsys.readouterr().out
    report = (reports / "constrained.md").read_text(encoding="utf-8")
    assert "### Test period" not in report and "left out" in report
    with pytest.raises(FileNotFoundError):
        config["output"]["reports_dir"] = str(tmp_path / "empty")
        cli.run_constrained_report(config)


def test_constrained_command_plans_the_program_runs_and_keeps_them(tmp_path, capsys, monkeypatch):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=364, seed=3)
    config = cli.load_config(cli.DEFAULT_CONFIG)
    config["data"]["raw_dir"] = str(raw)
    config["tuning"]["params_file"] = str(tmp_path / "none.yaml")
    config["forecast"].pop("ml_params", None)
    config["backtest"].update({"n_folds": 2, "step_days": 28, "min_train_days": 150})
    config["capacity"].update(
        {
            "methods": ["tsb_negbin", "ma_negbin"],
            "limits": ["units"],
            "thetas": [1.2, 0.9],
            "level_step": 0.05,
            "program": {"thetas": [0.9], "scenarios": 5, "look_ahead": 1, "workers": 2},
        }
    )
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    config["compare"]["n_boot"] = 100
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    reports = tmp_path / "reports"

    # Without planned runs the grid has the rule arms only.
    before, cells = cli.run_constrained(config)
    assert cells.meta["program"] is None and not cells.meta["program_left_out"]
    assert "program" not in set(before["arm"])

    cli.main(["constrained", "--program", "--config", str(path)])
    printed = capsys.readouterr().out

    assert "Planning the orders of the program arms" in printed
    assert (
        "tsb_negbin, program, theta inf" in printed and "ma_negbin, foresight, theta 0.9" in printed
    )
    assert "Kept 6 planned runs." in printed
    # Forecasts at the horizons of 1 to 4 days: the one over the protection interval of
    # 3 days is the stored forecast of the rules.
    for method in ("tsb_negbin", "ma_negbin"):
        made = sorted(file.name for file in (reports / "forecasts").glob(f"validation_{method}*"))
        assert made == [f"validation_{method}{end}.npz" for end in ("", "_h1", "_h2", "_h4")]
    runs, settings = constrained.load_planned(reports / "validation_program.npz")
    assert [run.key[1:] for run in runs] == [
        (method, arm, theta)
        for method in ("tsb_negbin", "ma_negbin")
        for arm, theta in (("program", np.inf), ("program", 0.9), ("foresight", 0.9))
    ]
    assert (
        settings["scenarios"] == 5 and settings["look_ahead"] == 1 and settings["limit"] == "units"
    )
    assert all(len(keys) == 4 for keys in settings["forecasts"].values())
    program = runs[1]
    assert (program.orders == np.round(program.orders)).all()
    assert (program.orders.sum(axis=1) <= 0.9 * settings["base"] + 1e-9).all()
    assert np.isfinite(program.seconds).all() and program.tight.any()

    # The grid has them next to the arms, and the rule arms are as they were.
    table = pd.read_csv(reports / "validation_constrained.csv")
    assert len(table) == len(before) + 6
    rules = table[~table["arm"].isin(constrained.PLANNED_ARMS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(rules, before.reset_index(drop=True), check_dtype=False)
    by_run = table.set_index(["method", "arm", "theta"])
    for method in ("tsb_negbin", "ma_negbin"):
        bound = by_run.loc[(method, "foresight", 0.9), "total_cost"]
        assert bound < by_run.loc[(method, "program", 0.9), "total_cost"]
        assert bound < by_run.loc[(method, "marginal", 0.9), "total_cost"]
    report = (reports / "constrained.md").read_text(encoding="utf-8")
    assert "## 8. A program over several days" in report
    assert "for the next 4 days of demand" in report and "over 5 scenarios" in report
    assert "Against marginal analysis" in report and "Perfect foresight" in report
    assert "One plan took" in report
    assert max(len(line) for line in report.splitlines() if not line.startswith("|")) <= 110

    # A later run plans nothing, and one process gives the orders that two gave.
    def no_plan(*args, **kwargs):
        raise AssertionError("a program was solved again")

    monkeypatch.setattr(constrained, "plan_rolling", no_plan)
    monkeypatch.setattr(constrained, "plan_foresight", no_plan)
    again, cells = cli.run_constrained(config)
    pd.testing.assert_frame_equal(again, table, check_dtype=False)
    assert cells.meta["program"] == {
        "limit": "units",
        "thetas": [0.9],
        "look_ahead": 1,
        "scenarios": 5,
        "ranks": "same",
        "foresight": True,
    }
    assert cells.meta["program_seconds"] > 0
    monkeypatch.undo()
    config["capacity"]["program"]["workers"] = 1
    alone, _ = cli.run_program(config)
    for one, two in zip(alone, runs, strict=True):
        assert one.key == two.key
        np.testing.assert_allclose(one.orders, two.orders, atol=1e-6)

    # The test period plans its own orders under the limits of the validation part.
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cli.main(["constrained", "--program", "--holdout", "--config", str(path)])
    printed = capsys.readouterr().out
    assert "Kept 6 planned runs." in printed
    held, held_settings = constrained.load_planned(reports / "holdout_program.npz")
    assert [run.key for run in held] == [run.key for run in runs]
    assert held_settings["base"] == settings["base"] and held_settings["part"] != settings["part"]
    assert (held[1].orders.sum(axis=1) <= 0.9 * settings["base"] + 1e-9).all()
    test = pd.read_csv(reports / "holdout_constrained.csv")
    assert set(test["part"]) == {"test"} and len(test) == len(table)
    report = (reports / "constrained.md").read_text(encoding="utf-8")
    section = report[report.index("## 8. A program over several days") :]
    assert "### Validation part" in section and "### Test period" in section

    # Under other settings the kept runs are left out, and the command says so.
    config["capacity"]["program"]["scenarios"] = 7
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cli.main(["constrained", "--config", str(path)])
    printed = capsys.readouterr().out
    assert "made under other settings and are left out" in printed
    table = pd.read_csv(reports / "validation_constrained.csv")
    assert len(table) == len(before)
    assert "## 8." not in (reports / "constrained.md").read_text(encoding="utf-8")
    config["capacity"]["program"]["ranks"] = "weekly"
    with pytest.raises(ValueError, match="history"):
        cli.run_program(config)
