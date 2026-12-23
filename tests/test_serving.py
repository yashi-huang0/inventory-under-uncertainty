"""The serving layer on synthetic data: bundles, batch inference, orders, monitoring."""

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import cli, constrained, data, serving
from invopt.forecast import History, build_fitted_once
from invopt.forecast import ml as ml_module
from invopt.policy.allocate import allocate, unit_levels

REPO_ROOT = Path(__file__).resolve().parents[1]
TAUS = (0.5, 0.9, 0.99)
CUTOFF = 240  # 2011-09-26; the synthetic record has 300 days and ends on 2011-11-24
LAST_DAY, NEXT_DAY = "2011-11-24", "2011-11-25"
# A small model, so that a fit takes a moment.
SMALL = {"n_estimators": 40, "num_leaves": 15, "min_child_samples": 10}


def make_config(root: Path, raw: Path) -> dict:
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw)
    config["data"]["synthetic_dir"] = str(root / "synthetic")
    config["simulation"]["test_days"] = 60
    config["forecast"]["ml_params"] = {"lgbm_negbin": dict(SMALL)}
    config["forecast"]["ml_threads"] = 1
    # The tuned settings of the repo are not read: the file named here does not exist.
    config["tuning"]["params_file"] = str(root / "no_tuned_settings.yaml")
    config["serving"] = {"model_dir": str(root / "models")}
    config["output"]["reports_dir"] = str(root / "reports")
    return config


def load_history(config: dict) -> History:
    source = config["data"]
    return History.from_subset(
        data.load_m5(source["raw_dir"], source["store_id"], source["cat_id"])
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> SimpleNamespace:
    """Synthetic data, a config that points at it, and one bundle trained on it."""
    root = tmp_path_factory.mktemp("serving")
    raw = data.make_synthetic_m5(
        root / "raw", n_items=14, n_days=300, seed=7, dept_ids=("FOODS_1", "FOODS_2")
    )
    config = make_config(root, raw)
    history = load_history(config)
    bundle = serving.train(history, CUTOFF, config, "lgbm_negbin", root / "models")
    return SimpleNamespace(root=root, raw=raw, config=config, history=history, bundle=bundle)


def forbid_fits(monkeypatch) -> None:
    """Make every way to fit a model raise."""
    import lightgbm

    def no_fit(*args, **kwargs):
        raise AssertionError("A model was fitted.")

    monkeypatch.setattr(ml_module, "fit_mean", no_fit)
    monkeypatch.setattr(ml_module, "fit_quantiles", no_fit)
    monkeypatch.setattr(lightgbm.LGBMRegressor, "fit", no_fit)
    monkeypatch.setattr(lightgbm, "train", no_fit)


def blank_day(history: History) -> History:
    """The record with one more row, as a forecaster is given it on the day after the last."""
    demand = np.vstack([history.demand, np.zeros((1, history.demand.shape[1]))])
    prices = np.vstack([history.prices, history.prices[-1:]])
    dates = history.dates.append(pd.DatetimeIndex([history.dates[-1] + pd.Timedelta(days=1)]))
    return History(demand, prices, dates, history.calendar, history.items)


def changed_bundle(world, tmp_path: Path, change) -> Path:
    """A copy of the bundle whose manifest ``change`` has rewritten."""
    folder = tmp_path / "bundle"
    shutil.copytree(world.bundle.path, folder)
    manifest_file = folder / serving.MANIFEST_FILE
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    change(manifest)
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def write_stock(path: Path, history: History, on_hand=3, on_order=1, change=None) -> Path:
    """A stock file with the same stock for every item; ``change`` is (column, row, value)."""
    table = pd.DataFrame(
        {"item_id": serving.item_ids(history), "on_hand": on_hand, "on_order": on_order}
    )
    if change is not None:
        column, row, value = change
        table[column] = table[column].astype(object)
        table.loc[row, column] = value
    table.to_csv(path, index=False)
    return path


# ---- the bundle ----------------------------------------------------------------------------


def test_the_manifest_says_what_the_model_was_made_from(world):
    manifest = json.loads((world.bundle.path / serving.MANIFEST_FILE).read_text(encoding="utf-8"))
    model_file = world.bundle.path / serving.MODEL_FILE

    assert manifest["format_version"] == serving.FORMAT_VERSION
    assert manifest["model"] == "lgbm_negbin"
    assert world.bundle.path.name == f"lgbm_negbin-2011-09-26-{manifest['bundle_id']}"
    # A cutoff on row 240 holds back 91 + 2 days: the fit stops on row 147.
    assert manifest["training"] == {
        "cutoff": "2011-09-26",
        "record_start": "2011-01-29",
        "first_day": "2011-01-29",
        "last_day": str(world.history.dates[146].date()),
        "held_back_days": 93,
    }
    assert manifest["horizon"] == {"days": 3, "lead_time": 2, "review_period": 1}
    names = list(serving.feature_names(world.history, 3))
    assert manifest["features"]["names"] == names and manifest["features"]["count"] == len(names)
    assert {"lag_1", "price_ratio", "dept_FOODS_2"} <= set(names)
    assert manifest["hyperparameters"]["n_estimators"] == 40
    assert manifest["hyperparameters"]["tweedie_variance_power"] == pytest.approx(1.2)
    assert (manifest["train_days"], manifest["error_window"], manifest["seed"]) == (728, 91, 0)
    assert manifest["items"]["count"] == 14
    assert manifest["items"]["ids"] == list(world.history.items.index)
    assert set(manifest["libraries"]) == {"python", "numpy", "lightgbm"}
    assert manifest["model_file"]["sha256"] == serving.file_sha256(model_file)
    assert manifest["config_hash"] == serving.config_hash(world.config, "lgbm_negbin")
    trained = world.history.demand[:147]
    reference = manifest["reference"]
    assert reference["days"] == 147
    assert reference["mean_daily_units"] == pytest.approx(trained.sum(axis=1).mean(), abs=1e-6)
    assert reference["zero_share"] == pytest.approx((trained == 0).mean(), abs=1e-6)
    assert model_file.read_text(encoding="utf-8").startswith("tree")  # text, not a pickle


def test_a_reloaded_bundle_gives_the_forecasts_of_the_forecaster_in_memory(world):
    in_memory = build_fitted_once("lgbm_negbin", world.config["forecast"])
    expected = in_memory(world.history, CUTOFF, 3, TAUS)  # its first call, at the cutoff
    assert expected.shape == (3, 60, 14) and expected.max() > 0

    reloaded = serving.load_bundle(world.bundle.path)
    for day in (240, 241, 270, 299):
        np.testing.assert_array_equal(
            serving.predict(reloaded, world.history, day, TAUS), expected[:, day - CUTOFF]
        )
    np.testing.assert_array_equal(
        serving.predict_days(reloaded, world.history, CUTOFF, 300, TAUS), expected
    )
    # The day after the record ends: the forecaster in memory on a record one row longer.
    later = in_memory(blank_day(world.history), 300, 3, TAUS)
    np.testing.assert_array_equal(serving.predict(reloaded, world.history, 300, TAUS), later[:, 0])
    # A second load of the same files gives the same numbers.
    again = serving.load_bundle(world.bundle.path)
    np.testing.assert_array_equal(
        serving.predict(again, world.history, 270, TAUS), expected[:, 270 - CUTOFF]
    )


def test_the_same_data_and_settings_give_the_same_bundle(world, tmp_path):
    second = serving.train(world.history, CUTOFF, world.config, "lgbm_negbin", tmp_path / "models")

    assert second.id == world.bundle.id
    assert second.path.name == world.bundle.path.name
    assert (second.path / serving.MODEL_FILE).read_bytes() == (
        world.bundle.path / serving.MODEL_FILE
    ).read_bytes()
    # Rows from the cutoff on are not read by the fit.
    demand = world.history.demand.copy()
    demand[CUTOFF:] += 25.0
    other = dataclasses.replace(world.history, demand=demand)
    third = serving.train(other, CUTOFF, world.config, "lgbm_negbin", tmp_path / "other")
    assert third.id == world.bundle.id
    assert serving.latest_bundle(tmp_path / "models", "lgbm_negbin") == second.path
    with pytest.raises(serving.ServingError, match="No bundle"):
        serving.latest_bundle(tmp_path / "nothing_here")


def test_batch_inference_fits_no_model(world, monkeypatch, tmp_path):
    forbid_fits(monkeypatch)
    with pytest.raises(AssertionError, match="A model was fitted"):
        serving.train(world.history, CUTOFF, world.config, "lgbm_negbin", tmp_path / "models")

    bundle = serving.load_bundle(world.bundle.path)
    quantiles = serving.predict_days(bundle, world.history, CUTOFF, 301, TAUS)
    assert quantiles.shape == (3, 61, 14) and np.isfinite(quantiles).all()
    lines, _ = serving.replenish(bundle, world.history, 300, 30.0, world.config)
    assert len(lines) == 14
    assert serving.monitor(bundle, world.config)["status"] in ("ok", "warn")


def test_a_forecast_reads_no_row_of_its_day_or_later(world):
    expected = serving.predict(world.bundle, world.history, 270, TAUS)
    demand, prices = world.history.demand.copy(), world.history.prices.copy()
    demand[270:] += 50.0
    prices[270:] *= 3.0
    other = dataclasses.replace(world.history, demand=demand, prices=prices)

    np.testing.assert_array_equal(serving.predict(world.bundle, other, 270, TAUS), expected)
    assert not np.array_equal(serving.predict(world.bundle, other, 275, TAUS), expected)


# ---- what a bundle refuses -----------------------------------------------------------------


def test_only_a_model_with_a_text_format_is_kept(world, tmp_path):
    for name in ("glm_negbin", "lgbm_quantile", "tsb_negbin"):
        with pytest.raises(serving.ServingError, match="cannot be kept as a bundle"):
            serving.train(world.history, CUTOFF, world.config, name, tmp_path)
    with pytest.raises(serving.ServingError, match="cutoff must leave"):
        serving.train(world.history, 2, world.config, "lgbm_negbin", tmp_path)
    with pytest.raises(serving.ServingError, match="Too little history"):
        serving.train(world.history, 12, world.config, "lgbm_negbin", tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_bundle_of_another_format_or_model_is_refused(world, tmp_path):
    def version(manifest):
        manifest["format_version"] = 99

    def model(manifest):
        manifest["model"] = "xgb_negbin"

    with pytest.raises(serving.BundleError, match="format version 99"):
        serving.load_bundle(changed_bundle(world, tmp_path / "a", version))
    with pytest.raises(serving.BundleError, match="holds the model 'xgb_negbin'"):
        serving.load_bundle(changed_bundle(world, tmp_path / "b", model))
    with pytest.raises(serving.BundleError, match="not a manifest"):
        serving.load_bundle(
            changed_bundle(world, tmp_path / "c", lambda manifest: manifest.clear())
        )
    with pytest.raises(serving.BundleError, match="is no bundle"):
        serving.load_bundle(tmp_path / "nowhere")


def test_a_model_file_that_was_changed_is_refused(world, tmp_path):
    folder = changed_bundle(world, tmp_path, lambda manifest: None)
    serving.load_bundle(folder)  # the copy as it is loads
    with open(folder / serving.MODEL_FILE, "a", encoding="utf-8") as handle:
        handle.write("\n")

    with pytest.raises(serving.BundleError, match="not the file its manifest describes"):
        serving.load_bundle(folder)


def test_other_features_than_the_model_was_trained_on_are_refused(world, tmp_path):
    # The departments are features: with other departments the columns are others.
    items = world.history.items.assign(dept_id="FOODS_9")
    other = dataclasses.replace(world.history, items=items)
    with pytest.raises(serving.BundleError, match="features built now are not the"):
        serving.predict(world.bundle, other, 270, TAUS)

    def one_less(manifest):
        manifest["features"]["names"].pop(3)

    stale = serving.load_bundle(changed_bundle(world, tmp_path, one_less))
    with pytest.raises(serving.BundleError, match="1 new .lag_7."):
        serving.predict(stale, world.history, 270, TAUS)


def test_another_protection_interval_than_the_bundle_has_is_refused(world):
    config = json.loads(json.dumps(world.config))
    config["simulation"]["lead_time"] = 5

    with pytest.raises(serving.BundleError, match="over 3 days.*interval of 6 days"):
        serving.replenish(world.bundle, world.history, 300, 30.0, config)
    with pytest.raises(serving.BundleError, match="over 3 days"):
        serving.monitor(world.bundle, config)
    assert serving.check_bundle(world.bundle, world.history, 3) == CUTOFF


def test_other_items_than_the_bundle_has_are_refused(world):
    history = world.history
    fewer = History(
        history.demand[:, 1:],
        history.prices[:, 1:],
        history.dates,
        history.calendar,
        history.items.iloc[1:],
    )
    with pytest.raises(serving.BundleError, match="0 the bundle does not know and 1 of the bundle"):
        serving.predict(world.bundle, fewer, 270, TAUS)

    order = np.r_[1, 0, 2:14]
    turned = History(
        history.demand[:, order],
        history.prices[:, order],
        history.dates,
        history.calendar,
        history.items.iloc[order],
    )
    with pytest.raises(serving.BundleError, match="same items in another order"):
        serving.predict(world.bundle, turned, 270, TAUS)

    later = History(
        history.demand[7:], history.prices[7:], history.dates[7:], history.calendar, history.items
    )
    with pytest.raises(serving.BundleError, match="record starts on 2011-02-05"):
        serving.predict(world.bundle, later, 270, TAUS)


def test_a_date_out_of_range_is_refused(world):
    assert serving.row_of(world.history, LAST_DAY) == 299
    assert serving.row_of(world.history, NEXT_DAY) == serving.row_of(world.history) == 300
    for date in ("2011-11-26", "2010-12-31"):
        with pytest.raises(serving.ServingError, match="outside the record, which runs from"):
            serving.row_of(world.history, date)
    with pytest.raises(serving.ServingError, match="is not a date"):
        serving.row_of(world.history, "the day after tomorrow")
    # The bundle forecasts no day before its cutoff and none beyond the day after the record.
    for day in (239, 301):
        with pytest.raises(serving.ServingError, match="from its cutoff, 2011-09-26"):
            serving.predict(world.bundle, world.history, day, TAUS)
    with pytest.raises(serving.ServingError, match="start before the training cutoff"):
        serving.monitor(world.bundle, world.config, date="2011-10-10")


# ---- orders --------------------------------------------------------------------------------


def test_orders_are_those_of_the_allocation_rules_on_the_forecast(world):
    history, config = world.history, world.config
    on_hand = np.arange(14.0) % 4
    on_order = np.ones(14)
    taus = constrained.level_grid(0.01)
    target = constrained.interval_level(0.015, 0.30, 2, 1)
    quantiles = serving.predict(world.bundle, history, 300, taus)
    price = constrained.known_price(history.prices, 300)
    units = unit_levels(quantiles, taus, on_hand + on_order, target)
    wanted = np.bincount(units[0], minlength=14)
    assert wanted.sum() > 20

    for rule in serving.RULES:
        for limit_in, capacity in (("units", 12.0), ("value", 40.0)):
            lines, summary = serving.replenish(
                world.bundle, history, 300, capacity, config, (on_hand, on_order), rule, limit_in
            )
            weight = constrained.capacity_weight(limit_in, price)
            expected = allocate(rule, *units, 14, capacity, weight, 0.30 * price, target)
            np.testing.assert_array_equal(lines["order_units"], expected)
            np.testing.assert_array_equal(lines["wanted_units"], wanted)
            assert weight @ lines["order_units"] <= capacity
            assert summary["limit"]["counted_in"] == limit_in and summary["rule"] == rule
            assert summary["totals"]["order_units"] == lines["order_units"].sum()
            assert summary["items_cut"] == (lines["order_units"] < lines["wanted_units"]).sum()
            assert summary["stock_from"] == "file" and summary["date"] == NEXT_DAY

    free, _ = serving.replenish(world.bundle, history, 300, 1e9, config, (on_hand, on_order))
    np.testing.assert_array_equal(free["order_units"], wanted)
    none, _ = serving.replenish(world.bundle, history, 300, 0.0, config, (on_hand, on_order))
    assert none["order_units"].sum() == 0


def test_no_day_orders_more_than_the_capacity_and_each_item_has_one_row(world):
    ids = serving.item_ids(world.history)
    assert ids[0] == "FOODS_1_001" and len(set(ids)) == 14
    binding = 0
    for day in (240, 245, 260, 281, 300):
        for capacity in (5.0, 25.0):
            lines, summary = serving.replenish(
                world.bundle, world.history, day, capacity, world.config
            )
            assert lines["item_id"].tolist() == ids  # one row per item, none twice
            assert list(lines.columns) == [
                "item_id",
                "on_hand",
                "on_order",
                "wanted_units",
                "order_units",
            ]
            assert lines["order_units"].sum() <= capacity
            assert (lines["order_units"] <= lines["wanted_units"]).all()
            assert (lines[["on_hand", "on_order", "order_units"]] >= 0).all().all()
            assert summary["stock_from"] == "replay"
            assert summary["replayed_days"] == min(28, day - CUTOFF)
            binding += summary["items_cut"] > 0
    assert binding >= 5  # the limit did cut orders in these runs


def test_identical_inputs_give_identical_order_files(world, tmp_path):
    stock = write_stock(tmp_path / "stock.csv", world.history)
    files = []
    for name in ("first", "second"):
        path, _ = serving.run_replenish(
            world.config, world.root / "models", tmp_path / name, 20.0, NEXT_DAY, stock
        )
        files.append(path)

    assert files[0].name == f"orders_{NEXT_DAY}.csv"
    assert files[0].read_bytes() == files[1].read_bytes()
    first, second = (json.loads(path.with_suffix(".json").read_text("utf-8")) for path in files)
    assert first.pop("created_utc") and second.pop("created_utc")
    assert first == second
    assert first["bundle_id"] == world.bundle.id and first["model"] == "lgbm_negbin"
    assert first["training_cutoff"] == "2011-09-26"
    assert first["config_hash"] == world.bundle.manifest["config_hash"]
    assert first["config_matches_bundle"] is True
    assert first["limit"] == {"per_day": 20.0, "counted_in": "units", "unit": "units a day"}
    assert first["inputs_sha256"]["stock.csv"] == serving.file_sha256(stock)
    assert set(first["inputs_sha256"]) == {*data.REQUIRED_FILES, "stock.csv"}
    assert first["package_version"]
    # The stock of a replay is as repeatable as the stock of a file.
    replays = [
        serving.run_replenish(world.config, world.root / "models", tmp_path / name, 20.0)[0]
        for name in ("third", "fourth")
    ]
    assert replays[0].read_bytes() == replays[1].read_bytes()


def test_a_bad_stock_file_is_refused(world, tmp_path):
    history = world.history
    path = tmp_path / "stock.csv"

    def read(change=None):
        return serving.read_stock(write_stock(path, history, change=change), history)

    on_hand, on_order, assumed = read()
    assert on_hand.tolist() == [3.0] * 14 and on_order.tolist() == [1.0] * 14
    assert assumed == {"rows_left_out": 0, "items_assumed_zero": 0}
    for change, message in (
        (("on_hand", 2, -1), "on_hand .* must be whole units, zero or more: 1 row"),
        (("on_order", 5, 2.5), "on_order .* must be whole units"),
        (("on_hand", 0, "many"), "first for item FOODS_1_001"),
        (("item_id", 4, "FOODS_1_001"), "names 1 item.s. more than once, first FOODS_1_001"),
        (("item_id", 4, "SOAP_1_001"), "1 item.s. the data does not have .first SOAP_1_001."),
    ):
        with pytest.raises(serving.ServingError, match=message):
            read(change)

    table = pd.read_csv(write_stock(path, history))
    table.iloc[:-2].to_csv(path, index=False)
    with pytest.raises(serving.ServingError, match="no row for 2 item.s. of the data"):
        serving.read_stock(path, history)
    on_hand, _, assumed = serving.read_stock(path, history, assume_zero=True)
    assert on_hand.tolist() == [3.0] * 12 + [0.0] * 2
    assert assumed == {"rows_left_out": 0, "items_assumed_zero": 2}

    table.drop(columns="on_order").to_csv(path, index=False)
    with pytest.raises(serving.ServingError, match="it lacks on_order"):
        serving.read_stock(path, history)
    with pytest.raises(serving.ServingError, match="cannot be read"):
        serving.read_stock(tmp_path / "no_such_file.csv", history)
    for arguments, message in (
        ({"rule": "no_limit"}, "rule must be one of"),
        ({"limit_in": "pallets"}, "The limit counts one of"),
        ({"capacity": -1.0}, "capacity must be zero or more"),
        ({"capacity": float("nan")}, "capacity must be zero or more"),
    ):
        with pytest.raises(serving.ServingError, match=message):
            serving.replenish(
                world.bundle,
                history,
                300,
                **{"capacity": 10.0, "config": world.config, **arguments},
            )


# ---- monitoring ----------------------------------------------------------------------------


def checks(report: dict, group: str) -> dict:
    return {entry["check"]: entry for entry in report["groups"][group]["checks"]}


def broken_copy(world, tmp_path: Path, change) -> dict:
    """The config of a copy of the data whose sales file ``change`` has rewritten."""
    raw = tmp_path / "raw"
    shutil.copytree(world.raw, raw)
    sales = pd.read_csv(raw / data.SALES_FILE)
    changed = change(sales)
    (sales if changed is None else changed).to_csv(raw / data.SALES_FILE, index=False)
    config = json.loads(json.dumps(world.config))
    config["data"]["raw_dir"] = str(raw)
    return config


def test_monitoring_reports_the_four_groups_on_clean_data(world):
    report = serving.monitor(world.bundle, world.config, window=28)

    assert report["status"] in ("ok", "warn")
    assert report["date"] == NEXT_DAY
    assert report["window"] == {"days": 28, "first": "2011-10-28", "last": LAST_DAY}
    assert report["bundle_id"] == world.bundle.id and report["model"] == "lgbm_negbin"
    assert report["config_hash"] == world.bundle.manifest["config_hash"]
    assert list(report["groups"]) == ["data_quality", "demand", "forecast", "inventory"]
    assert all(
        entry["status"] in serving.STATUSES
        for group in report["groups"].values()
        for entry in group["checks"]
    )
    quality = checks(report, "data_quality")
    assert set(quality) == {
        "missing_dates",
        "duplicate_dates",
        "duplicate_item_rows",
        "missing_sales",
        "negative_sales",
        "non_integer_sales",
        "items_of_the_bundle",
        "sales_without_price",
    }
    assert all(entry["status"] == "ok" for entry in quality.values())

    window = world.history.demand[272:]
    demand = checks(report, "demand")
    assert demand["mean_daily_units"]["value"] == pytest.approx(window.sum(axis=1).mean())
    assert (
        demand["mean_daily_units"]["reference"]
        == world.bundle.manifest["reference"]["mean_daily_units"]
    )
    assert abs(demand["mean_daily_units"]["relative_change"]) < 0.2
    assert demand["mean_daily_units"]["status"] == demand["zero_share"]["status"] == "ok"

    forecast = checks(report, "forecast")
    assert "recorded sales, which understate demand" in report["groups"]["forecast"]["note"]
    assert forecast["bias"]["windows"] == 26 and abs(forecast["bias"]["value"]) < 0.5
    assert forecast["bias"]["sold_units"] == pytest.approx(
        sum(window[day : day + 3].sum() for day in range(26))
    )
    assert set(forecast["coverage"]["by_level"]) == {"0.7", "0.75", "0.8", "0.85", "0.9", "0.95"}
    assert all(0.3 < share <= 1.0 for share in forecast["coverage"]["by_level"].values())
    assert forecast["pinball_loss"]["value"] > 0

    inventory = checks(report, "inventory")
    assert "simulated replay" in report["groups"]["inventory"]["note"]
    assert inventory["stock_value"]["observable"] and inventory["empty_shelf_share"]["observable"]
    assert inventory["stock_value"]["value"] > 0
    assert 0 <= inventory["empty_shelf_share"]["value"] < 1
    for name in ("fill_rate", "lost_sales"):
        assert inventory[name]["observable"] is False
        assert "only because recorded sales are replayed as demand" in inventory[name]["note"]
    assert 0.5 < inventory["fill_rate"]["value"] <= 1.0

    took = report["predict"]
    assert took["seconds"] > 0 and took["peak_memory_mb"] > 0
    assert (took["days"], took["items"], took["levels"]) == (28, 14, 99)
    json.dumps(report, allow_nan=False)  # plain values only
    printed = serving.format_monitor(report)
    assert f"Bundle {world.bundle.id}" in printed and "empty_shelf_share" in printed


def test_monitoring_finds_what_is_wrong_with_the_input_files(world, tmp_path):
    def twice(sales):
        return pd.concat([sales, sales.iloc[[3]]], ignore_index=True)

    def no_number(sales):
        sales["d_200"] = sales["d_200"].astype(float)
        sales.loc[2, "d_200"] = np.nan

    def below_zero(sales):
        sales.loc[5, ["d_150", "d_151"]] = -2

    def a_day_short(sales):
        return sales.drop(columns="d_180")

    def other_items(sales):
        sales.loc[1, "item_id"] = "SOAP_1_001"

    cases = {
        "duplicate_item_rows": (twice, {"count": 1, "first": "FOODS_1_004"}),
        "missing_sales": (no_number, {"cells": 1, "series": 1, "first": "FOODS_1_003"}),
        "negative_sales": (below_zero, {"cells": 2, "series": 1, "first": "FOODS_1_006"}),
        "missing_dates": (a_day_short, {"count": 1, "first": "2011-07-27"}),
        "items_of_the_bundle": (other_items, {"unknown_items": 1, "items_not_there": 1}),
    }
    for check, (change, numbers) in cases.items():
        config = broken_copy(world, tmp_path / check, change)
        with pytest.raises((ValueError, KeyError)):  # the loader or the bundle refuses it
            serving.check_bundle(world.bundle, load_history(config))
        report = serving.monitor(world.bundle, config)
        found = checks(report, "data_quality")
        assert found[check]["status"] == "fail", check
        assert {key: found[check][key] for key in numbers} == numbers
        assert [name for name, entry in found.items() if entry["status"] != "ok"] == [check]
        assert report["status"] == "fail" and "left_out" in report
        assert list(report["groups"]) == ["data_quality"]
        assert "Left out" in serving.format_monitor(report)


def test_monitoring_warns_of_sales_that_are_no_whole_numbers_and_of_dates_twice(world, tmp_path):
    def half_a_unit(sales):
        sales["d_100"] = sales["d_100"].astype(float)
        sales.loc[0, "d_100"] = 2.5

    report = serving.monitor(world.bundle, broken_copy(world, tmp_path / "half", half_a_unit))
    found = checks(report, "data_quality")
    assert found["non_integer_sales"]["status"] == "warn"
    assert found["non_integer_sales"]["cells"] == 1
    assert report["status"] == "warn" and "inventory" in report["groups"]

    # A calendar that gives two days the same date.
    config = broken_copy(world, tmp_path / "twice", lambda sales: None)
    calendar_file = Path(config["data"]["raw_dir"]) / data.CALENDAR_FILE
    calendar = pd.read_csv(calendar_file)
    calendar.loc[calendar["d"] == "d_90", "date"] = calendar.loc[
        calendar["d"] == "d_89", "date"
    ].iloc[0]
    calendar.to_csv(calendar_file, index=False)
    found = checks(serving.monitor(world.bundle, config), "data_quality")
    assert found["duplicate_dates"]["status"] == "fail" and found["duplicate_dates"]["count"] == 1
    assert found["missing_dates"]["status"] == "fail" and found["missing_dates"]["count"] == 1


def test_monitoring_finds_a_shift_of_the_demand_level(world, tmp_path):
    def three_times(sales):
        days = [f"d_{day}" for day in range(273, 301)]
        sales[days] = sales[days] * 3

    report = serving.monitor(world.bundle, broken_copy(world, tmp_path, three_times))

    demand = checks(report, "demand")
    assert demand["mean_daily_units"]["status"] == "fail"
    assert demand["mean_daily_units"]["relative_change"] > 1.5
    assert demand["mean_daily_units"]["fail_at"] == 0.5
    assert demand["zero_share"]["relative_change"] == pytest.approx(
        checks(serving.monitor(world.bundle, world.config), "demand")["zero_share"][
            "relative_change"
        ]
    )  # three times nothing is nothing
    assert all(entry["status"] == "ok" for entry in checks(report, "data_quality").values())
    # The forecasts, made before the shift was on record, fall short of the sales.
    assert checks(report, "forecast")["bias"]["value"] < -0.2
    assert checks(report, "forecast")["bias"]["status"] == "warn"
    assert report["status"] == "fail"

    mild = json.loads(json.dumps(world.config))
    mild["serving"].update(drift_warn=1e-6, drift_fail=10.0)
    assert (
        checks(serving.monitor(world.bundle, mild), "demand")["mean_daily_units"]["status"]
        == "warn"
    )


# ---- the commands --------------------------------------------------------------------------


def test_the_four_commands_run_end_to_end(tmp_path, capsys, monkeypatch):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=10, n_days=300, seed=3)
    config = make_config(tmp_path, raw)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    arguments = ["--config", str(config_path)]
    out = tmp_path / "reports" / "serving"

    cli.main(["train", "--model", "lgbm_negbin", *arguments])
    printed = capsys.readouterr().out
    bundles = list((tmp_path / "models").iterdir())
    assert len(bundles) == 1 and bundles[0].name.startswith("lgbm_negbin-2011-09-26-")
    assert bundles[0].name in printed and "2011-09-26" in printed

    forbid_fits(monkeypatch)  # the three commands below fit nothing
    cli.main(["predict", "--date", "2011-11-01", *arguments])
    forecast = pd.read_csv(out / "forecast_2011-11-01.csv")
    assert list(forecast.columns) == [
        "item_id",
        "mean",
        "q0.7",
        "q0.75",
        "q0.8",
        "q0.85",
        "q0.9",
        "q0.95",
    ]
    assert len(forecast) == 10 and forecast["item_id"].is_unique
    assert (forecast["q0.95"] >= forecast["q0.7"]).all() and forecast["mean"].max() > 0
    assert json.loads((out / "forecast_2011-11-01.json").read_text("utf-8"))["horizon_days"] == 3
    assert "forecast_2011-11-01.csv" in capsys.readouterr().out

    history = load_history(config)
    stock = write_stock(tmp_path / "stock.csv", history, on_hand=1, on_order=0)
    cli.main(
        ["replenish", "--date", "2011-11-01", "--capacity", "8", "--stock", str(stock), *arguments]
    )
    orders = pd.read_csv(out / "orders_2011-11-01.csv")
    assert len(orders) == 10 and orders["item_id"].is_unique
    assert 0 < orders["order_units"].sum() <= 8 < orders["wanted_units"].sum()
    summary = json.loads((out / "orders_2011-11-01.json").read_text("utf-8"))
    assert summary["rule"] == "marginal" and summary["stock_from"] == "file"
    assert "8 of" in capsys.readouterr().out
    cli.main(
        [
            "replenish",
            "--capacity",
            "300",
            "--capacity-in",
            "value",
            "--rule",
            "pro_rata",
            *arguments,
        ]
    )
    summary = json.loads((out / f"orders_{NEXT_DAY}.json").read_text("utf-8"))
    assert summary["rule"] == "pro_rata" and summary["limit"]["counted_in"] == "value"
    assert summary["stock_from"] == "replay" and summary["totals"]["ordered_of_limit"] <= 300

    capsys.readouterr()
    cli.main(["monitor", "--window", "28", *arguments])
    report = json.loads((out / f"monitor_{NEXT_DAY}.json").read_text("utf-8"))
    assert report["status"] in ("ok", "warn") and len(report["groups"]) == 4
    printed = capsys.readouterr().out
    assert "data_quality" in printed and f"Status: {report['status']}" in printed

    # What a command cannot use ends it with the reason, and nothing is written.
    for command, message in (
        (["predict", "--date", "2011-09-01"], "from its cutoff, 2011-09-26"),
        (["predict", "--date", "2012-06-01"], "outside the record"),
        (["replenish", "--date", "2011-11-01"], "--capacity"),
        (["train", "--model", "glm_negbin"], "cannot be kept as a bundle"),
        (["predict", "--bundle", str(tmp_path / "nowhere")], "is no bundle"),
        (["monitor", "--model-dir", str(tmp_path / "empty")], "No bundle in"),
    ):
        with pytest.raises(SystemExit, match=message):
            cli.main([*command, *arguments])
    assert len(list(out.iterdir())) == 7

    # Input files that fail: the report is written and the command ends with code 1.
    sales = pd.read_csv(raw / data.SALES_FILE)
    sales.loc[0, "d_10"] = -4
    sales.to_csv(raw / data.SALES_FILE, index=False)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["monitor", "--date", NEXT_DAY, *arguments])
    assert stopped.value.code == 1
    report = json.loads((out / f"monitor_{NEXT_DAY}.json").read_text("utf-8"))
    assert report["status"] == "fail" and list(report["groups"]) == ["data_quality"]
    assert "negative_sales" in capsys.readouterr().out


def test_the_commands_on_synthetic_data_keep_to_the_synthetic_folders(tmp_path, capsys):
    real = tmp_path / "raw"
    real.mkdir()
    config = make_config(tmp_path, real)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    arguments = ["--synthetic", "--config", str(config_path)]
    cli.main(["synthetic", "--n-items", "10", "--n-days", "300", "--config", str(config_path)])

    cli.main(["train", *arguments])
    cli.main(["predict", *arguments])
    cli.main(["replenish", "--capacity", "15", *arguments])
    cli.main(["monitor", *arguments])

    out = tmp_path / "reports" / "synthetic" / "serving"
    assert [path.name for path in sorted(out.iterdir())] == [
        f"forecast_{NEXT_DAY}.csv",
        f"forecast_{NEXT_DAY}.json",
        "models",
        f"monitor_{NEXT_DAY}.json",
        f"orders_{NEXT_DAY}.csv",
        f"orders_{NEXT_DAY}.json",
    ]
    assert len(list((out / "models").iterdir())) == 1
    assert not (tmp_path / "models").exists()  # `serving.model_dir`: bundles made from M5
    assert not (tmp_path / "reports" / "serving").exists()
    assert not list(real.iterdir())
    assert serving.serving_dirs(config) == (tmp_path / "models", tmp_path / "reports" / "serving")
    assert serving.serving_dirs(config, model_dir="elsewhere")[0] == Path("elsewhere")
    with pytest.raises(SystemExit):
        cli.main(["train", "--store", "TX_1", "--config", str(config_path)])
