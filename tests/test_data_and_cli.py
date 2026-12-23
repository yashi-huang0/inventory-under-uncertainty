import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import cli, data

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def raw_dir(tmp_path):
    return data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=140, seed=1)


def test_synthetic_files_load_into_aligned_tables(raw_dir):
    subset = data.load_m5(raw_dir, store_id="CA_1", cat_id="FOODS")

    assert subset.demand.shape == (140, 12)
    assert subset.prices.shape == subset.demand.shape
    assert subset.demand.index.equals(subset.prices.index)
    assert subset.demand.columns.equals(subset.prices.columns)
    assert subset.demand.columns.equals(subset.items.index)
    assert subset.demand.index[0] == pd.Timestamp("2011-01-29")
    assert subset.demand.index.is_monotonic_increasing
    assert not subset.demand.isna().any().any()
    assert (subset.demand.to_numpy() >= 0).all()
    assert len(subset.calendar) == 140


def test_loader_matches_the_raw_file(raw_dir):
    subset = data.load_m5(raw_dir)
    raw = pd.read_csv(raw_dir / data.SALES_FILE)
    prices = pd.read_csv(raw_dir / data.PRICES_FILE)

    row = raw.iloc[3]
    series_id = f"{row['item_id']}_{row['store_id']}"
    day_cols = [c for c in raw.columns if c.startswith("d_")]
    np.testing.assert_allclose(
        subset.demand[series_id].to_numpy(), row[day_cols].to_numpy(dtype=float)
    )
    expected_price = prices.loc[prices["item_id"] == row["item_id"], "sell_price"].iloc[0]
    np.testing.assert_allclose(subset.prices[series_id].to_numpy(), expected_price)


def test_default_synthetic_output_is_unchanged_by_the_multi_store_options(tmp_path):
    one = data.make_synthetic_m5(tmp_path / "one", n_items=8, n_days=70, seed=3)
    two = data.make_synthetic_m5(
        tmp_path / "two", n_items=8, n_days=70, seed=3, store_ids=("CA_1", "TX_1")
    )
    single = data.load_m5(one)
    both = data.load_m5(two, store_id=None)
    # The first store of a multi-store file is the same draw as the single-store file.
    pd.testing.assert_frame_equal(single.demand, both.demand[single.demand.columns])
    assert list(single.items["dept_id"].unique()) == ["FOODS_1"]


def test_loader_handles_several_stores_and_departments(tmp_path):
    raw = data.make_synthetic_m5(
        tmp_path / "raw",
        n_items=12,
        n_days=70,
        seed=2,
        store_ids=("CA_1", "CA_2", "TX_1"),
        dept_ids=("FOODS_1", "FOODS_2", "HOBBIES_1"),
    )
    everything = data.load_m5(raw, store_id=None, cat_id=None)
    assert everything.demand.shape == (70, 36)
    assert everything.demand.columns.is_unique
    assert everything.items["store_id"].value_counts().to_dict() == {
        "CA_1": 12,
        "CA_2": 12,
        "TX_1": 12,
    }
    assert set(everything.items["state_id"]) == {"CA", "TX"}
    assert set(everything.items["cat_id"]) == {"FOODS", "HOBBIES"}
    assert everything.items["dept_id"].value_counts().to_dict() == {
        "FOODS_1": 12,
        "FOODS_2": 12,
        "HOBBIES_1": 12,
    }

    foods_two_stores = data.load_m5(raw, store_id=["CA_2", "TX_1"], cat_id="FOODS")
    assert foods_two_stores.demand.shape == (70, 16)
    assert set(foods_two_stores.items["store_id"]) == {"CA_2", "TX_1"}
    # Prices line up with the raw file for a series in the second store.
    prices = pd.read_csv(raw / data.PRICES_FILE)
    series = foods_two_stores.items.iloc[-1]
    expected = prices.loc[
        (prices["item_id"] == series["item_id"]) & (prices["store_id"] == series["store_id"]),
        "sell_price",
    ].iloc[0]
    np.testing.assert_allclose(foods_two_stores.prices.iloc[:, -1].to_numpy(), expected)

    no_prices = data.load_m5(raw, store_id=None, cat_id=None, load_prices=False)
    assert no_prices.prices is None
    pd.testing.assert_frame_equal(no_prices.demand, everything.demand)


def test_download_replaces_synthetic_files_but_keeps_real_ones(raw_dir, monkeypatch):
    calls = []

    def fake_fetch(path):
        calls.append(path)
        for name in data.REQUIRED_FILES:
            (path / name).write_text("real", encoding="utf-8")

    monkeypatch.setattr(data, "_fetch_from_kaggle", fake_fetch)
    assert data.is_synthetic(raw_dir)

    data.download_m5(raw_dir)
    assert calls == [raw_dir]
    assert not data.is_synthetic(raw_dir)
    assert (raw_dir / data.SALES_FILE).read_text(encoding="utf-8") == "real"

    data.download_m5(raw_dir)  # real files present: no second download
    assert len(calls) == 1
    data.download_m5(raw_dir, force=True)
    assert len(calls) == 2


def test_download_error_names_the_import_failure(tmp_path, monkeypatch):
    # A None entry in sys.modules makes the import raise ImportError, as a broken install would.
    monkeypatch.setitem(sys.modules, "kaggle", None)
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", None)

    with pytest.raises(RuntimeError, match=r"Could not import the kaggle package \(.+\)"):
        data.download_m5(tmp_path / "raw")


def test_loader_errors_are_clear(raw_dir, tmp_path):
    with pytest.raises(ValueError):
        data.load_m5(raw_dir, store_id="TX_1")
    with pytest.raises(FileNotFoundError):
        data.load_m5(tmp_path / "missing")


def test_pipeline_runs_end_to_end(raw_dir, tmp_path):
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw_dir)
    config["simulation"]["test_days"] = 42
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    cli.main(["run", "--config", str(config_path)])

    results = pd.read_csv(tmp_path / "reports" / "baseline_results.csv")
    baseline = results[results["method"] == "empirical_quantile"].sort_values("service_level")
    oracle = results[results["method"] == "oracle"].iloc[0]

    assert len(baseline) == len(config["forecast"]["service_levels"])
    assert results["fill_rate"].between(0, 1).all()
    # A higher service target holds more stock and fills at least as much demand.
    assert baseline["avg_on_hand"].is_monotonic_increasing
    assert baseline["fill_rate"].is_monotonic_increasing
    # Perfect foresight loses nothing and costs less than every baseline setting.
    assert oracle["fill_rate"] == pytest.approx(1.0)
    assert oracle["total_cost"] <= baseline["total_cost"].min()


def test_synthetic_data_is_never_written_over_other_files(tmp_path):
    real = tmp_path / "raw"
    real.mkdir()
    for name in data.REQUIRED_FILES:
        (real / name).write_text("real", encoding="utf-8")

    for overwrite in (False, True):
        with pytest.raises(FileExistsError, match="not synthetic"):
            data.make_synthetic_m5(real, n_items=3, n_days=28, overwrite=overwrite)
    assert all((real / name).read_text(encoding="utf-8") == "real" for name in data.REQUIRED_FILES)
    assert not data.is_synthetic(real)


def test_synthetic_data_is_replaced_only_when_asked(raw_dir):
    before = (raw_dir / data.SALES_FILE).read_bytes()
    with pytest.raises(FileExistsError, match="--overwrite"):
        data.make_synthetic_m5(raw_dir, n_items=5, n_days=56)
    assert (raw_dir / data.SALES_FILE).read_bytes() == before

    data.make_synthetic_m5(raw_dir, n_items=5, n_days=56, overwrite=True)
    assert (raw_dir / data.SALES_FILE).read_bytes() != before
    assert data.is_synthetic(raw_dir)


def test_the_synthetic_commands_keep_to_their_own_folders(tmp_path, capsys):
    """`invopt synthetic` and `--synthetic` touch neither the M5 folder nor its reports."""
    real = tmp_path / "raw"
    real.mkdir()
    for name in data.REQUIRED_FILES:
        (real / name).write_text("real", encoding="utf-8")
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(real)
    config["data"]["synthetic_dir"] = str(tmp_path / "synthetic")
    config["simulation"]["test_days"] = 42
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    arguments = ["--config", str(config_path)]

    cli.main(["synthetic", "--n-items", "12", "--n-days", "140", *arguments])
    assert data.is_synthetic(tmp_path / "synthetic")
    assert all((real / name).read_text(encoding="utf-8") == "real" for name in data.REQUIRED_FILES)
    assert "--synthetic" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="--overwrite"):
        cli.main(["synthetic", *arguments])
    cli.main(["synthetic", "--n-items", "12", "--n-days", "140", "--overwrite", *arguments])

    cli.main(["run", "--synthetic", *arguments])
    assert (tmp_path / "reports" / "synthetic" / "baseline_results.csv").is_file()
    assert not (tmp_path / "reports" / "baseline_results.csv").exists()

    with pytest.raises(SystemExit):
        cli.main(["download", "--synthetic", *arguments])


def test_apply_synthetic_changes_the_two_folders_and_nothing_else():
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    changed = cli.apply_synthetic(config)

    assert (
        changed["data"]["raw_dir"] == config["data"]["synthetic_dir"] != config["data"]["raw_dir"]
    )
    assert (
        Path(changed["output"]["reports_dir"])
        == Path(config["output"]["reports_dir"]) / "synthetic"
    )
    changed["data"]["raw_dir"] = config["data"]["raw_dir"]
    changed["output"]["reports_dir"] = config["output"]["reports_dir"]
    assert changed == config


def test_demand_that_is_not_daily_counts_is_refused(raw_dir):
    sales = pd.read_csv(raw_dir / data.SALES_FILE)
    calendar = pd.read_csv(raw_dir / data.CALENDAR_FILE)

    def load_with(change_sales=None, change_calendar=None):
        (sales if change_sales is None else change_sales).to_csv(
            raw_dir / data.SALES_FILE, index=False
        )
        (calendar if change_calendar is None else change_calendar).to_csv(
            raw_dir / data.CALENDAR_FILE, index=False
        )
        return data.load_m5(raw_dir, store_id="CA_1", cat_id="FOODS")

    assert load_with().demand.shape[0] == 140
    missing = sales.copy()
    missing.loc[0, "d_50"] = np.nan
    with pytest.raises(ValueError, match="missing for 1 series"):
        load_with(change_sales=missing)
    negative = sales.copy()
    negative.loc[1, "d_60"] = -2
    with pytest.raises(ValueError, match="negative for 1 series"):
        load_with(change_sales=negative)
    gap = calendar.copy()
    dates = pd.to_datetime(gap["date"])
    gap["date"] = (dates + pd.to_timedelta((dates.index >= 70).astype(int), unit="D")).dt.date
    with pytest.raises(ValueError, match="not consecutive"):
        load_with(change_calendar=gap)


def test_a_failed_download_leaves_the_files_where_they_are(raw_dir, monkeypatch):
    def failing_fetch(path):
        raise RuntimeError("no credentials")

    monkeypatch.setattr(data, "_fetch_from_kaggle", failing_fetch)
    before = (raw_dir / data.SALES_FILE).read_bytes()
    with pytest.raises(RuntimeError, match="no credentials"):
        data.download_m5(raw_dir)
    assert (raw_dir / data.SALES_FILE).read_bytes() == before and data.is_synthetic(raw_dir)
