"""The commands `invopt train`, `predict`, `replenish` and `monitor`: config in, files out."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

import invopt
from invopt import data
from invopt.forecast import History
from invopt.serving.bundle import (
    Bundle,
    check_bundle,
    config_hash,
    date_of,
    file_sha256,
    forecast_days,
    iso,
    item_ids,
    latest_bundle,
    load_bundle,
    measured,
    options,
    row_of,
    timing,
    train,
    utc_now,
    write_json,
)
from invopt.serving.monitoring import monitor
from invopt.serving.orders import read_stock, replenish

# ---- the commands --------------------------------------------------------------------------


def serving_dirs(
    config: Mapping, synthetic: bool = False, model_dir: str | Path | None = None
) -> tuple[Path, Path]:
    """Where bundles are kept and where the outputs of a serving step go.

    Outputs go to ``serving`` under the reports folder. Bundles go to ``model_dir`` if
    given, else to ``serving.model_dir`` of the config. On synthetic data (``config`` is
    then that of ``cli.apply_synthetic``) they go under the synthetic reports instead, so
    that a bundle made from synthetic data is never among those made from M5.
    """
    out_dir = Path(config["output"]["reports_dir"]) / "serving"
    if model_dir is not None:
        return Path(model_dir), out_dir
    if synthetic:
        return out_dir / "models", out_dir
    return Path(options(config)["model_dir"]), out_dir


def _load(config: Mapping) -> History:
    source = config["data"]
    subset = data.load_m5(source["raw_dir"], store_id=source["store_id"], cat_id=source["cat_id"])
    return History.from_subset(subset)


def _input_files(config: Mapping, *others: str | Path) -> dict[str, str]:
    """The sha256 of the data files a step read, by file name."""
    raw_dir = Path(config["data"]["raw_dir"])
    files = [raw_dir / name for name in data.REQUIRED_FILES] + [Path(other) for other in others]
    return {file.name: file_sha256(file) for file in files}


def _open(config: Mapping, model_dir: Path, bundle: str | Path | None) -> Bundle:
    """The bundle named, or the latest one of the config's model."""
    return load_bundle(bundle or latest_bundle(model_dir, options(config)["model"]))


def run_train(
    config: Mapping,
    name: str | None = None,
    cutoff: str | None = None,
    model_dir: str | Path = "models",
) -> Bundle:
    """`invopt train`: fit the model on the days before the cutoff and write the bundle.

    Without ``cutoff`` the model is fitted on the days before the last
    ``simulation.test_days`` days, which are then there to forecast and to monitor.
    """
    history = _load(config)
    name = name or options(config)["model"]
    if cutoff is None:
        row = history.n_days - int(config["simulation"]["test_days"])
    else:
        row = row_of(history, cutoff)
    return train(history, row, config, name, model_dir)


def run_predict(
    config: Mapping,
    model_dir: str | Path,
    out_dir: str | Path,
    date: str | None = None,
    bundle: str | Path | None = None,
) -> tuple[Path, dict]:
    """`invopt predict`: the forecast of one day for every item, with no fit.

    Writes ``forecast_<date>.csv`` (item_id, the mean, and the quantile at each service
    level of the config) and ``forecast_<date>.json`` with what it was made from.
    """
    kept = _open(config, Path(model_dir), bundle)
    history = _load(config)
    _, _, horizon = timing(config)
    cutoff = check_bundle(kept, history, horizon)
    day = row_of(history, date)
    taus = sorted(float(tau) for tau in config["forecast"]["service_levels"])
    (quantiles, mean), seconds, _ = measured(
        lambda: forecast_days(kept, history, cutoff, day, day + 1, taus)
    )
    table = pd.DataFrame({"item_id": item_ids(history), "mean": np.round(mean[0], 6)})
    for tau, row in zip(taus, quantiles[:, 0], strict=True):
        table[f"q{tau:g}"] = row
    stamp = iso(date_of(history, day))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"forecast_{stamp}.csv"
    table.to_csv(path, index=False, lineterminator="\n")
    summary = {
        **kept.describe(),
        "config_matches_bundle": config_hash(config, kept.model) == kept.manifest["config_hash"],
        "date": stamp,
        "horizon_days": horizon,
        "levels": taus,
        "items": len(table),
        "seconds": round(seconds, 3),
        "inputs_sha256": _input_files(config),
        "package_version": invopt.__version__,
        "created_utc": utc_now(),
    }
    write_json(out_dir / f"forecast_{stamp}.json", summary)
    return path, summary


def run_replenish(
    config: Mapping,
    model_dir: str | Path,
    out_dir: str | Path,
    capacity: float,
    date: str | None = None,
    stock_file: str | Path | None = None,
    rule: str = "marginal",
    limit_in: str = "units",
    assume_zero: bool = False,
    bundle: str | Path | None = None,
) -> tuple[Path, dict]:
    """`invopt replenish`: the orders of one day under a shared limit.

    Writes ``orders_<date>.csv``, one row per item, and ``orders_<date>.json``. The same
    inputs give the same files, but for the time in the JSON file.
    """
    kept = _open(config, Path(model_dir), bundle)
    history = _load(config)
    day = row_of(history, date)
    stock, assumed = None, {}
    if stock_file is not None:
        on_hand, on_order, assumed = read_stock(stock_file, history, assume_zero)
        stock = (on_hand, on_order)
    lines, summary = replenish(kept, history, day, capacity, config, stock, rule, limit_in)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"orders_{summary['date']}.csv"
    lines.to_csv(path, index=False, lineterminator="\n")
    summary = {
        **summary,
        **({"stock_file": assumed} if stock_file is not None else {}),
        "inputs_sha256": _input_files(config, *([stock_file] if stock_file is not None else [])),
        "package_version": invopt.__version__,
        "created_utc": utc_now(),
    }
    write_json(out_dir / f"orders_{summary['date']}.json", summary)
    return path, summary


def run_monitor(
    config: Mapping,
    model_dir: str | Path,
    out_dir: str | Path,
    date: str | None = None,
    window: int | None = None,
    bundle: str | Path | None = None,
) -> tuple[Path, dict]:
    """`invopt monitor`: write ``monitor_<date>.json`` and return it with its path.

    When the input files fail the report has no date of its own: the file is then named
    after the date asked for, or ``monitor_inputs_failed.json``.
    """
    kept = _open(config, Path(model_dir), bundle)
    report = monitor(kept, config, date, window)
    stamp = report["date"]
    if stamp is None:
        try:
            stamp = iso(pd.Timestamp(date)) if date else "inputs_failed"
        except (ValueError, TypeError):
            stamp = "inputs_failed"
    path = Path(out_dir) / f"monitor_{stamp}.json"
    write_json(path, report)
    return path, report
