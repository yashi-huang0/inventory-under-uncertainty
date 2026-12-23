"""Bundles: a model on disk with what it was made from, and forecasts from it with no fit."""

from __future__ import annotations

import hashlib
import json
import platform
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import invopt
from invopt.forecast import ML_METHODS, History, _ml_settings, build_fitted_once
from invopt.forecast.base import checked_forecast
from invopt.forecast.features import build_features
from invopt.forecast.ml import (
    Predictor,
    default_params,
    fit_window,
    lightgbm_from_text,
    lightgbm_text,
    ml_forecaster,
)
from invopt.policy.base_stock import protection_interval

FORMAT_VERSION = 1
# Methods that can be kept: a LightGBM model of the mean, which has a text format.
MODELS = ("lgbm_negbin",)
MODEL_FILE = "model.txt"
MANIFEST_FILE = "manifest.json"
# Defaults of the ``serving`` section of the config.
SERVING_OPTIONS = {
    "model": "lgbm_negbin",
    "model_dir": "models",
    "window_days": 28,
    "drift_warn": 0.2,
    "drift_fail": 0.5,
    "bias_warn": 0.2,
    "coverage_warn": 0.05,
    "empty_shelf_warn": 0.3,
}


class ServingError(ValueError):
    """An input of a serving step cannot be used: a name, a date, a stock file, a limit."""


class BundleError(ServingError):
    """A bundle cannot be used: its format, its files, or what it is asked to forecast."""


# ---- helpers -------------------------------------------------------------------------------


def _sha256(content: bytes | str) -> str:
    raw = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: str | Path) -> str:
    """The sha256 of a file, read in pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def iso(date: pd.Timestamp) -> str:
    """A date as YYYY-MM-DD."""
    return str(pd.Timestamp(date).date())


def number(value: float, digits: int = 6) -> float | None:
    """A float for a JSON file: rounded, and None where there is no number."""
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def utc_now() -> str:
    """The time now in UTC, to the second."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, content: Mapping) -> None:
    """Write plain values as JSON; the same content gives the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def series_ids(history: History) -> list[str]:
    """The id of every series of ``history``, in order: item and store."""
    return [str(name) for name in history.items.index]


def item_ids(history: History) -> list[str]:
    """The id a stock file and an order file name an item by.

    The M5 item id when it names one series, as in one store; otherwise the series id.
    """
    if "item_id" in history.items:
        names = [str(name) for name in history.items["item_id"]]
        if len(set(names)) == len(names):
            return names
    return series_ids(history)


def feature_names(history: History, horizon: int) -> tuple[str, ...]:
    """The names of the features ``build_features`` builds for this data, in order."""
    tail = min(history.n_days, 35)
    prices = None if history.prices is None else history.prices[-tail:]
    short = History(
        history.demand[-tail:], prices, history.dates[-tail:], history.calendar, history.items
    )
    return build_features(short, horizon, first_row=tail - 1).names


def row_of(history: History, date: str | pd.Timestamp | None = None) -> int:
    """The row of ``date``: a day on record, or the day after the last one (the default)."""
    last = history.dates[-1]
    if date is None:
        return history.n_days
    try:
        day = pd.Timestamp(date).normalize()
    except (ValueError, TypeError) as error:
        raise ServingError(f"{date!r} is not a date. Write it as YYYY-MM-DD.") from error
    if day == last + pd.Timedelta(days=1):
        return history.n_days
    if day not in history.dates:
        raise ServingError(
            f"{iso(day)} is outside the record, which runs from {iso(history.dates[0])} to "
            f"{iso(last)}. A date may be a day on record or the day after the last."
        )
    return int(history.dates.get_loc(day))


def date_of(history: History, row: int) -> pd.Timestamp:
    """The date of ``row``, which may be one past the last row."""
    if row == history.n_days:
        return history.dates[-1] + pd.Timedelta(days=1)
    return history.dates[row]


def _cut(history: History, end: int) -> History:
    """The rows of ``history`` before ``end``, copied."""
    prices = None if history.prices is None else np.array(history.prices[:end], dtype=float)
    return History(
        np.array(history.demand[:end], dtype=float),
        prices,
        history.dates[:end],
        history.calendar,
        history.items,
    )


def _record(history: History, day: int) -> History:
    """The record on the morning of ``day``: the rows before it and one blank row for it.

    Nothing of the day itself is on record: its demand is zero and the price of the day
    before stands in for its price, as in ``invopt.policy.closed_loop``. So a forecast
    made from this record cannot read the day, also when the data holds it.
    """
    n_items = history.demand.shape[1]
    demand = np.vstack([np.asarray(history.demand[:day], dtype=float), np.zeros((1, n_items))])
    prices = None
    if history.prices is not None:
        known = np.asarray(history.prices, dtype=float)
        prices = np.vstack([known[:day], known[day - 1 : day]])
    dates = history.dates[:day].append(pd.DatetimeIndex([date_of(history, day)]))
    return History(demand, prices, dates, history.calendar, history.items)


def timing(config: Mapping) -> tuple[int, int, int]:
    """Lead time, review period and the protection interval of the config."""
    lead_time = int(config["simulation"]["lead_time"])
    review_period = int(config["simulation"]["review_period"])
    return lead_time, review_period, protection_interval(lead_time, review_period)


def options(config: Mapping) -> dict:
    """The ``serving`` section of the config over its defaults."""
    return {**SERVING_OPTIONS, **(config.get("serving") or {})}


def config_view(config: Mapping, name: str) -> dict:
    """The settings of the config a forecast of ``name`` depends on.

    The store and the category, the lead time and the review period, and the settings
    of the method: its hyperparameters, the days it is fitted on, the window of errors
    behind its spread and its seed. The number of threads is left out.
    """
    model, route = ML_METHODS[name]
    settings = _ml_settings(name, config.get("forecast") or {})
    lead_time, review_period, _ = timing(config)
    return {
        "data": {key: config["data"].get(key) for key in ("store_id", "cat_id")},
        "simulation": {"lead_time": lead_time, "review_period": review_period},
        "forecast": {
            "hyperparameters": {**default_params(model, route), **(settings["params"] or {})},
            "train_days": settings["train_days"],
            "error_window": settings["error_window"],
            "seed": settings["seed"],
        },
    }


def config_hash(config: Mapping, name: str) -> str:
    """A digest of :func:`config_view`."""
    return _sha256(json.dumps(config_view(config, name), sort_keys=True, default=str))


def measured(function: Callable[[], object]) -> tuple[object, float, float]:
    """Run ``function``; return its result, the seconds and the peak of memory in MB.

    The peak is that of ``tracemalloc``: memory Python and numpy asked for. What LightGBM
    takes in its own code is not counted.
    """
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    before = tracemalloc.get_traced_memory()[0]
    clock = time.perf_counter()
    try:
        result = function()
    finally:
        seconds = time.perf_counter() - clock
        peak = tracemalloc.get_traced_memory()[1]
        if not tracing:
            tracemalloc.stop()
    return result, seconds, max(peak - before, 0) / 1e6


# ---- the bundle ----------------------------------------------------------------------------


@dataclass
class Bundle:
    """A model on disk with the record of what it was made from.

    Attributes:
        path: The folder of the bundle.
        manifest: The content of ``manifest.json``.
        model_text: The content of ``model.txt``, LightGBM's text format.
    """

    path: Path
    manifest: dict
    model_text: str
    _predictor: Predictor | None = field(default=None, repr=False)

    @property
    def id(self) -> str:
        return str(self.manifest["bundle_id"])

    @property
    def model(self) -> str:
        return str(self.manifest["model"])

    @property
    def horizon(self) -> int:
        return int(self.manifest["horizon"]["days"])

    @property
    def cutoff(self) -> pd.Timestamp:
        """The first day the model has not seen. Forecasts are for this day and later."""
        return pd.Timestamp(self.manifest["training"]["cutoff"])

    def predictor(self) -> Predictor:
        """The model as a function from features to the mean, read from the text once."""
        if self._predictor is None:
            self._predictor = lightgbm_from_text(self.model_text)
        return self._predictor

    def describe(self) -> dict:
        """What every output of a serving step says about the bundle it used."""
        return {
            "bundle_id": self.id,
            "model": self.model,
            "training_cutoff": self.manifest["training"]["cutoff"],
            "config_hash": self.manifest["config_hash"],
        }


def train(
    history: History,
    cutoff: int,
    config: Mapping,
    name: str = "lgbm_negbin",
    model_dir: str | Path = "models",
) -> Bundle:
    """Fit ``name`` on the rows before ``cutoff`` and write it as a bundle.

    The fit is the first call of ``build_fitted_once(name)`` with ``test_start = cutoff``
    on the rows before the cutoff, so the model is the one the closed loop and the
    backtest would fit there. Rows from the cutoff on are not passed to it.

    Args:
        history: The data. Only rows before ``cutoff`` are read.
        cutoff: Row of the first day the model does not see; may be one past the last.
        config: The config: ``forecast`` gives the settings of the method, ``simulation``
            the protection interval, ``data`` the store and category on record.
        name: A method of ``MODELS``.
        model_dir: Where the folder of the bundle is made.

    Returns:
        The bundle, written to ``<model_dir>/<name>-<cutoff date>-<bundle id>``. The same
        data and settings give the same model file and the same id.
    """
    if name not in MODELS:
        raise ServingError(
            f"{name!r} cannot be kept as a bundle. Methods that can: {list(MODELS)}. A bundle "
            "holds a LightGBM model of the mean in LightGBM's text format; the other "
            "methods have no such format here."
        )
    lead_time, review_period, horizon = timing(config)
    if not horizon <= cutoff <= history.n_days:
        last = iso(date_of(history, history.n_days))
        raise ServingError(
            f"The cutoff must leave at least {horizon} days before it and lie in the record "
            f"or on the day after it ends ({iso(history.dates[0])} to {last})."
        )
    forecast_cfg = config.get("forecast") or {}
    model, route = ML_METHODS[name]
    settings = _ml_settings(name, forecast_cfg)
    known = _cut(history, cutoff)
    forecaster = build_fitted_once(name, forecast_cfg)
    forecaster(known, cutoff, horizon, (0.5,))  # the first call fits; it forecasts no day
    predictor = forecaster.kept[0].predictor
    fit_stop, first, last = fit_window(
        cutoff, horizon, settings["train_days"], settings["error_window"], route
    )
    if predictor is None:
        raise ServingError(
            f"Too little history before {iso(date_of(history, cutoff))} to fit {name}: "
            f"{max(last - first, 0)} days of windows. Choose a later cutoff."
        )
    text = lightgbm_text(predictor)
    names = list(feature_names(known, horizon))
    ids = series_ids(history)
    trained = known.demand[first:fit_stop]
    lightgbm = __import__("lightgbm")
    manifest = {
        "format_version": FORMAT_VERSION,
        "bundle_id": "",
        "model": name,
        "created_utc": utc_now(),
        "package_version": invopt.__version__,
        "training": {
            # The first day the model has not seen: forecasts are for this day and later.
            "cutoff": iso(date_of(history, cutoff)),
            "record_start": iso(history.dates[0]),
            # Windows of `horizon` days that start on these days are the training rows.
            "first_day": iso(history.dates[first]),
            "last_day": iso(history.dates[fit_stop - 1]),
            # Days before the cutoff kept out of the fit: the model's errors on them set
            # the spread of the negative binomial.
            "held_back_days": int(cutoff - fit_stop),
        },
        "horizon": {"days": horizon, "lead_time": lead_time, "review_period": review_period},
        "features": {"count": len(names), "sha256": _sha256("\n".join(names)), "names": names},
        "hyperparameters": {**default_params(model, route), **(settings["params"] or {})},
        "train_days": settings["train_days"],
        "error_window": settings["error_window"],
        "seed": settings["seed"],
        "config_hash": config_hash(config, name),
        "config": config_view(config, name),
        "items": {"count": len(ids), "sha256": _sha256("\n".join(ids)), "ids": ids},
        "libraries": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "model_file": {"name": MODEL_FILE, "sha256": _sha256(text)},
        # The training window, for monitoring: what recent demand is set against.
        "reference": {
            "days": int(trained.shape[0]),
            "mean_daily_units": number(trained.sum(axis=1).mean()),
            "zero_share": number((trained == 0).mean()),
        },
    }
    manifest["bundle_id"] = _bundle_id(manifest)
    folder = Path(model_dir) / f"{name}-{manifest['training']['cutoff']}-{manifest['bundle_id']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MODEL_FILE).write_text(text, encoding="utf-8", newline="\n")
    write_json(folder / MANIFEST_FILE, manifest)
    return load_bundle(folder)  # what was written, read back and checked


def _bundle_id(manifest: Mapping) -> str:
    """A short digest of a manifest without its id and the time it was written."""
    content = {
        key: value for key, value in manifest.items() if key not in ("bundle_id", "created_utc")
    }
    return _sha256(json.dumps(content, sort_keys=True, default=str))[:12]


def load_bundle(path: str | Path) -> Bundle:
    """Read a bundle and check that it is one this code can use.

    Raises :class:`BundleError` when a file is missing or is no manifest, when the format
    version or the model name is not known, and when ``model.txt`` is not the file the
    manifest describes. What depends on the data is checked by :func:`check_bundle`.
    """
    folder = Path(path)
    missing = [name for name in (MANIFEST_FILE, MODEL_FILE) if not (folder / name).is_file()]
    if missing:
        raise BundleError(f"{folder} is no bundle: it has no {' and no '.join(missing)}.")
    try:
        manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
        version = manifest["format_version"]
        name = manifest["model"]
        expected = manifest["model_file"]["sha256"]
        for key in ("bundle_id", "training", "horizon", "features", "items", "config_hash"):
            manifest[key]
    except (ValueError, KeyError, TypeError) as error:
        raise BundleError(
            f"{folder / MANIFEST_FILE} is not a manifest of a bundle: {error}"
        ) from error
    if version != FORMAT_VERSION:
        raise BundleError(
            f"The bundle in {folder} has format version {version!r}. This code reads version "
            f"{FORMAT_VERSION}: train the model again with `invopt train`."
        )
    if name not in MODELS:
        raise BundleError(
            f"The bundle in {folder} holds the model {name!r}. This code serves {list(MODELS)}."
        )
    raw = (folder / MODEL_FILE).read_bytes()
    if _sha256(raw) != expected:
        raise BundleError(
            f"{folder / MODEL_FILE} is not the file its manifest describes: its sha256 is "
            f"{_sha256(raw)[:12]}..., the manifest has {str(expected)[:12]}.... The file was "
            "changed or replaced after the bundle was written."
        )
    return Bundle(folder, manifest, raw.decode("utf-8"))


def check_bundle(bundle: Bundle, history: History, horizon: int | None = None) -> int:
    """Check that ``bundle`` can forecast ``history``, before anything is predicted.

    Raises :class:`BundleError` when the protection interval asked for is not the one the
    model was trained on, when the items are not the bundle's in the same order, when
    the record does not start on the day the training record started, when the cutoff is
    not in the record, or when ``build_features`` now builds other features.

    Returns the row of the cutoff.
    """
    if horizon is not None and int(horizon) != bundle.horizon:
        raise BundleError(
            f"The bundle forecasts demand over {bundle.horizon} days. The config has a protection "
            f"interval of {int(horizon)} days (lead time plus review period): train a model for it."
        )
    ids, known = series_ids(history), list(bundle.manifest["items"]["ids"])
    if ids != known:
        new = [name for name in ids if name not in set(known)]
        gone = [name for name in known if name not in set(ids)]
        detail = "the same items in another order"
        if len(set(ids)) != len(ids):
            detail = f"{len(ids) - len(set(ids))} item(s) are there more than once"
        elif new or gone:
            detail = f"{len(new)} the bundle does not know and {len(gone)} of the bundle not there"
            detail += f" (first: {(new or gone)[0]})"
        raise BundleError(
            f"The items of the data are not the {len(known)} items of the bundle: {detail}."
        )
    start = bundle.manifest["training"]["record_start"]
    if iso(history.dates[0]) != start:
        raise BundleError(
            f"The record starts on {iso(history.dates[0])}; the bundle was trained on a record "
            f"that starts on {start}. Its features count days from the start of the record."
        )
    try:
        cutoff = row_of(history, bundle.cutoff)
    except ServingError as error:
        raise BundleError(
            f"The training cutoff of the bundle is not in the record: {error}"
        ) from error
    names, trained_on = list(feature_names(history, bundle.horizon)), bundle.manifest["features"]
    if names != list(trained_on["names"]) or _sha256("\n".join(names)) != trained_on["sha256"]:
        new = [name for name in names if name not in set(trained_on["names"])]
        gone = [name for name in trained_on["names"] if name not in set(names)]
        raise BundleError(
            f"The features built now are not the {trained_on['count']} the model was trained "
            f"on: {len(names)} now, {len(new)} new ({', '.join(new[:3]) or 'none'}), "
            f"{len(gone)} gone ({', '.join(gone[:3]) or 'none'}), or in another order."
        )
    return cutoff


def latest_bundle(model_dir: str | Path, name: str | None = None) -> Path:
    """The folder of the bundle written last in ``model_dir``, of model ``name`` if given."""
    found = []
    for manifest_file in sorted(Path(model_dir).glob(f"*/{MANIFEST_FILE}")):
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if name is None or manifest.get("model") == name:
            found.append((str(manifest.get("created_utc", "")), manifest_file.parent))
    if not found:
        raise ServingError(f"No bundle in {model_dir}. Run `invopt train` first.")
    return max(found, key=lambda entry: (entry[0], entry[1].name))[1]


# ---- batch inference -----------------------------------------------------------------------


def forecast_days(
    bundle: Bundle, history: History, cutoff: int, start: int, stop: int, taus: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Quantiles and means of the days ``start`` to ``stop - 1``, with no fit.

    The forecaster is that of ``invopt.forecast.ml`` with the model of the bundle put in
    the place of the fit of its first call. The record ends with a blank row for the
    last day, which may be the day after the data ends.
    """
    if not cutoff <= start < stop <= history.n_days + 1:
        raise ServingError(
            f"The bundle forecasts days from its cutoff, {iso(date_of(history, cutoff))}, to the "
            f"day after the record ends, {iso(date_of(history, history.n_days))}."
        )
    record = _record(history, stop - 1)
    forecaster = ml_forecaster(
        *ML_METHODS[bundle.model],
        params=bundle.manifest["hyperparameters"],
        train_days=int(bundle.manifest["train_days"]),
        error_window=int(bundle.manifest["error_window"]),
        seed=int(bundle.manifest["seed"]),
        fit_once=True,
    )
    predictor = bundle.predictor()
    forecaster.restore(predictor, record, cutoff, bundle.horizon)
    quantiles = checked_forecast(forecaster, record, start, bundle.horizon, taus)
    state = forecaster.kept[0]
    if state.predictor is not predictor:  # the forecaster took its record as a reason to refit
        raise ServingError(
            "The model of the bundle was set aside for a new fit. Nothing is returned."
        )
    return quantiles, np.nan_to_num(state.mean[start:stop], nan=0.0)


def predict_days(
    bundle: Bundle, history: History, start: int, stop: int, taus: Sequence[float]
) -> np.ndarray:
    """Quantiles of protection-interval demand for the days ``start`` to ``stop - 1``.

    Shape (len(taus), stop - start, items). The forecast of a day reads rows before that
    day only, and no model is fitted. ``start`` is at or after the cutoff of the bundle
    and ``stop - 1`` at most the day after the last row.
    """
    cutoff = check_bundle(bundle, history)
    return forecast_days(bundle, history, cutoff, int(start), int(stop), taus)[0]


def predict(bundle: Bundle, history: History, day: int, taus: Sequence[float]) -> np.ndarray:
    """Quantiles of the demand over the protection interval that starts on ``day``.

    Shape (len(taus), items). Rows from ``day`` on are not read and no model is fitted:
    the result is what the forecaster that was fitted in memory at the cutoff returns for
    that day. ``day`` is a row from the cutoff of the bundle to one past the last row.
    """
    return predict_days(bundle, history, day, int(day) + 1, taus)[:, 0]
