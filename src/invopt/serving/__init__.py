"""One model kept on disk and used without a fit: train, predict, replenish, monitor.

The comparison of the repo fits every model inside the run that scores it. This package
shows the steps after it, on synthetic data or on a replay of the record. It is a
demonstration: nothing here runs on a schedule, serves a store or measures one.

* :func:`train` fits one machine learning method of the mean on the rows before a cutoff
  day, exactly as ``ml_forecaster(fit_once=True)`` fits at its first call, and writes a
  **bundle**: the LightGBM model in its text format and a manifest of what it was made
  from (:func:`load_bundle`, :func:`check_bundle`). See ``bundle``.
* :func:`predict` gives the quantiles of demand over the protection interval for one
  day, from the rows before it and with no fit. It calls the forecaster of
  ``invopt.forecast.ml`` with the model of the bundle in place of a fit of its own, so
  the numbers are those of that forecaster to the last digit. See ``bundle``.
* :func:`replenish` turns stock positions and a shared limit into the orders of a day,
  with the rules of ``invopt.policy.allocate`` on quantiles at 99 levels. See ``orders``.
* :func:`monitor` checks the input files, sets recent demand against the training
  window, scores the bundle's forecasts against recorded sales, and replays the window
  through the simulator. See ``monitoring``.

The functions named ``run_*`` are the commands of ``invopt.cli``: they read the config
and the data and write files. See ``commands``.
"""

from invopt.serving.bundle import (
    FORMAT_VERSION,
    MANIFEST_FILE,
    MODEL_FILE,
    MODELS,
    SERVING_OPTIONS,
    Bundle,
    BundleError,
    ServingError,
    check_bundle,
    config_hash,
    config_view,
    date_of,
    feature_names,
    file_sha256,
    item_ids,
    latest_bundle,
    load_bundle,
    options,
    predict,
    predict_days,
    row_of,
    series_ids,
    train,
)
from invopt.serving.commands import (
    run_monitor,
    run_predict,
    run_replenish,
    run_train,
    serving_dirs,
)
from invopt.serving.monitoring import STATUSES, format_monitor, inspect_raw, monitor
from invopt.serving.orders import LIMIT_UNITS, RULES, STOCK_COLUMNS, read_stock, replenish

__all__ = [
    "FORMAT_VERSION",
    "LIMIT_UNITS",
    "MANIFEST_FILE",
    "MODELS",
    "MODEL_FILE",
    "RULES",
    "SERVING_OPTIONS",
    "STATUSES",
    "STOCK_COLUMNS",
    "Bundle",
    "BundleError",
    "ServingError",
    "check_bundle",
    "config_hash",
    "config_view",
    "date_of",
    "feature_names",
    "file_sha256",
    "format_monitor",
    "inspect_raw",
    "item_ids",
    "latest_bundle",
    "load_bundle",
    "monitor",
    "options",
    "predict",
    "predict_days",
    "read_stock",
    "replenish",
    "row_of",
    "run_monitor",
    "run_predict",
    "run_replenish",
    "run_train",
    "serving_dirs",
    "series_ids",
    "train",
]
