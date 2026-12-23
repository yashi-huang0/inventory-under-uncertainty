# Batch forecasting, replenishment and monitoring

This local demonstration takes a trained LightGBM model from disk, forecasts demand and produces an order under a capacity limit. It runs on synthetic data or a historical replay. The repository provides no live store connection, scheduler or automatic retraining.

## Run the workflow

Follow the [installation steps](../README.md#quick-start) and run the commands from the repository root. Skip the first line if you already generated the synthetic inputs.

```bash
invopt synthetic
invopt train --synthetic --model lgbm_negbin
invopt predict --synthetic
invopt replenish --synthetic --capacity 40
invopt monitor --synthetic --window 28
```

The synthetic example uses 30 items and 364 days. The default forecast date is the day after the last observation. Look under `reports/synthetic/serving/` for the following files.

| Step | Output | What to check |
|---|---|---|
| Train | `models/<bundle>/model.txt` and `manifest.json` | Training cutoff, feature names, item order, parameters and file hashes. |
| Predict | `forecast_<date>.csv` and `.json` | One row per item with the expected three-day total and six demand quantiles. |
| Replenish | `orders_<date>.csv` and `.json` | Requested and allocated quantities, inventory source, rule and total order. |
| Monitor | `monitor_<date>.json` | Overall status, individual checks, observation window, runtime and memory. |

### Read an order

In a local run of the default example for January 28, 2012, total requests were 205 units and the policy allocated 40. This is a synthetic illustration. The exact requests can vary with the environment or settings.

| Item | On hand | On order | Requested | Allocated |
|---|---:|---:|---:|---:|
| FOODS_1_001 | 5 | 2 | 4 | 1 |
| FOODS_1_002 | 3 | 2 | 4 | 1 |
| FOODS_1_003 | 7 | 2 | 9 | 4 |

![Of the four units requested for FOODS_1_001, the policy allocated one. Its inventory position rose from seven to eight units, three below target.](figures/order_example.svg)

These are three rows from the synthetic order file. Check that the sum of `order_units` across all rows is at most 40 and that no item receives more than it requested.

The default `marginal` rule ranks additional units by expected gain. The replenishment step uses a finer grid of 99 quantiles to evaluate incremental units. The six columns of the forecast CSV summarize the forecast. See [capacity allocation](SHARED_LIMIT.md) for the objective.

## Provide an inventory position

By default, the command replays the previous 28 days to estimate stock. To supply a snapshot, use `--stock FILE` with one row for every item and columns `item_id,on_hand,on_order`. Both quantities must be nonnegative integers.

```bash
invopt replenish --synthetic --stock inventory.csv --capacity 40
```

Unknown and missing IDs cause an error by default. With `--assume-zero`, the command ignores unknown IDs and sets missing items to zero stock. Use `--capacity-in value` for a monetary budget. The JSON output records the inventory source and input hashes.

## What persists between runs

[Training](../src/invopt/serving/bundle.py) uses observations before the cutoff. The default cutoff reserves the final `simulation.test_days` for replay. The bundle includes the model in LightGBM text format and a manifest identifying the training period, model settings, features, items, software versions and content hashes.

Prediction reloads the mean model. It re-estimates negative binomial dispersion from recent forecast errors without refitting LightGBM. The model therefore needs the associated history. Predictions for a given date use prior demand and price observations, along with calendar features.

By default the commands use the latest bundle for the configured model. Use `--bundle` to select a specific bundle. Check `config_matches_bundle` in the output metadata when comparing runs. Incompatible feature order, item sets, horizon, record start or model contents can prevent inference. A new assortment requires training a new bundle.

For real-data runs the default locations are `models/` and `reports/serving/`. The checks described here exercised the synthetic path. The M5 comparison uses its own backtest pipeline.

## Interpret monitoring

The [monitor](../src/invopt/serving/monitoring.py) reports `ok`, `warn` or `fail`. A failure returns exit code 1. If input validation prevents loading the data, inspect `monitor_inputs_failed.json` or the report for the requested date before interpreting later checks.

| Check | Default signal | Interpretation |
|---|---|---|
| Input quality | Invalid dates, duplicate item rows, missing or negative sales can fail the run | Correct the input before relying on the forecast. |
| Sales drift | 20% relative change warns, 50% fails | Compare mean daily sales and the zero-sales share with training. Investigate assortment changes or stockouts. |
| Forecast performance | 20% bias threshold and 5 percentage points of undercoverage | Pinball loss and coverage use observed sales. Sales may understate demand. |
| Inventory replay | 30% empty-shelf threshold | Stock and empty shelves come from simulated inventory. A live equivalent would require store inventory records. |
| Unmet demand | Marked `observable: false` | Fill rate and lost sales use reference demand available in simulation. |

Thresholds are illustrative settings in [the configuration](../configs/default.yaml). The memory estimate covers traced Python and NumPy allocations and excludes LightGBM's native allocations.

## Docker and verification

```bash
docker build -t invopt-ops .
docker run --rm invopt-ops
pytest -q tests/test_serving.py
```

The [Dockerfile](../Dockerfile) builds a self-contained demonstration. The container runs the synthetic workflow and exits. With `--rm` its local outputs disappear on exit. The local Python workflow and tests were exercised separately. The [CI workflow](../.github/workflows/ci.yml) builds the image and runs the container on every push.
