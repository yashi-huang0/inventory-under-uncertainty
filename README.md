# From Demand Forecasting to Inventory Decisions

[![CI](https://github.com/yashi-huang0/inventory-under-uncertainty/actions/workflows/ci.yml/badge.svg)](https://github.com/yashi-huang0/inventory-under-uncertainty/actions/workflows/ci.yml)

**When should a retailer improve its forecast, and when should it change how it allocates inventory?**

In a simulation of 1,437 grocery items, LightGBM held **11.8% less inventory by value** than an intermittent-demand baseline while filling 95.2% of demand versus 94.7%. Both policies targeted 95% using settings chosen before the test period.

With a tight cap on daily orders, the priority changed. Switching the allocation rule alone cut simulated cost by **8.4%**. Switching only the forecasting model produced no clear cost reduction.

[Try the demo](#quick-start) · [Explore the results](docs/RESULTS.md) · [Run batch inference](docs/OPERATIONS.md) · [Inspect the advisor](docs/ADVISOR.md)

## How the system works

Each morning, the policy uses a demand forecast to set a stock target for each item. If requests exceed the daily limit, the allocation rule determines which units to order.

<p align="center">
  <img src="docs/figures/architecture.svg" width="620" alt="M5 history informs three-day demand forecasts. If requests exceed the daily cap, the policy allocates capacity across items. Otherwise it orders every requested unit. The simulator tracks inventory, fill rate and cost.">
</p>

The dashed arrow shows what changes in the [closed-loop experiment](docs/CLOSED_LOOP.md). When an item sells out, the forecaster sees only the units sold. That can lead it to order too little again tomorrow.

## What the experiment measures

The project compares **21 probabilistic forecasting configurations** on Walmart M5 sales. Each predicts total demand over the next three days, covering a two-day lead time and daily review. The same inventory simulator converts each forecast into orders and tracks the consequences.

The main test covers February 29 through May 22, 2016, at store `CA_1`. The baseline is Teunter–Syntetos–Babai (TSB), which estimates how often an item sells and how much it sells when demand is positive. Both TSB and LightGBM use negative binomial demand quantiles in the comparisons below.

**All inventory results are simulated.** M5 records sales, prices and calendar events. The simulator treats recorded sales as reference demand and assumes costs, lead times and capacity. The estimates describe the policies in this experiment.

| Question | Test result | Evidence |
|---|---|---|
| Which forecast is more accurate? | LightGBM reduced mean pinball loss by **12.3%** (95% interval 10.2–14.5%). | [Forecast comparison](reports/model_comparison.md) |
| How much inventory would a planner hold? | With a 95% target set on validation, LightGBM held **11.8% less** (9.0–14.5%) and filled 0.53 percentage points more demand. | [Policies fixed in advance](docs/RESULTS.md#2-service-fixed-in-advance) |
| How efficient are the forecasts at identical service? | Matching the curves at 95% fill **after** the test period gives **18.3% less** inventory (14.5–21.7%). | [Inventory frontier](reports/frontier.md) |
| Does the pattern extend to other stores? | At the same retrospectively matched fill rate, the reductions were **9.9% at TX_1** and **16.1% at WI_1**. | [Store comparisons](reports/stores.md) |

![Average end-of-day inventory value required at different unit fill rates](reports/figures/frontier.png)

Across the 17 configurations that reached 95% fill, forecast loss and inventory value had a Spearman rank correlation of **0.97**. Comparing methods at the same forecast quantile can give a different ranking because their realized fill rates differ.

## Quick start

Use Python 3.10 or newer from the repository root. The synthetic workflow and recorded advisor sessions require no Kaggle credentials or API key.

```bash
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run the following commands.

```bash
python -m pip install -e ".[dev]"
invopt synthetic
invopt run --synthetic
```

The generator writes 364 days of sales for 30 items to `data/synthetic/`. The baseline run writes results under `reports/synthetic/`. Reuse those inputs on later runs. Use `invopt synthetic --overwrite` only to regenerate them.

### Batch inference and monitoring

Train LightGBM once, then reuse the saved model for each daily order. The monitor checks recent history over a 28-day window. A warning calls for manual review. A failure returns exit code 1. Scheduling and retraining are manual.

<p align="center">
  <img src="docs/figures/batch_pipeline.svg" width="624" alt="Load the model and check inputs, forecast demand, read or estimate stock, allocate orders and save results. Monitoring reports ok, warn or fail based on data quality, drift, forecast performance and inventory replay.">
</p>

```bash
invopt train --synthetic --model lgbm_negbin
invopt predict --synthetic
invopt replenish --synthetic --capacity 40
invopt monitor --synthetic --window 28
```

In this synthetic run, 30 items requested **205 units** against a daily limit of **40**. For `FOODS_1_001`, the policy used the forecast to set a target of 11 units. Five were on hand and two were already on order, so the item requested four. The allocation rule granted one, leaving the item three units below target. [See the worked example](docs/OPERATIONS.md#read-an-order).

To trace the decision, open the orders CSV in `reports/synthetic/serving/`. Compare `wanted_units` with `order_units` and sum the latter across items to check the cap. The accompanying JSON identifies the model, inventory source and allocation rule.

The [batch workflow](docs/OPERATIONS.md) includes model persistence, input checks, drift monitoring and a Docker example. The [M5 reproduction guide](docs/REPRODUCING.md) covers data access, computation times and the commands for each report.

## Experiment design

- **Forecasting.** Nine classical baselines, seven pooled machine learning models with negative binomial quantiles, two directly trained quantile models and three conformal variants. A fixed days-of-cover policy provides a separate decision baseline.
- **Simulation.** Each day the store receives deliveries, orders inventory and serves demand. Unfilled demand is lost. Fill rate measures units sold divided by units demanded. Inventory is average end-of-day stock valued at shelf prices.
- **Evaluation.** Validation selects model settings and policy levels. Paired intervals use 2,000 bootstrap samples of items and seven-day blocks. See the [methodology](docs/METHODOLOGY.md) and [time-boundary audit](docs/TIME_BOUNDARIES.md).

## What changes the ordering decision?

### 1. When capacity is scarce, allocation matters

The daily limit is a multiple of the average unrestricted TSB order on validation. The table compares each intervention with TSB and proportional allocation at the same limit. Negative values indicate lower cost.

| Change | Capacity at 110% of reference | Capacity at 90% of reference |
|---|---:|---:|
| Switch to LightGBM | −4.1% | +0.6% |
| Allocate units by expected marginal gain | +1.5% | −8.4% |
| Change both | −5.1% | −11.8% |

At the tighter limit, the forecast-only interval spans −1.6% to +2.7%. Changing both reduced **cost** by 11.8% (7.7–15.7%). The identically sized reduction in **inventory value** above comes from the separate, unconstrained experiment.

![Cost changes from improving forecasts, allocation or both as daily capacity tightens](reports/figures/constrained_levers.png)

The allocation rule also changes which items sell out. It protects more high-value items at the expense of cheaper ones. A five-day linear program with 20 demand scenarios showed no clear advantage over marginal allocation at the tested limits. [Allocation methods](docs/SHARED_LIMIT.md) · [Full results](reports/constrained.md)

### 2. Stockouts can suppress future orders

When inventory runs out, the store observes only fulfilled demand. A forecast that falls to zero can stop replenishment and leave the model observing zeros indefinitely.

In a [closed-loop simulation](docs/CLOSED_LOOP.md), using only simulated sales raised TSB's cost by **21.7%** relative to seeing the full demand history. Setting a minimum order-up-to level of one unit for previously sold items reduced that penalty to **3.2%**, recovering **85% of the excess cost**. LightGBM's penalty fell from 7.1% to 1.9%.

![Cost of using sales as demand, with and without a one-unit minimum target](reports/figures/censored.png)

### 3. Calibration and operational performance can diverge

Conformal calibration brought the quantile-trained LightGBM model's 95% coverage from 94.0% to 94.9%. At a matched 95% fill rate, the estimated change in inventory was only −0.3% (−0.5% to +0.3%). [Further findings and sensitivity analyses](docs/RESULTS.md)

## A tool-using inventory advisor

In recorded case F23, the item with the largest request received **zero units**. The allocation tool ranked each additional unit by its expected cost savings. All 60 went to `FOODS_3_120`, the only item with an inventory position of zero. Position counts units on hand plus units already on order. All eight submitted claims passed validation in this example.

<p align="center">
  <img src="docs/figures/advisor_flow.svg" width="592" alt="For a 60-unit order, Python ranks units, allocates capacity and checks feasibility. The validator accepts claims supported by tool records. Unsupported claims get one retry before withdrawal.">
</p>

Replay the session locally to inspect the tool calls and the recommendation.

```bash
invopt agent --replay reports/agent_sessions/examples/split_60_units_with_check.json
```

<details>
<summary>View the recorded tool calls and response</summary>

<img src="docs/figures/advisor_replay.png" alt="A three-item allocation with tool calls, a feasibility check and eight validated claims" width="680">

</details>

The advisor uses 11 read-only tools. Python computes the orders and checks structured claims against their source records. A separate check flags untraced numbers in the prose. Neither check guarantees a correct explanation.

In the [behavioral benchmark](reports/agent_evaluation.md), the advisor passed 21 of 26 cases without the validator and 24 with it. Twenty cases were reruns after revisions. **Both versions passed five of the six new cases.** This small evaluation does not establish a reliability improvement. [Architecture, examples and failure analysis](docs/ADVISOR.md)

## Verification and limits

```bash
ruff check .
ruff format --check .
pytest -q
```

The [CI workflow](.github/workflows/ci.yml) specifies Python 3.10 and 3.12 jobs on Linux and a 3.12 job on Windows. It checks the synthetic pipeline, model reuse, monitoring and offline replay. The [tests](tests/) also check stock conservation and whether changes to future data affect earlier forecasts.

- The main evaluation covers one category, one store and 12 test weeks. The other stores repeat a two-model comparison. Bootstrap intervals capture variation across items and weeks, conditional on the chosen policies.
- Exploratory analysis covered the full history. Nine analyses used the same test period. Weekly prices and one event date also limit what can be assumed known at prediction time.
- The original sales may already reflect stockouts. The simulator can measure additional censoring caused by its own orders. Historical unmet demand remains unknown.
- The batch workflow demonstrates local inference and monitoring on synthetic data. Live advisor requests require separate credentials and incur API charges.

## License

The [MIT License](LICENSE) covers the code, reports and figures. The [M5 data](https://www.kaggle.com/competitions/m5-forecasting-accuracy) is distributed separately under the competition rules.
