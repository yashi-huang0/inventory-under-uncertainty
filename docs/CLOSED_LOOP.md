# How stockouts affect future forecasts

The simulator knows the demand it replays. A store sees only the units it manages to sell. To measure the consequences of that gap, this experiment changes the history each forecaster can observe while keeping the demand path fixed.

## Which demand is observable?

M5 records sales. Long runs of zeros flag up to 17% of item-days, but a delisting or seasonal gap can look like a stockout. These flags describe outcomes only. The project cannot recover the demand missing from the original data.

The simulator adds a second source of censoring that can be measured. On day `t`, **sales equal the smaller of reference demand and available stock**. Each forecaster updates from its assigned history before the next order. Ending the day with no inventory signals a possible stockout, even if the last unit exactly satisfied demand.

## Feedback rules

Every run starts with the same pre-period sales history. The [closed-loop policy](../src/invopt/policy/closed_loop.py) requests one forecast per review day. The [forecast variants](../src/invopt/forecast/censored.py) determine what goes into that forecast.

| Arm | What the forecaster reads of the simulated days |
|---|---|
| `oracle` | The demand itself. This is the backtest, reproduced to the last digit |
| `naive` | Its own sales, taken as demand |
| `skip` | Its sales, with every sold-out day left out |
| `skip_empty` | Its sales, with only days of no sale and an empty shelf left out |
| `floor` | Its sales; an item that has sold before keeps a level of at least one unit |
| `impute` | Its sales; a day that sold out enters as the demand to expect given that it was at least the sales, under the method's own negative binomial |
| `moments` | The same, with the variance of that demand added to the method's spread |
| `impute_floor`, `moments_floor` | Imputing with the floor |
| `oracle_floor` | The floor with the demand shown, so the floor itself can be costed |

- A day counts as sold out when it ended with an empty shelf.
- Rows before the period are the data as recorded, for every arm.
- Every run is scored against the replayed demand.
- An imputed value is bounded by the most the item has sold in a day before; without the
  bound the arm fed on its own values on synthetic data.
- The `oracle` arm is a benchmark of information, not a bound on cost.

TSB and the moving average run under all ten feedback rules. LightGBM uses the four that retain the date of every row (`oracle`, `naive`, `floor` and `oracle_floor`). It updates features and dispersion from the history it observes while keeping the fitted model fixed. Retraining on censored labels is outside the experiment.

Nine quantile levels per configuration yield 216 runs per period. The closed loop adds 0.97, 0.98 and 0.99 to the main six-level grid. The [results guide](RESULTS.md#why-two-pinball-loss-reductions-appear) explains the effect on average forecast loss. Each policy uses its own lowest-cost validation level on test.

## What it shows

Each percentage in the first two columns compares test cost with the same method given the full reference history. The final column measures the fraction of that extra cost recovered by a minimum target of one unit for previously sold items.

| Method | Sales only | Sales with minimum target | Excess cost recovered |
|---|---:|---:|---:|
| TSB | +21.7% | +3.2% | 85% (77–93%) |
| Moving average | +26.6% | +11.2% | 58% (44–69%) |
| LightGBM | +7.1% | +1.9% | 73% (34–93%) |

An item at a target of zero can stop generating sales entirely. A minimum target lets the item sell again after delivery. For TSB, the 85% figure is approximately `(21.7 − 3.2) / 21.7`. It measures the recovery of the **extra cost from censoring**, not a reduction of 85% in total cost.

Imputation alone recovered an estimated 5% for TSB and 4% for the moving average. Both intervals included zero. LightGBM retained its cost advantage over TSB in all four shared conditions. [Full results and paired intervals](../reports/censored.md)

## How it is tested

The [forecast](../tests/test_forecast_censored.py), [policy](../tests/test_policy_closed_loop.py) and [experiment](../tests/test_censored.py) tests check that sales stay within available stock, future demand cannot change current orders, and incremental predictions agree with batch predictions. When the simulator exposes the full history, the three methods reproduced the stored backtest totals at the six common levels on both periods.

## Limits of interpretation

The experiment covers one category in one store over 44 validation weeks and 12 test weeks. A minimum target may carry excess stock after an item is discontinued. The imputation variants assume a negative binomial distribution. The experiment does not estimate the effects of retraining on censored labels.

## Commands

```bash
invopt censored --ml             # validation: the service levels come from it
invopt censored --ml --holdout   # test period; writes reports/censored.md and its figure
```

Run times are in [REPRODUCING.md](REPRODUCING.md).

## Background reading

These were checked against published records for title, authors, year and venue. No
formula of the repository is taken from them.

- Agrawal, N. and Smith, S. A. (1996). Estimating negative binomial demand for retail
  inventory management with unobservable lost sales. *Naval Research Logistics*.
- Besbes, O. and Muharremoglu, A. (2013). On implications of demand censoring in the
  newsvendor problem. *Management Science*.
- Huh, W. T., Levi, R., Rusmevichientong, P. and Orlin, J. B. (2011). Adaptive
  data-driven inventory control with censored demand based on Kaplan-Meier estimator.
  *Operations Research*.
- Jain, A., Rudi, N. and Wang, T. (2015). Demand estimation and ordering under
  censoring: stock-out timing is (almost) all you need. *Operations Research*.
- Nahmias, S. (1994). Demand estimation in lost sales inventory systems. *Naval Research
  Logistics*.
- Tobin, J. (1958). Estimation of relationships for limited dependent variables.
  *Econometrica*.
