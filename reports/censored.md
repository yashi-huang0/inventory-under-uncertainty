# Demand censored by the policy's own stockouts

Written by `invopt censored`. In `invopt backtest` every forecaster reads the true demand of earlier days. Here each forecast is made on its day, in a closed loop, from what the forecaster's own orders let the store sell before. Demand above the stock of a day is not on that record. The demand itself is the recorded M5 sales, replayed as the reference demand as everywhere in the repo, and every run is scored against it. It is not the demand nobody recorded: where the M5 record is itself cut by a stockout, no arm sees more. The arm that is shown the demand is a benchmark of information, not a bound on cost.

The arms:

- **shown demand** (`oracle`). The forecaster reads the true demand of earlier days. This is the backtest.
- **sales as demand** (`naive`). The forecaster reads what was sold and takes it as demand.
- **days sold out left out** (`skip`). Every day that ended with an empty shelf is left out of the record.
- **days with nothing to sell left out** (`skip_empty`). Only days with no sale and an empty shelf are left out of the record.
- **sales as demand, at least one unit** (`floor`). Sales are taken as demand, and an item that has sold before keeps an order-up-to level of at least one unit.
- **sold-out days imputed** (`impute`). A day that sold out after some sales enters the record with the demand to expect given that it was at least the sales, under the method's own negative binomial. A day with nothing to sell is left out.
- **sold-out days imputed, with their spread** (`moments`). As the arm before, and the variance of that demand is added to the squared errors behind the method's spread: one step a day of the likelihood in which a sold-out day counts as "at least the sales".
- **sold-out days imputed, at least one unit** (`impute_floor`). Sold-out days imputed, and a level of at least one unit.
- **sold-out days imputed, with their spread, at least one unit** (`moments_floor`). Sold-out days imputed with their spread, and a level of at least one unit.
- **shown demand, at least one unit** (`oracle_floor`). The forecaster reads the true demand, and the level is at least one unit. It shows what the floor does by itself.

Rows before the period are the data as recorded for every arm. A run is one method, arm and service level. The service levels are 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99. An arm does not reach the fill rate its level names, so the sweep may go higher than the one of the backtest (`censored.service_levels`).

A machine learning method (`lgbm_negbin`) is fitted once, on the first day of the period and on the days before it, as `invopt backtest --ml --validation` fits it. On each later day it forecasts from the features of the record as it stands: its lags, its recent means and its days since the last sale are those of the arm's record, and the model is not fitted again on that record. Its features read the calendar and the price by date, so it is run only under the arms that leave every row of the record on its own day (`oracle`, `naive`, `floor`, `oracle_floor`). Its runs say nothing on the arms that leave days out or put a value in for them.

## Validation part

2015-04-27 to 2016-02-28, 308 days, of which the first 2 are left out of cost and service. Lead time 2 days, review every 1. Costs are per day of the period. Intervals are 95%, from 2,000 replicates of items and 7-day blocks; every difference is paired.

### What censoring does at each service level

Each arm against the oracle of the same method at the same nominal level. A lower fill rate with less stock is the trace of forecasts pulled down by censored sales.

TSB, negative binomial, sales as demand:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 56.3% | -25.3 (-27.9 to -22.6) | -56.6% (-60.6 to -52.2) | +74.8% (+65.8 to +84.3) | 28.0% | 54.4% |
| 0.75 | 84.8% | 64.4% | -20.5 (-22.8 to -18.1) | -49.4% (-53.1 to -45.4) | +61.1% (+53.0 to +70.5) | 24.0% | 45.2% |
| 0.80 | 88.0% | 71.8% | -16.2 (-18.3 to -14.1) | -42.3% (-45.7 to -38.5) | +48.0% (+40.2 to +57.9) | 19.9% | 37.1% |
| 0.85 | 91.1% | 79.1% | -12.0 (-14.0 to -10.3) | -34.6% (-37.7 to -31.2) | +33.7% (+26.0 to +43.6) | 15.8% | 29.2% |
| 0.90 | 94.1% | 85.9% | -8.2 (-10.0 to -6.6) | -26.1% (-28.7 to -23.3) | +19.9% (+12.6 to +29.6) | 11.4% | 21.3% |
| 0.95 | 96.9% | 91.4% | -5.5 (-7.3 to -4.0) | -17.3% (-19.7 to -15.2) | +9.6% (+3.6 to +17.8) | 7.2% | 13.9% |
| 0.97 | 98.0% | 93.2% | -4.8 (-6.6 to -3.3) | -13.9% (-16.2 to -11.9) | +6.5% (+1.5 to +13.3) | 5.6% | 11.4% |
| 0.98 | 98.5% | 95.0% | -3.5 (-4.7 to -2.6) | -11.7% (-13.7 to -9.9) | +1.1% (-1.7 to +4.2) | 4.7% | 10.0% |
| 0.99 | 99.1% | 96.3% | -2.8 (-3.9 to -2.0) | -10.1% (-12.3 to -8.2) | -2.1% (-5.5 to +0.6) | 3.6% | 8.2% |

TSB, negative binomial, days sold out left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 38.5% | -43.2 (-48.2 to -37.9) | -75.2% (-80.5 to -69.4) | +138.0% (+121.7 to +153.3) | 28.0% | 80.3% |
| 0.75 | 84.8% | 44.6% | -40.2 (-45.3 to -35.1) | -71.7% (-77.2 to -65.8) | +135.6% (+118.6 to +152.9) | 24.0% | 75.6% |
| 0.80 | 88.0% | 52.3% | -35.7 (-40.5 to -30.9) | -67.0% (-72.6 to -61.0) | +123.2% (+106.0 to +140.2) | 19.9% | 68.9% |
| 0.85 | 91.1% | 61.8% | -29.3 (-33.6 to -25.0) | -59.9% (-65.4 to -53.9) | +98.5% (+83.6 to +114.1) | 15.8% | 59.1% |
| 0.90 | 94.1% | 73.3% | -20.7 (-24.1 to -17.5) | -49.3% (-54.2 to -44.1) | +59.4% (+48.8 to +71.9) | 11.4% | 44.5% |
| 0.95 | 96.9% | 85.9% | -11.0 (-13.3 to -8.9) | -33.0% (-36.8 to -29.2) | +17.3% (+10.6 to +25.9) | 7.2% | 24.0% |
| 0.97 | 98.0% | 90.1% | -7.9 (-10.0 to -6.1) | -24.8% (-27.9 to -21.7) | +6.4% (+1.1 to +13.3) | 5.6% | 16.6% |
| 0.98 | 98.5% | 92.1% | -6.5 (-8.4 to -4.8) | -19.8% (-22.7 to -17.1) | +3.0% (-1.2 to +8.5) | 4.7% | 13.0% |
| 0.99 | 99.1% | 93.8% | -5.3 (-7.1 to -3.8) | -16.2% (-19.1 to -13.7) | -0.8% (-3.7 to +2.9) | 3.6% | 10.3% |

TSB, negative binomial, days with nothing to sell left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 63.9% | -17.7 (-19.6 to -15.9) | -43.1% (-46.1 to -39.8) | +50.6% (+43.8 to +58.5) | 28.0% | 45.3% |
| 0.75 | 84.8% | 69.5% | -15.3 (-17.2 to -13.5) | -38.8% (-41.7 to -35.6) | +45.1% (+38.2 to +53.9) | 24.0% | 39.2% |
| 0.80 | 88.0% | 75.1% | -12.9 (-14.8 to -11.2) | -34.3% (-37.2 to -31.3) | +38.6% (+31.4 to +48.1) | 19.9% | 33.2% |
| 0.85 | 91.1% | 80.8% | -10.3 (-12.2 to -8.7) | -29.1% (-31.9 to -26.2) | +29.7% (+22.2 to +39.4) | 15.8% | 26.9% |
| 0.90 | 94.1% | 86.6% | -7.5 (-9.4 to -6.0) | -22.9% (-25.3 to -20.4) | +19.9% (+12.6 to +29.6) | 11.4% | 20.5% |
| 0.95 | 96.9% | 91.5% | -5.4 (-7.2 to -4.0) | -16.0% (-18.2 to -13.9) | +10.8% (+4.8 to +19.2) | 7.2% | 14.0% |
| 0.97 | 98.0% | 93.1% | -4.9 (-6.7 to -3.4) | -13.3% (-15.5 to -11.2) | +7.7% (+2.7 to +14.6) | 5.6% | 11.7% |
| 0.98 | 98.5% | 94.9% | -3.7 (-4.8 to -2.7) | -11.3% (-13.3 to -9.6) | +2.1% (-0.6 to +5.3) | 4.7% | 10.3% |
| 0.99 | 99.1% | 96.1% | -2.9 (-4.0 to -2.1) | -10.0% (-12.3 to -8.1) | -1.5% (-4.9 to +1.2) | 3.6% | 8.4% |

TSB, negative binomial, sales as demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 59.0% | -22.7 (-24.8 to -20.4) | -52.6% (-56.3 to -48.4) | +63.9% (+57.4 to +70.0) | 28.0% | 44.0% |
| 0.75 | 84.8% | 67.3% | -17.6 (-19.2 to -15.8) | -45.5% (-48.9 to -41.8) | +48.6% (+43.5 to +53.7) | 24.0% | 36.0% |
| 0.80 | 88.0% | 75.1% | -12.9 (-14.3 to -11.6) | -38.4% (-41.6 to -35.1) | +33.1% (+29.3 to +37.0) | 19.9% | 28.3% |
| 0.85 | 91.1% | 82.6% | -8.5 (-9.5 to -7.6) | -30.7% (-33.4 to -27.8) | +17.2% (+14.8 to +20.0) | 15.8% | 20.7% |
| 0.90 | 94.1% | 89.6% | -4.5 (-5.1 to -3.9) | -22.0% (-24.0 to -19.8) | +2.7% (+1.3 to +4.4) | 11.4% | 13.1% |
| 0.95 | 96.9% | 95.3% | -1.6 (-2.0 to -1.3) | -12.9% (-14.4 to -11.4) | -5.0% (-6.3 to -3.7) | 7.2% | 6.2% |
| 0.97 | 98.0% | 97.1% | -0.9 (-1.3 to -0.6) | -9.3% (-10.7 to -8.1) | -5.6% (-7.0 to -4.3) | 5.6% | 3.9% |
| 0.98 | 98.5% | 97.9% | -0.6 (-1.0 to -0.3) | -7.6% (-9.1 to -6.5) | -5.5% (-7.3 to -4.2) | 4.7% | 2.8% |
| 0.99 | 99.1% | 98.7% | -0.4 (-0.8 to -0.2) | -6.5% (-8.2 to -5.1) | -5.8% (-8.7 to -3.9) | 3.6% | 1.8% |

TSB, negative binomial, sold-out days imputed:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 76.5% | -5.1 (-6.7 to -3.7) | -7.3% (-9.9 to -5.0) | +19.7% (+13.9 to +27.5) | 28.0% | 36.0% |
| 0.75 | 84.8% | 79.7% | -5.2 (-6.8 to -3.8) | -7.5% (-10.0 to -5.5) | +20.8% (+14.5 to +29.4) | 24.0% | 31.5% |
| 0.80 | 88.0% | 82.9% | -5.1 (-6.8 to -3.7) | -7.4% (-9.8 to -5.4) | +21.5% (+14.7 to +30.9) | 19.9% | 26.9% |
| 0.85 | 91.1% | 86.2% | -4.9 (-6.7 to -3.5) | -7.2% (-9.5 to -5.3) | +21.1% (+14.0 to +30.7) | 15.8% | 22.4% |
| 0.90 | 94.1% | 89.3% | -4.7 (-6.5 to -3.3) | -7.2% (-9.3 to -5.4) | +19.6% (+12.6 to +29.3) | 11.4% | 17.9% |
| 0.95 | 96.9% | 92.4% | -4.5 (-6.4 to -3.1) | -7.4% (-9.5 to -5.7) | +14.6% (+8.7 to +22.8) | 7.2% | 13.1% |
| 0.97 | 98.0% | 93.5% | -4.5 (-6.3 to -3.0) | -7.6% (-9.7 to -5.8) | +11.3% (+6.4 to +18.0) | 5.6% | 11.3% |
| 0.98 | 98.5% | 95.1% | -3.4 (-4.6 to -2.5) | -6.9% (-8.6 to -5.4) | +5.3% (+2.7 to +8.4) | 4.7% | 10.1% |
| 0.99 | 99.1% | 96.2% | -2.8 (-3.9 to -2.0) | -7.1% (-9.2 to -5.4) | +0.8% (-2.4 to +3.5) | 3.6% | 8.4% |

TSB, negative binomial, sold-out days imputed, with their spread:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 77.2% | -4.4 (-6.1 to -3.1) | -3.6% (-6.1 to -1.4) | +18.4% (+12.7 to +26.2) | 28.0% | 35.4% |
| 0.75 | 84.8% | 80.3% | -4.6 (-6.2 to -3.2) | -4.1% (-6.5 to -2.1) | +19.8% (+13.5 to +28.4) | 24.0% | 30.9% |
| 0.80 | 88.0% | 83.4% | -4.6 (-6.3 to -3.2) | -4.5% (-6.8 to -2.6) | +20.8% (+13.9 to +30.2) | 19.9% | 26.3% |
| 0.85 | 91.1% | 86.6% | -4.5 (-6.3 to -3.1) | -4.7% (-6.9 to -2.8) | +20.9% (+13.8 to +30.6) | 15.8% | 21.9% |
| 0.90 | 94.1% | 89.5% | -4.5 (-6.3 to -3.1) | -5.4% (-7.4 to -3.6) | +20.0% (+13.0 to +29.8) | 11.4% | 17.6% |
| 0.95 | 96.9% | 92.5% | -4.4 (-6.3 to -3.0) | -6.3% (-8.4 to -4.6) | +15.2% (+9.3 to +23.5) | 7.2% | 13.0% |
| 0.97 | 98.0% | 93.6% | -4.4 (-6.3 to -3.0) | -6.8% (-8.9 to -5.0) | +11.9% (+7.0 to +18.7) | 5.6% | 11.3% |
| 0.98 | 98.5% | 95.1% | -3.4 (-4.6 to -2.5) | -6.4% (-8.1 to -4.8) | +5.8% (+3.2 to +8.9) | 4.7% | 10.0% |
| 0.99 | 99.1% | 96.2% | -2.8 (-3.9 to -2.0) | -6.7% (-8.8 to -5.0) | +1.2% (-2.1 to +3.8) | 3.6% | 8.4% |

TSB, negative binomial, sold-out days imputed, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 80.8% | -0.8 (-1.3 to -0.5) | +1.0% (-0.2 to +2.2) | +3.4% (+2.3 to +4.7) | 28.0% | 24.4% |
| 0.75 | 84.8% | 84.0% | -0.8 (-1.2 to -0.5) | +0.2% (-0.9 to +1.2) | +3.3% (+2.3 to +4.7) | 24.0% | 20.7% |
| 0.80 | 88.0% | 87.2% | -0.7 (-1.2 to -0.5) | -0.3% (-1.3 to +0.6) | +3.0% (+2.0 to +4.3) | 19.9% | 16.9% |
| 0.85 | 91.1% | 90.4% | -0.7 (-1.1 to -0.4) | -0.7% (-1.6 to +0.2) | +2.7% (+1.7 to +4.0) | 15.8% | 12.9% |
| 0.90 | 94.1% | 93.5% | -0.6 (-1.0 to -0.4) | -1.1% (-1.9 to -0.4) | +2.0% (+1.0 to +3.1) | 11.4% | 8.9% |
| 0.95 | 96.9% | 96.5% | -0.5 (-0.8 to -0.2) | -1.6% (-2.4 to -1.0) | +0.6% (-0.3 to +1.6) | 7.2% | 4.9% |
| 0.97 | 98.0% | 97.6% | -0.4 (-0.8 to -0.2) | -1.8% (-2.5 to -1.1) | -0.1% (-1.1 to +0.9) | 5.6% | 3.3% |
| 0.98 | 98.5% | 98.2% | -0.4 (-0.7 to -0.1) | -1.8% (-2.6 to -1.0) | -0.4% (-2.0 to +0.8) | 4.7% | 2.5% |
| 0.99 | 99.1% | 98.8% | -0.3 (-0.7 to -0.1) | -1.8% (-3.3 to -0.7) | -0.9% (-3.9 to +1.1) | 3.6% | 1.7% |

TSB, negative binomial, sold-out days imputed, with their spread, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 81.5% | -0.1 (-0.5 to +0.3) | +5.0% (+3.8 to +6.2) | +2.0% (+0.9 to +3.5) | 28.0% | 23.6% |
| 0.75 | 84.8% | 84.6% | -0.2 (-0.6 to +0.1) | +3.9% (+2.8 to +4.9) | +2.4% (+1.2 to +3.8) | 24.0% | 20.0% |
| 0.80 | 88.0% | 87.8% | -0.2 (-0.7 to +0.1) | +2.9% (+1.9 to +3.7) | +2.4% (+1.3 to +3.8) | 19.9% | 16.2% |
| 0.85 | 91.1% | 90.8% | -0.3 (-0.7 to -0.0) | +2.0% (+1.2 to +2.8) | +2.6% (+1.6 to +3.9) | 15.8% | 12.4% |
| 0.90 | 94.1% | 93.7% | -0.4 (-0.8 to -0.1) | +0.9% (+0.1 to +1.5) | +2.5% (+1.5 to +3.7) | 11.4% | 8.6% |
| 0.95 | 96.9% | 96.5% | -0.4 (-0.8 to -0.1) | -0.4% (-1.1 to +0.2) | +1.3% (+0.5 to +2.4) | 7.2% | 4.8% |
| 0.97 | 98.0% | 97.6% | -0.4 (-0.7 to -0.1) | -0.8% (-1.5 to -0.1) | +0.6% (-0.4 to +1.6) | 5.6% | 3.3% |
| 0.98 | 98.5% | 98.2% | -0.3 (-0.7 to -0.1) | -1.1% (-2.0 to -0.3) | +0.2% (-1.4 to +1.4) | 4.7% | 2.5% |
| 0.99 | 99.1% | 98.8% | -0.3 (-0.7 to -0.1) | -1.3% (-2.8 to -0.2) | -0.4% (-3.4 to +1.7) | 3.6% | 1.7% |

TSB, negative binomial, shown demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.6% | 81.7% | +0.1 (+0.0 to +0.1) | +1.2% (+0.9 to +1.6) | +0.3% (+0.1 to +0.4) | 28.0% | 23.7% |
| 0.75 | 84.8% | 84.9% | +0.0 (+0.0 to +0.1) | +1.0% (+0.7 to +1.3) | +0.3% (+0.2 to +0.5) | 24.0% | 20.0% |
| 0.80 | 88.0% | 88.0% | +0.0 (+0.0 to +0.0) | +0.8% (+0.6 to +1.1) | +0.4% (+0.2 to +0.5) | 19.9% | 16.1% |
| 0.85 | 91.1% | 91.1% | +0.0 (+0.0 to +0.0) | +0.6% (+0.5 to +0.8) | +0.4% (+0.2 to +0.6) | 15.8% | 12.3% |
| 0.90 | 94.1% | 94.1% | +0.0 (+0.0 to +0.0) | +0.5% (+0.3 to +0.6) | +0.4% (+0.2 to +0.5) | 11.4% | 8.3% |
| 0.95 | 96.9% | 96.9% | +0.0 (+0.0 to +0.0) | +0.3% (+0.2 to +0.4) | +0.3% (+0.2 to +0.4) | 7.2% | 4.5% |
| 0.97 | 98.0% | 98.0% | +0.0 (+0.0 to +0.0) | +0.2% (+0.2 to +0.3) | +0.2% (+0.2 to +0.4) | 5.6% | 3.0% |
| 0.98 | 98.5% | 98.6% | +0.0 (+0.0 to +0.0) | +0.2% (+0.1 to +0.3) | +0.2% (+0.1 to +0.3) | 4.7% | 2.2% |
| 0.99 | 99.1% | 99.1% | +0.0 (+0.0 to +0.0) | +0.2% (+0.1 to +0.2) | +0.2% (+0.1 to +0.3) | 3.6% | 1.4% |

Moving average, negative binomial, sales as demand:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 48.3% | -31.7 (-35.5 to -27.8) | -62.9% (-68.3 to -57.0) | +92.9% (+81.4 to +104.8) | 30.6% | 65.0% |
| 0.75 | 83.3% | 57.1% | -26.2 (-29.6 to -22.9) | -56.3% (-61.3 to -50.6) | +79.0% (+68.8 to +90.1) | 26.2% | 55.5% |
| 0.80 | 86.6% | 65.8% | -20.8 (-23.6 to -18.0) | -48.9% (-53.6 to -43.8) | +62.1% (+53.1 to +72.3) | 21.9% | 46.5% |
| 0.85 | 89.9% | 75.3% | -14.6 (-16.9 to -12.5) | -39.4% (-43.3 to -35.3) | +40.7% (+33.2 to +50.8) | 17.4% | 34.8% |
| 0.90 | 93.2% | 83.5% | -9.7 (-11.6 to -8.0) | -29.5% (-32.6 to -26.2) | +23.0% (+16.0 to +32.3) | 12.8% | 24.5% |
| 0.95 | 96.4% | 90.3% | -6.1 (-7.9 to -4.6) | -19.4% (-22.0 to -16.9) | +10.2% (+4.2 to +18.3) | 8.3% | 15.8% |
| 0.97 | 97.7% | 92.4% | -5.3 (-7.1 to -3.8) | -15.6% (-18.1 to -13.3) | +6.8% (+1.8 to +13.5) | 6.4% | 12.9% |
| 0.98 | 98.3% | 93.3% | -5.0 (-6.8 to -3.5) | -13.7% (-16.2 to -11.5) | +5.0% (+0.8 to +10.7) | 5.5% | 11.6% |
| 0.99 | 98.9% | 94.2% | -4.7 (-6.6 to -3.2) | -11.9% (-14.5 to -9.8) | +2.6% (-0.5 to +6.7) | 4.5% | 10.3% |

Moving average, negative binomial, days sold out left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 36.0% | -43.9 (-49.3 to -38.3) | -73.9% (-80.2 to -67.2) | +132.8% (+116.6 to +148.4) | 30.6% | 79.5% |
| 0.75 | 83.3% | 40.6% | -42.7 (-48.1 to -37.0) | -71.9% (-78.2 to -65.1) | +135.9% (+118.7 to +153.1) | 26.2% | 75.4% |
| 0.80 | 86.6% | 46.6% | -40.0 (-45.4 to -34.5) | -68.9% (-75.2 to -62.0) | +133.1% (+115.4 to +151.5) | 21.9% | 70.4% |
| 0.85 | 89.9% | 55.2% | -34.8 (-39.9 to -29.7) | -63.7% (-70.0 to -57.1) | +116.4% (+99.5 to +134.5) | 17.4% | 62.5% |
| 0.90 | 93.2% | 66.3% | -26.9 (-31.2 to -22.7) | -55.5% (-61.2 to -49.1) | +80.0% (+66.9 to +95.0) | 12.8% | 49.8% |
| 0.95 | 96.4% | 82.4% | -14.0 (-16.7 to -11.6) | -38.1% (-42.4 to -33.7) | +24.6% (+17.8 to +33.6) | 8.3% | 30.0% |
| 0.97 | 97.7% | 88.0% | -9.7 (-12.0 to -7.7) | -29.4% (-33.1 to -25.8) | +8.4% (+3.1 to +15.3) | 6.4% | 20.4% |
| 0.98 | 98.3% | 90.6% | -7.7 (-9.7 to -5.9) | -23.8% (-27.1 to -20.6) | +3.3% (-1.1 to +9.2) | 5.5% | 16.2% |
| 0.99 | 98.9% | 92.8% | -6.1 (-8.0 to -4.5) | -18.2% (-21.3 to -15.4) | -0.5% (-3.9 to +3.5) | 4.5% | 12.0% |

Moving average, negative binomial, days with nothing to sell left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 55.9% | -24.1 (-26.9 to -21.1) | -51.7% (-56.3 to -46.7) | +69.4% (+60.4 to +79.1) | 30.6% | 55.6% |
| 0.75 | 83.3% | 62.8% | -20.5 (-23.1 to -17.9) | -46.4% (-50.7 to -41.8) | +60.4% (+52.4 to +69.6) | 26.2% | 48.2% |
| 0.80 | 86.6% | 69.8% | -16.9 (-19.2 to -14.5) | -40.5% (-44.3 to -36.3) | +50.1% (+42.3 to +59.7) | 21.9% | 40.8% |
| 0.85 | 89.9% | 77.2% | -12.8 (-14.9 to -10.8) | -33.5% (-36.9 to -30.0) | +36.4% (+29.2 to +46.0) | 17.4% | 32.2% |
| 0.90 | 93.2% | 83.8% | -9.4 (-11.4 to -7.7) | -26.4% (-29.3 to -23.3) | +24.0% (+17.1 to +33.3) | 12.8% | 24.2% |
| 0.95 | 96.4% | 90.2% | -6.2 (-8.0 to -4.7) | -18.0% (-20.6 to -15.7) | +12.0% (+6.1 to +20.1) | 8.3% | 16.0% |
| 0.97 | 97.7% | 92.4% | -5.3 (-7.1 to -3.8) | -14.6% (-17.0 to -12.4) | +7.9% (+2.9 to +14.6) | 6.4% | 12.9% |
| 0.98 | 98.3% | 93.3% | -5.0 (-6.8 to -3.5) | -13.0% (-15.4 to -10.9) | +5.8% (+1.5 to +11.5) | 5.5% | 11.6% |
| 0.99 | 98.9% | 94.2% | -4.7 (-6.6 to -3.2) | -11.5% (-14.1 to -9.4) | +3.0% (-0.1 to +7.0) | 4.5% | 10.3% |

Moving average, negative binomial, sales as demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 51.1% | -28.8 (-32.1 to -25.4) | -58.2% (-63.3 to -52.5) | +81.9% (+72.0 to +92.6) | 30.6% | 49.4% |
| 0.75 | 83.3% | 60.3% | -23.0 (-25.7 to -20.2) | -51.7% (-56.2 to -46.6) | +66.1% (+57.9 to +75.0) | 26.2% | 42.2% |
| 0.80 | 86.6% | 69.0% | -17.7 (-19.9 to -15.5) | -44.7% (-48.9 to -40.2) | +48.8% (+42.0 to +56.6) | 21.9% | 34.4% |
| 0.85 | 89.9% | 78.1% | -11.9 (-13.4 to -10.4) | -36.1% (-39.4 to -32.3) | +28.9% (+24.1 to +35.0) | 17.4% | 26.1% |
| 0.90 | 93.2% | 86.8% | -6.4 (-7.4 to -5.6) | -26.0% (-28.5 to -23.2) | +8.6% (+6.1 to +11.9) | 12.8% | 16.8% |
| 0.95 | 96.4% | 94.0% | -2.4 (-3.0 to -1.9) | -14.9% (-16.6 to -13.3) | -3.5% (-5.1 to -1.5) | 8.3% | 8.0% |
| 0.97 | 97.7% | 96.3% | -1.4 (-1.8 to -1.0) | -10.6% (-12.0 to -9.3) | -4.8% (-6.1 to -3.4) | 6.4% | 4.9% |
| 0.98 | 98.3% | 97.4% | -0.9 (-1.3 to -0.6) | -8.3% (-9.6 to -7.2) | -4.9% (-6.2 to -3.7) | 5.5% | 3.5% |
| 0.99 | 98.9% | 98.4% | -0.5 (-0.9 to -0.3) | -5.9% (-7.3 to -4.9) | -4.3% (-5.7 to -3.2) | 4.5% | 2.1% |

Moving average, negative binomial, sold-out days imputed:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 70.7% | -9.3 (-11.5 to -7.4) | -15.0% (-18.9 to -11.4) | +31.6% (+25.2 to +39.5) | 30.6% | 45.0% |
| 0.75 | 83.3% | 74.9% | -8.5 (-10.6 to -6.7) | -13.4% (-16.9 to -10.1) | +29.9% (+23.4 to +38.4) | 26.2% | 38.7% |
| 0.80 | 86.6% | 79.3% | -7.4 (-9.4 to -5.7) | -11.5% (-14.5 to -8.8) | +27.8% (+21.0 to +36.9) | 21.9% | 32.8% |
| 0.85 | 89.9% | 83.5% | -6.5 (-8.4 to -4.9) | -10.2% (-12.8 to -7.8) | +24.7% (+17.8 to +34.0) | 17.4% | 26.4% |
| 0.90 | 93.2% | 87.2% | -6.0 (-7.9 to -4.4) | -9.4% (-11.7 to -7.2) | +22.0% (+15.2 to +31.4) | 12.8% | 20.8% |
| 0.95 | 96.4% | 91.4% | -5.0 (-6.9 to -3.6) | -8.4% (-10.6 to -6.6) | +15.6% (+9.8 to +23.7) | 8.3% | 14.8% |
| 0.97 | 97.7% | 92.9% | -4.7 (-6.6 to -3.3) | -7.9% (-10.1 to -6.1) | +11.7% (+6.8 to +18.4) | 6.4% | 12.3% |
| 0.98 | 98.3% | 93.6% | -4.7 (-6.5 to -3.2) | -8.2% (-10.4 to -6.3) | +9.1% (+5.0 to +14.9) | 5.5% | 11.3% |
| 0.99 | 98.9% | 94.4% | -4.6 (-6.4 to -3.1) | -8.3% (-10.7 to -6.2) | +5.6% (+2.6 to +9.8) | 4.5% | 10.2% |

Moving average, negative binomial, sold-out days imputed, with their spread:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 71.2% | -8.8 (-11.0 to -6.9) | -12.0% (-15.8 to -8.5) | +30.7% (+24.3 to +38.7) | 30.6% | 44.5% |
| 0.75 | 83.3% | 75.4% | -7.9 (-10.0 to -6.2) | -10.4% (-13.7 to -7.4) | +28.9% (+22.4 to +37.3) | 26.2% | 38.2% |
| 0.80 | 86.6% | 79.9% | -6.8 (-8.8 to -5.1) | -8.2% (-11.2 to -5.7) | +26.8% (+20.0 to +36.0) | 21.9% | 32.1% |
| 0.85 | 89.9% | 83.8% | -6.1 (-8.0 to -4.6) | -7.4% (-10.0 to -5.3) | +24.6% (+17.6 to +33.8) | 17.4% | 25.9% |
| 0.90 | 93.2% | 87.4% | -5.8 (-7.7 to -4.2) | -7.4% (-9.7 to -5.3) | +22.5% (+15.7 to +31.8) | 12.8% | 20.5% |
| 0.95 | 96.4% | 91.5% | -4.9 (-6.8 to -3.5) | -7.1% (-9.4 to -5.3) | +16.3% (+10.4 to +24.4) | 8.3% | 14.7% |
| 0.97 | 97.7% | 93.0% | -4.7 (-6.6 to -3.3) | -7.0% (-9.3 to -5.2) | +12.4% (+7.6 to +19.3) | 6.4% | 12.3% |
| 0.98 | 98.3% | 93.6% | -4.7 (-6.5 to -3.2) | -7.5% (-9.8 to -5.6) | +9.7% (+5.6 to +15.5) | 5.5% | 11.3% |
| 0.99 | 98.9% | 94.4% | -4.6 (-6.4 to -3.1) | -7.9% (-10.3 to -5.9) | +5.9% (+2.9 to +10.1) | 4.5% | 10.2% |

Moving average, negative binomial, sold-out days imputed, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 77.4% | -2.6 (-3.3 to -2.0) | -1.3% (-2.8 to +0.1) | +8.5% (+6.5 to +11.2) | 30.6% | 28.0% |
| 0.75 | 83.3% | 81.0% | -2.3 (-3.0 to -1.7) | -1.7% (-3.0 to -0.5) | +8.0% (+6.0 to +10.7) | 26.2% | 24.2% |
| 0.80 | 86.6% | 84.7% | -2.0 (-2.6 to -1.5) | -1.7% (-2.9 to -0.7) | +7.3% (+5.4 to +10.0) | 21.9% | 20.0% |
| 0.85 | 89.9% | 88.3% | -1.6 (-2.2 to -1.2) | -2.0% (-3.2 to -1.0) | +6.0% (+4.2 to +8.6) | 17.4% | 15.6% |
| 0.90 | 93.2% | 91.9% | -1.3 (-1.9 to -0.9) | -2.0% (-3.0 to -1.2) | +4.4% (+2.8 to +6.8) | 12.8% | 11.0% |
| 0.95 | 96.4% | 95.5% | -0.9 (-1.4 to -0.6) | -2.2% (-3.0 to -1.5) | +2.0% (+0.8 to +3.6) | 8.3% | 6.2% |
| 0.97 | 97.7% | 96.9% | -0.7 (-1.2 to -0.4) | -2.0% (-2.7 to -1.4) | +0.9% (-0.1 to +2.2) | 6.4% | 4.2% |
| 0.98 | 98.3% | 97.7% | -0.6 (-1.0 to -0.3) | -2.1% (-2.8 to -1.5) | -0.0% (-0.9 to +0.9) | 5.5% | 3.1% |
| 0.99 | 98.9% | 98.5% | -0.4 (-0.9 to -0.2) | -1.8% (-2.7 to -1.1) | -0.6% (-1.6 to +0.2) | 4.5% | 2.1% |

Moving average, negative binomial, sold-out days imputed, with their spread, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 78.0% | -1.9 (-2.7 to -1.3) | +2.5% (+1.1 to +3.8) | +7.4% (+5.3 to +10.3) | 30.6% | 27.2% |
| 0.75 | 83.3% | 81.7% | -1.6 (-2.4 to -1.1) | +2.0% (+0.7 to +3.1) | +6.9% (+4.8 to +9.7) | 26.2% | 23.3% |
| 0.80 | 86.6% | 85.2% | -1.4 (-2.1 to -0.9) | +1.8% (+0.7 to +2.9) | +6.6% (+4.6 to +9.4) | 21.9% | 19.3% |
| 0.85 | 89.9% | 88.7% | -1.3 (-1.9 to -0.8) | +1.0% (-0.1 to +2.0) | +6.1% (+4.2 to +8.8) | 17.4% | 15.1% |
| 0.90 | 93.2% | 92.1% | -1.1 (-1.6 to -0.7) | +0.3% (-0.7 to +1.1) | +5.0% (+3.3 to +7.5) | 12.8% | 10.6% |
| 0.95 | 96.4% | 95.6% | -0.8 (-1.3 to -0.5) | -0.7% (-1.5 to +0.0) | +3.1% (+1.9 to +4.9) | 8.3% | 6.1% |
| 0.97 | 97.7% | 97.0% | -0.7 (-1.2 to -0.4) | -0.8% (-1.5 to -0.2) | +1.9% (+0.9 to +3.2) | 6.4% | 4.1% |
| 0.98 | 98.3% | 97.7% | -0.6 (-1.0 to -0.3) | -1.2% (-2.0 to -0.6) | +0.8% (+0.0 to +1.9) | 5.5% | 3.1% |
| 0.99 | 98.9% | 98.5% | -0.4 (-0.9 to -0.2) | -1.3% (-2.2 to -0.6) | -0.1% (-1.1 to +0.8) | 4.5% | 2.1% |

Moving average, negative binomial, shown demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 80.0% | 80.1% | +0.2 (+0.1 to +0.2) | +1.4% (+1.1 to +1.7) | -0.2% (-0.4 to -0.1) | 30.6% | 26.0% |
| 0.75 | 83.3% | 83.4% | +0.1 (+0.1 to +0.1) | +1.0% (+0.8 to +1.3) | -0.1% (-0.2 to +0.1) | 26.2% | 22.2% |
| 0.80 | 86.6% | 86.7% | +0.1 (+0.1 to +0.1) | +0.8% (+0.6 to +1.0) | +0.1% (-0.1 to +0.2) | 21.9% | 18.3% |
| 0.85 | 89.9% | 90.0% | +0.0 (+0.0 to +0.1) | +0.6% (+0.4 to +0.8) | +0.2% (+0.1 to +0.4) | 17.4% | 14.2% |
| 0.90 | 93.2% | 93.2% | +0.0 (+0.0 to +0.0) | +0.4% (+0.3 to +0.6) | +0.3% (+0.2 to +0.5) | 12.8% | 9.9% |
| 0.95 | 96.4% | 96.4% | +0.0 (+0.0 to +0.0) | +0.3% (+0.2 to +0.4) | +0.3% (+0.2 to +0.5) | 8.3% | 5.4% |
| 0.97 | 97.7% | 97.7% | +0.0 (+0.0 to +0.0) | +0.3% (+0.2 to +0.4) | +0.3% (+0.2 to +0.4) | 6.4% | 3.6% |
| 0.98 | 98.3% | 98.3% | +0.0 (+0.0 to +0.0) | +0.2% (+0.2 to +0.3) | +0.3% (+0.2 to +0.4) | 5.5% | 2.6% |
| 0.99 | 98.9% | 98.9% | +0.0 (+0.0 to +0.0) | +0.2% (+0.1 to +0.3) | +0.2% (+0.1 to +0.3) | 4.5% | 1.7% |

LightGBM, negative binomial, sales as demand:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 84.1% | 68.5% | -15.5 (-17.0 to -13.9) | -38.8% (-41.6 to -35.7) | +48.9% (+44.0 to +53.8) | 26.1% | 41.3% |
| 0.75 | 86.9% | 74.2% | -12.7 (-14.0 to -11.4) | -35.1% (-37.7 to -32.2) | +40.2% (+36.0 to +44.5) | 22.2% | 35.7% |
| 0.80 | 89.6% | 79.8% | -9.8 (-10.9 to -8.7) | -30.9% (-33.4 to -28.2) | +29.0% (+25.6 to +32.5) | 18.2% | 29.5% |
| 0.85 | 92.3% | 85.3% | -7.0 (-7.8 to -6.2) | -26.0% (-28.3 to -23.6) | +16.7% (+14.2 to +19.5) | 14.1% | 22.6% |
| 0.90 | 94.9% | 90.9% | -4.0 (-4.6 to -3.5) | -19.9% (-21.7 to -18.0) | +3.7% (+1.4 to +5.9) | 9.6% | 14.7% |
| 0.95 | 97.3% | 95.9% | -1.4 (-1.8 to -1.1) | -12.6% (-14.6 to -11.1) | -5.8% (-9.5 to -3.6) | 5.0% | 6.7% |
| 0.97 | 98.2% | 97.4% | -0.8 (-1.2 to -0.5) | -9.7% (-12.0 to -8.0) | -7.1% (-12.0 to -4.4) | 3.1% | 4.0% |
| 0.98 | 98.7% | 98.2% | -0.5 (-0.9 to -0.3) | -8.2% (-11.0 to -6.5) | -7.3% (-13.0 to -4.2) | 2.2% | 2.8% |
| 0.99 | 99.2% | 98.8% | -0.3 (-0.7 to -0.1) | -7.1% (-10.6 to -4.9) | -7.7% (-14.9 to -3.7) | 1.4% | 1.8% |

LightGBM, negative binomial, sales as demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 84.1% | 69.8% | -14.3 (-15.7 to -12.8) | -36.4% (-39.4 to -33.2) | +44.4% (+39.9 to +49.1) | 26.1% | 35.7% |
| 0.75 | 86.9% | 75.2% | -11.7 (-13.0 to -10.4) | -32.9% (-35.6 to -29.9) | +36.1% (+32.2 to +40.3) | 22.2% | 30.3% |
| 0.80 | 89.6% | 80.7% | -8.9 (-9.9 to -7.9) | -29.1% (-31.6 to -26.2) | +25.2% (+22.3 to +28.4) | 18.2% | 24.6% |
| 0.85 | 92.3% | 86.1% | -6.2 (-7.0 to -5.4) | -24.5% (-26.7 to -21.9) | +13.5% (+11.3 to +15.7) | 14.1% | 18.5% |
| 0.90 | 94.9% | 91.4% | -3.5 (-4.0 to -3.0) | -19.0% (-20.9 to -16.9) | +1.8% (-0.2 to +3.5) | 9.6% | 12.2% |
| 0.95 | 97.3% | 95.9% | -1.4 (-1.8 to -1.1) | -12.4% (-14.4 to -10.8) | -5.9% (-9.5 to -3.6) | 5.0% | 6.0% |
| 0.97 | 98.2% | 97.5% | -0.8 (-1.2 to -0.5) | -9.6% (-12.0 to -8.0) | -7.2% (-12.0 to -4.4) | 3.1% | 3.8% |
| 0.98 | 98.7% | 98.2% | -0.5 (-0.9 to -0.3) | -8.2% (-10.9 to -6.4) | -7.3% (-13.0 to -4.2) | 2.2% | 2.7% |
| 0.99 | 99.2% | 98.8% | -0.3 (-0.7 to -0.1) | -7.1% (-10.6 to -4.9) | -7.7% (-14.9 to -3.7) | 1.4% | 1.7% |

LightGBM, negative binomial, shown demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 84.1% | 84.1% | +0.0 (+0.0 to +0.0) | +1.0% (+0.7 to +1.3) | +0.3% (+0.2 to +0.4) | 26.1% | 22.8% |
| 0.75 | 86.9% | 86.9% | +0.0 (+0.0 to +0.0) | +0.8% (+0.6 to +1.1) | +0.3% (+0.2 to +0.5) | 22.2% | 19.1% |
| 0.80 | 89.6% | 89.6% | +0.0 (+0.0 to +0.0) | +0.6% (+0.4 to +0.8) | +0.3% (+0.2 to +0.4) | 18.2% | 15.4% |
| 0.85 | 92.3% | 92.3% | +0.0 (+0.0 to +0.0) | +0.4% (+0.3 to +0.6) | +0.3% (+0.2 to +0.4) | 14.1% | 11.7% |
| 0.90 | 94.9% | 94.9% | +0.0 (+0.0 to +0.0) | +0.2% (+0.2 to +0.4) | +0.2% (+0.1 to +0.3) | 9.6% | 8.1% |
| 0.95 | 97.3% | 97.3% | +0.0 (+0.0 to +0.0) | +0.1% (+0.0 to +0.1) | +0.1% (+0.0 to +0.1) | 5.0% | 4.4% |
| 0.97 | 98.2% | 98.2% | +0.0 (+0.0 to +0.0) | +0.0% (+0.0 to +0.0) | +0.0% (+0.0 to +0.0) | 3.1% | 2.9% |
| 0.98 | 98.7% | 98.7% | +0.0 (+0.0 to +0.0) | +0.0% (+0.0 to +0.0) | +0.0% (+0.0 to +0.0) | 2.2% | 2.1% |
| 0.99 | 99.2% | 99.2% | +0.0 (+0.0 to +0.0) | +0.0% (+0.0 to +0.0) | +0.0% (-0.0 to +0.0) | 1.4% | 1.4% |

### Each run at its cheapest service level

The level is the one that is cheapest on this part, so an arm may answer censoring by asking for a higher level. `Cost against oracle` is what censoring costs once that is allowed. A level at the edge of the sweep is marked with a star: the cheapest level may lie outside.

| Method | Arm | Level | Fill rate | Cost | Cost against oracle | Pinball loss against oracle |
|---|---|---|---|---|---|---|
| TSB, negative binomial | shown demand | 0.85 | 91.1% | 544.2 (509.4 to 582.7) | - | - |
| TSB, negative binomial | sales as demand | 0.90 | 85.9% | 658.9 (597.3 to 736.4) | +21.1% (+13.9 to +30.9) | +42.9% (+34.6 to +52.3) |
| TSB, negative binomial | days sold out left out | 0.95 | 85.9% | 722.1 (656.9 to 799.0) | +32.7% (+24.9 to +42.8) | +105.6% (+89.6 to +122.0) |
| TSB, negative binomial | days with nothing to sell left out | 0.90 | 86.6% | 658.5 (596.5 to 735.7) | +21.0% (+13.9 to +30.7) | +34.9% (+27.1 to +44.3) |
| TSB, negative binomial | sales as demand, at least one unit | 0.90 | 89.6% | 564.2 (527.2 to 605.3) | +3.7% (+2.5 to +5.1) | +22.7% (+19.3 to +26.5) |
| TSB, negative binomial | sold-out days imputed | 0.90 | 89.3% | 657.1 (596.4 to 733.8) | +20.7% (+13.5 to +30.5) | +27.2% (+19.8 to +36.6) |
| TSB, negative binomial | sold-out days imputed, with their spread | 0.85 | 86.6% | 658.1 (596.4 to 733.3) | +20.9% (+13.8 to +30.6) | +27.7% (+20.3 to +37.1) |
| TSB, negative binomial | sold-out days imputed, at least one unit | 0.85 | 90.4% | 559.1 (523.7 to 599.3) | +2.7% (+1.7 to +4.0) | +4.9% (+3.3 to +7.4) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.85 | 90.8% | 558.6 (522.9 to 599.1) | +2.6% (+1.6 to +3.9) | +5.4% (+3.8 to +7.9) |
| TSB, negative binomial | shown demand, at least one unit | 0.85 | 91.1% | 546.3 (511.6 to 584.6) | +0.4% (+0.2 to +0.6) | +1.3% (+1.0 to +1.5) |
| Moving average, negative binomial | shown demand | 0.90 | 93.2% | 560.9 (523.6 to 602.7) | - | - |
| Moving average, negative binomial | sales as demand | 0.95 | 90.3% | 683.2 (620.3 to 759.1) | +21.8% (+15.2 to +30.8) | +54.3% (+44.8 to +65.4) |
| Moving average, negative binomial | days sold out left out | 0.97 | 88.0% | 750.6 (685.0 to 828.2) | +33.8% (+27.0 to +43.1) | +115.7% (+98.7 to +132.9) |
| Moving average, negative binomial | days with nothing to sell left out | 0.95 | 90.2% | 694.3 (630.4 to 769.9) | +23.8% (+17.3 to +33.0) | +46.2% (+37.3 to +56.9) |
| Moving average, negative binomial | sales as demand, at least one unit | 0.95 | 94.0% | 598.7 (555.8 to 646.1) | +6.7% (+4.8 to +8.8) | +33.5% (+28.5 to +38.6) |
| Moving average, negative binomial | sold-out days imputed | 0.90 | 87.2% | 684.4 (621.6 to 761.9) | +22.0% (+15.2 to +31.4) | +34.2% (+25.9 to +44.9) |
| Moving average, negative binomial | sold-out days imputed, with their spread | 0.90 | 87.4% | 686.9 (623.8 to 764.0) | +22.5% (+15.7 to +31.8) | +34.8% (+26.5 to +45.5) |
| Moving average, negative binomial | sold-out days imputed, at least one unit | 0.90 | 91.9% | 585.6 (544.8 to 632.4) | +4.4% (+2.8 to +6.8) | +8.0% (+5.9 to +10.8) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.90 | 92.1% | 589.1 (547.8 to 636.1) | +5.0% (+3.3 to +7.5) | +8.7% (+6.6 to +11.6) |
| Moving average, negative binomial | shown demand, at least one unit | 0.85 | 90.0% | 562.5 (526.0 to 603.9) | +0.3% (-0.7 to +1.3) | +0.9% (+0.7 to +1.2) |
| LightGBM, negative binomial | shown demand | 0.85 | 92.3% | 501.6 (472.2 to 533.7) | - | - |
| LightGBM, negative binomial | sales as demand | 0.90 | 90.9% | 526.5 (495.0 to 560.3) | +5.0% (+3.0 to +7.0) | +19.7% (+16.6 to +23.5) |
| LightGBM, negative binomial | sales as demand, at least one unit | 0.90 | 91.4% | 516.8 (485.8 to 549.9) | +3.0% (+1.4 to +4.6) | +18.2% (+15.2 to +21.8) |
| LightGBM, negative binomial | shown demand, at least one unit | 0.85 | 92.3% | 503.0 (473.7 to 535.1) | +0.3% (+0.2 to +0.4) | +1.8% (+1.6 to +2.1) |

### Stock for the same fill rate

Each run read where its own sweep reaches the fill rate. A dash: the sweep does not contain it, in the data or in enough replicates.

| Method | Arm | Level for 90% | Holding cost at 90%, or against oracle | Level for 95% | Holding cost at 95%, or against oracle |
|---|---|---|---|---|---|
| TSB, negative binomial | shown demand | 0.832 | 319.5 | 0.916 | 455.2 |
| TSB, negative binomial | sales as demand | 0.937 | +28.6% (+19.5 to +43.8) | 0.980 | +38.3% (+27.4 to +58.5) |
| TSB, negative binomial | days sold out left out | 0.969 | +48.1% (+35.7 to +72.4) | - | - |
| TSB, negative binomial | days with nothing to sell left out | 0.935 | +29.7% (+19.6 to +45.8) | 0.981 | +41.9% (+29.8 to +60.8) |
| TSB, negative binomial | sales as demand, at least one unit | 0.903 | +6.0% (+3.4 to +9.9) | 0.947 | +3.4% (+0.7 to +7.1) |
| TSB, negative binomial | sold-out days imputed | 0.911 | +26.2% (+15.1 to +45.4) | 0.979 | +44.3% (+31.2 to +64.3) |
| TSB, negative binomial | sold-out days imputed, with their spread | 0.908 | +26.0% (+15.5 to +45.9) | 0.979 | +45.0% (+31.6 to +64.8) |
| TSB, negative binomial | sold-out days imputed, at least one unit | 0.844 | +3.5% (+2.0 to +5.8) | 0.926 | +4.4% (+2.0 to +8.0) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.837 | +4.1% (+2.5 to +6.2) | 0.923 | +4.5% (+2.0 to +8.2) |
| TSB, negative binomial | shown demand, at least one unit | 0.832 | +0.8% (+0.5 to +1.1) | 0.916 | +0.4% (+0.2 to +0.6) |
| Moving average, negative binomial | shown demand | 0.851 | 326.7 | 0.928 | 477.0 |
| Moving average, negative binomial | sales as demand | 0.948 | +29.6% (+22.2 to +50.7) | - | - |
| Moving average, negative binomial | days sold out left out | 0.978 | +58.9% (+43.0 to +86.7) | - | - |
| Moving average, negative binomial | days with nothing to sell left out | 0.948 | +32.7% (+25.1 to +54.0) | - | - |
| Moving average, negative binomial | sales as demand, at least one unit | 0.922 | +14.4% (+10.6 to +18.0) | 0.959 | +6.8% (+2.8 to +11.4) |
| Moving average, negative binomial | sold-out days imputed | 0.933 | +35.7% (+23.9 to +53.0) | - | - |
| Moving average, negative binomial | sold-out days imputed, with their spread | 0.932 | +36.5% (+24.4 to +53.5) | - | - |
| Moving average, negative binomial | sold-out days imputed, at least one unit | 0.874 | +8.9% (+6.0 to +11.7) | 0.943 | +6.5% (+4.1 to +10.4) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.869 | +9.5% (+6.5 to +12.6) | 0.942 | +7.5% (+4.9 to +11.5) |
| Moving average, negative binomial | shown demand, at least one unit | 0.850 | +0.5% (+0.3 to +0.9) | 0.928 | +0.4% (+0.2 to +0.6) |
| LightGBM, negative binomial | shown demand | 0.807 | 279.4 | 0.903 | 393.4 |
| LightGBM, negative binomial | sales as demand | 0.892 | +7.1% (+4.0 to +10.2) | 0.941 | +5.9% (+1.7 to +9.3) |
| LightGBM, negative binomial | sales as demand, at least one unit | 0.887 | +6.0% (+3.2 to +8.7) | 0.940 | +5.3% (+1.3 to +8.7) |
| LightGBM, negative binomial | shown demand, at least one unit | 0.807 | +0.6% (+0.4 to +0.9) | 0.903 | +0.2% (+0.1 to +0.3) |

### What a correction wins back

Each run at its cheapest level. `Won back` is the share of the naive arm's loss against the oracle that the arm recovers: 100% is the oracle, 0% the naive arm, and a negative share is worse than doing nothing.
A level of at least one unit changes the run with the demand shown as well. The last column sets an arm with that floor against the oracle with it: what censoring still costs once the floor is the rule for both.
`Against the floor alone` sets an arm that imputes and keeps the floor against the arm with the floor only: what the estimate adds once no item is at zero.

| Method | Arm | Cost against naive | Cost against oracle | Won back | Cost against oracle with the floor | Against the floor alone |
|---|---|---|---|---|---|---|
| TSB, negative binomial | days sold out left out | +9.6% (+7.3 to +12.4) | +32.7% (+24.9 to +42.8) | -55% (-90% to -34%) | - | - |
| TSB, negative binomial | days with nothing to sell left out | -0.0% (-0.6 to +0.6) | +21.0% (+13.9 to +30.7) | 0% (-4% to 4%) | - | - |
| TSB, negative binomial | sales as demand, at least one unit | -14.4% (-20.5 to -9.2) | +3.7% (+2.5 to +5.1) | 83% (73% to 89%) | +3.3% (+2.1 to +4.7) | - |
| TSB, negative binomial | sold-out days imputed | -0.3% (-1.2 to +0.8) | +20.7% (+13.5 to +30.5) | 2% (-5% to 8%) | - | - |
| TSB, negative binomial | sold-out days imputed, with their spread | -0.1% (-1.0 to +0.8) | +20.9% (+13.8 to +30.6) | 1% (-5% to 6%) | - | - |
| TSB, negative binomial | sold-out days imputed, at least one unit | -15.1% (-21.2 to -10.1) | +2.7% (+1.7 to +4.0) | 87% (80% to 92%) | +2.3% (+1.4 to +3.6) | -0.9% (-1.7 to -0.1) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | -15.2% (-21.3 to -10.1) | +2.6% (+1.6 to +3.9) | 87% (80% to 93%) | +2.3% (+1.3 to +3.5) | -1.0% (-1.8 to -0.1) |
| TSB, negative binomial | shown demand, at least one unit | -17.1% (-23.3 to -11.9) | +0.4% (+0.2 to +0.6) | 98% (97% to 99%) | - | - |
| Moving average, negative binomial | days sold out left out | +9.9% (+8.3 to +11.6) | +33.8% (+27.0 to +43.1) | -55% (-82% to -37%) | - | - |
| Moving average, negative binomial | days with nothing to sell left out | +1.6% (+1.1 to +2.4) | +23.8% (+17.3 to +33.0) | -9% (-15% to -5%) | - | - |
| Moving average, negative binomial | sales as demand, at least one unit | -12.4% (-17.6 to -8.0) | +6.7% (+4.8 to +8.8) | 69% (58% to 78%) | +6.4% (+3.9 to +9.0) | - |
| Moving average, negative binomial | sold-out days imputed | +0.2% (-1.4 to +2.0) | +22.0% (+15.2 to +31.4) | -1% (-12% to 9%) | - | - |
| Moving average, negative binomial | sold-out days imputed, with their spread | +0.5% (-1.1 to +2.5) | +22.5% (+15.7 to +31.8) | -3% (-15% to 7%) | - | - |
| Moving average, negative binomial | sold-out days imputed, at least one unit | -14.3% (-19.0 to -10.3) | +4.4% (+2.8 to +6.8) | 80% (73% to 85%) | +4.1% (+2.1 to +6.6) | -2.2% (-3.5 to -0.8) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | -13.8% (-18.5 to -9.8) | +5.0% (+3.3 to +7.5) | 77% (70% to 83%) | +4.7% (+2.6 to +7.4) | -1.6% (-3.0 to -0.1) |
| Moving average, negative binomial | shown demand, at least one unit | -17.7% (-23.4 to -12.9) | +0.3% (-0.7 to +1.3) | 99% (93% to 104%) | - | - |
| LightGBM, negative binomial | sales as demand, at least one unit | -1.8% (-3.1 to -0.9) | +3.0% (+1.4 to +4.6) | 39% (20% to 62%) | +2.7% (+1.2 to +4.3) | - |
| LightGBM, negative binomial | shown demand, at least one unit | -4.5% (-6.3 to -2.7) | +0.3% (+0.2 to +0.4) | 94% (90% to 97%) | - | - |

### Over the weeks of the period

The fill rate at the 0.85 level against the oracle, in points, by stretch of the period. A gap that widens is a spiral: low stock censors sales, and censored sales lower the stock. Intervals here are from items alone.

| Method | Arm | Weeks 1 to 11 | Weeks 12 to 22 | Weeks 23 to 33 | Weeks 34 to 44 |
|---|---|---|---|---|---|
| TSB, negative binomial | sales as demand | -6.8 (-8.3 to -5.6) | -12.1 (-13.9 to -10.6) | -14.0 (-16.4 to -12.2) | -15.7 (-17.9 to -13.9) |
| TSB, negative binomial | days sold out left out | -12.6 (-14.5 to -11.0) | -27.5 (-30.5 to -24.6) | -35.9 (-39.1 to -32.8) | -43.2 (-46.6 to -40.2) |
| TSB, negative binomial | days with nothing to sell left out | -6.0 (-7.4 to -4.9) | -10.0 (-11.9 to -8.6) | -11.9 (-14.3 to -10.1) | -13.7 (-15.9 to -11.8) |
| TSB, negative binomial | sales as demand, at least one unit | -5.1 (-5.9 to -4.5) | -8.9 (-9.8 to -8.2) | -9.8 (-10.7 to -9.0) | -10.6 (-11.2 to -10.0) |
| TSB, negative binomial | sold-out days imputed | -2.8 (-4.3 to -1.8) | -4.3 (-6.3 to -2.8) | -5.8 (-8.3 to -3.9) | -7.0 (-9.3 to -5.1) |
| TSB, negative binomial | sold-out days imputed, with their spread | -2.7 (-4.1 to -1.6) | -3.8 (-5.8 to -2.3) | -5.3 (-7.8 to -3.4) | -6.6 (-8.8 to -4.6) |
| TSB, negative binomial | sold-out days imputed, at least one unit | -0.7 (-1.0 to -0.4) | -0.6 (-1.1 to -0.3) | -0.7 (-1.3 to -0.3) | -0.8 (-1.2 to -0.5) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | -0.5 (-0.9 to -0.2) | -0.1 (-0.6 to +0.2) | -0.2 (-0.8 to +0.1) | -0.3 (-0.7 to -0.0) |
| TSB, negative binomial | shown demand, at least one unit | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |
| Moving average, negative binomial | sales as demand | -8.1 (-9.7 to -6.8) | -15.4 (-17.7 to -13.3) | -16.5 (-18.8 to -14.5) | -19.1 (-21.4 to -17.2) |
| Moving average, negative binomial | days sold out left out | -14.2 (-16.1 to -12.5) | -33.2 (-36.5 to -29.9) | -43.1 (-46.8 to -39.4) | -50.9 (-54.4 to -47.4) |
| Moving average, negative binomial | days with nothing to sell left out | -7.5 (-9.0 to -6.1) | -13.0 (-15.1 to -11.1) | -14.2 (-16.6 to -12.2) | -17.0 (-19.3 to -15.0) |
| Moving average, negative binomial | sales as demand, at least one unit | -7.4 (-8.8 to -6.1) | -12.8 (-14.5 to -11.3) | -13.2 (-14.9 to -11.8) | -14.5 (-15.8 to -13.5) |
| Moving average, negative binomial | sold-out days imputed | -3.7 (-5.1 to -2.6) | -5.9 (-8.1 to -4.1) | -7.3 (-9.8 to -5.4) | -9.4 (-11.9 to -7.4) |
| Moving average, negative binomial | sold-out days imputed, with their spread | -3.5 (-4.9 to -2.4) | -5.5 (-7.6 to -3.7) | -6.8 (-9.3 to -4.9) | -9.0 (-11.4 to -6.9) |
| Moving average, negative binomial | sold-out days imputed, at least one unit | -1.9 (-2.6 to -1.3) | -1.1 (-1.6 to -0.7) | -2.0 (-3.2 to -1.2) | -1.6 (-2.1 to -1.1) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | -1.7 (-2.5 to -1.1) | -0.7 (-1.2 to -0.3) | -1.6 (-2.8 to -0.7) | -1.1 (-1.6 to -0.6) |
| Moving average, negative binomial | shown demand, at least one unit | +0.1 (+0.0 to +0.1) | +0.0 (+0.0 to +0.1) | +0.0 (+0.0 to +0.1) | +0.0 (+0.0 to +0.1) |
| LightGBM, negative binomial | sales as demand | -4.3 (-5.2 to -3.6) | -7.4 (-8.4 to -6.6) | -7.6 (-8.3 to -7.1) | -8.7 (-9.3 to -8.2) |
| LightGBM, negative binomial | sales as demand, at least one unit | -3.2 (-3.8 to -2.7) | -6.4 (-7.1 to -5.8) | -7.1 (-7.6 to -6.6) | -8.4 (-8.9 to -7.9) |
| LightGBM, negative binomial | shown demand, at least one unit | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |

### Does the ranking of the methods hold

Each method against TSB, negative binomial under the same arm. Below zero the method is better. A difference whose interval includes zero does not rank the two.

| Method | Arm | Cost at the chosen level | Pinball loss | Stock for a 90% fill rate | Stock for a 95% fill rate |
|---|---|---|---|---|---|
| Moving average, negative binomial | shown demand | +3.1% (+1.6 to +4.5) | +6.9% (+5.4 to +8.5) | +2.3% (+0.8 to +4.5) | +4.8% (+3.0 to +6.7) |
| Moving average, negative binomial | sales as demand | +3.7% (+1.8 to +5.6) | +15.4% (+13.0 to +17.8) | +3.1% (+1.4 to +9.1) | - |
| Moving average, negative binomial | days sold out left out | +3.9% (+1.8 to +6.1) | +12.1% (+9.6 to +14.8) | +9.7% (+5.6 to +13.4) | - |
| Moving average, negative binomial | days with nothing to sell left out | +5.4% (+3.6 to +7.3) | +15.8% (+13.2 to +18.4) | +4.6% (+2.9 to +10.1) | - |
| Moving average, negative binomial | sales as demand, at least one unit | +6.1% (+3.7 to +8.6) | +16.3% (+13.4 to +19.2) | +10.3% (+6.9 to +13.3) | +8.2% (+4.1 to +11.6) |
| Moving average, negative binomial | sold-out days imputed | +4.2% (+2.8 to +5.8) | +12.8% (+10.3 to +15.4) | +10.0% (+5.2 to +14.3) | - |
| Moving average, negative binomial | sold-out days imputed, with their spread | +4.4% (+2.8 to +6.1) | +12.8% (+10.3 to +15.4) | +10.8% (+5.6 to +14.6) | - |
| Moving average, negative binomial | sold-out days imputed, at least one unit | +4.8% (+2.8 to +7.2) | +10.0% (+8.0 to +12.3) | +7.5% (+5.1 to +10.0) | +7.0% (+4.8 to +9.7) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | +5.5% (+3.4 to +8.0) | +10.2% (+8.1 to +12.4) | +7.6% (+5.1 to +10.3) | +7.8% (+5.5 to +10.7) |
| Moving average, negative binomial | shown demand, at least one unit | +3.0% (+2.0 to +4.0) | +6.5% (+5.0 to +8.2) | +2.0% (+0.7 to +4.3) | +4.8% (+3.1 to +6.6) |
| LightGBM, negative binomial | shown demand | -7.8% (-9.5 to -6.1) | -13.6% (-15.3 to -12.0) | -12.6% (-14.9 to -10.0) | -13.6% (-16.0 to -10.5) |
| LightGBM, negative binomial | sales as demand | -20.1% (-26.3 to -14.8) | -27.6% (-31.6 to -23.7) | -27.1% (-34.6 to -21.4) | -33.8% (-42.2 to -28.1) |
| LightGBM, negative binomial | sales as demand, at least one unit | -8.4% (-10.3 to -6.6) | -16.7% (-18.7 to -14.6) | -12.6% (-15.8 to -9.9) | -12.0% (-14.4 to -10.1) |
| LightGBM, negative binomial | shown demand, at least one unit | -7.9% (-9.6 to -6.2) | -13.1% (-14.8 to -11.5) | -12.7% (-15.1 to -10.2) | -13.7% (-16.1 to -10.6) |

### In one paragraph

- TSB, negative binomial: taking sales as demand costs +21.1% (+13.9 to +30.9) against the oracle, each at its cheapest level (clear of zero).
  The largest share of that loss is won back by the arm "sold-out days imputed, with their spread, at least one unit": 87% (80% to 93%).
- Moving average, negative binomial: taking sales as demand costs +21.8% (+15.2 to +30.8) against the oracle, each at its cheapest level (clear of zero).
  The largest share of that loss is won back by the arm "sold-out days imputed, at least one unit": 80% (73% to 85%).
- LightGBM, negative binomial: taking sales as demand costs +5.0% (+3.0 to +7.0) against the oracle, each at its cheapest level (clear of zero).
  The largest share of that loss is won back by the arm "sales as demand, at least one unit": 39% (20% to 62%).

## Test period

2016-02-29 to 2016-05-22, 84 days, of which the first 2 are left out of cost and service. Lead time 2 days, review every 1. Costs are per day of the period. Intervals are 95%, from 2,000 replicates of items and 7-day blocks; every difference is paired.

### What censoring does at each service level

Each arm against the oracle of the same method at the same nominal level. A lower fill rate with less stock is the trace of forecasts pulled down by censored sales.

TSB, negative binomial, sales as demand:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 64.3% | -16.7 (-21.0 to -12.2) | -42.7% (-50.6 to -33.7) | +54.1% (+39.4 to +69.0) | 31.6% | 49.5% |
| 0.75 | 84.2% | 70.2% | -14.0 (-17.9 to -10.1) | -36.3% (-43.7 to -28.3) | +47.9% (+34.3 to +61.6) | 27.2% | 42.2% |
| 0.80 | 87.4% | 75.8% | -11.6 (-14.9 to -8.2) | -30.5% (-37.1 to -23.3) | +39.7% (+27.7 to +51.5) | 22.2% | 34.7% |
| 0.85 | 90.5% | 81.0% | -9.5 (-12.5 to -6.6) | -25.0% (-30.8 to -18.7) | +31.7% (+21.5 to +42.1) | 17.5% | 28.0% |
| 0.90 | 93.5% | 85.8% | -7.8 (-10.3 to -5.3) | -19.9% (-24.9 to -14.6) | +23.3% (+15.3 to +31.8) | 12.4% | 20.7% |
| 0.95 | 96.4% | 90.2% | -6.2 (-8.4 to -4.1) | -15.2% (-19.0 to -11.0) | +13.8% (+8.4 to +19.7) | 7.7% | 14.2% |
| 0.97 | 97.5% | 91.7% | -5.8 (-7.9 to -3.8) | -13.5% (-17.1 to -9.8) | +10.2% (+5.7 to +15.0) | 5.8% | 11.7% |
| 0.98 | 98.1% | 92.5% | -5.6 (-7.6 to -3.6) | -12.9% (-16.3 to -9.3) | +7.6% (+4.0 to +11.5) | 4.7% | 10.2% |
| 0.99 | 98.7% | 93.4% | -5.3 (-7.2 to -3.4) | -13.8% (-17.5 to -9.9) | +2.7% (+0.1 to +5.6) | 3.7% | 8.8% |

TSB, negative binomial, days sold out left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 57.7% | -23.2 (-29.4 to -16.8) | -55.5% (-65.4 to -44.3) | +80.8% (+57.4 to +104.4) | 31.6% | 63.2% |
| 0.75 | 84.2% | 63.3% | -20.9 (-26.7 to -14.9) | -50.7% (-60.4 to -40.0) | +76.9% (+53.9 to +99.9) | 27.2% | 56.2% |
| 0.80 | 87.4% | 69.3% | -18.1 (-23.5 to -12.7) | -45.1% (-54.4 to -34.8) | +68.5% (+46.8 to +90.8) | 22.2% | 47.7% |
| 0.85 | 90.5% | 75.6% | -14.9 (-19.6 to -10.3) | -38.3% (-46.8 to -29.2) | +54.1% (+36.9 to +71.9) | 17.5% | 38.0% |
| 0.90 | 93.5% | 81.7% | -11.8 (-15.7 to -8.0) | -31.0% (-38.4 to -23.2) | +37.3% (+24.8 to +50.6) | 12.4% | 27.5% |
| 0.95 | 96.4% | 87.6% | -8.8 (-11.9 to -5.9) | -23.0% (-28.8 to -16.9) | +19.1% (+11.8 to +27.2) | 7.7% | 17.8% |
| 0.97 | 97.5% | 89.9% | -7.6 (-10.3 to -5.1) | -19.4% (-24.4 to -14.2) | +12.2% (+6.5 to +18.6) | 5.8% | 14.1% |
| 0.98 | 98.1% | 90.9% | -7.2 (-9.8 to -4.7) | -18.0% (-22.6 to -13.2) | +9.0% (+4.4 to +14.1) | 4.7% | 12.4% |
| 0.99 | 98.7% | 92.1% | -6.6 (-8.9 to -4.3) | -17.6% (-21.8 to -12.9) | +3.2% (-0.0 to +6.8) | 3.7% | 10.3% |

TSB, negative binomial, days with nothing to sell left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 67.5% | -13.5 (-17.0 to -9.8) | -34.1% (-40.4 to -27.0) | +42.3% (+30.5 to +54.3) | 31.6% | 44.4% |
| 0.75 | 84.2% | 72.3% | -11.9 (-15.4 to -8.5) | -30.0% (-36.2 to -23.3) | +40.1% (+28.6 to +52.0) | 27.2% | 38.8% |
| 0.80 | 87.4% | 77.1% | -10.2 (-13.1 to -7.2) | -25.9% (-31.6 to -19.8) | +34.8% (+24.3 to +45.5) | 22.2% | 32.4% |
| 0.85 | 90.5% | 81.8% | -8.7 (-11.3 to -6.0) | -22.0% (-27.2 to -16.3) | +29.3% (+19.9 to +39.2) | 17.5% | 26.7% |
| 0.90 | 93.5% | 86.1% | -7.4 (-9.8 to -5.1) | -18.2% (-22.7 to -13.4) | +23.0% (+15.3 to +31.4) | 12.4% | 20.3% |
| 0.95 | 96.4% | 90.2% | -6.2 (-8.3 to -4.1) | -14.5% (-18.1 to -10.4) | +14.3% (+8.8 to +20.1) | 7.7% | 14.2% |
| 0.97 | 97.5% | 91.6% | -5.9 (-7.9 to -3.9) | -13.3% (-16.6 to -9.6) | +10.7% (+6.2 to +15.6) | 5.8% | 11.8% |
| 0.98 | 98.1% | 92.4% | -5.6 (-7.7 to -3.7) | -12.8% (-16.0 to -9.3) | +8.0% (+4.4 to +12.0) | 4.7% | 10.4% |
| 0.99 | 98.7% | 93.3% | -5.4 (-7.3 to -3.5) | -13.9% (-17.5 to -10.1) | +2.9% (+0.4 to +5.9) | 3.7% | 9.0% |

TSB, negative binomial, sales as demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 67.0% | -13.9 (-17.4 to -10.3) | -38.8% (-46.7 to -29.7) | +43.7% (+32.2 to +54.9) | 31.6% | 40.5% |
| 0.75 | 84.2% | 73.3% | -11.0 (-13.8 to -8.0) | -32.8% (-40.0 to -24.7) | +35.2% (+25.8 to +44.2) | 27.2% | 33.4% |
| 0.80 | 87.4% | 79.1% | -8.3 (-10.6 to -6.0) | -27.3% (-33.6 to -20.2) | +25.8% (+18.7 to +32.9) | 22.2% | 26.4% |
| 0.85 | 90.5% | 84.7% | -5.8 (-7.5 to -4.2) | -21.7% (-27.1 to -15.9) | +15.5% (+11.0 to +20.3) | 17.5% | 19.6% |
| 0.90 | 93.5% | 90.2% | -3.3 (-4.3 to -2.4) | -16.0% (-19.9 to -11.7) | +4.5% (+2.2 to +7.0) | 12.4% | 12.6% |
| 0.95 | 96.4% | 95.2% | -1.2 (-1.7 to -0.9) | -10.0% (-12.4 to -7.2) | -3.0% (-4.6 to -1.3) | 7.7% | 6.2% |
| 0.97 | 97.5% | 96.9% | -0.6 (-0.9 to -0.4) | -7.6% (-9.5 to -5.5) | -4.1% (-5.5 to -2.7) | 5.8% | 3.9% |
| 0.98 | 98.1% | 97.7% | -0.4 (-0.6 to -0.2) | -6.7% (-8.4 to -4.9) | -4.5% (-6.0 to -3.1) | 4.7% | 2.8% |
| 0.99 | 98.7% | 98.5% | -0.2 (-0.3 to -0.1) | -6.9% (-9.1 to -4.9) | -5.6% (-8.3 to -3.6) | 3.7% | 1.7% |

TSB, negative binomial, sold-out days imputed:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 75.6% | -5.3 (-7.6 to -3.2) | -5.4% (-8.4 to -2.6) | +19.4% (+12.0 to +27.3) | 31.6% | 37.2% |
| 0.75 | 84.2% | 78.6% | -5.6 (-8.0 to -3.4) | -5.4% (-8.5 to -2.7) | +22.2% (+14.2 to +31.0) | 27.2% | 32.9% |
| 0.80 | 87.4% | 81.8% | -5.6 (-7.9 to -3.5) | -6.4% (-9.2 to -3.6) | +22.5% (+14.6 to +31.1) | 22.2% | 28.0% |
| 0.85 | 90.5% | 84.8% | -5.7 (-7.9 to -3.6) | -7.0% (-9.7 to -4.3) | +23.1% (+15.3 to +31.7) | 17.5% | 23.6% |
| 0.90 | 93.5% | 87.8% | -5.7 (-7.9 to -3.8) | -7.9% (-10.8 to -5.2) | +22.2% (+14.8 to +30.5) | 12.4% | 18.6% |
| 0.95 | 96.4% | 90.8% | -5.6 (-7.7 to -3.7) | -9.2% (-12.1 to -6.3) | +16.4% (+10.7 to +22.5) | 7.7% | 13.6% |
| 0.97 | 97.5% | 91.9% | -5.6 (-7.7 to -3.7) | -9.7% (-12.6 to -6.8) | +12.8% (+8.1 to +17.8) | 5.8% | 11.5% |
| 0.98 | 98.1% | 92.6% | -5.5 (-7.5 to -3.6) | -10.2% (-13.2 to -7.2) | +9.9% (+6.1 to +14.1) | 4.7% | 10.2% |
| 0.99 | 98.7% | 93.4% | -5.3 (-7.3 to -3.5) | -12.3% (-15.9 to -8.8) | +4.2% (+1.6 to +7.3) | 3.7% | 8.9% |

TSB, negative binomial, sold-out days imputed, with their spread:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 75.9% | -5.1 (-7.3 to -3.0) | -3.9% (-6.5 to -1.5) | +18.8% (+11.7 to +26.6) | 31.6% | 37.0% |
| 0.75 | 84.2% | 78.9% | -5.3 (-7.6 to -3.3) | -4.0% (-6.7 to -1.7) | +21.5% (+13.7 to +30.1) | 27.2% | 32.6% |
| 0.80 | 87.4% | 82.0% | -5.4 (-7.6 to -3.3) | -5.0% (-7.6 to -2.6) | +22.1% (+14.4 to +30.7) | 22.2% | 27.7% |
| 0.85 | 90.5% | 85.0% | -5.5 (-7.6 to -3.5) | -5.8% (-8.3 to -3.4) | +22.8% (+15.0 to +31.5) | 17.5% | 23.4% |
| 0.90 | 93.5% | 87.9% | -5.6 (-7.7 to -3.7) | -6.9% (-9.6 to -4.4) | +22.3% (+14.9 to +30.6) | 12.4% | 18.5% |
| 0.95 | 96.4% | 90.8% | -5.6 (-7.7 to -3.7) | -8.6% (-11.4 to -5.8) | +16.7% (+10.9 to +22.9) | 7.7% | 13.6% |
| 0.97 | 97.5% | 92.0% | -5.6 (-7.7 to -3.6) | -9.4% (-12.2 to -6.5) | +13.1% (+8.3 to +18.1) | 5.8% | 11.5% |
| 0.98 | 98.1% | 92.6% | -5.5 (-7.5 to -3.6) | -9.9% (-12.8 to -6.9) | +10.1% (+6.3 to +14.3) | 4.7% | 10.2% |
| 0.99 | 98.7% | 93.4% | -5.3 (-7.3 to -3.5) | -12.1% (-15.6 to -8.6) | +4.4% (+1.7 to +7.5) | 3.7% | 8.9% |

TSB, negative binomial, sold-out days imputed, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 80.0% | -0.9 (-1.5 to -0.5) | +2.1% (+0.8 to +3.4) | +3.9% (+2.2 to +5.9) | 31.6% | 26.8% |
| 0.75 | 84.2% | 83.3% | -0.9 (-1.4 to -0.5) | +2.0% (+0.8 to +3.1) | +4.4% (+2.6 to +6.6) | 27.2% | 22.7% |
| 0.80 | 87.4% | 86.4% | -1.0 (-1.4 to -0.6) | +0.6% (-0.4 to +1.6) | +4.5% (+2.7 to +6.8) | 22.2% | 18.5% |
| 0.85 | 90.5% | 89.6% | -0.9 (-1.3 to -0.5) | +0.1% (-0.8 to +0.9) | +4.3% (+2.5 to +6.6) | 17.5% | 14.2% |
| 0.90 | 93.5% | 92.8% | -0.7 (-1.0 to -0.4) | -0.6% (-1.4 to +0.1) | +3.2% (+1.7 to +5.3) | 12.4% | 9.8% |
| 0.95 | 96.4% | 95.9% | -0.5 (-0.7 to -0.3) | -1.4% (-2.3 to -0.5) | +1.0% (-0.1 to +2.5) | 7.7% | 5.3% |
| 0.97 | 97.5% | 97.2% | -0.3 (-0.6 to -0.1) | -1.4% (-2.4 to -0.5) | +0.3% (-0.7 to +1.5) | 5.8% | 3.5% |
| 0.98 | 98.1% | 97.8% | -0.3 (-0.5 to -0.1) | -1.7% (-2.7 to -0.7) | -0.4% (-1.2 to +0.4) | 4.7% | 2.6% |
| 0.99 | 98.7% | 98.4% | -0.2 (-0.4 to -0.1) | -1.7% (-3.7 to +0.5) | -1.3% (-2.8 to +0.1) | 3.7% | 1.7% |

TSB, negative binomial, sold-out days imputed, with their spread, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 80.1% | -0.8 (-1.4 to -0.4) | +3.4% (+2.2 to +4.5) | +3.9% (+2.0 to +6.0) | 31.6% | 26.8% |
| 0.75 | 84.2% | 83.4% | -0.8 (-1.3 to -0.4) | +3.2% (+2.2 to +4.1) | +4.2% (+2.2 to +6.6) | 27.2% | 22.6% |
| 0.80 | 87.4% | 86.5% | -0.8 (-1.3 to -0.4) | +2.0% (+1.2 to +2.9) | +4.6% (+2.6 to +7.0) | 22.2% | 18.3% |
| 0.85 | 90.5% | 89.8% | -0.8 (-1.2 to -0.4) | +1.5% (+0.6 to +2.4) | +4.5% (+2.6 to +6.9) | 17.5% | 14.0% |
| 0.90 | 93.5% | 92.9% | -0.6 (-1.0 to -0.3) | +0.6% (-0.2 to +1.4) | +3.6% (+2.0 to +5.8) | 12.4% | 9.6% |
| 0.95 | 96.4% | 96.0% | -0.4 (-0.7 to -0.2) | -0.5% (-1.4 to +0.4) | +1.6% (+0.5 to +3.1) | 7.7% | 5.3% |
| 0.97 | 97.5% | 97.2% | -0.3 (-0.6 to -0.1) | -0.6% (-1.6 to +0.5) | +0.8% (-0.2 to +2.0) | 5.8% | 3.5% |
| 0.98 | 98.1% | 97.8% | -0.3 (-0.5 to -0.1) | -0.9% (-2.1 to +0.4) | +0.0% (-0.8 to +0.9) | 4.7% | 2.6% |
| 0.99 | 98.7% | 98.4% | -0.2 (-0.4 to -0.1) | -1.3% (-3.3 to +0.7) | -0.9% (-2.5 to +0.5) | 3.7% | 1.7% |

TSB, negative binomial, shown demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 81.0% | 81.1% | +0.1 (+0.1 to +0.2) | +1.8% (+1.1 to +2.7) | -0.1% (-0.3 to +0.0) | 31.6% | 26.4% |
| 0.75 | 84.2% | 84.3% | +0.1 (+0.1 to +0.2) | +1.5% (+0.9 to +2.2) | -0.0% (-0.2 to +0.1) | 27.2% | 22.2% |
| 0.80 | 87.4% | 87.5% | +0.1 (+0.1 to +0.1) | +1.1% (+0.6 to +1.6) | -0.0% (-0.2 to +0.1) | 22.2% | 17.9% |
| 0.85 | 90.5% | 90.6% | +0.1 (+0.1 to +0.1) | +0.8% (+0.5 to +1.3) | +0.0% (-0.1 to +0.2) | 17.5% | 13.6% |
| 0.90 | 93.5% | 93.6% | +0.1 (+0.0 to +0.1) | +0.5% (+0.3 to +0.9) | +0.0% (-0.1 to +0.2) | 12.4% | 9.2% |
| 0.95 | 96.4% | 96.5% | +0.1 (+0.0 to +0.1) | +0.3% (+0.2 to +0.6) | +0.0% (-0.1 to +0.1) | 7.7% | 4.9% |
| 0.97 | 97.5% | 97.6% | +0.1 (+0.0 to +0.1) | +0.3% (+0.1 to +0.4) | +0.0% (-0.1 to +0.1) | 5.8% | 3.2% |
| 0.98 | 98.1% | 98.1% | +0.1 (+0.0 to +0.1) | +0.2% (+0.1 to +0.3) | +0.0% (-0.1 to +0.1) | 4.7% | 2.4% |
| 0.99 | 98.7% | 98.7% | +0.1 (+0.0 to +0.1) | +0.2% (+0.1 to +0.3) | +0.0% (-0.1 to +0.1) | 3.7% | 1.5% |

Moving average, negative binomial, sales as demand:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 63.0% | -16.5 (-21.5 to -11.5) | -40.9% (-51.0 to -30.1) | +54.5% (+37.5 to +72.1) | 34.7% | 53.9% |
| 0.75 | 82.8% | 68.6% | -14.2 (-18.7 to -9.7) | -35.9% (-45.0 to -26.1) | +49.6% (+33.5 to +66.1) | 29.8% | 46.6% |
| 0.80 | 86.1% | 74.1% | -12.1 (-16.0 to -8.1) | -30.7% (-39.1 to -22.0) | +43.6% (+29.3 to +58.8) | 25.1% | 39.4% |
| 0.85 | 89.5% | 79.4% | -10.1 (-13.5 to -6.7) | -25.6% (-32.8 to -18.0) | +36.2% (+24.3 to +48.6) | 19.9% | 31.2% |
| 0.90 | 92.7% | 84.3% | -8.4 (-11.4 to -5.6) | -20.7% (-27.0 to -14.2) | +27.5% (+18.2 to +37.5) | 14.6% | 23.6% |
| 0.95 | 95.9% | 89.0% | -7.0 (-9.6 to -4.6) | -16.3% (-21.5 to -11.0) | +17.1% (+10.8 to +24.5) | 9.0% | 15.9% |
| 0.97 | 97.1% | 90.6% | -6.5 (-9.0 to -4.2) | -14.9% (-19.8 to -10.1) | +12.5% (+7.6 to +18.4) | 6.9% | 13.3% |
| 0.98 | 97.8% | 91.4% | -6.4 (-8.7 to -4.1) | -14.6% (-19.3 to -9.9) | +9.7% (+5.6 to +14.5) | 5.9% | 12.1% |
| 0.99 | 98.5% | 92.2% | -6.3 (-8.6 to -4.0) | -14.9% (-19.5 to -10.3) | +5.2% (+2.3 to +8.5) | 4.8% | 10.9% |

Moving average, negative binomial, days sold out left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 58.6% | -20.9 (-27.4 to -14.4) | -48.5% (-60.3 to -36.0) | +70.8% (+47.8 to +94.4) | 34.7% | 60.8% |
| 0.75 | 82.8% | 63.5% | -19.3 (-25.5 to -13.2) | -45.5% (-57.0 to -33.2) | +69.9% (+47.5 to +93.2) | 29.8% | 55.0% |
| 0.80 | 86.1% | 68.7% | -17.5 (-23.1 to -11.8) | -41.7% (-52.7 to -30.0) | +65.6% (+43.6 to +88.0) | 25.1% | 48.4% |
| 0.85 | 89.5% | 74.3% | -15.1 (-20.2 to -10.1) | -37.0% (-46.9 to -26.3) | +56.8% (+37.8 to +76.6) | 19.9% | 40.2% |
| 0.90 | 92.7% | 80.4% | -12.4 (-16.7 to -8.2) | -31.4% (-40.3 to -22.1) | +42.0% (+27.4 to +57.4) | 14.6% | 30.7% |
| 0.95 | 95.9% | 86.6% | -9.3 (-12.7 to -6.1) | -23.9% (-31.1 to -16.6) | +22.8% (+14.3 to +32.2) | 9.0% | 20.1% |
| 0.97 | 97.1% | 88.9% | -8.2 (-11.2 to -5.4) | -20.9% (-27.4 to -14.5) | +14.6% (+8.7 to +21.0) | 6.9% | 16.0% |
| 0.98 | 97.8% | 90.2% | -7.6 (-10.4 to -5.0) | -19.4% (-25.3 to -13.5) | +9.6% (+5.2 to +14.6) | 5.9% | 14.0% |
| 0.99 | 98.5% | 91.6% | -6.9 (-9.5 to -4.5) | -18.2% (-23.6 to -12.8) | +4.1% (+1.2 to +7.2) | 4.8% | 11.9% |

Moving average, negative binomial, days with nothing to sell left out:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 65.7% | -13.8 (-17.9 to -9.6) | -34.1% (-42.4 to -25.2) | +44.6% (+30.7 to +58.7) | 34.7% | 49.1% |
| 0.75 | 82.8% | 70.5% | -12.3 (-16.1 to -8.4) | -30.4% (-38.4 to -22.1) | +42.2% (+29.0 to +56.2) | 29.8% | 42.9% |
| 0.80 | 86.1% | 75.2% | -10.9 (-14.5 to -7.3) | -26.6% (-33.9 to -19.0) | +39.5% (+26.7 to +53.4) | 25.1% | 36.9% |
| 0.85 | 89.5% | 79.9% | -9.5 (-12.8 to -6.4) | -22.8% (-29.4 to -16.0) | +34.3% (+23.1 to +46.0) | 19.9% | 29.9% |
| 0.90 | 92.7% | 84.5% | -8.2 (-11.2 to -5.4) | -19.1% (-25.1 to -13.1) | +27.8% (+18.6 to +37.7) | 14.6% | 23.2% |
| 0.95 | 95.9% | 89.0% | -7.0 (-9.5 to -4.6) | -15.6% (-20.7 to -10.5) | +17.9% (+11.5 to +25.4) | 9.0% | 15.9% |
| 0.97 | 97.1% | 90.6% | -6.5 (-9.0 to -4.2) | -14.6% (-19.3 to -9.9) | +13.0% (+8.0 to +19.1) | 6.9% | 13.4% |
| 0.98 | 97.8% | 91.5% | -6.3 (-8.7 to -4.1) | -14.3% (-18.9 to -9.7) | +9.9% (+5.8 to +14.7) | 5.9% | 12.1% |
| 0.99 | 98.5% | 92.2% | -6.3 (-8.6 to -4.0) | -14.8% (-19.4 to -10.2) | +5.4% (+2.4 to +8.7) | 4.8% | 10.9% |

Moving average, negative binomial, sales as demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 64.5% | -15.0 (-19.5 to -10.3) | -37.3% (-47.5 to -26.3) | +48.0% (+32.5 to +63.6) | 34.7% | 44.2% |
| 0.75 | 82.8% | 70.2% | -12.6 (-16.5 to -8.6) | -33.0% (-42.3 to -23.0) | +42.5% (+28.8 to +56.8) | 29.8% | 37.9% |
| 0.80 | 86.1% | 75.8% | -10.3 (-13.7 to -6.9) | -28.4% (-36.9 to -19.5) | +35.4% (+24.1 to +47.4) | 25.1% | 31.3% |
| 0.85 | 89.5% | 81.4% | -8.1 (-10.8 to -5.5) | -23.6% (-30.8 to -16.1) | +26.5% (+18.0 to +35.4) | 19.9% | 24.1% |
| 0.90 | 92.7% | 87.2% | -5.5 (-7.4 to -3.8) | -18.4% (-24.1 to -12.4) | +14.3% (+9.3 to +20.1) | 14.6% | 16.4% |
| 0.95 | 95.9% | 93.2% | -2.7 (-3.8 to -1.8) | -11.3% (-14.7 to -7.9) | +2.8% (-0.6 to +6.8) | 9.0% | 8.4% |
| 0.97 | 97.1% | 95.5% | -1.6 (-2.4 to -1.0) | -8.4% (-11.0 to -5.9) | -0.7% (-3.2 to +2.1) | 6.9% | 5.2% |
| 0.98 | 97.8% | 96.7% | -1.1 (-1.7 to -0.6) | -6.8% (-9.0 to -4.7) | -2.1% (-4.2 to +0.4) | 5.9% | 3.7% |
| 0.99 | 98.5% | 97.9% | -0.6 (-1.0 to -0.3) | -5.2% (-7.0 to -3.4) | -3.0% (-5.0 to -1.0) | 4.8% | 2.3% |

Moving average, negative binomial, sold-out days imputed:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 74.1% | -5.4 (-7.9 to -3.1) | -5.4% (-8.9 to -2.1) | +21.0% (+12.6 to +30.6) | 34.7% | 40.6% |
| 0.75 | 82.8% | 76.9% | -5.9 (-8.4 to -3.5) | -6.6% (-10.3 to -3.2) | +23.6% (+14.4 to +34.0) | 29.8% | 36.1% |
| 0.80 | 86.1% | 79.9% | -6.2 (-8.9 to -3.8) | -7.3% (-11.0 to -3.8) | +26.2% (+16.2 to +37.4) | 25.1% | 31.7% |
| 0.85 | 89.5% | 83.2% | -6.2 (-8.8 to -3.9) | -8.0% (-11.7 to -4.6) | +25.7% (+16.6 to +35.4) | 19.9% | 26.2% |
| 0.90 | 92.7% | 86.4% | -6.3 (-8.9 to -4.0) | -8.9% (-12.8 to -5.3) | +25.6% (+16.8 to +34.9) | 14.6% | 21.1% |
| 0.95 | 95.9% | 89.7% | -6.2 (-8.6 to -4.0) | -10.2% (-14.2 to -6.5) | +19.4% (+12.6 to +27.1) | 9.0% | 15.2% |
| 0.97 | 97.1% | 91.0% | -6.1 (-8.5 to -3.9) | -11.0% (-15.0 to -7.3) | +14.8% (+9.4 to +21.0) | 6.9% | 13.0% |
| 0.98 | 97.8% | 91.7% | -6.1 (-8.5 to -3.9) | -11.7% (-15.9 to -7.8) | +11.5% (+7.1 to +16.7) | 5.9% | 11.9% |
| 0.99 | 98.5% | 92.3% | -6.2 (-8.5 to -4.0) | -13.2% (-17.5 to -9.0) | +6.5% (+3.4 to +9.9) | 4.8% | 10.8% |

Moving average, negative binomial, sold-out days imputed, with their spread:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 74.3% | -5.2 (-7.5 to -3.0) | -4.1% (-7.2 to -1.3) | +20.6% (+12.5 to +30.0) | 34.7% | 40.4% |
| 0.75 | 82.8% | 77.2% | -5.6 (-8.1 to -3.3) | -5.2% (-8.4 to -2.3) | +23.2% (+14.1 to +33.3) | 29.8% | 35.8% |
| 0.80 | 86.1% | 80.1% | -6.0 (-8.6 to -3.6) | -5.9% (-9.2 to -2.9) | +25.7% (+15.8 to +36.8) | 25.1% | 31.4% |
| 0.85 | 89.5% | 83.4% | -6.1 (-8.5 to -3.8) | -6.8% (-10.2 to -3.7) | +25.5% (+16.4 to +35.2) | 19.9% | 25.9% |
| 0.90 | 92.7% | 86.5% | -6.2 (-8.7 to -4.0) | -7.9% (-11.7 to -4.7) | +25.7% (+16.9 to +35.0) | 14.6% | 20.9% |
| 0.95 | 95.9% | 89.7% | -6.2 (-8.6 to -4.0) | -9.6% (-13.5 to -6.1) | +19.6% (+12.7 to +27.4) | 9.0% | 15.1% |
| 0.97 | 97.1% | 91.0% | -6.1 (-8.5 to -3.9) | -10.6% (-14.6 to -7.0) | +15.1% (+9.7 to +21.3) | 6.9% | 13.0% |
| 0.98 | 97.8% | 91.7% | -6.1 (-8.5 to -3.9) | -11.5% (-15.5 to -7.6) | +11.7% (+7.3 to +16.9) | 5.9% | 11.9% |
| 0.99 | 98.5% | 92.3% | -6.2 (-8.5 to -4.0) | -13.1% (-17.3 to -8.9) | +6.6% (+3.6 to +10.1) | 4.8% | 10.8% |

Moving average, negative binomial, sold-out days imputed, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 77.2% | -2.3 (-3.6 to -1.2) | +0.9% (-1.5 to +3.0) | +8.5% (+4.9 to +12.7) | 34.7% | 30.4% |
| 0.75 | 82.8% | 80.3% | -2.5 (-3.7 to -1.4) | -0.5% (-2.5 to +1.4) | +9.6% (+5.8 to +14.0) | 29.8% | 26.4% |
| 0.80 | 86.1% | 83.6% | -2.5 (-3.6 to -1.5) | -1.1% (-2.8 to +0.6) | +10.2% (+6.4 to +14.3) | 25.1% | 22.0% |
| 0.85 | 89.5% | 87.1% | -2.4 (-3.4 to -1.5) | -1.5% (-3.0 to -0.1) | +10.2% (+6.7 to +14.1) | 19.9% | 17.4% |
| 0.90 | 92.7% | 90.7% | -2.0 (-2.8 to -1.3) | -1.9% (-3.3 to -0.6) | +8.2% (+5.3 to +11.5) | 14.6% | 12.4% |
| 0.95 | 95.9% | 94.4% | -1.5 (-2.1 to -1.0) | -2.1% (-3.6 to -0.8) | +5.1% (+2.8 to +7.8) | 9.0% | 7.1% |
| 0.97 | 97.1% | 96.0% | -1.2 (-1.7 to -0.7) | -1.8% (-3.4 to -0.1) | +3.2% (+1.4 to +5.3) | 6.9% | 4.8% |
| 0.98 | 97.8% | 96.8% | -1.0 (-1.4 to -0.5) | -2.1% (-3.7 to -0.3) | +1.7% (+0.3 to +3.5) | 5.9% | 3.6% |
| 0.99 | 98.5% | 97.8% | -0.7 (-1.1 to -0.3) | -2.1% (-4.1 to -0.2) | +0.0% (-1.2 to +1.5) | 4.8% | 2.3% |

Moving average, negative binomial, sold-out days imputed, with their spread, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 77.1% | -2.4 (-3.7 to -1.2) | +1.6% (-0.6 to +3.6) | +8.9% (+5.1 to +13.3) | 34.7% | 30.4% |
| 0.75 | 82.8% | 80.3% | -2.5 (-3.8 to -1.4) | +0.4% (-1.5 to +2.2) | +10.0% (+6.0 to +14.6) | 29.8% | 26.3% |
| 0.80 | 86.1% | 83.7% | -2.4 (-3.6 to -1.4) | +0.1% (-1.6 to +1.6) | +10.3% (+6.4 to +14.7) | 25.1% | 21.8% |
| 0.85 | 89.5% | 87.1% | -2.3 (-3.4 to -1.5) | -0.4% (-2.1 to +0.9) | +10.4% (+6.8 to +14.4) | 19.9% | 17.3% |
| 0.90 | 92.7% | 90.7% | -2.0 (-2.8 to -1.2) | -0.8% (-2.3 to +0.5) | +8.8% (+5.7 to +12.2) | 14.6% | 12.3% |
| 0.95 | 95.9% | 94.4% | -1.5 (-2.2 to -1.0) | -1.1% (-2.7 to +0.6) | +5.9% (+3.6 to +8.8) | 9.0% | 7.1% |
| 0.97 | 97.1% | 95.9% | -1.2 (-1.8 to -0.7) | -0.8% (-2.7 to +1.2) | +4.0% (+2.2 to +6.3) | 6.9% | 4.8% |
| 0.98 | 97.8% | 96.8% | -1.0 (-1.5 to -0.6) | -0.9% (-2.8 to +1.3) | +2.6% (+1.1 to +4.5) | 5.9% | 3.6% |
| 0.99 | 98.5% | 97.7% | -0.7 (-1.2 to -0.4) | -0.7% (-3.3 to +2.2) | +1.0% (-0.4 to +2.7) | 4.8% | 2.3% |

Moving average, negative binomial, shown demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 79.5% | 79.8% | +0.3 (+0.2 to +0.4) | +2.2% (+1.4 to +3.0) | -0.8% (-1.1 to -0.5) | 34.7% | 29.0% |
| 0.75 | 82.8% | 83.0% | +0.2 (+0.2 to +0.3) | +1.7% (+1.0 to +2.4) | -0.5% (-0.8 to -0.3) | 29.8% | 24.7% |
| 0.80 | 86.1% | 86.3% | +0.2 (+0.1 to +0.2) | +1.3% (+0.8 to +1.8) | -0.4% (-0.6 to -0.2) | 25.1% | 20.4% |
| 0.85 | 89.5% | 89.6% | +0.1 (+0.1 to +0.2) | +0.9% (+0.5 to +1.3) | -0.1% (-0.3 to +0.0) | 19.9% | 15.8% |
| 0.90 | 92.7% | 92.8% | +0.1 (+0.1 to +0.1) | +0.6% (+0.4 to +1.0) | -0.0% (-0.1 to +0.1) | 14.6% | 11.0% |
| 0.95 | 95.9% | 96.0% | +0.1 (+0.0 to +0.1) | +0.4% (+0.2 to +0.6) | +0.1% (-0.0 to +0.2) | 9.0% | 6.0% |
| 0.97 | 97.1% | 97.2% | +0.1 (+0.0 to +0.1) | +0.3% (+0.2 to +0.5) | +0.1% (-0.0 to +0.2) | 6.9% | 3.9% |
| 0.98 | 97.8% | 97.8% | +0.1 (+0.0 to +0.1) | +0.3% (+0.1 to +0.4) | +0.1% (-0.0 to +0.2) | 5.9% | 2.9% |
| 0.99 | 98.5% | 98.5% | +0.1 (+0.0 to +0.1) | +0.2% (+0.1 to +0.4) | +0.1% (-0.0 to +0.2) | 4.8% | 1.8% |

LightGBM, negative binomial, sales as demand:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 84.3% | 74.7% | -9.6 (-11.9 to -7.3) | -26.5% (-30.7 to -21.7) | +37.2% (+28.2 to +46.2) | 28.6% | 38.4% |
| 0.75 | 87.1% | 79.3% | -7.8 (-9.8 to -5.9) | -23.3% (-27.0 to -18.9) | +31.3% (+23.3 to +39.5) | 24.5% | 32.4% |
| 0.80 | 89.7% | 83.6% | -6.1 (-8.0 to -4.5) | -19.8% (-23.3 to -15.9) | +24.5% (+17.3 to +32.1) | 20.1% | 26.4% |
| 0.85 | 92.3% | 87.9% | -4.4 (-5.9 to -3.2) | -16.4% (-19.5 to -13.0) | +16.2% (+10.3 to +23.0) | 15.5% | 20.1% |
| 0.90 | 94.8% | 91.9% | -2.8 (-4.2 to -1.9) | -12.5% (-15.1 to -9.7) | +7.9% (+3.3 to +14.0) | 10.8% | 13.5% |
| 0.95 | 97.1% | 96.2% | -1.0 (-1.4 to -0.7) | -8.5% (-10.3 to -6.5) | -2.5% (-3.9 to -1.1) | 6.0% | 7.0% |
| 0.97 | 98.0% | 97.5% | -0.5 (-0.7 to -0.3) | -7.3% (-9.5 to -5.3) | -4.2% (-6.6 to -2.6) | 3.8% | 4.4% |
| 0.98 | 98.5% | 98.2% | -0.3 (-0.4 to -0.2) | -7.2% (-10.2 to -4.8) | -5.0% (-8.2 to -3.1) | 2.5% | 2.8% |
| 0.99 | 99.0% | 98.9% | -0.1 (-0.2 to -0.1) | -8.0% (-12.3 to -4.4) | -6.0% (-10.3 to -3.3) | 1.3% | 1.5% |

LightGBM, negative binomial, sales as demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 84.3% | 76.5% | -7.8 (-9.7 to -5.9) | -23.1% (-27.8 to -17.5) | +28.4% (+21.5 to +34.8) | 28.6% | 32.3% |
| 0.75 | 87.1% | 80.9% | -6.2 (-7.9 to -4.6) | -20.6% (-24.8 to -15.6) | +22.6% (+16.9 to +28.3) | 24.5% | 27.1% |
| 0.80 | 89.7% | 85.0% | -4.8 (-6.2 to -3.5) | -17.7% (-21.6 to -13.3) | +16.3% (+11.7 to +21.3) | 20.1% | 21.8% |
| 0.85 | 92.3% | 88.9% | -3.3 (-4.4 to -2.4) | -14.7% (-18.0 to -10.9) | +9.2% (+6.2 to +12.6) | 15.5% | 16.3% |
| 0.90 | 94.8% | 92.7% | -2.1 (-2.9 to -1.4) | -11.4% (-14.2 to -8.6) | +2.7% (+1.1 to +4.5) | 10.8% | 10.8% |
| 0.95 | 97.1% | 96.2% | -0.9 (-1.3 to -0.6) | -8.1% (-10.0 to -6.1) | -2.7% (-4.0 to -1.5) | 6.0% | 5.5% |
| 0.97 | 98.0% | 97.6% | -0.4 (-0.7 to -0.3) | -7.2% (-9.4 to -5.1) | -4.2% (-6.6 to -2.7) | 3.8% | 3.4% |
| 0.98 | 98.5% | 98.2% | -0.3 (-0.4 to -0.2) | -7.1% (-10.0 to -4.7) | -5.0% (-8.2 to -3.1) | 2.5% | 2.4% |
| 0.99 | 99.0% | 98.9% | -0.1 (-0.2 to -0.1) | -8.0% (-12.3 to -4.4) | -6.0% (-10.3 to -3.3) | 1.3% | 1.4% |

LightGBM, negative binomial, shown demand, at least one unit:

| Level | Fill rate, oracle | Fill rate | Points | Stock | Cost | Days sold out, oracle | Days sold out |
|---|---|---|---|---|---|---|---|
| 0.70 | 84.3% | 84.4% | +0.0 (+0.0 to +0.1) | +1.4% (+0.7 to +2.3) | +0.2% (+0.1 to +0.4) | 28.6% | 24.5% |
| 0.75 | 87.1% | 87.1% | +0.0 (+0.0 to +0.1) | +1.2% (+0.6 to +1.9) | +0.2% (+0.1 to +0.4) | 24.5% | 20.7% |
| 0.80 | 89.7% | 89.8% | +0.0 (+0.0 to +0.0) | +0.9% (+0.5 to +1.4) | +0.2% (+0.1 to +0.4) | 20.1% | 16.7% |
| 0.85 | 92.3% | 92.3% | +0.0 (+0.0 to +0.0) | +0.7% (+0.3 to +1.0) | +0.2% (+0.1 to +0.4) | 15.5% | 12.6% |
| 0.90 | 94.8% | 94.8% | +0.0 (+0.0 to +0.0) | +0.4% (+0.2 to +0.6) | +0.2% (+0.1 to +0.3) | 10.8% | 8.6% |
| 0.95 | 97.1% | 97.1% | +0.0 (+0.0 to +0.0) | +0.2% (+0.1 to +0.3) | +0.1% (+0.0 to +0.2) | 6.0% | 4.5% |
| 0.97 | 98.0% | 98.0% | +0.0 (+0.0 to +0.0) | +0.1% (+0.0 to +0.2) | +0.1% (+0.0 to +0.1) | 3.8% | 2.9% |
| 0.98 | 98.5% | 98.5% | +0.0 (+0.0 to +0.0) | +0.0% (+0.0 to +0.1) | +0.0% (+0.0 to +0.1) | 2.5% | 2.1% |
| 0.99 | 99.0% | 99.0% | +0.0 (+0.0 to +0.0) | +0.0% (+0.0 to +0.0) | +0.0% (+0.0 to +0.0) | 1.3% | 1.2% |

### Each run at its cheapest service level

The level is the one that is cheapest on the validation part, so an arm may answer censoring by asking for a higher level. `Cost against oracle` is what censoring costs once that is allowed. A level at the edge of the sweep is marked with a star: the cheapest level may lie outside.

| Method | Arm | Level | Fill rate | Cost | Cost against oracle | Pinball loss against oracle |
|---|---|---|---|---|---|---|
| TSB, negative binomial | shown demand | 0.85 | 90.5% | 530.9 (485.8 to 579.5) | - | - |
| TSB, negative binomial | sales as demand | 0.90 | 85.8% | 646.1 (566.5 to 729.3) | +21.7% (+13.6 to +30.5) | +43.5% (+28.9 to +58.8) |
| TSB, negative binomial | days sold out left out | 0.95 | 87.6% | 686.8 (603.9 to 774.2) | +29.4% (+20.4 to +39.2) | +64.1% (+42.6 to +86.9) |
| TSB, negative binomial | days with nothing to sell left out | 0.90 | 86.1% | 644.8 (566.5 to 726.6) | +21.5% (+13.5 to +30.2) | +40.6% (+26.8 to +55.0) |
| TSB, negative binomial | sales as demand, at least one unit | 0.90 | 90.2% | 547.8 (496.4 to 600.2) | +3.2% (+1.2 to +5.5) | +14.0% (+9.5 to +19.3) |
| TSB, negative binomial | sold-out days imputed | 0.90 | 87.8% | 640.7 (564.4 to 720.6) | +20.7% (+12.9 to +29.2) | +36.6% (+24.2 to +50.0) |
| TSB, negative binomial | sold-out days imputed, with their spread | 0.85 | 85.0% | 652.1 (573.7 to 733.9) | +22.8% (+15.0 to +31.5) | +36.7% (+24.2 to +50.1) |
| TSB, negative binomial | sold-out days imputed, at least one unit | 0.85 | 89.6% | 553.9 (502.5 to 606.9) | +4.3% (+2.5 to +6.6) | +4.6% (+3.2 to +6.2) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.85 | 89.8% | 554.7 (503.7 to 608.4) | +4.5% (+2.6 to +6.9) | +5.1% (+3.6 to +6.8) |
| TSB, negative binomial | shown demand, at least one unit | 0.85 | 90.6% | 530.9 (485.2 to 579.0) | +0.0% (-0.1 to +0.2) | +0.1% (-0.3 to +0.5) |
| Moving average, negative binomial | shown demand | 0.90 | 92.7% | 534.0 (487.0 to 583.8) | - | - |
| Moving average, negative binomial | sales as demand | 0.95 | 89.0% | 676.3 (598.9 to 757.6) | +26.6% (+19.3 to +34.4) | +45.6% (+29.6 to +63.4) |
| Moving average, negative binomial | days sold out left out | 0.97 | 88.9% | 737.0 (653.0 to 822.9) | +38.0% (+30.1 to +46.3) | +61.4% (+40.1 to +84.9) |
| Moving average, negative binomial | days with nothing to sell left out | 0.95 | 89.0% | 680.7 (601.4 to 764.7) | +27.5% (+20.0 to +35.6) | +43.4% (+28.2 to +60.4) |
| Moving average, negative binomial | sales as demand, at least one unit | 0.95 | 93.2% | 593.8 (537.1 to 655.8) | +11.2% (+8.0 to +15.2) | +22.6% (+15.2 to +31.1) |
| Moving average, negative binomial | sold-out days imputed | 0.90 | 86.4% | 670.6 (583.8 to 758.0) | +25.6% (+16.8 to +34.9) | +38.1% (+24.5 to +53.5) |
| Moving average, negative binomial | sold-out days imputed, with their spread | 0.90 | 86.5% | 671.2 (584.3 to 759.2) | +25.7% (+16.9 to +35.0) | +38.2% (+24.6 to +53.6) |
| Moving average, negative binomial | sold-out days imputed, at least one unit | 0.90 | 90.7% | 577.6 (520.3 to 636.9) | +8.2% (+5.3 to +11.5) | +11.0% (+7.4 to +14.9) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.90 | 90.7% | 580.8 (521.9 to 640.9) | +8.8% (+5.7 to +12.2) | +12.0% (+8.1 to +16.0) |
| Moving average, negative binomial | shown demand, at least one unit | 0.85 | 89.6% | 548.0 (499.8 to 600.2) | +2.6% (+1.0 to +4.1) | -0.2% (-0.5 to +0.2) |
| LightGBM, negative binomial | shown demand | 0.85 | 92.3% | 473.4 (431.9 to 514.8) | - | - |
| LightGBM, negative binomial | sales as demand | 0.90 | 91.9% | 506.9 (452.6 to 564.8) | +7.1% (+2.5 to +13.3) | +13.1% (+8.5 to +19.1) |
| LightGBM, negative binomial | sales as demand, at least one unit | 0.90 | 92.7% | 482.6 (436.6 to 527.5) | +1.9% (+0.4 to +3.6) | +8.6% (+5.6 to +12.9) |
| LightGBM, negative binomial | shown demand, at least one unit | 0.85 | 92.3% | 474.6 (433.2 to 515.7) | +0.2% (+0.1 to +0.4) | +0.7% (+0.3 to +1.1) |

### Stock for the same fill rate

Each run read where its own sweep reaches the fill rate. A dash: the sweep does not contain it, in the data or in enough replicates.

| Method | Arm | Level for 90% | Holding cost at 90%, or against oracle | Level for 95% | Holding cost at 95%, or against oracle |
|---|---|---|---|---|---|
| TSB, negative binomial | shown demand | 0.842 | 278.0 | 0.926 | 422.2 |
| TSB, negative binomial | sales as demand | 0.948 | +47.3% (+29.2 to +88.5) | - | - |
| TSB, negative binomial | days sold out left out | 0.971 | +71.4% (+37.7 to +122.2) | - | - |
| TSB, negative binomial | days with nothing to sell left out | 0.948 | +48.3% (+29.4 to +91.9) | - | - |
| TSB, negative binomial | sales as demand, at least one unit | 0.898 | +7.8% (+5.6 to +12.8) | 0.948 | +2.8% (+0.6 to +6.6) |
| TSB, negative binomial | sold-out days imputed | 0.937 | +48.9% (+24.9 to +90.9) | - | - |
| TSB, negative binomial | sold-out days imputed, with their spread | 0.936 | +49.0% (+24.6 to +90.8) | - | - |
| TSB, negative binomial | sold-out days imputed, at least one unit | 0.856 | +6.0% (+3.6 to +8.9) | 0.935 | +4.6% (+2.6 to +6.6) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.854 | +6.5% (+4.2 to +9.7) | 0.934 | +5.0% (+3.1 to +7.2) |
| TSB, negative binomial | shown demand, at least one unit | 0.840 | +0.4% (+0.0 to +0.8) | 0.924 | -0.2% (-0.5 to -0.0) |
| Moving average, negative binomial | shown demand | 0.858 | 282.6 | 0.936 | 433.8 |
| Moving average, negative binomial | sales as demand | 0.962 | +59.9% (+32.7 to +113.7) | - | - |
| Moving average, negative binomial | days sold out left out | - | - | - | - |
| Moving average, negative binomial | days with nothing to sell left out | 0.963 | +60.7% (+33.5 to +113.4) | - | - |
| Moving average, negative binomial | sales as demand, at least one unit | 0.923 | +21.4% (+13.7 to +28.2) | 0.966 | +15.1% (+8.9 to +22.9) |
| Moving average, negative binomial | sold-out days imputed | 0.955 | +57.2% (+30.5 to +113.5) | - | - |
| Moving average, negative binomial | sold-out days imputed, with their spread | 0.954 | +57.1% (+30.5 to +114.2) | - | - |
| Moving average, negative binomial | sold-out days imputed, at least one unit | 0.890 | +14.3% (+9.7 to +20.2) | 0.958 | +15.0% (+8.6 to +23.0) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | 0.890 | +15.4% (+10.5 to +21.8) | 0.958 | +16.7% (+9.7 to +25.0) |
| Moving average, negative binomial | shown demand, at least one unit | 0.857 | +0.1% (-0.2 to +0.5) | 0.935 | -0.1% (-0.3 to +0.1) |
| LightGBM, negative binomial | shown demand | 0.805 | 232.8 | 0.905 | 344.8 |
| LightGBM, negative binomial | sales as demand | 0.876 | +12.5% (+7.4 to +18.4) | 0.936 | +9.1% (+4.8 to +12.3) |
| LightGBM, negative binomial | sales as demand, at least one unit | 0.864 | +7.9% (+4.7 to +11.0) | 0.933 | +7.3% (+3.7 to +10.3) |
| LightGBM, negative binomial | shown demand, at least one unit | 0.805 | +0.7% (+0.3 to +1.1) | 0.905 | +0.2% (+0.0 to +0.4) |

### What a correction wins back

Each run at its cheapest level. `Won back` is the share of the naive arm's loss against the oracle that the arm recovers: 100% is the oracle, 0% the naive arm, and a negative share is worse than doing nothing.
A level of at least one unit changes the run with the demand shown as well. The last column sets an arm with that floor against the oracle with it: what censoring still costs once the floor is the rule for both.
`Against the floor alone` sets an arm that imputes and keeps the floor against the arm with the floor only: what the estimate adds once no item is at zero.

| Method | Arm | Cost against naive | Cost against oracle | Won back | Cost against oracle with the floor | Against the floor alone |
|---|---|---|---|---|---|---|
| TSB, negative binomial | days sold out left out | +6.3% (+3.8 to +9.5) | +29.4% (+20.4 to +39.2) | -35% (-61% to -19%) | - | - |
| TSB, negative binomial | days with nothing to sell left out | -0.2% (-0.8 to +0.4) | +21.5% (+13.5 to +30.2) | 1% (-3% to 5%) | - | - |
| TSB, negative binomial | sales as demand, at least one unit | -15.2% (-19.9 to -10.4) | +3.2% (+1.2 to +5.5) | 85% (77% to 93%) | +3.2% (+1.2 to +5.6) | - |
| TSB, negative binomial | sold-out days imputed | -0.8% (-2.1 to +0.3) | +20.7% (+12.9 to +29.2) | 5% (-2% to 12%) | - | - |
| TSB, negative binomial | sold-out days imputed, with their spread | +0.9% (-0.1 to +2.0) | +22.8% (+15.0 to +31.5) | -5% (-13% to 0%) | - | - |
| TSB, negative binomial | sold-out days imputed, at least one unit | -14.3% (-19.4 to -8.9) | +4.3% (+2.5 to +6.6) | 80% (70% to 88%) | +4.3% (+2.5 to +6.5) | +1.1% (-0.4 to +2.5) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | -14.1% (-19.2 to -8.9) | +4.5% (+2.6 to +6.9) | 79% (69% to 87%) | +4.5% (+2.5 to +6.9) | +1.3% (-0.4 to +2.8) |
| TSB, negative binomial | shown demand, at least one unit | -17.8% (-23.4 to -11.9) | +0.0% (-0.1 to +0.2) | 100% (99% to 101%) | - | - |
| Moving average, negative binomial | days sold out left out | +9.0% (+6.9 to +11.7) | +38.0% (+30.1 to +46.3) | -43% (-64% to -28%) | - | - |
| Moving average, negative binomial | days with nothing to sell left out | +0.7% (+0.2 to +1.3) | +27.5% (+20.0 to +35.6) | -3% (-6% to -1%) | - | - |
| Moving average, negative binomial | sales as demand, at least one unit | -12.2% (-16.8 to -7.6) | +11.2% (+8.0 to +15.2) | 58% (44% to 69%) | +8.4% (+5.0 to +12.5) | - |
| Moving average, negative binomial | sold-out days imputed | -0.8% (-3.4 to +1.7) | +25.6% (+16.8 to +34.9) | 4% (-8% to 18%) | - | - |
| Moving average, negative binomial | sold-out days imputed, with their spread | -0.7% (-3.2 to +1.8) | +25.7% (+16.9 to +35.0) | 4% (-8% to 17%) | - | - |
| Moving average, negative binomial | sold-out days imputed, at least one unit | -14.6% (-18.8 to -10.7) | +8.2% (+5.3 to +11.5) | 69% (59% to 78%) | +5.4% (+2.3 to +9.1) | -2.7% (-5.1 to -0.4) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | -14.1% (-18.2 to -10.3) | +8.8% (+5.7 to +12.2) | 67% (57% to 76%) | +6.0% (+2.7 to +10.0) | -2.2% (-4.6 to +0.3) |
| Moving average, negative binomial | shown demand, at least one unit | -19.0% (-24.1 to -13.6) | +2.6% (+1.0 to +4.1) | 90% (82% to 96%) | - | - |
| LightGBM, negative binomial | sales as demand, at least one unit | -4.8% (-9.7 to -1.0) | +1.9% (+0.4 to +3.6) | 73% (34% to 93%) | +1.7% (+0.1 to +3.5) | - |
| LightGBM, negative binomial | shown demand, at least one unit | -6.4% (-11.6 to -2.1) | +0.2% (+0.1 to +0.4) | 97% (87% to 99%) | - | - |

### Over the weeks of the period

The fill rate at the 0.85 level against the oracle, in points, by stretch of the period. A gap that widens is a spiral: low stock censors sales, and censored sales lower the stock. Intervals here are from items alone.

| Method | Arm | Weeks 1 to 3 | Weeks 4 to 6 | Weeks 7 to 9 | Weeks 10 to 12 |
|---|---|---|---|---|---|
| TSB, negative binomial | sales as demand | -2.8 (-3.7 to -2.0) | -8.7 (-10.7 to -6.9) | -11.1 (-12.8 to -9.3) | -14.5 (-16.7 to -12.4) |
| TSB, negative binomial | days sold out left out | -3.9 (-4.9 to -3.1) | -12.4 (-14.5 to -10.6) | -17.4 (-19.5 to -15.4) | -24.0 (-27.0 to -21.3) |
| TSB, negative binomial | days with nothing to sell left out | -2.6 (-3.5 to -1.8) | -8.1 (-10.1 to -6.3) | -10.3 (-12.1 to -8.6) | -12.8 (-14.9 to -10.9) |
| TSB, negative binomial | sales as demand, at least one unit | -1.8 (-2.3 to -1.3) | -5.4 (-6.4 to -4.6) | -6.3 (-7.1 to -5.6) | -9.0 (-10.4 to -7.7) |
| TSB, negative binomial | sold-out days imputed | -1.7 (-2.6 to -0.9) | -5.4 (-7.4 to -3.6) | -6.9 (-8.7 to -5.1) | -8.1 (-10.1 to -6.1) |
| TSB, negative binomial | sold-out days imputed, with their spread | -1.7 (-2.6 to -0.9) | -5.3 (-7.3 to -3.4) | -6.7 (-8.5 to -4.8) | -7.7 (-9.8 to -5.8) |
| TSB, negative binomial | sold-out days imputed, at least one unit | -0.6 (-1.0 to -0.2) | -1.1 (-1.6 to -0.6) | -0.8 (-1.3 to -0.4) | -1.0 (-1.6 to -0.5) |
| TSB, negative binomial | sold-out days imputed, with their spread, at least one unit | -0.5 (-0.9 to -0.2) | -1.1 (-1.7 to -0.6) | -0.6 (-1.1 to -0.2) | -0.7 (-1.4 to -0.2) |
| TSB, negative binomial | shown demand, at least one unit | +0.2 (+0.1 to +0.2) | +0.1 (+0.1 to +0.1) | +0.1 (+0.0 to +0.1) | +0.0 (+0.0 to +0.1) |
| Moving average, negative binomial | sales as demand | -2.0 (-2.6 to -1.5) | -8.8 (-10.9 to -7.0) | -11.9 (-13.8 to -10.2) | -16.3 (-19.0 to -13.8) |
| Moving average, negative binomial | days sold out left out | -2.9 (-3.5 to -2.3) | -12.2 (-14.4 to -10.4) | -18.3 (-20.3 to -16.3) | -25.0 (-27.9 to -22.5) |
| Moving average, negative binomial | days with nothing to sell left out | -2.0 (-2.6 to -1.4) | -8.4 (-10.5 to -6.6) | -11.2 (-13.0 to -9.4) | -15.2 (-17.8 to -12.7) |
| Moving average, negative binomial | sales as demand, at least one unit | -1.5 (-2.1 to -1.1) | -7.6 (-9.5 to -6.0) | -9.4 (-10.8 to -8.0) | -12.7 (-14.9 to -10.7) |
| Moving average, negative binomial | sold-out days imputed | -1.3 (-1.8 to -0.8) | -5.6 (-7.7 to -3.8) | -7.4 (-9.2 to -5.5) | -9.9 (-12.4 to -7.6) |
| Moving average, negative binomial | sold-out days imputed, with their spread | -1.2 (-1.8 to -0.7) | -5.5 (-7.6 to -3.7) | -7.2 (-9.1 to -5.3) | -9.6 (-12.0 to -7.3) |
| Moving average, negative binomial | sold-out days imputed, at least one unit | -0.7 (-1.2 to -0.3) | -3.5 (-4.9 to -2.2) | -2.6 (-3.5 to -1.7) | -2.7 (-3.9 to -1.7) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | -0.7 (-1.2 to -0.3) | -3.4 (-5.0 to -2.1) | -2.7 (-3.7 to -1.8) | -2.4 (-3.5 to -1.4) |
| Moving average, negative binomial | shown demand, at least one unit | +0.2 (+0.1 to +0.2) | +0.1 (+0.1 to +0.2) | +0.1 (+0.1 to +0.1) | +0.1 (+0.0 to +0.1) |
| LightGBM, negative binomial | sales as demand | -1.8 (-2.4 to -1.3) | -3.9 (-4.7 to -3.1) | -4.6 (-5.7 to -3.7) | -6.9 (-8.8 to -5.3) |
| LightGBM, negative binomial | sales as demand, at least one unit | -1.2 (-1.6 to -0.9) | -2.6 (-3.1 to -2.2) | -3.5 (-4.2 to -3.0) | -5.6 (-6.8 to -4.6) |
| LightGBM, negative binomial | shown demand, at least one unit | +0.0 (+0.0 to +0.1) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |

### Does the ranking of the methods hold

Each method against TSB, negative binomial under the same arm. Below zero the method is better. A difference whose interval includes zero does not rank the two.

| Method | Arm | Cost at the chosen level | Pinball loss | Stock for a 90% fill rate | Stock for a 95% fill rate |
|---|---|---|---|---|---|
| Moving average, negative binomial | shown demand | +0.6% (-1.1 to +2.4) | +4.5% (+3.0 to +5.9) | +1.6% (-1.3 to +4.7) | +2.8% (+0.7 to +4.9) |
| Moving average, negative binomial | sales as demand | +4.7% (+1.9 to +7.7) | +6.0% (+3.4 to +9.7) | +10.3% (+1.1 to +28.2) | - |
| Moving average, negative binomial | days sold out left out | +7.3% (+4.6 to +10.4) | +2.8% (+1.3 to +4.3) | - | - |
| Moving average, negative binomial | days with nothing to sell left out | +5.6% (+2.8 to +8.7) | +6.6% (+3.8 to +10.8) | +10.1% (+1.1 to +27.4) | - |
| Moving average, negative binomial | sales as demand, at least one unit | +8.4% (+5.0 to +11.6) | +12.4% (+8.8 to +16.1) | +14.5% (+7.1 to +19.1) | +15.0% (+7.6 to +21.3) |
| Moving average, negative binomial | sold-out days imputed | +4.7% (+1.7 to +8.4) | +5.6% (+3.1 to +9.6) | +7.3% (+1.4 to +27.1) | - |
| Moving average, negative binomial | sold-out days imputed, with their spread | +2.9% (+0.3 to +6.2) | +5.6% (+3.1 to +9.6) | +7.1% (+1.4 to +27.2) | - |
| Moving average, negative binomial | sold-out days imputed, at least one unit | +4.3% (+1.9 to +6.9) | +10.9% (+7.6 to +14.3) | +9.5% (+5.9 to +13.9) | +13.0% (+6.6 to +20.7) |
| Moving average, negative binomial | sold-out days imputed, with their spread, at least one unit | +4.7% (+2.3 to +7.3) | +11.3% (+7.9 to +14.9) | +10.2% (+6.1 to +14.7) | +14.1% (+7.5 to +21.9) |
| Moving average, negative binomial | shown demand, at least one unit | +3.2% (+1.3 to +5.4) | +4.2% (+2.8 to +5.6) | +1.3% (-1.4 to +4.5) | +2.9% (+0.9 to +5.1) |
| LightGBM, negative binomial | shown demand | -10.8% (-13.5 to -8.3) | -12.6% (-15.0 to -10.4) | -16.3% (-19.7 to -12.8) | -18.3% (-21.7 to -14.5) |
| LightGBM, negative binomial | sales as demand | -21.5% (-27.0 to -15.6) | -31.2% (-36.8 to -24.9) | -36.1% (-49.1 to -28.1) | - |
| LightGBM, negative binomial | sales as demand, at least one unit | -11.9% (-14.6 to -9.1) | -16.8% (-19.5 to -13.9) | -16.2% (-21.0 to -12.8) | -14.8% (-19.3 to -11.8) |
| LightGBM, negative binomial | shown demand, at least one unit | -10.6% (-13.3 to -8.1) | -12.1% (-14.4 to -9.9) | -16.1% (-19.4 to -12.7) | -18.0% (-21.2 to -14.2) |

### In one paragraph

- TSB, negative binomial: taking sales as demand costs +21.7% (+13.6 to +30.5) against the oracle, each at its cheapest level (clear of zero).
  The largest share of that loss is won back by the arm "sales as demand, at least one unit": 85% (77% to 93%).
- Moving average, negative binomial: taking sales as demand costs +26.6% (+19.3 to +34.4) against the oracle, each at its cheapest level (clear of zero).
  The largest share of that loss is won back by the arm "sold-out days imputed, at least one unit": 69% (59% to 78%).
- LightGBM, negative binomial: taking sales as demand costs +7.1% (+2.5 to +13.3) against the oracle, each at its cheapest level (clear of zero).
  The largest share of that loss is won back by the arm "sales as demand, at least one unit": 73% (34% to 93%).
