# Model comparison

Written by `invopt compare` from the totals kept by `invopt backtest --ml --validation`
and `invopt backtest --ml --holdout`. Do not edit by hand.

## The split

- **Train**: 2011-01-29 to 2015-04-26.
- **Validation**: 2015-04-27 to 2016-02-28.
- **Test**: 2016-02-29 to 2016-05-22, the hold-out.

Hyperparameters are chosen on the validation part by `invopt tune`, from one fit on
the train part. The validation tables repeat that: every model is fitted once on the
train part and forecasts each validation day. For the test tables every model is
fitted again, on the days before the test period, with the chosen hyperparameters.
The classical baselines have nothing to fit and are scored on the same days.

## How to read the tables

- **Pinball loss** is per item and day, for demand over the protection interval,
  averaged over the quantile levels.
- **Total cost** is holding cost plus the cost of lost sales, at the service level
  where it is lowest for that method. Holding costs 0.001 of the price per unit and day
  and a lost sale 0.3 of the price. Other values need only `invopt compare` again.
- **Intervals** are 95% confidence intervals from 2,000 bootstrap replicates. Each replicate
  draws items and blocks of 7 days with replacement, and all methods share the replicates.
- **vs** columns give the difference to another method in percent, negative for better, with the
  interval of the paired difference. In *italics* the interval includes zero: the two methods are
  not told apart by this data. The best value of a column is in bold.
- The intervals cover the draw of items and weeks. They do not cover the seed of a model or another year.
- **At a matched fill rate** every method is read where its own sweep reaches the same fill rate, by
  linear interpolation between service levels. At one nominal level the methods reach different fill
  rates, and the one that holds more stock looks cheaper whenever lost sales cost much more than
  stock. Holding cost at a matched fill rate is the stock a method needs for the same service, and
  its ranking does not depend on the cost setting. A method whose sweep does not contain the fill
  rate has no value there: nothing is extrapolated.

- **Conformal** methods take the quantiles of the method they are named after and move each one by that
  method's own recent misses, so that the share of outcomes at or below a quantile matches its level
  (`invopt.forecast.conformal`). The scores behind a shift are those of all items together (pooled),
  the same divided by the item's spread (scaled), or the item's own (per item). Adaptive is per item
  with a level that moves against the item's recent misses. In these four the scores are those of the
  latest days with a known outcome, so they roll through the period, and the forecasts calibrated are
  those of the base method. Split is scaled with training, calibration and scored days kept apart: one
  model, fitted before the calibration days, and scores from the days before the period only.
  **Coverage gap** is the distance between coverage and the quantile level, averaged over the levels,
  in percentage points. Demand is a count with many zeros, so low levels are overshot by every method
  and the gap cannot reach zero.

## Validation part

Resampled from 1,437 items and 44 blocks of days. With few blocks an interval is itself
uncertain, so read it as a rough range.

| Method | Pinball loss | vs TSB, negative binomial | vs best | Total cost | at level | vs TSB, negative binomial | vs best | Fill rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost, pinball loss + conformal, per item | 0.8744 (0.8265 to 0.9263) | -11.0% (-12.8 to -9.4) | +2.7% (+2.1 to +3.3) | **26,245 (24,175 to 28,570)** | 0.95 | -20.1% (-23.8 to -16.3) | – | 97.8% (97.6 to 98.1) |
| LightGBM, pinball loss + conformal, per item | 0.8723 (0.8248 to 0.9235) | -11.2% (-13.0 to -9.7) | +2.5% (+1.8 to +3.1) | 26,502 (24,465 to 28,686) | 0.95 | -19.4% (-22.8 to -15.5) | *+1.0% (-1.1 to +3.0)* | 97.8% (97.6 to 98.0) |
| XGBoost, pinball loss + conformal, adaptive | 0.8843 (0.8361 to 0.9361) | -10.0% (-11.7 to -8.4) | +3.9% (+3.3 to +4.4) | 26,624 (24,599 to 28,895) | 0.95 | -19.0% (-22.6 to -15.2) | +1.4% (+0.0 to +2.8) | 97.9% (97.6 to 98.1) |
| LightGBM, pinball loss + conformal, adaptive | 0.8822 (0.8337 to 0.9345) | -10.2% (-12.0 to -8.7) | +3.6% (+3.0 to +4.2) | 26,991 (24,978 to 29,257) | 0.95 | -17.9% (-21.5 to -13.8) | +2.8% (+0.3 to +5.2) | 97.8% (97.6 to 98.0) |
| Poisson regression, negative binomial + conformal, per item | 0.9344 (0.8812 to 0.9926) | -4.9% (-6.4 to -3.5) | +9.8% (+8.8 to +10.8) | 27,621 (25,283 to 30,197) | 0.95 | -15.9% (-20.1 to -11.7) | +5.2% (+1.7 to +8.8) | 97.8% (97.5 to 98.1) |
| Poisson regression, negative binomial | 0.9124 (0.8602 to 0.9698) | -7.2% (-8.6 to -5.8) | +7.2% (+6.3 to +8.2) | 27,916 (25,520 to 30,652) | 0.95 | -15.0% (-18.8 to -11.2) | +6.4% (+2.5 to +10.0) | 97.6% (97.2 to 97.8) |
| Poisson regression, negative binomial + conformal, pooled | 0.9124 (0.8602 to 0.9698) | -7.2% (-8.6 to -5.8) | +7.2% (+6.3 to +8.2) | 27,916 (25,520 to 30,652) | 0.95 | -15.0% (-18.8 to -11.2) | +6.4% (+2.5 to +10.0) | 97.6% (97.2 to 97.8) |
| Poisson regression, negative binomial + conformal, scaled | 0.9124 (0.8602 to 0.9698) | -7.2% (-8.6 to -5.8) | +7.2% (+6.3 to +8.2) | 27,916 (25,520 to 30,652) | 0.95 | -15.0% (-18.8 to -11.2) | +6.4% (+2.5 to +10.0) | 97.6% (97.2 to 97.8) |
| Poisson regression, negative binomial + conformal, split | 0.9117 (0.8597 to 0.9690) | -7.2% (-8.7 to -5.9) | +7.1% (+6.2 to +8.1) | 28,046 (25,615 to 30,807) | 0.95 | -14.7% (-18.5 to -10.7) | +6.9% (+3.1 to +10.6) | 97.5% (97.2 to 97.8) |
| LightGBM, pinball loss + conformal, split | 0.8526 (0.8052 to 0.9039) | -13.2% (-15.0 to -11.7) | *+0.1% (-0.4 to +0.7)* | 28,563 (26,181 to 31,233) | 0.95 | -13.1% (-17.4 to -8.5) | +8.8% (+5.2 to +12.9) | 97.4% (97.1 to 97.6) |
| XGBoost, pinball loss + conformal, split | 0.8584 (0.8100 to 0.9106) | -12.6% (-14.3 to -11.1) | +0.8% (+0.3 to +1.4) | 28,788 (26,117 to 31,811) | 0.95 | -12.4% (-17.0 to -7.5) | +9.7% (+5.9 to +13.8) | 97.2% (96.9 to 97.5) |
| Poisson regression, negative binomial + conformal, adaptive | 0.9451 (0.8911 to 1.0042) | -3.8% (-5.3 to -2.5) | +11.0% (+10.0 to +12.1) | 28,840 (26,482 to 31,447) | 0.95 | -12.2% (-16.4 to -7.9) | +9.9% (+6.1 to +13.9) | 97.7% (97.4 to 97.9) |
| LightGBM, pinball loss + conformal, scaled | 0.8519 (0.8047 to 0.9031) | -13.3% (-15.0 to -11.8) | *+0.1% (-0.5 to +0.6)* | 28,886 (26,578 to 31,495) | 0.95 | -12.1% (-16.3 to -7.6) | +10.1% (+6.8 to +13.6) | 97.3% (97.0 to 97.5) |
| LightGBM, negative binomial + conformal, per item | 0.8783 (0.8311 to 0.9314) | -10.6% (-12.4 to -9.0) | +3.2% (+2.8 to +3.5) | 29,081 (26,883 to 31,584) | 0.95 | -11.5% (-15.8 to -6.8) | +10.8% (+8.0 to +13.7) | 97.5% (97.2 to 97.8) |
| XGBoost, pinball loss + conformal, scaled | 0.8564 (0.8083 to 0.9090) | -12.8% (-14.5 to -11.3) | +0.6% (+0.0 to +1.2) | 29,274 (26,551 to 32,292) | 0.95 | -10.9% (-15.5 to -5.9) | +11.5% (+8.0 to +15.1) | 97.1% (96.8 to 97.4) |
| LightGBM, pinball loss + conformal, pooled | 0.8521 (0.8048 to 0.9033) | -13.3% (-15.0 to -11.7) | *+0.1% (-0.5 to +0.6)* | 29,589 (27,147 to 32,354) | 0.95 | -10.0% (-14.4 to -5.2) | +12.7% (+9.0 to +16.6) | 97.1% (96.8 to 97.4) |
| LightGBM, negative binomial | **0.8514 (0.8053 to 0.9029)** | -13.4% (-15.1 to -11.8) | – | 29,722 (27,476 to 32,175) | 0.95 | -9.6% (-13.7 to -5.2) | +13.2% (+10.3 to +16.3) | 97.3% (97.0 to 97.5) |
| LightGBM, negative binomial + conformal, pooled | 0.8514 (0.8053 to 0.9029) | -13.4% (-15.1 to -11.8) | *+0.0% (+0.0 to +0.0)* | 29,722 (27,476 to 32,175) | 0.95 | -9.6% (-13.7 to -5.2) | +13.2% (+10.3 to +16.3) | 97.3% (97.0 to 97.5) |
| LightGBM, negative binomial + conformal, scaled | 0.8514 (0.8053 to 0.9029) | -13.4% (-15.1 to -11.8) | *+0.0% (+0.0 to +0.0)* | 29,722 (27,476 to 32,175) | 0.95 | -9.6% (-13.7 to -5.2) | +13.2% (+10.3 to +16.3) | 97.3% (97.0 to 97.5) |
| LightGBM, negative binomial + conformal, split | 0.8531 (0.8058 to 0.9050) | -13.2% (-14.9 to -11.7) | *+0.2% (-0.0 to +0.5)* | 29,741 (27,434 to 32,357) | 0.95 | -9.5% (-13.9 to -5.1) | +13.3% (+10.1 to +16.4) | 97.3% (97.0 to 97.6) |
| XGBoost, pinball loss + conformal, pooled | 0.8564 (0.8082 to 0.9091) | -12.9% (-14.5 to -11.3) | +0.6% (+0.0 to +1.2) | 30,083 (27,160 to 33,324) | 0.95 | -8.5% (-13.4 to -2.9) | +14.6% (+10.4 to +19.0) | 96.9% (96.6 to 97.3) |
| LightGBM, negative binomial + conformal, adaptive | 0.8883 (0.8408 to 0.9429) | -9.6% (-11.4 to -8.0) | +4.3% (+3.9 to +4.8) | 30,834 (28,630 to 33,409) | 0.95 | -6.2% (-10.7 to -1.2) | +17.5% (+14.2 to +21.0) | 97.3% (97.1 to 97.6) |
| LightGBM, pinball loss | 0.8523 (0.8049 to 0.9035) | -13.3% (-15.0 to -11.7) | *+0.1% (-0.5 to +0.6)* | 31,223 (28,705 to 34,088) | 0.95 | -5.0% (-9.5 to -0.1) | +19.0% (+15.1 to +23.2) | 96.9% (96.6 to 97.2) |
| XGBoost, pinball loss | 0.8568 (0.8086 to 0.9096) | -12.8% (-14.5 to -11.3) | +0.6% (+0.1 to +1.2) | 31,545 (28,577 to 34,884) | 0.95 | *-4.0% (-9.1 to +1.5)* | +20.2% (+16.0 to +24.6) | 96.7% (96.3 to 97.0) |
| TSB, negative binomial + conformal, per item | 1.0212 (0.9570 to 1.0912) | +3.9% (+3.4 to +4.4) | +20.0% (+17.8 to +22.4) | 32,235 (29,653 to 34,905) | 0.95 | *-1.9% (-4.2 to +0.3)* | +22.8% (+17.1 to +28.5) | 97.2% (96.9 to 97.5) |
| TSB, negative binomial | 0.9827 (0.9201 to 1.0507) | – | +15.4% (+13.4 to +17.7) | 32,861 (30,149 to 35,773) | 0.95 | – | +25.2% (+19.4 to +31.3) | 96.9% (96.6 to 97.2) |
| TSB, negative binomial + conformal, pooled | 0.9827 (0.9201 to 1.0507) | *+0.0% (+0.0 to +0.0)* | +15.4% (+13.4 to +17.7) | 32,861 (30,149 to 35,773) | 0.95 | *+0.0% (+0.0 to +0.0)* | +25.2% (+19.4 to +31.3) | 96.9% (96.6 to 97.2) |
| TSB, negative binomial + conformal, scaled | 0.9827 (0.9201 to 1.0507) | *+0.0% (+0.0 to +0.0)* | +15.4% (+13.4 to +17.7) | 32,861 (30,149 to 35,773) | 0.95 | *+0.0% (+0.0 to +0.0)* | +25.2% (+19.4 to +31.3) | 96.9% (96.6 to 97.2) |
| TSB, negative binomial + conformal, split | 0.9827 (0.9201 to 1.0507) | *+0.0% (+0.0 to +0.0)* | +15.4% (+13.4 to +17.7) | 32,861 (30,149 to 35,773) | 0.95 | *+0.0% (+0.0 to +0.0)* | +25.2% (+19.4 to +31.3) | 96.9% (96.6 to 97.2) |
| TSB, negative binomial + conformal, adaptive | 1.0290 (0.9638 to 1.1004) | +4.7% (+4.2 to +5.2) | +20.9% (+18.7 to +23.4) | 33,865 (31,194 to 36,685) | 0.95 | +3.1% (+0.5 to +5.6) | +29.0% (+22.6 to +35.6) | 97.1% (96.8 to 97.4) |

Rank correlation between pinball loss and cost across these methods: 0.20.

### Validation part: at a matched fill rate of 90%

| Method | Nominal level needed | Holding cost | vs TSB, negative binomial | vs best | Total cost | vs TSB, negative binomial |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.807 | **5,699 (5,300 to 6,178)** | -12.6% (-14.9 to -10.0) | – | 78,169 (71,737 to 85,151) | *+0.8% (-0.6 to +2.4)* |
| LightGBM, negative binomial + conformal, pooled | 0.807 | 5,699 (5,300 to 6,178) | -12.6% (-14.9 to -10.0) | *+0.0% (+0.0 to +0.0)* | 78,169 (71,737 to 85,151) | *+0.8% (-0.6 to +2.4)* |
| LightGBM, negative binomial + conformal, scaled | 0.807 | 5,699 (5,300 to 6,178) | -12.6% (-14.9 to -10.0) | *+0.0% (+0.0 to +0.0)* | 78,169 (71,737 to 85,151) | *+0.8% (-0.6 to +2.4)* |
| LightGBM, negative binomial + conformal, split | 0.807 | 5,714 (5,313 to 6,193) | -12.3% (-14.9 to -9.5) | *+0.3% (-0.4 to +1.0)* | 78,298 (71,898 to 85,266) | *+1.0% (-0.5 to +2.6)* |
| LightGBM, negative binomial + conformal, per item | 0.796 | 5,847 (5,450 to 6,321) | -10.3% (-12.5 to -7.8) | +2.6% (+1.6 to +3.6) | 77,751 (71,380 to 84,706) | *+0.3% (-1.2 to +1.7)* |
| LightGBM, pinball loss + conformal, pooled | 0.787 | 5,875 (5,470 to 6,369) | -9.9% (-12.3 to -7.5) | +3.1% (+1.7 to +4.4) | 75,562 (69,080 to 82,600) | -2.6% (-4.1 to -1.0) |
| LightGBM, pinball loss + conformal, scaled | 0.787 | 5,875 (5,470 to 6,369) | -9.9% (-12.3 to -7.5) | +3.1% (+1.7 to +4.4) | 75,562 (69,080 to 82,600) | -2.6% (-4.1 to -1.0) |
| LightGBM, pinball loss | 0.787 | 5,875 (5,470 to 6,369) | -9.9% (-12.3 to -7.5) | +3.1% (+1.7 to +4.4) | 75,561 (69,076 to 82,600) | -2.6% (-4.1 to -1.0) |
| LightGBM, pinball loss + conformal, split | 0.788 | 5,878 (5,485 to 6,345) | -9.8% (-12.4 to -7.4) | +3.1% (+1.9 to +4.4) | 75,542 (68,988 to 82,665) | -2.6% (-4.2 to -1.0) |
| XGBoost, pinball loss + conformal, pooled | 0.802 | 5,884 (5,491 to 6,376) | -9.7% (-12.3 to -7.0) | +3.2% (+2.0 to +4.7) | 75,074 (68,513 to 82,162) | -3.2% (-4.8 to -1.5) |
| LightGBM, negative binomial + conformal, adaptive | 0.814 | 5,887 (5,471 to 6,368) | -9.7% (-12.3 to -7.0) | +3.3% (+2.2 to +4.3) | 78,989 (72,524 to 86,118) | +1.9% (+0.3 to +3.4) |
| XGBoost, pinball loss | 0.798 | 5,901 (5,509 to 6,388) | -9.5% (-12.1 to -6.7) | +3.5% (+2.2 to +5.1) | 74,892 (68,344 to 82,019) | -3.4% (-5.0 to -1.7) |
| XGBoost, pinball loss + conformal, scaled | 0.802 | 5,903 (5,510 to 6,389) | -9.4% (-12.0 to -6.7) | +3.6% (+2.2 to +5.1) | 74,862 (68,304 to 81,985) | -3.5% (-5.1 to -1.7) |
| XGBoost, pinball loss + conformal, split | 0.803 | 5,903 (5,514 to 6,366) | -9.4% (-12.1 to -6.7) | +3.6% (+2.2 to +5.2) | 74,882 (68,348 to 82,127) | -3.4% (-5.1 to -1.7) |
| XGBoost, pinball loss + conformal, per item | 0.770 | 5,961 (5,544 to 6,469) | -8.5% (-10.8 to -6.2) | +4.6% (+3.2 to +5.8) | 75,398 (68,989 to 82,416) | -2.8% (-4.1 to -1.5) |
| LightGBM, pinball loss + conformal, per item | 0.769 | 5,974 (5,539 to 6,494) | -8.3% (-10.5 to -6.1) | +4.8% (+3.3 to +6.3) | 75,462 (69,082 to 82,351) | -2.7% (-4.2 to -1.3) |
| XGBoost, pinball loss + conformal, adaptive | 0.773 | 5,989 (5,571 to 6,493) | -8.1% (-10.5 to -5.7) | +5.1% (+3.6 to +6.4) | 75,876 (69,359 to 82,976) | -2.2% (-3.6 to -0.7) |
| LightGBM, pinball loss + conformal, adaptive | 0.773 | 5,996 (5,564 to 6,515) | -8.0% (-10.2 to -5.8) | +5.2% (+3.7 to +6.7) | 75,866 (69,395 to 82,901) | -2.2% (-3.6 to -0.7) |
| Poisson regression, negative binomial + conformal, split | 0.798 | 6,163 (5,766 to 6,644) | -5.4% (-7.9 to -2.8) | +8.1% (+6.3 to +10.1) | 75,989 (69,349 to 83,266) | -2.0% (-3.3 to -0.6) |
| Poisson regression, negative binomial | 0.797 | 6,171 (5,777 to 6,647) | -5.3% (-7.9 to -2.7) | +8.3% (+6.3 to +10.3) | 75,858 (69,226 to 83,068) | -2.2% (-3.5 to -0.8) |
| Poisson regression, negative binomial + conformal, pooled | 0.797 | 6,171 (5,777 to 6,647) | -5.3% (-7.9 to -2.7) | +8.3% (+6.3 to +10.3) | 75,858 (69,226 to 83,068) | -2.2% (-3.5 to -0.8) |
| Poisson regression, negative binomial + conformal, scaled | 0.797 | 6,171 (5,777 to 6,647) | -5.3% (-7.9 to -2.7) | +8.3% (+6.3 to +10.3) | 75,858 (69,226 to 83,068) | -2.2% (-3.5 to -0.8) |
| Poisson regression, negative binomial + conformal, adaptive | 0.802 | 6,181 (5,748 to 6,714) | -5.2% (-7.1 to -2.6) | +8.5% (+6.3 to +10.9) | 77,430 (70,813 to 84,765) | *-0.2% (-1.3 to +1.2)* |
| Poisson regression, negative binomial + conformal, per item | 0.784 | 6,253 (5,826 to 6,764) | -4.1% (-6.1 to -1.9) | +9.7% (+7.3 to +11.8) | 75,895 (69,348 to 83,187) | -2.1% (-3.3 to -1.0) |
| TSB, negative binomial | 0.832 | 6,517 (6,030 to 7,116) | – | +14.4% (+11.1 to +17.6) | 77,549 (70,981 to 84,778) | – |
| TSB, negative binomial + conformal, pooled | 0.832 | 6,517 (6,030 to 7,116) | *+0.0% (+0.0 to +0.0)* | +14.4% (+11.1 to +17.6) | 77,549 (70,981 to 84,778) | *+0.0% (+0.0 to +0.0)* |
| TSB, negative binomial + conformal, scaled | 0.832 | 6,517 (6,030 to 7,116) | *+0.0% (+0.0 to +0.0)* | +14.4% (+11.1 to +17.6) | 77,549 (70,981 to 84,778) | *+0.0% (+0.0 to +0.0)* |
| TSB, negative binomial + conformal, split | 0.832 | 6,517 (6,030 to 7,116) | *+0.0% (+0.0 to +0.0)* | +14.4% (+11.1 to +17.6) | 77,549 (70,981 to 84,778) | *+0.0% (+0.0 to +0.0)* |
| TSB, negative binomial + conformal, per item | 0.818 | 6,760 (6,259 to 7,377) | +3.7% (+2.5 to +4.9) | +18.6% (+15.0 to +22.2) | 77,441 (70,814 to 84,684) | *-0.1% (-0.8 to +0.5)* |
| TSB, negative binomial + conformal, adaptive | 0.833 | 6,764 (6,272 to 7,364) | +3.8% (+2.6 to +5.0) | +18.7% (+15.1 to +22.2) | 78,493 (71,809 to 85,751) | +1.2% (+0.5 to +2.0) |

Rank correlation between pinball loss and holding cost at this fill rate, across the 30 methods that reach it: 0.95.
Between pinball loss and cost at the best service level, across the same methods: 0.20.

### Validation part: at a matched fill rate of 95%

| Method | Nominal level needed | Holding cost | vs TSB, negative binomial | vs best | Total cost | vs TSB, negative binomial |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.903 | **8,025 (7,475 to 8,676)** | -13.6% (-16.0 to -10.5) | – | 44,079 (40,704 to 47,973) | *-1.2% (-2.8 to +0.5)* |
| LightGBM, negative binomial + conformal, pooled | 0.903 | 8,025 (7,475 to 8,676) | -13.6% (-16.0 to -10.5) | *+0.0% (+0.0 to +0.0)* | 44,079 (40,704 to 47,973) | *-1.2% (-2.8 to +0.5)* |
| LightGBM, negative binomial + conformal, scaled | 0.903 | 8,025 (7,475 to 8,676) | -13.6% (-16.0 to -10.5) | *+0.0% (+0.0 to +0.0)* | 44,079 (40,704 to 47,973) | *-1.2% (-2.8 to +0.5)* |
| LightGBM, negative binomial + conformal, split | 0.903 | 8,056 (7,489 to 8,735) | -13.2% (-15.9 to -9.8) | *+0.4% (-0.3 to +1.2)* | 44,142 (40,732 to 47,995) | *-1.1% (-2.7 to +0.7)* |
| XGBoost, pinball loss + conformal, split | 0.905 | 8,238 (7,663 to 8,873) | -11.3% (-14.2 to -8.4) | +2.6% (+0.4 to +4.7) | 42,119 (38,579 to 46,033) | -5.6% (-7.9 to -3.2) |
| LightGBM, pinball loss + conformal, split | 0.902 | 8,238 (7,679 to 8,906) | -11.3% (-14.0 to -8.3) | +2.7% (+0.6 to +4.6) | 42,804 (39,329 to 46,685) | -4.1% (-6.3 to -1.8) |
| LightGBM, pinball loss + conformal, scaled | 0.903 | 8,271 (7,680 to 8,955) | -10.9% (-13.6 to -8.1) | +3.1% (+0.9 to +5.0) | 42,651 (39,198 to 46,506) | -4.4% (-6.4 to -2.3) |
| XGBoost, pinball loss + conformal, scaled | 0.908 | 8,277 (7,691 to 8,915) | -10.9% (-13.9 to -8.0) | +3.1% (+0.7 to +5.2) | 42,011 (38,476 to 45,884) | -5.8% (-8.1 to -3.5) |
| LightGBM, pinball loss | 0.905 | 8,279 (7,695 to 8,953) | -10.8% (-13.5 to -8.1) | +3.2% (+0.9 to +5.1) | 42,655 (39,177 to 46,508) | -4.4% (-6.4 to -2.3) |
| XGBoost, pinball loss | 0.912 | 8,286 (7,715 to 8,906) | -10.8% (-13.8 to -8.1) | +3.2% (+0.8 to +5.3) | 41,979 (38,461 to 45,877) | -5.9% (-8.2 to -3.6) |
| LightGBM, pinball loss + conformal, pooled | 0.904 | 8,291 (7,698 to 8,974) | -10.7% (-13.5 to -7.9) | +3.3% (+1.0 to +5.3) | 42,606 (39,099 to 46,472) | -4.5% (-6.5 to -2.4) |
| XGBoost, pinball loss + conformal, pooled | 0.910 | 8,326 (7,731 to 8,966) | -10.3% (-13.5 to -7.4) | +3.7% (+1.3 to +5.9) | 41,841 (38,310 to 45,757) | -6.2% (-8.5 to -3.8) |
| XGBoost, pinball loss + conformal, per item | 0.887 | 8,331 (7,799 to 8,940) | -10.3% (-12.7 to -7.8) | +3.8% (+1.3 to +5.6) | 42,629 (39,154 to 46,504) | -4.5% (-6.1 to -2.8) |
| LightGBM, negative binomial + conformal, per item | 0.899 | 8,379 (7,851 to 9,085) | -9.8% (-12.1 to -5.9) | +4.4% (+3.4 to +6.2) | 44,022 (40,697 to 47,906) | *-1.3% (-3.0 to +0.4)* |
| LightGBM, pinball loss + conformal, per item | 0.887 | 8,402 (7,835 to 9,039) | -9.5% (-11.9 to -7.0) | +4.7% (+2.1 to +6.5) | 42,744 (39,270 to 46,513) | -4.2% (-5.9 to -2.4) |
| XGBoost, pinball loss + conformal, adaptive | 0.886 | 8,434 (7,895 to 9,038) | -9.2% (-11.7 to -6.6) | +5.1% (+2.4 to +6.9) | 43,020 (39,526 to 46,892) | -3.6% (-5.2 to -1.8) |
| LightGBM, pinball loss + conformal, adaptive | 0.886 | 8,501 (7,929 to 9,144) | -8.5% (-10.8 to -5.9) | +5.9% (+3.2 to +7.8) | 43,113 (39,674 to 46,941) | -3.4% (-5.1 to -1.6) |
| Poisson regression, negative binomial + conformal, split | 0.895 | 8,580 (8,037 to 9,229) | -7.6% (-9.7 to -5.2) | +6.9% (+4.3 to +9.0) | 42,993 (39,458 to 47,043) | -3.6% (-5.0 to -2.2) |
| Poisson regression, negative binomial | 0.894 | 8,590 (8,051 to 9,227) | -7.5% (-9.6 to -5.1) | +7.0% (+4.4 to +9.0) | 42,958 (39,411 to 46,983) | -3.7% (-5.1 to -2.4) |
| Poisson regression, negative binomial + conformal, pooled | 0.894 | 8,590 (8,051 to 9,227) | -7.5% (-9.6 to -5.1) | +7.0% (+4.4 to +9.0) | 42,958 (39,411 to 46,983) | -3.7% (-5.1 to -2.4) |
| Poisson regression, negative binomial + conformal, scaled | 0.894 | 8,590 (8,051 to 9,227) | -7.5% (-9.6 to -5.1) | +7.0% (+4.4 to +9.0) | 42,958 (39,411 to 46,983) | -3.7% (-5.1 to -2.4) |
| LightGBM, negative binomial + conformal, adaptive | 0.906 | 8,590 (7,953 to 9,309) | -7.5% (-10.9 to -3.5) | +7.0% (+4.7 to +9.1) | 44,963 (41,597 to 48,678) | *+0.8% (-1.1 to +2.7)* |
| Poisson regression, negative binomial + conformal, adaptive | 0.897 | 8,910 (8,342 to 9,625) | -4.1% (-6.3 to -0.8) | +11.0% (+7.9 to +14.2) | 44,098 (40,603 to 48,059) | *-1.2% (-2.6 to +0.4)* |
| Poisson regression, negative binomial + conformal, per item | 0.890 | 8,928 (8,345 to 9,589) | -3.9% (-6.3 to -1.1) | +11.3% (+8.2 to +13.8) | 43,094 (39,618 to 47,064) | -3.4% (-4.9 to -2.0) |
| TSB, negative binomial | 0.916 | 9,287 (8,617 to 10,070) | – | +15.7% (+11.7 to +19.0) | 44,617 (41,115 to 48,675) | – |
| TSB, negative binomial + conformal, pooled | 0.916 | 9,287 (8,617 to 10,070) | *+0.0% (+0.0 to +0.0)* | +15.7% (+11.7 to +19.0) | 44,617 (41,115 to 48,675) | *+0.0% (+0.0 to +0.0)* |
| TSB, negative binomial + conformal, scaled | 0.916 | 9,287 (8,617 to 10,070) | *+0.0% (+0.0 to +0.0)* | +15.7% (+11.7 to +19.0) | 44,617 (41,115 to 48,675) | *+0.0% (+0.0 to +0.0)* |
| TSB, negative binomial + conformal, split | 0.916 | 9,287 (8,617 to 10,070) | *+0.0% (+0.0 to +0.0)* | +15.7% (+11.7 to +19.0) | 44,617 (41,115 to 48,675) | *+0.0% (+0.0 to +0.0)* |
| TSB, negative binomial + conformal, per item | 0.911 | 10,029 (9,235 to 10,905) | +8.0% (+5.7 to +10.2) | +25.0% (+19.6 to +29.8) | 44,933 (41,414 to 48,934) | *+0.7% (-0.4 to +1.8)* |
| TSB, negative binomial + conformal, adaptive | 0.915 | 10,214 (9,412 to 11,071) | +10.0% (+7.5 to +12.4) | +27.3% (+21.7 to +32.1) | 45,918 (42,328 to 49,894) | +2.9% (+1.6 to +4.3) |

Rank correlation between pinball loss and holding cost at this fill rate, across the 30 methods that reach it: 0.96.
Between pinball loss and cost at the best service level, across the same methods: 0.20.

### Validation part: conformal calibration against the base method

| Method | Coverage gap of the base | Coverage gap | Change | Pinball loss vs base | Total cost vs base | Stock for a 90% fill rate vs base | Stock for a 95% fill rate vs base |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial + conformal, pooled | 3.54 | 3.54 | no change | no change | no change | no change | no change |
| TSB, negative binomial + conformal, scaled | 3.54 | 3.54 | no change | no change | no change | no change | no change |
| TSB, negative binomial + conformal, per item | 3.54 | 4.58 | +1.04 (+0.94 to +1.15) | +3.9% (+3.4 to +4.4) | *-1.9% (-4.2 to +0.3)* | +3.7% (+2.5 to +4.9) | +8.0% (+5.7 to +10.2) |
| TSB, negative binomial + conformal, adaptive | 3.54 | 3.10 | -0.44 (-0.63 to -0.25) | +4.7% (+4.2 to +5.2) | +3.1% (+0.5 to +5.6) | +3.8% (+2.6 to +5.0) | +10.0% (+7.5 to +12.4) |
| TSB, negative binomial + conformal, split | 3.54 | 3.54 | no change | no change | no change | no change | no change |
| Poisson regression, negative binomial + conformal, pooled | 4.65 | 4.65 | no change | no change | no change | no change | no change |
| Poisson regression, negative binomial + conformal, scaled | 4.65 | 4.65 | no change | no change | no change | no change | no change |
| Poisson regression, negative binomial + conformal, per item | 4.65 | 5.09 | +0.44 (+0.32 to +0.57) | +2.4% (+2.0 to +2.9) | *-1.1% (-3.3 to +1.4)* | +1.3% (+0.1 to +2.6) | +3.9% (+2.7 to +5.2) |
| Poisson regression, negative binomial + conformal, adaptive | 4.65 | 2.98 | -1.68 (-1.90 to -1.45) | +3.6% (+3.1 to +4.1) | +3.3% (+0.6 to +6.2) | *+0.2% (-1.0 to +1.8)* | +3.7% (+2.5 to +6.2) |
| Poisson regression, negative binomial + conformal, split | 4.65 | 4.59 | -0.06 (-0.09 to -0.03) | -0.1% (-0.1 to -0.0) | +0.5% (+0.1 to +0.9) | *-0.1% (-0.3 to +0.1)* | *-0.1% (-0.3 to +0.2)* |
| LightGBM, negative binomial + conformal, pooled | 4.59 | 4.59 | no change | no change | no change | no change | no change |
| LightGBM, negative binomial + conformal, scaled | 4.59 | 4.59 | no change | no change | no change | no change | no change |
| LightGBM, negative binomial + conformal, per item | 4.59 | 5.18 | +0.59 (+0.48 to +0.71) | +3.2% (+2.8 to +3.5) | -2.2% (-4.0 to -0.1) | +2.6% (+1.6 to +3.6) | +4.4% (+3.4 to +6.2) |
| LightGBM, negative binomial + conformal, adaptive | 4.59 | 3.39 | -1.20 (-1.44 to -0.96) | +4.3% (+3.9 to +4.8) | +3.7% (+1.5 to +6.2) | +3.3% (+2.2 to +4.3) | +7.0% (+4.7 to +9.1) |
| LightGBM, negative binomial + conformal, split | 4.59 | 4.57 | *-0.01 (-0.06 to +0.03)* | *+0.2% (-0.0 to +0.5)* | *+0.1% (-0.9 to +1.0)* | *+0.3% (-0.4 to +1.0)* | *+0.4% (-0.3 to +1.2)* |
| LightGBM, pinball loss + conformal, pooled | 1.57 | 1.48 | -0.09 (-0.13 to -0.02) | -0.0% (-0.0 to -0.0) | -5.2% (-6.0 to -4.5) | *-0.0% (-0.0 to +0.0)* | *+0.1% (-0.0 to +0.5)* |
| LightGBM, pinball loss + conformal, scaled | 1.57 | 1.48 | -0.09 (-0.14 to -0.02) | -0.0% (-0.1 to -0.0) | -7.5% (-8.4 to -6.6) | *-0.0% (-0.0 to +0.0)* | *-0.1% (-0.3 to +0.1)* |
| LightGBM, pinball loss + conformal, per item | 1.57 | 2.25 | +0.69 (+0.54 to +0.83) | +2.4% (+2.0 to +2.8) | -15.1% (-17.5 to -12.8) | +1.7% (+0.8 to +2.7) | *+1.5% (-0.1 to +2.8)* |
| LightGBM, pinball loss + conformal, adaptive | 1.57 | 1.84 | +0.28 (+0.07 to +0.47) | +3.5% (+3.1 to +4.0) | -13.6% (-16.2 to -11.0) | +2.0% (+1.0 to +3.1) | +2.7% (+0.9 to +4.1) |
| LightGBM, pinball loss + conformal, split | 1.57 | 1.55 | *-0.01 (-0.11 to +0.07)* | *+0.0% (-0.1 to +0.2)* | -8.5% (-10.0 to -6.9) | *+0.0% (-0.5 to +0.5)* | *-0.5% (-1.3 to +0.5)* |
| XGBoost, pinball loss + conformal, pooled | 1.18 | 0.80 | -0.39 (-0.45 to -0.25) | -0.0% (-0.1 to -0.0) | -4.6% (-5.4 to -3.9) | -0.3% (-0.5 to -0.1) | +0.5% (+0.1 to +0.9) |
| XGBoost, pinball loss + conformal, scaled | 1.18 | 0.89 | -0.29 (-0.36 to -0.15) | -0.0% (-0.1 to -0.0) | -7.2% (-8.2 to -6.2) | *+0.0% (-0.1 to +0.2)* | *-0.1% (-0.5 to +0.2)* |
| XGBoost, pinball loss + conformal, per item | 1.18 | 2.22 | +1.04 (+0.85 to +1.21) | +2.1% (+1.5 to +2.6) | -16.8% (-19.7 to -13.8) | *+1.0% (-0.1 to +1.9)* | *+0.6% (-1.0 to +2.2)* |
| XGBoost, pinball loss + conformal, adaptive | 1.18 | 1.83 | +0.65 (+0.42 to +0.86) | +3.2% (+2.6 to +3.8) | -15.6% (-19.1 to -12.1) | +1.5% (+0.4 to +2.4) | +1.8% (+0.2 to +3.5) |
| XGBoost, pinball loss + conformal, split | 1.18 | 1.00 | -0.19 (-0.34 to -0.05) | *+0.2% (-0.1 to +0.4)* | -8.7% (-10.5 to -7.2) | *+0.0% (-0.7 to +0.7)* | *-0.6% (-1.4 to +0.3)* |

### Validation part: fill rate by service level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, pinball loss + conformal, per item | 86.9% | 89.1% | 91.4% | 93.6% | 95.5% | 97.8% |
| LightGBM, pinball loss + conformal, per item | 87.0% | 89.1% | 91.4% | 93.6% | 95.5% | 97.8% |
| XGBoost, pinball loss + conformal, adaptive | 86.4% | 88.9% | 91.2% | 93.4% | 95.6% | 97.9% |
| LightGBM, pinball loss + conformal, adaptive | 86.5% | 89.0% | 91.2% | 93.4% | 95.6% | 97.8% |
| Poisson regression, negative binomial + conformal, per item | 85.7% | 88.2% | 90.8% | 93.3% | 95.4% | 97.8% |
| Poisson regression, negative binomial | 84.5% | 87.4% | 90.2% | 92.8% | 95.3% | 97.6% |
| Poisson regression, negative binomial + conformal, pooled | 84.5% | 87.4% | 90.2% | 92.8% | 95.3% | 97.6% |
| Poisson regression, negative binomial + conformal, scaled | 84.5% | 87.4% | 90.2% | 92.8% | 95.3% | 97.6% |
| Poisson regression, negative binomial + conformal, split | 84.4% | 87.3% | 90.1% | 92.8% | 95.2% | 97.5% |
| LightGBM, pinball loss + conformal, split | 85.8% | 88.3% | 90.5% | 92.7% | 94.9% | 97.4% |
| XGBoost, pinball loss + conformal, split | 84.8% | 87.5% | 89.9% | 92.1% | 94.7% | 97.2% |
| Poisson regression, negative binomial + conformal, adaptive | 84.1% | 87.1% | 89.9% | 92.6% | 95.2% | 97.7% |
| LightGBM, pinball loss + conformal, scaled | 85.8% | 88.3% | 90.6% | 92.7% | 94.8% | 97.3% |
| LightGBM, negative binomial + conformal, per item | 85.1% | 87.6% | 90.2% | 92.8% | 95.0% | 97.5% |
| XGBoost, pinball loss + conformal, scaled | 84.8% | 87.6% | 89.9% | 92.2% | 94.6% | 97.1% |
| LightGBM, pinball loss + conformal, pooled | 85.8% | 88.3% | 90.6% | 92.7% | 94.8% | 97.1% |
| LightGBM, negative binomial | 84.1% | 86.9% | 89.6% | 92.3% | 94.9% | 97.3% |
| LightGBM, negative binomial + conformal, pooled | 84.1% | 86.9% | 89.6% | 92.3% | 94.9% | 97.3% |
| LightGBM, negative binomial + conformal, scaled | 84.1% | 86.9% | 89.6% | 92.3% | 94.9% | 97.3% |
| LightGBM, negative binomial + conformal, split | 84.0% | 86.8% | 89.6% | 92.3% | 94.9% | 97.3% |
| XGBoost, pinball loss + conformal, pooled | 84.9% | 87.6% | 89.9% | 92.2% | 94.5% | 96.9% |
| LightGBM, negative binomial + conformal, adaptive | 83.4% | 86.4% | 89.3% | 92.0% | 94.7% | 97.3% |
| LightGBM, pinball loss | 85.8% | 88.3% | 90.6% | 92.7% | 94.8% | 96.9% |
| XGBoost, pinball loss | 85.0% | 87.8% | 90.1% | 92.3% | 94.4% | 96.7% |
| TSB, negative binomial + conformal, per item | 82.9% | 85.8% | 88.9% | 91.9% | 94.4% | 97.2% |
| TSB, negative binomial | 81.6% | 84.8% | 88.0% | 91.1% | 94.1% | 96.9% |
| TSB, negative binomial + conformal, pooled | 81.6% | 84.8% | 88.0% | 91.1% | 94.1% | 96.9% |
| TSB, negative binomial + conformal, scaled | 81.6% | 84.8% | 88.0% | 91.1% | 94.1% | 96.9% |
| TSB, negative binomial + conformal, split | 81.6% | 84.8% | 88.0% | 91.1% | 94.1% | 96.9% |
| TSB, negative binomial + conformal, adaptive | 81.3% | 84.7% | 88.0% | 91.1% | 94.1% | 97.1% |

### Validation part: total cost by service level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, pinball loss + conformal, per item | 96,362 | 81,610 | 66,280 | 51,649 | 39,438 | 26,245 |
| LightGBM, pinball loss + conformal, per item | 95,778 | 81,343 | 66,239 | 51,477 | 39,587 | 26,502 |
| XGBoost, pinball loss + conformal, adaptive | 100,240 | 83,020 | 67,574 | 53,181 | 39,126 | 26,624 |
| LightGBM, pinball loss + conformal, adaptive | 99,835 | 82,815 | 67,690 | 53,019 | 39,362 | 26,991 |
| Poisson regression, negative binomial + conformal, per item | 105,334 | 87,890 | 70,150 | 53,620 | 40,580 | 27,621 |
| Poisson regression, negative binomial | 113,455 | 93,646 | 74,674 | 56,908 | 41,160 | 27,916 |
| Poisson regression, negative binomial + conformal, pooled | 113,455 | 93,646 | 74,674 | 56,908 | 41,160 | 27,916 |
| Poisson regression, negative binomial + conformal, scaled | 113,455 | 93,646 | 74,674 | 56,908 | 41,160 | 27,916 |
| Poisson regression, negative binomial + conformal, split | 114,345 | 94,410 | 75,247 | 57,384 | 41,387 | 28,046 |
| LightGBM, pinball loss + conformal, split | 104,109 | 87,087 | 71,851 | 57,761 | 43,491 | 28,563 |
| XGBoost, pinball loss + conformal, split | 110,463 | 91,914 | 75,715 | 60,614 | 43,754 | 28,788 |
| Poisson regression, negative binomial + conformal, adaptive | 119,384 | 97,461 | 77,996 | 59,845 | 43,068 | 28,840 |
| LightGBM, pinball loss + conformal, scaled | 104,099 | 86,732 | 71,707 | 57,437 | 43,623 | 28,886 |
| LightGBM, negative binomial + conformal, per item | 112,697 | 94,531 | 76,147 | 58,465 | 43,868 | 29,081 |
| XGBoost, pinball loss + conformal, scaled | 109,814 | 91,374 | 75,400 | 60,231 | 44,392 | 29,274 |
| LightGBM, pinball loss + conformal, pooled | 104,099 | 86,734 | 71,705 | 57,426 | 43,709 | 29,589 |
| LightGBM, negative binomial | 120,033 | 100,007 | 80,748 | 62,202 | 44,911 | 29,722 |
| LightGBM, negative binomial + conformal, pooled | 120,033 | 100,007 | 80,748 | 62,202 | 44,911 | 29,722 |
| LightGBM, negative binomial + conformal, scaled | 120,033 | 100,007 | 80,748 | 62,202 | 44,911 | 29,722 |
| LightGBM, negative binomial + conformal, split | 120,508 | 100,368 | 81,075 | 62,328 | 45,064 | 29,741 |
| XGBoost, pinball loss + conformal, pooled | 109,564 | 91,399 | 75,618 | 60,474 | 44,641 | 30,083 |
| LightGBM, negative binomial + conformal, adaptive | 126,494 | 104,304 | 84,237 | 65,136 | 46,783 | 30,834 |
| LightGBM, pinball loss | 104,099 | 86,733 | 71,704 | 57,416 | 43,892 | 31,223 |
| XGBoost, pinball loss | 108,581 | 90,084 | 74,302 | 59,580 | 45,354 | 31,545 |
| TSB, negative binomial + conformal, per item | 126,556 | 106,179 | 84,868 | 64,412 | 48,502 | 32,235 |
| TSB, negative binomial | 135,466 | 113,080 | 91,197 | 70,010 | 50,195 | 32,861 |
| TSB, negative binomial + conformal, pooled | 135,466 | 113,080 | 91,197 | 70,010 | 50,195 | 32,861 |
| TSB, negative binomial + conformal, scaled | 135,466 | 113,080 | 91,197 | 70,010 | 50,195 | 32,861 |
| TSB, negative binomial + conformal, split | 135,466 | 113,080 | 91,197 | 70,010 | 50,195 | 32,861 |
| TSB, negative binomial + conformal, adaptive | 139,480 | 115,158 | 92,393 | 71,187 | 51,068 | 33,865 |

### Validation part: coverage by quantile level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, pinball loss + conformal, per item | 74.4% | 78.2% | 82.5% | 87.0% | 90.8% | 95.5% |
| LightGBM, pinball loss + conformal, per item | 74.4% | 78.3% | 82.6% | 87.0% | 90.8% | 95.5% |
| XGBoost, pinball loss + conformal, adaptive | 73.3% | 77.8% | 82.1% | 86.5% | 90.9% | 95.4% |
| LightGBM, pinball loss + conformal, adaptive | 73.3% | 77.8% | 82.1% | 86.5% | 90.9% | 95.4% |
| Poisson regression, negative binomial + conformal, per item | 78.7% | 82.4% | 86.0% | 89.5% | 92.6% | 96.3% |
| Poisson regression, negative binomial | 78.1% | 81.8% | 85.4% | 89.1% | 92.6% | 96.0% |
| Poisson regression, negative binomial + conformal, pooled | 78.1% | 81.8% | 85.4% | 89.1% | 92.6% | 96.0% |
| Poisson regression, negative binomial + conformal, scaled | 78.1% | 81.8% | 85.4% | 89.1% | 92.6% | 96.0% |
| Poisson regression, negative binomial + conformal, split | 78.0% | 81.7% | 85.4% | 89.0% | 92.5% | 96.0% |
| LightGBM, pinball loss + conformal, split | 73.1% | 77.7% | 81.9% | 86.0% | 90.4% | 95.3% |
| XGBoost, pinball loss + conformal, split | 72.3% | 76.7% | 81.0% | 85.4% | 90.3% | 95.3% |
| Poisson regression, negative binomial + conformal, adaptive | 74.8% | 79.4% | 83.6% | 87.6% | 91.6% | 95.7% |
| LightGBM, pinball loss + conformal, scaled | 73.0% | 77.7% | 81.8% | 86.0% | 90.3% | 95.1% |
| LightGBM, negative binomial + conformal, per item | 78.7% | 82.4% | 86.1% | 89.7% | 92.8% | 96.4% |
| XGBoost, pinball loss + conformal, scaled | 72.3% | 76.7% | 80.9% | 85.3% | 90.1% | 95.1% |
| LightGBM, pinball loss + conformal, pooled | 73.0% | 77.7% | 81.8% | 86.0% | 90.3% | 95.1% |
| LightGBM, negative binomial | 77.8% | 81.7% | 85.3% | 89.0% | 92.6% | 96.1% |
| LightGBM, negative binomial + conformal, pooled | 77.8% | 81.7% | 85.3% | 89.0% | 92.6% | 96.1% |
| LightGBM, negative binomial + conformal, scaled | 77.8% | 81.7% | 85.3% | 89.0% | 92.6% | 96.1% |
| LightGBM, negative binomial + conformal, split | 77.8% | 81.6% | 85.3% | 89.0% | 92.6% | 96.1% |
| XGBoost, pinball loss + conformal, pooled | 72.2% | 76.5% | 80.7% | 85.2% | 90.1% | 95.1% |
| LightGBM, negative binomial + conformal, adaptive | 75.4% | 80.0% | 84.1% | 88.1% | 92.0% | 95.8% |
| LightGBM, pinball loss | 73.0% | 77.7% | 81.8% | 86.0% | 90.2% | 94.3% |
| XGBoost, pinball loss | 72.6% | 77.0% | 81.2% | 85.5% | 89.8% | 94.4% |
| TSB, negative binomial + conformal, per item | 77.8% | 81.5% | 85.4% | 89.2% | 92.5% | 96.1% |
| TSB, negative binomial | 76.4% | 80.3% | 84.2% | 88.0% | 91.8% | 95.5% |
| TSB, negative binomial + conformal, pooled | 76.4% | 80.3% | 84.2% | 88.0% | 91.8% | 95.5% |
| TSB, negative binomial + conformal, scaled | 76.4% | 80.3% | 84.2% | 88.0% | 91.8% | 95.5% |
| TSB, negative binomial + conformal, split | 76.4% | 80.3% | 84.2% | 88.0% | 91.8% | 95.5% |
| TSB, negative binomial + conformal, adaptive | 75.2% | 79.5% | 83.7% | 87.7% | 91.8% | 95.7% |

## Chosen hyperparameters

| Method | Setting |
|---|---|
| Poisson regression, negative binomial | `alpha` 1e-06 |
| LightGBM, negative binomial | `colsample_bytree` 0.9066, `learning_rate` 0.03722, `min_child_samples` 50, `n_estimators` 500, `num_leaves` 127, `reg_lambda` 44.77, `subsample` 0.5083, `tweedie_variance_power` 1.3836 |
| LightGBM, pinball loss | `colsample_bytree` 0.6945, `learning_rate` 0.09696, `min_child_samples` 200, `n_estimators` 300, `num_leaves` 255, `reg_lambda` 0.0347, `subsample` 0.8442 |
| XGBoost, pinball loss | `colsample_bytree` 0.7627, `learning_rate` 0.1224, `max_depth` 10, `min_child_weight` 2.161, `n_estimators` 500, `reg_lambda` 0.1742, `subsample` 0.8607 |
