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
  where it is lowest for that method. Holding costs 0.015 of the price per unit and day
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

![Model comparison on the test period](figures/model_comparison.png)

## Validation part

Resampled from 1,437 items and 44 blocks of days. With few blocks an interval is itself
uncertain, so read it as a rough range.

| Method | Pinball loss | vs TSB, negative binomial | vs best | Total cost | at level | vs TSB, negative binomial | vs best | Fill rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.8514 (0.8053 to 0.9029) | -13.4% (-15.1 to -11.8) | *+0.0% (-0.3 to +0.4)* | **153,495 (144,495 to 163,308)** | 0.85 | -7.8% (-9.5 to -6.1) | – | 92.3% (91.8 to 92.8) |
| XGBoost, negative binomial | **0.8510 (0.8041 to 0.9025)** | -13.4% (-15.0 to -11.9) | – | 153,559 (144,479 to 163,619) | 0.85 | -7.8% (-9.5 to -5.9) | *+0.0% (-0.4 to +0.5)* | 92.2% (91.7 to 92.7) |
| LightGBM, pinball loss + conformal, scaled | 0.8519 (0.8047 to 0.9031) | -13.3% (-15.0 to -11.8) | *+0.1% (-0.5 to +0.7)* | 153,646 (144,515 to 163,253) | 0.85 | -7.7% (-9.4 to -6.1) | *+0.1% (-0.7 to +0.8)* | 92.7% (92.2 to 93.1) |
| LightGBM, pinball loss | 0.8523 (0.8049 to 0.9035) | -13.3% (-15.0 to -11.7) | *+0.1% (-0.5 to +0.7)* | 153,659 (144,521 to 163,267) | 0.85 | -7.7% (-9.4 to -6.1) | *+0.1% (-0.7 to +0.9)* | 92.7% (92.2 to 93.1) |
| XGBoost, pinball loss | 0.8568 (0.8086 to 0.9096) | -12.8% (-14.5 to -11.3) | +0.7% (+0.1 to +1.2) | 153,664 (144,520 to 163,585) | 0.85 | -7.7% (-9.5 to -6.0) | *+0.1% (-0.7 to +0.9)* | 92.3% (91.7 to 92.7) |
| XGBoost, pinball loss + conformal, scaled | 0.8564 (0.8083 to 0.9090) | -12.8% (-14.5 to -11.3) | +0.6% (+0.1 to +1.2) | 153,819 (144,707 to 163,763) | 0.85 | -7.6% (-9.4 to -5.9) | *+0.2% (-0.6 to +1.0)* | 92.2% (91.7 to 92.7) |
| Random forest, negative binomial | 0.8718 (0.8225 to 0.9250) | -11.3% (-12.9 to -9.8) | +2.4% (+1.7 to +3.3) | 154,953 (145,709 to 164,932) | 0.85 | -7.0% (-8.5 to -5.5) | +0.9% (+0.2 to +1.7) | 92.1% (91.5 to 92.6) |
| Neural network, negative binomial | 0.8889 (0.8399 to 0.9416) | -9.5% (-11.3 to -7.9) | +4.5% (+3.6 to +5.4) | 157,211 (148,202 to 167,369) | 0.85 | -5.6% (-7.6 to -3.7) | +2.4% (+1.5 to +3.4) | 92.5% (91.9 to 93.0) |
| Poisson regression, negative binomial | 0.9124 (0.8602 to 0.9698) | -7.2% (-8.6 to -5.8) | +7.2% (+6.3 to +8.2) | 158,622 (149,493 to 168,592) | 0.85 | -4.7% (-6.3 to -3.3) | +3.3% (+2.2 to +4.4) | 92.8% (92.3 to 93.3) |
| TSB, negative binomial | 0.9827 (0.9201 to 1.0507) | – | +15.5% (+13.5 to +17.6) | 166,528 (155,875 to 178,320) | 0.85 | – | +8.5% (+6.5 to +10.5) | 91.1% (90.4 to 91.7) |
| TSB, negative binomial + conformal, scaled | 0.9827 (0.9201 to 1.0507) | *+0.0% (+0.0 to +0.0)* | +15.5% (+13.5 to +17.6) | 166,528 (155,875 to 178,320) | 0.85 | *+0.0% (+0.0 to +0.0)* | +8.5% (+6.5 to +10.5) | 91.1% (90.4 to 91.7) |
| Moving average, textbook normal | 1.0391 (0.9700 to 1.1147) | +5.7% (+4.4 to +7.2) | +22.1% (+19.4 to +25.0) | 166,762 (156,127 to 178,412) | 0.9 | *+0.1% (-1.1 to +1.5)* | +8.6% (+6.6 to +10.7) | 92.3% (91.6 to 92.8) |
| Moving average, normal on own errors | 1.0401 (0.9723 to 1.1129) | +5.8% (+4.4 to +7.4) | +22.2% (+19.6 to +25.1) | 166,865 (156,099 to 178,968) | 0.85 | *+0.2% (-0.9 to +1.3)* | +8.7% (+6.6 to +10.9) | 91.8% (91.2 to 92.4) |
| Ridge regression, negative binomial | 0.9671 (0.9069 to 1.0301) | -1.6% (-2.6 to -0.7) | +13.6% (+12.0 to +15.4) | 166,878 (156,717 to 178,309) | 0.85 | *+0.2% (-1.0 to +1.5)* | +8.7% (+7.2 to +10.3) | 91.9% (91.4 to 92.4) |
| Lasso regression, negative binomial | 0.9632 (0.9065 to 1.0246) | -2.0% (-3.1 to -1.0) | +13.2% (+11.9 to +14.6) | 168,232 (158,405 to 179,108) | 0.85 | *+1.0% (-0.2 to +2.2)* | +9.6% (+8.3 to +10.8) | 92.2% (91.7 to 92.7) |
| Moving average, neg. binomial, weekday index | 1.0141 (0.9460 to 1.0909) | +3.2% (+1.5 to +5.0) | +19.2% (+16.1 to +22.5) | 168,507 (157,175 to 181,112) | 0.85 | *+1.2% (-0.5 to +2.6)* | +9.8% (+7.2 to +12.5) | 90.7% (89.9 to 91.5) |
| Empirical quantile | 1.0943 (1.0202 to 1.1746) | +11.4% (+8.9 to +13.9) | +28.6% (+24.9 to +32.3) | 169,375 (158,641 to 181,168) | 0.9 | +1.7% (+0.3 to +3.3) | +10.3% (+7.9 to +12.7) | 91.6% (90.8 to 92.2) |
| Moving average, negative binomial | 1.0455 (0.9725 to 1.1255) | +6.4% (+5.0 to +7.9) | +22.9% (+19.7 to +26.3) | 171,633 (160,218 to 184,422) | 0.9 | +3.1% (+1.6 to +4.5) | +11.8% (+9.3 to +14.5) | 93.2% (92.6 to 93.7) |
| Moving average, Poisson | 1.0883 (1.0045 to 1.1822) | +10.7% (+8.2 to +13.4) | +27.9% (+23.7 to +32.5) | 171,644 (159,742 to 185,331) | 0.95 | +3.1% (+1.2 to +5.1) | +11.8% (+9.1 to +14.9) | 89.3% (88.4 to 90.1) |
| Croston, negative binomial | 1.2567 (1.1663 to 1.3539) | +27.9% (+23.4 to +32.8) | +47.7% (+41.8 to +54.5) | 186,571 (173,360 to 201,439) | 0.85 | +12.0% (+9.0 to +15.9) | +21.5% (+17.6 to +25.9) | 89.4% (88.6 to 90.2) |
| Seasonal naive, own errors | 1.1205 (1.0544 to 1.1918) | +14.0% (+12.2 to +15.7) | +31.7% (+29.9 to +33.5) | 189,666 (177,448 to 203,458) | 0.85 | +13.9% (+12.1 to +15.7) | +23.6% (+21.4 to +25.9) | 92.2% (91.5 to 92.9) |

Rank correlation between pinball loss and cost across these methods: 0.95.

### Validation part: at a matched fill rate of 90%

| Method | Nominal level needed | Holding cost | vs TSB, negative binomial | vs best | Total cost | vs TSB, negative binomial |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.807 | **85,487 (79,502 to 92,672)** | -12.6% (-14.9 to -10.0) | – | 157,957 (148,603 to 168,293) | -6.4% (-7.9 to -4.9) |
| XGBoost, negative binomial | 0.810 | 85,584 (79,556 to 92,739) | -12.5% (-14.9 to -9.8) | *+0.1% (-0.6 to +0.8)* | 157,855 (148,482 to 168,171) | -6.5% (-8.0 to -4.9) |
| Random forest, negative binomial | 0.811 | 86,891 (80,488 to 94,682) | -11.1% (-13.4 to -8.8) | +1.6% (+0.5 to +2.8) | 159,056 (149,308 to 169,551) | -5.8% (-7.1 to -4.5) |
| LightGBM, pinball loss + conformal, scaled | 0.787 | 88,126 (82,048 to 95,538) | -9.9% (-12.3 to -7.5) | +3.1% (+1.7 to +4.4) | 157,814 (148,101 to 168,419) | -6.5% (-8.0 to -5.1) |
| LightGBM, pinball loss | 0.787 | 88,129 (82,049 to 95,539) | -9.9% (-12.3 to -7.5) | +3.1% (+1.7 to +4.4) | 157,816 (148,102 to 168,420) | -6.5% (-8.0 to -5.1) |
| XGBoost, pinball loss | 0.798 | 88,521 (82,633 to 95,817) | -9.5% (-12.1 to -6.7) | +3.5% (+2.2 to +5.1) | 157,511 (148,011 to 168,220) | -6.7% (-8.2 to -5.1) |
| XGBoost, pinball loss + conformal, scaled | 0.802 | 88,543 (82,656 to 95,841) | -9.4% (-12.0 to -6.7) | +3.6% (+2.2 to +5.1) | 157,502 (148,049 to 168,234) | -6.7% (-8.2 to -5.1) |
| Neural network, negative binomial | 0.803 | 89,415 (83,355 to 96,630) | -8.5% (-11.2 to -5.5) | +4.6% (+3.3 to +6.2) | 161,189 (151,802 to 172,123) | -4.5% (-6.1 to -2.7) |
| Poisson regression, negative binomial | 0.797 | 92,559 (86,655 to 99,699) | -5.3% (-7.9 to -2.7) | +8.3% (+6.3 to +10.3) | 162,247 (152,591 to 172,693) | -3.9% (-5.3 to -2.5) |
| TSB, negative binomial | 0.832 | 97,762 (90,447 to 106,736) | – | +14.4% (+11.1 to +17.6) | 168,794 (157,852 to 180,951) | – |
| TSB, negative binomial + conformal, scaled | 0.832 | 97,762 (90,447 to 106,736) | *+0.0% (+0.0 to +0.0)* | +14.4% (+11.1 to +17.6) | 168,794 (157,852 to 180,951) | *+0.0% (+0.0 to +0.0)* |
| Moving average, neg. binomial, weekday index | 0.838 | 98,171 (89,583 to 108,866) | *+0.4% (-2.2 to +2.9)* | +14.8% (+10.7 to +19.3) | 169,949 (158,496 to 182,622) | *+0.7% (-0.6 to +2.0)* |
| Moving average, normal on own errors | 0.804 | 99,016 (91,592 to 108,204) | *+1.3% (-0.2 to +3.0)* | +15.8% (+12.4 to +19.3) | 169,052 (158,264 to 181,412) | *+0.2% (-0.7 to +1.2)* |
| Moving average, textbook normal | 0.845 | 99,467 (92,247 to 108,393) | *+1.7% (-0.0 to +3.7)* | +16.4% (+12.8 to +19.8) | 168,958 (158,149 to 181,228) | *+0.1% (-0.8 to +1.2)* |
| Moving average, negative binomial | 0.851 | 99,966 (92,110 to 110,269) | +2.3% (+0.8 to +4.5) | +16.9% (+13.3 to +21.3) | 171,741 (160,703 to 184,906) | +1.7% (+1.0 to +3.0) |
| Ridge regression, negative binomial | 0.817 | 100,506 (93,925 to 108,249) | +2.8% (+0.6 to +5.0) | +17.6% (+14.7 to +20.5) | 169,559 (159,086 to 181,364) | *+0.5% (-0.7 to +1.6)* |
| Empirical quantile | 0.876 | 100,537 (92,655 to 109,936) | +2.8% (+0.3 to +5.4) | +17.6% (+13.2 to +21.5) | 172,105 (161,101 to 184,337) | +2.0% (+0.7 to +3.4) |
| Lasso regression, negative binomial | 0.810 | 101,870 (95,234 to 109,789) | +4.2% (+1.9 to +6.3) | +19.2% (+16.7 to +21.5) | 171,027 (160,750 to 182,249) | +1.3% (+0.1 to +2.5) |
| Croston, negative binomial | 0.858 | 114,497 (103,781 to 127,208) | +17.1% (+12.0 to +23.9) | +33.9% (+27.1 to +41.8) | 186,818 (173,546 to 201,935) | +10.7% (+7.4 to +14.7) |
| Seasonal naive, own errors | 0.806 | 120,131 (110,794 to 131,193) | +22.9% (+20.2 to +25.7) | +40.5% (+36.9 to +44.1) | 191,227 (178,848 to 205,129) | +13.3% (+11.6 to +15.0) |
| Moving average, Poisson |  | outside the sweep (inside it in 5% of replicates) |  |  |  |  |

Rank correlation between pinball loss and holding cost at this fill rate, across the 20 methods that reach it: 0.89.
Between pinball loss and cost at the best service level, across the same methods: 0.95.

### Validation part: at a matched fill rate of 95%

| Method | Nominal level needed | Holding cost | vs TSB, negative binomial | vs best | Total cost | vs TSB, negative binomial |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.903 | **120,380 (112,127 to 130,147)** | -13.6% (-16.0 to -10.5) | – | 156,433 (147,119 to 167,280) | -10.4% (-12.4 to -7.9) |
| XGBoost, negative binomial | 0.904 | 120,892 (112,193 to 131,065) | -13.2% (-15.8 to -10.0) | *+0.4% (-0.6 to +1.4)* | 156,956 (147,093 to 167,856) | -10.1% (-12.3 to -7.5) |
| Random forest, negative binomial | 0.906 | 122,830 (113,958 to 133,354) | -11.8% (-14.1 to -9.4) | +2.0% (+0.3 to +3.4) | 158,644 (148,841 to 169,454) | -9.2% (-10.9 to -7.3) |
| LightGBM, pinball loss + conformal, scaled | 0.903 | 124,058 (115,198 to 134,322) | -10.9% (-13.6 to -8.1) | +3.1% (+0.9 to +5.0) | 158,439 (148,665 to 169,431) | -9.3% (-11.3 to -7.2) |
| XGBoost, pinball loss + conformal, scaled | 0.908 | 124,148 (115,361 to 133,727) | -10.9% (-13.9 to -8.0) | +3.1% (+0.7 to +5.2) | 157,882 (148,081 to 168,354) | -9.6% (-11.9 to -7.5) |
| LightGBM, pinball loss | 0.905 | 124,189 (115,430 to 134,301) | -10.8% (-13.5 to -8.1) | +3.2% (+0.9 to +5.1) | 158,564 (148,721 to 169,392) | -9.2% (-11.2 to -7.1) |
| XGBoost, pinball loss | 0.912 | 124,288 (115,728 to 133,593) | -10.8% (-13.8 to -8.1) | +3.2% (+0.8 to +5.3) | 157,980 (148,200 to 168,428) | -9.5% (-11.8 to -7.5) |
| Neural network, negative binomial | 0.900 | 124,378 (116,687 to 134,567) | -10.7% (-13.0 to -7.5) | +3.3% (+1.9 to +5.2) | 159,990 (150,856 to 171,065) | -8.4% (-10.2 to -5.8) |
| Poisson regression, negative binomial | 0.894 | 128,844 (120,765 to 138,402) | -7.5% (-9.6 to -5.1) | +7.0% (+4.4 to +9.0) | 163,212 (153,740 to 173,845) | -6.5% (-8.2 to -4.7) |
| Moving average, normal on own errors | 0.928 | 138,807 (128,716 to 150,589) | *-0.4% (-2.1 to +1.5)* | +15.3% (+11.1 to +19.0) | 173,602 (162,434 to 186,205) | *-0.6% (-2.0 to +0.8)* |
| Ridge regression, negative binomial | 0.906 | 139,078 (129,494 to 149,435) | *-0.2% (-2.2 to +2.0)* | +15.5% (+12.0 to +18.7) | 172,991 (162,187 to 184,567) | *-0.9% (-2.5 to +0.6)* |
| TSB, negative binomial | 0.916 | 139,299 (129,248 to 151,053) | – | +15.7% (+11.7 to +19.0) | 174,630 (163,476 to 187,030) | – |
| TSB, negative binomial + conformal, scaled | 0.916 | 139,299 (129,248 to 151,053) | *+0.0% (+0.0 to +0.0)* | +15.7% (+11.7 to +19.0) | 174,630 (163,476 to 187,030) | *+0.0% (+0.0 to +0.0)* |
| Lasso regression, negative binomial | 0.902 | 139,717 (130,946 to 150,374) | *+0.3% (-1.5 to +2.6)* | +16.1% (+13.0 to +18.9) | 173,867 (163,736 to 185,226) | *-0.4% (-1.9 to +1.3)* |
| Moving average, neg. binomial, weekday index | 0.922 | 143,296 (131,389 to 157,087) | +2.9% (+0.2 to +5.3) | +19.0% (+14.0 to +23.4) | 178,934 (166,301 to 193,169) | +2.5% (+0.5 to +4.3) |
| Moving average, negative binomial | 0.928 | 145,962 (134,825 to 158,865) | +4.8% (+3.0 to +6.7) | +21.3% (+16.6 to +25.4) | 181,769 (169,425 to 195,223) | +4.1% (+2.8 to +5.5) |
| Seasonal naive, own errors | 0.913 | 163,536 (150,717 to 177,997) | +17.4% (+14.6 to +20.1) | +35.8% (+30.8 to +40.0) | 199,059 (185,503 to 214,110) | +14.0% (+11.9 to +16.0) |
| Croston, negative binomial | 0.929 | 165,049 (150,006 to 182,443) | +18.5% (+13.3 to +24.6) | +37.1% (+29.6 to +45.0) | 201,205 (185,192 to 219,604) | +15.2% (+11.0 to +20.3) |
| Empirical quantile |  | outside the sweep (inside it in 38% of replicates) |  |  |  |  |
| Moving average, textbook normal |  | outside the sweep (inside it in 3% of replicates) |  |  |  |  |
| Moving average, Poisson |  | outside the sweep (inside it in 0% of replicates) |  |  |  |  |

Rank correlation between pinball loss and holding cost at this fill rate, across the 18 methods that reach it: 0.93.
Between pinball loss and cost at the best service level, across the same methods: 0.95.

### Validation part: conformal calibration against the base method

| Method | Coverage gap of the base | Coverage gap | Change | Pinball loss vs base | Total cost vs base | Stock for a 90% fill rate vs base | Stock for a 95% fill rate vs base |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial + conformal, scaled | 3.54 | 3.54 | no change | no change | no change | no change | no change |
| LightGBM, pinball loss + conformal, scaled | 1.57 | 1.48 | -0.09 (-0.14 to -0.02) | -0.0% (-0.1 to -0.0) | *-0.0% (-0.0 to +0.0)* | *-0.0% (-0.0 to +0.0)* | *-0.1% (-0.3 to +0.1)* |
| XGBoost, pinball loss + conformal, scaled | 1.18 | 0.89 | -0.29 (-0.36 to -0.15) | -0.0% (-0.1 to -0.0) | +0.1% (+0.0 to +0.2) | *+0.0% (-0.1 to +0.2)* | *-0.1% (-0.5 to +0.2)* |

### Validation part: fill rate by service level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 84.1% | 86.9% | 89.6% | 92.3% | 94.9% | 97.3% |
| XGBoost, negative binomial | 83.8% | 86.7% | 89.5% | 92.2% | 94.8% | 97.2% |
| LightGBM, pinball loss + conformal, scaled | 85.8% | 88.3% | 90.6% | 92.7% | 94.8% | 97.3% |
| LightGBM, pinball loss | 85.8% | 88.3% | 90.6% | 92.7% | 94.8% | 96.9% |
| XGBoost, pinball loss | 85.0% | 87.8% | 90.1% | 92.3% | 94.4% | 96.7% |
| XGBoost, pinball loss + conformal, scaled | 84.8% | 87.6% | 89.9% | 92.2% | 94.6% | 97.1% |
| Random forest, negative binomial | 83.9% | 86.7% | 89.4% | 92.1% | 94.7% | 97.2% |
| Neural network, negative binomial | 84.3% | 87.1% | 89.8% | 92.5% | 95.0% | 97.4% |
| Poisson regression, negative binomial | 84.5% | 87.4% | 90.2% | 92.8% | 95.3% | 97.6% |
| TSB, negative binomial | 81.6% | 84.8% | 88.0% | 91.1% | 94.1% | 96.9% |
| TSB, negative binomial + conformal, scaled | 81.6% | 84.8% | 88.0% | 91.1% | 94.1% | 96.9% |
| Moving average, textbook normal | 84.3% | 86.3% | 88.2% | 90.2% | 92.3% | 94.5% |
| Moving average, normal on own errors | 85.6% | 87.8% | 89.8% | 91.8% | 93.8% | 95.9% |
| Ridge regression, negative binomial | 82.9% | 86.0% | 89.0% | 91.9% | 94.7% | 97.3% |
| Lasso regression, negative binomial | 83.5% | 86.5% | 89.4% | 92.2% | 94.9% | 97.4% |
| Moving average, neg. binomial, weekday index | 81.4% | 84.6% | 87.7% | 90.7% | 93.7% | 96.6% |
| Empirical quantile | 79.5% | 82.7% | 85.1% | 88.4% | 91.6% | 94.9% |
| Moving average, negative binomial | 80.0% | 83.3% | 86.6% | 89.9% | 93.2% | 96.4% |
| Moving average, Poisson | 78.6% | 80.3% | 82.2% | 84.1% | 86.5% | 89.3% |
| Croston, negative binomial | 78.6% | 82.2% | 85.8% | 89.4% | 93.0% | 96.4% |
| Seasonal naive, own errors | 85.1% | 87.6% | 89.7% | 92.2% | 94.3% | 96.8% |

### Validation part: total cost by service level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 179,514 | 167,707 | 158,677 | 153,495 | 155,423 | 173,867 |
| XGBoost, negative binomial | 180,131 | 168,031 | 158,879 | 153,559 | 155,522 | 173,471 |
| LightGBM, pinball loss + conformal, scaled | 171,070 | 162,170 | 156,310 | 153,646 | 157,213 | 175,807 |
| LightGBM, pinball loss | 171,070 | 162,172 | 156,311 | 153,659 | 157,118 | 171,919 |
| XGBoost, pinball loss | 174,130 | 163,864 | 157,264 | 153,664 | 154,896 | 167,513 |
| XGBoost, pinball loss + conformal, scaled | 174,888 | 164,520 | 157,638 | 153,819 | 155,310 | 171,638 |
| Random forest, negative binomial | 180,951 | 169,059 | 160,149 | 154,953 | 156,559 | 173,258 |
| Neural network, negative binomial | 181,154 | 169,840 | 161,456 | 157,211 | 159,994 | 178,825 |
| Poisson regression, negative binomial | 179,729 | 169,148 | 161,787 | 158,622 | 163,804 | 186,373 |
| TSB, negative binomial | 196,787 | 183,407 | 172,896 | 166,528 | 168,096 | 188,399 |
| TSB, negative binomial + conformal, scaled | 196,787 | 183,407 | 172,896 | 166,528 | 168,096 | 188,399 |
| Moving average, textbook normal | 185,241 | 178,249 | 172,624 | 168,552 | 166,762 | 170,740 |
| Moving average, normal on own errors | 180,773 | 174,047 | 169,258 | 166,865 | 168,382 | 177,822 |
| Ridge regression, negative binomial | 191,533 | 179,903 | 170,937 | 166,878 | 170,574 | 192,170 |
| Lasso regression, negative binomial | 190,707 | 179,668 | 171,764 | 168,232 | 173,059 | 195,477 |
| Moving average, neg. binomial, weekday index | 198,349 | 185,113 | 174,636 | 168,507 | 170,265 | 190,027 |
| Empirical quantile | 208,914 | 194,505 | 185,454 | 174,958 | 169,375 | 174,366 |
| Moving average, negative binomial | 205,970 | 191,534 | 179,510 | 171,743 | 171,633 | 189,758 |
| Moving average, Poisson | 210,143 | 201,195 | 192,762 | 184,609 | 177,103 | 171,644 |
| Croston, negative binomial | 221,338 | 206,348 | 194,143 | 186,571 | 188,111 | 210,525 |
| Seasonal naive, own errors | 203,108 | 195,777 | 191,428 | 189,666 | 193,712 | 214,005 |

### Validation part: coverage by quantile level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 77.8% | 81.7% | 85.3% | 89.0% | 92.6% | 96.1% |
| XGBoost, negative binomial | 77.6% | 81.4% | 85.2% | 88.9% | 92.5% | 96.0% |
| LightGBM, pinball loss + conformal, scaled | 73.0% | 77.7% | 81.8% | 86.0% | 90.3% | 95.1% |
| LightGBM, pinball loss | 73.0% | 77.7% | 81.8% | 86.0% | 90.2% | 94.3% |
| XGBoost, pinball loss | 72.6% | 77.0% | 81.2% | 85.5% | 89.8% | 94.4% |
| XGBoost, pinball loss + conformal, scaled | 72.3% | 76.7% | 80.9% | 85.3% | 90.1% | 95.1% |
| Random forest, negative binomial | 78.2% | 82.0% | 85.6% | 89.2% | 92.7% | 96.2% |
| Neural network, negative binomial | 77.6% | 81.4% | 85.2% | 88.9% | 92.5% | 96.0% |
| Poisson regression, negative binomial | 78.1% | 81.8% | 85.4% | 89.1% | 92.6% | 96.0% |
| TSB, negative binomial | 76.4% | 80.3% | 84.2% | 88.0% | 91.8% | 95.5% |
| TSB, negative binomial + conformal, scaled | 76.4% | 80.3% | 84.2% | 88.0% | 91.8% | 95.5% |
| Moving average, textbook normal | 74.8% | 77.9% | 81.1% | 84.2% | 87.6% | 91.3% |
| Moving average, normal on own errors | 76.1% | 79.4% | 82.7% | 86.0% | 89.3% | 92.9% |
| Ridge regression, negative binomial | 79.0% | 82.6% | 86.0% | 89.5% | 92.8% | 96.1% |
| Lasso regression, negative binomial | 77.0% | 80.8% | 84.6% | 88.4% | 92.1% | 95.9% |
| Moving average, neg. binomial, weekday index | 75.9% | 79.9% | 83.8% | 87.7% | 91.6% | 95.3% |
| Empirical quantile | 75.4% | 79.1% | 82.9% | 85.6% | 89.5% | 93.3% |
| Moving average, negative binomial | 75.9% | 79.8% | 83.7% | 87.6% | 91.5% | 95.3% |
| Moving average, Poisson | 75.4% | 77.9% | 80.5% | 83.2% | 86.3% | 89.9% |
| Croston, negative binomial | 76.0% | 80.0% | 84.0% | 88.0% | 92.0% | 96.0% |
| Seasonal naive, own errors | 76.1% | 79.9% | 83.9% | 87.2% | 91.2% | 94.6% |

## Test period

Resampled from 1,437 items and 12 blocks of days. With few blocks an interval is itself
uncertain, so read it as a rough range.

| Method | Pinball loss | vs TSB, negative binomial | vs best | Total cost | at level | vs TSB, negative binomial | vs best | Fill rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 0.8869 (0.8355 to 0.9418) | -12.3% (-14.5 to -10.2) | *+0.6% (-0.2 to +1.4)* | **38,371 (34,960 to 41,662)** | 0.9 | -10.7% (-12.9 to -8.8) | – | 94.7% (94.1 to 95.2) |
| LightGBM, pinball loss + conformal, scaled | **0.8815 (0.8299 to 0.9342)** | -12.9% (-15.3 to -10.6) | – | 38,500 (35,162 to 41,868) | 0.85 | -10.4% (-13.0 to -8.0) | *+0.3% (-1.1 to +1.8)* | 92.9% (92.1 to 93.6) |
| LightGBM, pinball loss | 0.8820 (0.8302 to 0.9349) | -12.8% (-15.3 to -10.5) | *+0.1% (-0.0 to +0.1)* | 38,501 (35,162 to 41,872) | 0.85 | -10.4% (-13.0 to -8.0) | *+0.3% (-1.1 to +1.8)* | 92.9% (92.1 to 93.6) |
| LightGBM, negative binomial | 0.8873 (0.8365 to 0.9416) | -12.3% (-14.5 to -10.2) | *+0.7% (-0.0 to +1.4)* | 38,535 (35,100 to 41,844) | 0.9 | -10.3% (-12.6 to -8.4) | *+0.4% (-0.2 to +1.1)* | 94.8% (94.1 to 95.3) |
| XGBoost, pinball loss | 0.8922 (0.8376 to 0.9495) | -11.8% (-14.4 to -9.2) | +1.2% (+0.4 to +2.0) | 38,720 (35,218 to 42,073) | 0.9 | -9.9% (-12.3 to -7.5) | *+0.9% (-0.4 to +2.2)* | 94.4% (93.6 to 95.0) |
| XGBoost, pinball loss + conformal, scaled | 0.8911 (0.8367 to 0.9479) | -11.9% (-14.4 to -9.4) | +1.1% (+0.4 to +1.8) | 38,745 (35,259 to 42,063) | 0.9 | -9.8% (-12.2 to -7.5) | *+1.0% (-0.2 to +2.2)* | 94.7% (94.0 to 95.3) |
| Random forest, negative binomial | 0.8945 (0.8434 to 0.9488) | -11.6% (-13.6 to -9.6) | +1.5% (+0.6 to +2.4) | 38,851 (35,511 to 42,084) | 0.9 | -9.6% (-11.4 to -7.9) | +1.2% (+0.2 to +2.6) | 94.5% (93.9 to 95.0) |
| Neural network, negative binomial | 0.9026 (0.8507 to 0.9571) | -10.8% (-13.0 to -8.7) | +2.4% (+1.2 to +3.5) | 39,350 (35,914 to 42,587) | 0.9 | -8.4% (-11.3 to -6.0) | +2.6% (+1.2 to +3.7) | 94.7% (94.0 to 95.2) |
| Poisson regression, negative binomial | 0.9346 (0.8815 to 0.9913) | -7.6% (-9.6 to -5.9) | +6.0% (+4.4 to +7.8) | 40,327 (36,908 to 43,770) | 0.85 | -6.2% (-8.6 to -4.1) | +5.1% (+3.5 to +6.8) | 92.4% (91.6 to 93.0) |
| Moving average, neg. binomial, weekday index | 1.0075 (0.9441 to 1.0742) | *-0.4% (-2.4 to +1.6)* | +14.3% (+10.8 to +18.1) | 42,180 (38,286 to 46,246) | 0.9 | *-1.8% (-4.1 to +0.1)* | +9.9% (+7.1 to +13.3) | 93.3% (92.5 to 94.1) |
| Moving average, normal on own errors | 1.0340 (0.9711 to 1.1014) | +2.2% (+0.9 to +3.7) | +17.3% (+14.3 to +20.6) | 42,500 (38,884 to 46,204) | 0.9 | *-1.1% (-2.7 to +0.6)* | +10.8% (+8.0 to +14.1) | 93.2% (92.4 to 93.9) |
| Ridge regression, negative binomial | 0.9763 (0.9190 to 1.0385) | -3.5% (-4.8 to -2.2) | +10.8% (+8.8 to +13.0) | 42,630 (38,799 to 46,229) | 0.9 | *-0.8% (-2.7 to +0.9)* | +11.1% (+8.9 to +13.8) | 94.2% (93.6 to 94.8) |
| Moving average, textbook normal | 1.0435 (0.9765 to 1.1164) | +3.2% (+1.3 to +4.9) | +18.4% (+14.8 to +21.9) | 42,971 (39,173 to 46,854) | 0.9 | *-0.0% (-2.1 to +2.1)* | +12.0% (+8.8 to +15.7) | 91.8% (90.8 to 92.7) |
| TSB, negative binomial | 1.0115 (0.9498 to 1.0781) | – | +14.7% (+11.8 to +18.1) | 42,975 (39,273 to 46,711) | 0.9 | – | +12.0% (+9.6 to +14.8) | 93.5% (92.8 to 94.2) |
| TSB, negative binomial + conformal, scaled | 1.0115 (0.9498 to 1.0781) | *+0.0% (+0.0 to +0.0)* | +14.7% (+11.8 to +18.1) | 42,975 (39,273 to 46,711) | 0.9 | *+0.0% (+0.0 to +0.0)* | +12.0% (+9.6 to +14.8) | 93.5% (92.8 to 94.2) |
| Lasso regression, negative binomial | 0.9755 (0.9221 to 1.0339) | -3.6% (-5.0 to -2.2) | +10.7% (+8.8 to +12.7) | 43,275 (39,584 to 46,834) | 0.9 | *+0.7% (-1.0 to +2.2)* | +12.8% (+10.8 to +15.1) | 94.4% (93.8 to 94.9) |
| Empirical quantile | 1.0997 (1.0253 to 1.1825) | +8.7% (+5.8 to +11.7) | +24.8% (+20.3 to +29.4) | 43,747 (40,160 to 47,212) | 0.95 | *+1.8% (-0.2 to +4.1)* | +14.0% (+11.3 to +17.3) | 94.5% (93.7 to 95.2) |
| Moving average, negative binomial | 1.0523 (0.9854 to 1.1237) | +4.0% (+2.5 to +5.5) | +19.4% (+15.5 to +23.4) | 43,789 (39,936 to 47,869) | 0.9 | +1.9% (+0.2 to +3.8) | +14.1% (+10.7 to +18.0) | 92.7% (91.9 to 93.6) |
| Moving average, Poisson | 1.0924 (1.0107 to 1.1834) | +8.0% (+4.8 to +11.1) | +23.9% (+19.1 to +28.9) | 44,659 (40,151 to 49,713) | 0.95 | +3.9% (+0.5 to +7.9) | +16.4% (+11.7 to +22.4) | 89.4% (88.3 to 90.6) |
| Seasonal naive, own errors | 1.1397 (1.0773 to 1.2055) | +12.7% (+10.1 to +15.1) | +29.3% (+26.3 to +32.4) | 47,637 (43,447 to 51,691) | 0.85 | +10.8% (+8.3 to +13.2) | +24.1% (+21.5 to +27.3) | 91.4% (90.4 to 92.4) |
| Croston, negative binomial | 1.1784 (1.0972 to 1.2639) | +16.5% (+12.2 to +21.6) | +33.7% (+26.6 to +41.0) | 47,901 (43,090 to 53,257) | 0.9 | +11.5% (+5.2 to +20.3) | +24.8% (+16.8 to +35.8) | 92.5% (91.7 to 93.2) |

Rank correlation between pinball loss and cost across these methods: 0.95.

### Test period: at a matched fill rate of 90%

| Method | Nominal level needed | Holding cost | vs TSB, negative binomial | vs best | Total cost | vs TSB, negative binomial |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 0.808 | **18,969 (17,128 to 20,669)** | -16.8% (-20.4 to -13.4) | – | 40,464 (36,858 to 44,122) | -8.0% (-9.9 to -6.2) |
| LightGBM, negative binomial | 0.805 | 19,091 (17,213 to 20,855) | -16.3% (-19.7 to -12.8) | *+0.6% (-0.3 to +1.8)* | 40,557 (36,984 to 44,179) | -7.8% (-9.7 to -6.0) |
| Random forest, negative binomial | 0.814 | 19,499 (17,658 to 21,171) | -14.5% (-17.5 to -11.8) | +2.8% (+0.9 to +5.0) | 40,947 (37,360 to 44,562) | -6.9% (-8.6 to -5.3) |
| LightGBM, pinball loss | 0.781 | 19,666 (17,816 to 21,325) | -13.7% (-17.3 to -10.4) | +3.7% (+2.2 to +5.2) | 40,363 (36,774 to 44,041) | -8.2% (-10.2 to -6.4) |
| LightGBM, pinball loss + conformal, scaled | 0.781 | 19,666 (17,816 to 21,327) | -13.7% (-17.3 to -10.4) | +3.7% (+2.2 to +5.2) | 40,364 (36,775 to 44,041) | -8.2% (-10.2 to -6.4) |
| XGBoost, pinball loss + conformal, scaled | 0.800 | 19,869 (18,051 to 21,619) | -12.9% (-16.4 to -9.1) | +4.7% (+3.2 to +6.9) | 40,570 (37,018 to 44,385) | -7.7% (-9.6 to -5.9) |
| XGBoost, pinball loss | 0.798 | 19,879 (18,040 to 21,637) | -12.8% (-16.4 to -9.1) | +4.8% (+3.2 to +6.9) | 40,573 (36,993 to 44,371) | -7.7% (-9.6 to -5.9) |
| Neural network, negative binomial | 0.812 | 20,122 (18,251 to 21,786) | -11.7% (-15.4 to -8.5) | +6.1% (+4.2 to +8.0) | 41,281 (37,628 to 44,860) | -6.1% (-8.6 to -4.1) |
| Poisson regression, negative binomial | 0.807 | 21,302 (19,280 to 23,159) | -6.6% (-10.0 to -3.5) | +12.3% (+10.3 to +14.3) | 42,001 (38,325 to 45,856) | -4.5% (-6.6 to -2.9) |
| Moving average, neg. binomial, weekday index | 0.845 | 21,629 (19,323 to 23,921) | -5.1% (-8.0 to -1.6) | +14.0% (+9.5 to +20.1) | 43,324 (39,339 to 47,513) | *-1.5% (-3.3 to +0.5)* |
| TSB, negative binomial | 0.842 | 22,800 (20,683 to 24,715) | – | +20.2% (+15.5 to +25.6) | 43,975 (40,027 to 48,054) | – |
| TSB, negative binomial + conformal, scaled | 0.842 | 22,800 (20,683 to 24,715) | *+0.0% (+0.0 to +0.0)* | +20.2% (+15.5 to +25.6) | 43,975 (40,027 to 48,054) | *+0.0% (+0.0 to +0.0)* |
| Moving average, normal on own errors | 0.820 | 22,831 (20,820 to 24,779) | *+0.1% (-2.4 to +2.6)* | +20.4% (+15.4 to +26.7) | 43,697 (39,862 to 47,598) | *-0.6% (-2.0 to +0.8)* |
| Moving average, textbook normal | 0.856 | 23,008 (20,921 to 25,066) | *+0.9% (-1.8 to +3.6)* | +21.3% (+16.1 to +27.6) | 43,856 (39,936 to 47,882) | *-0.3% (-1.8 to +1.5)* |
| Moving average, negative binomial | 0.858 | 23,170 (20,919 to 25,428) | *+1.6% (-1.3 to +4.7)* | +22.1% (+16.3 to +29.2) | 44,800 (40,852 to 48,961) | +1.9% (+0.1 to +3.8) |
| Ridge regression, negative binomial | 0.827 | 23,272 (21,026 to 25,249) | *+2.1% (-0.3 to +4.3)* | +22.7% (+18.0 to +28.1) | 43,787 (39,813 to 47,754) | *-0.4% (-1.7 to +0.8)* |
| Empirical quantile | 0.886 | 23,489 (21,358 to 25,470) | *+3.0% (-0.5 to +6.6)* | +23.8% (+18.2 to +30.8) | 44,724 (40,927 to 48,598) | *+1.7% (-0.2 to +3.6)* |
| Lasso regression, negative binomial | 0.823 | 23,760 (21,652 to 25,584) | +4.2% (+1.9 to +6.2) | +25.3% (+21.1 to +30.0) | 44,500 (40,579 to 48,438) | *+1.2% (-0.2 to +2.4)* |
| Seasonal naive, own errors | 0.821 | 27,270 (24,593 to 29,581) | +19.6% (+15.5 to +23.2) | +43.8% (+38.3 to +49.7) | 48,334 (44,030 to 52,517) | +9.9% (+7.5 to +12.2) |
| Croston, negative binomial | 0.866 | 27,270 (23,980 to 31,119) | +19.6% (+9.0 to +33.7) | +43.8% (+29.0 to +62.2) | 48,902 (44,175 to 54,027) | +11.2% (+5.6 to +18.7) |
| Moving average, Poisson |  | outside the sweep (inside it in 16% of replicates) |  |  |  |  |

Rank correlation between pinball loss and holding cost at this fill rate, across the 20 methods that reach it: 0.88.
Between pinball loss and cost at the best service level, across the same methods: 0.94.

### Test period: at a matched fill rate of 95%

| Method | Nominal level needed | Holding cost | vs TSB, negative binomial | vs best | Total cost | vs TSB, negative binomial |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 0.906 | **28,242 (25,397 to 31,077)** | -18.4% (-21.7 to -14.9) | – | 38,891 (35,343 to 42,319) | -13.9% (-16.4 to -11.2) |
| LightGBM, negative binomial | 0.905 | 28,270 (25,466 to 31,108) | -18.3% (-21.7 to -14.5) | *+0.1% (-1.1 to +1.4)* | 38,918 (35,433 to 42,402) | -13.8% (-16.5 to -11.0) |
| LightGBM, pinball loss + conformal, scaled | 0.901 | 28,498 (25,901 to 31,224) | -17.7% (-21.1 to -13.1) | *+0.9% (-1.2 to +3.8)* | 38,793 (35,508 to 42,315) | -14.1% (-16.9 to -10.6) |
| LightGBM, pinball loss | 0.903 | 28,585 (25,922 to 31,243) | -17.4% (-21.0 to -13.1) | *+1.2% (-1.2 to +3.8)* | 38,876 (35,514 to 42,322) | -13.9% (-16.9 to -10.6) |
| Random forest, negative binomial | 0.910 | 28,901 (26,152 to 31,490) | -16.5% (-19.6 to -13.6) | +2.3% (+0.1 to +4.6) | 39,553 (36,171 to 42,828) | -12.4% (-14.8 to -10.1) |
| XGBoost, pinball loss + conformal, scaled | 0.906 | 29,018 (26,131 to 31,868) | -16.2% (-20.0 to -11.9) | +2.7% (+0.4 to +5.3) | 39,201 (35,559 to 42,741) | -13.2% (-16.2 to -10.0) |
| XGBoost, pinball loss | 0.915 | 29,243 (26,297 to 31,967) | -15.5% (-19.7 to -11.5) | +3.5% (+1.0 to +6.0) | 39,424 (35,730 to 42,888) | -12.7% (-15.8 to -9.7) |
| Neural network, negative binomial | 0.907 | 29,430 (26,534 to 32,101) | -15.0% (-18.9 to -11.1) | +4.2% (+1.8 to +6.5) | 39,909 (36,371 to 43,258) | -11.7% (-14.9 to -8.6) |
| Poisson regression, negative binomial | 0.901 | 30,510 (27,688 to 33,514) | -11.9% (-14.7 to -8.0) | +8.0% (+6.0 to +11.1) | 40,624 (37,238 to 44,238) | -10.1% (-12.4 to -7.1) |
| Ridge regression, negative binomial | 0.914 | 33,781 (30,467 to 36,831) | *-2.4% (-5.6 to +0.6)* | +19.6% (+14.7 to +25.2) | 43,908 (39,923 to 47,710) | -2.8% (-5.4 to -0.5) |
| Moving average, neg. binomial, weekday index | 0.929 | 33,821 (30,151 to 37,235) | *-2.3% (-5.5 to +0.5)* | +19.8% (+14.0 to +25.6) | 44,544 (40,298 to 48,815) | *-1.4% (-3.8 to +0.5)* |
| Lasso regression, negative binomial | 0.912 | 34,032 (30,988 to 36,719) | *-1.7% (-4.2 to +0.7)* | +20.5% (+15.9 to +25.2) | 44,344 (40,519 to 47,901) | *-1.8% (-4.1 to +0.1)* |
| TSB, negative binomial | 0.926 | 34,617 (31,489 to 37,543) | – | +22.6% (+17.5 to +27.8) | 45,172 (41,232 to 49,061) | – |
| TSB, negative binomial + conformal, scaled | 0.926 | 34,617 (31,489 to 37,543) | *+0.0% (+0.0 to +0.0)* | +22.6% (+17.5 to +27.8) | 45,172 (41,232 to 49,061) | *+0.0% (+0.0 to +0.0)* |
| Moving average, negative binomial | 0.936 | 35,575 (32,141 to 38,854) | +2.8% (+0.7 to +4.9) | +26.0% (+19.8 to +32.7) | 46,344 (42,164 to 50,650) | +2.6% (+1.1 to +4.1) |
| Seasonal naive, own errors | 0.927 | 39,328 (35,452 to 42,879) | +13.6% (+9.9 to +17.3) | +39.3% (+32.7 to +46.2) | 49,840 (45,283 to 54,209) | +10.3% (+7.4 to +13.2) |
| Croston, negative binomial | 0.934 | 39,485 (34,946 to 44,671) | +14.1% (+5.5 to +26.2) | +39.8% (+27.0 to +56.6) | 50,235 (45,022 to 56,203) | +11.2% (+4.6 to +20.6) |
| Empirical quantile |  | outside the sweep (inside it in 8% of replicates) |  |  |  |  |
| Moving average, textbook normal |  | outside the sweep (inside it in 1% of replicates) |  |  |  |  |
| Moving average, normal on own errors |  | outside the sweep (inside it in 86% of replicates) |  |  |  |  |
| Moving average, Poisson |  | outside the sweep (inside it in 0% of replicates) |  |  |  |  |

Rank correlation between pinball loss and holding cost at this fill rate, across the 17 methods that reach it: 0.97.
Between pinball loss and cost at the best service level, across the same methods: 0.96.

### Test period: conformal calibration against the base method

| Method | Coverage gap of the base | Coverage gap | Change | Pinball loss vs base | Total cost vs base | Stock for a 90% fill rate vs base | Stock for a 95% fill rate vs base |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial + conformal, scaled | 2.08 | 2.08 | no change | no change | no change | no change | no change |
| LightGBM, pinball loss + conformal, scaled | 0.77 | 0.59 | *-0.18 (-0.20 to +0.01)* | *-0.1% (-0.1 to +0.0)* | *-0.0% (-0.0 to +0.0)* | *+0.0% (-0.0 to +0.0)* | *-0.3% (-0.5 to +0.3)* |
| XGBoost, pinball loss + conformal, scaled | 0.62 | 0.27 | -0.36 (-0.42 to -0.16) | -0.1% (-0.2 to -0.0) | *+0.1% (-0.3 to +0.4)* | *-0.0% (-0.2 to +0.2)* | *-0.8% (-1.4 to +0.3)* |

### Test period: fill rate by service level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 84.0% | 86.8% | 89.6% | 92.2% | 94.7% | 97.1% |
| LightGBM, pinball loss + conformal, scaled | 86.3% | 88.7% | 90.8% | 92.9% | 94.9% | 97.3% |
| LightGBM, pinball loss | 86.3% | 88.7% | 90.8% | 92.9% | 94.9% | 96.9% |
| LightGBM, negative binomial | 84.3% | 87.1% | 89.7% | 92.3% | 94.8% | 97.1% |
| XGBoost, pinball loss | 85.2% | 87.9% | 90.1% | 92.2% | 94.4% | 96.6% |
| XGBoost, pinball loss + conformal, scaled | 85.1% | 87.8% | 90.0% | 92.3% | 94.7% | 97.0% |
| Random forest, negative binomial | 83.7% | 86.5% | 89.2% | 91.9% | 94.5% | 97.0% |
| Neural network, negative binomial | 83.7% | 86.6% | 89.4% | 92.1% | 94.7% | 97.1% |
| Poisson regression, negative binomial | 83.8% | 86.7% | 89.6% | 92.4% | 94.9% | 97.2% |
| Moving average, neg. binomial, weekday index | 81.0% | 84.1% | 87.2% | 90.3% | 93.3% | 96.2% |
| Moving average, normal on own errors | 85.1% | 87.2% | 89.2% | 91.2% | 93.2% | 95.3% |
| Ridge regression, negative binomial | 82.2% | 85.3% | 88.4% | 91.4% | 94.2% | 96.9% |
| Moving average, textbook normal | 84.0% | 85.9% | 87.8% | 89.7% | 91.8% | 94.0% |
| TSB, negative binomial | 81.0% | 84.2% | 87.4% | 90.5% | 93.5% | 96.4% |
| TSB, negative binomial + conformal, scaled | 81.0% | 84.2% | 87.4% | 90.5% | 93.5% | 96.4% |
| Lasso regression, negative binomial | 82.6% | 85.7% | 88.7% | 91.6% | 94.4% | 97.0% |
| Empirical quantile | 78.5% | 81.8% | 84.2% | 87.5% | 90.9% | 94.5% |
| Moving average, negative binomial | 79.5% | 82.8% | 86.1% | 89.5% | 92.7% | 95.9% |
| Moving average, Poisson | 78.4% | 80.2% | 82.1% | 84.2% | 86.6% | 89.4% |
| Seasonal naive, own errors | 84.6% | 87.0% | 88.9% | 91.4% | 93.6% | 96.2% |
| Croston, negative binomial | 78.0% | 81.6% | 85.2% | 88.8% | 92.5% | 96.2% |

### Test period: total cost by service level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 48,106 | 44,060 | 40,826 | 38,672 | 38,371 | 42,381 |
| LightGBM, pinball loss + conformal, scaled | 44,429 | 41,640 | 39,582 | 38,500 | 38,705 | 42,571 |
| LightGBM, pinball loss | 44,429 | 41,640 | 39,581 | 38,501 | 38,680 | 41,477 |
| LightGBM, negative binomial | 47,598 | 43,786 | 40,765 | 38,823 | 38,535 | 42,507 |
| XGBoost, pinball loss | 46,017 | 42,625 | 40,499 | 38,991 | 38,720 | 41,148 |
| XGBoost, pinball loss + conformal, scaled | 46,192 | 42,771 | 40,569 | 38,944 | 38,745 | 42,394 |
| Random forest, negative binomial | 48,798 | 44,805 | 41,566 | 39,399 | 38,851 | 42,294 |
| Neural network, negative binomial | 48,949 | 44,990 | 41,817 | 39,539 | 39,350 | 43,267 |
| Poisson regression, negative binomial | 49,316 | 45,416 | 42,293 | 40,327 | 40,479 | 45,531 |
| Moving average, neg. binomial, weekday index | 54,316 | 49,611 | 45,802 | 43,071 | 42,180 | 46,235 |
| Moving average, normal on own errors | 48,488 | 46,042 | 44,240 | 42,896 | 42,500 | 43,843 |
| Ridge regression, negative binomial | 52,408 | 48,411 | 44,957 | 42,751 | 42,630 | 47,144 |
| Moving average, textbook normal | 50,012 | 47,591 | 45,568 | 43,983 | 42,971 | 43,169 |
| TSB, negative binomial | 54,622 | 49,998 | 46,237 | 43,530 | 42,975 | 47,278 |
| TSB, negative binomial + conformal, scaled | 54,622 | 49,998 | 46,237 | 43,530 | 42,975 | 47,278 |
| Lasso regression, negative binomial | 52,575 | 48,605 | 45,497 | 43,348 | 43,275 | 47,675 |
| Empirical quantile | 58,996 | 54,047 | 50,809 | 46,852 | 43,925 | 43,747 |
| Moving average, negative binomial | 57,298 | 52,475 | 48,255 | 45,002 | 43,789 | 47,365 |
| Moving average, Poisson | 58,112 | 55,202 | 52,312 | 49,455 | 46,789 | 44,659 |
| Seasonal naive, own errors | 53,173 | 50,548 | 48,849 | 47,637 | 47,772 | 51,652 |
| Croston, negative binomial | 62,547 | 57,357 | 52,826 | 49,371 | 47,901 | 51,307 |

### Test period: coverage by quantile level

| Method | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 75.9% | 80.1% | 84.3% | 88.3% | 92.2% | 95.8% |
| LightGBM, pinball loss + conformal, scaled | 71.3% | 76.0% | 80.7% | 85.2% | 89.8% | 94.9% |
| LightGBM, pinball loss | 71.3% | 76.0% | 80.7% | 85.2% | 89.6% | 94.0% |
| LightGBM, negative binomial | 76.2% | 80.4% | 84.4% | 88.4% | 92.2% | 95.8% |
| XGBoost, pinball loss | 70.5% | 75.2% | 79.8% | 84.4% | 89.0% | 93.8% |
| XGBoost, pinball loss + conformal, scaled | 70.2% | 74.9% | 79.6% | 84.6% | 89.7% | 94.8% |
| Random forest, negative binomial | 76.1% | 80.3% | 84.4% | 88.3% | 92.2% | 95.9% |
| Neural network, negative binomial | 75.7% | 79.9% | 84.1% | 88.1% | 92.1% | 95.8% |
| Poisson regression, negative binomial | 75.3% | 79.6% | 83.8% | 87.9% | 91.9% | 95.7% |
| Moving average, neg. binomial, weekday index | 73.0% | 77.5% | 82.0% | 86.5% | 90.8% | 95.0% |
| Moving average, normal on own errors | 73.0% | 76.6% | 80.3% | 83.9% | 87.5% | 91.5% |
| Ridge regression, negative binomial | 76.5% | 80.5% | 84.4% | 88.4% | 92.1% | 95.7% |
| Moving average, textbook normal | 71.7% | 75.1% | 78.6% | 82.1% | 85.8% | 89.9% |
| TSB, negative binomial | 73.8% | 78.2% | 82.5% | 86.8% | 91.1% | 95.1% |
| TSB, negative binomial + conformal, scaled | 73.8% | 78.2% | 82.5% | 86.8% | 91.1% | 95.1% |
| Lasso regression, negative binomial | 74.4% | 78.7% | 83.0% | 87.3% | 91.4% | 95.5% |
| Empirical quantile | 71.9% | 76.1% | 80.3% | 83.3% | 87.7% | 92.2% |
| Moving average, negative binomial | 73.0% | 77.4% | 81.9% | 86.4% | 90.6% | 94.9% |
| Moving average, Poisson | 72.8% | 75.5% | 78.4% | 81.5% | 85.0% | 89.0% |
| Seasonal naive, own errors | 73.5% | 77.5% | 81.8% | 85.3% | 89.7% | 93.7% |
| Croston, negative binomial | 72.4% | 77.0% | 81.5% | 86.0% | 90.7% | 95.2% |

## Chosen hyperparameters

| Method | Setting |
|---|---|
| Poisson regression, negative binomial | `alpha` 1e-06 |
| Lasso regression, negative binomial | `alpha` 0.3 |
| LightGBM, negative binomial | `colsample_bytree` 0.9066, `learning_rate` 0.03722, `min_child_samples` 50, `n_estimators` 500, `num_leaves` 127, `reg_lambda` 44.77, `subsample` 0.5083, `tweedie_variance_power` 1.3836 |
| LightGBM, pinball loss | `colsample_bytree` 0.6945, `learning_rate` 0.09696, `min_child_samples` 200, `n_estimators` 300, `num_leaves` 255, `reg_lambda` 0.0347, `subsample` 0.8442 |
| Neural network, negative binomial | `alpha` 0.0001, `batch_size` 1024, `hidden` [64, 32], `learning_rate_init` 0.001, `max_iter` 40 |
| Random forest, negative binomial | `max_depth` 16, `max_features` 0.7, `max_samples` 0.3, `min_samples_leaf` 5, `n_estimators` 300 |
| Ridge regression, negative binomial | `alpha` 1000000.0 |
| XGBoost, negative binomial | `colsample_bytree` 0.9066, `learning_rate` 0.03722, `max_depth` 10, `min_child_weight` 1.263, `n_estimators` 500, `reg_lambda` 44.77, `subsample` 0.5083, `tweedie_variance_power` 1.3836 |
| XGBoost, pinball loss | `colsample_bytree` 0.7627, `learning_rate` 0.1224, `max_depth` 10, `min_child_weight` 2.161, `n_estimators` 500, `reg_lambda` 0.1742, `subsample` 0.8607 |
