# Cost against service

Written by `invopt frontier` from the totals kept by `invopt backtest --ml --conformal`
with `--validation` and `--holdout`, and by the same runs with `--scenario`. No model
is fitted here. Do not edit by hand.

## How to read it

- Every method is replayed through the same simulator at six service levels. A higher
  level means more stock and fewer lost sales. The points of one method trace its
  trade-off between stock and service.
- **Stock on hand, value** is the stock at the end of an average day, at shelf price,
  summed over the items. **Days of supply** is units on hand over units asked for per
  day. **Days without a stockout** is the share of item-days on which no sale was lost.
- Methods are set side by side at the same fill rate, read from each method's own sweep
  by linear interpolation. Nothing is extrapolated: a method whose sweep does not
  contain the fill rate has no value.
- Intervals are 95%, from 2,000 replicates that draw items and 7-day blocks
  with replacement. A difference between two methods is paired: both are scored on the
  same replicates. A difference in *italics* has an interval that includes zero, so the
  two methods are not ranked.
- Anything chosen here (the service level for a cost ratio, the method for a demand
  pattern) is chosen on the validation part and paid for on the test period.

- **Test period**: 2016-02-29 to 2016-05-22.
- **Validation part**: 2015-04-27 to 2016-02-28.

## 1. The frontier: stock against fill rate

![Stock against fill rate](figures/frontier.png)

### Test period: every method at a 90% fill rate

| Method | Nominal level needed | Stock on hand, value | vs TSB, negative binomial | vs best | Days of supply | Days without a stockout |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 0.808 | **15,422 (14,358 to 16,528)** | -16.8% (-20.4 to -13.4) | – | 1.79 | 91.8% |
| LightGBM, negative binomial | 0.805 | 15,521 (14,440 to 16,675) | -16.3% (-19.7 to -12.8) | *+0.6% (-0.3 to +1.8)* | 1.80 | 91.8% |
| Random forest, negative binomial | 0.814 | 15,853 (14,789 to 16,946) | -14.5% (-17.5 to -11.8) | +2.8% (+0.9 to +5.0) | 1.84 | 91.8% |
| LightGBM, pinball loss | 0.781 | 15,988 (14,917 to 17,043) | -13.7% (-17.3 to -10.4) | +3.7% (+2.2 to +5.2) | 1.82 | 92.3% |
| LightGBM, pinball loss + conformal, scaled | 0.781 | 15,989 (14,918 to 17,044) | -13.7% (-17.3 to -10.4) | +3.7% (+2.2 to +5.2) | 1.82 | 92.3% |
| XGBoost, pinball loss + conformal, scaled | 0.800 | 16,154 (15,114 to 17,318) | -12.9% (-16.4 to -9.1) | +4.7% (+3.2 to +6.9) | 1.83 | 92.5% |
| XGBoost, pinball loss | 0.798 | 16,162 (15,129 to 17,311) | -12.8% (-16.4 to -9.1) | +4.8% (+3.2 to +6.9) | 1.83 | 92.5% |
| Neural network, negative binomial | 0.812 | 16,359 (15,302 to 17,432) | -11.7% (-15.4 to -8.5) | +6.1% (+4.2 to +8.0) | 1.88 | 92.0% |
| Poisson regression, negative binomial | 0.807 | 17,319 (16,193 to 18,535) | -6.6% (-10.0 to -3.5) | +12.3% (+10.3 to +14.3) | 1.95 | 92.5% |
| Moving average, neg. binomial, weekday index | 0.845 | 17,584 (16,181 to 19,161) | -5.1% (-8.0 to -1.6) | +14.0% (+9.5 to +20.1) | 2.03 | 92.0% |
| TSB, negative binomial | 0.842 | 18,536 (17,374 to 19,838) | – | +20.2% (+15.5 to +25.6) | 2.13 | 92.4% |
| TSB, negative binomial + conformal, scaled | 0.842 | 18,536 (17,374 to 19,838) | *+0.0% (+0.0 to +0.0)* | +20.2% (+15.5 to +25.6) | 2.13 | 92.4% |
| Moving average, normal on own errors | 0.820 | 18,562 (17,240 to 19,927) | *+0.1% (-2.4 to +2.6)* | +20.4% (+15.4 to +26.7) | 2.12 | 92.6% |
| Moving average, textbook normal | 0.856 | 18,705 (17,352 to 20,167) | *+0.9% (-1.8 to +3.6)* | +21.3% (+16.1 to +27.6) | 2.13 | 92.9% |
| Moving average, negative binomial | 0.858 | 18,837 (17,366 to 20,460) | *+1.6% (-1.3 to +4.7)* | +22.1% (+16.3 to +29.2) | 2.18 | 92.3% |
| Ridge regression, negative binomial | 0.827 | 18,920 (17,664 to 20,213) | *+2.1% (-0.3 to +4.3)* | +22.7% (+18.0 to +28.1) | 2.13 | 93.1% |
| Empirical quantile | 0.886 | 19,097 (17,721 to 20,502) | *+3.0% (-0.5 to +6.6)* | +23.8% (+18.2 to +30.8) | 2.23 | 92.4% |
| Lasso regression, negative binomial | 0.823 | 19,317 (18,145 to 20,468) | +4.2% (+1.9 to +6.2) | +25.3% (+21.1 to +30.0) | 2.18 | 92.8% |
| Fixed days of cover (no forecast of the spread) | – | 19,617 (17,599 to 21,901) | *+5.8% (-0.5 to +12.9)* | +27.2% (+18.4 to +37.5) | 2.29 | 91.9% |
| Seasonal naive, own errors | 0.821 | 22,171 (20,559 to 23,750) | +19.6% (+15.5 to +23.2) | +43.8% (+38.3 to +49.7) | 2.52 | 92.6% |
| Croston, negative binomial | 0.866 | 22,171 (19,701 to 25,124) | +19.6% (+9.0 to +33.7) | +43.8% (+29.0 to +62.2) | 2.50 | 92.1% |
| Moving average, Poisson |  | outside the sweep (inside it in 16% of replicates) |  |  |  |  |

### Test period: every method at a 95% fill rate

| Method | Nominal level needed | Stock on hand, value | vs TSB, negative binomial | vs best | Days of supply | Days without a stockout |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, negative binomial | 0.906 | **22,961 (21,256 to 24,924)** | -18.4% (-21.7 to -14.9) | – | 2.66 | 96.0% |
| LightGBM, negative binomial | 0.905 | 22,984 (21,311 to 24,976) | -18.3% (-21.7 to -14.5) | *+0.1% (-1.1 to +1.4)* | 2.66 | 96.0% |
| LightGBM, pinball loss + conformal, scaled | 0.901 | 23,169 (21,692 to 25,119) | -17.7% (-21.1 to -13.1) | *+0.9% (-1.2 to +3.8)* | 2.65 | 96.3% |
| LightGBM, pinball loss | 0.903 | 23,240 (21,705 to 25,116) | -17.4% (-21.0 to -13.1) | *+1.2% (-1.2 to +3.8)* | 2.66 | 96.3% |
| Random forest, negative binomial | 0.910 | 23,497 (21,828 to 25,248) | -16.5% (-19.6 to -13.6) | +2.3% (+0.1 to +4.6) | 2.72 | 96.0% |
| XGBoost, pinball loss + conformal, scaled | 0.906 | 23,592 (21,869 to 25,528) | -16.2% (-20.0 to -11.9) | +2.7% (+0.4 to +5.3) | 2.67 | 96.5% |
| XGBoost, pinball loss | 0.915 | 23,775 (21,942 to 25,546) | -15.5% (-19.7 to -11.5) | +3.5% (+1.0 to +6.0) | 2.69 | 96.5% |
| Neural network, negative binomial | 0.907 | 23,927 (22,259 to 25,819) | -15.0% (-18.9 to -11.1) | +4.2% (+1.8 to +6.5) | 2.75 | 96.1% |
| Poisson regression, negative binomial | 0.901 | 24,805 (23,296 to 26,875) | -11.9% (-14.7 to -8.0) | +8.0% (+6.0 to +11.1) | 2.81 | 96.4% |
| Ridge regression, negative binomial | 0.914 | 27,464 (25,422 to 29,578) | *-2.4% (-5.6 to +0.6)* | +19.6% (+14.7 to +25.2) | 3.11 | 96.7% |
| Moving average, neg. binomial, weekday index | 0.929 | 27,497 (25,181 to 29,934) | *-2.3% (-5.5 to +0.5)* | +19.8% (+14.0 to +25.6) | 3.18 | 96.1% |
| Lasso regression, negative binomial | 0.912 | 27,668 (25,775 to 29,530) | *-1.7% (-4.2 to +0.7)* | +20.5% (+15.9 to +25.2) | 3.14 | 96.5% |
| TSB, negative binomial | 0.926 | 28,144 (26,224 to 30,275) | – | +22.6% (+17.5 to +27.8) | 3.23 | 96.3% |
| TSB, negative binomial + conformal, scaled | 0.926 | 28,144 (26,224 to 30,275) | *+0.0% (+0.0 to +0.0)* | +22.6% (+17.5 to +27.8) | 3.23 | 96.3% |
| Moving average, negative binomial | 0.936 | 28,923 (26,726 to 31,316) | +2.8% (+0.7 to +4.9) | +26.0% (+19.8 to +32.7) | 3.35 | 96.3% |
| Seasonal naive, own errors | 0.927 | 31,974 (29,640 to 34,477) | +13.6% (+9.9 to +17.3) | +39.3% (+32.7 to +46.2) | 3.66 | 96.4% |
| Croston, negative binomial | 0.934 | 32,101 (28,774 to 36,016) | +14.1% (+5.5 to +26.2) | +39.8% (+27.0 to +56.6) | 3.64 | 96.1% |
| Fixed days of cover (no forecast of the spread) | – | 33,751 (28,890 to 39,234) | +19.9% (+7.4 to +33.6) | +47.0% (+30.0 to +66.1) | 3.98 | 95.9% |
| Empirical quantile |  | outside the sweep (inside it in 8% of replicates) |  |  |  |  |
| Moving average, textbook normal |  | outside the sweep (inside it in 1% of replicates) |  |  |  |  |
| Moving average, normal on own errors |  | outside the sweep (inside it in 86% of replicates) |  |  |  |  |
| Moving average, Poisson |  | outside the sweep (inside it in 0% of replicates) |  |  |  |  |

With perfect foresight of demand the same policy sells 100.0% of the units with 0.00 days of supply.

### Validation part: every method at a 90% fill rate

| Method | Nominal level needed | Stock on hand, value | vs TSB, negative binomial | vs best | Days of supply | Days without a stockout |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.807 | **18,625 (17,334 to 20,158)** | -12.6% (-14.9 to -10.0) | – | 2.32 | 92.6% |
| XGBoost, negative binomial | 0.810 | 18,646 (17,348 to 20,218) | -12.5% (-14.9 to -9.8) | *+0.1% (-0.6 to +0.8)* | 2.32 | 92.6% |
| Random forest, negative binomial | 0.811 | 18,930 (17,535 to 20,593) | -11.1% (-13.4 to -8.8) | +1.6% (+0.5 to +2.8) | 2.37 | 92.6% |
| LightGBM, pinball loss + conformal, scaled | 0.787 | 19,200 (17,893 to 20,742) | -9.9% (-12.3 to -7.5) | +3.1% (+1.7 to +4.4) | 2.35 | 93.2% |
| LightGBM, pinball loss | 0.787 | 19,200 (17,894 to 20,741) | -9.9% (-12.3 to -7.5) | +3.1% (+1.7 to +4.4) | 2.35 | 93.2% |
| XGBoost, pinball loss | 0.798 | 19,286 (18,002 to 20,862) | -9.5% (-12.1 to -6.7) | +3.5% (+2.2 to +5.1) | 2.34 | 93.3% |
| XGBoost, pinball loss + conformal, scaled | 0.802 | 19,290 (18,004 to 20,875) | -9.4% (-12.0 to -6.7) | +3.6% (+2.2 to +5.1) | 2.34 | 93.3% |
| Neural network, negative binomial | 0.803 | 19,480 (18,165 to 21,046) | -8.5% (-11.2 to -5.5) | +4.6% (+3.3 to +6.2) | 2.42 | 92.7% |
| Poisson regression, negative binomial | 0.797 | 20,165 (18,902 to 21,684) | -5.3% (-7.9 to -2.7) | +8.3% (+6.3 to +10.3) | 2.47 | 93.3% |
| TSB, negative binomial | 0.832 | 21,299 (19,714 to 23,254) | – | +14.4% (+11.1 to +17.6) | 2.66 | 93.1% |
| TSB, negative binomial + conformal, scaled | 0.832 | 21,299 (19,714 to 23,254) | *+0.0% (+0.0 to +0.0)* | +14.4% (+11.1 to +17.6) | 2.66 | 93.1% |
| Moving average, neg. binomial, weekday index | 0.838 | 21,388 (19,567 to 23,700) | *+0.4% (-2.2 to +2.9)* | +14.8% (+10.7 to +19.3) | 2.68 | 92.8% |
| Moving average, normal on own errors | 0.804 | 21,572 (19,964 to 23,619) | *+1.3% (-0.2 to +3.0)* | +15.8% (+12.4 to +19.3) | 2.66 | 93.3% |
| Moving average, textbook normal | 0.845 | 21,670 (20,096 to 23,641) | *+1.7% (-0.0 to +3.7)* | +16.4% (+12.8 to +19.8) | 2.67 | 93.6% |
| Moving average, negative binomial | 0.851 | 21,779 (20,058 to 24,071) | +2.3% (+0.8 to +4.5) | +16.9% (+13.3 to +21.3) | 2.74 | 93.0% |
| Ridge regression, negative binomial | 0.817 | 21,897 (20,493 to 23,531) | +2.8% (+0.6 to +5.0) | +17.6% (+14.7 to +20.5) | 2.69 | 93.8% |
| Empirical quantile | 0.876 | 21,903 (20,167 to 23,934) | +2.8% (+0.3 to +5.4) | +17.6% (+13.2 to +21.5) | 2.75 | 93.1% |
| Lasso regression, negative binomial | 0.810 | 22,194 (20,764 to 23,816) | +4.2% (+1.9 to +6.3) | +19.2% (+16.7 to +21.5) | 2.72 | 93.5% |
| Fixed days of cover (no forecast of the spread) | – | 22,727 (20,433 to 25,413) | +6.7% (+2.0 to +12.0) | +22.0% (+15.7 to +28.8) | 2.86 | 92.8% |
| Croston, negative binomial | 0.858 | 24,945 (22,623 to 27,841) | +17.1% (+12.0 to +23.9) | +33.9% (+27.1 to +41.8) | 3.07 | 92.8% |
| Seasonal naive, own errors | 0.806 | 26,172 (24,179 to 28,590) | +22.9% (+20.2 to +25.7) | +40.5% (+36.9 to +44.1) | 3.26 | 93.5% |
| Moving average, Poisson |  | outside the sweep (inside it in 5% of replicates) |  |  |  |  |

### Validation part: every method at a 95% fill rate

| Method | Nominal level needed | Stock on hand, value | vs TSB, negative binomial | vs best | Days of supply | Days without a stockout |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.903 | **26,227 (24,423 to 28,354)** | -13.6% (-16.0 to -10.5) | – | 3.27 | 96.3% |
| XGBoost, negative binomial | 0.904 | 26,338 (24,427 to 28,516) | -13.2% (-15.8 to -10.0) | *+0.4% (-0.6 to +1.4)* | 3.27 | 96.3% |
| Random forest, negative binomial | 0.906 | 26,760 (24,792 to 28,973) | -11.8% (-14.1 to -9.4) | +2.0% (+0.3 to +3.4) | 3.36 | 96.3% |
| LightGBM, pinball loss + conformal, scaled | 0.903 | 27,028 (25,149 to 29,251) | -10.9% (-13.6 to -8.1) | +3.1% (+0.9 to +5.0) | 3.31 | 96.8% |
| XGBoost, pinball loss + conformal, scaled | 0.908 | 27,047 (25,143 to 29,110) | -10.9% (-13.9 to -8.0) | +3.1% (+0.7 to +5.2) | 3.30 | 96.9% |
| LightGBM, pinball loss | 0.905 | 27,056 (25,169 to 29,245) | -10.8% (-13.5 to -8.1) | +3.2% (+0.9 to +5.1) | 3.31 | 96.8% |
| XGBoost, pinball loss | 0.912 | 27,078 (25,241 to 29,065) | -10.8% (-13.8 to -8.1) | +3.2% (+0.8 to +5.3) | 3.30 | 96.9% |
| Neural network, negative binomial | 0.900 | 27,098 (25,450 to 29,254) | -10.7% (-13.0 to -7.5) | +3.3% (+1.9 to +5.2) | 3.38 | 96.4% |
| Poisson regression, negative binomial | 0.894 | 28,071 (26,394 to 30,104) | -7.5% (-9.6 to -5.1) | +7.0% (+4.4 to +9.0) | 3.46 | 96.8% |
| Moving average, normal on own errors | 0.928 | 30,241 (28,043 to 32,740) | *-0.4% (-2.1 to +1.5)* | +15.3% (+11.1 to +19.0) | 3.76 | 96.7% |
| Ridge regression, negative binomial | 0.906 | 30,300 (28,249 to 32,544) | *-0.2% (-2.2 to +2.0)* | +15.5% (+12.0 to +18.7) | 3.73 | 97.0% |
| TSB, negative binomial | 0.916 | 30,348 (28,163 to 32,926) | – | +15.7% (+11.7 to +19.0) | 3.81 | 96.6% |
| TSB, negative binomial + conformal, scaled | 0.916 | 30,348 (28,163 to 32,926) | *+0.0% (+0.0 to +0.0)* | +15.7% (+11.7 to +19.0) | 3.81 | 96.6% |
| Lasso regression, negative binomial | 0.902 | 30,439 (28,565 to 32,732) | *+0.3% (-1.5 to +2.6)* | +16.1% (+13.0 to +18.9) | 3.76 | 96.8% |
| Moving average, neg. binomial, weekday index | 0.922 | 31,219 (28,639 to 34,214) | +2.9% (+0.2 to +5.3) | +19.0% (+14.0 to +23.4) | 3.94 | 96.5% |
| Moving average, negative binomial | 0.928 | 31,800 (29,385 to 34,550) | +4.8% (+3.0 to +6.7) | +21.3% (+16.6 to +25.4) | 4.02 | 96.5% |
| Seasonal naive, own errors | 0.913 | 35,629 (32,864 to 38,730) | +17.4% (+14.6 to +20.1) | +35.8% (+30.8 to +40.0) | 4.46 | 96.8% |
| Fixed days of cover (no forecast of the spread) | – | 35,929 (32,063 to 40,681) | +18.4% (+11.2 to +27.2) | +37.0% (+27.4 to +48.2) | 4.57 | 96.4% |
| Croston, negative binomial | 0.929 | 35,958 (32,648 to 39,763) | +18.5% (+13.3 to +24.6) | +37.1% (+29.6 to +45.0) | 4.43 | 96.4% |
| Empirical quantile |  | outside the sweep (inside it in 38% of replicates) |  |  |  |  |
| Moving average, textbook normal |  | outside the sweep (inside it in 3% of replicates) |  |  |  |  |
| Moving average, Poisson |  | outside the sweep (inside it in 0% of replicates) |  |  |  |  |

With perfect foresight of demand the same policy sells 100.0% of the units with 0.00 days of supply.

## 2. Total cost against fill rate, across the service levels

Each method at each of its six service levels: the fill rate it reaches and what it
costs per day, holding cost plus the cost of lost sales. The cost setting is that of
the config: holding a unit for a day costs 1.5% of its price and a lost unit 30%,
so a lost unit costs 20 times a day of holding. Section 3 varies that ratio.
A higher level moves a method to the right: fewer lost sales, more stock. Where the
curve turns upward the extra stock costs more than the sales it saves.

![Total cost against fill rate](figures/frontier_tradeoff.png)

### Test period: fill rate and cost per day at each service level

In each cell: fill rate, then cost per day. In bold the level that is cheapest on
the validation part. For the rule without a forecast the six columns are its six
settings of cover, not service levels.

| Method | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | 62.7% · 1,030 | 75.2% · 770 | 83.9% · 616 | **89.2% · 554** | 94.4% · 588 | 97.6% · 874 |
| Moving average, textbook normal | 84.0% · 610 | 85.9% · 580 | 87.8% · 556 | 89.7% · 536 | **91.8% · 524** | 94.0% · 526 |
| TSB, negative binomial | 81.0% · 666 | 84.2% · 610 | 87.4% · 564 | **90.5% · 531** | 93.5% · 524 | 96.4% · 577 |
| Poisson regression, negative binomial | 83.8% · 601 | 86.7% · 554 | 89.6% · 516 | **92.4% · 492** | 94.9% · 494 | 97.2% · 555 |
| LightGBM, negative binomial | 84.3% · 580 | 87.1% · 534 | 89.7% · 497 | **92.3% · 473** | 94.8% · 470 | 97.1% · 518 |
| LightGBM, pinball loss | 86.3% · 542 | 88.7% · 508 | 90.8% · 483 | **92.9% · 470** | 94.9% · 472 | 96.9% · 506 |

### Test period: every method at the level that is cheapest on the validation part

| Method | Level | Fill rate | Cost per day | vs TSB, negative binomial | vs cheapest |
|---|---:|---:|---:|---:|---:|
| LightGBM, pinball loss + conformal, scaled | 0.85 | 92.9% | **470 (440 to 503)** | -11.6% (-14.3 to -8.9) | – |
| LightGBM, pinball loss | 0.85 | 92.9% | 470 (440 to 503) | -11.6% (-14.3 to -8.9) | *+0.0% (-0.0 to +0.0)* |
| XGBoost, negative binomial | 0.85 | 92.2% | 472 (442 to 505) | -11.2% (-13.7 to -8.7) | *+0.4% (-0.7 to +1.6)* |
| LightGBM, negative binomial | 0.85 | 92.3% | 473 (444 to 507) | -10.8% (-13.5 to -8.3) | *+0.8% (-0.2 to +1.8)* |
| XGBoost, pinball loss + conformal, scaled | 0.85 | 92.3% | 475 (443 to 510) | -10.5% (-13.2 to -8.0) | +1.2% (+0.2 to +2.2) |
| XGBoost, pinball loss | 0.85 | 92.2% | 475 (443 to 511) | -10.4% (-13.1 to -7.8) | +1.3% (+0.3 to +2.4) |
| Random forest, negative binomial | 0.85 | 91.9% | 480 (450 to 514) | -9.5% (-11.6 to -7.4) | +2.3% (+1.1 to +3.8) |
| Neural network, negative binomial | 0.85 | 92.1% | 482 (453 to 515) | -9.2% (-12.3 to -6.5) | +2.7% (+0.8 to +4.1) |
| Poisson regression, negative binomial | 0.85 | 92.4% | 492 (461 to 526) | -7.4% (-9.9 to -5.3) | +4.7% (+3.0 to +6.5) |
| Ridge regression, negative binomial | 0.85 | 91.4% | 521 (485 to 560) | -1.8% (-3.5 to -0.3) | +11.0% (+8.3 to +14.1) |
| Moving average, normal on own errors | 0.85 | 91.2% | 523 (486 to 563) | *-1.5% (-2.9 to +0.1)* | +11.4% (+7.8 to +15.2) |
| Moving average, textbook normal | 0.90 | 91.8% | 524 (487 to 565) | *-1.3% (-2.9 to +0.4)* | +11.6% (+8.1 to +15.7) |
| Moving average, neg. binomial, weekday index | 0.85 | 90.3% | 525 (485 to 569) | *-1.1% (-3.5 to +1.3)* | +11.9% (+7.8 to +16.6) |
| Lasso regression, negative binomial | 0.85 | 91.6% | 529 (494 to 566) | *-0.4% (-2.2 to +1.1)* | +12.6% (+10.0 to +15.4) |
| TSB, negative binomial + conformal, scaled | 0.85 | 90.5% | 531 (494 to 571) | *+0.0% (+0.0 to +0.0)* | +13.1% (+9.8 to +16.7) |
| TSB, negative binomial | 0.85 | 90.5% | 531 (494 to 571) | – | +13.1% (+9.8 to +16.7) |
| Moving average, negative binomial | 0.90 | 92.7% | 534 (495 to 577) | *+0.6% (-1.1 to +2.4)* | +13.7% (+9.8 to +18.2) |
| Empirical quantile | 0.90 | 90.9% | 536 (500 to 574) | *+0.9% (-1.5 to +3.3)* | +14.1% (+10.3 to +18.1) |
| Moving average, Poisson | 0.95 (edge) | 89.4% | 545 (499 to 599) | *+2.6% (-0.1 to +6.0)* | +16.0% (+11.3 to +21.9) |
| Fixed days of cover (no forecast of the spread) | – | 89.2% | 554 (513 to 601) | +4.4% (+2.2 to +6.7) | +18.1% (+13.7 to +23.4) |
| Seasonal naive, own errors | 0.85 | 91.4% | 581 (544 to 623) | +9.4% (+6.6 to +12.1) | +23.7% (+20.5 to +27.3) |
| Croston, negative binomial | 0.85 | 88.8% | 602 (551 to 660) | +13.4% (+8.0 to +20.6) | +28.2% (+20.1 to +37.9) |

### Validation part: fill rate and cost per day at each service level

In each cell: fill rate, then cost per day. In bold the level that is cheapest on
the validation part. For the rule without a forecast the six columns are its six
settings of cover, not service levels.

| Method | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | 63.0% · 957 | 75.3% · 738 | 84.0% · 611 | **89.4% · 568** | 94.7% · 626 | 98.1% · 938 |
| Moving average, textbook normal | 84.3% · 605 | 86.3% · 583 | 88.2% · 564 | 90.2% · 551 | **92.3% · 545** | 94.5% · 558 |
| TSB, negative binomial | 81.6% · 643 | 84.8% · 599 | 88.0% · 565 | **91.1% · 544** | 94.1% · 549 | 96.9% · 616 |
| Poisson regression, negative binomial | 84.5% · 587 | 87.4% · 553 | 90.2% · 529 | **92.8% · 518** | 95.3% · 535 | 97.6% · 609 |
| LightGBM, negative binomial | 84.1% · 587 | 86.9% · 548 | 89.6% · 519 | **92.3% · 502** | 94.9% · 508 | 97.3% · 568 |
| LightGBM, pinball loss | 85.8% · 559 | 88.3% · 530 | 90.6% · 511 | **92.7% · 502** | 94.8% · 513 | 96.9% · 562 |

### Validation part: every method at the level that is cheapest on the validation part

| Method | Level | Fill rate | Cost per day | vs TSB, negative binomial | vs cheapest |
|---|---:|---:|---:|---:|---:|
| LightGBM, negative binomial | 0.85 | 92.3% | **502 (474 to 533)** | -7.8% (-9.5 to -6.1) | – |
| XGBoost, negative binomial | 0.85 | 92.2% | 502 (472 to 535) | -7.8% (-9.5 to -5.9) | *+0.0% (-0.4 to +0.5)* |
| LightGBM, pinball loss + conformal, scaled | 0.85 | 92.7% | 502 (473 to 533) | -7.7% (-9.4 to -6.1) | *+0.1% (-0.7 to +0.8)* |
| LightGBM, pinball loss | 0.85 | 92.7% | 502 (473 to 533) | -7.7% (-9.4 to -6.1) | *+0.1% (-0.7 to +0.9)* |
| XGBoost, pinball loss | 0.85 | 92.3% | 502 (473 to 534) | -7.7% (-9.5 to -6.0) | *+0.1% (-0.7 to +0.9)* |
| XGBoost, pinball loss + conformal, scaled | 0.85 | 92.2% | 503 (473 to 535) | -7.6% (-9.4 to -5.9) | *+0.2% (-0.6 to +1.0)* |
| Random forest, negative binomial | 0.85 | 92.1% | 506 (477 to 539) | -7.0% (-8.5 to -5.5) | +0.9% (+0.2 to +1.7) |
| Neural network, negative binomial | 0.85 | 92.5% | 514 (484 to 547) | -5.6% (-7.6 to -3.7) | +2.4% (+1.5 to +3.4) |
| Poisson regression, negative binomial | 0.85 | 92.8% | 518 (489 to 550) | -4.7% (-6.3 to -3.3) | +3.3% (+2.2 to +4.4) |
| TSB, negative binomial | 0.85 | 91.1% | 544 (509 to 583) | – | +8.5% (+6.5 to +10.5) |
| TSB, negative binomial + conformal, scaled | 0.85 | 91.1% | 544 (509 to 583) | *+0.0% (+0.0 to +0.0)* | +8.5% (+6.5 to +10.5) |
| Moving average, textbook normal | 0.90 | 92.3% | 545 (510 to 583) | *+0.1% (-1.1 to +1.5)* | +8.6% (+6.6 to +10.7) |
| Moving average, normal on own errors | 0.85 | 91.8% | 545 (511 to 585) | *+0.2% (-0.9 to +1.3)* | +8.7% (+6.6 to +10.9) |
| Ridge regression, negative binomial | 0.85 | 91.9% | 545 (512 to 582) | *+0.2% (-1.0 to +1.5)* | +8.7% (+7.2 to +10.3) |
| Lasso regression, negative binomial | 0.85 | 92.2% | 550 (518 to 585) | *+1.0% (-0.2 to +2.2)* | +9.6% (+8.3 to +10.8) |
| Moving average, neg. binomial, weekday index | 0.85 | 90.7% | 551 (514 to 592) | *+1.2% (-0.5 to +2.6)* | +9.8% (+7.2 to +12.5) |
| Empirical quantile | 0.90 | 91.6% | 554 (518 to 593) | +1.7% (+0.3 to +3.3) | +10.3% (+7.9 to +12.7) |
| Moving average, negative binomial | 0.90 | 93.2% | 561 (523 to 602) | +3.1% (+1.6 to +4.5) | +11.8% (+9.3 to +14.5) |
| Moving average, Poisson | 0.95 (edge) | 89.3% | 561 (522 to 605) | +3.1% (+1.2 to +5.1) | +11.8% (+9.1 to +14.9) |
| Fixed days of cover (no forecast of the spread) | – | 89.4% | 568 (530 to 611) | +4.4% (+3.0 to +5.9) | +13.3% (+10.6 to +16.0) |
| Croston, negative binomial | 0.85 | 89.4% | 610 (567 to 658) | +12.0% (+9.0 to +15.9) | +21.5% (+17.6 to +25.9) |
| Seasonal naive, own errors | 0.85 | 92.2% | 620 (581 to 663) | +13.9% (+12.1 to +15.7) | +23.6% (+21.4 to +25.9) |

## 3. The cost ratio

A cost ratio is the cost of one lost unit over the cost of holding one unit for a day.
For each ratio every method takes the service level that was cheapest on the validation
part. The cost is stock value plus the ratio times lost sales value, per day.

![Cost against the cost ratio](figures/frontier_cost_ratio.png)

### Test period: the cheapest method at each ratio

The service level of each method was chosen on the validation part.

| Ratio | Newsvendor level | Cheapest method | Its level | Fill rate | vs TSB, negative binomial | Not told apart from it |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 0.800 | XGBoost, negative binomial | 0.70 (edge of the sweep) | 84.0% | -7.9% (-10.4 to -5.8) | LightGBM, negative binomial |
| 9 | 0.900 | XGBoost, negative binomial | 0.75 | 86.8% | -9.8% (-12.2 to -7.7) | LightGBM, negative binomial |
| 19 | 0.950 | LightGBM, pinball loss + conformal, scaled | 0.85 | 92.9% | -11.2% (-13.9 to -8.6) | LightGBM, negative binomial; XGBoost, negative binomial; LightGBM, pinball loss |
| 30 | 0.968 | LightGBM, pinball loss + conformal, scaled | 0.90 | 94.9% | -11.8% (-15.0 to -8.7) | 5 methods |
| 50 | 0.980 | LightGBM, pinball loss + conformal, scaled | 0.95 (edge of the sweep) | 97.3% | -13.4% (-17.2 to -9.9) | 5 methods |
| 100 | 0.990 | LightGBM, pinball loss + conformal, scaled | 0.95 (edge of the sweep) | 97.3% | -16.9% (-22.1 to -11.2) | XGBoost, pinball loss + conformal, scaled |
| 300 | 0.997 | LightGBM, pinball loss + conformal, scaled | 0.95 (edge of the sweep) | 97.3% | -22.3% (-29.8 to -13.2) | Poisson regression, negative binomial; XGBoost, pinball loss + conformal, scaled |

Cost against TSB, negative binomial, each method at its own level:

| Method | 4 | 9 | 19 | 30 | 50 | 100 | 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | *+0.6% (-2.3 to +3.7)* | *+0.0% (-1.1 to +1.4)* | +4.1% (+2.0 to +6.4) | +9.2% (+6.0 to +12.6) | +13.6% (+9.5 to +17.7) | +19.3% (+12.9 to +26.1) | *-5.6% (-13.6 to +2.7)* |
| Moving average, textbook normal | +4.0% (+2.7 to +5.5) | *-0.1% (-1.3 to +1.2)* | *-1.0% (-2.5 to +0.7)* | *-0.9% (-3.0 to +1.4)* | +5.1% (+1.6 to +8.9) | +19.1% (+13.7 to +24.9) | +40.5% (+31.4 to +50.5) |
| Poisson regression, negative binomial | *-0.3% (-2.7 to +1.8)* | -2.9% (-5.2 to -0.8) | -7.0% (-9.5 to -5.0) | -8.4% (-11.2 to -6.1) | -8.2% (-11.1 to -5.9) | -12.9% (-16.9 to -9.3) | -19.9% (-25.4 to -14.2) |
| LightGBM, negative binomial | -7.5% (-9.8 to -5.3) | -9.7% (-12.3 to -7.4) | -10.7% (-13.3 to -8.2) | -11.4% (-14.2 to -8.9) | -11.9% (-14.7 to -9.3) | -13.7% (-18.1 to -9.4) | -16.5% (-23.7 to -9.1) |
| LightGBM, pinball loss | -2.7% (-5.3 to -0.4) | -8.9% (-11.4 to -6.5) | -11.2% (-13.9 to -8.6) | -11.7% (-14.9 to -8.5) | -13.0% (-16.7 to -9.3) | -13.7% (-19.3 to -7.5) | -14.9% (-23.5 to -4.7) |

The service level each method takes:

| Method | 4 | 9 | 19 | 30 | 50 | 100 | 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Moving average, textbook normal | 0.70 | 0.70 | 0.90 | 0.95 | 0.95 | 0.95 | 0.95 |
| TSB, negative binomial | 0.70 | 0.75 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |
| Poisson regression, negative binomial | 0.70 | 0.70 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |
| LightGBM, negative binomial | 0.70 | 0.75 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |
| LightGBM, pinball loss | 0.70 | 0.70 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |

How much dearer the level named by the newsvendor rule is than the level the
method takes. Zero where the two are the same level:

| Method | 4 | 9 | 19 |
|---|---:|---:|---:|
| Moving average, textbook normal | +9.1% (+8.3 to +10.1) | +6.5% (+4.2 to +9.1) | *+1.0% (-0.2 to +2.4)* |
| TSB, negative binomial | +11.7% (+10.5 to +13.0) | +12.4% (+9.7 to +15.3) | +10.3% (+7.6 to +13.2) |
| Poisson regression, negative binomial | +13.0% (+11.8 to +14.1) | +13.7% (+10.4 to +16.9) | +14.4% (+11.6 to +17.0) |
| LightGBM, negative binomial | +12.5% (+11.2 to +13.8) | +13.7% (+11.4 to +16.1) | +11.1% (+8.3 to +13.6) |
| LightGBM, pinball loss | +13.0% (+12.0 to +14.0) | +14.3% (+11.8 to +17.1) | +9.0% (+7.0 to +11.3) |

Choosing the level on the validation part costs little: against the level that
turned out cheapest on the test period, the dearest case over all methods and ratios is +5.2%.

### Validation part: the cheapest method at each ratio

The service level of each method was chosen on the same part, so in hindsight.

| Ratio | Newsvendor level | Cheapest method | Its level | Fill rate | vs TSB, negative binomial | Not told apart from it |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 0.800 | XGBoost, negative binomial | 0.70 (edge of the sweep) | 83.8% | -6.1% (-8.1 to -4.2) | Fixed days of cover (no forecast of the spread) |
| 9 | 0.900 | XGBoost, negative binomial | 0.75 | 86.7% | -7.2% (-8.8 to -5.5) | LightGBM, negative binomial |
| 19 | 0.950 | LightGBM, negative binomial | 0.85 | 92.3% | -7.7% (-9.4 to -6.1) | 5 methods |
| 30 | 0.968 | XGBoost, pinball loss + conformal, scaled | 0.90 | 94.6% | -8.2% (-10.0 to -6.4) | LightGBM, negative binomial; XGBoost, negative binomial; XGBoost, pinball loss |
| 50 | 0.980 | XGBoost, pinball loss | 0.95 (edge of the sweep) | 96.7% | -9.4% (-11.6 to -7.4) | LightGBM, negative binomial; XGBoost, negative binomial; XGBoost, pinball loss + conformal, scaled |
| 100 | 0.990 | XGBoost, pinball loss + conformal, scaled | 0.95 (edge of the sweep) | 97.1% | -9.9% (-12.6 to -7.2) | 5 methods |
| 300 | 0.997 | Poisson regression, negative binomial | 0.95 (edge of the sweep) | 97.6% | -15.0% (-18.8 to -11.2) | LightGBM, pinball loss + conformal, scaled |

Cost against TSB, negative binomial, each method at its own level:

| Method | 4 | 9 | 19 | 30 | 50 | 100 | 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | -6.0% (-8.6 to -3.4) | *+0.7% (-0.3 to +1.7)* | +4.1% (+2.7 to +5.6) | +11.4% (+8.9 to +14.2) | +12.6% (+10.2 to +15.2) | +24.7% (+19.5 to +30.1) | *-1.8% (-7.6 to +4.7)* |
| Moving average, textbook normal | +5.8% (+4.7 to +7.0) | *+0.6% (-0.3 to +1.6)* | *+0.4% (-0.8 to +1.7)* | *+0.3% (-1.1 to +1.7)* | +2.7% (+0.5 to +4.9) | +16.5% (+13.2 to +19.9) | +41.2% (+35.6 to +47.3) |
| Poisson regression, negative binomial | *+0.9% (-1.6 to +3.1)* | -3.3% (-5.2 to -1.6) | -4.4% (-6.0 to -3.0) | -4.8% (-6.3 to -3.3) | -4.4% (-5.9 to -2.9) | -8.2% (-10.3 to -6.1) | -15.0% (-18.8 to -11.2) |
| LightGBM, negative binomial | -5.5% (-7.4 to -3.7) | -6.9% (-8.5 to -5.4) | -7.7% (-9.4 to -6.1) | -8.0% (-9.8 to -6.0) | -8.2% (-10.4 to -5.2) | -8.7% (-11.4 to -5.6) | -9.6% (-13.7 to -5.2) |
| LightGBM, pinball loss | *-0.3% (-2.5 to +1.7)* | -6.1% (-7.8 to -4.4) | -7.5% (-9.2 to -5.8) | -7.4% (-9.0 to -5.8) | -7.8% (-9.6 to -6.2) | -6.8% (-9.5 to -4.1) | -5.0% (-9.5 to -0.1) |

The service level each method takes:

| Method | 4 | 9 | 19 | 30 | 50 | 100 | 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Moving average, textbook normal | 0.70 | 0.70 | 0.90 | 0.95 | 0.95 | 0.95 | 0.95 |
| TSB, negative binomial | 0.70 | 0.75 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |
| Poisson regression, negative binomial | 0.70 | 0.70 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |
| LightGBM, negative binomial | 0.70 | 0.75 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |
| LightGBM, pinball loss | 0.70 | 0.70 | 0.85 | 0.90 | 0.95 | 0.95 | 0.95 |

How much dearer the level named by the newsvendor rule is than the level the
method takes. Zero where the two are the same level:

| Method | 4 | 9 | 19 |
|---|---:|---:|---:|
| Moving average, textbook normal | +10.0% (+9.4 to +10.6) | +10.1% (+8.5 to +11.7) | +2.9% (+2.1 to +3.7) |
| TSB, negative binomial | +13.8% (+13.0 to +14.7) | +17.1% (+15.1 to +19.2) | +14.7% (+12.5 to +16.9) |
| Poisson regression, negative binomial | +15.4% (+14.7 to +16.1) | +21.7% (+19.8 to +23.7) | +18.8% (+17.1 to +20.6) |
| LightGBM, negative binomial | +13.4% (+12.7 to +14.2) | +17.1% (+15.7 to +18.7) | +14.7% (+12.5 to +17.8) |
| LightGBM, pinball loss | +13.3% (+12.6 to +14.0) | +18.0% (+16.4 to +19.7) | +13.1% (+11.4 to +14.8) |

## 4. Does the forecast ranking carry over to the decision?

Spearman rank correlation, across the forecasting methods, of the pinball loss with
the stock held at a fill rate and with the cost at a ratio. One is full agreement.

### Test period

| Pinball loss against | Methods | Rank correlation |
|---|---:|---:|
| stock at a fill rate: 90% | 20 | 0.88 |
| stock at a fill rate: 95% | 17 | 0.97 |
| cost at a ratio: 4 to 1 | 21 | 0.66 |
| cost at a ratio: 9 to 1 | 21 | 0.89 |
| cost at a ratio: 19 to 1 | 21 | 0.96 |
| cost at a ratio: 30 to 1 | 21 | 0.96 |
| cost at a ratio: 50 to 1 | 21 | 0.97 |
| cost at a ratio: 100 to 1 | 21 | 0.95 |
| cost at a ratio: 300 to 1 | 21 | 0.86 |

### Validation part

| Pinball loss against | Methods | Rank correlation |
|---|---:|---:|
| stock at a fill rate: 90% | 20 | 0.89 |
| stock at a fill rate: 95% | 18 | 0.93 |
| cost at a ratio: 4 to 1 | 21 | 0.56 |
| cost at a ratio: 9 to 1 | 21 | 0.88 |
| cost at a ratio: 19 to 1 | 21 | 0.94 |
| cost at a ratio: 30 to 1 | 21 | 0.93 |
| cost at a ratio: 50 to 1 | 21 | 0.93 |
| cost at a ratio: 100 to 1 | 21 | 0.91 |
| cost at a ratio: 300 to 1 | 21 | 0.77 |

## 5. By demand pattern

Items are classed by their history before the part starts (Syntetos, Boylan and
Croston: smooth, erratic, intermittent, lumpy). Items and weeks are resampled inside
each class. At one service level a smooth item is served far better than a lumpy one,
so no single fill rate lies inside the sweep of every class. Stock is compared at the fill rate that TSB, negative binomial reaches in the class at the 0.85 level.

![By demand pattern](figures/frontier_patterns.png)

### Test period

| Pattern | Items | Share of units asked for | Fill rate compared at |
|---|---:|---:|---:|
| smooth | 151 | 32.3% | 93.5% |
| erratic | 59 | 9.4% | 90.6% |
| intermittent | 838 | 36.8% | 89.5% |
| lumpy | 389 | 21.4% | 87.7% |

Pinball loss against TSB, negative binomial:

| Method | smooth | erratic | intermittent | lumpy |
|---|---:|---:|---:|---:|
| Moving average, textbook normal | *+1.3% (-2.3 to +5.7)* | +12.4% (+4.6 to +22.8) | *+1.8% (-0.2 to +4.2)* | +3.9% (+1.3 to +7.1) |
| Poisson regression, negative binomial | -12.9% (-18.3 to -8.1) | -7.1% (-11.8 to -1.5) | -6.6% (-8.6 to -4.6) | -5.2% (-7.3 to -3.0) |
| LightGBM, negative binomial | -15.4% (-21.3 to -9.8) | -11.7% (-16.7 to -6.0) | -12.7% (-15.7 to -9.9) | -9.4% (-12.1 to -7.0) |
| LightGBM, pinball loss | -16.7% (-22.2 to -11.7) | -10.8% (-17.0 to -3.6) | -13.5% (-17.0 to -10.4) | -9.3% (-12.1 to -6.5) |

Stock at that fill rate against TSB, negative binomial.
An empty cell means that the sweep of the method does not contain it:

| Method | smooth | erratic | intermittent | lumpy |
|---|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | *+2.2% (-3.9 to +9.4)* | *+7.3% (-2.1 to +32.2)* | +10.0% (+0.5 to +15.2) | +10.4% (+4.5 to +14.7) |
| Moving average, textbook normal | *-3.4% (-8.2 to +0.8)* | *+9.7% (-3.4 to +25.4)* | *+1.3% (-2.5 to +4.3)* | *+2.5% (-2.4 to +6.3)* |
| Poisson regression, negative binomial | -18.1% (-25.8 to -12.3) | *-6.7% (-16.5 to +2.2)* | -4.1% (-8.5 to -1.4) | *-1.9% (-6.2 to +0.9)* |
| LightGBM, negative binomial | -25.0% (-33.0 to -17.5) | -12.4% (-22.0 to -3.5) | -14.6% (-19.4 to -11.4) | -8.8% (-13.6 to -5.6) |
| LightGBM, pinball loss | -26.4% (-34.5 to -19.2) | *-9.8% (-21.1 to +0.6)* | -12.7% (-17.6 to -9.4) | -7.0% (-11.9 to -3.4) |

### Validation part

| Pattern | Items | Share of units asked for | Fill rate compared at |
|---|---:|---:|---:|
| smooth | 169 | 35.5% | 93.6% |
| erratic | 68 | 10.8% | 91.8% |
| intermittent | 838 | 34.0% | 90.0% |
| lumpy | 353 | 19.5% | 88.0% |
| too_sparse | 9 | 0.2% | 91.7% |

Pinball loss against TSB, negative binomial:

| Method | smooth | erratic | intermittent | lumpy | too_sparse |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | +3.5% (+0.8 to +6.9) | +12.8% (+7.4 to +19.0) | +4.7% (+3.2 to +6.6) | +6.7% (+4.7 to +8.9) | *-7.5% (-24.1 to +5.4)* |
| Poisson regression, negative binomial | -13.2% (-15.8 to -10.5) | -9.6% (-12.9 to -6.2) | -4.4% (-6.6 to -2.7) | -4.7% (-6.0 to -3.3) | *-7.1% (-14.3 to +0.3)* |
| LightGBM, negative binomial | -18.3% (-21.6 to -15.1) | -15.6% (-19.7 to -11.4) | -11.4% (-14.2 to -9.3) | -10.8% (-12.8 to -8.9) | -14.0% (-27.8 to -4.8) |
| LightGBM, pinball loss | -19.3% (-22.7 to -16.0) | -15.4% (-19.6 to -11.2) | -10.9% (-13.2 to -8.9) | -10.4% (-12.6 to -8.3) | -15.2% (-28.5 to -6.3) |

Stock at that fill rate against TSB, negative binomial.
An empty cell means that the sweep of the method does not contain it:

| Method | smooth | erratic | intermittent | lumpy | too_sparse |
|---|---:|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | +4.6% (+0.2 to +10.0) | +24.2% (+8.9 to +37.5) | +11.8% (+6.3 to +16.4) | +10.3% (+6.2 to +13.7) |  |
| Moving average, textbook normal | *-1.0% (-4.4 to +2.2)* | +9.5% (+1.8 to +16.8) | *+1.5% (-1.4 to +3.9)* | *+3.5% (-0.2 to +6.1)* |  |
| Poisson regression, negative binomial | -14.9% (-19.3 to -11.4) | -11.5% (-17.3 to -7.3) | *-1.7% (-6.5 to +1.9)* | *-0.8% (-3.9 to +1.4)* |  |
| LightGBM, negative binomial | -19.5% (-23.9 to -15.6) | -16.5% (-22.1 to -11.8) | -7.8% (-11.9 to -4.3) | -7.9% (-11.3 to -5.5) |  |
| LightGBM, pinball loss | -20.2% (-24.7 to -16.3) | -14.8% (-21.1 to -9.5) | -6.1% (-10.4 to -3.0) | -5.3% (-8.9 to -2.6) |  |

### One method for all items, or one per pattern?

For each pattern the method with the lowest pinball loss on the validation part:

| Pattern | Method chosen |
|---|---:|
| erratic | XGBoost, negative binomial |
| intermittent | LightGBM, negative binomial |
| lumpy | XGBoost, negative binomial |
| smooth | LightGBM, pinball loss + conformal, scaled |
| too_sparse | XGBoost, negative binomial |

Against the single method with the lowest pinball loss on validation, XGBoost, negative binomial:

| Part | Pinball loss | Stock at a 95% fill rate |
|---|---:|---:|
| Test period | *-0.34% (-0.91 to +0.17)* | *-0.08% (-1.78 to +1.40)* |
| Validation part (chosen on it) | *-0.33% (-0.72 to +0.03)* | *+0.20% (-0.88 to +1.20)* |

## 6. Lead time and review period

The same methods, fitted anew for another protection interval (lead time plus
review period) with the hyperparameters tuned for the default one. Stock is
compared at a 95% fill rate.

- **default**: lead time 2 days, an order every day
- **lead_1**: lead time 1 day, an order every day
- **lead_3**: lead time 3 days, an order every day
- **lead_7**: lead time 7 days, an order every day
- **weekly_review**: lead time 2 days, an order every 7 days

![Lead time and review period](figures/frontier_scenarios.png)

### Test period

| Scenario | Protection interval | Method with the least stock | vs TSB, negative binomial | Not told apart from it | Rank correlation, pinball loss and stock | TSB, negative binomial: days of supply | its stock against the default | square-root rule |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 3 days | XGBoost, negative binomial | -18.4% (-21.7 to -14.9) | LightGBM, negative binomial; LightGBM, pinball loss + conformal, scaled; LightGBM, pinball loss | 0.97 | 3.23 | × 1.00 | × 1.00 |
| lead_1 | 2 days | LightGBM, negative binomial | -17.1% (-21.2 to -13.5) | XGBoost, negative binomial; LightGBM, pinball loss + conformal, scaled; LightGBM, pinball loss | 0.98 | 2.55 | × 0.79 | × 0.82 |
| lead_3 | 4 days | LightGBM, negative binomial | -18.0% (-21.5 to -13.7) | 5 methods | 0.95 | 3.79 | × 1.17 | × 1.15 |
| lead_7 | 8 days | LightGBM, pinball loss + conformal, scaled | -22.0% (-27.6 to -13.3) | LightGBM, pinball loss; XGBoost, pinball loss | 0.96 | 6.44 | × 1.97 | × 1.63 |
| weekly_review | 9 days | LightGBM, pinball loss | -13.3% (-18.0 to -9.3) | LightGBM, pinball loss + conformal, scaled; Random forest, negative binomial; LightGBM, negative binomial | 0.97 | 7.55 | × 2.28 | × 1.73 |

Stock against TSB, negative binomial:

| Method | default | lead_1 | lead_3 | lead_7 | weekly_review |
|---|---:|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | +19.9% (+7.4 to +33.6) | +25.1% (+16.6 to +33.9) | +13.3% (+7.9 to +31.3) | +15.1% (+5.9 to +26.2) | +8.1% (+3.9 to +20.0) |
| Moving average, textbook normal |  |  |  |  | -3.9% (-6.9 to -0.2) |
| Poisson regression, negative binomial | -11.9% (-14.7 to -8.0) | -11.3% (-15.1 to -7.7) | -10.7% (-13.6 to -6.5) | -11.3% (-15.4 to -3.2) | -6.0% (-10.5 to -1.6) |
| LightGBM, negative binomial | -18.3% (-21.7 to -14.5) | -17.1% (-21.2 to -13.5) | -18.0% (-21.5 to -13.7) | -17.1% (-23.1 to -8.9) | -11.6% (-16.1 to -7.8) |
| LightGBM, pinball loss | -17.4% (-21.0 to -13.1) | -15.9% (-19.3 to -11.6) | -17.0% (-21.1 to -12.6) | -20.5% (-27.0 to -12.4) | -13.3% (-18.0 to -9.3) |

Pinball loss against TSB, negative binomial:

| Method | default | lead_1 | lead_3 | lead_7 | weekly_review |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | +3.2% (+1.3 to +4.9) | +3.5% (+2.2 to +4.9) | +3.1% (+0.9 to +5.3) | *+2.8% (-0.5 to +6.3)* | *+1.9% (-1.6 to +5.6)* |
| Poisson regression, negative binomial | -7.6% (-9.6 to -5.9) | -7.5% (-9.5 to -5.9) | -6.8% (-8.6 to -5.0) | -6.0% (-8.1 to -3.6) | -7.5% (-9.6 to -5.0) |
| LightGBM, negative binomial | -12.3% (-14.5 to -10.2) | -11.8% (-14.0 to -9.9) | -12.0% (-14.2 to -9.8) | -11.6% (-14.1 to -8.6) | -13.1% (-15.7 to -10.2) |
| LightGBM, pinball loss | -12.8% (-15.3 to -10.5) | -11.8% (-14.2 to -9.6) | -12.6% (-15.1 to -10.1) | -13.4% (-16.7 to -9.5) | -15.3% (-18.4 to -11.5) |

### Validation part

| Scenario | Protection interval | Method with the least stock | vs TSB, negative binomial | Not told apart from it | Rank correlation, pinball loss and stock | TSB, negative binomial: days of supply | its stock against the default | square-root rule |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 3 days | LightGBM, negative binomial | -13.6% (-16.0 to -10.5) | XGBoost, negative binomial | 0.93 | 3.81 | × 1.00 | × 1.00 |
| lead_1 | 2 days | LightGBM, negative binomial | -13.7% (-16.5 to -10.8) | XGBoost, negative binomial | 0.95 | 2.98 | × 0.78 | × 0.82 |
| lead_3 | 4 days | XGBoost, negative binomial | -12.2% (-14.7 to -8.6) | 6 methods | 0.92 | 4.48 | × 1.18 | × 1.15 |
| lead_7 | 8 days | XGBoost, pinball loss + conformal, scaled | -13.2% (-17.3 to -9.9) | 4 methods | 0.87 | 7.54 | × 1.97 | × 1.63 |
| weekly_review | 9 days | LightGBM, negative binomial | -10.5% (-13.3 to -7.6) | 6 methods | 0.93 | 8.60 | × 2.21 | × 1.73 |

Stock against TSB, negative binomial:

| Method | default | lead_1 | lead_3 | lead_7 | weekly_review |
|---|---:|---:|---:|---:|---:|
| Fixed days of cover (no forecast of the spread) | +18.4% (+11.2 to +27.2) | +26.9% (+21.6 to +32.2) | +17.3% (+12.4 to +22.8) | +15.6% (+9.0 to +20.9) | +10.2% (+6.8 to +13.6) |
| Moving average, textbook normal |  |  |  |  | *-0.4% (-2.8 to +2.1)* |
| Poisson regression, negative binomial | -7.5% (-9.6 to -5.1) | -8.8% (-10.9 to -5.8) | -5.8% (-8.3 to -3.2) | -6.8% (-10.6 to -4.6) | -6.1% (-8.8 to -3.6) |
| LightGBM, negative binomial | -13.6% (-16.0 to -10.5) | -13.7% (-16.5 to -10.8) | -11.9% (-14.7 to -8.0) | -11.7% (-16.0 to -8.8) | -10.5% (-13.3 to -7.6) |
| LightGBM, pinball loss | -10.8% (-13.5 to -8.1) | -11.7% (-14.4 to -8.8) | -10.4% (-13.2 to -7.4) | -10.5% (-15.2 to -6.8) | -10.1% (-13.3 to -6.8) |

Pinball loss against TSB, negative binomial:

| Method | default | lead_1 | lead_3 | lead_7 | weekly_review |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | +5.7% (+4.4 to +7.2) | +6.3% (+5.2 to +7.6) | +5.6% (+4.0 to +7.3) | +4.5% (+2.3 to +6.9) | +3.8% (+1.5 to +6.2) |
| Poisson regression, negative binomial | -7.2% (-8.6 to -5.8) | -7.3% (-8.8 to -6.0) | -6.5% (-7.9 to -5.2) | -7.0% (-8.6 to -5.6) | -7.9% (-9.5 to -6.5) |
| LightGBM, negative binomial | -13.4% (-15.1 to -11.8) | -12.6% (-14.3 to -11.2) | -13.2% (-14.9 to -11.6) | -13.5% (-15.6 to -11.6) | -14.6% (-16.7 to -12.6) |
| LightGBM, pinball loss | -13.3% (-15.0 to -11.7) | -12.5% (-14.1 to -10.9) | -13.0% (-14.7 to -11.4) | -13.5% (-15.7 to -11.4) | -14.6% (-17.0 to -12.5) |

## 7. The service level under lost sales

Which service level is cheapest at a cost ratio, and can a formula name it? Two
rules are set against the level each method takes on the validation part.

- The **newsvendor rule** names `ratio / (1 + ratio)`: a unit left over costs one day
  of holding. It is the rule for backorders, and for one period with no lead time.
- The **interval rule** names `ratio / (ratio + protection interval)`: a unit left
  over costs one day of holding for every day of the protection interval. With lost
  sales and a lead time the cost of an order-up-to level lies between the costs of
  two backorder systems (Huh, Janakiraman, Muckstadt and Rusmevichientong 2009,
  lemma 5). Under a daily review this rule names the cheapest level of the lower of
  the two. That it names the cheapest level here is a claim to test, not a result of
  that paper, and the argument does not cover a review period of several days.

**Days of holding implied.** For each ratio the cheapest level is located between the
levels of the sweep, with a parabola through the cheapest level and its two
neighbours. `ratio * (1 - level) / level` is then the days of holding per unit left
over at which the newsvendor formula would name that level. The newsvendor rule says
1, the interval rule the protection interval, given in the head of each column. Each
cell is the median over the ratios whose cheapest level on the validation part is
not at an edge of the sweep, with their number in brackets:

![Days of holding implied by the level taken](figures/frontier_levels.png)

| Method | lead_1: 2 days | default: 3 days | lead_3: 4 days | lead_7: 8 days | weekly_review: 9 days |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | 2.4 (2.1 to 2.6) [3] | 2.9 (2.5 to 2.9) [2] | 3.5 (3.0 to 3.6) [3] | 5.8 (4.9 to 6.5) [3] | 11.7 (9.8 to 13.3) [3] |
| TSB, negative binomial | 2.3 (2.1 to 2.5) [4] | 3.2 (3.0 to 3.4) [6] | 4.2 (3.9 to 4.6) [6] | 8.8 (7.9 to 9.8) [6] | 17.1 (15.1 to 18.9) [4] |
| Poisson regression, negative binomial | 2.7 (2.6 to 2.9) [5] | 3.7 (3.5 to 4.0) [5] | 4.8 (4.5 to 5.2) [6] | 8.7 (8.1 to 9.6) [6] | 13.5 (12.4 to 14.4) [5] |
| LightGBM, negative binomial | 2.4 (2.3 to 2.5) [4] | 3.3 (3.1 to 3.4) [6] | 4.2 (3.9 to 4.5) [6] | 7.9 (7.2 to 8.5) [5] | 13.8 (12.8 to 14.7) [5] |
| LightGBM, pinball loss | 2.7 (2.6 to 2.9) [5] | 3.6 (3.4 to 3.8) [5] | 4.3 (3.9 to 4.6) [5] | 7.4 (6.7 to 8.0) [5] | 13.1 (11.9 to 14.2) [4] |

The level TSB, negative binomial takes at each ratio on the validation part. In each cell: the level the
interval rule names, then the level of the sweep that is cheapest:

| Ratio | Newsvendor rule | lead_1: 2 days | default: 3 days | lead_3: 4 days | lead_7: 8 days | weekly_review: 9 days |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 0.800 | 0.667 · 0.70 (edge) | 0.571 · 0.70 (edge) | 0.500 · 0.70 (edge) | 0.333 · 0.70 (edge) | 0.308 · 0.70 (edge) |
| 6 | 0.857 | 0.750 · 0.70 (edge) | 0.667 · 0.70 (edge) | 0.600 · 0.70 (edge) | 0.429 · 0.70 (edge) | 0.400 · 0.70 (edge) |
| 9 | 0.900 | 0.818 · 0.80 | 0.750 · 0.75 | 0.692 · 0.70 (edge) | 0.529 · 0.70 (edge) | 0.500 · 0.70 (edge) |
| 13 | 0.929 | 0.867 · 0.85 | 0.812 · 0.80 | 0.765 · 0.75 | 0.619 · 0.70 (edge) | 0.591 · 0.70 (edge) |
| 19 | 0.950 | 0.905 · 0.90 | 0.864 · 0.85 | 0.826 · 0.80 | 0.704 · 0.70 (edge) | 0.679 · 0.70 (edge) |
| 25 | 0.962 | 0.926 · 0.90 | 0.893 · 0.90 | 0.862 · 0.85 | 0.758 · 0.75 | 0.735 · 0.70 (edge) |
| 30 | 0.968 | 0.938 · 0.95 (edge) | 0.909 · 0.90 | 0.882 · 0.90 | 0.789 · 0.80 | 0.769 · 0.70 (edge) |
| 40 | 0.976 | 0.952 · 0.95 (edge) | 0.930 · 0.90 | 0.909 · 0.90 | 0.833 · 0.80 | 0.816 · 0.70 (edge) |
| 50 | 0.980 | 0.962 · 0.95 (edge) | 0.943 · 0.95 (edge) | 0.926 · 0.90 | 0.862 · 0.85 | 0.847 · 0.75 |
| 70 | 0.986 | 0.972 · 0.95 (edge) | 0.959 · 0.95 (edge) | 0.946 · 0.95 (edge) | 0.897 · 0.90 | 0.886 · 0.80 |
| 100 | 0.990 | 0.980 · 0.95 (edge) | 0.971 · 0.95 (edge) | 0.962 · 0.95 (edge) | 0.926 · 0.90 | 0.917 · 0.85 |
| 150 | 0.993 | 0.987 · 0.95 (edge) | 0.980 · 0.95 (edge) | 0.974 · 0.95 (edge) | 0.949 · 0.95 (edge) | 0.943 · 0.90 |
| 300 | 0.997 | 0.993 · 0.95 (edge) | 0.990 · 0.95 (edge) | 0.987 · 0.95 (edge) | 0.974 · 0.95 (edge) | 0.971 · 0.95 (edge) |

**What each rule costs.** Each rule is rounded to the nearest level of the sweep and
paid for on the part named, against the level chosen on the validation part. Each
cell is the mean over the ratios at which the rule lies inside the sweep; the two
rules are inside it at different ratios. Below zero the rule was cheaper than the
search. On the validation part no rule can be cheaper, since the level was chosen
there.

Test period, the interval rule against the level chosen on validation:

| Method | lead_1: 2 days | default: 3 days | lead_3: 4 days | lead_7: 8 days | weekly_review: 9 days |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | *+0.02% (-0.08 to +0.13)* | +0.89% (+0.50 to +1.27) | +1.03% (+0.65 to +1.39) | +2.25% (+1.36 to +3.17) | +0.34% (+0.19 to +0.51) |
| TSB, negative binomial | *-0.20% (-0.45 to +0.07)* | -0.34% (-0.55 to -0.11) | -0.44% (-0.78 to -0.10) | *-0.38% (-0.95 to +0.18)* | +1.40% (+0.36 to +2.43) |
| Poisson regression, negative binomial | *+0.33% (-0.15 to +0.78)* | -0.39% (-0.81 to -0.02) | *-0.29% (-0.72 to +0.13)* | -0.49% (-0.90 to -0.07) | *+0.10% (-0.64 to +0.83)* |
| LightGBM, negative binomial | *-0.07% (-0.30 to +0.15)* | -0.23% (-0.45 to -0.03) | -0.41% (-0.68 to -0.14) | *+0.00% (+0.00 to +0.00)* | *+0.38% (-0.39 to +1.11)* |
| LightGBM, pinball loss | *+0.21% (-0.21 to +0.63)* | -0.34% (-0.57 to -0.10) | *-0.05% (-0.14 to +0.04)* | +0.41% (+0.20 to +0.65) | *+0.22% (-0.23 to +0.66)* |

Test period, the newsvendor rule against the level chosen on validation:

| Method | lead_1: 2 days | default: 3 days | lead_3: 4 days | lead_7: 8 days | weekly_review: 9 days |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | +2.79% (+1.87 to +3.76) | +4.60% (+3.44 to +5.95) | +6.31% (+4.83 to +7.97) | +11.97% (+9.08 to +14.88) | +18.50% (+16.93 to +20.31) |
| TSB, negative binomial | +4.69% (+3.27 to +6.18) | +10.90% (+8.82 to +13.19) | +16.29% (+13.22 to +19.27) | +37.43% (+31.65 to +43.08) | +45.21% (+42.02 to +48.34) |
| Poisson regression, negative binomial | +7.67% (+5.87 to +9.40) | +13.34% (+11.00 to +15.48) | +18.16% (+15.10 to +21.04) | +33.99% (+29.38 to +38.49) | +38.11% (+34.87 to +41.26) |
| LightGBM, negative binomial | +5.59% (+4.20 to +6.98) | +11.88% (+9.77 to +13.86) | +16.09% (+13.50 to +18.66) | +32.60% (+28.13 to +36.75) | +38.22% (+34.79 to +41.24) |
| LightGBM, pinball loss | +7.16% (+5.67 to +8.69) | +10.93% (+9.26 to +12.78) | +13.82% (+11.41 to +16.40) | +22.82% (+18.95 to +26.95) | +29.17% (+26.16 to +32.16) |

Validation part, the interval rule against the level chosen on validation:

| Method | lead_1: 2 days | default: 3 days | lead_3: 4 days | lead_7: 8 days | weekly_review: 9 days |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | +0.24% (+0.15 to +0.32) | +0.38% (+0.13 to +0.62) | +0.46% (+0.19 to +0.74) | +1.04% (+0.53 to +1.56) | +0.46% (+0.36 to +0.54) |
| TSB, negative binomial | +0.25% (+0.05 to +0.47) | *+0.01% (-0.16 to +0.20)* | *+0.14% (-0.11 to +0.39)* | *+0.24% (-0.11 to +0.60)* | +2.88% (+1.97 to +3.77) |
| Poisson regression, negative binomial | +1.22% (+0.93 to +1.52) | +0.50% (+0.25 to +0.76) | +0.67% (+0.41 to +0.93) | *+0.26% (-0.02 to +0.53)* | +1.08% (+0.63 to +1.53) |
| LightGBM, negative binomial | +0.41% (+0.25 to +0.62) | *+0.05% (-0.12 to +0.28)* | *+0.07% (-0.14 to +0.30)* | *+0.00% (+0.00 to +0.00)* | +1.14% (+0.74 to +1.56) |
| LightGBM, pinball loss | +0.87% (+0.58 to +1.17) | *+0.10% (-0.06 to +0.28)* | +0.07% (+0.01 to +0.13) | *+0.05% (-0.06 to +0.17)* | +0.77% (+0.49 to +1.02) |

Validation part, the newsvendor rule against the level chosen on validation:

| Method | lead_1: 2 days | default: 3 days | lead_3: 4 days | lead_7: 8 days | weekly_review: 9 days |
|---|---:|---:|---:|---:|---:|
| Moving average, textbook normal | +4.43% (+3.72 to +5.16) | +6.31% (+5.55 to +7.11) | +8.45% (+7.44 to +9.50) | +14.35% (+12.92 to +15.88) | +19.38% (+18.18 to +20.65) |
| TSB, negative binomial | +7.49% (+6.31 to +8.74) | +14.63% (+12.95 to +16.33) | +21.00% (+18.88 to +23.20) | +40.69% (+37.22 to +44.29) | +47.60% (+44.89 to +50.62) |
| Poisson regression, negative binomial | +11.41% (+10.36 to +12.47) | +18.00% (+16.60 to +19.50) | +23.68% (+22.05 to +25.39) | +38.28% (+35.88 to +40.78) | +41.23% (+39.12 to +43.49) |
| LightGBM, negative binomial | +8.15% (+7.27 to +9.23) | +14.54% (+12.99 to +16.61) | +19.73% (+17.95 to +21.90) | +35.19% (+32.90 to +37.77) | +40.68% (+38.66 to +42.87) |
| LightGBM, pinball loss | +9.13% (+8.18 to +10.07) | +13.60% (+12.46 to +14.77) | +16.92% (+15.69 to +18.24) | +28.05% (+26.20 to +30.15) | +32.10% (+30.33 to +34.03) |

A rule is tested only where it names a level inside the sweep, and to the nearest
of its six levels. The level a rule names is a stated level: a method that misses
its stated level by a different amount takes a different one.

## 8. Service fixed in advance

Section 1 reads each method where its own sweep reaches a fill rate on the period it
is scored on. That is a look back: it says how much stock two forecasts need for the
same service, not that a planner who names a target before the period would have
reached it. Here the level is fixed on the validation part: the lowest level at which
the method reaches the target there. It is kept for the test period, and nothing of
the test period chooses anything.

- **Fill rate on validation** is what the level gave where it was chosen: at or above
  the target by construction.
- **Against the target** is the fill rate on the test period less the target, in
  points. Below zero the target was missed. In *italics* the interval includes zero:
  the level is not shown to miss the target or to exceed it.
- The intervals cover the draw of items and weeks of the test period with the level
  held fixed. They do not cover the choice of the level.
- At a level fixed in advance the methods reach different fill rates, so the stock
  here is not stock for the same service. That is section 1.
- A level marked (edge) is the lowest of its sweep: a lower one might reach the
  target too.

### Test period: the level that reaches a 90% fill rate on the validation part

| Method | Level fixed | Fill rate on validation | Fill rate on test | Against the target, points | Stock on hand, value | Cost per day |
|---|---:|---:|---:|---:|---:|---:|
| Empirical quantile | 0.90 | 91.6% | 90.9% (89.8 to 92.0) | *+0.92 (-0.17 to +1.98)* | 20,071 (18,735 to 21,484) | 536 (500 to 574) |
| Seasonal naive, own errors | 0.85 | 92.2% | 91.4% (90.4 to 92.4) | +1.43 (+0.40 to +2.42) | 24,059 (22,134 to 25,953) | 581 (544 to 623) |
| Moving average, textbook normal | 0.85 | 90.2% | 89.7% (88.7 to 90.8) | *-0.26 (-1.26 to +0.77)* | 18,372 (17,267 to 19,560) | 536 (496 to 581) |
| Moving average, normal on own errors | 0.85 | 91.8% | 91.2% (90.3 to 92.1) | +1.19 (+0.27 to +2.10) | 19,962 (18,709 to 21,383) | 523 (486 to 563) |
| Moving average, Poisson |  | no level of the sweep reaches it on validation |  |  |  |  |
| Moving average, negative binomial | 0.90 | 93.2% | 92.7% (91.9 to 93.6) | +2.72 (+1.86 to +3.56) | 22,805 (21,223 to 24,591) | 534 (495 to 577) |
| Moving average, neg. binomial, weekday index | 0.85 | 90.7% | 90.3% (89.2 to 91.3) | *+0.28 (-0.75 to +1.30)* | 17,878 (16,522 to 19,286) | 525 (485 to 569) |
| Croston, negative binomial | 0.90 | 93.0% | 92.5% (91.7 to 93.2) | +2.49 (+1.73 to +3.22) | 25,750 (23,045 to 29,016) | 584 (533 to 643) |
| TSB, negative binomial | 0.85 | 91.1% | 90.5% (89.6 to 91.4) | *+0.52 (-0.35 to +1.37)* | 19,069 (17,729 to 20,476) | 531 (494 to 571) |
| TSB, negative binomial + conformal, scaled | 0.85 | 91.1% | 90.5% (89.6 to 91.4) | *+0.52 (-0.35 to +1.37)* | 19,069 (17,729 to 20,476) | 531 (494 to 571) |
| Ridge regression, negative binomial | 0.85 | 91.9% | 91.4% (90.7 to 92.1) | +1.40 (+0.67 to +2.08) | 20,440 (19,199 to 21,709) | 521 (485 to 560) |
| Lasso regression, negative binomial | 0.85 | 92.2% | 91.6% (90.8 to 92.3) | +1.56 (+0.85 to +2.25) | 21,040 (19,752 to 22,371) | 529 (494 to 566) |
| Poisson regression, negative binomial | 0.80 | 90.2% | 89.6% (88.7 to 90.4) | *-0.41 (-1.32 to +0.43)* | 16,846 (15,686 to 18,053) | 516 (481 to 554) |
| Random forest, negative binomial | 0.85 | 92.1% | 91.9% (91.2 to 92.6) | +1.90 (+1.19 to +2.57) | 17,929 (16,817 to 19,161) | 480 (450 to 514) |
| Neural network, negative binomial | 0.85 | 92.5% | 92.1% (91.2 to 92.8) | +2.07 (+1.22 to +2.75) | 18,595 (17,375 to 19,884) | 482 (453 to 515) |
| LightGBM, negative binomial | 0.85 | 92.3% | 92.3% (91.5 to 93.0) | +2.27 (+1.48 to +2.99) | 18,110 (16,914 to 19,395) | 473 (444 to 507) |
| XGBoost, negative binomial | 0.85 | 92.2% | 92.2% (91.4 to 92.9) | +2.18 (+1.39 to +2.90) | 17,812 (16,673 to 19,003) | 472 (442 to 505) |
| LightGBM, pinball loss | 0.80 | 90.6% | 90.8% (89.9 to 91.7) | *+0.83 (-0.11 to +1.69)* | 16,778 (15,788 to 17,805) | 483 (451 to 519) |
| LightGBM, pinball loss + conformal, scaled | 0.80 | 90.6% | 90.8% (89.9 to 91.7) | *+0.83 (-0.11 to +1.69)* | 16,778 (15,788 to 17,804) | 483 (451 to 519) |
| XGBoost, pinball loss | 0.80 | 90.1% | 90.1% (89.2 to 91.0) | *+0.08 (-0.85 to +0.98)* | 16,230 (15,297 to 17,177) | 494 (459 to 534) |
| XGBoost, pinball loss + conformal, scaled | 0.85 | 92.2% | 92.3% (91.4 to 93.1) | +2.28 (+1.44 to +3.06) | 18,790 (17,710 to 19,855) | 475 (443 to 510) |
| Fixed days of cover (no forecast of the spread) | – | 94.7% | 94.4% (93.5 to 95.2) | +4.42 (+3.52 to +5.22) | 29,227 (26,832 to 31,838) | 588 (544 to 638) |

Of the 21 methods with a level, 0 miss the target with an interval clear of zero, 12 exceed it and 9 are not told apart from it.

### Test period: the level that reaches a 95% fill rate on the validation part

| Method | Level fixed | Fill rate on validation | Fill rate on test | Against the target, points | Stock on hand, value | Cost per day |
|---|---:|---:|---:|---:|---:|---:|
| Empirical quantile |  | no level of the sweep reaches it on validation |  |  |  |  |
| Seasonal naive, own errors | 0.95 | 96.8% | 96.2% (95.5 to 96.9) | +1.24 (+0.52 to +1.87) | 35,588 (33,156 to 38,054) | 630 (593 to 672) |
| Moving average, textbook normal |  | no level of the sweep reaches it on validation |  |  |  |  |
| Moving average, normal on own errors | 0.95 | 95.9% | 95.3% (94.7 to 95.9) | *+0.33 (-0.33 to +0.93)* | 27,806 (26,104 to 29,817) | 535 (501 to 573) |
| Moving average, Poisson |  | no level of the sweep reaches it on validation |  |  |  |  |
| Moving average, negative binomial | 0.95 | 96.4% | 95.9% (95.3 to 96.5) | +0.91 (+0.26 to +1.47) | 31,366 (29,222 to 33,787) | 578 (539 to 623) |
| Moving average, neg. binomial, weekday index | 0.95 | 96.6% | 96.2% (95.6 to 96.8) | +1.20 (+0.58 to +1.76) | 31,021 (28,833 to 33,333) | 564 (527 to 607) |
| Croston, negative binomial | 0.95 | 96.4% | 96.2% (95.6 to 96.6) | +1.15 (+0.64 to +1.63) | 35,017 (31,494 to 39,298) | 626 (569 to 692) |
| TSB, negative binomial | 0.95 | 96.9% | 96.4% (95.9 to 96.9) | +1.40 (+0.88 to +1.88) | 32,260 (30,161 to 34,451) | 577 (540 to 619) |
| TSB, negative binomial + conformal, scaled | 0.95 | 96.9% | 96.4% (95.9 to 96.9) | +1.40 (+0.88 to +1.88) | 32,260 (30,161 to 34,451) | 577 (540 to 619) |
| Ridge regression, negative binomial | 0.95 | 97.3% | 96.9% (96.5 to 97.3) | +1.94 (+1.47 to +2.33) | 33,299 (31,344 to 35,396) | 575 (541 to 613) |
| Lasso regression, negative binomial | 0.95 | 97.4% | 97.0% (96.6 to 97.4) | +2.01 (+1.60 to +2.37) | 33,757 (31,826 to 35,833) | 581 (549 to 619) |
| Poisson regression, negative binomial | 0.90 | 95.3% | 94.9% (94.3 to 95.5) | *-0.07 (-0.69 to +0.48)* | 24,577 (23,040 to 26,248) | 494 (465 to 526) |
| Random forest, negative binomial | 0.95 | 97.2% | 97.0% (96.5 to 97.3) | +1.96 (+1.54 to +2.31) | 29,124 (27,405 to 31,029) | 516 (486 to 550) |
| Neural network, negative binomial | 0.90 | 95.0% | 94.7% (94.0 to 95.2) | *-0.35 (-1.04 to +0.20)* | 22,877 (21,435 to 24,434) | 480 (452 to 512) |
| LightGBM, negative binomial | 0.95 | 97.3% | 97.1% (96.6 to 97.5) | +2.12 (+1.65 to +2.52) | 29,581 (27,751 to 31,607) | 518 (486 to 554) |
| XGBoost, negative binomial | 0.95 | 97.2% | 97.1% (96.6 to 97.5) | +2.08 (+1.59 to +2.47) | 29,396 (27,638 to 31,344) | 517 (485 to 553) |
| LightGBM, pinball loss | 0.95 | 96.9% | 96.9% (96.4 to 97.4) | +1.92 (+1.38 to +2.39) | 28,533 (27,015 to 30,089) | 506 (477 to 536) |
| LightGBM, pinball loss + conformal, scaled | 0.95 | 97.3% | 97.3% (96.8 to 97.8) | +2.34 (+1.84 to +2.78) | 30,149 (28,563 to 31,799) | 519 (491 to 550) |
| XGBoost, pinball loss | 0.95 | 96.7% | 96.6% (96.0 to 97.0) | +1.55 (+0.97 to +2.04) | 27,824 (26,335 to 29,295) | 502 (474 to 533) |
| XGBoost, pinball loss + conformal, scaled | 0.95 | 97.1% | 97.0% (96.5 to 97.5) | +2.05 (+1.52 to +2.49) | 29,680 (28,116 to 31,277) | 517 (489 to 548) |
| Fixed days of cover (no forecast of the spread) | – | 98.1% | 97.6% (97.0 to 98.2) | +2.62 (+1.98 to +3.16) | 53,997 (49,579 to 58,963) | 874 (807 to 952) |

Of the 19 methods with a level, 0 miss the target with an interval clear of zero, 16 exceed it and 3 are not told apart from it.

### On a finer sweep

The sweep of the backtest has few levels, so the level above can overshoot the
target where it is chosen. The forecasts that `invopt constrained` stores on a
fine grid of levels are replayed here with no limit, as order-up-to levels as in
the backtest, at every stored level from 0.50 to 0.99. The level fixed is the lowest of
them that reaches the target on the validation part. **Level needed** is the level
at which the same sweep reaches the target on the test period: known after the fact.

| Target | Method | Level fixed | Fill rate on validation | Fill rate on test | Against the target, points | Level needed | Stock on hand, value | Cost per day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 90% | TSB, negative binomial | 0.84 | 90.49% | 89.9% (89.0 to 90.8) | *-0.09 (-0.97 to +0.77)* | 0.841 | 18,335 (17,027 to 19,701) | 536 (498 to 576) |
| 90% | LightGBM, negative binomial | 0.81 | 90.17% | 90.2% (89.3 to 91.1) | *+0.23 (-0.69 to +1.10)* | 0.805 | 15,707 (14,613 to 16,832) | 491 (460 to 527) |
| 95% | TSB, negative binomial | 0.92 | 95.24% | 94.7% (94.1 to 95.3) | *-0.28 (-0.91 to +0.30)* | 0.925 | 26,504 (24,747 to 28,406) | 534 (499 to 572) |
| 95% | LightGBM, negative binomial | 0.91 | 95.36% | 95.2% (94.6 to 95.8) | *+0.25 (-0.37 to +0.77)* | 0.905 | 23,380 (21,899 to 24,996) | 474 (444 to 507) |

Against TSB, negative binomial, each at its own level fixed on validation. The two aim at the same target
and need not reach the same fill rate:

| Target | Method | Fill rate, points | Stock on hand | Cost per day |
|---|---:|---:|---:|---:|
| 90% | LightGBM, negative binomial | *+0.32 (-0.47 to +1.02)* | -14.3% (-17.3 to -11.3) | -8.3% (-11.3 to -5.5) |
| 95% | LightGBM, negative binomial | +0.53 (+0.02 to +0.99) | -11.8% (-14.5 to -9.0) | -11.2% (-13.3 to -9.3) |

## What the intervals do not cover

One store and one category, one year of validation and twelve weeks of test. The
intervals cover the draw of items and weeks, not a model's seed or another year. The
simulator replays recorded sales as demand, so demand lost to a real stockout is not
in it. Costs are scenario parameters: the data has none.
