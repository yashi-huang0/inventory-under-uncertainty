# Two more stores, with every procedure frozen

Written by `invopt stores` from the totals that `invopt backtest --store` and
`invopt constrained --store` kept for each store. It fits nothing.

**The question.** Whether two results of `CA_1` hold on other stores: the better forecast needs
less stock for the same service, and under a tight limit that the items share the rule matters
more than the forecast.

- Stores: `CA_1`, `TX_1`, `WI_1`. Every choice of the repository was made on `CA_1`: the
  features, the hyperparameters, the costs, the rule for the service level, the rules that
  share a limit. Its rows are here for comparison and are no check. On `TX_1` and `WI_1`
  nothing was tuned or chosen: each model is fitted on the store's own history with the
  settings of `CA_1`, and each limit is a multiple of what the store's own reference orders on
  an average day of its validation part.
- Methods: TSB, negative binomial (`tsb_negbin`, the reference) and LightGBM, negative binomial
  (`lgbm_negbin`).
- A lost unit costs 20 times a day of holding it. Intervals are 95%, from 2,000 replicates of
  the store's items and 7-day blocks; a difference is paired inside the store. A difference in
  *italics* has an interval that includes zero: the two are not told apart.
- No number is pooled over stores. The row **Stores** counts in how many stores a difference is
  below zero, above zero or not told apart.
- These are simulated gains under assumed costs, lead times and limits, on recorded sales
  replayed as demand. A fill rate matched on the scored period is a comparison after the fact,
  not a target a planner would have reached.

## 1. The stores

| Store | Part | Days | Items | Units asked for a day | Smooth items | Erratic items | Intermittent items | Lumpy items | Too sparse items |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CA_1 | validation part | 2015-04-27 to 2016-02-28 | 1,437 | 2,877 | 12% | 5% | 58% | 25% | 1% |
| CA_1 | test period | 2016-02-29 to 2016-05-22 | 1,437 | 3,099 | 11% | 4% | 58% | 27% | 0% |
| TX_1 | validation part | 2015-04-27 to 2016-02-28 | 1,437 | 1,951 | 8% | 5% | 60% | 27% | 0% |
| TX_1 | test period | 2016-02-29 to 2016-05-22 | 1,437 | 2,138 | 7% | 4% | 62% | 28% | 0% |
| WI_1 | validation part | 2015-04-27 to 2016-02-28 | 1,437 | 2,415 | 8% | 4% | 67% | 21% | 0% |
| WI_1 | test period | 2016-02-29 to 2016-05-22 | 1,437 | 2,725 | 8% | 3% | 68% | 21% | 0% |

The demand pattern of an item is its Syntetos-Boylan-Croston class on daily sales, as known
before the part.

### The price features

The exploratory analysis found that sales answer a price cut differently by store, and asked
for a recheck before a store is added. The features are frozen, so the recheck changes nothing:
it says whether they can be computed on the store and what they meet there. From the days
before the test period.

| Store | Days on sale with no price | Units sold with no price | Feature values not finite | Price changes per item and year | `price_ratio` within 1% of one | `price_ratio`, 5% to 95% | Price cuts | Sales after a typical cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CA_1 | 0.00% | 0 | 0 | 0.67 | 75% | 0.977 to 1.058 | 726 | 1.29 |
| TX_1 | 0.00% | 0 | 0 | 1.16 | 67% | 0.961 to 1.073 | 2,116 | 1.04 |
| WI_1 | 0.00% | 0 | 0 | 0.70 | 72% | 0.964 to 1.062 | 760 | 1.23 |

`price_ratio` is the price of the day before over the item's mean price of the 364 days before,
on the rows a model is trained on. A price cut is a fall of 5% or more with 8 weeks of sales
before it and 12 after. Sales after a typical cut are the weekly sales of the median cut in
weeks 0 to 3, over the 8 weeks before. It describes the store and is no estimate of an effect
of price.

## 2. The forecast

Pinball loss of the total demand over the protection interval, averaged over the service
levels, against TSB, negative binomial.

**LightGBM, negative binomial**

| Store | Validation part | Test period |
|---|---:|---:|
| CA_1 | -13.4% (-15.1 to -11.8) | -12.3% (-14.5 to -10.2) |
| TX_1 | -9.9% (-11.7 to -8.3) | -8.1% (-9.9 to -6.5) |
| WI_1 | -11.6% (-12.8 to -10.5) | -12.3% (-14.3 to -10.4) |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 |

## 3. Stock for the same fill rate

Each method is read where its own sweep of service levels reaches the fill rate. The value of
the stock on hand at the end of an average day, against TSB, negative binomial. A dash: a
method does not reach the fill rate inside the sweep.

**LightGBM, negative binomial**

| Store | Validation part, 90% | Validation part, 95% | Test period, 90% | Test period, 95% |
|---|---:|---:|---:|---:|
| CA_1 | -12.6% (-14.9 to -10.0) | -13.6% (-16.0 to -10.5) | -16.3% (-19.7 to -12.8) | -18.3% (-21.7 to -14.5) |
| TX_1 | -8.7% (-11.7 to -5.2) | -8.9% (-12.5 to -3.2) | -8.8% (-11.8 to -6.2) | -9.9% (-13.1 to -7.2) |
| WI_1 | -10.6% (-12.3 to -9.0) | -12.5% (-14.4 to -10.4) | -15.4% (-18.0 to -12.8) | -16.1% (-19.3 to -12.7) |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

Days of supply at the last of those fill rates:

| Store | Method | Validation part | Test period |
|---|---:|---:|---:|
| CA_1 | TSB, negative binomial | 3.81 at a level of 0.916 | 3.23 at a level of 0.926 |
| CA_1 | LightGBM, negative binomial | 3.27 at a level of 0.903 | 2.66 at a level of 0.905 |
| TX_1 | TSB, negative binomial | 4.51 at a level of 0.929 | 3.53 at a level of 0.927 |
| TX_1 | LightGBM, negative binomial | 4.09 at a level of 0.923 | 3.21 at a level of 0.922 |
| WI_1 | TSB, negative binomial | 3.89 at a level of 0.921 | 3.20 at a level of 0.919 |
| WI_1 | LightGBM, negative binomial | 3.40 at a level of 0.908 | 2.69 at a level of 0.908 |

## 4. Cost at the service level chosen on validation

Each method takes the service level of the sweep that is cheapest on the store's validation
part and pays for it on the part shown. On the validation part itself that is the choice in
hindsight.

**LightGBM, negative binomial** against TSB, negative binomial

| Store | Validation part | Test period |
|---|---:|---:|
| CA_1 | -7.8% (-9.5 to -6.1) | -10.8% (-13.5 to -8.3) |
| TX_1 | -5.0% (-6.8 to -2.6) | -5.7% (-8.8 to -3.0) |
| WI_1 | -6.9% (-8.2 to -5.7) | -9.4% (-11.5 to -7.4) |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 |

The levels taken, and the fill rate they give:

| Store | Method | Validation part | Test period |
|---|---:|---:|---:|
| CA_1 | TSB, negative binomial | 0.85; 91.1% | 0.85; 90.5% |
| CA_1 | LightGBM, negative binomial | 0.85; 92.3% | 0.85; 92.3% |
| TX_1 | TSB, negative binomial | 0.85; 90.3% | 0.85; 90.5% |
| TX_1 | LightGBM, negative binomial | 0.85; 90.8% | 0.85; 91.1% |
| WI_1 | TSB, negative binomial | 0.85; 90.7% | 0.85; 90.9% |
| WI_1 | LightGBM, negative binomial | 0.85; 91.9% | 0.85; 92.1% |

## 5. By demand pattern

Stock for the same fill rate inside each demand pattern, at the fill rate TSB, negative
binomial reaches there at the 0.85 level. Items and weeks are resampled inside the pattern.

**LightGBM, negative binomial, validation part**

| Store | Smooth | Erratic | Intermittent | Lumpy | Too sparse |
|---|---:|---:|---:|---:|---:|
| CA_1 | -19.5% (-23.9 to -15.6) | -16.5% (-22.1 to -11.8) | -7.8% (-11.9 to -4.3) | -7.9% (-11.3 to -5.5) | - |
| TX_1 | -12.2% (-18.1 to -7.4) | -13.9% (-21.4 to -8.3) | *-5.1% (-9.7 to +1.9)* | -8.7% (-12.3 to -6.5) | *-35.8% (-50.7 to +7.3)* |
| WI_1 | -17.7% (-22.4 to -13.6) | -10.9% (-17.2 to -6.5) | -8.0% (-10.0 to -6.3) | -9.9% (-13.6 to -7.2) | *-13.2% (-30.9 to +2.4)* |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 2, not told apart in 1 of 3 | below zero in 3 of 3 | not told apart in 2, no value in 1 of 3 |

**LightGBM, negative binomial, test period**

| Store | Smooth | Erratic | Intermittent | Lumpy |
|---|---:|---:|---:|---:|
| CA_1 | -25.0% (-33.0 to -17.5) | -12.4% (-22.0 to -3.5) | -14.6% (-19.4 to -11.4) | -8.8% (-13.6 to -5.6) |
| TX_1 | -12.4% (-19.9 to -6.0) | *-7.3% (-16.1 to +0.3)* | -8.9% (-13.7 to -5.5) | -5.6% (-10.6 to -2.1) |
| WI_1 | -18.8% (-25.9 to -12.2) | -19.5% (-30.0 to -10.8) | -13.2% (-16.7 to -10.8) | -13.2% (-20.5 to -8.8) |
| **Stores** | below zero in 3 of 3 | below zero in 2, not told apart in 1 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

## 6. Under a limit that the items share

A limit on what is ordered on a day, counted in units. It is `theta` times what TSB, negative
binomial orders on an average day of the store's own validation part with no limit, the same
number for both parts of the store. The columns are `theta`. Differences are of total cost. The
base of each store, and how often the limit binds under marginal analysis with TSB, negative
binomial:

| Store | Part | Base | Days bound at 1.4 | Days bound at 1.25 | Days bound at 1.1 | Days bound at 1 | Days bound at 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CA_1 | validation part | 2,638.8 | 9% | 26% | 53% | 79% | 93% |
| CA_1 | test period | 2,638.8 | 20% | 41% | 68% | 94% | 98% |
| TX_1 | validation part | 1,777.1 | 6% | 19% | 48% | 74% | 92% |
| TX_1 | test period | 1,777.1 | 10% | 32% | 80% | 99% | 100% |
| WI_1 | validation part | 2,211.5 | 7% | 21% | 48% | 78% | 98% |
| WI_1 | test period | 2,211.5 | 30% | 43% | 83% | 98% | 99% |

### What the limit costs: TSB, negative binomial

Marginal analysis under the limit against the same forecast with no limit.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *-0.0% (-0.1 to +0.0)* | *-0.1% (-0.2 to +0.0)* | *-0.1% (-0.5 to +0.5)* | +1.6% (+0.4 to +3.2) | +10.3% (+7.0 to +13.8) |
| TX_1 | *-0.0% (-0.1 to +0.0)* | *-0.1% (-0.2 to +0.0)* | *-0.1% (-0.5 to +0.4)* | +1.6% (+0.1 to +3.3) | +7.4% (+4.2 to +10.9) |
| WI_1 | *-0.0% (-0.1 to +0.0)* | *-0.1% (-0.2 to +0.0)* | *-0.1% (-0.3 to +0.2)* | +0.9% (+0.2 to +1.9) | +8.3% (+6.1 to +10.6) |
| **Stores** | not told apart in 3 of 3 | not told apart in 3 of 3 | not told apart in 3 of 3 | above zero in 3 of 3 | above zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *-0.1% (-0.2 to +0.0)* | *-0.1% (-0.4 to +0.2)* | *+0.6% (-0.3 to +1.6)* | +6.3% (+2.6 to +10.2) | +23.2% (+16.2 to +30.2) |
| TX_1 | *-0.0% (-0.1 to +0.0)* | *-0.1% (-0.2 to +0.1)* | *+0.8% (-0.2 to +2.1)* | +8.0% (+4.2 to +12.2) | +23.7% (+16.8 to +30.6) |
| WI_1 | *-0.1% (-0.3 to +0.0)* | *-0.2% (-0.6 to +0.3)* | *+2.1% (-0.0 to +4.8)* | +12.5% (+7.1 to +18.6) | +30.2% (+22.1 to +38.8) |
| **Stores** | not told apart in 3 of 3 | not told apart in 3 of 3 | not told apart in 3 of 3 | above zero in 3 of 3 | above zero in 3 of 3 |

### What the limit costs: LightGBM, negative binomial

Marginal analysis under the limit against the same forecast with no limit.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *+0.1% (-0.1 to +0.2)* | *+0.3% (-0.0 to +0.7)* | +1.7% (+0.8 to +2.8) | +5.3% (+3.3 to +7.5) | +15.7% (+11.6 to +20.0) |
| TX_1 | *-0.1% (-0.2 to +0.0)* | *-0.1% (-0.5 to +0.1)* | *+0.5% (-0.3 to +1.4)* | +2.9% (+0.9 to +5.1) | +9.9% (+6.1 to +14.1) |
| WI_1 | *+0.0% (-0.2 to +0.2)* | *+0.3% (-0.1 to +0.7)* | +1.3% (+0.6 to +1.9) | +3.7% (+2.6 to +5.0) | +12.8% (+10.4 to +15.6) |
| **Stores** | not told apart in 3 of 3 | not told apart in 3 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 3 of 3 | above zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | +0.5% (+0.2 to +0.9) | +1.7% (+1.1 to +2.5) | +5.3% (+3.9 to +6.8) | +13.8% (+10.1 to +18.1) | +32.8% (+26.3 to +39.4) |
| TX_1 | *-0.1% (-0.2 to +0.1)* | *+0.2% (-0.2 to +0.7)* | +2.6% (+1.2 to +4.3) | +11.5% (+7.4 to +16.1) | +28.3% (+21.7 to +35.3) |
| WI_1 | +0.8% (+0.2 to +1.6) | +2.5% (+1.5 to +3.6) | +8.0% (+5.8 to +10.7) | +20.3% (+15.4 to +25.9) | +40.3% (+33.1 to +48.0) |
| **Stores** | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 3 of 3 | above zero in 3 of 3 | above zero in 3 of 3 |

### The rules: marginal analysis against the common level, TSB, negative binomial

The same forecast and the same limit, two rules.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *+0.0% (-0.1 to +0.1)* | *+0.1% (-0.1 to +0.2)* | *-0.2% (-0.6 to +0.1)* | -1.8% (-2.8 to -0.8) | -6.1% (-7.8 to -4.4) |
| TX_1 | *+0.0% (-0.0 to +0.1)* | *+0.0% (-0.1 to +0.2)* | *-0.1% (-0.6 to +0.4)* | -1.7% (-3.1 to -0.5) | -5.6% (-7.6 to -3.7) |
| WI_1 | *-0.0% (-0.1 to +0.0)* | *+0.1% (-0.0 to +0.2)* | *-0.1% (-0.3 to +0.1)* | -1.0% (-1.6 to -0.4) | -5.8% (-7.0 to -4.5) |
| **Stores** | not told apart in 3 of 3 | not told apart in 3 of 3 | not told apart in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *+0.0% (-0.1 to +0.1)* | *+0.0% (-0.2 to +0.3)* | *-0.5% (-1.3 to +0.3)* | -4.0% (-5.9 to -2.1) | -9.8% (-12.2 to -7.3) |
| TX_1 | *+0.0% (-0.1 to +0.1)* | *-0.0% (-0.3 to +0.2)* | -0.9% (-1.9 to -0.1) | -5.2% (-7.5 to -3.0) | -10.6% (-13.1 to -7.8) |
| WI_1 | +0.2% (+0.0 to +0.4) | *+0.2% (-0.2 to +0.5)* | -1.7% (-3.3 to -0.4) | -7.1% (-9.3 to -5.0) | -12.3% (-14.5 to -9.9) |
| **Stores** | above zero in 1, not told apart in 2 of 3 | not told apart in 3 of 3 | below zero in 2, not told apart in 1 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

### The rules: marginal analysis against the common level, LightGBM, negative binomial

The same forecast and the same limit, two rules.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *-0.0% (-0.2 to +0.1)* | *-0.1% (-0.3 to +0.2)* | -0.7% (-1.4 to -0.2) | -3.0% (-4.4 to -1.8) | -8.1% (-10.0 to -6.2) |
| TX_1 | *+0.1% (-0.1 to +0.4)* | *+0.2% (-0.2 to +0.8)* | *-0.3% (-1.1 to +0.8)* | -2.4% (-3.9 to -0.8) | -6.9% (-9.0 to -4.9) |
| WI_1 | *-0.0% (-0.1 to +0.1)* | *-0.1% (-0.3 to +0.1)* | -0.4% (-0.8 to -0.0) | -2.1% (-3.0 to -1.3) | -7.4% (-8.7 to -5.9) |
| **Stores** | not told apart in 3 of 3 | not told apart in 3 of 3 | below zero in 2, not told apart in 1 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | -0.4% (-0.9 to -0.0) | -0.9% (-1.5 to -0.3) | -2.4% (-3.6 to -1.4) | -6.8% (-9.1 to -4.6) | -13.4% (-16.1 to -10.4) |
| TX_1 | *-0.1% (-0.3 to +0.1)* | *-0.2% (-0.7 to +0.1)* | -1.9% (-3.2 to -0.8) | -6.6% (-9.0 to -4.1) | -12.5% (-15.3 to -9.4) |
| WI_1 | -0.6% (-1.0 to -0.1) | -1.2% (-1.8 to -0.6) | -3.7% (-5.2 to -2.3) | -9.7% (-12.1 to -7.5) | -15.4% (-17.8 to -13.0) |
| **Stores** | below zero in 2, not told apart in 1 of 3 | below zero in 2, not told apart in 1 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

### The rules: the common level against pro rata, TSB, negative binomial

The same forecast and the same limit, two rules.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | +0.1% (+0.0 to +0.2) | +0.3% (+0.2 to +0.5) | +1.0% (+0.7 to +1.4) | +1.3% (+0.5 to +1.9) | *+0.4% (-1.5 to +2.2)* |
| TX_1 | *+0.0% (-0.0 to +0.1)* | *+0.1% (-0.1 to +0.2)* | *+0.2% (-0.2 to +0.5)* | *-0.0% (-0.9 to +0.8)* | *-0.8% (-2.8 to +1.1)* |
| WI_1 | +0.1% (+0.0 to +0.2) | +0.3% (+0.1 to +0.4) | +1.0% (+0.7 to +1.3) | +1.5% (+1.0 to +2.0) | *+0.8% (-0.5 to +2.0)* |
| **Stores** | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | not told apart in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | +0.2% (+0.1 to +0.4) | +0.7% (+0.4 to +1.1) | +2.0% (+1.4 to +2.7) | +2.0% (+0.5 to +3.5) | *+1.6% (-1.2 to +4.3)* |
| TX_1 | *+0.1% (-0.0 to +0.2)* | +0.3% (+0.1 to +0.6) | +1.0% (+0.3 to +1.8) | *+0.4% (-1.6 to +2.7)* | *+0.9% (-2.8 to +4.5)* |
| WI_1 | +0.3% (+0.1 to +0.6) | +1.1% (+0.6 to +1.6) | +2.0% (+0.9 to +2.8) | *+1.4% (-0.6 to +3.2)* | *+1.3% (-1.5 to +3.7)* |
| **Stores** | above zero in 2, not told apart in 1 of 3 | above zero in 3 of 3 | above zero in 3 of 3 | above zero in 1, not told apart in 2 of 3 | not told apart in 3 of 3 |

### The rules: the common level against pro rata, LightGBM, negative binomial

The same forecast and the same limit, two rules.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *+0.1% (-0.0 to +0.2)* | *+0.1% (-0.1 to +0.4)* | *+0.3% (-0.4 to +0.9)* | *-0.1% (-1.6 to +1.3)* | *-0.1% (-2.6 to +2.4)* |
| TX_1 | *-0.1% (-0.3 to +0.1)* | *-0.2% (-0.6 to +0.1)* | *-0.3% (-1.1 to +0.4)* | *-0.7% (-2.0 to +0.7)* | *-0.7% (-3.2 to +1.8)* |
| WI_1 | *+0.1% (-0.1 to +0.2)* | *+0.2% (-0.1 to +0.5)* | +0.5% (+0.1 to +1.0) | +0.7% (+0.0 to +1.5) | *+0.5% (-1.1 to +2.1)* |
| **Stores** | not told apart in 3 of 3 | not told apart in 3 of 3 | above zero in 1, not told apart in 2 of 3 | above zero in 1, not told apart in 2 of 3 | not told apart in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | +0.4% (+0.0 to +0.7) | +0.8% (+0.2 to +1.4) | +1.4% (+0.2 to +2.7) | *+1.7% (-0.8 to +4.1)* | *+1.3% (-2.5 to +4.9)* |
| TX_1 | *+0.0% (-0.2 to +0.2)* | *+0.2% (-0.3 to +0.6)* | *+0.8% (-0.3 to +1.9)* | *+0.4% (-2.2 to +3.0)* | *+0.9% (-3.2 to +4.9)* |
| WI_1 | +0.6% (+0.1 to +1.1) | +1.0% (+0.2 to +1.7) | +1.5% (+0.1 to +2.7) | *+1.0% (-1.3 to +3.0)* | *+1.4% (-1.7 to +4.3)* |
| **Stores** | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | not told apart in 3 of 3 | not told apart in 3 of 3 |

### The forecast under a limit: LightGBM, negative binomial against TSB, negative binomial, marginal analysis

The same rule and the same limit, two forecasts.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | -7.7% (-9.4 to -6.0) | -7.4% (-9.1 to -5.7) | -6.1% (-7.8 to -4.4) | -4.5% (-6.0 to -3.0) | -3.2% (-4.7 to -1.7) |
| TX_1 | -5.1% (-7.0 to -2.6) | -5.1% (-6.9 to -2.7) | -4.5% (-6.2 to -2.3) | -3.9% (-5.4 to -2.0) | -2.9% (-4.2 to -1.3) |
| WI_1 | -6.8% (-8.0 to -5.7) | -6.6% (-7.7 to -5.5) | -5.6% (-6.7 to -4.6) | -4.3% (-5.3 to -3.4) | -3.0% (-3.9 to -2.0) |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | -10.2% (-12.7 to -7.9) | -9.1% (-11.6 to -6.6) | -6.5% (-9.0 to -4.2) | -4.4% (-6.6 to -2.4) | -3.8% (-6.2 to -1.6) |
| TX_1 | -6.0% (-8.7 to -3.7) | -5.7% (-8.3 to -3.5) | -4.3% (-7.1 to -2.0) | -2.9% (-5.7 to -0.7) | -2.4% (-5.2 to -0.1) |
| WI_1 | -8.7% (-10.4 to -6.8) | -7.1% (-8.9 to -5.3) | -4.3% (-6.0 to -2.5) | -3.2% (-4.7 to -1.8) | -2.5% (-4.1 to -0.7) |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

### The forecast under a limit: LightGBM, negative binomial against TSB, negative binomial, pro rata

The same rule and the same limit, two forecasts.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | -7.7% (-9.3 to -5.9) | -7.1% (-8.7 to -5.4) | -4.9% (-6.5 to -3.2) | -1.9% (-3.5 to -0.3) | *-0.6% (-2.2 to +1.0)* |
| TX_1 | -5.1% (-7.0 to -2.6) | -5.0% (-6.6 to -2.8) | -3.9% (-5.5 to -1.9) | -2.6% (-4.1 to -0.8) | -1.6% (-3.0 to -0.1) |
| WI_1 | -6.8% (-8.0 to -5.6) | -6.3% (-7.4 to -5.3) | -4.9% (-5.9 to -3.8) | -2.4% (-3.6 to -1.4) | *-1.1% (-2.2 to +0.0)* |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 1, not told apart in 2 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | -10.0% (-12.4 to -7.6) | -8.3% (-10.9 to -5.8) | -4.1% (-7.0 to -1.6) | *-1.1% (-3.5 to +1.1)* | *+0.6% (-1.6 to +2.7)* |
| TX_1 | -5.8% (-8.5 to -3.7) | -5.3% (-8.0 to -3.3) | -3.0% (-5.5 to -1.1) | *-1.5% (-3.8 to +0.3)* | *-0.3% (-2.4 to +1.6)* |
| WI_1 | -8.2% (-9.9 to -6.4) | -5.7% (-7.5 to -3.9) | -1.9% (-3.4 to -0.2) | *-0.1% (-1.5 to +1.5)* | *+1.0% (-0.8 to +3.2)* |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | not told apart in 3 of 3 | not told apart in 3 of 3 |

### What the limit takes from the forecast: LightGBM, negative binomial, marginal analysis

The difference between the two forecasts under the limit, less the same difference with no
limit, in percentage points. Above zero: the better forecast is worth less under the limit.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | *+0.1 (-0.0 to +0.2)* | +0.4 (+0.0 to +0.7) | +1.7 (+1.0 to +2.4) | +3.3 (+2.3 to +4.4) | +4.6 (+3.2 to +5.9) |
| TX_1 | *-0.0 (-0.1 to +0.0)* | *-0.0 (-0.4 to +0.2)* | *+0.6 (-0.1 to +1.2)* | +1.2 (+0.1 to +2.1) | +2.2 (+0.6 to +3.6) |
| WI_1 | *+0.1 (-0.1 to +0.2)* | +0.3 (+0.0 to +0.7) | +1.3 (+0.7 to +1.8) | +2.6 (+1.8 to +3.4) | +3.9 (+3.0 to +4.9) |
| **Stores** | not told apart in 3 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 3 of 3 | above zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | +0.5 (+0.2 to +0.9) | +1.6 (+0.9 to +2.4) | +4.2 (+3.1 to +5.3) | +6.4 (+4.9 to +7.8) | +6.9 (+4.7 to +9.4) |
| TX_1 | *-0.0 (-0.2 to +0.1)* | *+0.3 (-0.1 to +0.7)* | +1.7 (+0.7 to +2.7) | +3.0 (+1.7 to +4.5) | +3.6 (+1.9 to +5.4) |
| WI_1 | +0.8 (+0.3 to +1.5) | +2.4 (+1.5 to +3.3) | +5.2 (+4.0 to +6.5) | +6.3 (+4.6 to +8.0) | +7.0 (+5.1 to +9.3) |
| **Stores** | above zero in 2, not told apart in 1 of 3 | above zero in 2, not told apart in 1 of 3 | above zero in 3 of 3 | above zero in 3 of 3 | above zero in 3 of 3 |

### Rule against forecast: the better rule alone, TSB, negative binomial

Marginal analysis against pro rata, both with TSB, negative binomial, at the same limit. The
better forecast alone is the table of pro rata above.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | +0.1% (+0.0 to +0.1) | +0.4% (+0.2 to +0.5) | +0.8% (+0.5 to +1.1) | *-0.5% (-1.9 to +0.5)* | -5.7% (-8.5 to -3.2) |
| TX_1 | +0.1% (+0.0 to +0.1) | +0.1% (+0.0 to +0.3) | *+0.1% (-0.5 to +0.5)* | -1.7% (-3.3 to -0.4) | -6.3% (-8.9 to -3.8) |
| WI_1 | +0.1% (+0.0 to +0.2) | +0.3% (+0.2 to +0.5) | +0.9% (+0.6 to +1.2) | *+0.5% (-0.2 to +1.1)* | -5.1% (-6.7 to -3.5) |
| **Stores** | above zero in 3 of 3 | above zero in 3 of 3 | above zero in 2, not told apart in 1 of 3 | below zero in 1, not told apart in 2 of 3 | below zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | +0.3% (+0.1 to +0.4) | +0.8% (+0.5 to +1.2) | +1.5% (+0.9 to +2.1) | *-2.0% (-4.4 to +0.3)* | -8.4% (-11.7 to -5.1) |
| TX_1 | +0.1% (+0.0 to +0.2) | +0.3% (+0.1 to +0.6) | *+0.2% (-0.7 to +1.0)* | -4.8% (-7.4 to -2.3) | -9.8% (-13.3 to -6.0) |
| WI_1 | +0.5% (+0.3 to +0.9) | +1.3% (+0.8 to +1.8) | *+0.2% (-1.8 to +1.8)* | -5.8% (-8.8 to -3.0) | -11.2% (-14.5 to -7.9) |
| **Stores** | above zero in 3 of 3 | above zero in 3 of 3 | above zero in 1, not told apart in 2 of 3 | below zero in 2, not told apart in 1 of 3 | below zero in 3 of 3 |

### Rule against forecast: both, LightGBM, negative binomial with marginal analysis

Against TSB, negative binomial with pro rata at the same limit.

**Validation part**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | -7.6% (-9.3 to -5.9) | -7.1% (-8.7 to -5.3) | -5.4% (-7.0 to -3.7) | -5.0% (-6.8 to -3.3) | -8.8% (-11.8 to -6.1) |
| TX_1 | -5.1% (-7.0 to -2.5) | -5.0% (-6.8 to -2.6) | -4.5% (-6.1 to -2.2) | -5.5% (-7.5 to -3.4) | -9.0% (-11.6 to -6.5) |
| WI_1 | -6.8% (-7.9 to -5.6) | -6.2% (-7.4 to -5.2) | -4.8% (-5.9 to -3.7) | -3.8% (-5.0 to -2.7) | -7.9% (-9.7 to -6.1) |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

**Test period**

| Store | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| CA_1 | -10.0% (-12.5 to -7.5) | -8.4% (-11.0 to -5.8) | -5.1% (-7.8 to -2.7) | -6.3% (-9.2 to -3.6) | -11.8% (-15.7 to -7.7) |
| TX_1 | -5.9% (-8.6 to -3.7) | -5.4% (-8.0 to -3.3) | -4.1% (-7.1 to -1.8) | -7.6% (-11.2 to -4.4) | -11.9% (-16.2 to -7.4) |
| WI_1 | -8.2% (-10.0 to -6.3) | -5.9% (-7.8 to -4.1) | -4.1% (-6.4 to -2.0) | -8.9% (-12.0 to -5.7) | -13.4% (-17.1 to -9.3) |
| **Stores** | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 | below zero in 3 of 3 |

## 7. Do the stores agree

Each line is one finding of `CA_1`, with the count over the stores of the check (`TX_1`,
`WI_1`) and what `CA_1` itself shows. A count is of intervals, each from the items and weeks of
one store: it is no test across stores, and three stores are no sample of stores. A line "by
limit" says at which `theta` the difference has the sign the finding names, with an interval
clear of zero.

| Finding | Part | Stores of the check (2) | `CA_1` |
|---|---:|---:|---:|
| Lower pinball loss: LightGBM, negative binomial against TSB, negative binomial | validation part | below zero in 2 of 2 | -13.4% (-15.1 to -11.8) |
| Less stock for a 90% fill rate: LightGBM, negative binomial against TSB, negative binomial | validation part | below zero in 2 of 2 | -12.6% (-14.9 to -10.0) |
| Less stock for a 95% fill rate: LightGBM, negative binomial against TSB, negative binomial | validation part | below zero in 2 of 2 | -13.6% (-16.0 to -10.5) |
| Lower cost at the level chosen on validation: LightGBM, negative binomial against TSB, negative binomial | validation part | below zero in 2 of 2 | -7.8% (-9.5 to -6.1) |
| Lower pinball loss: LightGBM, negative binomial against TSB, negative binomial | test period | below zero in 2 of 2 | -12.3% (-14.5 to -10.2) |
| Less stock for a 90% fill rate: LightGBM, negative binomial against TSB, negative binomial | test period | below zero in 2 of 2 | -16.3% (-19.7 to -12.8) |
| Less stock for a 95% fill rate: LightGBM, negative binomial against TSB, negative binomial | test period | below zero in 2 of 2 | -18.3% (-21.7 to -14.5) |
| Lower cost at the level chosen on validation: LightGBM, negative binomial against TSB, negative binomial | test period | below zero in 2 of 2 | -10.8% (-13.5 to -8.3) |
| Marginal analysis cheaper than the common level (TSB, negative binomial), by limit | validation part | in 2 of 2 at 1, 0.9; in 0 of 2 at 1.4, 1.25, 1.1 | in 1 of 1 at 1, 0.9; in 0 of 1 at 1.4, 1.25, 1.1 |
| Marginal analysis cheaper than the common level (TSB, negative binomial), by limit | test period | in 2 of 2 at 1.1, 1, 0.9; in 0 of 2 at 1.4, 1.25 | in 1 of 1 at 1, 0.9; in 0 of 1 at 1.4, 1.25, 1.1 |
| Marginal analysis cheaper than the common level (LightGBM, negative binomial), by limit | validation part | in 2 of 2 at 1, 0.9; in 1 of 2 at 1.1; in 0 of 2 at 1.4, 1.25 | in 1 of 1 at 1.1, 1, 0.9; in 0 of 1 at 1.4, 1.25 |
| Marginal analysis cheaper than the common level (LightGBM, negative binomial), by limit | test period | in 2 of 2 at 1.1, 1, 0.9; in 1 of 2 at 1.4, 1.25 | in 1 of 1 at 1.4, 1.25, 1.1, 1, 0.9 |
| LightGBM, negative binomial cheaper than TSB, negative binomial under marginal analysis, by limit | validation part | in 2 of 2 at 1.4, 1.25, 1.1, 1, 0.9 | in 1 of 1 at 1.4, 1.25, 1.1, 1, 0.9 |
| LightGBM, negative binomial cheaper than TSB, negative binomial under marginal analysis, by limit | test period | in 2 of 2 at 1.4, 1.25, 1.1, 1, 0.9 | in 1 of 1 at 1.4, 1.25, 1.1, 1, 0.9 |
| LightGBM, negative binomial cheaper than TSB, negative binomial under pro rata, by limit | validation part | in 2 of 2 at 1.4, 1.25, 1.1, 1; in 1 of 2 at 0.9 | in 1 of 1 at 1.4, 1.25, 1.1, 1; in 0 of 1 at 0.9 |
| LightGBM, negative binomial cheaper than TSB, negative binomial under pro rata, by limit | test period | in 2 of 2 at 1.4, 1.25, 1.1; in 0 of 2 at 1, 0.9 | in 1 of 1 at 1.4, 1.25, 1.1; in 0 of 1 at 1, 0.9 |
| LightGBM, negative binomial worth less under the limit than with none (marginal analysis), by limit | validation part | in 2 of 2 at 1, 0.9; in 1 of 2 at 1.25, 1.1; in 0 of 2 at 1.4 | in 1 of 1 at 1.25, 1.1, 1, 0.9; in 0 of 1 at 1.4 |
| LightGBM, negative binomial worth less under the limit than with none (marginal analysis), by limit | test period | in 2 of 2 at 1.1, 1, 0.9; in 1 of 2 at 1.4, 1.25 | in 1 of 1 at 1.4, 1.25, 1.1, 1, 0.9 |
| The better rule alone: marginal analysis cheaper than pro rata (TSB, negative binomial), by limit | validation part | in 2 of 2 at 0.9; in 1 of 2 at 1; in 0 of 2 at 1.4, 1.25, 1.1 | in 1 of 1 at 0.9; in 0 of 1 at 1.4, 1.25, 1.1, 1 |
| The better rule alone: marginal analysis cheaper than pro rata (TSB, negative binomial), by limit | test period | in 2 of 2 at 1, 0.9; in 0 of 2 at 1.4, 1.25, 1.1 | in 1 of 1 at 0.9; in 0 of 1 at 1.4, 1.25, 1.1, 1 |
| LightGBM, negative binomial cheaper than TSB, negative binomial at the level of the rule, no limit | validation part | below zero in 2 of 2 | -7.8% (-9.5 to -6.0) |
| LightGBM, negative binomial cheaper than TSB, negative binomial at the level of the rule, no limit | test period | below zero in 2 of 2 | -10.7% (-13.3 to -8.3) |
