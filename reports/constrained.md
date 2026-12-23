# Ordering under a shared limit

Written by `invopt constrained` from the runs it keeps for each part. A run replays a stored
forecast through the simulator; no model is fitted here. Do not edit by hand.

## How to read it

- With nothing to hold it back, every item is ordered up to the 0.8696 quantile of its demand
  over the protection interval: `ratio / (ratio + protection interval)`, with a lost unit at 20
  days of holding and an interval of 3 days.
- **The limit** caps what is ordered on one day, summed over the items, in units. M5 records no
  capacity, so the limit is a scenario setting: `theta` times the **base**, which is what TSB,
  negative binomial orders on an average day of the validation part with no limit (2,638.8 in
  units and 6,950.5 in value at the prices known before). Every forecast and both parts get the
  same numbers.
- **Three rules** cut the orders of a day that asks for more than the limit. **Pro rata** takes
  the same fraction of every order. **Common level** takes the units in rising order of the
  service level at which each is first wanted, so every item ends at one level. **Marginal
  analysis** takes them in falling order of the expected gain per unit of the limit,
  `lost cost * (1 - level / target)`.
- **Cost** is holding plus lost margin per day, summed over the items. The **fill rate** is the
  share of units asked for that were sold; **in value** each unit counts with its price.
- Intervals are 95%, from 2,000 replicates that draw items and 7-day blocks with replacement.
  Every difference is paired: both sides are scored on the same replicates. A difference in
  *italics* has an interval that includes zero, so the two are not ranked.
- Under a shared limit the items are not separate: another draw of items would have met another
  limit. Section 7 sets the intervals next to those from the blocks of days alone.
- Rules, limits and forecasts are chosen on the validation part. Only the test period is a
  result.

- **Test period**: 2016-02-29 to 2016-05-22.
- **Validation part**: 2015-04-27 to 2016-02-28.

## 1. When the limit binds

How often a day asks for more than the limit, and on which days of the week. A limit that binds
on the same days every week can be met by ordering earlier, which no rule here does.

### Test period

What is asked for with no limit, over the base of the limit:

| Forecast | Average day | Highest day |
|---|---:|---:|
| TSB, negative binomial | 1.07 | 1.70 |
| LightGBM, negative binomial | 1.10 | 1.81 |

Share of days on which more is asked for than the limit, under marginal analysis, by `theta`:

| Forecast | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| TSB, negative binomial | 20% | 41% | 68% | 94% | 98% |
| LightGBM, negative binomial | 29% | 52% | 74% | 95% | 100% |

By day of the week, what each forecast asks for with no limit, over the base. The order of a
day is first on the shelf after the lead time.

| Day | TSB, negative binomial | LightGBM, negative binomial |
|---|---:|---:|
| Monday | 1.45 | 0.78 |
| Tuesday | 0.99 | 0.78 |
| Wednesday | 0.88 | 1.05 |
| Thursday | 0.85 | 1.43 |
| Friday | 0.87 | 1.60 |
| Saturday | 1.08 | 1.09 |
| Sunday | 1.43 | 0.92 |

**TSB, negative binomial**, share of each day of the week on which the limit binds, under
marginal analysis, by `theta`:

| Day | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Monday | 73% | 100% | 100% | 100% | 100% |
| Tuesday | 9% | 73% | 100% | 100% | 100% |
| Wednesday | 0% | 17% | 75% | 92% | 100% |
| Thursday | 0% | 0% | 33% | 92% | 92% |
| Friday | 0% | 0% | 25% | 83% | 92% |
| Saturday | 0% | 8% | 50% | 92% | 100% |
| Sunday | 58% | 100% | 100% | 100% | 100% |

**LightGBM, negative binomial**, share of each day of the week on which the limit binds, under
marginal analysis, by `theta`:

| Day | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Monday | 0% | 0% | 55% | 100% | 100% |
| Tuesday | 0% | 0% | 27% | 73% | 100% |
| Wednesday | 0% | 17% | 33% | 92% | 100% |
| Thursday | 75% | 100% | 100% | 100% | 100% |
| Friday | 92% | 100% | 100% | 100% | 100% |
| Saturday | 33% | 92% | 100% | 100% | 100% |
| Sunday | 0% | 50% | 100% | 100% | 100% |

### Validation part

What is asked for with no limit, over the base of the limit:

| Forecast | Average day | Highest day |
|---|---:|---:|
| TSB, negative binomial | 1.00 | 1.60 |
| LightGBM, negative binomial | 1.02 | 1.78 |

Share of days on which more is asked for than the limit, under marginal analysis, by `theta`:

| Forecast | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| TSB, negative binomial | 9% | 26% | 53% | 79% | 93% |
| LightGBM, negative binomial | 13% | 33% | 58% | 79% | 94% |

By day of the week, what each forecast asks for with no limit, over the base. The order of a
day is first on the shelf after the lead time.

| Day | TSB, negative binomial | LightGBM, negative binomial |
|---|---:|---:|
| Monday | 1.32 | 0.78 |
| Tuesday | 0.95 | 0.77 |
| Wednesday | 0.84 | 0.96 |
| Thursday | 0.82 | 1.29 |
| Friday | 0.82 | 1.42 |
| Saturday | 0.98 | 1.04 |
| Sunday | 1.28 | 0.84 |

**TSB, negative binomial**, share of each day of the week on which the limit binds, under
marginal analysis, by `theta`:

| Day | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Monday | 35% | 79% | 95% | 98% | 100% |
| Tuesday | 0% | 26% | 81% | 95% | 95% |
| Wednesday | 0% | 7% | 41% | 84% | 95% |
| Thursday | 0% | 0% | 23% | 64% | 93% |
| Friday | 0% | 0% | 14% | 55% | 84% |
| Saturday | 2% | 5% | 30% | 61% | 86% |
| Sunday | 25% | 70% | 91% | 95% | 95% |

**LightGBM, negative binomial**, share of each day of the week on which the limit binds, under
marginal analysis, by `theta`:

| Day | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Monday | 0% | 0% | 26% | 70% | 93% |
| Tuesday | 0% | 0% | 12% | 44% | 88% |
| Wednesday | 0% | 5% | 20% | 55% | 86% |
| Thursday | 18% | 73% | 95% | 98% | 98% |
| Friday | 57% | 93% | 95% | 100% | 100% |
| Saturday | 16% | 43% | 91% | 93% | 98% |
| Sunday | 0% | 14% | 64% | 93% | 98% |

## 2. What the limit costs

Each run against the same forecast with no limit. While the limit covers an average day
(`theta` of 1 or more), a policy that orders earlier could in the best case order everything
the forecast asks for, some of it too early. So this cost is roughly the most that planning
ahead could win back.

![2. What the limit costs](figures/constrained.png)

### Test period

With no limit:

| Forecast | Cost per day | Holding | Lost margin | Fill rate | In value | Supply |
|---|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | 526.3 (490.2 to 565.9) | 298.5 | 227.8 | 91.2% | 91.0% | 2.29 days |
| LightGBM, negative binomial | 469.9 (440.3 to 503.4) | 282.5 | 187.5 | 92.8% | 92.6% | 2.18 days |

**TSB, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | -0.3% (-0.5 to -0.2) | -0.9% (-1.3 to -0.5) | *-0.9% (-2.1 to +0.4)* | +8.5% (+2.5 to +14.9) | +34.5% (+23.8 to +44.9) |
| Common level | *-0.1% (-0.3 to +0.1)* | *-0.2% (-0.5 to +0.3)* | *+1.1% (-0.5 to +2.7)* | +10.7% (+5.0 to +16.8) | +36.6% (+26.4 to +46.8) |
| Marginal analysis | *-0.1% (-0.2 to +0.0)* | *-0.1% (-0.4 to +0.2)* | *+0.6% (-0.3 to +1.6)* | +6.3% (+2.6 to +10.2) | +23.2% (+16.2 to +30.2) |

**LightGBM, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | *+0.5% (-0.1 to +1.3)* | +1.8% (+0.6 to +3.2) | +6.4% (+4.1 to +8.9) | +20.2% (+13.3 to +27.3) | +51.5% (+40.9 to +62.5) |
| Common level | +0.9% (+0.3 to +1.6) | +2.6% (+1.6 to +3.9) | +7.9% (+5.7 to +10.2) | +22.2% (+15.8 to +28.8) | +53.4% (+43.1 to +63.3) |
| Marginal analysis | +0.5% (+0.2 to +0.9) | +1.7% (+1.1 to +2.5) | +5.3% (+3.9 to +6.8) | +13.8% (+10.1 to +18.1) | +32.8% (+26.3 to +39.4) |

### Validation part

With no limit:

| Forecast | Cost per day | Holding | Lost margin | Fill rate | In value | Supply |
|---|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | 542.9 (508.3 to 581.7) | 351.7 | 191.2 | 91.8% | 91.6% | 2.94 days |
| LightGBM, negative binomial | 500.7 (472.1 to 532.4) | 331.6 | 169.1 | 92.9% | 92.6% | 2.76 days |

**TSB, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | -0.1% (-0.2 to -0.0) | -0.5% (-0.6 to -0.3) | -0.9% (-1.5 to -0.2) | *+2.2% (-0.1 to +4.9)* | +17.0% (+11.1 to +23.1) |
| Common level | *-0.0% (-0.1 to +0.1)* | *-0.1% (-0.3 to +0.1)* | *+0.1% (-0.6 to +1.0)* | +3.5% (+1.4 to +5.9) | +17.5% (+12.3 to +22.9) |
| Marginal analysis | *-0.0% (-0.1 to +0.0)* | *-0.1% (-0.2 to +0.0)* | *-0.1% (-0.5 to +0.5)* | +1.6% (+0.4 to +3.2) | +10.3% (+7.0 to +13.8) |

**LightGBM, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | *+0.0% (-0.1 to +0.2)* | *+0.3% (-0.2 to +0.8)* | +2.2% (+0.9 to +3.7) | +8.7% (+5.4 to +12.5) | +26.1% (+19.0 to +33.6) |
| Common level | *+0.1% (-0.1 to +0.4)* | *+0.4% (-0.2 to +1.0)* | +2.5% (+1.1 to +4.1) | +8.6% (+5.4 to +11.9) | +26.0% (+19.6 to +32.4) |
| Marginal analysis | *+0.1% (-0.1 to +0.2)* | *+0.3% (-0.0 to +0.7)* | +1.7% (+0.8 to +2.8) | +5.3% (+3.3 to +7.5) | +15.7% (+11.6 to +20.0) |

## 3. The rules against each other

The same forecast and the same limit, one rule against another.

### Test period

**TSB, negative binomial**, cost of one rule against another, by `theta`:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | +0.2% (+0.1 to +0.4) | +0.7% (+0.4 to +1.1) | +2.0% (+1.4 to +2.7) | +2.0% (+0.5 to +3.5) | *+1.6% (-1.2 to +4.3)* |
| Marginal analysis against pro rata | +0.3% (+0.1 to +0.4) | +0.8% (+0.5 to +1.2) | +1.5% (+0.9 to +2.1) | *-2.0% (-4.4 to +0.3)* | -8.4% (-11.7 to -5.1) |
| Marginal analysis against common level | *+0.0% (-0.1 to +0.1)* | *+0.0% (-0.2 to +0.3)* | *-0.5% (-1.3 to +0.3)* | -4.0% (-5.9 to -2.1) | -9.8% (-12.2 to -7.3) |

Share of demand that is sold, in units and in value. With no limit: 91.2% and 91.0%.

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | 91.1% / 90.9% | 90.9% / 90.7% | 89.8% / 89.7% | 86.0% / 85.8% | 78.3% / 78.1% |
| Common level | 91.1% / 90.9% | 90.7% / 90.5% | 89.5% / 89.3% | 85.9% / 85.5% | 78.4% / 77.7% |
| Marginal analysis | 91.1% / 90.9% | 90.7% / 90.7% | 89.4% / 89.8% | 85.8% / 87.4% | 78.2% / 82.0% |

**LightGBM, negative binomial**, cost of one rule against another, by `theta`:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | +0.4% (+0.0 to +0.7) | +0.8% (+0.2 to +1.4) | +1.4% (+0.2 to +2.7) | *+1.7% (-0.8 to +4.1)* | *+1.3% (-2.5 to +4.9)* |
| Marginal analysis against pro rata | *-0.0% (-0.5 to +0.4)* | *-0.0% (-1.0 to +0.7)* | *-1.0% (-2.5 to +0.3)* | -5.3% (-8.3 to -2.3) | -12.4% (-16.4 to -8.4) |
| Marginal analysis against common level | -0.4% (-0.9 to -0.0) | -0.9% (-1.5 to -0.3) | -2.4% (-3.6 to -1.4) | -6.8% (-9.1 to -4.6) | -13.4% (-16.1 to -10.4) |

Share of demand that is sold, in units and in value. With no limit: 92.8% and 92.6%.

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | 92.5% / 92.3% | 91.8% / 91.5% | 89.8% / 89.6% | 85.5% / 85.4% | 77.6% / 77.5% |
| Common level | 92.4% / 92.2% | 91.6% / 91.3% | 89.6% / 89.2% | 85.4% / 84.8% | 77.7% / 76.8% |
| Marginal analysis | 92.5% / 92.3% | 91.5% / 91.7% | 89.4% / 90.2% | 85.2% / 87.4% | 77.6% / 82.2% |

### Validation part

**TSB, negative binomial**, cost of one rule against another, by `theta`:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | +0.1% (+0.0 to +0.2) | +0.3% (+0.2 to +0.5) | +1.0% (+0.7 to +1.4) | +1.3% (+0.5 to +1.9) | *+0.4% (-1.5 to +2.2)* |
| Marginal analysis against pro rata | +0.1% (+0.0 to +0.1) | +0.4% (+0.2 to +0.5) | +0.8% (+0.5 to +1.1) | *-0.5% (-1.9 to +0.5)* | -5.7% (-8.5 to -3.2) |
| Marginal analysis against common level | *+0.0% (-0.1 to +0.1)* | *+0.1% (-0.1 to +0.2)* | *-0.2% (-0.6 to +0.1)* | -1.8% (-2.8 to -0.8) | -6.1% (-7.8 to -4.4) |

Share of demand that is sold, in units and in value. With no limit: 91.8% and 91.6%.

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | 91.7% / 91.6% | 91.6% / 91.5% | 90.9% / 90.8% | 88.4% / 88.3% | 82.2% / 82.2% |
| Common level | 91.7% / 91.6% | 91.5% / 91.4% | 90.7% / 90.5% | 88.2% / 87.9% | 82.1% / 81.8% |
| Marginal analysis | 91.7% / 91.6% | 91.5% / 91.5% | 90.6% / 90.9% | 88.1% / 89.4% | 82.1% / 85.3% |

**LightGBM, negative binomial**, cost of one rule against another, by `theta`:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | *+0.1% (-0.0 to +0.2)* | *+0.1% (-0.1 to +0.4)* | *+0.3% (-0.4 to +0.9)* | *-0.1% (-1.6 to +1.3)* | *-0.1% (-2.6 to +2.4)* |
| Marginal analysis against pro rata | *+0.0% (-0.1 to +0.2)* | *+0.1% (-0.2 to +0.3)* | *-0.5% (-1.2 to +0.1)* | -3.1% (-4.9 to -1.5) | -8.2% (-11.4 to -5.3) |
| Marginal analysis against common level | *-0.0% (-0.2 to +0.1)* | *-0.1% (-0.3 to +0.2)* | -0.7% (-1.4 to -0.2) | -3.0% (-4.4 to -1.8) | -8.1% (-10.0 to -6.2) |

Share of demand that is sold, in units and in value. With no limit: 92.9% and 92.6%.

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | 92.7% / 92.5% | 92.4% / 92.1% | 91.0% / 90.8% | 88.0% / 87.9% | 81.8% / 81.8% |
| Common level | 92.7% / 92.4% | 92.3% / 92.0% | 90.8% / 90.5% | 87.9% / 87.5% | 81.8% / 81.3% |
| Marginal analysis | 92.7% / 92.5% | 92.2% / 92.2% | 90.6% / 91.2% | 87.7% / 89.3% | 81.7% / 85.2% |

## 4. The forecast and the rule

Is a better forecast worth more or less once the items share a limit, and how does it compare
with a better rule?

![4. The forecast and the rule](figures/constrained_levers.png)

### Test period

**LightGBM, negative binomial against TSB, negative binomial**, cost under the same rule and limit:

| Rule | No limit | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| Pro rata | -10.7% (-13.3 to -8.3) | -10.0% (-12.4 to -7.6) | -8.3% (-10.9 to -5.8) | -4.1% (-7.0 to -1.6) | *-1.1% (-3.5 to +1.1)* | *+0.6% (-1.6 to +2.7)* |
| Common level | -10.7% (-13.3 to -8.3) | -9.9% (-12.3 to -7.6) | -8.2% (-10.6 to -5.7) | -4.7% (-7.2 to -2.3) | *-1.4% (-3.6 to +0.7)* | *+0.3% (-1.8 to +2.4)* |
| Marginal analysis | -10.7% (-13.3 to -8.3) | -10.2% (-12.7 to -7.9) | -9.1% (-11.6 to -6.6) | -6.5% (-9.0 to -4.2) | -4.4% (-6.6 to -2.4) | -3.8% (-6.2 to -1.6) |

The same difference less the difference with no limit, in points. Above zero: the better
forecast is worth less under the limit.

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | +0.7 (+0.2 to +1.4) | +2.4 (+1.2 to +3.8) | +6.6 (+4.7 to +8.7) | +9.6 (+7.2 to +12.1) | +11.3 (+8.4 to +14.5) |
| Common level | +0.9 (+0.3 to +1.6) | +2.5 (+1.4 to +3.8) | +6.0 (+4.5 to +7.8) | +9.3 (+7.2 to +11.4) | +11.0 (+8.4 to +13.7) |
| Marginal analysis | +0.5 (+0.2 to +0.9) | +1.6 (+0.9 to +2.4) | +4.2 (+3.1 to +5.3) | +6.4 (+4.9 to +7.8) | +6.9 (+4.7 to +9.4) |

**Forecast and rule against TSB, negative binomial with pro rata**, cost at the same limit:

| Forecast | Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | Common level | +0.2% (+0.1 to +0.4) | +0.7% (+0.4 to +1.1) | +2.0% (+1.4 to +2.7) | +2.0% (+0.5 to +3.5) | *+1.6% (-1.2 to +4.3)* |
| TSB, negative binomial | Marginal analysis | +0.3% (+0.1 to +0.4) | +0.8% (+0.5 to +1.2) | +1.5% (+0.9 to +2.1) | *-2.0% (-4.4 to +0.3)* | -8.4% (-11.7 to -5.1) |
| LightGBM, negative binomial | Pro rata | -10.0% (-12.4 to -7.6) | -8.3% (-10.9 to -5.8) | -4.1% (-7.0 to -1.6) | *-1.1% (-3.5 to +1.1)* | *+0.6% (-1.6 to +2.7)* |
| LightGBM, negative binomial | Common level | -9.6% (-12.0 to -7.3) | -7.5% (-10.1 to -5.0) | -2.8% (-5.4 to -0.4) | *+0.6% (-1.7 to +2.9)* | *+1.8% (-1.3 to +4.9)* |
| LightGBM, negative binomial | Marginal analysis | -10.0% (-12.5 to -7.5) | -8.4% (-11.0 to -5.8) | -5.1% (-7.8 to -2.7) | -6.3% (-9.2 to -3.6) | -11.8% (-15.7 to -7.7) |

### Validation part

**LightGBM, negative binomial against TSB, negative binomial**, cost under the same rule and limit:

| Rule | No limit | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| Pro rata | -7.8% (-9.5 to -6.0) | -7.7% (-9.3 to -5.9) | -7.1% (-8.7 to -5.4) | -4.9% (-6.5 to -3.2) | -1.9% (-3.5 to -0.3) | *-0.6% (-2.2 to +1.0)* |
| Common level | -7.8% (-9.5 to -6.0) | -7.6% (-9.3 to -5.9) | -7.3% (-8.9 to -5.6) | -5.6% (-7.2 to -4.0) | -3.2% (-4.6 to -1.8) | *-1.1% (-2.5 to +0.4)* |
| Marginal analysis | -7.8% (-9.5 to -6.0) | -7.7% (-9.4 to -6.0) | -7.4% (-9.1 to -5.7) | -6.1% (-7.8 to -4.4) | -4.5% (-6.0 to -3.0) | -3.2% (-4.7 to -1.7) |

The same difference less the difference with no limit, in points. Above zero: the better
forecast is worth less under the limit.

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | *+0.1 (-0.0 to +0.3)* | +0.7 (+0.2 to +1.1) | +2.9 (+1.9 to +3.9) | +5.8 (+4.3 to +7.3) | +7.2 (+5.4 to +9.1) |
| Common level | *+0.1 (-0.1 to +0.4)* | *+0.5 (-0.0 to +1.0)* | +2.2 (+1.2 to +3.1) | +4.5 (+3.1 to +5.9) | +6.7 (+5.0 to +8.3) |
| Marginal analysis | *+0.1 (-0.0 to +0.2)* | +0.4 (+0.0 to +0.7) | +1.7 (+1.0 to +2.4) | +3.3 (+2.3 to +4.4) | +4.6 (+3.2 to +5.9) |

**Forecast and rule against TSB, negative binomial with pro rata**, cost at the same limit:

| Forecast | Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | Common level | +0.1% (+0.0 to +0.2) | +0.3% (+0.2 to +0.5) | +1.0% (+0.7 to +1.4) | +1.3% (+0.5 to +1.9) | *+0.4% (-1.5 to +2.2)* |
| TSB, negative binomial | Marginal analysis | +0.1% (+0.0 to +0.1) | +0.4% (+0.2 to +0.5) | +0.8% (+0.5 to +1.1) | *-0.5% (-1.9 to +0.5)* | -5.7% (-8.5 to -3.2) |
| LightGBM, negative binomial | Pro rata | -7.7% (-9.3 to -5.9) | -7.1% (-8.7 to -5.4) | -4.9% (-6.5 to -3.2) | -1.9% (-3.5 to -0.3) | *-0.6% (-2.2 to +1.0)* |
| LightGBM, negative binomial | Common level | -7.6% (-9.2 to -5.8) | -7.0% (-8.6 to -5.3) | -4.7% (-6.4 to -3.0) | -2.0% (-3.6 to -0.3) | *-0.7% (-3.2 to +1.7)* |
| LightGBM, negative binomial | Marginal analysis | -7.6% (-9.3 to -5.9) | -7.1% (-8.7 to -5.3) | -5.4% (-7.0 to -3.7) | -5.0% (-6.8 to -3.3) | -8.8% (-11.8 to -6.1) |

## 5. Which items go short

The fill rate inside groups of items at `theta` = 1. The column of a rule is the change against
the same forecast with no limit, in points of the fill rate. Demand patterns are as known
before the part. Price groups are thirds of the items by the price known before it. Each group
is resampled by itself.

### Test period

**TSB, negative binomial, by demand pattern**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smooth | 151 | 32% | 94.0% | -5.4 (-7.6 to -3.3) | -3.3 (-4.6 to -2.1) | -3.0 (-4.4 to -1.8) | -2.1 (-3.3 to -1.1) | *+0.3 (-0.3 to +0.9)* |
| erratic | 59 | 9% | 91.1% | -5.7 (-8.5 to -3.3) | -4.7 (-7.0 to -2.8) | -6.7 (-10.5 to -3.9) | *-1.0 (-2.2 to +0.0)* | -2.0 (-3.9 to -0.5) |
| intermittent | 838 | 37% | 90.3% | -5.1 (-7.2 to -3.2) | -6.2 (-8.5 to -4.0) | -4.6 (-6.3 to -3.0) | +1.1 (+0.4 to +1.8) | +1.5 (+0.9 to +2.3) |
| lumpy | 389 | 21% | 88.5% | -4.9 (-6.7 to -3.1) | -6.9 (-9.1 to -4.6) | -9.7 (-13.3 to -6.4) | +2.0 (+1.3 to +2.8) | -2.8 (-4.6 to -1.2) |

**LightGBM, negative binomial, by demand pattern**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smooth | 151 | 32% | 95.6% | -8.2 (-10.2 to -6.2) | -5.0 (-6.3 to -3.8) | -4.7 (-6.2 to -3.5) | -3.2 (-4.6 to -2.0) | *+0.3 (-0.7 to +1.2)* |
| erratic | 59 | 9% | 92.6% | -7.8 (-10.3 to -5.6) | -6.4 (-8.4 to -4.7) | -9.4 (-13.0 to -6.4) | -1.4 (-2.6 to -0.3) | -3.0 (-5.0 to -1.1) |
| intermittent | 838 | 37% | 92.0% | -6.8 (-8.7 to -5.2) | -8.6 (-10.6 to -6.6) | -6.5 (-7.9 to -5.1) | +1.8 (+0.6 to +2.8) | +2.1 (+1.3 to +3.0) |
| lumpy | 389 | 21% | 90.1% | -6.4 (-8.0 to -4.9) | -9.4 (-11.6 to -7.3) | -13.0 (-16.5 to -9.8) | +3.0 (+2.2 to +3.9) | -3.6 (-5.6 to -1.9) |

**TSB, negative binomial, by price**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| low price | 485 | 49% | 91.7% | -5.2 (-7.3 to -3.2) | -4.7 (-6.7 to -3.0) | -7.8 (-11.1 to -4.9) | *-0.5 (-1.2 to +0.1)* | -3.1 (-4.6 to -1.9) |
| middle price | 481 | 29% | 90.4% | -5.3 (-7.5 to -3.3) | -5.9 (-7.9 to -4.0) | -4.0 (-5.3 to -2.7) | *+0.5 (-0.2 to +1.2)* | +1.9 (+1.3 to +2.6) |
| high price | 471 | 23% | 91.0% | -5.0 (-6.9 to -3.3) | -5.6 (-7.8 to -3.6) | -2.0 (-2.8 to -1.3) | *+0.5 (-0.1 to +1.3)* | +3.6 (+2.3 to +5.0) |

**LightGBM, negative binomial, by price**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| low price | 485 | 49% | 93.4% | -7.5 (-9.4 to -5.7) | -6.8 (-8.4 to -5.2) | -11.0 (-13.9 to -8.3) | *-0.7 (-1.8 to +0.4)* | -4.2 (-5.6 to -2.9) |
| middle price | 481 | 29% | 92.0% | -7.1 (-9.0 to -5.2) | -7.7 (-9.7 to -5.9) | -5.3 (-6.6 to -4.1) | *+0.6 (-0.2 to +1.5)* | +2.4 (+1.8 to +3.1) |
| high price | 471 | 23% | 92.6% | -7.0 (-8.6 to -5.3) | -8.2 (-10.1 to -6.4) | -3.1 (-3.8 to -2.4) | +1.2 (+0.2 to +2.2) | +5.1 (+3.9 to +6.5) |

### Validation part

**TSB, negative binomial, by demand pattern**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smooth | 169 | 36% | 94.1% | -3.6 (-4.7 to -2.6) | -2.4 (-3.1 to -1.8) | -1.9 (-2.7 to -1.4) | -1.2 (-1.8 to -0.8) | +0.4 (+0.1 to +0.8) |
| erratic | 68 | 11% | 92.4% | -3.4 (-4.3 to -2.5) | -3.6 (-4.6 to -2.6) | -4.7 (-6.4 to -3.2) | *+0.2 (-0.3 to +0.7)* | -1.2 (-2.0 to -0.4) |
| intermittent | 838 | 34% | 90.8% | -3.3 (-4.2 to -2.5) | -4.2 (-5.2 to -3.3) | -2.9 (-3.6 to -2.2) | +0.9 (+0.4 to +1.4) | +1.3 (+0.9 to +1.7) |
| lumpy | 353 | 19% | 88.9% | -3.2 (-3.9 to -2.5) | -4.8 (-5.9 to -3.8) | -7.6 (-10.2 to -5.3) | +1.6 (+1.2 to +2.0) | -2.8 (-4.7 to -1.2) |
| too_sparse | 9 | 0% | 92.1% | *-2.3 (-3.6 to +0.0)* | -2.3 (-4.3 to -0.3) | -1.2 (-2.6 to -0.2) | *+0.0 (-1.1 to +3.2)* | *+1.1 (-0.4 to +2.3)* |

**LightGBM, negative binomial, by demand pattern**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smooth | 169 | 36% | 95.3% | -5.5 (-6.8 to -4.3) | -3.4 (-4.1 to -2.7) | -2.9 (-3.7 to -2.3) | -2.1 (-3.0 to -1.4) | *+0.4 (-0.0 to +0.9)* |
| erratic | 68 | 11% | 93.8% | -4.5 (-5.5 to -3.5) | -4.8 (-5.9 to -3.7) | -6.5 (-8.3 to -4.7) | *+0.3 (-0.3 to +0.9)* | -1.7 (-2.8 to -0.6) |
| intermittent | 838 | 34% | 91.4% | -4.6 (-5.6 to -3.6) | -5.8 (-7.1 to -4.7) | -4.3 (-5.1 to -3.5) | +1.3 (+0.6 to +2.0) | +1.6 (+1.0 to +2.1) |
| lumpy | 353 | 19% | 90.3% | -4.3 (-5.0 to -3.5) | -6.5 (-7.8 to -5.3) | -9.8 (-12.7 to -7.4) | +2.2 (+1.7 to +2.8) | -3.3 (-5.5 to -1.5) |
| too_sparse | 9 | 0% | 92.0% | -3.8 (-5.5 to -0.2) | -3.5 (-5.4 to -1.3) | -2.3 (-4.7 to -1.1) | *-0.2 (-1.8 to +3.5)* | *+1.3 (+0.0 to +2.1)* |

**TSB, negative binomial, by price**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| low price | 494 | 52% | 92.0% | -3.5 (-4.4 to -2.6) | -3.5 (-4.3 to -2.7) | -5.4 (-7.0 to -4.0) | *-0.0 (-0.4 to +0.4)* | -2.0 (-2.9 to -1.3) |
| middle price | 477 | 27% | 91.7% | -3.4 (-4.2 to -2.5) | -3.6 (-4.6 to -2.8) | -2.2 (-2.8 to -1.7) | *+0.3 (-0.2 to +0.7)* | +1.4 (+1.1 to +1.8) |
| high price | 466 | 21% | 91.3% | -3.3 (-4.1 to -2.4) | -4.0 (-4.9 to -3.0) | -1.3 (-1.6 to -1.0) | +0.7 (+0.2 to +1.1) | +2.7 (+2.0 to +3.3) |

**LightGBM, negative binomial, by price**:

| Group | Items | Share of units | Fill rate, no limit | Pro rata | Common level | Marginal analysis | Pro rata against common level | Marginal analysis against common level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| low price | 494 | 52% | 93.2% | -5.0 (-6.0 to -3.9) | -4.8 (-5.8 to -3.9) | -7.5 (-9.3 to -6.0) | *-0.2 (-0.9 to +0.4)* | -2.7 (-3.7 to -1.9) |
| middle price | 477 | 27% | 92.7% | -4.7 (-5.8 to -3.8) | -5.0 (-6.1 to -4.1) | -3.2 (-3.8 to -2.6) | *+0.3 (-0.3 to +0.9)* | +1.8 (+1.4 to +2.3) |
| high price | 466 | 21% | 92.3% | -4.6 (-5.6 to -3.6) | -5.4 (-6.6 to -4.3) | -1.9 (-2.3 to -1.5) | +0.8 (+0.1 to +1.5) | +3.5 (+2.8 to +4.3) |

## 6. The control: a limit in value

With a limit in value, a unit takes its price from the limit and its lost margin is a fixed
share of that price. So the expected gain per unit of the limit depends on the level alone, and
marginal analysis must order as the common level does.

### Test period

Marginal analysis and the common level give the same runs, to the last digit.

**TSB, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | -0.4% (-0.7 to -0.2) | -1.2% (-1.7 to -0.7) | *+0.9% (-1.6 to +3.7)* | +15.6% (+7.9 to +23.9) | +42.6% (+30.3 to +54.9) |
| Common level | *-0.1% (-0.3 to +0.1)* | *-0.2% (-0.7 to +0.3)* | +2.9% (+0.3 to +5.6) | +16.5% (+9.2 to +24.1) | +42.4% (+31.0 to +53.6) |
| Marginal analysis | *-0.1% (-0.3 to +0.1)* | *-0.2% (-0.7 to +0.3)* | +2.9% (+0.3 to +5.6) | +16.5% (+9.2 to +24.1) | +42.4% (+31.0 to +53.6) |

Cost of one rule against another:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | +0.3% (+0.1 to +0.5) | +1.0% (+0.6 to +1.4) | +2.0% (+1.1 to +2.7) | *+0.8% (-1.4 to +2.6)* | *-0.2% (-3.2 to +2.7)* |
| Marginal analysis against pro rata | +0.3% (+0.1 to +0.5) | +1.0% (+0.6 to +1.4) | +2.0% (+1.1 to +2.7) | *+0.8% (-1.4 to +2.6)* | *-0.2% (-3.2 to +2.7)* |
| Marginal analysis against common level | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* |

**LightGBM, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | +0.6% (+0.0 to +1.3) | +2.3% (+1.0 to +3.8) | +9.5% (+5.9 to +13.4) | +28.5% (+19.6 to +38.0) | +61.0% (+48.0 to +73.7) |
| Common level | +1.0% (+0.4 to +1.8) | +2.9% (+1.9 to +4.2) | +10.1% (+7.0 to +13.3) | +27.6% (+19.6 to +35.9) | +58.7% (+47.5 to +69.7) |
| Marginal analysis | +1.0% (+0.4 to +1.8) | +2.9% (+1.9 to +4.2) | +10.1% (+7.0 to +13.3) | +27.6% (+19.6 to +35.9) | +58.7% (+47.5 to +69.7) |

Cost of one rule against another:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | +0.4% (+0.1 to +0.8) | *+0.7% (-0.0 to +1.3)* | *+0.6% (-1.1 to +2.1)* | *-0.7% (-3.6 to +1.9)* | *-1.4% (-5.2 to +2.4)* |
| Marginal analysis against pro rata | +0.4% (+0.1 to +0.8) | *+0.7% (-0.0 to +1.3)* | *+0.6% (-1.1 to +2.1)* | *-0.7% (-3.6 to +1.9)* | *-1.4% (-5.2 to +2.4)* |
| Marginal analysis against common level | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* |

### Validation part

Marginal analysis and the common level give the same runs, to the last digit.

**TSB, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | -0.1% (-0.2 to -0.1) | -0.4% (-0.6 to -0.3) | -1.1% (-1.6 to -0.5) | *+0.8% (-0.9 to +2.7)* | +15.5% (+10.8 to +20.5) |
| Common level | *-0.0% (-0.1 to +0.0)* | *-0.1% (-0.3 to +0.1)* | *-0.1% (-0.7 to +0.6)* | +1.9% (+0.2 to +3.8) | +15.2% (+11.1 to +19.6) |
| Marginal analysis | *-0.0% (-0.1 to +0.0)* | *-0.1% (-0.3 to +0.1)* | *-0.1% (-0.7 to +0.6)* | +1.9% (+0.2 to +3.8) | +15.2% (+11.1 to +19.6) |

Cost of one rule against another:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | +0.1% (+0.0 to +0.2) | +0.3% (+0.1 to +0.5) | +1.0% (+0.7 to +1.3) | +1.1% (+0.6 to +1.6) | *-0.3% (-2.0 to +1.4)* |
| Marginal analysis against pro rata | +0.1% (+0.0 to +0.2) | +0.3% (+0.1 to +0.5) | +1.0% (+0.7 to +1.3) | +1.1% (+0.6 to +1.6) | *-0.3% (-2.0 to +1.4)* |
| Marginal analysis against common level | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* |

**LightGBM, negative binomial**, cost against no limit, by `theta`:

| Rule | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Pro rata | *+0.0% (-0.1 to +0.3)* | *+0.2% (-0.2 to +0.7)* | +1.9% (+0.7 to +3.2) | +7.1% (+4.5 to +10.2) | +24.8% (+18.6 to +31.4) |
| Common level | *+0.1% (-0.1 to +0.4)* | *+0.3% (-0.2 to +0.8)* | +2.0% (+0.8 to +3.2) | +6.7% (+4.3 to +9.2) | +22.9% (+17.8 to +28.2) |
| Marginal analysis | *+0.1% (-0.1 to +0.4)* | *+0.3% (-0.2 to +0.8)* | +2.0% (+0.8 to +3.2) | +6.7% (+4.3 to +9.2) | +22.9% (+17.8 to +28.2) |

Cost of one rule against another:

| Rules | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|
| Common level against pro rata | *+0.1% (-0.1 to +0.2)* | *+0.1% (-0.2 to +0.3)* | *+0.1% (-0.5 to +0.6)* | *-0.4% (-1.6 to +0.7)* | *-1.5% (-3.8 to +1.0)* |
| Marginal analysis against pro rata | *+0.1% (-0.1 to +0.2)* | *+0.1% (-0.2 to +0.3)* | *+0.1% (-0.5 to +0.6)* | *-0.4% (-1.6 to +0.7)* | *-1.5% (-3.8 to +1.0)* |
| Marginal analysis against common level | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* | *+0.0% (+0.0 to +0.0)* |

## 7. Intervals from weeks alone

Every comparison of sections 2 to 4 with two 95% intervals: one from items and blocks of days,
one from blocks of days alone with every item kept once.

### Test period

| Comparison | Number | Clear of zero in both | Items and weeks only | Weeks only | Neither | Width, weeks alone over items and weeks |
|---|---:|---:|---:|---:|---:|---:|
| A limit against no limit | 30 | 22 | 0 | 2 | 6 | 0.85 |
| A rule against another rule | 30 | 20 | 0 | 5 | 5 | 0.66 |
| Forecast and rule against the reference with pro rata | 26 | 20 | 0 | 3 | 3 | 0.69 |
| A forecast against the reference | 16 | 12 | 0 | 1 | 3 | 0.69 |
| Change of the forecast difference | 15 | 15 | 0 | 0 | 0 | 0.72 |

Marginal analysis against the common level with both intervals, by `theta`:

| Forecast | Interval | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | items and weeks | *+0.0% (-0.1 to +0.1)* | *+0.0% (-0.2 to +0.3)* | *-0.5% (-1.3 to +0.3)* | -4.0% (-5.9 to -2.1) | -9.8% (-12.2 to -7.3) |
| TSB, negative binomial | weeks alone | *+0.0% (-0.0 to +0.1)* | *+0.0% (-0.1 to +0.1)* | *-0.5% (-1.1 to +0.2)* | -4.0% (-5.6 to -2.2) | -9.8% (-11.5 to -7.8) |
| LightGBM, negative binomial | items and weeks | -0.4% (-0.9 to -0.0) | -0.9% (-1.5 to -0.3) | -2.4% (-3.6 to -1.4) | -6.8% (-9.1 to -4.6) | -13.4% (-16.1 to -10.4) |
| LightGBM, negative binomial | weeks alone | -0.4% (-0.7 to -0.1) | -0.9% (-1.3 to -0.5) | -2.4% (-3.2 to -1.6) | -6.8% (-8.6 to -4.8) | -13.4% (-15.1 to -11.3) |

### Validation part

| Comparison | Number | Clear of zero in both | Items and weeks only | Weeks only | Neither | Width, weeks alone over items and weeks |
|---|---:|---:|---:|---:|---:|---:|
| A limit against no limit | 30 | 17 | 0 | 1 | 12 | 0.89 |
| A rule against another rule | 30 | 15 | 0 | 2 | 13 | 0.73 |
| Forecast and rule against the reference with pro rata | 26 | 22 | 0 | 0 | 4 | 0.55 |
| A forecast against the reference | 16 | 14 | 0 | 1 | 1 | 0.49 |
| Change of the forecast difference | 15 | 11 | 0 | 1 | 3 | 0.83 |

Marginal analysis against the common level with both intervals, by `theta`:

| Forecast | Interval | 1.4 | 1.25 | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | items and weeks | *+0.0% (-0.1 to +0.1)* | *+0.1% (-0.1 to +0.2)* | *-0.2% (-0.6 to +0.1)* | -1.8% (-2.8 to -0.8) | -6.1% (-7.8 to -4.4) |
| TSB, negative binomial | weeks alone | *+0.0% (-0.0 to +0.0)* | *+0.1% (-0.1 to +0.2)* | *-0.2% (-0.6 to +0.1)* | -1.8% (-2.6 to -0.9) | -6.1% (-7.5 to -4.7) |
| LightGBM, negative binomial | items and weeks | *-0.0% (-0.2 to +0.1)* | *-0.1% (-0.3 to +0.2)* | -0.7% (-1.4 to -0.2) | -3.0% (-4.4 to -1.8) | -8.1% (-10.0 to -6.2) |
| LightGBM, negative binomial | weeks alone | *-0.0% (-0.1 to +0.1)* | *-0.1% (-0.2 to +0.1)* | -0.7% (-1.2 to -0.3) | -3.0% (-4.1 to -2.0) | -8.1% (-9.5 to -6.6) |

## 8. A program over several days

The rules look at one day. A day that asks for more than the limit is cut, even when the day
before had room. The program plans ahead: each day it sets the orders of that day and of the
days after it, for the next 5 days of demand, so that the expected cost over 20 scenarios is
lowest and no day orders more than the limit. The orders of the first day are placed, in whole
units, and the next day it plans again. The scenarios come from the forecast of the same method
for the demand of the next 1, 2, ... 5 days: at each horizon the scenarios take the quantiles
at 20 evenly spaced levels. A scenario takes the same level at every horizon. The program is
run with a limit in units. One plan took 9.8 seconds on the validation part and 11.2 seconds on
the test period on average.

### Test period

With no limit. The rule orders every item up to its level. The program is given no level: it
weighs holding against lost margin over its scenarios.

| Forecast |  | Cost per day | Against the rule | Fill rate | Supply |
|---|---:|---:|---:|---:|---:|
| TSB, negative binomial | Rule | 526.3 (490.2 to 565.9) |  | 91.2% | 2.29 days |
|  | Program | 519.7 (482.9 to 559.2) | -1.3% (-2.1 to -0.1) | 90.8% | 2.17 days |
| LightGBM, negative binomial | Rule | 469.9 (440.3 to 503.4) |  | 92.8% | 2.18 days |
|  | Program | 470.9 (439.4 to 505.7) | *+0.2% (-1.1 to +1.7)* | 92.0% | 2.04 days |

**TSB, negative binomial**, cost of the program, by `theta`:

| The program | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Against marginal analysis | *+1.0% (-0.3 to +2.4)* | +1.9% (+0.6 to +3.3) | +2.1% (+0.4 to +3.7) |
| Against pro rata | +2.5% (+1.1 to +3.9) | *-0.2% (-2.7 to +2.3)* | -6.4% (-9.7 to -3.3) |
| Against common level | *+0.5% (-1.0 to +1.9)* | -2.1% (-4.1 to -0.0) | -7.9% (-10.0 to -5.7) |
| Against the rule with no limit | +1.6% (+0.2 to +3.1) | +8.3% (+4.3 to +12.6) | +25.9% (+18.0 to +33.7) |

Share of demand sold in units and in value, and share of the limit used:

|  | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Marginal analysis | 89.4% / 89.8% / 95% | 85.8% / 87.4% / 99% | 78.2% / 82.0% / 100% |
| Program over scenarios | 91.3% / 90.3% / 96% | 86.9% / 86.8% / 99% | 79.3% / 81.1% / 100% |

**LightGBM, negative binomial**, cost of the program, by `theta`:

| The program | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Against marginal analysis | *+0.1% (-1.4 to +1.7)* | *+0.1% (-1.8 to +2.0)* | *+0.5% (-1.7 to +2.6)* |
| Against pro rata | *-1.0% (-2.9 to +0.9)* | -5.1% (-7.9 to -2.4) | -11.9% (-15.8 to -8.2) |
| Against common level | -2.4% (-4.1 to -0.5) | -6.7% (-9.0 to -4.4) | -13.0% (-15.7 to -10.2) |
| Against the rule with no limit | +5.4% (+3.5 to +7.2) | +14.0% (+9.2 to +19.0) | +33.5% (+26.2 to +40.8) |

Share of demand sold in units and in value, and share of the limit used:

|  | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Marginal analysis | 89.4% / 90.2% / 96% | 85.2% / 87.4% / 100% | 77.6% / 82.2% / 100% |
| Program over scenarios | 91.6% / 90.9% / 97% | 86.7% / 87.3% / 100% | 78.5% / 81.8% / 100% |

Perfect foresight: the same program, given the demand that was recorded and solved once for the
whole period. No policy can cost less. It knows the demand of every day, so the distance to it
is the cost of not knowing demand together with the cost of a poor plan, and it bounds the
second only loosely. Its orders are replayed in whole units. Cost per day, and the cost of the
program and of marginal analysis over it:

| Forecast |  | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|
| TSB, negative binomial | Perfect foresight | 69.6 (44.9 to 100.8) | 139.2 (100.2 to 185.6) | 231.1 (173.2 to 298.6) |
|  | Marginal analysis, times the bound | 7.6 | 4.0 | 2.8 |
|  | Program over scenarios, times the bound | 7.7 | 4.1 | 2.9 |
| LightGBM, negative binomial | Perfect foresight | 64.5 (40.7 to 94.5) | 134.8 (95.2 to 183.1) | 229.3 (170.5 to 295.3) |
|  | Marginal analysis, times the bound | 7.7 | 4.0 | 2.7 |
|  | Program over scenarios, times the bound | 7.7 | 4.0 | 2.7 |

What is ordered by day of the week at `theta` = 1, over the base of the limit: marginal
analysis, then the program.

| Forecast | Monday | Tuesday | Wednesday | Thursday | Friday | Saturday | Sunday |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 0.99 | 0.99 / 0.99 | 0.98 / 0.98 | 1.00 / 1.00 | 1.00 / 1.00 |
| LightGBM, negative binomial | 1.00 / 1.00 | 0.98 / 1.00 | 0.99 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

### Validation part

With no limit. The rule orders every item up to its level. The program is given no level: it
weighs holding against lost margin over its scenarios.

| Forecast |  | Cost per day | Against the rule | Fill rate | Supply |
|---|---:|---:|---:|---:|---:|
| TSB, negative binomial | Rule | 542.9 (508.3 to 581.7) |  | 91.8% | 2.94 days |
|  | Program | 537.7 (502.7 to 576.3) | -1.0% (-1.4 to -0.5) | 91.4% | 2.82 days |
| LightGBM, negative binomial | Rule | 500.7 (472.1 to 532.4) |  | 92.9% | 2.76 days |
|  | Program | 502.2 (472.8 to 535.5) | *+0.3% (-0.5 to +1.2)* | 92.0% | 2.60 days |

**TSB, negative binomial**, cost of the program, by `theta`:

| The program | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Against marginal analysis | +1.8% (+1.0 to +2.8) | +1.3% (+0.4 to +2.2) | +1.5% (+0.4 to +2.6) |
| Against pro rata | +2.6% (+1.7 to +3.6) | *+0.7% (-0.8 to +2.1)* | -4.3% (-6.9 to -1.9) |
| Against common level | +1.6% (+0.6 to +2.6) | *-0.5% (-1.8 to +0.8)* | -4.7% (-6.3 to -3.1) |
| Against the rule with no limit | +1.7% (+0.9 to +2.6) | +2.9% (+1.6 to +4.5) | +11.9% (+8.3 to +15.7) |

Share of demand sold in units and in value, and share of the limit used:

|  | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Marginal analysis | 90.6% / 90.9% / 90% | 88.1% / 89.4% / 96% | 82.1% / 85.3% / 99% |
| Program over scenarios | 92.3% / 91.4% / 91% | 89.2% / 89.1% / 97% | 82.8% / 84.3% / 100% |

**LightGBM, negative binomial**, cost of the program, by `theta`:

| The program | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Against marginal analysis | +1.8% (+0.5 to +3.2) | *+0.7% (-0.4 to +1.9)* | *+1.0% (-0.1 to +2.1)* |
| Against pro rata | *+1.3% (-0.1 to +2.7)* | -2.4% (-4.4 to -0.5) | -7.3% (-10.4 to -4.5) |
| Against common level | *+1.1% (-0.6 to +2.8)* | -2.3% (-4.1 to -0.4) | -7.2% (-9.2 to -5.2) |
| Against the rule with no limit | +3.6% (+2.5 to +4.8) | +6.1% (+4.3 to +8.1) | +16.9% (+12.9 to +21.0) |

Share of demand sold in units and in value, and share of the limit used:

|  | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|
| Marginal analysis | 90.6% / 91.2% / 90% | 87.7% / 89.3% / 96% | 81.7% / 85.2% / 99% |
| Program over scenarios | 92.4% / 91.6% / 92% | 89.1% / 89.3% / 97% | 82.3% / 84.5% / 99% |

Perfect foresight: the same program, given the demand that was recorded and solved once for the
whole period. No policy can cost less. It knows the demand of every day, so the distance to it
is the cost of not knowing demand together with the cost of a poor plan, and it bounds the
second only loosely. Its orders are replayed in whole units. Cost per day, and the cost of the
program and of marginal analysis over it:

| Forecast |  | 1.1 | 1 | 0.9 |
|---|---:|---:|---:|---:|
| TSB, negative binomial | Perfect foresight | 28.0 (17.9 to 39.7) | 74.7 (53.9 to 98.0) | 153.7 (119.3 to 191.3) |
|  | Marginal analysis, times the bound | 19.4 | 7.4 | 3.9 |
|  | Program over scenarios, times the bound | 19.7 | 7.5 | 4.0 |
| LightGBM, negative binomial | Perfect foresight | 27.1 (18.0 to 38.0) | 74.6 (54.0 to 97.4) | 154.9 (120.0 to 192.3) |
|  | Marginal analysis, times the bound | 18.8 | 7.1 | 3.7 |
|  | Program over scenarios, times the bound | 19.1 | 7.1 | 3.8 |

What is ordered by day of the week at `theta` = 1, over the base of the limit: marginal
analysis, then the program.

| Forecast | Monday | Tuesday | Wednesday | Thursday | Friday | Saturday | Sunday |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSB, negative binomial | 1.00 / 0.99 | 0.99 / 0.99 | 0.98 / 0.99 | 0.94 / 0.96 | 0.90 / 0.94 | 0.93 / 0.93 | 0.99 / 0.99 |
| LightGBM, negative binomial | 0.95 / 0.93 | 0.86 / 0.99 | 0.93 / 0.99 | 0.99 / 1.00 | 1.00 / 1.00 | 0.98 / 0.96 | 0.98 / 0.94 |
