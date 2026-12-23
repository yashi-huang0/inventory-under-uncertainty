# Inventory and forecasting results

The primary comparison covers 1,437 food items at M5 store `CA_1` from February 29 to May 22, 2016. All inventory outcomes come from simulation. Inventory is the average end-of-day value at shelf prices. Fill rate is the fraction of demand fulfilled in units unless a table specifies value.

Reported 95% intervals use paired resampling of items and weeks. An interval that includes zero leaves the direction of a difference uncertain. See the [experiment design](METHODOLOGY.md) for the split, cost assumptions and sources of uncertainty.

| Decision | Where to look |
|---|---|
| Set an inventory target | [Matched service](#1-a-better-forecast-needs-less-stock-for-the-same-service) · [Advance selection](#2-service-fixed-in-advance) |
| Choose a cost assumption or review schedule | [Costs](#3-cost-against-service) · [Rankings](#4-where-the-two-rankings-disagree) · [Lead times](#5-lead-time-review-period-and-the-service-level) |
| Allocate limited inventory or account for stockouts | [Capacity](#6-ordering-under-a-shared-limit) · [Censoring](#7-when-a-forecaster-sees-only-its-own-sales) |
| Assess robustness | [Other stores](#8-two-more-stores) · [Negative findings](#9-what-did-not-help) |

## 1. A better forecast needs less stock for the same service

![Stock needed for a fill rate](../reports/figures/frontier.png)

For each method, interpolate between simulated policies to estimate inventory at a common realized fill rate. This retrospective comparison isolates inventory efficiency. Section 2 asks what a planner could achieve by selecting the policy in advance.

| Method | Pinball loss | Stock for a 95% fill rate | Cost per day at 20 to 1 |
|---|---:|---:|---:|
| LightGBM, negative binomial | 0.887 | 22,984 | 473 |
| against TSB | -12.3% (-14.5 to -10.2) | -18.3% (-21.7 to -14.5) | -10.8% (-13.5 to -8.3) |
| TSB, negative binomial: classical reference for pinball loss | 1.012 | 28,144 | 531 |
| Moving average with textbook normal safety stock | 1.043 | not reached in the sweep | 524 |
| Fixed days of cover: no forecast of the spread | none | 33,751 | 554 |

The stock and cost columns answer separate questions. The stock column matches 95% fill on test. The cost column uses each method's cheapest validation setting at a lost-sales to daily holding cost ratio of 20 to 1. Several boosted-tree configurations performed similarly, so LightGBM serves as a representative example.

### Why two pinball-loss reductions appear

| Test comparison of LightGBM against TSB | Quantiles included in mean pinball loss | Relative change |
|---|---|---:|
| [Main backtest](../reports/model_comparison.md) | 0.70 through 0.95 in steps of 0.05 | −12.3% (−14.5% to −10.2%) |
| [Closed loop with full demand history](../reports/censored.md) | The same six levels plus 0.97, 0.98 and 0.99 | −12.6% (−15.0% to −10.4%) |

The code averages losses over the levels in each experiment. The three extra upper-tail levels change the average even when the underlying demand history is identical. The [store comparison](../reports/stores.md) also contains a separate 12.6% reduction in **validation inventory at 90% fill**.

- **Less stock.** For a 95% fill rate the boosted trees hold 18% less stock than TSB:
  2.66 days of supply against 3.23.
- **The forecast ranking carries over to the decision.** Across the 17 configurations that reach
  a 95% fill rate, the rank correlation of pinball loss with the stock needed is 0.97.
- **A rule with no forecast of the spread falls behind as service rises.** Fixed days of
  cover is level with TSB up to a 90% fill rate and needs 19.9% more stock at 95% (+7.4%
  to +33.6%). In the breakdown by demand pattern its extra stock is on intermittent and
  lumpy items.
- **Normal safety stock fell short of 95% fill.** At the highest quantile in the main sweep, the textbook normal baseline filled 94.0% of units. Its 95th percentile covered 89.9% of demand outcomes.
- **The result holds in every demand pattern.** LightGBM needs 25.0% less stock than TSB
  on smooth items, 12.4% on erratic, 14.6% on intermittent and 8.8% on lumpy ones.

Full tables: [reports/frontier.md](../reports/frontier.md) for stock, cost and service, and
[reports/model_comparison.md](../reports/model_comparison.md) for every method as a forecast.

## 2. Service fixed in advance

For each target, select the lowest quantile level that meets the target on validation and freeze that choice for the test period. The main sweep moves in increments of 0.05. Stored forecasts allow a finer 0.01 grid for the two negative binomial models below.

| Target | Method | Level fixed | Fill rate on validation | Fill rate on test | Against the target, points |
|---|---|---:|---:|---:|---:|
| 90% | TSB | 0.84 | 90.49% | 89.9% | -0.09 (-0.97 to +0.77) |
| 90% | LightGBM | 0.81 | 90.17% | 90.2% | +0.23 (-0.69 to +1.10) |
| 95% | TSB | 0.92 | 95.24% | 94.7% | -0.28 (-0.91 to +0.30) |
| 95% | LightGBM | 0.91 | 95.36% | 95.2% | +0.25 (-0.37 to +0.77) |

Both LightGBM point estimates exceed their targets and both TSB estimates fall short. Each individual interval includes the target. The paired comparison measures a different quantity, the difference between the two policies under the same demand.

| Target | LightGBM vs. TSB in average inventory value | Difference in fill rate, percentage points |
|---|---:|---:|
| 90% | −14.3% (−17.3% to −11.3%) | +0.32 (−0.47 to +1.02) |
| 95% | −11.8% (−14.5% to −9.0%) | +0.53 (+0.02 to +0.99) |

At the 95% target, average inventory values were 23,380 for LightGBM and 26,504 for TSB. The 18.3% reduction in Section 1 uses a different pair of operating points chosen retrospectively to equalize service. These intervals condition on the levels selected during 44 weeks of validation. [See the fine-grid results in Section 8 of the frontier report.](../reports/frontier.md)

## 3. Cost against service

![Total cost against fill rate](../reports/figures/frontier_tradeoff.png)

Each point represents a quantile level from 0.70 to 0.95. Under the default cost ratio, losing a sale costs as much as holding one unit for 20 days. Higher inventory reduces lost sales until additional holding costs outweigh the benefit.

With each policy level selected on validation, the lowest rounded test-period cost came from **direct quantile LightGBM** with and without conformal calibration at 470 per day, compared with 531 for TSB (−11.6%, interval −14.3% to −8.9%). The negative binomial LightGBM configuration highlighted in Section 1 cost 473 per day. A boosted-tree configuration had the lowest estimated cost at every tested ratio from 4 to 300.

## 4. Where the two rankings disagree

- **Cost can favor a method with weaker forecasts.** At a cost ratio of 300 to 1, all methods reached their lowest measured cost at the top of the sweep. Poisson regression filled 97.2% of demand and cost 19.9% less than TSB. Yet it needed 8.0% more inventory than the leading configuration at matched 95% fill (+6.0% to +11.1%).
- **Calibration changes the operating point.** For quantile-trained LightGBM, conformal calibration raised coverage at the 95th percentile from 94.0% to 94.9%. At 300 to 1, the cost advantage over TSB increased from 14.9% to 22.3%. At matched 95% fill, inventory changed by −0.3% (−0.5% to +0.3%).
- **Search boundaries matter.** The rank correlation of pinball loss with cost was 0.96–0.97 at ratios of 19 to 50. It fell to 0.66 at 4 to 1 and 0.86 at 300 to 1, where the best settings landed at a boundary.

## 5. Lead time, review period and the service level

![Lead time and review period](../reports/figures/frontier_scenarios.png)

Each panel is a full refit for another protection interval. With lead times of 1, 3 and
7 days and with a weekly review, the best method needs 13% to 22% less stock than TSB
for a 95% fill rate. TSB's own stock for a 95% fill rate is 1.97 times the default at a
lead time of 7 days, where a square-root rule gives 1.63.

![Days of holding implied by the level taken](../reports/figures/frontier_levels.png)

For a cost ratio `r` and protection interval `H`, the textbook single-period rule uses `r / (r + 1)`. Replacing one day of holding cost with `H` days gives the heuristic `r / (r + H)`. At the default ratio of 20 and a three-day interval, the latter selects a quantile of 0.8696.

With daily review, the heuristic's test cost was within 0.5% of the validation-selected level for TSB, Poisson regression and the two LightGBM models across four lead times. The fit was weaker for weekly review. The heuristic is an empirical observation under these assumptions. [See the sensitivity tables.](../reports/frontier.md)

## 6. Ordering under a shared limit

![A better forecast and a better rule under a shared limit](../reports/figures/constrained_levers.png)

The [allocation experiment](SHARED_LIMIT.md) sets a daily unit cap as a multiple of TSB's average unrestricted validation order. The reference policy uses TSB with proportional allocation. Each cell gives the percentage change in simulated cost against that policy at the same cap.

| Intervention | 110% of reference | 100% | 90% |
|---|---:|---:|---:|
| LightGBM with proportional allocation | −4.1% (−7.0 to −1.6) | −1.1% (−3.5 to +1.1) | +0.6% (−1.6 to +2.7) |
| TSB with marginal allocation | +1.5% (+0.9 to +2.1) | −2.0% (−4.4 to +0.3) | −8.4% (−11.7 to −5.1) |
| LightGBM with marginal allocation | −5.1% (−7.8 to −2.7) | −6.3% (−9.2 to −3.6) | −11.8% (−15.7 to −7.7) |

At 110%, improving the forecast alone reduced cost while changing allocation alone increased it. At 90%, the allocation change produced a clear reduction and the forecast-only effect was uncertain. The combined 11.8% reduction measures **cost under a cap**. Section 2 measures **inventory without a cap**.

- **Marginal analysis chooses who goes short.** At 1.0 with TSB it lowers the fill rate
  of lumpy items by 9.7 points and of the cheapest third of the items by 7.8, where the
  common level lowers them by 6.9 and 4.7. It spares the dearest third: 2.0 points
  against 5.6. It sells about as many units as the other rules, 85.8% of demand, and
  more of the value, 87.4% against 85.5%.
- **The five-day plan showed no advantage under the tested caps.** With TSB, the 20-scenario program cost 1.9% more than marginal allocation at a capacity multiple of 1.0 (+0.6% to +3.3%) and 2.1% more at 0.9. With LightGBM, each paired interval included zero.

The limit is tight in this period: at 1.0 it binds on 94% to 95% of days. Whole cases
and a cap on order lines are not modelled. Every table, both parts and the intervals
from weeks alone are in [reports/constrained.md](../reports/constrained.md).

## 7. When a forecaster sees only its own sales

The baseline backtest observes all earlier recorded sales, even after a simulated stockout. The closed loop instead feeds each policy its own fulfilled sales. Both runs use the original M5 series as reference demand for scoring. Full information is a benchmark for comparison and does not guarantee minimum cost.

![What censoring costs and what a floor wins back](../reports/figures/censored.png)

Test period, cost against the same method shown the demand, each at the service level
that was cheapest on validation:

| | TSB | Moving average | LightGBM |
|---|---:|---:|---:|
| Its own sales taken as demand | +21.7% (+13.6 to +30.5) | +26.6% (+19.3 to +34.4) | +7.1% (+2.5 to +13.3) |
| The same, keeping at least one unit of an item that has sold before | +3.2% (+1.2 to +5.5) | +11.2% (+8.0 to +15.2) | +1.9% (+0.4 to +3.6) |
| Share of the loss that the one unit wins back | 85% (77 to 93) | 58% (44 to 69) | 73% (34 to 93) |

All three methods have the negative binomial.

- **Feedback can suppress replenishment.** When the order-up-to level falls to zero, the item can stop generating sales. A one-unit minimum target for previously sold items breaks this feedback loop.
- **Imputation alone was inconclusive.** Estimating demand on stockout days recovered 5% of the excess cost for TSB (−2% to +12%) and 4% for the moving average (−8% to +18%). Dropping all sold-out days increased their costs by 6.3% and 9.0%, respectively.
- **The pooled model is hurt least.** LightGBM is fitted once on the recorded data and
  then fed its own sales. A model fitted again on its own sales was not run.
- **The ranking holds.** LightGBM is cheaper than TSB by 10.8% with the demand shown
  (-13.5 to -8.3), by 21.5% when both read their own sales (-27.0 to -15.6) and by 11.9%
  when both also keep a unit (-14.6 to -9.1).
- **The validation part agrees**, over 44 weeks: sales taken as demand cost 21.1%, 21.8%
  and 5.0% more, and the one unit wins back 83%, 69% and 39%.

The one-unit minimum applies to the target inventory position. An item can still sell out while it awaits delivery. This experiment measures feedback caused by the simulated policy. M5 provides no way to identify all unobserved demand in the original sales record.

[Generated tables](../reports/censored.md) · [Closed-loop design](CLOSED_LOOP.md)

## 8. Two more stores

The store check repeats the TSB and LightGBM comparison with the feature definitions, hyperparameters and allocation procedures fixed on `CA_1`. Each store has its own demand history and reference order volume. Differences are paired within stores.

| | `CA_1` | `TX_1` | `WI_1` |
|---|---:|---:|---:|
| Pinball loss | -12.3% (-14.5 to -10.2) | -8.1% (-9.9 to -6.5) | -12.3% (-14.3 to -10.4) |
| Stock for a 95% fill rate | -18.3% (-21.7 to -14.5) | -9.9% (-13.1 to -7.2) | -16.1% (-19.3 to -12.7) |
| Cost at the level chosen on validation | -10.8% (-13.5 to -8.3) | -5.7% (-8.8 to -3.0) | -9.4% (-11.5 to -7.4) |
| Marginal analysis against the common level at a limit of 1.0, with TSB | -4.0% (-5.9 to -2.1) | -5.2% (-7.5 to -3.0) | -7.1% (-9.3 to -5.0) |
| The same at 0.9 | -9.8% (-12.2 to -7.3) | -10.6% (-13.1 to -7.8) | -12.3% (-14.5 to -9.9) |

Both additional stores showed lower inventory at matched service. The size of the improvement varied, with the smallest gain at `TX_1`. At 90% capacity, changing the allocation rule alone lowered cost by 9.8% and 11.2% in the two stores. Neither forecast-only interval excluded zero at that capacity.

These are two individual replications. The [store report](../reports/stores.md) keeps the estimates separate and does not estimate an average across retailers.

## 9. What did not help

- **Conformal calibration as a way to a better decision.** It improved coverage for quantile-trained trees with little measurable effect on inventory at matched fill. For the negative binomial configurations studied, integer quantiles and outcomes yielded zero calibration offsets.
- **Per-item and adaptive calibration.** These variants increased validation pinball loss by 2–5%. With 91 scores per item, estimating the upper tail is difficult.
- **Single-period newsvendor rule.** At the default 20 to 1 cost ratio and three-day protection interval, the rule increased test cost by 10.9% for TSB and 11.9% for negative binomial LightGBM relative to validation-selected levels.
- **One model per demand pattern.** Compared with using a single configuration, the paired differences in pinball loss and inventory both had intervals spanning zero.
- **Five-day planning.** The tested scenario program produced no clear cost advantage over marginal allocation at the three shared limits.
- **Imputation alone.** Reconstructing demand on stockout days had little effect on items that had stopped generating observations.
- **Additional tuning.** Random search changed pinball loss by less than 1% for the boosted trees, random forest and neural network.
- **Promotion flags.** In the exploratory study, 60% of price cuts persisted after 26 weeks. The model uses relative price levels because the data do not identify which cuts represent temporary promotions.
- **Poisson safety stock.** A nominal 95th percentile covered 89.0% of outcomes on test, consistent with substantial overdispersion.
