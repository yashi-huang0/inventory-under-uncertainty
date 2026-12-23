# Methodology

A forecast serves two purposes in this study. It estimates the distribution of demand and sets a replenishment target. The first evaluation scores the quantiles. The second compares inventory, fulfilled demand and cost under the resulting orders. [Results and tables](RESULTS.md)

M5 supplies sales, prices and calendar events. The simulator replays sales as demand and assumes lead times, holding costs, lost margins and order limits. All inventory comparisons are simulated.

## Data and split

The [M5 dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy) covers January 29, 2011 through May 22, 2016. The primary analysis uses 1,437 food items in `CA_1`. Each series starts at its first sale. The cross-store check repeats the two-model comparison in `TX_1` and `WI_1` with the same procedures.

| Period | Dates | Role |
|---|---|---|
| Training | 2011-01-29 to 2015-04-26 | Fit candidates for the tuning search. |
| Validation | 2015-04-27 to 2016-02-28 | Select hyperparameters, calibration variant, policy levels and scenario settings over 44 weeks. |
| Test | 2016-02-29 to 2016-05-22 | Evaluate the selected procedures over 12 weeks. |

The main ML backtest refits on eligible history before each evaluation period. Predictions then update as observations become available. The six rolling folds exposed by the baseline CLI are a separate diagnostic. See the [time-boundary audit](TIME_BOUNDARIES.md) for label windows, price features and qualifications on the split.

## Forecast target

A placement today must cover demand until the next review's order arrives. With two days of lead time and daily review, the protection interval is three days. Each method forecasts quantiles of that total directly. Multiplying the one-day 95th percentile by three overstated the three-day percentile by 29% for the median item in the exploratory analysis.

## The 21 forecasting configurations

A configuration is a model of the level of demand with a way to turn it into quantiles.
Several configurations share a model, so "21 methods" means 21 configurations, not 21
model families.

| Group | Count | What |
|---|---:|---|
| Classical baselines | 9 | Empirical quantile; seasonal naive; a 28-day moving average with five quantile rules (textbook normal, normal on its own errors, Poisson, negative binomial, negative binomial with a weekday index); Croston and TSB with the negative binomial |
| Machine learning, mean with a negative binomial | 7 | Ridge, lasso, Poisson regression, random forest, a small neural network, LightGBM, XGBoost. One feature table, pooled over items. The spread comes from the model's own held-back errors |
| Machine learning, pinball loss | 2 | LightGBM and XGBoost trained directly on the quantile loss |
| Conformal calibration | 3 | The two pinball-loss trees and TSB, each shifted by its own recent misses (conformalized quantile regression, scaled by the item's spread) |

One ordering rule that uses no forecast of the spread, **fixed days of cover**, runs
next to them as a policy baseline. It is scored as a decision only.

Features of day `d` read demand and price rows before `d` only: lags and rolling means
of demand, days since the last sale, the share of zero days, the price of the day before
against the item's own long-run reference, and the calendar (weekday, SNAP days, named
events). Items are forecast one by one; there are no substitution features.

These choices come from the exploratory analysis (`notebooks/01_eda.ipynb` for the
store, `notebooks/01b_eda_dependence.ipynb` for all ten stores; every number in them
comes from a tested function of `invopt.eda`):

- 46.8% of active item-days are zero, and only 10.6% of series are smooth on daily
  sales, so the target is a total over days and the distributions are for counts.
- The negative binomial beats the Poisson for 99.5% of series. The 95% quantile of 3-day
  demand covers 87% of outcomes under a Poisson, 90.5% under a normal and 94.7% under a
  negative binomial.
- Weekends sell 25% to 29% more and SNAP days 12.5% more; events act by name.
- 60% of price cuts are still in place after 26 weeks, so no promotion flag is built
  from price. Price enters as a level against the item's own history.
- Regular sellers are close to independent once trend, season and the department total
  are removed, so there are no cross-item features.

Hyperparameters come from a random search of 69 settings, selected by mean pinball loss
on validation from one fit on the train part (`configs/ml_tuned.yaml`).

## Policy and simulator

For a review on day $t$, let $Q_t(\tau)$ be the forecast demand quantile over the protection interval and $I_t$ the inventory position (on hand plus outstanding orders). The unconstrained order is

$$
q_t = \max\{0, \lceil \max(0,Q_t(\tau)) \rceil - I_t\}.
$$

The [capacity experiment](SHARED_LIMIT.md) allocates across items when these requests exceed a common limit. The [closed loop](CLOSED_LOOP.md) changes the history available to each forecast.

- **Simulator.** Under daily review with a fixed lead time of two days, the store receives deliveries, places orders and then serves demand. Unfilled demand is lost. An order placed on day `t` is first available for the
  demand of day `t + lead time`.
- **Start:** stock at the first order-up-to level, nothing on order. The first days of a
  scored part (the lead time) are left out of cost and service.
- **Costs:** fractions of the unit price, since M5 has no cost data. By default holding
  costs 1.5% of the price per day and a lost sale costs a margin of 30%, so a lost unit
  costs 20 days of holding. The ratio was chosen on validation so that the cheapest
  service level lies inside the sweep, and it is swept from 4 to 300 in the analysis.
- **Service levels:** 0.70 to 0.95 in steps of 0.05.
- **Scenarios:** lead times of 1, 3 and 7 days and a weekly review. Each is a full refit,
  because the forecast target changes with the protection interval.

## What is measured

Each configuration is scored twice on the same days.

- **Forecast quality.** For demand $y$ and quantile forecast $q$, pinball loss is $\max(\tau(y-q),(\tau-1)(y-q))$. Underprediction carries more weight at high quantiles. The main comparison averages over six levels from 0.70 to 0.95. The closed loop adds 0.97, 0.98 and 0.99. Coverage is the share of outcomes at or below the forecast.
- **As a decision:** what the simulator returns when the quantiles drive the policy.
  - **Fill rate** is in units: units sold divided by units demanded, over all items.
    Under a shared limit the reports also give the share of value sold, and say so.
  - **Stock** is the value on hand at the end of an average day, at shelf price.
  - **Cost** is holding cost plus lost margin.

### Comparing decisions fairly

The **quantile level** is an input to the order rule. The **unit fill rate** is an outcome. A 95th percentile forecast does not imply that exactly 95% of units will be served.

1. **Matched fill rate.** Interpolate each policy's measured inventory curve at the same realized fill rate. Do this separately for each bootstrap draw. Exclude unreachable targets instead of extrapolating. This retrospective measure compares inventory efficiency.
2. **Policy fixed in advance.** Select the lowest level that reaches a target on validation. Carry that level into test and report both inventory and achieved fill rate. The two policies may deliver different service.
3. **Cost at a selected level.** For each cost ratio, choose each method's lowest-cost setting on validation. Evaluate that setting on test. The shared-capacity experiment instead uses a common target derived from cost and horizon.

### Intervals

The 95% intervals use a two-way block bootstrap
(Owen 2007): items and 7-day blocks are drawn with replacement, 2,000 replicates. All
methods share the replicates, so a difference between two methods is paired.

- The estimated direction of a paired difference is uncertain when its interval includes zero. Establishing equivalence would require a separate criterion.
- The intervals cover the draw of items and weeks. They do not cover a model's random
  seed, another year, or the choice of a level on validation.
- Under a shared limit items are not separate, so those reports also give intervals from
  weeks alone.

## Disclosures

- **The test period was read nine times** as analyses were added: the first comparison,
  the rerun on the 0.70 to 0.95 sweep, the matched fill rate, conformal calibration, the
  frontier, the service-level rules, the shared limit, the closed loop, and service fixed
  in advance. Each procedure was fixed on validation first, and no method or setting was
  changed after a reading.
- **The exploratory analysis read the whole record**, the last 84 days included (4% of
  days). Its findings shaped the features and the choice of the negative binomial.
- **Prices are weekly.** The price of the day before can be the price of the week of the
  forecast day; 0.74% of item-weeks of the validation part differ from the week before.
- **The calendar is taken as known in advance**, as a retailer knows holidays. One event
  of the record (`NBAFinalsEnd`) has a date that is not fixed in advance.
- **Recorded sales are the replayed reference demand, not latent demand.** A day with
  zero sales may hide an empty shelf of the real store. Zero runs too long to be chance
  cover up to 17% of item-days. They are flagged in the results, never shown to a
  forecaster, and the demand they may hide is not restored.
- **Every forecaster of the main comparison is shown the demand of days its own orders
  sold out on.** What that is worth is measured in [CLOSED_LOOP.md](CLOSED_LOOP.md).

## A side evaluation: M5-style scoring

`invopt m5 --ml --all-stores` scores 28-day daily forecasts with the M5 measures (WRMSSE, WSPL) on the
last 28 days, to place the forecasters next to published M5 results. Over all stores and
the twelve M5 levels, one untuned daily LightGBM scores a WRMSSE of 0.677 against 0.870
for seasonal naive, and a WSPL of 0.163 against 0.255 for weekday quantiles. The
published scores are for other days, so the comparison is close, not exact. It plays no
part in any choice.

## References

- Owen, A. B. (2007). The pigeonhole bootstrap. *Annals of Applied Statistics*.
- Romano, Y., Patterson, E., Candès, E. (2019). Conformalized quantile regression. *NeurIPS*.
- Gibbs, I., Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS*.
- Syntetos, A. A., Boylan, J. E., Croston, J. D. (2005). On the categorization of demand
  patterns. *Journal of the Operational Research Society*.
- Teunter, R. H., Syntetos, A. A., Babai, M. Z. (2011). Intermittent demand: linking
  forecasting to inventory obsolescence. *European Journal of Operational Research*.
- Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2022). M5 accuracy competition:
  results, findings, and conclusions. *International Journal of Forecasting*.
