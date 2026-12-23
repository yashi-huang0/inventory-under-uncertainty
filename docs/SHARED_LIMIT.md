# Allocating a shared daily order limit

When all items compete for a receiving limit, which units should a planner order first? The experiment holds capacity fixed while changing the forecast, the allocation rule or both. The [cost comparison](RESULTS.md#6-ordering-under-a-shared-limit) separates their contributions.

## Experiment design

- **Capacity.** M5 provides no measured limit. Each scenario multiplies the unrestricted average TSB order on validation by 1.40, 1.25, 1.10, 1.00 or 0.90. The reference volume for `CA_1` is 2,638.8 units per day. The same absolute caps apply on test.
- **Forecasts.** TSB and LightGBM both use negative binomial distributions. The simulator stores whole-unit forecasts at 99 quantile levels from 0.01 through 0.99.
- **Order target.** The default rule sets the quantile to `r / (r + H)`, where `r` is the lost-sales to daily holding cost ratio and `H` is the protection interval. The default is 20/23, or 0.8696. This is an empirical approximation under daily review.
- **Units and value.** The main experiment limits total units. A second experiment limits total order value. The rules use prices known before the period and the simulator scores outcomes at the period's prices.

## The three rules

All three rules use the current inventory position and forecast. Each returns whole units before seeing the day's demand.

| Rule | Priority when requests exceed the cap |
|---|---|
| Pro rata | Allocate the same fraction of every request and distribute remaining whole units by largest remainder. |
| Common level | Allocate units in increasing order of the forecast level at which each unit first becomes desirable. |
| Marginal analysis | Allocate units in decreasing order of expected gain per unit of capacity. |

For an incremental unit that first enters the order at level `F`, the [allocation code](../src/invopt/policy/allocate.py) estimates the gain as `lost_cost × (1 − F / target)`. With a unit cap, more expensive items can receive priority. With a value cap and a constant lost margin as a fraction of price, dividing by the item's price cancels the price factor. The resulting ordering matches the common-level rule in the experiment.

## The program over scenarios

The [rolling-horizon linear program](../src/invopt/policy/saa.py) uses SciPy's HiGHS solver. Each day it plans orders over a five-day demand horizon, executes only the first day's order and solves again the following day.

1. Forecast cumulative demand for horizons of one through five days. Construct 20 scenarios at evenly spaced quantile levels. Each scenario uses a common level across horizons and differences successive cumulative forecasts to obtain daily demand.
2. Choose orders shared across scenarios, subject to the daily cap. Minimize expected holding cost plus lost margin. This restricts within-horizon adaptation. The next solve incorporates the latest inventory position.
3. Compare the plan with marginal allocation at capacity multiples of 1.1, 1.0 and 0.9. A separate perfect-information solve uses the full future demand path as an optimistic reference.

Validation on a 300-item subset informed the settings. At a multiple of 1.0 on test, the program cost 1.9% more with TSB (+0.6% to +3.3%). With LightGBM, the paired interval included zero. The results apply to the tested planning horizon, scenarios and constraints. [Full simulation results](../reports/constrained.md)

## How it is tested

The [allocation tests](../tests/test_policy_allocate.py) cover zero and nonbinding limits, whole units and daily feasibility. The [planning tests](../tests/test_policy_saa.py) check the scenario program against simulated sales. Neither policy should use realized demand on the order date.

At a capacity multiple of 1.0, the daily cap represented 85% of average test demand and bound on 94–95% of days. The runs omit case packs, minimum order quantities and order-line limits. The [other stores](../reports/stores.md) repeat the rules only. The scenarios do not combine a different lead time with a capacity constraint.

## Commands

```bash
invopt constrained --program             # validation: stores the forecasts, plans the program
invopt constrained --program --holdout   # test period; writes reports/constrained.md
```

Later runs of `invopt constrained` replay the stored forecasts and the kept plans and fit
nothing (about a minute). Run times of the first runs are in
[REPRODUCING.md](REPRODUCING.md).

## References

- Clark, M., Gangopadhyay, S., Hay, L., Rajagopalan, B. and Wilby, R. (2004). The Schaake
  shuffle: a method for reconstructing space-time variability in forecasted precipitation
  and temperature fields. *Journal of Hydrometeorology* 5(1), 243-262. Tried for the
  ranks of the scenarios; not used in the reported setting.
- Hadley, G. and Whitin, T. M. (1963). *Analysis of Inventory Systems*. Prentice-Hall.
- Huh, W. T., Janakiraman, G., Muckstadt, J. A. and Rusmevichientong, P. (2009).
  Asymptotic optimality of order-up-to policies in lost sales inventory systems.
  *Management Science* 55(3), 404-420. The lower bound of its lemma 5 has its cheapest
  level at the interval rule under a daily review. The paper does not say that level is
  best under lost sales: the match is measured here, not derived.
- Kleywegt, A. J., Shapiro, A. and Homem-de-Mello, T. (2002). The sample average
  approximation method for stochastic discrete optimization. *SIAM Journal on
  Optimization* 12(2), 479-502.
- Nahmias, S. and Schmidt, C. P. (1984). An efficient heuristic for the multi-item
  newsboy problem with a single constraint. *Naval Research Logistics Quarterly* 31(3),
  463-474.
- Zipkin, P. (2008). Old and new methods for lost-sales inventory systems. *Operations
  Research* 56(5), 1256-1263.
