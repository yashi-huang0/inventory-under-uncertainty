import numpy as np
import pandas as pd
import pytest
from scipy import stats

from invopt.forecast import History, assert_no_lookahead, build_forecaster
from invopt.forecast.censored import (
    ARMS,
    FLOORED,
    IMPUTING,
    SHOWN,
    SKIPPING,
    WITH_SPREAD,
    expected_at_least,
    floored,
    imputing,
    left_out,
    reading,
    skipping,
    without_days,
)
from invopt.forecast.classical import count_quantiles, moving_average_rate, tsb_rate

TAUS = (0.5, 0.85, 0.95)
START = 100


def make_history(demand: np.ndarray, sold_out: np.ndarray | None = None) -> History:
    demand = np.asarray(demand, dtype=float)
    dates = pd.date_range("2011-01-29", periods=demand.shape[0], freq="D")
    items = pd.DataFrame({"dept_id": ["FOODS_1"] * demand.shape[1]})
    return History(demand, None, dates, pd.DataFrame(index=dates), items, sold_out)


def censored_history(seed: int, n_days: int = 160, n_items: int = 6) -> History:
    """Poisson demand whose days from ``START`` on are cut at the stock of the day, with the marks.

    The stock is 0, 2, 4 or 8 units, so some days sell out and some have nothing to sell.
    """
    rng = np.random.default_rng(seed)
    demand = rng.poisson(rng.uniform(1.0, 6.0, n_items), size=(n_days, n_items)).astype(float)
    stock = rng.choice([0.0, 2.0, 4.0, 8.0], size=demand.shape)
    sales = demand.copy()
    sales[START:] = np.minimum(demand[START:], stock[START:])
    sold_out = np.zeros(demand.shape, dtype=bool)
    sold_out[START:] = demand[START:] >= stock[START:]
    return make_history(sales, sold_out)


def test_every_arm_says_what_it_is_shown():
    assert set(SHOWN) == set(ARMS) and set(SKIPPING) < set(ARMS)
    assert SHOWN["oracle"] == "demand" and SHOWN["naive"] == "sales"
    assert {SHOWN[arm] for arm in SKIPPING} == {"sales_flag"}
    assert {SHOWN[arm] for arm in IMPUTING} == {"sales_flag"}
    assert SHOWN["floor"] == "sales" and SHOWN["oracle_floor"] == "demand"
    assert set(WITH_SPREAD) < set(IMPUTING) < set(ARMS) and set(FLOORED) < set(ARMS)


def test_the_days_each_skipping_arm_leaves_out():
    sales = np.array([[0.0, 3.0], [2.0, 0.0]])
    sold_out = np.array([[True, True], [True, False]])

    np.testing.assert_array_equal(left_out(sales, sold_out, "skip"), sold_out)
    np.testing.assert_array_equal(
        left_out(sales, sold_out, "skip_empty"), [[True, False], [False, False]]
    )
    with pytest.raises(ValueError):
        left_out(sales, sold_out, "naive")


def test_without_days_moves_what_an_item_keeps_to_the_end():
    demand = np.array([[1.0, 9.0], [2.0, 8.0], [3.0, 7.0], [4.0, 6.0], [5.0, 5.0]])
    marks = np.zeros(demand.shape, dtype=bool)
    marks[[1, 3], 0] = True
    history = make_history(demand, marks)

    packed = without_days(history, marks, 5)
    # The last row is the open day. The other item keeps every day.
    np.testing.assert_array_equal(packed.demand[:, 0], [0, 0, 1, 3, 5, 0])
    np.testing.assert_array_equal(packed.demand[:, 1], [9, 8, 7, 6, 5, 0])
    assert packed.prices is None and packed.sold_out is None and len(packed.dates) == 6

    # Only rows before `end` are read.
    np.testing.assert_array_equal(without_days(history, marks, 3).demand[:, 0], [0, 1, 3, 0])
    with pytest.raises(ValueError):
        without_days(history, marks, 0)
    with pytest.raises(ValueError):
        without_days(history, marks[:2], 5)


def test_skipping_is_the_level_method_run_without_those_days():
    history = censored_history(seed=1)
    marks = left_out(history.demand, history.sold_out, "skip")
    day = history.n_days - 1
    packed = without_days(history, marks, day).demand

    # TSB by hand: no update on a day that is left out.
    size = np.zeros(history.demand.shape[1])
    probability = np.zeros_like(size)
    started = np.zeros_like(size, dtype=bool)
    for t in range(day):
        today, keep = history.demand[t], ~marks[t]
        sold = today > 0
        first = keep & sold & ~started
        update = keep & started
        size = np.where(first, today, np.where(update & sold, size + 0.1 * (today - size), size))
        probability = np.where(
            first, 1.0, np.where(update, probability + 0.1 * (sold - probability), probability)
        )
        started = started | (keep & sold)
    np.testing.assert_allclose(tsb_rate(packed)[-1], probability * size)

    # The moving average: the mean of the latest days that are kept.
    expected = [
        history.demand[:day, j][~marks[:day, j]][-28:].mean() for j in range(packed.shape[1])
    ]
    np.testing.assert_allclose(moving_average_rate(packed, 28)[-1], expected)
    assert marks[START:day].any() and not marks[:START].any()


@pytest.mark.parametrize("name", ["tsb_negbin", "ma_negbin", "croston_negbin"])
@pytest.mark.parametrize("arm", SKIPPING)
def test_with_no_day_left_out_a_skipping_arm_is_the_base_forecaster(name, arm):
    history = censored_history(seed=2)
    clear = make_history(history.demand, np.zeros(history.demand.shape, dtype=bool))
    base = build_forecaster(name)

    np.testing.assert_array_equal(
        skipping(base, arm)(clear, START, 3, TAUS), base(clear, START, 3, TAUS)
    )


@pytest.mark.parametrize("name", ["tsb_negbin", "ma_negbin"])
@pytest.mark.parametrize("arm", SKIPPING)
def test_a_skipping_arm_reads_no_demand_and_no_mark_of_its_day_or_later(name, arm):
    history = censored_history(seed=3)
    forecaster = reading(build_forecaster(name), arm)
    quantiles = forecaster(history, START, 3, TAUS)

    assert quantiles.shape == (len(TAUS), history.n_days - START, history.demand.shape[1])
    assert np.isfinite(quantiles).all() and (np.diff(quantiles, axis=0) >= -1e-9).all()
    assert not np.array_equal(quantiles, build_forecaster(name)(history, START, 3, TAUS))
    assert_no_lookahead(forecaster, history, START, 3, TAUS)


def test_the_leakage_check_catches_a_forecaster_that_reads_the_mark_of_its_day():
    history = censored_history(seed=4)

    def leaky(history, test_start, horizon, taus):
        marks = history.sold_out[test_start:].astype(float)
        return np.broadcast_to(marks, (len(taus), *marks.shape)).copy()

    with pytest.raises(AssertionError):
        assert_no_lookahead(leaky, history, START, 3, TAUS)


def test_reading_keeps_the_forecaster_of_the_arms_that_leave_nothing_out():
    base = build_forecaster("tsb_negbin")
    assert reading(base, "oracle") is base and reading(base, "naive") is base
    assert reading(base, "skip") is not base
    with pytest.raises(ValueError):
        reading(base, "nonsense")
    with pytest.raises(ValueError):
        skipping(base, "naive")
    history = censored_history(seed=5)
    with pytest.raises(ValueError, match="marks the days sold out"):
        skipping(base)(make_history(history.demand), START, 3, TAUS)


def test_leaving_out_the_days_sold_out_is_lower_than_sales_and_both_are_below_demand():
    # One item, Poisson demand with mean 5, six units on the shelf every day.
    mean, stock, n_days = 5.0, 6.0, 20_000
    rng = np.random.default_rng(0)
    demand = rng.poisson(mean, size=(n_days, 1)).astype(float)
    sales = np.minimum(demand, stock)
    sold_out = demand >= stock
    history = make_history(np.vstack([sales, [[0.0]]]), np.vstack([sold_out, [[False]]]))

    naive = moving_average_rate(history.demand, n_days)[-1, 0]
    rates = {}
    for arm in SKIPPING:
        packed = without_days(history, left_out(history.demand, history.sold_out, arm), n_days)
        rates[arm] = moving_average_rate(packed.demand, n_days)[-1, 0]

    below = np.arange(int(stock))
    pmf = stats.poisson.pmf(below, mean)
    truncated = (below * pmf).sum() / pmf.sum()  # the mean of demand below the stock
    capped = (below * pmf).sum() + stock * (1.0 - pmf.sum())  # the mean of sales
    assert rates["skip"] == pytest.approx(truncated, rel=0.02)
    assert naive == pytest.approx(capped, rel=0.02)
    assert rates["skip"] < naive < mean
    # With stock on every day no day has nothing to sell, so nothing is left out.
    assert rates["skip_empty"] == naive


def _count_pmf(mean: float, ratio: float, top: int = 4000) -> np.ndarray:
    counts = np.arange(top)
    if ratio <= 1.001:
        return stats.poisson.pmf(counts, mean)
    return stats.nbinom.pmf(counts, mean / (ratio - 1.0), 1.0 / ratio)


@pytest.mark.parametrize("mean,ratio", [(2.5, 1.0), (2.5, 3.0), (0.2, 6.0), (30.0, 1.5)])
def test_the_demand_to_expect_given_the_sales_is_that_of_the_cut_distribution(mean, ratio):
    counts = np.arange(4000)
    pmf = _count_pmf(mean, ratio)
    for sales in (0, 1, 3, 10, 40):
        weight = pmf * (counts >= sales)
        truth = (counts * weight).sum() / weight.sum()
        spread = (counts**2 * weight).sum() / weight.sum() - truth**2
        expected, variance = expected_at_least([float(sales)], [mean], [ratio])
        assert expected[0] == pytest.approx(truth, rel=1e-8) and expected[0] >= sales
        assert variance[0] == pytest.approx(spread, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("mean,ratio", [(2.5, 1.0), (0.2, 6.0), (30.0, 1.5)])
def test_the_demand_to_expect_can_be_bounded_from_above(mean, ratio):
    counts = np.arange(4000)
    pmf = _count_pmf(mean, ratio)
    for sales, most in ((1, 4), (3, 3), (10, 45), (6, 2)):
        top = max(sales, most)
        weight = pmf * (counts >= sales) * (counts <= top)
        truth = (counts * weight).sum() / weight.sum()
        spread = (counts**2 * weight).sum() / weight.sum() - truth**2
        expected, variance = expected_at_least([float(sales)], [mean], [ratio], [float(most)])
        assert expected[0] == pytest.approx(truth, rel=1e-6) and sales <= expected[0] <= top
        assert variance[0] == pytest.approx(spread, rel=1e-5, abs=1e-8)


def test_an_imputing_arm_cannot_feed_on_its_own_values():
    # One large sale gives an item with a small mean a large spread. Under that negative
    # binomial a day with any sale is expected to be a large one, and without a bound each
    # value put in would raise the spread behind the next.
    demand = np.zeros((400, 1))
    demand[::9] = 1.0
    demand[150] = 60.0
    sold_out = np.zeros(demand.shape, dtype=bool)
    sold_out[200:] = demand[200:] > 0  # from then on every sale empties the shelf
    history = make_history(demand, sold_out)

    for spread in (False, True):
        quantiles = imputing(build_forecaster("ma_negbin"), spread)(history, 200, 3, TAUS)
        assert np.isfinite(quantiles).all() and quantiles.max() <= 3 * 60.0


def test_with_nothing_to_go_by_the_demand_to_expect_is_the_sales():
    # No mean at all, and sales so far above the mean that the tail has no number.
    expected, variance = expected_at_least([3.0, 500.0], [0.0, 0.01], [2.0, 1.0])
    np.testing.assert_array_equal(expected, [3.0, 500.0])
    np.testing.assert_array_equal(variance, [0.0, 0.0])
    # Sales of zero say nothing: the mean and the variance of the count itself.
    expected, variance = expected_at_least([0.0], [4.0], [2.5])
    assert expected[0] == pytest.approx(4.0) and variance[0] == pytest.approx(10.0)


@pytest.mark.parametrize("name", ["tsb_negbin", "ma_negbin", "croston_negbin"])
def test_a_negative_binomial_baseline_carries_the_mean_and_spread_of_its_quantiles(name):
    history = censored_history(seed=6)
    base = build_forecaster(name)
    mean, ratio = base.moments(history, START, 3)

    assert mean.shape == ratio.shape == (history.n_days - START, history.demand.shape[1])
    rebuilt = np.stack(
        [count_quantiles(mean[i], ratio[i], np.array(TAUS)) for i in range(mean.shape[0])],
        axis=1,
    )
    np.testing.assert_array_equal(rebuilt, base(history, START, 3, TAUS))
    # Variance that the record does not show raises the ratio and never lowers it.
    more = base.moments(history, START, 3, np.ones(history.demand.shape))[1]
    assert (more >= ratio).all() and (more > ratio).any()
    assert not hasattr(build_forecaster("ma_normal"), "moments")
    with pytest.raises(ValueError, match="carries its mean and spread"):
        imputing(build_forecaster("empirical_quantile"))


@pytest.mark.parametrize("name", ["tsb_negbin", "ma_negbin"])
@pytest.mark.parametrize("arm", IMPUTING)
def test_with_no_day_sold_out_an_imputing_arm_is_the_base_forecaster(name, arm):
    history = censored_history(seed=2)
    clear = make_history(history.demand, np.zeros(history.demand.shape, dtype=bool))
    base = build_forecaster(name)

    np.testing.assert_array_equal(
        imputing(base, spread=arm in WITH_SPREAD)(clear, START, 3, TAUS),
        base(clear, START, 3, TAUS),
    )
    with pytest.raises(ValueError, match="marks the days sold out"):
        imputing(base)(make_history(history.demand), START, 3, TAUS)


@pytest.mark.parametrize("name", ["tsb_negbin", "ma_negbin"])
@pytest.mark.parametrize("arm", [*IMPUTING, "floor"])
def test_a_correcting_arm_reads_no_demand_and_no_mark_of_its_day_or_later(name, arm):
    history = censored_history(seed=3)
    forecaster = reading(build_forecaster(name), arm)
    quantiles = forecaster(history, START, 3, TAUS)

    assert quantiles.shape == (len(TAUS), history.n_days - START, history.demand.shape[1])
    assert np.isfinite(quantiles).all() and (np.diff(quantiles, axis=0) >= -1e-9).all()
    assert_no_lookahead(forecaster, history, START, 3, TAUS)
    assert_no_lookahead(forecaster, history, START, 3, TAUS, days=[START + 7, START + 31])


@pytest.mark.parametrize("name", ["tsb_negbin", "ma_negbin"])
def test_imputing_raises_the_forecast_above_the_one_from_sales_and_the_spread_adds_to_it(name):
    history = censored_history(seed=3)
    base = build_forecaster(name)
    naive = base(history, START, 3, TAUS)
    held = skipping(base, "skip_empty")(history, START, 3, TAUS)
    imputed = imputing(base)(history, START, 3, TAUS)
    wide = imputing(base, spread=True)(history, START, 3, TAUS)

    # Against the record with the same days left out, a value put in is never below the sales.
    late = slice(30, None)
    assert imputed[:, late].mean() > held[:, late].mean() > 0
    assert imputed[:, late].mean() > naive[:, late].mean()
    assert wide[-1, late].mean() > imputed[-1, late].mean()  # the top quantile, with spread


@pytest.mark.parametrize("spread", [False, True])
def test_one_day_at_a_time_an_imputing_arm_gives_what_it_gives_in_one_call(spread):
    history = censored_history(seed=7, n_days=140)
    base = build_forecaster("tsb_negbin")
    together = imputing(base, spread)(history, START, 3, TAUS)

    daily = imputing(base, spread)  # one forecaster, called as the closed loop calls it
    for day in range(START, history.n_days):
        demand = history.demand[: day + 1].copy()
        marks = history.sold_out[: day + 1].copy()
        demand[day], marks[day] = 0.0, False  # the day itself is open
        record = History(demand, None, history.dates[: day + 1], history.calendar, history.items)
        record = make_history(demand, marks)
        np.testing.assert_array_equal(
            daily(record, day, 3, TAUS)[:, 0], together[:, day - START], str(day)
        )
    # A record that differs in an earlier row is not answered from what was kept.
    other = history.demand.copy()
    other[START + 5] += 3.0
    changed = make_history(other, history.sold_out)
    np.testing.assert_array_equal(
        daily(changed, START, 3, TAUS), imputing(base, spread)(changed, START, 3, TAUS)
    )


def test_imputing_recovers_the_mean_that_sales_understate():
    # Negative binomial demand with mean 5 and a variance of 3 times the mean; six units on
    # the shelf every day of the second half.
    mean, ratio, stock, n_days, start = 5.0, 3.0, 6.0, 6000, 3000
    rng = np.random.default_rng(0)
    demand = rng.negative_binomial(mean / (ratio - 1.0), 1.0 / ratio, size=(n_days, 4))
    sales = demand.astype(float)
    sales[start:] = np.minimum(sales[start:], stock)
    sold_out = np.zeros(sales.shape, dtype=bool)
    sold_out[start:] = demand[start:] >= stock
    history = make_history(sales, sold_out)
    settings = {"ma_window_days": 1500, "error_window_days": 1500}
    base = build_forecaster("ma_negbin", settings)
    levels = np.array([0.5, 0.9])

    naive = base.moments(history, n_days - 1, 3)
    truth = count_quantiles(np.full(4, 3 * mean), np.full(4, ratio), levels)
    read = {}
    for spread in (False, True):
        read[spread] = imputing(base, spread)(history, n_days - 1, 3, levels)[:, 0]
    plain = base(history, n_days - 1, 3, levels)[:, 0]

    assert naive[0][0].mean() / 3 == pytest.approx(sales[start:].mean(), rel=0.02)
    assert sales[start:].mean() < 0.85 * mean  # the sales understate the demand
    # The median comes back with either arm; the 90% quantile only with the spread.
    assert np.abs(read[False][0] - truth[0]).max() <= 1 and (plain[0] < truth[0] - 1).all()
    assert np.abs(read[True][1] - truth[1]).max() <= 2
    assert (read[False][1] < read[True][1]).all() and (plain[1] < read[False][1]).all()


def test_the_floor_keeps_one_unit_for_an_item_that_has_sold_and_nothing_else():
    demand = np.zeros((240, 3))
    demand[5, 0] = 4.0  # sold long ago: its forecast has decayed to nothing
    demand[:, 1] = 6.0  # sells every day
    history = make_history(demand)  # the third item never sold
    base = build_forecaster("tsb_negbin")
    plain = base(history, 230, 3, TAUS)
    kept = floored(base)(history, 230, 3, TAUS)

    assert (plain[:, :, 0] == 0).all() and (kept[:, :, 0] == 1).all()
    np.testing.assert_array_equal(kept[:, :, 1:], plain[:, :, 1:])
    assert (kept[:, :, 2] == 0).all()
    # A first sale counts from the day after it.
    demand[235, 2] = 2.0
    later = floored(base)(make_history(demand), 230, 3, [0.05])[0, :, 2]
    assert (later[:6] == 0).all() and (later[6:] >= 1).all()
    for arm in FLOORED:
        assert reading(base, arm) is not base
