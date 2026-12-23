import dataclasses

import numpy as np
import pytest
from scipy import stats

from invopt.policy.allocate import ARMS, Allocation, allocate, levels_at, unit_levels, whole_units
from invopt.simulate import simulate, simulate_policy

LIMITED = ("pro_rata", "common_level", "marginal")
TAUS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def random_case(seed: int, n_days: int = 40, n_items: int = 12):
    """Poisson demand, its quantiles at ``TAUS`` for every day, and a price per item."""
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.2, 6.0, size=n_items)
    mean = 3.0 * rate * rng.uniform(0.7, 1.3, size=(n_days, n_items))
    demand = rng.poisson(rate, size=(n_days, n_items)).astype(float)
    quantiles = stats.poisson.ppf(TAUS[:, None, None], mean[None])
    price = np.round(rng.uniform(0.5, 20.0, size=n_items), 2)
    return demand, quantiles, price


def run(arm, demand, quantiles, price, limit=np.inf, value=False, target=0.87, lead_time=2):
    policy = Allocation(
        arm,
        quantiles,
        TAUS,
        target,
        limit=limit,
        weight=price if value else None,
        lost_cost=0.3 * price,
    )
    start = levels_at(quantiles[:, 0], TAUS, target)
    return simulate_policy(demand, policy, lead_time, initial_on_hand=start), policy


def test_each_unit_gets_the_level_at_which_it_is_first_wanted():
    taus = [0.25, 0.5, 0.75]
    # Item 0 reaches 2 units at 0.25 and 4 at 0.5. Item 1 jumps from 0 to 6 units at 0.75.
    quantiles = np.array([[2.0, 0.0], [4.0, 0.0], [4.0, 6.0]])

    item, level = unit_levels(quantiles, taus, 0.0, 0.75)

    np.testing.assert_array_equal(item, [0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(level[:4], [0.125, 0.25, 0.375, 0.5])
    np.testing.assert_allclose(level[4:], 0.5 + 0.25 * np.arange(1, 7) / 6)

    # Units up to the position are there already; a target between two levels cuts the rest.
    item, level = unit_levels(quantiles, taus, [1.0, 0.0], 0.6)
    np.testing.assert_array_equal(item, [0, 0, 0, 1, 1])
    np.testing.assert_allclose(level, [0.25, 0.375, 0.5, 0.5 + 0.25 / 6, 0.5 + 0.5 / 6])

    # One target per item, and a position above every wanted unit.
    item, _ = unit_levels(quantiles, taus, [9.0, 0.0], [0.5, 0.75])
    np.testing.assert_array_equal(item, [1] * 6)
    # Above the highest stored level the item stops at the quantile stored there.
    item, _ = unit_levels(quantiles, taus, 0.0, 0.99)
    np.testing.assert_array_equal(np.bincount(item), [4, 6])
    item, _ = unit_levels(quantiles, taus, 0.0, 0.0)
    assert item.size == 0


def test_at_a_stored_level_the_order_up_to_level_is_the_stored_quantile():
    _, quantiles, _ = random_case(seed=0)

    for k, tau in enumerate(TAUS):
        np.testing.assert_array_equal(levels_at(quantiles, TAUS, tau), quantiles[k])
    between = levels_at(quantiles, TAUS, 0.87)
    assert (between >= quantiles[16]).all() and (between <= quantiles[17]).all()  # 0.85, 0.90
    np.testing.assert_array_equal(between, np.floor(0.6 * quantiles[16] + 0.4 * quantiles[17]))
    np.testing.assert_array_equal(levels_at(quantiles[:, 3], TAUS, 0.87), between[3])


def test_quantiles_are_rounded_up_and_never_fall_with_the_level():
    table = whole_units(np.array([[0.2, 3.0], [-1.0, 2.0], [1.5, 2.1]]))

    np.testing.assert_array_equal(table, [[1.0, 3.0], [1.0, 3.0], [2.0, 3.0]])
    with pytest.raises(ValueError, match="NaN"):
        whole_units(np.array([[np.nan]]))


def test_pro_rata_cuts_every_order_by_the_same_fraction():
    item = np.repeat([0, 1, 2], [6, 3, 1])
    level = np.linspace(0.1, 0.8, 10)

    # Half of 6, 3 and 1 is 3, 1.5 and 0.5: the spare unit goes to the first of the two halves.
    np.testing.assert_array_equal(allocate("pro_rata", item, level, 3, limit=5), [3, 2, 0])
    np.testing.assert_array_equal(allocate("pro_rata", item, level, 3, limit=10), [6, 3, 1])
    # By value: prices 1, 2 and 4 make the orders worth 6, 6 and 4. A limit of 8 is half.
    weight = np.array([1.0, 2.0, 4.0])
    orders = allocate("pro_rata", item, level, 3, limit=8, weight=weight)
    np.testing.assert_array_equal(orders, [3, 2, 0])
    assert weight @ orders <= 8


def test_common_level_takes_units_in_rising_order_of_their_level():
    item = np.array([0, 0, 0, 1, 1, 1])
    level = np.array([0.1, 0.5, 0.8, 0.2, 0.3, 0.9])

    np.testing.assert_array_equal(allocate("common_level", item, level, 2, limit=3), [1, 2])
    np.testing.assert_array_equal(allocate("common_level", item, level, 2, limit=4), [2, 2])
    np.testing.assert_array_equal(allocate("common_level", item, level, 2, limit=4.9), [2, 2])
    # A tie goes to the item listed first.
    tied = np.array([0.1, 0.5, 0.8, 0.1, 0.5, 0.8])
    np.testing.assert_array_equal(allocate("common_level", item, tied, 2, limit=3), [2, 1])


def test_marginal_analysis_gives_capacity_where_the_gain_per_unit_is_highest():
    item = np.array([0, 0, 0, 1, 1, 1])
    level = np.array([0.1, 0.5, 0.8, 0.1, 0.5, 0.8])
    lost = np.array([0.3, 3.0])  # item 1 costs ten times as much to lose

    def orders(limit, weight=None):
        return allocate("marginal", item, level, 2, limit, weight, lost_cost=lost, target=0.9)

    # In units the dear item is served first: its last unit still gains more than the
    # first of the cheap one (3.0 * (1 - 0.8 / 0.9) against 0.3 * (1 - 0.1 / 0.9)).
    np.testing.assert_array_equal(orders(3), [0, 3])
    np.testing.assert_array_equal(orders(4), [1, 3])
    # With capacity counted in value the two items are equal, and the level decides.
    weight = np.array([1.0, 10.0])
    np.testing.assert_array_equal(orders(22, weight), [2, 2])
    np.testing.assert_array_equal(
        orders(22, weight), allocate("common_level", item, level, 2, 22, weight)
    )
    with pytest.raises(ValueError, match="needs lost_cost"):
        allocate("marginal", item, level, 2, limit=3)


@pytest.mark.parametrize("arm", LIMITED)
def test_bad_arguments_are_rejected(arm):
    item, level = np.array([0, 1]), np.array([0.1, 0.2])
    with pytest.raises(ValueError):
        allocate("fair", item, level, 2, limit=1)
    with pytest.raises(ValueError):
        allocate(arm, item, level, 2, limit=-1.0)
    with pytest.raises(ValueError):
        allocate(arm, item, level, 2, limit=1, weight=np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        allocate(arm, item, level[:1], 2, limit=1)
    with pytest.raises(ValueError):
        unit_levels(np.ones((2, 2)), [0.5, 0.4], 0.0, 0.5)
    with pytest.raises(ValueError):
        unit_levels(np.ones((2, 2)), [0.4, 0.5], -1.0, 0.5)
    with pytest.raises(ValueError):
        Allocation(arm, np.ones((2, 3, 2)), [0.4, 0.5], target=1.0, lost_cost=np.ones(2))
    with pytest.raises(ValueError):
        Allocation(arm, np.ones((2, 2)), [0.4, 0.5], target=0.5, lost_cost=np.ones(2))


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("value", [False, True])
def test_a_limit_that_never_binds_reproduces_the_run_without_one(arm, seed, value):
    demand, quantiles, price = random_case(seed)
    levels = levels_at(quantiles, TAUS, 0.87)
    expected = simulate(demand, levels, lead_time=2)

    result, policy = run(arm, demand, quantiles, price, limit=1e9, value=value)

    for field in dataclasses.fields(expected):
        np.testing.assert_array_equal(
            getattr(result, field.name), getattr(expected, field.name), err_msg=field.name
        )
    np.testing.assert_allclose(policy.asked, policy.used)
    weight = price if value else np.ones_like(price)
    np.testing.assert_allclose(policy.used, expected.orders @ weight)


@pytest.mark.parametrize("arm", LIMITED)
@pytest.mark.parametrize("value", [False, True])
def test_a_limit_of_zero_places_no_order(arm, value):
    demand, quantiles, price = random_case(seed=2)

    result, policy = run(arm, demand, quantiles, price, limit=0.0, value=value)

    assert result.orders.sum() == 0.0
    assert (policy.used == 0.0).all() and policy.asked[5:].min() > 0.0


@pytest.mark.parametrize("arm", LIMITED)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("value", [False, True])
def test_no_arm_orders_more_than_the_limit_and_stock_balances(arm, seed, value):
    demand, quantiles, price = random_case(seed)
    weight = price if value else np.ones_like(price)
    free, _ = run("no_limit", demand, quantiles, price)
    limit = 0.8 * float((free.orders @ weight).mean())

    r, policy = run(arm, demand, quantiles, price, limit=limit, value=value)

    used = r.orders @ weight
    assert (used <= limit + 1e-9).all()
    np.testing.assert_allclose(policy.used, used)
    assert (policy.asked > limit).mean() > 0.3  # the limit does bind
    # A day that asks for more than the limit uses it up to less than one more unit.
    binding = policy.asked > limit + 1e-9
    assert (used[binding] > limit - weight.max()).all()
    np.testing.assert_array_equal(r.orders, np.round(r.orders))  # whole units
    np.testing.assert_allclose(r.on_hand_start + r.received - r.sales, r.on_hand_end)
    np.testing.assert_allclose(r.sales + r.lost_sales, demand)
    np.testing.assert_allclose(r.received[2:], r.orders[:-2])
    # Less is sold than with no limit, and nothing is ordered beyond the level with no limit.
    assert r.sales.sum() < free.sales.sum()
    position = r.on_hand_start + r.received + np.vstack([np.zeros(12), r.orders[:-1]]) + r.orders
    assert ((r.orders == 0) | (position <= levels_at(quantiles, TAUS, 0.87))).all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_with_a_limit_in_value_marginal_analysis_is_the_common_level(seed):
    demand, quantiles, price = random_case(seed)
    free, _ = run("no_limit", demand, quantiles, price)
    limit = 0.7 * float((free.orders @ price).mean())

    common, _ = run("common_level", demand, quantiles, price, limit=limit, value=True)
    marginal, _ = run("marginal", demand, quantiles, price, limit=limit, value=True)

    np.testing.assert_array_equal(marginal.orders, common.orders)
    np.testing.assert_array_equal(marginal.on_hand_end, common.on_hand_end)
    # With a limit in units the two differ: the cheap items give way first.
    limit = 0.7 * float(free.orders.sum(axis=1).mean())
    common, _ = run("common_level", demand, quantiles, price, limit=limit)
    marginal, _ = run("marginal", demand, quantiles, price, limit=limit)
    assert not np.array_equal(marginal.orders, common.orders)
    cheap = price < np.median(price)
    assert marginal.orders[:, cheap].sum() < common.orders[:, cheap].sum()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_marginal_analysis_has_the_highest_expected_gain_of_a_day(seed):
    _, quantiles, price = random_case(seed)
    rng = np.random.default_rng(seed)
    table = quantiles[:, 0]
    target, lost = 0.87, 0.3 * price
    position = np.floor(levels_at(table, TAUS, target) * rng.uniform(0.0, 1.0, size=price.size))
    item, level = unit_levels(table, TAUS, position, target)
    limit = float(item.size // 2)

    def gain(arm):
        orders = allocate(arm, item, level, price.size, limit, None, lost, target)
        assert orders.sum() == limit
        seat = np.arange(item.size) - np.searchsorted(item, item)  # unit number within the item
        taken = seat < orders[item]
        return float((lost[item] * (1.0 - level / target))[taken].sum())

    assert gain("marginal") >= gain("common_level") - 1e-9
    assert gain("marginal") >= gain("pro_rata") - 1e-9
    assert gain("marginal") > min(gain("common_level"), gain("pro_rata"))


@pytest.mark.parametrize("arm", LIMITED)
def test_an_order_does_not_depend_on_demand_of_its_day_or_later(arm):
    demand, quantiles, price = random_case(seed=3)
    free, _ = run("no_limit", demand, quantiles, price)
    limit = 0.9 * float(free.orders.sum(axis=1).mean())
    base, _ = run(arm, demand, quantiles, price, limit=limit)

    for day in (0, 11, 39):
        changed = demand.copy()
        changed[day:] += 30.0
        again, _ = run(arm, changed, quantiles, price, limit=limit)
        np.testing.assert_array_equal(again.orders[: day + 1], base.orders[: day + 1])


def test_the_limit_can_differ_by_day_and_days_without_a_decision_are_not_logged():
    demand, quantiles, price = random_case(seed=4)
    limit = np.where(np.arange(40) % 2 == 0, 5.0, 1e9)
    policy = Allocation("common_level", quantiles, TAUS, 0.87, limit=limit)
    start = levels_at(quantiles[:, 0], TAUS, 0.87)

    r = simulate_policy(demand, policy, lead_time=1, review_period=1, initial_on_hand=start)
    assert (r.orders.sum(axis=1)[::2] <= 5.0).all() and r.orders.sum(axis=1)[1::2].max() > 5.0

    weekly = Allocation("pro_rata", quantiles, TAUS, 0.87, limit=5.0)
    simulate_policy(demand, weekly, lead_time=1, review_period=7, initial_on_hand=start)
    assert np.isfinite(weekly.used[::7]).all()
    assert np.isnan(np.delete(weekly.used, np.s_[::7])).all()
