import numpy as np
import pytest

from invopt.policy.base_stock import oracle_order_up_to
from invopt.simulate import simulate

SCENARIOS = [(0, 1), (1, 1), (2, 1), (3, 1), (0, 7), (2, 3), (5, 7)]  # (lead_time, review_period)


def random_case(seed: int, n_days: int = 60, n_items: int = 8):
    rng = np.random.default_rng(seed)
    demand = rng.poisson(rng.uniform(0.2, 6.0, size=n_items), size=(n_days, n_items)).astype(float)
    levels = rng.integers(0, 25, size=(n_days, n_items)).astype(float)
    return demand, levels


@pytest.mark.parametrize("lead_time,review_period", SCENARIOS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_inventory_balance_holds_every_day(lead_time, review_period, seed):
    demand, levels = random_case(seed)
    r = simulate(demand, levels, lead_time, review_period)

    np.testing.assert_allclose(r.on_hand_start + r.received - r.sales, r.on_hand_end)
    np.testing.assert_allclose(r.on_hand_start[1:], r.on_hand_end[:-1])
    np.testing.assert_allclose(r.sales + r.lost_sales, demand)
    for name in ("on_hand_start", "received", "orders", "sales", "lost_sales", "on_hand_end"):
        assert (getattr(r, name) >= 0).all(), name


@pytest.mark.parametrize("lead_time,review_period", SCENARIOS)
def test_orders_arrive_exactly_lead_time_days_later(lead_time, review_period):
    demand, levels = random_case(seed=3)
    r = simulate(demand, levels, lead_time, review_period)

    n_days = demand.shape[0]
    np.testing.assert_allclose(r.received[lead_time:], r.orders[: n_days - lead_time])
    np.testing.assert_allclose(r.received[:lead_time], 0.0)


@pytest.mark.parametrize("lead_time,review_period", SCENARIOS)
def test_orders_are_only_placed_on_review_days(lead_time, review_period):
    demand, levels = random_case(seed=4)
    r = simulate(demand, levels, lead_time, review_period)

    off_days = np.arange(demand.shape[0]) % review_period != 0
    assert (r.orders[off_days] == 0).all()


@pytest.mark.parametrize("lead_time,review_period", SCENARIOS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_perfect_foresight_never_loses_a_sale(lead_time, review_period, seed):
    demand, _ = random_case(seed)
    levels = oracle_order_up_to(demand, lead_time, review_period)
    r = simulate(demand, levels, lead_time, review_period)

    assert r.lost_sales.sum() == 0.0


def test_hand_worked_example():
    # One item, lead time 1, daily review, order up to 5, start with 5 on hand.
    demand = np.array([[3.0], [4.0], [1.0], [6.0]])
    levels = np.full_like(demand, 5.0)
    r = simulate(demand, levels, lead_time=1, review_period=1)

    # Day 0: position 5, order 0, sell 3, end 2.
    # Day 1: position 2, order 3, sell 2 of 4 (lose 2), end 0.
    # Day 2: receive 3, position 3, order 2, sell 1, end 2.
    # Day 3: receive 2, position 4, order 1, sell 4 of 6 (lose 2), end 0.
    np.testing.assert_allclose(r.orders.ravel(), [0, 3, 2, 1])
    np.testing.assert_allclose(r.received.ravel(), [0, 0, 3, 2])
    np.testing.assert_allclose(r.sales.ravel(), [3, 2, 1, 4])
    np.testing.assert_allclose(r.lost_sales.ravel(), [0, 2, 0, 2])
    np.testing.assert_allclose(r.on_hand_end.ravel(), [2, 0, 2, 0])


def test_zero_levels_and_no_stock_lose_everything():
    demand, _ = random_case(seed=5)
    r = simulate(demand, np.zeros_like(demand), lead_time=2, initial_on_hand=0.0)

    np.testing.assert_allclose(r.lost_sales, demand)
    assert r.orders.sum() == 0.0


def test_higher_levels_never_reduce_fill_rate():
    demand, levels = random_case(seed=6)
    low = simulate(demand, levels, lead_time=2)
    high = simulate(demand, levels + 5.0, lead_time=2)

    assert high.sales.sum() >= low.sales.sum()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lead_time": -1},
        {"lead_time": 1.5},
        {"lead_time": 1, "review_period": 0},
        {"lead_time": 1, "initial_on_hand": -1.0},
    ],
)
def test_bad_arguments_are_rejected(kwargs):
    demand, levels = random_case(seed=7)
    with pytest.raises(ValueError):
        simulate(demand, levels, **kwargs)


def test_bad_arrays_are_rejected():
    demand, levels = random_case(seed=8)
    with pytest.raises(ValueError):
        simulate(demand, levels[:-1], lead_time=1)
    with pytest.raises(ValueError):
        simulate(-demand - 1.0, levels, lead_time=1)
    with pytest.raises(ValueError):
        simulate(demand[:, 0], levels[:, 0], lead_time=1)
