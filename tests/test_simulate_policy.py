import dataclasses

import numpy as np
import pytest

from invopt.simulate import StockState, order_up_to_policy, simulate, simulate_policy

SCENARIOS = [(0, 1), (1, 1), (2, 1), (3, 1), (0, 7), (2, 3), (5, 7)]  # (lead_time, review_period)


def random_case(seed: int, n_days: int = 60, n_items: int = 8, whole: bool = True):
    rng = np.random.default_rng(seed)
    demand = rng.poisson(rng.uniform(0.2, 6.0, size=n_items), size=(n_days, n_items)).astype(float)
    if whole:
        levels = rng.integers(0, 25, size=(n_days, n_items)).astype(float)
    else:
        levels = rng.uniform(0.0, 25.0, size=(n_days, n_items))
    return demand, levels


@pytest.mark.parametrize("lead_time,review_period", SCENARIOS)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("whole", [True, False])
def test_an_order_up_to_policy_reproduces_simulate_to_the_last_digit(
    lead_time, review_period, seed, whole
):
    demand, levels = random_case(seed, whole=whole)
    expected = simulate(demand, levels, lead_time, review_period)
    result = simulate_policy(
        demand, order_up_to_policy(levels), lead_time, review_period, initial_on_hand=levels[0]
    )

    for field in dataclasses.fields(expected):
        np.testing.assert_array_equal(
            getattr(result, field.name), getattr(expected, field.name), err_msg=field.name
        )


@pytest.mark.parametrize("lead_time,review_period", SCENARIOS)
def test_inventory_balance_holds_for_any_policy(lead_time, review_period):
    demand, _ = random_case(seed=3)
    rng = np.random.default_rng(4)

    def policy(state: StockState) -> np.ndarray:
        return rng.integers(0, 9, size=state.on_hand.shape).astype(float)

    r = simulate_policy(demand, policy, lead_time, review_period, initial_on_hand=5.0)

    np.testing.assert_allclose(r.on_hand_start + r.received - r.sales, r.on_hand_end)
    np.testing.assert_allclose(r.on_hand_start[1:], r.on_hand_end[:-1])
    np.testing.assert_allclose(r.sales + r.lost_sales, demand)
    n_days = demand.shape[0]
    np.testing.assert_allclose(r.received[lead_time:], r.orders[: n_days - lead_time])
    assert (r.orders[np.arange(n_days) % review_period != 0] == 0).all()
    for name in ("on_hand_start", "received", "orders", "sales", "lost_sales", "on_hand_end"):
        assert (getattr(r, name) >= 0).all(), name


def test_the_policy_is_shown_stock_after_receipts_and_what_is_due():
    # One item, lead time 2, an order of 4 on every day, no demand.
    seen = []

    def policy(state: StockState) -> np.ndarray:
        seen.append(state)
        return np.array([4.0])

    simulate_policy(np.zeros((4, 1)), policy, lead_time=2, initial_on_hand=1.0)

    assert [state.day for state in seen] == [0, 1, 2, 3]
    np.testing.assert_allclose([state.on_hand[0] for state in seen], [1, 1, 5, 9])
    np.testing.assert_allclose([state.in_transit[0] for state in seen], [0, 4, 4, 4])
    np.testing.assert_allclose([state.position[0] for state in seen], [1, 5, 9, 13])
    # Row k of `due` arrives k + 1 days later; today's order is not in it yet.
    np.testing.assert_allclose(seen[0].due.ravel(), [0, 0])
    np.testing.assert_allclose(seen[1].due.ravel(), [4, 0])
    np.testing.assert_allclose(seen[2].due.ravel(), [4, 0])
    for state in seen:
        np.testing.assert_allclose(state.due.sum(axis=0), state.in_transit)


def test_the_policy_is_shown_the_sales_and_the_empty_shelves_of_earlier_days():
    # One item, three units on hand, an order of 2 on every day that arrives the next day.
    demand = np.array([[2.0], [4.0], [1.0], [5.0]])
    seen = []

    def policy(state: StockState) -> np.ndarray:
        seen.append(state)
        return np.array([2.0])

    r = simulate_policy(demand, policy, lead_time=1, initial_on_hand=3.0)

    np.testing.assert_allclose(r.sales.ravel(), [2, 3, 1, 3])
    np.testing.assert_allclose(r.on_hand_end.ravel(), [1, 0, 1, 0])
    for state in seen:
        assert state.sales.shape == state.sold_out.shape == (state.day, 1)
        np.testing.assert_array_equal(state.sales, r.sales[: state.day])
        np.testing.assert_array_equal(state.sold_out, r.on_hand_end[: state.day] <= 0)
        # What a policy is shown is not its to change.
        with pytest.raises(ValueError):
            state.sales[...] = 0.0
    # The second day sold out, and its sales are below its demand.
    np.testing.assert_array_equal(seen[3].sold_out.ravel(), [False, True, False])
    assert seen[3].sales[1, 0] < demand[1, 0]


def test_with_no_lead_time_nothing_is_ever_due():
    shapes = []

    def policy(state: StockState) -> np.ndarray:
        shapes.append(state.due.shape)
        return np.ones(3)

    r = simulate_policy(np.full((5, 3), 2.0), policy, lead_time=0)

    assert set(shapes) == {(0, 3)}
    np.testing.assert_allclose(r.sales, 1.0)  # an order arrives on the day it is placed


@pytest.mark.parametrize("lead_time,review_period", [(2, 1), (1, 3), (0, 1)])
def test_an_order_does_not_depend_on_demand_of_its_day_or_later(lead_time, review_period):
    demand, levels = random_case(seed=5)
    policy = order_up_to_policy(levels)
    base = simulate_policy(demand, policy, lead_time, review_period, initial_on_hand=levels[0])

    for day in (0, 17, 59):
        changed = demand.copy()
        changed[day:] += 50.0
        again = simulate_policy(
            changed, policy, lead_time, review_period, initial_on_hand=levels[0]
        )
        np.testing.assert_array_equal(again.orders[: day + 1], base.orders[: day + 1])


def test_a_policy_cannot_change_the_run_through_the_state_it_is_shown():
    demand, levels = random_case(seed=6)
    honest = order_up_to_policy(levels)

    def meddling(state: StockState) -> np.ndarray:
        order = honest(state)
        state.on_hand[:] = 1e6
        state.in_transit[:] = 1e6
        state.due[:] = 1e6
        return order

    expected = simulate_policy(demand, honest, lead_time=2, initial_on_hand=levels[0])
    result = simulate_policy(demand, meddling, lead_time=2, initial_on_hand=levels[0])

    np.testing.assert_array_equal(result.on_hand_end, expected.on_hand_end)
    np.testing.assert_array_equal(result.orders, expected.orders)


@pytest.mark.parametrize(
    "order",
    [np.array([1.0, -1.0, 0.0]), np.array([1.0, np.nan, 0.0]), np.ones(2), np.ones((1, 3))],
)
def test_a_bad_order_is_rejected(order):
    with pytest.raises(ValueError, match="policy returned"):
        simulate_policy(np.ones((4, 3)), lambda state: order, lead_time=1)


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
        simulate_policy(demand, order_up_to_policy(levels), **kwargs)
    with pytest.raises(ValueError):
        simulate_policy(demand[:, 0], order_up_to_policy(levels), lead_time=1)
    with pytest.raises(ValueError):
        simulate_policy(-demand - 1.0, order_up_to_policy(levels), lead_time=1)
