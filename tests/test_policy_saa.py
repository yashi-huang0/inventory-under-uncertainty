"""The program over scenarios: cases solved by hand, the simulator, limits and leakage."""

import numpy as np
import pytest

from invopt.policy.allocate import ARMS, Allocation, levels_at
from invopt.policy.saa import (
    FixedOrders,
    RollingProgram,
    foresight_plan,
    solve_plan,
    whole_orders,
)
from invopt.policy.scenarios import path_ranks, scenario_quantiles
from invopt.simulate import simulate_policy

NOTHING_DUE = np.zeros((0, 1))


def cost_of(result, holding, lost, first_day=0):
    """Cost of a simulated run from ``first_day`` on, at per-unit costs per item."""
    held = (result.on_hand_end[first_day:] * holding).sum()
    return float(held + (result.lost_sales[first_day:] * lost).sum())


def as_placed(orders):
    """A policy that places the rows of ``orders`` as they are, fractions included."""
    return lambda state: orders[state.day] if state.day < len(orders) else 0.0 * orders[0]


def test_known_demand_and_no_lead_time_is_met_with_no_stock():
    demand = np.array([[[3.0], [0.0], [5.0]]])

    plan = solve_plan(demand, np.zeros(1), NOTHING_DUE, lead_time=0, holding_cost=1, lost_cost=10)

    np.testing.assert_allclose(plan.orders[:, 0], [3.0, 0.0, 5.0], atol=1e-7)
    assert plan.cost == pytest.approx(0.0, abs=1e-7)


def test_a_limit_moves_an_order_to_the_day_before():
    demand = np.array([[[3.0], [0.0], [5.0]]])
    settings = {"lead_time": 0, "holding_cost": 1.0, "lost_cost": 10.0}

    plan = solve_plan(demand, np.zeros(1), NOTHING_DUE, limit=4.0, **settings)

    # Day 2 needs 5 and may order 4, so one unit is ordered on day 1 and held for a day.
    np.testing.assert_allclose(plan.orders[:, 0], [3.0, 1.0, 4.0], atol=1e-7)
    assert plan.cost == pytest.approx(1.0)


def test_a_unit_is_lost_when_holding_it_costs_more():
    demand = np.array([[[0.0], [0.0], [5.0]]])
    settings = {"lead_time": 0, "holding_cost": 6.0, "lost_cost": 10.0}

    limits = np.array([3.0, 1.0, 3.0])
    plan = solve_plan(demand, np.zeros(1), NOTHING_DUE, limit=limits, **settings)

    # Three units on the last day. A fourth, ordered the day before and held for one day,
    # costs 6 and saves 10. A fifth would be held for two days, 12, and is lost instead.
    np.testing.assert_allclose(plan.orders[:, 0], [0.0, 1.0, 3.0], atol=1e-7)
    assert plan.cost == pytest.approx(6.0 + 10.0)


@pytest.mark.parametrize(("holding", "order", "cost"), [(1.0, 10.0, 5.0), (4.0, 0.0, 15.0)])
def test_two_scenarios_are_a_newsvendor(holding, order, cost):
    # Demand on the day the order arrives is 0 or 10, each with a chance of a half.
    scenarios = np.array([[[0.0], [0.0]], [[0.0], [10.0]]])

    plan = solve_plan(
        scenarios, np.zeros(1), np.zeros((1, 1)), lead_time=1, holding_cost=holding, lost_cost=3.0
    )

    assert plan.orders[0, 0] == pytest.approx(order, abs=1e-7)
    assert plan.cost == pytest.approx(cost)


def test_one_order_covers_the_newsvendor_quantile_of_the_scenarios():
    rng = np.random.default_rng(0)
    scenarios = np.zeros((40, 3, 1))
    scenarios[:, 2, 0] = rng.poisson(6.0, size=40)
    holding, lost = 1.0, 4.0

    plan = solve_plan(
        scenarios, np.zeros(1), np.zeros((2, 1)), lead_time=2, holding_cost=holding, lost_cost=lost
    )

    def cost(stock: float) -> float:
        left = np.clip(stock - scenarios[:, 2, 0], 0, None)
        short = np.clip(scenarios[:, 2, 0] - stock, 0, None)
        return float((holding * left + lost * short).mean())

    best = min(cost(stock) for stock in range(30))
    assert plan.cost == pytest.approx(best)
    assert cost(plan.orders[0, 0]) == pytest.approx(best)


def random_case(seed=0, n_scen=3, n_days=8, n_items=5, lead_time=2):
    rng = np.random.default_rng(seed)
    return {
        "scenarios": rng.poisson(rng.uniform(0.3, 4.0, n_items), (n_scen, n_days, n_items)).astype(
            float
        ),
        "on_hand": rng.integers(0, 6, n_items).astype(float),
        "due": rng.integers(0, 4, (lead_time, n_items)).astype(float),
        "lead_time": lead_time,
        "holding_cost": rng.uniform(0.05, 0.2, n_items),
        "lost_cost": rng.uniform(1.0, 4.0, n_items),
    }


@pytest.mark.parametrize("limit", [np.inf, 6.0])
def test_the_program_sells_what_the_simulator_sells(limit):
    case = random_case()
    scenarios, lead_time = case.pop("scenarios"), case["lead_time"]

    plan = solve_plan(scenarios, limit=limit, **case)

    # The same orders in the simulator, against each scenario. The stock of day 0 and what
    # is due come in as orders placed on days put in front, with no demand.
    n_items = scenarios.shape[2]
    orders = np.zeros((lead_time + len(plan.orders), n_items))
    orders[0] = case["on_hand"]
    orders[1 : lead_time + 1] += case["due"]
    orders[lead_time:] += plan.orders
    for k, demand in enumerate(scenarios):
        padded = np.vstack([np.zeros((lead_time, n_items)), demand])
        result = simulate_policy(padded, as_placed(orders), lead_time)
        np.testing.assert_allclose(plan.sold[k], result.sales[lead_time:], atol=1e-6)
        np.testing.assert_allclose(plan.stock[k], result.on_hand_end[lead_time:], atol=1e-6)


def test_the_cost_of_a_plan_is_the_cost_the_simulator_counts():
    rng = np.random.default_rng(4)
    demand = rng.poisson(2.0, size=(12, 4)).astype(float)
    holding, lost = rng.uniform(0.05, 0.2, 4), rng.uniform(1.0, 4.0, 4)
    start = np.array([3.0, 0.0, 5.0, 1.0])

    plan = foresight_plan(
        demand, start, lead_time=2, holding_cost=holding, lost_cost=lost, limit=7.0, warmup_days=2
    )

    result = simulate_policy(demand, as_placed(plan.orders), 2, initial_on_hand=start)
    assert plan.cost == pytest.approx(cost_of(result, holding, lost, first_day=2))
    np.testing.assert_allclose(plan.sold[0], result.sales, atol=1e-6)
    np.testing.assert_allclose(plan.stock[0], result.on_hand_end, atol=1e-6)


def test_no_day_of_a_plan_orders_more_than_its_limit():
    case = random_case(seed=1)
    weight = np.array([1.0, 2.0, 0.5, 1.0, 3.0])
    limits = np.array([4.0, 0.0, 9.0, 2.5, 4.0, 1.0])

    plan = solve_plan(limit=limits, weight=weight, **case)

    assert plan.orders.shape == (6, 5)
    assert (plan.orders >= 0).all()
    assert (plan.orders @ weight <= limits + 1e-7).all()
    np.testing.assert_allclose(plan.orders[1], 0.0, atol=1e-9)


def test_a_limit_that_never_binds_changes_nothing():
    case = random_case(seed=2)

    free = solve_plan(**case)
    loose = solve_plan(limit=1e6, **case)

    assert loose.cost == pytest.approx(free.cost)
    np.testing.assert_allclose(loose.orders, free.orders, atol=1e-6)


def test_a_tighter_limit_never_lowers_the_cost():
    case = random_case(seed=3)

    costs = [solve_plan(limit=limit, **case).cost for limit in (np.inf, 8.0, 4.0, 1.0, 0.0)]

    assert all(later >= earlier - 1e-9 for earlier, later in zip(costs, costs[1:], strict=False))


def test_order_days_can_be_chosen_and_must_arrive_in_time():
    case = random_case(seed=5)

    plan = solve_plan(order_days=[0, 3], **case)

    assert plan.orders.shape == (2, 5)
    np.testing.assert_array_equal(plan.order_days, [0, 3])
    assert plan.cost >= solve_plan(**case).cost - 1e-9
    with pytest.raises(ValueError, match="outside the horizon"):
        solve_plan(order_days=[6], **case)


def test_solve_plan_rejects_bad_input():
    case = random_case()
    with pytest.raises(ValueError, match="scenarios, days, items"):
        solve_plan(**{**case, "scenarios": case["scenarios"][0]})
    with pytest.raises(ValueError, match="non-negative"):
        solve_plan(**{**case, "scenarios": -case["scenarios"]})
    with pytest.raises(ValueError, match="lead_time, items"):
        solve_plan(**{**case, "due": np.zeros((1, 5))})
    with pytest.raises(ValueError, match="limit"):
        solve_plan(limit=-1.0, **case)
    with pytest.raises(ValueError, match="weight"):
        solve_plan(weight=np.zeros(5), **case)


def test_whole_orders_round_down_and_hand_out_what_that_frees():
    orders = np.array([1.6, 2.7, 0.7])

    # Rounded down: 1 + 2 + 0. The orders add up to five units, so two more are handed
    # out, to the largest parts lost: 0.7 (item 1, listed first) and 0.7 (item 2).
    np.testing.assert_array_equal(whole_orders(orders), [1.0, 3.0, 1.0])
    np.testing.assert_array_equal(whole_orders(orders, 5.0), [1.0, 3.0, 1.0])
    np.testing.assert_array_equal(whole_orders(orders, 4.0), [1.0, 3.0, 0.0])
    np.testing.assert_array_equal(whole_orders(np.array([2.0, 3.0]), 5.0), [2.0, 3.0])


def test_whole_orders_never_take_more_than_the_given_orders_or_the_limit():
    rng = np.random.default_rng(6)
    for _ in range(50):
        orders = rng.uniform(0, 4, size=8) * (rng.random(8) < 0.7)
        weight = rng.uniform(0.5, 3.0, size=8)
        limit = float(rng.choice([1.0, 1.1, np.inf]) * (weight @ orders))

        whole = whole_orders(orders, limit, weight)

        assert (whole == np.round(whole)).all() and (whole >= 0).all()
        assert weight @ whole <= min(limit, weight @ orders) + 1e-6
        assert (whole >= np.floor(orders)).all()
        assert (whole <= np.floor(orders) + 1).all()


def rolling_case(seed=0, n_days=16, n_items=6, horizon=5, n_scen=6):
    """Demand, quantiles of running totals from its own past, and costs."""
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.5, 4.0, n_items)
    history = rng.poisson(rate, size=(80, n_items)).astype(float)
    demand = rng.poisson(rate, size=(n_days, n_items)).astype(float)
    taus = np.arange(1, 20) / 20
    totals = []
    for days in range(1, horizon + 1):
        past = np.lib.stride_tricks.sliding_window_view(history, days, axis=0).sum(axis=-1)
        quantiles = np.ceil(np.quantile(past, taus, axis=0))  # (levels, items)
        table = np.repeat(quantiles[:, None, :], n_days, axis=1)
        totals.append(scenario_quantiles(table, taus, n_scen))
    return {
        "demand": demand,
        "history": history,
        "totals": np.stack(totals),  # (horizon, scenarios, days, items)
        "taus": taus,
        "holding": rng.uniform(0.02, 0.05, n_items),
        "lost": rng.uniform(0.5, 1.5, n_items),
    }


def test_the_rolling_program_orders_whole_units_inside_the_limit():
    case = rolling_case()
    policy = RollingProgram(
        case["totals"],
        lead_time=2,
        holding_cost=case["holding"],
        lost_cost=case["lost"],
        limit=9.0,
    )

    result = simulate_policy(case["demand"], policy, lead_time=2, initial_on_hand=4.0)

    assert (result.orders == np.round(result.orders)).all()
    assert (result.orders.sum(axis=1) <= 9.0).all()
    np.testing.assert_array_equal(policy.used, result.orders.sum(axis=1))
    assert policy.tight.any() and np.isfinite(policy.seconds).all()
    # Stock balances every day.
    np.testing.assert_allclose(
        result.on_hand_start + result.received - result.sales, result.on_hand_end
    )


def test_the_rolling_program_with_no_room_orders_nothing():
    case = rolling_case()
    policy = RollingProgram(
        case["totals"], lead_time=2, holding_cost=case["holding"], lost_cost=case["lost"], limit=0.0
    )

    result = simulate_policy(case["demand"], policy, lead_time=2, initial_on_hand=4.0)

    assert not result.orders.any()


def test_a_loose_limit_gives_the_orders_of_no_limit():
    case = rolling_case(seed=1)
    settings = {"lead_time": 2, "holding_cost": case["holding"], "lost_cost": case["lost"]}

    free = simulate_policy(
        case["demand"], RollingProgram(case["totals"], **settings), 2, initial_on_hand=4.0
    )
    loose = simulate_policy(
        case["demand"],
        RollingProgram(case["totals"], limit=1e6, **settings),
        2,
        initial_on_hand=4.0,
    )

    np.testing.assert_array_equal(loose.orders, free.orders)


@pytest.mark.parametrize("with_ranks", [False, True])
def test_an_order_does_not_move_when_demand_of_its_day_or_later_changes(with_ranks):
    case = rolling_case(seed=2)
    ranks = None
    if with_ranks:
        windows = np.stack([case["history"][s : s + 5] for s in range(40, 76, 6)])
        ranks = path_ranks(windows)
    settings = {
        "ranks": ranks,
        "lead_time": 2,
        "holding_cost": case["holding"],
        "lost_cost": case["lost"],
        "limit": 10.0,
    }
    changed = case["demand"].copy()
    day = 9
    changed[day:] = np.random.default_rng(9).poisson(6.0, size=changed[day:].shape)

    first = simulate_policy(
        case["demand"], RollingProgram(case["totals"], **settings), 2, initial_on_hand=4.0
    )
    second = simulate_policy(
        changed, RollingProgram(case["totals"], **settings), 2, initial_on_hand=4.0
    )

    np.testing.assert_array_equal(first.orders[: day + 1], second.orders[: day + 1])
    assert not np.array_equal(first.orders[day + 1 :], second.orders[day + 1 :])


def test_ranks_per_day_of_the_week_are_used_by_the_day():
    case = rolling_case(seed=3)
    rng = np.random.default_rng(3)
    ranks = np.stack([path_ranks(rng.poisson(2.0, size=(6, 5, 6))) for _ in range(7)])
    policy = RollingProgram(
        case["totals"], ranks, lead_time=2, holding_cost=case["holding"], lost_cost=case["lost"]
    )
    alone = RollingProgram(
        case["totals"], ranks[3], lead_time=2, holding_cost=case["holding"], lost_cost=case["lost"]
    )

    np.testing.assert_array_equal(policy.scenarios(10), alone.scenarios(10))
    assert not np.array_equal(policy.scenarios(11), alone.scenarios(11))
    with pytest.raises(ValueError, match="ranks"):
        RollingProgram(case["totals"], ranks[:, :3], lead_time=2, holding_cost=1.0, lost_cost=1.0)


@pytest.mark.parametrize("limit", [np.inf, 12.0, 6.0])
def test_perfect_foresight_never_costs_more_than_an_arm_or_the_rolling_program(limit):
    case = rolling_case(seed=4, n_days=30)
    demand, holding, lost = case["demand"], case["holding"], case["lost"]
    n_days = demand.shape[0]
    # Quantiles of the three-day total for the arms, the same on every day.
    taus = case["taus"]
    past = np.lib.stride_tricks.sliding_window_view(case["history"], 3, axis=0).sum(axis=-1)
    table = np.repeat(np.ceil(np.quantile(past, taus, axis=0))[:, None, :], n_days, axis=1)
    target, warmup = 0.85, 2
    start = levels_at(table[:, 0], taus, target)

    bound = foresight_plan(
        demand,
        start,
        lead_time=2,
        holding_cost=holding,
        lost_cost=lost,
        limit=limit,
        warmup_days=warmup,
    )

    policies = {
        arm: Allocation(arm, table, taus, target, limit=limit, lost_cost=lost) for arm in ARMS[1:]
    }
    policies["program"] = RollingProgram(
        case["totals"], lead_time=2, holding_cost=holding, lost_cost=lost, limit=limit
    )
    policies["foresight in whole units"] = FixedOrders(bound.orders, limit, n_days=n_days)
    for name, policy in policies.items():
        result = simulate_policy(demand, policy, 2, initial_on_hand=start)
        assert bound.cost <= cost_of(result, holding, lost, warmup) + 1e-7, name
    # Rounded to whole units the plan stays inside the limit and close to its bound.
    assert (policies["foresight in whole units"].used <= limit + 1e-9).all()


def test_fixed_orders_are_placed_by_the_day():
    orders = np.array([[1.0, 2.0], [0.4, 0.4], [3.0, 0.0]])
    policy = FixedOrders(orders, limit=3.0)

    result = simulate_policy(np.ones((3, 2)), policy, lead_time=1, initial_on_hand=1.0)

    np.testing.assert_array_equal(result.orders, [[1.0, 2.0], [0.0, 0.0], [3.0, 0.0]])
    np.testing.assert_array_equal(policy.tight, [True, False, True])


def test_with_a_review_period_orders_are_planned_and_placed_on_review_days_only():
    case = rolling_case(seed=5, n_days=14, horizon=5)
    policy = RollingProgram(
        case["totals"],
        lead_time=1,
        review_period=3,
        holding_cost=case["holding"],
        lost_cost=case["lost"],
        limit=20.0,
    )

    result = simulate_policy(case["demand"], policy, 1, review_period=3, initial_on_hand=4.0)

    review = np.arange(14) % 3 == 0
    assert result.orders[review].any() and not result.orders[~review].any()
    assert (result.orders.sum(axis=1) <= 20.0).all()
    assert np.isfinite(policy.used[review]).all() and np.isnan(policy.used[~review]).all()

    bound = foresight_plan(
        case["demand"],
        np.full(6, 4.0),
        lead_time=1,
        holding_cost=case["holding"],
        lost_cost=case["lost"],
        limit=20.0,
        review_period=3,
    )
    np.testing.assert_array_equal(bound.order_days, [0, 3, 6, 9, 12])
    assert bound.cost <= cost_of(result, case["holding"], case["lost"]) + 1e-7
    daily = foresight_plan(
        case["demand"],
        np.full(6, 4.0),
        lead_time=1,
        holding_cost=case["holding"],
        lost_cost=case["lost"],
        limit=20.0,
    )
    assert daily.cost <= bound.cost + 1e-9
