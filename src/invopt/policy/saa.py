"""Ordering under a shared limit by a linear program over scenarios of demand.

The rule arms of ``invopt.policy.allocate`` look at one day. A day that asks for more than
the limit is cut, even when the day before had room to spare. The program here plans
several days at once: it sets the orders of today and of the next days so that the
expected cost over scenarios of demand is lowest and no day orders more than the limit.
Only the orders of today are placed. Tomorrow the program is solved again with the stock
of tomorrow. That is sample average approximation on a rolling horizon (Kleywegt, Shapiro
and Homem-de-Mello 2002).

The model, for items ``i``, days ``t`` of the horizon and scenarios ``k``::

    minimise   mean over k of  sum over t, i of  holding_i * stock_itk + lost_i * lost_itk
    subject to stock_itk = stock_i,t-1,k + arrivals_it - sold_itk
               0 <= sold_itk <= demand_itk,    lost_itk = demand_itk - sold_itk
               sum over i of weight_i * order_ij <= limit_j     for every order day j
               order_ij >= 0, the same in every scenario

An order of day ``j`` arrives ``lead_time`` days later, before the demand of that day,
as in ``invopt.simulate``. Lost sales need no whole-number variables: selling less than
stock and demand allow raises both parts of the cost, so the program sells all it can.

With the recorded demand as the only scenario and the whole period as the horizon, the
same program is the perfect-foresight bound (:func:`foresight_plan`): no policy that
respects the limit can cost less over those days.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from invopt.policy.scenarios import demand_paths
from invopt.simulate import StockState

_TOL = 1e-7


@dataclass(frozen=True)
class Plan:
    """The solution of one program.

    Attributes:
        orders: Units to order, shape (order days, items), not rounded.
        order_days: The day of the horizon of each row of ``orders``.
        cost: The expected cost of the plan over the counted days of the horizon.
        sold: Units sold, shape (scenarios, days, items).
        stock: Stock at the end of each day, same shape.
    """

    orders: np.ndarray
    order_days: np.ndarray
    cost: float
    sold: np.ndarray
    stock: np.ndarray


def solve_plan(
    scenarios: np.ndarray,
    on_hand: np.ndarray,
    due: np.ndarray,
    *,
    lead_time: int,
    holding_cost: np.ndarray,
    lost_cost: np.ndarray,
    limit: np.ndarray | float = np.inf,
    weight: np.ndarray | None = None,
    order_days: Sequence[int] | None = None,
    counted: np.ndarray | None = None,
    method: str = "highs",
) -> Plan:
    """Solve the program for one starting state.

    Args:
        scenarios: Demand per scenario, day of the horizon and item, shape
            (scenarios, days, items), not negative. Every scenario has the same weight.
        on_hand: Stock per item at the start of day 0, receipts of that day included.
        due: Units ordered earlier, shape (lead_time, items): row ``k`` arrives on day
            ``k + 1``, as in ``invopt.simulate.StockState``.
        lead_time: Days between placing and receiving an order.
        holding_cost: Cost of holding one unit of each item for a day.
        lost_cost: Cost of one lost unit of each item.
        limit: The most that may be ordered on a day, ``sum(weight * orders)``: one number,
            or one per order day. Default: no limit.
        weight: What one unit of each item takes of the limit. Default: one.
        order_days: The days of the horizon on which an order may be placed. Default: every
            day whose order still arrives inside the horizon.
        counted: Weight of each day of the horizon in the cost. Default: one. On a day
            with no weight the program is free to sell less than it could, once orders
            can have arrived. Its cost is then a lower bound and no longer the cost the
            simulator counts. Days before the first arrival are not affected.
        method: The solver of ``scipy.optimize.linprog``: ``"highs"``, ``"highs-ds"`` or
            ``"highs-ipm"``.

    Returns:
        The plan. Its orders respect the limit up to the tolerance of the solver.
    """
    demand = np.asarray(scenarios, dtype=float)
    if demand.ndim != 3:
        raise ValueError("scenarios must have shape (scenarios, days, items).")
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("scenarios must be non-negative numbers.")
    n_scen, n_days, n_items = demand.shape
    if lead_time < 0 or int(lead_time) != lead_time:
        raise ValueError("lead_time must be a non-negative integer.")
    lead_time = int(lead_time)
    on_hand = np.asarray(on_hand, dtype=float)
    due = np.asarray(due, dtype=float).reshape(-1, n_items)
    if on_hand.shape != (n_items,) or due.shape != (lead_time, n_items):
        raise ValueError("on_hand needs one entry per item and due shape (lead_time, items).")
    holding_cost = np.broadcast_to(np.asarray(holding_cost, dtype=float), (n_items,))
    lost_cost = np.broadcast_to(np.asarray(lost_cost, dtype=float), (n_items,))
    if (holding_cost < 0).any() or (lost_cost < 0).any():
        raise ValueError("Costs must not be negative.")
    weight = np.ones(n_items) if weight is None else np.asarray(weight, dtype=float)
    if weight.shape != (n_items,) or (weight <= 0).any():
        raise ValueError("weight must be one positive number per item.")
    last = n_days - 1 - lead_time
    if order_days is None:
        order_days = np.arange(max(last + 1, 0))
    order_days = np.asarray(order_days, dtype=int)
    if order_days.size and (order_days.min() < 0 or order_days.max() > last):
        raise ValueError("An order day lies outside the horizon or arrives after it.")
    n_orders = order_days.size
    limit = np.broadcast_to(np.asarray(limit, dtype=float), (n_orders,))
    if np.isnan(limit).any() or (limit < 0).any():
        raise ValueError("limit must not be negative.")
    counted = np.ones(n_days) if counted is None else np.asarray(counted, dtype=float)
    if counted.shape != (n_days,) or (counted < 0).any():
        raise ValueError("counted must be one non-negative weight per day.")

    # Variables: orders (order day, item), then sold and stock (scenario, day, item).
    cells = n_scen * n_days * n_items
    n_q = n_orders * n_items
    sold0, stock0 = n_q, n_q + cells
    cell = np.arange(cells).reshape(n_scen, n_days, n_items)
    item = np.broadcast_to(np.arange(n_items), (n_scen, n_days, n_items))

    # Stock balance: stock_t - stock_t-1 + sold_t - orders arriving on t = what is due on t.
    rows = [cell.ravel(), cell.ravel(), cell[:, 1:].ravel()]
    cols = [stock0 + cell.ravel(), sold0 + cell.ravel(), stock0 + cell[:, :-1].ravel()]
    vals = [np.ones(cells), np.ones(cells), -np.ones(cell[:, 1:].size)]
    for j, day in enumerate(order_days):
        arrives = cell[:, day + lead_time]
        rows.append(arrives.ravel())
        cols.append((j * n_items + item[:, 0]).ravel())
        vals.append(-np.ones(arrives.size))
    n_vars = n_q + 2 * cells
    balance = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(cells, n_vars),
    )
    arrivals = np.zeros((n_days, n_items))
    arrivals[0] = on_hand
    known = min(lead_time, n_days - 1)
    arrivals[1 : known + 1] = due[:known]
    right = np.broadcast_to(arrivals, (n_scen, n_days, n_items)).ravel()

    capped = np.flatnonzero(np.isfinite(limit))
    capacity = None
    if capped.size:
        capacity = sparse.csr_matrix(
            (
                np.tile(weight, capped.size),
                (
                    np.repeat(np.arange(capped.size), n_items),
                    (capped[:, None] * n_items + np.arange(n_items)).ravel(),
                ),
            ),
            shape=(capped.size, n_vars),
        )

    share = (counted / n_scen)[None, :, None]
    cost = np.zeros(n_vars)
    cost[sold0:stock0] = (-share * lost_cost).repeat(n_scen, axis=0).ravel()
    cost[stock0:] = (share * holding_cost).repeat(n_scen, axis=0).ravel()
    lower, upper = np.zeros(n_vars), np.full(n_vars, np.inf)
    upper[sold0:stock0] = demand.ravel()
    # Before the first order arrives nothing is decided: sales are what stock allows. They
    # are fixed, so that a day with no weight in the cost cannot hold stock back.
    early_days = min(lead_time, n_days)
    sold_early = np.zeros((n_scen, early_days, n_items))
    stock = np.zeros((n_scen, n_items))
    for day in range(early_days):
        stock = stock + arrivals[day]
        sold_early[:, day] = np.minimum(stock, demand[:, day])
        stock = stock - sold_early[:, day]
    early = sold0 + cell[:, :early_days].ravel()
    lower[early] = upper[early] = sold_early.ravel()
    result = linprog(
        cost,
        A_ub=capacity,
        b_ub=limit[capped] if capped.size else None,
        A_eq=balance,
        b_eq=right,
        bounds=np.column_stack([lower, upper]),
        method=method,
    )
    if result.status != 0:
        raise RuntimeError(f"The program was not solved: {result.message}")
    shape = (n_scen, n_days, n_items)
    all_lost = float((share * lost_cost * demand).sum())
    return Plan(
        orders=np.clip(result.x[:n_q], 0.0, None).reshape(n_orders, n_items),
        order_days=order_days,
        cost=float(result.fun) + all_lost,
        sold=result.x[sold0:stock0].reshape(shape),
        stock=result.x[stock0:].reshape(shape),
    )


def whole_orders(
    orders: np.ndarray, limit: float = np.inf, weight: np.ndarray | None = None
) -> np.ndarray:
    """Orders of one day in whole units, for orders that respect the limit.

    Each order is rounded down. What that frees of the limit goes to the orders that lost
    the largest part of a unit, one unit each, as far as the freed capacity reaches. The
    whole orders never take more of the limit than the given ones.
    """
    orders = np.asarray(orders, dtype=float)
    weight = np.ones(orders.size) if weight is None else np.asarray(weight, dtype=float)
    whole = np.floor(orders + _TOL)
    rest = orders - whole
    queue = np.argsort(-rest, kind="stable")
    queue = queue[rest[queue] > 1e-6]
    spare = min(float(weight @ orders), limit) - float(weight @ whole) + _TOL
    whole[queue[: np.searchsorted(np.cumsum(weight[queue]), spare, side="right")]] += 1.0
    return whole


class RollingProgram:
    """The program on a rolling horizon, as a policy for ``invopt.simulate.simulate_policy``.

    On each day it builds the scenarios of that day, solves the program for the days of
    the horizon and places the orders of the first day, in whole units.

    Args:
        totals: The values the running total of demand takes, shape
            (horizon, scenarios, days, items): entry ``[d, k, t]`` is value ``k``, counted
            from the smallest, of the demand of days ``t`` to ``t + d`` as forecast before
            day ``t``. See ``invopt.policy.scenarios.scenario_quantiles``.
        ranks: Which value each scenario takes at each horizon, shape
            (scenarios, horizon, items), or (7, scenarios, horizon, items) with one set per
            day of the week, used for day ``t`` at ``t % 7``. Default: the same rank at
            every horizon. See ``invopt.policy.scenarios.path_ranks``.
        lead_time: Days between placing and receiving an order.
        review_period: Days between ordering decisions, day 0 being one. A plan orders on
            those days only.
        holding_cost: Cost of holding one unit of each item for a day.
        lost_cost: Cost of one lost unit of each item.
        limit: The most that may be ordered on a day, one number or one per day of the
            period. A plan takes the limits of the days it covers, and the last one for
            days after the period.
        weight: What one unit of each item takes of the limit. Default: one.
        method: The solver, as in :func:`solve_plan`.

    Attributes:
        used: Per day, what the orders take of the limit.
        tight: Per day, whether the plan used the whole limit of that day.
        seconds: Per day, the time the solve took.
        asked: NaN: the program does not say what it would order with no limit.

    It reads the stock it is shown and ``totals`` of the day. It never reads demand.
    """

    def __init__(
        self,
        totals: np.ndarray,
        ranks: np.ndarray | None = None,
        *,
        lead_time: int,
        review_period: int = 1,
        holding_cost: np.ndarray,
        lost_cost: np.ndarray,
        limit: np.ndarray | float = np.inf,
        weight: np.ndarray | None = None,
        method: str = "highs",
    ) -> None:
        self.totals = np.asarray(totals)
        if self.totals.ndim != 4:
            raise ValueError("totals must have shape (horizon, scenarios, days, items).")
        horizon, n_scen, n_days, n_items = self.totals.shape
        if horizon <= lead_time:
            raise ValueError("The horizon must be longer than the lead time.")
        self.ranks = None if ranks is None else np.asarray(ranks)
        if self.ranks is not None and self.ranks.shape[-3:] != (n_scen, horizon, n_items):
            raise ValueError("ranks must have shape (..., scenarios, horizon, items).")
        self.lead_time = int(lead_time)
        self.review_period = int(review_period)
        self.holding_cost = np.broadcast_to(np.asarray(holding_cost, dtype=float), (n_items,))
        self.lost_cost = np.broadcast_to(np.asarray(lost_cost, dtype=float), (n_items,))
        self.limit = np.broadcast_to(np.asarray(limit, dtype=float), (n_days,))
        if np.isnan(self.limit).any() or (self.limit < 0).any():
            raise ValueError("limit must not be negative.")
        self.weight = np.ones(n_items) if weight is None else np.asarray(weight, dtype=float)
        self.method = method
        self.asked = np.full(n_days, np.nan)
        self.used = np.full(n_days, np.nan)
        self.tight = np.zeros(n_days, dtype=bool)
        self.seconds = np.full(n_days, np.nan)

    def scenarios(self, day: int) -> np.ndarray:
        """The scenarios of daily demand a plan made on ``day`` uses."""
        ranks = self.ranks
        if ranks is not None and ranks.ndim == 4:
            ranks = ranks[day % 7]
        return demand_paths(self.totals[:, :, day], ranks)

    def __call__(self, state: StockState) -> np.ndarray:
        day = state.day
        started = time.perf_counter()
        ahead = np.arange(self.totals.shape[0] - self.lead_time)
        ahead = ahead[(day + ahead) % self.review_period == 0]
        limits = self.limit[np.minimum(day + ahead, self.limit.size - 1)]
        plan = solve_plan(
            self.scenarios(day),
            state.on_hand,
            state.due,
            lead_time=self.lead_time,
            holding_cost=self.holding_cost,
            lost_cost=self.lost_cost,
            limit=limits,
            weight=self.weight,
            order_days=ahead,
            method=self.method,
        )
        limit = float(limits[0])
        orders = whole_orders(plan.orders[0], limit, self.weight)
        self.used[day] = float(self.weight @ orders)
        self.tight[day] = bool(self.weight @ plan.orders[0] >= limit * (1.0 - 1e-6) - 1e-6)
        self.seconds[day] = time.perf_counter() - started
        if self.used[day] > limit + 1e-6 * max(1.0, limit):
            raise RuntimeError(f"The program ordered more than the limit on day {day}.")
        return orders


def foresight_plan(
    demand: np.ndarray,
    initial_on_hand: np.ndarray,
    *,
    lead_time: int,
    holding_cost: np.ndarray,
    lost_cost: np.ndarray,
    limit: np.ndarray | float = np.inf,
    weight: np.ndarray | None = None,
    warmup_days: int = 0,
    review_period: int = 1,
    method: str = "highs",
) -> Plan:
    """The best orders for a period whose demand is known: the perfect-foresight program.

    ``demand`` has shape (days, items). Stock starts at ``initial_on_hand`` with nothing
    on order, orders are placed every ``review_period`` days from day 0 on, and the cost
    counts the days after the warm-up, as the metrics do. ``limit`` is one number or one
    per day on which an order can be placed and still arrive. The
    orders are not rounded, so ``cost`` is a lower bound for every policy that starts
    from the same stock, respects the limit and is costed at ``holding_cost`` and
    ``lost_cost``, in whole units or not. With a warm-up no longer than the lead time
    it is also the cost of its own orders in the simulator.
    """
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2:
        raise ValueError("demand must have shape (days, items).")
    n_days, n_items = demand.shape
    counted = (np.arange(n_days) >= warmup_days).astype(float)
    order_days = np.arange(0, max(n_days - lead_time, 0), review_period)
    return solve_plan(
        demand[None],
        np.broadcast_to(np.asarray(initial_on_hand, dtype=float), (n_items,)),
        np.zeros((lead_time, n_items)),
        lead_time=lead_time,
        holding_cost=holding_cost,
        lost_cost=lost_cost,
        limit=limit,
        weight=weight,
        order_days=order_days,
        counted=counted,
        method=method,
    )


class FixedOrders:
    """Orders set in advance, as a policy: row ``t`` of ``orders`` is placed on day ``t``.

    Fractions of a unit are rounded with :func:`whole_orders`, inside ``limit``. With
    ``n_days`` beyond the rows of ``orders``, nothing is ordered on the days after them.
    """

    def __init__(
        self,
        orders: np.ndarray,
        limit: np.ndarray | float = np.inf,
        weight: np.ndarray | None = None,
        n_days: int | None = None,
    ) -> None:
        self.orders = np.asarray(orders, dtype=float)
        if self.orders.ndim != 2:
            raise ValueError("orders must have shape (days, items).")
        n_items = self.orders.shape[1]
        missing = max(int(n_days or 0) - self.orders.shape[0], 0)
        self.orders = np.vstack([self.orders, np.zeros((missing, n_items))])
        n_days = self.orders.shape[0]
        self.limit = np.broadcast_to(np.asarray(limit, dtype=float), (n_days,))
        self.weight = np.ones(n_items) if weight is None else np.asarray(weight, dtype=float)
        self.asked = np.full(n_days, np.nan)
        self.used = np.full(n_days, np.nan)
        self.tight = np.zeros(n_days, dtype=bool)

    def __call__(self, state: StockState) -> np.ndarray:
        day = state.day
        limit = float(self.limit[day])
        wanted = self.orders[day]
        orders = whole_orders(wanted, limit, self.weight)
        self.used[day] = float(self.weight @ orders)
        self.tight[day] = bool(self.weight @ wanted >= limit * (1.0 - 1e-6) - 1e-6)
        return orders
