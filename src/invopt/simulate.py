"""Periodic-review inventory simulator with lost sales.

All arrays have shape (days, items) and every item is simulated independently.

Order of events on day ``t``:

1. Orders placed on day ``t - lead_time`` arrive.
2. If ``t`` is a review day, order up to ``order_up_to[t]``. The order is
   ``max(order_up_to[t] - inventory position, 0)``, where inventory position is
   stock on hand plus orders still in transit.
3. Demand arrives. Sales are ``min(on hand, demand)`` and the rest is lost.
4. Whatever is left is carried to the next day.

An order placed on day ``t`` is first available for the demand of day
``t + lead_time``, and the next chance to order is ``review_period`` days later.
An order-up-to level therefore has to cover ``lead_time + review_period`` days
of demand, starting with day ``t``.

:func:`simulate` takes every order-up-to level up front, so each item is on its own.
:func:`simulate_policy` asks a policy for the orders of each review day instead and shows
it the stock of all items on that day. That is what a limit shared by the items needs.
The order of events is the same, and a policy that orders up to given levels gives the
same run in both.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationResult:
    """Daily trajectories from one simulation run. Every array has shape (days, items)."""

    demand: np.ndarray
    on_hand_start: np.ndarray  # stock at the start of the day, before receipts
    received: np.ndarray  # units arriving that day
    orders: np.ndarray  # units ordered that day
    sales: np.ndarray
    lost_sales: np.ndarray
    on_hand_end: np.ndarray  # stock at the end of the day, after demand


def simulate(
    demand: np.ndarray,
    order_up_to: np.ndarray,
    lead_time: int,
    review_period: int = 1,
    initial_on_hand: np.ndarray | float | None = None,
) -> SimulationResult:
    """Replay ``demand`` against an order-up-to policy.

    Args:
        demand: Realized demand, shape (days, items), non-negative.
        order_up_to: Target inventory position for each day and item, same shape.
            Only the rows on review days are used.
        lead_time: Days between placing and receiving an order. Zero means same-day arrival.
        review_period: Days between ordering decisions. Day 0 is a review day.
        initial_on_hand: Starting stock per item. Defaults to ``order_up_to[0]``.
    """
    demand = np.asarray(demand, dtype=float)
    order_up_to = np.asarray(order_up_to, dtype=float)
    if demand.ndim != 2:
        raise ValueError("demand must have shape (days, items).")
    if order_up_to.shape != demand.shape:
        raise ValueError("order_up_to must have the same shape as demand.")
    if np.isnan(demand).any() or np.isnan(order_up_to).any():
        raise ValueError("demand and order_up_to must not contain NaN.")
    if (demand < 0).any() or (order_up_to < 0).any():
        raise ValueError("demand and order_up_to must be non-negative.")
    if lead_time < 0 or int(lead_time) != lead_time:
        raise ValueError("lead_time must be a non-negative integer.")
    if review_period < 1 or int(review_period) != review_period:
        raise ValueError("review_period must be a positive integer.")
    lead_time, review_period = int(lead_time), int(review_period)

    n_days, n_items = demand.shape
    if initial_on_hand is None:
        on_hand = order_up_to[0].copy()
    else:
        on_hand = np.broadcast_to(np.asarray(initial_on_hand, dtype=float), (n_items,)).copy()
        if (on_hand < 0).any():
            raise ValueError("initial_on_hand must be non-negative.")

    arrivals = np.zeros((n_days + lead_time, n_items))  # units scheduled to arrive each day
    in_transit = np.zeros(n_items)

    on_hand_start = np.zeros_like(demand)
    received = np.zeros_like(demand)
    orders = np.zeros_like(demand)
    sales = np.zeros_like(demand)
    lost_sales = np.zeros_like(demand)
    on_hand_end = np.zeros_like(demand)

    for t in range(n_days):
        on_hand_start[t] = on_hand

        received[t] = arrivals[t]
        on_hand = on_hand + arrivals[t]
        in_transit = in_transit - arrivals[t]

        if t % review_period == 0:
            order = np.maximum(order_up_to[t] - (on_hand + in_transit), 0.0)
            orders[t] = order
            if lead_time == 0:
                received[t] += order
                on_hand = on_hand + order
            else:
                arrivals[t + lead_time] += order
                in_transit = in_transit + order

        sales[t] = np.minimum(on_hand, demand[t])
        lost_sales[t] = demand[t] - sales[t]
        on_hand = on_hand - sales[t]
        on_hand_end[t] = on_hand

    return SimulationResult(
        demand=demand,
        on_hand_start=on_hand_start,
        received=received,
        orders=orders,
        sales=sales,
        lost_sales=lost_sales,
        on_hand_end=on_hand_end,
    )


@dataclass(frozen=True)
class StockState:
    """What an ordering policy is shown on a review day: after receipts, before the order.

    Attributes:
        day: The day, counted from the start of the simulated period.
        on_hand: Stock per item, the receipts of the day included. Shape (items,).
        in_transit: Units ordered earlier that have not arrived yet. Shape (items,).
        due: The same units by day of arrival, shape (lead_time, items): row ``k`` arrives
            on day ``day + k + 1``. An order placed now goes to the last row.
        sales: Units sold on each earlier day of the period, shape (day, items).
        sold_out: Whether each of those days ended with no stock, same shape. On such a
            day the sales are a lower bound of the demand.

    Nothing here depends on the demand of ``day`` or of a later day. The last two are what
    a store's own records hold; a policy that forecasts from them
    (``invopt.policy.closed_loop``) sees no demand that its stock did not serve.
    """

    day: int
    on_hand: np.ndarray
    in_transit: np.ndarray
    due: np.ndarray
    sales: np.ndarray | None = None
    sold_out: np.ndarray | None = None

    @property
    def position(self) -> np.ndarray:
        """Inventory position: stock on hand plus units in transit."""
        return self.on_hand + self.in_transit


Policy = Callable[[StockState], np.ndarray]


def order_up_to_policy(order_up_to: np.ndarray) -> Policy:
    """The policy of :func:`simulate`: each item orders up to its level of the day.

    ``order_up_to`` has shape (days, items). No item looks at another.
    """
    levels = np.asarray(order_up_to, dtype=float)

    def policy(state: StockState) -> np.ndarray:
        return np.maximum(levels[state.day] - state.position, 0.0)

    return policy


def simulate_policy(
    demand: np.ndarray,
    policy: Policy,
    lead_time: int,
    review_period: int = 1,
    initial_on_hand: np.ndarray | float = 0.0,
) -> SimulationResult:
    """Replay ``demand`` against a policy that sets the orders of all items day by day.

    Args:
        demand: Realized demand, shape (days, items), non-negative.
        policy: Called on every review day with a :class:`StockState`. Returns the units
            to order per item, shape (items,), not negative. It is never shown ``demand``.
        lead_time: Days between placing and receiving an order. Zero means same-day arrival.
        review_period: Days between ordering decisions. Day 0 is a review day.
        initial_on_hand: Starting stock per item.
    """
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2:
        raise ValueError("demand must have shape (days, items).")
    if np.isnan(demand).any() or (demand < 0).any():
        raise ValueError("demand must be non-negative and must not contain NaN.")
    if lead_time < 0 or int(lead_time) != lead_time:
        raise ValueError("lead_time must be a non-negative integer.")
    if review_period < 1 or int(review_period) != review_period:
        raise ValueError("review_period must be a positive integer.")
    lead_time, review_period = int(lead_time), int(review_period)

    n_days, n_items = demand.shape
    on_hand = np.broadcast_to(np.asarray(initial_on_hand, dtype=float), (n_items,)).copy()
    if not np.isfinite(on_hand).all() or (on_hand < 0).any():
        raise ValueError("initial_on_hand must be non-negative.")

    arrivals = np.zeros((n_days + lead_time, n_items))  # units scheduled to arrive each day
    in_transit = np.zeros(n_items)

    on_hand_start = np.zeros_like(demand)
    received = np.zeros_like(demand)
    orders = np.zeros_like(demand)
    sales = np.zeros_like(demand)
    lost_sales = np.zeros_like(demand)
    on_hand_end = np.zeros_like(demand)
    sold_out = np.zeros(demand.shape, dtype=bool)

    def earlier(values: np.ndarray, day: int) -> np.ndarray:
        rows = values[:day]
        rows.flags.writeable = False
        return rows

    for t in range(n_days):
        on_hand_start[t] = on_hand

        received[t] = arrivals[t]
        on_hand = on_hand + arrivals[t]
        in_transit = in_transit - arrivals[t]

        if t % review_period == 0:
            state = StockState(
                t,
                on_hand.copy(),
                in_transit.copy(),
                arrivals[t + 1 : t + lead_time + 1].copy(),
                earlier(sales, t),
                earlier(sold_out, t),
            )
            order = np.asarray(policy(state), dtype=float)
            if order.shape != (n_items,):
                raise ValueError(f"The policy returned shape {order.shape}, not ({n_items},).")
            if not np.isfinite(order).all() or (order < 0).any():
                raise ValueError("The policy returned an order that is negative or not a number.")
            orders[t] = order
            if lead_time == 0:
                received[t] += order
                on_hand = on_hand + order
            else:
                arrivals[t + lead_time] += order
                in_transit = in_transit + order

        sales[t] = np.minimum(on_hand, demand[t])
        lost_sales[t] = demand[t] - sales[t]
        on_hand = on_hand - sales[t]
        on_hand_end[t] = on_hand
        sold_out[t] = on_hand <= 0

    return SimulationResult(
        demand=demand,
        on_hand_start=on_hand_start,
        received=received,
        orders=orders,
        sales=sales,
        lost_sales=lost_sales,
        on_hand_end=on_hand_end,
    )
