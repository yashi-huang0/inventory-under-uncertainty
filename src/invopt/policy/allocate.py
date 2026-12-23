"""Ordering under a limit that the items share: the rule arms.

With no limit every item orders up to a quantile of its own demand over the protection
interval. A shared limit on what is ordered on a day (units, or their value) can make
that too much. The arms here are ways to cut the orders of one day back to the limit.
Each looks at one day only.

All of them read an item's demand through its **stored quantiles**: a table of shape
(levels, items) at rising levels ``taus``, in whole units. From the table each unit of
stock gets the **level at which it is first wanted**. The stored quantile at a level is
reached exactly at that level, and the units between two stored levels are spread evenly
between them (:func:`unit_levels`). So unit ``u`` of an item has a level close to the
chance that demand stays below ``u``, and "order up to the quantile at level ``tau``" is
"take every unit whose level is at most ``tau``".

The arms, see ``ARMS``:

* ``"no_limit"``: every unit with a level up to the target. The current policy.
* ``"pro_rata"``: those orders, all cut by the same fraction.
* ``"common_level"``: units in rising order of their level until the limit is full. That is
  one service level for all items, as high as fits.
* ``"marginal"``: units in falling order of expected gain per unit of capacity. A unit
  with level ``F`` is sold with a chance of about ``1 - F``, so stocking it gains
  ``lost_cost * (1 - F) - leftover_cost * F``. The cost of a unit left over is set by the
  target: it is the cost at which the target is the best level with no limit, so the gain
  is ``lost_cost * (1 - F / target)``. This is the rule of one multiplier on the limit
  (Hadley and Whitin 1963) in whole units.

When the limit counts value and the cost of a lost unit is a fixed share of the price, the
last two arms place the same orders. When it counts units, cheap items give way first
under ``"marginal"``.

Orders are whole units. No arm reads demand: only the stock position and the table.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from invopt.simulate import StockState

ARMS = ("no_limit", "pro_rata", "common_level", "marginal")
_TOL = 1e-9


def whole_units(quantiles: np.ndarray) -> np.ndarray:
    """Quantiles as a table in whole units that never falls from one level to the next.

    The first axis is the level. Values are rounded up, as an order-up-to level is, and
    not below zero.
    """
    table = np.ceil(np.clip(np.asarray(quantiles, dtype=float), 0.0, None))
    if not np.isfinite(table).all():
        raise ValueError("quantiles must not contain NaN or infinite values.")
    return np.maximum.accumulate(table, axis=0).astype(np.float32)


def _check_taus(taus: Sequence[float], n_levels: int) -> np.ndarray:
    levels = np.asarray(taus, dtype=float)
    if levels.ndim != 1 or levels.size != n_levels:
        raise ValueError("taus must have one level per row of the quantile table.")
    if np.any((levels <= 0) | (levels >= 1)) or np.any(np.diff(levels) <= 0):
        raise ValueError("taus must rise and lie strictly between 0 and 1.")
    return levels


def _unit_levels(
    table: np.ndarray, taus: np.ndarray, position: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n_levels, n_items = table.shape
    have = np.floor(position + _TOL)
    # No unit beyond the stored quantile at the first level at or above the target is wanted.
    top = np.minimum(np.searchsorted(taus, target - _TOL, side="left"), n_levels - 1)
    reach = table[top, np.arange(n_items)]
    count = np.clip(reach - have, 0.0, None).astype(np.int64)
    who = np.repeat(np.arange(n_items), count)
    if not who.size:
        return who, np.zeros(0)
    first = np.cumsum(count) - count
    seat = np.arange(who.size)
    unit = have[who] + 1.0 + (seat - first[who])
    column = table[:, who]
    k = (column < unit).sum(axis=0)  # the first stored level whose quantile holds the unit
    below = np.maximum(k - 1, 0)
    upper_q = column[k, seat].astype(float)
    lower_q = np.where(k > 0, column[below, seat], 0.0)
    upper_t = taus[k]
    lower_t = np.where(k > 0, taus[below], 0.0)
    level = upper_t - (upper_q - unit) / (upper_q - lower_q) * (upper_t - lower_t)
    keep = level <= target[who] + _TOL
    return who[keep], level[keep]


def unit_levels(
    quantiles: np.ndarray,
    taus: Sequence[float],
    position: np.ndarray | float,
    target: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """The units each item still wants, with the level at which each is first wanted.

    Args:
        quantiles: Stored quantiles of demand over the protection interval, shape
            (levels, items). Rounded up to whole units.
        taus: The levels of the rows, rising.
        position: Inventory position per item. Units up to it are there already.
        target: The level up to which units are wanted, one for all items or one per item.
            Above the highest stored level nothing is known: the item stops at the quantile
            stored there.

    Returns:
        ``item`` and ``level``, one entry per unit, items in order and the units of an item
        from the next one up. The stored quantile at level ``taus[k]`` gets exactly that
        level, and the units between two stored quantiles are spread evenly between the
        two levels. Below the first stored level they start from level zero.
    """
    table = whole_units(quantiles)
    if table.ndim != 2:
        raise ValueError("quantiles must have shape (levels, items).")
    levels = _check_taus(taus, table.shape[0])
    n_items = table.shape[1]
    position = np.broadcast_to(np.asarray(position, dtype=float), (n_items,))
    target = np.broadcast_to(np.asarray(target, dtype=float), (n_items,))
    if not np.isfinite(position).all() or (position < 0).any():
        raise ValueError("position must be non-negative.")
    return _unit_levels(table, levels, position, target)


def levels_at(
    quantiles: np.ndarray, taus: Sequence[float], target: np.ndarray | float
) -> np.ndarray:
    """Order-up-to levels at ``target``: the number of units with a level up to it.

    ``quantiles`` has shape (levels, items) or (levels, days, items); the result drops the
    first axis. At a stored level this is the stored quantile, rounded up. Between two
    stored levels it is the straight line between their quantiles, rounded down.
    """
    table = whole_units(quantiles)
    if table.ndim == 2:
        return levels_at(table[:, None], taus, target)[0]
    if table.ndim != 3:
        raise ValueError("quantiles must have shape (levels, items) or (levels, days, items).")
    levels = _check_taus(taus, table.shape[0])
    n_days, n_items = table.shape[1:]
    target = np.broadcast_to(np.asarray(target, dtype=float), (n_items,))
    nothing = np.zeros(n_items)
    out = np.empty((n_days, n_items))
    for day in range(n_days):
        who, _ = _unit_levels(table[:, day], levels, nothing, target)
        out[day] = np.bincount(who, minlength=n_items)
    return out


def allocate(
    arm: str,
    item: np.ndarray,
    level: np.ndarray,
    n_items: int,
    limit: float = np.inf,
    weight: np.ndarray | None = None,
    lost_cost: np.ndarray | None = None,
    target: np.ndarray | float | None = None,
) -> np.ndarray:
    """Cut the orders of one day back to a shared limit, by one of ``ARMS``.

    Args:
        arm: How the limit is shared, see the module docstring.
        item: The item of each wanted unit, from :func:`unit_levels`.
        level: The level at which each of those units is first wanted.
        n_items: Number of items.
        limit: The capacity of the day: ``sum(weight * orders) <= limit``.
        weight: Capacity one unit of each item takes. Default: one, a limit in units.
        lost_cost: ``"marginal"`` only: the cost of one lost unit of each item.
        target: ``"marginal"`` only: the level up to which units were wanted.

    Returns:
        Whole units to order per item, shape (items,). With enough capacity for every
        wanted unit all arms return the same orders. Otherwise units are taken in the order
        of the arm and the rest is cut from the first unit on that does not fit. Ties go to
        the unit with the lower level, then to the item listed first.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}.")
    if np.isnan(limit) or limit < 0:
        raise ValueError("limit must not be negative.")
    item = np.asarray(item, dtype=np.int64)
    level = np.asarray(level, dtype=float)
    if item.shape != level.shape or item.ndim != 1:
        raise ValueError("item and level must have one entry per unit.")
    weight = np.ones(n_items) if weight is None else np.asarray(weight, dtype=float)
    if weight.shape != (n_items,) or not np.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError("weight must be one positive number per item.")
    wanted = np.bincount(item, minlength=n_items).astype(float)
    need = weight[item]
    room = limit + _TOL * max(1.0, limit) if np.isfinite(limit) else np.inf
    if arm == "no_limit" or need.sum() <= room:
        return wanted

    if arm == "pro_rata":
        exact = wanted * (limit / need.sum())
        orders = np.floor(exact + _TOL)
        # What the rounding left over goes to the largest remainders, a unit each.
        rest = exact - orders
        queue = np.argsort(-rest, kind="stable")
        queue = queue[rest[queue] > _TOL]
        spare = room - float(weight @ orders)
        orders[queue[: np.searchsorted(np.cumsum(weight[queue]), spare, side="right")]] += 1.0
        return orders

    if arm == "common_level":
        order = np.argsort(level, kind="stable")
    else:
        if lost_cost is None or target is None:
            raise ValueError("The marginal arm needs lost_cost and target.")
        lost_cost = np.asarray(lost_cost, dtype=float)
        if lost_cost.shape != (n_items,) or (lost_cost <= 0).any():
            raise ValueError("lost_cost must be one positive number per item.")
        target = np.broadcast_to(np.asarray(target, dtype=float), (n_items,))
        gain = lost_cost[item] * (1.0 - level / target[item]) / need
        # Gains that differ only by rounding count as equal, so that the tie rule decides.
        scale = float(np.abs(gain).max()) or 1.0
        order = np.lexsort((level, -np.round(gain / scale, 12)))
    taken = order[: np.searchsorted(np.cumsum(need[order]), room, side="right")]
    return np.bincount(item[taken], minlength=n_items).astype(float)


class Allocation:
    """One arm as a policy for ``invopt.simulate.simulate_policy``.

    Args:
        arm: One of ``ARMS``.
        quantiles: Stored quantiles for every day of the period, shape (levels, days, items).
            Row ``t`` of the day axis is the forecast for simulated day ``t``.
        taus: The levels of the first axis, rising.
        target: The level every item orders up to with no limit, one for all or one per item.
        limit: Capacity per day, one number or one per day. Default: none.
        weight: Capacity one unit of each item takes. Default: one, a limit in units.
        lost_cost: The cost of one lost unit of each item. Needed by ``"marginal"``.
        prepared: ``quantiles`` is a table from :func:`whole_units` already and is used as
            it is. Saves a copy when many arms replay the same forecast.

    Attributes:
        asked: Per day, the capacity the orders would take with no limit, given the stock
            the arm has. NaN on days without an order decision.
        used: Per day, the capacity the orders take.
    """

    def __init__(
        self,
        arm: str,
        quantiles: np.ndarray,
        taus: Sequence[float],
        target: np.ndarray | float,
        limit: np.ndarray | float = np.inf,
        weight: np.ndarray | None = None,
        lost_cost: np.ndarray | None = None,
        prepared: bool = False,
    ) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}.")
        self.arm = arm
        self.table = np.asarray(quantiles) if prepared else whole_units(quantiles)
        if self.table.ndim != 3:
            raise ValueError("quantiles must have shape (levels, days, items).")
        self.taus = _check_taus(taus, self.table.shape[0])
        n_days, n_items = self.table.shape[1:]
        self.target = np.broadcast_to(np.asarray(target, dtype=float), (n_items,))
        if np.any((self.target <= 0) | (self.target >= 1)):
            raise ValueError("target must lie strictly between 0 and 1.")
        self.limit = np.broadcast_to(np.asarray(limit, dtype=float), (n_days,))
        if np.isnan(self.limit).any() or (self.limit < 0).any():
            raise ValueError("limit must not be negative.")
        self.weight = np.ones(n_items) if weight is None else np.asarray(weight, dtype=float)
        self.lost_cost = None if lost_cost is None else np.asarray(lost_cost, dtype=float)
        if arm == "marginal" and self.lost_cost is None:
            raise ValueError("The marginal arm needs lost_cost.")
        self.asked = np.full(n_days, np.nan)
        self.used = np.full(n_days, np.nan)

    def __call__(self, state: StockState) -> np.ndarray:
        day = state.day
        item, level = _unit_levels(self.table[:, day], self.taus, state.position, self.target)
        limit = float(self.limit[day])
        orders = allocate(
            self.arm,
            item,
            level,
            self.target.size,
            limit,
            self.weight,
            self.lost_cost,
            self.target,
        )
        self.asked[day] = float(self.weight[item].sum())
        self.used[day] = float(self.weight @ orders)
        if self.arm != "no_limit" and self.used[day] > limit + 1e-6 * max(1.0, limit):
            raise RuntimeError(f"The {self.arm} arm ordered more than the limit on day {day}.")
        return orders
