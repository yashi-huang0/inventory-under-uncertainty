"""The orders of one day under a limit the items share, from the forecast of a bundle."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import constrained
from invopt.forecast import History
from invopt.policy.allocate import ARMS, Allocation, levels_at, whole_units
from invopt.serving.bundle import (
    Bundle,
    ServingError,
    check_bundle,
    config_hash,
    date_of,
    forecast_days,
    iso,
    item_ids,
    number,
    options,
    timing,
)
from invopt.simulate import StockState, simulate_policy

# The rules that share a limit; ``no_limit`` is what an item wants before the cut.
RULES = tuple(arm for arm in ARMS if arm != "no_limit")
LIMIT_UNITS = {"units": "units a day", "value": "value a day, at the price known before the day"}
STOCK_COLUMNS = ("item_id", "on_hand", "on_order")


# ---- replenishment -------------------------------------------------------------------------


def read_stock(
    path: str | Path, history: History, assume_zero: bool = False
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stock on hand and on order per item, from a CSV with ``item_id,on_hand,on_order``.

    Every item of the data needs one row. A row for an item the data does not have, and an
    item with no row, are errors; with ``assume_zero`` such a row is left out and such an
    item has no stock. Stock is in whole units, not negative.

    Returns the two arrays in the order of the items, and the counts of what was assumed.
    """
    try:
        table = pd.read_csv(path, dtype={"item_id": str})
    except (OSError, ValueError) as error:
        raise ServingError(f"The stock file {path} cannot be read: {error}") from error
    lacking = [name for name in STOCK_COLUMNS if name not in table.columns]
    if lacking:
        raise ServingError(
            f"The stock file {path} needs the columns {', '.join(STOCK_COLUMNS)}; it lacks "
            f"{', '.join(lacking)}."
        )
    names = table["item_id"].astype(str)
    twice = names[names.duplicated()]
    if len(twice):
        raise ServingError(
            f"The stock file {path} names {twice.nunique()} item(s) more than once, first "
            f"{twice.iloc[0]}."
        )
    ids = item_ids(history)
    place = {name: k for k, name in enumerate(ids)}
    unknown = [name for name in names if name not in place]
    missing = sorted(set(ids) - set(names), key=place.get)
    if (unknown or missing) and not assume_zero:
        parts = []
        if unknown:
            parts.append(f"{len(unknown)} item(s) the data does not have (first {unknown[0]})")
        if missing:
            parts.append(f"no row for {len(missing)} item(s) of the data (first {missing[0]})")
        raise ServingError(
            f"The stock file {path} has {' and '.join(parts)}. With `--assume-zero` such rows "
            "are left out and such items have no stock."
        )
    stock = np.zeros((2, len(ids)))
    for k, column in enumerate(("on_hand", "on_order")):
        values = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isfinite(values) | (values < 0) | (values != np.round(values))
        if bad.any():
            raise ServingError(
                f"{column} in the stock file {path} must be whole units, zero or more: "
                f"{int(bad.sum())} row(s) are not, first for item {names[bad].iloc[0]}."
            )
        for name, value in zip(names, values, strict=True):
            if name in place:
                stock[k, place[name]] = value
    assumed = {"rows_left_out": len(unknown), "items_assumed_zero": len(missing)}
    return stock[0], stock[1], assumed


def decision_settings(config: Mapping) -> dict:
    """What an ordering decision reads from the config: the levels, the target, the costs."""
    capacity = config.get("capacity") or {}
    lead_time, review_period, horizon = timing(config)
    holding_rate = float(config["costs"]["holding_rate_per_day"])
    stockout_margin = float(config["costs"]["stockout_margin"])
    taus = constrained.level_grid(float(capacity.get("level_step", 0.01)))
    target = capacity.get("level")
    if target is None:
        target = constrained.interval_level(holding_rate, stockout_margin, lead_time, review_period)
    if not taus[0] <= float(target) <= taus[-1]:
        raise ServingError(f"The level with no limit ({target:g}) lies outside the stored levels.")
    return {
        "lead_time": lead_time,
        "review_period": review_period,
        "horizon": horizon,
        "holding_rate": holding_rate,
        "stockout_margin": stockout_margin,
        "taus": taus,
        "target": float(target),
        "warmup_days": int((config.get("backtest") or {}).get("warmup_days", 0)),
    }


class _LastState:
    """A policy that keeps the stock it was shown at its latest call."""

    def __init__(self, policy: Allocation) -> None:
        self.policy = policy
        self.state: StockState | None = None

    def __call__(self, state: StockState) -> np.ndarray:
        self.state = state
        return self.policy(state)


def replenish(
    bundle: Bundle,
    history: History,
    day: int,
    capacity: float,
    config: Mapping,
    stock: tuple[np.ndarray, np.ndarray] | None = None,
    rule: str = "marginal",
    limit_in: str = "units",
) -> tuple[pd.DataFrame, dict]:
    """The orders of ``day`` for all items under a limit they share.

    Each item wants every unit up to the level ``ratio / (ratio + protection interval)``
    of its forecast, read on 99 quantile levels; ``rule`` of ``invopt.policy.allocate``
    cuts what is wanted back to ``capacity``. The price a rule uses is the latest on
    record before the day.

    Args:
        bundle: The model. No model is fitted.
        history: The data. Rows from ``day`` on are not read.
        day: Row of the day the orders are placed on, from the cutoff of the bundle to
            one past the last row.
        capacity: The limit of the day, in units or in value as ``limit_in`` says.
        config: The config: costs, lead time and review period, ``capacity.level``.
        stock: Units on hand and on order per item. None takes the stock of a simulated
            replay: the days before ``day`` (``serving.window_days`` of them, not before
            the cutoff) are replayed with the same forecasts, rule and limit and with
            recorded sales as demand, from the order-up-to level of the first day.
        rule: One of ``RULES``.
        limit_in: ``"units"`` or ``"value"``.

    Returns:
        One row per item (item_id, on_hand, on_order, wanted_units, order_units) and a
        summary of the decision.
    """
    if rule not in RULES:
        raise ServingError(f"rule must be one of {list(RULES)}.")
    if limit_in not in constrained.LIMITS:
        raise ServingError(f"The limit counts one of {list(constrained.LIMITS)}.")
    if not np.isfinite(capacity) or capacity < 0:
        raise ServingError("The capacity must be zero or more.")
    if history.prices is None:
        raise ServingError("Orders under a limit need the prices of the items.")
    setup = decision_settings(config)
    cutoff = check_bundle(bundle, history, setup["horizon"])
    day = int(day)
    taus, target, margin = setup["taus"], setup["target"], setup["stockout_margin"]
    n_items = history.demand.shape[1]
    start = day
    if stock is None:
        review = setup["review_period"]
        back = min(int(options(config)["window_days"]), day - cutoff)
        start = day - max(back, 0) // review * review  # so that `day` is a day of review
    quantiles, _ = forecast_days(bundle, history, cutoff, start, day + 1, taus)
    table = whole_units(quantiles)
    price = constrained.known_price(history.prices, day)
    weight = constrained.capacity_weight(limit_in, price)
    if stock is None:
        before = constrained.known_price(history.prices, start)
        replayed = _LastState(
            Allocation(
                rule,
                table,
                taus,
                target,
                limit=capacity,
                weight=constrained.capacity_weight(limit_in, before),
                lost_cost=margin * before,
                prepared=True,
            )
        )
        # The days before `day` as recorded, and `day` itself with nothing sold yet.
        demand = np.vstack([history.demand[start:day], np.zeros((1, n_items))])
        simulate_policy(
            demand,
            replayed,
            setup["lead_time"],
            setup["review_period"],
            initial_on_hand=levels_at(table[:, 0], taus, target),
        )
        on_hand, on_order = replayed.state.on_hand, replayed.state.in_transit
    else:
        on_hand, on_order = (np.asarray(values, dtype=float) for values in stock)
        if on_hand.shape != (n_items,) or on_order.shape != (n_items,):
            raise ServingError("stock needs one number on hand and one on order per item.")
    state = StockState(0, on_hand, on_order, on_order[None])
    today = table[:, -1:]
    wanted = Allocation("no_limit", today, taus, target, prepared=True)(state)
    orders = Allocation(
        rule,
        today,
        taus,
        target,
        limit=capacity,
        weight=weight,
        lost_cost=margin * price,
        prepared=True,
    )(state)
    lines = pd.DataFrame(
        {
            "item_id": item_ids(history),
            "on_hand": on_hand.astype(np.int64),
            "on_order": on_order.astype(np.int64),
            "wanted_units": wanted.astype(np.int64),
            "order_units": orders.astype(np.int64),
        }
    )
    summary = {
        **bundle.describe(),
        "config_matches_bundle": config_hash(config, bundle.model)
        == bundle.manifest["config_hash"],
        "date": iso(date_of(history, day)),
        "limit": {
            "per_day": number(capacity),
            "counted_in": limit_in,
            "unit": LIMIT_UNITS[limit_in],
        },
        "rule": rule,
        "level_with_no_limit": number(target),
        "stock_from": "file" if stock is not None else "replay",
        "replayed_days": int(day - start),
        "items": int(n_items),
        "totals": {
            "wanted_units": int(wanted.sum()),
            "order_units": int(orders.sum()),
            "wanted_of_limit": number(weight @ wanted),
            "ordered_of_limit": number(weight @ orders),
        },
        "items_cut": int((orders < wanted).sum()),
    }
    return lines, summary
