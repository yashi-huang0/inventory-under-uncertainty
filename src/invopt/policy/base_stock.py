"""Order-up-to (base-stock) policy helpers."""

from __future__ import annotations

import numpy as np


def protection_interval(lead_time: int, review_period: int) -> int:
    """Days of demand one order-up-to level must cover. See ``invopt.simulate``."""
    return int(lead_time) + int(review_period)


def critical_ratio(stockout_cost: np.ndarray | float, holding_cost: np.ndarray | float):
    """Newsvendor critical ratio: the demand quantile that balances the two costs.

    ``stockout_cost`` is the cost of one unit of unmet demand. ``holding_cost`` is the
    cost of carrying one unsold unit through the protection interval. With lost sales
    and multiple periods this is an approximation, which is why the pipeline also
    sweeps service levels directly.
    """
    stockout_cost = np.asarray(stockout_cost, dtype=float)
    holding_cost = np.asarray(holding_cost, dtype=float)
    if (stockout_cost < 0).any() or (holding_cost < 0).any():
        raise ValueError("Costs must be non-negative.")
    return stockout_cost / (stockout_cost + holding_cost)


def levels_from_quantiles(quantiles: np.ndarray) -> np.ndarray:
    """Turn forecast quantiles of protection-interval demand into whole-unit order-up-to levels."""
    return np.ceil(np.clip(np.asarray(quantiles, dtype=float), 0.0, None))


def oracle_order_up_to(demand: np.ndarray, lead_time: int, review_period: int = 1) -> np.ndarray:
    """Perfect-foresight levels: the exact demand over each protection interval.

    This is a benchmark, not a usable policy. It never loses a sale and, under a daily
    review, ends every day with no stock, so it is no useful bound on the stock a
    forecast needs.
    """
    demand = np.asarray(demand, dtype=float)
    horizon = protection_interval(lead_time, review_period)
    n_days = demand.shape[0]
    cumulative = np.vstack([np.zeros((1, demand.shape[1])), np.cumsum(demand, axis=0)])
    end = np.minimum(np.arange(n_days) + horizon, n_days)
    return cumulative[end] - cumulative[:n_days]
