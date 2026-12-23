"""Forecast metrics and inventory decision metrics."""

from __future__ import annotations

import numpy as np

from invopt.simulate import SimulationResult


def pinball_loss(actual: np.ndarray, forecast: np.ndarray, tau: float) -> float:
    """Mean pinball (quantile) loss of ``forecast`` as the ``tau`` quantile of ``actual``."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    diff = actual - forecast
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def coverage(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Share of outcomes at or below the forecast quantile. Should be close to ``tau``."""
    return float(np.mean(np.asarray(actual) <= np.asarray(forecast)))


def horizon_totals(demand: np.ndarray, horizon: int) -> np.ndarray:
    """Total demand over days ``t, ..., t + horizon - 1`` for every ``t`` with a full window.

    Returns shape (days - horizon + 1, items).
    """
    demand = np.asarray(demand, dtype=float)
    cumulative = np.vstack([np.zeros((1, demand.shape[1])), np.cumsum(demand, axis=0)])
    return cumulative[horizon:] - cumulative[: demand.shape[0] - horizon + 1]


def summarize(
    result: SimulationResult,
    unit_price: np.ndarray | float,
    holding_rate_per_day: float,
    stockout_margin: float,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Aggregate one simulation run into service and cost metrics.

    Args:
        result: Output of ``invopt.simulate.simulate``.
        unit_price: Price per item, shape (items,), (days, items) or a scalar.
        holding_rate_per_day: Holding cost per unit per day as a fraction of price.
        stockout_margin: Cost of one lost unit as a fraction of price.
        mask: Which (day, item) cells to count, anything that broadcasts to (days, items).
            Default: all of them. With no cell selected every metric is NaN.
    """
    shape = result.demand.shape
    price = np.broadcast_to(np.asarray(unit_price, dtype=float), shape)
    keep = (
        np.ones(shape, dtype=bool)
        if mask is None
        else np.broadcast_to(np.asarray(mask, dtype=bool), shape)
    )
    n_cells = int(keep.sum())
    if n_cells == 0:
        return dict.fromkeys(_SUMMARY_KEYS, float("nan"))

    total_demand = np.where(keep, result.demand, 0.0).sum()
    total_sales = np.where(keep, result.sales, 0.0).sum()
    total_on_hand = np.where(keep, result.on_hand_end, 0.0).sum()
    held_value = np.where(keep, result.on_hand_end * price, 0.0).sum()
    lost_value = np.where(keep, result.lost_sales * price, 0.0).sum()
    holding_cost = float(held_value * holding_rate_per_day)
    stockout_cost = float(lost_value * stockout_margin)

    return {
        "fill_rate": float(total_sales / total_demand) if total_demand > 0 else 1.0,
        "stockout_free_days": float(((result.lost_sales == 0) & keep).sum() / n_cells),
        "avg_on_hand": float(total_on_hand / n_cells),
        "days_of_supply": (
            float(total_on_hand / total_demand) if total_demand > 0 else float("nan")
        ),
        "holding_cost": holding_cost,
        "stockout_cost": stockout_cost,
        "total_cost": holding_cost + stockout_cost,
    }


_SUMMARY_KEYS = (
    "fill_rate",
    "stockout_free_days",
    "avg_on_hand",
    "days_of_supply",
    "holding_cost",
    "stockout_cost",
    "total_cost",
)
