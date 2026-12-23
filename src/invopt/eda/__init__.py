"""Exploratory analysis of M5. Computation only; plotting lives in the notebooks.

Modules:

* ``series_profile``: launches, zero share, demand classes, concentration, count fits, zero runs
* ``calendar_effects``: weekday, month, SNAP and event effects
* ``price``: relative price, the promotion proxy, uplift and elasticity
* ``seasonality``: autocorrelation, STL strength, trend, stationarity
* ``hierarchy``: aggregation levels and comovement across stores, states and departments
* ``crossitem``: residual correlation between items, substitutes, cannibalisation

All functions take the ``(days, series)`` tables returned by ``invopt.data.load_m5``.
"""

from invopt.eda._util import aggregate_time, group_sum, permute_active, within_across

__all__ = ["aggregate_time", "group_sum", "permute_active", "within_across"]
