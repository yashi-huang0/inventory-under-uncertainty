"""An order-up-to policy in a closed loop: its forecast is made on the day.

In the backtest the forecasts of a whole period are computed first and the simulator
replays them. The forecast for day ``t`` has then read the true demand of every earlier
day, also of days on which the policy's own stock ran out. Here the order is turned
around. On each review day the policy builds the record as it stands, asks the
forecaster for that one day, and orders up to the quantile. What the record holds for
the days already simulated is a setting:

* ``"demand"``: the demand itself. This reproduces the backtest. It is a benchmark of
  information, not a bound on cost.
* ``"sales"``: what the policy sold. Demand above its stock is not on record.
* ``"sales_flag"``: the sales, and which days ended with an empty shelf.

Rows before the period are the data as recorded, in every setting.
"""

from __future__ import annotations

import numpy as np

from invopt.forecast.base import Forecaster, History, checked_forecast
from invopt.policy.base_stock import levels_from_quantiles, protection_interval
from invopt.simulate import SimulationResult, StockState, simulate_policy

SHOWN = ("demand", "sales", "sales_flag")


class ForecastOnTheDay:
    """Orders each item up to a quantile of a forecast made from the record so far.

    Args:
        forecaster: A forecaster of ``invopt.forecast``. It is called once per review day
            with a history that ends at that day.
        history: The data to the end of the period, as the backtest gives it. Demand rows
            from ``test_start`` on are read only when ``shown`` is ``"demand"``, and then
            only for days already simulated.
        test_start: Row of the first day of the period.
        horizon: Days of demand the quantile covers.
        tau: The quantile level, which is the service level asked for.
        shown: What the record holds for the days already simulated, one of ``SHOWN``.

    Attributes:
        quantiles: The quantile behind each order, shape (period days, items). NaN on days
            without an order decision.
    """

    def __init__(
        self,
        forecaster: Forecaster,
        history: History,
        test_start: int,
        horizon: int,
        tau: float,
        shown: str = "sales",
    ) -> None:
        if shown not in SHOWN:
            raise ValueError(f"shown must be one of {SHOWN}.")
        if not horizon <= test_start < history.n_days:
            raise ValueError("test_start must lie in the history, `horizon` days from its start.")
        if not 0.0 < tau < 1.0:
            raise ValueError("tau must lie strictly between 0 and 1.")
        self.forecaster = forecaster
        self.history = history
        self.test_start = int(test_start)
        self.horizon = int(horizon)
        self.tau = float(tau)
        self.shown = shown
        n_days = history.n_days - self.test_start
        self.quantiles = np.full((n_days, history.demand.shape[1]), np.nan)
        # The record: rows of the period are written as their days are simulated.
        self._seen = np.array(history.demand, dtype=float)
        self._seen[self.test_start :] = 0.0
        self._marks = np.zeros(self._seen.shape, dtype=bool) if shown == "sales_flag" else None
        self._truth = None
        if shown == "demand":
            self._truth = np.array(history.demand[self.test_start :], dtype=float)
        self._prices = None if history.prices is None else np.array(history.prices, dtype=float)
        self._written = 0

    def _write(self, state: StockState) -> None:
        """Enter the days simulated since the last call into the record."""
        day = state.day
        if day > self._written:
            if self._truth is None and state.sales is None:
                raise ValueError("The simulator did not pass the sales of earlier days.")
            done = slice(self._written, day)
            rows = slice(self.test_start + self._written, self.test_start + day)
            self._seen[rows] = self._truth[done] if self._truth is not None else state.sales[done]
            if self._marks is not None:
                self._marks[rows] = state.sold_out[done]
            self._written = day

    def quantile(self, day: int) -> np.ndarray:
        """The forecast for ``day`` of the period from the record as it stands."""
        row = self.test_start + day
        prices = None
        if self._prices is not None:
            # The price of the day itself is not on record yet: the latest one stands in.
            actual = self._prices[row].copy()
            self._prices[row] = self._prices[row - 1]
            prices = self._prices[: row + 1]
        record = History(
            demand=self._seen[: row + 1],
            prices=prices,
            dates=self.history.dates[: row + 1],
            calendar=self.history.calendar,
            items=self.history.items,
            sold_out=None if self._marks is None else self._marks[: row + 1],
        )
        try:
            return checked_forecast(self.forecaster, record, row, self.horizon, (self.tau,))[0, 0]
        finally:
            if self._prices is not None:
                self._prices[row] = actual

    def first_level(self) -> np.ndarray:
        """The order-up-to level of the first day, which depends on no simulated day."""
        self.quantiles[0] = self.quantile(0)
        return levels_from_quantiles(self.quantiles[0])

    def __call__(self, state: StockState) -> np.ndarray:
        day = state.day
        self._write(state)
        if day > 0 or not np.isfinite(self.quantiles[0]).all():
            self.quantiles[day] = self.quantile(day)
        return np.maximum(levels_from_quantiles(self.quantiles[day]) - state.position, 0.0)


def closed_loop(
    history: History,
    test_start: int,
    forecaster: Forecaster,
    tau: float,
    *,
    lead_time: int,
    review_period: int = 1,
    shown: str = "sales",
) -> tuple[SimulationResult, np.ndarray]:
    """Simulate the days from ``test_start`` on with every forecast made on its day.

    Stock starts at the order-up-to level of the first day with nothing on order, as in
    the backtest. With ``shown="demand"`` the run is the backtest's for the same
    forecaster and level.

    Returns the run and the quantile behind each order, shape (period days, items).
    """
    horizon = protection_interval(lead_time, review_period)
    policy = ForecastOnTheDay(forecaster, history, test_start, horizon, tau, shown)
    demand = np.asarray(history.demand, dtype=float)[test_start:]
    result = simulate_policy(
        demand, policy, lead_time, review_period, initial_on_hand=policy.first_level()
    )
    return result, policy.quantiles
