"""What the advisor's tools read: the data, the stored totals and the stored forecasts.

A :class:`Workspace` is built once per session. It loads the M5 subset of the config and
reads everything else from ``reports/`` when a tool first asks for it. It fits nothing:
a stored result that is missing, or that was made from other data or settings, is an
error the caller can act on (:class:`ToolError`), never a reason to refit.

The test period is locked here, in code. Unless ``allow_test`` is set, the workspace
serves no test-period result and shows no row of data from the test period on.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import constrained, data
from invopt.backtest import CellSums, Fold, load_cells
from invopt.eda import series_profile
from invopt.forecast.base import History
from invopt.policy.base_stock import protection_interval

# Part of the data -> stem of its files in the reports folder.
PARTS = {"validation": "validation", "test": "holdout"}


class ToolError(Exception):
    """A request that cannot be served, said in words the caller can act on."""


@dataclass
class Workspace:
    """The data and stored results behind the tools.

    Attributes:
        config: The experiment config, as ``invopt.cli.load_config`` returns it.
        subset: The M5 slice of the config.
        allow_test: Whether test-period results and rows may be served. Off by default:
            methods and levels are chosen on validation.
    """

    config: dict
    subset: data.M5Subset
    allow_test: bool = False
    _kept: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_config(cls, config: dict, allow_test: bool = False) -> Workspace:
        """Load the subset the config points to."""
        subset = data.load_m5(
            config["data"]["raw_dir"],
            store_id=config["data"]["store_id"],
            cat_id=config["data"]["cat_id"],
        )
        return cls(config, subset, allow_test)

    # ---- settings -------------------------------------------------------------------

    @property
    def n_days(self) -> int:
        return self.subset.demand.shape[0]

    @property
    def n_items(self) -> int:
        return self.subset.demand.shape[1]

    @property
    def lead_time(self) -> int:
        return int(self.config["simulation"]["lead_time"])

    @property
    def review_period(self) -> int:
        return int(self.config["simulation"]["review_period"])

    @property
    def horizon(self) -> int:
        """Days in the protection interval."""
        return protection_interval(self.lead_time, self.review_period)

    @property
    def holding_rate(self) -> float:
        return float(self.config["costs"]["holding_rate_per_day"])

    @property
    def stockout_margin(self) -> float:
        return float(self.config["costs"]["stockout_margin"])

    @property
    def cost_ratio(self) -> float:
        """Cost of a lost unit over the cost of holding a unit for a day."""
        return self.stockout_margin / self.holding_rate

    @property
    def warmup_days(self) -> int:
        return int(self.config.get("backtest", {}).get("warmup_days", 0))

    @property
    def reference(self) -> str:
        return (self.config.get("compare") or {}).get("reference", "tsb_negbin")

    @property
    def reports_dir(self) -> Path:
        return Path(self.config["output"]["reports_dir"])

    # ---- periods and the lock on the test period ---------------------------------------

    def check_part(self, part: str) -> str:
        """``part`` if it may be served, else a :class:`ToolError`."""
        if part not in PARTS:
            raise ToolError(f"part must be one of {sorted(PARTS)}, not {part!r}.")
        if part == "test" and not self.allow_test:
            raise ToolError(
                "The test period is locked. Methods and levels are chosen on validation, and "
                "test results are for a final report only. The user can unlock it (the "
                "`--final-report` flag, or the tick in the app); do not work around it."
            )
        return part

    def fold(self, part: str) -> Fold:
        """The days of a part as one fold. Does not check the lock."""
        from invopt import cli  # cli imports the agent for its commands

        if part not in self._kept.setdefault("folds", {}):
            self._kept["folds"][part] = (
                cli.backtest_folds(self.config, self.n_days, holdout=True)[0]
                if part == "test"
                else cli._validation_fold(self.config, self.n_days)
            )
        return self._kept["folds"][part]

    @property
    def visible_end(self) -> int:
        """Rows before this one may be shown: all of them, or those before the test period."""
        return self.n_days if self.allow_test else self.fold("test").test_start

    @property
    def latest_part(self) -> str:
        """The latest part that may be served."""
        return "test" if self.allow_test else "validation"

    def dates(self, part: str) -> pd.DatetimeIndex:
        fold = self.fold(part)
        return self.subset.demand.index[fold.test_start : fold.test_end]

    # ---- items ----------------------------------------------------------------------------

    def series(self, item_id: str) -> int:
        """Column of an item, named by item id (``FOODS_3_090``) or by series id."""
        if "series" not in self._kept:
            columns = list(self.subset.demand.columns)
            items = list(self.subset.items["item_id"])
            index = {name: k for k, name in enumerate(columns)}
            index.update({name: k for k, name in enumerate(items)})
            self._kept["series"] = (index, items)
        index, items = self._kept["series"]
        key = str(item_id).strip()
        if key in index:
            return index[key]
        close = difflib.get_close_matches(key, items, n=3, cutoff=0.6)
        hint = f" Closest ids: {', '.join(close)}." if close else ""
        raise ToolError(
            f"No item {key!r} in {self.config['data']['store_id']} / "
            f"{self.config['data']['cat_id']}.{hint} Use find_items to search by attribute."
        )

    def item_id(self, column: int) -> str:
        return str(self.subset.items["item_id"].iloc[column])

    @property
    def visible_demand(self) -> pd.DataFrame:
        return self.subset.demand.iloc[: self.visible_end]

    @property
    def visible_prices(self) -> pd.DataFrame:
        return self.subset.prices.iloc[: self.visible_end]

    @property
    def profile(self) -> pd.DataFrame:
        """One row per series from ``eda.series_profile.summarize_series``, on visible rows."""
        if "profile" not in self._kept:
            shown = data.M5Subset(
                self.visible_demand, self.visible_prices, self.subset.calendar, self.subset.items
            )
            table = series_profile.summarize_series(shown)
            flagged, _ = series_profile.zero_runs(self.visible_demand)
            table["flagged_share"] = flagged["flagged_share"]
            table["longest_run"] = flagged["longest_run"]
            self._kept["profile"] = table
        return self._kept["profile"]

    def patterns(self, part: str) -> np.ndarray:
        """The demand class of each item as known before ``part`` starts, as in the backtest."""
        if part not in self._kept.setdefault("patterns", {}):
            before = self.subset.demand.iloc[: self.fold(part).test_start]
            classes = series_profile.demand_classes(before)["pattern"]
            self._kept["patterns"][part] = classes.to_numpy()
        return self._kept["patterns"][part]

    # ---- stored results -----------------------------------------------------------------------

    def cells(self, part: str) -> CellSums:
        """The totals by week and item that ``invopt backtest`` kept for ``part``."""
        self.check_part(part)
        if part not in self._kept.setdefault("cells", {}):
            path = self.reports_dir / f"{PARTS[part]}_cells.npz"
            if not path.is_file():
                flag = "--holdout" if part == "test" else "--validation"
                raise ToolError(
                    f"No stored scores for the {part} part ({path.name} is missing). The user "
                    f"makes them with `invopt backtest --ml --conformal {flag}`."
                )
            cells = load_cells(path)
            if cells.shared["scored"].shape[1] != self.n_items:
                raise ToolError(
                    f"{path.name} was written for other data: it has "
                    f"{cells.shared['scored'].shape[1]} items and the data has {self.n_items}."
                )
            self._kept["cells"][part] = cells
        return self._kept["cells"][part]

    def _forecast_file(self, part: str, method: str) -> Path:
        return self.reports_dir / "forecasts" / f"{PARTS[part]}_{method}.npz"

    def stored_methods(self, part: str) -> list[str]:
        """Methods with a forecast on file for ``part`` (not checked against the data)."""
        folder = self.reports_dir / "forecasts"
        prefix = f"{PARTS[part]}_"
        names = [path.stem[len(prefix) :] for path in sorted(folder.glob(f"{prefix}*.npz"))]
        return [name for name in names if not _is_horizon_file(name)]

    def forecast(self, part: str, method: str) -> constrained.StoredForecast:
        """The stored quantiles of ``method`` over the protection interval, for ``part``.

        They were made by ``invopt constrained``. A file made from other data or settings
        is refused: nothing is fitted here.
        """
        self.check_part(part)
        if (part, method) not in self._kept.setdefault("forecasts", {}):
            path = self._forecast_file(part, method)
            have = self.stored_methods(part)
            if not path.is_file():
                raise ToolError(
                    f"No stored forecast of {method!r} for the {part} part. Forecasts are "
                    f"stored for: {', '.join(have) or 'no method'}. The user makes them with "
                    "`invopt constrained` (methods under `capacity.methods` in the config)."
                )
            kept = constrained.load_forecast(path)
            fold = self.fold(part)
            options = self.config.get("capacity") or {}
            taus = constrained.level_grid(float(options.get("level_step", 0.01)))
            key = constrained.forecast_key(
                History.from_subset(self.subset, end=fold.test_end),
                method,
                fold.test_start,
                self.horizon,
                taus,
                self.config["forecast"],
            )
            if kept.key != key:
                raise ToolError(
                    f"The stored forecast of {method!r} for the {part} part was made from other "
                    "data or settings. The user makes it anew with `invopt constrained`."
                )
            self._kept["forecasts"][part, method] = kept
        return self._kept["forecasts"][part, method]

    # ---- a limit the items share ----------------------------------------------------------------

    @property
    def shared_level(self) -> float:
        """The level every item takes with no limit, as ``invopt constrained`` sets it."""
        level = (self.config.get("capacity") or {}).get("level")
        if level is None:
            level = constrained.interval_level(
                self.holding_rate, self.stockout_margin, self.lead_time, self.review_period
            )
        return float(level)

    @property
    def limit_reference(self) -> str:
        """The method whose orders are the base of a limit, as ``invopt constrained`` has it."""
        methods = list((self.config.get("capacity") or {}).get("methods") or [self.reference])
        return self.reference if self.reference in methods else methods[0]

    def decision_price(self, part: str) -> np.ndarray:
        """The price of each item as known before ``part``: what an ordering rule may use."""
        self.check_part(part)
        if part not in self._kept.setdefault("decision_price", {}):
            prices = self.subset.prices.to_numpy(dtype=float)
            self._kept["decision_price"][part] = constrained.known_price(
                prices, self.fold(part).test_start
            )
        return self._kept["decision_price"][part]

    def limit_base(self, kind: str) -> float:
        """What the reference orders on an average validation day with no limit.

        In units or in value at the prices known before the validation part. A limit is
        ``theta`` times this number, for every method and for both parts.
        """
        if kind not in constrained.LIMITS:
            raise ToolError(f"A limit is counted in one of {list(constrained.LIMITS)}.")
        if kind not in self._kept.setdefault("limit_base", {}):
            fold = self.fold("validation")
            demand = self.subset.demand.to_numpy(dtype=float)[fold.test_start : fold.test_end]
            weight = constrained.capacity_weight(kind, self.decision_price("validation"))
            self._kept["limit_base"][kind] = constrained.capacity_base(
                demand,
                self.forecast("validation", self.limit_reference),
                weight,
                target=self.shared_level,
                lead_time=self.lead_time,
                review_period=self.review_period,
                warmup_days=self.warmup_days,
            )
        return self._kept["limit_base"][kind]


def _is_horizon_file(name: str) -> bool:
    """Whether a forecast file name ends in ``_h<days>``: a horizon of the program."""
    head, _, tail = name.rpartition("_")
    return bool(head) and tail.startswith("h") and tail[1:].isdigit()
