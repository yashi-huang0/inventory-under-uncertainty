"""Download, load, and subset the M5 (Walmart) dataset.

The M5 files come from the Kaggle competition ``m5-forecasting-accuracy``:

* ``sales_train_evaluation.csv``: one row per item-store, one column per day (``d_1``, ``d_2``, ...)
* ``calendar.csv``: maps each ``d_*`` label to a date, a Walmart week id, events, and SNAP flags
* ``sell_prices.csv``: weekly price per store and item

``make_synthetic_m5`` writes small files in the same layout so the pipeline and
tests run without Kaggle access. The two never share a folder: synthetic files are not
written into a folder that holds other M5 files.
"""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COMPETITION = "m5-forecasting-accuracy"
SALES_FILE = "sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"
REQUIRED_FILES = (SALES_FILE, CALENDAR_FILE, PRICES_FILE)
SYNTHETIC_MARKER = ".synthetic"  # written by make_synthetic_m5 so download_m5 can tell files apart
ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass(frozen=True)
class M5Subset:
    """A store/category slice of M5 in day-by-series layout.

    Attributes:
        demand: Unit sales, shape (days, series). Index is the date, columns are series ids.
        prices: Daily sell price aligned with ``demand``. NaN where the item was not yet on sale.
            None if the subset was loaded with ``load_prices=False``.
        calendar: One row per date with event and SNAP columns.
        items: One row per series with item, department, category, store, and state.
    """

    demand: pd.DataFrame
    prices: pd.DataFrame | None
    calendar: pd.DataFrame
    items: pd.DataFrame


def download_m5(raw_dir: str | Path, force: bool = False) -> Path:
    """Download and unzip the M5 files into ``raw_dir`` using the Kaggle API.

    Requires ``pip install -e ".[data]"``, Kaggle credentials, and having accepted the
    competition rules at https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules.
    The kaggle client accepts any of: ``~/.kaggle/kaggle.json`` (legacy username and key
    file), the ``KAGGLE_API_TOKEN`` environment variable, ``~/.kaggle/access_token``, or a
    cached OAuth login from ``kaggle auth login``.

    Real files already in ``raw_dir`` are kept unless ``force`` is set. Synthetic files
    written by :func:`make_synthetic_m5` are recognised by a marker file and replaced.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    synthetic = is_synthetic(raw_dir)
    if not synthetic and not force and all((raw_dir / name).exists() for name in REQUIRED_FILES):
        return raw_dir

    _fetch_from_kaggle(raw_dir)  # writes over the files; a failed download leaves them
    _require_files(raw_dir)
    if synthetic:
        (raw_dir / SYNTHETIC_MARKER).unlink(missing_ok=True)
    return raw_dir


def is_synthetic(raw_dir: str | Path) -> bool:
    """True if ``raw_dir`` holds files written by :func:`make_synthetic_m5`."""
    return (Path(raw_dir) / SYNTHETIC_MARKER).exists()


def _fetch_from_kaggle(raw_dir: Path) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError(
            f'Could not import the kaggle package ({exc}). Run `pip install -e ".[data]"`, '
            f"or download the files by hand from https://www.kaggle.com/competitions/"
            f"{COMPETITION}/data and unzip them into {raw_dir}."
        ) from exc

    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(COMPETITION, path=str(raw_dir), quiet=False)

    archive = raw_dir / f"{COMPETITION}.zip"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw_dir)
    archive.unlink()


def load_m5(
    raw_dir: str | Path,
    store_id: str | Sequence[str] | None = "CA_1",
    cat_id: str | None = "FOODS",
    load_prices: bool = True,
) -> M5Subset:
    """Load a store/category slice of M5 into day-by-series tables.

    Args:
        raw_dir: Folder holding the three M5 CSV files.
        store_id: One store, a list of stores, or None for every store.
        cat_id: One category, or None for every category.
        load_prices: Set to False to skip the price table. ``prices`` is then None. Worth
            doing for the full dataset, where the daily price table alone is about 470 MB.
    """
    raw_dir = Path(raw_dir)
    _require_files(raw_dir)

    calendar = pd.read_csv(raw_dir / CALENDAR_FILE, parse_dates=["date"])
    sales = pd.read_csv(raw_dir / SALES_FILE)

    mask = pd.Series(True, index=sales.index)
    if store_id is not None:
        stores = [store_id] if isinstance(store_id, str) else list(store_id)
        mask &= sales["store_id"].isin(stores)
    if cat_id is not None:
        mask &= sales["cat_id"] == cat_id
    sales = sales.loc[mask].reset_index(drop=True)
    if sales.empty:
        raise ValueError(f"No series found for store_id={store_id!r}, cat_id={cat_id!r}.")

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    cal = calendar.set_index("d").loc[day_cols]
    dates = pd.DatetimeIndex(cal["date"], name="date")
    series_ids = pd.Index(sales["item_id"] + "_" + sales["store_id"], name="series_id")

    demand = pd.DataFrame(sales[day_cols].to_numpy(dtype=float).T, index=dates, columns=series_ids)
    _check_demand(demand)

    items = sales[ID_COLS].copy()
    items.index = series_ids

    prices = None
    if load_prices:
        prices_long = pd.read_csv(raw_dir / PRICES_FILE)
        prices_long["series_id"] = prices_long["item_id"] + "_" + prices_long["store_id"]
        prices_long = prices_long[prices_long["series_id"].isin(series_ids)]
        weekly = prices_long.pivot(index="wm_yr_wk", columns="series_id", values="sell_price")
        daily = weekly.reindex(index=cal["wm_yr_wk"].to_numpy(), columns=series_ids)
        prices = pd.DataFrame(daily.to_numpy(dtype=float), index=dates, columns=series_ids)

    calendar_out = cal.reset_index().set_index("date")
    return M5Subset(demand=demand, prices=prices, calendar=calendar_out, items=items)


def make_synthetic_m5(
    raw_dir: str | Path,
    n_items: int = 30,
    n_days: int = 364,
    seed: int = 0,
    store_id: str = "CA_1",
    store_ids: Sequence[str] | None = None,
    dept_ids: Sequence[str] = ("FOODS_1",),
    overwrite: bool = False,
) -> Path:
    """Write small synthetic files in the M5 layout. For tests and dry runs only.

    Demand is Poisson with a weekly pattern. Base rates are spread widely so some
    items sell daily and others only now and then, as in the real data.

    Nothing is written over files this function did not write: a folder that holds M5
    files without the marker of synthetic data is refused, whatever ``overwrite`` says.
    Synthetic files already there are replaced only with ``overwrite``.

    Args:
        raw_dir: Output folder.
        n_items: Number of items. Every store carries every item.
        n_days: Number of days, starting on the first M5 date.
        seed: Random seed.
        store_id: The single store to write when ``store_ids`` is not given.
        store_ids: Several stores, for example ``("CA_1", "TX_1")``. Stores share item base
            rates and prices but draw their own demand. Overrides ``store_id``.
        dept_ids: Departments to split the items across, in equal contiguous blocks.
        overwrite: Replace synthetic files that are already in ``raw_dir``.
    """
    rng = np.random.default_rng(seed)
    raw_dir = Path(raw_dir)
    present = [name for name in REQUIRED_FILES if (raw_dir / name).exists()]
    if present and not is_synthetic(raw_dir):
        raise FileExistsError(
            f"{raw_dir} holds M5 files that are not synthetic ({', '.join(present)}). "
            "Synthetic data is never written over them: choose another folder."
        )
    if present and not overwrite:
        raise FileExistsError(
            f"{raw_dir} already holds synthetic data. To replace it, pass overwrite=True "
            "(`invopt synthetic --overwrite`)."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    stores = [store_id] if store_ids is None else list(store_ids)
    depts = list(dept_ids)
    if not stores or not depts:
        raise ValueError("store_ids and dept_ids must not be empty.")

    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")  # M5 starts on this Saturday
    day_index = np.arange(n_days)
    week_ids = 11101 + day_index // 7
    calendar = pd.DataFrame(
        {
            "date": dates,
            "wm_yr_wk": week_ids,
            "weekday": dates.day_name(),
            "wday": day_index % 7 + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in day_index],
            "event_name_1": np.nan,
            "event_type_1": np.nan,
            "event_name_2": np.nan,
            "event_type_2": np.nan,
            "snap_CA": (dates.day <= 10).astype(int),
            "snap_TX": (dates.day <= 10).astype(int),
            "snap_WI": (dates.day <= 10).astype(int),
        }
    )

    item_depts = [depts[i * len(depts) // n_items] for i in range(n_items)]
    item_ids = []
    for i, dept in enumerate(item_depts):
        item_ids.append(f"{dept}_{item_depts[: i + 1].count(dept):03d}")
    base_rate = rng.lognormal(mean=0.5, sigma=1.0, size=n_items)
    weekly_pattern = np.array([1.3, 1.25, 0.9, 0.85, 0.85, 0.9, 1.05])  # Sat, Sun, Mon, ...
    rate = base_rate[None, :] * weekly_pattern[day_index % 7][:, None]

    sales_blocks = []
    for k, store in enumerate(stores):
        units = rng.poisson(rate * (1.0 + 0.2 * k))  # later stores are a little busier
        ids = pd.DataFrame(
            {
                "id": [f"{item}_{store}_evaluation" for item in item_ids],
                "item_id": item_ids,
                "dept_id": item_depts,
                "cat_id": [dept.rsplit("_", 1)[0] for dept in item_depts],
                "store_id": store,
                "state_id": store.split("_")[0],
            }
        )
        day_frame = pd.DataFrame(units.T, columns=calendar["d"].to_list())
        sales_blocks.append(pd.concat([ids, day_frame], axis=1))
    sales = pd.concat(sales_blocks, ignore_index=True)

    weeks = np.unique(week_ids)
    item_price = np.round(rng.uniform(1.0, 12.0, size=n_items), 2)
    prices = pd.concat(
        [
            pd.DataFrame(
                {
                    "store_id": store,
                    "item_id": np.repeat(item_ids, len(weeks)),
                    "wm_yr_wk": np.tile(weeks, n_items),
                    "sell_price": np.repeat(item_price, len(weeks)),
                }
            )
            for store in stores
        ],
        ignore_index=True,
    )

    calendar.to_csv(raw_dir / CALENDAR_FILE, index=False)
    sales.to_csv(raw_dir / SALES_FILE, index=False)
    prices.to_csv(raw_dir / PRICES_FILE, index=False)
    (raw_dir / SYNTHETIC_MARKER).write_text(
        "Written by `invopt synthetic`. These files are synthetic, not the M5 data.\n",
        encoding="utf-8",
    )
    return raw_dir


def _check_demand(demand: pd.DataFrame) -> None:
    """Refuse what the forecasters would read as something else: gaps, NaN, negative sales.

    The code downstream takes row ``t`` as day ``t`` and every cell as a count of units. A
    missing day would shift every lag, and a NaN or a negative cell is read as zero by
    some forecasters and not by others.
    """
    values = demand.to_numpy()
    if not np.isfinite(values).all():
        bad = demand.columns[~np.isfinite(values).all(axis=0)]
        raise ValueError(f"Unit sales are missing for {len(bad)} series, first {bad[0]!r}.")
    if (values < 0).any():
        bad = demand.columns[(values < 0).any(axis=0)]
        raise ValueError(f"Unit sales are negative for {len(bad)} series, first {bad[0]!r}.")
    steps = np.diff(demand.index.to_numpy()) / np.timedelta64(1, "D")
    if len(steps) and not (steps == 1).all():
        at = demand.index[1:][steps != 1][0].date()
        raise ValueError(
            f"The days are not consecutive: a step of {steps[steps != 1][0]:g} days at {at}."
        )


def _require_files(raw_dir: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {raw_dir}. Run `invopt download` for the real data, or "
            "`invopt synthetic` for a small synthetic set and add `--synthetic` to the command."
        )
