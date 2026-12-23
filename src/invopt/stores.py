"""The check on other stores: the reduced comparison of each store, side by side.

A store of the check is run with the commands of the first store and ``--store``: the same
features, the same tuned hyperparameters, costs, level rule, rules and limits, with nothing
tuned or chosen on it. This module reads what those runs kept and sets the stores next to
each other.

A difference is paired inside a store and has the interval of that store's items and
weeks. Nothing is pooled over stores: whether the differences agree is the result. The
first store is the one every choice was made on, so its rows are no check.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from invopt import constrained, frontier
from invopt.backtest import CellSums
from invopt.data import M5Subset
from invopt.eda.price import price_event_study
from invopt.forecast.base import History
from invopt.forecast.features import build_features
from invopt.policy.allocate import ARMS

PARTS = ("validation", "test")
# How a difference of one store reads: its sign, if the interval is clear of zero.
VERDICTS = ("below", "not apart", "above", "no value")


def price_check(
    subset: M5Subset, end: int, horizon: int, train_days: int = 728
) -> dict[str, float]:
    """What the price features meet on a store, from the rows before day ``end``.

    The feature table is built as a model is given it, for the ``train_days`` days before
    ``end``. Nothing here is used to change a feature: it says whether the features can
    be computed on the store and how its prices differ.

    Returns:
        ``active_days_without_price``: share of the days from an item's first sale that
        have no price. ``units_without_price``: units sold on days with no price.
        ``features_not_finite``: feature values that are NaN or infinite.
        ``price_changes_per_year``: changes of price per item and year of priced days.
        ``ratio_near_one``: share of usable rows whose ``price_ratio`` is within 1% of
        one, with its 5% and 95% quantiles (``ratio_p05``, ``ratio_p95``).
        ``price_cuts``: cuts of 5% or more with 8 weeks before and 12 after them, and
        ``sales_after_cut``: weekly sales of the median cut over weeks 0 to 3, against
        the 8 weeks before it.
    """
    if subset.prices is None:
        raise ValueError("The check needs the prices of the store.")
    demand = subset.demand.to_numpy(dtype=float)[:end]
    prices = subset.prices.to_numpy(dtype=float)[:end]
    active = np.maximum.accumulate(demand > 0, axis=0)
    priced = np.isfinite(prices) & (prices > 0)
    table = build_features(
        History.from_subset(subset, end=end), horizon, first_row=max(end - train_days, 0)
    )
    ratio = table.values[..., table.names.index("price_ratio")][table.usable]
    changed = priced[1:] & priced[:-1] & (prices[1:] != prices[:-1])
    study = price_event_study(subset.demand.iloc[:end], subset.prices.iloc[:end], "cut")
    return {
        "active_days_without_price": float((active & ~priced).sum() / max(active.sum(), 1)),
        "units_without_price": float(demand[~priced].sum()),
        "features_not_finite": float((~np.isfinite(table.values)).sum()),
        "price_changes_per_year": float(changed.sum() / max(priced.sum() / 365.25, 1e-9)),
        "ratio_near_one": float((np.abs(ratio - 1.0) <= 0.01).mean()) if ratio.size else np.nan,
        "ratio_p05": float(np.quantile(ratio, 0.05)) if ratio.size else np.nan,
        "ratio_p95": float(np.quantile(ratio, 0.95)) if ratio.size else np.nan,
        "price_cuts": float(study["n_events"].max()),
        "sales_after_cut": float(study["median"].loc[0:3].mean()),
    }


def forecast_tables(
    cells: Mapping[str, CellSums],
    labels: Mapping[str, Sequence[str]],
    methods: Sequence[str],
    reference: str,
    cost_ratio: float,
    fill_rates: Sequence[float],
    segment_level: float = 0.85,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    patterns: Sequence[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """The reduced comparison of one store, from the totals of its backtest runs.

    Args:
        cells: Totals by part, ``validation`` and, if it was run, ``test``.
        labels: The demand pattern of each item by part, as known before the part.
        methods: The methods compared, the reference among them.
        reference: The method the others are set against.
        cost_ratio: The cost of a lost unit over holding a unit for a day.
        fill_rates: The fill rates at which stock is compared.
        segment_level: Inside a pattern, stock is compared at the fill rate the reference
            reaches there at this service level.
        patterns: Patterns to report, in this order.

    Returns four tables, each with a ``part`` column and the columns of the function of
    ``invopt.frontier`` it comes from: ``pinball`` (``pinball_table``), ``matched``
    (``read_at`` at each fill rate), ``cost`` (``cost_sweep`` at the cost ratio, the level
    chosen on the validation part) and ``patterns`` (``by_segment``).
    """
    if "validation" not in cells:
        raise ValueError("The comparison needs the validation part: levels are chosen on it.")
    if reference not in methods:
        raise ValueError(f"The reference {reference!r} is not among the methods.")
    boot = (n_boot, seed, confidence)
    kept = {}
    for part in PARTS:
        if part not in cells:
            continue
        missing = [m for m in methods if m not in cells[part].methods]
        if missing:
            raise ValueError(f"The {part} run has no totals for {missing}.")
        kept[part] = dataclasses.replace(
            cells[part], methods={m: cells[part].methods[m] for m in methods}
        )
    replicates = {part: frontier.resample(part_cells, *boot) for part, part_cells in kept.items()}
    out: dict[str, list[pd.DataFrame]] = {"pinball": [], "matched": [], "cost": [], "patterns": []}
    for part, draws in replicates.items():
        out["pinball"].append(frontier.pinball_table(draws, reference).reset_index())
        out["matched"].append(
            pd.concat(
                [frontier.read_at(draws, float(t), reference).reset_index() for t in fill_rates],
                ignore_index=True,
            )
        )
        out["cost"].append(
            frontier.cost_sweep(replicates["validation"], draws, [cost_ratio], reference)
        )
        out["patterns"].append(
            frontier.by_segment(
                kept[part],
                labels[part],
                None,
                reference,
                *boot,
                order=patterns,
                at_level=segment_level,
            )
        )
        for frames in out.values():
            frames[-1].insert(0, "part", part)
    return {name: pd.concat(frames, ignore_index=True) for name, frames in out.items()}


def limit_tables(folder: str | Path) -> dict[str, pd.DataFrame] | None:
    """The runs under a shared limit that `invopt constrained` kept in ``folder``.

    Reads ``constrained_runs.csv`` and ``constrained_differences.csv`` and keeps the rules
    of ``invopt.policy.allocate.ARMS``: a planned run (the program, perfect foresight) was
    made for the first store only. None if the store was not run under a limit.
    """
    folder = Path(folder)
    files = {name: folder / f"constrained_{name}.csv" for name in ("runs", "differences")}
    if not all(file.is_file() for file in files.values()):
        return None
    runs = pd.read_csv(files["runs"])
    differences = pd.read_csv(files["differences"])
    rules = differences["arm"].isin(ARMS) & differences["against_arm"].isin(ARMS)
    return {
        "runs": runs[runs["arm"].isin(ARMS)].reset_index(drop=True),
        "differences": differences[rules].reset_index(drop=True),
    }


def collect(by_store: Mapping[str, Mapping[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """The tables of every store as one table per name, with a ``store`` column in front."""
    names = dict.fromkeys(name for tables in by_store.values() for name in tables)
    out = {}
    for name in names:
        frames = []
        for store, tables in by_store.items():
            if name in tables:
                frame = tables[name].copy()
                frame.insert(0, "store", store)
                frames.append(frame)
        out[name] = pd.concat(frames, ignore_index=True)
    return out


def verdict(value: float, lower: float, upper: float) -> str:
    """One of ``VERDICTS``: the sign of a difference whose interval is clear of zero."""
    if not all(np.isfinite(x) for x in (value, lower, upper)):
        return "no value"
    if upper < 0:
        return "below"
    return "above" if lower > 0 else "not apart"


def agreement(rows: pd.DataFrame, name: str = "value") -> dict[str, int]:
    """How many of ``rows``, one per store, fall under each of ``VERDICTS``."""
    found = [
        verdict(row[name], row[f"{name}_lower"], row[f"{name}_upper"]) for _, row in rows.iterrows()
    ]
    return {kind: found.count(kind) for kind in VERDICTS}


def _agreement_words(rows: pd.DataFrame, name: str = "value") -> str:
    counts = agreement(rows, name)
    total = len(rows)
    if total == 0 or counts["no value"] == total:
        return "no value"
    words = {"below": "below zero", "above": "above zero", "not apart": "not told apart"}
    said = [f"{words[kind]} in {counts[kind]}" for kind in words if counts[kind]]
    if counts["no value"]:
        said.append(f"no value in {counts['no value']}")
    return ", ".join(said) + f" of {total}"


def _where(frame: pd.DataFrame, **equal) -> pd.DataFrame:
    keep = np.ones(len(frame), dtype=bool)
    for name, value in equal.items():
        column = frame[name]
        if isinstance(value, float):
            keep &= np.isclose(column.to_numpy(dtype=float), value)
        else:
            keep &= (column == value).to_numpy()
    return frame[keep]


def _cell(rows: pd.DataFrame, name: str, digits: int = 1, points: bool = False) -> str:
    """The difference of the one row of ``rows`` with its interval, or a dash.

    In percent, or with ``points`` in percentage points.
    """
    if len(rows) != 1:
        return "-"
    text = frontier._percent(rows.iloc[0], name, digits)
    return (text.replace("%", "", 1) if points else text) or "-"


def _by_limit_words(
    frame: pd.DataFrame, stores: Sequence[str], thetas: Sequence[float], direction: str
) -> str:
    """At which limits a difference has the sign ``direction`` clear of zero, by store count."""
    if not stores:
        return "-"
    found: dict[int, list[str]] = {}
    for theta in thetas:
        at = _where(frame, theta=theta)
        at = at[at["store"].isin(stores)]
        count = agreement(at)[direction] if len(at) else 0
        found.setdefault(count, []).append(f"{theta:g}")
    return "; ".join(
        f"in {count} of {len(stores)} at {', '.join(found[count])}"
        for count in sorted(found, reverse=True)
    )


def _matrix(
    stores: Sequence[str],
    columns: Sequence[tuple[str, pd.DataFrame]],
    name: str,
    head: str,
    points: bool = False,
) -> list[str]:
    """One row per store, one column per entry of ``columns``: its difference there."""
    rows = [
        [store] + [_cell(_where(frame, store=store), name, points=points) for _, frame in columns]
        for store in stores
    ]
    rows.append(
        ["**Stores**"]
        + [
            _agreement_words(frame[frame["store"].isin(stores)], name)
            if frame["store"].isin(stores).any()
            else "-"
            for _, frame in columns
        ]
    )
    return frontier._table([head] + [title for title, _ in columns], rows)


def write_report(path: str | Path, tables: Mapping[str, pd.DataFrame], settings: Mapping) -> Path:
    """Write the report on the stores, from the tables of :func:`collect`.

    ``tables`` has ``stores`` (one row per store and part: items, days, units a day, the
    share of each demand pattern, the period), ``prices`` (:func:`price_check` per store),
    the four tables of :func:`forecast_tables` and, where a store was run under a limit,
    the two of :func:`limit_tables`. ``settings`` names the first store (``home``), the
    stores in order, the ``reference``, the ``methods``, the fill rates, the costs, the
    replicates and what was left out.
    """
    home, stores = settings["home"], list(settings["stores"])
    reference = settings["reference"]
    others = [m for m in settings["methods"] if m != reference]
    label = frontier.label_of
    wrap = constrained._wrap
    confidence = float(settings["confidence"])
    ratio = float(settings["cost_ratio"])
    checked = [store for store in stores if store != home]
    parts = [part for part in PARTS if part in set(tables["stores"]["part"])]
    part_words = {"validation": "validation part", "test": "test period"}

    lines = ["# Two more stores, with every procedure frozen", ""]
    lines += wrap(
        "Written by `invopt stores` from the totals that `invopt backtest --store` and "
        "`invopt constrained --store` kept for each store. It fits nothing."
    )
    lines += [""]
    lines += wrap(
        f"**The question.** Whether two results of `{home}` hold on other stores: the "
        "better forecast needs less stock for the same service, and under a tight limit "
        "that the items share the rule matters more than the forecast.",
    )
    lines += [""]
    lines += wrap(
        f"Stores: {', '.join(f'`{s}`' for s in stores)}. Every choice of the repository "
        f"was made on `{home}`: the features, the hyperparameters, the costs, the rule for "
        "the service level, the rules that share a limit. Its rows are here for comparison "
        f"and are no check. On {' and '.join(f'`{s}`' for s in checked) or 'no other store'} "
        "nothing was tuned or chosen: each model is fitted on the store's own history with "
        f"the settings of `{home}`, and each limit is a multiple of what the store's own "
        "reference orders on an average day of its validation part.",
        bullet=True,
    )
    lines += wrap(
        f"Methods: {label(reference)} (`{reference}`, the reference) and "
        + ", ".join(f"{label(m)} (`{m}`)" for m in others)
        + ".",
        bullet=True,
    )
    lines += wrap(
        f"A lost unit costs {ratio:g} times a day of holding it. Intervals are "
        f"{100 * confidence:g}%, from {int(settings['n_boot']):,} replicates of the store's "
        "items and 7-day blocks; a difference is paired inside the store. A difference in "
        "*italics* has an interval that includes zero: the two are not told apart.",
        bullet=True,
    )
    lines += wrap(
        "No number is pooled over stores. The row **Stores** counts in how many stores a "
        "difference is below zero, above zero or not told apart.",
        bullet=True,
    )
    lines += wrap(
        "These are simulated gains under assumed costs, lead times and limits, on recorded "
        "sales replayed as demand. A fill rate matched on the scored period is a comparison "
        "after the fact, not a target a planner would have reached.",
        bullet=True,
    )
    for note in settings.get("left_out") or []:
        lines += wrap(note, bullet=True)

    # 1. The stores.
    lines += ["", "## 1. The stores", ""]
    described = tables["stores"]
    patterns = [name for name in settings["patterns"] if f"share_{name}" in described]
    rows = []
    for store in stores:
        for part in parts:
            row = _where(described, store=store, part=part)
            if len(row) != 1:
                continue
            row = row.iloc[0]
            rows.append(
                [store, part_words[part], str(row["period"]).rstrip(".")]
                + [f"{int(row['items']):,}", f"{row['units_per_day']:,.0f}"]
                + [f"{100 * row[f'share_{name}']:.0f}%" for name in patterns]
            )
    lines += frontier._table(
        ["Store", "Part", "Days", "Items", "Units asked for a day"]
        + [f"{name.replace('_', ' ').capitalize()} items" for name in patterns],
        rows,
    )
    lines += [""]
    lines += wrap(
        "The demand pattern of an item is its Syntetos-Boylan-Croston class on daily sales, "
        "as known before the part."
    )
    if "prices" in tables and len(tables["prices"]):
        lines += ["", "### The price features", ""]
        lines += wrap(
            "The exploratory analysis found that sales answer a price cut differently by "
            "store, and asked for a recheck before a store is added. The features are "
            "frozen, so the recheck changes nothing: it says whether they can be computed "
            "on the store and what they meet there. From the days before the test period."
        )
        lines += [""]
        rows = []
        for store in stores:
            row = _where(tables["prices"], store=store)
            if len(row) != 1:
                continue
            row = row.iloc[0]
            rows.append(
                [
                    store,
                    f"{100 * row['active_days_without_price']:.2f}%",
                    f"{row['units_without_price']:,.0f}",
                    f"{row['features_not_finite']:,.0f}",
                    f"{row['price_changes_per_year']:.2f}",
                    f"{100 * row['ratio_near_one']:.0f}%",
                    f"{row['ratio_p05']:.3f} to {row['ratio_p95']:.3f}",
                    f"{row['price_cuts']:,.0f}",
                    f"{row['sales_after_cut']:.2f}" if row["price_cuts"] > 0 else "-",
                ]
            )
        lines += frontier._table(
            [
                "Store",
                "Days on sale with no price",
                "Units sold with no price",
                "Feature values not finite",
                "Price changes per item and year",
                "`price_ratio` within 1% of one",
                "`price_ratio`, 5% to 95%",
                "Price cuts",
                "Sales after a typical cut",
            ],
            rows,
        )
        lines += [""]
        lines += wrap(
            "`price_ratio` is the price of the day before over the item's mean price of the "
            "364 days before, on the rows a model is trained on. A price cut is a fall of "
            "5% or more with 8 weeks of sales before it and 12 after. Sales after a typical "
            "cut are the weekly sales of the median cut in weeks 0 to 3, over the 8 weeks "
            "before. It describes the store and is no estimate of an effect of price."
        )

    # 2. The forecast.
    lines += ["", "## 2. The forecast", ""]
    lines += wrap(
        "Pinball loss of the total demand over the protection interval, averaged over the "
        f"service levels, against {label(reference)}."
    )
    for method in others:
        lines += ["", f"**{label(method)}**", ""]
        lines += _matrix(
            stores,
            [
                (
                    part_words[part].capitalize(),
                    _where(tables["pinball"], part=part, method=method),
                )
                for part in parts
            ],
            "pinball_vs_reference",
            "Store",
        )

    # 3. Stock for the same fill rate.
    lines += ["", "## 3. Stock for the same fill rate", ""]
    lines += wrap(
        "Each method is read where its own sweep of service levels reaches the fill rate. "
        f"The value of the stock on hand at the end of an average day, against "
        f"{label(reference)}. A dash: a method does not reach the fill rate inside the sweep."
    )
    for method in others:
        lines += ["", f"**{label(method)}**", ""]
        lines += _matrix(
            stores,
            [
                (
                    f"{part_words[part].capitalize()}, {100 * float(rate):g}%",
                    _where(tables["matched"], part=part, method=method, target=float(rate)),
                )
                for part in parts
                for rate in settings["fill_rates"]
            ],
            "stock_value_vs_reference",
            "Store",
        )
    lines += ["", "Days of supply at the last of those fill rates:", ""]
    last = float(settings["fill_rates"][-1])
    rows = []
    for store in stores:
        for method in [reference, *others]:
            cells = []
            for part in parts:
                row = _where(tables["matched"], store=store, part=part, method=method, target=last)
                value = row["days_of_supply"].iloc[0] if len(row) == 1 else np.nan
                level = row["level"].iloc[0] if len(row) == 1 else np.nan
                cells.append(
                    f"{value:.2f} at a level of {level:.3f}" if np.isfinite(value) else "-"
                )
            rows.append([store, label(method), *cells])
    lines += frontier._table(
        ["Store", "Method"] + [part_words[part].capitalize() for part in parts], rows
    )

    # 4. Cost at the level chosen on validation.
    lines += ["", "## 4. Cost at the service level chosen on validation", ""]
    lines += wrap(
        "Each method takes the service level of the sweep that is cheapest on the store's "
        "validation part and pays for it on the part shown. On the validation part itself "
        "that is the choice in hindsight."
    )
    for method in others:
        lines += ["", f"**{label(method)}** against {label(reference)}", ""]
        lines += _matrix(
            stores,
            [
                (part_words[part].capitalize(), _where(tables["cost"], part=part, method=method))
                for part in parts
            ],
            "cost_vs_reference",
            "Store",
        )
    lines += ["", "The levels taken, and the fill rate they give:", ""]
    rows = []
    for store in stores:
        for method in [reference, *others]:
            cells = []
            for part in parts:
                row = _where(tables["cost"], store=store, part=part, method=method)
                if len(row) != 1:
                    cells.append("-")
                    continue
                row = row.iloc[0]
                edge = ", at the edge of the sweep" if row["at_edge"] else ""
                cells.append(f"{row['level']:.2f}{edge}; {100 * row['fill_rate']:.1f}%")
            rows.append([store, label(method), *cells])
    lines += frontier._table(
        ["Store", "Method"] + [part_words[part].capitalize() for part in parts], rows
    )

    # 5. By demand pattern.
    lines += ["", "## 5. By demand pattern", ""]
    lines += wrap(
        "Stock for the same fill rate inside each demand pattern, at the fill rate "
        f"{label(reference)} reaches there at the {float(settings['segment_level']):g} "
        "level. Items and weeks are resampled inside the pattern."
    )
    by_pattern = tables["patterns"]
    for method in others:
        for part in parts:
            shown = [
                name
                for name in settings["patterns"]
                if len(_where(by_pattern, part=part, method=method, segment=name))
            ]
            if not shown:
                continue
            lines += ["", f"**{label(method)}, {part_words[part]}**", ""]
            lines += _matrix(
                stores,
                [
                    (
                        name.replace("_", " ").capitalize(),
                        _where(by_pattern, part=part, method=method, segment=name),
                    )
                    for name in shown
                ],
                "stock_value_vs_reference",
                "Store",
            )

    # 6. Under a shared limit.
    agree_rows: list[list[str]] = []
    if "differences" in tables and len(tables["differences"]):
        lines += _limit_lines(tables, settings, parts, part_words, agree_rows)

    # 7. Do the stores agree.
    lines += ["", f"## {7 if agree_rows else 6}. Do the stores agree", ""]
    lines += wrap(
        f"Each line is one finding of `{home}`, with the count over the stores of the check "
        f"({', '.join(f'`{s}`' for s in checked) or 'none was run'}) and what `{home}` "
        "itself shows. A count is of intervals, each from the items and weeks of one store: "
        "it is no test across stores, and three stores are no sample of stores. A line "
        '"by limit" says at which `theta` the difference has the sign the finding names, '
        "with an interval clear of zero."
    )
    lines += [""]
    rows = []
    for part in parts:
        for method in others:
            findings = [
                (
                    "Lower pinball loss",
                    _where(tables["pinball"], part=part, method=method),
                    "pinball_vs_reference",
                ),
                *[
                    (
                        f"Less stock for a {100 * float(rate):g}% fill rate",
                        _where(tables["matched"], part=part, method=method, target=float(rate)),
                        "stock_value_vs_reference",
                    )
                    for rate in settings["fill_rates"]
                ],
                (
                    "Lower cost at the level chosen on validation",
                    _where(tables["cost"], part=part, method=method),
                    "cost_vs_reference",
                ),
            ]
            for words, frame, name in findings:
                rows.append(
                    [
                        f"{words}: {label(method)} against {label(reference)}",
                        part_words[part],
                        _agreement_words(frame[frame["store"].isin(checked)], name),
                        _cell(_where(frame, store=home), name),
                    ]
                )
    rows += agree_rows
    lines += frontier._table(
        ["Finding", "Part", f"Stores of the check ({len(checked)})", f"`{home}`"], rows
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _limit_lines(
    tables: Mapping[str, pd.DataFrame],
    settings: Mapping,
    parts: Sequence[str],
    part_words: Mapping[str, str],
    agree_rows: list[list[str]],
) -> list[str]:
    """Section 6 of the report, and its lines for the last section in ``agree_rows``."""
    home, reference = settings["home"], settings["reference"]
    label = frontier.label_of
    wrap = constrained._wrap
    arm = constrained.ARM_LABELS
    differences, runs = tables["differences"], tables["runs"]
    limit = settings["limit"]
    differences = differences[differences["limit"] == limit]
    runs = runs[runs["limit"] == limit]
    stores = [s for s in settings["stores"] if s in set(differences["store"])]
    checked = [s for s in stores if s != home]
    others = [m for m in settings["methods"] if m != reference]
    thetas = sorted({float(t) for t in differences["theta"] if np.isfinite(t)}, reverse=True)
    main = "marginal"
    counted = "units" if limit == "units" else "the value of the units"

    def over_thetas(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
        return [(f"{theta:g}", _where(frame, theta=theta)) for theta in thetas]

    lines = ["", "## 6. Under a limit that the items share", ""]
    lines += wrap(
        f"A limit on what is ordered on a day, counted in {counted}. It is `theta` times what "
        f"{label(reference)} orders on an average day of the store's own validation part with "
        "no limit, the same number for both parts of the store. The columns are `theta`. "
        "Differences are of total cost. The base of each store, and how often the limit "
        f"binds under {arm[main].lower()} with {label(reference)}:"
    )
    lines += [""]
    rows = []
    for store in stores:
        for part in parts:
            of_store = _where(runs, store=store, part=part, method=reference, arm=main)
            if not len(of_store):
                continue
            base = float(of_store["base"].iloc[0])
            cells = []
            for theta in thetas:
                row = _where(of_store, theta=theta)
                cells.append(f"{100 * row['binding_days'].iloc[0]:.0f}%" if len(row) == 1 else "-")
            rows.append([store, part_words[part], f"{base:,.1f}", *cells])
    lines += frontier._table(
        ["Store", "Part", "Base"] + [f"Days bound at {theta:g}" for theta in thetas], rows
    )

    def section(
        title: str,
        text: str,
        frame: pd.DataFrame,
        finding: str | None,
        direction: str = "below",
        points: bool = False,
    ) -> None:
        nonlocal lines
        lines += ["", f"### {title}", ""]
        lines += wrap(text)
        for part in parts:
            of_part = _where(frame, part=part)
            if not len(of_part):
                continue
            lines += ["", f"**{part_words[part].capitalize()}**", ""]
            lines += _matrix(stores, over_thetas(of_part), "value", "Store", points)
            if finding is not None:
                agree_rows.append(
                    [
                        f"{finding}, by limit",
                        part_words[part],
                        _by_limit_words(of_part, checked, thetas, direction),
                        _by_limit_words(of_part, [home], thetas, direction),
                    ]
                )

    for method in [reference, *others]:
        section(
            f"What the limit costs: {label(method)}",
            f"{arm[main]} under the limit against the same forecast with no limit.",
            _where(
                differences, comparison="limit", method=method, arm=main, against_arm="no_limit"
            ),
            None,
        )
    for method in [reference, *others]:
        section(
            f"The rules: {arm[main].lower()} against the common level, {label(method)}",
            "The same forecast and the same limit, two rules.",
            _where(
                differences, comparison="rule", method=method, arm=main, against_arm="common_level"
            ),
            f"{arm[main]} cheaper than the common level ({label(method)})",
        )
    for method in [reference, *others]:
        section(
            f"The rules: the common level against pro rata, {label(method)}",
            "The same forecast and the same limit, two rules.",
            _where(
                differences,
                comparison="rule",
                method=method,
                arm="common_level",
                against_arm="pro_rata",
            ),
            None,
        )
    for method in others:
        for rule in (main, "pro_rata"):
            section(
                f"The forecast under a limit: {label(method)} against {label(reference)}, "
                f"{arm[rule].lower()}",
                "The same rule and the same limit, two forecasts.",
                _where(differences, comparison="forecast", method=method, arm=rule),
                f"{label(method)} cheaper than {label(reference)} under {arm[rule].lower()}",
            )
        section(
            f"What the limit takes from the forecast: {label(method)}, {arm[main].lower()}",
            "The difference between the two forecasts under the limit, less the same "
            "difference with no limit, in percentage points. Above zero: the better "
            "forecast is worth less under the limit.",
            _where(differences, comparison="forecast_change", method=method, arm=main),
            f"{label(method)} worth less under the limit than with none ({arm[main].lower()})",
            "above",
            True,
        )
        section(
            f"Rule against forecast: the better rule alone, {label(reference)}",
            f"{arm[main]} against pro rata, both with {label(reference)}, at the same "
            "limit. The better forecast alone is the table of pro rata above.",
            _where(
                differences,
                comparison="corner",
                method=reference,
                arm=main,
                against_arm="pro_rata",
            ),
            f"The better rule alone: {arm[main].lower()} cheaper than pro rata "
            f"({label(reference)})",
        )
        section(
            f"Rule against forecast: both, {label(method)} with {arm[main].lower()}",
            f"Against {label(reference)} with pro rata at the same limit.",
            _where(
                differences, comparison="corner", method=method, arm=main, against_arm="pro_rata"
            ),
            None,
        )
        free = _where(
            differences, comparison="forecast", method=method, arm="no_limit", limit=limit
        )
        for part in parts:
            at = _where(free, part=part)
            agree_rows.append(
                [
                    f"{label(method)} cheaper than {label(reference)} at the level of the "
                    "rule, no limit",
                    part_words[part],
                    _agreement_words(at[at["store"].isin(checked)], "value"),
                    _cell(_where(at, store=home), "value"),
                ]
            )
    return lines
