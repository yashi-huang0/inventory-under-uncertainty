"""Claims with a type, and the check of each claim against its source. No model is in here.

The check of ``loop.untraced_numbers`` looks every number of an answer up in the tool
results. It catches an invented number and passes a right number said of the wrong thing:
a difference in stock at a matched fill rate quoted as a difference in cost, or a row of
the 7-day lead time quoted for the default.

So a figure is stated twice. A tool result is read here, in code, as a list of
:class:`Record`: what each number of it *is* (metric, method, comparator, part, scenario,
what it is read at) and what it is worth (estimate, interval, unit). The model states its
figures as claims with the same fields, through the tool ``state_claims``, and names the
call each comes from. :meth:`Ledger.state` sets claim against record:

- the source is a call of this session that returned figures;
- metric, method, comparator, part, scenario and target are those of a record of it;
- the estimate and both ends of the interval are the record's, to the claim's rounding;
- a difference between two methods is ranked only when its interval is clear of zero;
- no claim is made on the test period while it is locked.

A claim that fails goes back to the model with the reasons. Once the repairs of the
request are used up (``agent.max_repairs``), a claim that fails is withdrawn. An accepted
claim is printed from the record, not from the model's words.

What this does not do: it does not read the prose of the answer. A sentence can still say
something else than the claim next to it. Records come from six of the eleven tools
(``BUILDERS``); a figure of the other five is covered by the number check alone. One of
those, ``verify_recommendation``, returns verdicts and the two numbers of a limit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from invopt.agent.workspace import Workspace

TOOL_NAME = "state_claims"
PROMPT_FILE = Path(__file__).with_name("claims.md")
DEFAULT_SCENARIO = "default"
PARTS = ("validation", "test")
DIRECTIONS = ("lower", "higher", "not_told_apart")
MAX_CLAIMS = 20

# Every metric a claim can name, with the words it is printed in.
METRICS = {
    "pinball_loss": "mean pinball loss over the service levels",
    "coverage": "coverage of the forecast quantile",
    "fill_rate": "fill rate in units",
    "fill_rate_value": "fill rate in sales value",
    "cost": "cost (holding plus lost margin)",
    "holding_cost": "holding cost",
    "lost_margin": "lost margin",
    "stock_at_fill_rate": "stock for the same fill rate",
    "days_of_supply": "days of supply",
    "service_level": "service level",
    "order_up_to": "order-up-to level",
    "mean_order_up_to": "mean order-up-to level",
    "stock_units": "stock at the end of the day",
    "units_lost": "units lost",
    "days_without_lost_sale": "days without a lost sale",
    "holding_days": "days of holding per unit left over that the level implies",
    "interval_rule_gap": "cost of the interval rule over the searched level",
    "newsvendor_rule_gap": "cost of the newsvendor level over the searched level",
    "binding_days": "days on which the limit binds",
    "cost_gap_change": "change of the cost gap against no limit",
    "order_units": "units of one item to order on the day",
    "wanted_units": "units of one item wanted on the day with no limit",
    "units_ordered": "units ordered on the day, all items that share the limit",
    "units_wanted": "units wanted on the day with no limit, all items that share the limit",
    "value_ordered": "value of the orders of the day",
    "value_wanted": "value of what is wanted on the day with no limit",
    "limit_used": "share of the limit the orders of the day take",
}


@dataclass(frozen=True)
class Record:
    """One figure of a tool result, with what it is.

    Attributes:
        id: The call it comes from and its place there, for example ``c2.1``.
        metric: A key of ``METRICS``.
        method: The method the figure is of.
        comparator: The method it is a difference to, or None for the method's own value.
        part: ``validation`` or ``test``.
        scenario: ``default``, or the scenario of lead time and review the row names.
        target: What the figure is read at: a fill rate, a service level, a cost ratio
            other than the default, an item or segment other than all items, a limit.
        estimate: The value, as the tool result gives it.
        lower: Lower end of the 95% interval, or None.
        upper: Upper end, or None.
        unit: The unit of the three numbers.
    """

    id: str
    metric: str
    method: str
    comparator: str | None
    part: str
    scenario: str
    target: Mapping[str, object]
    estimate: float
    lower: float | None
    upper: float | None
    unit: str


# ---- tool results read as records ----------------------------------------------------------


def _number(value: object) -> float | None:
    """A finite number as it is (a count stays whole), or None for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _target(ws: Workspace, /, **entries: object) -> dict:
    """A target with the defaults left out: nothing unset, and not the default cost ratio.

    The workspace is positional only, so a claim may name any key in its target: one
    that no record has does not fit, and is answered as such.
    """
    kept = {key: value for key, value in entries.items() if value is not None}
    ratio = _number(kept.get("cost_ratio"))
    if ratio is not None and math.isclose(ratio, ws.cost_ratio):
        del kept["cost_ratio"]
    return kept


def _scope(arguments: Mapping) -> dict:
    """The items a score is over, as a target: nothing for all items."""
    segment = arguments.get("segment")
    return {"item": arguments.get("item_id"), "segment": None if segment == "all" else segment}


def _spread(value: object) -> tuple:
    """Estimate and interval of a ``{"value", "lower", "upper"}`` entry, or of a number."""
    if isinstance(value, Mapping):
        return value.get("value"), value.get("lower"), value.get("upper")
    return value, None, None


_OUTCOME = {
    "fill_rate_pct": ("fill_rate", "percent"),
    "days_without_a_lost_sale_pct": ("days_without_lost_sale", "percent of days"),
    "units_lost": ("units_lost", "units"),
    "stock_at_day_end_units": ("stock_units", "units"),
    "days_of_supply": ("days_of_supply", "days"),
    "mean_order_up_to_units": ("mean_order_up_to", "units"),
    "holding_per_day": ("holding_cost", "dollars per day"),
    "lost_margin_per_day": ("lost_margin", "dollars per day"),
    "cost_per_day": ("cost", "dollars per day"),
}
_LEVEL = {
    "coverage_pct": ("coverage", "percent"),
    "fill_rate_pct": ("fill_rate", "percent"),
    "holding_per_day": ("holding_cost", "dollars per day"),
    "lost_margin_per_day": ("lost_margin", "dollars per day"),
    "cost_per_day": ("cost", "dollars per day"),
}
_COMPARED = {"pinball": "pinball_loss", "cost": "cost", "stock_at_fill_rate": "stock_at_fill_rate"}

# One row of a builder: metric, method, comparator, part, scenario, target, value, unit.
Row = tuple


def _from_compare(ws: Workspace, arguments: Mapping, result: Mapping) -> Iterator[Row]:
    asked = arguments.get("metric", "pinball")
    metric = _COMPARED[asked]
    at = _scope(arguments)
    if asked == "stock_at_fill_rate":
        at["fill_rate"] = arguments.get("fill_rate")
    if asked == "cost":
        level = arguments.get("service_level")
        at["service_level"] = "cheapest" if level is None else level
    at = _target(ws, **at)
    one, two, part = arguments["method_a"], arguments["method_b"], result["part"]
    yield metric, one, two, part, DEFAULT_SCENARIO, at, result["difference_pct"], "percent"
    for method in dict.fromkeys((one, two)):
        yield metric, method, None, part, DEFAULT_SCENARIO, at, result[method], result["unit"]


def _from_score(ws: Workspace, arguments: Mapping, result: Mapping) -> Iterator[Row]:
    scope, part = _scope(arguments), result["part"]
    for row in result["methods"]:
        method = row["method"]

        def one(metric: str, at: dict, value: object, unit: str, method: str = method) -> Row:
            return metric, method, None, part, DEFAULT_SCENARIO, _target(ws, **at), value, unit

        yield one("pinball_loss", scope, row["mean_pinball_loss"], "units")
        cheapest = row["cheapest_level"]
        at = {**scope, "service_level": "cheapest"}
        yield one("cost", at, cheapest["cost_per_day"], "dollars per day")
        yield one("fill_rate", at, cheapest["fill_rate_pct"], "percent")
        yield one("service_level", at, cheapest["service_level"], "level")
        for level in row["by_service_level"]:
            at = {**scope, "service_level": level["service_level"]}
            for key, (metric, unit) in _LEVEL.items():
                yield one(metric, at, level[key], unit)


def _outcome(ws: Workspace, method: str, at: dict, outcome: Mapping, part: str) -> Iterator[Row]:
    for key, (metric, unit) in _OUTCOME.items():
        yield metric, method, None, part, DEFAULT_SCENARIO, _target(ws, **at), outcome[key], unit


def _from_simulate(ws: Workspace, arguments: Mapping, result: Mapping) -> Iterator[Row]:
    at = {
        "item": result["item_id"],
        "service_level": result["service_level"],
        "cost_ratio": arguments.get("cost_ratio"),
    }
    yield from _outcome(ws, result["method"], at, result["outcome"], result["part"])


def _from_recommend(ws: Workspace, arguments: Mapping, result: Mapping) -> Iterator[Row]:
    asked, value = arguments.get("target", "cost_ratio"), arguments.get("value")
    ratio = value if asked == "cost_ratio" else None
    base = {
        "item": result["item_id"],
        "cost_ratio": ratio,
        "fill_rate": value if asked == "fill_rate" else None,
    }
    method, level = result["method"], result["service_level"]
    at = _target(ws, **base)
    yield "service_level", method, None, "validation", DEFAULT_SCENARIO, at, level, "level"
    units = result["order_up_to"]["units"]
    yield "order_up_to", method, None, ws.latest_part, DEFAULT_SCENARIO, at, units, "units"
    reached = {"item": result["item_id"], "service_level": level, "cost_ratio": ratio}
    yield from _outcome(ws, method, reached, result["on_validation_at_this_level"], "validation")


# A report table: the columns that say what a row is read at, as target keys, and the
# columns that hold figures as (column, metric, unit, scale, what it is a difference to).
_TABLES: dict[str, tuple[dict, tuple]] = {
    "stock_at_fill_rate": (
        {"target": "fill_rate"},
        (
            ("holding_cost", "stock_at_fill_rate", "dollars of holding over the part", 1, None),
            ("holding_cost_vs_reference", "stock_at_fill_rate", "percent", 1, "reference"),
            ("level", "service_level", "level", 1, None),
        ),
    ),
    "cost_ratio": (
        {"ratio": "cost_ratio"},
        (
            ("cost", "cost", "per day, in units of the daily holding rate", 1, None),
            ("cost_vs_reference", "cost", "percent", 1, "reference"),
            ("fill_rate", "fill_rate", "percent", 100, None),
            ("level", "service_level", "level", 1, None),
            ("newsvendor_gap", "newsvendor_rule_gap", "percent", 1, None),
        ),
    ),
    "lead_time_and_review": (
        {"target": "fill_rate"},
        (
            ("stock_value", "stock_at_fill_rate", "dollars of stock at the end of a day", 1, None),
            ("stock_value_vs_reference", "stock_at_fill_rate", "percent", 1, "reference"),
            ("days_of_supply", "days_of_supply", "days", 1, None),
            ("level", "service_level", "level", 1, None),
        ),
    ),
    "demand_patterns": (
        {"segment": "segment", "target": "fill_rate"},
        (
            ("stock_value", "stock_at_fill_rate", "dollars of stock at the end of a day", 1, None),
            ("stock_value_vs_reference", "stock_at_fill_rate", "percent", 1, "reference"),
            ("pinball_vs_reference", "pinball_loss", "percent", 1, "reference"),
        ),
    ),
    "service_level_rules": (
        {},
        (
            ("holding_days", "holding_days", "days", 1, None),
            ("interval_gap", "interval_rule_gap", "percent", 1, None),
            ("newsvendor_gap", "newsvendor_rule_gap", "percent", 1, None),
        ),
    ),
    "shared_limit": (
        {"limit": "limit", "theta": "theta", "arm": "arm", "against_arm": "against_arm"},
        (("value", "cost", "percent", 1, "against"),),
    ),
    "shared_limit_runs": (
        {"limit": "limit", "theta": "theta", "arm": "arm"},
        (
            ("binding_days", "binding_days", "percent of days", 100, None),
            ("fill_rate", "fill_rate", "percent", 100, None),
            ("fill_rate_value", "fill_rate_value", "percent", 100, None),
            ("cost", "cost", "dollars per day", 1, None),
            ("days_of_supply", "days_of_supply", "days", 1, None),
        ),
    ),
}


def _scaled(value: object, scale: float) -> float | None:
    value = _number(value)
    return None if value is None else (value if scale == 1 else round(value * scale, 6))


def _from_table(ws: Workspace, arguments: Mapping, result: Mapping) -> Iterator[Row]:
    keys, columns = _TABLES[result["topic"]]
    part = result["part"]
    for row in result["rows"]:
        method = row.get("method")
        if method is None:
            continue
        at = {name: row.get(column) for column, name in keys.items()}
        scenario = row.get("scenario") or DEFAULT_SCENARIO
        for column, metric, unit, scale, against in columns:
            if column not in row:
                continue
            comparator = {
                None: None,
                "reference": result["reference_method"],
                "against": row.get("against_method"),
            }[against]
            if against == "reference" and comparator == method:
                continue
            where = dict(at)
            if metric == "pinball_loss":
                where.pop("fill_rate", None)  # a forecast score is not read at a fill rate
            if row.get("comparison") == "forecast_change":
                metric, unit = "cost_gap_change", "points"
            value = {
                "value": _scaled(row[column], scale),
                "lower": _scaled(row.get(f"{column}_lower"), scale),
                "upper": _scaled(row.get(f"{column}_upper"), scale),
            }
            yield metric, method, comparator, part, scenario, _target(ws, **where), value, unit


_ALLOCATED = {
    "units_ordered": ("units_ordered", "units"),
    "units_wanted": ("units_wanted", "units"),
    "value_ordered": ("value_ordered", "dollars"),
    "value_wanted": ("value_wanted", "dollars"),
    "limit_used_pct": ("limit_used", "percent of the limit"),
}


def _from_allocation(ws: Workspace, arguments: Mapping, result: Mapping) -> Iterator[Row]:
    """The orders of a day: over the items that share the limit, and of each item shown.

    A figure is read at the limit as it was stated (``theta`` or ``amount``), the rule and
    the day, and an order of one item at the item too. Orders from stock the user gave
    say so in their target: they are not the orders of the replay.
    """
    limit = result["limit"]
    stated = limit["stated_as"]
    at = {
        "limit": limit["counted_in"],
        stated: limit["theta"] if stated == "theta" else limit["per_day"],
        "arm": result["rule"],
        "date": result["day"],
        "stock": "given" if result["stock_from"] == "given" else None,
    }
    method, part = result["method"], result["part"]
    for key, (metric, unit) in _ALLOCATED.items():
        value = result["totals"][key]
        yield metric, method, None, part, DEFAULT_SCENARIO, _target(ws, **at), value, unit
    for row in result["orders"]:
        where = _target(ws, **at, item=row["item_id"])
        yield (
            "order_units",
            method,
            None,
            part,
            DEFAULT_SCENARIO,
            where,
            row["order_units"],
            "units",
        )
        yield (
            "wanted_units",
            method,
            None,
            part,
            DEFAULT_SCENARIO,
            where,
            row["wanted_units"],
            "units",
        )


BUILDERS: dict[str, Callable[[Workspace, Mapping, Mapping], Iterator[Row]]] = {
    "compare_methods": _from_compare,
    "score_methods": _from_score,
    "simulate_item": _from_simulate,
    "recommend_level": _from_recommend,
    "portfolio_results": _from_table,
    "optimize_allocation": _from_allocation,
}


def records_of(ws: Workspace, name: str, arguments: Mapping, result: Mapping, call: str) -> list:
    """The figures of one tool result as records. Empty for a tool that has no builder."""
    if name not in BUILDERS:
        return []
    records = []
    for metric, method, comparator, part, scenario, target, value, unit in BUILDERS[name](
        ws, arguments, result
    ):
        estimate, lower, upper = (_number(entry) for entry in _spread(value))
        if estimate is None:
            continue
        if lower is None or upper is None:
            lower = upper = None
        records.append(
            Record(
                f"{call}.{len(records) + 1}",
                metric,
                str(method),
                None if comparator is None else str(comparator),
                part,
                str(scenario),
                target,
                estimate,
                lower,
                upper,
                unit,
            )
        )
    return records


# ---- a claim against a record --------------------------------------------------------------


def _decimals(value: float) -> int:
    """Decimals a number was stated with: 13.6 has one, 14 has none."""
    if isinstance(value, int):
        return 0
    text = repr(float(value))
    if "e" in text or "E" in text:
        return 12
    return len(text.partition(".")[2])


def same_number(stated: object, source: float) -> bool:
    """Whether ``stated`` is ``source`` rounded to the decimals it was stated with."""
    stated_value = _number(stated)
    if stated_value is None:
        return False
    return abs(stated_value - source) <= 0.5 * 10.0 ** -_decimals(stated) + 1e-9


def _same_value(stated: object, source: object) -> bool:
    """Whether a target value is the source's. A setting is not an estimate: it may be
    rounded only from three decimals on (0.936 for 0.93599), never 0.9 for 0.95."""
    number, said = _number(source), _number(stated)
    if number is not None:
        if said is None:
            return False
        return abs(said - number) <= 1e-9 or (_decimals(said) >= 3 and same_number(said, number))
    return str(stated).strip().casefold() == str(source).strip().casefold()


def _same_target(stated: Mapping, source: Mapping) -> bool:
    return set(stated) == set(source) and all(
        _same_value(stated[key], source[key]) for key in source
    )


def _plain(value: float) -> str:
    return repr(value)


def describe(record: Record, direction: str | None = None) -> str:
    """A record in words. Every part of the text comes from the record."""
    who = record.method if record.comparator is None else f"{record.method} against "
    who += record.comparator or ""
    worth = f"{_plain(record.estimate)} {record.unit}"
    if record.lower is not None and record.upper is not None:
        worth += f" (95% interval {_plain(record.lower)} to {_plain(record.upper)})"
    if direction:
        worth += f", {direction.replace('_', ' ')}"
    where = [f"{record.part} part"]
    if record.scenario != DEFAULT_SCENARIO:
        where.append(f"scenario {record.scenario}")
    where += [f"{key.replace('_', ' ')} {value}" for key, value in sorted(record.target.items())]
    return f"{METRICS[record.metric]}, {who}: {worth}; {', '.join(where)} [{record.id}]"


_FIELDS: dict[str, type | tuple] = {
    "source": str,
    "metric": str,
    "method": str,
    "comparator": str,
    "direction": str,
    "estimate": (int, float),
    "lower": (int, float),
    "upper": (int, float),
    "part": str,
    "scenario": str,
    "target": dict,
}
_REQUIRED = ("source", "metric", "method", "part", "estimate")


def schema_problems(stated: object) -> list[str]:
    """What keeps ``stated`` from being a claim at all. Empty if it has the shape of one."""
    if not isinstance(stated, dict):
        return ["A claim is an object with the fields of the schema."]
    problems = []
    unknown = [name for name in stated if name not in _FIELDS]
    if unknown:
        problems.append(f"Unknown fields {unknown}. A claim has: {', '.join(_FIELDS)}.")
    missing = [name for name in _REQUIRED if stated.get(name) is None]
    if missing:
        problems.append(f"Missing fields {missing}.")
    for name, kind in _FIELDS.items():
        value = stated.get(name)
        if value is None:
            continue
        wrong = isinstance(value, bool) or not isinstance(value, kind)
        if wrong or (kind is not str and name != "target" and _number(value) is None):
            problems.append(f"{name} has the wrong type.")
    if problems:
        return problems
    if stated["metric"] not in METRICS:
        problems.append(f"metric must be one of {', '.join(METRICS)}.")
    if stated["part"] not in PARTS:
        problems.append(f"part must be one of {', '.join(PARTS)}.")
    if stated.get("direction") is not None and stated["direction"] not in DIRECTIONS:
        problems.append(f"direction must be one of {', '.join(DIRECTIONS)}.")
    if (stated.get("lower") is None) != (stated.get("upper") is None):
        problems.append("Give both ends of the interval, lower and upper, or neither.")
    return problems


def _held(records: list, name: str) -> str:
    values = list(dict.fromkeys(str(getattr(record, name)) for record in records))
    more = f" and {len(values) - 8} more" if len(values) > 8 else ""
    return ", ".join(values[:8]) + more


def _targets(records: list) -> str:
    shown = list(dict.fromkeys(json.dumps(dict(record.target)) for record in records))
    more = f" and {len(shown) - 6} more" if len(shown) > 6 else ""
    return "; ".join(shown[:6]) + more


def _find(stated: Mapping, records: list, ws: Workspace) -> tuple[list, str | None]:
    """The records of a call that are what the claim says it is, or why none is."""
    source = stated["source"]
    left = [record for record in records if record.metric == stated["metric"]]
    if not left:
        return [], f"{source} holds no {stated['metric']}. It holds: {_held(records, 'metric')}."
    records = left
    left = [record for record in records if record.method == stated["method"]]
    if not left:
        return [], (
            f"{source} holds no {stated['metric']} of method {stated['method']!r}. "
            f"Its methods: {_held(records, 'method')}."
        )
    records = left
    comparator = stated.get("comparator")
    left = [record for record in records if record.comparator == comparator]
    if not left:
        held = _held(records, "comparator").replace("None", "none (the method's own value)")
        said = "none" if comparator is None else repr(comparator)
        return [], f"The comparator does not fit: the claim says {said}, {source} has {held}."
    records = left
    left = [record for record in records if record.part == stated["part"]]
    if not left:
        return [], f"{source} is of the {_held(records, 'part')} part, not of {stated['part']}."
    records = left
    scenario = stated.get("scenario") or DEFAULT_SCENARIO
    left = [record for record in records if record.scenario == scenario]
    if not left:
        return [], (
            f"The scenario does not fit: the claim says {scenario!r}, this figure of {source} "
            f"is of {_held(records, 'scenario')}."
        )
    records = left
    given = stated.get("target") or {}
    if not isinstance(given, Mapping):
        return [], f"The target has to be an object, as {source} shows it, not {given!r}."
    target = _target(ws, **{str(key): value for key, value in given.items()})
    left = [record for record in records if _same_target(target, record.target)]
    if not left:
        return [], (
            f"The target does not fit: the claim says {json.dumps(target)}, this figure of "
            f"{source} is read at {_targets(records)}."
        )
    return left, None


def _number_problems(stated: Mapping, record: Record) -> list[str]:
    problems = []
    if not same_number(stated["estimate"], record.estimate):
        problems.append(
            f"The estimate is {_plain(record.estimate)} {record.unit} in {record.id}, not "
            f"{stated['estimate']}."
        )
    has_interval = record.lower is not None
    if stated.get("lower") is None:
        if has_interval and record.comparator is not None:
            problems.append(
                "A difference between two methods is stated with its interval: give lower "
                f"and upper ({_plain(record.lower)} to {_plain(record.upper)})."
            )
        return problems
    if not has_interval:
        return [*problems, f"{record.id} has no interval: it is one run. State none."]
    for end in ("lower", "upper"):
        if not same_number(stated[end], getattr(record, end)):
            problems.append(
                f"The {end} end of the interval is {_plain(getattr(record, end))} in "
                f"{record.id}, not {stated[end]}."
            )
    return problems


def _direction_problems(stated: Mapping, record: Record) -> list[str]:
    if record.comparator is None:
        if stated.get("direction") is not None:
            return ["A direction belongs to a difference between two methods: leave it out."]
        return []
    direction = stated.get("direction")
    if direction is None:
        return [f"A difference needs a direction: one of {', '.join(DIRECTIONS)}."]
    if record.lower is None or record.lower <= 0.0 <= record.upper:
        if direction == "not_told_apart":
            return []
        why = (
            "has no interval"
            if record.lower is None
            else f"has an interval that includes zero ({_plain(record.lower)} to "
            f"{_plain(record.upper)})"
        )
        return [
            f"{record.id} {why}: the two methods are not told apart and may not be ranked. "
            "The direction is not_told_apart."
        ]
    expected = "lower" if record.upper < 0.0 else "higher"
    if direction != expected:
        return [
            f"The interval of {record.id} is clear of zero ({_plain(record.lower)} to "
            f"{_plain(record.upper)}): {record.method} is {expected}, not {direction}."
        ]
    return []


MAX_EXAMPLES = 3


def _examples(call: str, records: Sequence[Record]) -> list[dict]:
    """A claim in the right form, without its numbers, for each kind of target of a result.

    Figures of one result are read at different things: of `recommend_level` the level has
    the item as its target, and the fill rate at that level the item and the level. One
    example for each set of target entries shows which figure needs which, on the first
    figure that has it.
    """
    first: dict[frozenset, Record] = {}
    for record in records:
        first.setdefault(frozenset(record.target), record)
    examples = []
    for record in list(first.values())[:MAX_EXAMPLES]:
        example = {
            "source": call,
            "metric": record.metric,
            "method": record.method,
            "comparator": record.comparator,
            "part": record.part,
            "scenario": record.scenario,
            "target": dict(record.target),
        }
        examples.append({key: value for key, value in example.items() if value not in (None, {})})
    return examples


@dataclass
class Ledger:
    """The figures a session's tools returned, and the claims made on them.

    Attributes:
        calls: The records of every call that returned figures, by its label (``c1``, ...).
        accepted: Claims that passed, each with the record and the text printed from it.
        withdrawn: Claims that failed after the repairs were used up, with the reasons.
    """

    calls: dict[str, list] = field(default_factory=dict)
    accepted: list = field(default_factory=list)
    withdrawn: list = field(default_factory=list)

    def add(self, ws: Workspace, name: str, arguments: object, text: str) -> str:
        """Take in a tool result. Returns it with how to cite it, if it holds figures."""
        try:
            result = json.loads(text)
            call = f"c{len(self.calls) + 1}"
            records = records_of(ws, name, arguments, result, call)
        except (KeyError, TypeError, ValueError, AttributeError):
            return text
        if not records:
            return text
        self.calls[call] = records
        cite = {
            "call": call,
            "figures": len(records),
            "metrics": list(dict.fromkeys(record.metric for record in records)),
            "claims_like": _examples(call, records),
        }
        return json.dumps({"cite": cite, **result}, ensure_ascii=False)

    def check(self, ws: Workspace, stated: object) -> tuple[list[str], Record | None]:
        """What is wrong with one claim, and the record it is a claim on if there is one."""
        problems = schema_problems(stated)
        if problems:
            return problems, None
        if stated["part"] == "test" and not ws.allow_test:
            return ["The test period is locked: no claim can be made on it."], None
        source = stated["source"]
        if source not in self.calls:
            known = ", ".join(self.calls) or "none"
            return [
                f"No call {source!r} of this session returned figures. Calls with figures: "
                f"{known}. A claim needs a source: the `call` of a tool result's `cite`."
            ], None
        found, why = _find(stated, self.calls[source], ws)
        if why:
            return [why], None
        outcomes = [
            (_number_problems(stated, record) + _direction_problems(stated, record), record)
            for record in found
        ]
        return min(outcomes, key=lambda outcome: len(outcome[0]))

    def state(self, ws: Workspace, arguments: object, final: bool) -> tuple[str, bool, dict | None]:
        """Check the claims of one ``state_claims`` call.

        Returns the result for the model, whether it is an error, and what to record. A
        claim that fails is sent back, or withdrawn when ``final`` is set.
        """
        claims = arguments.get("claims") if isinstance(arguments, dict) else None
        if not isinstance(claims, list) or not claims or set(arguments) != {"claims"}:
            return 'Give {"claims": [...]} with at least one claim.', True, None
        if len(claims) > MAX_CLAIMS:
            return f"At most {MAX_CLAIMS} claims in one call.", True, None
        accepted, failed = [], []
        for stated in claims:
            problems, record = self.check(ws, stated)
            if problems:
                failed.append({"stated": stated, "problems": problems})
                continue
            entry = {
                "id": f"k{len(self.accepted) + 1}",
                "record": record.id,
                "stated": stated,
                "text": describe(record, stated.get("direction")),
            }
            self.accepted.append(entry)
            accepted.append(entry)
        answer: dict = {"accepted": [{"claim": e["id"], "checked": e["text"]} for e in accepted]}
        event = {"accepted": accepted, "rejected": [], "withdrawn": []}
        if failed and final:
            self.withdrawn.extend(failed)
            event["withdrawn"] = failed
            answer["withdrawn"] = failed
            answer["next"] = (
                "These claims failed again and are withdrawn. Do not state them or their "
                "figures. Answer from the accepted claims, and tell the user what you could "
                "not support; if nothing is left, say that you cannot answer."
            )
        elif failed:
            event["rejected"] = failed
            answer["rejected"] = failed
            answer["next"] = (
                "Read why each claim was rejected, correct it, and state it once more with "
                "state_claims, or leave it out. A claim that fails again is withdrawn."
            )
        else:
            answer["next"] = "Write the answer from these claims."
        return json.dumps(answer, ensure_ascii=False), False, event


def withdrawal_notice(withdrawn: list) -> str:
    """Words for the user about claims that were taken out."""
    lines = [
        f"The check took out {len(withdrawn)} claim(s) that did not fit their source after "
        "a correction. Do not rely on these figures:"
    ]
    for entry in withdrawn:
        stated = entry["stated"]
        what = (
            f"{stated.get('metric')} of {stated.get('method')}, {stated.get('estimate')}"
            if isinstance(stated, dict)
            else str(stated)
        )
        lines.append(f"- {what}: {entry['problems'][0]}")
    return "\n".join(lines)


# ---- what the model is given ---------------------------------------------------------------


def prompt_section() -> str:
    """The part of the system prompt on claims."""
    return PROMPT_FILE.read_text(encoding="utf-8")


def api_tool() -> dict:
    """The definition of ``state_claims`` in the shape the Messages API takes."""
    number = {"type": "number"}
    claim = {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "description": "The `call` of the `cite` entry of the tool result, like c2.",
            },
            "metric": {"type": "string", "enum": list(METRICS)},
            "method": {"type": "string", "description": "The method the figure is of."},
            "comparator": {
                "type": "string",
                "description": "For a difference: the method it is against. Leave out for "
                "a method's own value.",
            },
            "direction": {
                "type": "string",
                "enum": list(DIRECTIONS),
                "description": "For a difference: whether the method is lower or higher "
                "than the comparator, or not_told_apart when the interval includes zero.",
            },
            "estimate": number,
            "lower": number,
            "upper": number,
            "part": {"type": "string", "enum": list(PARTS)},
            "scenario": {
                "type": "string",
                "description": "default, or the scenario the row names (lead_7, ...).",
            },
            "target": {
                "type": "object",
                "description": "What the figure is read at, when the result has it: "
                "fill_rate (0 to 1), service_level (a level, or 'cheapest'), cost_ratio if "
                "not the default, item or segment if not all items, and under a shared "
                "limit: limit, theta, arm, against_arm. The orders of a day from "
                "optimize_allocation: limit, theta or amount as the limit was stated, arm, "
                "date, and item for one item's order.",
            },
        },
        "required": list(_REQUIRED),
        "additionalProperties": False,
    }
    return {
        "name": TOOL_NAME,
        "description": "Have the figures of your answer checked before you give it. One "
        "claim per figure: what it is (metric, method, comparator, part, scenario, target), "
        "what it is worth (estimate, and the interval if the result has one) and the call "
        "it comes from. A program sets each claim against the tool result and returns "
        "which are accepted, printed from the record, and which are rejected and why.",
        "input_schema": {
            "type": "object",
            "properties": {"claims": {"type": "array", "items": claim}},
            "required": ["claims"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    }
