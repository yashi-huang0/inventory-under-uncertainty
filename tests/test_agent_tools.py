"""The advisor's tools on synthetic data: no language model, no network, no model fit."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from invopt import constrained
from invopt.agent import loop, tools
from invopt.agent.workspace import ToolError, Workspace
from invopt.policy.allocate import levels_at

ITEM = "FOODS_1_001"
CALLS = {
    "find_items": {"limit": 5},
    "profile_item": {"item_id": ITEM},
    "list_methods": {},
    "score_methods": {"methods": ["tsb_negbin", "ma_negbin", "ma_cover"]},
    "compare_methods": {"method_a": "tsb_negbin", "method_b": "ma_negbin"},
    "get_forecast": {"item_id": ITEM, "method": "tsb_negbin"},
    "simulate_item": {"item_id": ITEM, "method": "tsb_negbin", "service_level": 0.9},
    "recommend_level": {"item_id": ITEM, "method": "tsb_negbin"},
    "optimize_allocation": {"method": "tsb_negbin", "limit_in": "units", "theta": 1.0},
    "verify_recommendation": {"method": "tsb_negbin", "service_level": 0.9},
}


@pytest.fixture(scope="module")
def ws(agent_world) -> Workspace:
    return Workspace.from_config(agent_world.config)


@pytest.fixture(scope="module")
def unlocked(agent_world) -> Workspace:
    return Workspace.from_config(agent_world.config, allow_test=True)


def run(workspace: Workspace, name: str, **arguments) -> dict:
    text, is_error = tools.call(workspace, name, arguments)
    assert not is_error, text
    return json.loads(text)


def refused(workspace: Workspace, name: str, **arguments) -> str:
    text, is_error = tools.call(workspace, name, arguments)
    assert is_error, text
    return text


def test_every_tool_is_registered_with_a_schema_that_fits_its_function():
    assert set(CALLS) | {"portfolio_results"} == set(tools.TOOLS)
    for tool in tools.TOOLS.values():
        parameters = list(inspect.signature(tool.function).parameters.values())[1:]
        assert set(tool.input_schema["properties"]) == {p.name for p in parameters}, tool.name
        required = {p.name for p in parameters if p.default is inspect.Parameter.empty}
        assert set(tool.input_schema["required"]) == required, tool.name
        assert tool.input_schema["additionalProperties"] is False
        assert len(tool.description) > 60
    sent = tools.api_tools()
    assert [entry["name"] for entry in sent] == list(tools.TOOLS)
    assert all(set(entry) >= {"name", "description", "input_schema"} for entry in sent)


def test_every_tool_answers_in_json_and_fits_no_model(ws, monkeypatch):
    def no_fit(*args, **kwargs):
        raise AssertionError("A tool tried to build a forecaster.")

    monkeypatch.setattr(constrained, "build_forecaster", no_fit)
    monkeypatch.setattr(constrained, "checked_forecast", no_fit)
    for name, arguments in CALLS.items():
        result = run(ws, name, **arguments)
        assert isinstance(result, dict) and result
        assert "NaN" not in json.dumps(result)


def test_the_test_period_is_locked_in_code(ws, unlocked, agent_world):
    holdout_start = ws.fold("test").test_start
    assert ws.visible_end == holdout_start and unlocked.visible_end == ws.n_days
    assert ws.visible_demand.shape[0] == holdout_start
    last_shown = ws.subset.demand.index[holdout_start - 1].date().isoformat()

    profile = run(ws, "profile_item", item_id=ITEM)
    assert profile["data_until"] == last_shown
    for name in (
        "score_methods",
        "compare_methods",
        "get_forecast",
        "simulate_item",
        "optimize_allocation",
    ):
        message = refused(ws, name, **CALLS[name], part="test")
        assert "locked" in message
    assert "locked" in refused(ws, "portfolio_results", topic="cost_ratio", part="test")
    with pytest.raises(ToolError, match="locked"):
        ws.cells("test")
    with pytest.raises(ToolError, match="locked"):
        ws.forecast("test", "tsb_negbin")

    # The last forecast of the validation part covers days of the test period: no outcome.
    latest = run(ws, "get_forecast", item_id=ITEM, method="tsb_negbin")
    assert latest["part"] == "validation" and latest["first_day"] == last_shown
    assert latest["actual_total"] is None
    # A level is recommended from the last day that may be seen.
    assert (
        run(ws, "recommend_level", **CALLS["recommend_level"])["order_up_to"][
            "for_an_order_placed_on"
        ]
        == last_shown
    )

    # Unlocked, the same calls are served, and the latest day is the last day of the data.
    final = ws.subset.demand.index[-1].date().isoformat()
    assert run(unlocked, "profile_item", item_id=ITEM)["data_until"] == final
    assert run(unlocked, "score_methods", methods=["tsb_negbin"], part="test")["part"] == "test"
    assert run(unlocked, "get_forecast", item_id=ITEM, method="tsb_negbin")["part"] == "test"


def test_a_profile_reads_no_row_of_the_test_period(agent_world):
    """Changing the test period changes nothing a locked workspace shows."""
    first = Workspace.from_config(agent_world.config)
    second = Workspace.from_config(agent_world.config)
    start = second.fold("test").test_start
    second.subset.demand.iloc[start:] = 999.0
    second.subset.prices.iloc[start:] = 99.0
    for name in ("profile_item", "find_items", "simulate_item", "recommend_level"):
        assert tools.call(first, name, CALLS[name]) == tools.call(second, name, CALLS[name])


def test_scores_over_all_items_are_those_of_the_backtest(ws, agent_world):
    scores = run(ws, "score_methods", methods=["tsb_negbin", "ma_cover"])
    table = agent_world.decisions["validation"]
    table = table[(table["segment"] == "all") & (table["method"] == "tsb_negbin")]
    assert scores["items"] == ws.n_items and scores["days"] == 56 - ws.warmup_days
    by_level = {row["service_level"]: row for row in scores["methods"][0]["by_service_level"]}
    for _, row in table.iterrows():
        shown = by_level[row["service_level"]]
        assert shown["fill_rate_pct"] == pytest.approx(100 * row["fill_rate"], abs=0.051)
        assert shown["cost_per_day"] * scores["days"] == pytest.approx(row["total_cost"], rel=1e-3)
    # An ordering rule has a decision and no forecast to score.
    rule = scores["methods"][1]
    assert rule["mean_pinball_loss"] is None
    assert all(level["coverage_pct"] is None for level in rule["by_service_level"])


def test_the_scores_of_one_item_are_a_replay_of_the_simulator(ws):
    scores = run(ws, "score_methods", methods=["tsb_negbin"], item_id=ITEM)
    assert scores["items"] == 1 and "weeks only" in scores["notes"][0]
    for level in scores["methods"][0]["by_service_level"]:
        replay = run(
            ws,
            "simulate_item",
            item_id=ITEM,
            method="tsb_negbin",
            service_level=level["service_level"],
        )["outcome"]
        assert replay["fill_rate_pct"] == level["fill_rate_pct"]
        assert replay["cost_per_day"] == pytest.approx(level["cost_per_day"], abs=0.006)
        assert replay["holding_per_day"] == pytest.approx(level["holding_per_day"], abs=0.006)


def test_an_interval_holds_its_estimate_and_a_call_repeats(ws):
    for scope in ({"item_id": ITEM}, {"segment": "all"}, {"segment": "FOODS_1"}):
        first = run(ws, "score_methods", methods=["tsb_negbin", "ma_negbin"], **scope)
        for row in first["methods"]:
            loss = row["mean_pinball_loss"]
            assert loss["lower"] <= loss["value"] <= loss["upper"]
            cost = row["cheapest_level"]["cost_per_day"]
            assert cost["lower"] <= cost["value"] <= cost["upper"]
        assert first == run(ws, "score_methods", methods=["tsb_negbin", "ma_negbin"], **scope)
    assert "segment must be" in refused(ws, "score_methods", methods=["tsb_negbin"], segment="x")
    assert "not both" in refused(
        ws, "score_methods", methods=["tsb_negbin"], item_id=ITEM, segment="all"
    )


def test_a_comparison_is_paired_and_says_what_it_allows(ws):
    same = run(ws, "compare_methods", method_a="tsb_negbin", method_b="tsb_negbin")
    assert same["difference_pct"] == {
        "of": "tsb_negbin against tsb_negbin",
        "value": 0.0,
        "lower": 0.0,
        "upper": 0.0,
    }
    assert same["verdict"].startswith("Not told apart")

    for metric, extra in (("pinball", {}), ("cost", {}), ("cost", {"service_level": 0.9})):
        one = run(
            ws,
            "compare_methods",
            method_a="tsb_negbin",
            method_b="ma_negbin",
            metric=metric,
            **extra,
        )
        other = run(
            ws,
            "compare_methods",
            method_a="ma_negbin",
            method_b="tsb_negbin",
            metric=metric,
            **extra,
        )
        difference = one["difference_pct"]
        assert difference["lower"] <= difference["value"] <= difference["upper"]
        assert np.sign(difference["value"]) == -np.sign(other["difference_pct"]["value"])
        assert (one["tsb_negbin"] < one["ma_negbin"]) == (difference["value"] < 0)
        clear = difference["upper"] < 0 or difference["lower"] > 0
        assert one["verdict"].startswith("Not told apart") != clear
        if clear:
            lower = "tsb_negbin" if difference["upper"] < 0 else "ma_negbin"
            assert one["verdict"].startswith(lower)
    assert "not a like-for-like" in " ".join(one["notes"])
    assert "no forecast" in refused(
        ws, "compare_methods", method_a="ma_cover", method_b="ma_negbin"
    )
    assert "service_level must be one of" in refused(
        ws, "compare_methods", **CALLS["compare_methods"], metric="cost", service_level=0.5
    )


def test_stock_is_compared_at_a_fill_rate_only_inside_the_sweep(ws):
    scores = run(ws, "score_methods", methods=["tsb_negbin", "ma_negbin"])
    reached = [
        [level["fill_rate_pct"] for level in row["by_service_level"]] for row in scores["methods"]
    ]
    inside = (max(low[0] for low in reached) + min(high[-1] for high in reached)) / 200
    shown = run(
        ws,
        "compare_methods",
        **CALLS["compare_methods"],
        metric="stock_at_fill_rate",
        fill_rate=round(inside, 3),
    )
    assert shown["unit"] == "dollars per day" and shown["tsb_negbin"] > 0
    message = refused(
        ws,
        "compare_methods",
        **CALLS["compare_methods"],
        metric="stock_at_fill_rate",
        fill_rate=0.9999,
    )
    assert "does not reach" in message and "Nothing is extrapolated" in message
    assert "Give fill_rate" in refused(
        ws, "compare_methods", **CALLS["compare_methods"], metric="stock_at_fill_rate"
    )


def test_a_forecast_is_the_stored_one_with_its_outcome(ws):
    column = ws.series(ITEM)
    stored = ws.forecast("validation", "tsb_negbin")
    day = ws.dates("validation")[10]
    shown = run(ws, "get_forecast", item_id=ITEM, method="tsb_negbin", date=str(day.date()))
    assert shown["days_covered"] == 3
    for level, units in shown["quantiles_of_total_demand"].items():
        k = stored.taus.index(float(level))
        assert units == stored.quantiles[k, 10, column]
    start = ws.fold("validation").test_start + 10
    assert shown["actual_total"] == ws.subset.demand.iloc[start : start + 3, column].sum()
    values = list(shown["quantiles_of_total_demand"].values())
    assert values == sorted(values)
    assert "outside it" in refused(
        ws, "get_forecast", item_id=ITEM, method="tsb_negbin", date="2001-01-01"
    )
    assert "must look like" in refused(
        ws, "get_forecast", item_id=ITEM, method="tsb_negbin", date="soon"
    )


def test_a_level_follows_its_target(ws):
    column = ws.series(ITEM)
    stored = ws.forecast("validation", "tsb_negbin")

    by_ratio = run(ws, "recommend_level", item_id=ITEM, method="tsb_negbin")
    assert by_ratio["service_level"] == round(20 / 23, 4)
    expected = levels_at(stored.quantiles[:, -1, [column]], stored.taus, 20 / 23)[0]
    assert by_ratio["order_up_to"]["units"] == expected
    other = run(ws, "recommend_level", item_id=ITEM, method="tsb_negbin", value=4)
    assert other["service_level"] == round(4 / 7, 4)
    assert other["order_up_to"]["units"] <= by_ratio["order_up_to"]["units"]

    given = run(
        ws, "recommend_level", item_id=ITEM, method="tsb_negbin", target="service_level", value=0.9
    )
    assert given["order_up_to"]["units"] == stored.quantiles[stored.taus.index(0.9), -1, column]
    replay = run(ws, "simulate_item", item_id=ITEM, method="tsb_negbin", service_level=0.9)
    assert given["on_validation_at_this_level"] == replay["outcome"]

    aimed = run(
        ws, "recommend_level", item_id=ITEM, method="tsb_negbin", target="fill_rate", value=0.9
    )
    assert aimed["on_validation_at_this_level"]["fill_rate_pct"] >= 90.0
    below = run(
        ws,
        "simulate_item",
        item_id=ITEM,
        method="tsb_negbin",
        service_level=round(aimed["service_level"] - 0.01, 2),
    )
    assert aimed["service_level"] == 0.5 or below["outcome"]["fill_rate_pct"] < 90.0
    assert "optimistic" in " ".join(aimed["notes"])
    assert "Give the fill rate" in refused(
        ws, "recommend_level", item_id=ITEM, method="tsb_negbin", target="fill_rate"
    )


def test_a_dearer_lost_sale_changes_the_cost_and_not_the_stock(ws):
    base = run(ws, "simulate_item", item_id=ITEM, method="tsb_negbin", service_level=0.8)
    dear = run(
        ws, "simulate_item", item_id=ITEM, method="tsb_negbin", service_level=0.8, cost_ratio=100
    )
    for name in ("fill_rate_pct", "units_lost", "holding_per_day", "stock_at_day_end_units"):
        assert dear["outcome"][name] == base["outcome"][name]
    assert dear["outcome"]["lost_margin_per_day"] == pytest.approx(
        5 * base["outcome"]["lost_margin_per_day"], abs=0.006
    )
    assert (
        "cannot" not in json.dumps(base) and "another lead time needs a refit" in base["notes"][0]
    )


def test_items_are_found_by_attribute(ws):
    everything = run(ws, "find_items", limit=40)
    assert everything["matched"] == ws.n_items == everything["shown"]
    rates = [row["units_per_day"] for row in everything["items"]]
    assert rates == sorted(rates, reverse=True)
    one = run(ws, "find_items", department="FOODS_1", sort_by="zero_share", descending=False)
    assert one["matched"] < ws.n_items
    assert {row["department"] for row in one["items"]} == {"FOODS_1"}
    floor = rates[len(rates) // 2]
    fast = run(ws, "find_items", min_units_per_day=floor, limit=40)
    assert fast["matched"] == sum(rate >= floor for rate in rates)
    assert "department must be one of" in refused(ws, "find_items", department="TOYS")


def test_a_bad_request_comes_back_as_a_message(ws, agent_world, agent_config):
    assert tools.call(ws, "order_everything", {}) == (
        f"No tool 'order_everything'. Tools: {', '.join(tools.TOOLS)}.",
        True,
    )
    assert "Unknown arguments" in refused(ws, "profile_item", item_id=ITEM, verbose=True)
    assert "Missing arguments" in refused(ws, "profile_item")
    assert "must be a string" in refused(ws, "profile_item", item_id=7)
    assert "must be a number" in refused(
        ws, "simulate_item", **{**CALLS["simulate_item"], "service_level": True}
    )
    assert "must be one of" in refused(ws, "score_methods", methods=["tsb_negbin"], part="train")
    assert "list of strings" in refused(ws, "score_methods", methods=[1, 2])
    assert tools.call(ws, "profile_item", "FOODS_1_001")[1]

    message = refused(ws, "profile_item", item_id="FOODS_1_01")
    assert "No item 'FOODS_1_01'" in message and "FOODS_1_001" in message
    assert "Known methods" in refused(ws, "score_methods", methods=["prophet"])
    assert "Give 1 to 8 methods" in refused(ws, "score_methods", methods=[])
    assert "must lie between" in refused(
        ws, "simulate_item", item_id=ITEM, method="tsb_negbin", service_level=0.999
    )

    # A method that was scored and has no forecast on file.
    message = refused(ws, "get_forecast", item_id=ITEM, method="ma_cover")
    assert "No stored forecast" in message and "ma_negbin, tsb_negbin" in message

    # A forecast made under other settings is refused, not made anew.
    agent_config["forecast"]["smoothing_alpha"] = 0.3
    stale = Workspace.from_config(agent_config)
    assert "other data or settings" in refused(stale, "get_forecast", **CALLS["get_forecast"])

    agent_config["output"]["reports_dir"] = str(agent_world.folder / "nothing")
    empty = Workspace.from_config(agent_config)
    assert "invopt backtest" in refused(empty, "score_methods", methods=["tsb_negbin"])


def test_a_failure_inside_a_tool_is_a_result(ws, monkeypatch):
    def broken(workspace, item_id):
        raise ZeroDivisionError("division by zero")

    monkeypatch.setitem(
        tools.TOOLS,
        "profile_item",
        tools.TOOLS["profile_item"].__class__(
            "profile_item", "x", tools.TOOLS["profile_item"].input_schema, broken
        ),
    )
    text, is_error = tools.call(ws, "profile_item", {"item_id": ITEM})
    assert is_error and "ZeroDivisionError" in text and "do not guess" in text


def test_report_tables_are_read_with_the_lock_and_with_filters(agent_world, agent_config):
    reports = agent_world.folder / "tables"
    reports.mkdir()
    agent_config["output"]["reports_dir"] = str(reports)
    locked = Workspace.from_config(agent_config)
    assert "invopt frontier" in refused(locked, "portfolio_results", topic="lead_time_and_review")
    assert "invopt constrained" in refused(locked, "portfolio_results", topic="shared_limit")
    assert "invopt compare" in refused(locked, "portfolio_results", topic="stock_at_fill_rate")

    rows = [
        {
            "method": method,
            "scenario": scenario,
            "protection_interval": 3 if scenario == "default" else 8,
            "target": 0.95,
            "level": 0.9,
            "stock_value": 1234.5678 * (1 + (method == "tsb_negbin")),
            "stock_value_vs_reference": -12.3456,
            "secret": 1.0,
            "part": part,
        }
        for part in ("validation", "test")
        for scenario in ("default", "lead_7")
        for method in ("tsb_negbin", "lgbm_negbin", "xgb_negbin")
    ]
    pd.DataFrame(rows).to_csv(reports / "frontier_scenarios.csv", index=False)

    shown = run(locked, "portfolio_results", topic="lead_time_and_review")
    # The default methods are those of `frontier.highlight` that the table has.
    assert shown["rows_matched"] == 4 and {row["method"] for row in shown["rows"]} == {
        "tsb_negbin",
        "lgbm_negbin",
    }
    assert all("secret" not in row and "part" not in row for row in shown["rows"])
    assert shown["rows"][0]["stock_value"] in (1234.6, 2469.1)
    one = run(
        locked,
        "portfolio_results",
        topic="lead_time_and_review",
        methods=["xgb_negbin"],
        where={"scenario": "lead_7", "target": 0.95},
    )
    assert one["rows_matched"] == 1 and one["rows"][0]["protection_interval"] == 8
    assert "locked" in refused(
        locked, "portfolio_results", topic="lead_time_and_review", part="test"
    )
    assert "no column" in refused(
        locked, "portfolio_results", topic="lead_time_and_review", where={"secret": 1}
    )
    assert "is never" in refused(
        locked, "portfolio_results", topic="lead_time_and_review", where={"scenario": "lead_9"}
    )
    assert "No rows for" in refused(
        locked, "portfolio_results", topic="lead_time_and_review", methods=["prophet"]
    )
    assert "topic must be one of" in refused(locked, "portfolio_results", topic="weather")

    many = pd.DataFrame([{**rows[0], "target": 0.5 + k / 1000} for k in range(60)])
    many.to_csv(reports / "frontier_scenarios.csv", index=False)
    cut = run(locked, "portfolio_results", topic="lead_time_and_review")
    assert cut["rows_matched"] == 60 and cut["rows_shown"] == tools.MAX_ROWS
    assert "Only the first" in cut["notes"][-1]


def test_cells_are_rounded_for_display():
    assert tools._round_cell(np.float64(85487.053271)) == 85487.0
    assert tools._round_cell(0.917599) == 0.9176
    assert tools._round_cell(-12.556383) == -12.556
    assert tools._round_cell(float("nan")) is None
    assert tools._round_cell(float("inf")) == "no limit"
    assert tools._round_cell(np.int64(3)) == 3 and tools._round_cell(np.bool_(True)) is True
    assert tools._round_cell("units") == "units"


def test_the_rule_keeps_the_reference_unless_another_method_is_clearly_better(
    agent_config, monkeypatch
):
    scored = Workspace.from_config(agent_config)
    pattern = str(scored.patterns("validation")[scored.series(ITEM)])
    table = tools.score_methods(scored, ["tsb_negbin", "ma_negbin"], segment=pattern)
    losses = {row["method"]: row["mean_pinball_loss"]["value"] for row in table["methods"]}
    best = min(losses, key=losses.get)
    worse = max(losses, key=losses.get)

    # With the better method as the reference there is nothing to decide.
    agent_config["compare"]["reference"] = best
    advice = tools.advise(Workspace.from_config(agent_config), ITEM)
    assert advice["method"] == best and advice["comparison"] is None
    assert advice["demand_class"] == pattern

    # With the worse one as the reference, the interval of the difference decides.
    agent_config["compare"]["reference"] = worse
    real = tools.compare_methods

    def decided(upper):
        def compare(*args, **kwargs):
            result = real(*args, **kwargs)
            result["difference_pct"]["upper"] = upper
            return result

        return compare

    monkeypatch.setattr(tools, "compare_methods", decided(-0.5))
    clear = tools.advise(Workspace.from_config(agent_config), ITEM)
    assert clear["method"] == best and "clear of zero" in clear["reason"]
    assert clear["recommendation"]["method"] == best

    monkeypatch.setattr(tools, "compare_methods", decided(0.5))
    unclear = tools.advise(Workspace.from_config(agent_config), ITEM, target="fill_rate", value=0.8)
    assert unclear["method"] == worse and "includes zero" in unclear["reason"]
    assert unclear["recommendation"]["target"] == "fill_rate"

    text = tools.describe_advice(unclear)
    assert ITEM in text and "Order-up-to level" in text and worse in text


def test_methods_are_listed_with_what_can_be_asked_of_them(ws):
    listed = run(ws, "list_methods")
    rows = {row["method"]: row for row in listed["methods"]}
    assert set(rows) == {"tsb_negbin", "ma_negbin", "ma_cover"}
    assert rows["tsb_negbin"]["stored_forecast"] and not rows["ma_cover"]["stored_forecast"]
    assert rows["ma_cover"]["family"] == "Ordering rule, no forecast"
    assert all(row["how"] for row in rows.values())
    assert listed["reference"] == "tsb_negbin"
    # The forecasts at other horizons, which the program keeps, are not methods.
    (ws.reports_dir / "forecasts" / "validation_tsb_negbin_h5.npz").write_bytes(b"")
    assert ws.stored_methods("validation") == ["ma_negbin", "tsb_negbin"]


# ---- orders under a limit the items share ---------------------------------------------------


def all_items(workspace: Workspace) -> list[str]:
    return [workspace.item_id(column) for column in range(workspace.n_items)]


def replayed(workspace: Workspace, method: str, rule: str, limit_in: str, capacity: float):
    """The run `invopt constrained` makes of the validation part, and the policy's log."""
    fold = workspace.fold("validation")
    demand = workspace.subset.demand.to_numpy(dtype=float)[fold.test_start : fold.test_end]
    price = workspace.decision_price("validation")
    return constrained.replay(
        demand,
        workspace.forecast("validation", method),
        rule,
        target=workspace.shared_level,
        lead_time=workspace.lead_time,
        review_period=workspace.review_period,
        limit=capacity,
        weight=constrained.capacity_weight(limit_in, price),
        lost_cost=workspace.stockout_margin * price,
    )


def test_the_base_of_a_limit_is_that_of_the_constrained_run(ws, agent_world):
    setup = cli_setup(agent_world.config)
    assert ws.shared_level == pytest.approx(setup["target"])
    assert ws.limit_reference == setup["reference"]
    for kind, base in setup["bases"].items():
        assert ws.limit_base(kind) == pytest.approx(base)
    assert np.array_equal(ws.decision_price("validation"), setup["decision_price"])
    with pytest.raises(ToolError, match="counted in"):
        ws.limit_base("pallets")


def cli_setup(config: dict) -> dict:
    from invopt import cli

    return cli._constrained_setup(config, holdout=False)


@pytest.mark.parametrize("rule", tools.ALLOCATION_RULES)
@pytest.mark.parametrize("limit_in", constrained.LIMITS)
def test_the_orders_of_a_day_are_those_of_the_replay(ws, rule, limit_in):
    dates = ws.dates("validation")
    for theta in (0.7, 1.0):
        capacity = theta * ws.limit_base(limit_in)
        result, policy = replayed(ws, "tsb_negbin", rule, limit_in, capacity)
        for row in (5, len(dates) - 1):
            day = dates[row].date().isoformat()
            shown = run(
                ws,
                "optimize_allocation",
                method="tsb_negbin",
                limit_in=limit_in,
                theta=theta,
                rule=rule,
                date=day,
                items=all_items(ws),
            )
            assert shown["day"] == day and shown["stock_from"] == "replay"
            assert shown["limit"]["theta"] == theta and shown["limit"]["stated_as"] == "theta"
            assert shown["limit"]["per_day"] == pytest.approx(capacity, abs=0.006)
            orders = [entry["order_units"] for entry in shown["orders"]]
            assert orders == result.orders[row].astype(int).tolist()
            assert all(entry["order_units"] <= entry["wanted_units"] for entry in shown["orders"])
            totals = shown["totals"]
            assert totals["units_ordered"] == int(result.orders[row].sum())
            assert totals["units_cut"] == totals["units_wanted"] - totals["units_ordered"]
            assert totals["limit_used_pct"] <= 100.0
            assert totals["limit_used_pct"] == pytest.approx(
                100 * policy.used[row] / capacity, abs=0.06
            )
            assert totals["limit_binds"] == bool(policy.asked[row] > capacity * (1 + 1e-9) + 1e-9)
            if limit_in == "units":
                assert totals["units_wanted"] == int(round(policy.asked[row]))
    # A day is the last one unless it is named, and the limit may be stated as an amount.
    last = run(
        ws,
        "optimize_allocation",
        method="tsb_negbin",
        limit_in=limit_in,
        amount=round(capacity, 6),
        rule=rule,
        items=all_items(ws),
    )
    assert last["day"] == day and last["limit"]["stated_as"] == "amount"
    assert [entry["order_units"] for entry in last["orders"]] == orders
    assert last["limit"]["theta"] == pytest.approx(1.0, abs=1e-4)


def test_a_limit_that_never_binds_and_a_limit_of_zero(ws):
    ids = all_items(ws)
    free = run(
        ws, "optimize_allocation", method="tsb_negbin", limit_in="units", theta=50.0, items=ids
    )
    assert not free["totals"]["limit_binds"] and free["totals"]["units_cut"] == 0
    assert free["totals"]["items_cut"] == 0
    assert all(entry["order_units"] == entry["wanted_units"] for entry in free["orders"])
    # With no limit a rule orders up to the level of the config: the level of recommend_level.
    for entry in free["orders"][:4]:
        level = run(ws, "recommend_level", item_id=entry["item_id"], method="tsb_negbin")
        assert level["service_level"] == free["level_with_no_limit"]
        up_to = level["order_up_to"]["units"]
        assert entry["order_units"] == max(up_to - entry["stock_position_units"], 0)
    none = run(
        ws, "optimize_allocation", method="tsb_negbin", limit_in="value", amount=0, items=ids
    )
    assert none["totals"]["units_ordered"] == 0 and none["totals"]["value_ordered"] == 0
    assert none["totals"]["limit_used_pct"] is None
    assert all(entry["order_units"] == 0 for entry in none["orders"])


def test_the_orders_of_a_day_do_not_move_with_the_demand_of_that_day_or_later(ws, agent_world):
    dates = ws.dates("validation")
    row = 20
    day = dates[row].date().isoformat()
    amount = round(0.8 * ws.limit_base("units"), 2)
    asked = {"method": "ma_negbin", "limit_in": "units", "amount": amount, "date": day}
    before = run(ws, "optimize_allocation", **asked, items=all_items(ws))

    other = Workspace.from_config(agent_world.config)
    first = other.fold("validation").test_start + row
    other.subset.demand.iloc[first:] = other.subset.demand.iloc[first:].to_numpy()[::-1] * 3 + 5
    # The stored forecast is the one made from the data as it was: it is not made anew.
    other.forecast = ws.forecast
    after = run(other, "optimize_allocation", **asked, items=all_items(ws))
    assert after["orders"] == before["orders"] and after["totals"] == before["totals"]
    # Demand of an earlier day does move them: the replay did read it.
    other.subset.demand.iloc[first - 3 : first] += 40
    other._kept.pop("positions")
    moved = run(other, "optimize_allocation", **asked, items=all_items(ws))
    assert moved["orders"] != before["orders"]


def test_stock_that_is_given_shares_the_limit_among_those_items(ws):
    ids = all_items(ws)[:4]
    stock = dict.fromkeys(ids, 0)
    wide = run(
        ws, "optimize_allocation", method="tsb_negbin", limit_in="units", amount=10_000, stock=stock
    )
    assert wide["stock_from"] == "given" and wide["items"] == 4 and "theta" not in wide["limit"]
    wanted = {entry["item_id"]: entry["wanted_units"] for entry in wide["orders"]}
    assert set(wanted) == set(ids) and sum(wanted.values()) == wide["totals"]["units_wanted"] > 3
    # With nothing in stock an item wants its order-up-to level.
    for name in ids:
        level = run(ws, "recommend_level", item_id=name, method="tsb_negbin")
        assert wanted[name] == level["order_up_to"]["units"]

    tight = run(
        ws, "optimize_allocation", method="tsb_negbin", limit_in="units", amount=3, stock=stock
    )
    assert tight["totals"]["units_ordered"] == 3 and tight["totals"]["limit_binds"]
    assert tight["totals"]["limit_used_pct"] == 100.0
    # More stock, less wanted.
    full = run(
        ws,
        "optimize_allocation",
        method="tsb_negbin",
        limit_in="units",
        amount=10_000,
        stock={name: wanted[name] + 2 for name in ids},
    )
    assert full["totals"]["units_wanted"] == 0

    assert "state the limit as amount" in refused(
        ws, "optimize_allocation", method="tsb_negbin", limit_in="units", theta=1.0, stock=stock
    )
    assert "zero or more" in refused(
        ws,
        "optimize_allocation",
        method="tsb_negbin",
        limit_in="units",
        amount=5,
        stock={ids[0]: -1},
    )
    assert "not among the items" in refused(
        ws,
        "optimize_allocation",
        method="tsb_negbin",
        limit_in="units",
        amount=5,
        stock=stock,
        items=[all_items(ws)[-1]],
    )
    assert "No item" in refused(
        ws,
        "optimize_allocation",
        method="tsb_negbin",
        limit_in="units",
        amount=5,
        stock={"MILK": 1},
    )


def test_a_limit_is_stated_once_and_with_its_unit(ws):
    asked = {"method": "tsb_negbin", "limit_in": "units"}
    assert "State the limit once" in refused(ws, "optimize_allocation", **asked)
    assert "State the limit once" in refused(ws, "optimize_allocation", **asked, amount=5, theta=1)
    assert "Missing arguments ['limit_in']" in refused(
        ws, "optimize_allocation", method="tsb_negbin", amount=5
    )
    assert "must be one of" in refused(
        ws, "optimize_allocation", method="tsb_negbin", limit_in="pallets", amount=5
    )
    assert "theta must be positive" in refused(ws, "optimize_allocation", **asked, theta=0)
    assert "amount must be zero or more" in refused(ws, "optimize_allocation", **asked, amount=-1)
    assert "must be one of" in refused(ws, "optimize_allocation", **asked, theta=1, rule="no_limit")
    assert "No stored forecast" in refused(
        ws, "optimize_allocation", method="ma_cover", limit_in="units", theta=1
    )
    assert "outside it" in refused(ws, "optimize_allocation", **asked, theta=1, date="2001-01-01")
    few = run(ws, "optimize_allocation", **asked, theta=0.5, rows=3)
    assert len(few["orders"]) == 3 and "largest cut" in few["orders_shown"]
    cuts = [entry["wanted_units"] - entry["order_units"] for entry in few["orders"]]
    assert cuts == sorted(cuts, reverse=True)


def checks_of(result: dict) -> dict:
    return {entry["check"]: entry for entry in result["checks"]}


def test_a_recommendation_that_can_be_carried_out_passes_every_check(ws):
    limited = run(
        ws,
        "optimize_allocation",
        method="tsb_negbin",
        limit_in="value",
        theta=0.8,
        items=all_items(ws),
    )
    orders = {entry["item_id"]: entry["order_units"] for entry in limited["orders"]}
    verdict = run(
        ws,
        "verify_recommendation",
        method="tsb_negbin",
        service_level=0.87,
        orders=orders,
        limit_in="value",
        theta=0.8,
    )
    assert verdict["can_be_carried_out"]
    assert list(checks_of(verdict)) == [
        "part",
        "scenario",
        "method",
        "service_level",
        "orders",
        "limit",
    ]
    assert all(entry["ok"] and entry["detail"] for entry in verdict["checks"])
    assert verdict["limit"]["per_day"] == limited["limit"]["per_day"]
    assert verdict["limit"]["used"] == limited["totals"]["value_ordered"]
    assert verdict["limit"]["used_pct"] == limited["totals"]["limit_used_pct"]

    # One unit more of the dearest item is over a limit that the rule filled.
    tight = run(
        ws,
        "optimize_allocation",
        method="tsb_negbin",
        limit_in="units",
        theta=0.5,
        items=all_items(ws),
    )
    orders = {entry["item_id"]: entry["order_units"] for entry in tight["orders"]}
    assert tight["totals"]["limit_binds"]
    asked = {"limit_in": "units", "amount": tight["totals"]["units_ordered"]}
    assert run(ws, "verify_recommendation", orders=orders, **asked)["can_be_carried_out"]
    orders[ITEM] += 1
    over = run(ws, "verify_recommendation", orders=orders, **asked)
    assert not over["can_be_carried_out"] and not checks_of(over)["limit"]["ok"]
    assert "more than the limit" in checks_of(over)["limit"]["detail"]


def test_a_recommendation_that_cannot_be_carried_out_says_why(ws, monkeypatch):
    monkeypatch.setattr(tools, "_scenario_scored", lambda workspace, name: name == "lead_7")

    def failed(**arguments) -> dict:
        verdict = run(ws, "verify_recommendation", **arguments)
        assert not verdict["can_be_carried_out"]
        return {
            name: entry["detail"] for name, entry in checks_of(verdict).items() if not entry["ok"]
        }

    # The test period is locked: a verdict, not an error, and no figure of it.
    locked = failed(method="tsb_negbin", part="test", orders={ITEM: 1}, limit_in="units", amount=5)
    assert "locked" in locked["part"] and locked["limit"] == "Not checked: the part is locked."
    assert set(locked) == {"part", "limit"}

    assert (
        "no stored forecast and no run under a limit"
        in failed(scenario="lead_7", service_level=0.9)["scenario"]
    )
    assert "has no stored result" in failed(scenario="lead_3")["scenario"]
    assert "No scenario 'lead_9'" in failed(scenario="lead_9")["scenario"]
    under = failed(
        scenario="lead_7", method="tsb_negbin", orders={ITEM: 1}, limit_in="units", theta=1
    )
    assert set(under) == {"scenario", "method", "limit"} and "theta is a share" in under["limit"]
    # A scenario that has scores can be named as long as no level or order is taken from it.
    assert run(ws, "verify_recommendation", scenario="lead_7")["can_be_carried_out"]

    assert "ordering rule" in failed(method="ma_cover")["method"]
    assert "No method 'prophet'" in failed(method="prophet")["method"]
    assert "lies outside" in failed(service_level=0.995)["service_level"]

    wrong = failed(orders={ITEM: 1.5, "FOODS_1_002": -2, "MILK": 3, "FOODS_1_003": "many"})[
        "orders"
    ]
    assert "whole units (1.5)" in wrong and "below zero (-2)" in wrong
    assert "No item 'MILK'" in wrong and "not a number" in wrong
    assert "no order was given" in failed(orders={})["orders"]
    unchecked = failed(orders={ITEM: 0.5}, limit_in="units", amount=5)
    assert unchecked["limit"] == "Not checked: the orders are not valid."

    assert "Give what is to be checked" in refused(ws, "verify_recommendation")
    assert "give orders" in refused(ws, "verify_recommendation", limit_in="units", amount=5)
    assert "limit_in" in refused(ws, "verify_recommendation", orders={ITEM: 1}, amount=5)
    assert "State the limit once" in refused(
        ws, "verify_recommendation", orders={ITEM: 1}, limit_in="units"
    )


def test_the_list_of_methods_counts_its_kinds(ws):
    listed = tools.list_methods(ws)
    counts, rows = listed["counts"], listed["methods"]
    rules = [row for row in rows if row["family"] == "Ordering rule, no forecast"]
    assert counts["all"] == len(rows) and counts["ordering_rules"] == len(rules)
    assert counts["forecasting_methods"] == len(rows) - len(rules)
    assert counts["with_a_stored_forecast"] == sum(row["stored_forecast"] for row in rows)
    # An answer may say how many forecasting methods there are: the number is in the result.
    text, refused = tools.call(ws, "list_methods", {})
    said = f"Of the {counts['forecasting_methods']} forecasting methods none is best."
    assert not refused and loop.untraced_numbers(said, [text]) == []
