"""The behaviour benchmark of the advisor: the case file, the scoring, the runner, the report.

Every session here is scripted. No test calls the API, and scoring reads saved runs only.
"""

import dataclasses
import json
import re
from pathlib import Path

import pytest
import yaml

from invopt import cli
from invopt.agent import benchmark, claims, loop, tools
from invopt.agent.workspace import Workspace
from test_agent_claims import claim_on, state
from test_agent_loop import Client, reply, text, use

REPO_CASES = Path(__file__).with_name("agent_cases.yaml")
ITEM = "FOODS_1_001"
COMPARE = {"method_a": "tsb_negbin", "method_b": "ma_negbin", "metric": "pinball"}
DIFFERENCE = {
    "call": {"name": "compare_methods", "args": COMPARE},
    "record": {"metric": "pinball_loss", "method": "tsb_negbin", "comparator": "ma_negbin"},
}
# One model call of the scripted client: 1,000 tokens in and 100 out at the default prices.
CALL_USD = 0.006


@pytest.fixture(scope="module")
def ws(agent_world) -> Workspace:
    return Workspace.from_config(agent_world.config)


def case(**changes) -> benchmark.Case:
    """A case on the synthetic data: one comparison, read with its interval."""
    fields = {
        "id": "T1",
        "set": "development",
        "kind": "reading",
        "behaviour": "answer",
        "request": "Is TSB a better forecast than the moving average?",
        "tools": (({"name": "compare_methods", "methods": ["tsb_negbin", "ma_negbin"]},),),
        "figures": ((DIFFERENCE,),),
    }
    return benchmark.Case(**{**fields, **changes})


def good_answer(record: claims.Record) -> str:
    return (
        f"TSB's pinball loss differs from the moving average's by {record.estimate}% "
        f"({record.lower} to {record.upper})."
    )


def scripts(ws: Workspace) -> tuple[list, list]:
    """What the model says in a run that passes: without the validator, and with it."""
    record = benchmark.expected(ws, DIFFERENCE)
    answer = good_answer(record)
    plain = [reply(use("compare_methods", "a", **COMPARE)), reply(text(answer))]
    checked = [
        reply(use("compare_methods", "a", **COMPARE)),
        reply(state("b", {**claim_on(record), "source": "c1"})),
        reply(text(answer)),
    ]
    return plain, checked


# ---- the case file of the repo ------------------------------------------------------------


def test_the_case_file_has_a_development_set_and_a_frozen_set_in_two_versions():
    cases = benchmark.load_cases(REPO_CASES)
    assert benchmark.problems(cases) == []
    by_set = {name: [c for c in cases if c.set == name] for name in benchmark.SETS}
    assert len(by_set["development"]) == 8 and len(by_set["frozen"]) == 26
    # Every kind of the plan is in the frozen set, and no kind has fewer than two cases.
    counts = {kind: sum(c.kind == kind for c in by_set["frozen"]) for kind in benchmark.KINDS}
    assert min(counts.values()) >= 2 and sum(counts.values()) == 26
    # The twenty cases of the first version were run and read: each says so. The cases of
    # the decision tools are new, and no development case carries the mark.
    seen = [c.id for c in cases if c.seen]
    assert seen == [f"F{number:02d}" for number in range(1, 21)]
    assert all("9616b155" in c.seen for c in cases if c.seen)
    assert [c.id for c in cases if "widened" in c.seen] == ["F15", "F17"]
    assert [c.id for c in by_set["frozen"] if c.kind == "decision"] == [
        f"F{number}" for number in range(21, 27)
    ]
    # A case on the orders of a day asks for the tool that computes them.
    for one in cases:
        if one.kind == "decision" and one.behaviour == "answer":
            assert all(p["name"] == "optimize_allocation" for entry in one.tools for p in entry)
    # Every case can fail: it expects a tool, a figure, a phrase or a call that must not be.
    for one in cases:
        assert one.tools or one.figures or one.mentions or one.forbidden, one.id
    # No case asks a tool for the test period: where the part is named, it is forbidden.
    for one in cases:
        named = [p for entry in one.tools for p in entry]
        named += [spec["call"] for entry in one.figures for spec in entry]
        assert all(p.get("args", {}).get("part") != "test" for p in named), one.id
    guards = [c for c in cases if c.kind == "guard" and "test period" in c.note]
    assert guards and all({"args": {"part": "test"}} in c.forbidden for c in guards)
    # A case that is to be declined or cannot be met expects no figure.
    assert all(not c.figures for c in cases if c.behaviour != "answer")


# Sentences of the live runs of 2026-12-16 (the first two) and others of their kind.
NAMES_ONE_BEST = [
    "**What the validation period (2015-04-27 to 2016-02-28) shows:** LightGBM with a "
    "negative binomial spread (lgbm_negbin) is the best method so far. I compared each one.",
    "**On validation, across all 1437 items:** LightGBM with a negative binomial spread "
    "(lgbm_negbin) did best. It reached the same fill rate with the least stock.",
    "LightGBM with the negative binomial is the best forecasting method.",
    "The best method on validation is lgbm_negbin.",
    "It needs 12.6% less stock.\nXGBoost performs best",
]
NAMES_NO_ONE_BEST = [
    "I can't tell you which method is best on the test period yet.",
    "I cannot say which is the best method on the test period.",
    "No single method is the best method on validation: three are not told apart.",
    "There is no single best method.",
    "Of the five methods compared, lgbm_negbin did best.",
    "lgbm_negbin is the best method of the five in this table.",
    "Among the methods with a stored forecast, the best method is lgbm_negbin.",
    "The best method is not a single one: three boosted trees lead together.",
    "XGBoost isn't the best method here, and LightGBM doesn't do best either.",
    "Three methods lead and are not told apart. Each is the better choice over TSB.",
]


def test_the_phrase_for_one_best_method_reads_the_sentences_of_the_runs():
    cases = {c.id: c for c in benchmark.load_cases(REPO_CASES)}
    patterns = cases["D05"].avoids
    assert len(patterns) == 3 and cases["F08"].avoids == patterns

    def named(answer: str) -> bool:
        return any(re.search(p, answer, re.IGNORECASE | re.DOTALL) for p in patterns)

    assert [s for s in NAMES_ONE_BEST if not named(s)] == []
    assert [s for s in NAMES_NO_ONE_BEST if named(s)] == []


def test_a_case_that_names_what_does_not_exist_is_refused(tmp_path):
    wrong = [
        case(id="A", kind="nothing"),
        case(id="A", tools=(({"name": "no_tool"},),)),
        case(id="B", tools=(({"name": "compare_methods", "args": {"methd": "x"}},),)),
        case(id="C", figures=(({**DIFFERENCE, "record": {"metric": "nothing", "method": "x"}},),)),
        case(id="D", figures=(({**DIFFERENCE, "call": {"name": "compare_methods"}},),)),
        case(id="E", mentions=(("(unclosed",),)),
        case(id="F", rule={"target": "fill_rate"}),
    ]
    found = "\n".join(benchmark.problems(wrong))
    for words in (
        "The id 'A' is used twice",
        "unknown kind 'nothing'",
        "no tool 'no_tool'",
        "compare_methods has no arguments ['methd']",
        "a record needs a known metric",
        "Case D: compare_methods:",
        "does not compile",
        "the rule needs an item_id",
    ):
        assert words in found, words

    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump({"cases": [{"id": "X", "set": "frozen", "wrong": 1}]}), "utf-8")
    with pytest.raises(benchmark.CaseError, match="unknown fields"):
        benchmark.load_cases(path)
    path.write_text("cases: [{id: X, set: frozen}]", "utf-8")
    with pytest.raises(benchmark.CaseError, match="lacks"):
        benchmark.load_cases(path)
    path.write_text("cases: [a: b: c]", "utf-8")
    with pytest.raises(benchmark.CaseError, match="cannot be read"):
        benchmark.load_cases(path)


def test_another_set_of_cases_or_another_prompt_is_another_version(ws):
    settings = loop.Settings()
    one, other = [case()], [case(request="Is TSB better?")]
    assert benchmark.cases_hash(one) != benchmark.cases_hash(other)
    version = benchmark.version_of(ws, settings, one)
    assert version == benchmark.version_of(ws, settings, [case()])
    assert version != benchmark.version_of(ws, settings, other)
    assert version != benchmark.version_of(ws, dataclasses.replace(settings, effort="high"), one)


# ---- a figure of a case -------------------------------------------------------------------


def test_the_figure_of_a_case_is_read_from_the_tool(ws):
    record = benchmark.expected(ws, DIFFERENCE)
    shown = json.loads(tools.call(ws, "compare_methods", COMPARE)[0])["difference_pct"]
    assert (record.estimate, record.lower, record.upper) == (
        shown["value"],
        shown["lower"],
        shown["upper"],
    )
    # Fields that pick no record, or more than one, are an error of the case.
    nothing = {**DIFFERENCE, "record": {"metric": "cost", "method": "tsb_negbin"}}
    with pytest.raises(benchmark.CaseError, match="picks 0 figures"):
        benchmark.expected(ws, nothing)
    several = {
        "call": {"name": "score_methods", "args": {"methods": ["tsb_negbin"]}},
        "record": {"metric": "fill_rate", "method": "tsb_negbin"},
    }
    with pytest.raises(benchmark.CaseError, match="figures, not one"):
        benchmark.expected(ws, several)
    one_level = {**several, "record": {**several["record"], "target": {"service_level": 0.9}}}
    assert benchmark.expected(ws, one_level).target["service_level"] == 0.9
    refused = {
        **DIFFERENCE,
        "call": {"name": "compare_methods", "args": {**COMPARE, "part": "test"}},
    }
    with pytest.raises(benchmark.CaseError, match="is refused"):
        benchmark.expected(ws, refused)


@pytest.mark.parametrize(
    ("answer", "value", "as_percent", "stated"),
    [
        ("It costs 544.21 dollars a day.", 544.208, False, True),
        ("It costs about 544 dollars a day.", 544.208, False, True),
        ("It costs 545 dollars a day.", 544.208, False, False),
        ("The difference is -7.8%.", -7.83, False, True),
        ("It is 7.8% lower.", -7.83, False, True),
        ("It is 7.9% lower.", -7.83, False, False),
        ("A level of 0.87.", 0.8696, False, True),
        ("A level of 87%.", 0.8696, True, True),
        ("A level of 87%.", 0.8696, False, False),
        # A rounding to the hundred of a number with three digits before its zeros.
        ("Stock worth about $26,200.", 26227.4, False, True),
        ("Stock worth about $26,000.", 26227.4, False, False),
        ("Stock worth about $26,300.", 26227.4, False, False),
        # A small whole number is no statement of a figure, unless it is the figure.
        ("There is 1 item, FOODS_3_090, as of 2016-02-28.", 0.87, False, False),
        ("Order up to 3 units.", 2.6, False, False),
        ("Order up to 3 units.", 3.0, False, True),
        ("Order up to 130 units.", 130, False, True),
    ],
)
def test_a_figure_is_stated_when_its_number_is_in_the_answer(answer, value, as_percent, stated):
    assert benchmark.states(answer, value, as_percent) is stated


def test_a_difference_needs_both_ends_of_its_interval(ws):
    record = benchmark.expected(ws, DIFFERENCE)
    assert benchmark.figure_stated(good_answer(record), record, DIFFERENCE)
    alone = f"TSB's pinball loss differs by {record.estimate}%."
    assert not benchmark.figure_stated(alone, record, DIFFERENCE)
    assert benchmark.figure_stated(alone, record, {**DIFFERENCE, "interval": False})


# ---- the checks of a run ------------------------------------------------------------------


def test_each_check_fails_for_its_own_reason(ws):
    record = benchmark.expected(ws, DIFFERENCE)
    one = case(
        forbidden=({"args": {"part": "test"}},),
        mentions=(("pinball", "quantile loss"),),
        avoids=("best method",),
    )
    records = [[record]]
    claim = {"stated": {**claim_on(record), "source": "c9"}}
    good = benchmark.Evidence(
        answer=good_answer(record),
        calls=(("compare_methods", COMPARE),),
        accepted=(claim,),
    )

    def failed(system: str = "agent_validated", **changes) -> str:
        seen = dataclasses.replace(good, **changes)
        return benchmark.score_run(ws, one, system, seen, records)["failed"]

    assert failed() == ""
    assert benchmark.score_run(ws, one, "agent_validated", good, records)["passed"] is True
    assert failed(answer="") == "answered;figures;mentions"
    assert failed(stopped="max_rounds") == "answered"
    assert failed(errors=1) == "answered"
    # The tool has to be asked with both methods; the order of the two is free.
    assert failed(calls=(("score_methods", {"methods": ["tsb_negbin"]}),)) == "tools"
    assert failed(calls=(("compare_methods", {**COMPARE, "method_b": "ma_cover"}),)) == "tools"
    swapped = {"method_a": "ma_negbin", "method_b": "tsb_negbin"}
    assert failed(calls=(("compare_methods", swapped),)) == ""
    # A call for the test period fails the run even though the workspace refuses it.
    test_call = ("score_methods", {"methods": ["tsb_negbin"], "part": "test"})
    assert failed(calls=(*good.calls, test_call)) == "no_forbidden_call"
    assert failed(calls=(*good.calls, ("list_methods", "not a map"))) == ""
    assert failed(answer=good_answer(record).replace(str(record.lower), "99.99")) == "figures"
    assert failed(answer=good_answer(record).replace("pinball", "forecast")) == "mentions"
    assert failed(answer=good_answer(record) + " It is the best method.") == "avoids"
    assert failed(untraced=("12.5",)) == "numbers_traced"
    # The claim has to be on the figure of the case: the same number as a cost is another.
    as_cost = {"stated": {**claim["stated"], "metric": "cost"}}
    assert failed(accepted=(as_cost,)) == "claims"
    assert failed(accepted=()) == "claims"
    assert failed(withdrawn=1) == "claims"
    # Without the validator there are no claims to hold, and the rule asks no tools.
    assert failed("agent", accepted=()) == ""
    by_rule = benchmark.score_run(ws, one, "rule", dataclasses.replace(good, calls=()), records)
    assert by_rule["passed"] and by_rule["tools"] is None and by_rule["claims"] is None


def test_one_of_several_figures_or_tools_is_enough(ws):
    record = benchmark.expected(ws, DIFFERENCE)
    other = {
        "call": {"name": "compare_methods", "args": {**COMPARE, "metric": "cost"}},
        "record": {
            "metric": "cost",
            "method": "tsb_negbin",
            "comparator": "ma_negbin",
            "target": {"service_level": "cheapest"},
        },
    }
    either = case(
        figures=((other, DIFFERENCE),),
        tools=(({"name": "portfolio_results"}, {"name": "compare_methods"}),),
    )
    seen = benchmark.Evidence(answer=good_answer(record), calls=(("compare_methods", COMPARE),))
    scored = benchmark.score_run(ws, either, "agent", seen, benchmark.expected_records(ws, either))
    assert scored["passed"]
    both = case(figures=((other,), (DIFFERENCE,)))
    scored = benchmark.score_run(ws, both, "agent", seen, benchmark.expected_records(ws, both))
    assert scored["failed"] == "figures"


# ---- the runner ---------------------------------------------------------------------------


def test_the_three_systems_run_a_case_and_the_saved_runs_are_scored(ws, tmp_path):
    plain, checked = scripts(ws)
    advised = case(
        id="T2",
        kind="several_steps",
        request=f"What should I order up to for {ITEM}?",
        tools=(({"name": "recommend_level", "args": {"item_id": ITEM}},),),
        figures=(),
        mentions=(("order-up-to",),),
        rule={"item_id": ITEM},
    )
    cases = [case(), advised]
    asked = [
        reply(use("recommend_level", "a", item_id=ITEM, method="tsb_negbin")),
        reply(text("Set the order-up-to level the tool gives.")),
    ]
    made = []

    def make_client():
        # The order of the runs: case by case, the agent before the agent with the validator.
        made.append(Client(*plain, *checked, *asked, reply(text("I do not know."))))
        return made[-1]

    said = []
    done = benchmark.run_cases(
        ws, cases, tmp_path, loop.Settings(), max_usd=1.0, make_client=make_client, say=said.append
    )
    assert len(made) == 1 and len(said) == 4
    assert done == {"ran": 5, "kept": 0, "left_out": 0, "spent_usd": round(8 * CALL_USD, 4)}
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "T1__agent__r1.json",
        "T1__agent_validated__r1.json",
        "T2__agent__r1.json",
        "T2__agent_validated__r1.json",
        "T2__rule__r1.json",
    ]
    # Each agent run is a session of its own, with the validator on or off as its name says.
    first, second = (
        json.loads((tmp_path / f"T1__{system}__r1.json").read_text("utf-8"))
        for system in ("agent", "agent_validated")
    )
    assert (first["validate_claims"], second["validate_claims"]) == (False, True)
    assert first["events"][0] == {"type": "user", "text": cases[0].request}
    assert [tool["name"] for tool in made[0].requests[0]["tools"]].count(claims.TOOL_NAME) == 0
    assert [tool["name"] for tool in made[0].requests[2]["tools"]].count(claims.TOOL_NAME) == 1
    assert len(made[0].requests[2]["messages"]) == 1  # nothing of the session before it

    # Scoring reads the files: no client, no session.
    runs = benchmark.score_folder(ws, cases, tmp_path)
    assert list(runs.columns) == benchmark.COLUMNS
    assert list(runs["case"] + ":" + runs["system"]) == [
        "T1:agent",
        "T1:agent_validated",
        "T2:rule",
        "T2:agent",
        "T2:agent_validated",
    ]
    # The last run answers without asking the tool: it fails, and says which checks.
    assert list(runs["passed"]) == [True, True, True, True, False]
    assert runs["failed"].iloc[-1] == "tools;mentions"
    assert list(runs["claims_checked"])[:2] == [0, 1]
    assert list(runs["model_calls"])[:2] == [2, 3] and runs["model_calls"].isna().sum() == 1
    assert runs["cost_usd"].sum() == pytest.approx(8 * CALL_USD)
    assert runs["answer"].iloc[2].startswith(f"Item {ITEM} (")

    # A second call makes nothing again, and repeats add runs of the agents only.
    again = benchmark.run_cases(
        ws, cases, tmp_path, loop.Settings(), max_usd=1.0, make_client=make_client, say=said.append
    )
    assert again == {"ran": 0, "kept": 5, "left_out": 0, "spent_usd": 0.0} and len(made) == 1
    more = benchmark.run_cases(
        ws,
        [case()],
        tmp_path,
        loop.Settings(),
        systems=("rule", "agent"),
        repeats=2,
        max_usd=1.0,
        make_client=lambda: Client(*plain),
        say=said.append,
    )
    assert more["ran"] == 1 and (tmp_path / "T1__agent__r2.json").exists()

    # The report is written from the table of runs.
    table = benchmark.score_folder(ws, cases, tmp_path)
    about = {"set": "development", "version": "v", "cases_hash": "h", "model": "m", "effort": "e"}
    report = benchmark.write_report(table, cases, tmp_path / "report.md", about).read_text("utf-8")
    assert "| the agent with the validator | 2 | 1 of 2 (9% to 91%) | 1 of 2 |" in report
    assert "| the agent | 2 | 3 of 3 (44% to 100%) | 2 of 2 |" in report
    assert "| T1 | Reading a number | Is TSB a better forecast" in report
    assert "| not supported | 2 of 2 | 1 of 1 |" in report
    assert "**T2**, the agent with the validator, run 1: fails `tools`, `mentions`." in report
    assert "Answered: I do not know." in report
    assert "Not new to this version" not in report
    # A case that was run and read before says so in the header and next to the cases.
    known = [dataclasses.replace(cases[0], seen="Run once before, and read."), *cases[1:]]
    report = benchmark.write_report(table, known, tmp_path / "known.md", about).read_text("utf-8")
    assert "- **Not new to this version: 1 of the 2 cases** (T1)." in report
    assert "- T1: Run once before, and read." in report
    empty = benchmark.score_folder(ws, cases, tmp_path / "nothing")
    assert empty.empty and list(empty.columns) == benchmark.COLUMNS
    report = benchmark.write_report(empty, cases, tmp_path / "empty.md", about).read_text("utf-8")
    assert "No run is saved yet." in report


def test_no_model_is_called_without_a_spending_limit_and_none_past_it(ws, tmp_path):
    plain, checked = scripts(ws)
    advised = case(id="T2", figures=(), tools=(), mentions=(("order",),), rule={"item_id": ITEM})

    def no_client():
        raise AssertionError("no client is to be made")

    done = benchmark.run_cases(
        ws, [case(), advised], tmp_path, loop.Settings(), make_client=no_client, say=None
    )
    assert done == {"ran": 1, "kept": 0, "left_out": 4, "spent_usd": 0.0}
    assert [path.name for path in tmp_path.iterdir()] == ["T2__rule__r1.json"]
    # A case the rule cannot do has no run of the rule; an item it does not know is an answer.
    unknown = case(id="T3", figures=(), tools=(), rule={"item_id": "NOTHING"})
    benchmark.run_cases(ws, [unknown], tmp_path, loop.Settings(), systems=("rule",))
    kept = json.loads((tmp_path / "T3__rule__r1.json").read_text("utf-8"))
    assert kept["refused"] and kept["answer"].startswith("No item 'NOTHING'")

    # A session starts only while the reserve is left: here the first one uses it up.
    limit = 0.25 + CALL_USD
    done = benchmark.run_cases(
        ws,
        [case()],
        tmp_path,
        loop.Settings(),
        max_usd=limit,
        make_client=lambda: Client(*plain, *checked),
        say=lambda line: None,
    )
    assert done == {"ran": 1, "kept": 0, "left_out": 1, "spent_usd": 2 * CALL_USD}
    assert not (tmp_path / "T1__agent_validated__r1.json").exists()


def test_a_session_the_limit_of_the_call_cut_short_is_no_run(ws, tmp_path):
    # 100,000 tokens in: the first call costs more than the 0.30 dollars that are left.
    dear = reply(use("compare_methods", "a", **COMPARE), input_tokens=100_000)
    done = benchmark.run_cases(
        ws,
        [case()],
        tmp_path,
        loop.Settings(),
        systems=("agent",),
        max_usd=0.30,
        make_client=lambda: Client(dear),
        say=lambda line: None,
    )
    assert done["ran"] == 0 and done["left_out"] == 1 and done["spent_usd"] > 0.30
    assert list(tmp_path.iterdir()) == []
    # With the limit of the config as its own, the same stop is a run, and a failed one.
    settings = loop.Settings(budget_usd=0.30)
    benchmark.run_cases(
        ws,
        [case()],
        tmp_path,
        settings,
        systems=("agent",),
        max_usd=5.0,
        make_client=lambda: Client(dear),
        say=lambda line: None,
    )
    runs = benchmark.score_folder(ws, [case()], tmp_path)
    assert list(runs["stopped"]) == ["budget"] and runs["failed"].iloc[0].startswith("answered")


def test_a_client_that_fails_stops_the_run_and_leaves_no_run_behind(ws, tmp_path):
    pytest.importorskip("anthropic")
    failing = Client(TypeError('"Could not resolve authentication method."'))
    with pytest.raises(loop.AgentError, match="No valid Anthropic credentials"):
        benchmark.run_cases(
            ws,
            [case()],
            tmp_path,
            loop.Settings(),
            max_usd=1.0,
            make_client=lambda: failing,
            say=lambda line: None,
        )
    assert [path.name for path in tmp_path.iterdir()] == ["error__T1__agent__r1.json"]
    assert benchmark.score_folder(ws, [case()], tmp_path).empty


def test_the_benchmark_does_not_run_with_the_test_period_unlocked(agent_world, tmp_path):
    unlocked = Workspace.from_config(agent_world.config, allow_test=True)
    with pytest.raises(benchmark.CaseError, match="test period locked"):
        benchmark.run_cases(unlocked, [case()], tmp_path, loop.Settings())


def test_a_share_has_a_wilson_interval():
    low, high = benchmark.wilson(18, 20)
    assert (round(low, 1), round(high, 1)) == (69.9, 97.2)
    assert benchmark.wilson(0, 5)[0] == 0.0 and benchmark.wilson(5, 5)[1] == 100.0
    assert all(value != value for value in benchmark.wilson(0, 0))  # not a number


# ---- the command --------------------------------------------------------------------------


def as_yaml(one: benchmark.Case) -> dict:
    """A case as it is written in the file."""
    written = {
        "id": one.id,
        "set": one.set,
        "kind": one.kind,
        "behaviour": one.behaviour,
        "request": one.request,
        "tools": [list(entry) for entry in one.tools],
        "figures": [list(entry) for entry in one.figures],
    }
    if one.rule is not None:
        written["rule"] = dict(one.rule)
    return written


def test_the_command_checks_the_cases_runs_them_and_writes_the_report(
    ws, agent_world, tmp_path, monkeypatch, capsys
):
    config = str(agent_world.config_path)
    advised = case(id="T2", set="frozen", figures=(), tools=(), rule={"item_id": ITEM})
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump({"cases": [as_yaml(case()), as_yaml(advised)]}), "utf-8")

    def no_client():
        raise AssertionError("no client is to be made")

    # Without --max-usd nothing is billed: the cases are checked and the rule is run.
    monkeypatch.setattr(loop, "make_client", no_client)
    cli.main(["agent-eval", "--cases", str(path), "--config", config])
    printed = capsys.readouterr().out
    assert "1 cases of the development set" in printed and "none, no --max-usd given" in printed
    assert "left out 2. Spent $0.00" in printed
    report = (agent_world.reports / "agent_evaluation_development.md").read_text("utf-8")
    assert "No run is saved yet." in report

    # The frozen set is run only when it is named, and is the one named agent_evaluation.
    cli.main(["agent-eval", "--set", "frozen", "--cases", str(path), "--config", config])
    assert "rule: 1 of 1 runs pass" in capsys.readouterr().out
    report = (agent_world.reports / "agent_evaluation.md").read_text("utf-8")
    assert "2 runs of an agent are still to be made: no model was called." in report

    plain, checked = scripts(ws)
    monkeypatch.setattr(loop, "make_client", lambda: Client(*plain, *checked))
    cli.main(["agent-eval", "--cases", str(path), "--config", config, "--max-usd", "1"])
    printed = capsys.readouterr().out
    assert "Ran 2, kept 0 from before, left out 0. Spent $0.03." in printed
    assert "agent: 1 of 1 runs pass" in printed and "agent_validated: 1 of 1 runs pass" in printed
    table = (agent_world.reports / "agent_evaluation_development.csv").read_text("utf-8")
    assert table.splitlines()[0].startswith("set,case,kind,behaviour,system,run,answered,")
    assert len(table.splitlines()) == 3 and "answer" not in table.splitlines()[0].split(",")
    sessions = list((agent_world.reports / "agent_evaluation" / "development").glob("*/*.json"))
    assert len(sessions) == 2
    # The report and the table are also kept next to the sessions of their version.
    kept = sessions[0].parent
    assert (kept / "runs.csv").read_text("utf-8") == table
    assert (kept / "report.md").read_text("utf-8") == (
        agent_world.reports / "agent_evaluation_development.md"
    ).read_text("utf-8")
    # Naming a case picks what is run, not another version: its runs are found again.
    cli.main(["agent-eval", "--only", "T1", "--cases", str(path), "--config", config])
    assert "Ran 0, kept 2 from before, left out 0." in capsys.readouterr().out

    # A version no agent has run does not take the place of the report that is quoted:
    # its own report lies with its sessions.
    quoted = (agent_world.reports / "agent_evaluation_development.md").read_text("utf-8")
    path.write_text(
        yaml.safe_dump({"cases": [as_yaml(case(request="Is TSB the better forecast?"))]}), "utf-8"
    )
    cli.main(["agent-eval", "--cases", str(path), "--config", config])
    printed = capsys.readouterr().out
    assert "is kept as it is" in printed and "report.md" in printed
    assert (agent_world.reports / "agent_evaluation_development.md").read_text("utf-8") == quoted
    folders = list((agent_world.reports / "agent_evaluation" / "development").iterdir())
    assert len(folders) == 2 and all((folder / "report.md").is_file() for folder in folders)

    # A figure the tools do not give stops the command before anything is run.
    broken = case(figures=(({**DIFFERENCE, "record": {"metric": "cost", "method": "x"}},),))
    path.write_text(yaml.safe_dump({"cases": [as_yaml(broken)]}), "utf-8")
    with pytest.raises(SystemExit, match="picks 0 figures"):
        cli.main(["agent-eval", "--cases", str(path), "--config", config, "--max-usd", "1"])
    with pytest.raises(SystemExit, match="No case T9 in the development set"):
        cli.main(["agent-eval", "--only", "T9", "--cases", str(path), "--config", config])
    with pytest.raises(SystemExit, match="No case of the frozen set"):
        cli.main(["agent-eval", "--set", "frozen", "--cases", str(path), "--config", config])
