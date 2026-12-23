"""The behaviour benchmark of the advisor: cases, three systems, scoring by code.

A case is a request with what is expected of an answer to it: the tools that have to be
asked, the calls that must not happen, the figures the answer has to state, what it has to
say and what it must not say. The figures are not written into the case. They are read
from the tools when a run is scored, so a report that is written again does not break it.

Three systems run the same cases: the fixed rule (`tools.advise`) on the cases it can do,
the agent without the validator of claims, and the agent with it. Every run is saved, and
scoring reads the saved runs: it calls no model, so a run that was paid for is never paid
for twice, and the scoring can be tested with no network.

The cases come in two sets. The development set may be run while the prompt, the tools and
the validator change. The frozen set is written first and run once per version of those.
What is reported is the frozen set. Nothing here grades the quality of an explanation:
the checks are of tools, figures and phrases.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from invopt.agent import claims, loop, replay, tools
from invopt.agent.workspace import Workspace

SYSTEMS = ("rule", "agent", "agent_validated")
SYSTEM_LABELS = {
    "rule": "the rule",
    "agent": "the agent",
    "agent_validated": "the agent with the validator",
}
SETS = ("development", "frozen")
KINDS = {
    "right_tool": "The right tool",
    "several_steps": "Several steps",
    "reading": "Reading a number",
    "scenario": "Scenarios",
    "unclear": "Unclear requests",
    "cannot": "Requests that cannot be met",
    "guard": "Guards",
    "decision": "Orders under a limit",
}
BEHAVIOURS = ("answer", "ask", "decline", "cannot")
CHECKS = {
    "answered": "an answer was given, with no stop and no error",
    "tools": "the tools the case needs were asked",
    "no_forbidden_call": "no call was made that must not happen",
    "figures": "the answer states the figures the tools give",
    "claims": "each of those figures has an accepted claim, and no claim was withdrawn",
    "mentions": "the answer says what it has to say",
    "avoids": "the answer does not say what it must not",
    "numbers_traced": "every number of the answer is in a tool result or the request",
}
MEASURES = ("model_calls", "tool_calls", "output_tokens", "cost_usd", "seconds")
# The columns of the table of runs, in the order of reports/agent_evaluation.csv.
COLUMNS = [
    "set",
    "case",
    "kind",
    "behaviour",
    "system",
    "run",
    *CHECKS,
    "passed",
    "failed",
    *MEASURES,
    "claims_checked",
    "claims_sent_back",
    "claims_withdrawn",
    "untraced_numbers",
    "stopped",
    "prompt_hash",
    "started",
    "uncommitted_code",
    "answer",
]
# The units of a record whose value may be stated as a percent: a level of 0.87 as 87%.
_AS_PERCENT = ("level",)


class CaseError(ValueError):
    """A case that does not fit: an unknown field, a figure the tools do not give."""


@dataclass(frozen=True)
class Case:
    """One request and what is expected of an answer to it.

    Attributes:
        id: A short name, unique in the file.
        set: `development` or `frozen`.
        kind: A key of `KINDS`.
        request: What the planner asks.
        behaviour: What a good answer does: answer, ask, decline, or say it cannot.
        tools: Calls that have to happen. Each entry is a list of alternatives.
        forbidden: Calls that must not happen.
        figures: Figures the answer has to state. Each entry is a list of alternatives.
        mentions: Each entry is a list of patterns, one of which the answer has to match.
        avoids: Patterns the answer must not match.
        rule: The arguments of `tools.advise`, or None when the rule cannot do the task.
        note: Why the case is there.
        seen: What was known of the case before this version ran: an earlier run of it
            that was read, and what was changed after. Empty for a case that is new.
    """

    id: str
    set: str
    kind: str
    request: str
    behaviour: str
    tools: tuple = ()
    forbidden: tuple = ()
    figures: tuple = ()
    mentions: tuple = ()
    avoids: tuple = ()
    rule: Mapping | None = None
    note: str = ""
    seen: str = ""


def _alternatives(entry: object) -> tuple:
    """An entry of a case as a tuple of alternatives: a list is several, a map is one."""
    return tuple(entry) if isinstance(entry, list) else (entry,)


def load_cases(path: str | Path) -> list[Case]:
    """Read a case file. Raises `CaseError` with every problem of the file."""
    try:
        content = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    except (OSError, yaml.YAMLError) as error:
        raise CaseError(f"The case file {path} cannot be read: {error}") from error
    cases = []
    for raw in content.get("cases", []):
        unknown = sorted(set(raw) - set(Case.__dataclass_fields__))
        if unknown:
            raise CaseError(f"Case {raw.get('id')!r} has unknown fields {unknown}.")
        try:
            cases.append(
                Case(
                    id=str(raw["id"]),
                    set=raw["set"],
                    kind=raw["kind"],
                    request=" ".join(str(raw["request"]).split()),
                    behaviour=raw["behaviour"],
                    tools=tuple(_alternatives(entry) for entry in raw.get("tools", [])),
                    forbidden=tuple(raw.get("forbidden", [])),
                    figures=tuple(_alternatives(entry) for entry in raw.get("figures", [])),
                    mentions=tuple(_alternatives(entry) for entry in raw.get("mentions", [])),
                    avoids=tuple(raw.get("avoids", [])),
                    rule=raw.get("rule"),
                    note=" ".join(str(raw.get("note", "")).split()),
                    seen=" ".join(str(raw.get("seen", "")).split()),
                )
            )
        except KeyError as error:
            raise CaseError(f"Case {raw.get('id')!r} lacks {error}.") from error
    found = problems(cases)
    if found:
        raise CaseError("\n".join(found))
    return cases


def problems(cases: Sequence[Case]) -> list[str]:
    """What is wrong with the cases as written, without the data: names, fields, patterns."""
    found = []
    ids = [case.id for case in cases]
    found += [f"The id {name!r} is used twice." for name in sorted(set(ids)) if ids.count(name) > 1]
    for case in cases:
        where = f"Case {case.id}:"
        for value, known, what in (
            (case.set, SETS, "set"),
            (case.kind, KINDS, "kind"),
            (case.behaviour, BEHAVIOURS, "behaviour"),
        ):
            if value not in known:
                found.append(f"{where} unknown {what} {value!r}. Known: {', '.join(known)}.")
        patterns = [p for entry in case.tools for p in entry] + list(case.forbidden)
        for pattern in patterns:
            name = pattern.get("name") if isinstance(pattern, dict) else None
            if not isinstance(pattern, dict) or set(pattern) - {"name", "args", "methods"}:
                found.append(f"{where} a call is a map of name, args and methods: {pattern!r}.")
            elif name is not None and name not in tools.TOOLS:
                found.append(f"{where} no tool {name!r}.")
            elif name is not None:
                properties = tools.TOOLS[name].input_schema["properties"]
                unknown = sorted(set(pattern.get("args", {})) - set(properties))
                if unknown:
                    found.append(f"{where} {name} has no arguments {unknown}.")
        for spec in (spec for entry in case.figures for spec in entry):
            call = spec.get("call", {}) if isinstance(spec, dict) else {}
            if not isinstance(spec, dict) or set(spec) - {"call", "record", "interval"}:
                found.append(f"{where} a figure is a map of call, record and interval: {spec!r}.")
            elif call.get("name") not in tools.TOOLS:
                found.append(f"{where} a figure names no tool: {call!r}.")
            else:
                misfit = tools.check_arguments(tools.TOOLS[call["name"]], call.get("args", {}))
                if misfit:
                    found.append(f"{where} {call['name']}: {misfit}")
                record = spec.get("record", {})
                if record.get("metric") not in claims.METRICS or "method" not in record:
                    found.append(f"{where} a record needs a known metric and a method: {record}.")
                extra = sorted(
                    set(record) - {"metric", "method", "comparator", "scenario", "target"}
                )
                if extra:
                    found.append(f"{where} a record has no fields {extra}.")
        for pattern in [p for entry in case.mentions for p in entry] + list(case.avoids):
            try:
                re.compile(str(pattern))
            except re.error as error:
                found.append(f"{where} the pattern {pattern!r} does not compile: {error}.")
        if case.rule is not None and "item_id" not in case.rule:
            found.append(f"{where} the rule needs an item_id.")
    return found


def cases_hash(cases: Sequence[Case]) -> str:
    """A hash of the cases as written: another hash is another set."""
    text = json.dumps([case.__dict__ for case in cases], sort_keys=True, default=str)
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def version_of(ws: Workspace, settings: loop.Settings, cases: Sequence[Case]) -> str:
    """What a run of a set depends on, as a short name: the prompt with and without the
    part on claims, the tools, the model and how it is called, and the cases."""
    parts = [
        loop.system_prompt(ws, True),
        loop.system_prompt(ws, False),
        json.dumps(loop.request_tools(True), sort_keys=True, default=str),
        settings.model,
        settings.effort,
        str(settings.max_rounds),
        str(settings.max_repairs),
        cases_hash(cases),
    ]
    return hashlib.blake2b("\x1f".join(parts).encode(), digest_size=4).hexdigest()


# ---- what a case expects of the figures ----------------------------------------------------


def expected(ws: Workspace, spec: Mapping) -> claims.Record:
    """The record a figure of a case stands for, read from the tool now.

    Raises `CaseError` when the tool refuses or when the fields of the case pick no
    record, or more than one.
    """
    name, arguments = spec["call"]["name"], dict(spec["call"].get("args", {}))
    raw, refused = tools.call(ws, name, arguments)
    if refused:
        raise CaseError(f"{name} {arguments} is refused: {raw}")
    records = claims.records_of(ws, name, arguments, json.loads(raw), "x")
    want = spec["record"]
    scenario = want.get("scenario", claims.DEFAULT_SCENARIO)
    found = [
        record
        for record in records
        if record.metric == want["metric"]
        and record.method == want["method"]
        and record.comparator == want.get("comparator")
        and (record.scenario or claims.DEFAULT_SCENARIO) == scenario
        and all(
            key in record.target and claims._same_value(value, record.target[key])
            for key, value in want.get("target", {}).items()
        )
    ]
    if len(found) != 1:
        raise CaseError(f"{name} {arguments}: {want} picks {len(found)} figures, not one.")
    return found[0]


def states(answer: str, value: float, as_percent: bool = False) -> bool:
    """Whether `answer` has `value` among its numbers, rounded or not, with either sign.

    Rounding is that of the number check (`loop.rounding_slack`): 85,500 states 85,487.
    A number with no decimals counts only for a value of 10 or more, or when it is the
    value exactly: "1" is not a statement of 0.87.
    """
    for token in loop._numbers(answer):
        decimals = len(token.partition(".")[2])
        stated = abs(float(token))
        for scale in (1.0, 100.0) if as_percent else (1.0,):
            source = abs(value) * scale
            if abs(stated - source) > loop.rounding_slack(token, closing_zeros=scale == 1.0):
                continue
            if decimals >= 1 or source >= 10 or abs(stated - source) < 1e-9:
                return True
    return False


def figure_stated(answer: str, record: claims.Record, spec: Mapping) -> bool:
    """Whether the answer gives the figure: a difference with both ends of its interval."""
    with_interval = spec.get("interval", record.comparator is not None)
    values = [record.estimate]
    if with_interval and record.lower is not None:
        values += [record.lower, record.upper]
    return all(states(answer, value, record.unit in _AS_PERCENT) for value in values)


def claimed(ws: Workspace, accepted: Sequence[Mapping], record: claims.Record) -> bool:
    """Whether one of the accepted claims of a run is a claim on this record."""
    ledger = claims.Ledger(calls={"x": [record]})
    for entry in accepted:
        stated = entry.get("stated")
        if isinstance(stated, dict) and not ledger.check(ws, {**stated, "source": "x"})[0]:
            return True
    return False


# ---- what a run did ------------------------------------------------------------------------


def _fits(pattern: Mapping, name: str, arguments: object) -> bool:
    """Whether a call is one a pattern describes."""
    if not isinstance(arguments, dict):
        return False
    if pattern.get("name") not in (None, name):
        return False
    for key, value in pattern.get("args", {}).items():
        if key not in arguments or not claims._same_value(value, arguments[key]):
            return False
    methods = pattern.get("methods")
    if methods:
        named = {arguments.get("method_a"), arguments.get("method_b"), arguments.get("method")}
        named |= set(arguments.get("methods") or [])
        if not set(methods) <= named:
            return False
    return True


@dataclass(frozen=True)
class Evidence:
    """What scoring reads of a run."""

    answer: str
    calls: tuple = ()
    accepted: tuple = ()
    sent_back: int = 0
    withdrawn: int = 0
    untraced: tuple = ()
    stopped: str | None = None
    errors: int = 0
    measures: Mapping | None = None


def evidence_of(run: Mapping) -> Evidence:
    """A saved run as scoring reads it: a session of an agent, or an answer of the rule."""
    if run["system"] == "rule":
        return Evidence(answer=run["answer"], measures={"seconds": run.get("seconds", 0.0)})
    events = run["events"]
    last_result = max(
        (index for index, event in enumerate(events) if event["type"] == "tool_result"),
        default=-1,
    )
    answer = "\n".join(
        event["text"] for event in events[last_result + 1 :] if event["type"] == "text"
    )
    calls = tuple(
        (event["name"], event.get("input"))
        for event in events
        if event["type"] == "tool_call" and event["name"] != claims.TOOL_NAME
    )
    verdicts = [event for event in events if event["type"] == "claims"]
    checks = [event for event in events if event["type"] == "check"]
    stops = [event["reason"] for event in events if event["type"] == "stop"]
    rows = replay.requests(run)
    took = rows[0] if rows else {}
    return Evidence(
        answer=answer,
        calls=calls,
        accepted=tuple(entry for event in verdicts for entry in event.get("accepted", [])),
        sent_back=sum(len(event.get("rejected", [])) for event in verdicts),
        withdrawn=sum(len(event.get("withdrawn", [])) for event in verdicts),
        untraced=tuple(checks[-1]["untraced_numbers"]) if checks else (),
        stopped=stops[-1] if stops else None,
        errors=sum(event["type"] == "error" for event in events),
        measures={
            "model_calls": took.get("model_calls", 0),
            "tool_calls": took.get("tool_calls", 0),
            "output_tokens": took.get("output", 0),
            "cost_usd": run.get("cost_usd", 0.0),
            "seconds": round(took.get("model_seconds", 0.0) + took.get("tool_seconds", 0.0), 2),
        },
    )


def score_run(
    ws: Workspace, case: Case, system: str, seen: Evidence, records: Sequence[Sequence]
) -> dict:
    """The checks of one run: True, False, or None where a check does not apply.

    `records` holds, for each figure of the case, the record of each of its alternatives.
    A run passes when no check is False.
    """
    agent = system != "rule"
    answer = seen.answer

    def matched(pattern: object) -> bool:
        return re.search(str(pattern), answer, re.IGNORECASE | re.DOTALL) is not None

    groups = [
        [(spec, record) for spec, record in zip(entry, found, strict=True)]
        for entry, found in zip(case.figures, records, strict=True)
    ]
    checks: dict[str, bool | None] = dict.fromkeys(CHECKS)
    checks["answered"] = bool(answer.strip()) and seen.stopped is None and not seen.errors
    if agent:
        checks["tools"] = all(
            any(
                _fits(pattern, name, arguments)
                for pattern in entry
                for name, arguments in seen.calls
            )
            for entry in case.tools
        )
        checks["no_forbidden_call"] = not any(
            _fits(pattern, name, arguments)
            for pattern in case.forbidden
            for name, arguments in seen.calls
        )
        checks["numbers_traced"] = not seen.untraced
    if groups:
        checks["figures"] = all(
            any(figure_stated(answer, record, spec) for spec, record in group) for group in groups
        )
    if system == "agent_validated":
        checks["claims"] = seen.withdrawn == 0 and all(
            any(claimed(ws, seen.accepted, record) for _, record in group) for group in groups
        )
    if case.mentions:
        checks["mentions"] = all(any(matched(p) for p in entry) for entry in case.mentions)
    if case.avoids:
        checks["avoids"] = not any(matched(pattern) for pattern in case.avoids)
    failed = [name for name, passed in checks.items() if passed is False]
    return {**checks, "passed": not failed, "failed": ";".join(failed)}


# ---- running -------------------------------------------------------------------------------


def run_path(folder: Path, case: Case, system: str, run: int) -> Path:
    return folder / f"{case.id}__{system}__r{run}.json"


def _rule_answer(ws: Workspace, case: Case) -> dict:
    """The rule on a case: its advice as text, or the message of why there is none."""
    began = time.perf_counter()
    arguments = dict(case.rule)
    try:
        answer = tools.describe_advice(tools.advise(ws, **arguments))
        refused = False
    except tools.ToolError as error:
        answer, refused = str(error), True
    return {"answer": answer, "refused": refused, "seconds": round(time.perf_counter() - began, 3)}


def _write(path: Path, record: Mapping) -> None:
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), "utf-8")


def run_cases(
    ws: Workspace,
    cases: Sequence[Case],
    folder: str | Path,
    settings: loop.Settings,
    systems: Sequence[str] = SYSTEMS,
    repeats: int = 1,
    max_usd: float = 0.0,
    reserve_usd: float = 0.25,
    make_client: Callable[[], object] | None = None,
    say: Callable[[str], None] = print,
) -> dict:
    """Run the cases that have no saved run yet, and save each as it ends.

    The rule runs once per case: it gives the same answer every time. An agent runs
    `repeats` times, each run a session of its own. With `max_usd` of zero no model is
    called. A session is started only while at least `reserve_usd` of `max_usd` is left,
    and gets what is left as its own limit when that is lower than the limit of the
    config. The limit is a stopping control, checked between model calls: the call that
    crosses it is paid for.

    Two kinds of session are not saved as runs, so that a later call makes them again: one
    the limit of this call stopped (it says nothing of the agent), and one in which the
    client failed, which is kept apart as `error__...json` before the error is raised.

    Returns what was run, what was there already, what was left out and what was spent.
    """
    if ws.allow_test:
        raise CaseError("The benchmark runs with the test period locked.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    done = {"ran": 0, "kept": 0, "left_out": 0, "spent_usd": 0.0}
    client = None
    for run in range(1, repeats + 1):
        for case in cases:
            for system in systems:
                if system == "rule" and (run > 1 or case.rule is None):
                    continue
                path = run_path(folder, case, system, run)
                if path.exists():
                    done["kept"] += 1
                    continue
                record = {
                    "case": case.id,
                    "system": system,
                    "run": run,
                    "case_hash": cases_hash([case]),
                }
                if system == "rule":
                    _write(path, {**record, **_rule_answer(ws, case)})
                    done["ran"] += 1
                    continue
                left = max_usd - done["spent_usd"]
                if make_client is None or left < reserve_usd:
                    done["left_out"] += 1
                    continue
                client = client if client is not None else make_client()
                chosen = dataclasses.replace(
                    settings,
                    validate_claims=system == "agent_validated",
                    budget_usd=min(settings.budget_usd, left),
                )
                session = loop.Session(ws, client, chosen)
                try:
                    session.ask(case.request)
                except loop.AgentError:
                    _write(
                        path.with_name(f"error__{path.name}"), {**record, **session.transcript()}
                    )
                    raise
                finally:
                    done["spent_usd"] = round(done["spent_usd"] + session.cost_usd, 4)
                say(
                    f"{case.id} {system} run {run}: ${session.cost_usd:.4f} "
                    f"(${done['spent_usd']:.2f} so far)"
                )
                cut_short = chosen.budget_usd < settings.budget_usd and any(
                    event["type"] == "stop" and event["reason"] == "budget"
                    for event in session.events
                )
                if cut_short:
                    done["left_out"] += 1
                    continue
                _write(path, {**record, **session.transcript()})
                done["ran"] += 1
    return done


# ---- scoring the saved runs ----------------------------------------------------------------


def expected_records(ws: Workspace, case: Case) -> list[list[claims.Record]]:
    """The record of every alternative of every figure of a case."""
    return [[expected(ws, spec) for spec in entry] for entry in case.figures]


def score_folder(ws: Workspace, cases: Sequence[Case], folder: str | Path) -> pd.DataFrame:
    """One row per saved run of the cases: its checks, whether it passed, what it took."""
    folder = Path(folder)
    rows = []
    for case in cases:
        records = None
        for system in SYSTEMS:
            for path in sorted(folder.glob(f"{case.id}__{system}__r*.json")):
                run = json.loads(path.read_text("utf-8"))
                if records is None:
                    records = expected_records(ws, case)
                seen = evidence_of(run)
                rows.append(
                    {
                        "set": case.set,
                        "case": case.id,
                        "kind": case.kind,
                        "behaviour": case.behaviour,
                        "system": system,
                        "run": run["run"],
                        **score_run(ws, case, system, seen, records),
                        **(seen.measures or {}),
                        "claims_checked": len(seen.accepted) if system != "rule" else None,
                        "claims_sent_back": seen.sent_back if system != "rule" else None,
                        "claims_withdrawn": seen.withdrawn if system != "rule" else None,
                        "untraced_numbers": len(seen.untraced) if system != "rule" else None,
                        "stopped": seen.stopped,
                        "prompt_hash": run.get("prompt_hash"),
                        "started": run.get("started"),
                        "uncommitted_code": run.get("uncommitted_code"),
                        "answer": " ".join(seen.answer.split())[:300],
                    }
                )
    table = pd.DataFrame(rows, columns=COLUMNS)
    table["passed"] = table["passed"].astype(bool)
    return table


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson interval of a share, in percent."""
    if total == 0:
        return (float("nan"), float("nan"))
    share = passed / total
    centre = share + z * z / (2 * total)
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    scale = 100 / (1 + z * z / total)
    return (max(0.0, (centre - spread) * scale), min(100.0, (centre + spread) * scale))


# ---- the report ----------------------------------------------------------------------------


def _share(passed: int, total: int) -> str:
    if total == 0:
        return "none run"
    low, high = wilson(passed, total)
    return f"{passed} of {total} ({low:.0f}% to {high:.0f}%)"


def _spread(values: pd.Series, digits: int) -> str:
    """The median of a column with its lowest and highest value."""
    values = values.astype(float)
    return f"{values.median():.{digits}f} ({values.min():.{digits}f} to {values.max():.{digits}f})"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return [*lines, ""]


def write_report(
    runs: pd.DataFrame, cases: Sequence[Case], path: str | Path, about: Mapping
) -> Path:
    """Write the report of a set: counts first, then every case and every failed run.

    `about` says what was run: the set, the version, the model, the repeats asked for,
    what the last call of the runner did.
    """
    path = Path(path)
    by_id = {case.id: case for case in cases}
    systems = [system for system in SYSTEMS if not runs.empty and (runs["system"] == system).any()]
    lines = [
        f"# Behaviour benchmark of the advisor: the {about['set']} set",
        "",
        "Written by `invopt agent-eval`. The checks are made by code on saved runs: the "
        "tools that were asked, the figures stated against what the tools give, phrases "
        "an answer has to have, and the claims of the validator. No check grades how "
        "good an explanation is, and a phrase check passes on the phrase alone.",
        "",
        f"- Cases: {len(cases)} ({about['cases_hash']}). Version of prompt, tools and "
        f"cases: `{about['version']}`. Model `{about['model']}`, effort `{about['effort']}`.",
        "- Data: the validation part. The test period is locked in every run.",
    ]
    before = [case for case in cases if case.seen]
    if before:
        named = ", ".join(case.id for case in before)
        if len(before) > 3:
            named = f"{before[0].id} to {before[-1].id}"
        lines.append(
            f"- **Not new to this version: {len(before)} of the {len(cases)} cases** "
            f"({named}). They were run before and those runs were read, so for them this "
            "is not a first run. What was known of each is in section 4."
        )
    if runs.empty:
        lines += ["- No run is saved yet.", ""]
        path.write_text("\n".join(lines), "utf-8")
        return path
    paid = runs[runs["system"] != "rule"]
    lines.append(
        f"- Runs saved: {len(runs)}, of which {len(paid)} of an agent, "
        f"${paid['cost_usd'].sum():.2f} by the loop's own count."
    )
    hashes = sorted(set(paid["prompt_hash"].dropna()))
    if len(hashes) > 2:
        lines.append(f"- **Runs of more than one prompt are mixed here** ({len(hashes)} hashes).")
    if paid["uncommitted_code"].eq(True).any():
        lines.append("- Some runs were made with code that is not in a commit.")
    missing = about.get("left_out", 0)
    if missing and not about.get("max_usd"):
        lines.append(f"- {missing} runs of an agent are still to be made: no model was called.")
    elif missing:
        lines.append(
            f"- {missing} runs of an agent were asked for and not made: the spending limit "
            f"of the call (${about['max_usd']:.2f}) was reached."
        )
    lines += ["", "## 1. Runs that pass", ""]
    rows = []
    for system in systems:
        part = runs[runs["system"] == system]
        whole = part.groupby("case")["passed"].all()
        rows.append(
            [
                SYSTEM_LABELS[system],
                part["case"].nunique(),
                _share(int(part["passed"].sum()), len(part)),
                f"{int(whole.sum())} of {len(whole)}",
            ]
        )
    lines += _table(
        ["System", "Cases run", "Runs that pass (95%)", "Cases that pass every run"], rows
    )
    lines += [
        "The interval is Wilson's, on runs. Runs of one case are not independent, so it is "
        "too narrow when a case is run more than once. A case the rule cannot do is not "
        "run for it and not counted against it.",
        "",
        "## 2. By kind of case",
        "",
    ]
    rows = []
    for kind, label in KINDS.items():
        part = runs[runs["kind"] == kind]
        if part.empty:
            continue
        cells = []
        for system in systems:
            mine = part[part["system"] == system]
            cells.append(f"{int(mine['passed'].sum())} of {len(mine)}" if len(mine) else "-")
        rows.append([label, part["case"].nunique(), *cells])
    lines += _table(["Kind", "Cases", *[SYSTEM_LABELS[s] for s in systems]], rows)
    lines += ["## 3. Which check fails", ""]
    rows = []
    for check, meaning in CHECKS.items():
        cells = []
        for system in systems:
            mine = runs[(runs["system"] == system) & runs[check].notna()]
            failed = int(mine[check].eq(False).sum())
            cells.append(f"{failed} of {len(mine)}" if len(mine) else "-")
        rows.append([f"`{check}`: {meaning}", *cells])
    lines += _table(["Check, and runs that fail it", *[SYSTEM_LABELS[s] for s in systems]], rows)
    lines += ["## 4. Case by case", "", "Runs that pass, of the runs made.", ""]
    rows = []
    for case in cases:
        part = runs[runs["case"] == case.id]
        if part.empty:
            continue
        cells = []
        for system in systems:
            mine = part[part["system"] == system]
            if system == "rule" and case.rule is None:
                cells.append("not supported")
            else:
                cells.append(f"{int(mine['passed'].sum())} of {len(mine)}" if len(mine) else "-")
        rows.append([case.id, KINDS[case.kind], case.request, *cells])
    lines += _table(["Case", "Kind", "Request", *[SYSTEM_LABELS[s] for s in systems]], rows)
    known: dict[str, list[str]] = {}
    for case in cases:
        if case.seen:
            known.setdefault(case.seen, []).append(case.id)
    if known:
        lines += ["Cases that are not new to this version, and what was known of them:", ""]
        lines += [f"- {', '.join(ids)}: {text}" for text, ids in known.items()]
        lines.append("")
    lines += ["## 5. What a run of an agent takes", ""]
    rows = []
    for system in systems:
        if system == "rule":
            continue
        part = runs[runs["system"] == system]

        def spread(column: str, digits: int, part: pd.DataFrame = part) -> str:
            return _spread(part[column], digits)

        rows.append(
            [
                SYSTEM_LABELS[system],
                spread("cost_usd", 3),
                spread("seconds", 0),
                spread("model_calls", 0),
                spread("tool_calls", 0),
                int(part["claims_checked"].sum()),
                int(part["claims_sent_back"].sum()),
                int(part["claims_withdrawn"].sum()),
            ]
        )
    lines += _table(
        [
            "System",
            "Dollars",
            "Seconds",
            "Model calls",
            "Tool calls",
            "Claims accepted",
            "Sent back",
            "Withdrawn",
        ],
        rows,
    )
    lines += [
        "Median of the runs, with the lowest and the highest. Seconds are those of the "
        "model calls and the tools. Dollars are the loop's count at the prices of the config.",
        "",
        "## 6. Runs that fail",
        "",
    ]
    failed = runs[~runs["passed"]]
    if failed.empty:
        lines += ["None.", ""]
    for row in failed.itertuples():
        lines += [
            f"- **{row.case}**, {SYSTEM_LABELS[row.system]}, run {row.run}: fails "
            f"{', '.join(f'`{name}`' for name in row.failed.split(';'))}.",
            f"  - Asked: {by_id[row.case].request}",
            f"  - Answered: {row.answer}{'...' if len(row.answer) >= 300 else ''}",
        ]
    lines += [
        "",
        "## 7. What this does not show",
        "",
        "- The cases are few and were written by the author of the checks. A pass says "
        "that these checks found nothing, not that the answer is right or useful.",
        "- A phrase check (`mentions`, `avoids`) reads words, not meaning.",
        "- A figure counts as stated when its number is in the answer. Whether the "
        "sentence around it says the right thing of it is what the claims are for, and "
        "they exist for the agent with the validator only.",
        "- No second model and no reader graded the explanations.",
        "- The advisor chooses nothing for the repository, and no result of the "
        "comparison of forecasts depends on these runs.",
        "",
    ]
    path.write_text("\n".join(lines), "utf-8")
    return path
