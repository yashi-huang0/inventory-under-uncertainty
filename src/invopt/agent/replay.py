"""Play back a saved session of the advisor. Needs no key, no network and no data."""

from __future__ import annotations

import json
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

from invopt.agent.loop import TRANSCRIPT_VERSION

WIDTH = 100


def load(path: str | Path) -> dict:
    """Read a transcript written by ``Session.save``."""
    transcript = json.loads(Path(path).read_text(encoding="utf-8"))
    if transcript.get("version") != TRANSCRIPT_VERSION or "events" not in transcript:
        raise ValueError(f"{path} is not a session transcript of this version.")
    return transcript


def _wrap(text: str, indent: str = "") -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).splitlines() or [""]:
        lines += textwrap.wrap(
            paragraph, WIDTH, initial_indent=indent, subsequent_indent=indent
        ) or [indent.rstrip()]
    return lines


def describe(event: dict, result_chars: int = 600) -> list[str]:
    """One recorded step as lines of text."""
    kind = event["type"]
    if kind == "user":
        return ["", "USER", *_wrap(event["text"], "  ")]
    if kind == "text":
        return ["", "ADVISOR", *_wrap(event["text"], "  ")]
    if kind == "tool_call":
        arguments = json.dumps(event["input"], ensure_ascii=False)
        return ["", *_wrap(f"tool  {event['name']} {arguments}", "  > ")]
    if kind == "tool_result":
        text = event["text"]
        if len(text) > result_chars:
            text = f"{text[:result_chars]} ... ({len(event['text']):,} characters)"
        mark = "error" if event.get("is_error") else "result"
        return _wrap(f"{mark}  {text}", "  < ")
    if kind == "usage":
        took = f"; {event['seconds']:.1f} s" if "seconds" in event else ""
        if event.get("fallback"):
            took += f"; served by the fallback model {event.get('model', '')}".rstrip()
        return [
            f"  [tokens: {event['input']:,} in, {event['output']:,} out, "
            f"{event['cache_read']:,} read from cache; ${event['cost_usd']:.4f} so far{took}]"
        ]
    if kind == "retry":
        return _wrap(f"[retry: {event['text']}]", "  ")
    if kind == "error":
        return ["", *_wrap(f"{event.get('kind', 'error')}: {event['text']}", "  ! ")]
    if kind == "check":
        missing = event["untraced_numbers"]
        lines = ["  [check: every number of the answer is in a tool result or the request]"]
        if missing:
            lines = [f"  [check: not found in any tool result: {', '.join(missing)}]"]
        if "claims_checked" in event:
            lines.append(
                f"  [claims: {event['claims_checked']} checked against the tool results, "
                f"{event['claims_withdrawn']} withdrawn]"
            )
            if event["withdrawn_figures"]:
                still = ", ".join(event["withdrawn_figures"])
                lines.append(
                    f"  [check: the answer still states figures of a withdrawn claim: {still}]"
                )
        return lines
    if kind == "claims":
        lines = []
        for entry in event["accepted"]:
            lines += _wrap(f"claim {entry['id']} checked: {entry['text']}", "  = ")
        for name, mark in (("rejected", "claim sent back"), ("withdrawn", "claim withdrawn")):
            for entry in event[name]:
                stated = json.dumps(entry["stated"], ensure_ascii=False)
                lines += _wrap(f"{mark}: {stated}", "  x ")
                for problem in entry["problems"]:
                    lines += _wrap(problem, "      ")
        return lines
    if kind == "stop":
        return ["", *_wrap(event["text"], "  ! ")]
    return [f"  [{kind}]"]


def header(transcript: dict) -> list[str]:
    lock = "unlocked" if transcript.get("test_unlocked") else "locked"
    lines = [
        f"Session of {transcript['started']}  |  model {transcript['model']}, effort "
        f"{transcript['effort']}  |  commit {transcript.get('commit') or 'unknown'}",
        f"Test period {lock}  |  cost ${transcript['cost_usd']:.4f}",
    ]
    if transcript.get("uncommitted_code"):
        lines.append("The code that ran had changes that are not in that commit.")
    return lines


def requests(transcript: dict) -> list[dict]:
    """What each request of a session took: model calls, tools, tokens, dollars, seconds.

    The seconds are those of the model calls and of the tools, as the session measured
    them. A session saved before it measured them has zeros there.
    """
    rows: list[dict] = []
    cost = 0.0
    for event in transcript["events"]:
        kind = event["type"]
        if kind == "user":
            counts = ("model_calls", "tool_calls", "tool_errors", "input", "output", "cache_read")
            more = ("cache_write", "fallback_calls", "retries", "errors", "claims_checked")
            row = dict.fromkeys((*counts, *more, "claims_withdrawn", "untraced_numbers"), 0)
            row.update(request=event["text"], cost_usd=0.0, model_seconds=0.0, tool_seconds=0.0)
            row.update(stopped=None, cost_before=cost)
            rows.append(row)
            continue
        if not rows:
            continue
        row = rows[-1]
        if kind == "usage":
            row["model_calls"] += 1
            for name in ("input", "output", "cache_read", "cache_write"):
                row[name] += event.get(name, 0)
            cost = event["cost_usd"]
            row["cost_usd"] = round(cost - row["cost_before"], 4)
            row["model_seconds"] = round(row["model_seconds"] + event.get("seconds", 0.0), 3)
            row["fallback_calls"] += bool(event.get("fallback"))
        elif kind == "tool_result":
            row["tool_calls"] += 1
            row["tool_errors"] += bool(event.get("is_error"))
            row["tool_seconds"] = round(row["tool_seconds"] + event.get("seconds", 0.0), 3)
        elif kind == "retry":
            row["retries"] += 1
        elif kind == "error":
            row["errors"] += 1
        elif kind == "check":
            row["claims_checked"] = event.get("claims_checked", 0)
            row["claims_withdrawn"] = event.get("claims_withdrawn", 0)
            row["untraced_numbers"] = len(event["untraced_numbers"])
        elif kind == "stop":
            row["stopped"] = event["reason"]
    for row in rows:
        del row["cost_before"]
    return rows


def summary(transcript: dict) -> list[str]:
    """The requests of a session, one after the other, as lines of text."""
    lines = ["Per request (seconds: the model calls and the tools, as measured):"]
    for number, row in enumerate(requests(transcript), start=1):
        lines += _wrap(f"{number}. {' '.join(row['request'].split())}"[: WIDTH - 2], "  ")
        took = (
            f"{row['model_calls']} model calls, {row['tool_calls']} tool calls "
            f"({row['tool_errors']} refused); {row['input']:,} tokens in, {row['output']:,} out, "
            f"{row['cache_read']:,} read from cache; ${row['cost_usd']:.4f}; "
            f"{row['model_seconds']:.1f} s model, {row['tool_seconds']:.1f} s tools"
        )
        lines += _wrap(took, "     ")
        checked = (
            f"claims: {row['claims_checked']} checked, {row['claims_withdrawn']} withdrawn; "
            f"numbers not found in a tool result: {row['untraced_numbers']}"
        )
        for name, words in (
            ("fallback_calls", "served by the fallback model"),
            ("retries", "retries"),
            ("errors", "errors of the client"),
        ):
            if row[name]:
                checked += f"; {words}: {row[name]}"
        if row["stopped"]:
            checked += f"; stopped: {row['stopped']}"
        lines += _wrap(checked, "     ")
    return lines


def play(path: str | Path, delay: float = 0.0, write: Callable[[str], None] = print) -> dict:
    """Print a saved session step by step, ``delay`` seconds apart. Returns the transcript."""
    transcript = load(path)
    for line in header(transcript):
        write(line)
    for event in transcript["events"]:
        if delay > 0:
            time.sleep(delay)
        for line in describe(event):
            write(line)
    for line in ["", *summary(transcript)]:
        write(line)
    return transcript
