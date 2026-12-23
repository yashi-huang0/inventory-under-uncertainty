"""The agent loop: Claude chooses tools, this module runs them and keeps the record.

One :class:`Session` is one conversation. :meth:`Session.ask` sends the conversation to the
Messages API with the tool definitions of ``invopt.agent.tools``. While the model asks for
tools, the tools run here, on local data, and their results go back. The loop is written
by hand, not with the SDK's tool runner, because it does three things between rounds: it
adds up the cost and stops at a limit, it records every step for the transcript, and it
runs with a scripted client in the tests, with no network.

The conversation is only ever appended to. Thinking blocks and tool calls go back to the
API exactly as they came.

What a session records (:attr:`Session.events`) is what a transcript holds and what
``invopt.agent.replay`` plays back: the request, the model's text, every tool call with
its result, the token counts, the claims the model stated with what the check made of them
(`invopt.agent.claims`), and the check of the answer's numbers. Every model call and every
tool has its seconds, and a retry, an error of the client and a response served by the
fallback model are recorded as they happen.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from invopt.agent import claims, tools
from invopt.agent.workspace import Workspace

PROMPT_FILE = Path(__file__).with_name("prompt.md")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
TRANSCRIPT_VERSION = 2
# Dollars per million tokens of the default model; `agent.prices` in the config overrides.
DEFAULT_PRICES = {"input": 4.0, "output": 20.0, "cache_write": 5.0, "cache_read": 0.2}
USAGE_FIELDS = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_write": "cache_creation_input_tokens",
    "cache_read": "cache_read_input_tokens",
}


class AgentError(RuntimeError):
    """The agent cannot go on, said in words for the user."""


@dataclass(frozen=True)
class Settings:
    """How the model is called. Read from the ``agent`` section of the config.

    Attributes:
        model: Model id.
        effort: Effort level of the model: how much it thinks and how many tools it uses.
        max_tokens: Ceiling on one response.
        max_rounds: Model calls allowed for one request.
        budget_usd: The session stops before a model call once its cost has reached this.
            It is checked between calls, so the call that crosses it is paid for.
        max_repairs: Times per request that claims which failed their check go back to the
            model. A claim that fails after that is withdrawn.
        validate_claims: Whether the model states its figures as claims that are checked
            against the tool results. Off, the loop is the agent without the validator.
        fallbacks: Whether a request the model declines for policy reasons is rerun by
            the API on a fallback model.
        prices: Dollars per million tokens, by kind (``DEFAULT_PRICES``).
    """

    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    max_rounds: int = 12
    budget_usd: float = 1.0
    max_repairs: int = 1
    validate_claims: bool = True
    fallbacks: bool = True
    prices: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_PRICES))

    @classmethod
    def from_config(cls, config: Mapping) -> Settings:
        section = dict(config.get("agent") or {})
        prices = {**DEFAULT_PRICES, **(section.pop("prices", None) or {})}
        unknown = sorted(set(section) - set(cls.__dataclass_fields__))
        if unknown:
            # A misspelt `budget_usd` would otherwise leave the default limit in place.
            raise ValueError(
                f"Unknown keys in the `agent` section of the config: {unknown}. "
                f"Known: {sorted(cls.__dataclass_fields__)}."
            )
        return cls(**section, prices=prices)


def make_client():
    """An Anthropic client with the credentials of the environment.

    Credentials come from ``ant auth login`` or the ``ANTHROPIC_API_KEY`` variable, never
    from a file of the repo.
    """
    try:
        import anthropic
    except ImportError as error:
        raise AgentError(
            'The live agent needs the Anthropic SDK: pip install -e ".[agent]". The rule '
            "(`invopt agent --item ID`) and the replay need neither it nor a key."
        ) from error
    try:
        return anthropic.Anthropic()
    except anthropic.AnthropicError as error:
        raise AgentError(_explain(error) or str(error)) from error


def request_tools(with_claims: bool = True) -> list[dict]:
    """The tool definitions of a request: the read-only tools, and the one that takes claims."""
    return tools.api_tools() + ([claims.api_tool()] if with_claims else [])


def system_prompt(ws: Workspace, with_claims: bool = False) -> str:
    """The prompt file with the setting of the workspace filled in. Stable within a session.

    `with_claims` adds the part on stating figures as claims.
    """
    dates = ws.subset.demand.index
    validation, test = ws.fold("validation"), ws.fold("test")
    lines = [
        f"- Data: store {ws.config['data']['store_id']}, category {ws.config['data']['cat_id']} "
        f"of the M5 dataset (Walmart), {ws.n_items} items, daily unit sales from "
        f"{dates[0].date()}.",
        f"- Lead time {ws.lead_time} days, review every {ws.review_period} day(s): a protection "
        f"interval of {ws.horizon} days.",
        f"- Costs: holding {100 * ws.holding_rate:g}% of the price per unit per day, lost "
        f"margin {100 * ws.stockout_margin:g}% of the price per lost unit, so a lost unit "
        f"costs {ws.cost_ratio:g} times a day of holding.",
        f"- Validation part: {dates[validation.test_start].date()} to "
        f"{dates[validation.test_end - 1].date()}. Test period: "
        f"{dates[test.test_start].date()} to {dates[test.test_end - 1].date()}.",
        f"- Reference method: {ws.reference}.",
        "- The test period is unlocked: the user asked for a final report. Say which part "
        "each number comes from."
        if ws.allow_test
        else "- The test period is locked. You see no data from it.",
    ]
    prompt = PROMPT_FILE.read_text(encoding="utf-8").replace("{setting}", "\n".join(lines))
    return prompt + (claims.prompt_section() if with_claims else "")


# ---- the check of the answer's numbers ---------------------------------------------------------

_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w])")
_MONTHS = (
    "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    "Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
# Item ids, and dates: a day (2016-02-28), a month (2016-02) and a month in words (Feb 2016).
_NOT_NUMBERS = re.compile(
    r"\b[A-Z]+(?:_\d+)+\b|\b\d{4}-\d{2}-\d{2}\b"
    rf"|\b(?:{_MONTHS})\.?,? (?:19|20)\d{{2}}\b|\b(?:19|20)\d{{2}}-(?:0[1-9]|1[0-2])\b(?!-)"
)


# A whole number inside a name of a tool result: the 364 of "last_364_days".
_IN_NAMES = re.compile(r"(?<=[a-z]_)\d+(?![\d.])")
# A whole number is read as rounded to its closing zeros only when so many digits stand
# before them: 85,500 may state 85,487, while 500 and 2,000 are taken as they are.
ROUNDED_DIGITS = 3


def _numbers(text: str) -> list[str]:
    """The number tokens of a text, without item ids and dates."""
    return [token.replace(",", "") for token in _NUMBER.findall(_NOT_NUMBERS.sub(" ", text))]


def rounding_slack(token: str, closing_zeros: bool = True) -> float:
    """How far the value may lie from a number that states it rounded.

    Half a unit of the last decimal: 10.45 may be stated as 10.4 or as 10.5, as in the
    check of a claim. With `closing_zeros`, a whole number that has `ROUNDED_DIGITS` or
    more digits before its closing zeros may also be a rounding to those zeros: half a
    unit of the last digit that is not zero.
    """
    whole, _, fraction = token.lstrip("-").partition(".")
    if fraction:
        return 0.5 * 10.0 ** -len(fraction) + 1e-9
    digits = whole.rstrip("0")
    zeros = len(whole) - len(digits) if closing_zeros and len(digits) >= ROUNDED_DIGITS else 0
    return 0.5 * 10.0**zeros + 1e-9


def _list_lengths(source: str) -> list[int]:
    """How many entries each list of a tool result has: "the 22 methods" counts one."""
    try:
        todo = [json.loads(source)]
    except ValueError:
        return []
    lengths = []
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            todo.extend(node.values())
        elif isinstance(node, list):
            lengths.append(len(node))
            todo.extend(node)
    return lengths


def untraced_numbers(answer: str, sources: Sequence[str]) -> list[str]:
    """Numbers of ``answer`` that no source holds, allowing for rounding and percent.

    A number is traced when some number of the sources rounds to it (`rounding_slack`), or
    rounds to it at its own number of decimals when taken times 100 or divided by 100
    (0.95 and 95%), with either sign. The numbers of a source include the whole numbers
    inside its names, such as the 364 of "last_364_days", and, for a tool result, how
    many entries each of its lists has. Whole numbers up to 10 are not checked: they
    count things.
    """
    values = set()
    for source in sources:
        values.update(float(length) for length in _list_lengths(source))
        for token in (*_numbers(source), *_IN_NAMES.findall(source)):
            try:
                values.add(abs(float(token)))
            except ValueError:
                continue
    missing = []
    for token in _numbers(answer):
        decimals = len(token.partition(".")[2])
        value = abs(float(token))
        if decimals == 0 and value <= 10:
            continue
        rounded, scaled = rounding_slack(token), rounding_slack(token, closing_zeros=False)
        found = any(
            abs(candidate - value) <= rounded
            or abs(candidate * 100.0 - value) <= scaled
            or abs(candidate * 0.01 - value) <= scaled
            for candidate in values
        )
        if not found and token not in missing:
            missing.append(token)
    return missing


def withdrawn_figures(answer: str, withdrawn: Sequence[Mapping], accepted: Sequence) -> list[str]:
    """Numbers of `answer` that a withdrawn claim stated and no accepted claim carries."""

    def stated(entries: Sequence[Mapping]) -> list[str]:
        claimed = [entry["stated"] for entry in entries if isinstance(entry["stated"], dict)]
        return [
            json.dumps([claim.get(name) for name in ("estimate", "lower", "upper")], default=str)
            for claim in claimed
        ]

    kept = stated(accepted) + [entry["text"] for entry in accepted]
    not_withdrawn = untraced_numbers(answer, stated(withdrawn))
    not_kept = untraced_numbers(answer, kept)
    every = untraced_numbers(answer, [])
    return [token for token in every if token not in not_withdrawn and token in not_kept]


# ---- the session ---------------------------------------------------------------------------------


def _git(*arguments: str) -> str | None:
    """The output of a git command run in the package, or None when there is no answer."""
    try:
        done = subprocess.run(
            ["git", *arguments],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=Path(__file__).parent,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _commit() -> str | None:
    return (_git("rev-parse", "--short", "HEAD") or "").strip() or None


def _uncommitted() -> bool | None:
    """Whether the package differs from the commit: a changed file, or one git does not
    track. None when git gives no answer. The config has a hash of its own."""
    status = _git("status", "--porcelain", "--", str(Path(__file__).parents[1]))
    return None if status is None else bool(status.strip())


def _served_by_fallback(response) -> bool:
    """Whether a fallback model ran for this response: a `fallback_message` among the
    iterations of its usage, which is how the API reports it."""
    iterations = getattr(response.usage, "iterations", None) or []
    return any(getattr(entry, "type", None) == "fallback_message" for entry in iterations)


def _hash(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def _text_of(content: Sequence) -> str:
    return "".join(block.text for block in content if getattr(block, "type", None) == "text")


@dataclass
class Session:
    """One conversation with the advisor.

    Attributes:
        workspace: What the tools read.
        client: An Anthropic client, or anything with the same ``messages.stream``.
        settings: How the model is called.
        messages: The conversation as it is sent to the API.
        events: The record of the session, in order.
        tokens: Tokens used so far, by kind.
        ledger: The figures the tools returned as typed records, and the claims on them.
        clock: Seconds, for the time a model call and a tool take.
    """

    workspace: Workspace
    client: object
    settings: Settings = field(default_factory=Settings)
    messages: list = field(default_factory=list)
    events: list = field(default_factory=list)
    tokens: dict = field(default_factory=lambda: dict.fromkeys(USAGE_FIELDS, 0))
    ledger: claims.Ledger = field(default_factory=claims.Ledger)
    clock: Callable[[], float] = time.perf_counter
    started: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @property
    def cost_usd(self) -> float:
        """What the session has cost at the prices of the settings."""
        prices = self.settings.prices
        return sum(self.tokens[kind] * prices[kind] for kind in USAGE_FIELDS) / 1e6

    @property
    def answered(self) -> bool:
        """Whether the model has responded at least once in this session."""
        return any(event["type"] == "usage" for event in self.events)

    def _record(self, on_event: Callable[[dict], None] | None, **event) -> None:
        self.events.append(event)
        if on_event is not None:
            on_event(event)

    def _request(self, on_text: Callable[[str], None] | None, on_event=None):
        """One model call, streamed. Returns the complete response."""
        settings = self.settings
        request = {
            "model": settings.model,
            "max_tokens": settings.max_tokens,
            # A cache mark at the end of the prompt: the tools and the prompt are the same
            # in every session, so a later session reads them where an earlier one wrote.
            "system": [
                {
                    "type": "text",
                    "text": system_prompt(self.workspace, settings.validate_claims),
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": request_tools(settings.validate_claims),
            "messages": self.messages,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": settings.effort},
            # And one that moves with the conversation, which only grows.
            "cache_control": {"type": "ephemeral"},
        }
        if settings.fallbacks:
            open_stream = self.client.beta.messages.stream
            request.update(betas=[FALLBACK_BETA], fallbacks="default")
        else:
            open_stream = self.client.messages.stream
        failures = 0
        while True:
            try:
                with open_stream(**request) as stream:
                    for event in stream:
                        if on_text is not None and getattr(event, "type", None) == "text":
                            on_text(event.text)
                    return stream.get_final_message()
            except ValueError:
                # A tool input the SDK could not parse while it streamed: ask again.
                failures += 1
                if failures > 2:
                    raise
                self._record(
                    on_event, type="retry", text="A tool input could not be parsed; asked again."
                )

    def _count(self, usage) -> dict:
        used = {kind: int(getattr(usage, name, 0) or 0) for kind, name in USAGE_FIELDS.items()}
        for kind, count in used.items():
            self.tokens[kind] += count
        return used

    def ask(
        self,
        text: str,
        on_event: Callable[[dict], None] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> str:
        """Answer one request of the user. Returns the answer, or why there is none.

        ``on_event`` is called with every recorded step and ``on_text`` with the model's
        text as it arrives.
        """
        self.messages.append({"role": "user", "content": text})
        self._record(on_event, type="user", text=text)
        answer = ""
        checking = self.settings.validate_claims
        repairs = 0
        accepted_before, withdrawn_before = len(self.ledger.accepted), len(self.ledger.withdrawn)
        for _ in range(self.settings.max_rounds):
            if self.cost_usd >= self.settings.budget_usd:
                return self._stop(on_event, "budget", answer)
            began = self.clock()
            response = self._call(on_text, on_event)
            used = self._count(response.usage)
            served = {"seconds": round(self.clock() - began, 3)}
            if getattr(response, "model", None):
                served["model"] = response.model
            if _served_by_fallback(response):
                served["fallback"] = True
            self._record(on_event, type="usage", **used, cost_usd=round(self.cost_usd, 4), **served)
            self.messages.append({"role": "assistant", "content": response.content})
            answer = _text_of(response.content)
            if answer:
                self._record(on_event, type="text", text=answer)
            reason = response.stop_reason
            if reason == "refusal":
                return self._stop(on_event, "refusal", answer)
            if reason == "pause_turn":
                continue
            calls = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            if reason == "max_tokens":
                # A tool input cut off by the ceiling parses as a shorter one: never run it.
                return self._stop(on_event, "max_tokens", answer, calls)
            if not calls:
                break
            results = []
            for call in calls:
                self._record(on_event, type="tool_call", name=call.name, input=call.input)
                verdict, began = None, self.clock()
                if checking and call.name == claims.TOOL_NAME:
                    # Failed claims go back once per repair; after that they are withdrawn.
                    result, is_error, verdict = self.ledger.state(
                        self.workspace, call.input, final=repairs >= self.settings.max_repairs
                    )
                    repairs += bool(verdict and verdict["rejected"])
                else:
                    result, is_error = tools.call(self.workspace, call.name, call.input)
                    if checking and not is_error:
                        result = self.ledger.add(self.workspace, call.name, call.input, result)
                self._record(
                    on_event,
                    type="tool_result",
                    name=call.name,
                    is_error=is_error,
                    text=result,
                    seconds=round(self.clock() - began, 3),
                )
                if verdict is not None:
                    self._record(on_event, type="claims", **verdict)
                block = {"type": "tool_result", "tool_use_id": call.id, "content": result}
                if is_error:
                    block["is_error"] = True
                results.append(block)
            # All results of a round go back in one message.
            self.messages.append({"role": "user", "content": results})
        else:
            return self._stop(on_event, "max_rounds", answer)
        # What the model stated as a claim is no source: only what the tools returned is.
        sources = [
            event["text"]
            for event in self.events
            if event["type"] == "user"
            or (event["type"] == "tool_result" and event["name"] != claims.TOOL_NAME)
        ]
        sources.append(system_prompt(self.workspace))
        check = {"untraced_numbers": untraced_numbers(answer, sources)}
        withdrawn = self.ledger.withdrawn[withdrawn_before:]
        if checking:
            check.update(
                claims_checked=len(self.ledger.accepted) - accepted_before,
                claims_withdrawn=len(withdrawn),
                withdrawn_figures=withdrawn_figures(answer, withdrawn, self.ledger.accepted),
            )
        self._record(on_event, type="check", **check)
        if withdrawn:
            answer = f"{answer}\n\n{claims.withdrawal_notice(withdrawn)}".strip()
        return answer

    def _call(self, on_text: Callable[[str], None] | None, on_event=None):
        """A model call with the SDK's errors turned into words for the user, and recorded."""
        try:
            return self._request(on_text, on_event)
        except Exception as error:
            message = _explain(error)
            if message is None:
                raise
            self._record(on_event, type="error", kind=type(error).__name__, text=message)
            raise AgentError(message) from error

    def _stop(self, on_event, reason: str, answer: str, calls: Sequence = ()) -> str:
        """End a request early, with tool calls that will not run answered so."""
        if calls:
            unanswered = [
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": "Not run: the response was cut off.",
                    "is_error": True,
                }
                for call in calls
            ]
            self.messages.append({"role": "user", "content": unanswered})
        words = {
            "budget": f"Stopped: the session has reached its limit of "
            f"${self.settings.budget_usd:.2f} (`agent.budget_usd` in the config). It has cost "
            f"${self.cost_usd:.2f}: the limit is checked between model calls, so the call that "
            "crossed it was paid for.",
            "max_rounds": f"Stopped after {self.settings.max_rounds} model calls without a "
            "final answer (`agent.max_rounds` in the config).",
            "max_tokens": "Stopped: the response reached the token ceiling "
            "(`agent.max_tokens` in the config).",
            "refusal": "The model declined this request.",
        }[reason]
        event = {"type": "stop", "reason": reason, "text": words}
        if reason == "budget":
            # The limit is checked between calls: the call that crossed it was paid for.
            event["over_by_usd"] = round(max(self.cost_usd - self.settings.budget_usd, 0.0), 4)
        self._record(on_event, **event)
        return f"{answer}\n\n{words}".strip()

    # ---- the transcript -------------------------------------------------------------------

    def transcript(self) -> dict:
        """The session as plain data: what ``save`` writes and ``replay`` reads."""
        config_text = json.dumps(self.workspace.config, sort_keys=True, default=str)
        return {
            "version": TRANSCRIPT_VERSION,
            "started": self.started,
            "model": self.settings.model,
            "effort": self.settings.effort,
            "commit": _commit(),
            # True when the code that ran is not the code of that commit.
            "uncommitted_code": _uncommitted(),
            "config_hash": _hash(config_text),
            # The prompt as it is sent: the file, the setting filled in, the part on claims.
            "prompt_hash": _hash(system_prompt(self.workspace, self.settings.validate_claims)),
            "test_unlocked": self.workspace.allow_test,
            "tokens": dict(self.tokens),
            "cost_usd": round(self.cost_usd, 4),
            "budget_usd": self.settings.budget_usd,
            "over_budget_usd": round(max(self.cost_usd - self.settings.budget_usd, 0.0), 4),
            "validate_claims": self.settings.validate_claims,
            "claims_checked": len(self.ledger.accepted),
            "claims_withdrawn": len(self.ledger.withdrawn),
            "events": self.events,
        }

    def save(self, folder: str | Path) -> Path:
        """Write the transcript to ``folder`` under a name made from the start time."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"session_{re.sub(r'[^0-9T]', '', self.started)[:15]}.json"
        path.write_text(json.dumps(self.transcript(), indent=1, ensure_ascii=False), "utf-8")
        return path


def _explain(error: Exception) -> str | None:
    """Words for an error of the Anthropic SDK, or None for any other error."""
    try:
        import anthropic
    except ImportError:
        return None
    no_credentials = (
        "No valid Anthropic credentials. Sign in with `ant auth login` or set the "
        "ANTHROPIC_API_KEY environment variable, then try again."
    )
    # With no credentials at all the SDK raises a TypeError when it builds the request.
    if isinstance(error, TypeError) and "authentication method" in str(error):
        return no_credentials
    if isinstance(error, anthropic.AuthenticationError):
        return no_credentials
    if isinstance(error, anthropic.PermissionDeniedError):
        return f"The credentials do not allow this request: {error.message}"
    if isinstance(error, anthropic.NotFoundError):
        return f"Model or endpoint not found (`agent.model` in the config): {error.message}"
    if isinstance(error, anthropic.RateLimitError):
        return "Rate limited by the API after the SDK's own retries. Try again in a minute."
    if isinstance(error, anthropic.BadRequestError):
        return f"The API rejected the request: {error.message}"
    if isinstance(error, anthropic.APIStatusError):
        return f"The API answered with an error ({error.status_code}): {error.message}"
    if isinstance(error, anthropic.APIConnectionError):
        return "Could not reach the API. Check the network connection."
    if isinstance(error, anthropic.AnthropicError):
        return f"The Anthropic client failed: {error}"
    return None
