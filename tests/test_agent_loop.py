"""The agent loop with a scripted client: no network, no key, no Anthropic SDK needed."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from invopt import cli
from invopt.agent import loop, replay, tools
from invopt.agent.workspace import Workspace

ITEM = "FOODS_1_001"


def text(words: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=words)


def use(name: str, call_id: str = "call_1", **arguments) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=arguments)


def reply(*blocks, stop: str | None = None, **usage) -> SimpleNamespace:
    """A response of the model. It stops for tools if it asks for any."""
    asked = any(block.type == "tool_use" for block in blocks)
    counts = {"input_tokens": 1000, "output_tokens": 100, **usage}
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop or ("tool_use" if asked else "end_turn"),
        usage=SimpleNamespace(**counts),
    )


class Stream:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def __iter__(self):
        if isinstance(self.response, Exception):
            raise self.response
        for block in self.response.content:
            if block.type == "text":
                yield SimpleNamespace(type="text", text=block.text)
            else:
                yield SimpleNamespace(type="input_json", partial_json="{}")

    def get_final_message(self):
        return self.response


class Client:
    """Answers with the scripted responses in order and keeps what it was sent."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[dict] = []
        self.endpoints: list[str] = []
        self.messages = SimpleNamespace(stream=self._stream("messages"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream("beta")))

    def _stream(self, endpoint: str):
        def stream(**request):
            self.endpoints.append(endpoint)
            # The loop sends its own list and goes on appending to it: keep a copy.
            self.requests.append({**request, "messages": copy.copy(request["messages"])})
            return Stream(self.script.pop(0))

        return stream


@pytest.fixture(scope="module")
def ws(agent_world) -> Workspace:
    return Workspace.from_config(agent_world.config)


def session(ws, *script, **settings) -> tuple[loop.Session, Client]:
    client = Client(*script)
    return loop.Session(ws, client, loop.Settings(**settings)), client


def kinds(events: list[dict]) -> list[str]:
    return [event["type"] for event in events]


def test_the_loop_runs_the_tools_the_model_asks_for_and_returns_its_answer(ws):
    chat, client = session(
        ws,
        reply(
            text("Let me look at the item."),
            use("profile_item", "a", item_id=ITEM),
            use("find_items", "b", limit=3),
        ),
        reply(text("Keep the reference method.")),
    )
    seen, streamed = [], []
    answer = chat.ask("What should I do with it?", on_event=seen.append, on_text=streamed.append)

    assert answer == "Keep the reference method."
    assert streamed == ["Let me look at the item.", "Keep the reference method."]
    assert seen == chat.events
    assert kinds(chat.events) == [
        "user",
        "usage",
        "text",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "usage",
        "text",
        "check",
    ]
    # The second request holds the whole exchange: the request, the model's turn as it
    # came, and both results in one message, each answering its own call.
    first, second = client.requests
    assert first["messages"] == [{"role": "user", "content": "What should I do with it?"}]
    sent = second["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant", "user"]
    assert len(sent[1]["content"]) == 3
    results = sent[2]["content"]
    assert [block["tool_use_id"] for block in results] == ["a", "b"]
    assert all(block["type"] == "tool_result" and "is_error" not in block for block in results)
    # The results are those of the tools themselves.
    assert results[0]["content"] == tools.call(ws, "profile_item", {"item_id": ITEM})[0]
    assert json.loads(results[1]["content"])["shown"] == 3


def test_every_request_has_the_same_prompt_and_tools_and_can_be_cached(ws):
    chat, client = session(
        ws,
        reply(use("list_methods")),
        reply(text("Two methods.")),
        reply(text("Yes.")),
        effort="high",
        model="claude-test",
    )
    chat.ask("Which methods are there?")
    chat.ask("Sure?")
    assert len(client.requests) == 3
    for request in client.requests:
        assert request["system"] == client.requests[0]["system"]
        assert request["tools"] == client.requests[0]["tools"] == loop.request_tools()
        assert request["cache_control"] == {"type": "ephemeral"}
        # One block, with a cache mark at its end: the tools and the prompt are what
        # sessions share, and the mark of the request moves with the conversation.
        (block,) = request["system"]
        assert block["type"] == "text" and block["cache_control"] == {"type": "ephemeral"}
        assert block["text"] == loop.system_prompt(ws, with_claims=True)
        assert request["thinking"] == {"type": "adaptive"}
        assert request["output_config"] == {"effort": "high"}
        assert request["model"] == "claude-test" and request["max_tokens"] == 16000
        assert "tool_choice" not in request and "temperature" not in request
    # The conversation only grows: each request starts with the one before it.
    for earlier, later in zip(client.requests, client.requests[1:], strict=False):
        assert later["messages"][: len(earlier["messages"])] == earlier["messages"]
    assert len(client.requests[2]["messages"]) == 5

    prompt = client.requests[0]["system"][0]["text"]
    assert "{setting}" not in prompt and "The test period is locked" in prompt
    assert "store CA_1" in prompt and "20 times a day of holding" in prompt
    assert "Reference method: tsb_negbin" in prompt
    # The tool that takes claims comes last, after the nine that read.
    assert [tool["name"] for tool in loop.request_tools()] == [*tools.TOOLS, "state_claims"]
    assert prompt.endswith(loop.claims.prompt_section()) and "## Claims" in prompt


def test_without_the_validator_the_request_is_the_agent_as_it_was(ws):
    chat, client = session(
        ws,
        reply(use("simulate_item", "a", **SIMULATE)),
        reply(text("Done.")),
        validate_claims=False,
    )
    chat.ask("How does it do?")
    first, second = client.requests
    assert first["tools"] == tools.api_tools() and "## Claims" not in first["system"][0]["text"]
    # The tool result goes back as the tool gave it, with nothing on how to cite it.
    sent = second["messages"][-1]["content"][0]["content"]
    assert sent == tools.call(ws, "simulate_item", SIMULATE)[0]
    assert chat.events[-1] == {"type": "check", "untraced_numbers": []}
    assert chat.transcript()["validate_claims"] is False


def test_a_declined_request_can_fall_back_only_when_the_setting_says_so(ws):
    chat, client = session(ws, reply(text("Hello.")))
    chat.ask("Hello")
    assert client.endpoints == ["beta"]
    assert client.requests[0]["betas"] == [loop.FALLBACK_BETA]
    assert client.requests[0]["fallbacks"] == "default"

    chat, client = session(ws, reply(text("Hello.")), fallbacks=False)
    chat.ask("Hello")
    assert client.endpoints == ["messages"]
    assert "betas" not in client.requests[0] and "fallbacks" not in client.requests[0]


def test_a_tool_error_goes_back_to_the_model_which_can_try_again(ws):
    chat, client = session(
        ws,
        reply(use("profile_item", "a", item_id="FOODS_1_01")),
        reply(use("profile_item", "b", item_id=ITEM)),
        reply(text("Found it.")),
    )
    assert chat.ask("Profile FOODS_1_01") == "Found it."
    first = client.requests[1]["messages"][-1]["content"][0]
    assert first["is_error"] is True and "No item 'FOODS_1_01'" in first["content"]
    second = client.requests[2]["messages"][-1]["content"][0]
    assert "is_error" not in second
    results = [event for event in chat.events if event["type"] == "tool_result"]
    assert [event["is_error"] for event in results] == [True, False]


def test_the_test_period_stays_locked_whatever_the_model_asks(ws, agent_world):
    chat, client = session(
        ws,
        reply(
            use("score_methods", "a", methods=["tsb_negbin"], part="test"),
            use("portfolio_results", "b", topic="cost_ratio", part="test"),
            use("get_forecast", "c", item_id=ITEM, method="tsb_negbin", part="test"),
        ),
        reply(text("The test period is locked.")),
    )
    chat.ask("Which method is best on the test period?")
    results = client.requests[1]["messages"][-1]["content"]
    assert len(results) == 3
    assert all(block["is_error"] and "locked" in block["content"] for block in results)

    # Unlocked by the user, the prompt says so and the tool answers.
    opened = Workspace.from_config(agent_world.config, allow_test=True)
    chat, client = session(
        opened,
        reply(use("score_methods", "a", methods=["tsb_negbin"], part="test")),
        reply(text(".")),
    )
    chat.ask("Final report, please.")
    assert "The test period is unlocked" in client.requests[0]["system"][0]["text"]
    assert "is_error" not in client.requests[1]["messages"][-1]["content"][0]
    assert chat.transcript()["test_unlocked"] is True


def test_the_cost_counts_every_kind_of_token(ws):
    chat, _ = session(
        ws,
        reply(
            text("Hi."),
            input_tokens=1_000_000,
            output_tokens=100_000,
            cache_creation_input_tokens=200_000,
            cache_read_input_tokens=3_000_000,
        ),
        reply(text("Hi again."), input_tokens=None, output_tokens=50_000),
        budget_usd=100.0,
    )
    chat.ask("Hello")
    assert chat.tokens == {
        "input": 1_000_000,
        "output": 100_000,
        "cache_write": 200_000,
        "cache_read": 3_000_000,
    }
    assert chat.cost_usd == pytest.approx(4.0 + 2.0 + 1.0 + 0.6)
    chat.ask("Hello")
    assert chat.tokens["output"] == 150_000 and chat.tokens["input"] == 1_000_000
    assert chat.cost_usd == pytest.approx(8.6)
    usage = [event for event in chat.events if event["type"] == "usage"]
    assert usage[0]["cost_usd"] == 7.6 and usage[1]["output"] == 50_000

    cheap = loop.Settings.from_config({"agent": {"prices": {"output": 2.0}, "max_rounds": 3}})
    assert cheap.prices == {**loop.DEFAULT_PRICES, "output": 2.0} and cheap.max_rounds == 3
    assert loop.Settings.from_config({}) == loop.Settings()
    with pytest.raises(ValueError, match=r"Unknown keys .*budjet_usd"):
        loop.Settings.from_config({"agent": {"budjet_usd": 0.1}})


def test_a_session_records_what_each_request_took(ws, tmp_path, monkeypatch):
    served = reply(text("Use TSB."), input_tokens=2000, output_tokens=300)
    served.model = "claude-fallback"
    served.usage.iterations = [
        SimpleNamespace(type="message"),
        SimpleNamespace(type="fallback_message"),
    ]
    broken = ValueError("Unable to parse tool parameter JSON")
    chat, client = session(
        ws,
        reply(use("profile_item", "a", item_id="FOODS_1_01"), use("list_methods", "b")),
        broken,
        served,
        reply(text("Yes.")),
    )
    # A clock that moves 2.5 seconds between two readings: every model call and every
    # tool takes that long, and a call that is asked again counts once.
    ticks = iter(range(1000))
    chat.clock = lambda: 2.5 * next(ticks)
    chat.ask("Which method\nfor FOODS_1_01?")
    chat.ask("Sure?")
    assert len(client.requests) == 4

    usage = [event for event in chat.events if event["type"] == "usage"]
    assert [event["seconds"] for event in usage] == [2.5, 2.5, 2.5]
    assert "fallback" not in usage[0] and "model" not in usage[0]
    assert usage[1]["fallback"] is True and usage[1]["model"] == "claude-fallback"
    tools_run = [event for event in chat.events if event["type"] == "tool_result"]
    assert [event["seconds"] for event in tools_run] == [2.5, 2.5]
    retries = [event for event in chat.events if event["type"] == "retry"]
    assert retries == [{"type": "retry", "text": "A tool input could not be parsed; asked again."}]

    kept = chat.transcript()
    first, second = replay.requests(kept)
    assert first == {
        "request": "Which method\nfor FOODS_1_01?",
        "model_calls": 2,
        "tool_calls": 2,
        "tool_errors": 1,
        "input": 3000,
        "output": 400,
        "cache_read": 0,
        "cache_write": 0,
        "cost_usd": 0.02,
        "model_seconds": 5.0,
        "tool_seconds": 5.0,
        "fallback_calls": 1,
        "retries": 1,
        "errors": 0,
        "claims_checked": 0,
        "claims_withdrawn": 0,
        "untraced_numbers": 0,
        "stopped": None,
    }
    assert (second["model_calls"], second["cost_usd"], second["model_seconds"]) == (1, 0.006, 2.5)
    assert second["tool_calls"] == 0 and second["fallback_calls"] == 0

    lines = replay.summary(kept)
    assert lines[1] == "  1. Which method for FOODS_1_01?" and "  2. Sure?" in lines
    printed = " ".join(line.strip() for line in lines)
    assert "2 model calls, 2 tool calls (1 refused); 3,000 tokens in, 400 out, 0 read" in printed
    assert "$0.0200; 5.0 s model, 5.0 s tools" in printed
    assert "served by the fallback model: 1; retries: 1" in printed
    assert all(len(line) <= replay.WIDTH for line in lines)
    assert replay.describe(usage[1])[0].endswith(
        "$0.0200 so far; 2.5 s; served by the fallback model claude-fallback]"
    )
    assert replay.describe(retries[0]) == [
        "  [retry: A tool input could not be parsed; asked again.]"
    ]

    # The replay ends with the same lines, and a stop is named in them.
    played: list[str] = []
    replay.play(chat.save(tmp_path), write=played.append)
    assert played[-len(lines) :] == lines
    again = reply(use("list_methods"))
    chat, _ = session(ws, again, again, max_rounds=2, budget_usd=100.0)
    chat.ask("Keep listing.")
    assert "stopped: max_rounds" in " ".join(replay.summary(chat.transcript()))

    # The record says whether the code that ran is the code of the commit it names.
    seen = []

    def git(*arguments):
        seen.append(arguments)
        if arguments[0] == "rev-parse":
            return "abc1234\n"
        return answers.pop(0) if answers else ""

    monkeypatch.setattr(loop, "_git", git)
    answers = [" M src/invopt/agent/loop.py\n?? src/invopt/agent/new.py\n", "", None]
    changed, clean, unknown = (chat.transcript() for _ in range(3))
    assert (changed["commit"], changed["uncommitted_code"]) == ("abc1234", True)
    assert clean["uncommitted_code"] is False and unknown["uncommitted_code"] is None
    # Only the package is asked about: a report or a session next to it is no code.
    asked = [arguments for arguments in seen if arguments[0] == "status"][0]
    assert asked[:3] == ("status", "--porcelain", "--") and asked[3].endswith("invopt")
    assert (
        replay.header(changed)[-1] == "The code that ran had changes that are not in that commit."
    )
    assert len(replay.header(clean)) == len(replay.header(unknown)) == 2
    assert replay.header(clean)[0].endswith("commit abc1234")

    # The prompt as it was sent has a hash, and it is another prompt without the claims.
    assert len(kept["prompt_hash"]) == 16
    plain, _ = session(ws, validate_claims=False)
    assert plain.transcript()["prompt_hash"] != kept["prompt_hash"]


def test_the_default_settings_are_those_of_the_config():
    config = cli.load_config(cli.DEFAULT_CONFIG)
    assert loop.Settings.from_config(config) == loop.Settings()
    assert loop.Settings().model == "claude-opus-5-5"


def test_a_session_stops_before_a_call_it_cannot_pay_for(ws):
    again = reply(use("list_methods"), input_tokens=100_000)  # 0.40 dollars a call
    chat, client = session(ws, again, again, again, again, budget_usd=1.0)
    answer = chat.ask("Keep listing.")
    assert len(client.requests) == 3
    assert chat.cost_usd == pytest.approx(1.206) and "limit of $1.00" in answer
    assert chat.events[-1]["type"] == "stop" and chat.events[-1]["reason"] == "budget"
    # The limit is a stopping control, not a cap: the session records what it went over by.
    assert chat.events[-1]["over_by_usd"] == 0.206 and "It has cost $1.21" in answer
    kept = chat.transcript()
    assert kept["budget_usd"] == 1.0 and kept["over_budget_usd"] == 0.206
    # The tools of the last call ran and were answered, so the conversation is whole.
    assert chat.messages[-1]["content"][0]["type"] == "tool_result"
    # Nothing more is sent in this session.
    assert "limit of $1.00" in chat.ask("One more?")
    assert len(client.requests) == 3


def test_a_request_stops_after_its_rounds(ws):
    again = reply(use("list_methods"))
    chat, client = session(ws, again, again, again, again, max_rounds=3, budget_usd=100.0)
    answer = chat.ask("Keep listing.")
    assert len(client.requests) == 3 and "after 3 model calls" in answer
    assert chat.events[-1]["reason"] == "max_rounds"
    assert "check" not in kinds(chat.events)


def test_a_response_cut_off_in_a_tool_call_runs_no_tool(ws):
    chat, client = session(
        ws,
        reply(text("Looking"), use("profile_item", "a", item_id="FOODS"), stop="max_tokens"),
        reply(text("Now with more room.")),
    )
    answer = chat.ask("Profile it.")
    assert answer.startswith("Looking") and "token ceiling" in answer
    assert "tool_call" not in kinds(chat.events) and "tool_result" not in kinds(chat.events)
    # The cut-off call is answered as not run, so the next request is well formed.
    closing = chat.messages[-1]["content"][0]
    assert closing == {
        "type": "tool_result",
        "tool_use_id": "a",
        "content": "Not run: the response was cut off.",
        "is_error": True,
    }
    assert chat.ask("Again.") == "Now with more room."
    assert [message["role"] for message in client.requests[1]["messages"]] == [
        "user",
        "assistant",
        "user",
        "user",
    ]


def test_a_refusal_ends_the_request_and_a_paused_turn_is_sent_back(ws):
    chat, client = session(ws, reply(text("I cannot."), use("list_methods"), stop="refusal"))
    answer = chat.ask("Something else entirely.")
    assert "The model declined this request." in answer
    assert chat.events[-1]["reason"] == "refusal" and len(client.requests) == 1
    assert "tool_call" not in kinds(chat.events)

    chat, client = session(ws, reply(text("One moment"), stop="pause_turn"), reply(text("Done.")))
    assert chat.ask("Go on.") == "Done."
    assert [message["role"] for message in client.requests[1]["messages"]] == ["user", "assistant"]


def test_a_tool_input_that_cannot_be_parsed_is_asked_for_again(ws):
    broken = ValueError("Unable to parse tool parameter JSON")
    chat, client = session(ws, broken, broken, reply(text("There.")))
    assert chat.ask("Hello") == "There."
    assert len(client.requests) == 3
    assert all(request["messages"] == client.requests[0]["messages"] for request in client.requests)

    chat, client = session(ws, broken, broken, broken, reply(text("There.")))
    with pytest.raises(ValueError, match="Unable to parse"):
        chat.ask("Hello")
    assert len(client.requests) == 3


def test_numbers_are_traced_to_their_sources():
    sources = [
        '{"fill_rate_pct": 95.47, "difference_pct": {"value": -13.58, "lower": -16.0}}',
        '{"level": 0.8696, "units": 1223, "cost": 85487.05, "date": "2016-02-28"}',
        "What about FOODS_3_090 at a 97.5% fill rate?",
    ]
    traced = (
        "The fill rate is 95.5%, about 95 percent. It needs 13.6% less stock (interval to -16). "
        "Level 0.87, that is 87%. Order up to 1,223 units; cost 85,487 dollars. "
        "You asked for 97.5%. Item FOODS_3_090 on 2016-02-28, with 3 methods over 2 parts."
    )
    assert loop.untraced_numbers(traced, sources) == []
    invented = "The fill rate is 96.2% and the cost 3.41 a day, or 41 units; again 96.2%."
    assert loop.untraced_numbers(invented, sources) == ["96.2", "3.41", "41"]
    assert loop.untraced_numbers("No numbers here.", sources) == []
    assert loop.untraced_numbers("It is 95.5.", []) == ["95.5"]
    # A half is stated either way, and no further.
    half = ['{"upper": -10.45}']
    assert loop.untraced_numbers("Between 10.4 and 10.5, not 10.6 or 10.3.", half) == [
        "10.6",
        "10.3",
    ]


def test_a_number_rounded_to_its_closing_zeros_is_traced():
    """Both false alarms of the development set of 2026-12-16, and what stays flagged."""
    sources = [
        '{"holding_cost": 85487.0, "other": 120380.0, "stock": 30348.2, "lead_7": 59776.4}',
        '{"units_per_day": {"last_364_days": 5.15, "last_28_days": 0.0}, "price": 512.4}',
        "What about FOODS_3_441?",
    ]
    rounded = "About $85,500 and $120,400 of holding cost; stock of 30,300 or 30,350."
    assert loop.untraced_numbers(rounded, sources) == []
    # Half a unit of the last digit that is not zero, and no further.
    assert loop.untraced_numbers("85,400 or 85,600; 30,400.", sources) == [
        "85400",
        "85600",
        "30400",
    ]
    # Fewer than three digits before the zeros: the number is taken as it is.
    assert loop.untraced_numbers("About 85,000, or 500, or 30,000.", sources) == [
        "85000",
        "500",
        "30000",
    ]
    # A difference of two figures is in no source, however it is rounded.
    assert loop.untraced_numbers("By my own subtraction, 29,400 more.", sources) == ["29400"]
    # A rounding to zeros is not combined with the reading as a percent.
    assert loop.untraced_numbers("That is 51,200.", sources) == ["51200"]
    # A number inside a name of a tool result is a number of that result.
    assert loop.untraced_numbers("Over the last 364 days and the last 28.", sources) == []
    assert loop.untraced_numbers("Over the last 441 days.", sources) == ["441"]


def test_how_many_entries_a_list_of_a_tool_result_has_is_traced():
    """The false alarm of the second development run: "8 of the 22 methods"."""
    methods = [{"method": f"m{i}", "stored_forecast": i < 2} for i in range(22)]
    sources = [json.dumps({"methods": methods, "notes": ["a", "b"], "rows": [[1] * 12]})]
    assert loop.untraced_numbers("I scored 8 of the 22 methods, in rows of 12.", sources) == []
    assert loop.untraced_numbers("The repository has 23 methods.", sources) == ["23"]
    # Text that is no tool result has no lists to count.
    assert loop.untraced_numbers("All 22 of them.", ["Which of the methods is best?"]) == ["22"]


def test_a_date_in_words_is_no_number_of_an_answer():
    sources = ['{"cost_per_day": 501.62, "days": 306}']
    for said in (
        "From Apr 2015 to Feb 2016 the cost was 501.62 dollars a day.",
        "Validation (2015-04 to 2016-02): 501.62 dollars a day over 306 days.",
        "Between March and May 2016, or in September, 2015, nothing is shown.",
        "On 2016-02-28 it was 501.62.",
    ):
        assert loop.untraced_numbers(said, sources) == [], said
    # A year that stands alone, or after a word that is no month, is still a number.
    assert loop.untraced_numbers("In 2016 it cost 501.62.", sources) == ["2016"]
    assert loop.untraced_numbers("About 2015 units a day.", sources) == ["2015"]
    assert loop.untraced_numbers("The 2015-13 run cost 501.62.", sources) == ["2015", "-13"] or (
        loop.untraced_numbers("The 2015-13 run cost 501.62.", sources) == ["2015", "13"]
    )


def test_the_slack_of_a_rounded_number():
    assert loop.rounding_slack("10.4") == pytest.approx(0.05)
    assert loop.rounding_slack("-13.58") == pytest.approx(0.005)
    assert loop.rounding_slack("544") == pytest.approx(0.5)
    assert loop.rounding_slack("85500") == pytest.approx(50.0)
    assert loop.rounding_slack("120000") == pytest.approx(0.5)
    assert loop.rounding_slack("1250") == pytest.approx(5.0)
    assert loop.rounding_slack("85500", closing_zeros=False) == pytest.approx(0.5)


def test_an_answer_with_a_number_no_tool_returned_is_flagged(ws):
    outcome = json.loads(tools.call(ws, "simulate_item", SIMULATE)[0])["outcome"]
    fill = outcome["fill_rate_pct"]
    chat, _ = session(
        ws,
        reply(use("simulate_item", "a", **SIMULATE)),
        reply(text(f"The fill rate is {fill}% at the 0.9 level.")),
        reply(text(f"The fill rate is {fill}% and it saves 4321.5 dollars a year.")),
    )
    chat.ask("How does FOODS_1_001 do at 0.9?")
    assert chat.events[-1]["type"] == "check" and chat.events[-1]["untraced_numbers"] == []
    chat.ask("And in money?")
    assert chat.events[-1]["untraced_numbers"] == ["4321.5"]
    # No claim was stated, and the record of the check says so.
    assert chat.events[-1]["claims_checked"] == 0 and chat.events[-1]["claims_withdrawn"] == 0


SIMULATE = {"item_id": ITEM, "method": "tsb_negbin", "service_level": 0.9}


def test_a_session_is_kept_and_played_back_without_a_client(ws, tmp_path):
    chat, _ = session(
        ws,
        reply(use("profile_item", "a", item_id="FOODS_1_01"), use("list_methods", "b")),
        reply(text("Use TSB.\nIt is the reference.")),
        effort="low",
    )
    chat.ask("Which method for FOODS_1_01?")
    path = chat.save(tmp_path / "sessions")
    assert path.parent == tmp_path / "sessions" and path.name.startswith("session_2")

    kept = replay.load(path)
    assert kept == json.loads(json.dumps(chat.transcript()))
    assert kept["version"] == loop.TRANSCRIPT_VERSION and kept["effort"] == "low"
    assert kept["model"] == "claude-opus-5-5" and kept["test_unlocked"] is False
    assert kept["tokens"]["input"] == 2000 and kept["cost_usd"] == round(chat.cost_usd, 4)
    assert len(kept["config_hash"]) == 16

    lines: list[str] = []
    assert replay.play(path, write=lines.append) == kept
    printed = "\n".join(lines)
    assert "model claude-opus-5-5, effort low" in printed and "Test period locked" in printed
    assert "USER\n  Which method for FOODS_1_01?" in printed
    assert 'tool  profile_item {"item_id": "FOODS_1_01"}' in printed
    assert "  < error  No item 'FOODS_1_01'" in printed
    assert "characters)" in printed  # the long list of methods is cut
    assert "ADVISOR\n  Use TSB.\n  It is the reference." in printed
    assert "[check: every number of the answer is in a tool result or the request]" in printed
    assert all(len(line) <= replay.WIDTH for line in lines)

    flagged = replay.describe({"type": "check", "untraced_numbers": ["4321.5", "7.7"]})
    assert flagged == ["  [check: not found in any tool result: 4321.5, 7.7]"]
    assert replay.describe({"type": "stop", "reason": "budget", "text": "Stopped."}) == [
        "",
        "  ! Stopped.",
    ]

    other = tmp_path / "other.json"
    other.write_text(json.dumps({"version": 0, "events": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a session transcript"):
        replay.load(other)


def test_the_command_recommends_by_the_rule_and_plays_a_session_back(
    ws, agent_world, tmp_path, capsys
):
    config = str(agent_world.config_path)
    cli.main(["agent", "--item", ITEM, "--config", config])
    printed = capsys.readouterr().out
    assert printed.startswith(f"Item {ITEM} (") and "Order-up-to level:" in printed
    assert "Service level: 0.8696" in printed

    cli.main(["agent", "--item", ITEM, "--fill-rate", "0.8", "--config", config])
    assert "validation fill rate for this item is at least 80%" in capsys.readouterr().out

    cli.main(["agent", "--item", ITEM, "--cost-ratio", "4", "--config", config])
    assert "Service level: 0.5714" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="No item 'NOTHING'"):
        cli.main(["agent", "--item", "NOTHING", "--config", config])

    chat, _ = session(ws, reply(text("Hello.")))
    chat.ask("Hello")
    path = chat.save(tmp_path)
    # A replay reads no config and no data.
    cli.main(["agent", "--replay", str(path), "--config", str(tmp_path / "missing.yaml")])
    assert "ADVISOR\n  Hello." in capsys.readouterr().out


def test_the_agent_command_talks_to_the_client_and_saves_the_session(
    agent_world, monkeypatch, capsys
):
    client = Client(reply(use("list_methods")), reply(text("Two methods and a rule.")))
    monkeypatch.setattr(loop, "make_client", lambda: client)
    config = str(agent_world.config_path)
    cli.main(["agent", "--ask", "Which methods are there?", "--config", config])
    printed = capsys.readouterr().out
    assert "Advisor: " in printed and "Two methods and a rule." in printed
    assert "tool  list_methods {}" in printed and "Session saved to" in printed
    assert "Per request (seconds: the model calls and the tools, as measured):" in printed
    assert "2 model calls, 1 tool calls (0 refused)" in " ".join(printed.split())
    saved = list((agent_world.reports / "agent_sessions").glob("session_*.json"))
    assert len(saved) == 1
    assert kinds(replay.load(saved[0])["events"])[:3] == ["user", "usage", "tool_call"]

    def no_client():
        raise loop.AgentError("No valid Anthropic credentials.")

    monkeypatch.setattr(loop, "make_client", no_client)
    with pytest.raises(SystemExit, match="No valid Anthropic credentials"):
        cli.main(["agent", "--ask", "Hello", "--config", config])
    assert len(list((agent_world.reports / "agent_sessions").glob("*.json"))) == 1

    # A session in which the client fails on a call is kept, with the error in it.
    pytest.importorskip("anthropic")
    failing = Client(TypeError('"Could not resolve authentication method."'))
    monkeypatch.setattr(loop, "make_client", lambda: failing)
    cli.main(["agent", "--ask", "Hello", "--config", config])
    printed = capsys.readouterr().out
    assert "No valid Anthropic credentials" in printed
    assert "errors of the client: 1" in " ".join(printed.split())
    saved = (agent_world.reports / "agent_sessions").glob("session_*.json")
    assert any(kinds(replay.load(path)["events"]) == ["user", "error"] for path in saved)


def test_an_error_of_the_client_is_said_in_words(ws):
    missing = TypeError('"Could not resolve authentication method. Expected one of ..."')
    chat, _ = session(ws, missing)
    anthropic = pytest.importorskip("anthropic")
    with pytest.raises(loop.AgentError, match="ant auth login"):
        chat.ask("Hello")
    # The error is part of the record of the session.
    failed = chat.events[-1]
    assert failed["type"] == "error" and failed["kind"] == "TypeError"
    assert failed["text"].startswith("No valid Anthropic credentials.")
    assert replay.requests(chat.transcript())[0]["errors"] == 1
    assert replay.describe(failed)[1].startswith("  ! TypeError: No valid Anthropic credentials.")
    assert "errors of the client: 1" in " ".join(replay.summary(chat.transcript()))
    assert loop._explain(anthropic.APIConnectionError(request=None)) == (
        "Could not reach the API. Check the network connection."
    )
    assert loop._explain(KeyError("x")) is None
    # An error that is not the client's is not swallowed.
    chat, _ = session(ws, KeyError("x"))
    with pytest.raises(KeyError):
        chat.ask("Hello")


def test_the_page_recommends_chats_and_replays(agent_world, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from invopt.agent import app

    def said(tab) -> list[str]:
        return [block.value for message in tab.chat_message for block in message.markdown]

    monkeypatch.setenv("INVOPT_CONFIG", str(agent_world.config_path))
    monkeypatch.delenv("INVOPT_FINAL_REPORT", raising=False)
    sessions = agent_world.reports / "agent_sessions"
    before = set(sessions.glob("*.json")) if sessions.is_dir() else set()

    page = AppTest.from_file(app.__file__, default_timeout=120).run()
    assert not page.exception
    assert "Test period **locked**" in page.sidebar.markdown[0].value

    # The rule, with no client at all.
    def no_client():
        raise loop.AgentError("No valid Anthropic credentials.")

    monkeypatch.setattr(loop, "make_client", no_client)
    page.button(key="rule_go").click().run()
    assert not page.exception
    assert [tile.label for tile in page.metric] == [
        "Service level",
        "Order up to",
        "Fill rate on validation",
        "Cost per day",
    ]
    assert page.metric[0].value == "0.8696" and ITEM in page.subheader[0].value

    # A question without credentials says so and starts no session.
    page.chat_input[0].set_value("Which methods are there?").run()
    assert [error.value for error in page.error] == ["No valid Anthropic credentials."]
    assert f"chat:{agent_world.config_path}:False" not in page.session_state

    # With a client: the tools run, the answer is shown and the session is saved.
    client = Client(
        reply(text("One moment."), use("list_methods")),
        reply(text("Two methods, and it costs $3.50 a day.")),
    )
    monkeypatch.setattr(loop, "make_client", lambda: client)
    page.chat_input[0].set_value("Which methods are there?").run()
    assert not page.exception and len(client.requests) == 2
    shown = said(page.tabs[1])
    assert shown == [
        "Which methods are there?",
        "One moment.",
        "Two methods, and it costs \\$3.50 a day.",
    ]
    assert any(box.label.startswith("tool: list_methods") for box in page.expander)
    # In the tab of the chat: the replay may show the same session, with the same warning.
    assert [warning.value for warning in page.tabs[1].warning] == [
        "Not found in any tool result: 3.50. Check these numbers before you use them."
    ]
    saved = set(sessions.glob("*.json")) - before
    assert len(saved) == 1

    # The next run draws the same conversation from the record, and so does the replay.
    page.run()
    assert said(page.tabs[1]) == shown
    kept = saved.pop()
    assert kept.name in [str(option) for option in page.selectbox(key="replay").options]
    page.selectbox(key="replay").select(kept).run()
    assert not page.exception and said(page.tabs[2]) == shown


def test_the_page_replays_a_session_with_no_data(tmp_path, monkeypatch):
    """A clone with no data still shows a recorded session: the examples of the repo."""
    pytest.importorskip("streamlit")
    import shutil

    import yaml
    from streamlit.testing.v1 import AppTest

    from invopt.agent import app

    repo = Path(cli.__file__).resolve().parents[2]
    examples = repo / "reports" / "agent_sessions" / "examples"
    config = cli.load_config(repo / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(tmp_path / "no_data")
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    shutil.copytree(examples, tmp_path / "reports" / "agent_sessions" / "examples")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("INVOPT_CONFIG", str(path))
    monkeypatch.delenv("INVOPT_FINAL_REPORT", raising=False)

    page = AppTest.from_file(app.__file__, default_timeout=120).run()

    assert not page.exception and not page.error
    assert "played back without them" in page.info[0].value
    assert len(page.tabs) == 0  # the rule and the agent are not offered
    asked = [block.value for message in page.chat_message for block in message.markdown]
    assert asked and "Today I may order 60 units in all" in asked[0]
    assert any("Checked claim k1" in caption.value for caption in page.caption)
