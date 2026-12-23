"""The advisor as a browser page. Start it with ``invopt app``.

Three tabs. "Recommend" is the fixed rule: it needs no key and calls no model. "Ask" is
the agent on the Claude API: it needs credentials, and its use is billed to them. "Replay"
shows a saved session. All three read stored results only; nothing here fits a model.
With no data on the machine the page shows the replay alone, which needs none.

The page is presentation. What it shows comes from ``invopt.agent.tools`` and
``invopt.agent.loop``, which have the tests.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from invopt import cli
from invopt.agent import loop, replay, tools
from invopt.agent.workspace import ToolError, Workspace
from invopt.compare import label_of

EXAMPLES = (
    "Which forecasting method should I use for FOODS_3_090, and where do I set its order level?",
    "Is LightGBM really better than TSB for lumpy items, or is that noise?",
    "What happens to the stock I need if the lead time goes from 2 days to 7?",
)


@st.cache_resource(show_spinner="Loading the data and the stored results ...")
def _workspace(config_path: str, allow_test: bool) -> Workspace:
    return Workspace.from_config(cli.load_config(config_path), allow_test=allow_test)


def _plain(text: str) -> str:
    """Text for ``st.markdown``: a dollar sign is money here, not the start of a formula."""
    return text.replace("$", "\\$")


def _sidebar(config_path: str) -> Workspace:
    with st.sidebar:
        st.header("Setting")
        final = st.checkbox(
            "Final report: unlock the test period",
            value=bool(os.environ.get("INVOPT_FINAL_REPORT")),
            help="Methods and levels are chosen on the validation part. The test period is "
            "for reported results only, so it stays locked unless you tick this.",
        )
        ws = _workspace(config_path, final)
        dates = ws.subset.demand.index
        st.markdown(
            f"- Store **{ws.config['data']['store_id']}**, category "
            f"**{ws.config['data']['cat_id']}**, {ws.n_items:,} items\n"
            f"- Data shown until **{dates[ws.visible_end - 1].date()}**\n"
            f"- Lead time {ws.lead_time} days, review every {ws.review_period} day(s)\n"
            f"- Holding {100 * ws.holding_rate:g}% of the price per day, lost margin "
            f"{100 * ws.stockout_margin:g}%: a lost unit costs {ws.cost_ratio:g} days of holding\n"
            f"- Test period **{'unlocked' if final else 'locked'}**"
        )
        st.caption(f"Config: {config_path}")
    return ws


# ---- the rule ------------------------------------------------------------------------------------


def _recommend_tab(ws: Workspace) -> None:
    st.caption(
        "A fixed rule, with no language model: the method with the lowest pinball loss in "
        "the item's demand class, kept only if it is clearly better than the reference, and "
        "a service level from the target."
    )
    items = [ws.item_id(column) for column in range(ws.n_items)]
    left, middle, right = st.columns([2, 2, 1])
    item = left.selectbox("Item", items, key="rule_item")
    target = middle.radio(
        "Target",
        ["cost_ratio", "fill_rate"],
        format_func={"cost_ratio": "Lowest cost", "fill_rate": "A fill rate"}.get,
        horizontal=True,
        key="rule_target",
    )
    if target == "cost_ratio":
        value = right.number_input(
            "Lost unit / day of holding", 1.0, 1000.0, float(ws.cost_ratio), key="rule_ratio"
        )
    else:
        value = right.number_input("Fill rate", 0.50, 0.99, 0.95, step=0.01, key="rule_fill")
    if not st.button("Recommend", type="primary", key="rule_go"):
        return
    try:
        advice = tools.advise(ws, item, target, float(value))
    except ToolError as error:
        st.error(str(error))
        return
    level = advice["recommendation"]
    outcome = level["on_validation_at_this_level"]
    st.subheader(f"{label_of(advice['method'])} for {advice['item_id']}")
    tiles = st.columns(4)
    tiles[0].metric("Service level", level["service_level"])
    tiles[1].metric("Order up to", f"{level['order_up_to']['units']:,} units")
    tiles[2].metric("Fill rate on validation", f"{outcome['fill_rate_pct']}%")
    tiles[3].metric("Cost per day", f"{outcome['cost_per_day']:,.2f}")
    st.markdown(_plain(tools.describe_advice(advice).replace("\n", "\n\n")))

    column = ws.series(item)
    recent = ws.visible_demand.iloc[-91:, column].rename("Units sold per day")
    st.caption(f"Daily sales of {advice['item_id']}, the last 91 days shown to the advisor")
    st.line_chart(recent, height=220)
    with st.expander("Everything the rule read"):
        st.json(advice, expanded=False)


# ---- the agent -----------------------------------------------------------------------------------


class _Turn:
    """Draws the steps of the advisor as they happen, and the same steps from a record."""

    def __init__(self) -> None:
        self.live = None
        self.partial = ""
        self.call: dict | None = None

    def text(self, piece: str) -> None:
        """A piece of the model's text as it streams."""
        if self.live is None:
            self.live = st.empty()
        self.partial += piece
        self.live.markdown(_plain(self.partial))

    def event(self, event: dict) -> None:
        kind = event["type"]
        if kind == "text":
            target = self.live if self.live is not None else st.empty()
            target.markdown(_plain(event["text"]))
            self.live, self.partial = None, ""
        elif kind == "tool_call":
            self.call = event
        elif kind == "tool_result":
            arguments = json.dumps((self.call or {}).get("input", {}), ensure_ascii=False)
            mark = "error" if event.get("is_error") else "tool"
            with st.expander(f"{mark}: {event['name']} {arguments}"[:160]):
                try:
                    st.json(json.loads(event["text"]), expanded=2)
                except ValueError:
                    st.write(event["text"])
        elif kind == "check":
            if event["untraced_numbers"]:
                st.warning(
                    "Not found in any tool result: "
                    + ", ".join(event["untraced_numbers"])
                    + ". Check these numbers before you use them."
                )
            if event.get("withdrawn_figures"):
                st.warning(
                    "The answer still states figures of a withdrawn claim: "
                    + ", ".join(event["withdrawn_figures"])
                )
        elif kind == "claims":
            for entry in event["accepted"]:
                st.caption(_plain(f"Checked claim {entry['id']}: {entry['text']}"))
            for entry in event["withdrawn"]:
                st.warning(
                    _plain(
                        "A claim did not fit its source after a correction and was taken out: "
                        f"{json.dumps(entry['stated'], ensure_ascii=False)}. {entry['problems'][0]}"
                    )
                )
        elif kind == "stop":
            st.error(_plain(event["text"]))


def _show(events: list[dict]) -> None:
    """A recorded conversation: one chat message per speaker."""
    turn, box = None, None
    for event in events:
        if event["type"] == "user":
            st.chat_message("user").markdown(_plain(event["text"]))
            box, turn = st.chat_message("assistant"), _Turn()
        elif box is not None and turn is not None:
            with box:
                turn.event(event)


def _ask_tab(ws: Workspace, config_path: str) -> None:
    settings = loop.Settings.from_config(ws.config)
    key = f"chat:{config_path}:{ws.allow_test}"
    chat: loop.Session | None = st.session_state.get(key)
    spent = chat.cost_usd if chat else 0.0
    st.caption(
        f"The agent: {settings.model} chooses which analyses to run and explains them. It "
        "needs Anthropic credentials (`ant auth login` or ANTHROPIC_API_KEY) and is billed "
        f"to them. This session: \\${spent:.2f} of a limit of \\${settings.budget_usd:.2f}."
    )
    # The conversation is drawn above the box the question is typed in.
    log = st.container()
    if chat is not None:
        with log:
            _show(chat.events)
    question = st.chat_input("Ask about an item, a method or a setting")
    if chat is None or not chat.events:
        picked = st.pills("Examples", EXAMPLES, key="example")
        question = question or picked
    if not question:
        return
    if chat is None:
        try:
            chat = loop.Session(ws, loop.make_client(), settings)
        except loop.AgentError as error:
            st.error(str(error))
            return
        st.session_state[key] = chat
    turn = _Turn()
    with log:
        st.chat_message("user").markdown(_plain(question))
        with st.chat_message("assistant"):
            try:
                chat.ask(question, on_event=turn.event, on_text=turn.text)
            except loop.AgentError as error:
                st.error(str(error))
    if not chat.answered:
        # Nothing came back, for example with no credentials: start afresh next time.
        del st.session_state[key]
        return
    path = chat.save(ws.reports_dir / "agent_sessions")
    st.caption(f"Cost so far \\${chat.cost_usd:.4f}. Session saved to {path}")


# ---- the replay ----------------------------------------------------------------------------------


def _replay_tab(reports_dir: Path) -> None:
    folder = Path(reports_dir) / "agent_sessions"
    files = sorted(folder.glob("**/*.json"), reverse=True) if folder.is_dir() else []
    st.caption("A saved session, shown as it happened. Needs no key and calls no model.")
    if not files:
        st.info(f"No saved sessions in {folder}. A session is saved after every answer.")
        return
    picked = st.selectbox(
        "Session", files, format_func=lambda path: str(path.relative_to(folder)), key="replay"
    )
    try:
        transcript = replay.load(picked)
    except ValueError as error:
        st.error(str(error))
        return
    st.caption("  \n".join(replay.header(transcript)).replace("$", "\\$"))
    _show(transcript["events"])


def main() -> None:
    st.set_page_config(page_title="Inventory advisor", layout="wide")
    st.title("Inventory advisor")
    config_path = os.environ.get("INVOPT_CONFIG") or cli.DEFAULT_CONFIG
    if not Path(config_path).is_file():
        st.error(f"No config file at {config_path}. Start the page with `invopt app`.")
        return
    try:
        ws = _sidebar(str(config_path))
    except FileNotFoundError as error:
        # A saved session is plain data: it can be shown with no data and no stored result.
        st.info(
            f"{error} The rule and the agent need the data (`invopt download`) and the "
            "stored results. A saved session can be played back without them:"
        )
        _replay_tab(Path(cli.load_config(config_path)["output"]["reports_dir"]))
        return
    recommend, ask, saved = st.tabs(["Recommend", "Ask", "Replay"])
    with recommend:
        _recommend_tab(ws)
    with ask:
        _ask_tab(ws, str(config_path))
    with saved:
        _replay_tab(ws.reports_dir)


if __name__ == "__main__":
    main()
