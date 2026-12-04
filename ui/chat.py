"""Graph Assistant presentation. All submissions go through the existing pipeline."""

import streamlit as st

from ui.components import (SLOT_KEYS, answer_badge, empty_panel, model_error, model_label, model_select,
                           persist_widget, slot_provenance)
from ui.pit_stop.component import render_race_control, render_retry, render_summary
from ui.retrieval_inspector import render_inspector
from ui.session import clear_cache, comparison_text, new_conversation, queue_action, show_trace, toggle_inspector

EXAMPLES = (
    ("Driver season", "How many podiums did Leclerc get in 2022?"),
    ("Race podium", "Who was on the podium in the 2023 Italian Grand Prix?"),
    ("Pit stops", "What was the fastest pit stop in the 2023 Qatar Grand Prix?"),
    ("Predict a podium", "Predict Norris at the 2024 Miami Grand Prix from grid P5"),
)
REPLY_LABELS = {
    "clarify": "Clarification", "refusal": "Outside graph scope", "empty": "No graph data",
    "prediction": "Prediction handoff", "error": "Unable to answer",
}


def chat_sidebar(state):
    st.button("New conversation", icon=":material/add:", key="new_conversation", width="stretch",
              on_click=new_conversation, args=(state,))
    with st.container(key="sidebar-models", border=True, gap="small"):
        st.subheader("Language models", anchor=False)
        models = state["models"]
        model_select("Model A", models, "model_a", "chat_model_a", exclude=models["model_b"])
        model_select("Model B", models, "model_b", "chat_model_b", exclude=models["model_a"], allow_off=True)
        st.checkbox("Use few-shot examples", value=state["few_shot"], key="chat_few_shot",
                    on_change=persist_widget, args=(state, "few_shot", "chat_few_shot"))


def entity_cache_sidebar(state):
    with st.container(key="sidebar-cache", gap=None), st.expander("Entity cache", expanded=False):
        _render_cache(state["cache_view"], state)


def _render_cache(cache, state):
    if labels := cache.get("cache_labels"):
        for label, value in labels.items():
            provenance = slot_provenance(label, cache.get("debug") or {}, cache["changed_slots"])
            prefix = "cache-updated" if SLOT_KEYS[label].intersection(cache["changed_slots"]) else "cache"
            with st.container(key=f"{prefix}-{label.replace(' ', '-')}", gap=None):
                st.caption(label.title() + (f" · {provenance}" if provenance else ""))
                st.text(value)
        st.button("Clear entity cache", on_click=clear_cache, args=(state,))
    else:
        st.caption("Ask a question to populate the cache. Follow-ups can reuse these entities.")


def _answer_cards(state, turn):
    result = turn["result"]
    texts = turn["display_answers"] if "display_answers" in turn else comparison_text(turn)
    with st.container(key=f"answers-{turn['id']}"):
        columns = st.columns(len(turn["models"]), gap="small")
        for letter, key, column in zip(("A", "B"), turn["models"], columns):
            answer = result["answers"][key]
            with column, st.container(border=True, key=f"model-{letter.lower()}-{turn['id']}"):
                with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                    st.caption(f"Model {letter} · {model_label(answer, turn['models'][key])}", width="content")
                    answer_badge(answer)
                if not answer["ok"]:
                    st.caption(model_error(answer, turn["models"][key]))
                st.markdown(answer["text"] if answer["ok"] else texts[key])
    render_summary(turn.get("loading"))
    st.button("Inspect retrieval", key=f"trace_{turn['id']}", on_click=show_trace,
              args=(state, turn["id"]),
              type="primary" if state["trace_id"] == turn["id"] and state["inspector"] else "secondary")


def _render_question(question, turn_id):
    with st.container(key=f"user-question-{turn_id}"):
        st.text(question)


def _render_turn(state, turn, latest):
    kind = turn["result"]["kind"]
    with st.container(key=f"turn-{turn['id']}"):
        _render_question(turn["question"], turn["id"])
        if kind == "answer":
            _answer_cards(state, turn)
            if latest and turn.get("loading", {}).get("outcome") in {"partial", "error"}:
                render_retry(state, "chat", "Retry failed model responses")
            return
        with st.container(key=f"reply-{kind}-{turn['id']}", border=True, gap="small"):
            st.caption(REPLY_LABELS[kind])
            st.markdown(turn["result"]["reply"])
            render_summary(turn.get("loading"))
            if latest and kind == "clarify":
                pending = state["pipeline"].get("pending_clarification") or {}
                for slot, candidates in (pending.get("ambiguous") or {}).items():
                    for option in candidates:
                        st.button(option["label"], key=f"option_{turn['id']}_{slot}_{option['id']}",
                                  on_click=queue_action, args=(state, "chat", option["label"]))
            if latest and kind == "error":
                render_retry(state, "chat", "Retry question")


def _compose(state):
    def on_submit():
        queue_action(state, "chat", st.session_state.get("question_input"))

    st.chat_input("Ask a Formula 1 question…", key="question_input", on_submit=on_submit,
                  disabled=state["busy"])
    if not state["pipeline"].get("pending_clarification"):
        with st.container(key="question-examples", horizontal=True, gap="small"):
            for index, (label, question) in enumerate(EXAMPLES):
                st.button(label, key=f"example_{index}", help=question, disabled=state["busy"],
                          on_click=queue_action, args=(state, "chat", question))


def render_chat(state):
    with st.container(key="chat-layout"):
        if state["inspector"]:
            conversation, inspector = st.columns([3, 2], gap="medium")
        else:
            conversation, inspector = st.container(), None
        with conversation, st.container(key="conversation", border=True):
            with st.container(key="conversation-header", horizontal=True, horizontal_alignment="distribute",
                              gap="small"):
                with st.container(key="conversation-heading", gap=None):
                    st.title("Conversation", anchor=False)
                    st.markdown("Ask Formula 1 questions, compare answers and inspect the evidence.")
                label = "Hide inspector" if state["inspector"] else "Show inspector"
                icon = ":material/right_panel_close:" if state["inspector"] else ":material/right_panel_open:"
                st.button(label, key="toggle_inspector", type="tertiary", icon=icon,
                          on_click=toggle_inspector, args=(state,))
            job = state.get("loading")
            request = job.recovery if job and job.running else None
            pending_question = request[1] if request and request[0] == "chat" else None
            count = len(state["turns"])
            visible_count = count + bool(pending_question)
            st.caption(f"{visible_count} {'turn' if visible_count == 1 else 'turns'}")
            with st.container(key="conversation-messages", height=400, autoscroll=True):
                if not visible_count:
                    empty_panel("What would you like to know?", "Choose an example or ask your own question.")
                for index, turn in enumerate(state["turns"]):
                    _render_turn(state, turn, index == count - 1)
                if pending_question:
                    _render_question(pending_question, "pending")
            render_race_control(state, "chat")
            _compose(state)
        if inspector is not None:
            with inspector:
                render_inspector(state)
