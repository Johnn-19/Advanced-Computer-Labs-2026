"""Graph Assistant presentation. All submissions go through the existing pipeline."""

import streamlit as st

from llm.prompts import qa_fallback, retrieval_context
from ui.components import SLOT_KEYS, empty_panel, model_label, model_select, page_heading, persist_widget, slot_provenance
from ui.retrieval_inspector import render_inspector
from ui.session import clear_cache, new_conversation, queue_action, show_trace, toggle_inspector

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
    st.button("New conversation", key="new_conversation", width="stretch",
              on_click=new_conversation, args=(state,))
    st.subheader("Compare models", anchor=False)
    models = state["models"]
    model_select("Model A", models, "model_a", "chat_model_a", exclude=models["model_b"])
    model_select("Model B", models, "model_b", "chat_model_b", exclude=models["model_a"])
    st.checkbox("Use few-shot examples", value=state["few_shot"], key="chat_few_shot",
                on_change=persist_widget, args=(state, "few_shot", "chat_few_shot"))
    st.divider()
    st.subheader("Entity cache", anchor=False)
    cache = state["cache_view"]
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


def comparison_text(turn):
    result = turn["result"]
    answers = result["answers"]
    if all(answer["ok"] for answer in answers.values()):
        return {key: answer["text"] for key, answer in answers.items()}
    trace = result["trace"]
    context = retrieval_context(turn["question"], trace["intent"], trace["slots"], trace["result"])
    return dict.fromkeys(answers, qa_fallback(context))


def _answer_cards(state, turn):
    result = turn["result"]
    texts = comparison_text(turn)
    with st.container(key=f"answers-{turn['id']}"):
        for letter, key, column in zip(("A", "B"), turn["models"], st.columns(2, gap="small")):
            answer = result["answers"][key]
            with column, st.container(border=True, key=f"model-{letter.lower()}-{turn['id']}"):
                st.caption(f"Model {letter} · {model_label(answer, turn['models'][key])}")
                if not answer["ok"]:
                    st.error("API connection error")
                st.markdown(texts[key])
    st.button("Inspect retrieval", key=f"trace_{turn['id']}", on_click=show_trace,
              args=(state, turn["id"]),
              type="primary" if state["trace_id"] == turn["id"] and state["inspector"] else "secondary")


def _render_turn(state, turn, latest):
    kind = turn["result"]["kind"]
    with st.container(key=f"turn-{turn['id']}"):
        with st.container(key=f"user-question-{turn['id']}"):
            st.text(turn["question"])
        if kind == "answer":
            _answer_cards(state, turn)
            return
        with st.container(key=f"reply-{kind}-{turn['id']}", border=True, gap="small"):
            st.caption(REPLY_LABELS[kind])
            st.markdown(turn["result"]["reply"])
            if latest and kind == "clarify":
                pending = state["pipeline"].get("pending_clarification") or {}
                for slot, candidates in (pending.get("ambiguous") or {}).items():
                    for option in candidates:
                        st.button(option["label"], key=f"option_{turn['id']}_{slot}_{option['id']}",
                                  on_click=queue_action, args=(state, "chat", option["label"]))
            if latest and kind == "error":
                st.button("Retry question", key=f"retry_{turn['id']}", on_click=queue_action,
                          args=(state, "chat", turn["question"]))


def _compose(state):
    def on_submit():
        queue_action(state, "chat", st.session_state.get("question_input"))

    st.chat_input("Ask a Formula 1 question…", key="question_input", on_submit=on_submit)
    if not state["pipeline"].get("pending_clarification"):
        with st.container(key="question-examples", horizontal=True, gap="small"):
            for index, (label, question) in enumerate(EXAMPLES):
                st.button(label, key=f"example_{index}", help=question,
                          on_click=queue_action, args=(state, "chat", question))


def render_chat(state):
    with st.container(key="chat-heading"):
        heading, toggle = st.columns([4, 1], vertical_alignment="center")
        with heading:
            page_heading("Graph Assistant", "Ask Formula 1 questions, compare answers and inspect the evidence.")
        with toggle:
            title = "Hide inspector" if state["inspector"] else "Show inspector"
            st.button(title, key="toggle_inspector", on_click=toggle_inspector, args=(state,))

    with st.container(key="chat-layout"):
        if state["inspector"]:
            conversation, inspector = st.columns([3, 2], gap="medium")
        else:
            conversation, inspector = st.container(), None
        with conversation, st.container(key="conversation", border=True):
            st.subheader("Conversation", anchor=False)
            count = len(state["turns"])
            st.caption(f"{count} {'turn' if count == 1 else 'turns'}")
            with st.container(key="conversation-messages", height=400, autoscroll=True):
                if not count:
                    empty_panel("What would you like to know?", "Choose an example or ask your own question.")
                for index, turn in enumerate(state["turns"]):
                    _render_turn(state, turn, index == count - 1)
            _compose(state)
        if inspector is not None:
            with inspector:
                render_inspector(state)
