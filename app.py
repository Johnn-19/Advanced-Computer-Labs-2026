"""F1 Pitwall Streamlit entry point."""

import os

import streamlit as st

from pipeline import handle_message
from ui.chat import chat_sidebar, render_chat
from ui.components import load_styles
from ui.prediction import prediction_sidebar, render_prediction
from ui.prediction_state import load_history, new_scenario, submit_prediction
from ui.session import CHAT, PREDICTION, initialize, show_view, submit_chat


def process_action(state):
    action = state["pending"]
    if not action or state["busy"]:
        return
    kind, payload = action
    state.update(busy=True, pending=None)
    try:
        if kind == "chat":
            with st.spinner("Processing question…"):
                submit_chat(state, payload, handle_message)
        elif kind == "prediction":
            with st.spinner("Running the saved model and building the explanation…"):
                submit_prediction(state)
        elif kind == "history":
            with st.spinner("Loading pre-race inputs…"):
                load_history(state["prediction"])
        elif kind == "reset":
            state["prediction"] = new_scenario()
    finally:
        state["busy"] = False


def main():
    st.set_page_config(page_title="F1 Pitwall", layout="wide", initial_sidebar_state="auto")
    load_styles()
    state = initialize()
    with st.container(key="pitwall-header", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):
        st.html('<div class="pitwall-brand"><span class="pitwall-mark" aria-hidden="true">P</span>'
                '<div><strong>Pit<span>wall</span></strong><small>F1 Intelligence Workspace</small></div></div>',
                width="content")
        with st.container(key="pitwall-nav", horizontal=True, gap="small", width="content"):
            # Callbacks apply navigation before the next script pass. The queued chat
            # handoff is applied before these buttons are rendered.
            process_action(state)
            for view in (CHAT, PREDICTION):
                st.button(view, type="primary" if state["view"] == view else "secondary",
                          key=f'nav_{view.split()[0].lower()}', on_click=show_view, args=(state, view))
    if any(os.getenv(name, "0") == "1" for name in ("USE_STUBS_RETRIEVAL", "USE_STUBS_LLM")):
        st.warning("Chat test mode is enabled. The prediction view uses the saved model and live integrations.")
    with st.sidebar:
        if state["view"] == CHAT:
            chat_sidebar(state)
        else:
            prediction_sidebar(state)
    if state["view"] == CHAT:
        render_chat(state)
    else:
        render_prediction(state)


if __name__ == "__main__":
    main()
