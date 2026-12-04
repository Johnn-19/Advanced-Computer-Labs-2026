"""F1 Pitwall Streamlit entry point."""

import os

import streamlit as st

from ui.chat import chat_sidebar, entity_cache_sidebar, render_chat
from ui.components import load_styles
from ui.prediction import prediction_sidebar, render_prediction
from ui.prediction_state import load_history, new_scenario
from ui.race_control import begin
from ui.session import CHAT, PREDICTION, initialize, show_view


def process_action(state):
    action = state["pending"]
    if not action or state["busy"]:
        return
    kind, payload = action
    state["pending"] = None
    if kind in {"chat", "prediction"}:
        begin(state, kind, payload)
    elif kind == "history":
        with st.spinner("Loading pre-race inputs…"):
            load_history(state["prediction"])
    elif kind == "reset":
        state["prediction"] = new_scenario()


def main():
    st.set_page_config(page_title="F1 Pitwall", layout="wide", initial_sidebar_state="auto")
    load_styles()
    state = initialize()
    process_action(state)
    if any(os.getenv(name, "0") == "1" for name in ("USE_STUBS_RETRIEVAL", "USE_STUBS_LLM")):
        st.warning("Chat test mode is enabled. The prediction view uses the saved model and live integrations.")
    with st.sidebar, st.container(key="pitwall-sidebar", gap="small"):
        st.html('<div class="pitwall-brand"><span class="pitwall-mark" aria-hidden="true">P</span>'
                '<div><strong>Pit<span>wall</span></strong><small>F1 Intelligence Workspace</small></div></div>')
        with st.container(key="sidebar-controls", gap="small"):
            with st.container(key="pitwall-nav", gap="xxsmall"):
                for view, icon in ((CHAT, ":material/chat:"), (PREDICTION, ":material/emoji_events:")):
                    st.button(view, icon=icon, width="stretch", type="primary" if state["view"] == view else "tertiary",
                              key=f'nav_{view.split()[0].lower()}', on_click=show_view, args=(state, view))
            if state["view"] == CHAT:
                chat_sidebar(state)
            else:
                prediction_sidebar(state)
        if state["view"] == CHAT:
            entity_cache_sidebar(state)
    if state["view"] == CHAT:
        render_chat(state)
    else:
        render_prediction(state)


if __name__ == "__main__":
    main()
