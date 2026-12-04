"""Mount the inline Race Control dock and bridge Streamlit events."""

import logging
from functools import lru_cache
from pathlib import Path
from time import monotonic

import streamlit as st

from ui.race_control import collect, respond, retry_request

log = logging.getLogger(__name__)
ASSETS = Path(__file__).parent


@lru_cache(maxsize=1)
def _component():
    markup = (ASSETS / "pit_stop.html").read_text(encoding="utf-8")
    scene = (ASSETS / "pit_scene.svg").read_text(encoding="utf-8")
    return st.components.v2.component(
        "pitwall.race_control", html=markup.replace("<!-- PIT_SCENE -->", scene),
        css=(ASSETS / "pit_stop.css").read_text(encoding="utf-8"),
        js=(ASSETS / "pit_stop.js").read_text(encoding="utf-8"),
    )


def _noop():
    pass


def _fallback(state, job):
    if job.running:
        st.info(f"Race Control · {job.title}")
        return
    if job.state == "clarify" and st.button("Return to conversation", key="native-pit-dismiss"):
        respond(state, job, {"action": "dismiss", "segment": job.segment})
        st.rerun()


def _render(state, workflow):
    job = state.get("loading")
    if job and job.workflow != workflow:
        if collect(state):
            st.rerun()
        return

    available = False
    if not state.get("race_control_disabled"):
        try:
            with st.container(key="race-control-mount", gap=None):
                result = _component()(key="race-control", data=job.data() if job else {},
                                      on_action_change=_noop, on_available_change=_noop)
            available = result.available
            if job and respond(state, job, result.action):
                st.rerun()
        except Exception as exc:
            log.warning("Race Control component unavailable (%s).", type(exc).__name__)
            state["race_control_disabled"] = True
    if collect(state):
        st.rerun()
    if job and (available is False or (available is None and (not job.running or monotonic() - job.started >= 1))):
        _fallback(state, job)


def render_race_control(state, workflow):
    job = state.get("loading")
    if not job or (job.workflow != workflow and not job.deadline):
        return
    interval = .15 if job.running or job.deadline else None
    st.fragment(_render, run_every=interval)(state, workflow)


def render_summary(summary):
    if summary:
        text = f'{summary["label"]} · {summary["duration"]:.2f}s'
        previous = summary["previous_attempts"]
        if previous:
            attempts = ', '.join(f'{seconds:.2f}s' for seconds in previous)
            text += f" (latest attempt, previous {attempts})"
        st.caption(text)


def render_retry(state, workflow, label):
    job = state.get("retry_job")
    if job and job.workflow == workflow:
        st.button(label, type="tertiary", key="retry-race-control", on_click=retry_request, args=(state,))
