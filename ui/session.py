"""Session-local navigation, widget actions and chat turn history."""

import logging
import os
from copy import deepcopy
from uuid import uuid4

import streamlit as st

from llm.client import MODELS, resolve_model
from preprocessing.session import new_state
from ui.turn_logging import log_chat

CHAT = "Graph Assistant"
PREDICTION = "Podium Prediction"
log = logging.getLogger(__name__)


def configured_models():
    aliases = []
    for setting, default in (("MODEL_A", "nemotron-30b"), ("MODEL_B", "gemini-3.5-flash-lite")):
        try:
            alias = resolve_model(os.environ.get(setting, "").strip() or default)
        except ValueError:
            alias = default
        if alias in aliases:
            alias = next(choice for choice in (default, "nemotron-30b", "gemini-3.5-flash-lite", *MODELS)
                         if choice not in aliases)
        aliases.append(alias)
    return dict(zip(("model_a", "model_b"), aliases))


def initialize():
    if "pitwall" not in st.session_state:
        from ui.prediction_state import new_scenario

        models = configured_models()
        st.session_state.pitwall = {
            "id": uuid4().hex,
            "view": CHAT,
            "pipeline": new_state(),
            "turns": [],
            "cache_view": {},
            "trace_id": None,
            "inspector": True,
            "models": models,
            "few_shot": False,
            "prediction_model": models["model_a"],
            "prediction": new_scenario(),
            "pending": None,
            "busy": False,
        }
    return st.session_state.pitwall


def show_view(state, view):
    state["view"] = view


def show_trace(state, turn_id):
    state["trace_id"] = turn_id
    state["inspector"] = True


def toggle_inspector(state):
    state["inspector"] = not state["inspector"]


def queue_action(state, kind, payload=None):
    if not state["busy"] and state["pending"] is None:
        state["pending"] = (kind, payload)


def clear_cache(state):
    if state["busy"]:
        return
    state["pipeline"] = new_state()
    state["cache_view"] = {}


def new_conversation(state):
    if state["busy"]:
        return
    clear_cache(state)
    state["turns"] = []
    state["trace_id"] = None
    state["pending"] = None


def submit_chat(state, question, handle_message):
    question = (question or "").strip()
    if not question:
        return
    pipeline = state["pipeline"]
    models = dict(state["models"])
    few_shot = state["few_shot"]
    pipeline.update(models, few_shot=few_shot)
    try:
        result = handle_message(question, pipeline)
    except Exception as exc:
        log.warning("Chat processing failed (%s).", type(exc).__name__)
        result = {"kind": "error", "reply": "The question could not be processed. Please try again.",
                  "debug": {"error": type(exc).__name__, "retrieval_skipped": None}}

    turn = {"id": uuid4().hex, "question": question, "models": models, "few_shot": few_shot,
            "result": deepcopy(result)}
    state["turns"].append(turn)
    state["trace_id"] = turn["id"] if result["kind"] == "answer" and result.get("trace") else None
    if "cache_labels" in result:
        state["cache_view"] = turn["result"]
    log_chat(state["id"], turn)
    if result["kind"] == "prediction":
        from ui.prediction_state import chat_scenario

        state["prediction"] = chat_scenario(question, result.get("prefill") or {}, result.get("debug") or {})
        state["view"] = PREDICTION
