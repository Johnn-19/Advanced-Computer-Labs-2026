"""Session-local navigation, widget actions and chat turn history."""

import logging
import os
from copy import deepcopy
from uuid import uuid4

import streamlit as st

from llm.prompts import qa_fallback, retrieval_context
from preprocessing.session import new_state
from ui.components import MODEL_CHOICES
from ui.turn_logging import log_chat

CHAT = "Graph Assistant"
PREDICTION = "Podium Prediction"
log = logging.getLogger(__name__)


def configured_models():
    default_a, default_b = MODEL_CHOICES[:2]
    model_a = os.environ.get("MODEL_A", "").strip()
    model_b = os.environ.get("MODEL_B", "").strip()
    if model_a not in MODEL_CHOICES:
        model_a = default_a
    if model_b not in MODEL_CHOICES or model_b == model_a:
        model_b = default_b if default_b != model_a else default_a
    return {"model_a": model_a, "model_b": model_b}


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
    state = st.session_state.pitwall
    models = state["models"]
    # A running session can still hold a selection from outside the visible catalog.
    if models["model_b"] not in MODEL_CHOICES:
        models["model_b"] = None
    if models["model_a"] not in MODEL_CHOICES:
        defaults = configured_models()
        models["model_a"] = (defaults["model_b"] if defaults["model_a"] == models["model_b"]
                             else defaults["model_a"])
    if state["prediction_model"] not in MODEL_CHOICES:
        state["prediction_model"] = models["model_a"]
    return state


def show_view(state, view):
    if not state["busy"]:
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
    state["clarification_timing"] = None
    state["retry_job"] = None
    if state.get("loading") and state["loading"].state == "clarify":
        state["loading"] = None


def new_conversation(state):
    if state["busy"]:
        return
    clear_cache(state)
    state["turns"] = []
    state["trace_id"] = None
    state["pending"] = None
    state["loading"] = None
    state["clarification_timing"] = None


def comparison_text(turn):
    result = turn["result"]
    answers = result.get("answers") or {}
    if all(answer["ok"] for answer in answers.values()):
        return {key: answer["text"] for key, answer in answers.items()}
    trace = result["trace"]
    context = trace.get("answer_context", ...)
    if context is ...:
        context = retrieval_context(turn["question"], trace["intent"], trace["slots"], trace["result"])
    fallback = qa_fallback(context) if context else "Retrieved data is invalid or unavailable."
    return {key: answer["text"] if answer["ok"] else fallback for key, answer in answers.items()}


def prepare_chat(state, question, handle_message, **kwargs):
    question = (question or "").strip()
    if not question:
        return
    pipeline = state["pipeline"]
    models = dict(state["models"])
    few_shot = state["few_shot"]
    pipeline.update(models, few_shot=few_shot)
    try:
        result = handle_message(question, pipeline, **kwargs)
    except Exception as exc:
        log.warning("Chat processing failed (%s).", type(exc).__name__)
        result = {"kind": "error", "reply": "The question could not be processed. Please try again.",
                  "debug": {"error": type(exc).__name__, "retrieval_skipped": None}}

    requested = {key: alias for key, alias in models.items() if alias is not None}
    turn = {"id": uuid4().hex, "question": question, "models": requested, "few_shot": few_shot,
            "result": deepcopy(result)}
    turn["display_answers"] = comparison_text(turn)
    scenario = None
    if result["kind"] == "prediction":
        from ui.prediction_state import chat_scenario

        scenario = chat_scenario(question, result.get("prefill") or {}, result.get("debug") or {})
    return turn, scenario


def commit_chat(state, turn, scenario=None):
    result = turn["result"]
    for index, existing in enumerate(state["turns"]):
        if existing["id"] == turn["id"]:
            state["turns"][index] = turn
            break
    else:
        state["turns"].append(turn)
    state["trace_id"] = turn["id"] if result["kind"] == "answer" and result.get("trace") else None
    if "cache_labels" in result:
        state["cache_view"] = turn["result"]
    log_chat(state["id"], turn)
    if scenario is not None:
        state["prediction"] = scenario
        state["view"] = PREDICTION


def submit_chat(state, question, handle_message):
    if prepared := prepare_chat(state, question, handle_message):
        commit_chat(state, *prepared)
