"""Shared labels, model controls and presentation elements."""

from html import escape
from pathlib import Path

import streamlit as st

from llm.client import MODELS

STYLES = Path(__file__).with_name("styles.css")
MODEL_OFF = "off"
GEMINI_CHOICES = tuple(alias for alias, (provider, _) in MODELS.items() if provider == "gemini")
SLOT_KEYS = {
    "driver": {"driver_id"}, "driver 2": {"driver2_id"}, "constructor": {"constructor_id"},
    "circuit": {"circuit_id"}, "race": {"race_id", "race_name"},
    "season": {"year_from", "year_to"}, "grid": {"grid"}, "qualifying": {"quali_pos"},
}


def load_styles():
    st.html(f"<style>{STYLES.read_text(encoding='utf-8')}</style>")


def page_heading(heading, description):
    st.title(heading, anchor=False)
    st.caption(description)


def empty_panel(title, detail):
    st.html(f'<div class="pitwall-empty"><strong>{escape(title)}</strong><p>{escape(detail)}</p></div>')


def model_id(alias):
    if alias == MODEL_OFF:
        return "Off (Model A only)"
    return MODELS[alias][1] if alias in MODELS else alias


def model_label(answer, requested):
    return answer.get("actual_model") or model_id(requested)


def persist_widget(target, field, widget_key):
    target[field] = st.session_state[widget_key]


def model_select(label, target, field, key, *, exclude=None, allow_off=False):
    options = [alias for alias in GEMINI_CHOICES if alias != exclude]
    if allow_off:
        options.insert(0, MODEL_OFF)

    def save_selection():
        selection = st.session_state[key]
        target[field] = None if selection == MODEL_OFF else selection

    selection = MODEL_OFF if target[field] is None else target[field]
    if st.session_state.get(key) != selection:
        st.session_state[key] = selection
    st.selectbox(label, options, index=None, required=True, format_func=model_id,
                 key=key, on_change=save_selection)


def slot_provenance(label, debug, changed_slots):
    keys = SLOT_KEYS[label]
    clarified = set(debug.get("clarified_slots") or ())
    cached = set(debug.get("filled_from_cache") or ())
    extracted = set(debug.get("extracted_slots") or ()) - clarified - cached
    sources = []
    for message, slots in (("Clarified", clarified), ("From cache", cached), ("Extracted", extracted)):
        if keys.intersection(slots):
            sources.append(message)
    if keys.intersection(changed_slots):
        sources.append("Updated")
    return " · ".join(sources)
