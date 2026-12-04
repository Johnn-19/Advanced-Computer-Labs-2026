"""Podium Prediction form and scored snapshot presentation."""

import streamlit as st

from llm.explanation_prompts import feature_label
from preprocessing.entities import get_index, slot_labels
from ui.components import answer_badge, empty_panel, model_error, model_label, model_select, page_heading, persist_widget
from ui.pit_stop.component import render_race_control, render_retry, render_summary
from ui.prediction_state import DERIVED, SPEC, assemble_row, invalidate, new_scenario
from ui.session import CHAT, queue_action, show_view
from prediction.model import training_defaults

GROUPS = {
    "Grid": ("grid", "field_size"),
    "Qualifying": ("has_quali", "quali_pos", "quali_gap_pct"),
    "Driver form": ("drv_podium_rate_20", "drv_finish_pct_20", "drv_finish_rate_20", "drv_career_podium_rate"),
    "Constructor form": ("con_podium_rate_20", "con_finish_pct_20", "con_mech_dnf_rate_20"),
    "Championship standings": ("drv_champ_pos", "drv_champ_pts_share", "drv_season_wins", "con_champ_pos",
                               "con_champ_pts_share"),
    "Race context": ("is_season_opener", "is_home", "driver_age", "career_starts"),
}
LABELS = {
    "grid": "Raw starting grid", "has_quali": "Qualifying result available",
    "drv_podium_rate_20": "Driver podium rate (last 20)", "drv_finish_pct_20": "Driver average relative finish (last 20)",
    "drv_finish_rate_20": "Driver finish rate (last 20)", "drv_career_podium_rate": "Driver career podium rate",
    "con_podium_rate_20": "Constructor podium rate (last 20)",
    "con_finish_pct_20": "Constructor average relative finish (last 20)",
    "con_mech_dnf_rate_20": "Constructor mechanical retirement rate (last 20)",
    "drv_champ_pos": "Driver championship position", "drv_champ_pts_share": "Driver points relative to leader",
    "con_champ_pos": "Constructor championship position", "con_champ_pts_share": "Constructor points relative to leader",
    "drv_season_wins": "Driver season wins so far", "is_home": "Driver's home race",
    "is_season_opener": "Season opener", "driver_age": "Driver age",
}
SOURCES = {"default": "Training default", "computed": "Computed", "chat": "From chat",
           "cache": "From chat cache", "clarified": "From clarification", "user": "Entered"}
UNITS = {"drv_champ_pos": "position", "con_champ_pos": "position", "drv_season_wins": "wins"}


def _label(key):
    return LABELS.get(key) or SPEC[key]["label"]


def prediction_sidebar(state):
    with st.container(key="sidebar-models", border=True, gap="small"):
        st.subheader("Explanation model", anchor=False)
        model_select("Model", state, "prediction_model", "prediction_model_widget")
        st.checkbox("Use few-shot examples", value=state["few_shot"], key="prediction_few_shot",
                    on_change=persist_widget, args=(state, "few_shot", "prediction_few_shot"))


def _edit_field(scenario, field, key, advanced):
    target = scenario["overrides"] if advanced else scenario["inputs"]
    target[field] = st.session_state[key]
    if not advanced:
        scenario["source"][field] = "user"
    invalidate(scenario)


def _field(scenario, name, *, advanced=False, disabled=False):
    spec = SPEC["grid_pos"] if name == "grid" else SPEC[name]
    label, kind = _label(name), spec["input"]
    minimum = 0 if name == "grid" else spec["min"]
    unit = UNITS.get(name, spec["unit"])
    help_text = ("Enter 0 for a pit-lane start. Positions greater than the field size are invalid."
                 if name == "grid" else spec["help"])
    if name == "has_quali":
        help_text = "Select No when a qualifying result is unavailable, even if the model uses numeric defaults."
    if spec["unit"] == "fraction":
        help_text += " Enter a fraction. For example, 0.25 represents 25%."
    if name in {"con_podium_rate_20", "con_finish_pct_20", "con_mech_dnf_rate_20"}:
        help_text += " Constructor form uses car entries across the previous 20 races."
    guidance = (f'Allowed {minimum:g}–{spec["max"]:g} {unit}. '
                f'Training range {spec["training_min"]:.4g}–{spec["training_max"]:.4g}.')
    target = scenario["overrides"] if advanced else scenario["inputs"]
    value = target.get(name)
    source = scenario["source"].get(name) if not advanced else None
    key = f'pred_{scenario["revision"]}_{"override_" if advanced else ""}{name}'
    # The CSS class only changes presentation. Widget identity is tied to the scenario and feature.
    container_key = f'feature-{"default" if source == "default" else "input"}-{name}'
    with st.container(key=container_key, gap=None):
        if kind == "bool":
            st.selectbox(label, (0, 1), index=None if value is None else int(value),
                         format_func=lambda answer: "Yes" if answer else "No",
                         placeholder="Automatic" if advanced else "Select Yes or No",
                         help=f"{help_text} {guidance}", key=key, disabled=disabled, on_change=_edit_field,
                         args=(scenario, name, key, advanced))
        else:
            st.number_input(label, value=None if value is None else (int(value) if kind == "int" else float(value)),
                            step=1 if kind == "int" else 0.01, format="%d" if kind == "int" else "%.9g",
                            placeholder="Automatic" if advanced else "Enter a value", help=help_text, key=key,
                            disabled=disabled, on_change=_edit_field, args=(scenario, name, key, advanced))
        if source in SOURCES and source != "user":
            st.caption(SOURCES[source])
        if kind != "bool":
            st.caption(guidance)


def _change_context(state, field, key):
    ids = dict(state["prediction"]["ids"])
    ids[field] = st.session_state[key]
    ids.pop("constructor_id", None)
    scenario = new_scenario()
    scenario["ids"] = {name: value for name, value in ids.items() if value is not None}
    state["prediction"] = scenario


def _context_picker(state, scenario):
    ids = scenario["ids"]
    busy = state["busy"]
    index = get_index()
    names = slot_labels({**(scenario["context"] or {}), **ids})
    with st.expander("Historical driver and race", expanded=bool(ids)):
        st.caption("Changing the driver or race starts a fresh form. Load pre-race inputs explicitly to use archive data.")
        driver, race = st.columns(2, gap="small")
        with driver:
            options = sorted(index.drivers, key=index.driver_name)
            key = f'history_driver_{scenario["revision"]}'
            st.selectbox("Driver", options, index=options.index(ids["driver_id"]) if "driver_id" in ids else None,
                         placeholder="Choose a driver", key=key, format_func=index.driver_name,
                         disabled=busy, on_change=_change_context, args=(state, "driver_id", key))
        with race:
            options = sorted(index.races, key=index.race_label, reverse=True)
            key = f'history_race_{scenario["revision"]}'
            st.selectbox("Race", options, index=options.index(ids["race_id"]) if "race_id" in ids else None,
                         placeholder="Choose a Grand Prix", key=key, format_func=index.race_label,
                         disabled=busy, on_change=_change_context, args=(state, "race_id", key))
        if "constructor" in names:
            st.text(f'Constructor · {names["constructor"]}')
        if scenario["context"]:
            st.caption(f'Pre-race cutoff · {scenario["context"]["race_date"]}')
        if scenario["source"].get("field_size") == "computed":
            st.caption("The archive infers field size from grid and qualifying records. "
                       "Use the announced field size when entry records are incomplete.")
        st.button("Load historical pre-race inputs", disabled=busy or not {"driver_id", "race_id"} <= ids.keys(),
                  on_click=queue_action, args=(state, "history"))


def _enable_defaults(scenario, key):
    persist_widget(scenario, "allow_defaults", key)
    invalidate(scenario)


def _derived_fields(scenario, *, disabled):
    defaults = {}
    if scenario["allow_defaults"]:
        try:
            defaults = training_defaults()
        except Exception:
            st.caption("Training defaults are unavailable.")
    row, sources, _ = assemble_row(scenario, defaults)
    st.markdown("**Model-derived features**")
    st.caption("Effective grid, grid fraction, pit-lane flag and grid change follow the inputs above.")
    data = []
    for name in DERIVED:
        value = row[name]
        display = "—" if value is None else f"{value:.9g}"
        data.append({"Feature": _label(name), "Value": display, "Unit": SPEC[name]["unit"],
                     "Source": SOURCES.get(sources[name], "—") if value is not None else "—"})
    st.dataframe(data, hide_index=True)
    with st.expander("Advanced derived-feature overrides"):
        st.caption("Leave a value blank for automatic derivation. Overrides must agree with the source inputs.")
        for name in DERIVED:
            if name != "has_quali":  # The availability widget edits this model flag directly.
                _field(scenario, name, advanced=True, disabled=disabled)


def _input_panel(state, scenario):
    busy = state["busy"]
    with st.container(border=True, key="prediction-form"):
        st.subheader("Pre-race feature input", anchor=False)
        if question := scenario["question"]:
            with st.container(key="handoff-note"):
                st.caption("Pre-filled from chat")
                st.text(question)
                render_summary(scenario.get("handoff_loading"))
        st.caption("Gray fields are editable training defaults. Computed values come from the archive or fields you enter.")
        _context_picker(state, scenario)
        for title, fields in GROUPS.items():
            with st.container(key=f'feature-group-{title.lower().replace(" ", "-")}'):
                st.markdown(f"**{title}**")
                for index in range(0, len(fields), 2):
                    columns = st.columns(2, gap="small")
                    for column, field in zip(columns, fields[index:index + 2]):
                        with column:
                            _field(scenario, field, disabled=busy)
                if title == "Qualifying":
                    key = f'qualifying_defaults_{scenario["revision"]}'
                    st.checkbox("Use training defaults for unavailable qualifying inputs",
                                value=scenario["allow_defaults"], key=key, disabled=busy, on_change=_enable_defaults,
                                args=(scenario, key))
        _derived_fields(scenario, disabled=busy)
        if scenario["notice"]:
            st.warning(scenario["notice"])
        if scenario["errors"]:
            with st.container(key="prediction-errors"):
                st.error("Review these inputs before predicting.")
                for error in scenario["errors"]:
                    st.text(error)
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.button("Reset", key="reset_prediction", disabled=busy, on_click=queue_action, args=(state, "reset"))
            st.button("Predict podium", key="predict_podium", type="primary", disabled=busy, on_click=queue_action,
                      args=(state, "prediction"))
        if scenario["result"]:
            st.markdown("[View prediction results](#prediction-results)")


def _score_panel(result, loading=None, *, busy=False):
    with st.container(border=True, key="prediction-summary"):
        if busy:
            empty_panel("Processing prediction…", "Results will appear here.")
            return
        if not result:
            empty_panel("Prediction results", "Run a prediction to see the probability, class and historical finish.")
            render_summary(loading)
            return
        prediction = result["prediction"]
        st.subheader("Prediction results", anchor="prediction-results")
        st.metric("Podium probability", f'{prediction["proba"]:.1%}')
        st.progress(prediction["proba"])
        st.metric("Predicted class", prediction["label"])
        st.caption(f'Decision threshold · {prediction["threshold"]:.3%}')
        actual = result["actual"] or {}
        position = actual.get("Position")
        finish = f"P{position}" if position is not None else (actual.get("Position_Text") or "Unavailable")
        st.metric("Actual historical finish", finish)
        st.caption("Historical record for the selected driver and race.")
        render_summary(loading)


def _explanation_panels(result):
    with st.container(key="explanation-layout"):
        plot, narrative = st.columns([1, 1], gap="medium")
        with plot, st.container(border=True, key="shap-panel"):
            st.subheader("Local SHAP explanation", anchor=False)
            if result["image"]:
                st.caption("The waterfall uses the 0–1 probability scale.")
                st.image(result["image"], width="stretch")
                for title, entries in (("Raises the estimate", result["evidence"]["top_up"]),
                                       ("Lowers the estimate", result["evidence"]["top_down"])):
                    if entries:
                        st.markdown(f"**{title}**")
                        for entry in entries:
                            st.text(f'{feature_label(entry["feature"]).capitalize()} · {entry["shap"] * 100:+.2f} pp')
                st.caption("pp = percentage points. Contributions describe the model’s estimate.")
            else:
                st.warning("Local SHAP is unavailable for this prediction.")
        with narrative, st.container(border=True, key="llm-explanation"):
            st.subheader("Prediction explanation", anchor=False)
            answer = result["explanation"]
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.caption(model_label(answer or {}, result["model_id"]), width="content")
                if answer and answer.get("evidence_valid"):
                    answer_badge(answer)
            if not answer or not answer.get("evidence_valid"):
                st.warning("A verified explanation is unavailable for this prediction.")
            else:
                if not answer["ok"]:
                    st.caption(model_error(answer, result["model_id"]))
                st.markdown(answer["text"])
            if result["evidence"] and result["evidence"].get("graph_error"):
                st.caption("Pre-race graph facts are unavailable.")


def render_prediction(state):
    scenario = state["prediction"]
    busy = state["busy"]
    with st.container(key="prediction-heading"):
        heading, back = st.columns([4, 1], vertical_alignment="center")
        with heading:
            page_heading("Podium Prediction", "Review pre-race inputs and understand the saved model’s prediction.")
        with back:
            st.button("Back to chat", on_click=show_view, args=(state, CHAT))

    with st.container(key="prediction-layout"):
        form, summary = st.columns([3, 2], gap="medium")
        with form:
            _input_panel(state, scenario)
        with summary:
            render_race_control(state, "prediction")
            _score_panel(scenario["result"], scenario.get("loading"), busy=busy)
            if scenario.get("loading") and scenario["loading"]["outcome"] in {"partial", "error"}:
                render_retry(state, "prediction", "Retry prediction details" if scenario["result"] else "Retry prediction")
    if scenario["result"] and not busy:
        _explanation_panels(scenario["result"])
