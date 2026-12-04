"""Render evidence from a saved successful turn."""

import json

import streamlit as st

from ui.components import empty_panel, slot_provenance
from ui.graph_visualizer import render_graph
from ui.race_control import STAGE_LABELS
from ui.turn_logging import json_value


def _table(rows):
    def cell(value):
        return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value

    st.dataframe([{key: cell(value) for key, value in row.items()} for row in json_value(rows)],
                 hide_index=True)


def _result_summary(result):
    graph = result.get("graph") or {}
    if graph.get("nodes") and graph.get("edges"):
        st.caption(f'{len(graph["nodes"])} nodes · {len(graph["edges"])} directed relationships')
        st.caption("Open Graph Data to inspect the drawing and the underlying relationships.")
    else:
        rows = result["rows"]
        if len(rows) == 1 and len(rows[0]) == 1:
            label, value = next(iter(rows[0].items()))
            st.metric(label.replace("_", " "), str(value) if value is not None else "Unavailable")
        else:
            _table(rows)


def _render_inspector(state):
    with st.container(key="inspector", border=True):
        st.subheader("Retrieval inspector", anchor=False)
        job = state.get("loading")
        if job and job.workflow == "chat" and (job.running or job.state == "error" or job.state == "refusal"):
            st.caption(job.title)
            for name, status in job.stages.items():
                st.text(f"{name} · {STAGE_LABELS[status]}")
            if job.running:
                return
        match = next(((number, turn) for number, turn in enumerate(state["turns"], 1)
                      if turn["id"] == state["trace_id"] and turn["result"]["kind"] == "answer"), None)
        if not match:
            empty_panel("No retrieval selected", "Inspect a grounded answer to see the graph evidence.")
            return

        number, turn = match
        response = turn["result"]
        trace = response["trace"]
        result = trace["result"]
        st.caption(f"Turn {number}")
        overview, graph_data, cypher, raw = st.tabs(["Overview", "Graph Data", "Cypher", "Raw Results"])
        with overview:
            st.caption("Detected intent")
            st.text(trace["intent"].replace("_", " ").capitalize())
            st.caption("Resolved entities")
            for label, value in trace["slot_labels"].items():
                source = slot_provenance(label, trace, response["changed_slots"])
                st.text(f'{label.title()} · {value}' + (f' ({source})' if source else ""))
            if not trace["slot_labels"]:
                st.text("None required")
            with st.expander("Slot values"):
                st.caption("Extracted slots")
                st.json(json_value(trace.get("extracted_slots") or {}))
                st.caption("Resolved slots used by the template")
                st.json(json_value(trace["slots"]))
                for note in trace.get("notes") or ():
                    st.text(note)
            st.caption("Template")
            st.code(result["template"], language=None, wrap_lines=True)
            if result.get("scope"):
                st.write(result["scope"])
            _result_summary(result)
        with graph_data:
            graph = result.get("graph") or {}
            if graph.get("nodes") and graph.get("edges"):
                render_graph(graph)
            else:
                _result_summary(result)
        with cypher:
            st.caption(result["template"])
            st.code(result["cypher"], language="cypher", wrap_lines=True)
            st.caption("Parameters")
            st.json(json_value(result["params"]))
        with raw:
            st.caption("Returned rows")
            st.json(json_value(result["rows"]), expanded=1)
            st.caption("Retrieval metadata")
            st.json(json_value({key: result.get(key) for key in ("template", "scope", "empty")}))


def render_inspector(state):
    job = state.get("loading")
    interval = .25 if job and job.workflow == "chat" and job.running else None
    st.fragment(_render_inspector, run_every=interval)(state)
