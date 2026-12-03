"""Directed subgraph drawing and accompanying evidence tables."""

import json
from html import escape

import streamlit as st

from ui.turn_logging import json_value

COLORS = {"Race": "#fce8e5", "Result": "#e9edf3", "Driver": "#e1edff",
          "Constructor": "#e2f3ea", "Circuit": "#fff1cd"}


def dot_source(graph):
    def quote(value):
        return json.dumps(str(value), ensure_ascii=False)

    lines = ["digraph retrieval {",
             '  graph [rankdir=LR, bgcolor="transparent", nodesep=0.28, ranksep=0.62];',
             '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=12, color="#b1bdcc"];',
             '  edge [fontname="Arial", fontsize=10, color="#59677c", arrowsize=0.65];']
    for node in graph["nodes"]:
        color = COLORS.get(node["type"], "#f0f2f5")
        label = quote(node["label"])[:-1] + r"\n" + quote(node["type"])[1:]
        lines.append(f'  {quote(node["id"])} [label={label}, fillcolor="{color}"];')
    for edge in graph["edges"]:
        lines.append(f'  {quote(edge["source"])} -> {quote(edge["target"])} [label={quote(edge["type"])}];')
    return "\n".join([*lines, "}"])


def render_graph(graph):
    st.caption("Scroll the drawing to follow every relationship.")
    with st.container(key="evidence-graph"):
        st.graphviz_chart(dot_source(graph), alt="Directed relationships from the retrieved graph")
    # All graph types present in the result, including any types added by a template.
    nodes = dict.fromkeys(node["type"] for node in graph["nodes"])
    st.html("".join(f'<span class="graph-legend" style="background:{COLORS.get(kind, "#f0f2f5")}">'
                    f'{escape(kind)}</span>' for kind in nodes))

    st.markdown("**Nodes**")
    st.dataframe([
        {"ID": node["id"], "Type": node["type"], "Label": node["label"],
         "Properties": json.dumps(json_value(node["properties"]), ensure_ascii=False)}
        for node in graph["nodes"]
    ], hide_index=True)
    st.markdown("**Directed edges**")
    st.dataframe([{"From": edge["source"], "Relationship": edge["type"], "To": edge["target"]}
                  for edge in graph["edges"]], hide_index=True)
    st.markdown("**Relationship statements**")
    st.code("\n".join(graph["statements"]), language=None, wrap_lines=True)
