"""Run the Phase 5 read-only graph and pipeline matrix with zero provider requests."""

import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pandas as pd

import pipeline
from preprocessing.session import new_state
from retrieval import graph
from retrieval.templates import TEMPLATES
from ui.turn_logging import json_value

DATA = Path("data")
OUTPUT = Path("logs/phase5/graph-matrix.jsonl")
MODELS = {"model_a": "gemini-3.5-flash-lite", "model_b": "gemini-3.8-flash"}
EDGE_TYPES = {
    "AT_CIRCUIT": ("Race", "Circuit"),
    "FOR_RACE": ("Result", "Race"),
    "BY_DRIVER": ("Result", "Driver"),
    "FOR_CONSTRUCTOR": ("Result", "Constructor"),
}


def fixture(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def template_variant(intent, slots):
    if intent == "qualifying_grid" and slots.get("race_id") is None:
        return "qualifying_grid.driver"
    if intent == "season_history" and slots.get("year_to") not in (None, slots["year_from"]):
        return "season_history.changes"
    return intent


def verify_graph(subgraph):
    nodes = {node["id"]: node for node in subgraph["nodes"]}
    assert len(nodes) == len(subgraph["nodes"]) and nodes
    statements = []
    seen = set()
    for edge in subgraph["edges"]:
        source, kind, target = edge["source"], edge["type"], edge["target"]
        assert (source, kind, target) not in seen
        seen.add((source, kind, target))
        start, end = nodes[source], nodes[target]
        assert (start["type"], end["type"]) == EDGE_TYPES[kind]
        statements.append(f'({start["type"]} {start["label"]})-[:{kind}]->({end["type"]} {end["label"]})')
    assert statements and statements == subgraph["statements"]


def verify_retrieval(case):
    slots = case["slots"]
    template_name = template_variant(case["intent"], slots)
    base, _, variant = template_name.partition(".")
    spec = TEMPLATES[base]
    if variant:
        spec = spec["variants"][variant]
    params = {key: slots.get(key) for key in (*spec["required_slots"], *spec.get("optional_slots", ()))}
    assert all(params[key] is not None for key in spec["required_slots"])
    with patch.object(graph, "run_query", wraps=graph.run_query) as query:
        result = graph.run_template(base, slots)
    query.assert_called_once_with(spec["cypher"], params)
    assert (result["template"], result["cypher"], result["params"], result["scope"]) == (
        template_name, spec["cypher"], params, spec["scope"],
    )
    assert set(params) == set(re.findall(r"\$(\w+)", result["cypher"]))
    assert result["empty"] == (not result["rows"]) == (case["expect"] == "empty")
    if result["rows"]:
        assert all(set(row) == set(result["rows"][0]) for row in result["rows"])
    if case.get("check_field"):
        assert all(case["check_field"] in row for row in result["rows"])
    if result["rows"] and spec.get("graph_builder"):
        verify_graph(result["graph"])
    else:
        assert result["graph"] is None
    return result


def verify_route(question, turns, expected):
    state = new_state()
    state.update(MODELS)
    answered = []

    def inspect(question, intent, slots, result, model_id, *, few_shot, prepared_context=None):
        answered.append(deepcopy((question, intent, slots, result, few_shot)))
        return {"ok": True, "text": "Answer spy", "model": model_id, "llm_called": False}

    with patch.object(pipeline, "answer", side_effect=inspect) as answer, \
            patch.object(pipeline, "run_template", wraps=graph.run_template) as retrieve:
        snapshots = [pipeline.handle_message(text, state) for text in turns]
        before = deepcopy(snapshots)
        answered.clear()
        answer.reset_mock()
        retrieve.reset_mock()
        result = pipeline.handle_message(question, state)
        assert snapshots == before, "An earlier turn was mutated."
    trace = result["trace"] or {}
    observed = trace.get("result") or {}
    debug = result["debug"]
    intent = trace.get("intent") or debug.get("resolved_intent") or debug.get("classifier", {}).get("intent")
    slots = trace.get("slots") or debug.get("resolved_slots") or {}
    actual = {"kind": result["kind"], "intent": intent, "slots": slots,
              "template": observed.get("template"), "retrievals": retrieve.call_count,
              "answer_spy_calls": answer.call_count, "filled_from_cache": debug.get("filled_from_cache"),
              "changed_slots": result["changed_slots"]}
    wanted = {**expected}
    if wanted["template"]:
        wanted["template"] = template_variant(wanted["template"], wanted["slots"])
    assert (actual["kind"], actual["intent"], actual["template"]) == (
        wanted["kind"], wanted["intent"], wanted["template"],
    ), actual
    assert all(slots.get(key) == value for key, value in wanted["slots"].items()), actual
    for field in ("filled_from_cache", "changed_slots"):
        if field in wanted:
            assert actual[field] == wanted[field], actual
    assert retrieve.call_count == int(wanted["template"] is not None), actual
    if wanted["kind"] == "answer":
        assert [call.args[4] for call in answer.call_args_list] == list(MODELS.values())
        first, second = answered
        assert first == second and first[1:4] == (intent, slots, observed)
        actual["effective_question"] = first[0]
    else:
        answer.assert_not_called()
    return actual


def independent_facts(results):
    archive = pd.read_csv(DATA / "results.csv", na_values=r"\N")
    races = pd.read_csv(DATA / "races.csv")
    leclerc = archive[(archive.driverId == 844) & archive.raceId.isin(races[races.year == 2022].raceId)]
    row = results["p2-01"]["rows"][0]
    assert (row["Podiums"], row["Points"], row["Races"]) == (
        int(leclerc.position.le(3).sum()), float(leclerc.points.sum()), len(leclerc),
    )
    italy = archive[(archive.raceId == 1112) & archive.position.le(3)].sort_values("position")
    podium = [(row["Driver_ID"], row["Position"], row["Grid"]) for row in results["p2-18"]["rows"]]
    assert podium == list(italy[["driverId", "position", "grid"]].itertuples(index=False, name=None))
    pit = graph.run_query("""
        MATCH (stop:PitStop)-[:FOR_RACE]->(:Race {raceId: $race_id})
        RETURN min(stop.milliseconds) AS fastest_ms
    """, {"race_id": 1115})[0]
    assert pit["fastest_ms"] / 1000 == results["p2-25"]["rows"][0]["Fastest_Seconds"]
    return {"leclerc_2022": row, "italy_podium_driver_position_grid": podium, "qatar_fastest_stop": pit}


def main():
    if pipeline.run_template is not graph.run_template or pipeline.answer.__module__ != "llm.client":
        raise SystemExit("Set both USE_STUBS flags to 0 before running this module.")
    started = perf_counter()
    matrix = []
    retrieval_results = {}

    def record(case_id, mode, expected, run):
        try:
            actual = run()
            status = "PASS"
        except Exception as exc:
            status = "FAIL"
            actual = {"error": type(exc).__name__}
            if isinstance(exc, AssertionError) and exc.args:
                actual["details"] = exc.args[0]
        matrix.append({"id": case_id, "mode": mode, "expected": expected, "actual": actual,
                       "evidence": OUTPUT.as_posix(), "status": status})
        return actual

    for case in fixture("person2_qa_cases.json"):
        case_id = case["id"]
        if case["expect"] in {"result", "empty"}:
            retrieval_results[case_id] = record(case_id, "real Neo4j", case, lambda: verify_retrieval(case))
        else:
            expected = {"kind": case["expect"], "intent": case["intent"], "slots": case["slots"], "template": None}
            record(case_id, "actual pipeline, answer spy", expected,
                   lambda: verify_route(case["question"], [], expected))

    qa_cases = {case["id"]: case for case in fixture("qa_test.json")["items"]}
    for case in qa_cases.values():
        record(f"qa-{case['id']:02}", "actual pipeline with real Neo4j and answer spy", case["expected"],
               lambda: verify_route(case["question"], case["turns"], case["expected"]))

    followup, replace_driver = qa_cases[21], qa_cases[22]
    driver = replace_driver["expected"]["slots"]["driver_id"]
    expected = {**replace_driver["expected"], "slots": {**followup["expected"]["slots"], "driver_id": driver},
                "filled_from_cache": ["year_from", "year_to"], "changed_slots": ["driver_id"]}
    record("qa-21-22-chain", "actual pipeline with real Neo4j and answer spy", expected,
           lambda: verify_route(replace_driver["question"], [*followup["turns"], followup["question"]], expected))

    # These supported routes are missing from the structured QA fixture.
    extra_routes = {"p2-23", "p2-29", "p2-37", "p2-38", "p2-39", "p2-40"}
    for case in fixture("person2_qa_cases.json"):
        case_id = case["id"]
        if case_id not in extra_routes:
            continue
        expected = {"kind": "answer", "intent": case["intent"], "slots": case["slots"], "template": case["intent"]}
        record(f"route-{case_id}", "actual pipeline with real Neo4j and answer spy", expected,
               lambda: verify_route(case["question"], [], expected))

    record("graph-sources", "real Neo4j and archive CSV", "Independent season, podium and pit-stop facts agree",
           lambda: independent_facts(retrieval_results))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as file:
        for row in matrix:
            file.write(json.dumps(json_value(row), ensure_ascii=False, allow_nan=False) + "\n")
            if row["status"] != "PASS":
                print(row["id"], row["status"], row["actual"])
    print(dict(Counter(row["status"] for row in matrix)), f"{perf_counter() - started:.2f}s", OUTPUT)
    return int(any(row["status"] != "PASS" for row in matrix))


if __name__ == "__main__":
    raise SystemExit(main())
