"""Reproduce Person 2 checks with python -m prediction.selftest [--live] [--shap]."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from prediction.features import build_features, load_tables
from prediction.form_spec import FORM_SPEC, build_manual_features
from prediction.model import load_model, predict

DATA = Path(__file__).resolve().parents[1] / "data"


def check_prediction(explain=False, live=False):
    cases = json.loads((DATA / "prediction_cases.json").read_text(encoding="utf-8"))
    assert [row["feature"] for row in FORM_SPEC] == load_model()["features"]
    assert len(load_tables()["history"]) == 24551
    labels = set()
    for index, case in enumerate(cases, 1):
        started = perf_counter()
        built = build_features(case["race_id"], case["driver_id"])
        scored = predict(built["row"])
        assert not scored["errors"] and scored["label"] == case["label"], case
        assert math.isclose(scored["proba"], case["proba"], abs_tol=0.0001), case
        labels.add(scored["label"])
        details = ""
        if explain:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib import pyplot as plt
            from prediction.explain import explain_context
            out = explain_context(built["row"], context=built["context"] if live else {})
            try:
                error = abs(out["base"] + math.fsum(out["shap"].values()) - scored["proba"])
                assert error <= 1e-9 and len(out["shap"]) == 24 and out["figure"]
                if live:
                    facts = [evidence for evidence in out["graph_facts"].values() if evidence]
                    assert facts, out["graph_error"]
                    assert all(evidence["Latest_Date"] < built["context"]["race_date"] for evidence in facts)
                details = f", SHAP reconstruction error {error:.2e}"
            finally:
                plt.close(out["figure"])
        print(f"PASS pred-{index:02} {case['name']}: {scored['proba']:.10f} "
              f"(ref {case['proba']:.4f}), {scored['label']}, threshold {scored['threshold']:.10f}"
              f"{details}, {perf_counter() - started:.2f}s")
    assert labels == {"Podium", "No podium"}

    perez = build_features(1112, 815)["row"]
    manual = build_manual_features({**perez, "grid": "0"})
    assert manual["pit_lane_start"] == 1 and manual["grid_pos"] == 20 and manual["grid_rel"] == 1
    assert build_features(1112, 815, {"grid": "0"})["row"]["grid_pos"] == 20
    assert build_features(1112, 815, {"grid": 7})["row"]["grid_minus_quali"] == 2
    for bad in ({"grid_pos": 55}, {"grid_pos": None}, {"grid_rel": float("nan")}, {"is_home": 0.5}):
        result = predict({**perez, **bad})
        assert result["proba"] is None and result["errors"], bad
    try:
        build_features(1112, 815, {"positionOrder": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("Post-race override was accepted.")

    # Change all target outcomes and the target standings, holding the grid
    # and qualifying facts fixed. The reference pre-race feature row must agree.
    tables = dict(load_tables())
    for name in ("results", "history", "driver_standings", "constructor_standings"):
        table = tables[name] = tables[name].copy()
        current = table["raceId"].eq(1112)
        for column in {"positionOrder", "position", "laps", "points", "statusId", "wins"} & set(table):
            table.loc[current, column] = 0
    with patch("prediction.features.load_tables", return_value=tables):
        assert build_features(1112, 815)["row"] == perez
    print("PASS form validation, derived values and target-race outcome isolation")


def check_retrieval():
    from retrieval.graph import actual_finish, run_template

    cases = json.loads((DATA / "person2_qa_cases.json").read_text(encoding="utf-8"))
    passed = 0
    for case in cases:
        if case["expect"] not in {"result", "empty"}:
            continue  # These cases belong to router/UI integration.
        result = run_template(case["intent"], case["slots"])
        assert set(result) == {"template", "cypher", "params", "rows", "empty", "scope", "graph"}
        assert result["empty"] is (case["expect"] == "empty"), case["id"]
        if case.get("check_field"):
            assert case["check_field"] in result["rows"][0], case["id"]
        if result["graph"]:
            nodes = {node["id"] for node in result["graph"]["nodes"]}
            assert all({edge["source"], edge["target"]} <= nodes for edge in result["graph"]["edges"])
        json.dumps(result)
        passed += 1
    assert actual_finish(1112, 815)["Position"] == 2
    print(f"PASS {passed} live retrieval fixture cases and separate actual finish")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="also use the configured read-only Neo4j graph")
    parser.add_argument("--shap", action="store_true", help="run all six live SHAP explanations")
    args = parser.parse_args()
    check_prediction(args.shap, args.live)
    if args.live:
        check_retrieval()


if __name__ == "__main__":
    main()
