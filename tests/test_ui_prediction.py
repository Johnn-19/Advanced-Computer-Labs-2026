"""Prediction validation, evidence isolation and failure states."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from prediction.model import load_model, training_defaults
from ui.prediction_state import (SPEC, assemble_row, chat_scenario, load_history, new_scenario,
                                 submit_prediction)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defaults = training_defaults()

    def setUp(self):
        ids = {"race_id": 1112, "driver_id": 830}
        self.scenario = chat_scenario("Predict Max Verstappen", {**ids, "grid": 5}, {})
        self.state = {"prediction": self.scenario, "id": "fixture", "prediction_model": "gemini-3.5-flash-lite",
                      "few_shot": False}
        self.event = self.enterContext(patch("ui.prediction_state.append_event"))

    def test_pit_lane_and_default_qualifying_are_independent(self):
        self.scenario["inputs"]["grid"] = 0
        row, source, errors = assemble_row(self.scenario, self.defaults)
        self.assertEqual(errors, [])
        self.assertEqual(len(row), 24)
        self.assertEqual(set(row), set(SPEC))
        self.assertEqual(row["grid_pos"], row["field_size"])
        self.assertEqual(row["grid_rel"], 1)
        self.assertEqual(row["pit_lane_start"], 1)
        self.assertEqual(row["has_quali"], 0)
        self.assertEqual(row["quali_pos"], self.defaults["quali_pos"])
        self.assertEqual(source["quali_pos"], "default")
        self.scenario.update(allow_defaults=False)
        self.assertTrue(assemble_row(self.scenario, self.defaults)[2])

    def test_manual_qualifying_and_consistent_overrides(self):
        scenario = new_scenario()
        scenario["inputs"] = {**self.scenario["inputs"], "grid": 3, "field_size": 20,
                              "has_quali": 1, "quali_pos": 5, "quali_gap_pct": .2}
        scenario["overrides"] = {"grid_pos": 3, "grid_minus_quali": -2, "pit_lane_start": 0, "grid_rel": .15}
        row, source, errors = assemble_row(scenario, self.defaults)
        self.assertEqual(errors, [])
        self.assertEqual(row["quali_pos"], 5)
        self.assertEqual(row["grid_minus_quali"], -2)
        self.assertEqual(source["grid_minus_quali"], "user")

    def test_invalid_values_never_score(self):
        with patch("ui.prediction_state.predict") as predict, patch("ui.prediction_state.explain_context") as shap:
            for edits, overrides in [
                ({"grid": None}, {}), ({"grid": 23, "field_size": 20}, {}),
                ({"drv_podium_rate_20": float("nan")}, {}), ({"is_home": 2}, {}),
                ({"driver_age": 100}, {}), ({"has_quali": 1, "quali_pos": 35}, {}),
                ({"quali_pos": 1, "has_quali": 0}, {}), ({}, {"grid_rel": 0.8}),
            ]:
                with self.subTest(edits=edits, overrides=overrides):
                    self.state["prediction"] = chat_scenario("Predict Max", {"grid": 5}, {})
                    self.state["prediction"]["inputs"].update(edits)
                    self.state["prediction"]["overrides"].update(overrides)
                    submit_prediction(self.state)
                    self.assertTrue(self.state["prediction"]["errors"])
                    self.assertIsNone(self.state["prediction"]["result"])
            predict.assert_not_called()
            shap.assert_not_called()
            self.assertEqual(self.event.call_count, 8)

    def test_real_model_historical_classes_and_frozen_order(self):
        cases = json.loads(Path("data/prediction_cases.json").read_text(encoding="utf-8"))
        for case in (cases[1], cases[2]):
            with self.subTest(case=case["name"]):
                scenario = new_scenario()
                scenario["ids"] = {key: case[key] for key in ("race_id", "driver_id")}
                load_history(scenario)
                self.state["prediction"] = scenario
                with patch("ui.prediction_state._local_explanation", side_effect=ValueError("SHAP offline")), \
                        patch("ui.prediction_state.actual_finish", side_effect=OSError("graph offline")):
                    submit_prediction(self.state)
                result = scenario["result"]
                self.assertEqual(result["prediction"]["label"], case["label"])
                self.assertAlmostEqual(result["prediction"]["proba"], case["proba"], places=4)
                self.assertEqual(result["prediction"]["threshold"], load_model()["threshold"])
                self.assertEqual(list(result["row"]), load_model()["features"])
                self.assertIn("shap", result["stages"])
                self.assertIn("actual_finish", result["stages"])
                self.assertIsNone(result["explanation"])

    def test_graph_failure_and_api_fallback_keep_score_and_finish_separate(self):
        evidence = {"graph_error": "Unavailable", "graph_facts": {}}
        order = []

        def explain(row, prediction, xai, model, few_shot, *, race_date):
            order.append("explain")
            self.assertEqual(set(row), set(SPEC))
            self.assertEqual(race_date, "2023-09-03")
            self.assertNotIn("actual_finish", xai)
            return {"ok": False, "text": "Deterministic explanation", "evidence_valid": True}

        def actual(race_id, driver_id):
            order.append("actual")
            self.assertEqual((race_id, driver_id), (1112, 830))
            return {"Position": 1}

        with patch("ui.prediction_state._local_explanation", return_value=(evidence, b"png")), \
                patch("ui.prediction_state.explain_prediction", side_effect=explain), \
                patch("ui.prediction_state.actual_finish", side_effect=actual):
            submit_prediction(self.state)
        self.assertEqual(order, ["explain", "actual"])
        result = self.scenario["result"]
        self.assertEqual(result["actual"], {"Position": 1})
        self.assertTrue(result["explanation"]["evidence_valid"])
        self.assertFalse(result["explanation"]["ok"])
        self.assertNotIn("image", self.event.call_args.args[0])

    def test_missing_graph_configuration_keeps_real_shap(self):
        with patch("retrieval.graph.prediction_facts", side_effect=ValueError("missing settings")), \
                patch("ui.prediction_state.explain_prediction",
                      return_value={"evidence_valid": True, "ok": True, "text": "Explanation"}), \
                patch("ui.prediction_state.actual_finish", return_value=None):
            submit_prediction(self.state)
        result = self.scenario["result"]
        self.assertTrue(result["image"].startswith(b"\x89PNG"))
        self.assertEqual(len(result["evidence"]["shap"]), 24)
        self.assertEqual(result["evidence"]["graph_error"], "Historical graph context is unavailable.")
