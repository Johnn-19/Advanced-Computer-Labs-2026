"""Exercise native Streamlit interactions with the real chat controller."""

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from llm.client import MODELS
from test_contracts import QUESTION, RESULT

APP = Path(__file__).resolve().parents[1] / "app.py"


class StreamlitTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.log = Path(temporary) / "turns.jsonl"
        self.enterContext(patch("ui.turn_logging.LOG_PATH", self.log))
        self.enterContext(patch.dict("os.environ", {"MODEL_A": "nemotron-30b", "MODEL_B": "gemini-3.5-flash-lite"}))
        self.retrieval = self.enterContext(patch("pipeline.run_template", return_value=RESULT))
        self.answer = self.enterContext(patch("pipeline.answer", side_effect=self.complete))
        self.app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    @staticmethod
    def complete(question, intent, slots, result, model, few_shot=False):
        return {"ok": True, "model": model, "actual_model": f"served/{model}",
                "text": f"Answer from {model}", "prompt": "Fixture prompt", "latency_s": .05,
                "in_tokens": None, "out_tokens": 7, "token_usage_available": False, "llm_called": True}

    def submit(self, question):
        self.app.chat_input[0].set_value(question).run()
        self.assertFalse(self.app.exception)

    def records(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    @property
    def state(self):
        return self.app.session_state.pitwall

    def test_single_retrieval_cache_followup_and_model_history(self):
        self.submit(QUESTION)
        self.retrieval.assert_called_once()
        self.assertEqual(self.answer.call_count, 2)
        for call in self.answer.call_args_list:
            self.assertIs(call.args[3], RESULT)
        self.assertEqual({call.args[4] for call in self.answer.call_args_list},
                         {"nemotron-30b", "gemini-3.5-flash-lite"})
        first = self.state["turns"][0]
        self.assertIn("served/nemotron-30b", " ".join(item.value for item in self.app.caption))
        self.app.selectbox(key="chat_model_a").select("lfm-1.7b").run()
        self.assertNotIn(MODELS["lfm-1.7b"][1], self.app.selectbox(key="chat_model_b").options)
        self.app.button(key=f'trace_{first["id"]}').click().run()
        self.app.button(key="toggle_inspector").click().run()
        self.app.button(key="nav_podium").click().run()
        self.app.button(key="nav_graph").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.selectbox(key="chat_model_a").value, "lfm-1.7b")
        self.assertEqual(self.answer.call_count, 2)
        self.assertEqual(len(self.records()), 1)
        self.submit("And in 2020?")
        self.assertEqual(self.answer.call_count, 4)
        self.assertEqual(self.retrieval.call_count, 2)
        self.assertIn("driver_id", self.state["turns"][-1]["result"]["debug"]["filled_from_cache"])
        self.assertIn("From cache", " ".join(item.value for item in self.app.caption))
        self.assertEqual(first["result"]["trace"]["slots"]["year_from"], 2022)
        self.assertEqual(first["models"]["model_a"], "nemotron-30b")
        self.assertEqual(self.records()[1]["answers"]["model_a"]["in_tokens"], None)
        self.assertEqual(self.records()[1]["answers"]["model_a"]["out_tokens"], 7)

    def test_clarification_buttons_missing_entity_and_reset(self):
        self.submit("How many podiums did Schumacher get in 2001?")
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "clarify")
        self.assertFalse(self.app.tabs)
        self.answer.assert_not_called()
        next(button for button in self.app.button if button.label.startswith("Michael Schumacher")).click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.retrieval.call_args.args[1]["driver_id"], 30)
        self.assertIn("driver_id", self.records()[1]["debug"]["clarified_slots"])
        self.app.button(key="new_conversation").click().run()
        self.assertEqual(self.state["turns"], [])
        self.assertIsNone(self.state["pipeline"]["pending_clarification"])
        self.assertFalse(self.state["cache_view"])
        self.submit("How many podiums did Leclerc get?")
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "clarify")
        self.submit("2022")
        self.assertEqual(self.retrieval.call_args.args[1]["year_from"], 2022)

    def test_empty_refusal_error_and_explicit_older_trace(self):
        self.submit(QUESTION)
        first = self.state["turns"][0]
        self.submit("Who won the 2025 Monaco Grand Prix?")
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "refusal")
        self.assertFalse(self.app.tabs)
        self.assertEqual(self.state["pipeline"]["cache"]["driver_id"], 844)
        self.retrieval.return_value = {**RESULT, "rows": [], "empty": True}
        self.submit(QUESTION)
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "empty")
        self.assertFalse(self.app.tabs)
        self.assertTrue(self.records()[-1]["retrieval"]["empty"])
        self.app.button(key=f'trace_{first["id"]}').click().run()
        self.assertEqual(len(self.app.tabs), 4)
        self.retrieval.side_effect = RuntimeError("private connection information")
        self.submit(QUESTION)
        self.assertFalse(self.app.tabs)
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "error")
        self.assertEqual(self.answer.call_count, 2)
        self.assertNotIn("private connection information", self.log.read_text(encoding="utf-8"))
        self.assertEqual(self.records()[-1]["retrieval_skipped"], False)

    def test_both_columns_fall_back_when_any_call_fails(self):
        for failed in ({0}, {1}, {0, 1}):
            with self.subTest(failed=failed):
                self.app.button(key="new_conversation").click().run()
                self.answer.reset_mock()
                self.answer.side_effect = [
                    {"ok": False, "text": "private provider error", "llm_called": index != 0,
                     "error_code": "missing_key" if index == 0 else "http_429"}
                    if index in failed else self.complete(None, None, None, None, model)
                    for index, model in enumerate(("nemotron-30b", "gemini-3.5-flash-lite"))
                ]
                self.submit(QUESTION)
                self.assertEqual(self.answer.call_count, 2)
                rows = [node.value for node in self.app.markdown if "Retrieved facts" in node.value]
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0], rows[1])
                self.assertIn("Charles Leclerc", rows[0])
                self.assertEqual([error.value for error in self.app.error], ["API connection error"] * len(failed))
                self.assertEqual(self.records()[-1]["answers"]["model_a"]["requested_model"], "nemotron-30b")

    def test_graph_and_raw_values_render_from_the_saved_turn(self):
        graph = {"nodes": [{"id": "Result:1", "type": "Result", "label": "P1", "properties": {"position": 1}},
                           {"id": "Race:1112", "type": "Race", "label": "Italian GP", "properties": {}}],
                 "edges": [{"source": "Result:1", "type": "FOR_RACE", "target": "Race:1112"}],
                 "statements": ["(Result P1)-[:FOR_RACE]->(Race Italian GP)"]}
        self.retrieval.return_value = {**RESULT, "graph": graph, "rows": [{"Date": date(2023, 9, 3)}]}
        self.submit("Who was on the podium in the 2023 Italian Grand Prix?")
        self.assertEqual([tab.label for tab in self.app.tabs], ["Overview", "Graph Data", "Cypher", "Raw Results"])
        self.assertEqual(len(self.app.get("graphviz_chart")), 1)
        self.assertEqual(len(self.app.dataframe), 2)
        self.assertIn(graph["statements"][0], [item.value for item in self.app.code])
        self.assertIn(RESULT["cypher"], [item.value for item in self.app.code])
        self.assertIn([{"Date": "2023-09-03"}], [json.loads(item.value) for item in self.app.json])

    def test_prediction_handoff_saves_chat_and_waits_for_predict_button(self):
        with patch("ui.prediction_state.predict") as score:
            self.submit("Predict Norris at the 2024 Miami Grand Prix from grid P5")
            scenario = self.state["prediction"]
            self.assertEqual(self.state["view"], "Podium Prediction")
            self.assertEqual(scenario["ids"], {"race_id": 1126, "driver_id": 846})
            self.assertEqual(scenario["inputs"]["grid"], 5)
            self.assertEqual(scenario["source"]["grid"], "chat")
            self.assertEqual(scenario["source"]["field_size"], "default")
            self.assertIsNone(scenario["result"])
            next(field for field in self.app.number_input if field.label == "Raw starting grid").set_value(6).run()
            self.assertEqual(scenario["inputs"]["grid"], 6)
            self.assertEqual(scenario["source"]["grid"], "user")
            self.app.button(key="nav_graph").click().run()
            self.assertEqual(len(self.state["turns"]), 1)
            self.app.button(key="nav_podium").click().run()
            self.assertEqual(next(field for field in self.app.number_input if field.label == "Raw starting grid").value, 6)
            score.assert_not_called()
            self.assertEqual(len(self.records()), 1)
        other = AppTest.from_file(str(APP)).run()
        self.assertNotEqual(other.session_state.pitwall["id"], self.state["id"])
        self.assertEqual(other.session_state.pitwall["turns"], [])

    def test_invalid_manual_submission_clears_output(self):
        self.app.button(key="nav_podium").click().run()
        with patch("ui.prediction_state.predict") as score, patch("ui.prediction_state.explain_context") as shap:
            self.app.button(key="predict_podium").click().run()
            self.assertIsNone(self.state["prediction"]["result"])
            self.assertTrue(self.app.error)
            self.assertFalse(self.app.metric)
            score.assert_not_called()
            shap.assert_not_called()
            self.assertEqual(self.records()[0]["kind"], "invalid")

    def test_prediction_result_survives_navigation_until_an_input_changes(self):
        self.submit("Predict Norris at the 2024 Miami Grand Prix from grid P5")
        with patch("ui.prediction_state._local_explanation", return_value=({}, None)) as shap, \
                patch("ui.prediction_state.explain_prediction",
                      return_value={"evidence_valid": False, "text": "Invalid private evidence"}) as explain, \
                patch("ui.prediction_state.actual_finish", return_value={"Position": 1}) as finish:
            self.app.button(key="predict_podium").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(len(self.app.metric), 3)
            self.assertTrue(any("A verified explanation is unavailable" in item.value for item in self.app.warning))
            self.assertFalse(any("Invalid private evidence" in item.value for item in self.app.markdown))
            self.app.button(key="nav_graph").click().run()
            self.app.button(key="nav_podium").click().run()
            self.assertEqual(len(self.app.metric), 3)
            next(field for field in self.app.number_input if field.label == "Raw starting grid").set_value(6).run()
            self.assertFalse(self.app.metric)
            shap.assert_called_once()
            explain.assert_called_once()
            finish.assert_called_once()
            self.assertEqual([record["kind"] for record in self.records()], ["prediction", "scored"])
