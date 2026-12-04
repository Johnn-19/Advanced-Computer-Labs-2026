"""Exercise native Streamlit interactions with the real chat controller."""

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from llm.client import MODELS
from test_contracts import QUESTION, RESULT

APP = Path(__file__).resolve().parents[1] / "app.py"
MODEL_A = "gemini-3.5-flash-lite"
MODEL_B = "nemotron-super-vl"
ALTERNATE_MODEL = "flint-1.1"
FREE_OPTIONS = {MODELS[alias][1] for alias in (
    MODEL_A, MODEL_B, ALTERNATE_MODEL, "nemotron-30b", "nemotron-ultra", "nemotron-nano-omni", "lfm-1.7b",
    "gemini-2.5-flash-lite",
)}


class StreamlitTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.log = Path(temporary) / "turns.jsonl"
        self.enterContext(patch("ui.turn_logging.LOG_PATH", self.log))
        self.enterContext(patch.dict("os.environ", {"MODEL_A": MODEL_A, "MODEL_B": MODEL_B}))
        self.retrieval = self.enterContext(patch("pipeline.run_template", return_value=RESULT))
        self.answer = self.enterContext(patch("pipeline.answer", side_effect=self.complete))
        self.app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    @staticmethod
    def complete(question, intent, slots, result, model, few_shot=False, *, prepared_context=None):
        return {"ok": True, "model": model, "actual_model": f"served/{model}",
                "text": f"Answer from {model}", "prompt": "Fixture prompt", "latency_s": .05,
                "in_tokens": None, "out_tokens": 7, "token_usage_available": False, "llm_called": True}

    def submit(self, question):
        self.app.chat_input[0].set_value(question).run()
        self.wait_for_execution()

    def wait_for_execution(self):
        # AppTest has no frontend to trigger the Streamlit polling fragment.
        deadline = monotonic() + 15
        while self.state["busy"] and monotonic() < deadline:
            self.app.run()
        self.assertFalse(self.state["busy"])
        self.assertFalse(self.app.exception)

    def records(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def badges(self):
        return [node.value for node in self.app.markdown if "-badge[" in node.value]

    @property
    def state(self):
        return self.app.session_state.pitwall

    def test_single_retrieval_cache_followup_and_model_history(self):
        self.submit(QUESTION)
        self.assertEqual(self.badges(), [":blue-badge[LLM]"] * 2)
        self.retrieval.assert_called_once()
        self.assertEqual(self.answer.call_count, 2)
        for call in self.answer.call_args_list:
            self.assertIs(call.args[3], RESULT)
        self.assertEqual({call.args[4] for call in self.answer.call_args_list}, {MODEL_A, MODEL_B})
        first = self.state["turns"][0]
        self.assertIn(f"served/{MODEL_A}", " ".join(item.value for item in self.app.caption))
        self.app.selectbox(key="chat_model_a").select(ALTERNATE_MODEL).run()
        self.assertNotIn(MODELS[ALTERNATE_MODEL][1], self.app.selectbox(key="chat_model_b").options)
        self.app.button(key=f'trace_{first["id"]}').click().run()
        self.app.button(key="toggle_inspector").click().run()
        self.app.button(key="nav_podium").click().run()
        self.app.button(key="nav_graph").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.selectbox(key="chat_model_a").value, ALTERNATE_MODEL)
        self.assertEqual(self.answer.call_count, 2)
        self.assertEqual(len(self.records()), 1)
        self.submit("And in 2020?")
        self.assertEqual(self.answer.call_count, 4)
        self.assertEqual(self.retrieval.call_count, 2)
        self.assertIn("driver_id", self.state["turns"][-1]["result"]["debug"]["filled_from_cache"])
        self.assertIn("From cache", " ".join(item.value for item in self.app.caption))
        self.assertEqual(first["result"]["trace"]["slots"]["year_from"], 2022)
        self.assertEqual(first["models"]["model_a"], MODEL_A)
        self.assertEqual(self.records()[1]["answers"]["model_a"]["in_tokens"], None)
        self.assertEqual(self.records()[1]["answers"]["model_a"]["out_tokens"], 7)

    def test_clarification_buttons_missing_entity_and_reset(self):
        self.submit("How many podiums did Schumacher get in 2001?")
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "clarify")
        self.assertFalse(self.app.tabs)
        self.answer.assert_not_called()
        next(button for button in self.app.button if button.label.startswith("Michael Schumacher")).click().run()
        self.wait_for_execution()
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

    def test_football_refusal_abandons_clarification_without_changing_slots(self):
        self.submit("How many podiums did Schumacher get in 2001?")
        cache = dict(self.state["pipeline"]["cache"])
        self.submit("I don't know")
        self.assertIsNotNone(self.state["pipeline"]["pending_clarification"])
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "clarify")
        self.submit("Who won the FIFA World Cup?")
        self.assertIsNone(self.state["pipeline"]["pending_clarification"])
        self.assertEqual(self.state["pipeline"]["cache"], cache)
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "refusal")
        self.assertFalse(self.app.tabs)
        self.retrieval.assert_not_called()
        self.answer.assert_not_called()

    def test_pit_stop_request_with_a_driver_and_season_asks_for_a_race(self):
        self.submit("How many pit stops did Hamilton make in 2023?")
        self.assertEqual(self.state["turns"][-1]["result"]["kind"], "clarify")
        self.assertIn("race", self.state["turns"][-1]["result"]["reply"].lower())
        self.retrieval.assert_not_called()
        self.answer.assert_not_called()

    def test_existing_historical_templates_route_through_the_app(self):
        for question, intent in (
            ("Who led 2021 on Grand Prix points?", "season_history"),
            ("What share of Silverstone pole starters made the podium after 2019?", "front_row_conversion"),
        ):
            with self.subTest(intent=intent):
                self.retrieval.return_value = {**RESULT, "template": intent}
                self.submit(question)
                self.assertEqual(self.retrieval.call_args.args[0], intent)
                self.assertIsNone(self.retrieval.call_args.args[1]["driver_id"])
                self.assertEqual(self.state["turns"][-1]["result"]["kind"], "answer")

    def test_only_failed_models_display_fallback(self):
        models = (MODEL_A, MODEL_B)
        for failed in ({0}, {1}, {0, 1}):
            with self.subTest(failed=failed):
                self.app.button(key="new_conversation").click().run()
                self.answer.reset_mock()
                self.answer.side_effect = [
                    {"ok": False, "text": "private provider error", "llm_called": index != 0,
                     "error_code": "missing_key" if index == 0 else "http_429"}
                    if index in failed else self.complete(None, None, None, None, model)
                    for index, model in enumerate(models)
                ]
                self.submit(QUESTION)
                self.assertEqual(self.answer.call_count, 2)
                self.assertEqual(self.badges().count(":orange-badge[Fallback]"), len(failed))
                self.assertEqual(self.badges().count(":blue-badge[LLM]"), 2 - len(failed))
                markdown = [node.value for node in self.app.markdown]
                cards = [value for value in markdown if value.startswith(("Retrieved facts:", "Answer from "))]
                self.assertEqual(len(cards), 2)
                for index, card in enumerate(cards):
                    if index in failed:
                        self.assertTrue(card.startswith("Retrieved facts:"))
                        self.assertIn("Charles Leclerc", card)
                    else:
                        self.assertEqual(card, f"Answer from {models[index]}")
                self.assertNotIn("private provider error", markdown)
                errors = ["API connection error", "OpenRouter rate limit reached"]
                self.assertFalse(self.app.error)
                self.assertEqual([caption.value for caption in self.app.caption if caption.value in errors],
                                 [errors[index] for index in sorted(failed)])
                event = self.records()[-1]
                self.assertTrue(event["display_fallback"])
                self.assertEqual(list(event["display_answers"].values()), cards)
                for index, (key, answer) in enumerate(event["answers"].items()):
                    self.assertEqual(answer["requested_model"], models[index])
                    if index not in failed:
                        self.assertEqual(answer["text"], f"Answer from {models[index]}")

    def test_model_b_is_optional_and_earlier_turns_keep_their_models(self):
        self.submit(QUESTION)
        first = self.state["turns"][0]
        self.app.selectbox(key="chat_model_b").select("off").run()
        self.assertIsNone(self.state["models"]["model_b"])
        self.assertIn(MODELS[MODEL_B][1], self.app.selectbox(key="chat_model_a").options)
        self.app.button(key="nav_podium").click().run()
        self.app.button(key="nav_graph").click().run()
        self.assertEqual(self.app.selectbox(key="chat_model_b").value, "off")
        self.assertEqual(self.answer.call_count, 2)

        self.submit("And in 2020?")
        second = self.state["turns"][-1]
        self.assertEqual(self.retrieval.call_count, 2)
        self.assertEqual(self.answer.call_count, 3)
        self.assertEqual(self.answer.call_args.args[4], MODEL_A)
        self.assertEqual(set(first["result"]["answers"]), {"model_a", "model_b"})
        self.assertEqual(set(second["result"]["answers"]), {"model_a"})
        record = self.records()[-1]
        self.assertEqual(record["requested_models"], {"model_a": MODEL_A})
        self.assertEqual(set(record["answers"]), {"model_a"})
        self.assertEqual(sum(item.value.startswith("Model B ·") for item in self.app.caption), 1)

        self.app.selectbox(key="chat_model_b").select(MODEL_B).run()
        self.assertEqual(self.answer.call_count, 3)
        self.submit(QUESTION)
        self.assertEqual(self.answer.call_count, 5)
        self.assertEqual(sum(item.value.startswith("Model B ·") for item in self.app.caption), 2)

    def test_selectors_offer_verified_free_models_and_reset_hidden_selections(self):
        self.state["models"].update(model_a="deepseek-flash", model_b="gemma-26b")
        self.state["prediction_model"] = "gemini-3.8-flash"
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.selectbox(key="chat_model_a").value, MODEL_A)
        self.assertEqual(set(self.app.selectbox(key="chat_model_a").options), FREE_OPTIONS)
        self.assertEqual(self.app.selectbox(key="chat_model_b").value, "off")
        self.assertEqual(set(self.app.selectbox(key="chat_model_b").options),
                         (FREE_OPTIONS - {MODEL_A}) | {"Off (Model A only)"})
        self.app.button(key="nav_podium").click().run()
        self.assertEqual(self.app.selectbox(key="prediction_model_widget").value, MODEL_A)
        self.assertEqual(set(self.app.selectbox(key="prediction_model_widget").options), FREE_OPTIONS)
        self.answer.assert_not_called()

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

    def test_native_fallback_preserves_clarification_and_results(self):
        with patch("ui.pit_stop.component._component", side_effect=RuntimeError):
            self.submit("How many podiums did Schumacher get in 2001?")
            self.assertTrue(self.state["race_control_disabled"])
            self.app.button(key="native-pit-dismiss").click().run()
            self.assertIsNotNone(self.state["pipeline"]["pending_clarification"])
            next(button for button in self.app.button if button.label.startswith("Michael Schumacher")).click().run()
            self.wait_for_execution()
            self.assertEqual(self.state["turns"][-1]["loading"]["outcome"], "ready")

    def test_prediction_badges_match_the_displayed_explanation(self):
        self.submit("Predict Norris at the 2024 Miami Grand Prix from grid P5")
        with patch("ui.prediction_state._verified_context", return_value=None), \
                patch("ui.prediction_state._local_explanation", return_value=({}, None)), \
                patch("ui.prediction_state.actual_finish", return_value=None), \
                patch("ui.prediction_state.explain_prediction") as explain:
            for ok, badge in [(True, ":blue-badge[LLM]"), (False, ":orange-badge[Fallback]")]:
                with self.subTest(ok=ok):
                    explain.return_value = {"ok": ok, "evidence_valid": True, "llm_called": True,
                                            "text": "Prediction explanation text"}
                    self.app.button(key="predict_podium").click().run()
                    self.wait_for_execution()
                    self.assertEqual(self.badges(), [badge])
                    self.assertIn("Prediction explanation text", [node.value for node in self.app.markdown])

    def test_prediction_result_survives_navigation_until_an_input_changes(self):
        self.submit("Predict Norris at the 2024 Miami Grand Prix from grid P5")
        with patch("ui.prediction_state._local_explanation", return_value=({}, None)) as shap, \
                patch("ui.prediction_state.explain_prediction",
                      return_value={"evidence_valid": False, "text": "Invalid private evidence"}) as explain, \
                patch("ui.prediction_state.actual_finish", return_value={"Position": 1}) as finish:
            self.app.button(key="predict_podium").click().run()
            self.wait_for_execution()
            self.assertFalse(self.app.exception)
            self.assertEqual(len(self.app.metric), 3)
            self.assertTrue(any("A verified explanation is unavailable" in item.value for item in self.app.warning))
            self.assertFalse(any("Invalid private evidence" in item.value for item in self.app.markdown))
            self.assertFalse(self.badges())
            self.app.button(key="nav_graph").click().run()
            self.app.button(key="nav_podium").click().run()
            self.assertEqual(len(self.app.metric), 3)
            next(field for field in self.app.number_input if field.label == "Raw starting grid").set_value(6).run()
            self.assertFalse(self.app.metric)
            shap.assert_called_once()
            explain.assert_called_once()
            finish.assert_called_once()
            self.assertEqual([record["kind"] for record in self.records()], ["prediction", "scored"])
