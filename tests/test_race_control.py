"""Exercise Race Control against the real workflow boundaries with deterministic services."""

import unittest
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

from preprocessing.session import new_state
from test_contracts import QUESTION, RESULT
from ui.prediction_state import SPEC, chat_scenario, new_scenario
from ui.race_control import begin, collect, respond, retry_request
from ui.session import CHAT, PREDICTION, queue_action


def session():
    return {"id": "fixture", "view": CHAT, "busy": False, "pending": None, "pipeline": new_state(),
            "models": {"model_a": "model-a", "model_b": "model-b"}, "few_shot": True,
            "turns": [], "prediction": new_scenario(), "prediction_model": "model-a"}


def answer(ok=True):
    return {"ok": ok, "text": "Provider response" if ok else "Private error", "model": "fixture"}


class RaceControlTests(unittest.TestCase):
    def setUp(self):
        self.state = session()
        self.retrieve = self.enterContext(patch("pipeline.run_template", return_value=RESULT))
        self.generate = self.enterContext(patch("pipeline.answer", return_value=answer()))
        self.enterContext(patch("ui.session.log_chat"))
        self.enterContext(patch("ui.prediction_state.append_event"))

    def finish(self):
        deadline = monotonic() + 5
        while not collect(self.state):
            self.assertLess(monotonic(), deadline, "Worker did not complete")
            sleep(.002)
        return self.state["loading"]

    def send(self, action, job, **kwargs):
        return respond(self.state, job, {"action": action, "segment": job.segment, **kwargs})

    def test_slow_provider_updates_live_stage_and_rejects_duplicate_submission(self):
        entered, release = Event(), Event()

        def slow(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test gate was not released")
            return answer()

        self.generate.side_effect = slow
        begin(self.state, "chat", QUESTION)
        try:
            self.assertTrue(entered.wait(3))
            self.assertFalse(collect(self.state))
            active = self.state["loading"]
            self.assertEqual(active.state, "work")
            self.assertEqual(active.stages["Generate"], "active")
            self.assertIn("language models", active.radio)
            self.assertFalse(self.state["turns"])
            begin(self.state, "chat", "And in 2020?")
            queue_action(self.state, "chat", "And in 2020?")
            self.assertIs(self.state["loading"], active)
            self.assertIsNone(self.state["pending"])
            self.assertFalse(collect(session()))
        finally:
            release.set()
        complete = self.finish()
        self.assertEqual(complete.state, "ready")
        self.assertTrue(all(status == "done" for status in complete.stages.values()))
        self.assertEqual(self.state["turns"][0]["loading"]["duration"], complete.elapsed)
        self.assertEqual(self.generate.call_count, 2)
        self.retrieve.assert_called_once()

    def test_clarification_resumes_only_active_time_with_a_new_segment(self):
        begin(self.state, "chat", "How many podiums did Schumacher get in 2001?")
        hold = self.finish()
        self.assertEqual(hold.state, "clarify")
        self.assertIn("Schumacher", hold.message)
        self.assertTrue(hold.options)
        self.assertEqual(hold.stages["Retrieve"], "skipped")
        self.generate.assert_not_called()
        self.assertEqual(hold.time_at(monotonic() + 30), hold.elapsed)
        self.assertTrue(self.send("continue", hold, text=next(x for x in hold.options if x.startswith("Michael"))))
        resumed = self.state["loading"]
        self.assertTrue(resumed.resumed)
        self.assertEqual(resumed.id, hold.id)
        self.assertNotEqual(resumed.segment, hold.segment)
        self.assertEqual(resumed.elapsed, hold.elapsed)
        self.assertFalse(self.send("dismiss", hold))
        self.assertEqual(self.finish().state, "ready")
        self.assertEqual(self.retrieve.call_args.args[1]["driver_id"], 30)

    def test_dismissed_clarification_can_be_answered_from_chat(self):
        begin(self.state, "chat", "How many podiums did Leclerc get?")
        hold = self.finish()
        self.assertTrue(self.send("dismiss", hold))
        self.assertIsNotNone(self.state["pipeline"]["pending_clarification"])
        begin(self.state, "chat", "2022")
        complete = self.finish()
        self.assertEqual(complete.id, hold.id)
        self.assertEqual(complete.state, "ready")
        self.assertEqual(self.retrieve.call_args.args[1]["year_from"], 2022)

    def test_partial_retry_uses_same_grounding_and_only_the_failed_model(self):
        self.generate.side_effect = [answer(), answer(False), answer()]
        begin(self.state, "chat", QUESTION)
        red = self.finish()
        first = self.state["turns"][0]
        self.assertEqual(red.state, "error")
        self.assertEqual(first["loading"]["outcome"], "partial")
        self.assertEqual(first["result"]["answers"]["model_a"]["text"], "Provider response")
        self.assertIsNotNone(red.deadline)
        self.assertTrue(self.send("dismiss", red))
        retry_request(self.state)
        ready = self.finish()
        self.assertEqual(ready.state, "ready")
        self.assertNotEqual(ready.id, red.id)
        self.assertEqual(ready.previous_attempts, (red.elapsed,))
        self.retrieve.assert_called_once()
        self.assertEqual(self.generate.call_count, 3)
        failed_call, retried_call = self.generate.call_args_list[1:]
        self.assertEqual(failed_call.args, retried_call.args)
        self.assertEqual(failed_call.kwargs, retried_call.kwargs)
        self.assertEqual(len(self.state["turns"]), 1)
        self.assertEqual(self.state["turns"][0]["id"], first["id"])

    def test_refusal_and_retrieval_failure_have_distinct_terminal_states(self):
        begin(self.state, "chat", "Who won the FIFA World Cup?")
        refused = self.finish()
        self.assertEqual(refused.state, "refusal")
        self.assertIsNone(self.state["turns"][-1]["result"]["trace"])
        self.assertEqual(refused.stages["Retrieve"], "skipped")
        self.retrieve.assert_not_called()

        self.retrieve.side_effect = OSError("private connection information")
        begin(self.state, "chat", QUESTION)
        red = self.finish()
        self.assertEqual(red.stages["Retrieve"], "failed")
        self.assertEqual(red.state, "error")
        self.assertNotIn("private", red.message)
        self.generate.assert_not_called()

    def test_prediction_handoff_and_invalid_inputs_do_not_score(self):
        with patch("ui.prediction_state.predict") as score, \
                patch("ui.prediction_state.training_defaults", return_value=dict.fromkeys(SPEC, 0)):
            begin(self.state, "prediction")
            self.assertFalse(self.state["busy"])
            self.assertIsNone(self.state["loading"])
            self.assertTrue(self.state["prediction"]["errors"])
            begin(self.state, "chat", "Predict Norris at the 2024 Miami Grand Prix from grid P5")
            job = self.finish()
        self.assertEqual(job.state, "refusal")
        self.assertEqual(job.title, "Prediction inputs ready")
        self.assertEqual(self.state["view"], PREDICTION)
        self.assertEqual(self.state["prediction"]["inputs"]["grid"], 5)
        score.assert_not_called()

    def test_prediction_retry_reuses_score_and_valid_shap(self):
        self.state["prediction"] = chat_scenario("Prediction", {"grid": 5}, {})
        result = {"errors": [], "proba": .75, "label": "Podium", "threshold": .5}
        failed, success = ({"ok": ok, "evidence_valid": True, "text": "Explanation"} for ok in (False, True))
        with patch("ui.prediction_state.predict", return_value=result) as score, \
                patch("ui.prediction_state._local_explanation", return_value=({}, b"chart")) as shap, \
                patch("ui.prediction_state.explain_prediction", side_effect=[failed, success]) as explain:
            begin(self.state, "prediction")
            red = self.finish()
            self.assertEqual(red.state, "error")
            self.assertEqual(red.stages["Explain"], "failed")
            self.assertEqual(self.state["prediction"]["result"]["prediction"], result)
            self.assertIsNotNone(red.deadline)
            self.assertTrue(self.send("dismiss", red))
            retry_request(self.state)
            ready = self.finish()
            self.assertEqual(ready.state, "ready")
        score.assert_called_once()
        shap.assert_called_once()
        self.assertEqual(explain.call_count, 2)
