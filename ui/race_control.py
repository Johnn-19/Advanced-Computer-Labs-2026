"""Session-local execution and Race Control state. Workers only use private input snapshots."""

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Thread
from time import monotonic
from uuid import uuid4

from pipeline import handle_message, retry_answers
from ui.prediction_state import prepare_prediction, submit_prediction
from ui.session import commit_chat, comparison_text, prepare_chat

log = logging.getLogger(__name__)

CHAT_STAGES = {
    "Understand": ("Understanding your question", "Checking exactly what you're asking for."),
    "Retrieve": ("Retrieving race intelligence", "Checking the knowledge graph for relevant race data."),
    "Analyze": ("Analyzing race data", "Data received. Preparing the evidence for your response."),
    "Generate": ("Preparing your answers", "Preparing prompts and running the selected language models."),
    "Validate": ("Final checks", "Stand by. Preparing the model comparison and retrieval trace."),
}
PREDICTION_STAGES = {
    "Inputs": ("Checking pre-race inputs", "Preparing the feature row for the saved model."),
    "Predict": ("Running the prediction", "Running the podium prediction now."),
    "SHAP": ("Checking feature contributions", "Preparing the local SHAP breakdown."),
    "Explain": ("Preparing the explanation", "Preparing the prediction evidence for the language model."),
    "Finalize": ("Final checks", "Stand by. Preparing the prediction results."),
}
STAGE_LABELS = {"pending": "Pending", "active": "Running", "done": "Complete", "hold": "Waiting",
                "failed": "Failed", "skipped": "Skipped"}
SUMMARY_LABELS = {"ready": "✓ Pit stop complete", "partial": "Partial result", "error": "Red flag",
                  "refusal": "Scope check complete", "empty": "No graph data",
                  "handoff": "Prediction inputs ready", "clarify": "Clarification requested"}


@dataclass
class PitStop:
    workflow: str
    started: float
    id: str = field(default_factory=lambda: uuid4().hex)
    segment: str = field(default_factory=lambda: uuid4().hex)
    state: str = "arrival"
    elapsed: float = 0
    previous_attempts: tuple = ()
    sequence: int = 0
    stages: dict = field(default_factory=dict)
    title: str = "Box, box."
    radio: str = "Copy. Request received. Box this lap."
    message: str = ""
    options: tuple = ()
    target: str | None = None
    retry: tuple | None = None
    retry_snapshot: dict | None = None
    recovery: tuple | None = None
    deadline: float | None = None
    resumed: bool = False
    events: Queue | None = field(default_factory=Queue)

    @property
    def running(self):
        return self.events is not None

    @property
    def stage_details(self):
        return CHAT_STAGES if self.workflow == "chat" else PREDICTION_STAGES

    def time_at(self, timestamp):
        return self.elapsed + max(0, timestamp - self.started) if self.running else self.elapsed

    def say(self, title, message):
        self.title, self.radio = title, message
        self.sequence += 1

    def data(self):
        return {"id": self.id, "segment": self.segment, "state": self.state, "running": self.running,
                "resumed": self.resumed, "sequence": self.sequence, "radio": self.radio, "message": self.message,
                "options": self.options, "target": self.target}


def _snapshot(state, workflow):
    keys = ("pipeline", "models", "few_shot") if workflow == "chat" else (
        "id", "prediction", "prediction_model", "few_shot")
    return {key: deepcopy(state[key]) for key in keys}


def _execute(events, kind, payload, snapshot, prepared):
    def progress(stage, status):
        events.put((monotonic(), stage, status))

    try:
        if kind == "chat":
            data = prepare_chat(snapshot, payload, handle_message, progress=progress)
        elif kind == "retry_chat":
            turn = payload
            turn["result"] = retry_answers(turn["result"], turn["models"], turn["few_shot"], progress)
            turn["display_answers"] = comparison_text(turn)
            data = (turn, None)
        else:
            submit_prediction(snapshot, progress=progress, prepared=prepared, retry=kind == "retry_prediction")
            data = snapshot["prediction"]
        events.put((monotonic(), None, (kind, snapshot, data)))
    except Exception as exc:
        log.warning("Race Control execution failed (%s).", type(exc).__name__)
        events.put((monotonic(), None, (kind, snapshot, None)))


def begin(state, kind, payload=None, *, retry_from=None):
    if state["busy"]:
        return
    started = monotonic()
    workflow = "chat" if kind in {"chat", "retry_chat"} else "prediction"
    if kind == "chat":
        payload = (payload or "").strip()
        if not payload:
            return
    snapshot = (deepcopy(retry_from.retry_snapshot) if retry_from and kind == "chat"
                and retry_from.retry_snapshot else _snapshot(state, workflow))
    prepared = None
    if workflow == "prediction" and not (kind == "retry_prediction" and snapshot["prediction"]["result"]):
        try:
            prepared = prepare_prediction(snapshot["prediction"])
        except Exception as exc:
            prepared = exc
        if isinstance(prepared, tuple) and prepared[2]:
            submit_prediction(snapshot, prepared=prepared)
            state.update(prediction=snapshot["prediction"], loading=None, retry_job=None)
            return

    hold = state.get("clarification_timing") if kind == "chat" and retry_from is None else None
    job = PitStop(workflow, started)
    job.recovery = (kind, payload)
    if kind == "chat":
        job.retry_snapshot = deepcopy(snapshot)
    job.stages = dict.fromkeys(job.stage_details, "pending")
    if hold:
        job.id, job.elapsed, job.previous_attempts = hold
        job.resumed = True
        job.say("Back on the radio.", "Copy. Checking the clarification.")
    if retry_from:
        job.previous_attempts = (*retry_from.previous_attempts, retry_from.elapsed)
        if kind == "retry_chat" or (kind == "retry_prediction" and snapshot["prediction"]["result"]):
            job.stages.update({name: status for name, status in retry_from.stages.items() if status == "done"})
        job.say("Back in the box.", "Copy. Retrying the interrupted operation.")
    state.update(loading=job, busy=True, retry_job=None)
    if workflow == "chat":
        state["clarification_timing"] = None
    worker = Thread(target=_execute, args=(job.events, kind, deepcopy(payload), snapshot, prepared), daemon=True)
    try:
        worker.start()
    except RuntimeError as exc:
        log.warning("Race Control could not start a worker (%s).", type(exc).__name__)
        job.events.put((monotonic(), None, (kind, snapshot, None)))


def _summary(job, outcome):
    return {"label": SUMMARY_LABELS[outcome], "outcome": outcome, "duration": job.elapsed,
            "previous_attempts": job.previous_attempts}


def _chat_outcome(state, job, kind, snapshot, turn, scenario):
    state["pipeline"] = snapshot["pipeline"]
    result = turn["result"]
    outcome = result["kind"]
    if outcome == "answer":
        successes = sum(answer["ok"] for answer in result["answers"].values())
        outcome = "ready" if successes == len(result["answers"]) else "partial" if successes else "error"
        if outcome != "ready":
            if result["trace"].get("answer_context") is not None:
                job.retry = ("retry_chat", turn)
            else:
                job.retry = ("chat", turn["question"])
        job.target = f".st-key-model-a-{turn['id']}, .st-key-model-b-{turn['id']}"
    elif outcome == "prediction":
        outcome = "handoff"
    elif outcome == "clarify":
        job.message = result["reply"]
        pending = state["pipeline"].get("pending_clarification") or {}
        job.options = tuple(dict.fromkeys(option["label"] for candidates in (pending.get("ambiguous") or {}).values()
                                         for option in candidates))
        state["clarification_timing"] = (job.id, job.elapsed, job.previous_attempts)
    elif outcome == "error":
        job.message = result["reply"]
        job.retry = ("chat", turn["question"])
    turn["loading"] = _summary(job, outcome)
    if scenario is not None:
        scenario["handoff_loading"] = turn["loading"]
    commit_chat(state, turn, scenario)
    return outcome


def _prediction_outcome(state, job, scenario):
    result = scenario["result"]
    outcome = "ready"
    if result is None:
        outcome = "error"
        job.message = "The saved model could not return a prediction. Please try again."
    elif result["stages"] or not (result["explanation"] or {}).get("ok"):
        outcome = "partial"
    if outcome != "ready":
        job.retry = ("retry_prediction", None)
    job.target = ".st-key-prediction-summary, .st-key-shap-panel, .st-key-llm-explanation"
    scenario["loading"] = _summary(job, outcome)
    state["prediction"] = scenario
    return outcome


def _finish(state, job, at, completion):
    kind, snapshot, data = completion
    if job.resumed and data and data[0]["result"].get("debug", {}).get("clarification") == "abandon":
        job.elapsed = 0
        job.previous_attempts = ()
    job.elapsed = job.time_at(at)
    job.events = None
    state["busy"] = False
    if data is None:
        outcome = "error"
        job.message = "The request could not be processed. Please try again."
        job.retry = job.recovery
    elif job.workflow == "chat":
        outcome = _chat_outcome(state, job, kind, snapshot, *data)
    else:
        outcome = _prediction_outcome(state, job, data)
    job.recovery = None
    state["retry_job"] = job if job.retry else None
    if not job.retry or job.retry[0] != "chat":
        job.retry_snapshot = None
    for stage, status in job.stages.items():
        if status == "pending":
            job.stages[stage] = "skipped"
        elif status == "active":
            job.stages[stage] = {"error": "failed", "partial": "failed", "clarify": "hold"}.get(outcome, "done")
    if outcome == "clarify":
        job.state = "clarify"
        job.say("Hold position.", "Hold position. We need more information.")
    elif outcome in {"partial", "error"}:
        job.state = "error"
        job.say(SUMMARY_LABELS[outcome], "Copy. Returning to the workspace.")
        job.deadline = monotonic() + 2
    elif outcome == "ready":
        job.state = "ready"
        job.say("Pit stop complete.", "All checks complete. Clear for release.")
        job.deadline = monotonic() + 4
    else:
        job.state = "refusal"
        title = SUMMARY_LABELS[outcome]
        job.say(title, f"Copy. {title}.")
        job.deadline = monotonic() + 2


def collect(state):
    """Apply worker events on the Streamlit thread. Return true when the workspace needs repainting."""
    job = state.get("loading")
    if not job:
        return False
    if job.deadline and monotonic() >= job.deadline:
        state["loading"] = None
        return True
    if not job.running:
        return False
    while True:
        try:
            at, stage, status = job.events.get_nowait()
        except Empty:
            return False
        if stage is None:
            _finish(state, job, at, status)
            return True
        job.stages[stage] = status
        if status == "active":
            job.state = "work"
            title, radio = job.stage_details[stage]
            job.say(title, radio)
        else:
            job.sequence += 1


def retry_request(state):
    if job := state.get("retry_job"):
        begin(state, *job.retry, retry_from=job)


def respond(state, job, event):
    if not event or event.get("segment") != job.segment or job is not state.get("loading") or job.running:
        return False
    action = event.get("action")
    if action == "continue" and job.state == "clarify" and (event.get("text") or "").strip():
        begin(state, "chat", event["text"])
    elif action == "dismiss" and job.state in {"clarify", "error", "ready", "refusal"}:
        state["loading"] = None
    else:
        return False
    return True
