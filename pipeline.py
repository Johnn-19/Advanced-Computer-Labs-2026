"""handle_message(): the conversation controller (Person 1).

Every chat message goes through this one function; the Streamlit app (Person 3) only shows
the dict it returns. Order of decisions:

    0. pending clarification?  -> read the message as the answer ("Michael", "2021", ...)
    1. unsupported topic / year (tyres, sprints, 2025...)  -> refusal, cache untouched
    2. follow-up ("And in 2020?")  -> keep the cached intent;  else classify the intent
       (out_of_scope -> refusal;  unsure -> ask to rephrase)
    3. extract entities, merge with the cache (only named slots change)
    4. ambiguous name  -> "Which Schumacher do you mean?"   (never guess)
       missing entity  -> "Which season do you mean?"
       race not in the graph -> "no data" (no LLM call)
    5. podium_prediction -> hand the entities to the prediction view (prefill)
    6. run_template()  (Person 2) -> no rows -> "The knowledge graph has no data..." (no LLM)
    7. answer() for the two selected models (Person 3) -> result for the UI

Stubs: set USE_STUBS_RETRIEVAL=0 / USE_STUBS_LLM=0 in .env when the real parts are merged.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

from llm.prompts import retrieval_context
from preprocessing.classifier import classify
from preprocessing.entities import INTENTS, extract, find_entities, missing_for, slot_labels
from preprocessing.intent_rules import topic_signal
from preprocessing.session import (ambiguous_question, changed_slots, followup_intent, is_followup,
                                   merge_for_turn, missing_question, new_cache, new_state,
                                   resolve_clarification, update_cache)

load_dotenv()

if os.getenv("USE_STUBS_RETRIEVAL", "0") == "1":
    from retrieval.stub import run_template
else:
    from retrieval.graph import run_template

if os.getenv("USE_STUBS_LLM", "0") == "1":
    from llm.stub import answer
else:
    from llm.client import answer

EMPTY_REPLY = "The knowledge graph has no data for that question"
API_ERROR = "API connection error"
DEFAULT_MODEL_A = os.getenv("MODEL_A") or "nemotron-30b"
DEFAULT_MODEL_B = os.getenv("MODEL_B") or "gemini-3.5-flash-lite"

INTENT_HELP = ("driver season stats, a driver's record at a circuit, team performance and "
               "reliability, head-to-head comparisons, race results, qualifying and grid, pit stops, "
               "season history, circuit facts, front-row podium conversion, and podium predictions")


def _result(kind: str, state: dict, old_cache: dict, reply: str | None = None, **extra) -> dict:
    """Build the one dict the UI receives (contract in contracts/samples)."""
    cache = state["cache"]
    out = {"kind": kind, "reply": reply, "answers": None, "trace": None,
           "cache": dict(cache), "cache_labels": slot_labels(cache),
           "changed_slots": changed_slots(old_cache, cache), "prefill": None, "debug": {}}
    out.update(extra)
    return out


def refusal_text(reason: str) -> str:
    if reason == "not about Formula 1":
        return ("Sorry, I can only answer questions about Formula 1: my knowledge graph holds "
                "Grand Prix results, qualifying and pit stops from 1950 to 2024.")
    return ("Sorry, I don't have that knowledge. My knowledge graph covers Formula 1 Grand Prix "
            f"results, qualifying and pit stops from 1950 to 2024, but not {reason}.")


def _fallback_answer(result: dict, model_id: str) -> dict:
    """Used only if answer() itself raises: plain reading of the rows, flagged as failed."""
    rows = result.get("rows") or []
    text = " | ".join("; ".join(f"{k}: {v}" for k, v in r.items()) for r in rows[:5])
    return {"text": text, "ok": False, "error": API_ERROR, "model": model_id,
            "latency_s": None, "in_tokens": None, "out_tokens": None}


def _normalise_answer(ans, result: dict, model_id: str) -> dict:
    """Make every answer fit the contract, whatever answer() returned.

    Guarantees the brief's rule: a failed call is reported only as "API connection error",
    and the column still shows the facts read directly from the retrieved rows.
    """
    if not isinstance(ans, dict):
        return _fallback_answer(result, model_id)
    ans = {"latency_s": None, "in_tokens": None, "out_tokens": None, **ans}
    ans.setdefault("model", model_id)                 # each column is labelled with the model id
    ans["ok"] = bool(ans.get("ok")) and bool(ans.get("text"))
    if not ans["ok"]:
        ans["error"] = API_ERROR
        if not ans.get("text"):
            ans["text"] = _fallback_answer(result, model_id)["text"]
    return ans


def _ignore_progress(stage, status):
    pass


def _run(intent: str, slots: dict, question: str, state: dict, old_cache: dict, debug: dict,
         progress=_ignore_progress) -> dict:
    """Steps 5-7: prediction hand-off, or template + two LLM answers."""
    labels = slot_labels(slots)
    if intent == "podium_prediction":
        prefill = {k: slots.get(k) for k in ("driver_id", "race_id", "constructor_id", "grid", "quali_pos")
                   if slots.get(k) is not None}
        state["prefill"] = prefill
        reply = "Opening the prediction view for " + ", ".join(labels.values()) + "."
        return _result("prediction", state, old_cache, reply, prefill=prefill, debug=debug,
                       trace={"intent": intent, "slots": slots, "slot_labels": labels, "result": None,
                              **debug})

    progress("Retrieve", "active")
    try:
        result = run_template(intent, slots)
    except Exception as exc:                       # Neo4j paused / unreachable
        debug["error"] = type(exc).__name__
        debug["retrieval_skipped"] = False
        return _result("error", state, old_cache,
                       "The knowledge graph could not be reached right now. Please try again.",
                       debug=debug)
    if not isinstance(result, dict):               # contract broken: never pass junk to the LLM
        debug["error"] = f"run_template returned {type(result).__name__}, expected dict"
        debug["retrieval_skipped"] = False
        return _result("error", state, old_cache,
                       "The knowledge graph could not be reached right now. Please try again.",
                       debug=debug)
    progress("Retrieve", "done")
    progress("Analyze", "active")
    trace = {"intent": intent, "slots": slots, "slot_labels": labels, "result": result,
             "generation_question": question, **debug}
    if result.get("empty") or not result.get("rows"):
        progress("Analyze", "done")
        return _result("empty", state, old_cache, EMPTY_REPLY, trace=trace, debug=debug)
    try:
        trace["answer_context"] = retrieval_context(question, intent, slots, result)
    except (TypeError, ValueError, AttributeError):
        trace["answer_context"] = None
    progress("Analyze", "done" if trace["answer_context"] is not None else "failed")

    models = {"model_a": state.get("model_a") or DEFAULT_MODEL_A}
    model_b = state.get("model_b", DEFAULT_MODEL_B)
    if model_b is not None:
        models["model_b"] = model_b or DEFAULT_MODEL_B
    answers = _generate(trace, models, bool(state.get("few_shot", False)), progress)
    return _result("answer", state, old_cache, None, answers=answers, trace=trace, debug=debug)


def _generate(trace, models, few_shot, progress, existing=None):
    """Generate only the requested answers using the original question and evidence."""
    result = trace["result"]
    if trace["answer_context"] is not None:
        progress("Generate", "active")
    responses = {}
    for key, model_id in models.items():
        try:
            responses[key] = answer(trace["generation_question"], trace["intent"], trace["slots"],
                                    result, model_id, few_shot=few_shot, prepared_context=trace["answer_context"])
        except Exception:                          # answer() should not raise, but never crash
            responses[key] = None
    generated = all(isinstance(value, dict) and value.get("ok") and value.get("text")
                    for value in responses.values())
    progress("Generate", ("done" if generated else "failed") if trace["answer_context"] is not None else "skipped")
    progress("Validate", "active")
    answers = dict(existing or {})
    for key, model_id in models.items():
        try:
            answers[key] = _normalise_answer(responses[key], result, model_id)
        except Exception:
            answers[key] = _fallback_answer(result, model_id)
    progress("Validate", "done")
    return answers


def retry_answers(result, models, few_shot, progress=_ignore_progress):
    """Reuse the original trace and keep already successful provider responses."""
    failed = {key: models[key] for key, item in result["answers"].items() if not item["ok"]}
    answers = _generate(result["trace"], failed, few_shot, progress, existing=result["answers"])
    return {**result, "answers": answers}


def handle_message(text: str, state: dict, *, progress=_ignore_progress) -> dict:
    """Process one user message. `state` is updated in place (cache, pending clarification).

    Set state["model_b"] to None to request only Model A.

    Returns {"kind": answer | clarify | refusal | empty | prediction | error,
             "reply", "answers", "trace", "cache", "cache_labels", "changed_slots", "prefill", "debug"}
    """
    progress("Understand", "active")
    for key, value in new_state().items():
        state.setdefault(key, value)
    if state["cache"] is None:
        state["cache"] = new_cache()
    old_cache = dict(state["cache"])
    text = (text or "").strip()
    found = find_entities(text)
    debug = {"message": text, "masked": found["masked"]}

    # ---- 0. answer to a clarifying question? -------------------------------------------
    pending = state.get("pending_clarification")
    if pending and topic_signal(text, found):
        debug["clarification"] = "abandon"
        state["pending_clarification"] = None   # "what about tyres?" is not an answer: refuse below
        pending = None
    if pending:
        outcome = resolve_clarification(text, pending)
        debug["clarification"] = outcome["status"]
        if outcome["status"] == "abandon":
            state["pending_clarification"] = None            # handle as a normal message below
        else:
            intent, slots = pending["intent"], outcome["slots"]
            debug.update(pending.get("slot_provenance", {}))
            resolved = [key for key, value in slots.items()
                        if value is not None and pending["slots"].get(key) != value]
            debug["clarified_slots"] = list(dict.fromkeys([*debug.get("clarified_slots", []), *resolved]))
            debug["filled_from_cache"] = [key for key in debug.get("filled_from_cache", [])
                                          if key not in resolved]
            debug.update(resolved_intent=intent, resolved_slots=slots)
            state["cache"] = update_cache(state["cache"], {**slots, "intent": intent})
            if outcome["status"] == "ask_again":
                pending.update(slots=slots, missing=outcome["missing"], ambiguous=outcome["ambiguous"],
                               slot_provenance={key: debug[key] for key in
                                                ("filled_from_cache", "clarified_slots", "extracted_slots")
                                                if key in debug})
                reply = " ".join(filter(None, [ambiguous_question(outcome["ambiguous"]),
                                               missing_question(outcome["missing"], slots)]))
                return _result("clarify", state, old_cache, reply or "Sorry, which one do you mean?",
                               debug=debug)
            state["pending_clarification"] = None
            question = f"{pending['question']} ({text})"
            state["last_question"] = pending["question"]
            debug.update(followup=False, classifier={"intent": intent, "method": "clarification"})
            progress("Understand", "done")
            return _run(intent, slots, question, state, old_cache, debug, progress)

    # ---- 1. topics and years the graph does not hold ---------------------------------
    reason = topic_signal(text, found)
    if reason:
        debug["refusal_reason"] = reason
        debug["resolved_intent"] = "out_of_scope"
        return _result("refusal", state, old_cache, refusal_text(reason), debug=debug)

    # ---- 2. follow-up or new question --------------------------------------------------
    cache = state["cache"]
    followup = is_followup(found, cache)
    if followup:
        cls = {"intent": cache["intent"], "score": 1.0, "status": "ok", "method": "follow-up"}
    else:
        cls = classify(text, found=found)
    debug.update(followup=followup, classifier={k: cls.get(k) for k in
                                                ("intent", "score", "status", "method", "reason")})
    if cls["status"] != "ok" or cls["intent"] not in INTENTS:
        return _result("clarify", state, old_cache,
                       "Sorry, I'm not sure what you are asking. Could you rephrase it? "
                       f"I can answer questions about {INTENT_HELP}.", debug=debug)
    if cls["intent"] == "out_of_scope":
        debug["refusal_reason"] = cls.get("reason") or "out of scope"
        return _result("refusal", state, old_cache,
                       refusal_text(cls.get("reason") or "that topic"), debug=debug)

    # ---- 3. entities + cache -----------------------------------------------------------
    intent = cls["intent"]
    ex = extract(text, intent, found)
    if followup:
        intent = followup_intent(intent, ex["slots"])
        if intent != cls["intent"]:
            ex = extract(text, intent, found)
    slots, filled, notes = merge_for_turn(intent, ex["slots"], cache, followup, found, ex["ambiguous"])
    for slot in ex["ambiguous"]:
        slots[slot] = None                                    # never keep a guess
    debug.update(filled_from_cache=filled, notes=ex["notes"] + notes,
                 extracted_slots={key: value for key, value in ex["slots"].items() if value is not None},
                 resolved_intent=intent, resolved_slots=slots)
    state["cache"] = update_cache(cache, {**slots, "intent": intent})

    question = text
    if followup and state.get("last_question"):
        question = f"{text} (follow-up to: {state['last_question']})"
    else:
        state["last_question"] = text

    # ---- 4. ask instead of guessing ----------------------------------------------------
    missing = missing_for(intent, slots)
    missing = [m for m in missing if not (m in ("race", "race year") and "race_id" in ex["ambiguous"])
               and not (m == "driver" and "driver_id" in ex["ambiguous"])
               and not (m == "second driver" and "driver2_id" in ex["ambiguous"])]
    if ex["flags"]["race_not_found"] and not ex["ambiguous"]:
        trace = {"intent": intent, "slots": slots, "slot_labels": slot_labels(slots),
                 "result": None, **debug}
        return _result("empty", state, old_cache, EMPTY_REPLY, trace=trace, debug=debug)
    if ex["ambiguous"] or missing:
        state["pending_clarification"] = {"intent": intent, "slots": slots, "missing": missing,
                                          "ambiguous": ex["ambiguous"], "question": text,
                                          "slot_provenance": {"extracted_slots": debug["extracted_slots"],
                                                              "filled_from_cache": filled}}
        reply = " ".join(filter(None, [ambiguous_question(ex["ambiguous"]),
                                       missing_question(missing, slots)]))
        return _result("clarify", state, old_cache, reply, debug=debug)

    # ---- 5-7. prediction hand-off, or template + LLM answers ---------------------------
    progress("Understand", "done")
    return _run(intent, slots, question, state, old_cache, debug, progress)


if __name__ == "__main__":
    # Tiny console chat for manual testing:  python pipeline.py
    st = new_state()
    print("F1 assistant console (stubs: retrieval=%s, llm=%s). Empty line to quit."
          % (os.getenv("USE_STUBS_RETRIEVAL", "0"), os.getenv("USE_STUBS_LLM", "0")))
    while True:
        msg = input("> ").strip()
        if not msg:
            break
        res = handle_message(msg, st)
        print(f"[{res['kind']}]", res["reply"] or "")
        if res["answers"]:
            for k, a in res["answers"].items():
                print(f"  {k} ({a['model']}): {a['text']}")
        if res["trace"]:
            print("  intent:", res["trace"]["intent"], "| slots:", res["trace"]["slot_labels"])
        print("  cache:", res["cache_labels"], "| changed:", res["changed_slots"])
