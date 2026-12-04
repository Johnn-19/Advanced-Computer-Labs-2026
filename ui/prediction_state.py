"""Assemble and score the exact numeric feature row from the prediction form."""

import logging
from io import BytesIO
from math import isclose, isfinite
from threading import Lock
from uuid import uuid4

import matplotlib

from llm.explanation import explain_prediction, parse_date
from prediction.explain import explain_context
from prediction.features import build_features
from prediction.form_spec import FORM_SPEC, build_manual_features
from prediction.model import load_model, predict, training_defaults, validation_errors
from retrieval.graph import actual_finish
from ui.turn_logging import answer_metadata, append_event

matplotlib.use("Agg")

log = logging.getLogger(__name__)
_plot_lock = Lock()
SPEC = {field["feature"]: field for field in FORM_SPEC}
DERIVED = tuple(key for key, field in SPEC.items() if field["derived"] or key == "grid_pos")
INPUT_FIELDS = (SPEC.keys() - set(DERIVED)) | {"grid", "has_quali"}
OVERRIDE_FIELDS = set(DERIVED) - {"has_quali"}
QUALIFYING = ("quali_pos", "quali_gap_pct", "grid_minus_quali")
CONTEXT_IDS = ("race_id", "driver_id", "constructor_id")


def new_scenario():
    return {"revision": uuid4().hex, "question": None, "prefill": {}, "ids": {},
            "inputs": {}, "source": {}, "overrides": {}, "allow_defaults": False,
            "context": None, "errors": [], "notice": None, "result": None}


def chat_scenario(question, prefill, debug):
    scenario = new_scenario()
    scenario.update(question=question, prefill=dict(prefill), allow_defaults=True,
                    ids={key: prefill[key] for key in CONTEXT_IDS if key in prefill})
    try:
        defaults = training_defaults()
        scenario["inputs"] = {key: defaults[key] for key in SPEC if key not in DERIVED}
        scenario["inputs"]["grid"] = 0 if defaults["pit_lane_start"] else defaults["grid_pos"]
        scenario["inputs"]["has_quali"] = defaults["has_quali"]
        scenario["source"] = dict.fromkeys(scenario["inputs"], "default")
    except Exception as exc:
        log.warning("Could not load training defaults (%s).", type(exc).__name__)
        scenario["notice"] = "Training defaults are unavailable. You can enter the values manually."
    for key in ("grid", "quali_pos"):
        if key in prefill:
            scenario["inputs"][key] = prefill[key]
            if key in debug.get("filled_from_cache", []):
                scenario["source"][key] = "cache"
            elif key in debug.get("clarified_slots", []):
                scenario["source"][key] = "clarified"
            else:
                scenario["source"][key] = "chat"
    if "quali_pos" in prefill:
        scenario["inputs"]["has_quali"] = 1
        scenario["source"]["has_quali"] = "computed"
    return scenario


def invalidate(scenario):
    scenario.update(result=None, errors=[], notice=None, loading=None)


def _historical_features(ids):
    overrides = {"constructor_id": ids["constructor_id"]} if ids.get("constructor_id") is not None else None
    return build_features(ids["race_id"], ids["driver_id"], overrides=overrides)


def load_history(scenario):
    invalidate(scenario)
    try:
        history = _historical_features(scenario["ids"])
    except Exception as exc:
        log.warning("Could not build historical features (%s).", type(exc).__name__)
        scenario["notice"] = "Historical inputs are unavailable for this driver and race."
        return
    row, sources = history["row"], history["source"]
    if history["context"].get("constructor_id") is None or sources["grid_pos"] == "default":
        scenario["notice"] = "The archive has no race entry with a known grid for this driver."
        return
    inputs = {key: row[key] for key in SPEC if key not in DERIVED}
    inputs.update(grid=0 if row["pit_lane_start"] else row["grid_pos"], has_quali=row["has_quali"])
    source = {key: sources[key] for key in inputs if key != "grid"}
    source["grid"] = sources["grid_pos"]
    # If a chat message supplied a value, or the user already edited it, keep that value.
    for key, value in scenario["inputs"].items():
        if scenario["source"].get(key) in {"chat", "cache", "clarified", "user"}:
            inputs[key], source[key] = value, scenario["source"][key]
    if source.get("quali_pos") in {"chat", "cache", "clarified"} and source.get("has_quali") != "user":
        inputs["has_quali"], source["has_quali"] = 1, "computed"
    scenario.update(inputs=inputs, source=source, allow_defaults=True,
                    context=history["context"], revision=uuid4().hex)


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if isfinite(value) else None


def _derive(scenario, defaults):
    inputs = scenario["inputs"]
    has_quali = _number(inputs.get("has_quali"))
    parents = {**inputs, "quali_pos": inputs.get("quali_pos") if has_quali == 1 else None}
    computed = build_manual_features(parents)
    # A default qualifying position is an imputer value. It carries no availability.
    computed["has_quali"] = inputs.get("has_quali")
    if has_quali == 0 and scenario["allow_defaults"]:
        computed["grid_minus_quali"] = defaults.get("grid_minus_quali")
    return computed


def assemble_row(scenario, defaults):
    inputs, overrides = scenario["inputs"], scenario["overrides"]
    has_quali = _number(inputs.get("has_quali"))
    computed = _derive(scenario, defaults)
    row = {key: computed.get(key) if key in DERIVED else inputs.get(key) for key in SPEC}
    source = {key: "computed" if key in DERIVED else scenario["source"].get(key) for key in SPEC}
    source["has_quali"] = scenario["source"].get("has_quali")

    errors = []
    unexpected = (inputs.keys() - INPUT_FIELDS) | (overrides.keys() - OVERRIDE_FIELDS)
    if unexpected:
        errors.append("Unexpected fields: " + ", ".join(sorted(unexpected)))
    if has_quali == 0:
        for key in QUALIFYING:
            supplied = overrides.get(key) if key in DERIVED else inputs.get(key)
            if supplied is not None and _number(supplied) != defaults.get(key):
                errors.append(f'{SPEC[key]["label"]} requires qualifying data. Clear it or select Yes.')
            row[key] = defaults.get(key) if scenario["allow_defaults"] else None
            source[key] = "default" if row[key] is not None else None
        if not scenario["allow_defaults"]:
            errors.append("Enable training defaults for unavailable qualifying inputs or provide qualifying data.")
    for key, value in overrides.items():
        if key not in OVERRIDE_FIELDS or value is None:
            continue
        expected, numeric = _number(row.get(key)), _number(value)
        if expected is None or numeric is None or not isclose(numeric, expected, rel_tol=0, abs_tol=1e-6):
            errors.append(f'{SPEC[key]["label"]} override must agree with the grid, field and qualifying inputs.')
        row[key], source[key] = value, "user"

    raw, field = _number(inputs.get("grid")), _number(inputs.get("field_size"))
    max_grid = SPEC["grid_pos"]["max"]
    if raw is None or not raw.is_integer() or not 0 <= raw <= max_grid:
        errors.append(f"Raw starting grid is required. Enter 0 for pit lane or a whole position from 1 to {max_grid:g}.")
    elif field is not None and raw > field:
        errors.append("Raw starting grid cannot exceed the field size.")
    # Validate before converting to floats. Never let invalid overrides or NaN reach the model.
    errors.extend(validation_errors(row))
    return row, source, errors


def _verified_context(scenario):
    if not all(scenario["ids"].get(key) is not None for key in ("race_id", "driver_id")):
        return None
    try:
        context = scenario["context"] or _historical_features(scenario["ids"])["context"]
        parse_date(context["race_date"])
        return context
    except Exception as exc:
        log.warning("Could not verify historical context (%s).", type(exc).__name__)
        return None


def _local_explanation(row, context):
    from matplotlib import pyplot as plt

    with _plot_lock:
        existing = set(plt.get_fignums())
        try:
            evidence = explain_context(row, context=context)
            figure = evidence.pop("figure")
            with BytesIO() as image:
                figure.savefig(image, format="png", dpi=140, bbox_inches="tight", facecolor="white")
                return evidence, image.getvalue()
        finally:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)


def prepare_prediction(scenario):
    defaults = training_defaults() if scenario["allow_defaults"] or scenario["inputs"].get("has_quali") == 0 else {}
    return assemble_row(scenario, defaults)


def _ignore_progress(stage, status):
    pass


def _score(scenario, model_id, few_shot, event, progress, prepared):
    progress("Inputs", "active")
    if isinstance(prepared, Exception):
        raise prepared
    row, source, errors = prepared if prepared is not None else prepare_prediction(scenario)
    event.update(row=row, provenance=source, errors=errors)
    if errors:
        scenario["errors"] = errors
        return

    row = {feature: float(row[feature]) for feature in load_model()["features"]}
    event["row"] = row
    progress("Inputs", "done")
    progress("Predict", "active")
    prediction = predict(row)
    event["prediction"] = prediction
    if prediction["errors"]:
        scenario["errors"] = prediction["errors"]
        event["errors"] = prediction["errors"]
        return
    progress("Predict", "done")

    progress("SHAP", "active")
    context = _verified_context(scenario)
    scenario["context"] = context
    result = {"prediction": prediction, "row": row, "source": source, "context": context,
              "model_id": model_id, "few_shot": few_shot, "evidence": None, "image": None, "explanation": None,
              "actual": None, "stages": {}}
    scenario["result"] = result
    _finish_score(scenario, result, few_shot, event, progress, shap=True, explain=True, finish=True)


def _finish_score(scenario, result, few_shot, event, progress, *, shap, explain, finish):
    row, context = result["row"], result["context"]
    failures = result["stages"]
    event.update(context=context, stages=failures)
    if shap:
        progress("SHAP", "active")
        failures.pop("shap", None)
        result["explanation"] = None
        try:
            result["evidence"], result["image"] = _local_explanation(row, context)
        except Exception as exc:
            log.warning("SHAP generation failed (%s).", type(exc).__name__)
            failures["shap"] = type(exc).__name__
        progress("SHAP", "failed" if "shap" in failures else "done")
    if result["evidence"] is not None:
        event["evidence"] = result["evidence"]
        if explain:
            progress("Explain", "active")
            failures.pop("explanation", None)
            try:
                result["explanation"] = explain_prediction(
                    row, result["prediction"], result["evidence"], result["model_id"], few_shot=few_shot,
                    race_date=context["race_date"] if context else None)
            except Exception as exc:
                log.warning("Prediction explanation failed (%s).", type(exc).__name__)
                failures["explanation"] = type(exc).__name__
            explanation = result["explanation"]
            if explanation is not None and not explanation["evidence_valid"]:
                result.update(evidence=None, image=None)
                failures["shap"] = "invalid_prediction_evidence"
                progress("SHAP", "failed")
            failed = not explanation or not explanation.get("ok") or not explanation["evidence_valid"]
            progress("Explain", "failed" if failed else "done")
        event["explanation"] = answer_metadata(result["explanation"], result["model_id"])
    else:
        event["skipped_stages"]["explanation"] = "shap_unavailable"
        progress("Explain", "skipped")
    # Actual finish is queried only after the score and explanation have been assembled.
    progress("Finalize", "active")
    ids = scenario["ids"]
    if ids.get("race_id") is not None and ids.get("driver_id") is not None:
        if finish:
            failures.pop("actual_finish", None)
            try:
                result["actual"] = actual_finish(ids["race_id"], ids["driver_id"])
            except Exception as exc:
                log.warning("Historical finish lookup failed (%s).", type(exc).__name__)
                failures["actual_finish"] = type(exc).__name__
    else:
        event["skipped_stages"]["actual_finish"] = "no_driver_and_race"
    event.update(actual_finish=result["actual"], kind="scored")
    scenario["result"] = result
    progress("Finalize", "failed" if "actual_finish" in failures else "done")


def submit_prediction(state, *, progress=_ignore_progress, prepared=None, retry=False):
    scenario = state["prediction"]
    previous = scenario["result"] if retry else None
    if previous is None:
        invalidate(scenario)
    model_id, few_shot = state["prediction_model"], state["few_shot"]
    if previous is not None:
        model_id, few_shot = previous["model_id"], previous.get("few_shot", few_shot)
    event = {"event": "prediction", "session_id": state["id"], "turn_id": uuid4().hex,
             "kind": "invalid", "model": model_id, "prompt_strategy": "few_shot" if few_shot else "zero_shot",
             "inputs": dict(scenario["inputs"]), "overrides": dict(scenario["overrides"]),
             "ids": dict(scenario["ids"]), "prefill": scenario["prefill"], "question": scenario["question"],
             "allow_qualifying_defaults": scenario["allow_defaults"], "row": None, "provenance": None,
             "context": None, "prediction": None, "explanation": None,
             "skipped_stages": {}, "errors": []}
    try:
        if previous is None:
            _score(scenario, model_id, few_shot, event, progress, prepared)
        else:
            failures = previous["stages"]
            shap = "shap" in failures
            explain = shap or not (previous["explanation"] or {}).get("ok")
            event.update(row=previous["row"], provenance=previous["source"], prediction=previous["prediction"])
            _finish_score(scenario, previous, few_shot, event, progress,
                          shap=shap, explain=explain, finish="actual_finish" in failures)
    except Exception as exc:
        log.warning("Prediction failed (%s).", type(exc).__name__)
        scenario["errors"] = ["The saved model could not return a prediction. Please try again."]
        event.update(kind="error", errors=scenario["errors"], error=type(exc).__name__)
    finally:
        if event["kind"] != "scored":
            reason = "validation" if event["kind"] == "invalid" and event["prediction"] is None else "score_unavailable"
            event["skipped_stages"].update(dict.fromkeys(("shap", "explanation", "actual_finish"), reason))
            if event["prediction"] is None:
                event["skipped_stages"]["score"] = reason
        append_event(event)
