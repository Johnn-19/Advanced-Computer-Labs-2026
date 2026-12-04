"""Structured local JSONL events and serialization for graph values."""

import json
import logging
import math
import os
import re
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from threading import Lock

from llm.client import MODELS

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "pitwall_turns.jsonl"
log = logging.getLogger(__name__)
_write_lock = Lock()
_sensitive = re.compile(r"(?:^|[_-])(?:api[_-]key|password|token|secret)$|^authorization$", re.IGNORECASE)
_connection_text = re.compile(
    r"""\b(?:authorization\s*:\s*(?:bearer|basic)\s+|(?:neo4j|bolt)(?:\+s(?:sc)?)?://)[^\s"'<>]+""",
    re.IGNORECASE,
)


def json_value(value):
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if hasattr(value, "srid"):
        return {"srid": value.srid, "coordinates": list(value)}
    if hasattr(value, "iso_format"):
        return value.iso_format()  # Neo4j temporal values retain nanosecond precision.
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, (timedelta, Decimal)):
        return str(value)
    if isinstance(value, bytes):
        return {"hex": value.hex()}
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    return str(value)


def _redact(value, secrets):
    if isinstance(value, dict):
        return {_redact(key, secrets): "[redacted]" if _sensitive.search(key) else _redact(item, secrets)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, secrets) for item in value]
    if isinstance(value, str):
        value = _connection_text.sub("[redacted]", value)
        for secret in secrets:
            value = value.replace(secret, "[redacted]")
    return value


def append_event(event, path=None):
    """Append once within this process. Keep write failures in server diagnostics."""
    path = LOG_PATH if path is None else path
    try:
        secrets = sorted({value for key, value in os.environ.items()
                          if value and (_sensitive.search(key) or key == "NEO4J_URI")},
                         key=len, reverse=True)
        payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **json_value(event)}
        line = json.dumps(_redact(payload, secrets), ensure_ascii=False, allow_nan=False)
        with _write_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
    except (OSError, TypeError, ValueError) as exc:
        log.error("Could not write Pitwall event (%s).", type(exc).__name__)


def answer_metadata(answer, requested_model):
    if answer is None:
        return None
    return {"prompt": None, "actual_model": None, "latency_s": None, "in_tokens": None,
            "out_tokens": None, "total_tokens": None, "llm_called": None, "token_usage_available": False,
            **answer, "requested_model": requested_model,
            "requested_provider_id": MODELS.get(requested_model, (None, requested_model))[1]}


def log_chat(session_id, turn):
    result = turn["result"]
    trace = result.get("trace") or {}
    retrieval = trace.get("result")
    debug = result.get("debug") or {}
    answers = result.get("answers") or {}
    retrieval_skipped = debug.get("retrieval_skipped", retrieval is None)
    llm_skipped = all(answer.get("llm_called") is False for answer in answers.values())
    skipped_stages = {}
    if retrieval_skipped:
        skipped_stages["retrieval"] = "race_not_found" if trace and result["kind"] == "empty" else result["kind"]
    if llm_skipped:
        skipped_stages["llm"] = "no_provider_request" if answers else result["kind"]
    append_event({
        "event": "chat", "session_id": session_id, "turn_id": turn["id"],
        "question": turn["question"], "kind": result["kind"], "reply": result.get("reply"),
        "requested_models": turn["models"],
        "intent": trace.get("intent") or debug.get("resolved_intent") or
                  (debug.get("classifier") or {}).get("intent"),
        "slots": trace.get("slots", debug.get("resolved_slots")),
        "slot_labels": trace.get("slot_labels"), "cache": result.get("cache"),
        "cache_labels": result.get("cache_labels"),
        "changed_slots": result.get("changed_slots"), "debug": debug,
        "prefill": result.get("prefill"), "retrieval": retrieval,
        "retrieval_skipped": retrieval_skipped, "llm_skipped": llm_skipped,
        "skipped_stages": skipped_stages,
        "answers": {key: answer_metadata(answers.get(key), alias) for key, alias in turn["models"].items()},
        "display_answers": turn.get("display_answers"),
        "display_fallback": any(not answer["ok"] for answer in answers.values()),
        "prompt_strategy": "few_shot" if turn["few_shot"] else "zero_shot",
    })
