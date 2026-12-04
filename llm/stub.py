"""STUB of Person 3's answer() (agreed signature, no LLM call).

Used by pipeline.py while USE_STUBS_LLM=1. Replace with llm/client.py.
Turns the retrieved rows into a plain sentence, like the real fallback will.
"""


def answer(question: str, intent: str, slots: dict, result: dict, model_id: str,
           few_shot: bool = False, *, prepared_context=...) -> dict:
    rows = result.get("rows") or []
    parts = ["; ".join(f"{k}: {v}" for k, v in row.items()) for row in rows[:5]]
    text = "From the knowledge graph: " + " | ".join(parts) if parts else "No rows."
    return {"text": f"[stub {model_id}] {text}", "ok": True, "model": model_id,
            "latency_s": None, "in_tokens": None, "out_tokens": None,
            "llm_called": False, "token_usage_available": False}
