"""One entry point for intent classification: classify(text) -> {"intent", "score", "status"}.

Three methods share the same output format so eval/eval_intent.py can compare them:
    "rules"  - preprocessing/intent_rules.py   (keywords + paraphrase patterns + entity hints)
    "embed"  - preprocessing/intent_embed.py   (cosine similarity to masked example phrasings)
    "hybrid" - rules first when they are confident, embedding similarity otherwise

DEPLOYED is the method the app uses; it was chosen from the test-set results
(eval/results/intent_summary.md).
"""
from __future__ import annotations

from preprocessing.entities import find_entities
from preprocessing.intent_rules import classify_rules

DEPLOYED = "hybrid"
HYBRID_CONFIDENCE = 0.6     # rules' best score must be >= 60% of (best + second best)


def classify_embed(text: str, found: dict | None = None) -> dict:
    from preprocessing.intent_embed import classify_embed as _embed   # loads the model lazily
    return _embed(text, found)


def classify_hybrid(text: str, found: dict | None = None) -> dict:
    """Rules decide when they clearly can (incl. every out-of-scope decision); otherwise the
    embedding classifier decides; if it is unsure but the rules had an answer, use the rules."""
    found = found or find_entities(text)
    rules = classify_rules(text, found)
    if rules["intent"] == "out_of_scope" or (rules["status"] == "ok"
                                             and rules["score"] >= HYBRID_CONFIDENCE):
        return {**rules, "method": "rules"}
    embed = classify_embed(text, found)
    if embed["status"] == "ok":
        return {**embed, "method": "embed"}
    if rules["status"] == "ok":
        return {**rules, "method": "rules (embedding unsure)"}
    return {**embed, "method": "embed"}


METHODS = {"rules": classify_rules, "embed": classify_embed, "hybrid": classify_hybrid}


def classify(text: str, method: str = DEPLOYED, found: dict | None = None) -> dict:
    """Contract: {"intent": str | None, "score": float, "status": "ok" | "clarify", ...extras}."""
    found = found or find_entities(text)
    result = METHODS[method](text, found)
    result.setdefault("method", method)
    return result
