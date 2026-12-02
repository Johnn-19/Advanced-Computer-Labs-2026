"""Embedding-similarity intent classifier (approach 2 of 2, the "neural" one).

How it decides:
    1. Each example phrasing in data/intent_examples.json is *masked*: every name is replaced
       by one fixed stand-in of its type (any driver -> "hamilton", team -> "ferrari",
       circuit -> "monza", race -> "italian grand prix", year -> "2020"), then embedded ONCE
       with a sentence-embedding model (all-MiniLM-L6-v2, 384-dim, small and fast on a CPU).
    2. A new message is masked the same way and embedded.
    3. Score of an intent = cosine similarity to its closest example (nearest neighbour).
    4. Two safety rules -> status "clarify" (ask the user to rephrase):
         - best score  < MIN_SCORE  (the message is not close to anything we know), or
         - best - second best < MARGIN  (two intents are almost equally close: guessing
           would often be wrong).
    5. out_of_scope is never decided by similarity alone: if the nearest intent is
       out_of_scope, a second signal from intent_rules.out_of_scope_signal() must agree,
       otherwise we ask the user to rephrase.

Why masking: without it "How many podiums did Leclerc get in 2022?" and "... Hamilton in 2019?"
look different to the model only because of the names; masking makes the *question shape*
drive the similarity, so 12 examples per intent are enough. Stand-in names beat <tags>
because the model was trained on natural sentences (leave-one-out accuracy on the examples:
no masking 31%, <tags> 67%, stand-ins 81%; eval/embed_design_experiment.py).

MIN_SCORE / MARGIN are tuned on the examples only (leave-one-out, see tune()), never on the
test set: python -m preprocessing.intent_embed --tune
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from preprocessing.entities import find_entities
from preprocessing.intent_rules import out_of_scope_signal

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_PATH = ROOT / "data" / "intent_examples.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Tuned with tune() (leave-one-out on the 132 examples, utility +1 correct / 0 clarify / -1 wrong):
# best = 0.60 / 0.01 -> 104 correct, 13 clarify, 15 wrong. The utility is flat in MIN_SCORE
# (85-89 for 0.45-0.65) but drops with a larger margin: 0.05 sends 30% of examples to clarify.
MIN_SCORE = 0.60
MARGIN = 0.01


class EmbeddingClassifier:
    def __init__(self, examples_path: Path = EXAMPLES_PATH, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer   # heavy import, done once

        try:            # use the downloaded copy first (no network wait); download if missing
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)
        examples = json.loads(Path(examples_path).read_text(encoding="utf-8"))
        self.labels, self.texts = [], []
        for intent, phrases in examples.items():
            for phrase in phrases:
                self.labels.append(intent)
                self.texts.append(phrase)
        self.masked = [find_entities(t)["canonical"] for t in self.texts]
        self.matrix = self.embed(self.masked)            # (n_examples, 384), unit length
        self.intents = list(examples)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def intent_scores(self, vector: np.ndarray, skip: int | None = None) -> dict[str, float]:
        """Best cosine similarity per intent (skip = example index left out when tuning)."""
        sims = self.matrix @ vector                      # cosine, since all vectors are unit length
        scores = {i: -1.0 for i in self.intents}
        for k, (label, sim) in enumerate(zip(self.labels, sims)):
            if k != skip and sim > scores[label]:
                scores[label] = float(sim)
        return scores

    def decide(self, scores: dict[str, float], oos_reason: str | None,
               min_score: float = MIN_SCORE, margin: float = MARGIN) -> dict:
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (_, s2) = ranked[0], ranked[1]
        result = {"intent": best, "score": round(s1, 3), "margin": round(s1 - s2, 3),
                  "scores": {k: round(v, 3) for k, v in ranked}, "status": "ok", "reason": ""}
        if s1 < min_score:
            result.update(status="clarify", reason=f"best score {s1:.2f} < minimum {min_score}")
        elif s1 - s2 < margin:
            result.update(status="clarify", reason=f"margin {s1 - s2:.3f} < {margin} "
                                                   f"({best} vs {ranked[1][0]})")
        elif best == "out_of_scope" and not oos_reason:
            result.update(status="clarify", reason="nearest is out_of_scope but no second signal")
        return result

    def classify(self, text: str, found: dict | None = None) -> dict:
        found = found or find_entities(text)
        vector = self.embed([found["canonical"]])[0]
        return self.decide(self.intent_scores(vector), out_of_scope_signal(text, found))

    # ---- threshold tuning on the EXAMPLES only (leave-one-out) -----------------------
    def tune(self) -> dict:
        """Grid-search MIN_SCORE and MARGIN with leave-one-out over the examples.

        Utility per example: correct = +1, clarify = 0, wrong = -1.
        (A wrong intent runs the wrong query and gives a confident wrong answer, which is
        worse than asking the user to rephrase; plain accuracy would always pick 0 / 0.)
        """
        oos = [out_of_scope_signal(t) for t in self.texts]
        all_scores = [self.intent_scores(self.matrix[k], skip=k) for k in range(len(self.texts))]
        best = None
        for min_score in np.arange(0.30, 0.71, 0.05):
            for margin in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10):
                utility = correct = clarify = 0
                for k, scores in enumerate(all_scores):
                    r = self.decide(scores, oos[k], round(min_score, 2), margin)
                    if r["status"] == "clarify":
                        clarify += 1
                    elif r["intent"] == self.labels[k]:
                        correct += 1
                        utility += 1
                    else:
                        utility -= 1
                row = (utility, round(float(min_score), 2), margin, correct, clarify)
                if best is None or row[0] > best[0]:
                    best = row
        n = len(self.texts)
        return {"utility": best[0], "min_score": best[1], "margin": best[2],
                "loo_accuracy": round(best[3] / n, 3), "loo_clarify_rate": round(best[4] / n, 3),
                "n_examples": n}


_CLASSIFIER: EmbeddingClassifier | None = None


def get_classifier() -> EmbeddingClassifier:
    """Load the model and embed the examples once per process."""
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = EmbeddingClassifier()
    return _CLASSIFIER


def classify_embed(text: str, found: dict | None = None) -> dict:
    return get_classifier().classify(text, found)


if __name__ == "__main__":
    clf = get_classifier()
    if "--tune" in sys.argv:
        print(clf.tune())
    else:
        question = " ".join(a for a in sys.argv[1:]) or "How many podiums did Leclerc get in 2022?"
        print(json.dumps(clf.classify(question), indent=2))
