"""Design experiment for the embedding classifier (report: intent comparison section).

    python eval/embed_design_experiment.py

Leave-one-out nearest-neighbour accuracy on the EXAMPLE phrasings (data/intent_examples.json,
never the test set) for three embedding models x three ways of preparing the text:
    raw        the question as typed
    tags       names replaced by <driver>, <team>, <circuit>, <race>, <year>
    canonical  names replaced by one stand-in per type (hamilton, ferrari, monza, ...)
Result on 1 Dec 2026 (132 examples):
    all-MiniLM-L6-v2   raw 0.311  tags 0.667  canonical 0.811   <- deployed (small, fast)
    bge-small-en-v1.5  raw 0.280  tags 0.697  canonical 0.765
    all-mpnet-base-v2  raw 0.462  tags 0.758  canonical 0.841   (5x larger, slower on CPU)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                             # noqa: E402
from sentence_transformers import SentenceTransformer          # noqa: E402

from preprocessing.entities import find_entities               # noqa: E402

MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5",
          "sentence-transformers/all-mpnet-base-v2"]


def loo_accuracy(matrix: np.ndarray, labels: list[str]) -> float:
    correct = 0
    for k in range(len(labels)):
        sims = matrix @ matrix[k]
        sims[k] = -2                                   # leave this example out
        correct += labels[int(np.argmax(sims))] == labels[k]
    return correct / len(labels)


def main() -> None:
    examples = json.loads((ROOT / "data" / "intent_examples.json").read_text(encoding="utf-8"))
    labels = [i for i, phrases in examples.items() for _ in phrases]
    texts = [p for phrases in examples.values() for p in phrases]
    found = [find_entities(t) for t in texts]
    variants = {"raw": texts, "tags": [f["masked"] for f in found],
                "canonical": [f["canonical"] for f in found]}
    print(f"{len(texts)} examples, {len(examples)} intents")
    for name in MODELS:
        model = SentenceTransformer(name)
        scores = {v: loo_accuracy(model.encode(t, normalize_embeddings=True), labels)
                  for v, t in variants.items()}
        print(f"{name:42} " + "  ".join(f"{v} {s:.3f}" for v, s in scores.items()))


if __name__ == "__main__":
    main()
