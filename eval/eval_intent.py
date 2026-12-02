"""Compare the intent classifiers on the labelled test set (data/intent_test.csv).

    python eval/eval_intent.py

For every method (rules, embed, hybrid) it writes to eval/results/:
    intent_confusion_<method>.png   confusion matrix; "clarify" is its own column
    intent_errors_<method>.csv      every question that was not classified correctly
    intent_summary.md               accuracy table + per-intent accuracy (for the report)

Accuracy counts "clarify" as wrong (the user had to rephrase); we also report the share of
clarifications and the accuracy on the questions the classifier did answer.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib                                 # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                   # noqa: E402
import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402

from preprocessing.classifier import DEPLOYED, METHODS, classify   # noqa: E402
from preprocessing.entities import INTENTS, find_entities         # noqa: E402

OUT = ROOT / "eval" / "results"
CLARIFY = "clarify"


def predict_all(questions: list[str], method: str) -> tuple[list[str], float]:
    preds, start = [], time.perf_counter()
    for q in questions:
        r = classify(q, method=method, found=find_entities(q))
        preds.append(r["intent"] if r["status"] == "ok" and r["intent"] else CLARIFY)
    return preds, (time.perf_counter() - start) / len(questions)


def plot_confusion(true: list[str], pred: list[str], method: str, acc: float) -> Path:
    cols = INTENTS + [CLARIFY]
    matrix = np.zeros((len(INTENTS), len(cols)), dtype=int)
    for t, p in zip(true, pred):
        matrix[INTENTS.index(t), cols.index(p)] += 1
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(INTENTS)), INTENTS)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                ax.text(j, i, matrix[i, j], ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Intent classifier: {method} (accuracy {acc:.1%}, n={len(true)})")
    fig.tight_layout()
    path = OUT / f"intent_confusion_{method}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def to_markdown(frame: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    """Small markdown table writer (avoids an extra dependency)."""
    cols = [frame.index.name or ""] + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in frame.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(ROOT / "data" / "intent_test.csv")
    questions, true = test["question"].tolist(), test["intent"].tolist()
    print(f"{len(test)} test questions, {test['intent'].nunique()} intents "
          f"(min {test['intent'].value_counts().min()} per intent)")

    rows, per_intent = [], {}
    for method in METHODS:
        pred, sec = predict_all(questions, method)
        correct = [p == t for p, t in zip(pred, true)]
        answered = [p != CLARIFY for p in pred]
        acc = float(np.mean(correct))
        acc_answered = (sum(c for c, a in zip(correct, answered) if a) / max(sum(answered), 1))
        rows.append({"method": method, "accuracy": acc, "clarify_rate": 1 - float(np.mean(answered)),
                     "accuracy_when_answered": acc_answered, "ms_per_question": sec * 1000})
        frame = test.assign(predicted=pred, correct=correct)
        per_intent[method] = frame.groupby("intent")["correct"].mean()
        frame[~frame["correct"]].to_csv(OUT / f"intent_errors_{method}.csv", index=False)
        png = plot_confusion(true, pred, method, acc)
        print(f"{method:7} accuracy {acc:.1%}  clarify {rows[-1]['clarify_rate']:.1%}  "
              f"when answered {acc_answered:.1%}  ({sec * 1000:.0f} ms/question) -> {png.name}")

    summary = pd.DataFrame(rows).set_index("method")
    table = pd.DataFrame(per_intent)
    md = ["# Intent classifier comparison", "",
          f"Test set: data/intent_test.csv, {len(test)} questions, {test['intent'].nunique()} intents. "
          "'clarify' (asked to rephrase) counts as wrong in *accuracy*.", "",
          to_markdown(summary), "", "## Accuracy per intent", "",
          to_markdown(table, "{:.2f}"), "", f"Deployed method in the app: **{DEPLOYED}**", ""]
    (OUT / "intent_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nsummary -> {OUT / 'intent_summary.md'}")


if __name__ == "__main__":
    main()
