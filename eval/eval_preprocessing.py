"""Check Person 1's part on the QA test set:  python eval/eval_preprocessing.py

For every item in data/qa_test.json it replays the earlier turns in a fresh session, sends
the question through handle_message() (stubs for retrieval and LLM unless USE_STUBS_*=0),
and checks the outcome kind, the intent and every expected slot. Writes
eval/results/preprocessing_qa.csv (one row per item) for the error analysis.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("USE_STUBS_RETRIEVAL", "1")
os.environ.setdefault("USE_STUBS_LLM", "1")

import pandas as pd                                    # noqa: E402

from pipeline import handle_message                    # noqa: E402
from preprocessing.session import new_state            # noqa: E402

STUBS = os.environ["USE_STUBS_RETRIEVAL"] == "1"


def run_item(item: dict) -> dict:
    state = new_state()
    for turn in item["turns"]:
        handle_message(turn, state)
    res = handle_message(item["question"], state)
    exp = item["expected"]
    intent = (res["trace"] or {}).get("intent") or res["cache"].get("intent")
    if res["kind"] == "refusal":
        intent = "out_of_scope"
    slots = (res["trace"] or {}).get("slots") or state.get("pending_clarification", {}) and \
        state["pending_clarification"]["slots"] or res["cache"]
    wrong_slots = {k: (slots.get(k), v) for k, v in exp["slots"].items() if slots.get(k) != v}
    kind_ok = res["kind"] == exp["kind"] or (STUBS and exp.get("kind_needs_real_retrieval")
                                             and res["kind"] == "answer")
    return {"id": item["id"], "category": item["category"], "question": item["question"],
            "kind": res["kind"], "expected_kind": exp["kind"], "kind_ok": kind_ok,
            "intent": intent, "expected_intent": exp["intent"], "intent_ok": intent == exp["intent"],
            "slots_ok": not wrong_slots, "wrong_slots (got, expected)": wrong_slots or "",
            "reply": res["reply"] or ""}


def main() -> None:
    items = json.loads((ROOT / "data" / "qa_test.json").read_text(encoding="utf-8"))["items"]
    rows = [run_item(i) for i in items]
    frame = pd.DataFrame(rows)
    frame["all_ok"] = frame["kind_ok"] & frame["intent_ok"] & frame["slots_ok"]
    out = ROOT / "eval" / "results" / "preprocessing_qa.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"{len(frame)} items  (stubs={'on' if STUBS else 'off'})")
    for col in ("kind_ok", "intent_ok", "slots_ok", "all_ok"):
        print(f"  {col:10} {frame[col].mean():.1%}")
    bad = frame[~frame["all_ok"]]
    for _, r in bad.iterrows():
        print(f"  FAIL #{r['id']} [{r['category']}] {r['question']!r}: kind {r['kind']} "
              f"(exp {r['expected_kind']}), intent {r['intent']} (exp {r['expected_intent']}), "
              f"slots {r['wrong_slots (got, expected)']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
