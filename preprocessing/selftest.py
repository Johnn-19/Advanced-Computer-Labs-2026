"""Self-test for Person 1's part:  python -m preprocessing.selftest

Checks the "Done when" list of the team plan plus the follow-up / clarification behaviour
the brief asks for. Uses the stubs for run_template() and answer(), so it needs neither
Neo4j nor an LLM key (only data/entity_dicts.json and the embedding model).
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("USE_STUBS_RETRIEVAL", "1")
os.environ.setdefault("USE_STUBS_LLM", "1")

from pipeline import EMPTY_REPLY, handle_message            # noqa: E402
from preprocessing.classifier import classify               # noqa: E402
from preprocessing.entities import extract                  # noqa: E402
from preprocessing.session import new_state, update_cache   # noqa: E402

FAILS: list[str] = []


def check(name: str, condition: bool, detail: object = "") -> None:
    print(("PASS " if condition else "FAIL ") + name + ("" if condition else f"   -> {detail}"))
    if not condition:
        FAILS.append(name)


def chat(*messages: str) -> list[dict]:
    """Run a conversation in one fresh session; return every turn's result."""
    state = new_state()
    return [handle_message(m, state) for m in messages]


def main() -> None:
    # ---- Done-when items from the team plan ------------------------------------------
    q = "How many podiums did Leclerc get in 2022?"
    r = classify(q)
    check("classify -> driver_season_stats", r["intent"] == "driver_season_stats", r)
    s = extract(q, "driver_season_stats")["slots"]
    check("extract -> driver 844, 2022..2022",
          (s["driver_id"], s["year_from"], s["year_to"]) == (844, 2022, 2022), s)

    t = chat("How many points did Schumacher score in 2001?")[0]
    check("'Schumacher in 2001' asks which Schumacher",
          t["kind"] == "clarify" and "Michael" in t["reply"] and "Ralf" in t["reply"], t["reply"])

    t1, t2 = chat(q, "And in 2020?")
    check("'And in 2020?' keeps Leclerc, season 2020",
          t2["kind"] == "answer" and t2["trace"]["slots"]["driver_id"] == 844
          and t2["trace"]["slots"]["year_from"] == 2020 and t2["trace"]["intent"] == "driver_season_stats",
          t2.get("trace"))
    check("cache shows the changed season", set(t2["changed_slots"]) >= {"year_from", "year_to"},
          t2["changed_slots"])
    check("handle_message end to end with stubs", t1["kind"] == "answer" and
          set(t1["answers"]) == {"model_a", "model_b"}, t1)

    # ---- follow-ups from the brief ---------------------------------------------------
    turns = chat(q, "What about Norris?")
    s = turns[1]["trace"]["slots"]
    check("'What about Norris?' keeps season, replaces driver",
          (s["driver_id"], s["year_from"]) == (846, 2022), s)
    turns = chat(q, "2021?")
    check("'2021?' reuses the cached driver", turns[1]["trace"]["slots"]["driver_id"] == 844
          and turns[1]["trace"]["slots"]["year_from"] == 2021, turns[1].get("trace"))
    turns = chat(q, "How many points did he score in 2019?")
    check("'he' -> cached driver", turns[1]["trace"]["slots"]["driver_id"] == 844
          and turns[1]["trace"]["slots"]["year_from"] == 2019, turns[1].get("trace"))
    turns = chat(q, "What tyres did he use in Monaco?", "And in 2021?")
    check("out-of-scope refused, no trace", turns[1]["kind"] == "refusal" and turns[1]["trace"] is None,
          turns[1])
    check("out-of-scope does not clear the cache", turns[1]["cache"]["driver_id"] == 844
          and turns[2]["trace"]["slots"]["driver_id"] == 844, turns[2].get("trace"))
    turns = chat("Who won the 2019 German Grand Prix?", "And in 2018?")
    check("race follow-up re-finds the race (German GP 2018 = raceId 999)",
          turns[1]["trace"]["slots"]["race_id"] == 999, turns[1].get("trace"))

    # ---- clarification turns -----------------------------------------------------------
    turns = chat("How many points did Schumacher score in 2001?", "Michael")
    check("clarification answer 'Michael' -> driver 30",
          turns[1]["kind"] == "answer" and turns[1]["trace"]["slots"]["driver_id"] == 30, turns[1])
    turns = chat("How many poles did Hamilton get?", "2019")
    check("missing season asked, then filled", turns[0]["kind"] == "clarify"
          and turns[1]["kind"] == "answer" and turns[1]["trace"]["slots"]["year_from"] == 2019, turns[1])
    turns = chat("Who won at the Red Bull Ring in 2020?", "the Styrian one")
    check("two races at one circuit -> asks, then 'Styrian' (raceId 1032)",
          turns[0]["kind"] == "clarify" and turns[1]["trace"]["slots"]["race_id"] == 1032, turns[1])
    turns = chat("How many points did Schumacher score in 2001?", "Who won the 2021 Italian GP?")
    check("a new question abandons the clarification", turns[1]["kind"] == "answer"
          and turns[1]["trace"]["intent"] == "race_result", turns[1])

    # ---- other required behaviour ------------------------------------------------------
    t = chat("Who won at Sepang in 2018?")[0]
    check("race not in graph -> no-data reply, no LLM", t["kind"] == "empty"
          and t["reply"] == EMPTY_REPLY and t["answers"] is None, t)
    t = chat("Predict Norris at the 2024 Miami Grand Prix from P5")[0]
    check("prediction intent -> prefill (driver 846, race 1126, grid 5)",
          t["kind"] == "prediction" and t["prefill"] == {"driver_id": 846, "race_id": 1126, "grid": 5},
          t)
    t = chat("Who won the 2025 Monaco Grand Prix?")[0]
    check("season after 2024 refused", t["kind"] == "refusal", t)
    t = chat("What is the capital of France?")[0]
    check("non-F1 question refused", t["kind"] == "refusal", t)
    t = chat("How many podiums did Checo Pérez get in 2023?")[0]
    check("nickname + surname of one driver = one driver (season stats, driver 815)",
          t["kind"] == "answer" and t["trace"]["intent"] == "driver_season_stats"
          and t["trace"]["slots"]["driver_id"] == 815, t)
    turns = chat("How many points did Schumacher score in 2001?", "What tyres did he use?")
    check("out-of-scope reply to a clarifying question -> refusal, question dropped",
          turns[1]["kind"] == "refusal", turns[1])
    check("update_cache overwrites only named slots",
          update_cache({"driver_id": 1, "year_from": 2020}, {"driver_id": None, "year_from": 2021})
          == {"driver_id": 1, "year_from": 2021})

    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
