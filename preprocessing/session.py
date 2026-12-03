"""Session state: the entity cache, follow-up questions and clarification turns.

The state is a plain dict (Streamlit's st.session_state works too) with:
    cache                  last intent + every slot used so far      -> shown in the UI
    pending_clarification  what we asked the user and what we already know
    last_question          the last full question (gives follow-ups their context)

Rules from the brief, and where they live:
    * update_cache(): a new message overwrites ONLY the slots it names.
    * is_followup(): "And in 2020?" / "What about Norris?" / "2021?" name no new intent
      -> keep the cached intent.
    * merge_for_turn(): a follow-up reuses the whole cache; a new question reuses the cache
      only for pronouns ("he" -> cached driver) and for required slots it left empty.
    * Out-of-scope messages never touch the cache (the pipeline simply returns early).
    * resolve_clarification(): the next message after "Which Schumacher do you mean?"
      is read as the answer (name, first name, "the first one", a year, a team...).
"""
from __future__ import annotations

import re

from preprocessing.entities import (RACE_INTENTS, SLOT_KEYS, empty_slots, extract, find_entities,
                                    get_index, has_slot, missing_for, missing_keys, norm_phrase,
                                    resolve_race)
from preprocessing.intent_rules import has_intent_keywords


def new_cache() -> dict:
    return {"intent": None, **empty_slots()}


def new_state() -> dict:
    return {"cache": new_cache(), "pending_clarification": None, "last_question": None}


# -------------------------------------------------------------------------------------------
# Cache
# -------------------------------------------------------------------------------------------
def update_cache(cache: dict, slots: dict) -> dict:
    """Overwrite only the slots the new message names (None = not named, keep the old value)."""
    new = dict(cache)
    for key, value in slots.items():
        if value is not None:
            new[key] = value
    return new


def changed_slots(old: dict, new: dict) -> list[str]:
    """Keys whose value changed this turn (the UI highlights them)."""
    return [k for k in ["intent"] + SLOT_KEYS if new.get(k) is not None and old.get(k) != new.get(k)]


# -------------------------------------------------------------------------------------------
# Follow-ups
# -------------------------------------------------------------------------------------------
FOLLOWUP_OPENER = re.compile(
    r"^(and|what about|how about|same (for|with|but)|what of|now|then|ok(ay)?|also|plus)\b")
FILLER = {"and", "in", "for", "the", "season", "year", "then", "about", "what", "how", "of", "at",
          "with", "same", "please", "now", "ok", "okay", "also", "him", "he", "his", "she", "her",
          "they", "them", "their", "team", "driver", "one", "that", "this", "instead", "too", "as",
          "well", "plus", "but", "a", "an", "to", "from", "between", "before", "after", "since",
          "until", "vs", "versus", "only", "just", "case", "seasons", "years"}
TAG = re.compile(r"^<\w+>$")


def is_followup(found: dict, cache: dict) -> bool:
    """A follow-up names no question type, and either opens with "and / what about / ..."
    or contains nothing but names, years, pronouns and filler words ("2021?")."""
    if not cache.get("intent") or cache["intent"] == "out_of_scope":
        return False
    if has_intent_keywords("", found):
        return False
    rest = [t for t in found["masked"].split() if not TAG.match(t) and t not in FILLER]
    has_content = bool(found["mentions"]) or found["years"]["years_mentioned"] or \
        found["driver_pronoun"] or found["team_pronoun"]
    return has_content and (not rest or bool(FOLLOWUP_OPENER.match(found["norm"])))


def followup_intent(cached_intent: str, new_slots: dict) -> str:
    """A follow-up keeps the intent, except one natural upgrade:
    season stats + a circuit -> record at that circuit ("What about at Monza?")."""
    if cached_intent == "driver_season_stats" and new_slots.get("circuit_id") is not None:
        return "driver_circuit_record"
    return cached_intent


# -------------------------------------------------------------------------------------------
# Combine this message with the cache
# -------------------------------------------------------------------------------------------
def merge_for_turn(intent: str, new_slots: dict, cache: dict, followup: bool, found: dict,
                   ambiguous: dict) -> tuple[dict, list[str], list[str]]:
    """Return (effective slots for the template, slots taken from the cache, notes)."""
    notes: list[str] = []
    new_slots = dict(new_slots)
    if followup:
        # head-to-head: "What about Sainz?" replaces the second driver, keeps the first
        if intent == "head_to_head" and new_slots["driver_id"] and not new_slots["driver2_id"] \
                and cache.get("driver2_id"):
            new_slots["driver2_id"], new_slots["driver_id"] = new_slots["driver_id"], None
        base = {k: cache.get(k) for k in SLOT_KEYS}
        if new_slots.get("race_name") or new_slots.get("circuit_id") is not None \
                or new_slots.get("year_from") is not None:
            base["race_id"] = None          # a new place or a new year means a different race
        effective = update_cache(base, new_slots)
        filled = [k for k in SLOT_KEYS if new_slots.get(k) is None and effective.get(k) is not None]
    else:
        effective, filled = new_slots, []
        if found["driver_pronoun"] and effective["driver_id"] is None and cache.get("driver_id") \
                and "driver_id" not in ambiguous:
            effective["driver_id"] = cache["driver_id"]          # "he" -> cached driver
            filled.append("driver_id")
        if found["team_pronoun"] and effective["constructor_id"] is None and cache.get("constructor_id"):
            effective["constructor_id"] = cache["constructor_id"]  # "they" -> cached team
            filled.append("constructor_id")
        for key in missing_keys(intent, effective):              # required but not said
            if key in ambiguous:
                continue
            if key == "season" and has_slot(cache, "season"):
                effective["year_from"], effective["year_to"] = cache["year_from"], cache["year_to"]
                filled += ["year_from", "year_to"]
            elif key == "race_id" and cache.get("race_id") and not effective.get("race_name") \
                    and effective.get("circuit_id") is None:
                effective["race_id"], effective["race_name"] = cache["race_id"], cache.get("race_name")
                filled += ["race_id"]
            elif key in ("driver_id", "driver2_id", "constructor_id", "circuit_id") and cache.get(key):
                other = {"driver_id": "driver2_id", "driver2_id": "driver_id"}.get(key)
                if other and cache[key] == effective.get(other):
                    continue                     # never compare a driver with himself
                effective[key] = cache[key]
                filled.append(key)

    # race follow-ups: "Who won the 2019 German GP?" -> "And in 2018?" re-finds the race
    if intent in RACE_INTENTS and effective.get("race_id") is None:
        year = effective.get("year_from")
        if year is not None and year == effective.get("year_to") and \
                (effective.get("race_name") or effective.get("circuit_id") is not None):
            race_id, cands = resolve_race(effective.get("race_name"),
                                          None if effective.get("race_name") else effective.get("circuit_id"),
                                          year)
            if race_id is not None:
                effective["race_id"] = race_id
                notes.append(f"race found from {effective.get('race_name') or 'circuit'} + {year}")
    return effective, filled, notes


# -------------------------------------------------------------------------------------------
# Clarification questions and answers
# -------------------------------------------------------------------------------------------
MISSING_QUESTIONS = {
    "driver": "Which driver do you mean?",
    "second driver": "Which other driver should I compare with?",
    "constructor": "Which team do you mean?",
    "circuit": "Which circuit do you mean?",
    "race": "Which race do you mean? Please give the Grand Prix and the year "
            "(for example 'the 2021 Italian Grand Prix').",
    "season": "Which season do you mean? (for example '2021' or 'between 2014 and 2021')",
}


def missing_question(missing: list[str], slots: dict) -> str:
    parts = []
    for name in missing:
        if name == "race year":
            place = slots.get("race_name")
            if not place and slots.get("circuit_id") is not None:
                place = "race at " + get_index().circuits[slots["circuit_id"]]["name"]
            parts.append(f"Which year's {place or 'race'} do you mean?")
        else:
            parts.append(MISSING_QUESTIONS[name])
    return " ".join(parts)


def ambiguous_question(ambiguous: dict) -> str:
    parts = []
    for slot, cands in ambiguous.items():
        labels = [c["label"] for c in cands]
        listed = ", ".join(labels[:-1]) + " or " + labels[-1] if len(labels) > 1 else labels[0]
        if slot == "race_id":
            parts.append(f"That matches more than one race: {listed}. Which one do you mean?")
        else:
            index = get_index()
            surname = index.drivers[cands[0]["id"]]["surname"]
            parts.append(f"Which {surname} do you mean: {listed}?")
    return " ".join(parts)


ORDINALS = {"first": 0, "1st": 0, "1": 0, "one": 0, "second": 1, "2nd": 1, "2": 1, "two": 1,
            "third": 2, "3rd": 2, "3": 2, "three": 2, "last": -1, "latter": -1, "former": 0}


def pick_candidate(text: str, cands: list[dict], slot: str) -> int | None:
    """Read the user's answer to "which one?": a name, a distinctive word, an ordinal, a year
    inside one driver's career, or a team only one of them drove for."""
    index = get_index()
    found = find_entities(text)
    ids = [c["id"] for c in cands]
    kind = "race" if slot == "race_id" else "driver"
    # 1. a full name / surname that points at exactly one candidate
    for m in found["mentions"]:
        hit = set(ids) & set(m["kinds"].get(kind, []))
        if len(hit) == 1:
            return hit.pop()
    # 2. a word that only one candidate's label contains ("Michael", "Styrian")
    words = set(found["norm"].split())
    label_words = [set(norm_phrase(c["label"]).split()) for c in cands]
    common = set.intersection(*label_words) if label_words else set()
    hits = [c["id"] for c, lw in zip(cands, label_words) if (lw - common) & words]
    if len(hits) == 1:
        return hits[0]
    # 3. "the first one", "2", "the last"
    for word in found["norm"].split():
        if word in ORDINALS:
            pos = ORDINALS[word]
            if -len(ids) <= pos < len(ids):
                return ids[pos]
    if kind == "driver":
        # 4. a year in only one career, or 5. a team only one of them drove for
        years = found["years"]
        if years["year_from"] is not None:
            hits = [i for i in ids if any(years["year_from"] <= y <= years["year_to"]
                                          for y in index.drivers[i]["years"])]
            if len(hits) == 1:
                return hits[0]
        teams = {t for m in found["mentions"] for t in m["kinds"].get("constructor", [])}
        hits = [i for i in ids if teams & set(index.drivers[i]["constructors"])]
        if len(hits) == 1:
            return hits[0]
    return None


CANCEL = re.compile(r"^(cancel|never ?mind|forget it|stop|no thanks?)\b")


def resolve_clarification(text: str, pending: dict) -> dict:
    """Try to read `text` as the answer to the pending clarification.

    Returns {"status": "resolved" | "ask_again" | "abandon", "slots", "missing", "ambiguous"}.
    "abandon" = the user cancelled, or asked a brand-new question instead of answering.
    """
    found = find_entities(text)
    if CANCEL.match(found["norm"]):
        return {"status": "abandon", "reason": "cancelled"}
    slots = dict(pending["slots"])
    ambiguous = dict(pending.get("ambiguous") or {})
    progress = False

    for slot, cands in list(ambiguous.items()):          # "Which Schumacher?" -> "Michael"
        choice = pick_candidate(text, cands, slot)
        if choice is not None:
            slots[slot] = choice
            del ambiguous[slot]
            progress = True

    if pending.get("missing"):                            # "Which season?" -> "2021"
        new = extract(text, pending["intent"], found)
        before = {k: slots.get(k) for k in SLOT_KEYS}
        for key, value in new["slots"].items():
            if value is not None and slots.get(key) is None:
                slots[key] = value
        if new["slots"]["year_from"] is not None and pending["missing"] in (["season"], ["race year"]):
            slots["year_from"], slots["year_to"] = new["slots"]["year_from"], new["slots"]["year_to"]
        for slot, cands in new["ambiguous"].items():
            if slots.get(slot) is None:
                ambiguous[slot] = cands
        progress = progress or before != {k: slots.get(k) for k in SLOT_KEYS} or bool(new["ambiguous"])
        if pending["intent"] in RACE_INTENTS and slots.get("race_id") is None:
            year = slots.get("year_from")
            if year is not None and year == slots.get("year_to"):
                race_id, cands = resolve_race(slots.get("race_name"),
                                              None if slots.get("race_name") else slots.get("circuit_id"),
                                              year)
                if race_id is not None:
                    slots["race_id"] = race_id
                elif len(cands) > 1:
                    index = get_index()
                    ambiguous["race_id"] = [{"id": r, "label": index.race_label(r)} for r in cands]

    if not progress:
        # not an answer: a new question -> drop the clarification and handle it normally
        if has_intent_keywords(text, found) or len(found["norm"].split()) > 6:
            return {"status": "abandon", "reason": "new question"}
        return {"status": "ask_again", "slots": slots, "ambiguous": ambiguous,
                "missing": missing_for(pending["intent"], slots)}
    missing = missing_for(pending["intent"], slots)
    missing = [m for m in missing if not (m in ("race", "race year") and "race_id" in ambiguous)]
    status = "resolved" if not missing and not ambiguous else "ask_again"
    return {"status": status, "slots": slots, "missing": missing, "ambiguous": ambiguous}
