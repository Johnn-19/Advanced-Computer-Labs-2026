"""Rule-based intent classifier (approach 1 of 2).

How it decides:
    1. Out-of-scope first: a topic the graph does not hold (tyres, lap times, sprints,
       weather, money, incidents, other series), a year outside 1950-2024, or a message with
       no F1 word and no F1 name at all -> out_of_scope.
    2. Otherwise every intent gets a score = sum of the keyword patterns it matches
       (patterns include paraphrases: "who won" / "winner" / "took the victory")
       + an "entity hint" bonus from what names the message contains
       (two drivers -> head_to_head, driver + circuit -> driver_circuit_record, ...).
    3. Highest score wins; ties are broken by a fixed priority order (most specific first).
       No keyword at all -> status "clarify" (ask the user to rephrase).

Patterns run on the *masked* text (names replaced by <driver>, <team>, <circuit>, <race>,
<year>) so that e.g. "Racing Point" never counts as the word "points".
"""
from __future__ import annotations

import re

from preprocessing.entities import find_entities, main_kind

# Tie-break order: the most specific intent first.
PRIORITY = ["front_row_conversion", "podium_prediction", "head_to_head", "pit_stops", "qualifying_grid", "circuit_info",
            "season_history", "race_result", "driver_circuit_record", "constructor_performance",
            "driver_season_stats"]

# Shared "statistics" vocabulary used by the three stats intents (entity hints separate them).
STATS = [
    (r"\bpoints?\b", 2), (r"\bwins?\b|\bvictor(y|ies)\b", 2), (r"\bwon\b", 1),
    (r"\bpodiums\b|\bpodium finish(es)?\b|\btop three finishes\b", 2.5),
    (r"\baverage (finish|finishing|position|result|place)\b", 2.5),
    (r"\bhow many races\b|\b(starts|races entered)\b", 1.5),
    (r"\b(score|scored|scoring|collect(ed)?|earn(ed)?|rack(ed)? up|amass(ed)?)\b", 1.5),
    (r"\bcareer\b|\bseason\b", 0.5), (r"\bhow (did|well did) <(driver|team)> (do|perform|get on)\b", 2),
    (r"\b(record|results|performance|stats|statistics)\b", 1),
    (r"\bfinish(ed)? on the podium\b|\bstood on the podium\b", 2),
    (r"\bhow many (grand prix|races|starts) (did|has|have) <(driver|team)>", 3),
]

KEYWORDS: dict[str, list[tuple[str, float]]] = {
    "podium_prediction": [
        (r"\bpredict\w*\b", 4), (r"\b(chances?|probability|likel(y|ihood)|odds|forecast)\b", 3),
        (r"\b(will|would|could|can|might)\b.*\b(podium|top 3|top three)\b", 2.5),
        (r"\bwhat if\b", 2.5), (r"\bexpected to\b", 1.5), (r"\bpodium chances?\b", 2),
        (r"\b(likely|chances?|probability)\b.*\b(podium|top three|top 3)\b", 2),
        (r"\b(podium )?model\b|\bestimate\b", 3), (r"\bpodium or not\b", 2),
        (r"^(will|would|could|can|might|does) <driver>", 2),   # no \b after ">": it never matches
    ],
    "head_to_head": [
        (r"\b(vs|versus|against)\b", 3), (r"\bhead to head\b", 4), (r"\bteam ?mates?\b", 2),
        (r"\b(ahead|in front) of\b", 2), (r"\bfinished ahead\b", 3), (r"\bmore often\b", 1.5),
        (r"\b(compare|comparison|compared|comparing)\b", 2.5),
        (r"\b(beat|outqualif\w*|outscored?|outperform\w*|outfinish\w*|outraced?)\b", 2.5),
        (r"\bwho was (better|faster|quicker|stronger)\b", 2), (r"\bbetter\b", 1),
    ],
    "pit_stops": [
        (r"\bpit ?stops?\b|\bpitstops?\b", 4), (r"\bpit\b", 3), (r"\bstops?\b", 1.5),
        (r"\b(strategy|stationary|stopped|stopping)\b", 1.5), (r"\b(one|two|three) stop\b", 2),
        (r"\b(pit crew|box(ed)?)\b", 2), (r"\bfastest stop\b", 3),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b|\bpole positions?\b|\bpole ?sitter\b|\bon pole\b", 3.5),
        (r"\bqualif\w*\b|\bquali\b", 3.5), (r"\bq[123]\b", 3.5), (r"\bgrid\b", 2.5),
        (r"\bfront row\b", 3), (r"\bstart(ed|ing)? (from|on|in)\b", 1.5),
        (r"\b(gained|gain|gaining|lost|lose|losing|made up|climbed) (the most )?(places|positions|spots)\b", 3),
        (r"\b(places|positions|spots) (gained|lost|made up)\b", 3),
        (r"\bstarting (position|slot|spot)\b", 2.5), (r"\blined up\b", 1.5),
        (r"\bwhere did <driver> (start|line up|qualify)\b", 3.5),
        (r"\bstart(ed|s|ing)? (from )?(the )?pit ?lane\b", 4),
    ],
    "race_result": [
        (r"\bwho won\b(?! the most)|\bwho took (the )?(win|victory)\b", 3), (r"\bwinners?\b", 2.5),
        (r"\bwon the\b(?! most)", 2.5), (r"\bwho (finished|came|placed) (first|second|third|last|\d+(st|nd|rd|th))\b", 3),
        (r"\b(on|made|complete[ds]?|rounded out) the podium\b", 2.5), (r"\bpodium\b", 1),
        (r"\btop (three|3|five|5|ten|10)\b", 2), (r"\b(finishing order|classification)\b", 2),
        (r"\bfastest lap\b", 2), (r"\bhow many (cars|drivers|runners) (finished|retired)\b", 3),
        (r"\b(result|results) of the\b", 2), (r"\bwho (did|was) (win|victorious)\b", 3),
    ],
    "season_history": [
        (r"\bchampion(ship)?s?\b", 2.5), (r"\b(title|leader|led the (standings|championship))\b", 2.5),
        (r"\bmost points\b", 2), (r"\b(top scorer|scored the most|most successful)\b", 2),
        (r"\b(changed|switched|moved|swapped|changing|switching|moving) (teams?|constructors?|seats?)\b", 4),
        (r"\b(team|seat) (changes?|switch(es)?|moves?)\b", 4), (r"\bnew teams?\b", 2),
        (r"\bhow many (drivers|teams|constructors|races|rounds|grands prix|grand prix)\b", 2),
        (r"\b(drivers|teams|constructors) (raced|competed|took part|entered|were there|participated)\b", 2),
        (r"\b(calendar|rounds)\b", 2), (r"\bwhich drivers\b", 1),
        (r"\bwho (scored|had|got|won) the most\b", 3), (r"\bin the season\b", 0.5),
        (r"\b(topped|top of|led|leading|headed) the (standings|table|championship|points)\b", 3),
        (r"\bwho led <year> (on|in) (grand prix )?points\b", 5),
        (r"\bstandings\b", 1.5),
        (r"\b(rookies?|debut(ed|s)?)\b", 1.5),
    ],
    "circuit_info": [
        (r"\bwhere is\b|\bwhere s\b", 3), (r"\b(located|location|situated|coordinates|altitude|elevation)\b", 3),
        (r"\b(which|what) (country|city|town|continent)\b", 3), (r"\bhost(ed|s|ing)?\b", 3),
        (r"\bhow many (races|grands prix|grand prix|times|events)\b.*\b(held|hosted|run|staged|been)\b", 3),
        (r"\bfirst (race|grand prix|time|event)\b", 2), (r"\blast (race|grand prix|event)\b", 1.5),
        (r"\b(circuit|track|venue)\b", 1), (r"\btell me about <circuit>", 2), (r"\bin which\b", 0.5),
    ],
    "front_row_conversion": [
        (r"\b(pole|p1|p2|front row)\b.*\bconvert\w*\b|\bgrid p[12] starts?\b", 12),
        (r"\b(share|percentage|rate)\b.*\bpole starters made the podium\b", 12),
    ],
    "driver_circuit_record": STATS + [(r"\bat <circuit>", 1.5), (r"\b(track record|record at)\b", 2)],
    "constructor_performance": STATS + [
        (r"\breliab\w*\b", 4), (r"\b(team|constructor)s?\b", 1),
        (r"\b(mechanical|dnfs?|retire\w*|finish rate|classified|failures?|breakdowns?|finished)\b", 2.5),
    ],
    "driver_season_stats": list(STATS),
}

# ---- out-of-scope signals ---------------------------------------------------------------
OOS_TOPICS = {
    "tyres": r"\b(tyres?|tires?|compounds?|slicks?|intermediates?|soft tyres?|hard tyres?)\b",
    "lap times": r"\blap ?times?\b|\blap chart\b|\bsector times?\b|\blap by lap\b|\blap records?\b",
    "sprint races": r"\bsprints?\b",
    "weather": r"\b(weather|rain|rained|raining|wet race|temperature|sunny|humid)\b",
    "money and contracts": r"\b(salar(y|ies)|contracts?|paid|pay|earnings|net worth|money|sponsors?|budget|cost|prize money)\b"
                           r"|\bhow much (does|did|do|is)\b.*\b(earn|make|worth)\b",
    "race incidents": r"\b(penalt(y|ies)|safety car|vsc|red flags?|overtakes?|overtaking|crash(es|ed)?|collisions?|drs|team radio|radio)\b",
    "personal life": r"\b(girlfriend|wife|married|instagram|twitter|height|how tall|born|birthday|nickname)\b",
    "news after 2024": r"\b(next season|next year|upcoming|this weekend|tomorrow|news|rumou?rs?|latest)\b",
    "other racing series": r"\b(formula e|formula 2|f2|f3|indycar|nascar|motogp|wec|rally|wrc|karting)\b",
    "other sports": r"\b(football|soccer|fifa|premier league)\b",
    "car technical details": r"\b(horsepower|top speed|downforce|car setup|aero(dynamics)?|engine suppliers?|fuel)\b",
}
F1_WORDS = re.compile(
    r"\b(f1|formula (1|one)|grand prix|race[sd]?|racing|drivers?|teams?|constructors?|circuits?|"
    r"tracks?|poles?|podiums?|champions?|championship|seasons?|qualif\w*|grid|pit|points|wins?|won|"
    r"laps?|finish\w*|cars?|dnfs?|retire\w*|stops?|teammates?|predict\w*|winner)\b")


def out_of_scope_signal(text: str, found: dict | None = None) -> str | None:
    """A reason why the graph cannot answer, or None. Used by BOTH classifiers.

    This is the 'other signal' the brief asks for: the embedding classifier may only answer
    out_of_scope when this function also gives a reason.
    """
    found = found or find_entities(text)
    norm = found["norm"]
    for topic, pattern in OOS_TOPICS.items():
        if re.search(pattern, norm):
            return topic
    if found["years"]["out_of_range"]:
        return "seasons outside 1950-2024"
    has_entity = bool(found["mentions"]) or found["years"]["years_mentioned"]
    if not has_entity and not F1_WORDS.search(norm):
        return "not about Formula 1"
    return None


def topic_signal(text: str, found: dict | None = None) -> str | None:
    """Only the strong topic / year signals (not the weak 'no F1 word' one)."""
    reason = out_of_scope_signal(text, found)
    return None if reason in (None, "not about Formula 1") else reason


# ---- scoring ------------------------------------------------------------------------------
def keyword_scores(masked: str) -> dict[str, float]:
    scores = {}
    for intent, patterns in KEYWORDS.items():
        scores[intent] = sum(w for p, w in patterns if re.search(p, masked))
    return scores


def entity_hints(found: dict) -> dict[str, float]:
    """Bonus points from the kinds of names in the message."""
    kinds = [main_kind(m["kinds"]) for m in found["mentions"]]  # "Prost" -> driver, "McLaren" -> team
    # a pronoun refers to a driver / team from earlier in the chat ("how many points did HE score")
    n_drivers = kinds.count("driver") or int(found["driver_pronoun"])
    has_team = "constructor" in kinds or (found["team_pronoun"] and not n_drivers)
    has_circuit = "circuit" in kinds
    has_race = "race" in kinds
    years = found["years"]
    single_year = years["year_from"] is not None and years["year_from"] == years["year_to"]
    hints = {i: 0.0 for i in KEYWORDS}
    if n_drivers >= 2:
        hints["head_to_head"] += 3
    if n_drivers >= 1 and has_circuit and not has_race and not single_year:
        hints["driver_circuit_record"] += 3
    if n_drivers == 1 and not has_circuit and not has_race:
        hints["driver_season_stats"] += 2
    if has_team and n_drivers == 0:
        hints["constructor_performance"] += 3
    if has_race or (has_circuit and single_year and n_drivers == 0):
        hints["race_result"] += 2
        hints["pit_stops"] += 0.5
        hints["qualifying_grid"] += 0.5
    if has_circuit and n_drivers == 0 and not has_team and not single_year:
        hints["circuit_info"] += 2
    if years["year_from"] is not None and not (n_drivers or has_team or has_circuit or has_race):
        hints["season_history"] += 2
    if n_drivers >= 1 and (has_race or has_circuit) and (found["grid"] is not None):
        hints["podium_prediction"] += 1.5
    return hints


def classify_rules(text: str, found: dict | None = None) -> dict:
    """{"intent", "score", "status", "scores", "reason"}; status is "ok" or "clarify"."""
    found = found or find_entities(text)
    reason = out_of_scope_signal(text, found)
    if reason:
        return {"intent": "out_of_scope", "score": 1.0, "status": "ok", "scores": {}, "reason": reason}

    kw = keyword_scores(found["masked"])
    hints = entity_hints(found)
    # an entity hint only counts for an intent whose question words also appear,
    # so names alone never decide the question type.
    scores = {i: kw[i] + (hints[i] if kw[i] > 0 else 0) for i in KEYWORDS}
    best = max(PRIORITY, key=lambda i: (scores[i], -PRIORITY.index(i)))
    if scores[best] <= 0 or max(kw.values()) == 0:
        return {"intent": best if scores[best] > 0 else None, "score": 0.0, "status": "clarify",
                "scores": scores, "reason": "no intent keywords"}
    ranked = sorted(scores.values(), reverse=True)
    confidence = ranked[0] / (ranked[0] + ranked[1]) if ranked[0] + ranked[1] > 0 else 0.0
    return {"intent": best, "score": round(confidence, 3), "status": "ok", "scores": scores,
            "reason": "keywords + entity hints"}


def has_intent_keywords(text: str, found: dict | None = None) -> bool:
    """True if the message names a question type (used by follow-up detection)."""
    found = found or find_entities(text)
    return max(keyword_scores(found["masked"]).values()) > 0
