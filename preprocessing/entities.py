"""Entity extraction: turn a user message into exact knowledge-graph ids.

Pipeline position: user text -> **find_entities / extract** -> slots dict -> Cypher templates.

How it works (in one paragraph you can say in the evaluation):
    1. Dictionaries of every driver, constructor, circuit and race are loaded ONCE from the
       Neo4j graph and saved as a JSON snapshot (data/entity_dicts.json).
    2. Every name gets several *aliases* (full name, surname, driverRef, team short names,
       circuit city, ...), all normalised the same way (lowercase, no accents, "GP" -> "grand prix").
    3. The message is normalised the same way and scanned **longest phrase first**, so
       "Red Bull Ring" (circuit) wins over "Red Bull" (team) and "Lewis Hamilton" over "Lewis".
    4. Words that matched nothing get a small typo allowance (Levenshtein distance 1-2).
    5. Years and ranges are parsed with patterns ("before 2020" -> 1950..2019).
    6. extract() then decides which mention fills which slot for the given intent, narrows
       shared surnames using the season / team / other driver, and reports what is
       still missing or ambiguous so the pipeline can ask the user instead of guessing.

The output "slots" dict is the contract with Person 2 (see contracts/samples/slots.json).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from unidecode import unidecode

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = ROOT / "data" / "entity_dicts.json"

FIRST_YEAR, LAST_YEAR = 1950, 2024          # seasons covered by the graph

# Slot names shared with Person 2 (retrieval) and Person 3 (app). None = not mentioned.
SLOT_KEYS = ["driver_id", "driver2_id", "constructor_id", "circuit_id", "race_id",
             "year_from", "year_to", "race_name", "grid", "quali_pos"]


def empty_slots() -> dict:
    return {key: None for key in SLOT_KEYS}


# =====================================================================================
# 1. Dictionaries (loaded once from the graph, cached as a JSON snapshot)
# =====================================================================================
# Fixed read-only queries: no user text ever goes into them.
SNAPSHOT_QUERIES = {
    "drivers": """
        MATCH (d:Driver)
        OPTIONAL MATCH (d)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
        OPTIONAL MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
        RETURN d.driverId AS id, d.forename AS forename, d.surname AS surname,
               d.code AS code, d.driverRef AS ref, d.nationality AS nationality,
               collect(DISTINCT ra.year) AS years,
               collect(DISTINCT c.constructorId) AS constructors,
               count(DISTINCT ra) AS races
        ORDER BY id""",
    "constructors": """
        MATCH (c:Constructor)
        OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
        RETURN c.constructorId AS id, c.constructor_name AS name, c.constructorRef AS ref,
               collect(DISTINCT ra.year) AS years, count(r) AS entries
        ORDER BY id""",
    "circuits": """
        MATCH (ci:Circuit)
        OPTIONAL MATCH (ci)<-[:AT_CIRCUIT]-(ra:Race)
        RETURN ci.circuitId AS id, ci.circuit_name AS name, ci.circuitRef AS ref,
               ci.circuit_loc AS loc, ci.circuit_country AS country,
               collect(DISTINCT ra.year) AS years, count(ra) AS races
        ORDER BY id""",
    "races": """
        MATCH (ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
        RETURN ra.raceId AS id, ra.year AS year, ra.round AS round, ra.name AS name,
               toString(ra.date) AS date, ci.circuitId AS circuit_id
        ORDER BY id
        LIMIT 5000""",
}


def build_snapshot(path: Path = SNAPSHOT_PATH) -> dict:
    """Query the graph once and save the dictionaries (run with --refresh)."""
    from retrieval.graph import run_query  # imported here so offline use needs no Neo4j

    snapshot = {name: run_query(cypher) for name, cypher in SNAPSHOT_QUERIES.items()}
    for group in ("drivers", "constructors", "circuits"):
        for row in snapshot[group]:
            row["years"] = sorted(row["years"])
    for row in snapshot["drivers"]:
        row["constructors"] = sorted(row["constructors"])
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=0), encoding="utf-8")
    return snapshot


def load_snapshot(refresh: bool = False) -> dict:
    if refresh or not SNAPSHOT_PATH.exists():
        return build_snapshot()
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


# =====================================================================================
# 2. Normalisation and tokens
# =====================================================================================
def tokenize(text: str) -> list[tuple[str, str]]:
    """Split text into (normalised, original) tokens.

    Normalised = lowercase, accents removed (Pérez -> perez), possessive 's dropped,
    hyphens split (Spa-Francorchamps -> spa francorchamps), "GP" -> "grand prix".
    The original word is kept so we can check capitalisation (see COMMON_WORDS).
    """
    tokens = []
    for match in re.finditer(r"[^\W_]+(?:['’][^\W_]+)*", text):
        original = match.group(0)
        norm = unidecode(original).lower()
        norm = re.sub(r"['’]s$", "", norm).replace("'", "").replace("’", "")
        for part in re.findall(r"[a-z0-9]+", norm):
            if part in ("gp", "gps"):
                tokens += [("grand", original), ("prix", original)]
            elif part == "grands":
                tokens.append(("grand", original))
            else:
                tokens.append((part, original))
    return tokens


def norm_phrase(text: str) -> str:
    return " ".join(norm for norm, _ in tokenize(text))


# =====================================================================================
# 3. Hand-made aliases (things the graph does not store)
# =====================================================================================
# Constructor short names and compact spellings -> constructorId
CONSTRUCTOR_ALIASES = {
    "redbull": 9, "red bull racing": 9, "rbr": 9, "red bulls": 9,
    "mercedes amg": 131, "mercedesamg": 131, "merc": 131, "amg": 131, "mercedes benz": 131,
    "scuderia ferrari": 6, "the scuderia": 6,
    "alpha tauri": 213, "toro roso": 5, "str": 5,
    "visa cash app rb": 215, "racing bulls": 215, "vcarb": 215,
    "haas": 210, "alpine": 214, "aston": 117, "force india": 10, "kick sauber": 15,
    "alfa": 51, "mclaren mercedes": 1, "williams racing": 3,
}

# Circuit nicknames / cities -> circuitId. These override automatic aliases.
CIRCUIT_ALIASES = {
    "cota": 69, "austin": 69, "circuit of the americas": 69,
    "barcelona": 4, "catalunya": 4, "catalonia": 4, "montmelo": 4,
    "spa": 13, "spa francorchamps": 13, "francorchamps": 13,
    "lusail": 78, "losail": 78, "qatar": 78,
    "abu dhabi": 24, "yas marina": 24, "yas": 24,
    "interlagos": 18, "sao paulo": 18,
    "imola": 21, "mexico city": 32, "hermanos rodriguez": 32,
    "montreal": 7, "melbourne": 1, "albert park": 1,
    "red bull ring": 70, "spielberg": 70, "osterreichring": 70, "a1 ring": 70,
    "las vegas": 80, "vegas": 80, "las vegas strip": 80,
    "paul ricard": 34, "le castellet": 34, "portimao": 75, "algarve": 75,
    "nurburgring": 20, "hockenheim": 10, "le mans": 54, "monte carlo": 6,
    "marina bay": 15, "singapore": 15, "zandvoort": 39, "suzuka": 22, "sakhir": 3,
}

# Race-name variants -> official race name in the graph
RACE_ALIASES = {
    "us grand prix": "United States Grand Prix", "usa grand prix": "United States Grand Prix",
    "american grand prix": "United States Grand Prix", "austin grand prix": "United States Grand Prix",
    "saudi grand prix": "Saudi Arabian Grand Prix", "vegas grand prix": "Las Vegas Grand Prix",
    "imola grand prix": "Emilia Romagna Grand Prix", "brazil grand prix": "Brazilian Grand Prix",
    "abu dhabi grand prix": "Abu Dhabi Grand Prix", "mexico grand prix": "Mexican Grand Prix",
    "70th anniversary": "70th Anniversary Grand Prix", "indy 500": "Indianapolis 500",
}

# Driver nicknames -> driverId (only unambiguous, widely used ones)
DRIVER_NICKNAMES = {
    "checo": 815, "schumi": 30, "kimi": 8, "seb": 20, "nando": 4,
    "lewis": 1, "lando": 846, "danny ric": 817, "the iceman": 8,
}

# Single words that are also surnames / team names but usually mean something else
# ("Driver", "Speed", "March"...). They only count as a name when written with a
# capital letter in the middle of a sentence.
COMMON_WORDS = {
    "driver", "speed", "force", "pace", "said", "may", "march", "south", "will", "long",
    "young", "rose", "hill", "hunt", "green", "brown", "black", "white", "love", "lovely",
    "ball", "bell", "cross", "craft", "hall", "hart", "sharp", "mass", "banks", "palm",
    "ward", "walker", "turner", "duke", "reed", "stuck", "miles", "grim", "gaze", "fry",
    "marsh", "crook", "cannon", "barber", "gamble", "brooks", "moss", "button", "stroll",
    "power", "king", "field", "gray", "hope", "major", "arrows", "shadow", "eagle", "wolf",
    "era", "life", "token", "spirit", "ram", "pacific", "james", "jean", "simon", "owen",
    "lucas", "oliver", "martin", "george", "lewis", "scott", "morgan", "driver", "tingle",
    "taylor", "carter", "fisher", "drake", "webb", "ide", "pic", "pon", "rol", "ruby",
    "bueno", "said", "chaves", "cruz", "crespo", "guerra", "serra", "pace", "lang", "rees",
    "lec", "ats", "brm", "osella", "trojan", "connew", "bell", "ashley", "wilds",
}

# Words of an ordinary F1 question: never typo-corrected into a name
STOP_WORDS = {
    "how", "many", "much", "what", "which", "who", "whom", "when", "where", "why", "did", "does",
    "do", "was", "were", "is", "are", "the", "a", "an", "and", "or", "of", "in", "at", "on", "for",
    "to", "from", "with", "by", "about", "his", "her", "their", "he", "she", "they", "them",
    "points", "point", "wins", "win", "won", "winner", "winners", "podium", "podiums", "race",
    "races", "raced", "racing", "season", "seasons", "year", "years", "driver", "drivers", "team",
    "teams", "constructor", "constructors", "circuit", "circuits", "track", "tracks", "grand",
    "prix", "pole", "poles", "position", "positions", "places", "place", "grid", "start",
    "starts", "starter", "starters", "started", "starting", "finish", "finished", "finishes", "finishing", "average",
    "fastest", "slowest", "stop", "stops", "pit", "pitstop", "pitstops", "qualifying", "qualified",
    "qualify", "champion", "championship", "title", "leader", "most", "more", "less", "least",
    "best", "worst", "better", "ahead", "behind", "often", "times", "between", "before", "after",
    "since", "until", "career", "total", "overall", "record", "history", "reliable", "reliability",
    "retired", "retirements", "mechanical", "changed", "switched", "moved", "gained", "lost",
    "predict", "prediction", "chance", "chances", "probability", "likely", "would", "could",
    "should", "will", "can", "get", "got", "have", "had", "has", "score", "scored", "scoring",
    "teammate", "teammates", "versus", "against", "compare", "compared", "hosted", "host", "held",
    "located", "location", "country", "city", "where", "first", "last", "second", "third",
    "every", "each", "per", "result", "results", "standings", "number", "there", "that", "this",
    "these", "those", "than", "then", "also", "only", "all", "time", "ever", "tell", "me",
    "show", "list", "give", "please", "formula", "one", "f1", "front", "row", "lap", "laps",
    "italy", "spain", "france", "germany", "britain", "england", "brazil", "japan", "canada",
    "austria", "belgium", "mexico", "usa", "america", "portugal", "argentina", "australia",
    "german", "british", "italian", "spanish", "french", "japanese", "brazilian", "belgian",
    "austrian", "dutch", "american", "mexican", "canadian", "australian", "hungarian",
    "monegasque", "finnish", "season's", "seasons", "classified", "entries", "entered",
    "drove", "drive", "driving", "finishers", "top", "three", "ten", "five", "rookie",
    "rookies", "calendar", "rounds", "round", "weather", "tyres", "tires", "sprint", "sprints",
    "salary", "contract", "about", "know", "like", "think", "much", "into", "over", "under",
}

PARTICLES = {"de", "da", "di", "van", "von", "der", "den", "la", "le", "del", "dos", "jr", "sr"}

# Words that ask for "all years" when no year is given
CAREER_WORDS = re.compile(r"\b(career|all time|ever|in total|overall|history|so far|lifetime)\b")
DRIVER_PRONOUNS = re.compile(r"\b(he|him|his|himself|she|her)\b")
TEAM_PRONOUNS = re.compile(r"\b(they|them|their|the team|that team|this team)\b")


# =====================================================================================
# 4. The entity index
# =====================================================================================
class EntityIndex:
    """All aliases -> candidate ids, plus the lookups extract() needs."""

    def __init__(self, snapshot: dict):
        self.drivers = {d["id"]: d for d in snapshot["drivers"]}
        self.constructors = {c["id"]: c for c in snapshot["constructors"]}
        self.circuits = {c["id"]: c for c in snapshot["circuits"]}
        self.races = {r["id"]: r for r in snapshot["races"]}

        # alias -> {"driver": {ids}, "constructor": {ids}, "circuit": {ids}, "race": {names}}
        self.alias: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
        self.codes: dict[str, set] = defaultdict(set)    # "HAM" -> {1}

        self.races_by_name_year = defaultdict(list)
        self.races_by_circuit_year = defaultdict(list)
        for race in self.races.values():
            self.races_by_name_year[(race["name"], race["year"])].append(race["id"])
            self.races_by_circuit_year[(race["circuit_id"], race["year"])].append(race["id"])
        # the circuit where each Grand Prix was held most often (British GP -> Silverstone)
        counts = defaultdict(Counter)
        for race in self.races.values():
            counts[race["name"]][race["circuit_id"]] += 1
        self.race_main_circuit = {name: c.most_common(1)[0][0] for name, c in counts.items()}

        self._add_driver_aliases()
        self._add_constructor_aliases()
        self._add_circuit_aliases()
        self._add_race_aliases()
        self.max_ngram = max(len(a.split()) for a in self.alias)
        # single-word aliases used for typo correction (guarded words excluded)
        self.fuzzy_pool = [a for a in self.alias if " " not in a and len(a) >= 4
                           and a not in COMMON_WORDS and a not in STOP_WORDS]

    # ---- builders -------------------------------------------------------------------
    def _add(self, alias: str, kind: str, value) -> None:
        alias = norm_phrase(alias)
        if alias:
            self.alias[alias][kind].add(value)

    def _add_driver_aliases(self) -> None:
        for d in self.drivers.values():
            self._add(f"{d['forename']} {d['surname']}", "driver", d["id"])
            self._add(d["surname"], "driver", d["id"])
            if d.get("ref"):
                self._add(d["ref"].replace("_", " "), "driver", d["id"])
            surname_tokens = norm_phrase(d["surname"]).split()
            core = [t for t in surname_tokens if t not in PARTICLES]
            if len(surname_tokens) > 1 and core and len(core[-1]) >= 4:
                self._add(core[-1], "driver", d["id"])             # "Piquet Jr." -> "piquet"
            if d.get("code"):
                self.codes[d["code"].upper()].add(d["id"])
        self._driver_aliases = set(self.alias)      # circuits may not reuse these words
        for nick, driver_id in DRIVER_NICKNAMES.items():
            self.alias[norm_phrase(nick)] = defaultdict(set, {"driver": {driver_id}})

    def _add_constructor_aliases(self) -> None:
        for c in self.constructors.values():
            self._add(c["name"], "constructor", c["id"])
            self._add(c["ref"].replace("_", " "), "constructor", c["id"])
            for suffix in (" f1 team", " racing", " team"):
                if c["name"].lower().endswith(suffix):
                    self._add(c["name"][: -len(suffix)], "constructor", c["id"])
        for alias, cid in CONSTRUCTOR_ALIASES.items():
            entry = self.alias[norm_phrase(alias)]
            entry["constructor"] = {cid}

    def _add_circuit_aliases(self) -> None:
        taken_by_people = set(self._driver_aliases)          # never let a circuit steal "villeneuve"
        country_count = Counter(c["country"] for c in self.circuits.values())
        loc_count = Counter(norm_phrase(c["loc"]) for c in self.circuits.values())
        for c in self.circuits.values():
            self._add(c["name"], "circuit", c["id"])
            for alias in (c["ref"].replace("_", " "), c["loc"]):
                a = norm_phrase(alias)
                if a and a not in taken_by_people and loc_count.get(a, 1) == 1:
                    self._add(a, "circuit", c["id"])
            # a country with exactly one circuit can stand for it ("Monaco", "Bahrain")
            if country_count[c["country"]] == 1 and norm_phrase(c["country"]) not in taken_by_people:
                self._add(c["country"], "circuit", c["id"])
            # "Silverstone Circuit" -> "silverstone", "Circuit de Monaco" -> "monaco"
            core = re.sub(r"\b(circuit|international|street|autodromo|autodrome|circuito|"
                          r"grand prix|speedway|raceway|de|di|del|do|of the|park)\b", " ",
                          norm_phrase(c["name"]))
            core = " ".join(core.split())
            if core and len(core) >= 4 and core not in taken_by_people:
                self._add(core, "circuit", c["id"])
        for alias, cid in CIRCUIT_ALIASES.items():
            entry = self.alias[norm_phrase(alias)]
            entry["circuit"] = {cid}

    def _add_race_aliases(self) -> None:
        for name in self.race_main_circuit:
            self._add(name, "race", name)
        for name, circuit_id in self.race_main_circuit.items():
            if name.endswith("Grand Prix"):          # "Germany Grand Prix" -> German Grand Prix
                variant = norm_phrase(f"{self.circuits[circuit_id]['country']} Grand Prix")
                if variant not in self.alias or "race" not in self.alias[variant]:
                    self._add(variant, "race", name)
        for alias, name in RACE_ALIASES.items():
            self.alias[norm_phrase(alias)]["race"] = {name}

    # ---- helpers used by extract() and the UI ---------------------------------------
    def driver_label(self, driver_id: int) -> str:
        d = self.drivers[driver_id]
        years = d["years"]
        span = f" ({years[0]}–{years[-1]})" if years else ""
        return f"{d['forename']} {d['surname']}{span}"

    def driver_name(self, driver_id: int) -> str:
        d = self.drivers[driver_id]
        return f"{d['forename']} {d['surname']}"

    def race_label(self, race_id: int) -> str:
        r = self.races[race_id]
        return f"{r['year']} {r['name']}"


_INDEX: EntityIndex | None = None


def get_index(refresh: bool = False) -> EntityIndex:
    """Build the index once per process (the app caches it with st.cache_resource)."""
    global _INDEX
    if _INDEX is None or refresh:
        _INDEX = EntityIndex(load_snapshot(refresh))
    return _INDEX


# =====================================================================================
# 5. Years, grid and other number patterns
# =====================================================================================
Y = r"((?:19|20)\d{2})"
YEAR_PATTERNS = [   # (regex on the normalised text, kind) -- order matters
    (rf"\bbetween {Y} and {Y}\b", "range"),
    (rf"\bfrom {Y} (?:to|until|till|through|thru) {Y}\b", "range"),
    (rf"\b{Y} (?:to|until|till|through|thru|and|vs|versus) {Y}\b", "range"),
    (rf"\b{Y} {Y}\b", "range"),                      # "2014-2021" (dash removed by tokenizer)
    (rf"\b(?:before|prior to|pre) {Y}\b", "before"),
    (rf"\b(?:until|up to|upto|through|till|thru|by) {Y}\b", "until"),
    (rf"\b(?:since|from) {Y}(?: onwards?| on)?\b", "since"),
    (rf"\b{Y} onwards?\b", "since"),
    (rf"\bafter {Y}\b", "after"),
    (rf"\b{Y}s\b", "decade"),
]


def parse_years(norm_text: str) -> dict:
    """Return {"year_from", "year_to", "years_mentioned", "out_of_range"}.

    "in 2022" -> 2022..2022 · "between 2014 and 2021" -> 2014..2021 · "before 2020" -> 1950..2019
    "since 2018" -> 2018..2024 · "after 2018" -> 2019..2024 · "the 2010s" -> 2010..2019
    """
    text = norm_text
    year_from = year_to = None
    mentioned = [int(y) for y in re.findall(rf"\b{Y}s?\b", text)]
    for pattern, kind in YEAR_PATTERNS:
        match = re.search(pattern, text)
        if not match:
            continue
        a = int(match.group(1))
        if kind == "range":
            b = int(match.group(2))
            year_from, year_to = min(a, b), max(a, b)
        elif kind == "before":
            year_from, year_to = FIRST_YEAR, a - 1
        elif kind == "until":
            year_from, year_to = FIRST_YEAR, a
        elif kind == "since":
            year_from, year_to = a, LAST_YEAR
        elif kind == "after":
            year_from, year_to = a + 1, LAST_YEAR
        elif kind == "decade":
            year_from, year_to = a, a + 9
        break
    if year_from is None and mentioned:
        year_from, year_to = min(mentioned), max(mentioned)   # one year, or "2020 and 2021"
    out_of_range = [y for y in mentioned if y < FIRST_YEAR or y > LAST_YEAR]
    if year_from is not None:                                # keep ranges inside the data
        year_from, year_to = max(year_from, FIRST_YEAR), min(year_to, LAST_YEAR)
        if year_from > year_to:                              # e.g. only "2025": nothing left
            year_from = year_to = None
    return {"year_from": year_from, "year_to": year_to,
            "years_mentioned": mentioned, "out_of_range": out_of_range}


POS = r"(?:p|position |pos )?(\d{1,2})(?:st|nd|rd|th)?"
GRID_PATTERNS = [
    rf"\b(?:from|starting|starts|start|started|starting from|grid|grid position|grid slot|lines up)"
    rf" (?:on |in |at )?(?:the grid )?{POS}\b",
    rf"\b{POS} on the grid\b",
]
QUALI_PATTERNS = [rf"\bqualif\w* (?:in |at |as |on )?{POS}\b", rf"\bquali {POS}\b"]


def parse_positions(norm_text: str) -> dict:
    """Pre-race values a user may state for a prediction: grid slot and qualifying position."""
    grid = quali = None
    if re.search(r"\bpit ?lane\b", norm_text):
        grid = 0                                      # graph convention: grid 0 = pit-lane start
    elif re.search(r"\b(from|on|starting on|starts on|starting from) pole\b", norm_text):
        grid = 1
    for pattern in GRID_PATTERNS:
        if grid is None and (m := re.search(pattern, norm_text)):
            grid = int(m.group(1))
    if re.search(r"\bqualif\w* on pole\b", norm_text):
        quali = 1
    for pattern in QUALI_PATTERNS:
        if quali is None and (m := re.search(pattern, norm_text)):
            quali = int(m.group(1))
    if grid is not None and not 0 <= grid <= 34:      # 34 = largest field in the data
        grid = None
    if quali is not None and not 1 <= quali <= 34:
        quali = None
    return {"grid": grid, "quali_pos": quali}


# =====================================================================================
# 6. find_entities: intent-independent scan of the message
# =====================================================================================
TAGS = {"driver": "<driver>", "constructor": "<team>", "circuit": "<circuit>", "race": "<race>",
        "year": "<year>"}
# Stand-in names for the embedding classifier: a natural sentence ("how many points did
# ferrari score in 2020") embeds far better than tags ("... <team> ... <year>"):
# leave-one-out accuracy on the examples 67% -> 81% (eval/embed_design_experiment.py).
STAND_INS = {"<driver>": "hamilton", "<team>": "ferrari", "<circuit>": "monza",
             "<race>": "italian grand prix", "<year>": "2020"}


def main_kind(kinds: dict) -> str:
    """The most likely meaning of a mention, used for masking and as a default.

    Race and circuit names win; for a word that is both a team and a driver we compare how
    prominent each is: McLaren the team (~950 races) beats Bruce McLaren (~100 starts), but
    Alain Prost (202 starts) beats the Prost team (~83 races).
    """
    for kind in ("race", "circuit"):
        if kind in kinds:
            return kind
    if "constructor" in kinds and "driver" in kinds:
        index = get_index()
        driver_starts = max(index.drivers[i]["races"] for i in kinds["driver"])
        team_races = max(index.constructors[i]["entries"] for i in kinds["constructor"]) / 2
        return "driver" if driver_starts > team_races else "constructor"
    return next(iter(kinds))


def _allowed_typos(a: str, b: str) -> int:
    return 1 if max(len(a), len(b)) <= 7 else 2


def find_entities(text: str) -> dict:
    """Scan a message for every name, year and stated position.

    Returns a dict with:
      mentions : list of {"text", "span", "kinds": {kind: [ids or names]}, "how"}
      years    : output of parse_years
      grid, quali_pos, career, driver_pronoun, team_pronoun
      masked   : the message with names replaced by tags (<driver>, <year>, ...)
                 -> used by both intent classifiers
      norm     : normalised text
    """
    index = get_index()
    tokens = tokenize(text)
    norms = [t[0] for t in tokens]
    norm_text = " ".join(norms)
    taken = [False] * len(tokens)
    mentions = []

    # (a) exact aliases, longest phrase first
    for n in range(min(index.max_ngram, len(tokens)), 0, -1):
        for i in range(len(tokens) - n + 1):
            if any(taken[i:i + n]):
                continue
            phrase = " ".join(norms[i:i + n])
            if phrase not in index.alias:
                continue
            if n == 1 and phrase in COMMON_WORDS:
                original = tokens[i][1]
                if not (original[:1].isupper() and i > 0):    # "driver" vs "Driver"
                    continue
            kinds = {k: sorted(v) for k, v in index.alias[phrase].items() if v}
            if not kinds:
                continue
            mentions.append({"text": " ".join(tokens[j][1] for j in range(i, i + n)),
                             "span": (i, i + n), "kinds": kinds, "how": "exact"})
            for j in range(i, i + n):
                taken[j] = True

    # (b) three-letter driver codes written in capitals ("HAM", "VER") if unique
    for i, (norm, original) in enumerate(tokens):
        if not taken[i] and len(original) == 3 and original.isupper():
            ids = index.codes.get(original)
            if ids and len(ids) == 1:
                mentions.append({"text": original, "span": (i, i + 1),
                                 "kinds": {"driver": sorted(ids)}, "how": "code"})
                taken[i] = True

    # (c) typo tolerance for leftover words (one typo in short names, two in long ones)
    for i, (norm, original) in enumerate(tokens):
        if taken[i] or len(norm) < 5 or norm.isdigit() or norm in STOP_WORDS or norm in COMMON_WORDS:
            continue
        best = process.extract(norm, index.fuzzy_pool, scorer=Levenshtein.distance,
                               limit=5, score_cutoff=2)
        best = [(alias, dist) for alias, dist, _ in best if dist <= _allowed_typos(norm, alias)]
        if not best:
            continue
        min_dist = min(d for _, d in best)
        kinds = defaultdict(set)
        for alias, dist in best:
            if dist == min_dist:
                for kind, values in index.alias[alias].items():
                    kinds[kind] |= values
        mentions.append({"text": original, "span": (i, i + 1),
                         "kinds": {k: sorted(v) for k, v in kinds.items() if v},
                         "how": f"typo->{best[0][0]}"})
        taken[i] = True

    mentions.sort(key=lambda m: m["span"][0])

    # (d) two names side by side for the SAME driver ("Checo Pérez" = nickname + surname)
    #     are one mention, so the classifiers do not see two drivers (head-to-head shape).
    merged: list[dict] = []
    for m in mentions:
        prev = merged[-1] if merged else None
        if (prev and prev["span"][1] == m["span"][0] and set(prev["kinds"]) == {"driver"}
                and set(m["kinds"]) == {"driver"} and len(m["kinds"]["driver"]) == 1
                and prev["kinds"]["driver"] == m["kinds"]["driver"]):
            prev["text"] += " " + m["text"]
            prev["span"] = (prev["span"][0], m["span"][1])
            continue
        merged.append(m)
    mentions = merged

    # masked text for the classifiers: names -> tags, years -> <year>
    masked_tokens = list(norms)
    for m in mentions:
        start, end = m["span"]
        masked_tokens[start] = TAGS[main_kind(m["kinds"])]
        for j in range(start + 1, end):
            masked_tokens[j] = ""
    for i, tok in enumerate(masked_tokens):
        if re.fullmatch(rf"{Y}s?", tok):
            masked_tokens[i] = TAGS["year"]
    masked = " ".join(t for t in masked_tokens if t)
    canonical = " ".join(STAND_INS.get(t, t) for t in masked.split())

    years = parse_years(norm_text)
    positions = parse_positions(norm_text)
    return {
        "mentions": mentions,
        "years": years,
        "grid": positions["grid"],
        "quali_pos": positions["quali_pos"],
        "career": bool(CAREER_WORDS.search(norm_text)),
        "driver_pronoun": bool(DRIVER_PRONOUNS.search(norm_text)),
        "team_pronoun": bool(TEAM_PRONOUNS.search(norm_text)),
        "masked": masked,            # tags, used by the rule-based classifier
        "canonical": canonical,      # stand-in names, used by the embedding classifier
        "norm": norm_text,
    }


# =====================================================================================
# 7. extract: fill the slots an intent needs
# =====================================================================================
# Required slots per intent; a list of alternatives (any one alternative is enough).
# "season" means year_from + year_to. Agreed with Person 2 (contracts/required_slots.json).
REQUIRED = {
    "driver_season_stats": [["driver_id", "season"]],
    "driver_circuit_record": [["driver_id", "circuit_id"]],
    "constructor_performance": [["constructor_id", "season"]],
    "head_to_head": [["driver_id", "driver2_id"]],
    "race_result": [["race_id"]],
    "qualifying_grid": [["race_id"], ["driver_id", "season"]],
    "pit_stops": [["race_id"]],
    "season_history": [["season"]],
    "circuit_info": [["circuit_id"]],
    "front_row_conversion": [["circuit_id"]],
    "podium_prediction": [["driver_id", "race_id"]],
    "out_of_scope": [[]],
}
INTENTS = list(REQUIRED)

DRIVER_INTENTS = {"driver_season_stats", "driver_circuit_record", "head_to_head",
                  "qualifying_grid", "pit_stops", "podium_prediction", "race_result"}
CIRCUIT_INTENTS = {"driver_circuit_record", "circuit_info", "front_row_conversion"}
RACE_INTENTS = {"race_result", "qualifying_grid", "pit_stops", "podium_prediction"}
SEASON_INTENTS = {"driver_season_stats", "constructor_performance", "season_history",
                  "qualifying_grid", "pit_stops"}

FRIENDLY = {"driver_id": "driver", "driver2_id": "second driver", "constructor_id": "constructor",
            "circuit_id": "circuit", "race_id": "race", "season": "season"}


def has_slot(slots: dict, key: str) -> bool:
    if key == "season":
        return slots.get("year_from") is not None and slots.get("year_to") is not None
    return slots.get(key) is not None


def missing_keys(intent: str, slots: dict) -> list[str]:
    """Required slot keys still empty, e.g. ["driver_id", "season"]; [] = template can run."""
    best_alt, best_key = [], None
    for alt in REQUIRED.get(intent, [[]]):
        missing = [k for k in alt if not has_slot(slots, k)]
        if not missing:
            return []
        # prefer the alternative the user already half-filled ("poles for Hamilton" -> season)
        key = (-(len(alt) - len(missing)), len(missing))
        if best_key is None or key < best_key:
            best_alt, best_key = missing, key
    return best_alt


def missing_for(intent: str, slots: dict) -> list[str]:
    """Readable names of the missing slots ("driver", "season", "race year", ...)."""
    names = []
    for k in missing_keys(intent, slots):
        if k == "race_id" and (slots.get("race_name") or slots.get("circuit_id")):
            names.append("race year")             # we know the Grand Prix, not the year
        else:
            names.append(FRIENDLY[k])
    return names


def resolve_race(name: str | None = None, circuit_id: int | None = None,
                 year: int | None = None) -> tuple[int | None, list[int]]:
    """(race_id, candidates). race_id is None when zero or several races match."""
    index = get_index()
    if year is None:
        return None, []
    ids = []
    if name:
        ids = index.races_by_name_year.get((name, year), [])
        if not ids:          # renamed GP at the same circuit (Brazilian -> São Paulo GP)
            main = index.race_main_circuit.get(name)
            ids = index.races_by_circuit_year.get((main, year), []) if main else []
    elif circuit_id is not None:
        ids = index.races_by_circuit_year.get((circuit_id, year), [])
    if len(ids) == 1:
        return ids[0], ids
    return None, list(ids)


def _years_overlap(years: list[int], year_from, year_to) -> bool:
    return any(year_from <= y <= year_to for y in years)


def narrow_drivers(candidates: list[int], year_from=None, year_to=None,
                   constructor_id=None, other_ids=()) -> tuple[list[int], str | None]:
    """Shrink a shared surname to one driver using the context, else keep all for a question.

    Filters, each applied only if it leaves at least one candidate:
      1. raced in the asked season(s)       ("Verstappen in 2021" -> Max)
      2. drove for the mentioned team       ("Schumacher at Haas" -> Mick)
      3. career overlaps the other driver   ("Hamilton vs Rosberg" -> Nico)
      4. one famous name: >= 5x the starts of every namesake ("Hamilton" -> Lewis, not Duncan)
    """
    index = get_index()
    cands = list(dict.fromkeys(candidates))
    note = None
    if len(cands) > 1 and year_from is not None:
        kept = [c for c in cands if _years_overlap(index.drivers[c]["years"], year_from, year_to)]
        cands = kept or cands
    if len(cands) > 1 and constructor_id is not None:
        kept = [c for c in cands if constructor_id in index.drivers[c]["constructors"]]
        cands = kept or cands
    if len(cands) > 1 and other_ids:
        def overlaps(c):
            years = set(index.drivers[c]["years"])
            return all(years & set(index.drivers[o]["years"]) for o in other_ids)
        kept = [c for c in cands if overlaps(c)]
        cands = kept or cands
    if len(cands) > 1:
        ranked = sorted(cands, key=lambda c: index.drivers[c]["races"], reverse=True)
        top, others = ranked[0], ranked[1:]
        if all(index.drivers[top]["races"] >= 5 * max(index.drivers[o]["races"], 1) for o in others):
            note = (f"assumed {index.driver_name(top)} (namesakes have far fewer starts: "
                    + ", ".join(index.driver_name(o) for o in others) + ")")
            cands = [top]
    return cands, note


def _pick_most_active(ids: list[int], table: dict, size_key: str, year_from, year_to) -> int:
    """For teams / circuits sharing a name: prefer one active in the asked years, then the biggest."""
    if year_from is not None:
        kept = [i for i in ids if _years_overlap(table[i]["years"], year_from, year_to)]
        ids = kept or ids
    return max(ids, key=lambda i: table[i][size_key])


def extract(text: str, intent: str, found: dict | None = None) -> dict:
    """Fill the slots the intent needs from one message.

    Returns {"slots": {...}, "missing": [...], "ambiguous": {slot: [{"id", "label"}]},
             "notes": [...], "flags": {"race_not_found": bool, "out_of_range": [...],
             "driver_pronoun": bool, "team_pronoun": bool}}
    """
    index = get_index()
    found = found or find_entities(text)
    slots = empty_slots()
    ambiguous: dict[str, list] = {}
    notes: list[str] = []
    flags = {"race_not_found": False, "out_of_range": found["years"]["out_of_range"],
             "driver_pronoun": found["driver_pronoun"], "team_pronoun": found["team_pronoun"]}

    # --- seasons --------------------------------------------------------------------
    year_from, year_to = found["years"]["year_from"], found["years"]["year_to"]
    if year_from is None and found["career"] and intent in SEASON_INTENTS:
        year_from, year_to = FIRST_YEAR, LAST_YEAR
        notes.append("career / all-time question -> seasons 1950-2024")
    slots["year_from"], slots["year_to"] = year_from, year_to

    # --- decide the type of each mention ----------------------------------------------
    need_drivers = 2 if intent == "head_to_head" else (1 if intent in DRIVER_INTENTS else 0)
    plain_driver_mentions = sum(1 for m in found["mentions"] if set(m["kinds"]) == {"driver"})
    driver_mentions, constructor_ids, circuit_ids, race_names = [], [], [], []
    for m in found["mentions"]:
        kinds = m["kinds"]
        if m["how"].startswith("typo"):
            notes.append(f"'{m['text']}' read as '{m['how'][6:]}' (typo correction)")
        if "race" in kinds:
            race_names.append(kinds["race"][0])
            continue
        choice = None
        if len(kinds) == 1:
            choice = next(iter(kinds))
        else:   # e.g. "Williams" = team or driver, "Gilles Villeneuve" = driver or circuit
            wants_driver = (intent in DRIVER_INTENTS and intent != "race_result"
                            and plain_driver_mentions + len(driver_mentions) < need_drivers)
            if "driver" in kinds and wants_driver:
                choice = "driver"
            elif "circuit" in kinds and (intent in CIRCUIT_INTENTS or intent in RACE_INTENTS):
                choice = "circuit"
            elif "constructor" in kinds and intent == "constructor_performance":
                choice = "constructor"
            elif "driver" in kinds and not wants_driver and "constructor" in kinds:
                choice = "constructor"     # drivers already found -> "at McLaren" is the team
            else:
                choice = main_kind(kinds)
        if choice == "driver":
            driver_mentions.append(m)
        elif choice == "constructor":
            constructor_ids.append(kinds["constructor"])
        elif choice == "circuit":
            circuit_ids.append(kinds["circuit"])

    # --- constructor (teams sharing a name: Lotus...) -------------------------------------
    if constructor_ids:
        slots["constructor_id"] = _pick_most_active(constructor_ids[0], index.constructors,
                                                    "entries", year_from, year_to)

    # --- circuit ------------------------------------------------------------------------
    if circuit_ids:
        slots["circuit_id"] = _pick_most_active(circuit_ids[0], index.circuits,
                                                "races", year_from, year_to)

    # --- drivers: narrow shared surnames, ask if still several ----------------------------
    resolved, pending = [], []
    for m in driver_mentions:
        cands, note = narrow_drivers(m["kinds"]["driver"], year_from, year_to, slots["constructor_id"])
        if note:
            notes.append(note)
        (resolved if len(cands) == 1 else pending).append((m, cands))
    final = []
    for m, cands in resolved + pending:
        if len(cands) > 1:     # second chance: overlap with the drivers already known
            others = [c[0] for _, c in resolved if len(c) == 1]
            cands, note = narrow_drivers(cands, year_from, year_to, slots["constructor_id"], others)
            if note:
                notes.append(note)
        final.append((m["span"][0], m, cands))
    final.sort(key=lambda x: x[0])                       # keep the order of the sentence
    seen = []                                            # one entry per filled driver slot
    for _, m, cands in final:
        if len(cands) == 1 and cands[0] in seen:          # "Lewis Hamilton ... Hamilton"
            continue
        if len(seen) >= 2:                                # at most two drivers per question
            break
        slot = "driver_id" if not seen else "driver2_id"
        if len(cands) == 1:
            slots[slot] = cands[0]
        else:
            ambiguous[slot] = [{"id": c, "label": index.driver_label(c)} for c in cands]
            slots[slot] = None
        seen.append(cands[0] if len(cands) == 1 else tuple(cands))

    # --- race: GP name + year, or circuit + year ---------------------------------------
    single_year = year_from if (year_from is not None and year_from == year_to) else None
    if race_names:
        slots["race_name"] = race_names[0]
        if intent in CIRCUIT_INTENTS and slots["circuit_id"] is None:
            slots["circuit_id"] = index.race_main_circuit.get(race_names[0])
    if intent in RACE_INTENTS and single_year is not None and (race_names or slots["circuit_id"]):
        race_id, cands = resolve_race(slots["race_name"],
                                      None if slots["race_name"] else slots["circuit_id"],
                                      single_year)
        if race_id is not None:
            slots["race_id"] = race_id
        elif cands:      # e.g. Red Bull Ring 2020 hosted the Austrian AND the Styrian GP
            ambiguous["race_id"] = [{"id": r, "label": index.race_label(r)} for r in cands]
        elif not flags["out_of_range"]:
            flags["race_not_found"] = True
            notes.append("no such race in the graph for that year")

    # --- stated pre-race values (only used by the prediction view) ----------------------
    if intent == "podium_prediction":
        slots["grid"], slots["quali_pos"] = found["grid"], found["quali_pos"]

    missing = [] if intent == "out_of_scope" else missing_for(intent, slots)
    # an ambiguous slot is not "missing": we ask "which one?" instead of "which driver?"
    missing = [x for x in missing if not (x == "driver" and "driver_id" in ambiguous)
               and not (x == "second driver" and "driver2_id" in ambiguous)
               and not (x in ("race", "race year")
                        and ("race_id" in ambiguous or flags["race_not_found"]))]
    return {"slots": slots, "missing": missing, "ambiguous": ambiguous,
            "notes": notes, "flags": flags}


# =====================================================================================
# 8. Labels for the UI (entity cache panel, clarification questions)
# =====================================================================================
def slot_labels(slots: dict) -> dict:
    """Readable version of the slots: {"driver": "Charles Leclerc (#844)", "season": "2022"}."""
    index = get_index()
    out = {}
    if slots.get("driver_id") is not None:
        out["driver"] = f"{index.driver_name(slots['driver_id'])} (#{slots['driver_id']})"
    if slots.get("driver2_id") is not None:
        out["driver 2"] = f"{index.driver_name(slots['driver2_id'])} (#{slots['driver2_id']})"
    if slots.get("constructor_id") is not None:
        c = index.constructors[slots["constructor_id"]]
        out["constructor"] = f"{c['name']} (#{c['id']})"
    if slots.get("circuit_id") is not None:
        c = index.circuits[slots["circuit_id"]]
        out["circuit"] = f"{c['name']}, {c['loc']} (#{c['id']})"
    if slots.get("race_id") is not None:
        out["race"] = f"{index.race_label(slots['race_id'])} (#{slots['race_id']})"
    elif slots.get("race_name"):
        out["race"] = slots["race_name"]
    yf, yt = slots.get("year_from"), slots.get("year_to")
    if yf is not None:
        out["season"] = str(yf) if yf == yt else f"{yf}–{yt}"
    if slots.get("grid") is not None:
        out["grid"] = "pit lane" if slots["grid"] == 0 else f"P{slots['grid']}"
    if slots.get("quali_pos") is not None:
        out["qualifying"] = f"P{slots['quali_pos']}"
    return out


if __name__ == "__main__":
    # python -m preprocessing.entities --refresh      rebuild data/entity_dicts.json from Neo4j
    # python -m preprocessing.entities "text" intent  quick manual test
    if "--refresh" in sys.argv:
        snap = build_snapshot()
        print({k: len(v) for k, v in snap.items()}, "->", SNAPSHOT_PATH)
    else:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        msg = args[0] if args else "How many podiums did Leclerc get in 2022?"
        intent_arg = args[1] if len(args) > 1 else "driver_season_stats"
        res = extract(msg, intent_arg)
        print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
        print(slot_labels(res["slots"]))
