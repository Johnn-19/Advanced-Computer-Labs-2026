"""
Milestone 2 - Formula 1 Knowledge Graph builder.

Reads the 9 F1 CSV files from the same directory as this script and builds the
Knowledge Graph in Neo4j following the exact schema of the milestone brief.

- Credentials are read from config.txt (same directory) by key: URI, USERNAME,
  PASSWORD, and optionally DATABASE. No database name is hardcoded: if
  config.txt has no DATABASE line, the server's default database is used.
- Missing values (the literal \\N and empty cells) are never stored: the
  property is simply omitted from the node.
- Every node and relationship is written with MERGE on a uniqueness-constrained
  id, so re-running the script never creates duplicates.
- Parent nodes (Season, Circuit, Driver, Constructor, Status, Race) are loaded
  before the fact nodes (Result, Qualifying, PitStop) that link to them.
"""

import csv
import os

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 2000


# --------------------------------------------------------------------------- #
# Configuration and CSV helpers
# --------------------------------------------------------------------------- #
def read_config(path=os.path.join(BASE_DIR, "config.txt")):
    """Parse KEY=VALUE lines into a dict (values are read by key, not line)."""
    config = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    return config


def read_csv(name):
    """Read a CSV as a list of dicts, all values kept as raw strings."""
    with open(os.path.join(BASE_DIR, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def missing(value):
    return value is None or value.strip() in ("", "\\N")


def to_int(value):
    return None if missing(value) else int(float(value))


def to_float(value):
    return None if missing(value) else float(value)


def to_str(value):
    return None if missing(value) else value


def props(**kwargs):
    """Build a property map, dropping missing (None) values entirely."""
    return {k: v for k, v in kwargs.items() if v is not None}


def batches(rows, size=BATCH_SIZE):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


# --------------------------------------------------------------------------- #
# Row builders: CSV row -> {"id": ..., "props": {...}, <foreign keys>}
# --------------------------------------------------------------------------- #
def season_rows():
    return [{"id": to_int(r["year"]), "props": props(year=to_int(r["year"]))}
            for r in read_csv("seasons.csv")]


def circuit_rows():
    return [{
        "id": to_int(r["circuitId"]),
        "props": props(
            circuitId=to_int(r["circuitId"]),
            circuitRef=to_str(r["circuitRef"]),
            circuit_name=to_str(r["name"]),
            circuit_loc=to_str(r["location"]),
            circuit_country=to_str(r["country"]),
            lat=to_float(r["lat"]),
            lng=to_float(r["lng"]),
            alt=to_int(r["alt"]),
        ),
    } for r in read_csv("circuits.csv")]


def driver_rows():
    return [{
        "id": to_int(r["driverId"]),
        "dob": to_str(r["dob"]),
        "props": props(
            driverId=to_int(r["driverId"]),
            driverRef=to_str(r["driverRef"]),
            number=to_int(r["number"]),
            code=to_str(r["code"]),
            forename=to_str(r["forename"]),
            surname=to_str(r["surname"]),
            nationality=to_str(r["nationality"]),
        ),
    } for r in read_csv("drivers.csv")]


def constructor_rows():
    return [{
        "id": to_int(r["constructorId"]),
        "props": props(
            constructorId=to_int(r["constructorId"]),
            constructorRef=to_str(r["constructorRef"]),
            constructor_name=to_str(r["name"]),
            constructor_nationality=to_str(r["nationality"]),
        ),
    } for r in read_csv("constructors.csv")]


def status_rows():
    return [{
        "id": to_int(r["statusId"]),
        "props": props(statusId=to_int(r["statusId"]), status=to_str(r["status"])),
    } for r in read_csv("status.csv")]


def race_rows():
    return [{
        "id": to_int(r["raceId"]),
        "year": to_int(r["year"]),
        "circuitId": to_int(r["circuitId"]),
        "date": to_str(r["date"]),
        "props": props(
            raceId=to_int(r["raceId"]),
            year=to_int(r["year"]),
            round=to_int(r["round"]),
            name=to_str(r["name"]),
            time=to_str(r["time"]),
        ),
    } for r in read_csv("races.csv")]


def result_rows():
    return [{
        "id": to_int(r["resultId"]),
        "raceId": to_int(r["raceId"]),
        "driverId": to_int(r["driverId"]),
        "constructorId": to_int(r["constructorId"]),
        "statusId": to_int(r["statusId"]),
        "props": props(
            resultId=to_int(r["resultId"]),
            number=to_int(r["number"]),
            grid=to_int(r["grid"]),
            position=to_int(r["position"]),
            positionText=to_str(r["positionText"]),
            positionOrder=to_int(r["positionOrder"]),
            points=to_float(r["points"]),
            laps=to_int(r["laps"]),
            time=to_str(r["time"]),
            milliseconds=to_int(r["milliseconds"]),
            fastestLap=to_int(r["fastestLap"]),
            rank=to_int(r["rank"]),
            fastestLapTime=to_str(r["fastestLapTime"]),
            fastestLapSpeed=to_float(r["fastestLapSpeed"]),
        ),
    } for r in read_csv("results.csv")]


def qualifying_rows():
    return [{
        "id": to_int(r["qualifyId"]),
        "raceId": to_int(r["raceId"]),
        "driverId": to_int(r["driverId"]),
        "constructorId": to_int(r["constructorId"]),
        "props": props(
            qualifyId=to_int(r["qualifyId"]),
            number=to_int(r["number"]),
            position=to_int(r["position"]),
            q1=to_str(r["q1"]),
            q2=to_str(r["q2"]),
            q3=to_str(r["q3"]),
        ),
    } for r in read_csv("qualifying.csv")]


def pitstop_rows():
    rows = []
    for r in read_csv("pit_stops.csv"):
        event_id = f"{to_int(r['raceId'])}:{to_int(r['driverId'])}:{to_int(r['stop'])}"
        rows.append({
            "id": event_id,
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "props": props(
                eventId=event_id,
                stop=to_int(r["stop"]),
                lap=to_int(r["lap"]),
                time=to_str(r["time"]),
                duration=to_str(r["duration"]),
                milliseconds=to_int(r["milliseconds"]),
            ),
        })
    return rows


# --------------------------------------------------------------------------- #
# Cypher
# --------------------------------------------------------------------------- #
CONSTRAINTS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]

Q_SEASON = """
UNWIND $rows AS row
MERGE (s:Season {year: row.id})
SET s += row.props
"""

Q_CIRCUIT = """
UNWIND $rows AS row
MERGE (c:Circuit {circuitId: row.id})
SET c += row.props
"""

Q_DRIVER = """
UNWIND $rows AS row
MERGE (d:Driver {driverId: row.id})
SET d += row.props
FOREACH (_ IN CASE WHEN row.dob IS NULL THEN [] ELSE [1] END |
    SET d.dob = date(row.dob))
"""

Q_CONSTRUCTOR = """
UNWIND $rows AS row
MERGE (c:Constructor {constructorId: row.id})
SET c += row.props
"""

Q_STATUS = """
UNWIND $rows AS row
MERGE (s:Status {statusId: row.id})
SET s += row.props
"""

Q_RACE = """
UNWIND $rows AS row
MERGE (r:Race {raceId: row.id})
SET r += row.props
FOREACH (_ IN CASE WHEN row.date IS NULL THEN [] ELSE [1] END |
    SET r.date = date(row.date))
WITH r, row
MATCH (c:Circuit {circuitId: row.circuitId})
MATCH (s:Season {year: row.year})
MERGE (r)-[:AT_CIRCUIT]->(c)
MERGE (r)-[:IN_SEASON]->(s)
"""

Q_RESULT = """
UNWIND $rows AS row
MERGE (res:Result {resultId: row.id})
SET res += row.props
WITH res, row
MATCH (ra:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MATCH (st:Status {statusId: row.statusId})
MERGE (res)-[:FOR_RACE]->(ra)
MERGE (res)-[:BY_DRIVER]->(d)
MERGE (res)-[:FOR_CONSTRUCTOR]->(c)
MERGE (res)-[:HAS_STATUS]->(st)
"""

Q_QUALIFYING = """
UNWIND $rows AS row
MERGE (q:Qualifying {qualifyId: row.id})
SET q += row.props
WITH q, row
MATCH (ra:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MERGE (q)-[:FOR_RACE]->(ra)
MERGE (q)-[:BY_DRIVER]->(d)
MERGE (q)-[:FOR_CONSTRUCTOR]->(c)
"""

Q_PITSTOP = """
UNWIND $rows AS row
MERGE (p:PitStop {eventId: row.id})
SET p += row.props
WITH p, row
MATCH (ra:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MERGE (p)-[:FOR_RACE]->(ra)
MERGE (p)-[:BY_DRIVER]->(d)
"""

# Load order: parents first, then the facts that link to them.
STEPS = [
    ("Season", season_rows, Q_SEASON),
    ("Circuit", circuit_rows, Q_CIRCUIT),
    ("Driver", driver_rows, Q_DRIVER),
    ("Constructor", constructor_rows, Q_CONSTRUCTOR),
    ("Status", status_rows, Q_STATUS),
    ("Race", race_rows, Q_RACE),
    ("Result", result_rows, Q_RESULT),
    ("Qualifying", qualifying_rows, Q_QUALIFYING),
    ("PitStop", pitstop_rows, Q_PITSTOP),
]


def create_constraints(session):
    for label, key in CONSTRAINTS:
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_{key.lower()}_unique IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        )


def load(session, label, rows, query):
    for chunk in batches(rows):
        session.execute_write(lambda tx, c=chunk: tx.run(query, rows=c).consume())
    print(f"  {label:<12} {len(rows):>6} rows")


def main():
    config = read_config()
    driver = GraphDatabase.driver(
        config["URI"], auth=(config["USERNAME"], config["PASSWORD"])
    )
    try:
        driver.verify_connectivity()
        # Use the DATABASE key from config.txt if present; otherwise the
        # server's default database. No database name is hardcoded.
        database = config.get("DATABASE") or None
        with driver.session(database=database) as session:
            print("Creating constraints...")
            create_constraints(session)
            print("Loading nodes and relationships...")
            for label, builder, query in STEPS:
                load(session, label, builder(), query)

            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            print(f"Done. Nodes: {nodes} (expected 51113), "
                  f"relationships: {rels} (expected 163510)")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
