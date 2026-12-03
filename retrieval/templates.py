"""Read-only Cypher templates for Milestone 3."""

from retrieval import history_queries as extra
from retrieval.subgraphs import build_head_to_head_graph, build_race_podium_graph

# Entity extraction resolves the name to a driver ID before this query runs.
# The pattern follows Driver <- Result -> Race -> Season. The season filter
# includes both endpoints, so the same query handles one year or a range.
# Wins and podiums use the official Result.position property. A missing
# position does not contribute to either count.
# Historical shared drives can have multiple Result nodes per driver and race.
# Count races distinctly and sum the credited points on the Result nodes.
DRIVER_SEASON_STATS = """
MATCH (driver:Driver {driverId: $driver_id})
      <-[:BY_DRIVER]-(result:Result)
      -[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(season:Season)
WHERE season.year >= $year_from AND season.year <= $year_to
WITH driver, race, sum(result.points) AS race_points,
     min(result.positionOrder) AS finish_order,
     max(CASE WHEN result.position = 1 THEN 1 ELSE 0 END) AS won,
     max(CASE WHEN result.position <= 3 THEN 1 ELSE 0 END) AS podium
RETURN driver.forename + ' ' + driver.surname AS Driver,
       count(race) AS Races, sum(race_points) AS Points,
       sum(won) AS Wins, sum(podium) AS Podiums,
       round(avg(finish_order), 2) AS Avg_Finish
"""

# Race carries the year directly, so circuit history needs no extra Season hop.
# Explicit null parameters leave either endpoint open. The router maps "before
# 2020" to year_to=2019 because the template's year filters are inclusive.
# Follow the Milestone 2 start definition and collapse shared drives by race.
# Each retained race contributes one start and at most one win or podium.
# For shared drives, the best recorded finish order represents the race in
# the average. Retirements with a finish order still contribute to it.
DRIVER_CIRCUIT_RECORD = """
MATCH (driver:Driver {driverId: $driver_id})
      <-[:BY_DRIVER]-(result:Result)-[:FOR_RACE]->(race:Race)
      -[:AT_CIRCUIT]->(circuit:Circuit {circuitId: $circuit_id})
MATCH (result)-[:HAS_STATUS]->(status:Status)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
  AND NOT status.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
WITH driver, circuit, race,
     min(result.positionOrder) AS finish_order,
     max(CASE WHEN result.position = 1 THEN 1 ELSE 0 END) AS won,
     max(CASE WHEN result.position <= 3 THEN 1 ELSE 0 END) AS podium
RETURN driver.forename + ' ' + driver.surname AS Driver,
       circuit.circuit_name AS Circuit,
       count(race) AS Starts,
       sum(won) AS Wins,
       sum(podium) AS Podiums,
       round(avg(finish_order), 2) AS Avg_Finish
"""


# Use the official classified position. More than one driver can share a
# historical podium place, so do not limit the query to three result records.
# Include the original IDs so the UI can draw the same facts without a second query.
RACE_RESULT = """
MATCH (race:Race {raceId: $race_id})-[:AT_CIRCUIT]->(circuit:Circuit)
MATCH (race)<-[:FOR_RACE]-(result:Result)-[:BY_DRIVER]->(driver:Driver)
MATCH (result)-[:FOR_CONSTRUCTOR]->(constructor:Constructor)
WHERE result.position IN [1, 2, 3]
RETURN race.name AS Race,
       race.year AS Year,
       toString(race.date) AS Date,
       circuit.circuit_name AS Circuit,
       result.position AS Position,
       driver.forename + ' ' + driver.surname AS Driver,
       constructor.constructor_name AS Constructor,
       result.grid AS Grid,
       result.points AS Points,
       race.raceId AS Race_ID,
       circuit.circuitId AS Circuit_ID,
       result.resultId AS Result_ID,
       driver.driverId AS Driver_ID,
       constructor.constructorId AS Constructor_ID
ORDER BY Position, Result_ID
LIMIT 20
"""


# These queries start from matching results. No matching results means no row.
# A driver who raced but never reached the podium gets a row with Podiums = 0.
# The registry tells the runner which slots a template accepts. The scope
# note travels with the result so the UI can explain what the points cover.
TEMPLATES = {
    "race_result": {
        "cypher": RACE_RESULT,
        "required_slots": ("race_id",),
        "scope": (
            "Official Grand Prix podium from the archived race results. "
            "Shared drives can have more than one driver in the same position."
        ),
        "graph_builder": build_race_podium_graph,
    },
    "driver_season_stats": {
        "cypher": DRIVER_SEASON_STATS,
        "required_slots": ("driver_id", "year_from", "year_to"),
        "scope": "Grand Prix points only; sprints excluded. Average uses the best recorded finish order per race, including retirements.",
    },
    "driver_circuit_record": {
        "cypher": DRIVER_CIRCUIT_RECORD,
        "required_slots": ("driver_id", "circuit_id"),
        "optional_slots": ("year_from", "year_to"),
        "scope": (
            "Grand Prix records, 1950-2024. Starts exclude Did not qualify, "
            "Did not prequalify and Withdrew. Average finish uses the best "
            "recorded finish order per race and includes retirement orders."
        ),
    },
}

# Variants use the router's existing slots instead of introducing new intent names.
# The same seven result fields are returned for every variant.
TEMPLATES.update({
    "head_to_head": {
        "cypher": extra.HEAD_TO_HEAD,
        "required_slots": ("driver_id", "driver2_id"),
        "optional_slots": ("constructor_id", "year_from", "year_to"),
        "scope": "Same constructor and race. Compares recorded finishing order; examples show up to three recent shared races per team.",
        "graph_builder": build_head_to_head_graph,
    },
    "constructor_performance": {
        "cypher": extra.CONSTRUCTOR_PERFORMANCE,
        "required_slots": ("constructor_id",),
        "optional_slots": ("year_from", "year_to"),
        "scope": "Reliability is classified finishes per result entry. Points sum credited driver Grand Prix points; sprints and official constructor adjustments are excluded.",
    },
    "qualifying_grid": {
        "cypher": extra.QUALIFYING_RACE,
        "required_slots": ("race_id",),
        "scope": "Qualifying order and final grid are separate. Place gains are shown for numbered grid starts with a classified finish.",
        "variants": {"driver": {
            "cypher": extra.QUALIFYING_DRIVER,
            "required_slots": ("driver_id", "year_from", "year_to"),
            "scope": "Recorded qualifying only. Q3 appearances count recorded Q3 times.",
        }},
    },
    "pit_stops": {
        "cypher": extra.PIT_STOPS,
        "required_slots": ("race_id",),
        "optional_slots": ("driver_id",),
        "scope": "Recorded pit-lane durations in seconds; pit-stop data starts in 2011.",
    },
    "season_history": {
        "cypher": extra.SEASON_HISTORY,
        "required_slots": ("year_from",),
        "scope": "Grand Prix result points only; the points leader may differ from the official championship winner.",
        "variants": {"changes": {
            "cypher": extra.CONSTRUCTOR_CHANGES,
            "required_slots": ("year_from", "year_to"),
            "scope": "Primary constructor is most entries, then lowest constructor ID. Both years must have entries for the driver. Renames can count as changes.",
        }},
    },
    "circuit_info": {
        "cypher": extra.CIRCUIT_INFO,
        "required_slots": ("circuit_id",),
        "optional_slots": ("year_from", "year_to"),
        "scope": "Circuit location and races from the archive. Shows up to 10 most recent matching races.",
    },
    "front_row_conversion": {
        "cypher": extra.FRONT_ROW_CONVERSION,
        "required_slots": ("circuit_id",),
        "optional_slots": ("year_from", "year_to"),
        "scope": "Historical podiums per driver-race from actual starting grid P1 or P2, excluding non-start statuses.",
    },
})
