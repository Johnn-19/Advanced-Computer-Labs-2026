"""Read-only Cypher templates for Milestone 3."""

from retrieval.subgraphs import build_race_podium_graph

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
RETURN driver.forename + ' ' + driver.surname AS Driver,
       count(DISTINCT race) AS Races,
       sum(result.points) AS Points,
       count(DISTINCT CASE WHEN result.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN result.position <= 3 THEN race END) AS Podiums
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
        "scope": "Grand Prix points only; sprints excluded; seasons 1950-2024.",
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
