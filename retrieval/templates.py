"""Read-only Cypher templates for Milestone 3."""

# Entity extraction resolves the name to a driver ID before this query runs.
# The pattern follows Driver <- Result -> Race -> Season. The season filter
# includes both endpoints, so the same query handles one year or a range.
# Wins and podiums use the official Result.position property. A missing
# position does not contribute to either count.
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

# The query starts from matching results. No matching results means no row.
# A driver who raced but never reached the podium gets a row with Podiums = 0.
# Historical shared drives can have multiple Result nodes per driver and race.
# Count races distinctly and sum the credited points on the Result nodes.
# The registry tells the runner which slots a template accepts. The scope
# note travels with the result so the UI can explain what the points cover.
TEMPLATES = {
    "driver_season_stats": {
        "cypher": DRIVER_SEASON_STATS,
        "required_slots": ("driver_id", "year_from", "year_to"),
        "scope": "Grand Prix points only; sprints excluded; seasons 1950-2024.",
    },
}
