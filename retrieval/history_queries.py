"""Additional fixed Cypher for historical questions and prediction context."""

# These predicates describe historical starts. They are not used to infer today's
# field size or to feed current-race outcomes into the podium model.
_NON_START = "['Did not qualify', 'Did not prequalify', 'Withdrew']"

CONSTRUCTOR_PERFORMANCE = """
MATCH (constructor:Constructor {constructorId: $constructor_id})
      <-[:FOR_CONSTRUCTOR]-(result:Result)-[:FOR_RACE]->(race:Race)
MATCH (result)-[:HAS_STATUS]->(status:Status)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH constructor, count(result) AS entries, sum(result.points) AS points,
     count(DISTINCT CASE WHEN result.position = 1 THEN race END) AS wins,
     count(DISTINCT CASE WHEN result.position IN [1,2,3] THEN result END) AS podiums,
     sum(CASE WHEN status.status = 'Finished' OR status.status STARTS WITH '+'
              THEN 1 ELSE 0 END) AS classified
RETURN constructor.constructor_name AS Constructor, entries AS Entries,
       classified AS Classified, toFloat(classified)/entries AS Reliability,
       points AS Points, wins AS Wins, podiums AS Podiums
"""

# Keep one representative row per driver for each shared constructor and race.
# The paired evidence is bounded separately from the totals over all shared races.
HEAD_TO_HEAD = """
MATCH (first:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(a:Result)
      -[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(b:Result)
      -[:BY_DRIVER]->(second:Driver {driverId: $driver2_id})
MATCH (a)-[:FOR_CONSTRUCTOR]->(team:Constructor)<-[:FOR_CONSTRUCTOR]-(b)
WHERE first <> second AND ($constructor_id IS NULL OR team.constructorId = $constructor_id)
  AND ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH first, second, team, race, a, b
ORDER BY a.positionOrder, b.positionOrder, a.resultId, b.resultId
WITH first, second, team, race, head(collect({a:a, b:b})) AS pair
ORDER BY race.date DESC, race.raceId DESC
RETURN first.forename + ' ' + first.surname AS Driver1,
       second.forename + ' ' + second.surname AS Driver2,
       team.constructor_name AS Constructor, count(race) AS Shared_Races,
       sum(CASE WHEN pair.a.positionOrder < pair.b.positionOrder THEN 1 ELSE 0 END) AS Driver1_Ahead,
       sum(CASE WHEN pair.b.positionOrder < pair.a.positionOrder THEN 1 ELSE 0 END) AS Driver2_Ahead,
       sum(CASE WHEN pair.a.positionOrder = pair.b.positionOrder THEN 1 ELSE 0 END) AS Ties,
       collect({Race:race.name, Year:race.year, Date:toString(race.date),
                Race_ID:race.raceId, Driver_ID:first.driverId, Driver2_ID:second.driverId,
                Constructor_ID:team.constructorId, Result_ID:pair.a.resultId,
                Result2_ID:pair.b.resultId, Finish1:pair.a.positionOrder,
                Finish2:pair.b.positionOrder})[..3] AS Examples
ORDER BY Shared_Races DESC, Constructor
"""

# Anchor qualifying on the race and driver, independently of grid position.
# Only classified starters with a numbered grid slot get a place-gain value.
QUALIFYING_RACE = """
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(result:Result)-[:BY_DRIVER]->(driver:Driver)
OPTIONAL MATCH (race)<-[:FOR_RACE]-(qual:Qualifying)-[:BY_DRIVER]->(driver)
RETURN driver.forename + ' ' + driver.surname AS Driver,
       qual.position AS Qualifying, qual.q1 AS Q1, qual.q2 AS Q2, qual.q3 AS Q3,
       result.grid AS Grid, result.position AS Finish,
       CASE WHEN result.grid > 0 AND result.position IS NOT NULL
            THEN result.grid - result.position END AS Places_Gained
ORDER BY Places_Gained IS NULL, Places_Gained DESC, Qualifying, Driver
LIMIT 60
"""

QUALIFYING_DRIVER = """
MATCH (driver:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(qual:Qualifying)
      -[:FOR_RACE]->(race:Race)
WHERE race.year >= $year_from AND race.year <= $year_to
RETURN driver.forename + ' ' + driver.surname AS Driver,
       count(qual) AS Qualifying_Sessions, min(qual.position) AS Best_Qualifying,
       round(avg(qual.position), 2) AS Avg_Qualifying,
       count(CASE WHEN qual.position = 1 THEN 1 END) AS Poles,
       count(CASE WHEN qual.q3 IS NOT NULL THEN 1 END) AS Q3_Appearances
"""

# Return one row per driver so a driver-specific or a race-wide question uses
# the same query. Times are recorded pit-lane durations, expressed in seconds.
PIT_STOPS = """
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(stop:PitStop)-[:BY_DRIVER]->(driver:Driver)
WHERE ($driver_id IS NULL OR driver.driverId = $driver_id)
WITH race, driver, stop ORDER BY stop.milliseconds, stop.stop
WITH race, driver, count(stop) AS n, avg(stop.milliseconds) AS mean_ms,
     head(collect({ms:stop.milliseconds, lap:stop.lap, stop:stop.stop})) AS fastest
RETURN race.name AS Race, race.year AS Year, driver.forename + ' ' + driver.surname AS Driver,
       n AS Stops, fastest.ms / 1000.0 AS Fastest_Seconds, fastest.lap AS Fastest_Lap,
       fastest.stop AS Fastest_Stop, round(mean_ms / 1000.0, 3) AS Average_Seconds
ORDER BY Fastest_Seconds, Driver
LIMIT 40
"""

SEASON_HISTORY = """
MATCH (season:Season {year: $year_from})<-[:IN_SEASON]-(race:Race)
      <-[:FOR_RACE]-(result:Result)-[:BY_DRIVER]->(driver:Driver)
WITH season, driver, sum(result.points) AS points,
     count(DISTINCT CASE WHEN result.position = 1 THEN race END) AS wins
ORDER BY points DESC, wins DESC, driver.driverId
WITH season, count(driver) AS drivers,
     collect({Driver:driver.forename + ' ' + driver.surname, Points:points, Wins:wins}) AS ranking
RETURN season.year AS Year, drivers AS Drivers, ranking[0].Driver AS Points_Leader,
       ranking[0].Points AS Points, ranking[..10] AS Leaderboard
"""

# An entry count chooses a primary constructor, with Milestone 2's ID tiebreak.
# Aggregate inside the subquery so genuine zero changes still produce a row.
CONSTRUCTOR_CHANGES = """
MATCH (first:Season {year: $year_from}), (second:Season {year: $year_to})
CALL (first, second) {
    MATCH (driver:Driver)<-[:BY_DRIVER]-(result:Result)
          -[:FOR_RACE]->(:Race)-[:IN_SEASON]->(season:Season)
    MATCH (result)-[:FOR_CONSTRUCTOR]->(team:Constructor)
    WHERE season IN [first, second]
    WITH first, second, driver, season, team, count(result) AS entries
    ORDER BY entries DESC, team.constructorId
    WITH first, second, driver, season, head(collect(team)) AS primary
    WITH driver, head(collect(CASE WHEN season = first THEN primary END)) AS old_team,
         head(collect(CASE WHEN season = second THEN primary END)) AS new_team
    WHERE old_team IS NOT NULL AND new_team IS NOT NULL AND old_team <> new_team
    ORDER BY driver.surname, driver.forename, driver.driverId
    RETURN count(driver) AS count, collect({Driver:driver.forename + ' ' + driver.surname,
        From_Constructor:old_team.constructor_name, To_Constructor:new_team.constructor_name})[..40] AS changes
}
RETURN first.year AS From_Year, second.year AS To_Year, count AS Drivers_Changed, changes AS Changes
LIMIT 1
"""

CIRCUIT_INFO = """
MATCH (circuit:Circuit {circuitId: $circuit_id})
OPTIONAL MATCH (circuit)<-[:AT_CIRCUIT]-(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH circuit, race ORDER BY race.date DESC, race.raceId DESC
RETURN circuit.circuit_name AS Circuit, circuit.circuit_loc AS City,
       circuit.circuit_country AS Country, count(race) AS Races,
       min(race.year) AS First_Year, max(race.year) AS Latest_Year,
       collect(CASE WHEN race IS NOT NULL THEN {Race:race.name, Year:race.year,
               Date:toString(race.date)} END)[..10] AS Recent_Races
"""

# Historical analytics, distinct from qualifying position and from forecasts.
FRONT_ROW_CONVERSION = """
MATCH (circuit:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(race:Race)
      <-[:FOR_RACE]-(result:Result)-[:BY_DRIVER]->(driver:Driver)
MATCH (result)-[:HAS_STATUS]->(status:Status)
WHERE result.grid IN [1,2] AND NOT status.status IN """ + _NON_START + """
  AND ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH circuit, race, driver, min(result.grid) AS grid,
     max(CASE WHEN result.position IN [1,2,3] THEN 1 ELSE 0 END) AS podium
RETURN circuit.circuit_name AS Circuit, grid AS Grid, count(*) AS Starts,
       sum(podium) AS Podiums, toFloat(sum(podium))/count(*) AS Conversion_Rate
ORDER BY Grid
LIMIT 2
"""

# Strict date comparisons are also used for the explanatory Neo4j evidence.
PRIOR_DRIVER_CIRCUIT = """
MATCH (driver:Driver {driverId:$driver_id})<-[:BY_DRIVER]-(result:Result)
      -[:FOR_RACE]->(past:Race)-[:AT_CIRCUIT]->(circuit:Circuit {circuitId:$circuit_id})
MATCH (result)-[:HAS_STATUS]->(status:Status)
WHERE past.date < date($race_date) AND NOT status.status IN """ + _NON_START + """
RETURN circuit.circuit_name AS Circuit, count(DISTINCT past) AS Starts,
       count(DISTINCT CASE WHEN result.position IN [1,2,3] THEN past END) AS Podiums,
       toString(max(past.date)) AS Latest_Date
"""

PRIOR_CONSTRUCTOR = """
MATCH (:Constructor {constructorId:$constructor_id})<-[:FOR_CONSTRUCTOR]-(result:Result)
      -[:FOR_RACE]->(past:Race)
MATCH (result)-[:HAS_STATUS]->(status:Status)
WHERE past.date < date($race_date) AND NOT status.status IN """ + _NON_START + """
WITH past, count(result) AS entries,
     sum(CASE WHEN status.status = 'Finished' OR status.status STARTS WITH '+'
              THEN 1 ELSE 0 END) AS classified
ORDER BY past.date DESC, past.raceId DESC LIMIT 20
RETURN count(past) AS Races, sum(entries) AS Entries, sum(classified) AS Classified,
       CASE WHEN sum(entries) > 0 THEN toFloat(sum(classified))/sum(entries) END AS Classified_Rate,
       toString(max(past.date)) AS Latest_Date
"""

ACTUAL_FINISH = """
MATCH (:Race {raceId:$race_id})<-[:FOR_RACE]-(result:Result)-[:BY_DRIVER]->(:Driver {driverId:$driver_id})
RETURN result.position AS Position, result.positionText AS Position_Text
ORDER BY result.positionOrder, result.resultId
LIMIT 1
"""
