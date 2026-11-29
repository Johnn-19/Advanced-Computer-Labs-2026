# Milestone 2 knowledge graph (Neo4j) — schema and Cypher conventions

Built by `milestone2/Create_kg.py` from 9 CSVs of the Kaggle F1 dataset; hosted on the team's shared Neo4j
Aura instance. **The schema below must not change in Milestone 3** (no renamed/removed labels, relationship
types or properties, no added data).

Expected size: **51,113 nodes, 163,510 relationships.**

| CSV | Rows | Node label |
| --- | --- | --- |
| drivers.csv | 861 | Driver |
| constructors.csv | 212 | Constructor |
| circuits.csv | 77 | Circuit |
| seasons.csv | 75 | Season |
| status.csv | 139 | Status |
| races.csv | 1,125 | Race |
| results.csv | 26,759 | Result (fact) |
| qualifying.csv | 10,494 | Qualifying (fact) |
| pit_stops.csv | 11,371 | PitStop (fact) |

Not in the graph: lap_times, driver_standings, constructor_standings, constructor_results, sprint_results.
→ **All points in the graph are Grand Prix points only (sprints excluded).**

## Entities vs facts
- **Entity nodes** hold things that rarely change (a driver's name, a circuit's country).
- **Fact nodes** hold race-specific values (a driver's constructor, grid slot, finishing position) and link
  the driver to that race. A driver's team is therefore found through `Result`, never a direct Driver–Constructor edge.

## Nodes and properties

Entity nodes:
- **Driver**: `driverId` (unique), `driverRef`, `number`, `code`, `forename`, `surname`, `dob`, `nationality`
- **Constructor**: `constructorId` (unique), `constructorRef`, `constructor_name`, `constructor_nationality`
- **Circuit**: `circuitId` (unique), `circuitRef`, `circuit_name`, `circuit_loc`, `circuit_country`, `lat`, `lng`, `alt`
- **Season**: `year` (unique)
- **Status**: `statusId` (unique), `status`
- **Race**: `raceId` (unique), `year`, `round`, `name`, `date`, `time`

Fact nodes:
- **Result**: `resultId` (unique), `number`, `grid`, `position`, `positionText`, `positionOrder`, `points`,
  `laps`, `time`, `milliseconds`, `fastestLap`, `rank`, `fastestLapTime`, `fastestLapSpeed`
- **Qualifying**: `qualifyId` (unique), `number`, `position`, `q1`, `q2`, `q3`
- **PitStop**: `eventId` (unique, `"raceId:driverId:stop"`), `stop`, `lap`, `time`, `duration`, `milliseconds`

Property types: all ids except `eventId` and all whole numbers (`year`, `round`, `number`, `grid`, `position`,
`positionOrder`, `laps`, `milliseconds`, `fastestLap`, `rank`, `stop`, `lap`, `alt`) are **integers**;
`points`, `lat`, `lng`, `fastestLapSpeed` are **floats**; `Driver.dob` and `Race.date` are **Neo4j dates**;
everything else (incl. `q1`, `fastestLapTime`, `duration`) is a **string**.

**Missing values are absent properties** (the CSV `\N` and empty q2/q3 were not stored). So `r.position = 1`
is simply false/null for unclassified results; use `IS NULL` / `IS NOT NULL` to test presence.

## Relationships (direction matters)

```text
(Race)       -[:AT_CIRCUIT]->       (Circuit)
(Race)       -[:IN_SEASON]->        (Season)
(Result)     -[:FOR_RACE]->         (Race)
(Result)     -[:BY_DRIVER]->        (Driver)
(Result)     -[:FOR_CONSTRUCTOR]->  (Constructor)
(Result)     -[:HAS_STATUS]->       (Status)
(Qualifying) -[:FOR_RACE]->         (Race)
(Qualifying) -[:BY_DRIVER]->        (Driver)
(Qualifying) -[:FOR_CONSTRUCTOR]->  (Constructor)
(PitStop)    -[:FOR_RACE]->         (Race)
(PitStop)    -[:BY_DRIVER]->        (Driver)
```

PitStop has **no** constructor link — join through the same driver's Result in that race if the team is needed.

## Conventions carried over from Milestone 2
- Driver column = `d.forename + ' ' + d.surname`; constructor column = `c.constructor_name`.
- Win = `position = 1`. Podium = `position <= 3`.
- Classified finish = status `"Finished"` or status starting with `"+"` (e.g. "+1 Lap").
- A **start** = a race entry whose status is not "Did not qualify", "Did not prequalify" or "Withdrew".
  Shared drives can give a driver more than one Result in one race → count starts with `count(DISTINCT ra)`.
- Primary constructor in a season = constructor with most entries for that driver (tie → lower constructorId);
  compare constructors by `constructorId` (a renamed team, e.g. Renault → Alpine, counts as a change).

## The 5 Milestone 2 verification queries (fixed values; MS3 generalises them into templates)
1. 2021: each driver's GP points and wins (Result→Race→Season).
2. 2014–2021: constructor reliability = classified / entries, ≥ 100 entries (uses Status).
3. Hamilton (driverId 1) vs Bottas (822) in races for the same constructor: shared races, who finished ahead (positionOrder).
4. Monaco (circuitId 6) before 2020-01-01: drivers with ≥ 5 starts, average positionOrder, wins.
5. Drivers whose primary constructor changed 2020 → 2021 (count + names).

## Scope notes the LLM prompt should state when relevant
- Points = Grand Prix points only; sprints excluded → a season's points leader may differ from the official
  champion (also dropped-score rules before 1991).
- Data covers 1950–2024 seasons.
- Qualifying data starts in 1994; Q3 exists from 2006.
- Pit-stop data starts in 2011; `duration` is pit-lane time, not stationary time.
- `grid = 0` means a pit-lane start.

## Cypher template rules for Milestone 3
- Parameters only (`$driver_id`, `$year_from`, …). Never string-format user input into Cypher.
- Resolve names to ids in entity extraction, then match on ids (`{driverId: $driver_id}`).
- Named columns via `AS`; end with `LIMIT` or an aggregation.
- Pre-race facts for the prediction explainer: filter `ra.date < date($race_date)`.
- Python helper: `retrieval/graph.py` → `run_query(cypher, params) -> list[dict]` (driver created once, config read by key).

Example (driver season stats):
```cypher
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)
      -[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
RETURN d.forename + ' ' + d.surname AS Driver,
       count(DISTINCT ra) AS Races,
       sum(r.points) AS Points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
       round(avg(r.positionOrder), 2) AS Avg_Finish
```
