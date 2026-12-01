"""Neo4j connection helpers for the Milestone 3 retrieval layer."""
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.txt"
_driver = None


def read_config(path=CONFIG_PATH):
    """Read KEY=VALUE lines by key (same format as Milestone 2's config.txt)."""
    cfg = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            cfg[key.strip().upper()] = value.strip()
    return cfg


def get_driver():
    """Create the Neo4j driver once and reuse it."""
    global _driver
    if _driver is None:
        cfg = read_config()
        _driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
        _driver.verify_connectivity()
    return _driver


def run_query(cypher, params=None):
    """Run a read query with parameters and return the rows as a list of dicts."""
    cfg = read_config()
    records, _, _ = get_driver().execute_query(cypher, params or {}, database_=cfg.get("DATABASE"))
    return [record.data() for record in records]


def run_template(intent: str, slots: dict) -> dict:
    """Run a named Cypher template using the resolved entity slots."""
    from retrieval.templates import TEMPLATES

    # The router supplies an intent label. We only run Cypher from our registry.
    template = TEMPLATES.get(intent)
    if template is None:
        raise ValueError(f"Unsupported retrieval intent: {intent}")

    # A missing entity belongs in the clarification flow. Raise here so an
    # incomplete request cannot reach Neo4j or be mistaken for an empty result.
    required_slots = template["required_slots"]
    missing = [name for name in required_slots if slots.get(name) is None]
    if missing:
        raise ValueError(f"Missing query parameters: {', '.join(missing)}")

    # Bind only slots declared by this template. Neo4j still needs a binding
    # for an omitted optional parameter, so .get() supplies null for that slot.
    optional_slots = template.get("optional_slots", ())
    params = {name: slots.get(name) for name in (*required_slots, *optional_slots)}
    cypher = template["cypher"]
    # Pass values separately from the query text. Let database errors propagate
    # so callers can distinguish a failed lookup from a successful one with no rows.
    rows = run_query(cypher, params)
    # Only templates that return graph facts define a builder. Reuse the same
    # records for the graph and the answer so the retrieval trace stays consistent.
    graph_builder = template.get("graph_builder")
    subgraph = graph_builder(rows) if graph_builder and rows else None
    return {
        "template": intent,
        "cypher": cypher,
        "params": params,
        "rows": rows,
        "empty": not rows,
        "scope": template["scope"],
        "graph": subgraph,
    }


if __name__ == "__main__":
    print("Nodes:", run_query("MATCH (n) RETURN count(n) AS n")[0]["n"], "(expected 51113)")
    print("Relationships:", run_query("MATCH ()-[r]->() RETURN count(r) AS n")[0]["n"], "(expected 163510)")

    # A first parameterised query: Leclerc's 2022 season
    rows = run_query(
        """
        MATCH (d:Driver {surname: $surname})<-[:BY_DRIVER]-(r:Result)
              -[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year})
        RETURN d.forename + ' ' + d.surname AS Driver,
               count(DISTINCT ra) AS Races,
               sum(r.points) AS Points,
               sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
               sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums
        """,
        {"surname": "Leclerc", "year": 2022},
    )
    print(rows)
