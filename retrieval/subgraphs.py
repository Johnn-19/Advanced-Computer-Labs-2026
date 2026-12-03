"""Build display graphs from rows returned by graph-shaped templates."""


def build_race_podium_graph(rows: list[dict]) -> dict:
    """Describe the race, circuit and podium relationships in the returned rows."""
    nodes = {}
    edges = {}

    def add_node(kind, entity_id, label, **properties):
        # Type prefixes keep IDs from separate CSV tables from colliding.
        node_id = f"{kind}:{entity_id}"
        nodes.setdefault(node_id, {
            "id": node_id,
            "type": kind,
            "label": label,
            "properties": properties,
        })
        return node_id

    def add_edge(source, kind, target):
        # The same race, constructor or circuit can appear in several podium rows.
        edge = (source, kind, target)
        edges.setdefault(edge, {"source": source, "target": target, "type": kind})

    for row in rows:
        race = add_node(
            "Race", row["Race_ID"], f'{row["Year"]} {row["Race"]}',
            raceId=row["Race_ID"], year=row["Year"], date=row["Date"],
        )
        circuit = add_node(
            "Circuit", row["Circuit_ID"], row["Circuit"],
            circuitId=row["Circuit_ID"],
        )
        result = add_node(
            "Result", row["Result_ID"], f'P{row["Position"]}: {row["Driver"]}',
            resultId=row["Result_ID"], position=row["Position"],
            grid=row["Grid"], points=row["Points"],
        )
        driver = add_node("Driver", row["Driver_ID"], row["Driver"], driverId=row["Driver_ID"])
        constructor = add_node(
            "Constructor", row["Constructor_ID"], row["Constructor"],
            constructorId=row["Constructor_ID"],
        )
        add_edge(race, "AT_CIRCUIT", circuit)
        add_edge(result, "FOR_RACE", race)
        add_edge(result, "BY_DRIVER", driver)
        add_edge(result, "FOR_CONSTRUCTOR", constructor)

    # Build a readable explanation from each directed relationship for the trace.
    statements = [
        f'({nodes[source]["type"]} {nodes[source]["label"]})-[:{kind}]->'
        f'({nodes[target]["type"]} {nodes[target]["label"]})'
        for source, kind, target in edges
    ]
    return {"nodes": list(nodes.values()), "edges": list(edges.values()), "statements": statements}


def build_head_to_head_graph(rows: list[dict]) -> dict:
    """Show bounded examples from the same results used for teammate totals."""
    nodes = {}
    edges = {}

    def node(kind, value, label):
        key = f"{kind}:{value}"
        nodes.setdefault(key, {"id": key, "type": kind, "label": label, "properties": {}})
        return key

    for row in rows:
        for sample in row["Examples"]:
            race = node("Race", sample["Race_ID"], f'{sample["Year"]} {sample["Race"]}')
            team = node("Constructor", sample["Constructor_ID"], row["Constructor"])
            for index, suffix in ((1, ""), (2, "2")):
                driver = node("Driver", sample[f"Driver{suffix}_ID"], row[f"Driver{index}"])
                result = node("Result", sample[f"Result{suffix}_ID"], f'{row[f"Driver{index}"]} P{sample[f"Finish{index}"]}')
                for kind, target in (("FOR_RACE", race), ("BY_DRIVER", driver), ("FOR_CONSTRUCTOR", team)):
                    edges.setdefault((result, kind, target), {"source": result, "type": kind, "target": target})
    statements = [
        f'({nodes[source]["type"]} {nodes[source]["label"]})-[:{kind}]->'
        f'({nodes[target]["type"]} {nodes[target]["label"]})'
        for source, kind, target in edges
    ]
    return {"nodes": list(nodes.values()), "edges": list(edges.values()), "statements": statements}
