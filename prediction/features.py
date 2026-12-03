"""Build the Milestone 1 feature row from the shipped Formula 1 CSVs."""
from functools import lru_cache
import math
from pathlib import Path
import re

import pandas as pd

from prediction.history_constants import COUNTRY_ALIASES, NATIONALITY_TO_COUNTRIES, STATUS_CATEGORIES
from prediction.model import FORM_SPEC, load_model, training_defaults

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TABLES = ("races", "drivers", "circuits", "results", "qualifying", "status",
          "driver_standings", "constructor_standings")
NON_START = {"Did not qualify", "Did not prequalify", "Withdrew", "107% Rule"}
RAW_OVERRIDES = {"grid", "quali_position", "q1", "q2", "q3", "pole_time", "constructor_id"}


def time_to_seconds(value):
    """Convert qualifying timestamps using the same units as Milestone 1."""
    if pd.isna(value):
        return math.nan
    seconds = 0.0
    try:
        for part in str(value).strip().split(":"):
            seconds = 60 * seconds + float(part)
    except ValueError:
        return math.nan
    return seconds


def build_history(tables):
    """Replicate Milestone 1 cleanup for outcomes from races already completed.

    The prediction row never uses this table for its own grid or field size.
    """
    results = tables["results"].copy()
    indy_ids = tables["races"].loc[tables["races"]["name"].str.contains("Indianapolis", case=False), "raceId"]
    status = results["statusId"].map(tables["status"].set_index("statusId")["status"])
    excluded = (results["raceId"].isin(indy_ids)
                | results["positionText"].isin(["F", "W"])
                | status.isin(NON_START)
                | (results["grid"].eq(0) & results["laps"].eq(0)))
    results = results.loc[~excluded].copy()
    occupants = results.groupby(["raceId", "grid"])["driverId"].transform("nunique")
    results["started_car"] = results["grid"].gt(0) & occupants.eq(1)
    results = results.sort_values(
        ["raceId", "driverId", "started_car", "positionOrder"], ascending=[True, True, False, True]
    ).drop_duplicates(["raceId", "driverId"])
    results = results.merge(tables["races"][["raceId", "date"]], on="raceId", validate="many_to_one")
    field = results.groupby("raceId")["driverId"].transform("size")
    results["podium"] = results["positionOrder"].le(3)
    results["finish_pct"] = (results["positionOrder"] / field).clip(upper=1)
    status = results["statusId"].map(tables["status"].set_index("statusId")["status"])
    results["finished"] = status.map(lambda s: s == "Finished" or bool(re.fullmatch(r"\+\d+ Laps?", str(s))))
    results["mech_dnf"] = status.isin(STATUS_CATEGORIES["mechanical"])
    return results


@lru_cache(maxsize=1)
def load_tables():
    tables = {name: pd.read_csv(DATA_DIR / f"{name}.csv", na_values=[r"\N", ""], keep_default_na=False)
              for name in TABLES}
    for table in tables.values():
        for col in table.select_dtypes(include=["object", "string"]):
            table[col] = table[col].str.strip()
    tables["races"]["date"] = pd.to_datetime(tables["races"]["date"])
    tables["drivers"]["dob"] = pd.to_datetime(tables["drivers"]["dob"])
    tables["drivers"]["nationality"] = tables["drivers"]["nationality"].replace({"Argentinian": "Argentine"})
    for column in ("q1", "q2", "q3"):
        seconds = tables["qualifying"][column].map(time_to_seconds)
        tables["qualifying"][column] = seconds.where(seconds.between(40, 300))
    tables["history"] = build_history(tables)
    return tables


def _one(table, key, value, entity):
    rows = table.loc[table[key].eq(value)]
    if rows.empty:
        raise ValueError(f"Unknown {entity} ID: {value}")
    return rows.iloc[0]


def _entry_grid_and_team(entries, qualifying, driver_id):
    """Use grid and qualifying only to infer the target entry and field."""
    driver_entries = entries.loc[entries["driverId"].eq(driver_id)]
    occupied = entries.loc[entries["grid"].gt(0)]
    eligible_ids = set(occupied["driverId"]) | (
        set(entries.loc[entries["grid"].eq(0), "driverId"]) & set(qualifying["driverId"])
    )
    field = len(eligible_ids) if eligible_ids else None
    if driver_entries.empty:
        return None, None, field
    driver_qualifying = qualifying.loc[qualifying["driverId"].eq(driver_id)]
    qualified_team = int(driver_qualifying.iloc[0]["constructorId"]) if len(driver_qualifying) else None
    preferred = driver_entries.loc[driver_entries["constructorId"].eq(qualified_team)]
    if preferred.empty:
        preferred = driver_entries
    # Archived shared drives may have several records. Break ties on grid and
    # constructor, never on finish position, points, status or completed laps.
    chosen = preferred.assign(positive=preferred["grid"].gt(0)).sort_values(
        ["positive", "grid", "constructorId"], ascending=[False, True, True]
    ).iloc[0]
    return float(chosen["grid"]), int(chosen["constructorId"]), field


def _previous_standings(table, previous_id, id_col, entity_id):
    if previous_id is None or entity_id is None:
        return None, None, None
    standings = table.loc[table["raceId"].eq(previous_id)]
    if standings.empty:
        return None, None, None
    row = standings.loc[standings[id_col].eq(entity_id)]
    if row.empty:
        return int(standings["position"].max()) + 1, 0.0, 0.0
    leader = standings["points"].max()
    entry = row.iloc[0]
    return float(entry["position"]), float(entry["points"] / leader if leader > 0 else 0), float(entry["wins"])


def _form(past, driver_id, constructor_id, window):
    ordered = past.sort_values(["date", "raceId"], kind="stable")
    driver_history = ordered.loc[ordered["driverId"].eq(driver_id)]
    recent = driver_history.tail(window)
    team = ordered.loc[ordered["constructorId"].eq(constructor_id)]
    by_race = team.groupby("raceId", sort=False).agg(
        cars=("driverId", "size"), podiums=("podium", "sum"),
        finishes=("finish_pct", "mean"), mechanical=("mech_dnf", "sum"),
    ).tail(window)
    cars = by_race["cars"].sum()
    return {
        "career_starts": len(driver_history),
        "drv_career_podium_rate": driver_history["podium"].mean(),
        "drv_podium_rate_20": recent["podium"].mean(),
        "drv_finish_pct_20": recent["finish_pct"].mean(),
        "drv_finish_rate_20": recent["finished"].mean(),
        "con_podium_rate_20": by_race["podiums"].sum() / cars if cars else math.nan,
        "con_finish_pct_20": by_race["finishes"].mean(),
        "con_mech_dnf_rate_20": by_race["mechanical"].sum() / cars if cars else math.nan,
    }


def build_features(race_id: int, driver_id: int, overrides: dict | None = None) -> dict:
    """Return 24 raw features, per-field provenance and the race lookup context.

    The build is suitable for archived pre-race scenarios. A live prediction
    should supply the announced field size when the archive is ambiguous.
    """
    overrides = dict(overrides or {})
    features = [spec["feature"] for spec in FORM_SPEC]
    unknown = set(overrides) - set(features) - RAW_OVERRIDES
    if unknown:
        raise ValueError("Unsupported pre-race fields: " + ", ".join(sorted(unknown)))

    tables = load_tables()
    race = _one(tables["races"], "raceId", race_id, "race")
    driver = _one(tables["drivers"], "driverId", driver_id, "driver")
    date = race["date"]
    circuit_id = int(race["circuitId"])
    circuit = _one(tables["circuits"], "circuitId", circuit_id, "circuit")
    entries = tables["results"].loc[tables["results"]["raceId"].eq(race_id)]
    quali = tables["qualifying"].loc[tables["qualifying"]["raceId"].eq(race_id)]
    grid, constructor_id, field = _entry_grid_and_team(entries, quali, driver_id)
    constructor_id = overrides.get("constructor_id", constructor_id)
    if constructor_id is not None:
        constructor_id = int(constructor_id)
    grid = overrides.get("grid", grid)
    field = overrides.get("field_size", field)
    mine = quali.loc[quali["driverId"].eq(driver_id)]
    mine = mine.iloc[0] if not mine.empty else {}
    q_position = overrides.get("quali_pos", overrides.get("quali_position", mine.get("position")))
    lap_columns = ["q1", "q2", "q3"]
    individual_times = [time_to_seconds(overrides.get(col, mine.get(col))) for col in lap_columns]
    best = min((t for t in individual_times if pd.notna(t)), default=math.nan)
    pole = time_to_seconds(overrides.get("pole_time", quali[lap_columns].min().min()))
    prior_races = tables["races"].loc[
        tables["races"]["year"].eq(race["year"]) & tables["races"]["round"].eq(race["round"] - 1)
        & tables["races"]["date"].lt(date)
    ]
    previous_id = int(prior_races.iloc[0]["raceId"]) if not prior_races.empty else None
    driver_rank, driver_share, wins = _previous_standings(tables["driver_standings"], previous_id, "driverId", driver_id)
    team_rank, team_share, _ = _previous_standings(tables["constructor_standings"], previous_id, "constructorId", constructor_id)
    past = tables["history"].loc[tables["history"]["date"].lt(date)]
    home_countries = NATIONALITY_TO_COUNTRIES.get(driver["nationality"], ())
    country = COUNTRY_ALIASES.get(circuit["country"], circuit["country"])
    defaults = training_defaults()
    def finite(value):
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    pit_lane = finite(grid) and float(grid) == 0
    grid_position = overrides.get("grid_pos", field if pit_lane else grid)

    # Use direct edits for the parent features before deriving dependent ratios.
    numeric_grid = float(grid_position) if finite(grid_position) else None
    numeric_field = float(field) if finite(field) else None
    numeric_qualifying = float(q_position) if finite(q_position) else None
    values = {
        "grid_pos": grid_position, "field_size": field,
        "grid_rel": min(numeric_grid / numeric_field, 1.0) if numeric_grid is not None and numeric_field else None,
        "pit_lane_start": int(pit_lane) if finite(grid) else None,
        "quali_pos": q_position,
        "has_quali": int(numeric_qualifying is not None),
        "quali_gap_pct": 100 * (best - pole) / pole if finite(best) and finite(pole) and pole > 0 else None,
        "grid_minus_quali": numeric_grid - numeric_qualifying if numeric_grid is not None and numeric_qualifying is not None else None,
        "drv_champ_pos": min(driver_rank, 30) if driver_rank is not None else None,
        "drv_champ_pts_share": driver_share,
        "drv_season_wins": wins,
        "con_champ_pos": team_rank,
        "con_champ_pts_share": team_share,
        "is_season_opener": int(race["round"] == 1),
        "driver_age": (date - driver["dob"]).days / 365.25,
        "is_home": int(country in home_countries),
        **_form(past, driver_id, constructor_id, load_model()["form_window"]),
    }

    # Treat an explicit blank edit as invalid, rather than replacing it silently.
    aliases = {"quali_pos": "quali_position", "grid_pos": "grid"}
    source, row = {}, {}
    for feature in features:
        if feature in overrides:
            row[feature], source[feature] = overrides[feature], "user"
        elif aliases.get(feature) in overrides:
            row[feature], source[feature] = values[feature], "user"
        elif pd.notna(values.get(feature)):
            row[feature], source[feature] = float(values[feature]), "computed"
        else:
            row[feature], source[feature] = defaults[feature], "default"
    return {"row": row, "source": source, "context": {
        "race_id": int(race_id), "driver_id": int(driver_id), "circuit_id": circuit_id,
        "race_date": date.date().isoformat(), "constructor_id": constructor_id,
    }}
