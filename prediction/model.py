"""Validation and inference for the frozen Milestone 1 pipeline."""
from functools import lru_cache
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
INTEGER_FEATURES = {
    "grid_pos", "quali_pos", "grid_minus_quali", "drv_champ_pos",
    "drv_season_wins", "con_champ_pos", "field_size", "career_starts",
}

# Training quantiles are displayed as guidance. Physical and count ranges
# permit valid archive records outside the training sample (e.g. 400 starts).
ARCHIVE_BOUNDS = {
    "grid_rel": (0, 1), "quali_pos": (1, 34), "quali_gap_pct": (0, 100),
    "grid_minus_quali": (-33, 33), "drv_finish_pct_20": (0, 1),
    "con_finish_pct_20": (0, 1), "drv_season_wins": (0, 30),
    "con_champ_pos": (1, 34), "driver_age": (15, 80), "career_starts": (0, 1000),
}
FIELD_HELP = {
    "grid_pos": ("Starting grid position", "position", "Pole = 1. For a pit-lane start, use the field size."),
    "grid_rel": ("Relative grid position", "fraction", "Grid position divided by field size, capped at 1."),
    "grid_minus_quali": ("Grid minus qualifying", "positions", "Positive means starting farther back than qualifying."),
    "quali_gap_pct": ("Qualifying gap to pole", "percent", "Use 0.5 for half a percent."),
    "field_size": ("Starting field size", "cars", "Enter the field known before the race."),
    "career_starts": ("Prior career starts", "starts", "Count starts strictly before this race."),
}

@lru_cache(maxsize=1)
def load_model():
    """Load the team's trusted joblib artifact once, with preprocessing intact."""
    return joblib.load(MODEL_DIR / "podium_model.joblib")


def form_spec() -> list[dict]:
    """Provide one field descriptor per feature in saved training order."""
    ranges = pd.read_csv(MODEL_DIR / "feature_ranges.csv").set_index("feature")
    fields = []
    for feature in ranges.index:
        stats = ranges.loc[feature]
        low, high = ARCHIVE_BOUNDS.get(feature, (stats["min"], stats["max"]))
        binary = stats["type"] == "binary"
        input_type = "bool" if binary else "int" if feature in INTEGER_FEATURES else "float"
        if feature in FIELD_HELP:
            label, unit, help_text = FIELD_HELP[feature]
        else:
            unit = "fraction" if "rate" in feature or "share" in feature or "finish_pct" in feature else (
                "years" if feature == "driver_age" else "flag" if binary else "count or rank"
            )
            label, help_text = feature.replace("_", " ").capitalize(), "Use information available before the race."
        fields.append({
            "feature": feature, "label": label, "input": input_type,
            "min": float(low), "max": float(high), "unit": unit, "help": help_text,
            "derived": feature in {"grid_rel", "grid_minus_quali", "pit_lane_start", "has_quali"},
            "training_min": float(stats["min"]), "training_max": float(stats["max"]),
            "training_median": float(stats["median"]),
        })
    return fields


FORM_SPEC = form_spec()


def training_defaults() -> dict:
    """Read actual imputer statistics, including binary modes, from the frozen pipeline."""
    prep = load_model()["pipeline"].named_steps["prep"]
    numeric = next(columns for name, _, columns in prep.transformers_ if name == "num")
    binary = next(columns for name, _, columns in prep.transformers_ if name == "bin")
    medians = prep.named_transformers_["num"].named_steps["impute"].statistics_
    modes = prep.named_transformers_["bin"].statistics_
    return {key: float(value) for key, value in (*zip(numeric, medians), *zip(binary, modes))}


def validation_errors(row: dict) -> list[str]:
    """List field-specific errors for the prediction form before model scoring."""
    errors = []
    allowed = {spec["feature"] for spec in FORM_SPEC}
    extras = set(row) - allowed
    if extras:
        errors.append("Unexpected fields: " + ", ".join(sorted(extras)))
    for spec in FORM_SPEC:
        feature = spec["feature"]
        label = spec["label"]
        value = row.get(feature)
        if value is None:
            errors.append(f"{label} is required.")
            continue
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError):
            errors.append(f"{label} must be numeric.")
            continue
        if not isfinite(number):
            errors.append(f"{label} must be a finite number.")
        elif spec["input"] in {"int", "bool"} and not number.is_integer():
            errors.append(f"{label} must be a whole number.")
        elif not spec["min"] <= number <= spec["max"]:
            errors.append(f'{label} must be between {spec["min"]:g} and {spec["max"]:g}.')
    return errors


def feature_frame(row: dict) -> pd.DataFrame:
    """Order the raw numeric values exactly as the saved pipeline expects."""
    ordered = load_model()["features"]
    return pd.DataFrame([{key: float(row[key]) for key in ordered}], columns=ordered)


def predict(row: dict) -> dict:
    """Return probability and label, or validation errors without a probability."""
    errors = validation_errors(row)
    if errors:
        return {"proba": None, "label": None, "threshold": None, "errors": errors}
    bundle = load_model()
    proba = float(bundle["pipeline"].predict_proba(feature_frame(row))[0, 1])
    threshold = float(bundle["threshold"])
    return {"proba": proba, "label": "Podium" if proba >= threshold else "No podium",
            "threshold": threshold, "errors": []}
