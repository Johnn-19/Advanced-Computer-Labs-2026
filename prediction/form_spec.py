"""Stable form entry point and derived-field helper for Streamlit."""
from math import isfinite

from prediction.model import FORM_SPEC


def _number(value):
    try:
        number = float(value)
        return number if isfinite(number) else None
    except (TypeError, ValueError):
        return None


def build_manual_features(inputs: dict) -> dict:
    """Calculate the form's derived values from raw grid, field and qualifying.

    Missing inputs stay missing so predict() can show a validation error.
    Use key 'grid' for the raw grid (zero is a pit-lane start). A caller with
    all 24 final model values can instead call predict() directly.
    """
    row = dict(inputs)
    raw = _number(row.pop("grid", row.get("grid_pos")))
    field = _number(row.get("field_size"))
    qualifying = _number(row.get("quali_pos"))

    effective = field if raw == 0 else raw
    row["grid_pos"] = effective
    row["pit_lane_start"] = int(raw == 0) if raw is not None else None
    row["has_quali"] = int(qualifying is not None)
    row["grid_rel"] = min(effective / field, 1.0) if effective is not None and field and field > 0 else None
    row["grid_minus_quali"] = effective - qualifying if effective is not None and qualifying is not None else None
    return row
