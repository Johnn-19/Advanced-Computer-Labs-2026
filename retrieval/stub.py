"""STUB of Person 2's run_template() (agreed signature, sample data).

Used by pipeline.py while USE_STUBS_RETRIEVAL=1. Replace with retrieval/templates.py.
Returns the sample from contracts/samples/run_template.json, echoing the inputs.
"""
import json
from pathlib import Path

SAMPLE = json.loads((Path(__file__).resolve().parents[1] / "contracts" / "samples"
                     / "run_template.json").read_text(encoding="utf-8"))


def run_template(intent: str, slots: dict) -> dict:
    """Fake version with the agreed signature. Returns the sample, echoing the inputs."""
    out = dict(SAMPLE)
    out["template"] = intent
    out["params"] = {k: v for k, v in slots.items() if v is not None}
    return out
