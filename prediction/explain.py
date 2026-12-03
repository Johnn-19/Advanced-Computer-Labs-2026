"""Live local SHAP and grounded evidence for prediction explanations."""
from functools import lru_cache
from threading import Lock

import pandas as pd

from prediction.model import MODEL_DIR, feature_frame, load_model, validation_errors

_plot_lock = Lock()

@lru_cache(maxsize=1)
def _reference_data():
    columns = load_model()["features"]
    background = pd.read_csv(MODEL_DIR / "shap_background.csv").loc[:, columns]
    global_importance = pd.read_csv(MODEL_DIR / "global_shap_importance.csv")
    return background, global_importance.to_dict("records")


def explain_context(row: dict, race_id=None, driver_id=None, *, context=None) -> dict:
    """Explain probability in percentage-point units and attempt prior graph evidence."""
    import shap

    errors = validation_errors(row)
    if errors:
        raise ValueError(" ".join(errors))
    bundle = load_model()
    columns = bundle["features"]
    background, global_importance = _reference_data()

    def podium_probability(values):
        typed = pd.DataFrame(values, columns=columns)
        return bundle["pipeline"].predict_proba(typed)[:, 1]

    # Reusing the same frozen training reference keeps the baseline comparable.
    # An explainer per request gives repeatable permutation sampling with seed 42.
    masker = shap.maskers.Independent(background.to_numpy())
    explainer = shap.Explainer(podium_probability, masker, algorithm="permutation",
                               feature_names=columns, seed=42)
    values = explainer(feature_frame(row).to_numpy(),
                       max_evals=40 * (2 * len(columns) + 1), silent=True)[0]
    scores = dict(zip(columns, map(float, values.values)))
    ordered = sorted(scores, key=scores.get)
    top_up = [{"feature": k, "value": float(row[k]), "shap": scores[k]}
              for k in reversed(ordered) if scores[k] > 0][:3]
    top_down = [{"feature": k, "value": float(row[k]), "shap": scores[k]}
                for k in ordered if scores[k] < 0][:3]

    with _plot_lock:
        figure = shap.plots.waterfall(values, max_display=12, show=False).figure

    graph_facts = {}
    graph_error = None
    if context is None and (race_id is not None and driver_id is not None):
        from prediction.features import build_features
        context = build_features(race_id, driver_id)["context"]
    if context and context.get("constructor_id") is not None:
        from neo4j.exceptions import DriverError, Neo4jError
        from retrieval.graph import prediction_facts
        try:
            graph_facts = prediction_facts(context["race_date"], context["driver_id"],
                                           context["circuit_id"], context["constructor_id"])
        except (OSError, DriverError, Neo4jError, KeyError):
            graph_error = "Historical graph context is unavailable."
    return {"base": float(values.base_values), "shap": scores, "top_up": top_up,
            "top_down": top_down, "global": global_importance,
            "graph_facts": graph_facts, "graph_error": graph_error, "figure": figure}
