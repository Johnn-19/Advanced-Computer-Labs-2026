# Phase 3 — Prediction explanation

Consumes the actual Omar interfaces, without importing or changing the prediction model. The application will call `prediction.model.predict(row)` and `prediction.explain.explain_context(row, context=...)`, then pass their outputs to our adapter.

```python
from llm.explanation import explain_prediction
# row = built['row']; predicted = predict(row); xai = explain_context(row, context=built['context'])
# Pass only the scored race's date, not the actual result:
answer = explain_prediction(row, predicted, xai, 'nemotron-30b',
                            few_shot=False, race_date=built['context']['race_date'])
```

For manually entered scenarios without a known date use `race_date=None`. Historical facts are omitted when their date cannot be verified. Do not call SHAP for invalid model inputs; the adapter also rejects invalid inputs defensively. Use `answer['evidence_valid']` to distinguish invalid evidence from a failed API call; do not show the probability for invalid prediction inputs. A valid model prediction with unavailable SHAP should be displayed separately, not fabricated into an explanation. Keep `xai['figure']` in the UI and close it when no longer needed; do not serialize it to the LLM. Look up actual finish separately for display only.

## Checks

- Probability and threshold finite and within [0,1]; label agrees with model's supplied threshold.
- Feature vector and SHAP vector have identical feature keys and finite numeric values.
- Baseline + full SHAP vector reconstructs probability within 1e-6 absolute tolerance.
- Top-three positive/negative summaries verified against full vector using Omar's tie ordering.
- Global importance interpreted separately from local effects.
- Only Omar's two known graph aggregates accepted, and only with Latest_Date strictly before the scored race date. Unknown or post-race fields omitted. This is a defensive boundary, not independent verification of upstream Cypher.
- Multiply probability-space contributions by 100 for percentage points. No causal language or guarantees in deterministic fallback; prompt instructs models likewise, but live compliance needs measurement.
- Both prompt strategies share the same current case; only the worked example differs.
- On provider failure the deterministic explanation preserves prediction, threshold, baseline, top signed contributions, global importance and available prior facts. No alternative model is substituted.

## Status

Unit and contract tests use synthetic, mathematically consistent SHAP values in Omar's real schema. The frozen joblib and live SHAP explainer have not been executed in this runtime. Full verification after merging: `python -m prediction.selftest --shap` and, with Neo4j credentials, `python -m prediction.selftest --shap --live`.
