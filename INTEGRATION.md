# Milestone 3 integration

See [README.md](README.md) for the Streamlit launch, required artifacts and live configuration. [Phase 4](PHASE4.md) records verification from the merged `Milestone3_Aswar` checkout.

## Model IDs

The authoritative registry is `llm.client.MODELS`. The QA and prediction adapters accept these aliases and full provider IDs.

| Alias | Provider | Provider ID |
| --- | --- | --- |
| `nemotron-30b` | OpenRouter | `nvidia/nemotron-3.5-lightning:free` |
| `gemini-3.5-flash-lite` | Gemini | `gemini-3.5-flash-lite` |
| `lfm-1.7b` | OpenRouter | `liquid/lfm-3-1.7b:free` |
| `gemma-26b` | OpenRouter | `google/gemma-4-26b-a4b-it:free` |
| `gemma-31b` | OpenRouter | `google/gemma-4-31b-it:free` |

The app defaults to Nemotron and Gemini when there are no valid overrides. Selected models are called as requested. Provider-reported IDs are recorded as `actual_model`. Missing token counts are null. The client uses temperature 0, a 1024-token output cap and a 30-second timeout per request.

## Interfaces

- `pipeline.handle_message(text, state)` takes the caller's conversation state. Retrieval is shared by both sequential model calls. Clarifications and refusals do not query the graph. Empty results do not call the models. The Streamlit inspector reads the saved trace.
- `llm.client.answer(question, intent, slots, retrieval_result, model_id, few_shot=False)` returns the answer, request metrics and prompt. If either comparison call fails, both visible columns use the same deterministic reading of retrieved rows. The successful response remains available in the local turn log.
- `llm.explanation.explain_prediction(row, prediction, explanation, model_id, few_shot=False, race_date=...)` validates evidence against the scored row and race date. See [Phase 3](PHASE3.md) for the evidence contract.
- The dedicated provider log is `logs/llm_calls.jsonl`. The app appends chat and prediction events to `logs/pitwall_turns.jsonl`. Both are local and ignored by Git.

## Verification commands

```sh
python -m unittest discover -s tests -v
python -m preprocessing.selftest
python -m prediction.selftest --shap
python -m llm.client
python -m prediction.selftest --shap --live
```

The provider smoke test makes real requests to each registered model. The live prediction self-test requires the populated Neo4j graph. Model comparison and zero-shot versus few-shot evaluation are separate from these integration checks.
