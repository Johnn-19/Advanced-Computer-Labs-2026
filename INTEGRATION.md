# Milestone 3 integration

See [README.md](README.md) for the Streamlit launch, required artifacts and live configuration. [Phase 4](PHASE4.md) records verification from the merged `Milestone3_Aswar` checkout.

## Model IDs

The authoritative registry is `llm.client.MODELS`. The QA and prediction adapters accept these aliases and full provider IDs.

| Alias | Provider | Provider ID |
| --- | --- | --- |
| `nemotron-30b` | OpenRouter | `nvidia/nemotron-3.5-lightning:free` |
| `nemotron-super-vl` | OpenRouter | `nvidia/nemotron-3.5-super-vl:free` |
| `nemotron-ultra` | OpenRouter | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| `nemotron-nano-omni` | OpenRouter | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` |
| `flint-1.1` | OpenRouter | `recursive/flint-v1.1:free` |
| `gemini-3.5-flash-lite` | Gemini | `gemini-3.5-flash-lite` |
| `gemini-3.8-flash` | Gemini | `gemini-3.8-flash` |
| `gemini-3.6-flash` | Gemini | `gemini-3.6-flash` |
| `gemini-4-hydrogen` | Gemini | `gemini-4-hydrogen` |
| `gemini-3.1-flash-lite` | Gemini | `gemini-3.1-flash-lite` |
| `gemini-2.5-flash-lite` | Gemini | `gemini-2.5-flash-lite` |
| `lfm-1.7b` | OpenRouter | `liquid/lfm-3-1.7b:free` |
| `gemma-26b` | OpenRouter | `google/gemma-4-26b-a4b-it:free` |
| `gemma-31b` | OpenRouter | `google/gemma-4-31b-it:free` |
| `deepseek-flash` | DeepSeek (paid) | `deepseek-flash` |
| `deepseek-v4-pro` | DeepSeek (paid) | `deepseek-v4-pro` |

The Streamlit selectors offer `gemini-3.5-flash-lite`, `gemini-2.5-flash-lite`, `nemotron-super-vl`, `nemotron-30b`, `nemotron-ultra`, `nemotron-nano-omni`, `flint-1.1`, and `lfm-1.7b`. Each passed a live completion and a grounded F1 answer call on December 3, 2026. The defaults are `gemini-3.5-flash-lite` and `gemini-2.5-flash-lite`. Gemini 2.5 Flash-Lite requires prior Gemini 2.5 usage. The OpenRouter free routes share a daily request quota. [Gemini deprecations](https://ai.google.dev/gemini-api/docs/deprecations#gemini-2.5-flash-models) · [OpenRouter rate limits](https://openrouter.ai/docs/api_reference/limits)

Selected models are called as requested. Provider-reported IDs are recorded as `actual_model`. Missing token counts are null. The client uses temperature 0, a 1024-token output cap and a 30-second timeout per request.

## Interfaces

- `pipeline.handle_message(text, state)` takes the caller's conversation state. Retrieval runs once for the selected models. Set `state["model_b"] = None` to run Model A alone. With two models, calls are sequential. Clarifications and refusals do not query the graph. Empty results do not call the models. The Streamlit inspector reads the saved trace.
- `llm.client.answer(question, intent, slots, retrieval_result, model_id, few_shot=False)` returns the answer, request metrics and prompt. Each successful card displays its provider response. A failed card displays retrieved facts and a small rate-limit or connection-error caption. The loading dock closes automatically, with failed model retries available below the result.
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

The provider smoke test makes real requests to each registered model with a configured key, including the paid DeepSeek routes. The live prediction self-test requires the populated Neo4j graph. Model comparison and zero-shot versus few-shot evaluation are separate from these integration checks.
