# Phase 4 — Streamlit integration

The app runs from `app.py` on `Milestone3_Aswar`. Work started from `fd1b609` with a clean worktree. See [README.md](README.md) for live launch instructions.

- **Graph Assistant** uses the existing conversation controller. Model B is optional. Each grounded turn stores the selected models and a deep copy of its evidence. Successful cards show the model's answer. Failed cards show **API connection error** and a deterministic reading of the returned rows.
- **Podium Prediction** has 24 model inputs. Chat handoffs use frozen imputer defaults for unsupplied inputs, with the qualifying availability flag kept separate. The historical loader is explicit. Changing the driver or race starts a fresh form. Derived overrides must agree with the inputs that determine them. The scored snapshot stores the saved model's threshold and a local SHAP image. Actual finish is queried separately after the explanation step.
- **Turn logs** use ignored `logs/pitwall_turns.jsonl`. Records include the question or submission, provenance, retrieval, prompts, answers and available request metrics. Local write failures go to server diagnostics.

The integration adds slot provenance to the pipeline, enables real backends by default and reports absent token counts as null. Missing Neo4j settings leave local SHAP available. The frozen model, graph schema and prompt strategies are used as shipped.

## Verification

| Command | Result |
| --- | --- |
| `python -m unittest discover -s tests -v` at baseline | 42 passed, 4 failed. The failing fixtures referenced retired model aliases or an obsolete provider key. |
| `python -m unittest discover -s tests -v` after implementation | 64 passed, including the repaired baseline fixtures and new Streamlit, prediction and logging tests. |
| `python -m preprocessing.selftest` | All 23 checks passed. Uses explicit chat stubs. |
| `python -m prediction.selftest --shap` | All six historical cases passed with the frozen model, plus form validation and target-race outcome isolation. |
| `python -m prediction.selftest --shap --live` | The same local checks and all 42 live Neo4j retrieval fixtures passed, including the separate actual-finish lookup. |
| `python -m llm.client` | Nemotron, Gemini and LFM returned successful live responses. Both Gemma routes returned HTTP 429, so the command exited 1. |
| `python -m streamlit run app.py` | Ran locally on Streamlit 1.68.0. Chromium exercised both views, including real graph retrieval and historical scoring. |

### Live browser checks

- Nemotron and Gemini returned answers for the 2023 Italian Grand Prix podium. The inspector displayed directed Graphviz relationships, node and edge tables, the stored Cypher and parameters, and raw rows. A separate run also returned both the locally configured Nemotron and LFM answers. The ambiguous Schumacher question and a season follow-up resolved through the existing conversation state. The 2025 refusal left the inspector clear, with the older evidence available on explicit selection. A live 2005 Monaco pit-stop question returned no data and skipped both LLM calls.
- A historical Max Verstappen scenario for the 2023 Italian Grand Prix produced **86.3%**, **Podium**, and actual **P1** at the saved decision threshold of **23.348%**. Gemini returned the historical explanation. The Norris Miami handoff with grid P5 and training defaults produced **13.3%** and **No podium**. Both rendered real local SHAP. Nemotron reached its output limit on these explanation calls, and the UI displayed the deterministic explanation and the API error while preserving the score and graph evidence.
- Compared the native app with the supplied HTML at 1440×900 and 390×844, including chat, clarification, refusal, graph, prediction form and scored result. Checked 375 px for page overflow, used Enter to submit chat, and verified that navigation preserved the scored result until a field edit cleared it. The mobile layout uses the native sidebar drawer and stacked panels. Wide evidence scrolls within its card. Chromium reported no page or console errors on the tested workflow.

Full model-quality evaluation, the zero-shot versus few-shot experiment, and final submission are separate phases.
