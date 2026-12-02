# ACL2 Milestone 3 — Aswar phases 1–3 handoff

## Scope

Cumulative overlay for `Milestone3_Aswar`; no teammate source files, secrets, model weights, or logs included. No remote branch updated. References checked through GitHub: John `Milestone3_John` (`docs/person1_interface.md`, `pipeline.py`, `contracts/samples/run_template.json`), Omar `Milestone3_Omar` (`prediction/model.py`, `prediction/explain.py`, `prediction/features.py`, `prediction/selftest.py`, `retrieval/graph.py`, `retrieval/history_queries.py`, `models/global_shap_importance.csv`).

## Before merge

Switch to the intended branch, ensure working tree is clean, extract the ZIP into repository root. Review diffs before staging. This overlay replaces our earlier files; do not overwrite unrelated changes. No additional dependencies for the LLM modules. For the team's pipeline tests use Python 3.10+ (John's type annotations) and team requirements.

```bash
git switch Milestone3_Aswar
git status --short
python -m unittest discover -s tests -v
```

With a read-only copy of John's pipeline.py (not copied into the overlay) set environment variable `ACL2_JOHN_PIPELINE` to its absolute path. The five routing tests then run against the actual four routing functions extracted using AST, without importing the rest of the pipeline. On a merged checkout they use root pipeline.py by default. Without either source, those five tests skip explicitly. Do not count skips as passes.

## Model IDs and configuration

Aliases and full provider IDs accepted by `answer()` and `explain_prediction()`:
- gpt-oss-20b — openai/gpt-oss-20b (Groq)
- gpt-oss-120b — openai/gpt-oss-120b (Groq)
- qwen-27b — qwen/qwen3.8-27b:free (OpenRouter)
- nemotron-30b — nvidia/nemotron-3.5-lightning:free (OpenRouter)

Use ignored `.env`; fill real credentials locally, never commit them. Set MODEL_A=gpt-oss-20b and MODEL_B=qwen-27b; both are otherwise placeholders in John's pipeline. Once both real modules are merged set USE_STUBS_RETRIEVAL=0 and USE_STUBS_LLM=0. During integration, provider IDs returned by the API are captured as actual_model, which should be checked in evaluation; missing usage is flagged with token_usage_available=false rather than counted as true zero usage. OpenRouter uses free IDs only; Groq use depends on the account's quota. Temperature 0; common 1024 output-token cap (includes any provider reasoning tokens); timeout 30 seconds per request. No automatic model substitution in comparisons.

## Public interface

```python
from llm.client import answer
out = answer(question, intent, slots, retrieval_result, 'gpt-oss-20b', few_shot=False)
```

Returns text, ok, model, latency_s, in_tokens, out_tokens, prompt (JSON-serialized messages), and additional actual_model, error, error_code, llm_called, token_usage_available metadata. On API error text is the deterministic reading of rows and scope. UI displays only `API connection error` as the error heading; internal codes are for debugging. The pipeline bypasses retrieval/LLMs on refusals or clarifications; no rows bypass generation. For historical QA, current evidence is identical across zero/few-shot variants when the prompt fits the budget. Oversized prompts fall back explicitly rather than silently truncating evidence. Full turn logs are a later UI/integration task; the existing per-request metrics log is retained and contains no raw prompts or answers.

Prediction: see PHASE3.md.

## Git after access is resolved

```bash
git switch Milestone3_Aswar
git add llm/client.py llm/prompts.py llm/explanation.py llm/explanation_prompts.py tests/test_llm_client.py tests/test_prompts.py tests/test_contracts.py tests/test_explanation.py tests/test_integration.py PHASE1.md PHASE2.md PHASE3.md INTEGRATION.md
git diff --cached --stat
git diff --cached --check
git commit -m "Adapt LLM contracts and implement Phase 3 prediction explanation"
git push origin Milestone3_Aswar
```

Then review PR to Milestone3_development; do not merge straight to submission branch. Confirm team requirements installed and use team model/data artifacts. After integration run `python -m unittest discover -s tests -v`, `python -m preprocessing.selftest`, `python -m prediction.selftest --shap`, `python -m llm.client`, then with Neo4j configured `python -m prediction.selftest --shap --live` and `python eval/eval_preprocessing.py`. Verify a real chat follow-up, refusal, empty retrieval and a real prediction explanation. Later implement full turn logging and Streamlit UI, and evaluate at least three models with both strategies. No accuracy claims until live evaluation.

## Verified in this run

24 original tests + 6 QA contract tests + 11 explanation tests + 5 routing tests = 46 passed. Routing tests used a temporary manually transcribed copy of John's four routing functions from the GitHub source (not the full pipeline), with mock retrieval, preprocessing helpers and API responses. No real model weights, SHAP computation, or Neo4j connection were executed. Direct git clone failed due to network/DNS access; GitHub connector reads succeeded. All four live smoke attempts stopped before HTTP calls due to absent API credentials. Write access previously returned 403 and was not retried; local overlay only as agreed.
