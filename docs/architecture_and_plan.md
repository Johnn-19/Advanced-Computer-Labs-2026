# Milestone 3 architecture, design decisions and plan

Full human-readable roadmap (Claude Docs): https://claude.ai/artifact/5wa9kiQCYR1sU8Pwfkd9u1

## Pipeline

```text
QUESTION PATH
user message
  -> 1. Preprocessing: follow-up check -> intent classifier -> entity extraction -> session cache
        (missing/ambiguous entity -> clarification question; out_of_scope -> refusal, no trace;
         podium_prediction -> PREDICTION PATH)
  -> 2. Retrieval: pick Cypher template by intent (+ which entities exist) -> run with $params on Neo4j
        (no rows -> "The knowledge graph has no data for that question", no LLM call)
  -> 3. LLM layer: grounded prompt (persona / context / task) -> two selected models side by side
        (failure -> "API connection error" + rows-to-sentence fallback)
  -> 4. Chat view: answers, retrieval trace (intent, entities, Cypher + params, raw rows, subgraph), entity cache panel

PREDICTION PATH
chat entities (driver, race, stated values) or manual form
  -> feature row: user values > values computed from MS1 CSVs (leakage rules) > training medians (shown gray)
  -> validation (ranges from models/feature_ranges.csv; refuse + no probability if invalid)
  -> saved pipeline -> probability + class (threshold 0.2335) -> live SHAP
  -> explanation prompt (feature values, top +/− SHAP, MS1 global findings, graph facts before race date)
  -> prediction view: probability, class, actual finish (if race known), SHAP plot | LLM explanation
```

## Intent set (11 labels)

| Label | Brief row | Required entities | Example |
| --- | --- | --- | --- |
| `driver_season_stats` | Driver performance | driver, season or range | "How many podiums did Leclerc get in 2022?" |
| `driver_circuit_record` | Driver performance | driver + circuit (+ optional year cutoff) | "How many wins did Hamilton have at Silverstone before 2020?" |
| `constructor_performance` | Constructor performance | constructor, season or range | "How reliable was Williams between 2014 and 2021?" |
| `head_to_head` | Head-to-head | driver + driver2 (+ optional constructor) | "Who finished ahead more often, Norris or Ricciardo at McLaren?" |
| `race_result` | Race and circuit facts | race (GP name + year) | "Who won the 2019 German Grand Prix?" |
| `qualifying_grid` | Qualifying and grid | driver + season, or race | "Which driver gained the most places from the grid at Monza in 2021?" |
| `pit_stops` | Pit stops and strategy | race (+ optional driver) | "What was the fastest pit stop at the 2023 Qatar Grand Prix?" |
| `season_history` | Season and history | season, or two seasons | "Which drivers changed teams between 2020 and 2021?" |
| `circuit_info` | extra (10th) intent | circuit | "How many Grands Prix has Spa hosted, and where is it?" |
| `podium_prediction` | prediction path | driver + race (+ stated pre-race values) | "Predict Norris at the 2024 Miami Grand Prix from P5" |
| `out_of_scope` | refusal | none | "What tyres did Verstappen use in Abu Dhabi?" |

Each intent covers ≥ 4 genuinely different sub-questions (e.g. driver_season_stats: points / wins / podiums / average finish).
Multi-hop: driver_season_stats, driver_circuit_record, circuit_info, season_history. Multi-entity:
driver_circuit_record, head_to_head, season_history (team changes). New vs MS2: race_result, qualifying_grid,
pit_stops, circuit_info, season_history points leader, driver_season_stats podiums/avg finish.
Out-of-scope topics the graph cannot answer: tyres, lap times, sprints, weather, salaries/contracts, news after 2024, non-F1.

## Key design decisions
- **Neural intent approach: embedding similarity** (e.g. `all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`),
  with entity masking before embedding (`<DRIVER>`, `<CIRCUIT>`, `<YEAR>`), min score ≈ 0.45 and margin ≈ 0.05
  tuned on examples (never on the test set). Low score → `clarify`, not out_of_scope; out_of_scope needs another
  signal (no F1 entity/keyword, or an unsupported-topic keyword). Deploy whichever approach scores better (a
  rules-first + embedding-fallback hybrid is a candidate improvement).
- **Follow-up detection**: no intent keywords AND (starts with "and / what about / how about / same for" OR
  only entities/pronouns) → reuse cached intent.
- **Entity cache**: new message overwrites only the slots it names; out-of-scope never clears it; pronouns map to cached driver/team.
- **Entities resolve to ids** (driver_id, constructor_id, circuit_id, race_id, year_from, year_to) using
  dictionaries loaded from the graph + alias map + `unidecode` + `rapidfuzz` (high threshold) + longest-n-gram-first.
- **LLM providers**: free tiers via the OpenAI-compatible client (Groq, OpenRouter); ≥ 3 models of different
  families/sizes; `temperature=0`, ~300 max tokens. Rows passed as a small markdown table + a per-template scope note.
- **Prediction defaults**: if the race exists in the CSVs, compute the real feature row with the MS1 feature
  code; user-stated values override; remaining gaps = training medians. Everything the user did not type is gray.
- **Derived features computed, not typed** in the manual form (grid_rel, grid_minus_quali, pit_lane_start from grid = 0, …).
- **View switching**: sidebar radio bound to `st.session_state["view"]` (st.tabs cannot be switched from code).
- Cache heavy objects with `@st.cache_resource` (Neo4j driver, embedding model, joblib pipeline, SHAP explainer).

## Interface contract (keep these signatures so the parts plug together)

```python
# Person 1 — preprocessing/
classify(text: str) -> {"intent": str, "score": float, "status": "ok" | "clarify"}
extract(text: str, intent: str) -> {"slots": dict, "missing": list[str], "ambiguous": dict[str, list]}
update_cache(cache: dict, slots: dict) -> dict          # overwrite only the named slots

# Person 2 — retrieval/, prediction/
run_template(intent: str, slots: dict) -> {"template": str, "cypher": str, "params": dict,
                                          "rows": list[dict], "graph": dict | None, "scope": str}
predict(row: dict) -> {"proba": float, "label": str, "shap": dict[str, float]}

# Person 3 — llm/, app.py
answer(question, intent, slots, result, model_id, few_shot=False)
    -> {"text": str, "ok": bool, "model": str, "latency_s": float, "in_tokens": int, "out_tokens": int,
        "prompt": str}
    # pipeline.py fills a missing "model" and, when ok is False, sets error="API connection error"
    # and a plain reading of the rows as text. Full contract: docs/person1_interface.md
```

Session state keys: `view`, `messages`, `cache`, `pending_clarification`, `prefill`.
Turn log (`logs/turns.jsonl`): timestamp, message, intent, entities, template, cypher, params, rows, prompt,
and per model: answer, model id, latency, input tokens, output tokens.

## Team split (3 people)

| Person | Owns | Deliverables |
| --- | --- | --- |
| 1 (John) | Intent classification, entity extraction, session state | both classifiers, intent examples, labelled intent set (≥ 50), accuracy + confusion matrices, entity dictionaries, missing/ambiguous detection, entity cache + follow-ups, clarification turns, QA test set (≥ 30) |
| 2 | Graph retrieval and prediction | all Cypher templates, empty-result handling, subgraph data, prediction module, live SHAP + explanation context, prediction form ranges + validation, prediction cases (≥ 5), error analysis |
| 3 | LLM layer and Streamlit app | grounded + explanation prompts, LLM client + fallback, model comparison, zero vs few-shot, metrics, before-and-after, both Streamlit views, side-by-side answers, retrieval trace, turn log, integration |

## Timeline
| Dates | Phase | Gate |
| --- | --- | --- |
| 28–30 Nov | Setup (branches, model export, env, Neo4j check, keys, interfaces) | interfaces frozen |
| 1–4 Dec | Each person builds and unit-tests their part (with stubs for others) | |
| 5–6 Dec | Integrate in Streamlit | end-to-end demo works |
| 7–8 Dec | Evaluate, improve, rerun | code freeze |
| 9–10 Dec | Report, README, submit `Milestone3` by 23:59 | |

## Git workflow
- Personal branch → PR into `Milestone3_development` → (when working end to end) PR into `Milestone3`.
- Start of each work session: `git pull origin Milestone3_development` on the personal branch.
- Never commit `config.txt`, `.env`, `.venv/`, `logs/`.
