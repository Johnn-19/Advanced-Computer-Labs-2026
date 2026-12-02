# CLAUDE.md — ACL 2026 F1 project (Team 106), Milestone 3

This file is read automatically by Claude Code. It gives the full context of the project so you can help
without re-deriving it. Details live in `docs/` and are imported at the bottom.

## What this repository is

GUC "Advanced Computer Lab" course project (Winter 2026, Dr. Nourhan Ehab), built on the Kaggle dataset
"Formula 1 World Championship (1950–2024)". Three milestones build on each other:

| Milestone | What it produced | Where it lives |
| --- | --- | --- |
| 1 (done) | Pre-race **podium prediction model** (HistGradientBoosting, 24 features), analysis, report | `project-acl-2026_MS1_finalSubmission.ipynb`, `ACL_Milestone1_Report_Team106.pdf`, `models/` |
| 2 (done) | **Neo4j knowledge graph** of the dataset (fixed schema) + 5 verification Cypher queries | `milestone2/Create_kg.py`, `milestone2/queries.txt`; graph hosted on Neo4j Aura |
| 3 (current, 30%) | **Graph-RAG F1 assistant** in Streamlit: grounded Q&A over the graph + podium prediction explainer | the rest of this repo |

**Milestone 3 deadline: 10 December 2026, 23:59.** Submission = this GitHub repo on branch `Milestone3`
(kept private; made public in the first 5 minutes of the evaluation).

## The one idea that drives every design decision

The knowledge graph and the saved podium model supply the **facts**. The LLM only turns those facts into
sentences. It never writes Cypher, never adds facts of its own, and never fills a gap when the graph returns
nothing. Grading is on integration, design, functionality and visible improvement attempts (no accuracy threshold).

## Hard rules (never break these)

1. **Do not change the Milestone 2 graph schema**: no renamed/removed labels, relationship types or
   properties, and **no new data added to the graph**. Features the graph lacks (standings, form) are
   computed from the Milestone 1 CSVs with the Milestone 1 leakage rules.
2. **Do not retrain or refit the podium model in the app.** Load `models/podium_model.joblib` (pipeline =
   median imputer + StandardScaler + HistGradientBoosting) and use its saved threshold.
3. **The LLM never writes Cypher.** Retrieval uses fixed, parameterised templates. **Never concatenate or
   f-string user text into Cypher**; always pass `$parameters`.
4. Every Cypher template returns **named columns** and ends with `LIMIT` or an aggregation.
5. Empty query result → reply "The knowledge graph has no data for that question" and **do not call the LLM**.
6. Failed/missing LLM call → UI shows exactly **"API connection error"**, and the answer falls back to a
   plain reading of the retrieved rows.
7. Missing required entity, or a name matching several drivers (e.g. "Schumacher") → **ask the user**, never guess.
8. Prediction explanations must **never present a SHAP contribution as a cause** of a podium.
9. **Secrets never get committed**: `config.txt` (Neo4j) and `.env` (LLM keys) are git-ignored. Do not print,
   read aloud, or copy their values into code, docs, logs or commits. Use `config.example.txt` / `.env.example`.
10. Out of scope: screenshot upload, photo input, voice, generated-chart path.

## Team and branches

Three people (the brief describes four parts; we merged them into three — see `docs/architecture_and_plan.md`):

- **Person 1 — John**: intent classification, entity extraction, session cache / follow-ups / clarifications, QA test set.
- **Person 2**: Cypher templates + retrieval, prediction module (features, model, SHAP), prediction form validation, error analysis.
- **Person 3**: LLM layer (prompts, client, fallback, model comparison, metrics) + Streamlit app + logging + integration.

(Omar and Aswar split Persons 2 and 3; confirm with the user who owns which before assuming.)

Branches: `Milestone3` (clean, final, submitted) ← `Milestone3_development` (integration) ← personal branches
`Milestone3_John`, `Milestone3_Omar`, `Milestone3_Aswar`. Work only on the personal branch you are on; merge
into `Milestone3_development` through GitHub pull requests; merge development into `Milestone3` only when it
works end to end. **Do not commit or push to `Milestone3` / `Milestone3_development` directly, and do not push
without the user asking.** Pull `origin Milestone3_development` into the personal branch regularly.

## Environment

- Windows 11, VS Code, PowerShell. Repo root: `C:\Users\john magdi\Desktop\Uni_Projects\ACL_2026_Sem1`.
  (The parent `Uni_Projects` folder has an unrelated empty git repo — always run git inside the repo root.)
- Python virtual env in `.venv` (git-ignored). Activate: `.\.venv\Scripts\Activate.ps1`.
- `requirements.txt` pins **scikit-learn==1.9.1** and **shap==0.54.1** — the model was saved with these; do not upgrade them.
- Neo4j Aura credentials in `config.txt` at the repo root (`URI=`, `USERNAME=`, `PASSWORD=`, optional
  `DATABASE=`), read **by key**. On John's laptop the URI uses `neo4j+ssc://` (TLS inspection on the machine breaks certificate verification with `neo4j+s://`). One shared Aura instance for the whole team: treat it as **read-only**
  (never run `Create_kg.py` or write queries without the team agreeing). Free instances pause; resume in the Aura console.
- LLM keys in `.env` (`GROQ_API_KEY`, `OPENROUTER_API_KEY`, …), loaded with `python-dotenv`.

## Commands

```powershell
.\.venv\Scripts\Activate.ps1          # every new terminal
pip install -r requirements.txt
python retrieval/graph.py             # Neo4j connectivity check (expects 51,113 nodes / 163,510 relationships)
streamlit run app.py                  # the app (once app.py exists)
```

## Repository layout (target)

```text
app.py                      Streamlit entry point (chat view + prediction view)
config.txt / .env           secrets, git-ignored (examples: milestone2/config.example.txt, .env.example)
preprocessing/              intent_rules.py, intent_embed.py, entities.py, session.py
retrieval/                  graph.py (Neo4j helpers, exists), templates.py (intent -> Cypher + scope notes)
llm/                        prompts.py, client.py, fallback.py
prediction/                 features.py (port of MS1 build_prerace_features), model.py, explain.py
models/                     podium_model.joblib, model_meta.json, shap_background.csv,
                            global_shap_importance.csv, feature_ranges.csv  (all exist)
data/                       intent_examples.json, intent_test.csv, qa_test.json, prediction_cases.json, MS1 CSVs
eval/                       eval_intent.py, eval_qa.py, eval_explain.py, qualitative_sheet.py
logs/turns.jsonl            one JSON line per chat turn (git-ignored)
milestone2/                 Create_kg.py, queries.txt, config.example.txt
docs/                       project documentation (imported below)
```

## Current status (update this section as work progresses)

- [x] Branches created; Milestone 2 files, `.gitignore`, folder skeleton committed
- [x] Milestone 1 model + metadata + SHAP background + global SHAP + feature ranges exported to `models/`
- [x] `.venv` + `requirements.txt` (pinned sklearn/shap)
- [x] `retrieval/graph.py` connectivity check passed (51,113 nodes / 163,510 rels; Leclerc 2022: 22 races, 291.0 pts, 3 wins, 11 podiums)
- [ ] LLM API keys obtained, `.env` filled
- [x] Interfaces agreed (see `docs/architecture_and_plan.md`; exact contract in `docs/person1_interface.md`)
- [x] **Person 1 done and merged** (PR #1): `preprocessing/` (rules + embedding + hybrid classifiers,
      entity extraction, session cache / follow-ups / clarifications), `pipeline.py` (`handle_message()`),
      `data/intent_examples.json`, `data/intent_test.csv` (66), `data/qa_test.json` (38), `eval/eval_intent.py`
      (rules 84.8% / embed 89.4% / hybrid 93.9%, hybrid deployed), `eval/eval_preprocessing.py` (38/38),
      `python -m preprocessing.selftest` (all pass). Uses stubs until `retrieval/templates.py` and `llm/client.py` exist.
- [ ] MS1 CSVs placed in `data/` (needed by `prediction/features.py`)
- [ ] Parts built → integrated (target 6 Dec) → evaluated → report + README (9–10 Dec)

## How to help well in this repo

- Read the relevant `docs/` file before writing code for a part.
- Keep functions matching the interface contract so the three parts plug together.
- Write code a student can explain in the evaluation: clear names, short functions, comments on *why*.
- Test Cypher in small steps; respect relationship directions (see `docs/kg_schema.md`).
- When adding a feature, also think about what the report and evaluation need (logs, metrics, examples).
- Explain git steps as PowerShell commands; the user is learning git.

## Detailed documentation

@docs/milestone3_requirements.md
@docs/kg_schema.md
@docs/milestone1_model.md
@docs/architecture_and_plan.md
@docs/person1_interface.md
