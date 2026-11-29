# Milestone 3 requirements (paraphrased checklist of the official brief)

Goal: an end-to-end **Graph-RAG Formula 1 assistant**. The Milestone 2 Neo4j graph grounds an LLM-based
system; the same app runs the Milestone 1 podium model and explains its prediction in plain language.
Symbolic reasoning (graph) + statistical reasoning (model, LLM) → less hallucination, more accuracy and interpretability.

## Two capabilities

1. **Grounded question answering** — classify intent → extract entities → run the matching Cypher template
   → pass only the retrieved rows to the LLM.
   Example: "How many wins did Hamilton have at Silverstone before 2020?"
2. **Prediction explainer** — either the chat routes a message about a driver to the prediction view with
   fields pre-filled, or the user enters pre-race features manually. The saved MS1 model predicts podium /
   no podium; an LLM explains it from live SHAP (and/or LIME) output plus pre-race graph facts.

## 1. Input preprocessing

### 1a. Intent classification (two approaches, compared on the same label set)
- **Rule-based**: keywords + patterns incl. paraphrase patterns, so reworded questions map to a question type.
- **Neural** — one of:
  - *Embedding similarity*: embed example phrasings per intent once; assign by cosine similarity to the
    nearest intent; use a **minimum score** and a **margin** (below minimum, or too close to the 2nd-best
    intent → ask the user to rephrase). Choose a suitable embedding model.
  - *LLM classification*: prompt with labels, short descriptions and a few examples; must return exactly one
    label; anything else or "unsure" → ask to rephrase.
- **Follow-ups**: a follow-up that names no new intent keeps the cached intent.
- With embeddings, a message must **not** be marked out-of-scope by similarity alone.
- **Labelled set**: ≥ 50 questions, ≥ 4 per intent, incl. out-of-scope; phrased differently from the
  classifier examples. Report **accuracy + confusion matrix** for each approach; justify which is deployed.
- Label set = the question types of Section 2 + an **out-of-scope** intent + a **podium-prediction** intent.

### 1b. Entity extraction
- Entity types: drivers, constructors, circuits, races (Grand Prix name + year), seasons / year ranges.
- Accept full name or surname; constructor short names / compact aliases ("redbull", "mercedes amg");
  circuit name or city.
- Missing required entity, or a name matching several drivers (e.g. "Schumacher") → **ask the user**.
- **Entity cache per session**: store the last entities; a follow-up reuses the cache and replaces only the
  slot the new message names:
  - "And in 2020?" keeps driver/team, replaces season.
  - "What about Norris?" keeps season, replaces driver.
  - "2021?" and "How many points did he score in 2019?" reuse the cached driver.
  - An out-of-domain question does **not** clear the cache.
- **Show the cache in the UI** so follow-ups are traceable.

## 2. Graph retrieval layer

A library of **parameterised Cypher templates**; the LLM does not write Cypher. Templates are deterministic,
take extracted entities as parameters, return named information.

### 2a. Question types (intents) — at least 10
At least one per row:

| Row | Example question types | Example question |
| --- | --- | --- |
| Driver performance | season points & wins; career podiums; average finish at a circuit | "How many podiums did Leclerc get in 2022?" |
| Constructor performance | season points; reliability over a period | "How reliable was Williams between 2014 and 2021?" |
| Head-to-head | teammate comparison in shared races | "Who finished ahead more often, Norris or Ricciardo at McLaren?" |
| Race and circuit facts | race winner & podium; races at a circuit; circuit location | "Who won the 2019 German Grand Prix?" |
| Qualifying and grid | poles; grid vs finish gains; Q3 appearances | "Which driver gained the most places from the grid at Monza in 2021?" |
| Pit stops and strategy | fastest pit stops in a race; average stops per driver | "What was the fastest pit stop at the 2023 Qatar Grand Prix?" |
| Season and history | championship points leader; drivers per season; team changes between seasons | "Which drivers changed teams between 2020 and 2021?" |

Requirements:
- ≥ 3 types cross **two or more hops** (e.g. Result→Race→Season, Result→Race→Circuit).
- ≥ 2 types take **more than one entity**.
- ≥ 6 of the 10 are **new** relative to the 5 Milestone 2 verification queries.
- An **out-of-scope** intent: unanswerable questions get a message that the assistant lacks the knowledge.
- A separate **podium-prediction** intent routes e.g. "Predict Norris at the 2024 Miami Grand Prix" to Section 4.
- 7 rows + out-of-scope + prediction = 9 → define at least **one more** intent to reach 10.
- Each intent must handle **4 different questions**, not 4 paraphrases.

### 2b. Cypher templates
- Cover all question types; one template may answer many questions; a type may need several templates.
- Use query parameters; never concatenate user text into Cypher.
- Respect Milestone 2 relationship directions and conventions; return named columns; end with LIMIT or an aggregation.
- Pass the extracted entities as parameters. **No rows → say the graph has no data**; do not let the LLM fill the gap.

## 3. LLM layer

### 3a. Grounded answers
Prompt in three parts:
- **Persona** (make it meaningful, not just "helpful assistant").
- **Context**: user question, detected intent, extracted entities, results.
- **Task**: answer using only the context; quote numbers exactly; say when context is insufficient; state
  the scope of the figures (what the data covers/excludes); never add a count or name not in the context.

Also:
- Answers conversational but precise; follow-ups supported via the entity cache.
- Compare **≥ 3 models** on the same prompts and the same retrieved context; mix families and sizes; free
  tiers / local open-weight models are fine (Groq, OpenRouter, Hugging Face, Ollama).
- Compare **zero-shot vs few-shot** (same model, same results, with/without worked example answers); report the difference.
- API key out of the repository.
- Failed call → interface shows only **"API connection error"**; answer falls back to a direct reading of the results.

### 3b. What the chat compares
- User picks **two** of the compared models; both answers shown **side by side** for the same question and results.
- The written evaluation reports all compared models.
- **Log every turn**: user message, intent, entities, template, Cypher, retrieved results, prompt, answer,
  model, latency, token counts.

## 4. Podium prediction explainer

Run the saved MS1 model on one feature row (pre-filled from chat or entered manually) and explain it without calling it a cause.

### 4a. Input modes
1. **Chat**: message about a driver + some pre-race info → podium-prediction intent → app switches to the
   prediction view, fills each field from extracted entities; **features not supplied get default values
   shown in gray**; user can edit any value, then presses **Predict**.
2. **Manual**: user enters the pre-race features the model expects. Designing this input is part of the task:
   per feature choose input type, **valid range (justified from the data)**, and guidance (labels, units,
   help text, limits). Missing or out-of-range value → refused with a clear message, **no probability returned**.

### 4b. Prediction
- Load the saved MS1 model **with its full preprocessing** from file; do not fit a new model.
- Return podium probability and class using the **MS1 threshold**.
- Compute the local explanation (SHAP and/or LIME) **live** for the scored row, with the **same explainer setup as MS1**.

### 4c. Explanation
Prompt receives: feature values; strongest positive and negative local contributions; MS1 global SHAP
findings; pre-race graph facts via Cypher templates (e.g. driver's record at the circuit, constructor
reliability), **restricted to races strictly before the scored race's date**.
The explanation must:
- say which features pushed the probability up / down and roughly by how much;
- be readable by a non-technical F1 fan;
- **not present a contribution as a cause** (high contribution = the model relies on that feature);
- not invent a feature, value or fact absent from the context.

## 5. User interface (Streamlit, two views)

**Chat view**
1. Ask a question; conversation history incl. clarifying questions in one thread.
2. Choose two LLMs and compare answers; each labelled with the model id; missing key / failed call → both
   columns still show the wording from the retrieved results; failure reported only as "API connection error".
3. View the retrieved context for in-domain answers. Retrieval trace shows:
   - detected intent and extracted entities;
   - for graph-shaped results (nodes + edges): the **subgraph** as a drawing, a node table, an edge table,
     and relationship statements like `(Result)-[:BY_DRIVER]->(Driver)` — not only JSON; for non-graph
     results (max, average) just the value;
   - the Cypher query and its parameters;
   - the raw results.
4. Out-of-domain refusal with **no retrieval trace** (unanswerable-by-graph and non-F1 questions).
5. The entity cache visible, so "And in 2020?" visibly uses the previous driver/team.

**Prediction view**
1. Arrive from chat with fields pre-filled, or enter features through the designed input.
2. See podium probability, predicted class, and the **actual finish when the race is known**.
3. See a local explanation plot (SHAP or LIME) beside the LLM explanation.

## 6. Experiments, results, improvements (final report)

- **System architecture** diagram: preprocessing → retrieval → LLM → interface, plus the separate prediction
  path; questions and predictions share one knowledge graph.
- **Question types and examples**: table of intents, entities each needs, one example phrasing, the template's result.
- **Intent comparison**: accuracy + confusion matrix for both approaches; which is deployed.
- **LLM comparison**: ≥ 3 models, same prompts, same retrieved context. Metrics: answer correctness (numbers
  and names from the original values), faithfulness (no extra counts/names), out-of-scope refusal,
  explanation fidelity (features named in the explanation match the top local contributions), mean latency,
  mean input and output tokens.
- **Qualitative sheet**: 1–5 fluency rubric for two raters + a causal-language flag, covering every compared
  model's answers to the 4 questions per intent (40 total). The script prints the items; scores filled by hand.
- **Error analysis**: failures grouped by stage (intent, entity, query, model misread the rows,
  hallucination) with examples.
- **Before-and-after note**: zero-shot vs few-shot on the same models and rows; then take the weakest metric
  of the first run, apply an improvement (prompt change, few-shot examples, better entity extraction), rerun,
  record both numbers.
- **Improvements**: enhancements made; at least one concrete issue faced and the fix.
- **Remaining limitations**.

**Test sets**
- ≥ 30 QA items across types, incl. ambiguous names, follow-ups, out-of-scope, empty results. Gold facts =
  results returned by the correct template **at evaluation time**, not hand-written numbers.
- ≥ 5 driver-and-race explanation cases incl. one predicted podium and one predicted non-podium.

## Task allocation in the brief (4 parts; we use 3 people — see architecture_and_plan.md)

1. Intent classification + entity extraction (1a + extraction in 1b, labelled set, confusion matrix, missing/ambiguous entities).
2. Graph retrieval (Section 2, empty results) + Section 4 prediction & explanation + QA test set + error analysis.
3. LLM layer (Section 3, model comparison, zero vs few-shot, metrics, before-and-after).
4. Session state & integration (cache, follow-ups, clarification turns, log, retrieval trace, Streamlit app,
   manual-input validation).

Each member is assessed mainly on the part they own; **every member must explain how a question flows through the whole pipeline**.

## Submission
- Branch **`Milestone3`** via the course form. Repo contains: preprocessing, templates, LLM layer, prediction
  module, interface, evaluation scripts, test sets, README explaining how to run the app, and the report.
- README states: how the pre-race features are computed; that the graph schema is unchanged; which kinds of questions are refused.
- Repo private; make public during the first 5 minutes of the evaluation.
