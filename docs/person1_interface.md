# Person 1 (John): how to use my part, and what your code must return

My part is finished and merged into `Milestone3_development`: intent classification, entity
extraction, the session cache / follow-ups / clarifications, and `pipeline.py`
(`handle_message()`). This page is the contract between my code and yours. If something here
does not fit what you need, tell me before changing it, so nothing breaks silently.

## 1. Setup and quick check (do this once after pulling)

```powershell
git pull origin Milestone3_development
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m preprocessing.selftest        # must end with ALL PASSED
```

- Run every command **from the repo root** (imports are `from preprocessing...`).
- The first run downloads the embedding model `all-MiniLM-L6-v2` (~90 MB, needs internet once).
- My part needs **no Neo4j and no LLM key**: names come from `data/entity_dicts.json`
  (a snapshot of the graph). Only `python -m preprocessing.entities --refresh` re-reads Neo4j.
- The pipeline defaults to the live modules. Set `USE_STUBS_RETRIEVAL=1` or `USE_STUBS_LLM=1` explicitly for local tests.

## 2. Person 3 (app): calling my code

```python
from pipeline import handle_message
from preprocessing.session import new_state

if "chat" not in st.session_state:
    st.session_state["chat"] = new_state()        # ONE state dict per user session
state = st.session_state["chat"]
state["model_a"], state["model_b"] = picked_a, picked_b   # the two models the user chose
state["few_shot"] = False                                  # optional
result = handle_message(user_text, state)                 # updates `state` in place
```

Keep passing the **same** `state` dict every turn: it holds the entity cache and any pending
clarifying question. Never rebuild it between messages, or follow-ups stop working.

### What `handle_message()` returns

| key | meaning |
|---|---|
| `kind` | `answer`, `clarify`, `refusal`, `empty`, `prediction`, or `error` |
| `reply` | text to show for clarify / refusal / empty / prediction / error (None for `answer`) |
| `answers` | for `answer` only: `{"model_a": {...}, "model_b": {...}}`, the two columns |
| `trace` | retrieval trace (None for refusals and clarifications, as the brief requires) |
| `cache` | the entity cache (ids) |
| `cache_labels` | readable cache, e.g. `{"driver": "Charles Leclerc (#844)", "season": "2022"}` → show in the cache panel |
| `changed_slots` | slots changed this turn → highlight them in the cache panel |
| `prefill` | for `prediction` only: `{"driver_id", "race_id", "grid"?, "quali_pos"?, "constructor_id"?}` |
| `debug` | message, masked text, classifier output, follow-up flag, notes (for the log) |

`trace` contains: `intent`, `slots`, `slot_labels`, `result` (exactly what `run_template()`
returned: cypher, params, rows, graph, scope), `filled_from_cache`, `notes`, `classifier`.

How to display each kind:
- `answer` → two columns from `answers`, each labelled with `answer["model"]`; if
  `answer["ok"]` is False, show only **"API connection error"** above that column's text
  (the text is then already the plain reading of the rows). Show the trace in an expander.
- `clarify` → show `reply` as an assistant message in the same thread (the next user message
  is automatically read as the answer).
- `refusal` → show `reply`, **no trace**.
- `empty` → show `reply` ("The knowledge graph has no data for that question"); no LLM was called.
- `prediction` → switch to the prediction view and fill the form from `prefill`
  (values not in `prefill` are defaults shown in gray).

## 3. Person 2 (retrieval): what `run_template()` receives and must return

File and name must be exactly `retrieval/templates.py` → `run_template(intent, slots)`.

You receive one of these intents (never `out_of_scope` or `podium_prediction`):
`driver_season_stats, driver_circuit_record, constructor_performance, head_to_head,
race_result, qualifying_grid, pit_stops, season_history, circuit_info`.

`slots` always has all these keys (None = not mentioned):

| slot | type | meaning |
|---|---|---|
| `driver_id`, `driver2_id` | int | `Driver.driverId` (second driver only for head-to-head) |
| `constructor_id` | int | `Constructor.constructorId` |
| `circuit_id` | int | `Circuit.circuitId` |
| `race_id` | int | `Race.raceId` (only when exactly one race matches) |
| `year_from`, `year_to` | int | season range, inclusive; one season = same value twice; clipped to 1950–2024; "career" = 1950–2024 |
| `race_name` | str | official Grand Prix name, e.g. "German Grand Prix" (info only) |
| `grid`, `quali_pos` | int | prediction only (grid 0 = pit-lane start) |

The required slots per intent are guaranteed filled before you are called
(`contracts/samples/required_slots.json`); everything else may be None, so build templates that
handle optional filters (e.g. `WHERE $constructor_id IS NULL OR c.constructorId = $constructor_id`).

Return a **dict** (sample: `contracts/samples/run_template.json`):
`{"template", "cypher", "params", "rows": [dicts], "graph": dict | None, "scope": str, "empty": bool}`.
No rows → return `rows: []` (or `empty: True`): my code then replies with the no-data sentence
and does not call the LLM. Raise an exception if Neo4j is unreachable: my code shows a friendly error.

## 4. Person 3 (LLM): what `answer()` receives and must return

File and name must be exactly `llm/client.py` → `answer(question, intent, slots, result, model_id, few_shot=False)`.

- `question`: the user's text (for a follow-up I add the earlier question in brackets, so the LLM has context).
- `result`: exactly the dict `run_template()` returned.

Return (sample: `contracts/samples/answer.json`):
`{"text", "ok", "model", "latency_s", "in_tokens", "out_tokens", "prompt"}`.
`model` and `prompt` are needed by the UI and the turn log. If the call fails, return
`ok: False` (or raise). `pipeline.py` then guarantees the brief's rule: the column gets
`error: "API connection error"` and a plain reading of the rows as its text. It also fills a
missing `model` with `model_id`.

## 5. Switching from stubs to the real code

When your file is merged, everyone sets in their own `.env`:
```text
USE_STUBS_RETRIEVAL=0   # after retrieval/templates.py exists
USE_STUBS_LLM=0         # after llm/client.py exists
```
then reruns `python eval/eval_preprocessing.py` (38 items). With real templates, items #35 and
#36 must give `empty`.

## 6. Please don't

- Edit files in `preprocessing/`, `pipeline.py`, `data/intent_*`, `data/qa_test.json` without
  telling me: the tests and the report numbers depend on them.
- Change the slot names or the return formats above without agreeing first.
- Put user text into Cypher strings: always use `$parameters`.
