# Milestone 3 — Phase 2: grounded prompts (Aswar)

Use only the Milestone3_Aswar checkout. This cumulative bundle adapts Phase 1 and 2 to the actual contracts and adds Phase 3. No new dependencies.

## Interface (adapted to John and Omar)

`llm.client.answer(question, intent, slots, result, model_id, few_shot=False)` is the public historical QA entrypoint. `retrieval_context()` adapts Omar's rows, scope and empty flag, with John's intent and resolved slots. Cypher, params and graph remain in John's trace and are not included as evidence in the LLM prompt. Empty results skip the LLM. `PromptContext` remains available for low-level formatting; prediction explanations now use the separate validated Phase 3 entrypoint. See INTEGRATION.md.

```python
from llm.prompts import PromptContext, build_messages, no_evidence_answer
from llm.client import LLMClient

context = PromptContext(
    question='Who won the 2021 Monaco Grand Prix?',
    intent='race_result',
    entities={'race': 'Monaco Grand Prix', 'year': 2021},
    rows=[{'driver': 'Max Verstappen', 'position': 1}],
    retrieval_status='ok',
    scope_note='2021 Monaco Grand Prix result supplied by retrieval.',
)
# This is an illustrative fixture, not a database query.
answer = no_evidence_answer(context)
if answer is None:
    messages = build_messages(context, strategy='few_shot')
    result = LLMClient().complete(messages, model='nemotron-30b')
    answer = result.display_text
print(answer)
```

The public QA adapter always bypasses the LLM for empty results or non-QA routing. Evaluate refusal and empty-result behavior at the pipeline level, not by forcing an LLM call.

## Prompting strategies

- `zero_shot`: fixed system rules plus the current case.
- `few_shot`: identical rules/current case with three synthetic example pairs (historical result, prediction, insufficient data). Examples are never real F1 facts.
- The system prompt restricts factual claims to supplied evidence, distinguishes predictions from outcomes, forbids causal claims from feature associations, and instructs the model to report incomplete data and retrieval errors. This is not a guarantee against hallucinations or prompt injection; output validation is a later step.
- Tables preserve nulls, heterogeneous columns and escaped pipes/newlines. The default limit is 100 rows and 24,000 characters across message contents; this is not a tokenizer-based limit. Row truncation is disclosed to the LLM, and oversized prompts raise a clear exception instead of silently clipping evidence. Explicitly narrow the retrieval or adjust the budget to fit the chosen model.

## Run and test

```bash
python -m unittest discover -s tests -v
python -m llm.prompts
```

The second command prints both prompt variants using a synthetic example and needs no key. For live verification configure the ignored `.env` as described in PHASE1.md, then run `python -m llm.client`. To compare Phase 2 strategies fairly:

```python
from llm.prompts import STRATEGIES
for strategy in STRATEGIES:
    results = LLMClient().compare(build_messages(context, strategy))
    for result in results:
        print(strategy, result.model, result.actual_model, result.display_text,
              result.latency_ms, result.total_tokens, result.error)
```

This produces eight attempts (four models x two strategies) without substituting models on failure. Assess factual accuracy and unsupported claims against the evidence; no accuracy results are claimed here. Live availability and real grounding quality remain unverified.

## Original regression checks

15 Phase 2 tests and 9 Phase 1 regression tests passed. Phase 2 tests include mocked client transport, zero/few-shot parity, historical/prediction/hybrid cases, missing evidence, failed retrieval, heterogeneous rows, escaping, truncation and budget validation. No actual Neo4j or LLM calls are required for those tests.

## Commit only on Aswar's branch

Extract the bundle into your existing checkout, after checking for local changes. Do not overwrite any newer local Phase 1 modifications without reviewing them.

```bash
git switch Milestone3_Aswar
git add llm/prompts.py tests/test_prompts.py PHASE2.md
# If Phase 1 is not already committed, also stage its three files explicitly:
# git add llm/client.py tests/test_llm_client.py PHASE1.md
git commit -m "Implement Phase 2 grounded prompt strategies"
git push origin Milestone3_Aswar
```
