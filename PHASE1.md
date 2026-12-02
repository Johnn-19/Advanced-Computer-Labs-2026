# Milestone 3 — Phase 1 (Aswar)

Copy the cumulative bundle into the root of the existing `Milestone3_Aswar` checkout. No dependencies beyond Python 3.9+ are required. Keep the repository's existing `.env.example` and `.gitignore`.

Create a root `.env` with `GROQ_API_KEY` and `OPENROUTER_API_KEY` (or set those environment variables). Do not commit `.env`. Use public F1 data, not personal or confidential information, with free endpoints. Groq usage is subject to your account's plan and limits; OpenRouter IDs explicitly use `:free`.

Run offline tests:

```sh
python -m unittest discover -s tests -v
```

Run live smoke tests (each model independently; exit code 1 on any failure):

```sh
python -m llm.client
```

Usage:

```python
from llm.client import LLMClient
client = LLMClient()
messages = [{'role': 'user', 'content': 'Explain what a podium finish means.'}]
result = client.complete(messages, 'gpt-oss-20b')
print(result.display_text)
results = client.compare(messages)
result, attempts = client.complete_with_fallback(messages)
```

`complete` and `compare` do not substitute models. `complete_with_fallback` tries another provider first, then remaining models. Inspect `actual_model`, `latency_ms`, token counts, and error status; metrics are also appended to ignored `logs/llm_calls.jsonl`. A missing provider token count remains null rather than estimated. Timeout is per HTTP attempt, not an overall deadline. The code records provider-reported model IDs; live evaluation should verify them before accepting results. Default temperature is 0, maximum output budget is 1024 tokens, and timeout is 30 seconds. The public answer() adapter now implements John’s contract; see INTEGRATION.md. Optional automatic provider fallback is not used by answer() or explain_prediction(). The test suite uses mocked network responses and does not establish live model availability. No credentials are included.

For the original Phase 1 alone the following was the commit sequence. For the cumulative bundle use the commands in INTEGRATION.md instead.

```sh
git switch Milestone3_Aswar
git add llm/client.py tests/test_llm_client.py PHASE1.md
git commit -m "Implement Phase 1 LLM provider client and tests"
git push origin Milestone3_Aswar
```
