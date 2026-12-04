# F1 Pitwall — Phase 5 validation

**Status: PARTIAL.** The real Neo4j, conversation, saved model, SHAP, and Streamlit checks passed. The selected Gemini 3.5 Flash-Lite route generated grounded answers and explanations. The selected Gemini 3.8 Flash route returned HTTP 503 for each of the three comparison turns. The application displayed the common evidence fallback on those turns. The completion gate still requires successful grounded responses from both selected models.

## Checkout and environment

- Validated on December 3, 2026 in Windows 11 build 26300 with Python 3.12.5. Branch `Milestone3_Aswar` started at `b2606dfc8e1daf4566dee628a97e85e3b7d5ebd0`, one commit ahead of the local tracking ref. The eleven pre-existing modified files were `.env.example`, `INTEGRATION.md`, `PHASE4.md`, `README.md`, `llm/client.py`, `pipeline.py`, `tests/test_llm_client.py`, `tests/test_ui_integration.py`, `ui/chat.py`, `ui/components.py`, and `ui/session.py`. Work stayed on that branch and preserved the existing edits. There is no Phase 5 commit.
- Reviewed the Phase 4 implementation handoff, [Phase 4 report](PHASE4.md), and [Milestone 3 checklist](docs/milestone3_requirements.md). The native app already had both light-mode views. Reused the Phase 4 HTML comparison as the design baseline and reran behavior on the current checkout. Phase 4 provider responses describe a different active pair and do not count toward the current comparison.
- Working environment used Streamlit 1.68.0, Neo4j driver 6.4.1, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.9.1, SHAP 0.54.1, Matplotlib 3.11.2, joblib 1.6.0, sentence-transformers 6.3.0, and Playwright 1.65.3 with installed Chrome 158.0.8127.89. The existing `.venv` had no pip module and passed `uv pip check`. A separate Python venv installed `requirements.txt` (572.33s, exit 0), passed `python -m pip check`, and reproduced all six frozen scores. Package inventories and clean install output are under ignored `logs/phase5/`.
- Verified the team joblib loads with all 24 features in the saved order and the pre-race archive builds 24,551 rows. The on-disk model SHA-256 is `607266164c451d52d9c8826c0d2bbca563ac24b3392460e506ef8fc2da6433f3`. The ranges, SHAP background, global importance, metadata, entity dictionary and eight historical CSVs are present. Their SHA-256 hashes are in `logs/phase5/artifacts-sha256.txt`. No model, data, graph schema or gold fixture changes were needed.
- Both stub flags were set to `0` before importing the application for live checks. Verified that `pipeline.run_template` came from `retrieval.graph` and `pipeline.answer` from `llm.client`. The required Neo4j and Gemini settings were present. The optional database setting was unset. Read-only counts returned **51,113 nodes** and **163,510 relationships**.
- The ignored `.env` still specified Nemotron and LFM. The existing worktree restricted the Streamlit catalog to Gemini, so it actually selected the documented Gemini defaults. This run used that active UI pair and left the catalog and local configuration intact.

## Test matrix

Where a command runs a mixture of checks, the mode column identifies which parts use the real dependency. Times are elapsed on this workstation.

| IDs | Mode and expected result | Actual | Status | Evidence |
| --- | --- | --- | --- | --- |
| unit | Unittest regression, controlled failures, AppTest, some local model/SHAP | 70 passed, 0 skipped, exit 0, 17.18s wall time | PASS | `logs/phase5/unittest-final.txt` |
| preprocess | Preprocessing self-test with chat stubs | 23 passed, exit 0, 0.89s wall time | PASS | `python -m preprocessing.selftest` |
| prep-fixtures | Existing preprocessing evaluation, stub mode | 38 matched expected kind, intent and slots under stub rules, exit 0, 2.20s wall time | PASS | `logs/phase5/preprocessing/eval/results/preprocessing_qa.csv` |
| p2-01–p2-45 | 42 direct Neo4j fixture queries and 3 actual controller no-call cases | 41 nonempty, 1 empty, 1 clarification, 1 refusal and 1 prediction handoff | PASS | `logs/phase5/graph-matrix.jsonl` |
| qa-01–qa-38, qa-21-22-chain | Actual controller with real Neo4j where applicable and deterministic answer spy | 38 structured cases matched expected kind, intent, slots and dispatched template. The additional three-turn chain checked provenance and immutability | PASS | `logs/phase5/graph-matrix.jsonl` |
| route-p2-23/29/37–40, graph-sources | Six additional real routes and independent CSV/read-query cross-checks | 7 passed. Combined graph matrix 91 passed, exit 0, 14.09s inside harness | PASS | `logs/phase5/graph-matrix.jsonl` |
| pred-01–pred-06 | Frozen predictor, absolute tolerance 0.0001 | 6 passed in both environments. Working exit 0, 7.47s. Clean `pip check` and self-test exit 0, 23.50s | PASS | Prediction table below |
| shap-01–shap-06 | Real model, live SHAP and pre-race Neo4j facts | 6 passed, plus 42 direct retrieval checks and separate actual finish, exit 0, 28.07s | PASS | `python -m prediction.selftest --shap --live` |
| chat-a-01–03 | Real Gemini 3.5 Flash-Lite and UI retrieval | 3 grounded generated answers. Actual ID and token counts present | PASS | `logs/phase5/browser-evidence.json` |
| chat-b-01–03 | Real Gemini 3.8 Flash on the same three inputs | 3 HTTP 503 responses. No served IDs or usage values | FAIL | Same browser evidence and `logs/llm_calls.jsonl` |
| xai-ui-01–03 | Real model, SHAP, prior graph facts and Gemini explanation in Streamlit | 3 scores and 3 grounded generated explanations, including both classes | PASS | Browser evidence and three prediction captures |
| browser-main | Native Chrome, desktop and mobile, both views | 13 events, 9 provider requests, 0 page or console errors, exit 0, 55.00s inside harness | PASS | `logs/phase5/browser-evidence.json`, `*-desktop.png`, `*-mobile.png` |
| browser-supplement | Live clarification resolution with Model B explicitly set to Off, then a context-free manual prediction | 3 events, 2 requests to Gemini 3.5 Flash-Lite, exit 0, 15.34s inside harness | PASS | `logs/phase5/browser-supplement.json`, `chat-mobile-evidence.png`, `prediction-manual-desktop.png` |
| comparison | Two generated answers visible for the selected live pair | Blocked by the 3.8 Flash failures. Shared fallback passed for all 3 turns | BLOCKED | `chat-b-01–03` |
| registry-smoke | Broad provider registry invocation | Skipped. Would also call unrelated and paid routes | SKIPPED | Targeted browser smoke above |

Baseline had 64 passing unit tests, no skips and exit 0 in 17.91s wall time. The independent Phase 5 repros found mixed fallback text, accepted blank and unknown numeric inputs, inaccessible front-row conversion, a failed season-leader classification, a missing-race pit-stop request reported as a database error, and a football question handled as clarification. The first extended live matrix passed 85 of 87 checks, with failures at `route-p2-29` and `route-p2-37`. The final matrix preserved the gold fixtures and reran the affected routes.

## Graph and conversation evidence

| Intent and template | Direct real fixtures | Evidence checked |
| --- | --- | --- |
| `driver_season_stats` | p2-01–04, p2-41 | Leclerc 2022 matched the CSV at 22 events, 291 GP points and 11 podiums. `qa-21` reused driver 844 and changed only the two year slots to 2020. Neo4j returned 2 podiums and 98 GP points. The three-turn chain then changed only the driver to Norris, retained 2020, and preserved the two earlier snapshots |
| `driver_circuit_record` | p2-05–08, p2-43 | Required driver/circuit, optional year endpoints including null, and genuinely empty pre-debut results |
| `constructor_performance` | p2-09–12 | Team and year scope, classified entries and archived GP points |
| `head_to_head` | p2-13–16 | Shared races and comparison fields, optional constructor, directed examples derived from the same rows |
| `race_result` | p2-17–20 | Italian GP 2023 podium agreed with the CSV. Verstappen, Pérez, Sainz finished P1, P2, P3 from grid P2, P5, P1 |
| `qualifying_grid`, `qualifying_grid.driver` | p2-21–24 | Race-scoped grid and place gains plus driver/season poles and Q3 variant |
| `pit_stops` | p2-25–28 | Optional driver binding, per-driver rows, fastest Qatar 2023 duration 27.489s confirmed with a separate parameterized minimum query |
| `season_history`, `season_history.changes` | p2-29–32 | Single-season leaderboard and two-season changes. The QA fixture names the intent for the latter and dispatch correctly used its `.changes` template |
| `circuit_info` | p2-33–36 | Circuit location and archive race-history fields |
| `front_row_conversion` | p2-37–40 | Existing template reachable through chat. Confirmed circuit and date variants without a spurious driver slot |

All direct graph fixtures checked the exact registered Cypher, declared parameter keys and values, result shape, expected field and scope. The graph fixtures also checked unique node and edge IDs, valid directed endpoints and matching statements for `FOR_RACE`, `BY_DRIVER`, `FOR_CONSTRUCTOR` and `AT_CIRCUIT` where applicable. Tabular results carried no graph. Several fixtures intentionally share the same template inputs and ask for different returned fields, such as p2-13/15/16 and p2-18/20. The tests keep those fixture IDs and treat them as shared fact coverage.

The controller replayed setup turns in independent sessions. `qa-16` resolved Schumacher to Michael (driver 30), and follow-ups retained earlier turn snapshots. `qa-34` distinguished a race missing from entity resolution, while `qa-35/36` needed real Neo4j to confirm empty results. The answer spy verified one template execution and two calls with the same effective question, intent, slots, rows and strategy on successful comparison turns. Refusal, clarification and prediction handoff skipped both answer calls. The UI hid internal traces for unanswerable turns.

### Live provider results

| Question | 3.5 Flash-Lite, actual ID `gemini-3.5-flash-lite` | 3.8 Flash, requested ID `gemini-3.8-flash` |
| --- | --- | --- |
| Leclerc podiums in 2022 | Correct 11, 0.672s, 562 input and 17 output tokens | HTTP 503, 2.406s, usage unavailable |
| And in 2020? | Correct 2 podiums and matching supplemental figures, 0.797s, 576 and 59 tokens | HTTP 503, 7.516s, usage unavailable |
| 2023 Italian GP podium | Correct ordered names and constructors, 0.734s, 840 and 54 tokens | HTTP 503, 3.922s, usage unavailable |

The QA text matched the requested facts. The two season answers could state their Grand Prix-only scope more explicitly. Both visible cards used the logged retrieval wording for each affected turn. Only the failed card showed **API connection error**, and the 3.5 responses remained in the private turn logs. In a separate browser session with Model B explicitly set to Off, the Michael Schumacher clarification resolved to 123.0 GP points for 2001. Its 3.5 Flash-Lite response matched that row (0.641s, 576/19 tokens).

## Prediction and explanation evidence

The saved decision threshold was **0.23348363048066922**. Each local explanation returned 24 contributions and a closed waterfall figure. The reconstruction error is in probability units.

| ID | Archived scenario | Reference | Actual | Class | SHAP error | Elapsed including prior facts |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| pred-01 | Pérez, 2023 Italian GP | 0.3408 | 0.3407808798 | Podium | 5.55e-17 | 4.48s |
| pred-02 | Verstappen, 2023 Italian GP | 0.8633 | 0.8633408706 | Podium | 4.44e-16 | 1.50s |
| pred-03 | Hamilton, 2023 Italian GP | 0.0963 | 0.0962804483 | No podium | 9.71e-17 | 1.95s |
| pred-04 | Stroll, 2023 Italian GP | 0.0491 | 0.0490604500 | No podium | 2.08e-17 | 2.13s |
| pred-05 | Doohan, 2024 Abu Dhabi GP | 0.0041 | 0.0041200914 | No podium | 8.67e-19 | 2.26s |
| pred-06 | Alonso, 2024 Abu Dhabi GP | 0.0083 | 0.0082767618 | No podium | 1.73e-18 | 3.05s |

- In Chrome, Verstappen and Hamilton reproduced their frozen historical scores, P1 and P6 actual finishes, and the waterfall beside each explanation. Gemini 3.5 served both explanations in 1.204s and 1.265s respectively, with 3,490/257 and 3,530/322 input/output tokens. Verstappen's P2 grid contribution was +26.35 pp and Hamilton's career-start contribution was −5.92 pp. These and the other quoted magnitudes agreed with the signed local evidence. The explanations described model contributions and distinguished global importance.
- Norris's Miami handoff kept entered grid P5 and gray training defaults. Explicit Predict gave 0.1330287435 (**No podium**). The view labeled the actual P1 as a historical finish. Gemini 3.5 generated a grounded explanation in 1.140s with 3,497 input and 258 output tokens.
- The browser's context-free manual case used raw grid 0 and 20 cars. Effective grid was 20, relative grid was 1, and the pit-lane flag was 1. The score was 0.4387467422 (**Podium**), with no historical finish or prior facts. The explanation gave the correct signed local effects, including −9.03 pp for effective grid (1.172s, 3,366/231 tokens).
- Target-race outcome and standings changes in isolated in-memory fixture copies left the Pérez model row identical. Form history filters `date < race_date`, and preceding-round standings also require a strictly earlier date. Target entry and field inference uses grid, team and qualifying records. The UI now flags the archive field-size inference and directs the user to announced pre-race counts when archive entries are incomplete.
- The graph evidence checked both aggregates against each race's cutoff. For Monza 2023 the latest driver-at-circuit row was September 11, 2022 and the latest constructor row was August 27, 2023. For Miami 2024 those dates were May 7, 2023 and April 21, 2024. Invalid and undated facts were excluded by the adapter tests. Actual finishes were looked up separately after explanation. The live prediction prompts contained only the scored row, model and SHAP evidence, and verified prior records.

## Corrections, failure handling and logging

| Defect and root cause | Focused correction and regression |
| --- | --- |
| One failed comparison card left the other card's generated answer visible | Compute and save the common fallback once per affected turn, with original answers kept separately. AppTest covers A-only failure, B-only failure and both failures |
| Unrecognized inputs were dropped, and a cleared qualifying gap could be reimputed while qualifying was marked available | Reject unexpected direct and override keys, preserve explicit edits during archive loading, and require the gap when the qualifying flag is Yes. Controller regression covers empty, nonnumeric, nonfinite, huge, out-of-range, fractional integer, invalid binary and inconsistent inputs |
| Invalid SHAP evidence could still render as a plot | Suppress the invalid plot and retain the numeric score. The adapter checks evidence before transport. Regression verifies that malformed SHAP produces no request |
| Routing and template contracts disagreed on pit-stop entity requirements and the front-row template was stranded | Require a race for pit-stop queries and wire the existing conversion intent into rules, entities and QA prompts. Narrow vocabulary changes cover the season-leader wording and prevent “starters” from being treated as a driver typo. Controlled UI tests and real fixtures exercise the routes |
| A football question contained generic result wording and could be treated as an unresolved race | Recognize explicit football signals before clarification resolution. The test verifies refusal and an unchanged entity cache |
| Logs could retain URI or auth-header text and did not capture the common display fallback | Redact configured credentials and connection/header strings, record display text alongside original answers, and record skip reasons. Tests cover serialization and concurrent writes, unavailable usage, and write failures |

Controlled failures covered missing keys, HTTP 429, network errors, timeouts, malformed and empty responses, one or both providers failing, Neo4j failure, empty result, invalid prediction inputs, missing model, SHAP exception, invalid evidence, unavailable prior facts and unavailable actual finish. Schema and credentials stayed in place during injection. A valid score survived independent graph and explanation failures. Invalid inputs skipped scoring and produced no current probability.

The browser audit reconciled 16 unique events and 11 request records across the two captured sessions. It checked requested and served IDs, latency, token counts, equality of paired QA prompts and agreement between prompt evidence and saved rows. Double-clicks generated one event on both invalid and valid submissions. Navigation, tab changes, inspector toggles and input edits added no events or provider calls. AppTest instruments the costlier calls directly and checks historical trace selection, selector changes and navigation. The mobile session started with an independent conversation and form. Server logs use sanitized diagnostic types. User text uses native text, provider Markdown uses Streamlit's default HTML handling, and graph labels use quoted DOT strings and escaped legends. The inspected diff, reports and local JSONL files had zero matches for configured secrets or the Neo4j URI. Evidence and the audit summary are in ignored `logs/phase5/`. `.env` and both JSONL logs are also ignored.

## Milestone UI acceptance

| Requirement | Status | Evidence |
| --- | --- | --- |
| Exactly two light-mode views, responsive navigation and keyboard chat submission | PASS | Native Chrome at 1440×900 and 375×844, keyboard Enter, mobile sidebar open/close and current screenshots |
| Multi-turn chat, clarification, no-data/refusal and visible cache provenance | PASS | Browser clarification and no-call branches, `qa-15/16/21–28/34–37`, AppTest |
| Side-by-side IDs, comparison failure fallback and original metrics | PASS | Current browser cards and turn/request log reconciliation |
| Both selected providers generate a grounded answer in the same turn | BLOCKED | 3.8 Flash returned HTTP 503, 3.5 Flash-Lite grounded all three answers |
| Graph drawing, nodes, directed edges, statements, Cypher, params and raw rows | PASS | Browser Graph Data/Cypher/Raw Results tabs, 42 live direct fixtures, saved desktop graph capture |
| Chat handoff and manual form, gray defaults, feature validation and no autoscore | PASS | Browser handoffs and valid/invalid manual form, feature-controller regressions |
| Frozen probability/class, historical finish isolation, live waterfall and grounded explanation | PASS | Four browser scores and explanations, both labels, six frozen SHAP checks |
| Per-action logging and protection against UI rerun duplication | PASS | Browser events and controlled AppTest, logs kept locally |

## Reproduction

From the repository root in PowerShell, with the team artifacts and ignored `.env` in place:

```powershell
$phase5Python = '.\.venv\Scripts\python.exe'
uv pip check --python $phase5Python
& $phase5Python -m unittest discover -s tests -v
& $phase5Python -m preprocessing.selftest
& $phase5Python -m prediction.selftest
$env:USE_STUBS_RETRIEVAL = '0'
$env:USE_STUBS_LLM = '0'
& $phase5Python -m eval.validate_phase5
& $phase5Python -m prediction.selftest --shap --live
& $phase5Python -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8516
```

`python -m venv logs/phase5/clean-venv`, then `logs/phase5/clean-venv/Scripts/python.exe -m pip install -r requirements.txt` reproduced the clean setup. The clean install supports the same `-m pip check` and `-m prediction.selftest` commands. The preprocessing evaluation was run with both stub flags enabled and redirected via the existing evaluator's `ROOT` into `logs/phase5/preprocessing` to retain the tracked evaluation CSV. The default command is `python eval/eval_preprocessing.py`.

With the local server running, `& $phase5Python logs/phase5/browser_smoke.py` and `& $phase5Python logs/phase5/browser_supplement.py` replay the captured workflows with Playwright and Chrome on this machine. The main run used the questions in the live table, Schumacher clarification and football refusal, the empty 2005 Monaco pit-stop case, and the three contextual predictions above. Open the Graph Data, Cypher and Raw Results tabs on the Italian GP turn and use **Load historical pre-race inputs** for the historical prediction cases. The supplement switches Model B Off before resolving Schumacher and completes the manual grid-0 case. Review both `logs/pitwall_turns.jsonl` and `logs/llm_calls.jsonl` for exact inputs, outputs, IDs and snapshots. Repeating browser QA and explanation submissions makes real provider requests.

The Phase 5 working-tree changes are in `pipeline.py`, `preprocessing/{entities,intent_rules}.py`, `llm/prompts.py`, `contracts/samples/required_slots.json`, `prediction/{model,selftest}.py`, `ui/{chat,prediction,prediction_state,session,turn_logging}.py`, `tests/{test_turn_logging,test_ui_integration,test_ui_prediction}.py`, `eval/validate_phase5.py`, `INTEGRATION.md`, and this report. `git diff --check` passed. The checkout remains on `Milestone3_Aswar` with local edits and its original one-commit lead over the tracking ref.

## Phase 6 readiness

The 38 structured QA scenarios, 45 Person 2 fixtures, and six frozen prediction cases are intact. The Phase 5 evidence can inform selection of stable routes. The selected two-model comparison remains incomplete until 3.8 Flash or a deliberately configured pair passes a new targeted smoke. A third usable route, the formal 30+ QA and 5+ explanation evaluation, zero-shot versus few-shot, and the before/after improvement remain Phase 6 work. The earlier Phase 4 provider results do not establish current availability.
