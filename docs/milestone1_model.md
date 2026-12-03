# Milestone 1 podium model — what Milestone 3 reuses

Source notebook: `project-acl-2026_MS1_finalSubmission.ipynb` (run on Kaggle, scikit-learn pinned to 1.9.1,
`SEED = 42`). Report: `ACL_Milestone1_Report_Team106.pdf`. The model is **frozen**: Milestone 3 loads it, never refits it.

## Task
Predict, before a race starts, whether a driver finishes on the podium (`positionOrder <= 3`).
Modeling table: one row per (raceId, driverId), 24,551 rows, podium rate 13.6%. Real starts only, Indy 500
excluded, shared drives resolved, sprint results excluded.

Split by season: train ≤ 2019, validation 2020–2021, test 2022–2024.
Final model **Gradient Boosting** (sklearn `HistGradientBoostingClassifier`) in a Pipeline:
`ColumnTransformer(numeric: median SimpleImputer → StandardScaler; binary: most_frequent SimpleImputer)` → model.
Threshold = max F1 on validation = **0.2335**. Test: PR-AUC 0.709, ROC-AUC 0.938, F1 0.673 (grid-only rule PR-AUC 0.647).
Ablation (validation PR-AUC drop): grid+qualifying −0.094, grid −0.030, driver form −0.018, context −0.001.

## Exported files in `models/`
| File | Content |
| --- | --- |
| `podium_model.joblib` | dict: `pipeline` (full preprocessing + model), `features` (24, in order), `threshold`, `model_name`, `form_window` (20). **Original file from the MS1 submission.** |
| `model_meta.json` | features, feature_groups, binary/numeric lists, threshold, form_window, seed, sklearn 1.9.1, shap 0.54.1, SHAP setup |
| `shap_background.csv` | the 50 training rows (`X_train.sample(50, random_state=42)`) used as the SHAP background |
| `global_shap_importance.csv` | mean \|SHAP\| and mean SHAP per feature over 300 validation rows (global findings for the explanation prompt) |
| `feature_ranges.csv` | per feature: type, min, p01, median, p99, max, % missing (training set) → form validation + gray defaults |

Load:
```python
import joblib, pandas as pd
bundle = joblib.load("models/podium_model.joblib")
pipe, FEATURES, THRESHOLD = bundle["pipeline"], bundle["features"], bundle["threshold"]
X = pd.DataFrame([row])[FEATURES].astype(float)     # raw feature values, NaN allowed (pipeline imputes)
proba = float(pipe.predict_proba(X)[0, 1])
label = "Podium" if proba >= THRESHOLD else "No podium"
```

## The 24 features (6 groups; N = 20)

| Group | Feature | Meaning (all known before the race starts) |
| --- | --- | --- |
| Grid | `grid_pos` | starting slot; pit-lane start (`grid = 0`) = last slot (= field_size) |
| Grid | `grid_rel` | grid_pos / field_size, clipped at 1 (0 = front, 1 = back) |
| Grid | `pit_lane_start` | 1 if grid = 0 (binary) |
| Qualifying | `quali_pos` | qualifying position (missing before 1994 / no record) |
| Qualifying | `quali_gap_pct` | % gap of the driver's best Q1/Q2/Q3 time to the pole time of that race |
| Qualifying | `grid_minus_quali` | grid_pos − quali_pos (+ = penalty / pit lane, − = promoted) |
| Qualifying | `has_quali` | 1 if a qualifying record exists (binary) |
| Driver form | `drv_podium_rate_20` | podium share over the driver's previous 20 starts |
| Driver form | `drv_finish_pct_20` | mean finishing percentile (positionOrder / field_size) over previous 20 starts |
| Driver form | `drv_finish_rate_20` | share of previous 20 starts classified as finished |
| Driver form | `drv_career_podium_rate` | podium share over all previous career starts |
| Constructor form | `con_podium_rate_20` | podiums per car start over the constructor's previous 20 races (both cars aggregated per race first) |
| Constructor form | `con_finish_pct_20` | mean finishing percentile of the constructor over previous 20 races |
| Constructor form | `con_mech_dnf_rate_20` | mechanical DNFs per car start over previous 20 races |
| Standings | `drv_champ_pos` | driver's championship position after the **previous round** (capped at 30) |
| Standings | `drv_champ_pts_share` | driver's points / leader's points after the previous round |
| Standings | `drv_season_wins` | driver's wins this season before this race |
| Standings | `con_champ_pos` | constructor's championship position after the previous round |
| Standings | `con_champ_pts_share` | constructor's points / leader's points after the previous round |
| Standings | `is_season_opener` | 1 if round 1 (no standings yet) (binary) |
| Context | `field_size` | number of cars starting the race |
| Context | `is_home` | 1 if the circuit's country matches the driver's nationality (binary; mapping `NATIONALITY_TO_COUNTRIES`) |
| Context | `driver_age` | age in years on race day |
| Context | `career_starts` | number of starts before this race |

Binary features: `pit_lane_start`, `has_quali`, `is_season_opener`, `is_home`.

### Training-set ranges (`feature_ranges.csv`, min / median / max)
grid_pos 1 / 12 / 34 · grid_rel 0.029 / 0.52 / 1 · quali_pos 1 / 11 / 26 · quali_gap_pct 0 / 1.96 / 37.8 ·
grid_minus_quali −9 / 0 / 23 · rates and shares 0–1 · drv_champ_pos 1 / 13 / 30 · drv_season_wins 0 / 0 / 13 ·
con_champ_pos 1 / 6 / 21 · field_size 6 / 22 / 34 · driver_age 17.5 / 29.5 / 55.8 · career_starts 0 / 41 / 321.

## Leakage rules (must be reused when computing features in Milestone 3)
- Form features use **only races strictly before the race date**: `shift(1)` before every rolling/expanding
  statistic, per driver (across seasons) and per constructor (aggregate both cars per race first, then shift).
- First career start / first constructor race → form is NaN (imputed by the pipeline).
- Standings = standings **after the previous round of the same season**; round 1 → none (`is_season_opener = 1`).
  Drivers not yet ranked after round r−1 get 0 points share and rank = (number ranked) + 1.
- Post-race columns (`positionOrder`, `position`, `points`, `laps`, `time`, `milliseconds`, `fastestLap*`,
  `rank`, `status*`) are **never features** (`FORBIDDEN_FEATURES`).
- Notebook functions to port into `prediction/features.py` (Section 10 of the notebook):
  `check_prerace_record(record)` (leakage guard), `build_prerace_features(record)`
  (required: driverId, constructorId, and raceId or date+year+round+circuitId; optional: grid, field_size,
  quali_position, q1/q2/q3, pole_time; missing values stay NaN), `predict_podium(record)`,
  `record_from_tables(raceId, driverId)`, plus helpers `add_driver_form`, `add_constructor_form`,
  `previous_round_standings`, `past_rolling`, `time_to_seconds`, `NATIONALITY_TO_COUNTRIES`, `COUNTRY_ALIASES`,
  the status categories (`STATUS_CATEGORIES`, finished = "Finished" or "+N Lap(s)", mechanical list).
  These need the MS1 CSVs (results, races, drivers, qualifying, status, driver_standings, constructor_standings, circuits).

## Explainability setup (must be identical in Milestone 3)
- **SHAP permutation explainer on the whole pipeline**, applied to raw feature values:
  ```python
  def predict_proba_fn(X_array):
      return pipe.predict_proba(pd.DataFrame(X_array, columns=FEATURES))[:, 1]
  background = pd.read_csv("models/shap_background.csv")[FEATURES]
  explainer = shap.Explainer(predict_proba_fn, shap.maskers.Independent(background.values),
                             algorithm="permutation", feature_names=FEATURES, seed=42)
  exp = explainer(x_row_array, max_evals=40 * (2 * len(FEATURES) + 1), silent=True)[0]
  ```
- SHAP values are in **probability units** (+0.12 ≈ +12 percentage points); base value + Σ contributions = predicted probability.
- Plot: `shap.plots.waterfall(exp, max_display=12)` — labels already show raw feature values.
- MS1 also had LIME (`LimeTabularExplainer` on median-filled training data); Milestone 3 uses SHAP (allowed: "SHAP and/or LIME").
- MS1 global findings: grid and qualifying dominate; driver form next; context contributes almost nothing.
- Language rule from MS1 report: contributions describe **what the model relies on**, not causes.
