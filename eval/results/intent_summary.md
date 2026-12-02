# Intent classifier comparison

Test set: data/intent_test.csv, 66 questions, 11 intents. 'clarify' (asked to rephrase) counts as wrong in *accuracy*.

| method | accuracy | clarify_rate | accuracy_when_answered | ms_per_question |
|---|---|---|---|---|
| rules | 0.848 | 0.091 | 0.933 | 1.104 |
| embed | 0.894 | 0.045 | 0.937 | 262.010 |
| hybrid | 0.939 | 0.015 | 0.954 | 1.755 |

## Accuracy per intent

| intent | rules | embed | hybrid |
|---|---|---|---|
| circuit_info | 1.00 | 1.00 | 1.00 |
| constructor_performance | 1.00 | 1.00 | 1.00 |
| driver_circuit_record | 1.00 | 1.00 | 1.00 |
| driver_season_stats | 0.67 | 1.00 | 0.83 |
| head_to_head | 0.83 | 1.00 | 1.00 |
| out_of_scope | 1.00 | 0.33 | 1.00 |
| pit_stops | 0.83 | 0.83 | 1.00 |
| podium_prediction | 1.00 | 1.00 | 1.00 |
| qualifying_grid | 1.00 | 1.00 | 1.00 |
| race_result | 0.50 | 0.83 | 0.83 |
| season_history | 0.50 | 0.83 | 0.67 |

Deployed method in the app: **hybrid**
