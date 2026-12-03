"""Consume Omar's actual prediction/explain_context contracts; never retrain or score."""
from dataclasses import dataclass
from collections.abc import Mapping
from datetime import date, datetime
from math import isfinite, fsum, isclose
from typing import Optional

from llm.explanation_prompts import build_explanation_messages, feature_display_value, feature_label


class ExplanationError(ValueError):
    pass


def number(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ExplanationError(f'{name} must be numeric')
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ExplanationError(f'{name} must be numeric') from None
    if not isfinite(result):
        raise ExplanationError(f'{name} must be finite')
    return result


def probability(value, name):
    value = number(value, name)
    if not 0 <= value <= 1:
        raise ExplanationError(f'{name} must be in [0, 1]')
    return value


def parse_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise ExplanationError('Invalid race date')
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ExplanationError('Invalid race date') from None


# Only the known aggregate columns in Omar's pre-race queries. Never accept an
# arbitrary historical payload, target-race result, or an undated aggregate.
GRAPH_COLUMNS = {
    'Circuit', 'Starts', 'Podiums', 'Latest_Date', 'Races', 'Entries',
    'Classified', 'Classified_Rate',
}


def prior_facts(facts, race_date):
    if not facts:
        return {}, 'No pre-race graph facts supplied.'
    if not race_date:
        return {}, 'Historical facts omitted because the scored race date is unknown.'
    cutoff = parse_date(race_date)
    safe, omitted = {}, False
    if not isinstance(facts, Mapping):
        raise ExplanationError('Invalid graph facts')
    for key, record in facts.items():
        if key not in {'driver_at_circuit', 'constructor_recent'} or not isinstance(record, Mapping) or not record:
            omitted = True
            continue
        try:
            latest = parse_date(record.get('Latest_Date'))
        except ExplanationError:
            omitted = True
            continue
        if latest >= cutoff:
            omitted = True
            continue
        safe[key] = {k: v for k, v in record.items() if k in GRAPH_COLUMNS}
        safe[key]['Latest_Date'] = latest.isoformat()
        omitted |= bool(set(record) - GRAPH_COLUMNS)
    return safe, 'Some historical facts were omitted because they could not be verified as pre-race evidence.' if omitted else None


@dataclass(frozen=True)
class ExplanationContext:
    proba: float
    label: str
    threshold: float
    base: float
    features: dict
    shap: dict
    top_up: tuple
    top_down: tuple
    global_importance: tuple
    graph_facts: dict
    graph_note: Optional[str]
    race_date: Optional[str]

    def evidence(self):
        return {'podium_probability_pct': self.proba * 100,
                'predicted_class': self.label, 'classification_threshold_pct': self.threshold * 100,
                'baseline_probability_pct': self.base * 100,
                'feature_values': self.features,
                'local_shap_percentage_points': {k: v * 100 for k, v in self.shap.items()},
                'top_positive': self.top_up, 'top_negative': self.top_down,
                'global_importance': self.global_importance,
                'pre_race_graph_facts': self.graph_facts, 'graph_note': self.graph_note,
                'race_date': self.race_date}


def adapt_prediction(row, prediction, explanation, *, race_date=None):
    """Validate full local SHAP additivity, feature identity, class and cutoff."""
    if not all(isinstance(x, Mapping) for x in (row, prediction, explanation)):
        raise ExplanationError('Expected row, prediction and explanation mappings')
    if prediction.get('errors'):
        raise ExplanationError('Prediction input is invalid: ' + '; '.join(map(str, prediction['errors'])))
    proba = probability(prediction.get('proba'), 'probability')
    threshold = probability(prediction.get('threshold'), 'threshold')
    expected = 'Podium' if proba >= threshold else 'No podium'
    if prediction.get('label') != expected:
        raise ExplanationError('Prediction label disagrees with threshold')
    base = probability(explanation.get('base'), 'baseline')
    raw = explanation.get('shap')
    if not isinstance(raw, Mapping) or not raw or set(raw) != set(row):
        raise ExplanationError('SHAP features must exactly match the scored feature row')
    if any(not isinstance(k, str) for k in row):
        raise ExplanationError('Feature names must be text')
    # Reject obvious post-race fields even if a malformed upstream payload supplies them.
    if set(row) & {'positionOrder', 'position', 'points', 'laps', 'statusId', 'actual_finish', 'finish_position'}:
        raise ExplanationError('Post-race feature in prediction row')
    features = {k: number(v, k) for k, v in row.items()}
    shap = {k: number(v, k) for k, v in raw.items()}
    if not isclose(base + fsum(shap.values()), proba, abs_tol=1e-6, rel_tol=0):
        raise ExplanationError('SHAP baseline plus contributions does not reconstruct probability')
    def ranked(positive):
        ordered = sorted(shap, key=shap.get)
        keys = [k for k in (reversed(ordered) if positive else ordered)
                if (shap[k] > 0 if positive else shap[k] < 0)][:3]
        return tuple({'feature': k, 'value': features[k], 'contribution_pp': shap[k]*100} for k in keys)
    # Recompute ranking from the full vector and check upstream summaries for consistency.
    up, down = ranked(True), ranked(False)
    for name, expected_rows in (('top_up', up), ('top_down', down)):
        supplied = explanation.get(name)
        if not isinstance(supplied, list) or len(supplied) != len(expected_rows):
            raise ExplanationError(f'Invalid {name} summary')
        for entry, expected_entry in zip(supplied, expected_rows):
            if (not isinstance(entry, Mapping) or entry.get('feature') != expected_entry['feature']
                    or not isclose(number(entry.get('value'), name), expected_entry['value'], abs_tol=1e-9)
                    or not isclose(number(entry.get('shap'), name)*100, expected_entry['contribution_pp'], abs_tol=1e-8)):
                raise ExplanationError(f'Inconsistent {name} summary')
    global_rows = explanation.get('global')
    if not isinstance(global_rows, list):
        raise ExplanationError('Invalid global importance')
    global_importance = []
    seen = set()
    for entry in global_rows:
        if not isinstance(entry, Mapping) or entry.get('feature') not in features or entry['feature'] in seen:
            raise ExplanationError('Unknown or duplicate global feature')
        seen.add(entry['feature'])
        score = number(entry.get('mean_abs_shap'), 'global mean absolute SHAP')
        if score < 0:
            raise ExplanationError('Negative global importance')
        global_importance.append({'feature': entry['feature'], 'mean_abs_shap_pp': score*100})
    global_importance.sort(key=lambda x: -x['mean_abs_shap_pp'])
    cutoff = parse_date(race_date).isoformat() if race_date is not None else None
    facts, note = prior_facts(explanation.get('graph_facts'), cutoff)
    if explanation.get('graph_error'):
        facts, note = {}, 'Historical graph context is unavailable.'
    return ExplanationContext(proba, expected, threshold, base, features, shap, up, down,
                              tuple(global_importance), facts, note, cutoff)


def deterministic_explanation(context):
    """Readable and auditable even when no provider works."""
    lines = [f'The model gives the driver a {context.proba*100:.2f}% chance of a podium. '
             f'Its cutoff for **Podium** is {context.threshold*100:.2f}%. '
             f'The predicted class is **{context.label}**. The model starts from a {context.base*100:.2f}% baseline.']
    for title, rows in [('What raised the estimate', context.top_up), ('What lowered the estimate', context.top_down)]:
        if not rows:
            continue
        contributions = []
        for entry in rows:
            feature = entry['feature']
            value = feature_display_value(feature, entry['value'])
            contributions.append(f"- {feature_label(feature).capitalize()} ({value}) · "
                                 f"{entry['contribution_pp']:+.2f} percentage points")
        lines.append(f'**{title}**\n\n' + '\n'.join(contributions))
    if context.global_importance:
        labels = ', '.join(feature_label(entry['feature']) for entry in context.global_importance[:3])
        lines.append(f'Across races, the model pays most attention to these features: {labels}.')
    if context.graph_facts:
        from llm.prompts import format_table
        lines.append('**Pre-race records**\n\n' + format_table(list(context.graph_facts.values())))
    if context.graph_note:
        lines.append(context.graph_note)
    lines.append('These contributions describe how the model arrived at its estimate.')
    return '\n\n'.join(lines)


def explain_prediction(row, prediction, explanation, model_id, few_shot=False, *, race_date=None, client=None):
    """UI-facing explanation; same metadata as answer(). Invalid evidence is never sent."""
    from llm.client import LLMClient, answer_result, resolve_model, skipped_answer
    try:
        context = adapt_prediction(row, prediction, explanation, race_date=race_date)
    except (ExplanationError, TypeError, ValueError) as exc:
        result = skipped_answer(model_id, 'Cannot explain this prediction: ' + str(exc), 'invalid_prediction_evidence')
        result['evidence_valid'] = False
        return result
    fallback = deterministic_explanation(context)
    messages = []
    try:
        messages = build_explanation_messages(context, few_shot=few_shot)
        result = answer_result((client if client is not None else LLMClient()).complete(messages, resolve_model(model_id)), messages, model_id, fallback)
    except (ValueError, TypeError, OSError):
        result = skipped_answer(model_id, fallback, 'API connection error', messages)
        result['error_code'] = 'invalid_model_or_prompt'
    result['evidence_valid'] = True
    return result
