"""Provider-independent LLM client; Python 3.9+, standard library only."""
import json
import os
import time
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
PROVIDERS = {
    'groq': ('https://api.groq.com/openai/v1/chat/completions', 'GROQ_API_KEY'),
    'openrouter': ('https://openrouter.ai/api/v1/chat/completions', 'OPENROUTER_API_KEY'),
    'gemini': ('https://generativelanguage.googleapis.com/v1beta/openai/chat/completions', 'GEMINI_API_KEY'),
    'deepseek': ('https://api.deepseek.com/chat/completions', 'DEEPSEEK_API_KEY'),
}
MODELS = {
    'gemma-26b': ('openrouter', 'google/gemma-4-26b-a4b-it:free'),
    'gemma-31b': ('openrouter', 'google/gemma-4-31b-it:free'),
    'lfm-1.7b': ('openrouter', 'liquid/lfm-3-1.7b:free'),
    'nemotron-30b': ('openrouter', 'nvidia/nemotron-3.5-lightning:free'),
    'nemotron-super-vl': ('openrouter', 'nvidia/nemotron-3.5-super-vl:free'),
    'nemotron-ultra': ('openrouter', 'nvidia/nemotron-3-ultra-550b-a55b:free'),
    'nemotron-nano-omni': ('openrouter', 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free'),
    'flint-1.1': ('openrouter', 'recursive/flint-v1.1:free'),
    'gemini-3.5-flash-lite': ('gemini', 'gemini-3.5-flash-lite'),
    'gemini-3.8-flash': ('gemini', 'gemini-3.8-flash'),
    'gemini-3.6-flash': ('gemini', 'gemini-3.6-flash'),
    'gemini-4-hydrogen': ('gemini', 'gemini-4-hydrogen'),
    'gemini-3.1-flash-lite': ('gemini', 'gemini-3.1-flash-lite'),
    'gemini-2.5-flash-lite': ('gemini', 'gemini-2.5-flash-lite'),
    'deepseek-flash': ('deepseek', 'deepseek-flash'),
    'deepseek-v4-pro': ('deepseek', 'deepseek-v4-pro'),
}

PAID_MODELS = frozenset({'deepseek-flash', 'deepseek-v4-pro'})
DEFAULT_MODEL = 'nemotron-30b'


def resolve_model(model_id):
    if model_id in MODELS:
        return model_id
    for alias, (_, provider_id) in MODELS.items():
        if provider_id == model_id:
            return alias
    raise ValueError('Unknown model ID')


def load_keys(path=ROOT / '.env'):
    names = {p[1] for p in PROVIDERS.values()}
    values = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            key, sep, value = line.strip().partition('=')
            if sep and key.strip() in names:
                values[key.strip()] = value.strip().strip('"').strip("'")
    return {k: os.environ.get(k, values.get(k, '')).strip() for k in names}


@dataclass(frozen=True)
class Result:
    model: str
    provider: str
    requested_model: str
    latency_ms: int
    text: Optional[str] = None
    actual_model: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self):
        return self.error is None and bool(self.text)

    @property
    def display_text(self):
        return self.text if self.ok else 'API connection error'


class LLMClient:
    def __init__(self, keys=None, timeout=30, max_tokens=1024, temperature=0,
                 log_path=ROOT / 'logs' / 'llm_calls.jsonl', transport=None):
        if timeout <= 0 or not 1 <= max_tokens <= 4096 or not 0 <= temperature <= 1:
            raise ValueError('Invalid generation settings')
        self.keys = load_keys() if keys is None else dict(keys)
        self.timeout, self.max_tokens, self.temperature = timeout, max_tokens, temperature
        self.log_path = Path(log_path) if log_path is not None else None
        self.transport = transport or urlopen

    def _record(self, result):
        if self.log_path is not None:
            event = asdict(result)
            event.pop('text')
            event['timestamp'] = time.time()
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open('a', encoding='utf-8') as file:
                    file.write(json.dumps(event) + '\n')
            except OSError:
                logging.getLogger(__name__).warning('Could not write LLM metrics')
        return result

    def complete(self, messages, model=DEFAULT_MODEL):
        """Exact model only: no substitution for evaluation."""
        if model not in MODELS:
            raise ValueError('Unknown model alias')
        if not isinstance(messages, (list, tuple)) or not messages or any(
            not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant')
            or not isinstance(m.get('content'), str) for m in messages
        ):
            raise ValueError('Invalid messages')
        provider, model_id = MODELS[model]
        url, key_name = PROVIDERS[provider]
        started = time.monotonic()

        def finish(**kwargs):
            return self._record(Result(model, provider, model_id,
                round((time.monotonic() - started) * 1000), **kwargs))

        key = self.keys.get(key_name)
        if not key:
            return finish(error='missing_key')
        payload = {'model': model_id, 'messages': list(messages), 'temperature': self.temperature}
        if provider in ('groq', 'gemini'):
            payload.update(max_completion_tokens=self.max_tokens, reasoning_effort='low')
        elif provider == 'deepseek':
            payload.update(max_tokens=self.max_tokens, thinking={'type': 'disabled'})
        else:
            payload.update(max_tokens=self.max_tokens, provider={'allow_fallbacks': False})
        request = Request(url, data=json.dumps(payload).encode(), method='POST',
                          headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with self.transport(request, timeout=self.timeout) as response:
                data = json.loads(response.read())
            choice = data['choices'][0]
            text = choice['message']['content']
            text = text.strip() if isinstance(text, str) else ''
            usage = data.get('usage') or {}
            reason = choice.get('finish_reason')
            # OpenRouter may return a dated variant or remove the :free route suffix;
            # record actual identity for evaluation rather than silently relabeling it.
            return finish(text=text or None, actual_model=data.get('model'),
                prompt_tokens=usage.get('prompt_tokens'), completion_tokens=usage.get('completion_tokens'),
                total_tokens=usage.get('total_tokens'), finish_reason=reason,
                error='truncated' if reason == 'length' else 'empty_response' if not text else None)
        except HTTPError as exc:
            return finish(error=f'http_{exc.code}')
        except TimeoutError:
            return finish(error='timeout')
        except URLError as exc:
            return finish(error='timeout' if isinstance(exc.reason, TimeoutError) else 'network')
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            return finish(error='invalid_response')

    def compare(self, messages):
        return [self.complete(messages, alias) for alias in MODELS]

    def complete_with_fallback(self, messages, model=DEFAULT_MODEL):
        if model not in MODELS:
            raise ValueError('Unknown model alias')
        others = sorted((m for m in MODELS if m != model and m not in PAID_MODELS),
                        key=lambda m: MODELS[m][0] == MODELS[model][0])
        attempts = []
        for alias in [model] + others:
            attempts.append(self.complete(messages, alias))
            if attempts[-1].ok:
                break
        return attempts[-1], attempts


def answer_result(result, messages, model_id, fallback):
    """Public UI contract, preserving the selected model on failure."""
    return {'text': result.text if result.ok else fallback, 'ok': result.ok,
            'model': model_id, 'latency_s': result.latency_ms / 1000,
            'in_tokens': result.prompt_tokens, 'out_tokens': result.completion_tokens,
            'total_tokens': result.total_tokens, 'finish_reason': result.finish_reason,
            'provider': result.provider,
            'prompt': json.dumps(messages, ensure_ascii=False),
            'actual_model': result.actual_model, 'error': None if result.ok else 'API connection error',
            'error_code': result.error, 'llm_called': result.error != 'missing_key',
            'token_usage_available': result.prompt_tokens is not None and result.completion_tokens is not None}


def skipped_answer(model_id, text, reason, messages=()):
    return {'text': text, 'ok': False, 'model': model_id, 'latency_s': 0.0,
            'in_tokens': None, 'out_tokens': None, 'prompt': json.dumps(messages, ensure_ascii=False),
            'actual_model': None, 'error': reason, 'error_code': reason,
            'llm_called': False, 'token_usage_available': False}


def answer(question: str, intent: str, slots: dict, result: dict, model_id: str,
           few_shot: bool = False, *, prepared_context=...) -> dict:
    """John's public QA interface; exactly one requested model per call."""
    from llm.prompts import retrieval_context, build_messages, qa_fallback, EMPTY_REPLY
    if intent in ('out_of_scope', 'podium_prediction'):
        return skipped_answer(model_id, 'This question must be routed by the conversation pipeline.', 'not_qa')
    try:
        context = (retrieval_context(question, intent, slots, result)
                   if prepared_context is ... else prepared_context)
        if not context.rows:
            return skipped_answer(model_id, EMPTY_REPLY, 'no_data')
        fallback = qa_fallback(context)
    except (TypeError, ValueError, AttributeError):
        return skipped_answer(model_id, 'Retrieved data is invalid or unavailable.', 'invalid_context')
    messages = []
    try:
        # Use the same evidence budget for both prompt strategies; never silently drop rows.
        strategy = 'few_shot' if few_shot else 'zero_shot'
        messages = build_messages(context, strategy, max_rows=max(1, len(context.rows)))
        alias = resolve_model(model_id)
        completion = LLMClient().complete(messages, alias)
        return answer_result(completion, messages, model_id, fallback)
    except (TypeError, ValueError, OSError):
        response = skipped_answer(model_id, fallback, 'API connection error', messages)
        response['error_code'] = 'invalid_model_or_prompt'
        return response


def smoke_test():
    messages = [{'role': 'user', 'content': 'A driver finished P2. How many drivers finished ahead? Reply with only the number.'}]
    failed = False
    for result in LLMClient().compare(messages):
        passed = result.ok and result.text == '1'
        failed |= not passed
        print(json.dumps({'model': result.model, 'actual_model': result.actual_model,
                          'passed': passed, 'latency_ms': result.latency_ms,
                          'total_tokens': result.total_tokens, 'error': result.error}))
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(smoke_test())
