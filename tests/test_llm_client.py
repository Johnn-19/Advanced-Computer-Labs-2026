import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import patch
from llm.client import DEFAULT_MODEL, LLMClient, MODELS, PAID_MODELS, load_keys

MESSAGES = [{'role': 'user', 'content': 'Test question'}]
KEYS = {'GROQ_API_KEY': 'fake-groq', 'OPENROUTER_API_KEY': 'fake-router',
        'GEMINI_API_KEY': 'fake-gemini', 'DEEPSEEK_API_KEY': 'fake-deepseek'}

def response(request, timeout):
    payload = json.loads(request.data)
    return io.BytesIO(json.dumps({'model': payload['model'], 'choices': [
        {'message': {'content': '1'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 5, 'completion_tokens': 1, 'total_tokens': 6}}).encode())

class ClientTests(unittest.TestCase):
    def client(self, transport=response, **kwargs):
        return LLMClient(keys=KEYS, transport=transport, log_path=None, **kwargs)

    def test_all_models_and_usage(self):
        results = self.client().compare(MESSAGES)
        self.assertEqual(len(results), len(MODELS))
        self.assertTrue(all(r.ok and r.total_tokens == 6 and r.actual_model == r.requested_model for r in results))

    def test_payloads(self):
        paid_ids = {MODELS[alias][1] for alias in PAID_MODELS}
        gemini_ids = {model_id for provider, model_id in MODELS.values() if provider == 'gemini'}

        def check(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(timeout, 7)
            self.assertEqual(body['temperature'], 0.3)
            if 'groq.com' in request.full_url:
                self.assertEqual(body['max_completion_tokens'], 50)
                self.assertEqual(request.get_header('Authorization'), 'Bearer fake-groq')
            elif request.full_url == 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions':
                self.assertIn(body['model'], gemini_ids)
                self.assertEqual(body['max_completion_tokens'], 50)
                self.assertEqual(request.get_header('Authorization'), 'Bearer fake-gemini')
                self.assertNotIn('provider', body)
            elif request.full_url == 'https://api.deepseek.com/chat/completions':
                self.assertIn(body['model'], ('deepseek-flash', 'deepseek-v4-pro'))
                self.assertEqual(body['max_tokens'], 50)
                self.assertEqual(body['thinking'], {'type': 'disabled'})
                self.assertEqual(request.get_header('Authorization'), 'Bearer fake-deepseek')
                self.assertNotIn('provider', body)
            else:
                self.assertEqual(body['max_tokens'], 50)
                self.assertTrue(body['model'].endswith(':free') or body['model'] in paid_ids)
                self.assertFalse(body['provider']['allow_fallbacks'])
            return response(request, timeout)
        self.assertTrue(all(r.ok for r in self.client(check, timeout=7, max_tokens=50, temperature=.3).compare(MESSAGES)))

    def test_missing_keys(self):
        client = LLMClient(keys={}, log_path=None, transport=lambda *a, **k: self.fail('unexpected call'))
        self.assertTrue(all(r.error == 'missing_key' for r in client.compare(MESSAGES)))

    def test_fallback_and_no_substitution(self):
        def limited(request, timeout):
            if json.loads(request.data)['model'] == MODELS[DEFAULT_MODEL][1]:
                raise HTTPError(request.full_url, 429, 'rate limited', {}, None)
            return response(request, timeout)
        client = self.client(limited)
        self.assertEqual(client.complete(MESSAGES).error, 'http_429')
        final, attempts = client.complete_with_fallback(MESSAGES)
        self.assertTrue(final.ok)
        self.assertEqual(final.provider, 'gemini')
        self.assertEqual(len(attempts), 2)

    def test_timeout_and_network(self):
        for exception, expected in [(TimeoutError(), 'timeout'), (URLError('offline'), 'network')]:
            def fail(*a, **k):
                raise exception
            self.assertEqual(self.client(fail).complete(MESSAGES).error, expected)

    def test_invalid_and_empty_response(self):
        for data, expected in [(b'not-json', 'invalid_response'),
            (b'{"choices":[{"message":{"content":""}}]}', 'empty_response'),
            (b'{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}]}', 'truncated')]:
            self.assertEqual(self.client(lambda *a, **k: io.BytesIO(data)).complete(MESSAGES).error, expected)

    def test_all_failed(self):
        final, attempts = LLMClient(keys={}, log_path=None).complete_with_fallback(MESSAGES)
        self.assertFalse(final.ok)
        self.assertEqual({item.model for item in attempts}, MODELS.keys() - PAID_MODELS)
        self.assertEqual(final.display_text, 'API connection error')

    def test_logging_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'metrics.jsonl'
            LLMClient(keys=KEYS, transport=response, log_path=path).complete(MESSAGES)
            log = path.read_text()
            self.assertNotIn('fake-groq', log)
            self.assertNotIn('Test question', log)
            self.assertNotIn('text', json.loads(log))
            env = Path(directory) / '.env'
            env.write_text('GROQ_API_KEY=file-key\nOPENROUTER_API_KEY=router-key\n'
                           'GEMINI_API_KEY=gemini-key\nDEEPSEEK_API_KEY=deepseek-key\n')
            with patch.dict('os.environ', {'GROQ_API_KEY': 'env-key'}, clear=True):
                self.assertEqual(load_keys(env), {'GROQ_API_KEY': 'env-key',
                    'OPENROUTER_API_KEY': 'router-key', 'GEMINI_API_KEY': 'gemini-key',
                    'DEEPSEEK_API_KEY': 'deepseek-key'})

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.client().complete(MESSAGES, 'unknown')
        with self.assertRaises(ValueError):
            self.client().complete([])
        with self.assertRaises(ValueError):
            self.client(timeout=0)

if __name__ == '__main__':
    unittest.main()
