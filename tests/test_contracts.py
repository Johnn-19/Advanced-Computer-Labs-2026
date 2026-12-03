import copy
import json
import unittest
from unittest.mock import patch
from llm.client import answer, LLMClient, MODELS
from llm.prompts import QA_INTENTS, retrieval_context, build_messages
from test_llm_client import response, KEYS
from urllib.error import HTTPError

# Shape and values from John's contracts/samples/run_template.json.
SLOTS = {'driver_id':844, 'year_from':2022, 'year_to':2022}
RESULT = {'template':'driver_season_stats', 'cypher':'MATCH (d:Driver) RETURN d',
          'params':SLOTS, 'rows':[{'Driver':'Charles Leclerc','Races':22,'Points':291.0,'Wins':3,'Podiums':11}],
          'empty':False, 'scope':'Grand Prix points only; sprints excluded; seasons 1950-2024', 'graph':None}
QUESTION = 'How many podiums did Leclerc get in 2022?'

class ContractTests(unittest.TestCase):
    def test_answer_shape_and_full_model_id(self):
        client = LLMClient(keys=KEYS, transport=response, log_path=None)
        for _, model in MODELS.values():
            with patch('llm.client.LLMClient', return_value=client):
                out = answer(QUESTION,'driver_season_stats',SLOTS,RESULT,model)
            self.assertTrue(out['ok']); self.assertEqual(out['model'], model)
            self.assertTrue({'text','ok','model','latency_s','in_tokens','out_tokens','prompt'} <= out.keys())
            self.assertEqual(out['in_tokens'], 5)
            self.assertIn('291.0',out['prompt'])

    def test_no_substitution_and_independent_columns(self):
        calls=[]
        def transport(request, timeout):
            calls.append(json.loads(request.data)['model'])
            if calls[-1] == MODELS['nemotron-30b'][1]:
                raise HTTPError(request.full_url,429,'limit',{},None)
            return response(request,timeout)
        with patch('llm.client.LLMClient',return_value=LLMClient(keys=KEYS,transport=transport,log_path=None)):
            a=answer(QUESTION,'driver_season_stats',SLOTS,RESULT,'nemotron-30b')
            b=answer(QUESTION,'driver_season_stats',SLOTS,RESULT,'gemini-3.5-flash-lite')
        self.assertFalse(a['ok']); self.assertEqual(a['error'],'API connection error')
        self.assertIn('11',a['text']); self.assertIn(RESULT['scope'],a['text']); self.assertTrue(b['ok'])
        self.assertEqual(calls,[MODELS[x][1] for x in ('nemotron-30b','gemini-3.5-flash-lite')])

    def test_empty_refusal_prediction_invalid_no_call(self):
        with patch('llm.client.LLMClient') as client:
            for intent,result in [('driver_season_stats',{**RESULT,'rows':[],'empty':True}),('out_of_scope',RESULT),('podium_prediction',RESULT),('driver_season_stats',{})]:
                self.assertFalse(answer(QUESTION,intent,SLOTS,result,'nemotron-30b')['llm_called'])
            client.assert_not_called()

    def test_all_intents_and_scope_and_no_mutation(self):
        original=copy.deepcopy(RESULT); slots=copy.deepcopy(SLOTS)
        for intent in QA_INTENTS:
            context=retrieval_context(QUESTION,intent,SLOTS,RESULT)
            zero=build_messages(context); few=build_messages(context,'few_shot')
            self.assertEqual(zero[-1],few[-1]); self.assertIn(RESULT['scope'],zero[-1]['content'])
            self.assertNotIn(RESULT['cypher'],zero[-1]['content'])
        self.assertEqual(RESULT,original); self.assertEqual(SLOTS,slots)

    def test_unknown_model_preserves_fallback(self):
        with patch('llm.client.LLMClient') as client:
            out=answer(QUESTION,'driver_season_stats',SLOTS,RESULT,'unknown')
            client.assert_not_called()
        self.assertFalse(out['ok']); self.assertIn('Leclerc',out['text'])

    def test_missing_keys(self):
        with patch('llm.client.LLMClient',return_value=LLMClient(keys={},log_path=None)):
            a=answer(QUESTION,'driver_season_stats',SLOTS,RESULT,'nemotron-30b')
        self.assertFalse(a['ok']); self.assertFalse(a['llm_called']); self.assertEqual(a['error_code'],'missing_key')
