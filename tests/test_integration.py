"""Exercise John's real routing functions without Neo4j, model downloads or API calls.

Set ACL2_JOHN_PIPELINE to a read-only copy of pipeline.py before merging, or
run normally from the merged repository. Only the routing functions are
compiled, so this test does not require importing preprocessing dependencies.
"""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from llm.client import answer, LLMClient
from llm.prompts import retrieval_context
from test_llm_client import KEYS, response
from test_contracts import RESULT, SLOTS, QUESTION

SOURCE=Path(os.environ.get('ACL2_JOHN_PIPELINE', str(Path(__file__).resolve().parents[1] / 'pipeline.py')))

@unittest.skipUnless(SOURCE.is_file(), 'John pipeline source not present; see INTEGRATION.md')
class JohnRoutingTests(unittest.TestCase):
    def setUp(self):
        tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
        names={'_result','_fallback_answer','_normalise_answer','_run'}
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)
                   and n.name in names | {'_generate', '_ignore_progress'}]
        self.assertTrue(names.issubset(n.name for n in functions))
        self.retrieval=Mock(return_value=RESULT)
        self.answer=Mock(side_effect=answer)
        env={'run_template':self.retrieval,'answer':self.answer,'retrieval_context':retrieval_context,
             'slot_labels':lambda slots:{},'changed_slots':lambda a,b:[],
             'EMPTY_REPLY':'The knowledge graph has no data for that question',
             'API_ERROR':'API connection error','DEFAULT_MODEL_A':'nemotron-30b','DEFAULT_MODEL_B':'gemini-3.5-flash-lite'}
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(SOURCE),'exec'),env)
        self.route=env['_run']
        self.state={'cache':{},'model_a':'nemotron-30b','model_b':'gemini-3.5-flash-lite','few_shot':True}
    def run_qa(self):
        return self.route('driver_season_stats',SLOTS,QUESTION,self.state,{}, {})
    def test_two_real_answer_calls(self):
        with patch('llm.client.LLMClient',return_value=LLMClient(keys=KEYS,transport=response,log_path=None)):
            out=self.run_qa()
        self.assertEqual(out['kind'],'answer'); self.assertEqual(self.answer.call_count,2)
        self.assertTrue(all(x['ok'] for x in out['answers'].values()))
        self.assertEqual(out['answers']['model_a']['model'],'nemotron-30b')
        self.assertEqual(out['answers']['model_b']['model'],'gemini-3.5-flash-lite')
        self.assertEqual(out['trace']['result'],RESULT)
    def test_no_rows_no_llm(self):
        self.retrieval.return_value={**RESULT,'rows':[],'empty':True}
        self.assertEqual(self.run_qa()['kind'],'empty'); self.answer.assert_not_called()
    def test_retrieval_failure_no_llm(self):
        self.retrieval.side_effect=RuntimeError('offline')
        self.assertEqual(self.run_qa()['kind'],'error'); self.answer.assert_not_called()
    def test_prediction_handoff(self):
        out=self.route('podium_prediction',{'race_id':1,'driver_id':2},'Predict',self.state,{}, {})
        self.assertEqual(out['kind'],'prediction'); self.assertEqual(out['prefill']['race_id'],1)
        self.answer.assert_not_called(); self.retrieval.assert_not_called()
    def test_both_fail_fallback(self):
        with patch('llm.client.LLMClient',return_value=LLMClient(keys={},log_path=None)):
            out=self.run_qa()
        for item in out['answers'].values():
            self.assertFalse(item['ok']); self.assertEqual(item['error'],'API connection error'); self.assertIn('Leclerc',item['text'])
