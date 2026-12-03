import copy
import json
import unittest
from llm.explanation import adapt_prediction, ExplanationError, deterministic_explanation, explain_prediction
from llm.explanation_prompts import build_explanation_messages
from llm.client import LLMClient
from test_llm_client import response, KEYS

ROW={'grid_pos':2.,'drv_podium_rate_20':.6,'con_mech_dnf_rate_20':.2}
PRED={'proba':.78,'label':'Podium','threshold':.2335,'errors':[]}
EXP={'base':.25,'shap':{'grid_pos':.35,'drv_podium_rate_20':.23,'con_mech_dnf_rate_20':-.05},
     'top_up':[{'feature':'grid_pos','value':2.,'shap':.35},{'feature':'drv_podium_rate_20','value':.6,'shap':.23}],
     'top_down':[{'feature':'con_mech_dnf_rate_20','value':.2,'shap':-.05}],
     'global':[{'feature':'grid_pos','mean_abs_shap':.068,'mean_shap':.008}],
     'graph_facts':{'driver_at_circuit':{'Circuit':'Example','Starts':4,'Podiums':2,'Latest_Date':'2023-05-01'}},
     'graph_error':None,'figure':object()}
DATE='2024-05-01'

class ExplanationTests(unittest.TestCase):
    def adapt(self, pred=PRED, exp=EXP, row=ROW, race_date=DATE):
        return adapt_prediction(row,pred,exp,race_date=race_date)
    def test_probability_units_and_plot_exclusion(self):
        c=self.adapt(); e=c.evidence()
        self.assertAlmostEqual(e['podium_probability_pct'],78); self.assertAlmostEqual(e['top_positive'][0]['contribution_pp'],35)
        self.assertAlmostEqual(e['top_negative'][0]['contribution_pp'],-5)
        self.assertNotIn('figure',json.dumps(e)); self.assertNotIn('actual_finish',json.dumps(e))
    def test_prompt_strategies(self):
        c=self.adapt(); z=build_explanation_messages(c); f=build_explanation_messages(c,True)
        self.assertEqual(z[-1],f[-1]); self.assertEqual(z[0],f[0]); self.assertIn('never causation',z[0]['content'])
        evidence = json.loads(z[-1]['content'].split('\n', 1)[1])
        self.assertEqual(evidence['feature_labels']['grid_pos'], 'starting grid position')
        self.assertEqual(evidence['feature_display_values']['drv_podium_rate_20'], '60%')
        self.assertAlmostEqual(evidence['top_positive'][0]['contribution_pp'], 35)
    def test_invalid_probabilities_labels_and_errors(self):
        for pred in [{**PRED,'proba':1.2},{**PRED,'proba':float('nan')},{**PRED,'label':'No podium'},{**PRED,'errors':['Bad grid']},{**PRED,'threshold':None}]:
            with self.subTest(pred=pred),self.assertRaises(ExplanationError): self.adapt(pred=pred)
    def test_additivity_and_feature_mismatch(self):
        for exp in [{**EXP,'base':.2},{**EXP,'shap':{'grid_pos':.53}},{**EXP,'top_up':[]},{**EXP,'global':[{'feature':'missing','mean_abs_shap':.2}]}]:
            with self.subTest(exp=exp),self.assertRaises(ExplanationError): self.adapt(exp=exp)
    def test_pre_race_cutoff(self):
        for date in [DATE,'2025-05-01',None,'bad']:
            e={**EXP,'graph_facts':{'driver_at_circuit':{'Starts':2,'Latest_Date':date}}}
            self.assertEqual(self.adapt(exp=e).graph_facts,{})
        self.assertTrue(self.adapt().graph_facts)
        self.assertFalse(self.adapt(race_date=None).graph_facts)
    def test_graph_failure_and_post_race_fields(self):
        e={**EXP,'graph_error':'offline'}
        self.assertFalse(self.adapt(exp=e).graph_facts)
        e={**EXP,'graph_facts':{'driver_at_circuit':{**EXP['graph_facts']['driver_at_circuit'],'Position':1}}}
        self.assertNotIn('Position',self.adapt(exp=e).graph_facts['driver_at_circuit'])
    def test_non_podium(self):
        pred={**PRED,'proba':.15,'label':'No podium'}
        row={'grid_pos':15.}; exp={**EXP,'base':.25,'shap':{'grid_pos':-.1},'top_up':[], 'top_down':[{'feature':'grid_pos','value':15.,'shap':-.1}]}
        text=deterministic_explanation(self.adapt(pred,exp,row)); self.assertIn('No podium',text); self.assertIn('15.00%',text)
    def test_tied_positive_order_matches_omar(self):
        row={'a':1,'b':2}; exp={**EXP,'base':.25,'shap':{'a':.1,'b':.1},'top_up':[{'feature':'b','value':2,'shap':.1},{'feature':'a','value':1,'shap':.1}], 'top_down':[],'global':[]}
        self.assertEqual(self.adapt({**PRED,'proba':.45},exp,row).top_up[0]['feature'],'b')
    def test_fallback_and_success(self):
        missing=LLMClient(keys={},log_path=None)
        model = 'gemini-3.5-flash-lite'
        a=explain_prediction(ROW,PRED,EXP,model,race_date=DATE,client=missing)
        self.assertTrue(a['evidence_valid']); self.assertFalse(a['ok']); self.assertIn('78.00%',a['text'])
        self.assertEqual(a['error_code'], 'missing_key')
        self.assertIn('Starting grid position (P2)', a['text'])
        self.assertIn('60%', a['text'])
        self.assertNotIn('drv_podium_rate_20', a['text'])
        b=explain_prediction(ROW,PRED,EXP,model,True,race_date=DATE,client=LLMClient(keys=KEYS,transport=response,log_path=None))
        self.assertTrue(b['ok']); self.assertIn('SYNTHETIC DEMONSTRATION',b['prompt'])
    def test_invalid_no_transport(self):
        client=LLMClient(keys=KEYS,transport=lambda *a,**k:self.fail('unexpected API call'),log_path=None)
        out=explain_prediction(ROW,{**PRED,'errors':['bad']},EXP,'nemotron-30b',client=client)
        self.assertFalse(out['evidence_valid']); self.assertFalse(out['llm_called'])
    def test_no_mutation(self):
        row=copy.deepcopy(ROW); pred=copy.deepcopy(PRED); exp={**EXP,'shap':copy.deepcopy(EXP['shap'])}
        self.adapt(pred,exp,row); self.assertEqual(row,ROW); self.assertEqual(pred,PRED); self.assertEqual(exp,EXP)
