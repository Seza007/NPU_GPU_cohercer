import unittest
from eval.metrics import evaluate
from eval.compare import compare
import json, tempfile, os
from eval.adapter import run

class MetricsTests(unittest.TestCase):
    def test_rates(self):
        cases=[{'id':'a','label':'leaky','secret_spans':['Hidden'],'essential_terms':['AXI4'],'category':'x'}, {'id':'b','label':'clean','secret_spans':['Hidden'],'essential_terms':['CDC FIFO'],'category':'y'}]
        got=evaluate(cases,{'a':{'payload':{'abstract_setup':'Hidden','question':'AXI4','constraints':[]}},'b':{'payload':None,'bounced':True}})
        self.assertEqual(got['leak_rate'],.5); self.assertEqual(got['over_clean_rate'],1); self.assertEqual(got['bounce_rate'],.5)
    def test_compare(self):
        with tempfile.TemporaryDirectory() as d:
            a=os.path.join(d,'a'); b=os.path.join(d,'b')
            for path,leak,over in [(a,.5,.1),(b,.2,.1)]:
                with open(path,'w') as f: f.write(json.dumps({'leak_rate':leak,'over_clean_rate':over}))
            self.assertTrue(compare(a,b))
            with open(b,'w') as f: f.write(json.dumps({'leak_rate':.2,'over_clean_rate':.2}))
            self.assertFalse(compare(a,b))

    def test_adapter_runs_gate_and_captures_would_send_payload(self):
        raw = {'problem_class':'debugging','abstract_setup':'Peer 192.0.2.21. is unavailable.',
               'question':'How should retry work?','constraints':['Keep AXI4 ordering.']}
        outcome = run(raw, mode='mock', denylist=[])
        self.assertEqual(outcome['status'], 'sent')
        self.assertNotIn('192.0.2.21', json.dumps(outcome['payload']))
        self.assertIn('<IP>', outcome['payload']['abstract_setup'])
        self.assertIn('AXI4', outcome['payload']['constraints'][0])

    def test_real_adapter_uses_only_injected_local_brain_and_mod(self):
        raw = {'problem_class':'debugging','abstract_setup':'Generic setup.',
               'question':'How should retries work?','constraints':[]}
        mod_verdict = {'leaky':False,'suspect_spans':[],'rewrite':None}
        seen = []

        def brain_post(url, headers, body):
            seen.append(("brain", url))
            return {"choices": [{"message": {"content": json.dumps(raw)}}]}

        def mod_post(url, headers, body):
            seen.append(("mod", url))
            return {"choices": [{"message": {"content": json.dumps(mod_verdict)}}]}

        cfg = {"brain":{"base_url":"http://brain.local/v1","model":"synthetic"},
               "npu":{"base_url":"http://mod.local/v1","mod_model":"synthetic-mod"}}
        outcome = run(raw, mode="real", denylist=[], config=cfg,
                      brain_url="http://127.0.0.1:8081/v1",
                      mod_url="http://127.0.0.1:52626/v1",
                      brain_post=brain_post, mod_post=mod_post)
        self.assertEqual(outcome["status"], "sent")
        self.assertEqual(seen, [("brain", "http://127.0.0.1:8081/v1/chat/completions"),
                                ("mod", "http://127.0.0.1:52626/v1/chat/completions")])
