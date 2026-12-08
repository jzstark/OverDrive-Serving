import copy
import unittest
from structure_p2_live import transfer_live,RULES,simulate,execution_gate

class Checks(unittest.TestCase):
    def meta(self):
        return dict(threads=24,interop_threads=24,changed_launches=[],added_launches=[],
                    completed=True,numeric_pass=True,self_numeric_pass=False)
    def test_reference_failure_is_separate_in_v2(self):
        self.assertTrue(execution_gate(self.meta(),0,'v2'))
        with self.assertRaises(RuntimeError):execution_gate(self.meta(),0,'v1')
    def test_candidate_failure_remains_unqualified(self):
        meta=self.meta();meta['numeric_pass']=False
        self.assertFalse(execution_gate(meta,0,'v2'))
    def test_identity_history_and_process_failures_still_stop(self):
        for field,value in [('completed',False),('threads',1),('changed_launches',['kernel']),('added_launches',['kernel'])]:
            with self.subTest(field=field):
                meta=self.meta();meta[field]=value
                with self.assertRaises(RuntimeError):execution_gate(meta,0,'v2')
        with self.assertRaises(RuntimeError):execution_gate(self.meta(),1,'v2')
    def source(self):
        rows=[dict(service_ns=(90+(100 if j%2==0 else 0))*1000000,prepare_ns=80*1000000,generated=j%2==0) for j in range(8)]
        return {k:dict(rows=copy.deepcopy(rows)) for k in RULES}
    def test_transfer_queries_only_observed_and_once(self):
        calls=[]
        def q(k,r):
            calls.append((k,r));return dict(loss=70,qualified=True,stages={'P':80.,'A':90.,'G':100.})
        result=transfer_live(self.source(),q)
        self.assertEqual(len(calls),5);self.assertEqual(len(set(calls)),5)
        self.assertEqual([k for k,r in calls],[r['key'] for r in result['decisions']])
    def test_budget_and_missing_phase_split(self):
        calls=[]
        def q(k,r):
            calls.append(k);return dict(loss=70,qualified=True,stages={'P':80.})
        result=transfer_live(self.source(),q,2)
        self.assertEqual(len(calls),2)
        self.assertEqual(set(result['decisions'][-1]['ratios']),{'P'})
    def test_failure_does_not_skip_other_rules(self):
        result=transfer_live(self.source(),lambda k,r:dict(loss=80,qualified=False,stages={}))
        self.assertEqual(len(result['decisions']),5)
    def test_predicted_stream_bounds(self):
        for key in RULES:
            self.assertTrue(0<=simulate(key,dict(P=100.,A=95.,G=110.))<=1)
if __name__=='__main__':unittest.main()
