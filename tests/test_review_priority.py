"""Offline priority policy and input coverage tests; no ML or database needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from src.review_priority import load_priority, priority_for, input_warnings


def fixture(predictor):
    cuts = [0, predictor.threshold, .06497561059361846, .3629827469516463, .9201927960236636, 1]
    names = ['Not flagged','Standard','Elevated','High','Critical']
    return dict(Schema_Version=1, Status='supported_on_development', Candidate=predictor.candidate,
                Calibration_Run=predictor.calibration_run, Artifact_SHA256=predictor.artifact_sha256,
                Calibration_Method=predictor.calibration_method, Decision_Threshold=predictor.threshold,
                Probability_Units='fraction', Bands=[dict(Band=n, Lower=cuts[i], Upper=cuts[i+1],
                Upper_Inclusive=i==4, Decision='not_flagged' if i==0 else 'flag_for_review')
                for i,n in enumerate(names)])


class PriorityTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(candidate='fixture', calibration_run='run', artifact_sha256='hash',
                    calibration_method='sigmoid', threshold=.007354529470419046)
        self.policy = fixture(self.model)

    def load(self, data):
        with TemporaryDirectory() as d:
            path=Path(d)/'priority_config.json'
            path.write_text(json.dumps(data),encoding='utf-8')
            return load_priority(path,self.model)

    def test_exact_boundaries(self):
        policy=self.load(self.policy)
        for band in policy['Bands']:
            p=band['Lower']; self.assertEqual(priority_for({'fraud_probability':p,'is_fraud':p>=self.model.threshold},policy),band['Band'])
        self.assertEqual(priority_for({'fraud_probability':1,'is_fraud':True},policy),'Critical')
        self.assertEqual(priority_for({'fraud_probability':.05468,'is_fraud':True},policy),'Standard')
        self.assertEqual(priority_for({'fraud_probability':.88446,'is_fraud':True},policy),'High')

    def test_reject_mismatch(self):
        for key, value in [('Artifact_SHA256','other'),('Decision_Threshold',.5),('Status','failed'),('Calibration_Run','other')]:
            with self.subTest(key=key), self.assertRaises(ValueError): self.load({**self.policy,key:value})

    def test_reject_gap(self):
        self.policy['Bands'][2]['Lower']+=.01
        with self.assertRaises(ValueError): self.load(self.policy)

    def test_missing_policy(self):
        self.assertIsNone(priority_for({'is_fraud':True},None))
        self.assertEqual(priority_for({'is_fraud':False},None),'Not flagged')

    def test_input_warnings(self):
        row=dict(merchant='A', category='gas_transport', gender='M', job='J',amt=500000,city_pop=100)
        catalog=dict(categories={k:[row[k]] for k in ('merchant','category','gender','job')},training_ranges={'amt':[0,1000]})
        self.assertEqual(len(input_warnings(row,catalog)),1)
        self.assertEqual(len(input_warnings({**row,'job':'new'},catalog)),2)
        self.assertEqual(input_warnings(row,None),[])

if __name__=='__main__': unittest.main(verbosity=2)
