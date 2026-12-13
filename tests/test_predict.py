"""Smoke tests for the frozen inference artifact; never use the held-out dataset.

Run from the project root: python -m tests.test_predict
"""
import json
import unittest

import numpy as np

from src.calibration import predict_bundle
from src.config import ARTIFACTS_DIR
from src.predict import FraudPredictor, PredictionInputError, example_transaction


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = FraudPredictor()

    def test_single_and_reference(self):
        context = self.predictor.predict_with_features(example_transaction())
        result = context.result
        p, labels = predict_bundle({
            'pipeline': self.predictor.pipeline,
            'features': list(self.predictor.features),
            'calibration_method': self.predictor.calibration_method,
            'calibrator': self.predictor.calibrator,
            'threshold': self.predictor.threshold,
        }, context.engineered_features)
        self.assertAlmostEqual(result['fraud_probability'], float(p[0]), places=12)
        self.assertEqual(result['is_fraud'], bool(labels[0]))
        self.assertEqual(result['is_fraud'], result['fraud_probability'] >= result['threshold'])
        self.assertEqual(list(context.engineered_features), list(self.predictor.features))
        self.assertNotIn('is_fraud', context.engineered_features)
        json.dumps(result, allow_nan=False)

    def test_frozen_deployment(self):
        predictor = self.predictor
        self.assertEqual(predictor.model_path, (ARTIFACTS_DIR / 'final_model.joblib').resolve())
        self.assertEqual(predictor.artifact_sha256, '25f81d9af911402d6940fa1327bba2592768caa4cad728f70713c966b7f03b36')
        self.assertEqual(predictor.test_status, 'test_constraints_not_met')
        self.assertEqual(predictor.threshold, 0.007354529470419046)
        self.assertAlmostEqual(predictor.predict(example_transaction())['fraud_probability'],
                               7.971993213174083e-06, places=12)

    def test_batch_order_and_parity(self):
        a = example_transaction()
        b = dict(a, amt=520.0, trans_date_trans_time='2020-12-31T23:15:00',
                 merchant='Unseen merchant for smoke test')
        batch = self.predictor.predict_batch([a, b])
        singles = [self.predictor.predict(x) for x in [a, b]]
        np.testing.assert_allclose([x['fraud_probability'] for x in batch],
                                   [x['fraud_probability'] for x in singles],
                                   rtol=1e-8, atol=1e-12)
        self.assertEqual([x['is_fraud'] for x in batch], [x['is_fraud'] for x in singles])

    def test_threshold_boundary(self):
        t = self.predictor.threshold
        self.assertTrue(self.predictor._result(t, t)['is_fraud'])
        if t > 0:
            self.assertFalse(self.predictor._result(t, np.nextafter(t, 0))['is_fraud'])

    def test_invalid_inputs(self):
        base = example_transaction()
        missing = base.copy(); del missing['amt']
        cases = [missing, None, [], dict(base, is_fraud=1), dict(base, amt=-1),
                 dict(base, amt=float('nan')), dict(base, amt=True), dict(base, lat=91),
                 dict(base, merch_long=-181), dict(base, city_pop=1.5),
                 dict(base, city_pop=-5), dict(base, city_pop=2**63),
                 dict(base, dob='2021-01-01'), dict(base, dob='bad'),
                 dict(base, merchant=' '), dict(base, job=None),
                 dict(base, trans_date_trans_time='2020-12-31'),
                 dict(base, trans_date_trans_time='2020-12-31T12:30:00+05:30')]
        for index, row in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(PredictionInputError):
                self.predictor.predict(row)
        with self.assertRaises(PredictionInputError):
            self.predictor.predict_batch([])
        with self.assertRaises(PredictionInputError):
            self.predictor.predict_batch([base, missing])

    def test_metadata(self):
        info = self.predictor.get_model_info()
        self.assertTrue(info['research_prototype'])
        self.assertEqual(info['threshold'], self.predictor.threshold)
        self.assertEqual(len(info['artifact_sha256']), 64)
        json.dumps(info, allow_nan=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
