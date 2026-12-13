"""Smoke tests with the frozen model; no database or held-out records required."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.predict import FraudPredictor, PredictionInputError, example_transaction
from src.explain_predictions import FraudExplainer, save_local_report, save_global_report


class ExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = FraudPredictor()
        cls.explainer = FraudExplainer(cls.predictor)

    def test_prediction_and_additivity(self):
        transaction = example_transaction()
        output = self.explainer.explain(transaction)
        expected = self.predictor.predict(transaction)
        self.assertEqual(output['prediction'], expected)
        e = output['explanation']
        self.assertEqual(e['units'], 'raw_model_log_odds')
        self.assertAlmostEqual(e['base_value'] + sum(r['shap_value'] for r in e['contributions']),
                               e['raw_model_output'], places=6)
        self.assertLess(e['additivity_error'], 1e-6)
        self.assertEqual(set(r['feature'] for r in e['contributions']), set(self.predictor.features))
        json.dumps(output, allow_nan=False)

    def test_order_and_sign(self):
        transaction = dict(example_transaction(), amt=1000, merchant='Unseen merchant smoke test')
        e = self.explainer.explain(transaction, top_k=3)['explanation']
        values = [abs(r['shap_value']) for r in e['contributions']]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(len(e['top_contributions']), 3)
        for r in e['contributions']:
            v = r['shap_value']
            self.assertEqual(r['direction'], 'increases' if v > 1e-12 else 'decreases' if v < -1e-12 else 'neutral')

    def test_invalid_input(self):
        with self.assertRaises(PredictionInputError):
            self.explainer.explain(dict(example_transaction(), amt=-1))
        with self.assertRaises(ValueError):
            self.explainer.explain(example_transaction(), top_k=0)

    def test_global_batch_parity(self):
        a = example_transaction()
        b = dict(a, amt=700, trans_date_trans_time='2020-12-31 23:15:00')
        X = self.predictor.prepare_features([a, b])
        summary, values = self.explainer.global_summary(X, batch_size=1)
        _, together = self.explainer.global_summary(X, batch_size=2)
        np.testing.assert_allclose(values, together, rtol=1e-7, atol=1e-7)
        local = self.explainer.explain(a)['explanation']['contributions']
        by_name = {r['feature']: r['shap_value'] for r in local}
        np.testing.assert_allclose(values[0], [by_name[f] for f in self.predictor.features], atol=1e-7)
        self.assertEqual(summary['sample_size'], 2)
        json.dumps(summary, allow_nan=False)

    def test_report_exports(self):
        a = example_transaction()
        X = self.predictor.prepare_features([a, dict(a, amt=900)])
        summary, values = self.explainer.global_summary(X)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_local_report(self.explainer.explain(a), path)
            save_global_report(summary, values, self.explainer.features, path)
            for name in ('local_explanation.json', 'local_contributions.png', 'global_summary.json',
                         'global_importance.csv', 'global_importance.png', 'global_distribution.png'):
                self.assertGreater((path / name).stat().st_size, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
