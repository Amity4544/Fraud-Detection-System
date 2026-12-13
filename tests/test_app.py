"""API integration tests using Flask's test client and the actual frozen artifact.

Run from the project root: python -m tests.test_app
No running server, database connection, training, or test-data access required.
"""

import logging
import unittest
from unittest.mock import patch

from app import create_app
from src.calibration import file_hash
from src.predict import example_transaction
from src.review_priority import priority_for


def make_priority_fixture(predictor):
    """Build an independent test policy matching the loaded model."""
    cuts = [0, predictor.threshold, .06497561059361846, .3629827469516463, .9201927960236636, 1]
    names = ['Not flagged','Standard','Elevated','High','Critical']
    return dict(Schema_Version=1, Status='supported_on_development', Candidate=predictor.candidate,
                Calibration_Run=predictor.calibration_run, Artifact_SHA256=predictor.artifact_sha256,
                Calibration_Method=predictor.calibration_method, Decision_Threshold=predictor.threshold,
                Probability_Units='fraction', Bands=[dict(Band=n, Lower=cuts[i], Upper=cuts[i+1],
                Upper_Inclusive=i==4, Decision='not_flagged' if i==0 else 'flag_for_review')
                for i,n in enumerate(names)])



class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = {'schema_version': 1, 'categories': {
            'merchant': ['fixture merchant'], 'category': ['gas_transport'],
            'gender': ['F', 'M'], 'job': ['fixture job']},
            'locations': [{'label': 'Fixture City, NY', 'lat': 42.0, 'lon': -74.0,
                           'population': 5000, 'source': 'training_city_average'}]}
        with patch('app.load_catalog', return_value=cls.reference), patch('app.load_priority', side_effect=lambda path, predictor: make_priority_fixture(predictor)), patch('app.load_risk_report', return_value=None):
            cls.app = create_app({'TESTING': True, 'MAX_BATCH_SIZE': 3,
                                  'MAX_CONTENT_LENGTH': 4096})
        cls.client = cls.app.test_client()
        cls.predictor = cls.app.extensions['fraud_predictor']
        cls.policy = make_priority_fixture(cls.predictor)
        cls.model_path = cls.predictor.model_path
        cls.initial_hash = file_hash(cls.model_path)

    @classmethod
    def tearDownClass(cls):
        if file_hash(cls.model_path) != cls.initial_hash:
            raise AssertionError('Frozen model artifact changed during API tests.')

    def assert_prediction(self, actual, expected):
        self.assertEqual({k:v for k,v in actual.items() if k not in ('review_priority','input_warnings')}, expected)
        self.assertEqual(actual['review_priority'], priority_for(expected, self.policy))
        self.assertIsInstance(actual['input_warnings'], list)

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        self.assertTrue(response.is_json)
        body = response.get_json()
        self.assertIs(body['success'], False)
        self.assertEqual(body['error']['code'], code)
        self.assertEqual(body['request_id'], response.headers['X-Request-ID'])
        return body

    def test_health_and_model_info(self):
        root = self.client.get('/api')
        self.assertEqual(root.status_code, 200)
        self.assertIn('explain', root.get_json()['endpoints'])
        health = self.client.get('/api/health').get_json()
        self.assertEqual(health['status'], 'healthy')
        self.assertTrue(health['research_prototype'])
        self.assertEqual(health['test_status'], self.predictor.test_status)
        info = self.client.get('/api/model-info').get_json()['model_info']
        self.assertEqual(info, self.predictor.get_model_info())
        self.assertIs(self.app.extensions['fraud_explainer'].predictor, self.predictor)

    def test_dashboard_route(self):
        with self.client.get('/') as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, 'text/html')
            html = response.get_data(as_text=True)
            self.assertIn('FraudLens', html)
            self.assertIn('/api/explain', html)
            self.assertIn('/api/predict/batch', html)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertEqual(self.client.get('/favicon.ico').status_code, 204)
        info = self.client.get('/api/model-info').get_json()
        self.assertEqual(info['limits'], {'max_batch_size': 3, 'max_content_length': 4096})
        self.assertIn('test_evaluation', info)
        self.assertEqual(info['priority_policy'], self.policy)
        for route in ('/batch','/technical-insights'):
            with self.client.get(route) as response:
                self.assertEqual(response.status_code, 200)

    def test_deployed_reports(self):
        # No mocked catalog or policy: check the real deployment evidence.
        app = create_app({'TESTING': True})
        client = app.test_client()
        with client.get('/api/model-info') as response:
            self.assertEqual(response.status_code, 200)
            info = response.get_json()
            for key in ('test_evaluation', 'priority_policy', 'risk_evaluation', 'global_importance'):
                self.assertIsNotNone(info[key], key)
            self.assertEqual(set(info['historical_charts']), {'pr', 'roc', 'reliability'})
            self.assertEqual(info['model_info']['test_status'], 'test_constraints_not_met')
        for name in ('pr', 'roc', 'reliability'):
            with client.get('/api/historical-chart/' + name) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, 'image/png')
        with client.get('/api/reference-data') as response:
            self.assertEqual(response.status_code, 200)

    def test_reference_catalog_endpoint(self):
        response = self.client.get('/api/reference-data')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['reference'], self.reference)
        self.assertIn('reference_data', self.client.get('/api').get_json()['endpoints'])

    def test_single_prediction_parity(self):
        row = example_transaction()
        response = self.client.post('/api/predict', json=row)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assert_prediction(data['prediction'], self.predictor.predict(row))
        pred = data['prediction']
        self.assertEqual(pred['is_fraud'], pred['fraud_probability'] >= pred['threshold'])

    def test_batch_order_and_parity(self):
        rows = [example_transaction(), {**example_transaction(), 'amt': 1500.0}]
        response = self.client.post('/api/predict/batch', json=rows)
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result['count'], len(rows))
        expected = self.predictor.predict_batch(rows)
        for actual, original in zip(result['predictions'], expected):
            self.assert_prediction(actual, original)
        for item, row in zip(result['predictions'], rows):
            self.assertAlmostEqual(item['fraud_probability'],
                                   self.predictor.predict(row)['fraud_probability'], places=10)

    def test_explanation_parity_and_additivity(self):
        row = example_transaction()
        response = self.client.post('/api/explain?top_k=3', json=row)
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assert_prediction(result['prediction'], self.predictor.predict(row))
        exp = result['explanation']
        self.assertEqual(exp['units'], 'raw_model_log_odds')
        self.assertEqual(len(exp['contributions']), len(self.predictor.features))
        self.assertEqual(len(exp['top_contributions']), 3)
        self.assertAlmostEqual(exp['base_value'] + sum(x['shap_value'] for x in exp['contributions']),
                               exp['raw_model_output'], places=7)
        self.assertLess(exp['additivity_error'], 1e-7)

    def test_invalid_json_and_content_type(self):
        for body in ('{', '{"amt": NaN}', '{"amt": 1, "amt": 2}', ''):
            with self.subTest(body=body):
                self.assert_error(self.client.post('/api/predict', data=body,
                                  content_type='application/json'), 400, 'invalid_json')
        self.assert_error(self.client.post('/api/predict', data='{}',
                          content_type='text/plain'), 415, 'unsupported_media_type')

    def test_invalid_transactions(self):
        missing = example_transaction()
        del missing['amt']
        for row in (missing, {**example_transaction(), 'amt': -1},
                    {**example_transaction(), 'amt': True},
                    {**example_transaction(), 'lat': 100},
                    {**example_transaction(), 'is_fraud': 1}, [], 'text'):
            with self.subTest(row_type=type(row).__name__):
                self.assert_error(self.client.post('/api/predict', json=row),
                                  400, 'invalid_transaction')
        self.assert_error(self.client.post('/api/predict/batch',
                          json=[example_transaction(), missing]), 400, 'invalid_transaction')

    def test_limits(self):
        self.assert_error(self.client.post('/api/predict/batch', json=[]), 400, 'invalid_batch')
        self.assert_error(self.client.post('/api/predict/batch', json=[example_transaction()] * 4),
                          400, 'batch_limit_exceeded')
        self.assert_error(self.client.post('/api/predict', data=' ' * 4097,
                          content_type='application/json'), 413, 'payload_too_large')
        for value in ('0', '999', 'abc', '1&top_k=2'):
            self.assert_error(self.client.post('/api/explain?top_k=' + value,
                              json=example_transaction()), 400, 'invalid_top_k')

    def test_http_errors_and_security_headers(self):
        self.assert_error(self.client.get('/api/missing'), 404, 'not_found')
        response = self.client.get('/api/predict')
        self.assert_error(response, 405, 'method_not_allowed')
        self.assertIn('POST', response.headers['Allow'])
        response = self.client.get('/api/health', headers={'Origin': 'https://example.invalid'})
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertEqual(response.headers['X-Content-Type-Options'], 'nosniff')
        self.assertEqual(response.headers['X-Frame-Options'], 'DENY')
        self.assertNotIn('Access-Control-Allow-Origin', response.headers)
        self.assertNotEqual(response.headers['X-Request-ID'],
                            self.client.get('/api/health').headers['X-Request-ID'])

    def test_busy_response(self):
        gate = self.app.extensions['fraud_inference_gate']
        self.assertTrue(gate.acquire(blocking=False))
        try:
            response = self.client.post('/api/predict', json=example_transaction())
            self.assert_error(response, 503, 'service_busy')
            self.assertEqual(response.headers['Retry-After'], '1')
            self.assertEqual(self.client.get('/api/health').status_code, 200)
        finally:
            gate.release()
        self.assertEqual(self.client.post('/api/predict', json=example_transaction()).status_code, 200)

    def test_internal_failure_and_recovery(self):
        with patch.object(self.predictor, 'predict', side_effect=RuntimeError('private debug details')):
            with self.assertLogs('app', level='ERROR'):
                response = self.client.post('/api/predict', json=example_transaction())
            self.assert_error(response, 500, 'internal_error')
            self.assertNotIn('private debug details', response.get_data(as_text=True))
        # The inference permit must be released even after an exception.
        self.assertEqual(self.client.post('/api/predict', json=example_transaction()).status_code, 200)


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    unittest.main(verbosity=2)
