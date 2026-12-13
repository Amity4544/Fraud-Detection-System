"""Offline tests for deployment copying and path integrity; no trained model needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from src.predict import FraudPredictor
from src.config import DEFAULT_TEST_RUN

from scripts.prepare_artifacts import copy_plan, prepare, digest
from src.config import DEFAULT_CALIBRATION_RUN, experiment_path


class ArtifactPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.files = copy_plan()
        for destination, source in self.files.items():
            path = experiment_path(source, self.root)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(destination.encode())
        model = experiment_path(self.files['final_model.joblib'], self.root)
        self.model_hash = digest(model)
        manifest = experiment_path(self.files['selection_summary.json'], self.root)
        manifest.write_text(json.dumps({'Artifact': str(self.files['final_model.joblib']).replace('/', '\\'),
                                       'Status': 'eligible_on_development',
                                       'Artifact_SHA256': self.model_hash}), encoding='utf-8')
        plan = experiment_path(self.files['evaluation/frozen_test_plan.json'], self.root)
        plan.write_text(json.dumps({'Calibration_Run': DEFAULT_CALIBRATION_RUN,
                                    'Frozen_Final_SHA256': self.model_hash,
                                    'Selection_Manifest_SHA256': digest(manifest)}), encoding='utf-8')

    def test_exact_copy_and_repeat(self):
        self.assertEqual(prepare(self.root), self.model_hash)
        for dest, source in self.files.items():
            self.assertEqual(digest(experiment_path(source, self.root)), digest(self.root / 'artifacts' / dest))
        self.assertEqual(prepare(self.root), self.model_hash)

    def test_predictor_reads_only_deployment_copy(self):
        # Mock deserialization, not path or hash validation. No fitting or model data.
        from src.preprocessor import Preprocessor
        features = Preprocessor().get_features('baseline_11')
        selected = dict(Candidate='fixture', Model='catboost', Feature_Set='baseline_11',
                        Method='sigmoid', Threshold=.1)
        manifest_path = experiment_path(self.files['selection_summary.json'], self.root)
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest.update(Selected=selected, Constraints={}, Costs={})
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        plan_path = experiment_path(self.files['evaluation/frozen_test_plan.json'], self.root)
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        plan['Selection_Manifest_SHA256'] = digest(manifest_path)
        plan_path.write_text(json.dumps(plan), encoding='utf-8')
        summary = dict(Selected_Candidate='fixture', Calibration_Method='sigmoid', Frozen_Threshold=.1,
                       Model_Artifact_Unchanged=True, Test_Based_Selection=False,
                       Classifier_Retrained=False, Threshold_Changed=False, Calibration_Changed=False,
                       Status='test_constraints_not_met')
        (experiment_path(self.files['evaluation/test_summary.json'], self.root)).write_text(json.dumps(summary), encoding='utf-8')
        prepare(self.root)
        for source in self.files.values():
            (experiment_path(source, self.root)).unlink()
        bundle = dict(candidate='fixture', model_name='catboost', feature_set='baseline_11',
                      features=features, calibration_method='sigmoid', threshold=.1,
                      status='eligible_on_development', constraints={}, costs={},
                      calibrator=SimpleNamespace(coef_=np.array([[1.]]), classes_=[0,1]),
                      pipeline=SimpleNamespace(named_steps={
                          'preprocessing': SimpleNamespace(feature_names_in_=features),
                          'model': SimpleNamespace(classes_=[0,1])}))
        with patch('src.predict.ROOT', self.root), \
             patch('src.predict.ARTIFACTS_DIR', self.root/'artifacts'), \
             patch('src.predict.joblib.load', return_value=bundle) as loader:
            predictor = FraudPredictor()
            self.assertEqual(predictor.model_path, self.root/'artifacts/final_model.joblib')
            loader.assert_called_once_with(predictor.model_path)
            self.assertEqual(predictor.test_status, 'test_constraints_not_met')
            self.assertEqual(predictor.test_directory(DEFAULT_TEST_RUN), self.root/'artifacts/evaluation')
            (self.root/'artifacts/final_model.joblib').write_bytes(b'altered')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                FraudPredictor()
            self.assertEqual(loader.call_count, 1)  # Reject before deserialization.

    def test_missing_source_leaves_no_deployment(self):
        (experiment_path(self.files['risk/comparison_distribution.csv'], self.root)).unlink()
        with self.assertRaises(FileNotFoundError):
            prepare(self.root)
        self.assertFalse((self.root / 'artifacts').exists())

    def test_tampered_source_leaves_no_deployment(self):
        (experiment_path(self.files['final_model.joblib'], self.root)).write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            prepare(self.root)
        self.assertFalse((self.root / 'artifacts').exists())

    def test_changed_manifest_rejected(self):
        path = experiment_path(self.files['selection_summary.json'], self.root)
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaises(ValueError):
            prepare(self.root)
        self.assertFalse((self.root / 'artifacts').exists())

    def test_existing_directory_never_overwritten(self):
        prepare(self.root)
        path = self.root / 'artifacts/final_model.joblib'
        path.write_bytes(b'tampered deployment')
        with self.assertRaises(ValueError):
            prepare(self.root)
        self.assertEqual(path.read_bytes(), b'tampered deployment')


if __name__ == '__main__':
    unittest.main(verbosity=2)
