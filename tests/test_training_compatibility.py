"""Regression tests for future training; use disposable synthetic data only."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from experiments.baseline_training.train_models import BaselineTrainer
from src.calibration import raw_probabilities
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.evaluate import Evaluator
from tests.smoke_test_pipeline import synthetic_rows


class TrainingCompatibilityTests(unittest.TestCase):
    def test_benchmark_uses_explicit_scoring_function(self):
        X = pd.DataFrame({'amount': [1, 2, 3, 4]})
        pipeline = object()  # No predict_proba: the custom scorer must be used.
        sizes = []

        def score(estimator, frame):
            self.assertIs(estimator, pipeline)
            sizes.append(len(frame))
            return np.zeros(len(frame))

        result = Evaluator.benchmark_inference(
            pipeline, X, repeats=2, single_samples=3, score_fn=score)
        self.assertEqual(sizes, [1, 4, 4, 1, 1, 1])
        self.assertEqual(result['Batch_rows'], 4)
        self.assertGreaterEqual(result['Inference_p95_ms'], result['Inference_p50_ms'])

    def test_catboost_baseline_training_and_reports(self):
        rows = synthetic_rows()
        cleaner, engineer = DataCleaner(), FeatureEngineer()
        train = engineer.engineer_features(cleaner.clean_data(rows.iloc[:90]))
        val = engineer.engineer_features(cleaner.clean_data(rows.iloc[90:]))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = BaselineTrainer(root / 'results', root / 'models', threads=1,
                                      min_recall=.5)
            for feature_set in ('baseline_11', 'extended_20'):
                with self.subTest(feature_set=feature_set):
                    X, y = trainer.preprocessor.prepare_data(train, feature_set)
                    X_val, y_val = trainer.preprocessor.prepare_data(val, feature_set)
                    model = CatBoostClassifier(iterations=5, depth=3, verbose=False,
                                               thread_count=1, random_seed=42,
                                               allow_writing_files=False)
                    trainer.train_one('catboost', model, feature_set, X, y, X_val, y_val)
                    name = f'catboost_{feature_set}'
                    artifact = root / 'models' / f'{name}.joblib'
                    saved = joblib.load(artifact)
                    probabilities = raw_probabilities(saved, X_val)
                    self.assertEqual(probabilities.shape, (len(X_val),))
                    report = json.loads((root / 'results' / f'{name}.json').read_text(encoding='utf-8'))
                    expected = Evaluator().evaluate(y_val, probabilities, amounts=X_val['amt'],
                                                    fp_cost=10, loss_fraction=1)
                    self.assertAlmostEqual(report['metrics'][0]['AP'], expected['AP'])
                    self.assertEqual(report['metrics'][0]['Batch_rows'], len(X_val))
                    self.assertTrue((root / 'results' / 'plots' / f'{name}.png').is_file())
            self.assertEqual(len(trainer.default_rows), 2)
            self.assertFalse(trainer.policy_issues)


if __name__ == '__main__':
    unittest.main(verbosity=2)
