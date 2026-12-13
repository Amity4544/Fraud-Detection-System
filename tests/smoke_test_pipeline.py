"""Fit tiny disposable classifiers on synthetic rows; no database or saved model access.

Run from project root: python -m tests.smoke_test_pipeline
This checks pipeline compatibility, not fraud-detection quality.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.calibration import raw_probabilities
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.preprocessor import Preprocessor


def synthetic_rows(count=120):
    rng = np.random.default_rng(42)
    i = np.arange(count)
    return pd.DataFrame({
        'trans_date_trans_time': pd.date_range('2020-01-01', periods=count, freq='7h'),
        'merchant': ['fixture_' + str(n % 5) for n in i],
        'category': np.where(i % 2, 'gas_transport', 'grocery_pos'),
        'amt': rng.uniform(10, 500, count),
        'gender': np.where(i % 2, 'F', 'M'),
        'city_pop': 1000 + 100 * i,
        'job': ['fixture_job_' + str(n % 4) for n in i],
        'dob': pd.to_datetime('1980-01-01') + pd.to_timedelta(i * 100, unit='D'),
        'lat': rng.uniform(39, 41, count),
        'long': rng.uniform(-75, -73, count),
        'merch_lat': rng.uniform(39, 41, count),
        'merch_long': rng.uniform(-75, -73, count),
        'is_fraud': (i % 4 == 0).astype(int),
    })


def main():
    cleaner, engineer, preprocessor = DataCleaner(), FeatureEngineer(), Preprocessor()
    rows = synthetic_rows()
    train = engineer.engineer_features(cleaner.clean_data(rows.iloc[:90]))
    val = engineer.engineer_features(cleaner.clean_data(rows.iloc[90:]))
    models = {
        'logistic_regression': LogisticRegression(max_iter=500),
        'naive_bayes': GaussianNB(),
        'decision_tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1),
        'xgboost': XGBClassifier(n_estimators=10, random_state=42, n_jobs=1),
        'catboost': CatBoostClassifier(iterations=10, verbose=False, random_seed=42,
                                       thread_count=1, allow_writing_files=False),
    }
    for feature_set in ('baseline_11', 'extended_20'):
        X, y = preprocessor.prepare_data(train, feature_set)
        X_val, _ = preprocessor.prepare_data(val, feature_set)
        for name, model in models.items():
            pipeline = preprocessor.build_pipeline(name, model, feature_set).fit(X, y)
            p = raw_probabilities(pipeline, X_val)
            if (p.shape != (len(X_val),) or not np.isfinite(p).all()
                    or not ((p >= 0) & (p <= 1)).all()):
                raise AssertionError(f'Invalid probabilities: {name}/{feature_set}')
            print(f'{feature_set} / {name}: PASSED')
    print('All 12 synthetic pipeline checks passed. No saved models changed.')


if __name__ == '__main__':
    main()
