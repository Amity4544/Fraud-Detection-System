"""
Preprocessor Module
Builds model-specific preprocessing and training pipelines.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, RobustScaler
)

from src.config import FEATURE_SETS_PATH

logger = logging.getLogger(__name__)


class Preprocessor:
    """Manage feature configurations and build unfitted ML pipelines."""

    TARGET = 'is_fraud'

    CATEGORICAL_COLUMNS = [
        'merchant', 'category', 'gender', 'job', 'age_group'
    ]

    MODEL_NAMES = {
        'logistic_regression', 'naive_bayes', 'decision_tree',
        'random_forest', 'xgboost', 'catboost'
    }

    def __init__(self, config_path=None):
        """Load feature configurations from configs/ unless overridden."""

        path = (
            Path(config_path) if config_path is not None
            else FEATURE_SETS_PATH
        )

        try:
            with path.open(encoding='utf-8') as file:
                self.feature_sets = json.load(file)

        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f'Feature config not found: {path}'
            ) from exc

        except json.JSONDecodeError as exc:
            raise ValueError(
                f'Invalid feature configuration JSON: {path}'
            ) from exc

        if not isinstance(self.feature_sets, dict):
            raise ValueError(
                'Feature configuration must be a JSON object.'
            )

        # Validate both expected configurations
        for name, count in [('baseline_11', 11), ('extended_20', 20)]:

            features = self.feature_sets.get(name)

            if (
                not isinstance(features, list)
                or len(features) != count
                or not all(
                    isinstance(f, str) and f.strip() for f in features
                )
                or len(set(features)) != count
                or self.TARGET in features
            ):
                raise ValueError(
                    f'Invalid feature configuration: {name}'
                )

        if not set(self.feature_sets['baseline_11']).issubset(
            self.feature_sets['extended_20']
        ):
            raise ValueError(
                'Extended features must include all baseline features.'
            )

    def get_features(self, feature_set):
        """Return a copy of the requested feature list."""

        if feature_set not in ('baseline_11', 'extended_20'):
            raise ValueError(f'Unknown feature set: {feature_set}')

        return self.feature_sets[feature_set].copy()

    def prepare_data(self, df, feature_set):
        """Select features and target without fitting transformations."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError('Expected a pandas DataFrame.')

        if df.empty or not df.columns.is_unique:
            raise ValueError(
                'Empty dataset or duplicate column names.'
            )

        features = self.get_features(feature_set)

        required = features + [self.TARGET]
        missing = [
            col for col in required if col not in df.columns
        ]

        if missing:
            raise ValueError(f'Missing required columns: {missing}')

        # Separate input features and target
        X = df[features]
        y = df[self.TARGET]

        # Validate feature values and labels
        if X.isna().any().any() or not y.isin([0, 1]).all():
            raise ValueError(
                'Missing feature values or invalid fraud labels.'
            )

        for col in features:
            if col not in self.CATEGORICAL_COLUMNS:
                if (
                    not pd.api.types.is_numeric_dtype(X[col])
                    or not np.isfinite(X[col]).all()
                ):
                    raise ValueError(
                        f'Invalid numerical feature: {col}'
                    )

        logger.info('Prepared %s: %s', feature_set, X.shape)

        return X, y

    def build_preprocessor(self, model_name, feature_set):
        """Return an unfitted transformer suitable for the model."""

        if model_name not in self.MODEL_NAMES:
            raise ValueError(f'Unsupported model: {model_name}')

        features = self.get_features(feature_set)

        cat_cols = [
            c for c in features if c in self.CATEGORICAL_COLUMNS
        ]

        num_cols = [
            c for c in features if c not in cat_cols
        ]

        # 1. CatBoost: native categorical features
        if model_name == 'catboost':

            return ColumnTransformer(
                [('features', 'passthrough', features)],
                verbose_feature_names_out=False
            ).set_output(transform='pandas')

        # 2. Logistic Regression: One-Hot + RobustScaler
        if model_name == 'logistic_regression':

            return ColumnTransformer([
                ('categorical', OneHotEncoder(
                    handle_unknown='ignore',
                    sparse_output=True,
                    dtype=np.float32
                ), cat_cols),

                ('numerical', RobustScaler(), num_cols)

            ], sparse_threshold=1.0)

        # 3. GaussianNB and tree-based models
        encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1,
            dtype=np.float32
        )

        # Scale numerical features for GaussianNB only
        numerical = (
            RobustScaler()
            if model_name == 'naive_bayes'
            else 'passthrough'
        )

        return ColumnTransformer([
            ('categorical', encoder, cat_cols),
            ('numerical', numerical, num_cols)
        ])

    def build_pipeline(self, model_name, model, feature_set):
        """Combine an unfitted transformer with a fresh classifier."""

        transformer = self.build_preprocessor(
            model_name, feature_set
        )

        estimator = clone(model)

        # Configure native categorical columns for CatBoost
        if model_name == 'catboost':

            cat_cols = [
                c for c in self.get_features(feature_set)
                if c in self.CATEGORICAL_COLUMNS
            ]

            estimator.set_params(cat_features=cat_cols)

        # Create complete ML pipeline
        return Pipeline([
            ('preprocessing', transformer),
            ('model', estimator)
        ])
