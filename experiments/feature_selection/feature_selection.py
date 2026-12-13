"""Compare feature subsets using a fixed CatBoost classifier."""

import json
import logging
from pathlib import Path
from datetime import datetime
from time import perf_counter

from src.config import EXPERIMENTS_DIR

import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score, f1_score
)

logger = logging.getLogger(__name__)


class FeatureSelector:
    """Select features using training and validation data only."""

    BASELINE_FEATURES = [
        'merchant', 'category', 'amt', 'gender', 'city_pop', 'job',
        'hour', 'day_of_week', 'is_night', 'age', 'dist_to_merchant'
    ]
    CAT_COLS = ['merchant', 'category', 'gender', 'job', 'age_group']
    TARGET = 'is_fraud'

    def __init__(self, iterations=500, thread_count=-1):
        self.iterations = iterations
        self.thread_count = thread_count

    def _train_model(self, X_train, y_train, X_val, y_val, features):
        """Fit and evaluate one feature configuration."""
        cat_cols = [col for col in self.CAT_COLS if col in features]
        model = CatBoostClassifier(
            iterations=self.iterations,
            depth=6,
            learning_rate=0.05,
            auto_class_weights='Balanced',
            eval_metric='PRAUC:type=Classic;use_weights=False',
            random_seed=42,
            has_time=True,
            thread_count=self.thread_count,
            allow_writing_files=False,
            verbose=100
        )
        start = perf_counter()
        model.fit(
            X_train[features], y_train,
            cat_features=cat_cols,
            eval_set=(X_val[features], y_val),
            early_stopping_rounds=50,
            use_best_model=True
        )
        elapsed = perf_counter() - start
        y_prob = model.predict_proba(X_val[features])[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        metrics = {
            'Features': len(features),
            'AP': average_precision_score(y_val, y_prob),
            'Precision': precision_score(y_val, y_pred, zero_division=0),
            'Recall': recall_score(y_val, y_pred, zero_division=0),
            'F1': f1_score(y_val, y_pred, zero_division=0),
            'Training_seconds': elapsed,
            'Trees': model.tree_count_
        }
        return model, metrics

    def select_features(self, train_df, val_df, output_dir=None):
        """Rank features, compare subsets and save the selection."""
        features = train_df.columns.drop(self.TARGET).tolist()
        if len(features) != 20 or not set(self.BASELINE_FEATURES + self.CAT_COLS).issubset(features):
            raise ValueError('Expected the agreed 20 engineered features.')

        for name, df in [('Training', train_df), ('Validation', val_df)]:
            if not df.columns.is_unique or set(df.columns) != set(features + [self.TARGET]):
                raise ValueError(f'{name}: unexpected columns.')
            if df.empty or df.isna().any().any() or set(df[self.TARGET].unique()) != {0, 1}:
                raise ValueError(f'{name}: missing values or invalid binary labels.')

        X_train, y_train = train_df[features], train_df[self.TARGET]
        X_val, y_val = val_df[features], val_df[self.TARGET]

        # 1. Train all 20 features and calculate importance
        logger.info('Training all 20 features...')
        model, metrics = self._train_model(X_train, y_train, X_val, y_val, features)
        importance = pd.DataFrame({
            'Feature': features,
            'Importance': model.get_feature_importance()
        }).sort_values('Importance', ascending=False, kind='stable')
        ranked = importance['Feature'].tolist()

        # Optional explanatory check: SHAP on a small training sample only.
        sample = X_train.sample(n=min(1000, len(X_train)), random_state=42)
        shap = model.get_feature_importance(
            Pool(sample, cat_features=self.CAT_COLS), type='ShapValues'
        )
        importance['Mean_abs_SHAP'] = importance['Feature'].map(
            dict(zip(features, abs(shap[:, :-1]).mean(axis=0)))
        )

        # 2. Compare feature subsets using identical model settings
        subsets = {
            'All_20': features,
            'Baseline_11': self.BASELINE_FEATURES,
            'Top_15': ranked[:15],
            'Top_10': ranked[:10]
        }
        results = [{'Experiment': 'All_20', **metrics}]
        del model
        for name, cols in list(subsets.items())[1:]:
            logger.info('Training %s...', name)
            model, metrics = self._train_model(X_train, y_train, X_val, y_val, cols)
            results.append({'Experiment': name, **metrics})
            del model

        # 3. Select by validation AP (fewer features wins an exact tie)
        comparison = pd.DataFrame(results).sort_values(
            ['AP', 'Features'], ascending=[False, True]
        )
        best = comparison.iloc[0]['Experiment']
        selected = subsets[best]

        # 4. Save results for subsequent training
        output = (Path(output_dir) if output_dir is not None else
                  EXPERIMENTS_DIR / 'feature_selection' / 'runs' /
                  datetime.now().strftime('%Y%m%d_%H%M%S_%f') / 'results')
        output.mkdir(parents=True, exist_ok=True)
        importance.to_csv(output / 'feature_importance.csv', index=False)
        comparison.to_csv(output / 'feature_selection_comparison.csv', index=False)
        (output / 'selected_features.json').write_text(
            json.dumps(selected, indent=4), encoding='utf-8'
        )
        logger.info('Selected %s: %d features', best, len(selected))
        return selected, comparison, importance

    def evaluate_curated_14(self, train_df, val_df, output_dir=None):
        """Train only the curated 14-feature configuration."""
        features = self.BASELINE_FEATURES + [
            'hour_sin', 'hour_cos', 'log_amt'
        ]

        for name, df in [('Training', train_df), ('Validation', val_df)]:
            if not df.columns.is_unique or not set(
                features + [self.TARGET]
            ).issubset(df.columns):
                raise ValueError(f'{name}: missing or duplicate columns.')
            if (df.empty or df[features + [self.TARGET]].isna().any().any()
                    or set(df[self.TARGET].unique()) != {0, 1}):
                raise ValueError(f'{name}: invalid data or labels.')

        logger.info('Training Curated_14...')
        model, metrics = self._train_model(
            train_df[features], train_df[self.TARGET],
            val_df[features], val_df[self.TARGET], features
        )

        result = pd.DataFrame([{'Experiment': 'Curated_14', **metrics}])
        output = (Path(output_dir) if output_dir is not None else
                  EXPERIMENTS_DIR / 'feature_selection' / 'runs' /
                  datetime.now().strftime('%Y%m%d_%H%M%S_%f') / 'results')
        output.mkdir(parents=True, exist_ok=True)
        result.to_csv(output / 'curated_14_comparison.csv', index=False)

        # Compare against previous results without retraining or overwriting them.
        previous = output / 'feature_selection_comparison.csv'
        if previous.exists():
            old = pd.read_csv(previous)
            old = old[old['Experiment'] != 'Curated_14']
            result = pd.concat([old, result], ignore_index=True)

        return result.sort_values('AP', ascending=False).reset_index(drop=True)
