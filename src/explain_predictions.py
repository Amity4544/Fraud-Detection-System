"""Explain frozen CatBoost fraud predictions using native Tree SHAP.

Local: python -m src.explain_predictions [--input transaction.json]
Global: python -m src.explain_predictions --global-report [--sample-size 500]
No classifier fitting, calibration fitting, or threshold optimization.
"""
import argparse
import gc
import json
import logging
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.predict import (FraudPredictor, PredictionInputError, example_transaction,
                     DEFAULT_CALIBRATION_RUN, DEFAULT_TEST_RUN)
from src.calibration import save_json
from src.config import experiment_path

LOG = logging.getLogger(__name__)
UNITS = 'raw_model_log_odds'
NOTE = ('SHAP contributions explain the raw CatBoost score relative to its '
        'expected output, not changes in calibrated probability or causal effects.')
NAMES = {'merchant': 'Merchant', 'category': 'Merchant category',
         'amt': 'Transaction amount', 'gender': 'Gender', 'city_pop': 'City population',
         'job': 'Occupation', 'hour': 'Transaction hour', 'day_of_week': 'Day of week',
         'is_night': 'Night transaction', 'age': 'Customer age',
         'dist_to_merchant': 'Distance to merchant (km)', 'is_weekend': 'Weekend',
         'hour_sin': 'Hour (sine)', 'hour_cos': 'Hour (cosine)',
         'day_sin': 'Weekday (sine)', 'day_cos': 'Weekday (cosine)',
         'age_group': 'Age group', 'log_amt': 'Log transaction amount',
         'log_city_pop': 'Log city population', 'log_distance': 'Log distance'}


def _sigmoid(values):
    """Stable inverse logit without overflow."""
    x = np.asarray(values, dtype=float)
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + z), z / (1 + z))


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError('Unexpected feature value in explanation.')


class FraudExplainer:
    """Share the predictor's fitted model and lock; explain the current CatBoost artifact."""

    def __init__(self, predictor=None, threads=4):
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError('threads must be a positive integer.')
        self.predictor = predictor if predictor is not None else FraudPredictor()
        self.model = self.predictor.model
        self.features = tuple(self.predictor.features)
        self.threads = threads
        if (self.predictor.model_name != 'catboost' or
                not isinstance(self.model, CatBoostClassifier) or
                list(self.model.classes_) != [0, 1]):
            raise ValueError('Native SHAP currently supports the frozen binary CatBoost model only.')
        if list(self.model.feature_names_) != list(self.features):
            raise ValueError('Model feature names do not match frozen feature schema.')
        self.cat_indices = self.model.get_cat_feature_indices()

    def _shap_values(self, transformed, raw_scores):
        """Calculate native SHAP and verify its reconstruction against the classifier."""
        if not isinstance(transformed, pd.DataFrame) or list(transformed) != list(self.features):
            raise ValueError('Expected the exact named CatBoost input features.')
        raw_scores = np.asarray(raw_scores, dtype=float).reshape(-1)
        if len(raw_scores) != len(transformed):
            raise ValueError('Score and feature lengths do not match.')
        with self.predictor._lock:
            pool = Pool(transformed, cat_features=self.cat_indices)
            values = np.asarray(self.model.get_feature_importance(
                data=pool, type='ShapValues', thread_count=self.threads), dtype=float)
            margins = np.asarray(self.model.predict(pool, prediction_type='RawFormulaVal',
                                                   thread_count=self.threads), dtype=float).reshape(-1)
        if values.shape != (len(transformed), len(self.features) + 1):
            raise RuntimeError('Unexpected native SHAP output shape.')
        if not np.isfinite(values).all() or not np.isfinite(margins).all():
            raise RuntimeError('Non-finite SHAP contributions or raw margins.')
        reconstructed = values.sum(axis=1)
        if not np.allclose(reconstructed, margins, rtol=1e-7, atol=1e-7):
            raise RuntimeError('SHAP additivity verification failed.')
        if not np.allclose(_sigmoid(margins), raw_scores, rtol=1e-7, atol=1e-10):
            raise RuntimeError('Explained margin does not match inference probability.')
        return values[:, :-1], values[:, -1], margins

    def explain(self, transaction, top_k=5):
        """Return prediction and full signed contributions, plus top-k highlights."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= len(self.features):
            raise ValueError(f'top_k must be between 1 and {len(self.features)}.')
        start = perf_counter()
        context = self.predictor.predict_with_features(transaction)
        result = context.result
        values, base, margin = self._shap_values(context.model_features,
                                                 [result['raw_fraud_score']])
        row = context.engineered_features.iloc[0]
        contributions = []
        for name, value in zip(self.features, values[0]):
            v = float(value)
            direction = 'increases' if v > 1e-12 else 'decreases' if v < -1e-12 else 'neutral'
            contributions.append({'feature': name, 'label': NAMES.get(name, name),
                                  'value': _scalar(row[name]), 'shap_value': v,
                                  'direction': direction})
        contributions.sort(key=lambda item: -abs(item['shap_value']))
        output = {'prediction': result, 'explanation': {
            'method': 'catboost_native_shap', 'units': UNITS,
            'base_value': float(base[0]), 'raw_model_output': float(margin[0]),
            'reconstructed_output': float(base[0] + values[0].sum()),
            'additivity_error': float(abs(base[0] + values[0].sum() - margin[0])),
            'base_raw_probability': float(_sigmoid(base[0])),
            'contributions': contributions,
            'top_contributions': contributions[:top_k],
            'top_increasing': [x for x in contributions if x['direction'] == 'increases'][:top_k],
            'top_decreasing': [x for x in contributions if x['direction'] == 'decreases'][:top_k],
            'interpretation': NOTE,
            'decision_explanation': ('Calibrated probability meets or exceeds the frozen threshold.'
                                     if result['is_fraud'] else
                                     'Calibrated probability is below the frozen threshold.'),
            'elapsed_seconds': perf_counter() - start}}
        return output

    def global_summary(self, engineered, batch_size=100):
        """Aggregate SHAP on prepared training-sample features, without saving raw rows."""
        if not isinstance(engineered, pd.DataFrame) or engineered.empty:
            raise ValueError('Expected a non-empty engineered sample.')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer.')
        if list(engineered) != list(self.features):
            raise ValueError('Global sample must match the frozen input schema.')
        start = perf_counter()
        chunks = []
        max_error = 0.0
        for offset in range(0, len(engineered), batch_size):
            raw, _, transformed = self.predictor._score(engineered.iloc[offset:offset + batch_size])
            values, base, margin = self._shap_values(transformed, raw)
            max_error = max(max_error, float(np.max(np.abs(base + values.sum(axis=1) - margin))))
            chunks.append(values)
        values = np.concatenate(chunks, axis=0)
        rows = []
        for i, name in enumerate(self.features):
            v = values[:, i]
            rows.append({'feature': name, 'label': NAMES.get(name, name),
                         'mean_abs_shap': float(np.mean(np.abs(v))),
                         'mean_signed_shap': float(np.mean(v)),
                         'positive_fraction': float(np.mean(v > 1e-12)),
                         'negative_fraction': float(np.mean(v < -1e-12))})
        rows.sort(key=lambda row: -row['mean_abs_shap'])
        return {'model': self.predictor.get_model_info(), 'sample_size': len(values),
                'method': 'catboost_native_shap', 'units': UNITS,
                'max_additivity_error': max_error, 'interpretation': NOTE,
                'elapsed_seconds': perf_counter() - start, 'feature_importance': rows}, values


def load_training_sample(predictor, sample_size, seed):
    """Use only the original fitting split; do not score validation or test records."""
    from src.data_loader import DataLoader
    if not 1 <= sample_size <= 5000:
        raise ValueError('sample_size must be between 1 and 5000.')
    train, val, test = DataLoader().load_train_val_test_data()
    del val, test
    sample = train.sample(n=min(sample_size, len(train)), random_state=seed).copy()
    del train
    gc.collect()
    clean = predictor.cleaner.clean_data(sample)
    fraud_count = int(clean['is_fraud'].sum())
    engineered = predictor.engineer.engineer_features(clean)
    return engineered.loc[:, list(predictor.features)], fraud_count


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def save_local_report(output, directory):
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / 'local_explanation.json', output)
    rows = output['explanation']['contributions'][::-1]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, max(4, .42 * len(rows))))
    v = [r['shap_value'] for r in rows]
    ax.barh([r['label'] for r in rows], v,
            color=['#b64b42' if x > 0 else '#3279a8' for x in v])
    ax.axvline(0, color='gray', linewidth=1)
    ax.set_xlabel('SHAP contribution to raw log-odds')
    ax.set_title('Local explanation | positive increases raw fraud score')
    fig.tight_layout()
    fig.savefig(directory / 'local_contributions.png', dpi=160)
    plt.close(fig)


def save_global_report(summary, values, features, directory):
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / 'global_summary.json', summary)
    rows = summary['feature_importance']
    pd.DataFrame(rows).to_csv(directory / 'global_importance.csv', index=False)
    ordered = rows[::-1]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, max(4, .42 * len(rows))))
    ax.barh([r['label'] for r in ordered], [r['mean_abs_shap'] for r in ordered], color='#3279a8')
    ax.set_xlabel('Mean absolute SHAP (raw log-odds)')
    ax.set_title(f'Global feature importance | training sample n={len(values)}')
    fig.tight_layout()
    fig.savefig(directory / 'global_importance.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, max(4, .42 * len(rows))))
    positions = np.arange(1, len(rows) + 1)
    # Matplotlib 3.10+ supports orientation; keep older installations working.
    from matplotlib import __version__ as matplotlib_version
    from packaging.version import Version
    direction = ({'orientation': 'horizontal'}
                 if Version(matplotlib_version).release >= (3, 10) else {'vert': False})
    ax.boxplot([values[:, list(features).index(r['feature'])] for r in ordered],
               positions=positions, showfliers=True, **direction)
    ax.set_yticks(positions, [r['label'] for r in ordered])
    ax.axvline(0, color='gray', linewidth=1)
    ax.set_xlabel('Signed SHAP contribution (raw log-odds)')
    ax.set_title('Distribution of feature contributions | training sample')
    fig.tight_layout()
    fig.savefig(directory / 'global_distribution.png', dpi=160)
    plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--input', type=Path, help='One raw transaction JSON object.')
    mode.add_argument('--global-report', action='store_true', help='Aggregate SHAP on a training sample.')
    parser.add_argument('--sample-size', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output-dir', type=Path, help='Optional local or global report directory.')
    parser.add_argument('--calibration-run', default=DEFAULT_CALIBRATION_RUN)
    parser.add_argument('--test-run', default=DEFAULT_TEST_RUN)
    args = parser.parse_args()
    try:
        predictor = FraudPredictor(args.calibration_run, args.test_run)
        explainer = FraudExplainer(predictor, args.threads)
        if args.global_report:
            X, fraud_count = load_training_sample(predictor, args.sample_size, args.seed)
            output, values = explainer.global_summary(X)
            output.update({'sample_source': 'original_training_split', 'sampling_seed': args.seed,
                           'sample_fraud_count': fraud_count, 'sampling': 'uniform_without_replacement'})
            directory = args.output_dir or experiment_path('results/explanations/' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            save_global_report(output, values, explainer.features, directory)
            LOG.info('Global report saved: %s', directory)
        else:
            transaction = json.loads(args.input.read_text(encoding='utf-8')) if args.input else example_transaction()
            if not args.input:
                LOG.info('Using a synthetic example transaction.')
            output = explainer.explain(transaction, args.top_k)
            if args.output_dir:
                save_local_report(output, args.output_dir)
                LOG.info('Local report saved: %s', args.output_dir)
        print(json.dumps(output, indent=2, allow_nan=False))
    except (PredictionInputError, ValueError, OSError) as exc:
        LOG.error('Explanation could not complete: %s', exc)
        return 1
    except Exception:
        LOG.exception('Unexpected explanation failure.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
