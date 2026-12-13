"""Train and compare baseline fraud classifiers on 11 and 20 features.

Run from the project root: python -m experiments.baseline_training.train_models
No hyperparameter search, calibration, or test-set evaluation is performed.
"""

import argparse
import json
import logging
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.data_loader import DataLoader
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.preprocessor import Preprocessor
from src.evaluate import Evaluator
from src.config import experiment_path
from src.calibration import raw_probabilities, save_csv as write_csv, save_artifact

try:
    import psutil  # Optional: measure sampled process memory on Windows/Linux.
except ImportError:
    psutil = None

logger = logging.getLogger(__name__)
SEED = 42
FEATURE_SETS = ('baseline_11', 'extended_20')
MODEL_NAMES = ('logistic_regression', 'naive_bayes', 'decision_tree',
               'random_forest', 'xgboost', 'catboost')


def load_data():
    """Load chronological splits; prepare only training and validation."""
    train, val, test = DataLoader().load_train_val_test_data()
    del test  # The existing loader reads it to verify chronological separation.
    cleaner, engineer = DataCleaner(), FeatureEngineer()
    train = engineer.engineer_features(cleaner.clean_data(train))
    val = engineer.engineer_features(cleaner.clean_data(val))
    return train, val


def build_models(y_train, threads=4):
    """Fixed, recall-oriented baseline settings (not tuned)."""
    counts = y_train.value_counts()
    if set(counts.index) != {0, 1}:
        raise ValueError('Training data must contain both binary classes.')
    weight = float(counts[0] / counts[1])
    logger.info('Training class ratio: %.2f:1', weight)
    return {
        'logistic_regression': LogisticRegression(
            solver='liblinear', max_iter=500, class_weight='balanced',
            random_state=SEED),
        'naive_bayes': GaussianNB(),
        'decision_tree': DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=5, class_weight='balanced',
            random_state=SEED),
        'random_forest': RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=5,
            class_weight='balanced', n_jobs=threads, random_state=SEED),
        'xgboost': XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            tree_method='hist', scale_pos_weight=weight, eval_metric='logloss',
            n_jobs=threads, random_state=SEED),
        'catboost': CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05,
            auto_class_weights='Balanced', has_time=True,
            thread_count=threads, random_seed=SEED, verbose=100,
            allow_writing_files=False)
    }


def fit_pipeline(pipeline, X_train, y_train, model_name):
    """Fit once, recording elapsed time and optional sampled RSS memory."""
    fit_params = {}
    if model_name == 'naive_bayes':
        fit_params['model__sample_weight'] = compute_sample_weight(
            class_weight='balanced', y=y_train)

    process = psutil.Process() if psutil is not None else None
    start_rss = process.memory_info().rss if process else None
    peak_rss = start_rss
    stop = Event()

    def sample_memory():
        nonlocal peak_rss
        while not stop.wait(0.2):
            peak_rss = max(peak_rss, process.memory_info().rss)

    monitor = Thread(target=sample_memory, daemon=True) if process else None
    if monitor:
        monitor.start()
    start = perf_counter()
    try:
        pipeline.fit(X_train, y_train, **fit_params)
    finally:
        elapsed = perf_counter() - start
        if monitor:
            stop.set()
            monitor.join()
            peak_rss = max(peak_rss, process.memory_info().rss)
    return {
        'Training_seconds': elapsed,
        'RSS_start_MB': start_rss / 1e6 if process else None,
        'RSS_peak_sampled_MB': peak_rss / 1e6 if process else None,
        'RSS_peak_increase_MB': (peak_rss - start_rss) / 1e6 if process else None
    }


def save_diagnostics(evaluator, y_val, y_prob, rows, result_dir, name):
    """Save confusion matrices and PR/ROC curve data and plots."""
    curves = evaluator.get_curves(y_val, y_prob)
    for key, folder in [('pr', 'precision_recall_curves'), ('roc', 'roc_curves')]:
        path = result_dir / folder
        path.mkdir(exist_ok=True)
        curves[key].to_csv(path / f'{name}.csv', index=False)

    cm_dir = result_dir / 'confusion_matrices'
    cm_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(rows) + 2, figsize=(4 * (len(rows) + 2), 4))
    try:
        for ax, row in zip(axes, rows):
            matrix = np.array([[row['TN'], row['FP']], [row['FN'], row['TP']]])
            pd.DataFrame(matrix, index=['Actual_0', 'Actual_1'],
                         columns=['Predicted_0', 'Predicted_1']).to_csv(
                cm_dir / f"{name}_{row['Policy']}.csv")
            ax.imshow(matrix, cmap='Blues')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f'{matrix[i, j]:,}', ha='center', va='center',
                            color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
            ax.set(xticks=[0, 1], yticks=[0, 1], xlabel='Predicted', ylabel='Actual',
                   title=f"{row['Policy']}\nt={row['Threshold']:.4f}")
        pr, roc = curves['pr'], curves['roc']
        axes[-2].plot(pr['Recall'], pr['Precision'])
        axes[-2].set(xlabel='Recall', ylabel='Precision', title=f"PR (AP={rows[0]['AP']:.4f})")
        axes[-1].plot(roc['FPR'], roc['TPR'])
        axes[-1].plot([0, 1], [0, 1], '--', color='gray')
        axes[-1].set(xlabel='FPR', ylabel='TPR', title=f"ROC (AUC={rows[0]['ROC_AUC']:.4f})")
        for ax in axes[-2:]:
            ax.set(xlim=(0, 1), ylim=(0, 1.02))
        fig.suptitle(name)
        fig.tight_layout()
        plot_dir = result_dir / 'plots'
        plot_dir.mkdir(exist_ok=True)
        fig.savefig(plot_dir / f'{name}.png', dpi=150)
    finally:
        plt.close(fig)


def write_json(path, content):
    """Replace metadata atomically to reduce partial-file risk."""
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(content, indent=2, default=str), encoding='utf-8')
    temp.replace(path)



class BaselineTrainer:
    """Train fixed model configurations and persist results incrementally."""

    def __init__(self, result_dir, model_dir, threads=4, min_recall=0.98,
                 fp_cost=10.0, loss_fraction=1.0, max_alert_rate=None):
        self.result_dir = Path(result_dir)
        self.model_dir = Path(model_dir)
        self.result_dir.mkdir(parents=True, exist_ok=False)
        self.model_dir.mkdir(parents=True, exist_ok=False)
        self.preprocessor = Preprocessor()
        self.evaluator = Evaluator()
        self.threads = threads
        self.min_recall = min_recall
        self.max_alert_rate = max_alert_rate
        self.costs = {'fp_cost': fp_cost, 'loss_fraction': loss_fraction}
        self.default_rows, self.optimized_rows, self.failures = [], [], []
        self.policy_issues = []
        self.run_details = {}

    def train_one(self, model_name, model, feature_set, X_train, y_train, X_val, y_val):
        name = f'{model_name}_{feature_set}'
        logger.info('Training %s ...', name)
        pipeline = self.preprocessor.build_pipeline(model_name, model, feature_set)
        fit_stats = fit_pipeline(pipeline, X_train, y_train, model_name)
        y_prob = raw_probabilities(pipeline, X_val)
        amounts = X_val['amt']  # Original amount, before preprocessing.
        common = {'Model': model_name, 'Feature_Set': feature_set,
                  'Features': X_train.shape[1]}
        default = self.evaluator.evaluate(y_val, y_prob, threshold=0.5,
                                          amounts=amounts, **self.costs)
        rows = [{'Policy': 'default', **common, **default}]
        # Reuse the same predictions for both threshold objectives.
        for objective in ('precision', 'cost'):
            try:
                optimized = self.evaluator.optimize_threshold(
                    y_val, y_prob, min_recall=self.min_recall, objective=objective,
                    amounts=amounts, max_alert_rate=self.max_alert_rate, **self.costs)
            except ValueError as exc:
                # Only a genuinely infeasible operational constraint is optional.
                if str(exc) != 'No threshold satisfies the recall and alert constraints.':
                    raise
                logger.warning('%s: %s policy infeasible', name, objective)
                self.policy_issues.append({'Experiment': name, 'Policy': objective,
                                           'Error': str(exc)})
                continue
            rows.append({'Policy': objective, **common, **optimized})

        # Save the entire fitted preprocessing + classifier pipeline.
        artifact = self.model_dir / f'{name}.joblib'
        save_artifact(artifact, pipeline)
        benchmark = self.evaluator.benchmark_inference(
            pipeline, X_val.sample(n=min(1000, len(X_val)), random_state=SEED),
            artifact_path=artifact, score_fn=raw_probabilities)
        for row in rows:
            row.update(fit_stats)
            row.update(benchmark)
            row['Artifact'] = str(artifact)
        # Persist per-experiment metadata first, then update comparison tables.
        write_json(self.result_dir / f'{name}.json', {
            'features': X_train.columns.tolist(),
            'model_parameters': pipeline.named_steps['model'].get_params(),
            'metrics': rows
        })
        self.default_rows.append(rows[0])
        self.optimized_rows.extend(rows[1:])
        self.save_progress()
        # Diagnostic plots are useful but should not invalidate trained models.
        try:
            save_diagnostics(self.evaluator, y_val, y_prob, rows, self.result_dir, name)
        except Exception:
            logger.exception('Diagnostics failed for %s; metrics and pipeline saved.', name)
            self.policy_issues.append({'Experiment': name, 'Policy': 'diagnostics',
                                       'Error': 'Plot/curve export failed; see log.'})
            self.save_progress()
        logger.info('%s | AP %.4f | default recall %.2f%% | %.1fs', name,
                    default['AP'], default['Recall'] * 100, fit_stats['Training_seconds'])

    def save_progress(self):
        if self.default_rows:
            rows = sorted(self.default_rows, key=lambda r: r['AP'], reverse=True)
            write_csv(self.result_dir / 'baseline_model_comparison.csv', rows)
        if self.optimized_rows:
            rows = sorted(self.optimized_rows, key=lambda r: r['AP'], reverse=True)
            write_csv(self.result_dir / 'optimized_threshold_comparison.csv', rows)
        write_json(self.result_dir / 'training_summary.json', {
            'completed': len(self.default_rows), 'failures': self.failures,
            'policy_or_diagnostic_issues': self.policy_issues,
            'min_recall': self.min_recall, 'max_alert_rate': self.max_alert_rate,
            'cost_assumptions': self.costs, 'seed': SEED, 'threads': self.threads,
            'evaluation_split': 'validation', 'calibrated': False,
            'memory_sampling_available': psutil is not None,
            **self.run_details
        })

    def run(self, train, val, model_names=MODEL_NAMES, feature_sets=FEATURE_SETS):
        """Run requested combinations sequentially; preserve completed results."""
        self.run_details = {
            'requested_models': list(model_names),
            'requested_feature_sets': list(feature_sets),
            'expected_experiments': len(model_names) * len(feature_sets),
            'train_rows': len(train), 'validation_rows': len(val),
            'train_fraud': int(train['is_fraud'].sum()),
            'validation_fraud': int(val['is_fraud'].sum()),
            'versions': {name: version(name) for name in (
                'numpy', 'pandas', 'scikit-learn', 'xgboost', 'catboost', 'joblib')}
        }
        self.save_progress()
        for feature_set in feature_sets:
            X_train, y_train = self.preprocessor.prepare_data(train, feature_set)
            X_val, y_val = self.preprocessor.prepare_data(val, feature_set)
            if y_val.nunique() != 2:
                raise ValueError('Validation must contain both binary classes.')
            models = build_models(y_train, self.threads)
            for name in model_names:
                try:
                    self.train_one(name, models[name], feature_set,
                                   X_train, y_train, X_val, y_val)
                except (MemoryError, OSError):
                    # Resource/storage problems may affect subsequent experiments.
                    logger.exception('Resource failure in %s / %s', name, feature_set)
                    raise
                except Exception as exc:
                    logger.exception('Failed: %s / %s', name, feature_set)
                    self.failures.append({'Model': name, 'Feature_Set': feature_set,
                                          'Error': str(exc)})
                    self.save_progress()
        if not self.default_rows:
            raise RuntimeError('No baseline experiment completed.')

        comparison = pd.DataFrame(self.default_rows).sort_values('AP', ascending=False)
        # Retain both feature configurations in the provisional shortlist.
        shortlist = comparison.groupby('Feature_Set', sort=False).head(2)
        write_json(self.result_dir / 'shortlisted_candidates.json', shortlist[
            ['Model', 'Feature_Set', 'Features', 'AP', 'Artifact']
        ].to_dict(orient='records'))
        self.save_progress()
        print('\nBASELINE COMPARISON (VALIDATION, threshold=0.5)')
        print(comparison[['Model', 'Feature_Set', 'AP', 'Precision', 'Recall', 'F2',
                          'Training_seconds']].to_string(index=False))
        if self.optimized_rows:
            optimized = pd.DataFrame(self.optimized_rows).sort_values(['Policy', 'Estimated_Cost'])
            print('\nOPTIMIZED VALIDATION THRESHOLDS')
            print(optimized[['Model', 'Feature_Set', 'Policy', 'Threshold', 'Precision',
                             'Recall', 'F2', 'FN', 'FP', 'Monetary_Recall',
                             'Estimated_Cost']].to_string(index=False))
        logger.info('Results: %s', self.result_dir)
        logger.info('Pipelines: %s', self.model_dir)
        return not self.failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODEL_NAMES, default=MODEL_NAMES)
    parser.add_argument('--feature-sets', nargs='+', choices=FEATURE_SETS, default=FEATURE_SETS)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--min-recall', type=float, default=0.98)
    parser.add_argument('--fp-cost', type=float, default=10.0,
                        help='Assumed cost per false alert, in dataset monetary units.')
    parser.add_argument('--loss-fraction', type=float, default=1.0)
    parser.add_argument('--max-alert-rate', type=float, default=0.05)
    args = parser.parse_args()
    if (args.threads < 1 or not 0 < args.min_recall <= 1
            or not np.isfinite(args.fp_cost) or args.fp_cost < 0
            or not 0 <= args.loss_fraction <= 1
            or (args.max_alert_rate is not None and not 0 < args.max_alert_rate <= 1)):
        parser.error('Invalid thread, recall, alert-rate or financial cost settings.')
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    if psutil is None:
        logger.info('psutil not installed: memory metrics will be blank.')
    # Separate run directories prevent overwriting old results or production artifacts.
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    trainer = BaselineTrainer(experiment_path(f'results/baseline/{run_id}'),
                              experiment_path(f'models/baseline/{run_id}'),
                              args.threads, args.min_recall, args.fp_cost,
                              args.loss_fraction, args.max_alert_rate)
    try:
        train, val = load_data()
        success = trainer.run(train, val, args.models, args.feature_sets)
        if not success:
            logger.error('Some experiments failed; inspect training_summary.json.')
        return 0 if success else 1
    except KeyboardInterrupt:
        logger.warning('Interrupted. Previously saved experiments are retained.')
        return 130
    except Exception:
        logger.exception('Baseline training stopped.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
