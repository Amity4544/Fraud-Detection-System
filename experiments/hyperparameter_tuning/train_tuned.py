"""Tune the four shortlisted fraud classifiers with chronological Optuna CV.

Run from the project root: python -m experiments.hyperparameter_tuning.train_tuned
The main validation and test datasets are never used for optimization.
"""

import argparse
import hashlib
import logging
import re
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from optuna.trial import TrialState
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src.data_loader import DataLoader
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.preprocessor import Preprocessor
from src.evaluate import Evaluator
from src.config import ROOT, experiment_path
from src.calibration import save_json as write_json, save_csv as write_csv, save_artifact, read_json

logger = logging.getLogger(__name__)
MODELS = ('xgboost', 'catboost')  # Faster model first.
FEATURE_SETS = ('baseline_11', 'extended_20')
SEED = 42
TIME_COL = 'trans_date_trans_time'


def load_training_data():
    """Retain only the chronological training subset and its timestamps."""
    train, val, test = DataLoader().load_train_val_test_data()
    del val, test
    train = DataCleaner().clean_data(train)
    train = train.sort_values(TIME_COL, kind='stable').reset_index(drop=True)
    timestamps = train[TIME_COL].copy()
    return FeatureEngineer().engineer_features(train), timestamps


def chronological_folds(timestamps, y, n_splits=3, inner_fraction=0.15):
    """Expanding folds, keeping equal timestamps together at every boundary.

    Each fold has a fit prefix, inner early-stopping/policy tail, and outer
    scoring block. All three must contain both classes.
    """
    times = pd.DatetimeIndex(timestamps)
    n = len(times)
    if (len(y) != n or times.hasnans or not times.is_monotonic_increasing
            or n < n_splits + 1 or not 0 < inner_fraction < 1):
        raise ValueError('Invalid chronological data or fold settings.')
    boundaries = [0] + [int(times.searchsorted(times[n * i // (n_splits + 1)],
                                               side='left'))
                        for i in range(1, n_splits + 1)] + [n]
    folds = []
    for i in range(1, n_splits + 1):
        end, outer_end = boundaries[i], boundaries[i + 1]
        if not 0 < end < outer_end:
            raise ValueError('Insufficient distinct timestamps for outer folds.')
        split = int(end * (1 - inner_fraction))
        inner = int(times.searchsorted(times[split], side='left'))
        if not 0 < inner < end:
            raise ValueError('Insufficient distinct timestamps for inner fold.')
        blocks = (slice(0, inner), slice(inner, end), slice(end, outer_end))
        for block in blocks:
            if set(np.unique(np.asarray(y)[block])) != {0, 1}:
                raise ValueError(f'Fold {i}: every partition needs both classes.')
        folds.append(blocks)
        logger.info('Fold %d | fit=%d | inner=%d | outer=%d | outer starts %s',
                    i, inner, end-inner, outer_end-end, times[end])
    return folds


def class_ratio(y):
    counts = y.value_counts()
    return float(counts[0] / counts[1])


def suggest_parameters(trial, model_name):
    """Search weighting strength on a log scale relative to fold prevalence."""
    p = {
        'learning_rate': trial.suggest_float('learning_rate', 0.015, 0.2, log=True),
        'weight_strength': trial.suggest_float('weight_strength', 0.0, 1.0),
    }
    if model_name == 'catboost':
        p.update(depth=trial.suggest_int('depth', 4, 8),
                 l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1, 30, log=True),
                 random_strength=trial.suggest_float('random_strength', 0, 5),
                 bagging_temperature=trial.suggest_float('bagging_temperature', 0, 3),
                 border_count=trial.suggest_categorical('border_count', [64, 128, 254]))
    else:
        p.update(max_depth=trial.suggest_int('max_depth', 3, 9),
                 min_child_weight=trial.suggest_int('min_child_weight', 1, 20),
                 subsample=trial.suggest_float('subsample', 0.6, 1),
                 colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1),
                 gamma=trial.suggest_float('gamma', 0, 5),
                 reg_alpha=trial.suggest_float('reg_alpha', 0, 10),
                 reg_lambda=trial.suggest_float('reg_lambda', 0.1, 30, log=True))
    return p


def seed_parameters(model_name):
    """A baseline-like first trial, plus a lighter weight alternative."""
    if model_name == 'catboost':
        return dict(learning_rate=0.05, weight_strength=1.0, depth=6,
                    l2_leaf_reg=3.0, random_strength=1.0,
                    bagging_temperature=1.0, border_count=128)
    return dict(learning_rate=0.1, weight_strength=1.0, max_depth=6,
                min_child_weight=1, subsample=1.0, colsample_bytree=1.0,
                gamma=0.0, reg_alpha=0.0, reg_lambda=1.0)


def build_model(name, params, y, rounds, threads, early_stop=None, baseline=False):
    """Calculate weights from the current fit partition only."""
    p = dict(params)
    strength = p.pop('weight_strength', 1.0)
    weight = max(1.0, class_ratio(y)) ** strength
    if name == 'catboost':
        common = dict(iterations=rounds, has_time=True, thread_count=threads,
                      random_seed=SEED, verbose=False, allow_writing_files=False)
        if baseline:
            return CatBoostClassifier(**common, depth=6, learning_rate=0.05,
                                      auto_class_weights='Balanced')
        return CatBoostClassifier(**common, **p, class_weights=[1.0, weight],
                                  loss_function='Logloss', bootstrap_type='Bayesian',
                                  eval_metric='PRAUC:type=Classic;use_weights=False')
    common = dict(n_estimators=rounds, tree_method='hist', objective='binary:logistic',
                  n_jobs=threads, random_state=SEED, scale_pos_weight=weight)
    if baseline:
        return XGBClassifier(**common, max_depth=6, learning_rate=0.1,
                             eval_metric='logloss')
    if early_stop is not None:
        common['early_stopping_rounds'] = early_stop
    return XGBClassifier(**common, **p, eval_metric='aucpr')


def recall_at_budget(y, scores, budget):
    """Descriptive outer-fold ranking metric; never split tied scores."""
    y, scores = np.asarray(y), np.asarray(scores)
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(y)-1]
    valid = ends[(ends + 1) / len(y) <= budget]
    return float(y[order[:valid[-1] + 1]].sum() / y.sum()) if len(valid) else 0.0


class HyperparameterTuner:
    """Tune one feature/model configuration at a time and save candidates."""

    def __init__(self, args, train, timestamps):
        self.args = args
        self.train = train
        self.timestamps = timestamps
        self.preprocessor = Preprocessor()
        self.evaluator = Evaluator()
        self.folds = chronological_folds(timestamps, train['is_fraud'])
        self.results = experiment_path(f'results/tuning/{args.run_name}')
        self.models = experiment_path(f'models/tuned/{args.run_name}')
        self.results.mkdir(parents=True, exist_ok=True)
        self.models.mkdir(parents=True, exist_ok=True)
        self.costs = dict(fp_cost=args.fp_cost, loss_fraction=args.loss_fraction)
        self.constraints = dict(min_recall=args.min_recall,
                                max_alert_rate=args.max_alert_rate)
        self._verify_run()
        self.storage = 'sqlite:///' + (self.results / 'optuna_studies.db').as_posix()

    def _verify_run(self):
        """Prevent accidentally resuming a study with changed data/settings/code."""
        digest = hashlib.sha256()
        digest.update(pd.util.hash_pandas_object(self.train, index=True).values.tobytes())
        digest.update(pd.util.hash_pandas_object(self.timestamps, index=True).values.tobytes())
        config = dict(data_hash=digest.hexdigest(), rows=len(self.train),
                      features={s: self.preprocessor.get_features(s) for s in FEATURE_SETS},
                      versions={p: version(p) for p in ('numpy', 'pandas', 'scikit-learn',
                                                       'catboost', 'xgboost', 'optuna')},
                      threads=self.args.threads, max_rounds=self.args.max_rounds,
                      early_stop=self.args.early_stop, seed=SEED,
                      costs=self.costs, constraints=self.constraints,
                      source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in [Path(__file__).resolve(), *(
                                         ROOT / 'src' / f for f in ('preprocessor.py', 'evaluate.py',
                                         'data_loader.py', 'data_cleaning.py', 'feature_engineering.py',
                                         'calibration.py', 'config.py'))]})
        path = self.results / 'run_config.json'
        if path.exists():
            if read_json(path) != config:
                raise ValueError('Run settings/data/code changed. Choose a new --run-name.')
        else:
            write_json(path, config)

    def prepare_folds(self, name, feature_set, X, y):
        """Cache only fold-local transformations; no fit on inner/outer data."""
        cached = []
        for fit, inner, outer in self.folds:
            transformer = self.preprocessor.build_preprocessor(name, feature_set)
            cached.append((transformer.fit_transform(X.iloc[fit]), y.iloc[fit],
                           transformer.transform(X.iloc[inner]), y.iloc[inner],
                           transformer.transform(X.iloc[outer]), y.iloc[outer],
                           X['amt'].iloc[inner], X['amt'].iloc[outer]))
        return cached

    def evaluate_fold(self, name, feature_set, params, data, baseline=False):
        X_fit, y_fit, X_inner, y_inner, X_outer, y_outer, a_inner, a_outer = data
        rounds = (500 if name == 'catboost' else 300) if baseline else self.args.max_rounds
        # Baseline has the original fixed tree count. Early stopping is only for tuning.
        model = build_model(name, params, y_fit, rounds, self.args.threads,
                            early_stop=None if baseline else self.args.early_stop,
                            baseline=baseline)
        start = perf_counter()
        if name == 'catboost':
            model.set_params(cat_features=[c for c in self.preprocessor.get_features(feature_set)
                                           if c in self.preprocessor.CATEGORICAL_COLUMNS])
            fit_kwargs = {} if baseline else dict(eval_set=(X_inner, y_inner),
                                                   early_stopping_rounds=self.args.early_stop,
                                                   use_best_model=True)
            model.fit(X_fit, y_fit, **fit_kwargs)
            best_rounds = int(model.tree_count_)
        else:
            fit_kwargs = {} if baseline else dict(eval_set=[(X_inner, y_inner)], verbose=False)
            model.fit(X_fit, y_fit, **fit_kwargs)
            best_rounds = rounds if baseline else int(model.best_iteration) + 1
        elapsed = perf_counter() - start
        inner_prob = model.predict_proba(X_inner)[:, 1]
        outer_prob = model.predict_proba(X_outer)[:, 1]
        default = self.evaluator.evaluate(y_outer, outer_prob, amounts=a_outer,
                                          training_seconds=elapsed, **self.costs)
        record = dict(AP=float(default['AP']), Trees=best_rounds,
                      Training_seconds=elapsed,
                      Fraud_weight=float(max(1.0, class_ratio(y_fit)) ** params.get('weight_strength', 1.0)),
                      Recall_at_Alert_Budget=recall_at_budget(y_outer, outer_prob,
                                                              self.args.max_alert_rate),
                      default=default, cost=None, precision=None)
        for policy in ('cost', 'precision'):
            try:
                selected = self.evaluator.optimize_threshold(y_inner, inner_prob,
                    objective=policy, amounts=a_inner, **self.costs, **self.constraints)
            except ValueError as exc:
                if str(exc) != 'No threshold satisfies the recall and alert constraints.':
                    raise
                continue
            record[policy] = self.evaluator.evaluate(y_outer, outer_prob,
                threshold=selected['Threshold'], amounts=a_outer, **self.costs)
        return record

    def summarize(self, rows):
        """Aggregate outer-fold scores; mark feasibility on every outer fold."""
        policies = [r['cost'] for r in rows]
        feasible = all(p is not None and p['Recall'] >= self.args.min_recall
                       and p['Alert_Rate'] <= self.args.max_alert_rate for p in policies)
        def mean_metric(metrics, key):
            values = [m.get(key) if m is not None else None for m in metrics]
            return float(np.mean(values)) if all(v is not None for v in values) else None

        defaults = [r['default'] for r in rows]
        return dict(Mean_AP=float(np.mean([r['AP'] for r in rows])),
                    Mean_Default_F1=mean_metric(defaults, 'F1'),
                    Mean_Default_F2=mean_metric(defaults, 'F2'),
                    Mean_Default_Recall=mean_metric(defaults, 'Recall'),
                    Mean_Default_Precision=mean_metric(defaults, 'Precision'),
                    Mean_Policy_Recall=mean_metric(policies, 'Recall'),
                    Mean_Policy_Precision=mean_metric(policies, 'Precision'),
                    Mean_Policy_F1=mean_metric(policies, 'F1'),
                    Mean_Policy_F2=mean_metric(policies, 'F2'),
                    Mean_Policy_Monetary_Recall=mean_metric(policies, 'Monetary_Recall'),
                    Mean_Policy_Alert_Rate=mean_metric(policies, 'Alert_Rate'),
                    Inner_Policy_Feasible_Folds=sum(p is not None for p in policies),
                    Std_AP=float(np.std([r['AP'] for r in rows])),
                    Mean_Recall_at_Budget=float(np.mean([r['Recall_at_Alert_Budget'] for r in rows])),
                    Worst_Recall_at_Budget=float(min(r['Recall_at_Alert_Budget'] for r in rows)),
                    Mean_Cost_per_1000=(float(np.mean([p['Estimated_Cost'] * 1000 /
                        (p['TP']+p['TN']+p['FP']+p['FN']) for p in policies]))
                        if all(p is not None for p in policies) else None),
                    Feasible_All_Folds=bool(feasible),
                    Mean_Trees=float(np.mean([r['Trees'] for r in rows])),
                    Training_seconds=float(sum(r['Training_seconds'] for r in rows)))

    def export_study(self, study, name):
        write_csv(self.results / f'{name}_trial_history.csv', study.trials_dataframe())
        rows = []
        groups = [('baseline', study.user_attrs.get('baseline_folds', []))]
        groups += [(str(t.number), t.user_attrs.get('folds', [])) for t in study.trials]
        for trial, folds in groups:
            for i, fold in enumerate(folds, 1):
                for policy in ('default', 'cost', 'precision'):
                    metrics = fold[policy]
                    rows.append(dict(Trial=trial, Fold=i, Policy=policy,
                                     Status=('infeasible_inner' if metrics is None else
                                             'default' if policy == 'default' else
                                             'feasible_outer' if metrics['Recall'] >= self.args.min_recall
                                             and metrics['Alert_Rate'] <= self.args.max_alert_rate
                                             else 'infeasible_outer'),
                                     Trees=fold['Trees'], Fraud_weight=fold['Fraud_weight'],
                                     Recall_at_Alert_Budget=fold['Recall_at_Alert_Budget'],
                                     **(metrics or {})))
        write_csv(self.results / f'{name}_cross_validation.csv', pd.DataFrame(rows))

    def tune(self, name, feature_set):
        key = f'{name}_{feature_set}'
        X, y = self.preprocessor.prepare_data(self.train, feature_set)
        study = optuna.create_study(study_name=key, storage=self.storage,
            load_if_exists=True, direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
        cached = self.prepare_folds(name, feature_set, X, y)
        if 'baseline_folds' not in study.user_attrs:
            logger.info('%s: evaluating fixed baseline on CV folds', key)
            reference = [self.evaluate_fold(name, feature_set, {}, fold, baseline=True)
                         for fold in cached]
            study.set_user_attr('baseline_folds', reference)
            self.export_study(study, key)
        if not study.trials:
            seed = seed_parameters(name)
            study.enqueue_trial(seed)
            study.enqueue_trial({**seed, 'weight_strength': 0.5})

        def objective(trial):
            params = suggest_parameters(trial, name)
            records = []
            for i, fold in enumerate(cached):
                records.append(self.evaluate_fold(name, feature_set, params, fold))
                trial.set_user_attr('folds', records)
                mean_ap = float(np.mean([r['AP'] for r in records]))
                trial.report(mean_ap, step=i)
                logger.info('%s trial %d fold %d: AP %.5f', key, trial.number, i+1, records[-1]['AP'])
                if i < len(cached)-1 and trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr('summary', self.summarize(records))
            return mean_ap

        # --trials is the total completed/pruned budget, not additional trials.
        finished = sum(t.state in (TrialState.COMPLETE, TrialState.PRUNED) for t in study.trials)
        remaining = max(0, self.args.trials - finished)
        if remaining:
            study.optimize(objective, n_trials=remaining, n_jobs=1, gc_after_trial=True,
                           callbacks=[lambda s, t: self.export_study(s, key)])
        self.export_study(study, key)
        del cached
        complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if not complete:
            raise RuntimeError(f'{key}: no completed Optuna trials.')
        best_ap = max(complete, key=lambda t: t.value)
        feasible = [t for t in complete if t.user_attrs['summary']['Feasible_All_Folds']]
        if feasible:
            business = min(feasible, key=lambda t: (t.user_attrs['summary']['Mean_Cost_per_1000'], -t.value))
        else:
            business = max(complete, key=lambda t: (t.user_attrs['summary']['Worst_Recall_at_Budget'], t.value))
        # Keep AP winner plus best operational candidate when different.
        candidates = {best_ap.number: (best_ap, ['best_AP'])}
        if business.number in candidates:
            candidates[business.number][1].append('operational_candidate')
        else:
            candidates[business.number] = (business, ['operational_candidate'])
        summary_rows = [dict(Model=name, Feature_Set=feature_set, Candidate='fixed_baseline_CV',
                             **self.summarize(study.user_attrs['baseline_folds']))]
        for trial, roles in candidates.values():
            summary_rows.append(self.refit(name, feature_set, X, y, trial, roles))
        write_csv(self.results / f'{key}_comparison.csv', pd.DataFrame(summary_rows))
        comparisons = sorted(self.results.glob('*_comparison.csv'))
        write_csv(self.results / 'tuning_comparison.csv', pd.concat(
            [pd.read_csv(p) for p in comparisons if p.name != 'tuning_comparison.csv'], ignore_index=True))
        return summary_rows

    def refit(self, name, feature_set, X, y, trial, roles):
        """Refit on full training data with a fixed median fold tree count."""
        key = f'{name}_{feature_set}_trial_{trial.number}'
        path = self.models / f'{key}.joblib'
        meta_path = self.models / f'{key}.json'
        rounds = max(1, int(np.median([r['Trees'] for r in trial.user_attrs['folds']])))
        if path.exists() and meta_path.exists():
            meta = read_json(meta_path)
            elapsed = meta['Refit_seconds']
            logger.info('Reusing saved candidate %s', key)
        else:
            estimator = build_model(name, trial.params, y, rounds, self.args.threads)
            if name == 'catboost':
                # The estimator is fresh; avoid sklearn.clone's class_weights check.
                from sklearn.pipeline import Pipeline
                estimator.set_params(cat_features=[
                    c for c in self.preprocessor.get_features(feature_set)
                    if c in self.preprocessor.CATEGORICAL_COLUMNS
                ])
                pipeline = Pipeline([
                    ('preprocessing', self.preprocessor.build_preprocessor(name, feature_set)),
                    ('model', estimator),
                ])
            else:
                pipeline = self.preprocessor.build_pipeline(name, estimator, feature_set)
            start = perf_counter()
            pipeline.fit(X, y)
            elapsed = perf_counter() - start
            save_artifact(path, pipeline)
        meta = dict(Model=name, Feature_Set=feature_set, Trial=trial.number, Roles=roles,
                    Features=self.preprocessor.get_features(feature_set), Parameters=trial.params,
                    Trees=rounds, Fraud_weight=max(1.0, class_ratio(y)) ** trial.params['weight_strength'],
                    Refit_seconds=elapsed, Model_size_MB=path.stat().st_size / 1e6,
                    Artifact=str(path.relative_to(ROOT)), CV=trial.user_attrs['summary'],
                    Calibration=None, Threshold=None)
        write_json(meta_path, meta)
        logger.info('Saved candidate %s | CV AP %.5f', key, trial.value)
        return dict(Model=name, Feature_Set=feature_set, Candidate=key, Roles=';'.join(roles),
                    **trial.user_attrs['summary'], Refit_seconds=elapsed,
                    Model_size_MB=meta['Model_size_MB'], Artifact=meta['Artifact'])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--feature-sets', nargs='+', choices=FEATURE_SETS, default=list(FEATURE_SETS))
    parser.add_argument('--trials', type=int, default=15)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-rounds', type=int, default=1200)
    parser.add_argument('--early-stop', type=int, default=50)
    parser.add_argument('--min-recall', type=float, default=0.98)
    parser.add_argument('--max-alert-rate', type=float, default=0.05)
    parser.add_argument('--fp-cost', type=float, default=10.0)
    parser.add_argument('--loss-fraction', type=float, default=1.0)
    parser.add_argument('--run-name', default='optuna_v2')
    args = parser.parse_args()
    if (min(args.trials, args.threads, args.max_rounds, args.early_stop) < 1
            or not 0 < args.min_recall <= 1 or not 0 < args.max_alert_rate <= 1
            or not np.isfinite(args.fp_cost) or args.fp_cost < 0
            or not 0 <= args.loss_fraction <= 1
            or not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name)):
        parser.error('Invalid tuning settings.')
    if args.run_name == 'optuna_v1':
        parser.error('optuna_v1 is frozen historical evidence; choose a new run name.')
    return args


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = parse_args()
    train, timestamps = load_training_data()
    tuner = HyperparameterTuner(args, train, timestamps)
    for name in args.models:
        for feature_set in args.feature_sets:
            tuner.tune(name, feature_set)
    print('\nCV COMPARISON (training data only)')
    table = pd.read_csv(tuner.results / 'tuning_comparison.csv')
    columns = ['Candidate', 'Mean_AP', 'Mean_Recall_at_Budget',
               'Mean_Policy_Recall', 'Mean_Policy_Precision',
               'Mean_Cost_per_1000', 'Feasible_All_Folds']
    print(table[columns].to_string(index=False))
    logger.info('Results: %s | Candidates: %s', tuner.results, tuner.models)


if __name__ == '__main__':
    main()
