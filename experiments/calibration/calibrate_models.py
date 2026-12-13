"""Compare saved fraud classifiers, calibrate scores and select a frozen policy.

Run from the project root: python -m experiments.calibration.calibrate_models
No classifier fitting or test-set evaluation is performed here.
Only load trusted joblib artifacts created by this project.
"""
import argparse
import gc
import logging
from datetime import datetime
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data_loader import DataLoader
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.preprocessor import Preprocessor
from src.evaluate import Evaluator

from src.config import ROOT, experiment_path
# Re-export helpers for existing callers during the staged migration.
from src.calibration import (save_json, save_csv, save_artifact, file_hash,
                             _legacy_hash, read_json, logit_feature, fit_calibrator,
                             calibrated_scores, probability_metrics, meets_constraints,
                             raw_probabilities, predict_bundle)
LOG = logging.getLogger(__name__)
MODELS = ('xgboost', 'catboost')
FEATURE_SETS = ('baseline_11', 'extended_20')
METHODS = ('raw', 'sigmoid', 'isotonic')
TIME_COL = 'trans_date_trans_time'
INFEASIBLE = 'No threshold satisfies the recall and alert constraints.'


def load_validation():
    """Reuse the exact original chronological split; discard train and test."""
    train, val, test = DataLoader().load_train_val_test_data()
    del train, test
    gc.collect()
    val = DataCleaner().clean_data(val)
    val = val.sort_values(TIME_COL, kind='stable').reset_index(drop=True)
    timestamps = val[TIME_COL].copy()
    return FeatureEngineer().engineer_features(val), timestamps


def validation_blocks(timestamps, y):
    """40/30/30 chronological split; first 40% also has a 70/30 inner split."""
    times = pd.DatetimeIndex(timestamps)
    n = len(times)
    if n < 4 or len(y) != n or times.hasnans or not times.is_monotonic_increasing:
        raise ValueError('Expected sorted, non-null validation timestamps.')

    def boundary(index):
        return int(times.searchsorted(times[index], side='left'))

    cal_end = boundary(int(n * 0.40))
    threshold_end = boundary(int(n * 0.70))
    fit_end = boundary(int(cal_end * 0.70))
    if not 0 < fit_end < cal_end < threshold_end < n:
        raise ValueError('Insufficient distinct timestamps for validation partitions.')
    blocks = {'calibration_fit': slice(0, fit_end),
              'calibration_check': slice(fit_end, cal_end),
              'calibration': slice(0, cal_end),
              'threshold': slice(cal_end, threshold_end),
              'comparison': slice(threshold_end, n)}
    info = {}
    y = np.asarray(y)
    for name, block in blocks.items():
        labels = y[block]
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError(f'{name}: both fraud and legitimate records are required.')
        info[name] = dict(rows=len(labels), fraud=int(labels.sum()),
                          fraud_rate=float(labels.mean()),
                          start=str(times[block.start]), end=str(times[block.stop - 1]))
        LOG.info('%s: %d rows, %d frauds | %s to %s', name, len(labels),
                 labels.sum(), info[name]['start'], info[name]['end'])
        if labels.sum() < 100:
            LOG.warning('%s has fewer than 100 frauds; estimates may be unstable.', name)
    return blocks, info


def select_calibrator(scores, y, blocks):
    """Select by log loss on the inner check block, then fit on all calibration data."""
    rows = []
    for method in METHODS:
        cal = fit_calibrator(method, scores[blocks['calibration_fit']], y[blocks['calibration_fit']])
        check = calibrated_scores(method, cal, scores[blocks['calibration_check']])
        valid = method != 'sigmoid' or float(cal.coef_[0, 0]) > 0
        rows.append(dict(Method=method, Eligible=bool(valid),
                         **probability_metrics(y[blocks['calibration_check']], check)))
    best = min((r for r in rows if r['Eligible']),
               key=lambda r: (r['Log_Loss'], r['Brier_Score'], METHODS.index(r['Method'])))
    method = best['Method']
    cal = fit_calibrator(method, scores[blocks['calibration']], y[blocks['calibration']])
    # A sigmoid with a non-positive slope reverses or destroys the score ordering.
    if method == 'sigmoid' and float(cal.coef_[0, 0]) <= 0:
        LOG.warning('Refitted sigmoid is non-increasing; retaining raw probabilities.')
        method, cal = 'raw', None
    for r in rows:
        r['Selected'] = r['Method'] == method
    return method, cal, rows


def budget_fallback(y, p, budget, amounts, evaluator, costs):
    """Highest recall within budget on threshold-selection data; preserve ties."""
    order = np.argsort(-p, kind='stable')
    scores = p[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores)-1]
    valid = ends[(ends + 1) / len(p) <= budget]
    if len(valid):
        tp = np.cumsum(y[order], dtype=np.int64)[valid]
        # For equal maximum recall choose the fewest alerts (highest threshold).
        idx = valid[np.flatnonzero(tp == tp.max())[0]]
        threshold = float(scores[idx])
    elif p.max() < 1:
        threshold = 1.0  # A valid no-alert policy, explicitly infeasible on recall.
    else:
        return None  # No threshold in [0, 1] respects the budget.
    return evaluator.evaluate(y, p, threshold=threshold, amounts=amounts, **costs)


class ModelCalibrator:
    """Evaluate candidates sequentially to limit memory use on a laptop."""

    def __init__(self, args, result_dir, model_dir):
        self.args = args
        self.results, self.models = result_dir, model_dir
        self.preprocessor, self.evaluator = Preprocessor(), Evaluator()
        self.costs = dict(fp_cost=args.fp_cost, loss_fraction=args.loss_fraction)
        self.constraints = dict(min_recall=args.min_recall, max_alert_rate=args.max_alert_rate)
        self.calibration_rows, self.policy_rows, self.raw_rows = [], [], []
        self.candidates = self.discover_candidates()

    def discover_candidates(self):
        """Use explicitly named baseline run and tuning shortlist, not newest files."""
        baseline_models = experiment_path(f'models/baseline/{self.args.baseline_run}')
        baseline_results = experiment_path(f'results/baseline/{self.args.baseline_run}')
        tuned_models = experiment_path(f'models/tuned/{self.args.tuning_run}')
        tuned_results = experiment_path(f'results/tuning/{self.args.tuning_run}')
        summary = read_json(baseline_results / 'training_summary.json')
        config = read_json(tuned_results / 'run_config.json')
        self.expected_validation = (summary['validation_rows'], summary['validation_fraud'])
        if summary.get('failures') or summary.get('completed') != summary.get('expected_experiments'):
            raise ValueError('Baseline run is incomplete or contains failures.')
        for feature_set in FEATURE_SETS:
            if config['features'][feature_set] != self.preprocessor.get_features(feature_set):
                raise ValueError(f'Tuned feature configuration mismatch: {feature_set}')
        candidates = []
        for model in MODELS:
            for feature_set in FEATURE_SETS:
                key = f'{model}_{feature_set}'
                path = baseline_models / f'{key}.joblib'
                meta = read_json(baseline_results / f'{key}.json')
                if meta['features'] != self.preprocessor.get_features(feature_set):
                    raise ValueError(f'Baseline feature mismatch: {key}')
                candidates.append(dict(Candidate='baseline_' + key, Model=model,
                                       Feature_Set=feature_set, Source='baseline', Path=path))
        table = pd.read_csv(tuned_results / 'tuning_comparison.csv')
        for model in MODELS:
            for feature_set in FEATURE_SETS:
                selected = table[(table['Model'] == model) & (table['Feature_Set'] == feature_set)
                                 & (table['Candidate'] != 'fixed_baseline_CV')]
                if selected.empty or selected['Candidate'].duplicated().any():
                    raise ValueError(f'Missing or duplicate tuned shortlist: {model}/{feature_set}')
                for key in selected['Candidate']:
                    path = tuned_models / f'{key}.joblib'
                    meta = read_json(tuned_models / f'{key}.json')
                    if (meta['Model'] != model or meta['Feature_Set'] != feature_set
                            or meta['Features'] != self.preprocessor.get_features(feature_set)):
                        raise ValueError(f'Tuned metadata mismatch: {key}')
                    candidates.append(dict(Candidate=key, Model=model, Feature_Set=feature_set,
                                           Source='tuned', Path=path))
        for c in candidates:
            if not c['Path'].is_file():
                raise FileNotFoundError(f'Missing saved pipeline: {c["Path"]}')
        LOG.info('Discovered %d saved candidates.', len(candidates))
        return candidates

    def evaluate_candidate(self, candidate, X, y, amounts, blocks):
        key = candidate['Candidate']
        common = {k: v for k, v in candidate.items() if k != 'Path'}
        LOG.info('Evaluating %s', key)
        pipeline = joblib.load(candidate['Path'])
        start = perf_counter()
        raw = raw_probabilities(pipeline, X)
        elapsed = perf_counter() - start
        del pipeline
        gc.collect()
        self.evaluator._validate(y, raw, amounts)
        method, cal, cal_rows = select_calibrator(raw, y, blocks)
        self.calibration_rows.extend([{**common, **r} for r in cal_rows])
        comp = blocks['comparison']
        raw_metrics = self.evaluator.evaluate(y[comp], raw[comp], threshold=0.5,
                                              amounts=amounts[comp], **self.costs)
        self.raw_rows.append(dict(**common, Policy='raw_default', **raw_metrics,
                                  Prediction_seconds=elapsed))
        source_hash = file_hash(candidate['Path'])
        # Retain raw as a policy contender: calibration can introduce score ties.
        mappings = [(method, cal)]
        if method != 'raw':
            mappings.append(('raw', None))
        for method, cal in mappings:
            mapping_path = self.models / f'{key}_{method}_calibrator.joblib'
            save_artifact(mapping_path, dict(method=method, calibrator=cal))
            p = calibrated_scores(method, cal, raw)
            self.evaluate_policies(common, candidate, method, p, y, amounts,
                                   blocks, mapping_path, source_hash)
        self.save_progress()

    def evaluate_policies(self, common, candidate, method, p, y, amounts,
                          blocks, mapping_path, source_hash):
        key = common['Candidate']
        comp, thresh = blocks['comparison'], blocks['threshold']
        # Report raw and selected calibration on the same comparison block.
        LOG.info('%s | calibration=%s | comparison AP=%.5f', key, method,
                 average_precision_score(y[comp], p[comp]))
        threshold_rows = []
        for objective in ('cost', 'precision'):
            try:
                m = self.evaluator.optimize_threshold(y[thresh], p[thresh], objective=objective,
                        amounts=amounts[thresh], **self.costs, **self.constraints)
            except ValueError as exc:
                if str(exc) != INFEASIBLE:
                    raise
                LOG.warning('%s: %s policy infeasible on threshold block.', key, objective)
                continue
            threshold_rows.append((objective, m))
        if not threshold_rows:
            m = budget_fallback(y[thresh], p[thresh], self.args.max_alert_rate,
                                amounts[thresh], self.evaluator, self.costs)
            if m is not None:
                threshold_rows.append(('budget_fallback', m))
            else:
                self.policy_rows.append(dict(**common, Method=method, Policy='unavailable',
                                             Threshold_Feasible=False, Comparison_Feasible=False,
                                             Eligible=False))
        for policy, m in threshold_rows:
            metrics = self.evaluator.evaluate(y[comp], p[comp], threshold=m['Threshold'],
                                              amounts=amounts[comp], **self.costs)
            threshold_ok = meets_constraints(m, **self.constraints)
            comparison_ok = meets_constraints(metrics, **self.constraints)
            row = dict(**common, Method=method, Policy=policy,
                       Threshold_Feasible=threshold_ok, Comparison_Feasible=comparison_ok,
                       Eligible=threshold_ok and comparison_ok,
                       **metrics, **{f'Selection_{k}': v for k, v in m.items()},
                       Source_SHA256=source_hash,
                       Source_Artifact=str(candidate['Path'].relative_to(ROOT)),
                       Calibration_Artifact=str(mapping_path.relative_to(ROOT)))
            self.policy_rows.append(row)
            LOG.info('%s | %s | recall %.2f%% | precision %.2f%% | alert %.2f%% | eligible=%s',
                     key, policy, metrics['Recall']*100, metrics['Precision']*100,
                     metrics['Alert_Rate']*100, row['Eligible'])

    def save_progress(self):
        save_csv(self.results / 'calibration_comparison.csv', self.calibration_rows)
        save_csv(self.results / 'raw_model_comparison.csv', self.raw_rows)
        save_csv(self.results / 'policy_comparison.csv', self.policy_rows)

    def finalize(self, info):
        """Freeze one development-selected policy only if both blocks meet constraints."""
        eligible = [r for r in self.policy_rows if r['Eligible']]
        status = 'eligible_on_development' if eligible else 'no_feasible_policy'
        selected = None
        if eligible:
            selected = min(eligible, key=lambda r: (r['Estimated_Cost'], -r['Recall'],
                                                   -r['Precision'], r['Log_Loss'], -r['AP'], r['Candidate'], r['Policy']))
        # Preserve a clearly non-approved candidate for diagnosis when none is feasible.
        diagnostic = [r for r in self.policy_rows if 'Recall' in r]
        if not eligible and diagnostic:
            within_budget = [r for r in diagnostic if r['Alert_Rate'] <= self.args.max_alert_rate]
            if within_budget:
                selected = min(within_budget, key=lambda r: (-r['Recall'], r['Estimated_Cost'], -r['AP']))
        manifest = dict(Status=status, Constraints=self.constraints, Costs=self.costs,
                        Baseline_Run=self.args.baseline_run, Tuning_Run=self.args.tuning_run,
                        Partitions=info, Candidates=len(self.candidates), Selected=selected,
                        Test_Evaluated=False, Classifier_Retrained=False,
                        Limitation='Comparison block previously participated in baseline development; selection metrics are not independent test estimates.')
        if selected:
            source = experiment_path(selected['Source_Artifact'])
            if file_hash(source) != selected['Source_SHA256']:
                raise RuntimeError('Source model changed during calibration.')
            mapping = joblib.load(experiment_path(selected['Calibration_Artifact']))
            bundle = dict(pipeline=joblib.load(source), calibrator=mapping['calibrator'],
                          calibration_method=mapping['method'], threshold=selected['Threshold'],
                          features=self.preprocessor.get_features(selected['Feature_Set']),
                          candidate=selected['Candidate'], model_name=selected['Model'],
                          feature_set=selected['Feature_Set'], status=status,
                          constraints=self.constraints, costs=self.costs)
            filename = 'final_model.joblib' if eligible else 'provisional_model.joblib'
            path = self.models / filename
            save_artifact(path, bundle)
            manifest['Artifact'] = str(path.relative_to(ROOT))
            manifest['Artifact_SHA256'] = file_hash(path)
        save_json(self.results / 'selection_summary.json', manifest)
        table = pd.DataFrame(self.policy_rows)
        columns = ['Candidate', 'Method', 'Policy', 'AP', 'Precision', 'Recall', 'F1', 'F2',
                   'Alert_Rate', 'Monetary_Recall', 'Estimated_Cost', 'Eligible']
        print('\nVALIDATION COMPARISON (later chronological partition only)')
        print(table.reindex(columns=columns).to_string(index=False))
        print('\nSelection status:', status)
        if selected:
            print('Selected' if eligible else 'Diagnostic candidate', ':', selected['Candidate'],
                  '| threshold:', selected['Threshold'])
        LOG.info('Results: %s | Artifacts: %s', self.results, self.models)
        return manifest

    def run(self, val, timestamps):
        y = val['is_fraud'].to_numpy(dtype=int)
        amounts = val['amt'].to_numpy(dtype=float)
        if (len(y), int(y.sum())) != self.expected_validation:
            raise ValueError('Validation row/fraud counts differ from baseline run.')
        blocks, info = validation_blocks(timestamps, y)
        save_json(self.results / 'validation_partitions.json', info)
        for candidate in self.candidates:
            X, _ = self.preprocessor.prepare_data(val, candidate['Feature_Set'])
            self.evaluate_candidate(candidate, X, y, amounts, blocks)
            del X
        return self.finalize(info)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run', default='20261209_173656_774615')
    parser.add_argument('--tuning-run', default='optuna_v1')
    parser.add_argument('--min-recall', type=float, default=0.98)
    parser.add_argument('--max-alert-rate', type=float, default=0.05)
    parser.add_argument('--fp-cost', type=float, default=10.0)
    parser.add_argument('--loss-fraction', type=float, default=1.0)
    args = parser.parse_args()
    if (not 0 < args.min_recall <= 1 or not 0 < args.max_alert_rate <= 1
            or not np.isfinite(args.fp_cost) or args.fp_cost < 0 or not 0 <= args.loss_fraction <= 1):
        parser.error('Invalid recall, alert or financial constraints.')
    for name in (args.baseline_run, args.tuning_run):
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
            parser.error('Run names must contain only letters, digits, underscores or hyphens.')
    return args


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = parse_args()
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    results = experiment_path(f'results/calibration/{run_id}')
    models = experiment_path(f'models/calibrated/{run_id}')
    results.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)
    calibrator = ModelCalibrator(args, results, models)
    val, timestamps = load_validation()
    calibrator.run(val, timestamps)


if __name__ == '__main__':
    main()
