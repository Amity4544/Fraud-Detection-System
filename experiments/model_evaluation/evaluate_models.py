"""Final test evaluation of frozen fraud-detection policies.

Run from the project root: python -m experiments.model_evaluation.evaluate_models
No fitting, calibration, threshold search, or test-based model selection.
Only load trusted joblib artifacts produced by this project.
"""
import argparse
import gc
import logging
from datetime import datetime
from time import perf_counter

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src.data_loader import DataLoader
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.preprocessor import Preprocessor
from src.evaluate import Evaluator
from src.calibration import (read_json, save_json, save_csv, file_hash,
                              raw_probabilities, calibrated_scores, meets_constraints)

from src.config import ROOT, DEFAULT_CALIBRATION_RUN, experiment_path
LOG = logging.getLogger(__name__)
TIME_COL = 'trans_date_trans_time'
DEFAULT_RUN = DEFAULT_CALIBRATION_RUN
EXPECTED_TEST_ROWS = 555719
EXPECTED_TEST_FRAUD = 2145
LIMITATION = ('The original project previously used this test dataset for model '
              'selection. This evaluation uses frozen development-selected policies '
              'but is not a genuinely unseen external holdout.')


def resolve_artifact(relative_path):
    """Accept only existing files within the trusted project directory."""
    path = experiment_path(relative_path)
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise FileNotFoundError(f'Invalid or missing project artifact: {relative_path}')
    return path


def choose_development_policy(rows, selected, constraints):
    """Choose policies using development metrics ONLY, never test outcomes."""
    if rows[0]['Candidate'] == selected['Candidate']:
        matches = [r for r in rows if r['Method'] == selected['Method']
                   and r['Policy'] == selected['Policy']
                   and r['Threshold'] == selected['Threshold']]
        if len(matches) != 1:
            raise ValueError('Frozen final policy does not match development CSV.')
        return matches[0]
    eligible = [r for r in rows if r['Eligible']]
    if eligible:
        return min(eligible, key=lambda r: (r['Estimated_Cost'], -r['Recall'],
                   -r['Precision'], r['Log_Loss'], -r['AP'], r['Candidate'], r['Policy']))
    # Ineligible candidates are reported as diagnostics, not alternatives for selection.
    within_budget = [r for r in rows if r['Alert_Rate'] <= constraints['max_alert_rate']]
    return min(within_budget or rows, key=lambda r: (-r['Recall'], r['Estimated_Cost'],
                                                       -r['AP'], r['Method'], r['Policy']))


def load_test(manifest):
    """Reproduce the original split, then release unused train/validation data."""
    train, val, test = DataLoader().load_train_val_test_data()
    expected = manifest['Partitions']['comparison']
    if str(pd.to_datetime(val[TIME_COL]).max()) != expected['end']:
        raise ValueError('Validation end date differs from the calibration run.')
    del train, val
    gc.collect()
    test = DataCleaner().clean_data(test)
    test = test.sort_values(TIME_COL, kind='stable').reset_index(drop=True)
    y = test['is_fraud'].to_numpy(dtype=int)
    if (len(y), int(y.sum())) != (EXPECTED_TEST_ROWS, EXPECTED_TEST_FRAUD):
        raise ValueError('Test row/fraud counts differ from the original experiment.')
    start, end = str(test[TIME_COL].min()), str(test[TIME_COL].max())
    if pd.Timestamp(start) <= pd.Timestamp(expected['end']):
        raise ValueError('Test period overlaps the development period.')
    info = dict(Rows=len(y), Fraud=int(y.sum()), Legitimate=int(len(y)-y.sum()),
                Fraud_Rate=float(y.mean()), Start=start, End=end,
                Total_Fraud_Amount=float(test.loc[y == 1, 'amt'].sum()))
    engineered = FeatureEngineer().engineer_features(test)
    LOG.info('Test data: %d rows, %d frauds | %s to %s', len(y), y.sum(), start, end)
    return engineered, info


class ModelTester:
    """Read-only model evaluation and reporting, one classifier at a time."""

    def __init__(self, calibration_run, results, batch_size=50000, selected_only=False):
        self.results = results
        self.batch_size = batch_size
        self.selected_only = selected_only
        self.preprocessor = Preprocessor()
        self.evaluator = Evaluator()
        self.calibration_dir = experiment_path(f'results/calibration/{calibration_run}')
        self.manifest_path = self.calibration_dir / 'selection_summary.json'
        self.manifest = read_json(self.manifest_path)
        if self.manifest['Status'] != 'eligible_on_development' or not self.manifest.get('Selected'):
            raise ValueError('No eligible frozen final model. Testing will not choose one.')
        self.selected = self.manifest['Selected']
        self.constraints = self.manifest['Constraints']
        self.costs = self.manifest['Costs']
        self.final_path = resolve_artifact(self.manifest['Artifact'])
        if file_hash(self.final_path) != self.manifest['Artifact_SHA256']:
            raise ValueError('Frozen final artifact hash mismatch.')
        self.rows, self.raw_rows, self.curves = [], [], []
        self.plan = self.build_plan()
        save_json(self.results / 'frozen_test_plan.json', dict(
            Calibration_Run=calibration_run, Selection_Manifest_SHA256=file_hash(self.manifest_path),
            Policy_CSV_SHA256=file_hash(self.calibration_dir / 'policy_comparison.csv'),
            Frozen_Final_SHA256=self.manifest['Artifact_SHA256'], Constraints=self.constraints,
            Costs=self.costs, Candidates=self.plan, Test_Based_Selection=False,
            Classifier_Retrained=False, Limitation=LIMITATION))

    def build_plan(self):
        """Freeze one previously evaluated development policy per candidate."""
        table = pd.read_csv(self.calibration_dir / 'policy_comparison.csv',
                            float_precision='round_trip')
        if table['Candidate'].nunique() != self.manifest['Candidates']:
            raise ValueError('Candidate count differs from calibration manifest.')
        if not table['Eligible'].dropna().isin([True, False]).all():
            raise ValueError('Unexpected eligibility flags.')
        plan = []
        for candidate, group in table.groupby('Candidate', sort=False):
            is_final = candidate == self.selected['Candidate']
            if self.selected_only and not is_final:
                continue
            valid = group.dropna(subset=['Threshold', 'Recall', 'Estimated_Cost',
                                        'Alert_Rate', 'Precision', 'Log_Loss', 'AP'])
            if valid.empty:
                LOG.warning('%s has no frozen threshold; skipping.', candidate)
                continue
            row = choose_development_policy(valid.to_dict('records'), self.selected, self.constraints)
            source = resolve_artifact(row['Source_Artifact'])
            mapping = resolve_artifact(row['Calibration_Artifact'])
            if file_hash(source) != row['Source_SHA256']:
                raise ValueError(f'Source model changed: {candidate}')
            threshold = float(row['Threshold'])
            if not np.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(f'Invalid frozen threshold: {candidate}')
            plan.append(dict(Candidate=candidate, Model=row['Model'], Feature_Set=row['Feature_Set'],
                 Source=row['Source'], Method=row['Method'], Policy=row['Policy'], Threshold=threshold,
                 Development_Eligible=bool(row['Eligible']), Selected_Final=is_final,
                 Source_Artifact=row['Source_Artifact'], Source_SHA256=row['Source_SHA256'],
                 Calibration_Artifact=row['Calibration_Artifact'], Calibration_SHA256=file_hash(mapping),
                 Development={k: float(row[k]) for k in ('AP', 'Recall', 'Precision', 'F1', 'F2',
                      'Alert_Rate', 'Monetary_Recall', 'Estimated_Cost', 'Log_Loss', 'Brier_Score')},
                 Features=self.preprocessor.get_features(row['Feature_Set'])))
        if sum(p['Selected_Final'] for p in plan) != 1:
            raise ValueError('Expected exactly one frozen final model.')
        # Fixed presentation order, not a test-set ranking.
        return sorted(plan, key=lambda p: (not p['Selected_Final'], p['Candidate']))

    def load_candidate(self, item):
        """Use the actual deployment artifact for the selected model."""
        if item['Selected_Final']:
            if file_hash(self.final_path) != self.manifest['Artifact_SHA256']:
                raise ValueError('Frozen final artifact changed.')
            bundle = joblib.load(self.final_path)
            for key, expected in [('candidate', item['Candidate']), ('feature_set', item['Feature_Set']),
                                  ('model_name', item['Model']), ('features', item['Features']),
                                  ('calibration_method', item['Method']), ('threshold', item['Threshold']),
                                  ('status', self.manifest['Status']), ('costs', self.costs),
                                  ('constraints', self.constraints)]:
                if bundle[key] != expected:
                    raise ValueError(f'Final bundle does not match frozen plan: {key}')
            return bundle['pipeline'], bundle['calibrator'], self.final_path
        source, mapping = (resolve_artifact(item[k]) for k in ('Source_Artifact', 'Calibration_Artifact'))
        if file_hash(source) != item['Source_SHA256'] or file_hash(mapping) != item['Calibration_SHA256']:
            raise ValueError(f'Frozen artifact changed: {item["Candidate"]}')
        calibration = joblib.load(mapping)
        if calibration['method'] != item['Method']:
            raise ValueError('Calibration method mismatch.')
        return joblib.load(source), calibration['calibrator'], source

    def predict(self, pipeline, calibrator, method, X):
        """Bound temporary inference memory using sequential batches."""
        raw = np.empty(len(X), dtype=float)
        start = perf_counter()
        for offset in range(0, len(X), self.batch_size):
            end = min(offset + self.batch_size, len(X))
            raw[offset:end] = raw_probabilities(pipeline, X.iloc[offset:end])
        p = calibrated_scores(method, calibrator, raw)
        return raw, p, perf_counter() - start

    def evaluate_candidate(self, item, data, y, amounts):
        LOG.info('Testing frozen candidate %s | %s | threshold %.10g',
                 item['Candidate'], item['Method'], item['Threshold'])
        X, _ = self.preprocessor.prepare_data(data, item['Feature_Set'])
        pipeline, calibrator, artifact = self.load_candidate(item)
        raw, p, elapsed = self.predict(pipeline, calibrator, item['Method'], X)
        del pipeline, calibrator, X
        gc.collect()
        common = {k: item[k] for k in ('Candidate', 'Model', 'Feature_Set', 'Source',
                  'Method', 'Policy', 'Selected_Final', 'Development_Eligible')}
        metrics = self.evaluator.evaluate(y, p, threshold=item['Threshold'], amounts=amounts, **self.costs)
        row = dict(**common, **metrics, Test_Constraints_Met=meets_constraints(metrics, **self.constraints),
                   Prediction_seconds=elapsed, Rows_per_second=len(y)/elapsed if elapsed > 0 else None,
                   Artifact_size_MB=artifact.stat().st_size/1e6,
                   Cost_per_1000=metrics['Estimated_Cost']*1000/len(y),
                   **{f'Development_{k}': v for k, v in item['Development'].items()})
        self.rows.append(row)
        # Fixed 0.5 is a descriptive reference, not a candidate threshold search.
        self.raw_rows.append(dict(**{**common, 'Method': 'raw', 'Policy': 'raw_default'},
                **self.evaluator.evaluate(y, raw, threshold=0.5, amounts=amounts, **self.costs)))
        save_csv(self.results / 'test_model_comparison.csv', self.rows)
        save_csv(self.results / 'raw_default_comparison.csv', self.raw_rows)
        self.record_curves(item, y, p, metrics)
        LOG.info('%s | AP %.5f | recall %.2f%% | precision %.2f%% | constraints=%s',
                 item['Candidate'], metrics['AP'], metrics['Recall']*100,
                 metrics['Precision']*100, row['Test_Constraints_Met'])
        return row

    def record_curves(self, item, y, p, metrics):
        curves = self.evaluator.get_curves(y, p)
        if item['Selected_Final']:
            for name, curve in curves.items():
                curve.to_csv(self.results / f'final_{name}_curve.csv.gz', index=False, compression='gzip')
            observed, predicted = calibration_curve(y, p, n_bins=10, strategy='quantile')
            pd.DataFrame({'Mean_Predicted_Probability': predicted,
                          'Observed_Fraud_Rate': observed}).to_csv(
                              self.results / 'final_reliability.csv', index=False)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot([0, 1], [0, 1], '--', color='gray', label='Ideal')
            ax.plot(predicted, observed, 'o-', label=item['Method'])
            ax.set(xlabel='Mean predicted probability', ylabel='Observed fraud frequency',
                   title='Final model reliability (test, quantile bins)', xlim=(0, 1), ylim=(0, 1))
            ax.legend(); fig.tight_layout(); fig.savefig(self.results / 'final_reliability.png', dpi=150)
            plt.close(fig)
        # Full curves used for metrics; only plotting points are downsampled.
        def points(frame, x, y):
            idx = np.linspace(0, len(frame)-1, min(3000, len(frame)), dtype=int)
            return frame[x].to_numpy()[idx], frame[y].to_numpy()[idx]
        self.curves.append(dict(name=item['Candidate'], final=item['Selected_Final'],
                      ap=metrics['AP'], auc=metrics['ROC_AUC'],
                      pr=points(curves['pr'], 'Recall', 'Precision'),
                      roc=points(curves['roc'], 'FPR', 'TPR')))

    def plots(self, prevalence):
        """Diagnostic plots only; never choose a model from test curves."""
        for kind, xlabel, ylabel, score in [('pr', 'Recall', 'Precision', 'ap'),
                                             ('roc', 'False positive rate', 'True positive rate', 'auc')]:
            fig, ax = plt.subplots(figsize=(10, 7))
            for c in self.curves:
                ax.plot(*c[kind], linewidth=2.5 if c['final'] else 1,
                        label=f"{c['name']} ({c[score]:.3f})")
            if kind == 'pr':
                ax.axhline(prevalence, color='gray', linestyle='--', label='Fraud prevalence')
            else:
                ax.plot([0, 1], [0, 1], '--', color='gray', label='Chance')
            ax.set(xlabel=xlabel, ylabel=ylabel, title=f'Test {kind.upper()} curves',
                   xlim=(0, 1), ylim=(0, 1.02))
            ax.legend(fontsize=7, loc='best'); fig.tight_layout()
            fig.savefig(self.results / f'test_{kind}_curves.png', dpi=150); plt.close(fig)
        n = len(self.rows)
        fig, axes = plt.subplots((n+2)//3, 3, figsize=(12, 3.4*((n+2)//3)), squeeze=False)
        for ax, row in zip(axes.flat, self.rows):
            mat = np.array([[row['TN'], row['FP']], [row['FN'], row['TP']]])
            ax.imshow(np.log1p(mat), cmap='Blues')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f'{mat[i,j]:,}', ha='center', va='center',
                            color='white' if np.log1p(mat[i,j]) > np.log1p(mat).max()*0.60 else 'black')
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Legit', 'Fraud'],
                   yticklabels=['Legit', 'Fraud'], xlabel='Predicted', ylabel='Actual',
                   title=row['Candidate'].replace('_', ' '))
            ax.title.set_fontsize(8)
        for ax in list(axes.flat)[n:]:
            ax.axis('off')
        fig.tight_layout(); fig.savefig(self.results / 'test_confusion_matrices.png', dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, max(3, n*0.43)))
        names = [r['Candidate'] for r in self.rows]
        fp_costs = [r['FP']*self.costs['fp_cost'] for r in self.rows]
        missed = [r['Missed_Fraud_Amount']*self.costs['loss_fraction'] for r in self.rows]
        ax.barh(names, fp_costs, label='False-positive cost')
        ax.barh(names, missed, left=fp_costs, label='Missed fraud loss')
        ax.invert_yaxis(); ax.set_xlabel('Estimated cost (dataset monetary units)')
        ax.set_title('Frozen-policy test costs (not a model ranking)'); ax.legend()
        fig.tight_layout(); fig.savefig(self.results / 'test_financial_costs.png', dpi=150); plt.close(fig)

    def run(self, data, info):
        y = data['is_fraud'].to_numpy(dtype=int)
        amounts = data['amt'].to_numpy(dtype=float)
        save_json(self.results / 'test_dataset.json', info)
        for item in self.plan:
            self.evaluate_candidate(item, data, y, amounts)
        final = next(r for r in self.rows if r['Selected_Final'])
        # Explicit test status, not a promotion/reselection decision.
        status = 'test_constraints_met' if final['Test_Constraints_Met'] else 'test_constraints_not_met'
        save_json(self.results / 'final_test_metrics.json', final)
        save_json(self.results / 'test_summary.json', dict(Status=status,
                  Selected_Candidate=final['Candidate'], Frozen_Threshold=final['Threshold'],
                  Calibration_Method=final['Method'], Evaluated_Candidates=len(self.rows),
                  Expected_Candidates=len(self.plan), Test_Based_Selection=False,
                  Classifier_Retrained=False, Threshold_Changed=False, Calibration_Changed=False,
                  Model_Artifact_Unchanged=file_hash(self.final_path)==self.manifest['Artifact_SHA256'],
                  Constraints=self.constraints, Costs=self.costs, Dataset=info, Limitation=LIMITATION))
        self.plots(info['Fraud_Rate'])
        columns = ['Candidate', 'Method', 'Threshold', 'AP', 'Precision', 'Recall', 'F1', 'F2',
                   'FN', 'FP', 'Alert_Rate', 'Monetary_Recall', 'Estimated_Cost', 'Test_Constraints_Met']
        print('\nTEST COMPARISON (frozen policies; final model first, others alphabetical)')
        print(pd.DataFrame(self.rows)[columns].to_string(index=False))
        print('\nFROZEN FINAL MODEL:', final['Candidate'])
        print('Status:', status, '| ROC-AUC:', f"{final['ROC_AUC']:.6f}",
              '| Log Loss:', f"{final['Log_Loss']:.6f}", '| Brier:', f"{final['Brier_Score']:.6f}")
        print('Confusion matrix [[TN, FP], [FN, TP]]:', [[final['TN'], final['FP']], [final['FN'], final['TP']]])
        LOG.info('Results: %s', self.results)
        LOG.warning(LIMITATION)
        return final


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-run', default=DEFAULT_RUN)
    parser.add_argument('--batch-size', type=int, default=50000)
    parser.add_argument('--selected-only', action='store_true', help='Evaluate only the frozen final artifact.')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive.')
    if not args.calibration_run or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.calibration_run):
        parser.error('Invalid calibration run name.')
    return args


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = parse_args()
    results = experiment_path('results/testing/' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    results.mkdir(parents=True, exist_ok=False)
    try:
        tester = ModelTester(args.calibration_run, results, args.batch_size, args.selected_only)
        data, info = load_test(tester.manifest)
        tester.run(data, info)
    except Exception:
        LOG.exception('Test evaluation did not complete; inspect the partial results in %s', results)
        save_json(results / 'execution_failure.json', {'Status': 'incomplete', 'Test_Based_Selection': False})
        raise


if __name__ == '__main__':
    main()
