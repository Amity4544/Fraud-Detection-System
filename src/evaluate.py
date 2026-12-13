"""
Model Evaluation Module
Calculates classification, financial and operational metrics.
"""

import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, fbeta_score,
    log_loss, matthews_corrcoef, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve
)

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate binary fraud classifiers consistently."""

    @staticmethod
    def _validate(y_true, y_prob, amounts=None):
        """Check labels, probabilities and optional transaction amounts."""
        # Catch misaligned pandas inputs before converting to arrays.
        for values in (y_prob, amounts):
            if isinstance(y_true, pd.Series) and isinstance(values, pd.Series):
                if not y_true.index.equals(values.index):
                    raise ValueError('Labels and inputs have different indexes.')

        y = np.asarray(y_true)
        p = np.asarray(y_prob, dtype=float)

        if (y.ndim != 1 or p.ndim != 1 or len(y) != len(p)
                or len(y) == 0):
            raise ValueError('Labels and probabilities must be aligned 1D arrays.')

        if pd.isna(y).any() or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
            raise ValueError('Evaluation requires both binary classes: 0 and 1.')

        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError('Probabilities must be finite and between 0 and 1.')

        a = None
        if amounts is not None:
            a = np.asarray(amounts, dtype=float)
            if (a.shape != y.shape or not np.isfinite(a).all()
                    or (a < 0).any()):
                raise ValueError('Amounts must be aligned, finite and non-negative.')

        return y.astype(int), p, a

    @staticmethod
    def _costs(amounts, fp_cost, fn_cost, loss_fraction):
        """Validate optional financial assumptions."""
        for name, value in [('fp_cost', fp_cost), ('fn_cost', fn_cost)]:
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be finite and non-negative.')
        if not np.isfinite(loss_fraction) or not 0 <= loss_fraction <= 1:
            raise ValueError('loss_fraction must be between 0 and 1.')

        if fp_cost is None:
            if fn_cost is not None:
                raise ValueError('Provide fp_cost when specifying fn_cost.')
            return False
        if fn_cost is None and amounts is None:
            raise ValueError('Provide amounts or a fixed fn_cost to estimate cost.')
        return True

    def evaluate(self, y_true, y_prob, threshold=0.5, amounts=None,
                 fp_cost=None, fn_cost=None, loss_fraction=1.0,
                 training_seconds=None):
        """Return scalar metrics for a fixed decision threshold."""
        y, p, a = self._validate(y_true, y_prob, amounts)
        use_cost = self._costs(a, fp_cost, fn_cost, loss_fraction)

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Threshold must be between 0 and 1.')
        if training_seconds is not None and (
                not np.isfinite(training_seconds) or training_seconds < 0):
            raise ValueError('Training time must be finite and non-negative.')

        pred = (p >= threshold).astype(int)
        tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())

        metrics = {
            'Threshold': float(threshold),
            'Accuracy': accuracy_score(y, pred),
            'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred),
            'F1': f1_score(y, pred, zero_division=0),
            'F2': fbeta_score(y, pred, beta=2, zero_division=0),
            'Balanced_Accuracy': balanced_accuracy_score(y, pred),
            'MCC': matthews_corrcoef(y, pred),
            'Specificity': tn / (tn + fp),
            'AP': average_precision_score(y, p),
            'ROC_AUC': roc_auc_score(y, p),
            'Log_Loss': log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
            'Brier_Score': brier_score_loss(y, p),
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'FPR': fp / (fp + tn),
            'FNR': fn / (fn + tp),
            'Alert_Rate': (tp + fp) / len(y),
            'Alerts_per_1000': 1000 * (tp + fp) / len(y),
            'Training_seconds': training_seconds,
            'Monetary_Recall': None,
            'Missed_Fraud_Amount': None,
            'Detected_Fraud_Amount': None,
            'Estimated_Cost': None
        }

        if a is not None:
            total = float(a[y == 1].sum())
            missed = float(a[(y == 1) & (pred == 0)].sum())
            detected = float(a[(y == 1) & (pred == 1)].sum())
            metrics.update({
                'Monetary_Recall': detected / total if total > 0 else None,
                'Missed_Fraud_Amount': missed,
                'Detected_Fraud_Amount': detected
            })

        if use_cost:
            missed_cost = (fn * fn_cost if fn_cost is not None
                           else metrics['Missed_Fraud_Amount'] * loss_fraction)
            metrics['Estimated_Cost'] = float(fp * fp_cost + missed_cost)

        return metrics

    def optimize_threshold(self, y_true, y_prob, min_recall=0.98,
                           objective='precision', amounts=None,
                           fp_cost=None, fn_cost=None, loss_fraction=1.0,
                           max_alert_rate=None):
        """Find the best validation threshold satisfying operational constraints."""
        y, p, a = self._validate(y_true, y_prob, amounts)
        use_cost = self._costs(a, fp_cost, fn_cost, loss_fraction)

        if not 0 < min_recall <= 1:
            raise ValueError('min_recall must be in (0, 1].')
        if max_alert_rate is not None and not 0 < max_alert_rate <= 1:
            raise ValueError('max_alert_rate must be in (0, 1].')
        if objective not in ('precision', 'cost'):
            raise ValueError("Objective must be 'precision' or 'cost'.")
        if objective == 'cost' and not use_cost:
            raise ValueError('Cost optimization requires explicit cost assumptions.')

        # Sort once and evaluate only distinct score boundaries.
        # Equal probability scores must always receive the same decision.
        order = np.argsort(-p, kind='stable')
        scores, labels = p[order], y[order]
        ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(y) - 1]

        tp = np.cumsum(labels, dtype=np.int64)[ends]
        alerts = ends + 1
        fp = alerts - tp
        fn = y.sum() - tp

        table = pd.DataFrame({
            'Threshold': scores[ends],
            'Recall': tp / y.sum(),
            'Precision': tp / alerts,
            'Alert_Rate': alerts / len(y)
        })

        if use_cost:
            if fn_cost is not None:
                missed_cost = fn * fn_cost
            else:
                fraud_amounts = np.where(labels == 1, a[order], 0.0)
                # Reverse cumulative sum gives missed fraud at each boundary.
                remaining = np.r_[np.cumsum(fraud_amounts[::-1])[::-1], 0.0]
                missed_cost = remaining[ends + 1] * loss_fraction
            table['Estimated_Cost'] = fp * fp_cost + missed_cost

        eligible = table[table['Recall'] >= min_recall]
        if max_alert_rate is not None:
            eligible = eligible[eligible['Alert_Rate'] <= max_alert_rate]
        if eligible.empty:
            raise ValueError('No threshold satisfies the recall and alert constraints.')

        # On equal objective values, prefer higher recall,
        # then higher precision and a higher threshold.
        columns = ['Precision', 'Recall', 'Threshold']
        ascending = [False, False, False]
        if objective == 'cost':
            columns = ['Estimated_Cost', 'Recall', 'Precision', 'Threshold']
            ascending = [True, False, False, False]

        best = eligible.sort_values(columns, ascending=ascending).iloc[0]
        threshold = float(best['Threshold'])
        logger.info('Selected threshold: %.6f (%s)', threshold, objective)

        return self.evaluate(y, p, threshold=threshold, amounts=a,
                             fp_cost=fp_cost, fn_cost=fn_cost,
                             loss_fraction=loss_fraction)

    def get_curves(self, y_true, y_prob):
        """Return data for Precision-Recall and ROC plots."""
        y, p, _ = self._validate(y_true, y_prob)
        precision, recall, pr_thresholds = precision_recall_curve(y, p)
        fpr, tpr, roc_thresholds = roc_curve(y, p)

        return {
            'pr': pd.DataFrame({'Precision': precision, 'Recall': recall,
                                'Threshold': np.r_[pr_thresholds, np.nan]}),
            'roc': pd.DataFrame({'FPR': fpr, 'TPR': tpr,
                                 'Threshold': roc_thresholds})
        }

    @staticmethod
    def benchmark_inference(pipeline, X, artifact_path=None, repeats=3,
                            single_samples=30, score_fn=None):
        """Measure warm batch/single inference; optionally use a custom scoring function.

        score_fn, when supplied, accepts (pipeline, frame).
        """
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError('Expected a non-empty DataFrame for benchmarking.')
        if repeats < 1 or single_samples < 1:
            raise ValueError('Benchmark counts must be positive.')
        def score(frame):
            if score_fn is None:
                return pipeline.predict_proba(frame)
            return score_fn(pipeline, frame)

        # Warm up once; includes preprocessing, not API/SHAP overhead.
        score(X.iloc[:1])
        batch_times = []
        for _ in range(repeats):
            start = perf_counter()
            score(X)
            batch_times.append(perf_counter() - start)

        sample = X.sample(n=min(single_samples, len(X)), random_state=42)
        single_times = []
        for i in range(len(sample)):
            start = perf_counter()
            score(sample.iloc[i:i + 1])
            single_times.append((perf_counter() - start) * 1000)

        batch_seconds = float(np.median(batch_times))
        return {
            'Batch_seconds': batch_seconds,
            'Batch_rows': len(X),
            'Rows_per_second': len(X) / batch_seconds if batch_seconds > 0 else None,
            'Inference_p50_ms': float(np.median(single_times)),
            'Inference_p95_ms': float(np.percentile(single_times, 95)),
            'Model_size_MB': (Path(artifact_path).stat().st_size / 1_000_000
                              if artifact_path is not None else None)
        }
