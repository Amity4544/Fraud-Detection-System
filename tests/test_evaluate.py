"""Quick, deterministic checks for src/evaluate.py. No MySQL needed."""

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import Evaluator


def main():
    evaluator = Evaluator()
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.6, 0.8, 0.95, 0.7, 0.4, 0.3])
    amounts = np.array([10, 20, 30, 40, 100, 200, 300, 400])

    default = evaluator.evaluate(y_true, y_prob, amounts=amounts, fp_cost=10)
    assert [default[k] for k in ('TN', 'FP', 'FN', 'TP')] == [2, 2, 2, 2]
    assert np.isclose(default['Recall'], 0.5)
    assert np.isclose(default['Precision'], 0.5)
    assert np.isclose(default['F2'], 0.5)
    assert np.isclose(default['Monetary_Recall'], 0.3)
    assert default['Estimated_Cost'] == 720

    optimized = evaluator.optimize_threshold(
        y_true, y_prob, min_recall=0.98, objective='cost',
        amounts=amounts, fp_cost=10
    )
    assert optimized['Recall'] == 1.0 and optimized['FN'] == 0
    assert np.isclose(optimized['Threshold'], 0.3)
    assert optimized['Estimated_Cost'] == 20
    assert optimized['AP'] == default['AP']

    precision = evaluator.optimize_threshold(y_true, y_prob, min_recall=0.98)
    assert precision['Threshold'] == optimized['Threshold']

    # Validate correct handling of tied scores.
    tied = evaluator.optimize_threshold([0, 1, 0, 1], [.9, .9, .1, .1],
                                         min_recall=.5)
    assert tied['Threshold'] == .1 and tied['Recall'] == 1.0

    # No feasible threshold under a strict alert budget.
    try:
        evaluator.optimize_threshold(y_true, y_prob, min_recall=.98,
                                     max_alert_rate=.1)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected infeasible threshold error.')

    for bad_y, bad_p in [([0, 0], [.1, .2]), ([0, 1], [.1, np.nan]),
                         ([0, 2], [.1, .2]), ([0, 1], [.1, 1.1]),
                         ([0, 1], [.1])]:
        try:
            evaluator.evaluate(bad_y, bad_p)
        except ValueError:
            pass
        else:
            raise AssertionError('Expected input validation error.')

    # Curve generation and inference benchmarking.
    curves = evaluator.get_curves(y_true, y_prob)
    assert set(curves) == {'pr', 'roc'}
    X = pd.DataFrame({'amount': amounts})
    pipeline = Pipeline([('scale', StandardScaler()),
                         ('model', LogisticRegression())]).fit(X, y_true)
    benchmark = evaluator.benchmark_inference(pipeline, X, repeats=2)
    assert benchmark['Inference_p95_ms'] >= benchmark['Inference_p50_ms'] >= 0

    print(pd.DataFrame([{'Policy': 'Default', **default},
                        {'Policy': 'Optimized', **optimized}])[
        ['Policy', 'Threshold', 'Precision', 'Recall', 'FN', 'FP',
         'Monetary_Recall', 'Estimated_Cost']].to_string(index=False))
    print('\nAll evaluation tests passed.')


class EvaluationTests(unittest.TestCase):
    def test_evaluation_checks(self):
        main()


if __name__ == '__main__':
    unittest.main(verbosity=2)