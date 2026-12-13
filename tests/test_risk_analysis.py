"""Deterministic tests; no database or trained model required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.risk_analysis.risk_analysis import (assign_bands, assess, binary_summary, discover_cuts,
                           distribution, plot_report, run_analysis, wilson)


class RiskAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.threshold = 0.007354529470419046
        # Exact repeated scores exercise tie handling and reproducible selection.
        self.p = np.repeat([0.001, 0.025, 0.2, 0.6, 0.9], [1000, 200, 200, 200, 200])
        self.y = np.concatenate([np.r_[np.ones(f), np.zeros(n-f)]
                                 for n, f in zip([1000, 200, 200, 200, 200], [2, 20, 60, 120, 180])])
        self.a = np.arange(1, len(self.p)+1, dtype=float)

    def test_boundaries(self):
        t = self.threshold
        self.assertEqual(assign_bands([0, np.nextafter(t, 0), t, 0.1, 0.5, 0.8, 1],
                                      t, (0.1, 0.5, 0.8)).tolist(), [0, 0, 1, 2, 3, 4, 4])

    def test_distribution_reconciles(self):
        rows = distribution(self.p, self.y, self.a, self.threshold, (0.1, 0.5, 0.8))
        self.assertEqual(sum(r['Transactions'] for r in rows), len(self.p))
        self.assertEqual(sum(r['Frauds'] for r in rows), self.y.sum())
        self.assertAlmostEqual(sum(r['Fraud_Amount'] for r in rows), self.a[self.y == 1].sum())
        self.assertAlmostEqual(sum(r['Transaction_Share'] for r in rows), 1)
        self.assertAlmostEqual(sum(r['Fraud_Count_Share'] for r in rows), 1)
        self.assertAlmostEqual(sum(r['Fraud_Amount_Share'] for r in rows), 1)
        binary = binary_summary(self.p, self.y, self.a, self.threshold)
        self.assertAlmostEqual(rows[1]['Cumulative_Fraud_Recall'], binary['Recall'])
        self.assertAlmostEqual(rows[1]['Cumulative_Monetary_Recall'], binary['Monetary_Recall'])
        self.assertEqual(rows[1]['Cumulative_Alerts'], binary['Alerts'])
        self.assertEqual(rows[-1]['Observed_Fraud_Rate'], 0.9)

    def test_empty_band_and_invalid_input(self):
        rows = distribution([0, 1], [0, 1], [10, 20], self.threshold, (0.1, 0.5, 0.8))
        self.assertIsNone(rows[1]['Observed_Fraud_Rate'])
        self.assertIsNone(rows[1]['Wilson_95_Upper'])
        self.assertFalse(assess(rows, 1, 1, .02)['Passed'])
        for bad in ([0, np.nan], [0, 1.01], [-1, 1]):
            with self.assertRaises(ValueError):
                distribution(bad, [0, 1], [1, 1], self.threshold, ())
        with self.assertRaises(ValueError):
            distribution([0, 1], [0, 2], [1, 1], self.threshold, ())
        with self.assertRaises(ValueError):
            distribution([0, 1], [0, 1], [-1, 1], self.threshold, ())

    def test_wilson(self):
        self.assertEqual(wilson(0, 0), (None, None))
        lo, hi = wilson(50, 100)
        self.assertAlmostEqual(lo, .4038315, places=6)
        self.assertAlmostEqual(hi, .5961685, places=6)
        self.assertAlmostEqual(wilson(0, 100)[0], 0)
        self.assertAlmostEqual(wilson(100, 100)[1], 1)

    def test_discovery_and_insufficient_support(self):
        cuts, search = discover_cuts(self.p, self.y, self.threshold)
        self.assertEqual(len(cuts), 3)
        self.assertEqual(search['Flagged_Tiers'], 4)
        rows = distribution(self.p, self.y, self.a, self.threshold, cuts)
        self.assertTrue(assess(rows, 100, 10, .02)['Passed'])
        cuts, search = discover_cuts(self.p, self.y, self.threshold, min_count=300)
        self.assertEqual(len(cuts), 1)
        self.assertEqual(search['Flagged_Tiers'], 2)
        cuts, _ = discover_cuts(self.p, self.y, self.threshold, min_count=1000)
        self.assertIsNone(cuts)

    def test_later_labels_cannot_change_boundaries(self):
        n = len(self.p)
        blocks = {'calibration': slice(0, n), 'threshold': slice(n, 2*n), 'comparison': slice(2*n, 3*n)}
        p, y, a = np.tile(self.p, 3), np.tile(self.y, 3), np.tile(self.a, 3)
        tables, checks, cuts, _, passed = run_analysis(p, y, a, blocks, self.threshold, 100, 10, .02)
        self.assertTrue(passed)
        y[2*n:] = 1-y[2*n:]
        _, _, changed_cuts, _, changed_passed = run_analysis(p, y, a, blocks, self.threshold, 100, 10, .02)
        self.assertEqual(cuts, changed_cuts)
        self.assertFalse(changed_passed)
        with TemporaryDirectory() as tmp:
            plot_report(tables[('data_driven', 'comparison')], Path(tmp))
            self.assertTrue((Path(tmp)/'observed_fraud_rates.png').is_file())
            self.assertTrue((Path(tmp)/'priority_workload.png').is_file())


if __name__ == '__main__':
    unittest.main(verbosity=2)
