"""Offline migration checks using small synthetic files; no model deserialization."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts.prepare_artifacts import copy_plan, digest
from src.config import experiment_path
from scripts.stage_experiments import FEATURE_REPORTS, NOTEBOOK, stage, migration_plan


class ExperimentMigrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        paths = list(copy_plan().values())
        paths += [Path('results') / n for n in FEATURE_REPORTS]
        paths += [Path('notebooks') / NOTEBOOK]
        paths += [Path('models/baseline/run/classifier.joblib'),
                  Path('results/tuning/optuna_v1/optuna_studies.db')]
        for relative in paths:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(str(relative).encode())

    def test_windows_and_canonical_paths(self):
        old = r'models\calibrated\run\final_model.joblib'
        new = 'experiments/calibration/runs/run/models/final_model.joblib'
        self.assertEqual(experiment_path(old, self.root), self.root / new)
        self.assertEqual(experiment_path(new, self.root), self.root / new)

    def test_invalid_paths(self):
        for path in ('../outside', '/absolute', r'C:\outside', 'models/baseline',
                     'models/baseline/../file', 'results//testing'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                experiment_path(path, self.root)

    def test_copy_and_verify_idempotent(self):
        plan = migration_plan(self.root)
        n, size = stage(self.root)
        self.assertEqual(n, len(plan))
        self.assertGreater(size, 0)
        for src, dest in plan.items():
            self.assertEqual(digest(src), digest(dest))
        self.assertEqual(stage(self.root), (n, 0))
        self.assertEqual(stage(self.root, verify_only=True), (n, 0))

    def test_verify_does_not_copy(self):
        with self.assertRaises(FileNotFoundError):
            stage(self.root, verify_only=True)
        self.assertFalse((self.root/'experiments').exists())

    def test_conflict_never_overwritten(self):
        plan = migration_plan(self.root)
        destination = next(iter(plan.values()))
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b'conflict')
        with self.assertRaises(ValueError):
            stage(self.root)
        self.assertEqual(destination.read_bytes(), b'conflict')
        self.assertEqual(sum(p.exists() for p in plan.values()), 1)

    def test_unrecognized_file_blocks_migration(self):
        (self.root/'results/unknown.csv').write_bytes(b'unknown')
        with self.assertRaises(ValueError):
            stage(self.root)
        self.assertFalse((self.root/'experiments').exists())

    def test_missing_required_report(self):
        (self.root/'results'/FEATURE_REPORTS[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            stage(self.root)
        self.assertFalse((self.root/'experiments').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
