"""Copy the frozen deployment files; never modify completed experimental runs.

Run once from the project root: python -m scripts.prepare_artifacts
An existing artifacts directory is verified, never overwritten.
"""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from src.config import (ROOT, DEFAULT_CALIBRATION_RUN, DEFAULT_TEST_RUN,
                        DEFAULT_RISK_RUN, DEFAULT_EXPLANATION_RUN, experiment_path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def copy_plan():
    model = Path('models/calibrated') / DEFAULT_CALIBRATION_RUN
    calibration = Path('results/calibration') / DEFAULT_CALIBRATION_RUN
    evaluation = Path('results/testing') / DEFAULT_TEST_RUN
    risk = Path('results/risk_analysis') / DEFAULT_RISK_RUN
    explanations = Path('results/explanations') / DEFAULT_EXPLANATION_RUN
    files = {'final_model.joblib': model / 'final_model.joblib',
             'selection_summary.json': calibration / 'selection_summary.json'}
    for name in ('final_test_metrics.json', 'test_summary.json', 'frozen_test_plan.json',
                 'test_pr_curves.png', 'test_roc_curves.png', 'final_reliability.png'):
        files[f'evaluation/{name}'] = evaluation / name
    for name in ('priority_config.json', 'risk_summary.json', 'comparison_distribution.csv'):
        files[f'risk/{name}'] = risk / name
    files['explainability/global_summary.json'] = explanations / 'global_summary.json'
    return files


def verify_frozen(folder):
    manifest = read_json(folder / 'selection_summary.json')
    plan = read_json(folder / 'evaluation/frozen_test_plan.json')
    model_hash = digest(folder / 'final_model.joblib')
    expected = (Path('models/calibrated') / DEFAULT_CALIBRATION_RUN / 'final_model.joblib')
    if (Path(manifest['Artifact'].replace('\\', '/')) != expected or
            manifest['Status'] != 'eligible_on_development' or
            model_hash != manifest['Artifact_SHA256'] or
            model_hash != plan['Frozen_Final_SHA256'] or
            plan['Calibration_Run'] != DEFAULT_CALIBRATION_RUN or
            digest(folder / 'selection_summary.json') != plan['Selection_Manifest_SHA256']):
        raise ValueError('Model, selection manifest or frozen test plan does not match.')
    return model_hash


def prepare(root=ROOT):
    root = Path(root).resolve()
    target = root / 'artifacts'
    files = copy_plan()
    if target.exists():
        # Idempotent when the original experiment files are still available.
        if not target.is_dir():
            raise ValueError('artifacts exists and is not a directory.')
        for relative, source in files.items():
            if not (target / relative).is_file() or digest(target / relative) != digest(experiment_path(source, root)):
                raise ValueError(f'Existing artifact differs or is missing: {relative}. No files overwritten.')
        return verify_frozen(target)
    missing = [str(source) for source in files.values() if not experiment_path(source, root).is_file()]
    if missing:
        raise FileNotFoundError('Missing required original files:\n' + '\n'.join(missing))
    with TemporaryDirectory(prefix='.artifact-stage-', dir=root) as temporary:
        staged = Path(temporary) / 'artifacts'
        for relative, source in files.items():
            output = staged / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(experiment_path(source, root), output)
            if digest(output) != digest(experiment_path(source, root)):
                raise ValueError(f'Copy verification failed: {relative}')
        model_hash = verify_frozen(staged)
        if target.exists():
            raise FileExistsError('artifacts appeared during preparation; no files overwritten.')
        staged.rename(target)
    return model_hash


if __name__ == '__main__':
    try:
        model_hash = prepare()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f'Artifact preparation failed: {exc}')
    print(f'Verified {len(copy_plan())} deployment files in artifacts/.')
    print(f'Frozen model SHA-256: {model_hash}')
    print('Original experimental files preserved.')
