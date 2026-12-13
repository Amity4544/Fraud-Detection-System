"""Shared paths and frozen run identifiers. The default application uses the frozen deployment copy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'models'
RESULTS_DIR = ROOT / 'results'
CONFIGS_DIR = ROOT / 'configs'
FEATURE_SETS_PATH = CONFIGS_DIR / 'feature_sets.json'
DATA_DIR = ROOT / 'data'
ARTIFACTS_DIR = ROOT / 'artifacts'
DEFAULT_CALIBRATION_RUN = '20261209_233306_460520'
DEFAULT_TEST_RUN = '20261209_234658_537735'
DEFAULT_RISK_RUN = '20261210_172319_097572'
CATALOG_PATH = DATA_DIR / 'reference_catalog.json'
DEFAULT_EXPLANATION_RUN = '20261210_001349_170734'
RISK_PATH = ARTIFACTS_DIR / 'risk' / 'priority_config.json'

EXPERIMENTS_DIR = ROOT / 'experiments'

# Historical reports are immutable. Translate their relative paths at read time.
EXPERIMENT_LAYOUT = {
    ('models', 'baseline'): ('baseline_training', 'models'),
    ('results', 'baseline'): ('baseline_training', 'results'),
    ('models', 'tuned'): ('hyperparameter_tuning', 'models'),
    ('results', 'tuning'): ('hyperparameter_tuning', 'results'),
    ('models', 'calibrated'): ('calibration', 'models'),
    ('results', 'calibration'): ('calibration', 'results'),
    ('results', 'testing'): ('model_evaluation', 'results'),
    ('results', 'risk_analysis'): ('risk_analysis', 'results'),
    ('results', 'explanations'): ('explainability', 'results'),
}


def experiment_path(relative, root=ROOT):
    """Map a trusted project-relative historical path, or accept a new path.

    Reject absolute paths, drive names, traversal and symlink escapes.
    """
    text = str(relative).replace('\\', '/')
    parts = text.split('/')
    if not parts or any(not p or p in ('.', '..') or ':' in p for p in parts):
        raise ValueError(f'Invalid project-relative path: {relative}')
    root = Path(root).resolve()
    layout = EXPERIMENT_LAYOUT.get(tuple(parts[:2]))
    if layout:
        if len(parts) < 3:
            raise ValueError('A run name is required.')
        stage, kind = layout
        parts = ['experiments', stage, 'runs', parts[2], kind, *parts[3:]]
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes project: {relative}')
    return path
