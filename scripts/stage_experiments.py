"""Copy and verify historical experiment files without changing their contents.

Stop Flask and all training processes first. Run from the project root:
    python -m scripts.stage_experiments
    python -m scripts.stage_experiments --verify
Old directories remain until local verification and archival are complete.
"""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import ROOT, EXPERIMENT_LAYOUT, experiment_path
from scripts.prepare_artifacts import copy_plan, digest

FEATURE_REPORTS = ('curated_14_comparison.csv', 'feature_importance.csv',
                   'feature_selection_comparison.csv', 'selected_features.json')
NOTEBOOK = 'EDA_Fraud_Detection.ipynb'


def migration_plan(root):
    """Enumerate every original file; fail on unrecognized paths rather than omit them."""
    root = Path(root).resolve()
    plan = {}
    for folder in ('models', 'results', 'notebooks'):
        source_dir = root / folder
        if not source_dir.is_dir():
            raise FileNotFoundError(f'Missing original directory: {source_dir}')
        for source in sorted(source_dir.rglob('*')):
            if source.is_symlink():
                raise ValueError(f'Symlinks are not supported: {source}')
            if not source.is_file():
                continue
            relative = source.relative_to(root)
            parts = relative.parts
            if tuple(parts[:2]) in EXPERIMENT_LAYOUT and len(parts) >= 4:
                destination = experiment_path(relative, root)
            elif folder == 'results' and len(parts) == 2 and parts[1] in FEATURE_REPORTS:
                destination = root / 'experiments/feature_selection/results' / parts[1]
            elif relative == Path('notebooks') / NOTEBOOK:
                destination = root / 'experiments/exploratory_analysis' / NOTEBOOK
            else:
                raise ValueError(f'Unrecognized historical file: {relative}')
            if destination in plan.values():
                raise ValueError(f'Duplicate destination: {destination}')
            plan[source] = destination
    required = [root / p for p in copy_plan().values()]
    required += [root / 'results' / name for name in FEATURE_REPORTS]
    required += [root / 'notebooks' / NOTEBOOK]
    missing = [str(p.relative_to(root)) for p in required if p not in plan]
    if missing:
        raise FileNotFoundError('Missing expected files: ' + ', '.join(missing))
    return plan


def stage(root=ROOT, verify_only=False):
    root = Path(root).resolve()
    plan = migration_plan(root)
    hashes = {src: digest(src) for src in plan}
    # Preflight every existing destination before creating anything.
    for src, dest in plan.items():
        if dest.exists() and (not dest.is_file() or digest(dest) != hashes[src]):
            raise ValueError(f'Destination differs; nothing overwritten: {dest}')
        if verify_only and not dest.is_file():
            raise FileNotFoundError(f'Missing migrated file: {dest}')
    pending = [(src, dest) for src, dest in plan.items() if not dest.exists()]
    needed = sum(src.stat().st_size for src, _ in pending)
    if needed > shutil.disk_usage(root).free:
        raise OSError(f'Insufficient free disk space; need {needed / 2**20:.1f} MiB.')
    for src, dest in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Stage one file at a time, then publish only a verified copy.
        with TemporaryDirectory(prefix='.experiment-stage-', dir=dest.parent) as tmp:
            temp = Path(tmp) / dest.name
            shutil.copy2(src, temp)
            if digest(temp) != hashes[src]:
                raise ValueError(f'Copy hash mismatch: {src}')
            if dest.exists():
                raise FileExistsError(f'Destination appeared during copy: {dest}')
            temp.rename(dest)
    for src, dest in plan.items():
        if digest(src) != hashes[src] or digest(dest) != hashes[src]:
            raise ValueError(f'Historical file changed during migration: {src}')
    return len(plan), needed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Verify only; copy nothing.')
    args = parser.parse_args()
    try:
        count, copied = stage(verify_only=args.verify)
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Experiment migration failed: {exc}')
    print(f'Verified {count} historical files; copied {copied / 2**20:.2f} MiB.')
    print('Original experiment files preserved. No retraining performed.')
