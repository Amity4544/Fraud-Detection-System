"""Read-only priority policy and reference-range checks for the dashboard."""
import csv
import json
import math
from pathlib import Path

from src.config import ARTIFACTS_DIR, EXPERIMENTS_DIR, RISK_PATH
ALLOWED = ('Not flagged', 'Standard', 'Elevated', 'High', 'Critical')


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_priority(path, predictor):
    """Require matching frozen model, contiguous bands and unchanged binary policy."""
    with Path(path).open(encoding='utf-8') as handle:
        data = json.load(handle)
    expected = {'Schema_Version': 1, 'Status': 'supported_on_development',
                'Candidate': predictor.candidate, 'Calibration_Run': predictor.calibration_run,
                'Artifact_SHA256': predictor.artifact_sha256,
                'Calibration_Method': predictor.calibration_method,
                'Decision_Threshold': predictor.threshold, 'Probability_Units': 'fraction'}
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError('Priority configuration does not match the frozen model.')
    bands = data['Bands']
    if not isinstance(bands, list) or not 3 <= len(bands) <= 5:
        raise ValueError('Invalid priority band count.')
    names = [band['Band'] for band in bands]
    if names[0] != ALLOWED[0] or names[1] != 'Standard' or names != [n for n in ALLOWED if n in names]:
        raise ValueError('Invalid priority order.')
    previous = 0.0
    for i, band in enumerate(bands):
        lo, hi = band['Lower'], band['Upper']
        if not finite(lo) or not finite(hi) or lo != previous or not 0 <= lo < hi <= 1:
            raise ValueError('Invalid priority boundaries.')
        if band['Upper_Inclusive'] is not (i == len(bands)-1):
            raise ValueError('Invalid priority inclusivity.')
        if band['Decision'] != ('not_flagged' if i == 0 else 'flag_for_review'):
            raise ValueError('Priority policy changes the binary decision.')
        previous = hi
    if previous != 1 or bands[0]['Upper'] != predictor.threshold:
        raise ValueError('Priority policy changes the frozen threshold.')
    return data


def priority_for(prediction, policy):
    if not prediction['is_fraud']:
        return 'Not flagged'
    if policy is None:
        return None
    p = prediction['fraud_probability']
    for band in policy['Bands'][1:]:
        if band['Lower'] <= p and (p < band['Upper'] or band['Upper_Inclusive'] and p == band['Upper']):
            return band['Band']
    raise ValueError('Prediction is inconsistent with the priority policy.')


def load_risk_report(path, policy):
    """Read the comparison report beside the verified policy; no data or inference."""
    folder = Path(path).parent
    summary = json.loads((folder / 'risk_summary.json').read_text(encoding='utf-8'))
    for key in ('Status','Candidate','Calibration_Run','Artifact_SHA256','Calibration_Method','Decision_Threshold'):
        if summary[key] != policy[key]:
            raise ValueError('Mismatched risk report.')
    if not all(summary['Checks']['data_driven'][p]['Passed'] is True for p in ('design','comparison')):
        raise ValueError('Unverified report.')
    if summary['Learned_Cuts'] != [b['Lower'] for b in policy['Bands'][2:]]:
        raise ValueError('Mismatched risk report boundaries.')
    with (folder / 'comparison_distribution.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if r['Scheme'] == 'data_driven']
    if len(rows) != len(policy['Bands']):
        raise ValueError('Incomplete comparison report.')
    report = []
    for row, band in zip(rows, policy['Bands']):
        if row['Band'] != band['Band'] or float(row['Lower']) != band['Lower'] or float(row['Upper']) != band['Upper']:
            raise ValueError('Mismatched comparison band.')
        n, f = int(row['Transactions']), int(row['Frauds'])
        rate = float(row['Observed_Fraud_Rate'])
        mean, low, high = (float(row[k]) for k in ('Mean_Probability','Wilson_95_Lower','Wilson_95_Upper'))
        if not 0 <= f <= n or n == 0 or not math.isclose(rate, f/n, abs_tol=1e-12) or not 0 <= low <= rate <= high <= 1 or not 0 <= mean <= 1:
            raise ValueError('Invalid risk statistics.')
        report.append({'band': band['Band'], 'transactions': n, 'frauds': f,
                       'rate': rate, 'mean': mean, 'lower_ci': low, 'upper_ci': high})
    part = summary['Partitions']['comparison']
    if sum(r['transactions'] for r in report) != part['rows'] or sum(r['frauds'] for r in report) != part['fraud']:
        raise ValueError('Risk report totals do not match.')
    return {'rows': report, 'partition': {k: part[k] for k in ('rows','fraud','start','end')},
            'limitation': summary['Limitation']}


def input_warnings(row, catalog):
    """Descriptive training coverage only; never claim formal OOD detection."""
    if not catalog:
        return []
    warnings = []
    for key, label in (('merchant','Merchant'), ('category','Category'), ('gender','Gender'), ('job','Occupation')):
        if str(row[key]).strip() not in catalog['categories'][key]:
            warnings.append(f'{label} was not present in the training reference catalog.')
    for key, label in (('amt','Amount'), ('city_pop','City population')):
        bounds = catalog.get('training_ranges', {}).get(key)
        if bounds and not bounds[0] <= float(row[key]) <= bounds[1]:
            warnings.append(f'{label} is outside the observed training range ({bounds[0]:,.2f}–{bounds[1]:,.2f}).')
    return warnings


def load_global_importance(predictor, directory=None):
    """Read the frozen deployment report, or matching experimental reports for other runs."""
    if directory is None and predictor.deployed:
        paths = [ARTIFACTS_DIR / 'explainability' / 'global_summary.json']
    else:
        if directory is not None:
            paths = sorted(Path(directory).glob('*/global_summary.json'), reverse=True)
        else:
            paths = sorted((EXPERIMENTS_DIR / 'explainability' / 'runs').glob('*/results/global_summary.json'), reverse=True)
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            model = data['model']
            if (model['artifact_sha256'] != predictor.artifact_sha256 or
                    model['candidate'] != predictor.candidate or
                    model['features'] != list(predictor.features) or
                    data['sample_source'] != 'original_training_split' or
                    data['units'] != 'raw_model_log_odds' or
                    data['method'] != 'catboost_native_shap'):
                continue
            rows = data['feature_importance']
            if (len(rows) != len(predictor.features) or set(r['feature'] for r in rows) != set(predictor.features)
                    or any(not finite(r['mean_abs_shap']) or r['mean_abs_shap'] < 0 for r in rows)
                    or type(data['sample_size']) is not int or data['sample_size'] < 1):
                continue
            return {'sample_size': data['sample_size'], 'features': [
                {'feature': r['feature'], 'importance': r['mean_abs_shap']} for r in rows]}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            continue
    return None
