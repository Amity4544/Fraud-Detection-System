"""Reusable calibration, prediction and artifact helpers.

No database access, training orchestration or experiment execution on import.
"""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss


def save_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def save_csv(path, rows):
    temp = path.with_suffix(path.suffix + '.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)

def save_artifact(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    joblib.dump(obj, temp, compress=3)
    temp.replace(path)

def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _legacy_hash(stream)

def _legacy_hash(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def logit_feature(scores):
    p = np.clip(np.asarray(scores, dtype=float), 1e-12, 1 - 1e-12)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)

def fit_calibrator(method, scores, y):
    """Fit only the score-to-probability mapping, not the classifier."""
    if method == 'raw':
        return None
    if method == 'sigmoid':
        return LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000).fit(logit_feature(scores), y)
    if method == 'isotonic':
        return IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(scores, y)
    raise ValueError(f'Unknown calibration method: {method}')

def calibrated_scores(method, calibrator, scores):
    p = np.asarray(scores, dtype=float)
    if method == 'raw':
        result = p
    elif method == 'sigmoid':
        result = calibrator.predict_proba(logit_feature(p))[:, 1]
    elif method == 'isotonic':
        result = calibrator.predict(p)
    else:
        raise ValueError(f'Unknown calibration method: {method}')
    if result.shape != p.shape or not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError('Invalid calibrated scores.')
    return result

def probability_metrics(y, p):
    return {'Log_Loss': float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
            'Brier_Score': float(brier_score_loss(y, p)),
            'AP': float(average_precision_score(y, p))}

def meets_constraints(metrics, min_recall, max_alert_rate):
    return bool(metrics['Recall'] >= min_recall and metrics['Alert_Rate'] <= max_alert_rate)

def raw_probabilities(pipeline, X):
    """Use the two fitted steps explicitly, avoiding CatBoost sklearn tag checks."""
    if list(pipeline.named_steps) != ['preprocessing', 'model']:
        raise ValueError('Unexpected saved pipeline architecture.')
    transformer = pipeline.named_steps['preprocessing']
    model = pipeline.named_steps['model']
    if list(model.classes_) != [0, 1] or list(transformer.feature_names_in_) != list(X.columns):
        raise ValueError('Pipeline class order or feature schema mismatch.')
    return np.asarray(model.predict_proba(transformer.transform(X))[:, 1], dtype=float)

def predict_bundle(bundle, X):
    """Shared inference contract for the next test/API stages; X is engineered."""
    raw = raw_probabilities(bundle['pipeline'], X[bundle['features']])
    p = calibrated_scores(bundle['calibration_method'], bundle['calibrator'], raw)
    return p, (p >= bundle['threshold']).astype('int8')
