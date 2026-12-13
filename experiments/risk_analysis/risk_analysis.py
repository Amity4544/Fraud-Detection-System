"""Develop review-priority bands from frozen validation predictions.

Run from the project root: python -m experiments.risk_analysis.risk_analysis
No model fitting, calibration fitting, threshold changes or test-table reads.
Probability boundaries are fractions in [0, 1], not percentages.
"""
import argparse
import logging
from datetime import datetime
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
from src.config import ROOT, DEFAULT_CALIBRATION_RUN, experiment_path
DEFAULT_RUN = DEFAULT_CALIBRATION_RUN
PROPOSED = (0.10, 0.50, 0.80)
LIMITATION = (
    'Both design and comparison periods were previously used in model development. '
    'Results are exploratory, not independent prospective validation. '
    'Priority bands do not change the binary decision or prove fraud.'
)


def validate_arrays(scores, labels, amounts=None):
    """Reject invalid observations rather than silently dropping them."""
    p, y = np.asarray(scores, dtype=float), np.asarray(labels)
    if (p.ndim != 1 or y.shape != p.shape or not len(p)
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not np.isin(y, [0, 1]).all()):
        raise ValueError('Expected nonempty aligned probabilities and binary labels.')
    a = None if amounts is None else np.asarray(amounts, dtype=float)
    if a is not None and (a.shape != p.shape or not np.isfinite(a).all() or (a < 0).any()):
        raise ValueError('Invalid transaction amounts.')
    return p, y.astype(np.int64), a


def band_labels(cuts):
    names = {0: ['Review'], 1: ['Standard', 'High'],
             2: ['Standard', 'High', 'Critical'],
             3: ['Standard', 'Elevated', 'High', 'Critical']}
    return ['Not flagged', *names[len(cuts)]]


def assign_bands(scores, threshold, cuts):
    """Lower bounds inclusive, upper bounds exclusive except final 1.0."""
    edges = np.asarray([threshold, *cuts], dtype=float)
    p = np.asarray(scores, dtype=float)
    if (not np.isfinite(edges).all() or not 0 < edges[0] < 1
            or edges[-1] >= 1 or (np.diff(edges) <= 0).any()
            or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()):
        raise ValueError('Invalid probabilities or priority boundaries.')
    return np.searchsorted(edges, p, side='right')


def ratio(a, b):
    return float(a / b) if b else None


def wilson(successes, total):
    """Descriptive 95% binomial interval; not adjusted for time/customer clustering."""
    if not total:
        return None, None
    z = 1.959963984540054
    p = successes / total
    denom = 1 + z*z/total
    center = (p + z*z/(2*total))/denom
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total))/denom
    return float(max(0, center-half)), float(min(1, center+half))


def distribution(scores, labels, amounts, threshold, cuts):
    """Complete risk, calibration, workload and monetary statistics by band."""
    p, y, a = validate_arrays(scores, labels, amounts)
    ids = assign_bands(p, threshold, cuts)
    names = band_labels(cuts)
    bounds = [0.0, threshold, *cuts, 1.0]
    n, frauds = len(p), int(y.sum())
    total_fraud_amount = float(a[y == 1].sum())
    total_amount = float(a.sum())
    flagged = int((ids > 0).sum())
    rows = []
    for i, name in enumerate(names):
        m = ids == i
        count, f = int(m.sum()), int(y[m].sum())
        value = float(a[m].sum())
        fraud_value = float(a[m & (y == 1)].sum())
        observed = ratio(f, count)
        predicted = float(p[m].mean()) if count else None
        lo, hi = wilson(f, count)
        rows.append(dict(Band=name, Lower=float(bounds[i]), Upper=float(bounds[i+1]),
                         Upper_Inclusive=i == len(names)-1,
                         Decision='not_flagged' if i == 0 else 'flag_for_review',
                         Transactions=count, Transaction_Share=ratio(count, n),
                         Alert_Share=ratio(count, flagged) if i else None,
                         Frauds=f, Legitimate=count-f, Observed_Fraud_Rate=observed,
                         Wilson_95_Lower=lo, Wilson_95_Upper=hi,
                         Mean_Probability=predicted, Expected_Frauds=float(p[m].sum()),
                         Calibration_Gap=observed-predicted if count else None,
                         Fraud_Count_Share=ratio(f, frauds), Total_Amount=value,
                         Transaction_Amount_Share=ratio(value, total_amount),
                         Fraud_Amount=fraud_value,
                         Fraud_Amount_Share=ratio(fraud_value, total_fraud_amount),
                         Fraud_Value_Rate=ratio(fraud_value, value)))
    # Cumulative capture if investigators prioritize the highest band first.
    count, f, value = 0, 0, 0.0
    for row in reversed(rows[1:]):
        count += row['Transactions']; f += row['Frauds']; value += row['Fraud_Amount']
        row.update(Cumulative_Alerts=count, Cumulative_Alert_Rate=ratio(count, n),
                   Cumulative_Fraud_Recall=ratio(f, frauds),
                   Cumulative_Monetary_Recall=ratio(value, total_fraud_amount))
    rows[0].update(Cumulative_Alerts=None, Cumulative_Alert_Rate=None,
                   Cumulative_Fraud_Recall=None, Cumulative_Monetary_Recall=None)
    assert sum(r['Transactions'] for r in rows) == n
    assert sum(r['Frauds'] for r in rows) == frauds
    return rows


def assess(rows, min_count, min_frauds, min_gap):
    """Check support and separation of observed fraud rates; do not tune here."""
    failures = []
    for row in rows[1:]:
        if row['Transactions'] < min_count or row['Frauds'] < min_frauds:
            failures.append(f"{row['Band']}: insufficient observations or frauds")
    for i, (lower, upper) in enumerate(zip(rows, rows[1:])):
        a, b = lower['Observed_Fraud_Rate'], upper['Observed_Fraud_Rate']
        # For the unflagged-to-flagged transition require only strict ordering.
        if a is None or b is None or b <= a or (i > 0 and b-a < min_gap - 1e-12):
            failures.append(f"{lower['Band']} -> {upper['Band']}: insufficient rate separation")
    return dict(Passed=not failures, Reasons=failures)


def discover_cuts(scores, labels, threshold, min_count=100, min_frauds=10,
                  min_gap=0.02):
    """Search early validation only, maximizing grouped Bernoulli log-likelihood.

    Candidate cuts: flagged-score quantiles plus proposed 10/50/80% cuts.
    Prefer four supported tiers; if impossible try three then two. Exact ties
    always stay in one band. No labels from the later comparison period enter.
    """
    p, y, _ = validate_arrays(scores, labels)
    assign_bands(p, threshold, ())
    flagged = p >= threshold
    if not flagged.any() or flagged.all():
        return None, {'Reason': 'Need flagged and unflagged observations.'}
    baseline_rate = float(y[~flagged].mean())
    order = np.argsort(p[flagged], kind='stable')
    s, f = p[flagged][order], y[flagged][order]
    candidates = np.unique(np.r_[np.quantile(s, np.arange(0.05, 1, 0.05)), PROPOSED])
    candidates = candidates[(candidates > threshold) & (candidates < 1)]
    # Multiple candidate values can produce identical splits; keep one.
    indices = np.searchsorted(s, candidates, side='left')
    valid = (indices > 0) & (indices < len(s))
    candidates, indices = candidates[valid], indices[valid]
    _, unique_idx = np.unique(indices, return_index=True)
    candidates, indices = candidates[unique_idx], indices[unique_idx]
    prefix = np.r_[0, np.cumsum(f, dtype=np.int64)]
    checked = 0
    for k in (4, 3, 2):
        best = None
        for selection in combinations(range(len(candidates)), k-1):
            checked += 1
            positions = np.asarray([0, *indices[list(selection)], len(s)])
            n = np.diff(positions)
            fraud = np.diff(prefix[positions])
            if (n < min_count).any() or (fraud < min_frauds).any():
                continue
            rates = fraud/n
            if rates[0] <= baseline_rate or (np.diff(rates) <= 0).any() or (np.diff(rates) < min_gap-1e-12).any():
                continue
            # Jeffreys-smoothed bin rates avoid log(0), including pure bands.
            q = (fraud+0.5)/(n+1)
            loss = float(-np.sum(fraud*np.log(q)+(n-fraud)*np.log1p(-q)))
            cuts = tuple(float(candidates[j]) for j in selection)
            key = (loss, cuts)
            if best is None or key < best:
                best = key
        if best is not None:
            return best[1], dict(Flagged_Tiers=k, Design_Negative_Log_Likelihood=best[0],
                                 Candidate_Cuts=len(candidates), Combinations_Checked=checked)
    return None, dict(Reason='No supported monotone partition with at least two review tiers.',
                      Candidate_Cuts=len(candidates), Combinations_Checked=checked)


def load_validation_only(manifest):
    """Read just the original validation tail of train_table, never test_table."""
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import URL
    from src.data_loader import DataLoader
    from src.data_cleaning import DataCleaner
    from src.feature_engineering import FeatureEngineer
    from experiments.calibration.calibrate_models import validation_blocks, TIME_COL

    loader = DataLoader()
    expected = manifest['Partitions']
    engine = create_engine(URL.create(**loader.db_config), connect_args={'connect_timeout': 10})
    try:
        with engine.connect() as conn:
            # In MySQL's usual repeatable-read transaction the checks and read share a snapshot.
            total, dated = conn.execute(text('SELECT COUNT(*), COUNT(trans_date_trans_time) FROM train_table')).one()
            if total < 2 or total != dated:
                raise ValueError('Invalid training table timestamps.')
            cutoff = conn.execute(text('SELECT trans_date_trans_time FROM train_table '
                                       'ORDER BY trans_date_trans_time LIMIT 1 OFFSET :offset'),
                                  {'offset': int(total * 0.8)}).scalar_one()
            if pd.Timestamp(cutoff) != pd.Timestamp(expected['calibration']['start']):
                raise ValueError('Original validation cutoff differs from calibration manifest.')
            val = pd.read_sql_query(text(f'SELECT {loader.REQUIRED_COLUMNS} FROM train_table '
                                         'WHERE trans_date_trans_time >= :cutoff'),
                                    conn, params={'cutoff': cutoff})
    finally:
        engine.dispose()
    val = DataCleaner().clean_data(val).sort_values(TIME_COL, kind='stable').reset_index(drop=True)
    y = val['is_fraud'].to_numpy(dtype=int)
    blocks, info = validation_blocks(val[TIME_COL], y)
    for name, actual in info.items():
        for field in ('rows', 'fraud', 'start', 'end'):
            if actual[field] != expected[name][field]:
                raise ValueError(f'Validation {name}.{field} differs from saved calibration run.')
    return FeatureEngineer().engineer_features(val), blocks, info


def predict_validation(predictor, engineered, batch_size):
    """Score once, using the same saved model steps and calibration as inference."""
    from src.calibration import raw_probabilities, calibrated_scores
    scores = []
    X = engineered.loc[:, list(predictor.features)]
    for start in range(0, len(X), batch_size):
        raw = raw_probabilities(predictor.pipeline, X.iloc[start:start+batch_size])
        if not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
            raise ValueError('Invalid raw model scores.')
        scores.append(calibrated_scores(predictor.calibration_method, predictor.calibrator, raw))
    return np.concatenate(scores)


def binary_summary(p, y, a, threshold):
    flagged = p >= threshold
    return dict(Transactions=len(y), Frauds=int(y.sum()), Alerts=int(flagged.sum()),
                Recall=ratio(int(y[flagged].sum()), int(y.sum())),
                Precision=ratio(int(y[flagged].sum()), int(flagged.sum())),
                Alert_Rate=float(flagged.mean()),
                Monetary_Recall=ratio(float(a[flagged & (y == 1)].sum()), float(a[y == 1].sum())))


def plot_report(rows, path):
    """Observed fraud rates with intervals and review workload on later validation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [r['Band'] for r in rows]
    x = np.arange(len(rows))
    obs = np.array([np.nan if r['Observed_Fraud_Rate'] is None else r['Observed_Fraud_Rate'] for r in rows])
    low = np.array([np.nan if r['Wilson_95_Lower'] is None else r['Wilson_95_Lower'] for r in rows])
    high = np.array([np.nan if r['Wilson_95_Upper'] is None else r['Wilson_95_Upper'] for r in rows])
    pred = [np.nan if r['Mean_Probability'] is None else r['Mean_Probability'] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, obs*100, label='Observed fraud rate')
    valid = np.isfinite(obs)
    ax.errorbar(x[valid], obs[valid]*100,
                yerr=np.vstack([np.maximum(0, obs[valid]-low[valid]), np.maximum(0, high[valid]-obs[valid])])*100,
                fmt='none', color='black', capsize=4, label='95% Wilson interval')
    ax.scatter(x, np.array(pred)*100, marker='D', label='Mean predicted probability', zorder=4)
    ax.set(xticks=x, xticklabels=names, ylabel='Percent', ylim=(0, 105),
           title='Probability bands — later validation')
    ax.legend(); fig.tight_layout(); fig.savefig(path / 'observed_fraud_rates.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, [r['Legitimate'] for r in rows], label='Legitimate')
    ax.bar(x, [r['Frauds'] for r in rows], bottom=[r['Legitimate'] for r in rows], label='Fraud')
    ax.set(xticks=x, xticklabels=names, ylabel='Transactions (symmetric log scale)', yscale='symlog',
           title='Transaction volume by priority — later validation')
    ax.legend(); fig.tight_layout(); fig.savefig(path / 'priority_workload.png', dpi=150); plt.close(fig)


def run_analysis(p, y, a, blocks, threshold, min_count, min_frauds, min_gap):
    """Freeze learned boundaries on threshold block; later block only evaluates."""
    p, y, a = validate_arrays(p, y, a)
    design, later = blocks['threshold'], blocks['comparison']
    cuts, search = discover_cuts(p[design], y[design], threshold, min_count, min_frauds, min_gap)
    schemes = {'proposed': tuple(c for c in PROPOSED if c > threshold)}
    if cuts is not None:
        schemes['data_driven'] = cuts
    datasets = {'calibration': blocks['calibration'], 'design': design,
                'comparison': later, 'all_validation': slice(None)}
    tables, checks = {}, {}
    for scheme, boundaries in schemes.items():
        checks[scheme] = {}
        for name, block in datasets.items():
            rows = distribution(p[block], y[block], a[block], threshold, boundaries)
            tables[(scheme, name)] = rows
            if name in ('design', 'comparison'):
                checks[scheme][name] = assess(rows, min_count, min_frauds, min_gap)
    # Never choose the proposed scheme just because it looks better on later data.
    passed = cuts is not None and all(c['Passed'] for c in checks['data_driven'].values())
    return tables, checks, cuts, search, bool(passed)


def main():
    from src.predict import FraudPredictor
    from src.calibration import save_json, file_hash
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-run', default=DEFAULT_RUN)
    parser.add_argument('--batch-size', type=int, default=50000)
    parser.add_argument('--min-band-count', type=int, default=100)
    parser.add_argument('--min-band-frauds', type=int, default=10)
    parser.add_argument('--min-rate-gap', type=float, default=0.02,
                        help='Minimum observed fraud-rate gap between flagged bands (fraction).')
    args = parser.parse_args()
    if (args.batch_size < 1 or args.min_band_count < 1 or args.min_band_frauds < 1
            or not np.isfinite(args.min_rate_gap) or not 0 <= args.min_rate_gap < 1):
        parser.error('Invalid batch size or band support settings.')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    start = perf_counter()
    predictor = FraudPredictor(calibration_run=args.calibration_run, test_run=None)
    # Do not load test reports or test records for boundary development.
    data, blocks, info = load_validation_only(predictor.manifest)
    y, a = data['is_fraud'].to_numpy(dtype=int), data['amt'].to_numpy(dtype=float)
    p = predict_validation(predictor, data, args.batch_size)
    del data
    tables, checks, cuts, search, passed = run_analysis(
        p, y, a, blocks, predictor.threshold, args.min_band_count, args.min_band_frauds, args.min_rate_gap)
    # Verify the artifact again before exporting any proposed configuration.
    artifact = predictor.model_path
    if file_hash(artifact) != predictor.artifact_sha256:
        raise RuntimeError('Frozen artifact changed during analysis.')
    status = 'supported_on_development' if passed else 'insufficient_development_evidence'
    path = experiment_path('results/risk_analysis/' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    path.mkdir(parents=True, exist_ok=False)
    combined = []
    columns = ['Band', 'Lower', 'Upper', 'Transactions', 'Frauds', 'Observed_Fraud_Rate',
               'Mean_Probability', 'Fraud_Amount', 'Fraud_Count_Share']
    for (scheme, name), rows in tables.items():
        combined.extend(dict(Scheme=scheme, Partition=name, **row) for row in rows)
        if name in ('design', 'comparison'):
            print(f'\n{scheme.upper()} — {name.upper()} (probabilities shown as fractions)')
            print(pd.DataFrame(rows)[columns].to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    pd.DataFrame(combined).to_csv(path / 'risk_distribution.csv', index=False)
    pd.DataFrame([dict(Scheme=s, **r) for (s, n), rows in tables.items() if n == 'comparison' for r in rows]).to_csv(path / 'comparison_distribution.csv', index=False)
    # A review-band configuration is emitted only when the locked learned scheme passes.
    if passed:
        rows = tables[('data_driven', 'comparison')]
        save_json(path / 'priority_config.json', dict(Schema_Version=1, Status=status,
                  Candidate=predictor.candidate, Calibration_Run=args.calibration_run,
                  Artifact_SHA256=predictor.artifact_sha256, Calibration_Method=predictor.calibration_method,
                  Decision_Threshold=predictor.threshold, Probability_Units='fraction',
                  Bands=[{k:r[k] for k in ('Band','Lower','Upper','Upper_Inclusive','Decision')} for r in rows],
                  Limitation=LIMITATION))
    summary = dict(Status=status, Candidate=predictor.candidate, Calibration_Run=args.calibration_run,
                   Artifact_SHA256=predictor.artifact_sha256, Calibration_Method=predictor.calibration_method,
                   Decision_Threshold=predictor.threshold, Partitions=info,
                   Rules=dict(Min_Band_Count=args.min_band_count, Min_Band_Frauds=args.min_band_frauds,
                              Min_Observed_Rate_Gap=args.min_rate_gap), Search=search,
                   Proposed_Cuts=[c for c in PROPOSED if c > predictor.threshold],
                   Learned_Cuts=list(cuts) if cuts is not None else None,
                   Checks=checks, Binary_Policy={name:binary_summary(p[block],y[block],a[block],predictor.threshold)
                       for name,block in [('design',blocks['threshold']),('comparison',blocks['comparison']),('all_validation',slice(None))]},
                   Model_Retrained=False, Calibration_Refitted=False, Test_Table_Read=False,
                   Limitation=LIMITATION, Elapsed_Seconds=perf_counter()-start)
    save_json(path / 'risk_summary.json', summary)
    plot_report(tables[('data_driven' if cuts is not None else 'proposed', 'comparison')], path)
    print('\nSelection status:', status)
    print('Learned boundaries (%):', None if cuts is None else [100*c for c in cuts])
    print('Later validation checks:', checks.get('data_driven'))
    print('Results:', path)
    if not passed:
        print('No priority config exported. Retain the binary decision and probability display.')


if __name__ == '__main__':
    main()
