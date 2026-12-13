"""Local Flask API for the frozen fraud detection research prototype.

Run: python app.py
Factory: flask --app app:create_app run
All inference delegates to FraudPredictor and FraudExplainer. No training,
threshold changes, database queries, or transaction persistence in requests.
"""

import argparse
import json
import logging
import math
from pathlib import Path
from datetime import datetime, timezone
from threading import BoundedSemaphore
from time import perf_counter
from uuid import uuid4

from flask import Flask, g, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from src.config import DEFAULT_CALIBRATION_RUN, DEFAULT_TEST_RUN
from src.predict import FraudPredictor, PredictionInputError
from src.explain_predictions import FraudExplainer
from src.reference_data import CATALOG_PATH, load_catalog
from src.review_priority import RISK_PATH, load_priority, load_risk_report, priority_for, input_warnings, load_global_importance

LOG = logging.getLogger(__name__)
API_VERSION = '1.0'


class APIError(Exception):
    """An anticipated request failure with a public, non-sensitive message."""

    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')


def _reject_constant(_):
    raise ValueError('Non-finite JSON number.')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key.')
        result[key] = value
    return result


def read_json_body():
    """Require valid JSON, rejecting duplicate keys and non-standard constants."""
    if not request.is_json:
        raise APIError(415, 'unsupported_media_type',
                       'Use Content-Type: application/json.')
    try:
        return json.loads(request.get_data(cache=False),
                          parse_constant=_reject_constant,
                          object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise APIError(400, 'invalid_json', 'Provide a valid JSON request body.') from exc


def read_transaction():
    transaction = read_json_body()
    if not isinstance(transaction, dict):
        raise APIError(400, 'invalid_transaction', 'Provide one transaction JSON object.')
    return transaction


def load_test_evaluation(predictor, test_run):
    """Optional read-only historical metrics for the matching frozen model.

    The predictor already verifies the test manifest and artifact fingerprint.
    Missing or mismatched report files must not prevent inference startup.
    These local reports are metadata-checked, not cryptographically signed.
    """
    if predictor.test_status not in ('test_constraints_met', 'test_constraints_not_met'):
        return None
    try:
        directory = predictor.test_directory(test_run)
        with (directory / 'final_test_metrics.json').open(encoding='utf-8') as handle:
            metrics = json.load(handle)
        if (metrics['Candidate'] != predictor.candidate or
                metrics['Method'] != predictor.calibration_method or
                metrics['Threshold'] != predictor.threshold or
                metrics['Selected_Final'] is not True or
                metrics['Test_Constraints_Met'] is not
                (predictor.test_status == 'test_constraints_met')):
            raise ValueError('Test metrics do not match frozen policy.')
        keys = ('AP', 'Recall', 'Precision', 'ROC_AUC', 'Monetary_Recall',
                'Alert_Rate', 'F1', 'F2', 'Log_Loss', 'Brier_Score',
                'Estimated_Cost', 'TN', 'FP', 'FN', 'TP')
        values = {key: metrics[key] for key in keys}
        for key, value in values.items():
            if value is None and key in ('Monetary_Recall', 'Estimated_Cost'):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Invalid historical metric.')
            if value < 0 or (key in ('TN', 'FP', 'FN', 'TP') and not isinstance(value, int)):
                raise ValueError('Invalid historical metric range.')
            if key in ('AP', 'Recall', 'Precision', 'ROC_AUC', 'Monetary_Recall', 'Alert_Rate', 'F1', 'F2', 'Brier_Score') and value > 1:
                raise ValueError('Invalid historical probability metric.')
        return {'metrics': values, 'constraints': predictor.manifest['Constraints'],
                'costs': predictor.manifest['Costs'], 'source': 'historical_test_report'}
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        LOG.warning('Matching historical metrics unavailable; dashboard will omit them.')
        return None


def create_app(config=None):
    """Initialize one verified predictor and explainer per application process.

    Fail fast if the selected artifact cannot be loaded. Configuration is trusted
    server-side only; clients cannot choose models, calibration or thresholds.
    """
    app = Flask(__name__, static_folder=None)
    app.config.from_mapping(
        CALIBRATION_RUN=DEFAULT_CALIBRATION_RUN,
        TEST_RUN=DEFAULT_TEST_RUN,
        MAX_CONTENT_LENGTH=512 * 1024,
        MAX_BATCH_SIZE=500,
        SHAP_THREADS=4,
        MAX_CONCURRENT_INFERENCE=1,
        REFERENCE_CATALOG=CATALOG_PATH,
        PRIORITY_CONFIG=RISK_PATH,
    )
    if config is not None:
        app.config.update(config)
    for key in ('MAX_CONTENT_LENGTH', 'MAX_BATCH_SIZE', 'SHAP_THREADS',
                'MAX_CONCURRENT_INFERENCE'):
        _positive_int(app.config[key], key)

    predictor = FraudPredictor(calibration_run=app.config['CALIBRATION_RUN'],
                               test_run=app.config['TEST_RUN'],
                               max_batch_size=app.config['MAX_BATCH_SIZE'])
    explainer = FraudExplainer(predictor, threads=app.config['SHAP_THREADS'])
    test_evaluation = load_test_evaluation(predictor, app.config['TEST_RUN'])
    global_importance = load_global_importance(predictor)
    # Selected readable fitted settings, not the entire CatBoost object.
    model_parameters = {}
    try:
        fitted_params = predictor.model.get_all_params()
        for key in ('iterations', 'depth', 'learning_rate', 'l2_leaf_reg', 'loss_function', 'class_weights', 'random_seed', 'has_time'):
            if key in fitted_params:
                model_parameters[key] = fitted_params[key]
        json.dumps(model_parameters, allow_nan=False)
    except (AttributeError, ValueError, TypeError, RuntimeError):
        model_parameters = {}
    test_directory = predictor.test_directory(app.config['TEST_RUN'])
    chart_names = {'pr': 'test_pr_curves.png', 'roc': 'test_roc_curves.png', 'reliability': 'final_reliability.png'}
    available_charts = [key for key, filename in chart_names.items()
                        if test_evaluation is not None and (test_directory / filename).is_file()]
    try:
        reference_catalog = load_catalog(app.config['REFERENCE_CATALOG'])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        reference_catalog = None
        LOG.warning('Reference catalog unavailable. Run python -m src.reference_data and restart.')
    priority = risk_report = None
    try:
        priority = load_priority(app.config['PRIORITY_CONFIG'], predictor)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        LOG.warning('Matching priority configuration unavailable; binary decisions remain enabled.')
    if priority is not None:
        try:
            risk_report = load_risk_report(app.config['PRIORITY_CONFIG'], priority)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            LOG.warning('Matching risk report unavailable; risk statistics will be omitted.')

    def decorate(result, row):
        return {**result, 'review_priority': priority_for(result, priority),
                'input_warnings': input_warnings(row, reference_catalog)}

    # Expose these for integration tests; never expose the actual model to clients.
    app.extensions['fraud_predictor'] = predictor
    app.extensions['fraud_explainer'] = explainer
    gate = BoundedSemaphore(app.config['MAX_CONCURRENT_INFERENCE'])
    app.extensions['fraud_inference_gate'] = gate
    LOG.info('API initialized for %s', predictor.candidate)

    def success(**data):
        return jsonify(success=True, request_id=g.request_id, **data)

    def error_payload(code, message):
        return {'success': False, 'request_id': g.request_id,
                'error': {'code': code, 'message': message}}

    def infer(function, *args, **kwargs):
        """Bound concurrent inference; do not queue unlimited SHAP requests."""
        if not gate.acquire(blocking=False):
            raise APIError(503, 'service_busy', 'Inference is busy. Retry shortly.')
        try:
            return function(*args, **kwargs)
        finally:
            gate.release()

    @app.before_request
    def start_request():
        g.request_id = uuid4().hex
        g.started_at = perf_counter()
        if (request.content_length is not None and
                request.content_length > app.config['MAX_CONTENT_LENGTH']):
            raise APIError(413, 'payload_too_large', 'Request exceeds the configured size limit.')

    @app.after_request
    def finish_request(response):
        # No transaction fields, query values, IPs or prediction scores in our log.
        response.headers['X-Request-ID'] = g.request_id
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Referrer-Policy'] = 'no-referrer'
        LOG.info('request_id=%s method=%s endpoint=%s status=%s elapsed_ms=%.1f',
                 g.request_id, request.method, request.endpoint or 'unmatched',
                 response.status_code, (perf_counter() - g.started_at) * 1000)
        return response

    @app.errorhandler(APIError)
    def handle_api_error(exc):
        response = jsonify(error_payload(exc.code, exc.message))
        response.status_code = exc.status
        if exc.code == 'service_busy':
            response.headers['Retry-After'] = '1'
        return response

    @app.errorhandler(PredictionInputError)
    def handle_input_error(exc):
        # The predictor's errors describe fields and validation rules. Avoid
        # returning unexpected third-party exception text from data processing.
        message = str(exc)
        prefix = 'Transaction data validation failed: '
        if message.startswith(prefix) and not message.startswith(prefix + 'Data validation failed (counts by rule):'):
            message = 'Transaction data validation failed. Check the dates and numeric ranges.'
        return jsonify(error_payload('invalid_transaction', message)), 400

    @app.errorhandler(HTTPException)
    def handle_http_error(exc):
        messages = {
            400: ('bad_request', 'Invalid request.'),
            404: ('not_found', 'Endpoint not found.'),
            405: ('method_not_allowed', 'HTTP method is not allowed for this endpoint.'),
            413: ('payload_too_large', 'Request exceeds the configured size limit.'),
            415: ('unsupported_media_type', 'Use Content-Type: application/json.'),
        }
        code, message = messages.get(exc.code, ('http_error', 'Request could not be completed.'))
        # Preserve protocol headers such as Allow on a 405 response.
        response = exc.get_response()
        response.set_data(app.json.dumps(error_payload(code, message)))
        response.mimetype = 'application/json'
        return response

    @app.errorhandler(Exception)
    def handle_unexpected_error(exc):
        # Do not expose stack traces or potentially sensitive exception messages.
        LOG.error('request_id=%s unexpected_error=%s', g.request_id, type(exc).__name__)
        return jsonify(error_payload('internal_error', 'Inference could not be completed.')), 500

    @app.get('/')
    @app.get('/batch')
    @app.get('/technical-insights')
    def home():
        """Serve the self-contained dashboard from the fixed template directory."""
        return send_from_directory(Path(app.root_path) / 'templates', 'index.html')

    @app.get('/favicon.ico')
    def favicon():
        # The dashboard embeds its own favicon; avoid a stray browser 404.
        return '', 204

    @app.get('/api')
    def api_discovery():
        """Keep the existing API discovery contract at /api."""
        return success(service='Fraud Detection API', version=API_VERSION,
                       research_prototype=True, endpoints={
                           'health': 'GET /api/health',
                           'reference_data': 'GET /api/reference-data',
                           'model_info': 'GET /api/model-info',
                           'predict': 'POST /api/predict',
                           'batch': 'POST /api/predict/batch',
                           'explain': 'POST /api/explain?top_k=5',
                       })

    @app.get('/api/health')
    def health():
        # Service availability is not the same as operational model eligibility.
        return success(status='healthy', model_loaded=True, explainer_loaded=True,
                       test_status=predictor.test_status, research_prototype=True,
                       timestamp=datetime.now(timezone.utc).isoformat())

    @app.get('/api/model-info')
    def model_info():
        return success(model_info=predictor.get_model_info(),
                       limits={'max_batch_size': app.config['MAX_BATCH_SIZE'],
                               'max_content_length': app.config['MAX_CONTENT_LENGTH']},
                       test_evaluation=test_evaluation,
                       priority_policy=priority, risk_evaluation=risk_report,
                       global_importance=global_importance, historical_charts=available_charts,
                       model_parameters=model_parameters)

    @app.get('/api/historical-chart/<name>')
    def historical_chart(name):
        if name not in available_charts:
            raise APIError(404, 'chart_unavailable', 'Matching historical chart unavailable.')
        return send_from_directory(test_directory, chart_names[name], mimetype='image/png')

    @app.get('/api/reference-data')
    def reference_data():
        if reference_catalog is None:
            raise APIError(503, 'reference_unavailable',
                           'Reference catalog unavailable. Run python -m src.reference_data and restart Flask.')
        return success(reference=reference_catalog)

    @app.post('/api/predict')
    def predict_one():
        row = read_transaction()
        result = infer(predictor.predict, row)
        return success(prediction=decorate(result, row))

    @app.post('/api/predict/batch')
    def predict_batch():
        transactions = read_json_body()
        if not isinstance(transactions, list) or not transactions:
            raise APIError(400, 'invalid_batch', 'Provide a non-empty JSON array of transactions.')
        if len(transactions) > app.config['MAX_BATCH_SIZE']:
            raise APIError(400, 'batch_limit_exceeded',
                           f'Maximum batch size is {app.config["MAX_BATCH_SIZE"]}.')
        results = infer(predictor.predict_batch, transactions)
        return success(count=len(results), predictions=[decorate(p, row) for p, row in zip(results, transactions)])

    @app.post('/api/explain')
    def explain_one():
        values = request.args.getlist('top_k')
        try:
            if len(values) > 1:
                raise ValueError('Duplicate top_k.')
            top_k = int(values[0]) if values else min(5, len(predictor.features))
            if not 1 <= top_k <= len(predictor.features):
                raise ValueError('Out of range.')
        except ValueError as exc:
            raise APIError(400, 'invalid_top_k',
                           f'top_k must be an integer between 1 and {len(predictor.features)}.') from exc
        row = read_transaction()
        result = infer(explainer.explain, row, top_k=top_k)
        return success(**{**result, 'prediction': decorate(result['prediction'], row)})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--host', choices=('127.0.0.1', '0.0.0.0'),
                        default='127.0.0.1',
                        help='Bind to all container interfaces only when explicitly requested.')
    parser.add_argument('--calibration-run', default=DEFAULT_CALIBRATION_RUN)
    parser.add_argument('--test-run', default=DEFAULT_TEST_RUN)
    parser.add_argument('--max-batch-size', type=int, default=500)
    parser.add_argument('--shap-threads', type=int, default=4)
    parser.add_argument('--priority-config', type=Path, default=RISK_PATH)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535.')
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    # Avoid Werkzeug access logs containing raw URL query strings.
    logging.getLogger('werkzeug').setLevel(logging.WARNING)
    try:
        app = create_app({'CALIBRATION_RUN': args.calibration_run,
                          'TEST_RUN': args.test_run,
                          'MAX_BATCH_SIZE': args.max_batch_size,
                          'SHAP_THREADS': args.shap_threads,
                          'PRIORITY_CONFIG': args.priority_config})
    except Exception:
        LOG.exception('API startup failed; check the frozen artifact and environment.')
        return 1
    LOG.info('Dashboard: http://127.0.0.1:%d/', args.port)
    LOG.info('Local research API: http://127.0.0.1:%d/api/health', args.port)
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
