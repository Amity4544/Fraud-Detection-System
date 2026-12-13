# FraudLens — Explainable Credit Card Fraud Detection

A machine-learning research prototype for screening individual and batch credit card transactions, estimating calibrated fraud probabilities, and explaining model decisions with native CatBoost SHAP values. FraudLens separates offline experimentation from a lightweight, local Flask inference application.

**Status:** The frozen model is eligible on development data but did not achieve the required 98% recall on historical test data (96.74%). FraudLens is intended for decision-support demonstrations, not automated payment authorization or production fraud prevention.

## Highlights

- 1,852,394 historical transactions, with approximately 0.52% labeled fraud.
- Six classifiers compared across two feature sets; chronological validation and class weighting rather than synthetic oversampling.
- Optuna tuning of CatBoost and XGBoost, probability calibration, and cost-aware threshold selection.
- Single-transaction screening, CSV batch screening, review priorities, and technical insights in a self-contained web dashboard.
- Native SHAP explanations, immutable model artifacts, input validation, and structured API errors.
- Python 3.13.9, Windows and Linux container inference verified; GitHub Actions workflow configured for artifact-independent checks.

## Architecture

```mermaid
flowchart TD
    A[MySQL historical transactions] --> B[Chronological train / validation / test]
    B --> C[Cleaning and feature engineering]
    C --> D[Baseline comparison and Optuna tuning]
    D --> E[Calibration and threshold selection on development data]
    E --> F[Frozen model and selection manifest]
    F --> G[Historical test evaluation]
    F --> H[Deployment bundle]
    G --> H
    I[Development risk analysis and training SHAP summary] --> H
    J[Browser or JSON client] --> K[Flask API]
    H --> K
    L[Local reference catalog] --> K
    K --> M[Feature engineering and fitted model]
    M --> N[Calibrated probability and review decision]
    M --> O[Native SHAP explanation]
    N --> J
    O --> J
```

Training and evaluation are offline. The inference process loads the frozen pipeline once and does not query MySQL, retrain the classifier, recalibrate scores or update the threshold during a request.

## Quick start

### 1. Clone and install

Requirements: Python **3.13.9**, Git, and the trusted deployment files described below. Docker Desktop (Linux containers) or Docker Engine with Compose is optional. MySQL is required only for offline experiments and rebuilding the reference catalog.

```powershell
git clone https://github.com/Amity4544/Fraud-Detection-System.git
cd Fraud-Detection-System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

On Linux/macOS, activate the environment with `source .venv/bin/activate` instead. The native Windows environment and Linux AMD64 Docker environment were verified; native macOS has not been tested. Use the pinned Python and package versions to preserve serialized-model compatibility. Indirect dependencies are resolved by pip rather than fully locked.

### 2. Obtain the deployment files

A fresh Git clone **does not contain the trained model or reference catalog**. Obtain the original, trusted deployment bundle and reference catalog separately from the project owner. No public artifact download is currently configured. The included aggregate experiment reports alone cannot reconstruct the frozen model.

Place the supplied files at these exact paths, preserving file names and contents:

```text
artifacts/
├── final_model.joblib
├── selection_summary.json
├── evaluation/
│   ├── final_test_metrics.json
│   ├── test_summary.json
│   ├── frozen_test_plan.json
│   ├── test_pr_curves.png
│   ├── test_roc_curves.png
│   └── final_reliability.png
├── risk/
│   ├── priority_config.json
│   ├── risk_summary.json
│   └── comparison_distribution.csv
└── explainability/
    └── global_summary.json
data/
└── reference_catalog.json
```

For the original development workspace, where all historical model and report files are available, the following command prepares the deployment bundle or verifies the existing copy without overwriting it:

```bash
python -m scripts.prepare_artifacts
```

Do not use this command on a clone that only has the supplied deployment bundle: it also requires the complete historical source artifacts. Do not rewrite the selection manifest; its byte-level hash is part of the frozen test plan.

The expected SHA-256 for `artifacts/final_model.joblib` is:

```text
25f81d9af911402d6940fa1327bba2592768caa4cad728f70713c966b7f03b36
```

Check it in PowerShell:

```powershell
(Get-FileHash artifacts/final_model.joblib -Algorithm SHA256).Hash -eq '25f81d9af911402d6940fa1327bba2592768caa4cad728f70713c966b7f03b36'
```

On Linux, use `sha256sum artifacts/final_model.joblib` and compare the result. **Only load trusted Joblib files.** A checksum verifies integrity against a trusted reference; it does not make an untrusted serialized object safe. The loader checks the model and associated metadata before inference.

### 3. Run locally

```bash
python -m src.predict
python app.py
```

Open **http://127.0.0.1:5000/**. The CLI uses a synthetic, unlabelled example transaction by default. Its expected calibrated probability is approximately `7.971993213174083e-06`, with decision `not_flagged`.

The dashboard provides three views:

| View | Function |
| --- | --- |
| Analyze transaction | Enter or load a sample transaction; predict only or analyze with SHAP. |
| Batch screening | Download a sample CSV, upload transactions, screen and export results. |
| Technical insights | Inspect model metadata, historical evaluation, review priorities and SHAP details. |

The reference catalog supplies input suggestions and geographical options; missing catalog data degrades those features rather than changing the model. Historical metrics and explanations are displayed when matching reports are available.

### 4. Run with Docker (alternative)

The same deployment files and reference catalog must exist locally before starting Compose. Start Docker Desktop or Docker Engine, and stop any local Flask process using port 5000.

```bash
docker compose config --quiet
docker compose build
docker compose up -d --wait
docker compose ps
```

Open http://127.0.0.1:5000/ and verify `/api/health`. To reproduce the reference prediction and inspect logs:

```bash
docker compose exec -T app python -m src.predict
docker compose logs --tail 50 app
docker compose down
```

The image uses Python 3.13.9-slim, a non-root user, a read-only filesystem with temporary storage, and read-only artifact/catalog mounts. The host port is restricted to loopback. Training data and credentials are excluded from the image. The image retains the complete requirements file for consistency; it is not a minimal inference-only image. The Flask development server is deliberately used for local demonstrations, not a public production service.

## Data and methodology

The experiments use historical labeled credit card transaction records loaded from MySQL. The original training table is split chronologically, with equal timestamps kept together. The separate test table covers a later period. Dataset provenance, download terms and import details should be confirmed before redistributing the data; raw data is not included in this repository.

| Split | Transactions | Fraud cases |
| --- | ---: | ---: |
| Training | 1,037,340 | 5,968 |
| Validation | 259,335 | 1,538 |
| Historical test | 555,719 | 2,145 |
| Total | 1,852,394 | 9,651 |

The data loader selects the 12 raw inference fields plus `is_fraud` for labeled experiments. Cleaning validates types, dates, numeric ranges and coordinates. Feature engineering derives transaction hour, weekday, night indicator, customer age and merchant distance (Haversine). The extended configuration additionally uses weekend, cyclical time, age group and log-transformed amount, population and distance features. The canonical definitions are in [`configs/feature_sets.json`](configs/feature_sets.json).

Preprocessing is fitted on the training data using model-specific pipelines. CatBoost handles categorical features natively; other estimators use appropriate encoding and scaling. Imbalance is handled with class or sample weighting. The current pipeline does not use SMOTE-Tomek.

### Baseline comparison

Average precision (AP) on the chronological validation set, before probability calibration. AP is the primary ranking metric because fraud is rare.

| Classifier | Baseline (11 features) | Extended (20 features) |
| --- | ---: | ---: |
| Logistic regression | 0.12238 | 0.15040 |
| Naive Bayes | 0.22664 | 0.24018 |
| Decision tree | 0.84010 | 0.83611 |
| Random forest | 0.87224 | 0.85261 |
| XGBoost | 0.90153 | 0.90033 |
| CatBoost | 0.90527 | **0.91029** |

CatBoost and XGBoost were shortlisted for Optuna tuning with three expanding chronological folds and early stopping. The original study used 15 trials per classifier/feature-set combination (60 trials across four configurations, including pruned trials). The best baseline AP does not automatically determine the final selected model.

### Calibration and policy selection

The validation period is partitioned into calibration (40%), threshold selection (30%) and model comparison (30%). The calibration portion has an internal fit/check split (70/30). Twelve frozen candidates are compared using the development policy:

- Recall target: at least 98%.
- Alert-rate ceiling: 5% of transactions.
- Estimated cost = 10 × false positives + missed fraud amount (dataset monetary units, not measured financial losses).

The selected model is the tuned `catboost_baseline_11_trial_0`, using sigmoid calibration and the frozen threshold **0.007354529470419046** (approximately 0.73545%). Transactions meeting or exceeding the threshold are flagged for review. The threshold is not 0.5 because the objective prioritizes fraud recall and review cost.

## Final model results

The development comparison and historical test sets are different periods; the metrics below refer to the selected frozen model and policy.

| Metric | Development comparison | Historical test |
| --- | ---: | ---: |
| Average precision | 0.90623 | 0.86383 |
| ROC-AUC | 0.99872 | 0.99735 |
| Recall | 98.04% | 96.74% |
| Precision | 26.30% | 19.35% |
| F1 | 0.41475 | 0.32256 |
| F2 | 0.63434 | 0.53754 |
| Alert rate | 2.20% | 1.93% |
| Monetary recall | 99.79% | 99.60% |
| Brier score | 0.001506 | 0.001197 |
| Log loss | 0.005557 | 0.004765 |
| Estimated cost | 13,145.68 | 91,043.37 |

Historical test confusion matrix (positive class = fraud):

| Actual / predicted | Not flagged | Flagged |
| --- | ---: | ---: |
| Legitimate | 544,928 | 8,646 |
| Fraud | 70 | 2,075 |

The model met the alert-rate ceiling but missed the recall target by 1.26 percentage points. The recorded status is `test_constraints_not_met`. The frozen policy was not adjusted using test results. This test dataset had been used for model selection in an earlier project version, so it is **not a genuinely unseen external holdout**. Monetary recall is the share of historical fraudulent transaction amount flagged, not prevented loss or recovered funds.

See the [final evaluation metrics](experiments/model_evaluation/runs/20261209_234658_537735/results/final_test_metrics.json), [test summary](experiments/model_evaluation/runs/20261209_234658_537735/results/test_summary.json), [PR curves](experiments/model_evaluation/runs/20261209_234658_537735/results/test_pr_curves.png), [ROC curves](experiments/model_evaluation/runs/20261209_234658_537735/results/test_roc_curves.png) and [reliability plot](experiments/model_evaluation/runs/20261209_234658_537735/results/final_reliability.png).

## Explainability and review priorities

Native CatBoost SHAP decomposes the raw model log-odds into an expected output and signed feature contributions. These values are **not** changes in calibrated probability or causal effects. The global report used 500 training samples; its maximum recorded additivity error was approximately `4.80e-14`.

The review priority scheme orders flagged transactions using development-derived probability bands. Approximate bounds are displayed below; the application uses full-precision stored values.

| Priority | Calibrated probability | Decision |
| --- | --- | --- |
| Not flagged | Below 0.73545% | Not flagged |
| Standard | 0.73545% to below 6.49756% | Flag for review |
| Elevated | 6.49756% to below 36.29827% | Flag for review |
| High | 36.29827% to below 92.01928% | Flag for review |
| Critical | 92.01928% to 100% | Flag for review |

The bands are exploratory and have not been validated prospectively. They do not change the binary threshold or prove fraud. See [risk analysis](experiments/risk_analysis/runs/20261210_172319_097572/results/risk_summary.json) and [global SHAP summary](experiments/explainability/runs/20261210_001349_170734/results/global_summary.json).

## REST API

Base URL: `http://127.0.0.1:5000`. JSON requests use `Content-Type: application/json`. The default request size limit is 512 KiB, the batch limit is 500 rows, and one inference request can execute at a time.

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/api` | API discovery |
| GET | `/api/health` | Model and explainer availability, operational test status |
| GET | `/api/model-info` | Frozen policy, limits and historical reports |
| GET | `/api/reference-data` | Local input reference catalog |
| GET | `/api/historical-chart/<name>` | Available `pr`, `roc` or `reliability` chart |
| POST | `/api/predict` | One transaction JSON object |
| POST | `/api/predict/batch` | Non-empty JSON array of transaction objects |
| POST | `/api/explain?top_k=5` | One transaction with local SHAP explanation |

Save this synthetic example as `transaction.json` outside Git (or use a temporary file and remove it after testing). These are all 12 required inference fields; do not supply `is_fraud`.

```json
{
  "trans_date_trans_time": "2020-12-31 14:30:00",
  "merchant": "fraud_Kirlin and Sons",
  "category": "gas_transport",
  "amt": 139.25,
  "gender": "M",
  "city_pop": 25000,
  "job": "Engineer",
  "dob": "1985-06-15",
  "lat": 40.71,
  "long": -74.00,
  "merch_lat": 40.75,
  "merch_long": -73.98
}
```

PowerShell example (run where the JSON file was saved):

```powershell
$body = Get-Content transaction.json -Raw
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/predict `
    -ContentType 'application/json' -Body $body
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:5000/api/explain?top_k=5' `
    -ContentType 'application/json' -Body $body
```

Successful prediction responses contain `success`, `request_id` and a `prediction` object, including `fraud_probability`, `raw_fraud_score`, `threshold`, `decision`, model identity, review priority and input warnings. Batch responses preserve input order. Invalid inputs return structured JSON errors; busy inference returns HTTP 503. Health checks indicate service availability, not production eligibility.

## Repository structure

```text
Fraud-Detection-System/
├── .github/workflows/ci.yml    # Continuous integration
├── artifacts/                  # Local-only deployment bundle
├── configs/feature_sets.json   # Canonical features
├── data/                       # Local-only reference catalog and data
├── experiments/                # Offline research and selected reports
│   ├── exploratory_analysis/
│   ├── feature_selection/
│   ├── baseline_training/
│   ├── hyperparameter_tuning/
│   ├── calibration/
│   ├── model_evaluation/
│   ├── risk_analysis/
│   └── explainability/
├── scripts/                    # Artifact preparation and migration utilities
├── src/                        # Reusable data, model and inference modules
├── templates/index.html        # Self-contained dashboard
├── tests/                      # Unit, integration and smoke tests
├── .env.example                # Offline database configuration template
├── .gitignore
├── .dockerignore
├── Dockerfile
├── compose.yaml
├── app.py                      # Flask application factory and entry point
├── requirements.txt
└── README.md
```

The `src/` package contains shared configuration and calibration, MySQL loading, validation/cleaning, feature engineering, model-specific preprocessing, evaluation helpers, prediction, explanations, reference data and review-priority logic. The `experiments/` package contains research-stage scripts and selected historical results. The original EDA notebook remains local and has not been modernized.

## Offline experiments and reproducibility

See [`experiments/README.md`](experiments/README.md) for historical run identifiers and entry points. To run new experiments, first provision the original labeled dataset in MySQL tables `train_table` and `test_table` (same schema as the inference fields plus `is_fraud`; optional `city` and `state` enrich the reference catalog). Dataset import is not automated by this repository. Copy `.env.example` to `.env` and supply your local database settings. Never commit credentials.

The following are entry points, not required installation steps. Run them with `--help` to inspect arguments and select matching run identifiers before executing new experiments. New baseline/tuning outputs do not automatically become deployment artifacts.

| Stage | Module |
| --- | --- |
| Baseline training | `experiments.baseline_training.train_models` |
| Hyperparameter tuning | `experiments.hyperparameter_tuning.train_tuned` |
| Calibration and selection | `experiments.calibration.calibrate_models` |
| Frozen historical evaluation | `experiments.model_evaluation.evaluate_models` |
| Risk analysis | `experiments.risk_analysis.risk_analysis` |
| Global SHAP | `experiments.explainability.global_shap` |
| Reference catalog | `src.reference_data` |

Example: `python -m experiments.baseline_training.train_models --help`. New tuning defaults to `optuna_v2`; the original `optuna_v1` study is historical evidence and should not be overwritten. Historical manifests retain original paths and hashes; migration translates the relative paths without editing their contents. Reproducing the exact historical run requires its original data, code and complete experiment files. The saved public summaries support review, not byte-for-byte reconstruction.

## Testing and continuous integration

Full local verification (requires the deployment bundle and reference catalog):

```bash
python -m unittest discover -s tests -v
python -m tests.smoke_test_pipeline
```

The complete local suite last passed **54 unit/integration tests** and **12 synthetic pipeline checks** in a clean Windows environment. Docker AMD64 build, health and reference prediction were also verified. Full browser verification inside Docker remains a final integration task.

On GitHub, [CI](.github/workflows/ci.yml) runs on pushes and pull requests to `main`, or manually. It installs dependencies on Ubuntu, checks syntax, runs 30 artifact-independent tests plus 12 synthetic checks, validates Compose, builds the image and checks import/isolation behavior. It does not run the 24 real-model/API tests or start the service with a real model. The first hosted run has not yet been verified; automatic deployment is not configured.

## Limitations and responsible use

- The frozen historical test recall is below the declared target. A flag is not proof of fraud; a non-flag is not proof of safety.
- Independent temporal/prospective validation, drift monitoring, subgroup fairness assessment and operational cost validation are still needed before any real-world use.
- The local research API has input validation, request limits and sanitized application logging, but no production authentication, TLS, distributed rate limiting or production WSGI deployment.
- Model scores and risk priorities may not generalize to different transaction populations, merchants or time periods. Use synthetic or authorized local inputs; do not expose the service publicly or commit transaction-level records.
- The model and reference catalog are intentionally excluded from Git. Review data licensing, privacy and report contents before distributing artifacts or publishing the repository.

## Technology stack

Python, pandas, NumPy, SciPy, scikit-learn, CatBoost, XGBoost, Optuna, Joblib, MySQL, SQLAlchemy, Flask, HTML/CSS/JavaScript, Matplotlib, Docker Compose and GitHub Actions.
