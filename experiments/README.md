# Experiments

Completed research evidence is stored separately from the application deployment files in `artifacts/`. Run commands from the project root using the project's Python environment. Do not run training or evaluation commands merely to install the restructuring update.

| Stage | Historical run / location | Entry point |
|---|---|---|
| Exploratory analysis | `exploratory_analysis/EDA_Fraud_Detection.ipynb` | Jupyter (not yet updated) |
| Feature selection | `feature_selection/results/` | `experiments.feature_selection.feature_selection.FeatureSelector` |
| Baseline | `baseline_training/runs/20261209_173656_774615/` | `python -m experiments.baseline_training.train_models` |
| Tuning | `hyperparameter_tuning/runs/optuna_v1/` | `python -m experiments.hyperparameter_tuning.train_tuned` |
| Calibration | `calibration/runs/20261209_233306_460520/` | `python -m experiments.calibration.calibrate_models` |
| Evaluation | `model_evaluation/runs/20261209_234658_537735/` | `python -m experiments.model_evaluation.evaluate_models` |
| Risk analysis | `risk_analysis/runs/20261210_172319_097572/` | `python -m experiments.risk_analysis.risk_analysis` |
| Explainability | `explainability/runs/20261210_001349_170734/` | `python -m experiments.explainability.global_shap` |

Each run stores model files (when present) in `models/` and reports in `results/`. The original JSON/CSV records, SQLite database and model binaries are copied without editing; historical path strings in reports are not rewritten. `src.config.experiment_path` maps old relative model/report paths to their new locations at read time. Some historical report fields are absolute Windows paths and remain informational provenance, not portable filesystem paths.

The completed `optuna_v1` study is frozen; new tuning uses `optuna_v2` by default or another explicitly named run. Original source hashes are retained in its unchanged `run_config.json`; retain the pre-migration source backup for exact historical reconstruction. The calibration experiment continues to default to the completed baseline and tuning runs. New experiments never automatically replace `artifacts/` or promote a model.

Feature-selection methods default to timestamped output directories for new runs. Provide the same explicit *new* output directory to both feature-selection methods if comparing the curated subset with that run's earlier results. The original feature-selection results remain unchanged.

The final test evidence is historical and not a pristine external holdout. The deployment model did not meet the declared test recall constraint. Keep the research prototype limitation visible.
