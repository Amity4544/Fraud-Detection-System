"""Generate a training-only global SHAP report.
Run: python -m experiments.explainability.global_shap --sample-size 500
"""
import sys
from src.explain_predictions import main

if __name__ == '__main__':
    sys.argv.insert(1, '--global-report')
    raise SystemExit(main())
