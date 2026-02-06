# Phase 2 — Feature Engineering (Implementation Notes)

Phase 2 prepares training-ready datasets via preprocessing, feature engineering, and optional imbalance handling.

## Inputs
- Raw dataset (CSV): `data/raw/fraud_data.csv` (or user-specified path)

## Outputs (official artifacts)
Phase 2 produces the following files in the configured output directory:

1. `X_train.csv`
2. `X_test.csv`
3. `y_train.csv`
4. `y_test.csv`
5. `feature_names.txt`

> Note: Smoke mode writes outputs to a dedicated directory to avoid polluting production outputs.

## What Phase 2 does
- Data cleaning / preprocessing (missing values, type normalization, scaling if required)
- Feature selection / transformation (as implemented in the pipeline)
- Imbalance handling (optional): SMOTE / ADASYN (production), or reduced/limited behavior in smoke mode

## How to run

### Production run
```bash
python run_phase2.py --raw-path data/raw/fraud_data.csv --output-dir data/processed --seed 42
