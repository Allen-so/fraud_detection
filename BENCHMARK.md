# Verified benchmark run 97d98b1766

Source: ULB / Worldline, OpenML #1597 v1. SHA-256: b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d

Raw: 284,807 transactions, 492 fraud cases. Audited: 283,726 rows; 1,081 exact duplicates removed.

Chronological split, tied timestamps kept together; scaler fitted on train only.

| Partition | Rows | Fraud cases |
|---|---:|---:|
| train | 170,235 | 342 |
| validation | 56,745 | 57 |
| test | 56,746 | 74 |

Champion chosen by validation average precision, threshold selected by validation F1; no test tuning.

| Model | Validation PR-AUC | Test PR-AUC | Test F1 | Test precision | Test recall |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7527 | 0.7757 | 0.7840 | 96.08% | 66.22% |
| Random Forest | 0.7575 | 0.8114 | 0.8058 | 86.15% | 75.68% |
| XGBoost | 0.7550 | 0.7720 | 0.7581 | 94.00% | 63.51% |
| LightGBM | 0.0055 | 0.0115 | 0.0269 | 1.37% | 79.73% |

Random Forest operating point: threshold 0.456274, 56 / 74 frauds detected; 18 missed; 9 legitimate transactions flagged for review; 56,663 correctly left unflagged.

LightGBM underperformed in this initial locked configuration. Its poor validation result is disclosed rather than hidden or replaced. Subsequent parameter experiments on the already-viewed benchmark test must be labelled exploratory.

Full metrics, config, library versions and saved models are retained locally in artifacts/97d98b1766. The original dataset is not redistributed.
