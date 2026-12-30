# Fraud Studio
**A local Python machine-learning workbench for transaction fraud research.**

Import and audit data, configure a transparent ML pipeline, compare four classifiers, lock a validation-selected threshold, and investigate flagged transactions with an auditable human-review workflow. Supports one anonymized real research dataset and two documented synthetic transaction datasets.

## Project introduction


https://github.com/user-attachments/assets/30b3976d-4668-41ce-8dc8-06a28f6dbc1f


Actual English walkthrough · Data Lab · Pipeline Studio · Model Evaluation · Investigation.

## Selected results

| Dataset | Source transactions | Selected model | Test precision | Test recall | PR-AUC |
|---|---:|---|---:|---:|---:|
| ULB / Worldline | 284,807 | Random Forest | 86.15% | 75.68% | 0.8114 |
| BankSim (synthetic) | 594,643 | LightGBM | 86.20% | 65.30% | 0.7928 |
| Sparkov (synthetic) | 555,719 | XGBoost | 47.06% | 69.57% | 0.5681 |

The ULB held-out test produced 65 review alerts (56 labelled frauds and 9 false alerts). Models were selected using validation AP, not the final test. Each dataset has its own model and operating threshold; cross-dataset scores are not directly comparable. **Research prototype, not production fraud detection or a payment decision service.** Read [benchmark methodology](BENCHMARK.md) and [cross-dataset results](CROSS_DATASET_RESULTS.md).

## Start on Mac
After installing the environment and downloading a research dataset, double-click **Launch Fraud Studio.command**. It starts a localhost-only FastAPI server and opens the interface. Choose a research dataset in Data Lab, then **Load dataset → Continue to pipeline → Run pipeline**. Restore saved run is only enabled after an experiment has been completed locally; no trained artifact is distributed. **New experiment** retains the imported source, resets all downstream stages and settings, and does not delete saved runs. Imported Class counts are historical labels, not predictions.

A portable environment can be created using Python 3.11/3.12:
```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_research_data.py ulb
```
On macOS LightGBM needs OpenMP. The Mac launcher finds the OpenMP runtime shipped with the installed scikit-learn wheel, when available. On another environment install the official platform dependency if necessary (see LightGBM documentation). On Linux, use `python -m uvicorn server:api --host 127.0.0.1 --port 8766`. Do not expose this development server publicly.

## Data
ULB / Worldline European credit-card transaction research data (September 2013, two days), OpenML dataset 1597 v1. 284,807 records and 492 frauds. Original anonymized V1–V28, Time, Amount and Class. The included downloader verifies the exact evaluated dataset by SHA-256:
```sh
python download_research_data.py ulb
# Optional: get both additional documented public datasets
python download_research_data.py banksim sparkov
```
[OpenML dataset](https://www.openml.org/search?id=1597&type=data) · [Original dataset description](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Raw data is not included in source control. Version 2.2 also recognizes two documented source schemas: **BankSim** (categorical merchant and day-index time) and **Sparkov** (datetime, categorical merchant, amount and geographic distance). Their original files can be loaded as independent experiments; no identity fields or labels enter model inputs. Unknown schemas are refused rather than guessed. See [cross-dataset test results and source links](CROSS_DATASET_RESULTS.md). Required schema, nonnumeric/infinite values and missing or invalid target labels are rejected. Missing feature values are displayed before cleaning; rows without elapsed Time must be removed to preserve chronology. Other feature columns support median, mean, mode, constant, drop rows or stop, with individual overrides. ULB Time is elapsed seconds, not wall-clock. ULB covers only two historical days and may not generalize today. BankSim and Sparkov are simulated, not real individual bank records.

## Workflow
- Data Lab: import, validate schema, audit duplicates, preview data.
- Pipeline Studio: audit, chronological split, feature engineering, train four models, validation threshold, locked final test. Per-column missing-value treatment; all learned imputers fit on train after split. Choose raw/log amount, relative cycle/raw/omitted time, StandardScaler/MinMaxScaler/RobustScaler/no scaling, and model input columns. Inspect raw, derived and scaled training previews. Actual Python source tabs, parameters, run logs and stage invalidation.
- Model Evaluation: validation-only controls, four models, PR-AUC (average precision), ROC-AUC, F1, precision, recall, confusion matrix, review workload. Test results cannot be used by the threshold optimizer. After a test set has been viewed, reruns on that same dataset are labelled exploratory.
- Investigation: score compatible rows, default to flagged transactions, explain local model sensitivity (feature replacement with transformed training mean, not SHAP or causation). Simulated local analyst decisions: Pending, Approved, Rejected, Escalated; reopen and review again. Each event has UTC timestamp, previous/new status, note, sequence and model/batch identifiers. Re-score the same ordered batch with the same saved model run to restore its local review history. Export queue, complete history or case. No actual payment decisions are made. Missing values at scoring use the locked training fills; rows that require deletion or have invalid Time are refused for correction rather than silently dropped.

## Research and reproducibility
Double-click **Launch Research Notebook.command** on Mac to open the editable notebook in local JupyterLab; the launcher provides the project’s OpenMP runtime. Alternatively open **Fraud Studio Research.ipynb** in a supported notebook editor with the project Python kernel. Notebook and UI call the same functions in `src/pipeline.py`. Editable model parameters and a real source view are offered in the app; editing source code requires restarting the service to use revised Python. Mac headless reproducibility: **Train Benchmark.command** (the already-viewed test is explicitly exploratory). CLI on environments with OpenMP available:
```sh
python run_pipeline.py --dataset data/creditcard.parquet --output artifacts
```
Preprocessing fit only on train; split groups by elapsed time; class weighting in training. Validation AP selects champion, F1 or recall-based threshold; final holdout follows locked selection. Scores are not calibrated probabilities, and flagged transactions are not fraud verdicts. Do not tune on repeated final-test results.

## Model artifacts
The local run saves `report.json`, models, config, benchmark SHA-256 and test access ledger. Analyst history is stored by model run and ordered batch digest under the ignored artifacts directory; it is separate from training labels and never automatically changes the model. Load the same dataset before restoring a run. Only restore artifacts created by this application; joblib is a local trusted serialization format. Data and artifacts are ignored by Git.

## Source layout
- `src/pipeline.py` – validation, feature processing, model training, scoring, threshold and evaluation
- `server.py` – local FastAPI interface
- `web/` – HTML/CSS/JavaScript front end
- `run_pipeline.py` – reproducible CLI
- `Fraud Studio Research.ipynb` – transparent notebook research
- `tests/` — deterministic contract and API tests

## Regression checks
Run `python -m unittest discover -s tests -p 'test_*.py'` with the project environment. Dataset tests skip if source data has not been downloaded. The API smoke scripts are development regression fixtures requiring the exact locally preserved historical model bundles described by the benchmark reports; they are not a fresh-install requirement. The research pipeline and notebook independently retrain from the source files. Synthetic fixtures test missing-value and feature controls only; reported metrics use the documented public datasets.

### Additional public research sets
The Data Lab dataset selector offers ULB, BankSim and Sparkov when their local raw files exist. See CROSS_DATASET_RESULTS.md for exact source links, file checksums, source mappings, sample scope and independent chronological model results. When a dataset is loaded, features and review queue adapt to its source schema. Categorical encoding learns only training levels; unseen categories are handled explicitly. Train from scratch or restore only an experiment with the same source hash.
