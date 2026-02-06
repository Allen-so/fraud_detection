# Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production--Ready-007AFF)

**An industrial-grade MLOps pipeline for credit card fraud detection.**
Designed for reproducibility, automation, and high-precision inference in financial environments.

---

## ⚡️ Quick Start

Get the entire pipeline running in minutes. No complex setup required.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (Data -> Train -> Report)
python run_all.py

```

**What happens next?**
The system will automatically:

1. **Generate/Load Data**: Prepare the dataset.
2. **Engineer Features**: Apply SMOTE, interactions, and cleaning.
3. **Run the Arena**: Train **RF, XGB, LGBM, LR** simultaneously.
4. **Pick the Champion**: Select the best model based on **F1 Score**.
5. **Generate Report**: Open a detailed HTML audit report in your browser.

---

## 🌟 Key Features

### 1. Automated Model Arena

Instead of relying on a single algorithm, this system trains multiple state-of-the-art models (**XGBoost, LightGBM, Random Forest**) and ranks them via a live leaderboard. The winner takes it all.

### 2. Production-Grade Pipeline

A modular architecture separating concerns:

* **Phase 1**: Data Validation & Exploration.
* **Phase 2**: Advanced Feature Engineering (Interaction terms, Log-transform).
* **Phase 3**: Training with **Auto-Thresholding** for optimal F1 scores.
* **Phase 4**: REST API deployment via **FastAPI**.

### 3. Smart Handling of Imbalance

Financial fraud is rare (<1%). This project implements **SMOTE** and **ADASYN** sampling strategies to ensure the model learns minority class patterns effectively, rather than just guessing "Safe".

### 4. Explainable AI (XAI)

Black boxes are dangerous in finance. The system provides:

* **Feature Importance** extraction.
* **HTML Reports** with Confusion Matrices and Precision-Recall curves.
* **Explainability Endpoint** in the API.

---

## 🏗 System Architecture

The project is organized into a clean, phased lifecycle:

fraud_detection/
├── artifacts/           # 📦 Stored Models, Metrics & Reports
├── data/                # 💾 Raw & Processed Datasets
├── src/                 # 🧠 Core Logic
│   ├── data/            #    - Cleaning & Imbalance Handling
│   ├── features/        #    - Feature Selection & Extraction
│   ├── models/          #    - Training & Config
│   └── deployment/      #    - API & Model Loading
├── run_all.py           # 🚀 Master Controller (Entry Point)
└── run_phase4.py        # 🌐 API Server Launcher

```

---

## 📊 Benchmark Results

*Typical performance on synthetic financial data:*
│ Model        │  F1   │  Score │ 	ROC AUC	Status     │ 
│ LightGBM	   │ 0.89+ │  0.995	│ 🏆 Champion         │ 
│ XGBoost	   │ 0.87+ │  0.994	│     Runner-up        │ 
│ Random Forest│ 0.82+ │  0.991	│     Baseline         │ 

> *Note: Metrics are reproducible via fixed random seeds.*

---

## 🚀 Deployment (Inference)

Once the model is trained, launch the microservice for real-time predictions:

python run_phase4.py

```

**Test the API:**
Visit the interactive docs at `http://127.0.0.1:8000/docs` or use curl:

curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
     -H "Content-Type: application/json" \
     -d '{"Time": 10, "Amount": 299.0, "V1": -1.3, ...}'

```

---

## 🛠 Tech Stack

* **Core**: Python, Pandas, NumPy
* **ML**: Scikit-Learn, XGBoost, LightGBM, Imbalanced-learn
* **Serving**: FastAPI, Uvicorn, Joblib
* **Visualization**: Matplotlib (Custom HTML Reporting)

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

