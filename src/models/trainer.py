from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import ModelConfig, check_model_availability


class ModelTrainer:
    """Train + evaluate + persist a binary classifier (Phase 3)."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model: Optional[Any] = None
        self.feature_names: Optional[list[str]] = None
        self.output_paths = config.get_output_paths()
        self.train_history: Dict[str, Any] = {}

    def load_data(
        self,
        data_source: str = "raw",
        sample_n: Optional[int] = None,
        data_path: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        # Minimal, predictable data contract:
        # - must contain "Class" as target
        source = data_source.lower().strip()
        path = data_path or self.config.data_path

        if path is None:
            mapping = {
                "raw": "data/raw/fraud_data.csv",
                "features": "data/processed/features.csv",
                "smote": "data/processed/smote.csv",
                "adasyn": "data/processed/adasyn.csv",
                "selected": "data/processed/selected.csv",
                "cleaned": "data/processed/cleaned.csv",
            }
            if source not in mapping:
                raise ValueError(f"Unsupported data_source: {data_source}")
            path = mapping[source]

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found: {p}")

        df = pd.read_csv(p)
        if "Class" not in df.columns:
            raise ValueError('Dataset must contain target column "Class".')

        if sample_n is not None and len(df) > int(sample_n):
            df = df.head(int(sample_n)).copy()

        X = df.drop(columns=["Class"])
        y = df["Class"].astype(int)

        self.feature_names = X.columns.tolist()
        return X, y

    def create_model(self) -> None:
        mt = self.config.model_type.lower().strip()
        params = self.config.get_model_params()

        if mt == "rf":
            from sklearn.ensemble import RandomForestClassifier

            self.model = RandomForestClassifier(**params)
            return

        if mt == "lr":
            from sklearn.linear_model import LogisticRegression

            self.model = LogisticRegression(**params)
            return

        if mt == "lgbm":
            if check_model_availability("lgbm"):
                import lightgbm as lgb  # type: ignore

                self.model = lgb.LGBMClassifier(**params)
                return
            # fallback
            self.config.model_type = "rf"
            self.create_model()
            return

        if mt == "xgb":
            if check_model_availability("xgb"):
                import xgboost as xgb  # type: ignore

                self.model = xgb.XGBClassifier(**params)
                return
            # fallback
            self.config.model_type = "rf"
            self.create_model()
            return

        raise ValueError(f"Unsupported model_type: {self.config.model_type}")

    def train(self, X: pd.DataFrame, y: pd.Series, verbose: bool = True) -> Dict[str, Any]:
        if self.model is None:
            self.create_model()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=float(self.config.test_size),
            random_state=int(self.config.seed),
            stratify=y,
        )

        self.model.fit(X_train, y_train)

        # Scores/probabilities
        if hasattr(self.model, "predict_proba"):
            y_score = self.model.predict_proba(X_test)[:, 1]
        elif hasattr(self.model, "decision_function"):
            s = np.asarray(self.model.decision_function(X_test), dtype=float)
            y_score = 1.0 / (1.0 + np.exp(-np.clip(s, -50, 50)))
        else:
            y_score = np.asarray(self.model.predict(X_test), dtype=float).ravel()
            y_score = np.clip(y_score, 0.0, 1.0)

        y_pred = (y_score >= 0.5).astype(int)

        metrics = self._compute_metrics(y_test.values, y_pred, y_score)

        cv_block = {}
        if int(self.config.cv_folds) and int(self.config.cv_folds) >= 2:
            cv = StratifiedKFold(
                n_splits=int(self.config.cv_folds),
                shuffle=True,
                random_state=int(self.config.seed),
            )
            cv_scores = cross_val_score(
                self.model,
                X_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
                n_jobs=int(self.config.n_jobs),
            )
            cv_block = {
                "cv_folds": int(self.config.cv_folds),
                "cv_auc_mean": float(np.mean(cv_scores)),
                "cv_auc_std": float(np.std(cv_scores)),
                "cv_auc_scores": [float(x) for x in cv_scores],
            }

        self.train_history = {
            "model_type": self.config.model_type.lower().strip(),
            "run_id": self.config.run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "train_size": int(X_train.shape[0]),
            "test_size": int(X_test.shape[0]),
            "feature_count": int(X.shape[1]),
            "positive_rate_test": float(np.mean(y_test.values)),
            **cv_block,
            **metrics,
        }

        if verbose:
            self._print_compact()

        return self.train_history

    def save_results(self) -> Dict[str, str]:
        # config
        Path(self.output_paths["config"]).write_text(
            json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # model
        joblib.dump(self.model, self.output_paths["model"])

        # metrics
        payload = {
            "config": self.config.to_dict(),
            "summary": self.train_history,
            "feature_names": self.feature_names or [],
        }
        Path(self.output_paths["metrics"]).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # placeholder for downstream threshold module (optional)
        if not Path(self.output_paths["threshold_report"]).exists():
            Path(self.output_paths["threshold_report"]).write_text(
                json.dumps({"recommended_threshold": 0.5, "threshold_analysis": []}, indent=2),
                encoding="utf-8",
            )

        # minimal log
        Path(self.output_paths["logs"]).write_text(
            f"run_id={self.config.run_id}\nmodel={self.config.model_type}\n"
            f"roc_auc={self.train_history.get('roc_auc', 0):.6f}\n"
            f"pr_auc={self.train_history.get('pr_auc', 0):.6f}\n",
            encoding="utf-8",
        )

        return self.output_paths

    def run(
        self,
        data_source: str = "raw",
        sample_n: Optional[int] = None,
        data_path: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        X, y = self.load_data(data_source=data_source, sample_n=sample_n, data_path=data_path)
        self.train(X, y, verbose=verbose)
        self.save_results()
        return {"success": True, "output_paths": self.output_paths, "summary": self.train_history}

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        out = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else 0.0,
            "pr_auc": float(average_precision_score(y_true, y_score)),
            "confusion_matrix": cm.tolist(),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        }
        return out

    def _print_compact(self) -> None:
        r = self.train_history
        cm = r.get("confusion_matrix", [[0, 0], [0, 0]])
        print(
            f"phase3: model={r['model_type']} run={r['run_id']} "
            f"roc_auc={r.get('roc_auc', 0):.3f} pr_auc={r.get('pr_auc', 0):.3f} "
            f"p={r.get('precision', 0):.3f} r={r.get('recall', 0):.3f} f1={r.get('f1_score', 0):.3f} "
            f"cm=[[{cm[0][0]},{cm[0][1]}],[{cm[1][0]},{cm[1][1]}]]"
        )
