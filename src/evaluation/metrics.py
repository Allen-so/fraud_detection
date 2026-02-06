from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


ArrayLike = Union[np.ndarray, Sequence]


def _as_1d_array(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x)
    return arr.ravel()


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


class ModelEvaluator:
    """Compute and persist classification metrics (fraud-friendly)."""

    def __init__(self, model: Any = None, feature_names: Optional[Sequence[str]] = None):
        self.model = model
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.results: Dict[str, Any] = {}

    def evaluate(
        self,
        X_test: Union[pd.DataFrame, np.ndarray],
        y_test: ArrayLike,
        y_pred: Optional[ArrayLike] = None,
        y_score: Optional[ArrayLike] = None,
        threshold: float = 0.5,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate a binary classifier.

        - y_score: probability for class=1 (fraud).
        - threshold: converts y_score -> y_pred.
        """
        if X_test is None or y_test is None:
            raise ValueError("X_test and y_test must not be None.")

        y_true = _as_1d_array(y_test).astype(int)

        if y_pred is None or y_score is None:
            if self.model is None:
                raise ValueError("Provide (y_pred, y_score) or set self.model.")
            y_score = self._predict_score(X_test)
            y_pred = (y_score >= float(threshold)).astype(int)
        else:
            y_score = _as_1d_array(y_score).astype(float)
            y_pred = _as_1d_array(y_pred).astype(int)

        metrics = self._basic_metrics(y_true, y_pred, y_score)
        roc = self._roc_curve(y_true, y_score)
        pr = self._pr_curve(y_true, y_score)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

        self.results = {
            **metrics,
            **roc,
            **pr,
            "confusion_matrix": cm,
            "classification_report": report,
            "threshold": float(threshold),
            "test_size": int(len(y_true)),
            "positive_rate": float(np.mean(y_true)),
        }

        if verbose:
            self._print_compact()

        return self.results

    def save(self, output_dir: str, name: str = "metrics") -> Path:
        """Save results as JSON: <output_dir>/<name>.json"""
        if not self.results:
            raise ValueError("No results. Call evaluate() first.")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{name}.json"
        path.write_text(json.dumps(self.results, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def feature_importance(self, model: Any = None) -> Optional[pd.DataFrame]:
        """Return feature importance if the model supports it."""
        model = model or self.model
        if model is None:
            return None

        importance = None
        if hasattr(model, "feature_importances_"):
            importance = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            importance = np.abs(coef[0]) if coef.ndim > 1 else np.abs(coef)

        if importance is None:
            return None

        names = self.feature_names or [f"feature_{i}" for i in range(len(importance))]
        return (
            pd.DataFrame({"feature": names, "importance": importance})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def _predict_score(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)
            return np.asarray(proba)[:, 1].astype(float)

        if hasattr(self.model, "decision_function"):
            scores = np.asarray(self.model.decision_function(X), dtype=float)
            return _sigmoid(scores)

        scores = np.asarray(self.model.predict(X), dtype=float).ravel()
        return np.clip(scores, 0.0, 1.0)

    def _basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
        out: Dict[str, float] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        }

        # ROC AUC requires both classes present
        if len(np.unique(y_true)) == 2:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        else:
            out["roc_auc"] = 0.0

        # PR AUC (Average Precision) is the standard choice for imbalanced problems
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
        return out

    def _roc_curve(self, y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
        if len(np.unique(y_true)) != 2:
            return {"roc_curve": {"fpr": [], "tpr": [], "thresholds": []}}
        fpr, tpr, thr = roc_curve(y_true, y_score)
        return {"roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thr.tolist()}}

    def _pr_curve(self, y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
        precision, recall, thr = precision_recall_curve(y_true, y_score)
        return {
            "pr_curve": {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "thresholds": thr.tolist(),
            }
        }

    def _print_compact(self) -> None:
        r = self.results
        cm = r.get("confusion_matrix", [[0, 0], [0, 0]])
        print(
            f"metrics(thr={r['threshold']:.3f}): "
            f"p={r['precision']:.3f} r={r['recall']:.3f} f1={r['f1_score']:.3f} "
            f"roc_auc={r['roc_auc']:.3f} pr_auc={r['pr_auc']:.3f} | "
            f"cm=[[{cm[0][0]},{cm[0][1]}],[{cm[1][0]},{cm[1][1]}]]"
        )
