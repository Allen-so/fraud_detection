from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def _as_1d(x) -> np.ndarray:
    return np.asarray(x).ravel()


class ThresholdOptimizer:
    """Threshold sweep + best operating point selection for binary classification."""

    def __init__(self, y_true: np.ndarray, y_score: np.ndarray, thresholds: Optional[np.ndarray] = None):
        self.y_true = _as_1d(y_true).astype(int)
        self.y_score = _as_1d(y_score).astype(float)
        self.thresholds = thresholds if thresholds is not None else np.linspace(0.01, 0.99, 99)
        self.results: List[Dict[str, Any]] = []

    def analyze_thresholds(self, reset: bool = True) -> List[Dict[str, Any]]:
        if reset:
            self.results = []

        y = self.y_true
        s = self.y_score

        for t in self.thresholds:
            t = float(t)
            y_pred = (s >= t).astype(int)

            p = float(precision_score(y, y_pred, zero_division=0))
            r = float(recall_score(y, y_pred, zero_division=0))
            f1 = float(f1_score(y, y_pred, zero_division=0))

            tp = int(((y_pred == 1) & (y == 1)).sum())
            fp = int(((y_pred == 1) & (y == 0)).sum())
            fn = int(((y_pred == 0) & (y == 1)).sum())
            tn = int(((y_pred == 0) & (y == 0)).sum())

            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            youden_j = float(r - fpr)

            self.results.append(
                {
                    "threshold": t,
                    "precision": p,
                    "recall": r,
                    "f1_score": f1,
                    "positive_rate": float(y_pred.mean()),
                    "true_positive": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "true_negative": tn,
                    "youden_j": youden_j,
                }
            )

        return self.results

    def find_optimal_threshold(self, metric: str = "f1_score") -> Dict[str, Any]:
        if not self.results:
            self.analyze_thresholds()

        key = metric.strip().lower()
        if key not in {"f1_score", "youden_j", "precision", "recall"}:
            raise ValueError(f"Unsupported metric: {metric}")

        return max(self.results, key=lambda d: float(d[key]))

    def find_balanced_threshold(self, min_precision: float = 0.8, min_recall: float = 0.8) -> Dict[str, Any]:
        if not self.results:
            self.analyze_thresholds()

        candidates = [r for r in self.results if r["precision"] >= min_precision and r["recall"] >= min_recall]
        if candidates:
            return max(candidates, key=lambda d: d["f1_score"])

        # fallback: closest to constraints (L1 distance), then best F1
        def dist(d: Dict[str, Any]) -> float:
            return max(0.0, min_precision - d["precision"]) + max(0.0, min_recall - d["recall"])

        best = min(self.results, key=dist)
        best_d = dist(best)
        tied = [r for r in self.results if abs(dist(r) - best_d) < 1e-12]
        return max(tied, key=lambda d: d["f1_score"])

    def generate_threshold_report(self, min_precision: float = 0.8, min_recall: float = 0.8) -> Dict[str, Any]:
        if not self.results:
            self.analyze_thresholds()

        best_f1 = self.find_optimal_threshold("f1_score")
        best_youden = self.find_optimal_threshold("youden_j")
        best_precision = self.find_optimal_threshold("precision")
        best_recall = self.find_optimal_threshold("recall")
        balanced = self.find_balanced_threshold(min_precision=min_precision, min_recall=min_recall)

        f1s = [r["f1_score"] for r in self.results]
        ps = [r["precision"] for r in self.results]
        rs = [r["recall"] for r in self.results]

        return {
            "threshold_analysis": self.results,
            "optimal_thresholds": {
                "f1_score": best_f1,
                "youden_j": best_youden,
                "precision": best_precision,
                "recall": best_recall,
                "balanced": balanced,
            },
            "statistics": {
                "f1_score_range": [float(min(f1s)), float(max(f1s))],
                "precision_range": [float(min(ps)), float(max(ps))],
                "recall_range": [float(min(rs)), float(max(rs))],
                "recommended_threshold": float(best_f1["threshold"]),
            },
        }

    def save_report(self, filepath: str, min_precision: float = 0.8, min_recall: float = 0.8) -> Path:
        report = self.generate_threshold_report(min_precision=min_precision, min_recall=min_recall)

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        # Minimal human-readable summary
        s = report["optimal_thresholds"]["f1_score"]
        summary = (
            f"best_f1_threshold={s['threshold']:.4f}\n"
            f"precision={s['precision']:.4f}\n"
            f"recall={s['recall']:.4f}\n"
            f"f1_score={s['f1_score']:.4f}\n"
        )
        (path.with_suffix("").with_suffix(".summary.txt")).write_text(summary, encoding="utf-8")
        return path
