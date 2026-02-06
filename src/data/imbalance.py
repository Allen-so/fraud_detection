from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.under_sampling import NearMiss, RandomUnderSampler
from sklearn.utils import class_weight


class ImbalanceHandler:
    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.sampling_methods_applied: List[Dict[str, Any]] = []
        self.class_distribution: Dict[str, Any] = {}

    @staticmethod
    def _ensure_class_labels(y: Union[pd.Series, np.ndarray]) -> pd.Series:
        y_series = pd.Series(y).copy()
        if pd.api.types.is_integer_dtype(y_series):
            return y_series

        try:
            return y_series.astype(int)
        except Exception:
            return pd.qcut(y_series, q=5, labels=False, duplicates="drop").astype(int)

    @staticmethod
    def _wrap_resampled(X_in: Any, y_in: Any, X_resampled: Any, y_resampled: Any) -> Tuple[Any, Any]:
        if isinstance(X_in, pd.DataFrame):
            X_out = pd.DataFrame(X_resampled, columns=X_in.columns)
        else:
            X_out = X_resampled

        if isinstance(y_in, (pd.Series, pd.DataFrame)):
            y_out = pd.Series(y_resampled, name=getattr(y_in, "name", None))
        else:
            y_out = y_resampled

        return X_out, y_out

    def analyze_class_distribution(self, y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
        y_processed = self._ensure_class_labels(y)
        counts = y_processed.value_counts()
        percentages = y_processed.value_counts(normalize=True) * 100

        dist = {
            "class_counts": {int(k): int(v) for k, v in counts.to_dict().items()},
            "class_percentages": {int(k): float(v) for k, v in percentages.to_dict().items()},
            "total_samples": int(len(y_processed)),
            "num_classes": int(len(counts)),
            "imbalance_ratio": float(counts.max() / counts.min()) if int(counts.min()) > 0 else float("inf"),
        }

        self.class_distribution = dist
        return dist

    def apply_smote(self, X: Any, y: Any, sampling_strategy: str = "auto", k_neighbors: int = 5) -> Tuple[Any, Any]:
        y_processed = self._ensure_class_labels(y)
        original_dist = self.analyze_class_distribution(y_processed)

        sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=self.random_state, k_neighbors=k_neighbors)
        X_res, y_res = sampler.fit_resample(X, y_processed)
        X_out, y_out = self._wrap_resampled(X, y, X_res, y_res)

        resampled_dist = self.analyze_class_distribution(y_out)

        self.sampling_methods_applied.append(
            {
                "method": "SMOTE",
                "sampling_strategy": sampling_strategy,
                "k_neighbors": k_neighbors,
                "original_shape": tuple(getattr(X, "shape", (len(X),))),
                "resampled_shape": tuple(getattr(X_out, "shape", (len(X_out),))),
                "original_distribution": original_dist,
                "resampled_distribution": resampled_dist,
            }
        )
        return X_out, y_out

    def apply_adasyn(self, X: Any, y: Any, sampling_strategy: str = "auto", n_neighbors: int = 5) -> Tuple[Any, Any]:
        y_processed = self._ensure_class_labels(y)
        original_dist = self.analyze_class_distribution(y_processed)

        sampler = ADASYN(sampling_strategy=sampling_strategy, random_state=self.random_state, n_neighbors=n_neighbors)
        X_res, y_res = sampler.fit_resample(X, y_processed)
        X_out, y_out = self._wrap_resampled(X, y, X_res, y_res)

        resampled_dist = self.analyze_class_distribution(y_out)

        self.sampling_methods_applied.append(
            {
                "method": "ADASYN",
                "sampling_strategy": sampling_strategy,
                "n_neighbors": n_neighbors,
                "original_shape": tuple(getattr(X, "shape", (len(X),))),
                "resampled_shape": tuple(getattr(X_out, "shape", (len(X_out),))),
                "original_distribution": original_dist,
                "resampled_distribution": resampled_dist,
            }
        )
        return X_out, y_out

    def apply_undersampling(
        self, X: Any, y: Any, sampling_strategy: str = "auto", method: str = "random"
    ) -> Tuple[Any, Any]:
        y_processed = self._ensure_class_labels(y)
        original_dist = self.analyze_class_distribution(y_processed)

        if method == "random":
            sampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=self.random_state)
        elif method == "nearmiss":
            sampler = NearMiss(sampling_strategy=sampling_strategy, version=1)
        else:
            raise ValueError(f"Unsupported undersampling method: {method}")

        X_res, y_res = sampler.fit_resample(X, y_processed)
        X_out, y_out = self._wrap_resampled(X, y, X_res, y_res)
        resampled_dist = self.analyze_class_distribution(y_out)

        self.sampling_methods_applied.append(
            {
                "method": f"Undersampling_{method}",
                "sampling_strategy": sampling_strategy,
                "original_shape": tuple(getattr(X, "shape", (len(X),))),
                "resampled_shape": tuple(getattr(X_out, "shape", (len(X_out),))),
                "original_distribution": original_dist,
                "resampled_distribution": resampled_dist,
            }
        )
        return X_out, y_out

    def apply_combined_sampling(self, X: Any, y: Any, method: str = "smotetomek") -> Tuple[Any, Any]:
        y_processed = self._ensure_class_labels(y)
        original_dist = self.analyze_class_distribution(y_processed)

        if method == "smotetomek":
            sampler = SMOTETomek(random_state=self.random_state)
        elif method == "smoteenn":
            sampler = SMOTEENN(random_state=self.random_state)
        else:
            raise ValueError(f"Unsupported combined sampling method: {method}")

        X_res, y_res = sampler.fit_resample(X, y_processed)
        X_out, y_out = self._wrap_resampled(X, y, X_res, y_res)
        resampled_dist = self.analyze_class_distribution(y_out)

        self.sampling_methods_applied.append(
            {
                "method": f"Combined_{method}",
                "original_shape": tuple(getattr(X, "shape", (len(X),))),
                "resampled_shape": tuple(getattr(X_out, "shape", (len(X_out),))),
                "original_distribution": original_dist,
                "resampled_distribution": resampled_dist,
            }
        )
        return X_out, y_out

    def calculate_class_weights(self, y: Any, method: str = "balanced") -> Dict[int, float]:
        y_processed = self._ensure_class_labels(y)
        classes = np.unique(y_processed)

        if method != "balanced":
            raise ValueError("Only 'balanced' class weights are supported.")

        weights = class_weight.compute_class_weight(class_weight="balanced", classes=classes, y=y_processed)
        return {int(c): float(w) for c, w in zip(classes, weights)}

    def apply_class_weights(self, X: Any, y: Any, estimator: Any, method: str = "balanced") -> Any:
        weights = self.calculate_class_weights(y, method=method)

        if hasattr(estimator, "set_params"):
            try:
                estimator.set_params(class_weight=weights)
            except Exception:
                pass

        self.sampling_methods_applied.append(
            {"method": f"ClassWeights_{method}", "class_weights": weights, "estimator_type": type(estimator).__name__}
        )
        return estimator

    def compare_sampling_methods(self, X: Any, y: Any, methods: Optional[List[str]] = None) -> Dict[str, Any]:
        methods = methods or ["smote", "adasyn", "undersampling_random", "smotetomek"]
        results: Dict[str, Any] = {}

        for method in methods:
            try:
                if method == "smote":
                    Xr, yr = self.apply_smote(X, y)
                elif method == "adasyn":
                    Xr, yr = self.apply_adasyn(X, y)
                elif method == "undersampling_random":
                    Xr, yr = self.apply_undersampling(X, y, method="random")
                elif method == "undersampling_nearmiss":
                    Xr, yr = self.apply_undersampling(X, y, method="nearmiss")
                elif method == "smotetomek":
                    Xr, yr = self.apply_combined_sampling(X, y, method="smotetomek")
                elif method == "smoteenn":
                    Xr, yr = self.apply_combined_sampling(X, y, method="smoteenn")
                else:
                    continue

                counts = pd.Series(yr).value_counts().to_dict()
                total = float(len(yr))
                percentages = {int(k): float(v) / total * 100.0 for k, v in counts.items()}

                results[method] = {
                    "X_shape": tuple(getattr(Xr, "shape", (len(Xr),))),
                    "y_shape": (int(len(yr)),),
                    "class_counts": {int(k): int(v) for k, v in counts.items()},
                    "class_percentages": percentages,
                    "imbalance_ratio": float(max(counts.values()) / min(counts.values()))
                    if min(counts.values()) > 0
                    else float("inf"),
                }
            except Exception as e:
                results[method] = {"error": str(e)}

        return results

    def get_handling_summary(self) -> Dict[str, Any]:
        return {
            "methods_applied": list(self.sampling_methods_applied),
            "original_distribution": dict(self.class_distribution),
            "num_methods_applied": int(len(self.sampling_methods_applied)),
        }
