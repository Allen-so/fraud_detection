from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


@dataclass
class SelectionSummary:
    method: str
    n_selected: int
    selected_features: List[str]


def _numeric_xy_from_df(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found")

    x = df.drop(columns=[target_col])
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0).astype(int).to_numpy()

    cols = list(x.select_dtypes(include=[np.number]).columns)
    if not cols:
        return pd.DataFrame(index=df.index), y, []

    X = x[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return X, y, cols


def _numeric_xy_from_xy(X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if isinstance(X, pd.DataFrame):
        cols = list(X.select_dtypes(include=[np.number]).columns)
        Xn = X[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
        names = cols
    else:
        Xn = np.asarray(X)
        names = [f"feature_{i}" for i in range(Xn.shape[1])]

    yn = pd.to_numeric(pd.Series(y), errors="coerce").fillna(0.0).astype(int).to_numpy()
    return Xn, yn, names


def _minmax(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = np.array(list(scores.values()), dtype=float)
    vmin, vmax = float(vals.min()), float(vals.max())
    if abs(vmax - vmin) < 1e-12:
        return {k: 0.0 for k in scores}
    return {k: float((v - vmin) / (vmax - vmin)) for k, v in scores.items()}


def _to_dict(scores: Union[Dict[str, float], pd.Series]) -> Dict[str, float]:
    if isinstance(scores, pd.Series):
        return {str(k): float(v) for k, v in scores.to_dict().items()}
    return {str(k): float(v) for k, v in scores.items()}


def _as_series(scores: Dict[str, float]) -> pd.Series:
    if not scores:
        return pd.Series(dtype=float)
    return pd.Series(scores).sort_values(ascending=False)


class FeatureSelector:
    """
    Feature selection for binary classification.

    Notebook-friendly:
      - correlation_analysis / mutual_information / rfe / feature_importance return pd.Series (supports .head()).

    Pipeline-friendly:
      - method_scores stores raw dicts
      - ensemble_scores returns dict
      - select_top_features returns List[str]
    """

    def __init__(self, verbose: bool = False, random_state: int = 42) -> None:
        self.verbose = bool(verbose)
        self.random_state = int(random_state)
        self.feature_scores: Dict[str, float] = {}
        self.method_scores: Dict[str, Dict[str, float]] = {}
        self.selected_features: List[str] = []

    def correlation_analysis(self, df: pd.DataFrame, target_col: str = "Class") -> pd.Series:
        X, y, cols = _numeric_xy_from_df(df, target_col)
        if not cols:
            s = pd.Series(dtype=float)
            self.method_scores["correlation"] = {}
            return s

        y_s = pd.Series(y, index=df.index)
        corr = X.corrwith(y_s).abs().fillna(0.0)
        scores = {c: float(corr.loc[c]) for c in cols}
        self.method_scores["correlation"] = scores
        return _as_series(scores)

    def mutual_information(self, df: pd.DataFrame, target_col: str = "Class") -> pd.Series:
        X, y, cols = _numeric_xy_from_df(df, target_col)
        if not cols:
            s = pd.Series(dtype=float)
            self.method_scores["mutual_info"] = {}
            return s

        mi = mutual_info_classif(X.to_numpy(), y, random_state=self.random_state)
        scores = {c: float(v) for c, v in zip(cols, mi)}
        self.method_scores["mutual_info"] = scores
        return _as_series(scores)

    def recursive_feature_elimination(
        self,
        df: pd.DataFrame,
        target_col: str = "Class",
        n_features: int = 20,
        estimator: Optional[Any] = None,
    ) -> pd.Series:
        X, y, cols = _numeric_xy_from_df(df, target_col)
        if not cols:
            s = pd.Series(dtype=float)
            self.method_scores["rfe"] = {}
            return s

        if estimator is None:
            estimator = LogisticRegression(
                max_iter=2000,
                solver="liblinear",
                class_weight="balanced",
                random_state=self.random_state,
            )

        k = max(1, min(int(n_features), len(cols)))
        rfe = RFE(estimator, n_features_to_select=k)
        rfe.fit(X.to_numpy(), y)

        ranks = rfe.ranking_.astype(float)
        scores = {c: float(1.0 / r) for c, r in zip(cols, ranks)}
        self.method_scores["rfe"] = scores
        return _as_series(scores)

    def feature_importance(
        self,
        X_or_df: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        target_col: str = "Class",
        n_estimators: int = 200,
    ) -> pd.Series:
        # supports both:
        # - feature_importance(df, target_col="Class")
        # - feature_importance(X, y)
        if y is None and isinstance(X_or_df, pd.DataFrame) and target_col in X_or_df.columns:
            X, y_arr, cols = _numeric_xy_from_df(X_or_df, target_col)
            Xn = X.to_numpy()
            yn = y_arr
            names = cols
        else:
            Xn, yn, names = _numeric_xy_from_xy(X_or_df, y)

        if Xn.size == 0 or len(names) == 0:
            self.method_scores["rf_importance"] = {}
            return pd.Series(dtype=float)

        clf = RandomForestClassifier(
            n_estimators=int(n_estimators),
            random_state=self.random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
        clf.fit(Xn, yn)

        imp = np.asarray(getattr(clf, "feature_importances_", np.zeros(len(names))), dtype=float)
        scores = {c: float(v) for c, v in zip(names, imp)}
        self.method_scores["rf_importance"] = scores
        return _as_series(scores)

    def ensemble_scores(
        self,
        df: pd.DataFrame,
        target_col: str = "Class",
        methods: Sequence[str] = ("correlation", "mutual_info", "rfe", "rf_importance"),
        weights: Optional[Dict[str, float]] = None,
        n_features_for_rfe: int = 20,
        n_estimators_for_rf: int = 200,
    ) -> Dict[str, float]:
        X, _, cols = _numeric_xy_from_df(df, target_col)
        if not cols:
            self.feature_scores = {}
            return {}

        weights = weights or {}
        pooled = {c: 0.0 for c in cols}
        wsum = 0.0

        for m in methods:
            m = m.strip().lower()
            if m == "correlation":
                raw = _to_dict(self.correlation_analysis(df, target_col))
            elif m == "mutual_info":
                raw = _to_dict(self.mutual_information(df, target_col))
            elif m == "rfe":
                raw = _to_dict(self.recursive_feature_elimination(df, target_col, n_features=n_features_for_rfe))
            elif m in {"rf", "rf_importance", "feature_importance"}:
                raw = _to_dict(self.feature_importance(df, target_col=target_col, n_estimators=n_estimators_for_rf))
            else:
                continue

            norm = _minmax(raw)
            w = float(weights.get(m, 1.0))
            wsum += w
            for c in cols:
                pooled[c] += w * float(norm.get(c, 0.0))

        if wsum <= 0:
            self.feature_scores = {c: 0.0 for c in cols}
            return self.feature_scores

        self.feature_scores = {c: float(v / wsum) for c, v in pooled.items()}
        return self.feature_scores

    def select_top_features(
        self,
        df: pd.DataFrame,
        target_col: str = "Class",
        n_features: int = 20,
        methods: Sequence[str] = ("correlation", "mutual_info", "rfe", "rf_importance"),
        weights: Optional[Dict[str, float]] = None,
    ) -> List[str]:
        scores = self.ensemble_scores(
            df,
            target_col=target_col,
            methods=methods,
            weights=weights,
            n_features_for_rfe=max(5, min(int(n_features), 50)),
            n_estimators_for_rf=200,
        )

        cols = [c for c in df.columns if c != target_col]
        k = max(1, min(int(n_features), len(cols)))

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        picked = [c for c, _ in ranked if c in cols][:k] or cols[:k]

        self.selected_features = picked
        return picked

    def summary(self, method: str = "ensemble") -> SelectionSummary:
        return SelectionSummary(method=method, n_selected=len(self.selected_features), selected_features=list(self.selected_features))
