"""
Feature extraction utilities.

This module generates engineered features from the raw fraud dataset
(e.g., time-based, amount-based, interactions, polynomial terms).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

logger = logging.getLogger(__name__)


def _as_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


@dataclass
class ExtractionSummary:
    created_features: List[str]
    dropped_correlated: List[str]


class FeatureExtractor:
    """
    Feature extractor.

    - Methods return a new DataFrame (do not modify input in-place).
    - Created feature names are tracked in `created_features`.
    """

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.created_features: List[str] = []
        self.dropped_correlated: List[str] = []

    def _log(self, msg: str) -> None:
        if self.verbose:
            logger.info(msg)

    def _track(self, cols: Iterable[str]) -> None:
        for c in cols:
            if c and c not in self.created_features:
                self.created_features.append(c)

    def create_time_features(self, df: pd.DataFrame, time_col: str = "Time") -> pd.DataFrame:
        if time_col not in df.columns:
            return df.copy()

        out = df.copy()
        t = _as_numeric(out[time_col]).fillna(0.0)

        seconds_in_day = 24 * 3600
        hour = ((t % seconds_in_day) // 3600).astype(int)
        day = (t // seconds_in_day).astype(int)

        out["hour_of_day"] = hour
        out["day_index"] = day

        angle = 2.0 * np.pi * (hour / 24.0)
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)

        out["is_night"] = ((hour < 6) | (hour >= 22)).astype(int)

        self._track(["hour_of_day", "day_index", "hour_sin", "hour_cos", "is_night"])
        return out

    def create_amount_features(self, df: pd.DataFrame, amount_col: str = "Amount") -> pd.DataFrame:
        if amount_col not in df.columns:
            return df.copy()

        out = df.copy()
        a = _as_numeric(out[amount_col]).fillna(0.0)

        out["amount_log1p"] = np.log1p(np.clip(a, a_min=0.0, a_max=None))
        out["amount_sqrt"] = np.sqrt(np.clip(a, a_min=0.0, a_max=None))

        med = float(np.nanmedian(a))
        q1 = float(np.nanpercentile(a, 25))
        q3 = float(np.nanpercentile(a, 75))
        iqr = max(q3 - q1, 1e-12)
        out["amount_robust_z"] = (a - med) / iqr

        self._track(["amount_log1p", "amount_sqrt", "amount_robust_z"])
        return out

    def create_interaction_features(
        self,
        df: pd.DataFrame,
        feature_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        max_features: int = 5,
        eps: float = 1e-8,
    ) -> pd.DataFrame:
        """
        Create pairwise interaction features for a small subset of numeric columns:
        - product: A*B
        - ratio: A/(B+eps)
        - diff: A-B

        If feature_pairs is None, select `max_features` numeric columns by variance and build all pairs.
        """
        out = df.copy()
        num_cols = [c for c in out.select_dtypes(include=[np.number]).columns if c != "Class"]
        if len(num_cols) < 2:
            return out

        if feature_pairs is None:
            variances = out[num_cols].var().sort_values(ascending=False)
            selected = list(variances.head(max_features).index)
            feature_pairs = [
                (selected[i], selected[j])
                for i in range(len(selected))
                for j in range(i + 1, len(selected))
            ]

        created: List[str] = []
        for a, b in feature_pairs:
            if a not in out.columns or b not in out.columns:
                continue

            a_s = _as_numeric(out[a]).fillna(0.0)
            b_s = _as_numeric(out[b]).fillna(0.0)

            prod = f"{a}_x_{b}"
            ratio = f"{a}_div_{b}"
            diff = f"{a}_minus_{b}"

            out[prod] = a_s * b_s
            out[ratio] = a_s / (b_s + eps)
            out[diff] = a_s - b_s

            created.extend([prod, ratio, diff])

        self._track(created)
        return out

    def create_polynomial_features(
        self,
        df: pd.DataFrame,
        features: Optional[Sequence[str]] = None,
        degree: int = 2,
        include_bias: bool = False,
        max_features: int = 5,
    ) -> pd.DataFrame:
        """
        Add polynomial terms for a small set of numeric features.

        If `features` is None, pick up to `max_features` numeric columns by variance (excluding 'Class').
        """
        out = df.copy()
        num_cols = [c for c in out.select_dtypes(include=[np.number]).columns if c != "Class"]
        if not num_cols:
            return out

        if features is None:
            variances = out[num_cols].var().sort_values(ascending=False)
            features = list(variances.head(max_features).index)

        features = [c for c in features if c in out.columns and c != "Class"]
        if len(features) < 2:
            return out

        X = out[features].apply(_as_numeric).fillna(0.0).to_numpy()
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        X_poly = poly.fit_transform(X)

        poly_feature_names = poly.get_feature_names_out(features)
        poly_df = pd.DataFrame(X_poly, columns=poly_feature_names, index=out.index)

        new_cols = [c for c in poly_df.columns if c not in features]
        poly_df = poly_df[new_cols].add_prefix("poly__")

        out = pd.concat([out, poly_df], axis=1)
        self._track(list(poly_df.columns))
        return out

    def create_aggregate_features(
        self,
        df: pd.DataFrame,
        group_col: str,
        agg_cols: Optional[Sequence[str]] = None,
        prefix: str = "agg",
    ) -> pd.DataFrame:
        """
        Create group-level aggregate features (mean/std/min/max/count).
        If group_col is missing, this is a no-op.
        """
        if group_col not in df.columns:
            return df.copy()

        out = df.copy()
        if agg_cols is None:
            agg_cols = [
                c for c in out.select_dtypes(include=[np.number]).columns
                if c not in {group_col, "Class"}
            ]

        agg_cols = [c for c in agg_cols if c in out.columns]
        if not agg_cols:
            return out

        grouped = out.groupby(group_col)[list(agg_cols)]
        agg = grouped.agg(["mean", "std", "min", "max", "count"])
        agg.columns = [f"{prefix}__{c}__{stat}" for c, stat in agg.columns.to_flat_index()]

        out = out.join(agg, on=group_col)
        self._track(list(agg.columns))
        return out

    def remove_highly_correlated_features(self, df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """
        Remove highly correlated numeric features (|corr| > threshold), keeping 'Class' if present.
        """
        out = df.copy()
        numeric_cols = [c for c in out.select_dtypes(include=[np.number]).columns if c != "Class"]
        if len(numeric_cols) < 2:
            return out

        corr = out[numeric_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

        to_drop = [col for col in upper.columns if (upper[col] > threshold).any()]
        self.dropped_correlated = to_drop

        if to_drop:
            out = out.drop(columns=to_drop)

        return out

    def get_extraction_summary(self) -> Dict[str, object]:
        return {
            "created_features": list(self.created_features),
            "n_created": len(self.created_features),
            "dropped_correlated": list(self.dropped_correlated),
            "n_dropped_correlated": len(self.dropped_correlated),
        }
