from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


class DataPreprocessor:
    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.scaler = None
        self.outlier_threshold = 3.0

    def handle_missing_values(self, df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
        df_clean = df.copy()
        if int(df_clean.isnull().sum().sum()) == 0:
            return df_clean

        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        if strategy == "mean":
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
        elif strategy == "median":
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        elif strategy == "mode":
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mode(dropna=True).iloc[0])
        elif strategy == "drop":
            df_clean = df_clean.dropna()
        else:
            raise ValueError(f"Unsupported missing-value strategy: {strategy}")

        categorical_cols = df_clean.select_dtypes(include=["object", "category"]).columns
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                mode_val = df_clean[col].mode(dropna=True)
                if len(mode_val):
                    df_clean[col] = df_clean[col].fillna(mode_val.iloc[0])

        return df_clean

    def detect_outliers(self, df: pd.DataFrame, method: str = "zscore") -> List[Any]:
        df_numeric = df.select_dtypes(include=[np.number])
        if df_numeric.empty:
            return []

        if method == "zscore":
            z = np.abs(stats.zscore(df_numeric, nan_policy="omit"))
            z = np.nan_to_num(z, nan=0.0, posinf=np.inf, neginf=np.inf)
            mask = (z > self.outlier_threshold).any(axis=1)
            return df_numeric.index[mask].tolist()

        if method == "iqr":
            outliers = set()
            for col in df_numeric.columns:
                q1 = df_numeric[col].quantile(0.25)
                q3 = df_numeric[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                idx = df_numeric.index[(df_numeric[col] < lower) | (df_numeric[col] > upper)]
                outliers.update(idx.tolist())
            return list(outliers)

        raise ValueError(f"Unsupported outlier detection method: {method}")

    def handle_outliers(self, df: pd.DataFrame, method: str = "cap") -> pd.DataFrame:
        df_processed = df.copy()
        outliers = self.detect_outliers(df_processed)
        if not outliers:
            return df_processed

        if method == "cap":
            df_numeric = df_processed.select_dtypes(include=[np.number])
            for col in df_numeric.columns:
                lo = df_numeric[col].quantile(0.01)
                hi = df_numeric[col].quantile(0.99)
                df_processed[col] = df_processed[col].clip(lower=lo, upper=hi)
            return df_processed

        if method == "remove":
            return df_processed.drop(index=outliers)

        if method == "ignore":
            return df_processed

        raise ValueError(f"Unsupported outlier handling method: {method}")

    def scale_features(
        self, df: pd.DataFrame, method: str = "standard", exclude_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        exclude = set(exclude_cols or [])
        df_scaled = df.copy()

        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns.tolist()
        scale_cols = [c for c in numeric_cols if c not in exclude]
        if not scale_cols:
            return df_scaled

        if method == "standard":
            self.scaler = StandardScaler()
        elif method == "robust":
            self.scaler = RobustScaler()
        elif method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unsupported scaling method: {method}")

        df_scaled[scale_cols] = self.scaler.fit_transform(df_scaled[scale_cols])
        return df_scaled

    def split_data(
        self, df: pd.DataFrame, target_col: str, test_size: float = 0.2, stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        if target_col not in df.columns:
            raise ValueError(f"Target column not found: {target_col}")

        X = df.drop(columns=[target_col])
        y = df[target_col]
        stratify_param = y if stratify else None

        return train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_param,
        )

    def get_preprocessing_summary(self, df_before: pd.DataFrame, df_after: pd.DataFrame) -> Dict[str, Any]:
        return {
            "original_shape": tuple(df_before.shape),
            "processed_shape": tuple(df_after.shape),
            "missing_values_before": int(df_before.isnull().sum().sum()),
            "missing_values_after": int(df_after.isnull().sum().sum()),
            "outliers_detected": int(len(self.detect_outliers(df_before))),
            "numeric_features": int(df_before.select_dtypes(include=[np.number]).shape[1]),
            "categorical_features": int(df_before.select_dtypes(include=["object", "category"]).shape[1]),
        }
