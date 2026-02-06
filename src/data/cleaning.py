from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


class DataCleaner:
    def __init__(self) -> None:
        self.cleaning_report: Dict[str, Any] = {}

    def remove_duplicates(self, df: pd.DataFrame, subset=None, keep: str = "first") -> pd.DataFrame:
        df_clean = df.copy()
        duplicate_count = int(df_clean.duplicated(subset=subset, keep=False).sum())
        if duplicate_count == 0:
            self.cleaning_report["duplicates_removed"] = 0
            self.cleaning_report["remaining_duplicates"] = 0
            return df_clean

        original_len = len(df_clean)
        df_clean = df_clean.drop_duplicates(subset=subset, keep=keep)
        removed = int(original_len - len(df_clean))
        remaining = int(df_clean.duplicated(subset=subset, keep=False).sum())

        self.cleaning_report["duplicates_removed"] = removed
        self.cleaning_report["remaining_duplicates"] = remaining
        return df_clean

    def validate_data_types(
        self, df: pd.DataFrame, expected_types: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "columns_checked": [],
            "type_mismatches": [],
            "conversion_suggestions": [],
        }

        current_dtypes = df.dtypes.to_dict()

        if expected_types is None:
            expected_types = {}
            for col in df.columns:
                s = df[col]
                if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                    non_null = s.dropna()
                    sample = non_null.head(100) if len(non_null) else non_null
                    inferred = "categorical"
                    if len(sample):
                        try:
                            pd.to_datetime(sample, errors="raise")
                            inferred = "datetime"
                        except Exception:
                            try:
                                pd.to_numeric(sample, errors="raise")
                                inferred = "numeric"
                            except Exception:
                                inferred = "categorical"
                    expected_types[col] = inferred
                else:
                    expected_types[col] = str(s.dtype)

        for col, expected in expected_types.items():
            if col not in df.columns:
                report["type_mismatches"].append(
                    {"column": col, "issue": "column_missing", "suggestion": "check_column_name"}
                )
                continue

            current = str(current_dtypes[col])
            report["columns_checked"].append({"column": col, "current_type": current, "expected_type": expected})

            if expected == "datetime":
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    report["type_mismatches"].append(
                        {
                            "column": col,
                            "issue": f"current={current}, expected=datetime",
                            "suggestion": "use pd.to_datetime(errors='coerce')",
                        }
                    )
            elif expected == "numeric":
                if not pd.api.types.is_numeric_dtype(df[col]):
                    report["type_mismatches"].append(
                        {
                            "column": col,
                            "issue": f"current={current}, expected=numeric",
                            "suggestion": "use pd.to_numeric(errors='coerce')",
                        }
                    )
            elif expected == "categorical":
                if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_categorical_dtype(df[col])):
                    report["type_mismatches"].append(
                        {
                            "column": col,
                            "issue": f"current={current}, expected=categorical",
                            "suggestion": "use astype('category')",
                        }
                    )
            else:
                if current != expected:
                    report["type_mismatches"].append(
                        {
                            "column": col,
                            "issue": f"current={current}, expected={expected}",
                            "suggestion": f"use astype('{expected}')",
                        }
                    )

        return report

    def fix_data_types(self, df: pd.DataFrame, validation_report: Dict[str, Any]) -> pd.DataFrame:
        df_fixed = df.copy()
        fixes_applied = 0
        errors = []

        for mismatch in validation_report.get("type_mismatches", []):
            col = mismatch.get("column")
            suggestion = str(mismatch.get("suggestion", ""))
            if not col or col not in df_fixed.columns:
                continue

            try:
                if "pd.to_datetime" in suggestion:
                    df_fixed[col] = pd.to_datetime(df_fixed[col], errors="coerce")
                    fixes_applied += 1
                elif "pd.to_numeric" in suggestion:
                    df_fixed[col] = pd.to_numeric(df_fixed[col], errors="coerce")
                    fixes_applied += 1
                elif "astype('category')" in suggestion or 'astype("category")' in suggestion:
                    df_fixed[col] = df_fixed[col].astype("category")
                    fixes_applied += 1
                elif "astype(" in suggestion:
                    start = suggestion.find("astype(") + 6
                    end = suggestion.find(")", start)
                    target = suggestion[start:end].strip().strip("'\"")
                    if target:
                        df_fixed[col] = df_fixed[col].astype(target)
                        fixes_applied += 1
            except Exception as e:
                errors.append({"column": col, "error": str(e)})

        self.cleaning_report["type_fixes_applied"] = fixes_applied
        if errors:
            self.cleaning_report["type_fix_errors"] = errors
        return df_fixed

    def fix_inconsistent_values(
        self, df: pd.DataFrame, column_rules: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> pd.DataFrame:
        rules = column_rules or {}
        df_fixed = df.copy()
        fixes_applied = 0

        for col in df_fixed.columns:
            if col in rules and "allowed_values" in rules[col]:
                allowed_values = rules[col]["allowed_values"]
                default_value = rules[col].get("default", None)
                mask = ~df_fixed[col].isin(allowed_values) & df_fixed[col].notna()
                invalid_count = int(mask.sum())
                if invalid_count:
                    df_fixed.loc[mask, col] = default_value if default_value is not None else np.nan
                    fixes_applied += invalid_count

            if pd.api.types.is_object_dtype(df_fixed[col]) or pd.api.types.is_string_dtype(df_fixed[col]):
                s = df_fixed[col]
                non_null = s.notna()

                trimmed = s.copy()
                trimmed.loc[non_null] = s.loc[non_null].astype(str).str.strip()
                changed = int((s.loc[non_null] != trimmed.loc[non_null]).sum())
                if changed:
                    df_fixed[col] = trimmed
                    fixes_applied += changed

                unique_values = df_fixed[col].dropna().unique()
                if len(unique_values) < 20:
                    lowered = df_fixed[col].copy()
                    lowered.loc[non_null] = df_fixed[col].loc[non_null].astype(str).str.lower()
                    changed2 = int((df_fixed[col].loc[non_null].astype(str) != lowered.loc[non_null].astype(str)).sum())
                    if changed2:
                        df_fixed[col] = lowered
                        fixes_applied += changed2

        self.cleaning_report["value_fixes_applied"] = fixes_applied
        return df_fixed

    def detect_anomalies(self, df: pd.DataFrame, numeric_threshold: float = 5.0) -> Dict[str, Any]:
        report: Dict[str, Any] = {"numeric_anomalies": {}, "categorical_anomalies": {}, "date_anomalies": {}}

        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                q1 = s.quantile(0.25)
                q3 = s.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                extreme_low = int((s < lower).sum())
                extreme_high = int((s > upper).sum())
                if extreme_low or extreme_high:
                    report["numeric_anomalies"][col] = {
                        "extreme_low": extreme_low,
                        "extreme_high": extreme_high,
                        "lower_bound": float(lower),
                        "upper_bound": float(upper),
                    }

            elif pd.api.types.is_datetime64_any_dtype(s):
                now = pd.Timestamp.now()
                if s.max() > now:
                    report["date_anomalies"][col] = {
                        "future_dates": int((s > now).sum()),
                        "max_date": str(s.max()),
                    }

            else:
                value_counts = s.value_counts(dropna=True)
                total = int(s.dropna().shape[0])
                if total > 0:
                    rare = value_counts[value_counts < total * 0.01]
                    if len(rare):
                        report["categorical_anomalies"][col] = {
                            "rare_categories": rare.index.astype(str).tolist(),
                            "rare_counts": rare.values.astype(int).tolist(),
                            "total_categories": int(len(value_counts)),
                        }

        return report

    def get_cleaning_summary(self) -> Dict[str, Any]:
        return dict(self.cleaning_report)
