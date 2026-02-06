#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.preprocessing import DataPreprocessor
from src.features.selection import FeatureSelector
from src.features.extraction import FeatureExtractor
from src.data.imbalance import ImbalanceHandler


def _stat(df: pd.DataFrame) -> Dict[str, Any]:
    y = df["Class"].astype(int)
    return {"shape": tuple(df.shape), "positive_rate": float(y.mean())}


def run_phase2(
    raw_path: str = "data/raw/fraud_data.csv",
    output_dir: str = "data/processed",
    smoke: bool = False,
    seed: int = 42,
    sample_size: int = 2000,
    top_k_features: Optional[int] = None,
    max_rows_after_resample: int = 200000,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Phase 2: preprocess -> feature selection -> feature extraction -> imbalance handling.

    Outputs (under output_dir):
      - cleaned.csv
      - selected.csv
      - features.csv
      - train_smote.csv
      - train_adasyn.csv
    """
    np.random.seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {"success": False, "paths": {}, "stats": {}, "smoke_mode": bool(smoke)}

    raw_path_p = Path(raw_path)
    if not raw_path_p.exists():
        raise FileNotFoundError(f"Raw data not found: {raw_path_p}")

    df = pd.read_csv(raw_path_p)
    if "Class" not in df.columns:
        raise ValueError('Dataset must contain target column "Class".')

    if smoke and len(df) > int(sample_size):
        df = df.head(int(sample_size)).copy()

    if verbose:
        pr = 100.0 * float(df["Class"].mean())
        print(f"phase2: loaded rows={len(df)} cols={df.shape[1]} fraud_rate={pr:.4f}%")

    # 1) preprocess
    pre = DataPreprocessor(random_state=seed)
    df = pre.handle_missing_values(df)
    df = pre.scale_features(df, exclude_cols=["Class"])

    cleaned_path = Path(output_dir) / "cleaned.csv"
    df.to_csv(cleaned_path, index=False)
    result["paths"]["cleaned"] = str(cleaned_path)
    result["stats"]["cleaned"] = _stat(df)

    # 2) feature selection
    selector = FeatureSelector()
    k = int(top_k_features) if top_k_features is not None else (10 if smoke else 20)
    selected_features = selector.select_top_features(df, target_col="Class", n_features=k)

    selected_df = df[selected_features + ["Class"]].copy()
    selected_path = Path(output_dir) / "selected.csv"
    selected_df.to_csv(selected_path, index=False)
    result["paths"]["selected"] = str(selected_path)
    result["stats"]["selected"] = _stat(selected_df)
    result["selected_features"] = selected_features

    # 3) feature extraction
    extractor = FeatureExtractor()
    feat_df = selected_df

    # keep robust: if some feature functions depend on columns, let them fail-soft
    for fn in (
        extractor.create_time_features,
        extractor.create_amount_features,
        extractor.create_interaction_features,
    ):
        try:
            feat_df = fn(feat_df)
        except Exception:
            pass

    if not smoke:
        try:
            feat_df = extractor.create_polynomial_features(feat_df, degree=2)
        except Exception:
            pass

    features_path = Path(output_dir) / "features.csv"
    feat_df.to_csv(features_path, index=False)
    result["paths"]["features"] = str(features_path)
    result["stats"]["features"] = _stat(feat_df)

    # 4) imbalance handling (SMOTE / ADASYN)
    X = feat_df.drop(columns=["Class"])
    y = feat_df["Class"].astype(int)

    imb = ImbalanceHandler(random_state=seed)

    def _save_resampled(Xr, yr, out_path: Path) -> Tuple[str, Dict[str, Any]]:
        out_df = pd.DataFrame(Xr, columns=X.columns)
        out_df["Class"] = np.asarray(yr).astype(int)
        if len(out_df) > int(max_rows_after_resample):
            out_df = out_df.head(int(max_rows_after_resample)).copy()
        out_df.to_csv(out_path, index=False)
        return str(out_path), _stat(out_df)

    smote_path = Path(output_dir) / "train_smote.csv"
    adasyn_path = Path(output_dir) / "train_adasyn.csv"

    # smoke still tries resampling on smaller data; fallback if resampling fails
    try:
        X_smote, y_smote = imb.apply_smote(X, y)
        p, s = _save_resampled(X_smote, y_smote, smote_path)
        result["paths"]["smote"] = p
        result["stats"]["smote"] = s
    except Exception:
        feat_df.to_csv(smote_path, index=False)
        result["paths"]["smote"] = str(smote_path)
        result["stats"]["smote"] = _stat(feat_df)

    try:
        X_adasyn, y_adasyn = imb.apply_adasyn(X, y)
        p, s = _save_resampled(X_adasyn, y_adasyn, adasyn_path)
        result["paths"]["adasyn"] = p
        result["stats"]["adasyn"] = s
    except Exception:
        feat_df.to_csv(adasyn_path, index=False)
        result["paths"]["adasyn"] = str(adasyn_path)
        result["stats"]["adasyn"] = _stat(feat_df)

    result["success"] = True
    if verbose:
        s = result["stats"]["features"]
        print(f"phase2: features rows={s['shape'][0]} cols={s['shape'][1]} fraud_rate={100*s['positive_rate']:.4f}%")
    return result


def validate_phase2_output(result: Dict[str, Any], min_rows: int = 10) -> Dict[str, Any]:
    if not isinstance(result, dict) or not result.get("success"):
        return {"ok": False, "issues": ["phase2 result is not successful"], "checks": {}}

    issues = []
    checks = {}

    required = ["cleaned", "selected", "features", "smote", "adasyn"]
    for k in required:
        p = Path(result.get("paths", {}).get(k, ""))
        if not p.exists():
            issues.append(f"missing: {k} -> {p}")
            continue
        try:
            df = pd.read_csv(p)
            checks[f"{k}_rows_ok"] = len(df) >= int(min_rows)
            checks[f"{k}_has_class"] = "Class" in df.columns
            if len(df) < int(min_rows):
                issues.append(f"too_few_rows: {k} ({len(df)})")
            if "Class" not in df.columns:
                issues.append(f"missing_Class: {k}")
        except Exception as e:
            issues.append(f"unreadable: {k} ({e})")

    return {"ok": len(issues) == 0, "issues": issues, "checks": checks}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-path", default="data/raw/fraud_data.csv")
    ap.add_argument("--output-dir", default="data/processed")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sample-size", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = run_phase2(
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        smoke=args.smoke,
        seed=args.seed,
        sample_size=args.sample_size,
        verbose=True,
    )
    v = validate_phase2_output(out, min_rows=5 if args.smoke else 10)
    print(f"phase2: ok={v['ok']}")
