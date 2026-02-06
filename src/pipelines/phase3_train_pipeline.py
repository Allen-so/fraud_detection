from __future__ import annotations

import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score

from src.models.config import ModelConfig, check_model_availability
from src.evaluation.threshold import ThresholdOptimizer


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _now_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _git_short_hash(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _resolve_data_path(root: Path, data_mode: str) -> Path:
    mode = (data_mode or "").lower().strip()
    mapping = {
        "raw": root / "data" / "raw" / "fraud_data.csv",
        "cleaned": root / "data" / "processed" / "cleaned.csv",
        "selected": root / "data" / "processed" / "selected.csv",
        "features": root / "data" / "processed" / "features.csv",
        "smote": root / "data" / "processed" / "train_smote.csv",
        "adasyn": root / "data" / "processed" / "train_adasyn.csv",
    }
    if mode not in mapping:
        raise ValueError(f"Unsupported data_mode='{data_mode}'. Use one of: {list(mapping.keys())}")
    return mapping[mode]


def _coerce_test_size(test_size: Union[int, float]) -> Union[int, float]:
    if isinstance(test_size, bool):
        raise ValueError("test_size cannot be bool")
    if isinstance(test_size, int):
        if test_size < 1:
            raise ValueError("test_size int must be >= 1")
        return test_size
    if isinstance(test_size, float):
        if 0.0 < test_size < 1.0:
            return float(test_size)
        if test_size >= 1.0 and float(test_size).is_integer():
            return int(test_size)
        raise ValueError("test_size float must be in (0,1) or an integer value")
    raise TypeError("test_size must be int or float")


def _atomic_json_dump(data: Any, filepath: Union[str, Path]) -> None:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.tmp.",
        suffix=".json",
        delete=False,
    ) as tmp:
        json.dump(data, tmp, ensure_ascii=False, indent=2)
        tmp_path = tmp.name
    try:
        import os
        os.replace(tmp_path, str(path))
    except Exception:
        import shutil, os
        shutil.copy2(tmp_path, str(path))
        os.unlink(tmp_path)
    json.loads(path.read_text(encoding="utf-8"))


def _build_model(cfg: ModelConfig) -> Any:
    mt = (cfg.model_type or "rf").lower().strip()
    params = cfg.get_model_params()

    if mt == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**params)

    if mt == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**params)

    if mt == "lgbm":
        if check_model_availability("lgbm"):
            import lightgbm as lgb  # type: ignore
            return lgb.LGBMClassifier(**params)
        cfg.model_type = "rf"
        return _build_model(cfg)

    if mt == "xgb":
        if check_model_availability("xgb"):
            try:
                import xgboost as xgb  # type: ignore
                return xgb.XGBClassifier(**params)
            except ImportError:
                cfg.model_type = "rf"
                return _build_model(cfg)
        cfg.model_type = "rf"
        return _build_model(cfg)

    cfg.model_type = "rf"
    return _build_model(cfg)


def run_phase3(
    model_name: str = "rf",
    data_mode: str = "raw",
    test_size: Union[int, float] = 0.2,
    sample_n: Optional[int] = None,
    seed: int = 42,
    output_dir: Optional[str] = None,
    smoke: bool = False,
    run_id: Optional[str] = None,
) -> str:
    """
    Phase 3: train + evaluate + threshold optimization.

    Outputs (under artifacts/phase3/run_<run_id>/ by default):
      - config.json
      - metrics.json
      - model.joblib
      - threshold_report.json

    Returns:
      - run_dir (string path)
    """
    root = _project_root()
    run_id = run_id or _now_run_id()

    base_out = Path(output_dir) if output_dir else (root / "artifacts" / "phase3")
    run_dir = base_out / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    requested = (model_name or "rf").lower().strip()
    final_model = requested
    if requested in {"xgb", "xgboost"}:
        final_model = "xgb" if check_model_availability("xgb") else "rf"
    elif requested in {"lgbm", "lightgbm"}:
        final_model = "lgbm" if check_model_availability("lgbm") else "rf"
    elif requested not in {"rf", "lr"}:
        final_model = "rf"

    if smoke and sample_n is None:
        sample_n = 1000

    data_path = _resolve_data_path(root, data_mode)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path)
    if "Class" not in df.columns:
        raise ValueError(f"'Class' column not found in dataset: {data_path}")

    if sample_n is not None:
        if int(sample_n) < 1:
            raise ValueError("sample_n must be >= 1")
        df = df.head(int(sample_n)).copy()

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    ts = _coerce_test_size(test_size)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ts,
        random_state=seed,
        stratify=y,
    )

    cfg = ModelConfig(
        model_type=final_model,
        seed=seed,
        test_size=float(ts) if isinstance(ts, float) else float(len(y_test) / max(1, len(y))),
        output_dir=str(run_dir),
        run_id=f"run_{run_id}",
    )
    model = _build_model(cfg)
    model.fit(X_train, y_train)

    # probabilities
    if hasattr(model, "predict_proba"):
        y_score = np.asarray(model.predict_proba(X_test))[:, 1].astype(float)
    elif hasattr(model, "decision_function"):
        s = np.asarray(model.decision_function(X_test), dtype=float)
        y_score = 1.0 / (1.0 + np.exp(-np.clip(s, -50, 50)))
    else:
        y_score = np.asarray(model.predict(X_test), dtype=float).ravel()
        y_score = np.clip(y_score, 0.0, 1.0)

    def _pack_metrics(threshold: float) -> Dict[str, Any]:
        y_pred = (y_score >= float(threshold)).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
        return {
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "confusion_matrix": cm,
        }

    default_block = _pack_metrics(0.5)

    opt = ThresholdOptimizer(y_true=y_test.values, y_score=y_score)
    opt.analyze_thresholds()
    best = opt.find_optimal_threshold(metric="f1_score")
    best_thr = float(best["threshold"])
    best_block = _pack_metrics(best_thr)

    roc_auc = float(roc_auc_score(y_test, y_score)) if len(np.unique(y_test)) == 2 else 0.0
    pr_auc = float(average_precision_score(y_test, y_score))

    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "default_threshold_0.5": default_block,
        "best_f1_threshold": {"threshold": best_thr, "metrics": best_block},
        "test_size": int(len(y_test)),
        "positive_rate": float(np.mean(y_test.values)),
    }

    threshold_report = opt.generate_threshold_report()

    joblib.dump(model, run_dir / "model.joblib")
    _atomic_json_dump(metrics, run_dir / "metrics.json")
    _atomic_json_dump(threshold_report, run_dir / "threshold_report.json")

    cfg_out = {
        "data_mode": data_mode,
        "model_name": final_model,
        "requested_model": requested,
        "seed": seed,
        "sample_n": sample_n,
        "test_size_input": test_size,
        "test_size_effective": float(len(y_test) / max(1, len(y))),
        "smoke_mode": bool(smoke),
        "run_id": f"run_{run_id}",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit_hash": _git_short_hash(root),
        "feature_columns": X.columns.tolist(),
    }
    _atomic_json_dump(cfg_out, run_dir / "config.json")

    print(
        f"phase3: model={final_model} run=run_{run_id} "
        f"roc_auc={roc_auc:.3f} pr_auc={pr_auc:.3f} "
        f"best_thr={best_thr:.3f} f1={best_block['f1_score']:.3f}"
    )
    return str(run_dir)


def validate_phase3_output(run_dir: Union[str, Path]) -> Dict[str, Any]:
    p = Path(run_dir)
    required = ["config.json", "metrics.json", "model.joblib", "threshold_report.json"]
    missing = [name for name in required if not (p / name).exists()]
    return {"ok": len(missing) == 0, "missing": missing, "paths": {n: str(p / n) for n in required}}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rf")
    ap.add_argument("--data-mode", default="raw")
    ap.add_argument("--test-size", default="0.2")
    ap.add_argument("--sample-n", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ts = float(args.test_size) if "." in str(args.test_size) else int(args.test_size)
    run_dir = run_phase3(
        model_name=args.model,
        data_mode=args.data_mode,
        test_size=ts,
        sample_n=args.sample_n,
        seed=args.seed,
        output_dir=args.output_dir,
        smoke=args.smoke,
    )
    print(validate_phase3_output(run_dir))
