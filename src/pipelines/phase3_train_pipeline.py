from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Union, Dict, Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.config import ModelConfig
from src.models.trainer import ModelTrainer
from src.evaluation.metrics import ModelEvaluator
from src.evaluation.threshold import ThresholdOptimizer


def _project_root() -> Path:
    # .../fraud_detection/src/pipelines/phase3_train_pipeline.py -> parents[2] is project root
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
        raise ValueError(
            f"Unsupported data_mode='{data_mode}'. "
            f"Use one of: {list(mapping.keys())}"
        )
    return mapping[mode]


def _coerce_test_size(test_size: Union[int, float]) -> Union[int, float]:
    # allow:
    # - float in (0,1] => ratio
    # - int >= 1 => absolute test rows
    if isinstance(test_size, bool):
        raise ValueError("test_size cannot be bool")
    if isinstance(test_size, int):
        if test_size < 1:
            raise ValueError("test_size int must be >= 1")
        return test_size
    if isinstance(test_size, float):
        if not (0.0 < test_size < 1.0):
            # allow user passing 2000.0 mistakenly
            if test_size >= 1.0 and float(test_size).is_integer():
                return int(test_size)
            raise ValueError("test_size float must be between (0,1)")
        return float(test_size)
    raise TypeError("test_size must be int or float")


def atomic_json_dump(data: Any, filepath: Union[str, Path], **kwargs) -> None:
    """
    Atomically write JSON data to a file.
    
    Writes to a temporary file first, then renames to the target file.
    This ensures the target file is either fully written or not modified.
    
    Args:
        data: JSON-serializable data
        filepath: Target file path
        **kwargs: Additional arguments to json.dump
    """
    path = Path(filepath)
    # Ensure parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create temporary file in the same directory
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=str(path.parent),
        prefix=f'.{path.name}.tmp.',
        suffix='.json',
        delete=False
    ) as tmp:
        # Write JSON to temporary file
        json.dump(data, tmp, ensure_ascii=False, indent=2, **kwargs)
        tmp_path = tmp.name
    
    try:
        # Replace target file with temporary file
        # On Windows, we need to handle potential permission issues
        import os
        import shutil
        # Try atomic rename first (works on Unix-like systems)
        try:
            os.replace(tmp_path, str(path))
        except OSError:
            # Fallback: copy and delete (not atomic but works on Windows)
            shutil.copy2(tmp_path, str(path))
            os.unlink(tmp_path)
    except Exception:
        # Clean up temporary file on error
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        raise
    
    # Verify the file was written correctly
    with open(path, 'r', encoding='utf-8') as f:
        json.load(f)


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
    Phase 3 training pipeline.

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

    # output root
    base_out = Path(output_dir) if output_dir else (root / "artifacts" / "phase3")
    run_dir = base_out / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Optional dependency fallback
    requested_model = (model_name or "rf").lower().strip()
    final_model = requested_model
    if requested_model in {"xgb", "xgboost"}:
        try:
            import xgboost  # noqa: F401
            final_model = "xgb"
        except Exception:
            final_model = "rf"
    elif requested_model in {"lgbm", "lightgbm"}:
        try:
            import lightgbm  # noqa: F401
            final_model = "lgbm"
        except Exception:
            final_model = "rf"
    elif requested_model not in {"rf", "lr"}:
        # unknown -> fallback
        final_model = "rf"

    # smoke defaults
    if smoke and sample_n is None:
        sample_n = 1000

    # load data
    data_path = _resolve_data_path(root, data_mode)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path)

    if "Class" not in df.columns:
        raise ValueError(f"'Class' column not found in dataset: {data_path}")

    if sample_n is not None:
        if sample_n < 1:
            raise ValueError("sample_n must be >= 1")
        df = df.head(sample_n)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # split
    ts = _coerce_test_size(test_size)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ts,
        random_state=seed,
        stratify=y
    )

    # model config (IMPORTANT: use seed, not random_state)
    config = ModelConfig(
        model_type=final_model,
        test_size=float(ts) if isinstance(ts, float) else float(len(y_test) / len(y)),
        output_dir=str(run_dir),
        run_id=run_id,
        seed=seed,
    )

    trainer = ModelTrainer(config)
    # Create and train the model
    trainer.create_model()
    trainer.train(X_train, y_train)
    model = trainer.model

    # predict proba
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except Exception:
        # for some models if predict_proba missing
        y_proba = model.decision_function(X_test)
        # normalize to [0,1] if needed
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min() + 1e-12)

    # evaluation - create a simple evaluator
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
    
    # Calculate metrics with default threshold (0.5)
    y_pred_default = (y_proba >= 0.5).astype(int)
    metrics_default = {
        'accuracy': float(accuracy_score(y_test, y_pred_default)),
        'precision': float(precision_score(y_test, y_pred_default, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred_default, zero_division=0)),
        'f1_score': float(f1_score(y_test, y_pred_default, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred_default).tolist()
    }

    # threshold optimization
    thresh_opt = ThresholdOptimizer(y_true=y_test.values, y_pred_proba=y_proba)
    thresh_opt.analyze_thresholds()
    best = thresh_opt.find_optimal_threshold(metric='f1_score', verbose=False)
    report = thresh_opt.generate_threshold_report(verbose=False)

    # Calculate metrics with best F1 threshold
    best_threshold = best['threshold']
    y_pred_best = (y_proba >= best_threshold).astype(int)
    metrics_best = {
        'accuracy': float(accuracy_score(y_test, y_pred_best)),
        'precision': float(precision_score(y_test, y_pred_best, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred_best, zero_division=0)),
        'f1_score': float(f1_score(y_test, y_pred_best, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred_best).tolist()
    }

    # Combine metrics into a single structure
    metrics = {
        'default_threshold_0.5': metrics_default,
        'best_f1_threshold': {
            'threshold': float(best_threshold),
            'metrics': metrics_best
        },
        'roc_auc': float(roc_auc_score(y_test, y_proba)),  # Keep these at top level for compatibility
        'pr_auc': float(average_precision_score(y_test, y_proba))
    }

    # save artifacts
    joblib.dump(model, run_dir / "model.joblib")

    # Save metrics.json atomically
    metrics_path = run_dir / "metrics.json"
    atomic_json_dump(metrics, metrics_path)

    # Save threshold_report.json atomically
    threshold_path = run_dir / "threshold_report.json"
    atomic_json_dump(report, threshold_path)

    # Save feature columns used during training
    feature_columns = X.columns.tolist()
    
    cfg_out = {
        "data_mode": data_mode,
        "model_name": final_model,
        "seed": seed,
        "sample_n": sample_n,
        "test_size": test_size,
        "smoke_mode": bool(smoke),
        "run_id": f"run_{run_id}",
        "timestamp": datetime.now().isoformat(),
        "git_commit_hash": _git_short_hash(root),
        "requested_model": requested_model,
        "feature_columns": feature_columns,
    }
    config_path = run_dir / "config.json"
    atomic_json_dump(cfg_out, config_path)

    return str(run_dir)


def validate_phase3_output(run_dir: Union[str, Path]) -> Dict[str, Any]:
    """
    Validate required artifacts.

    Returns:
    {
      "ok": bool,
      "missing": [..],
      "paths": {..}
    }
    """
    p = Path(run_dir)
    required = ["config.json", "metrics.json", "model.joblib", "threshold_report.json"]
    missing = [name for name in required if not (p / name).exists()]
    return {
        "ok": len(missing) == 0,
        "missing": missing,
        "paths": {name: str(p / name) for name in required},
    }
