from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


def _try_import(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def check_model_availability(model_type: str) -> bool:
    mt = model_type.lower().strip()

    if mt in {"rf", "lr"}:
        return True  # sklearn is required by the project anyway

    if mt == "lgbm":
        ok = _try_import("lightgbm")
        if not ok:
            warnings.warn("LightGBM not installed. Install: pip install lightgbm")
        return ok

    if mt == "xgb":
        ok = _try_import("xgboost")
        if not ok:
            warnings.warn("XGBoost not installed. Install: pip install xgboost")
        return ok

    raise ValueError(f"Unsupported model_type: {model_type}")


@dataclass
class ModelConfig:
    # Core
    model_type: str = "rf"  # rf | lr | lgbm | xgb
    seed: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    n_jobs: int = -1

    # Artifacts
    output_dir: str = "artifacts/phase3"
    run_id: str = "run_default"

    # Optional: allow overriding data path at call-site
    data_path: Optional[str] = None

    # Model params
    rf_params: Dict[str, Any] = field(default_factory=dict)
    lr_params: Dict[str, Any] = field(default_factory=dict)
    lgbm_params: Dict[str, Any] = field(default_factory=dict)
    xgb_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Reasonable defaults for imbalanced fraud detection
        if not self.rf_params:
            self.rf_params = {
                "n_estimators": 300,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "bootstrap": True,
                "class_weight": "balanced",
                "random_state": self.seed,
                "n_jobs": self.n_jobs,
            }

        if not self.lr_params:
            self.lr_params = {
                "solver": "lbfgs",
                "max_iter": 2000,
                "class_weight": "balanced",
                "random_state": self.seed,
                "n_jobs": self.n_jobs,
            }

        if not self.lgbm_params:
            self.lgbm_params = {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "num_leaves": 64,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": self.seed,
                "n_jobs": self.n_jobs,
                "verbose": -1,
            }

        if not self.xgb_params:
            self.xgb_params = {
                "n_estimators": 500,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
                "random_state": self.seed,
                "n_jobs": self.n_jobs,
                "verbosity": 0,
                "eval_metric": "auc",
            }

    def get_model_params(self) -> Dict[str, Any]:
        mt = self.model_type.lower().strip()
        if mt == "rf":
            return dict(self.rf_params)
        if mt == "lr":
            return dict(self.lr_params)
        if mt == "lgbm":
            return dict(self.lgbm_params)
        if mt == "xgb":
            return dict(self.xgb_params)
        raise ValueError(f"Unsupported model_type: {self.model_type}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, filepath: str) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, filepath: str) -> "ModelConfig":
        data = json.loads(Path(filepath).read_text(encoding="utf-8"))
        cfg = cls()
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def get_output_paths(self) -> Dict[str, str]:
        base = Path(self.output_dir) / self.run_id
        (base / "plots").mkdir(parents=True, exist_ok=True)

        return {
            "base_dir": str(base),
            "config": str(base / "config.json"),
            "model": str(base / "model.joblib"),
            "metrics": str(base / "metrics.json"),
            "threshold_report": str(base / "threshold_report.json"),
            "plots_dir": str(base / "plots"),
            "logs": str(base / "logs.txt"),
        }
