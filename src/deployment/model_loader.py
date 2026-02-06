from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

from src.deployment.explainability import (
    generate_explainability_artifact,
    get_feature_importance_summary,
    load_explainability_artifact,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"

DEFAULT_PHASE = "auto"  # auto -> phase4 (valid) -> phase3 (valid)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _sorted_runs(run_dir: Path) -> List[Path]:
    if not run_dir.exists():
        return []
    runs = [p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("run_")]
    return sorted(runs, key=lambda p: p.name, reverse=True)


def _find_model_file(run_path: Path) -> Optional[Path]:
    candidates = ["model.joblib", "model.pkl", "pipeline.joblib", "pipeline.pkl"]
    for name in candidates:
        p = run_path / name
        if p.exists():
            return p

    for p in run_path.glob("model*.joblib"):
        return p
    for p in run_path.glob("model*.pkl"):
        return p
    return None


def _is_valid_run(run_path: Path) -> bool:
    return _find_model_file(run_path) is not None


def _parse_run_time(run_name: str) -> Optional[str]:
    s = run_name.replace("run_", "")
    try:
        dt = datetime.strptime(s, "%Y%m%d_%H%M%S")
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def _pick_threshold(config: Dict[str, Any], metrics: Dict[str, Any], report: Dict[str, Any]) -> float:
    for cand in [
        metrics.get("best_f1_threshold", {}).get("threshold"),
        report.get("statistics", {}).get("recommended_threshold"),
        report.get("best_threshold"),
        config.get("threshold"),
    ]:
        try:
            v = float(cand)
            if 0.0 <= v <= 1.0:
                return v
        except Exception:
            pass
    return 0.5


class ModelLoader:
    def __init__(self, phase: str = DEFAULT_PHASE) -> None:
        self.phase = phase
        self.model: Any = None
        self.config: Dict[str, Any] = {}
        self.run_path: Optional[Path] = None
        self.model_file: Optional[Path] = None
        self.threshold: float = 0.5

    def load_latest_model(self) -> bool:
        run_path = self._resolve_run_path()
        return self._load_run(run_path)

    def _resolve_run_path(self) -> Path:
        env_run_dir = os.getenv("MODEL_RUN_DIR", "").strip()
        if env_run_dir:
            p = (PROJECT_ROOT / env_run_dir).resolve()
            if not p.exists():
                raise FileNotFoundError(f"MODEL_RUN_DIR not found: {p}")
            if not _is_valid_run(p):
                raise FileNotFoundError(f"MODEL_RUN_DIR has no model file: {p}")
            return p

        if self.phase == "auto":
            for phase in ("phase4", "phase3"):
                p = self._resolve_latest_valid_run(phase)
                if p is not None:
                    return p
            raise FileNotFoundError("No valid runs found under artifacts/phase4 or artifacts/phase3")

        p = self._resolve_latest_valid_run(self.phase)
        if p is None:
            raise FileNotFoundError(f"No valid runs found under: {ARTIFACTS_ROOT / self.phase}")
        return p

    def _resolve_latest_valid_run(self, phase: str) -> Optional[Path]:
        phase_dir = ARTIFACTS_ROOT / phase
        for run in _sorted_runs(phase_dir):
            if _is_valid_run(run):
                return run
        return None

    def _load_run(self, run_path: Path) -> bool:
        model_file = _find_model_file(run_path)
        if model_file is None:
            raise FileNotFoundError(f"Model file not found in: {run_path}")

        model = joblib.load(model_file)
        config = _load_json(run_path / "config.json")
        metrics = _load_json(run_path / "metrics.json")
        threshold_report = _load_json(run_path / "threshold_report.json")

        config.setdefault("metrics", metrics)
        config.setdefault("threshold_report", threshold_report)

        self.model = model
        self.run_path = run_path
        self.model_file = model_file
        self.config = config
        self.threshold = _pick_threshold(config, metrics, threshold_report)
        return True

    def get_model(self) -> Tuple[Any, Dict[str, Any]]:
        if self.model is None or self.run_path is None:
            self.load_latest_model()
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        return self.model, self.config

    def get_run_info(self) -> Dict[str, Any]:
        if self.run_path is None:
            return {
                "run_name": "unknown",
                "run_time": None,
                "model_file_present": False,
                "artifacts_path": None,
            }

        rt = self.config.get("run_time") or _parse_run_time(self.run_path.name) or self.run_path.name.replace("run_", "")
        return {
            "run_name": self.run_path.name,
            "run_time": rt,
            "model_file_present": bool(self.model_file and self.model_file.exists()),
            "artifacts_path": str(self.run_path),
        }

    def get_explainability_artifact_path(self) -> Optional[str]:
        if self.run_path is None:
            return None
        p = self.run_path / "feature_importance.json"
        return str(p) if p.exists() else None

    def get_explainability_artifact(self) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        if self.run_path is None:
            return False, None, "Model not loaded."
        ok, data, err = load_explainability_artifact(self.run_path)
        return ok, data, err or ""

    def get_feature_importance(self, top_n: int = 20) -> Tuple[bool, Optional[str], List[Dict[str, Any]], str]:
        if self.run_path is None or self.model is None:
            return False, None, [], "Model not loaded."

        ok, data, err = load_explainability_artifact(self.run_path)
        if ok and data:
            method = str(data.get("method", "unknown"))
            items = get_feature_importance_summary(data, top_n=top_n)
            return True, method, items, "Loaded from artifact."

        feature_names = self._get_feature_names()
        if not feature_names:
            return False, None, [], "Feature names not found in config."

        available, artifact_path, msg = generate_explainability_artifact(
            model=self.model,
            feature_names=feature_names,
            output_dir=self.run_path,
            top_n=top_n,
        )
        if not available or artifact_path is None:
            return False, None, [], msg

        ok2, data2, err2 = load_explainability_artifact(self.run_path)
        if not ok2 or not data2:
            return False, None, [], err2 or "Failed to load generated artifact."

        method2 = str(data2.get("method", "unknown"))
        items2 = get_feature_importance_summary(data2, top_n=top_n)
        return True, method2, items2, msg

    def _get_feature_names(self) -> List[str]:
        for key in ("expected_columns", "feature_columns", "features", "selected_features"):
            cols = self.config.get(key)
            if isinstance(cols, list) and all(isinstance(x, str) for x in cols):
                return cols
        return []


_model_loader: Optional[ModelLoader] = None


def get_model_loader() -> ModelLoader:
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader
