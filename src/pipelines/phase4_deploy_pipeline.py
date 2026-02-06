from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

REQUIRED_FILES = ("model.joblib", "config.json", "metrics.json", "threshold_report.json")


def resolve_latest_run_dir(base_dir: str = "artifacts/phase3", run_dir: Optional[str] = None) -> Path:
    if run_dir:
        p = Path(run_dir)
        if p.exists():
            return p.resolve()
        raise FileNotFoundError(f"run_dir not found: {run_dir}")

    env = os.environ.get("MODEL_RUN_DIR")
    if env:
        p = Path(env)
        if p.exists():
            return p.resolve()

    base = Path(base_dir)
    if not base.exists():
        raise FileNotFoundError(f"base_dir not found: {base_dir}")

    candidates: List[Path] = []
    for d in base.iterdir():
        if d.is_dir() and d.name.startswith("run_") and all((d / f).exists() for f in REQUIRED_FILES):
            candidates.append(d)

    if not candidates:
        raise FileNotFoundError(f"No valid run dirs in {base_dir} (missing required artifacts).")

    return sorted(candidates, key=lambda x: x.name, reverse=True)[0].resolve()


def load_phase3_artifacts(run_dir: Union[str, Path]) -> Tuple[Any, Dict[str, Any], Dict[str, Any], Dict[str, Any], float]:
    p = Path(run_dir)
    for f in REQUIRED_FILES:
        if not (p / f).exists():
            raise FileNotFoundError(f"Missing artifact in {p}: {f}")

    model = joblib.load(p / "model.joblib")
    config = json.loads((p / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
    threshold_report = json.loads((p / "threshold_report.json").read_text(encoding="utf-8"))

    thr = 0.5
    try:
        thr = float(metrics.get("best_f1_threshold", {}).get("threshold", thr))
    except Exception:
        thr = 0.5
    if thr == 0.5:
        try:
            thr = float(threshold_report.get("statistics", {}).get("recommended_threshold", thr))
        except Exception:
            pass

    return model, config, metrics, threshold_report, float(thr)


def get_expected_columns(config: Dict[str, Any], model: Any) -> Optional[List[str]]:
    cols = config.get("feature_columns")
    if isinstance(cols, list) and all(isinstance(c, str) for c in cols):
        return cols
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return None


def predict(
    df: pd.DataFrame,
    model: Any,
    threshold: float,
    expected_columns: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])

    if expected_columns is not None:
        missing = [c for c in expected_columns if c not in df.columns]
        extra = [c for c in df.columns if c not in expected_columns]
        for c in missing:
            df[c] = 0.0
        if extra:
            df = df.drop(columns=extra)
        df = df[expected_columns]

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(df))[:, 1].astype(float)
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(df), dtype=float)
        proba = 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
    else:
        proba = np.asarray(model.predict(df), dtype=float).ravel()
        proba = np.clip(proba, 0.0, 1.0)

    labels = (proba >= float(threshold)).astype(int)
    return proba, labels


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_phase4_bundle(
    source_phase3_run: Union[str, Path],
    out_base: Union[str, Path] = "artifacts/phase4",
) -> Path:
    src = Path(source_phase3_run).resolve()
    out_base = Path(out_base).resolve()
    out_base.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    dst = out_base / run_id
    dst.mkdir(parents=True, exist_ok=False)

    for f in REQUIRED_FILES:
        shutil.copy2(src / f, dst / f)

    config = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((dst / "metrics.json").read_text(encoding="utf-8"))
    threshold_report = json.loads((dst / "threshold_report.json").read_text(encoding="utf-8"))

    thr = 0.5
    try:
        thr = float(metrics.get("best_f1_threshold", {}).get("threshold", thr))
    except Exception:
        thr = 0.5
    if thr == 0.5:
        try:
            thr = float(threshold_report.get("statistics", {}).get("recommended_threshold", thr))
        except Exception:
            pass

    expected_cols = None
    for key in ("expected_columns", "feature_columns", "features", "selected_features"):
        cols = config.get(key)
        if isinstance(cols, list) and all(isinstance(x, str) for x in cols):
            expected_cols = cols
            break

    deployment_config = {
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_phase3_run": str(src),
        "model_file": "model.joblib",
        "threshold": float(thr),
        "expected_columns_count": len(expected_cols) if expected_cols else None,
        "api": {"title": "Fraud Detection API", "version": "1.0.0"},
    }
    (dst / "deployment_config.json").write_text(json.dumps(deployment_config, indent=2), encoding="utf-8")

    manifest_files = ["model.joblib", "config.json", "metrics.json", "threshold_report.json", "deployment_config.json"]
    manifest = {
        "run": run_id,
        "files": [
            {"name": name, "bytes": (dst / name).stat().st_size, "sha256": _sha256(dst / name)} for name in manifest_files
        ],
    }
    (dst / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return dst


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--base-dir", default="artifacts/phase3")
    ap.add_argument("--input-csv")
    ap.add_argument("--threshold", type=float)

    ap.add_argument("--export-phase4", action="store_true")
    ap.add_argument("--phase4-out", default="artifacts/phase4")
    args = ap.parse_args()

    run_dir = resolve_latest_run_dir(args.base_dir, args.run_dir)

    if args.export_phase4:
        out = export_phase4_bundle(run_dir, out_base=args.phase4_out)
        print(f"phase4: exported bundle -> {out}")
        return 0

    model, config, metrics, report, best_thr = load_phase3_artifacts(run_dir)
    thr = float(args.threshold) if args.threshold is not None else best_thr
    expected = get_expected_columns(config, model)

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        proba, labels = predict(df, model, thr, expected_columns=expected)

        out_df = df.drop(columns=["Class"], errors="ignore").copy()
        out_df["predicted_probability"] = proba
        out_df["predicted_label"] = labels

        out_path = Path(args.input_csv).with_suffix(".predictions.csv")
        out_df.to_csv(out_path, index=False)
        print(f"phase4: saved {out_path} (pos={int(labels.sum())}/{len(labels)})")
        return 0

    print(f"phase4: loaded {run_dir.name} model={config.get('model_name','unknown')} thr={thr}")
    print(f"phase4: roc_auc={metrics.get('roc_auc')} pr_auc={metrics.get('pr_auc')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
