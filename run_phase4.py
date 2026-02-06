#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _load_json(p: Path) -> Dict[str, Any]:
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sorted_runs(base: Path) -> List[Path]:
    if not base.exists():
        return []
    runs = [d for d in base.iterdir() if d.is_dir() and d.name.startswith("run_")]
    return sorted(runs, key=lambda d: d.name, reverse=True)


def _resolve_latest_phase3_run(base_dir: Path) -> Path:
    req = ["model.joblib", "config.json", "metrics.json", "threshold_report.json"]
    for d in _sorted_runs(base_dir):
        if all((d / r).exists() for r in req):
            return d
    raise FileNotFoundError(f"No valid phase3 run found under: {base_dir.as_posix()}")


def _prune_old_runs(base_dir: Path, keep: int) -> int:
    if keep <= 0 or not base_dir.exists():
        return 0
    runs = _sorted_runs(base_dir)
    if len(runs) <= keep:
        return 0
    deleted = 0
    for d in runs[keep:]:
        try:
            shutil.rmtree(d)
            deleted += 1
        except Exception:
            pass
    return deleted


def _pick_threshold(metrics: Dict[str, Any], thr_report: Dict[str, Any]) -> float:
    # Priority:
    # 1) threshold_report.best_threshold
    # 2) metrics.best_f1_threshold.threshold
    # 3) config.threshold (handled outside)
    x = thr_report.get("best_threshold")
    if isinstance(x, (int, float)):
        return float(x)

    b = metrics.get("best_f1_threshold") or {}
    x2 = b.get("threshold")
    if isinstance(x2, (int, float)):
        return float(x2)

    return 0.5


def export_phase4_artifacts(
    source_run: Path,
    out_base: Path,
    keep_runs: int = 3,
    prune: bool = True,
    run_id: Optional[str] = None,
    no_explainability: bool = False,
) -> Path:
    if not source_run.exists():
        raise FileNotFoundError(f"source run not found: {source_run.as_posix()}")

    out_base.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"run_{run_id or ts}"
    out_run = out_base / run_name
    out_run.mkdir(parents=True, exist_ok=True)

    # Copy required core artifacts (ModelLoader reads these)
    core_files = ["model.joblib", "config.json", "metrics.json", "threshold_report.json"]
    for name in core_files:
        src = source_run / name
        if not src.exists():
            raise FileNotFoundError(f"missing in phase3 run: {src.as_posix()}")
        shutil.copy2(src, out_run / name)

    config = _load_json(out_run / "config.json")
    metrics = _load_json(out_run / "metrics.json")
    thr_report = _load_json(out_run / "threshold_report.json")

    threshold = _pick_threshold(metrics, thr_report)
    if isinstance(config.get("threshold"), (int, float)):
        threshold = float(config["threshold"])

    feature_cols = None
    if isinstance(config.get("feature_columns"), list) and all(isinstance(x, str) for x in config["feature_columns"]):
        feature_cols = config["feature_columns"]

    # Minimal deployment config (for humans/ops)
    deployment_config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "phase": "phase4",
        "source_phase3_run": str(source_run).replace("\\", "/"),
        "threshold": threshold,
        "model_name": config.get("model_name") or config.get("model") or "unknown",
        "expected_columns": feature_cols,
    }
    (out_run / "deployment_config.json").write_text(
        json.dumps(deployment_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Minimal manifest (for verification / CI)
    manifest_files = {}
    for name in core_files + ["deployment_config.json"]:
        p = out_run / name
        manifest_files[name] = {"size": p.stat().st_size, "sha256": _sha256(p)}

    model_manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "phase4_run": out_run.name,
        "source_phase3_run": str(source_run).replace("\\", "/"),
        "files": manifest_files,
    }
    (out_run / "model_manifest.json").write_text(
        json.dumps(model_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Optional: explainability artifact (best-effort, never blocks deployment)
    if not no_explainability:
        try:
            import joblib

            model = joblib.load(out_run / "model.joblib")

            # generate_explainability_artifact(model, feature_names, output_dir, ...)
            from src.deployment.explainability import generate_explainability_artifact as _gen

            feature_names = feature_cols
            if feature_names is None and hasattr(model, "feature_names_in_"):
                feature_names = list(getattr(model, "feature_names_in_"))

            if feature_names:
                _gen(model=model, feature_names=feature_names, output_dir=out_run, top_n=20)
        except Exception:
            pass

    if prune:
        _prune_old_runs(out_base, keep=keep_runs)

    return out_run


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4: export artifacts and (optionally) serve API")

    p.add_argument("--phase3-base", default="artifacts/phase3")
    p.add_argument("--source-run", default=None, help="Phase3 run dir (default: latest valid)")
    p.add_argument("--out-base", default="artifacts/phase4")

    p.add_argument("--run-id", default=None, help="Suffix for run_YYYYMMDD_HHMMSS (optional)")
    p.add_argument("--keep-runs", type=int, default=3)
    p.add_argument("--no-prune", action="store_true")
    p.add_argument("--no-explainability", action="store_true")

    p.add_argument("--export-only", action="store_true", help="Only export artifacts, do not start server")

    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.add_argument("--workers", type=int, default=1)

    p.add_argument("--json", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    phase3_base = Path(args.phase3_base)
    out_base = Path(args.out_base)

    source = Path(args.source_run) if args.source_run else _resolve_latest_phase3_run(phase3_base)
    out_run = export_phase4_artifacts(
        source_run=source,
        out_base=out_base,
        keep_runs=args.keep_runs,
        prune=not args.no_prune,
        run_id=args.run_id,
        no_explainability=args.no_explainability,
    )

    # Make ModelLoader pick this run explicitly (relative path under project root)
    os.environ["MODEL_RUN_DIR"] = str(out_run).replace("\\", "/")

    payload = {
        "ok": True,
        "phase3_run": str(source).replace("\\", "/"),
        "phase4_run": str(out_run).replace("\\", "/"),
        "model_run_dir_env": os.environ["MODEL_RUN_DIR"],
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"phase4: exported | run={out_run.name} | from={source.name}")

    if args.export_only:
        return 0

    try:
        import uvicorn
    except Exception as e:
        print(f"ERROR: uvicorn not available: {e}", file=sys.stderr)
        return 1

    try:
        from src.deployment.api import app  # noqa: F401
    except Exception as e:
        print(f"ERROR: cannot import API app: {e}", file=sys.stderr)
        return 1

    print(f"phase4: serve | http://{args.host}:{args.port}")
    uvicorn.run(
        "src.deployment.api:app",
        host=args.host,
        port=args.port,
        reload=bool(args.reload),
        workers=int(args.workers),
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
