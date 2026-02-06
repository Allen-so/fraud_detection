#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _latest_run_dir(phase3_dir: Path) -> Optional[Path]:
    if not phase3_dir.exists():
        return None
    runs = [p for p in phase3_dir.iterdir() if p.is_dir() and p.name.startswith("run_")]
    return max(runs, key=lambda p: p.stat().st_mtime) if runs else None


def main() -> int:
    root = _repo_root()
    os.chdir(root)

    p = argparse.ArgumentParser(description="Validate Phase 3 artifacts.")
    p.add_argument("--run-dir", default="", help="Explicit run dir. If empty, use latest under artifacts/phase3.")
    p.add_argument("--artifacts-dir", default="artifacts/phase3")
    args = p.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else _latest_run_dir(Path(args.artifacts_dir))
    if not run_dir or not run_dir.exists():
        print("FAILED: run dir not found")
        return 1

    required = ["config.json", "metrics.json", "model.joblib", "threshold_report.json"]
    missing = [f for f in required if not (run_dir / f).exists()]
    if missing:
        print("FAILED: missing files")
        for f in missing:
            print(f"- {run_dir / f}")
        return 1

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    roc = metrics.get("roc_auc", None)
    pr = metrics.get("pr_auc", None)
    best = metrics.get("best_f1_threshold", {}) or {}
    best_t = best.get("threshold", None)
    best_m = (best.get("metrics") or {})
    f1 = best_m.get("f1_score", None)

    print("PASSED: Phase 3 artifacts")
    print(f"Run dir: {run_dir}")
    if roc is not None:
        print(f"ROC AUC: {roc:.4f}")
    if pr is not None:
        print(f"PR  AUC: {pr:.4f}")
    if best_t is not None and f1 is not None:
        print(f"Best F1 threshold: {best_t:.3f} | F1={f1:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
