#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _coerce_test_size(s: str) -> float | int:
    s = str(s).strip()
    try:
        if "." in s:
            return float(s)
        return int(s)
    except Exception:
        return float(s)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _metric_summary(run_dir: Path) -> Dict[str, Any]:
    m = _read_json(run_dir / "metrics.json")
    best = m.get("best_f1_threshold") or {}
    best_thr = best.get("threshold")
    best_m = best.get("metrics") or {}

    return {
        "roc_auc": m.get("roc_auc"),
        "pr_auc": m.get("pr_auc"),
        "best_thr": best_thr,
        "f1": best_m.get("f1_score") or best_m.get("f1"),
        "precision": best_m.get("precision"),
        "recall": best_m.get("recall"),
    }


def _fmt(x: Any, nd: int = 4, default: str = "—") -> str:
    try:
        if x is None:
            return default
        return f"{float(x):.{nd}f}"
    except Exception:
        return default


def _normalize_validate_result(r: Any) -> Tuple[bool, list]:
    # expected: {"ok": bool, "missing": [...]}
    if isinstance(r, dict):
        ok = bool(r.get("ok", r.get("success", False)))
        missing = r.get("missing") or []
        if isinstance(missing, list):
            return ok, missing
        return ok, []
    return bool(r), []


def _prune_runs(base_dir: Path, keep: int) -> int:
    if keep <= 0 or not base_dir.exists():
        return 0

    runs = [p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith("run_")]
    if len(runs) <= keep:
        return 0

    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    to_delete = runs[keep:]

    deleted = 0
    for d in to_delete:
        try:
            shutil.rmtree(d)
            deleted += 1
        except Exception:
            pass
    return deleted


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3: training runner")

    p.add_argument("--model", default="rf", choices=["rf", "lr", "xgb", "lgbm"])
    p.add_argument(
        "--data-mode",
        "--data",
        default="raw",
        choices=["raw", "cleaned", "selected", "features", "smote", "adasyn"],
        help="Dataset mode (alias: --data)",
    )
    p.add_argument(
        "--test-size",
        default="0.2",
        help="float ratio (0,1) or int count (>=1), e.g. 0.2 or 2000",
    )
    p.add_argument("--sample-n", "--sample_n", default=None, type=int, help="Use first N rows (optional)")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--out", default=None, help="Output dir (default: artifacts/phase3)")
    p.add_argument("--run-id", default=None, help="Run id suffix (default: timestamp)")
    p.add_argument("--smoke", action="store_true", help="Fast run (if pipeline supports)")

    p.add_argument("--no-validate", action="store_true")
    p.add_argument("--no-prune", action="store_true")
    p.add_argument("--keep-runs", type=int, default=3)

    p.add_argument("--json", action="store_true", help="Machine-readable output")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    test_size = _coerce_test_size(args.test_size)

    try:
        from src.pipelines.phase3_train_pipeline import run_phase3, validate_phase3_output
    except Exception as e:
        print(f"ERROR: import failed: {e}", file=sys.stderr)
        return 1

    run_dir_str = run_phase3(
        model_name=args.model,
        data_mode=args.data_mode,
        test_size=test_size,
        sample_n=args.sample_n,
        seed=args.seed,
        output_dir=args.out,
        smoke=bool(args.smoke),
        run_id=args.run_id,
    )

    run_dir = Path(run_dir_str)
    ok = True
    missing: list = []

    if not args.no_validate:
        v = validate_phase3_output(str(run_dir))
        ok, missing = _normalize_validate_result(v)
        if not ok:
            payload = {
                "ok": False,
                "run_dir": run_dir.as_posix(),
                "missing": missing,
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"phase3: failed | run={run_dir.name} | missing={missing}", file=sys.stderr)
            return 1

    ms = _metric_summary(run_dir)
    payload = {
        "ok": True,
        "run_dir": run_dir.as_posix(),
        "run": run_dir.name,
        "model": args.model,
        "data_mode": args.data_mode,
        "test_size": test_size,
        "seed": args.seed,
        "metrics": ms,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            "phase3: ok"
            f" | run={run_dir.name}"
            f" | model={args.model}"
            f" | data={args.data_mode}"
            f" | roc_auc={_fmt(ms.get('roc_auc'))}"
            f" | pr_auc={_fmt(ms.get('pr_auc'))}"
            f" | thr={_fmt(ms.get('best_thr'), 3)}"
            f" | f1={_fmt(ms.get('f1'), 3)}"
        )

    if not args.no_prune and args.keep_runs > 0:
        base = Path(args.out) if args.out else Path("artifacts/phase3")
        _prune_runs(base, keep=args.keep_runs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
