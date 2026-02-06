#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple


def _normalize_result(r: Any) -> Tuple[bool, Dict[str, str], str]:
    # Returns: (ok, output_files, message)
    if r is None:
        return True, {}, ""

    if isinstance(r, bool):
        return r, {}, ""

    if isinstance(r, dict):
        ok = bool(r.get("success", r.get("ok", True)))
        msg = str(r.get("error") or r.get("message") or "")

        files = r.get("output_files") or r.get("files") or r.get("outputs") or {}
        if isinstance(files, dict):
            files = {str(k): str(v) for k, v in files.items()}
        else:
            files = {}

        if not files and isinstance(r.get("paths"), list):
            files = {Path(p).name: str(p) for p in r["paths"]}

        return ok, files, msg

    return True, {}, ""


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 2: feature engineering runner")
    p.add_argument("--raw-path", default="data/raw/fraud_data.csv")
    p.add_argument("--output-dir", default="data/processed")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-size", type=int, default=2000)
    p.add_argument("--json", action="store_true", help="print machine-readable output")
    args = p.parse_args()

    raw = Path(args.raw_path)
    if not raw.exists():
        print(f"ERROR: raw file not found: {raw.as_posix()}", file=sys.stderr)
        return 1

    try:
        from src.pipelines.phase2_pipeline import run_phase2
    except Exception as e:
        print(f"ERROR: cannot import run_phase2: {e}", file=sys.stderr)
        return 1

    r = run_phase2(
        raw_path=str(raw),
        output_dir=str(args.output_dir),
        smoke=bool(args.smoke),
        seed=int(args.seed),
        sample_size=int(args.sample_size),
    )

    ok, files, msg = _normalize_result(r)

    payload = {
        "ok": ok,
        "raw_path": raw.as_posix(),
        "output_dir": str(args.output_dir),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "sample_size": int(args.sample_size),
        "output_files": files,
        "message": msg,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        mode = "smoke" if args.smoke else "full"
        print(f"phase2: {mode} | raw={raw.as_posix()} | out={args.output_dir}")
        if ok:
            print(f"ok: {len(files)} file(s)" if files else "ok")
        else:
            print(f"failed: {msg or 'unknown error'}", file=sys.stderr)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
