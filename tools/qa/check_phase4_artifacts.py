#!/usr/bin/env python3
"""Check Phase 4 artifacts (optional)."""

from __future__ import annotations

import os
from pathlib import Path


REQUIRED = [
    "deployment_config.json",
    "model_manifest.json",
]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _required_phase4() -> bool:
    return os.environ.get("REQUIRE_PHASE4", "").strip() == "1"


def _latest_run_dir(base: Path) -> Path | None:
    if not base.exists():
        return None
    runs = [p for p in base.iterdir() if p.is_dir() and p.name.startswith("run_")]
    if not runs:
        return None
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0]


def main() -> int:
    root = _repo_root()
    base = root / "artifacts" / "phase4"
    run_dir = _latest_run_dir(base)

    if run_dir is None:
        msg = "no phase4 run directory"
        if _required_phase4():
            print(f"FAILED: {msg}")
            return 1
        print(f"SKIPPED: {msg}")
        return 0

    missing = [name for name in REQUIRED if not (run_dir / name).exists()]
    if missing:
        if _required_phase4():
            print("FAILED: missing files")
            for f in missing:
                print(f"- {run_dir / f}")
            return 1
        print("SKIPPED: phase4 artifacts incomplete")
        for f in missing:
            print(f"- {run_dir / f}")
        return 0

    print("PASSED: Phase 4 artifacts")
    print(f"Run dir: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
