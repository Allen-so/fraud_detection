#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    root = _repo_root()
    os.chdir(root)

    from src.pipelines.phase3_train_pipeline import run_phase3, validate_phase3_output

    run_dir = run_phase3(
        model_name="rf",
        data_mode="raw",
        test_size=0.2,
        sample_n=1000,
        seed=42,
        output_dir="artifacts/smoke_phase3",
        smoke=True,
        run_id=None,
    )

    result = validate_phase3_output(run_dir)
    if not result.get("ok", False):
        print("FAILED: Phase 3 smoke test")
        print(f"Missing: {result.get('missing')}")
        return 1

    print("PASSED: Phase 3 smoke test")
    print(f"Run dir: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
