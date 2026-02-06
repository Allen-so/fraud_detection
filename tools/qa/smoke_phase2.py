#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    os.chdir(_repo_root())

    from src.pipelines.phase2_pipeline import run_phase2

    out_dir = Path("artifacts/smoke_phase2")
    result = run_phase2(
        raw_path="data/raw/fraud_data.csv",
        output_dir=str(out_dir),
        smoke=True,
        seed=42,
        sample_size=1000,
    )

    if not isinstance(result, dict) or not result.get("success", False):
        print("FAILED: Phase 2 smoke run")
        if isinstance(result, dict) and result.get("error"):
            print(result["error"])
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    csvs = sorted(out_dir.rglob("*.csv"))
    if not csvs:
        print("FAILED: no CSV outputs in artifacts/smoke_phase2")
        return 1

    # minimal sanity: first CSV must contain Class
    df = pd.read_csv(csvs[0], nrows=50)
    if "Class" not in df.columns:
        print(f"FAILED: 'Class' column missing in {csvs[0]}")
        return 1

    print("PASSED: Phase 2 smoke test")
    print(f"Outputs: {len(csvs)} file(s) in {out_dir.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
