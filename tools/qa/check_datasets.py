#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional, Dict, Any

import pandas as pd


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _scan_csv(
    path: Path,
    *,
    chunksize: int,
    max_rows: Optional[int],
    missing_sample_rows: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"path": str(path), "exists": path.exists(), "error": None}
    if not path.exists():
        out["error"] = "missing"
        return out

    out["bytes"] = path.stat().st_size

    cols = list(pd.read_csv(path, nrows=0).columns)
    out["cols"] = len(cols)
    out["has_class"] = "Class" in cols

    # row count (chunked)
    rows = 0
    for chunk in pd.read_csv(path, chunksize=chunksize):
        rows += len(chunk)
        if max_rows and rows >= max_rows:
            break
    out["rows"] = rows

    # fraud rate (Class only)
    if out["has_class"]:
        total = 0
        fraud = 0
        for c in pd.read_csv(path, usecols=["Class"], chunksize=chunksize):
            total += len(c)
            fraud += int(c["Class"].sum())
            if max_rows and total >= max_rows:
                break
        out["fraud_rate"] = (fraud / total) if total else None
        out["fraud_count"] = fraud
    else:
        out["fraud_rate"] = None
        out["fraud_count"] = None

    # missing sample
    miss = 0
    checked = 0
    for c in pd.read_csv(path, chunksize=chunksize):
        miss += int(c.isna().sum().sum())
        checked += len(c)
        if checked >= missing_sample_rows:
            break
    out["missing_sample"] = miss

    return out


def main() -> int:
    root = _repo_root()
    os.chdir(root)

    p = argparse.ArgumentParser(description="Check Phase 2 output datasets (chunk-safe).")
    p.add_argument("--processed-dir", default="data/processed", help="Directory holding Phase 2 outputs.")
    p.add_argument("--chunksize", type=int, default=10_000)
    p.add_argument("--max-rows", type=int, default=0, help="0 = no limit (full scan).")
    p.add_argument("--missing-sample-rows", type=int, default=20_000)
    args = p.parse_args()

    max_rows = None if args.max_rows <= 0 else args.max_rows
    processed = Path(args.processed_dir)

    files = [
        ("cleaned.csv", "cleaned"),
        ("selected.csv", "selected"),
        ("features.csv", "features"),
        ("train_smote.csv", "smote"),
        ("train_adasyn.csv", "adasyn"),
    ]

    results = []
    for fname, tag in files:
        info = _scan_csv(
            processed / fname,
            chunksize=args.chunksize,
            max_rows=max_rows,
            missing_sample_rows=args.missing_sample_rows,
        )
        info["tag"] = tag
        results.append(info)

    print("=== Phase 2 datasets ===")
    failed = 0
    for r in results:
        if not r["exists"]:
            failed += 1
            print(f"MISS {r['tag']:<8} {r['path']}")
            continue
        if r["error"]:
            failed += 1
            print(f"ERR  {r['tag']:<8} {r['path']} | {r['error']}")
            continue

        fr = r["fraud_rate"]
        fr_s = "n/a" if fr is None else f"{100*fr:.4f}%"
        ms = r.get("missing_sample", 0)
        print(
            f"OK   {r['tag']:<8} rows={r.get('rows', 0):>8} cols={r.get('cols', 0):>4} "
            f"fraud={fr_s:<10} missing(sample)={ms}"
        )

    if failed:
        print(f"\nFAILED: {failed} file(s)")
        return 1

    print("\nPASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
