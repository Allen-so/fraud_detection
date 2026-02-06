#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable


def fmt_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024.0:
            return f"{x:.1f} {unit}"
        x /= 1024.0
    return f"{x:.1f} PB"


def dir_size(p: Path) -> int:
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except Exception:
                pass
    return total


def list_runs(target: Path) -> list[Path]:
    if not target.exists():
        return []
    runs = [d for d in target.iterdir() if d.is_dir() and d.name.startswith("run_")]
    runs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return runs


def ensure_under_artifacts(repo_root: Path, target: Path) -> None:
    artifacts = (repo_root / "artifacts").resolve()
    t = target.resolve()
    if artifacts != t and artifacts not in t.parents:
        raise ValueError(f"Refuse to prune outside artifacts/: {target}")


def prune(targets: Iterable[Path], keep: int, yes: bool, repo_root: Path) -> int:
    print("=" * 60)
    print("prune_artifacts")
    print(f"mode: {'delete' if yes else 'dry-run'} | keep={keep}")
    print("=" * 60)

    total_delete = 0
    total_freed = 0

    for target in targets:
        if not target.exists():
            print(f"\n- {target}: not found")
            continue

        ensure_under_artifacts(repo_root, target)

        runs = list_runs(target)
        if not runs:
            print(f"\n- {target}: no run_* dirs")
            continue

        to_keep = runs[:keep]
        to_del = runs[keep:]

        freed = sum(dir_size(d) for d in to_del)
        total_delete += len(to_del)
        total_freed += freed

        print(f"\n- {target}")
        print(f"  found: {len(runs)} | keep: {len(to_keep)} | delete: {len(to_del)} | free: {fmt_bytes(freed)}")

        for d in to_del[:20]:
            print(f"  delete: {d.name}")
        if len(to_del) > 20:
            print(f"  ... +{len(to_del) - 20} more")

        if yes:
            for d in to_del:
                shutil.rmtree(d, ignore_errors=True)

    print("\nresult:")
    print(f"  deleted_dirs: {total_delete}")
    print(f"  freed:        {fmt_bytes(total_freed)}")
    if not yes:
        print("\nTip: add --yes to delete.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Keep latest N run_* directories under artifacts/.")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--yes", action="store_true", help="Actually delete. Without this, it is a dry-run.")
    ap.add_argument(
        "--targets",
        nargs="*",
        default=[
            "artifacts/phase3",
            "artifacts/phase4",
            "artifacts/smoke_phase3",
            "artifacts/smoke_phase4",
            "artifacts/test_phase3",
            "artifacts/test_phase4",
        ],
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    targets = [Path(t) for t in args.targets]
    return prune(targets, keep=max(0, int(args.keep)), yes=bool(args.yes), repo_root=repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
