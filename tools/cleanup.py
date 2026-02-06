#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable, Tuple


DIR_NAMES = {
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".coverage_html",
    "htmlcov",
    ".tox",
    ".nox",
    ".cache",
}

FILE_SUFFIXES = {".pyc", ".pyo", ".pyd", ".so", ".log", ".tmp", ".temp"}


def repo_root_from_here() -> Path:
    # tools/cleanup.py -> repo root
    return Path(__file__).resolve().parents[1]


def collect_targets(root: Path, include_notebook_outputs: bool) -> Tuple[list[Path], list[Path]]:
    dirs: list[Path] = []
    files: list[Path] = []

    for p in root.rglob("*"):
        name = p.name

        if p.is_dir():
            if name in DIR_NAMES:
                dirs.append(p)
            if include_notebook_outputs and name == "notebook_outputs":
                dirs.append(p)
            continue

        if p.is_file():
            if name == ".coverage" or p.suffix.lower() in FILE_SUFFIXES:
                files.append(p)

    # de-dup and stable order
    dirs = sorted(set(dirs), key=lambda x: str(x))
    files = sorted(set(files), key=lambda x: str(x))
    return dirs, files


def safe_delete(paths: Iterable[Path], yes: bool) -> tuple[int, int]:
    count = 0
    bytes_freed = 0

    for p in paths:
        try:
            if not p.exists():
                continue

            if p.is_file():
                size = p.stat().st_size
                if yes:
                    p.unlink()
                count += 1
                bytes_freed += size
            elif p.is_dir():
                # best-effort size
                size = 0
                for f in p.rglob("*"):
                    if f.is_file():
                        try:
                            size += f.stat().st_size
                        except Exception:
                            pass
                if yes:
                    shutil.rmtree(p, ignore_errors=True)
                count += 1
                bytes_freed += size
        except Exception:
            continue

    return count, bytes_freed


def fmt_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024.0:
            return f"{x:.1f} {unit}"
        x /= 1024.0
    return f"{x:.1f} PB"


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean caches and temporary files (safe by default).")
    ap.add_argument("--repo-root", default=None, help="Repo root (default: auto-detect).")
    ap.add_argument("--include-notebook-outputs", action="store_true", help="Also remove notebook_outputs/ directory.")
    ap.add_argument("--yes", action="store_true", help="Actually delete. Without this, it is a dry-run.")
    args = ap.parse_args()

    root = Path(args.repo_root).resolve() if args.repo_root else repo_root_from_here()
    if not root.exists():
        raise FileNotFoundError(f"repo_root not found: {root}")

    dirs, files = collect_targets(root, include_notebook_outputs=bool(args.include_notebook_outputs))

    print("=" * 60)
    print("cleanup")
    print(f"root: {root}")
    print(f"mode: {'delete' if args.yes else 'dry-run'}")
    print("=" * 60)
    print(f"dirs:  {len(dirs)}")
    print(f"files: {len(files)}")

    preview = (dirs + files)[:40]
    if preview:
        print("\npreview:")
        for p in preview:
            print(f"  - {p.relative_to(root)}")
        if len(dirs) + len(files) > 40:
            print(f"  ... +{len(dirs) + len(files) - 40} more")

    count, freed = safe_delete(dirs + files, yes=bool(args.yes))
    print("\nresult:")
    print(f"  removed: {count}")
    print(f"  freed:   {fmt_bytes(freed)}")
    if not args.yes:
        print("\nTip: add --yes to delete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
