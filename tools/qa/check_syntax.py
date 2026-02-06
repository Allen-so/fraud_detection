#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    root = _repo_root()
    src = root / "src"
    if not src.exists():
        print(f"ERROR: src/ not found: {src}")
        return 1

    errors: list[str] = []
    for py in sorted(src.rglob("*.py")):
        rel = py.relative_to(root)
        try:
            compile(py.read_text(encoding="utf-8"), str(rel), "exec")
            print(f"OK  {rel}")
        except SyntaxError as e:
            msg = f"{rel}:{e.lineno}:{e.offset or 0}: {e.msg}"
            errors.append(msg)
            print(f"ERR {msg}")
        except Exception as e:
            msg = f"{rel}: {e}"
            errors.append(msg)
            print(f"ERR {msg}")

    if errors:
        print(f"\nFAILED: {len(errors)} file(s)")
        return 1

    print("\nPASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
