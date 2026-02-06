#!/usr/bin/env python3
"""Check live Phase 4 API server (optional)."""

from __future__ import annotations

import os
import argparse

import httpx


def _required_phase4() -> bool:
    return os.environ.get("REQUIRE_PHASE4", "").strip() == "1"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--timeout", type=int, default=10)
    args = p.parse_args()

    try:
        with httpx.Client(timeout=args.timeout) as c:
            r = c.get(f"{args.url}/health")
        if r.status_code != 200:
            raise RuntimeError(f"/health {r.status_code}: {r.text}")
    except Exception as e:
        msg = f"server not ready: {args.url} ({e})"
        if _required_phase4():
            print(f"FAILED: {msg}")
            return 1
        print(f"SKIPPED: {msg}")
        return 0

    print("PASSED: Phase 4 API is reachable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
