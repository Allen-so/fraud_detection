#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _required_phase4() -> bool:
    return os.environ.get("REQUIRE_PHASE4", "").strip() == "1"


def main() -> int:
    os.chdir(_repo_root())

    try:
        from fastapi.testclient import TestClient
        from src.deployment.api import app
    except Exception as e:
        msg = f"Phase4 import failed: {e}"
        if _required_phase4():
            print(f"FAILED: {msg}")
            return 1
        print(f"SKIPPED: {msg}")
        return 0

    # key: don't throw server exceptions to caller; return 500 instead
    client = TestClient(app, raise_server_exceptions=False)

    r = client.get("/health")
    if r.status_code != 200:
        msg = f"/health returned {r.status_code}"
        if _required_phase4():
            print(f"FAILED: {msg}")
            print(r.text)
            return 1
        print(f"SKIPPED: {msg}")
        return 0

    r = client.get("/model_info")
    if r.status_code != 200:
        msg = "Phase4 model not ready (missing artifacts/model)."
        if _required_phase4():
            print(f"FAILED: {msg}")
            print(r.text)
            return 1
        print(f"SKIPPED: {msg}")
        return 0

    print("PASSED: Phase 4 smoke test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
