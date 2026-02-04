#!/usr/bin/env python3
from src.pipelines.phase3_train_pipeline import run_phase3, validate_phase3_output


def main():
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
    if not result["ok"]:
        raise RuntimeError(f"Smoke failed, missing: {result['missing']}")

    print("\n============================================================")
    print("✅ Phase 3 smoke test passed")
    print(f"Run dir: {run_dir}")
    print("============================================================\n")


if __name__ == "__main__":
    main()
