#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from src.pipelines.phase3_train_pipeline import run_phase3, validate_phase3_output


def _parse_args():
    p = argparse.ArgumentParser(description="Run Phase 3 training pipeline")
    p.add_argument("--model", default="rf", choices=["rf", "lr", "xgb", "lgbm"], help="Model type")
    
    # 支持 --data-mode 和 --data 别名
    p.add_argument(
        "--data-mode", "--data",
        default="raw",
        choices=["raw", "cleaned", "selected", "features", "smote", "adasyn"],
        help="Dataset mode (alias: --data)"
    )
    p.add_argument(
        "--test-size",
        default="0.2",
        help="Test size: float ratio (0,1) or int count (>=1), e.g. 0.2 or 2000"
    )
    
    # 支持 --sample-n 和 --sample_n 别名
    p.add_argument("--sample-n", "--sample_n", default=None, type=int, 
                   help="Use first N rows (optional) (alias: --sample_n)")
    p.add_argument("--seed", default=42, type=int, help="Random seed")
    p.add_argument("--out", default=None, help="Output dir (default: artifacts/phase3)")
    p.add_argument("--run-id", default=None, help="Run id suffix (default: timestamp)")
    p.add_argument("--no-validate", action="store_true", help="Skip output validation")
    p.add_argument("--no-metrics", action="store_true", help="Skip metrics display")
    return p.parse_args()


def _coerce_test_size(s: str):
    s = str(s).strip()
    try:
        if "." in s:
            return float(s)
        return int(s)
    except Exception:
        # fallback: try float anyway
        return float(s)


def _display_metrics(run_dir: str):
    """Load and display metrics from metrics.json"""
    metrics_path = Path(run_dir) / "metrics.json"
    if not metrics_path.exists():
        print(f"⚠️  metrics.json not found at {metrics_path}")
        return
    
    try:
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
    except Exception as e:
        print(f"⚠️  Failed to load metrics.json: {e}")
        return
    
    print("\n📊 Model Performance Metrics:")
    print("-" * 50)
    
    # Display default threshold metrics
    if 'default_threshold_0.5' in metrics:
        default = metrics['default_threshold_0.5']
        print("Default threshold (0.5):")
        print(f"  Accuracy:  {default.get('accuracy', 'N/A'):.4f}")
        print(f"  Precision: {default.get('precision', 'N/A'):.4f}")
        print(f"  Recall:    {default.get('recall', 'N/A'):.4f}")
        print(f"  F1 Score:  {default.get('f1_score', 'N/A'):.4f}")
        
        # Display confusion matrix
        if 'confusion_matrix' in default:
            cm = default['confusion_matrix']
            if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2:
                print(f"  Confusion Matrix:")
                print(f"    [[{cm[0][0]:>4}, {cm[0][1]:>4}],")
                print(f"     [{cm[1][0]:>4}, {cm[1][1]:>4}]]")
    
    # Display best F1 threshold metrics
    if 'best_f1_threshold' in metrics:
        best = metrics['best_f1_threshold']
        threshold = best.get('threshold', 'N/A')
        print(f"\nBest F1 threshold ({threshold:.4f}):")
        
        if 'metrics' in best:
            best_metrics = best['metrics']
            print(f"  Accuracy:  {best_metrics.get('accuracy', 'N/A'):.4f}")
            print(f"  Precision: {best_metrics.get('precision', 'N/A'):.4f}")
            print(f"  Recall:    {best_metrics.get('recall', 'N/A'):.4f}")
            print(f"  F1 Score:  {best_metrics.get('f1_score', 'N/A'):.4f}")
            
            # Display confusion matrix
            if 'confusion_matrix' in best_metrics:
                cm = best_metrics['confusion_matrix']
                if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2:
                    print(f"  Confusion Matrix:")
                    print(f"    [[{cm[0][0]:>4}, {cm[0][1]:>4}],")
                    print(f"     [{cm[1][0]:>4}, {cm[1][1]:>4}]]")
    
    # Display top-level metrics for compatibility
    if 'roc_auc' in metrics:
        print(f"\nOverall Metrics:")
        print(f"  ROC AUC: {metrics.get('roc_auc', 'N/A'):.4f}")
        print(f"  PR AUC:  {metrics.get('pr_auc', 'N/A'):.4f}")
    
    print("-" * 50)


def main():
    args = _parse_args()
    ts = _coerce_test_size(args.test_size)

    run_dir = run_phase3(
        model_name=args.model,
        data_mode=args.data_mode,
        test_size=ts,
        sample_n=args.sample_n,
        seed=args.seed,
        output_dir=args.out,
        smoke=False,
        run_id=args.run_id,
    )
    print(f"\n✅ Phase 3 finished. Run dir: {run_dir}")

    if not args.no_validate:
        result = validate_phase3_output(run_dir)
        if not result["ok"]:
            raise RuntimeError(f"Phase3 output invalid, missing: {result['missing']}")
        print("✅ Output validation passed.")
    
    if not args.no_metrics:
        _display_metrics(run_dir)


if __name__ == "__main__":
    main()
