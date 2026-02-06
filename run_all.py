"""
Fraud Detection Pipeline - Main Controller
Apple-style: Benchmark All Models -> Pick Winner -> Generate Report
"""
import sys
import json
import webbrowser
from pathlib import Path
from typing import List, Dict, Any

# Ensure src is in python path
sys.path.append(str(Path(__file__).parent / "src"))

from src.pipelines.phase3_train_pipeline import run_phase3 as train_pipeline
from visualization.report_generator import ReportGenerator

# ---------- Minimalist Logger ----------
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    DIM = '\033[90m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def _log(msg: str, state: str = "info"):
    if state == "info":    print(f"{Colors.BLUE}•{Colors.ENDC} {msg}")
    elif state == "success": print(f"{Colors.GREEN}✓{Colors.ENDC} {msg}")
    elif state == "warn":    print(f"{Colors.YELLOW}⚠{Colors.ENDC} {msg}")
    elif state == "skip":    print(f"{Colors.DIM}→ Skip: {msg}{Colors.ENDC}")
    elif state == "header":  print(f"\n{Colors.HEADER}{Colors.BOLD}{msg}{Colors.ENDC}\n" + "-"*40)

def _read_metrics(run_dir: Path) -> Dict[str, float]:
    """Helper to read metrics from a run directory."""
    try:
        data = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        return {
            "roc_auc": data.get("roc_auc", 0.0),
            "f1": data.get("best_f1_threshold", {}).get("metrics", {}).get("f1_score", 0.0)
        }
    except:
        return {"roc_auc": 0.0, "f1": 0.0}

# ---------- Pipeline Phases ----------
def run_phase1():
    _log("Phase 1: Data Check", "info")
    if Path("data/raw/fraud_data.csv").exists():
         _log("Raw data found.", "success")
    else:
        _log("Missing raw data. Please run notebooks first.", "warn")

def run_phase2():
    _log("Phase 2: Feature Engineering", "info")
    try:
        import run_phase2 as p2
        p2.main()
        _log("Features processed.", "success")
    except Exception as e:
        print(f"Phase 2 Failed: {e}")

def run_phase3_benchmark() -> Path:
    """Train all models and return the path of the best one."""
    _log("Phase 3: Model Arena (Training 4 Models)", "header")
    
    # Define contenders
    models = ["rf", "lr", "lgbm", "xgb"]
    results = []

    for model_name in models:
        print(f"{Colors.DIM}  Training {model_name.upper()}...{Colors.ENDC}", end="\r")
        try:
            # FIX: Correct argument is 'model_name'
            run_dir_str = train_pipeline(model_name=model_name, data_mode="raw")
            run_dir = Path(run_dir_str)
            
            # Read result
            m = _read_metrics(run_dir)
            results.append({
                "model": model_name,
                "path": run_dir,
                "roc_auc": m["roc_auc"],
                "f1": m["f1"]
            })
            print(f"  {Colors.GREEN}✓{Colors.ENDC} {model_name.upper():<4} | AUC: {m['roc_auc']:.4f} | F1: {m['f1']:.4f}")
            
        except ImportError:
            print(f"  {Colors.DIM}→ {model_name.upper()} skipped (library missing){Colors.ENDC}")
        except Exception as e:
            if "unexpected keyword argument" in str(e):
                 print(f"  {Colors.RED}× {model_name.upper()} failed: Argument mismatch in pipeline.{Colors.ENDC}")
            print(f"  {Colors.RED}× {model_name.upper()} failed: {e}{Colors.ENDC}")

    # --- Leaderboard ---
    print(f"\n  {Colors.BOLD}🏆 Leaderboard (Sorted by F1 Score){Colors.ENDC}")
    print(f"  {'Model':<10} {'F1 Score':<10} {'ROC AUC':<10}")
    print(f"  {'-'*30}")
    
    if not results:
        _log("No models trained successfully.", "warn")
        sys.exit(1)

    # Sort by F1 Score (Better for Fraud Detection)
    results.sort(key=lambda x: x["f1"], reverse=True)
    
    for i, res in enumerate(results):
        prefix = "🥇" if i == 0 else "  "
        print(f"  {prefix} {res['model'].upper():<6} {res['f1']:.4f}     {res['roc_auc']:.4f}")

    # Save Leaderboard for Report Generator
    lb_data = [
        {"model": r["model"].upper(), "roc_auc": r["roc_auc"], "f1": r["f1"], "is_champion": (i==0)}
        for i, r in enumerate(results)
    ]
    Path("artifacts/leaderboard.json").write_text(json.dumps(lb_data, indent=2), encoding="utf-8")

    return results[0]["path"]

def generate_report(run_dir: Path):
    """Generate report for the specific run."""
    _log(f"Generating Report for Champion: {run_dir.name}", "header")
    report_path = Path("REPORT.html")
    
    try:
        gen = ReportGenerator(artifacts_root="artifacts", compact=True)
        # Force load the specific champion run
        if gen.load_artifacts(run_dir):
            html = gen.generate_report_html()
            if gen.save_report(html, str(report_path)):
                _log(f"Report ready: {report_path.name}", "success")
                try:
                    webbrowser.open(report_path.resolve().as_uri())
                except:
                    pass
        else:
            _log("Failed to load artifacts.", "warn")
            
    except Exception as e:
        print(f"Report generation failed: {e}")

# ---------- Main Controller ----------
def main():
    _log("Starting Fraud Detection Pipeline", "header")

    # 1. Data
    run_phase1()

    # 2. POC (Features)
    run_phase2()

    # 3. Arena (Train All & Pick Best)
    best_run_path = run_phase3_benchmark()

    # 4. Report (For Best Model)
    generate_report(best_run_path)

    print(f"\n{Colors.GREEN}Done.{Colors.ENDC}")

if __name__ == "__main__":
    main()