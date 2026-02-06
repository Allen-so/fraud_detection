from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_get(d: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _num_str(x: Any, nd: int) -> Optional[str]:
    try:
        if x is None:
            return None
        return f"{float(x):.{nd}f}"
    except Exception:
        return None


def _short_hash(x: Any, n: int = 8) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    return s[:n]


@dataclass
class RunMeta:
    run_name: str
    run_time: str
    artifacts_path: str
    model_present: bool
    source_phase: str = "Phase 3"


class ReportGenerator:
    def __init__(self, artifacts_root: str = "artifacts", compact: bool = True, top_k: int = 5) -> None:
        self.artifacts_root = Path(artifacts_root)
        self.latest_run_dir: Optional[Path] = None

        self.config: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        self.threshold_report: Dict[str, Any] = {}
        self.train_summary: Dict[str, Any] = {}
        self.leaderboard: List[Dict[str, Any]] = []

        self.compact = compact and os.environ.get("REPORT_VERBOSE", "").strip() != "1"
        self.top_k = max(1, int(top_k))

    # ---------- IO ----------
    def find_latest_run(self, phase: str = "phase3") -> Optional[Path]:
        phase_dir = self.artifacts_root / phase
        if not phase_dir.exists():
            return None

        candidates: List[Path] = []
        for p in phase_dir.iterdir():
            if p.is_dir() and p.name.startswith("run_"):
                candidates.append(p)

        if not candidates:
            return None

        candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        return candidates[0]

    def load_artifacts(self, run_dir: Path) -> bool:
        if not run_dir.exists():
            return False

        self.latest_run_dir = run_dir
        self.config = _read_json(run_dir / "config.json")
        self.metrics = _read_json(run_dir / "metrics.json")
        self.threshold_report = _read_json(run_dir / "threshold_report.json")
        self.train_summary = _read_json(run_dir / "train_summary.json")
        
        # Load Leaderboard if exists
        lb_path = self.artifacts_root / "leaderboard.json"
        if lb_path.exists():
            try:
                self.leaderboard = json.loads(lb_path.read_text(encoding="utf-8"))
            except:
                self.leaderboard = []

        return bool(self.metrics)

    # ---------- Data extraction ----------
    def _extract_run_meta(self) -> RunMeta:
        assert self.latest_run_dir is not None

        run_name = self.latest_run_dir.name
        run_time = (
            str(_safe_get(self.train_summary, ["run_time"], None))
            or str(_safe_get(self.train_summary, ["timestamp"], None))
            or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        model_path = (
            _safe_get(self.train_summary, ["model_path"], None)
            or _safe_get(self.metrics, ["model_path"], None)
            or _safe_get(self.config, ["model_path"], None)
        )

        model_present = False
        if model_path:
            mp = Path(str(model_path))
            if mp.is_absolute():
                model_present = mp.exists()
            else:
                model_present = (self.latest_run_dir / mp).exists()

        return RunMeta(
            run_name=run_name,
            run_time=run_time,
            artifacts_path=self.latest_run_dir.as_posix(),
            model_present=model_present,
            source_phase="Phase 3",
        )

    def _extract_confusion(self, cm: Any) -> Optional[Dict[str, int]]:
        if cm is None:
            return None
        if isinstance(cm, dict):
            return {
                "tn": int(cm.get("tn", 0)),
                "fp": int(cm.get("fp", 0)),
                "fn": int(cm.get("fn", 0)),
                "tp": int(cm.get("tp", 0)),
            }
        if isinstance(cm, list) and len(cm) == 2 and all(isinstance(r, list) and len(r) == 2 for r in cm):
            return {"tn": int(cm[0][0]), "fp": int(cm[0][1]), "fn": int(cm[1][0]), "tp": int(cm[1][1])}
        return None

    def _extract_key_metrics(self) -> Dict[str, Any]:
        roc_auc = self.metrics.get("roc_auc", self.metrics.get("roc_auc_score"))
        pr_auc = self.metrics.get("pr_auc", self.metrics.get("pr_auc_score"))
        acc = self.metrics.get("accuracy", self.metrics.get("acc"))

        best = self.metrics.get("best_f1_threshold", {}) or {}
        best_thr = best.get("threshold", self.metrics.get("best_threshold"))
        best_m = best.get("metrics", {}) or {}

        precision = best_m.get("precision")
        recall = best_m.get("recall")
        f1 = best_m.get("f1_score", best_m.get("f1"))
        
        cm_raw = best_m.get("confusion_matrix") or _safe_get(self.metrics, ["default_threshold_0.5", "confusion_matrix"], None)
        cm = self._extract_confusion(cm_raw)

        if acc is None and cm is not None:
            total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
            if total > 0:
                acc = (cm["tn"] + cm["tp"]) / total

        eval_n = (
            _safe_get(self.train_summary, ["eval_samples"], None)
            or _safe_get(self.metrics, ["eval_samples"], None)
            or _safe_get(self.threshold_report, ["eval_samples"], None)
        )

        return {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "accuracy": acc,
            "best_threshold": best_thr,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": cm,
            "eval_samples": eval_n,
        }

    def _threshold_rows(self) -> List[Dict[str, Any]]:
        tr = self.threshold_report or {}
        rows: List[Dict[str, Any]] = []

        if isinstance(tr.get("threshold_analysis"), list):
            rows = tr["threshold_analysis"]
        elif isinstance(tr.get("thresholds"), list):
            rows = tr["thresholds"]

        norm: List[Dict[str, Any]] = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            t = r.get("threshold")
            f1 = r.get("f1_score", r.get("f1"))
            if t is None or f1 is None:
                continue
            norm.append(
                {
                    "threshold": t,
                    "precision": r.get("precision"),
                    "recall": r.get("recall"),
                    "f1_score": f1,
                }
            )

        norm.sort(key=lambda x: -(float(x["f1_score"]) if x.get("f1_score") is not None else 0.0))
        return norm

    def _minimal_config_cards(self) -> List[Tuple[str, str]]:
        cfg = self.config or {}
        ts = self.train_summary or {}

        def pick(*paths: List[str]) -> Optional[Any]:
            for p in paths:
                v = _safe_get(cfg, p, None)
                if v is None:
                    v = _safe_get(ts, p, None)
                if v is not None:
                    return v
            return None

        model = pick(["model"], ["model_name"], ["model_type"], ["trainer", "model"])
        seed = pick(["seed"], ["random_seed"])
        git_commit = pick(["git_commit"], ["git_sha"], ["commit"], ["commit_hash"], ["git", "commit"], ["git", "sha"])

        cards: List[Tuple[str, str]] = []
        if model is not None:
            cards.append(("Model", str(model)))
        if seed is not None:
            cards.append(("Seed", str(seed)))
        if git_commit is not None:
            cards.append(("Git Commit", str(_short_hash(git_commit, 8) or git_commit)))
        return cards

    # ---------- Rendering helpers ----------
    def _card(self, k: str, v: Optional[str], *, small: bool = False) -> str:
        if v is None:
            return ""
        s = str(v).strip()
        if not s:
            return ""
        cls = "v small" if small else "v"
        return f"<div class='card'><div class='k'>{k}</div><div class='{cls}'>{s}</div></div>"

    def _section(self, title: str, inner_html: str) -> str:
        content = inner_html.strip()
        if not content:
            return ""
        return f"""
    <div class="section">
      <h2>{title}</h2>
      {content}
    </div>
"""

    # ---------- Charts (embedded) ----------
    def _render_performance_chart_b64(self, m: Dict[str, Any]) -> str:
        roc_auc = m.get("roc_auc")
        pr_auc = m.get("pr_auc")
        acc = m.get("accuracy")
        precision = m.get("precision")
        recall = m.get("recall")
        f1 = m.get("f1")

        plt.style.use('seaborn-v0_8-white' if 'seaborn-v0_8-white' in plt.style.available else 'default')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
        bar_color = '#007AFF'
        text_color = '#1d1d1f'

        left_labels = ["Accuracy", "Precision", "Recall", "F1"]
        left_vals = [acc, precision, recall, f1]
        left_vals_num = [float(v) if v is not None else 0.0 for v in left_vals]

        axes[0].grid(axis='y', linestyle='--', alpha=0.3, zorder=0)
        axes[0].bar(left_labels, left_vals_num, color=bar_color, alpha=0.9, width=0.6, zorder=3)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("Metrics", fontsize=11, fontweight='bold', color=text_color, pad=12)
        axes[0].tick_params(axis='x', labelsize=9, colors=text_color)
        axes[0].tick_params(axis='y', labelsize=9, colors=text_color)
        for i, v in enumerate(left_vals_num):
            axes[0].text(i, v + 0.02, f"{v:.3f}", ha='center', fontsize=8, color=text_color)
        
        for spine in axes[0].spines.values():
            spine.set_visible(False)
        axes[0].spines['left'].set_visible(True)
        axes[0].spines['left'].set_color('#e5e5e5')
        axes[0].spines['bottom'].set_visible(True)
        axes[0].spines['bottom'].set_color('#e5e5e5')

        right_labels = ["ROC AUC", "PR AUC"]
        right_vals = [roc_auc, pr_auc]
        right_vals_num = [float(v) if v is not None else 0.0 for v in right_vals]

        axes[1].grid(axis='y', linestyle='--', alpha=0.3, zorder=0)
        axes[1].bar(right_labels, right_vals_num, color=bar_color, alpha=0.9, width=0.5, zorder=3)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("AUC", fontsize=11, fontweight='bold', color=text_color, pad=12)
        axes[1].tick_params(axis='x', labelsize=9, colors=text_color)
        axes[1].tick_params(axis='y', labelsize=9, colors=text_color)
        for i, v in enumerate(right_vals_num):
            axes[1].text(i, v + 0.02, f"{v:.4f}", ha='center', fontsize=8, color=text_color)

        for spine in axes[1].spines.values():
            spine.set_visible(False)
        axes[1].spines['left'].set_visible(True)
        axes[1].spines['left'].set_color('#e5e5e5')
        axes[1].spines['bottom'].set_visible(True)
        axes[1].spines['bottom'].set_color('#e5e5e5')

        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", transparent=True)
        plt.close(fig)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    # ---------- HTML ----------
    def _render_leaderboard(self) -> str:
        if not self.leaderboard:
            return ""
        
        rows = []
        for r in self.leaderboard:
            is_champ = r.get("is_champion", False)
            cls = "highlight" if is_champ else ""
            badge = "🏆 " if is_champ else ""
            rows.append(
                f"<tr class='{cls}'>"
                f"<td>{badge}{r.get('model', 'Unknown')}</td>"
                f"<td>{_num_str(r.get('f1'), 4)}</td>"
                f"<td>{_num_str(r.get('roc_auc'), 4)}</td>"
                f"</tr>"
            )

        return f"""
        <div class="section">
          <h2>Model Benchmark</h2>
          <div class="table-wrapper">
          <table class="data">
            <thead>
              <tr>
                <th>Model</th>
                <th>F1 Score</th>
                <th>ROC AUC</th>
              </tr>
            </thead>
            <tbody>
              {''.join(rows)}
            </tbody>
          </table>
          </div>
        </div>
        """

    def _render_threshold_table(self, rows: List[Dict[str, Any]], best_thr: Optional[float]) -> str:
        if not rows:
            return ""

        body = []
        for r in rows:
            t = r.get("threshold")
            try:
                t_f = float(t) if t is not None else None
            except Exception:
                t_f = None

            is_best = False
            if best_thr is not None and t_f is not None:
                is_best = abs(t_f - best_thr) < 1e-12

            cls = "highlight" if is_best else ""
            body.append(
                f"<tr class='{cls}'>"
                f"<td>{_num_str(t, 4) or ''}</td>"
                f"<td>{_num_str(r.get('precision'), 4) or ''}</td>"
                f"<td>{_num_str(r.get('recall'), 4) or ''}</td>"
                f"<td>{_num_str(r.get('f1_score'), 4) or ''}</td>"
                f"</tr>"
            )

        table = f"""
      <div class="table-wrapper">
      <table class="data">
        <thead>
          <tr>
            <th>Threshold</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1 Score</th>
          </tr>
        </thead>
        <tbody>
          {''.join(body)}
        </tbody>
      </table>
      </div>
"""
        return table

    def _render_confusion_matrix(self, cm: Dict[str, int]) -> str:
        return f"""
      <div class="table-wrapper">
      <table class="cm">
        <thead>
          <tr><th></th><th colspan="2">Predicted</th></tr>
          <tr><th class="actual-header">Actual</th><th class="sub-header">Legit (0)</th><th class="sub-header">Fraud (1)</th></tr>
        </thead>
        <tbody>
          <tr><th>Legit (0)</th><td class="tn">{cm["tn"]}</td><td class="fp">{cm["fp"]}</td></tr>
          <tr><th>Fraud (1)</th><td class="fn">{cm["fn"]}</td><td class="tp">{cm["tp"]}</td></tr>
        </tbody>
      </table>
      </div>
"""

    def generate_report_html(self) -> str:
        if not self.latest_run_dir:
            latest = self.find_latest_run("phase3")
            if not latest or not self.load_artifacts(latest):
                raise RuntimeError("No usable Phase 3 run found under artifacts/phase3/")

        meta = self._extract_run_meta()
        m = self._extract_key_metrics()

        thr: Optional[float] = None
        try:
            if m.get("best_threshold") is not None:
                thr = float(m["best_threshold"])
        except Exception:
            thr = None

        cm = m.get("confusion_matrix")

        rows = self._threshold_rows()[: self.top_k]
        cfg_cards = self._minimal_config_cards()
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

        # Meta chips
        meta_chips = f"""
            <div class="chip"><span class="pill">Run</span> {meta.run_name}</div>
            <div class="chip"><span class="pill">Model</span> {'✓ Ready' if meta.model_present else 'Missing'}</div>
            <div class="chip"><span class="pill">Generated</span> {generated_at}</div>
            <div class="chip"><span class="pill">Source</span> {meta.source_phase}</div>
        """

        # Decision Cards
        decision_cards = []
        if thr is not None:
            decision_cards.append(self._card("Threshold", _num_str(thr, 3)))
        
        f1 = _num_str(m.get("f1"), 3)
        if f1:
            decision_cards.append(self._card("F1 Score", f1))
        
        pr = _num_str(m.get("precision"), 3)
        if pr:
            decision_cards.append(self._card("Precision", pr))
            
        rc = _num_str(m.get("recall"), 3)
        if rc:
            decision_cards.append(self._card("Recall", rc))

        decision_section = self._section("Model Decision", f"<div class='grid-4'>{''.join(decision_cards)}</div>")

        # Metrics Cards
        metric_cards = []
        metric_cards.append(self._card("ROC AUC", _num_str(m.get("roc_auc"), 4)))
        metric_cards.append(self._card("PR AUC", _num_str(m.get("pr_auc"), 4)))
        metric_cards.append(self._card("Accuracy", _num_str(m.get("accuracy"), 3)))
        metric_cards.append(self._card("Eval Samples", str(m["eval_samples"]) if m.get("eval_samples") is not None else None))

        metric_cards_html = "".join([c for c in metric_cards if c.strip()])
        metrics_section = self._section("Key Metrics", f"<div class='grid-4'>{metric_cards_html}</div>")

        # CM
        cm_section = ""
        if cm is not None:
            cm_section = self._section("Confusion Matrix", self._render_confusion_matrix(cm))

        # Chart
        chart_section = ""
        has_any = any(m.get(k) is not None for k in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"])
        if has_any:
            chart_uri = self._render_performance_chart_b64(m)
            chart_section = self._section(
                "Performance Charts",
                f"""
      <figure>
        <img src="{chart_uri}" alt="Performance charts"/>
      </figure>
""",
            )
        
        # Leaderboard
        lb_section = self._render_leaderboard()

        # Thresholds
        thr_section = ""
        if rows:
            table_html = self._render_threshold_table(rows, best_thr=thr)
            thr_section = self._section(f"Threshold Analysis (Top {len(rows)})", table_html)

        # Config
        cfg_items = "".join([self._card(k, v, small=True) for k, v in cfg_cards])
        cfg_section = self._section("Configuration", f"<div class='grid-4'>{cfg_items}</div>") if cfg_items else ""

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Fraud Detection Report</title>
  <style>
    :root {{
      --bg-body: #F5F5F7;
      --bg-card: #FFFFFF;
      --text-primary: #1D1D1F;
      --text-secondary: #86868B;
      --accent: #007AFF;
      --accent-soft: rgba(0, 122, 255, 0.04);
      --border: rgba(0,0,0,0.05);
      --shadow: 0 4px 20px rgba(0,0,0,0.04);
      --radius: 18px;
      --radius-sm: 10px;
      --font-stack: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg-body: #000000;
        --bg-card: #1C1C1E;
        --text-primary: #F5F5F7;
        --text-secondary: #86868B;
        --accent: #0A84FF;
        --accent-soft: rgba(10, 132, 255, 0.15);
        --border: rgba(255,255,255,0.08);
        --shadow: 0 8px 24px rgba(0,0,0,0.25);
      }}
    }}

    * {{ box-sizing: border-box; }}
    
    body {{
      margin: 0;
      font-family: var(--font-stack);
      color: var(--text-primary);
      background: var(--bg-body);
      -webkit-font-smoothing: antialiased;
      line-height: 1.5;
    }}

    .container {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 50px 24px 80px;
    }}

    /* Header */
    .hero {{
      margin-bottom: 48px;
      text-align: center;
    }}
    
    .hero h1 {{
      margin: 0 0 16px;
      font-size: 36px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}

    .chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      justify-content: center;
      margin-top: 12px;
    }}

    .chip {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 14px;
      border-radius: 99px;
      background: var(--bg-card);
      font-size: 13px;
      font-weight: 500;
      color: var(--text-secondary);
      box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }}

    .pill {{
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 700;
      color: var(--accent);
    }}

    /* Sections */
    .section {{
      margin-bottom: 32px;
      background: var(--bg-card);
      border-radius: var(--radius);
      padding: 32px;
      box-shadow: var(--shadow);
    }}
    
    .section h2 {{
      margin: 0 0 24px 0;
      font-size: 20px;
      font-weight: 600;
      color: var(--text-primary);
      letter-spacing: -0.01em;
    }}

    /* Grids */
    .grid-4 {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 20px;
    }}
    
    @media (max-width: 768px) {{
      .grid-4 {{ grid-template-columns: repeat(2, 1fr); }}
    }}
    @media (max-width: 480px) {{
      .grid-4 {{ grid-template-columns: 1fr; }}
    }}

    /* Cards */
    .card {{
      background: var(--bg-body);
      border-radius: var(--radius-sm);
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      min-height: 90px;
    }}
    
    .k {{
      color: var(--text-secondary);
      font-size: 13px;
      font-weight: 600;
      letter-spacing: 0.02em;
      margin-bottom: 6px;
      text-transform: uppercase;
    }}
    
    .v {{
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text-primary);
    }}
    
    .v.small {{
      font-size: 15px;
      font-weight: 500;
      word-break: break-all;
      letter-spacing: 0;
    }}

    /* Tables */
    .table-wrapper {{
      overflow-x: auto;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}

    th, td {{
      padding: 14px 16px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      font-variant-numeric: tabular-nums;
    }}

    /* Restore Gray Header */
    th {{
      background-color: #F5F5F7;
      color: var(--text-secondary);
      font-weight: 600;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    @media (prefers-color-scheme: dark) {{
      th {{ background-color: #2C2C2E; }}
    }}

    td {{
      color: var(--text-primary);
      font-weight: 500;
    }}

    tr:last-child td {{ border-bottom: none; }}
    
    /* Subtle Highlight */
    tr.highlight {{
      background-color: var(--accent-soft);
    }}
    tr.highlight td:first-child {{
      color: var(--accent);
      font-weight: 700;
      position: relative;
    }}
    tr.highlight td:first-child::before {{
      content: "●";
      color: var(--accent);
      font-size: 8px;
      position: absolute;
      left: 4px;
      top: 17px;
    }}

    /* Confusion Matrix */
    table.cm th, table.cm td {{
      text-align: center;
      width: 33%;
    }}
    table.cm th.actual-header {{ width: 20%; font-weight: 700; }}
    table.cm td {{ font-size: 17px; font-weight: 600; }}
    
    .tp, .tn {{ color: var(--accent); }}
    .fp, .fn {{ opacity: 0.5; }}

    /* Charts */
    figure {{
      margin: 0;
      display: flex;
      justify-content: center;
    }}
    
    figure img {{
      max-width: 100%;
      height: auto;
    }}

    /* Footer */
    .footer {{
      margin-top: 48px;
      color: var(--text-secondary);
      font-size: 13px;
      text-align: center;
      opacity: 0.5;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="hero">
      <h1>Fraud Detection Report</h1>
      <div class="chips">
        {meta_chips}
      </div>
    </div>

    {lb_section}

    {decision_section}
    {metrics_section}
    {chart_section}
    {cm_section}
    {thr_section}
    {cfg_section}

    <div class="footer">
      <div>Generated via MLOps Pipeline · {meta.run_name}</div>
    </div>
  </div>
</body>
</html>
"""
        return html

    def save_report(self, html: str, output_path: str = "REPORT.html") -> bool:
        try:
            Path(output_path).write_text(html, encoding="utf-8")
            return True
        except Exception:
            return False


def main() -> None:
    gen = ReportGenerator(artifacts_root="artifacts", compact=True, top_k=5)
    latest = gen.find_latest_run("phase3")
    if not latest or not gen.load_artifacts(latest):
        raise SystemExit("No usable Phase 3 run found under artifacts/phase3/")
    html = gen.generate_report_html()
    if not gen.save_report(html, "REPORT.html"):
        raise SystemExit("Failed to write REPORT.html")


if __name__ == "__main__":
    main()