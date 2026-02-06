from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def extract_feature_importance(
    model: Any, feature_names: List[str]
) -> Tuple[bool, Optional[str], List[Dict[str, float]]]:
    if model is None:
        return False, None, []

    method: Optional[str] = None
    importances: Optional[np.ndarray] = None

    if hasattr(model, "feature_importances_"):
        method = "tree_importance"
        importances = np.asarray(getattr(model, "feature_importances_"), dtype=float)
    elif hasattr(model, "coef_"):
        method = "linear_coef"
        coef = np.asarray(getattr(model, "coef_"), dtype=float)
        importances = np.abs(coef).ravel()

    if importances is None or importances.size == 0:
        return False, method, []

    n = min(len(feature_names), int(importances.size))
    pairs = list(zip(feature_names[:n], importances[:n]))
    pairs.sort(key=lambda x: float(x[1]), reverse=True)

    items = [{"feature": f, "importance": float(v)} for f, v in pairs]
    return True, method, items


def save_feature_importance(output_dir: Path, method: str, feature_importance: List[Dict[str, float]]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "feature_importance.json"
    payload = {"method": method, "feature_importance": feature_importance}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def generate_explainability_artifact(
    model: Any,
    feature_names: List[str],
    output_dir: Path,
    top_n: int = 20,
) -> Tuple[bool, Optional[Path], str]:
    available, method, items = extract_feature_importance(model, feature_names)
    if not available or not method:
        return False, None, "Model does not support feature importance."

    save_feature_importance(output_dir, method, items[: max(0, int(top_n))])
    return True, (output_dir / "feature_importance.json"), "Feature importance generated."


def load_explainability_artifact(output_dir: Path) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    path = output_dir / "feature_importance.json"
    if not path.exists():
        return False, None, "Artifact not found."

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return True, data, None
    except Exception as e:
        return False, None, f"Failed to load artifact: {e}"


def get_feature_importance_summary(artifact_data: Dict[str, Any], top_n: int = 20) -> List[Dict[str, Any]]:
    items = artifact_data.get("feature_importance", [])
    if not isinstance(items, list) or not items:
        return []

    top_items = items[: max(0, int(top_n))]
    values = [float(x.get("importance", 0.0)) for x in top_items]
    max_v = max(values) if values else 0.0

    out: List[Dict[str, Any]] = []
    for x in top_items:
        imp = float(x.get("importance", 0.0))
        out.append(
            {
                "feature": str(x.get("feature", "")),
                "importance": imp,
                "normalized_importance": (imp / max_v) if max_v > 0 else None,
            }
        )
    return out
