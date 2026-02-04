"""
Explainability module for model feature importance analysis.
"""
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime


def extract_feature_importance(model: Any, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Extract feature importance from a model.
    
    Supports:
    - RandomForest, XGBoost, LightGBM: feature_importances_
    - LogisticRegression: coef_ (absolute values)
    - Other scikit-learn models with feature_importances_ or coef_
    
    Args:
        model: Trained model object
        feature_names: List of feature names. If None, uses indices.
        
    Returns:
        Dictionary with feature importance information
    """
    if feature_names is None:
        # Try to get feature names from model
        if hasattr(model, 'feature_names_in_'):
            feature_names = model.feature_names_in_.tolist()
        else:
            # Use indices as fallback
            if hasattr(model, 'n_features_in_'):
                n_features = model.n_features_in_
            elif hasattr(model, 'coef_'):
                n_features = len(model.coef_[0]) if len(model.coef_.shape) > 1 else len(model.coef_)
            elif hasattr(model, 'feature_importances_'):
                n_features = len(model.feature_importances_)
            else:
                n_features = 0
            feature_names = [f"feature_{i}" for i in range(n_features)]
    
    importance_data = {}
    
    # Try to get feature importances
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        importance_type = "feature_importance"
    elif hasattr(model, 'coef_'):
        # For linear models, use absolute coefficients as importance
        coef = model.coef_
        if len(coef.shape) > 1:
            # Multi-class or multi-output, take max absolute value across classes
            importances = np.max(np.abs(coef), axis=0)
        else:
            importances = np.abs(coef)
        importance_type = "coefficient_absolute"
    else:
        # No importance available
        return {
            "available": False,
            "message": "Model does not support feature importance extraction",
            "feature_names": feature_names,
            "importance_type": "none"
        }
    
    # Normalize importances to sum to 1
    if importances.sum() > 0:
        normalized_importances = importances / importances.sum()
    else:
        normalized_importances = importances
    
    # Create list of (feature_name, importance) pairs
    feature_importance_pairs = []
    for name, imp in zip(feature_names, normalized_importances):
        feature_importance_pairs.append({
            "feature": name,
            "importance": float(imp),
            "importance_raw": float(importances[len(feature_importance_pairs)]) if len(importances) > len(feature_importance_pairs) else float(imp)
        })
    
    # Sort by importance (descending)
    feature_importance_pairs.sort(key=lambda x: x["importance"], reverse=True)
    
    # Get top 20 features
    top_n = min(20, len(feature_importance_pairs))
    top_features = feature_importance_pairs[:top_n]
    
    # Calculate cumulative importance
    cumulative_importance = sum(item["importance"] for item in top_features)
    
    return {
        "available": True,
        "importance_type": importance_type,
        "total_features": len(feature_names),
        "top_n": top_n,
        "top_features": top_features,
        "cumulative_importance": float(cumulative_importance),
        "all_features": feature_importance_pairs,
        "feature_names": feature_names,
        "model_type": type(model).__name__
    }


def generate_explainability_artifact(
    model: Any,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    output_dir: Optional[Path] = None,
    feature_names: Optional[List[str]] = None,
    phase4_run_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generate explainability artifact and save to file.
    
    Args:
        model: Trained model
        config: Model configuration
        metrics: Model metrics
        output_dir: Directory to save artifact. If None, creates artifacts/phase4/run_YYYYMMDD_HHMMSS/
        feature_names: List of feature names
        phase4_run_id: Optional Phase 4 run ID. If None, generates from timestamp.
        
    Returns:
        Explainability artifact dictionary
    """
    # Extract feature importance
    importance_info = extract_feature_importance(model, feature_names)
    
    # Generate Phase 4 run ID if not provided
    if phase4_run_id is None:
        phase4_run_id = f"phase4_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Get source Phase 3 run ID from config
    source_phase3_run_id = config.get("run_id", "unknown")
    
    # Create artifact
    artifact = {
        "generated_at": datetime.now().isoformat(),
        "phase4_run_id": phase4_run_id,
        "source_phase3_run_id": source_phase3_run_id,
        "model_name": config.get("model_name", "unknown"),
        "model_type": type(model).__name__,
        "feature_importance": importance_info,
        "config_summary": {
            "data_mode": config.get("data_mode"),
            "seed": config.get("seed"),
            "sample_n": config.get("sample_n"),
            "test_size": config.get("test_size"),
        },
        "metrics_summary": {
            "roc_auc": metrics.get("roc_auc"),
            "pr_auc": metrics.get("pr_auc"),
            "best_f1_threshold": metrics.get("best_f1_threshold", {}).get("threshold"),
        }
    }
    
    # Save to file if output_dir is provided
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = output_dir / "explainability.json"
        
        try:
            with open(artifact_path, 'w', encoding='utf-8') as f:
                json.dump(artifact, f, indent=2, ensure_ascii=False)
            print(f"Explainability artifact saved to: {artifact_path}")
        except Exception as e:
            print(f"Warning: Failed to save explainability artifact: {e}")
    
    return artifact


def load_explainability_artifact(artifact_path: Path) -> Dict[str, Any]:
    """
    Load explainability artifact from file.
    
    Args:
        artifact_path: Path to explainability.json
        
    Returns:
        Explainability artifact dictionary
        
    Raises:
        FileNotFoundError: If artifact file doesn't exist
        ValueError: If artifact is malformed
    """
    if not artifact_path.exists():
        raise FileNotFoundError(f"Explainability artifact not found: {artifact_path}")
    
    try:
        with open(artifact_path, 'r', encoding='utf-8') as f:
            artifact = json.load(f)
        
        # Backward compatibility: handle old format with just "run_id"
        if "run_id" in artifact and "phase4_run_id" not in artifact:
            # Old format: run_id is the Phase 3 run ID
            artifact["source_phase3_run_id"] = artifact["run_id"]
            # Generate a Phase 4 run ID from the generated_at timestamp
            try:
                generated_at = artifact.get("generated_at", "")
                if generated_at:
                    dt = datetime.fromisoformat(generated_at.replace('Z', '+00:00'))
                    artifact["phase4_run_id"] = f"phase4_{dt.strftime('%Y%m%d_%H%M%S')}"
                else:
                    artifact["phase4_run_id"] = "phase4_unknown"
            except:
                artifact["phase4_run_id"] = "phase4_unknown"
        
        # Basic validation for new format
        required_keys = ["generated_at", "phase4_run_id", "source_phase3_run_id", "model_name", "feature_importance"]
        for key in required_keys:
            if key not in artifact:
                raise ValueError(f"Explainability artifact missing required key: {key}")
        
        return artifact
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse explainability artifact: {e}")
    except Exception as e:
        raise ValueError(f"Failed to load explainability artifact: {e}")


def get_feature_importance_summary(artifact: Dict[str, Any], top_n: int = 10) -> Dict[str, Any]:
    """
    Get a summary of feature importance from an artifact.
    
    Args:
        artifact: Explainability artifact
        top_n: Number of top features to include
        
    Returns:
        Summary dictionary
    """
    feature_importance = artifact.get("feature_importance", {})
    
    if not feature_importance.get("available", False):
        return {
            "available": False,
            "message": feature_importance.get("message", "Feature importance not available")
        }
    
    top_features = feature_importance.get("top_features", [])
    top_n = min(top_n, len(top_features))
    
    return {
        "available": True,
        "importance_type": feature_importance.get("importance_type"),
        "total_features": feature_importance.get("total_features"),
        "top_features": top_features[:top_n],
        "cumulative_importance": feature_importance.get("cumulative_importance"),
        "model_type": artifact.get("model_type")
    }