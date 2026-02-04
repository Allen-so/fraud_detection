"""
Phase 4 deployment pipeline - single source of truth for loading models and making predictions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List, Union
from datetime import datetime

import joblib
import pandas as pd
import numpy as np


def resolve_latest_run_dir(base_dir: str = "artifacts/phase3", run_dir: Optional[str] = None) -> Path:
    """
    Resolve the run directory to use.
    
    Priority:
    1. Explicit run_dir if provided
    2. Environment variable MODEL_RUN_DIR
    3. Latest run in base_dir (by timestamp in run_YYYYMMDD_HHMMSS) that has all required artifacts
    
    Args:
        base_dir: Base directory containing phase3 runs
        run_dir: Explicit run directory (overrides everything)
        
    Returns:
        Path to the run directory
        
    Raises:
        FileNotFoundError: If no valid run directory found
    """
    # 1. Explicit run_dir
    if run_dir is not None:
        path = Path(run_dir)
        if path.exists():
            return path.resolve()
        raise FileNotFoundError(f"Explicit run_dir not found: {run_dir}")
    
    # 2. Environment variable
    env_run_dir = os.environ.get("MODEL_RUN_DIR")
    if env_run_dir:
        path = Path(env_run_dir)
        if path.exists():
            return path.resolve()
        # If env var is set but path doesn't exist, warn but continue
        print(f"Warning: MODEL_RUN_DIR={env_run_dir} not found, falling back to latest run")
    
    # 3. Find latest run in base_dir that has all required artifacts
    base_path = Path(base_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Base directory not found: {base_dir}")
    
    # Find directories matching run_YYYYMMDD_HHMMSS pattern
    valid_run_dirs = []
    for item in base_path.iterdir():
        if item.is_dir() and item.name.startswith("run_"):
            # Try to parse timestamp from name
            try:
                # run_20260203_195510
                timestamp_str = item.name[4:]  # Remove "run_"
                # Validate format (YYYYMMDD_HHMMSS)
                if len(timestamp_str) == 15 and "_" in timestamp_str:
                    # Check if all required artifacts exist
                    required_files = [
                        item / "model.joblib",
                        item / "config.json",
                        item / "metrics.json",
                        item / "threshold_report.json",
                    ]
                    if all(f.exists() for f in required_files):
                        valid_run_dirs.append(item)
            except Exception:
                continue
    
    if not valid_run_dirs:
        raise FileNotFoundError(f"No valid run directories found in {base_dir} (with all required artifacts)")
    
    # Sort by name (which includes timestamp) descending
    latest_run = sorted(valid_run_dirs, key=lambda x: x.name, reverse=True)[0]
    print(f"Selected run directory: {latest_run.name}")
    return latest_run.resolve()


def load_phase3_artifacts(run_dir: Union[str, Path]) -> Tuple[Any, Dict[str, Any], Dict[str, Any], Dict[str, Any], float]:
    """
    Load all artifacts from a phase3 run directory.
    
    Args:
        run_dir: Path to the run directory
        
    Returns:
        Tuple of (model, config, metrics, threshold_report, best_threshold)
        
    Raises:
        FileNotFoundError: If any required artifact is missing
        ValueError: If artifacts are malformed
    """
    run_path = Path(run_dir)
    
    # Required files
    model_path = run_path / "model.joblib"
    config_path = run_path / "config.json"
    metrics_path = run_path / "metrics.json"
    threshold_path = run_path / "threshold_report.json"
    
    for path, name in [
        (model_path, "model.joblib"),
        (config_path, "config.json"),
        (metrics_path, "metrics.json"),
        (threshold_path, "threshold_report.json"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required artifact not found in {run_dir}: {name}")
    
    # Load model
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise ValueError(f"Failed to load model from {model_path}: {e}")
    
    # Load config
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to load config from {config_path}: {e}")
    
    # Load metrics
    try:
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to load metrics from {metrics_path}: {e}")
    
    # Load threshold report
    try:
        with open(threshold_path, 'r', encoding='utf-8') as f:
            threshold_report = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to load threshold report from {threshold_path}: {e}")
    
    # Extract best threshold (from best_f1_threshold in metrics)
    try:
        best_threshold = metrics.get("best_f1_threshold", {}).get("threshold", 0.5)
        if not isinstance(best_threshold, (int, float)):
            best_threshold = 0.5
    except Exception:
        best_threshold = 0.5
    
    return model, config, metrics, threshold_report, float(best_threshold)


def validate_input_dataframe(df: pd.DataFrame, expected_columns: Optional[List[str]] = None) -> None:
    """
    Validate input DataFrame for prediction.
    
    Args:
        df: Input DataFrame
        expected_columns: List of expected column names. If None, only checks for 'Class' absence.
        
    Raises:
        ValueError: If validation fails
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    
    # Check for 'Class' column (should not be present in prediction input)
    if "Class" in df.columns:
        raise ValueError("Input DataFrame contains 'Class' column. This should be removed for prediction.")
    
    # Check expected columns if provided
    if expected_columns is not None:
        # Note: We don't raise errors for missing/extra columns here anymore
        # The predict function will handle them with warnings and appropriate actions
        pass


def predict(
    df: pd.DataFrame, 
    model: Any, 
    threshold: float = 0.5,
    validate: bool = True,
    expected_columns: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Make predictions using the loaded model.
    
    Args:
        df: Input DataFrame (should not contain 'Class' column)
        model: Loaded model object
        threshold: Probability threshold for binary classification
        validate: Whether to validate input DataFrame
        expected_columns: List of expected column names for validation
        
    Returns:
        Tuple of (probabilities, labels) where:
        - probabilities: array of shape (n_samples,) with probability of positive class
        - labels: array of shape (n_samples,) with 0/1 predictions based on threshold
        
    Raises:
        ValueError: If validation fails or prediction fails
    """
    if validate:
        validate_input_dataframe(df, expected_columns)
    
    try:
        # Handle schema mismatch if expected_columns is provided
        if expected_columns is not None:
            # 1. Check for missing columns and fill with 0.0
            missing_cols = set(expected_columns) - set(df.columns)
            if missing_cols:
                print(f"Warning: Missing columns detected. Filling with 0.0: {sorted(missing_cols)}")
                for col in missing_cols:
                    df[col] = 0.0
            
            # 2. Check for extra columns and drop them
            extra_cols = set(df.columns) - set(expected_columns)
            if extra_cols:
                print(f"Warning: Extra columns detected. Dropping: {sorted(extra_cols)}")
                df = df.drop(columns=list(extra_cols))
            
            # 3. Reorder columns to match expected order
            df = df[expected_columns]
        
        # If model has feature_names_in_, use that for reordering
        elif hasattr(model, 'feature_names_in_'):
            model_features = model.feature_names_in_.tolist()
            # Check if all model features are in the DataFrame
            missing_features = set(model_features) - set(df.columns)
            if missing_features:
                raise ValueError(f"Missing features required by model: {sorted(missing_features)}")
            
            # Reorder DataFrame columns to match model's feature order
            df = df[model_features]
        
        # Get probability predictions
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(df)[:, 1]  # Positive class probability
        elif hasattr(model, "decision_function"):
            # For models without predict_proba (e.g., linear SVM)
            scores = model.decision_function(df)
            # Normalize to [0, 1] using sigmoid
            proba = 1 / (1 + np.exp(-scores))
        else:
            # Fallback: use predict and treat as probability (0 or 1)
            proba = model.predict(df).astype(float)
    except Exception as e:
        raise ValueError(f"Prediction failed: {e}")
    
    # Apply threshold
    labels = (proba >= threshold).astype(int)
    
    return proba, labels


def get_expected_columns_from_config(config: Dict[str, Any]) -> Optional[List[str]]:
    """
    Extract expected feature columns from config.
    
    Args:
        config: Loaded config dictionary
        
    Returns:
        List of expected column names, or None if not available
    """
    # Try to get feature_columns from config
    feature_columns = config.get("feature_columns")
    
    if feature_columns is None:
        # For backward compatibility with older runs that don't have feature_columns
        return None
    
    if not isinstance(feature_columns, list):
        print(f"Warning: feature_columns in config is not a list: {type(feature_columns)}")
        return None
    
    if not all(isinstance(col, str) for col in feature_columns):
        print(f"Warning: feature_columns contains non-string values")
        return None
    
    return feature_columns


def generate_explainability_artifact(
    model: Any,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    output_dir: Optional[Path] = None,
    feature_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Generate explainability artifact for the model.
    
    Args:
        model: Trained model
        config: Model configuration
        metrics: Model metrics
        output_dir: Directory to save artifact. If None, creates artifacts/phase4/run_YYYYMMDD_HHMMSS/
        feature_names: List of feature names
        
    Returns:
        Explainability artifact dictionary
    """
    try:
        # Import explainability module
        from src.deployment.explainability import generate_explainability_artifact as generate_artifact
        
        # Generate artifact
        artifact = generate_artifact(
            model=model,
            config=config,
            metrics=metrics,
            output_dir=output_dir,
            feature_names=feature_names
        )
        
        return artifact
        
    except ImportError:
        print("Warning: Explainability module not available. Skipping explainability artifact generation.")
        return {}
    except Exception as e:
        print(f"Warning: Failed to generate explainability artifact: {e}")
        return {}


def main():
    """Example usage of the deployment pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Phase 4 deployment pipeline example")
    parser.add_argument("--run-dir", help="Explicit run directory to load")
    parser.add_argument("--base-dir", default="artifacts/phase3", help="Base directory for finding latest run")
    parser.add_argument("--input-csv", help="CSV file with data to predict on")
    parser.add_argument("--threshold", type=float, help="Custom threshold (overrides best threshold)")
    parser.add_argument("--generate-explainability", action="store_true", 
                       help="Generate explainability artifact")
    parser.add_argument("--explainability-output-dir", 
                       help="Directory to save explainability artifact (default: artifacts/phase4/run_YYYYMMDD_HHMMSS/)")
    
    args = parser.parse_args()
    
    try:
        # Resolve run directory
        run_dir = resolve_latest_run_dir(args.base_dir, args.run_dir)
        print(f"Loading model from: {run_dir}")
        
        # Load artifacts
        model, config, metrics, threshold_report, best_threshold = load_phase3_artifacts(run_dir)
        
        # Use custom threshold if provided, otherwise use best threshold
        threshold = args.threshold if args.threshold is not None else best_threshold
        print(f"Using threshold: {threshold} (best F1 threshold: {best_threshold})")
        
        # Generate explainability artifact if requested
        if args.generate_explainability:
            print("\nGenerating explainability artifact...")
            
            # Get expected columns for feature names
            expected_columns = get_expected_columns_from_config(config)
            
            # Determine output directory
            output_dir = None
            if args.explainability_output_dir:
                output_dir = Path(args.explainability_output_dir)
            else:
                # Create default phase4 artifacts directory
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_dir = Path("artifacts") / "phase4" / f"run_{timestamp}"
            
            # Generate artifact
            artifact = generate_explainability_artifact(
                model=model,
                config=config,
                metrics=metrics,
                output_dir=output_dir,
                feature_names=expected_columns
            )
            
            if artifact:
                print(f"Explainability artifact generated successfully")
                if output_dir:
                    print(f"Artifact saved to: {output_dir}")
            else:
                print(f"Explainability artifact generation failed or skipped")
        
        # Load input data if provided
        if args.input_csv:
            df = pd.read_csv(args.input_csv)
            if "Class" in df.columns:
                df = df.drop(columns=["Class"])
            
            # Get expected columns (if available)
            expected_columns = get_expected_columns_from_config(config)
            
            # Make predictions
            proba, labels = predict(df, model, threshold, expected_columns=expected_columns)
            
            # Create output DataFrame
            result_df = df.copy()
            result_df["predicted_probability"] = proba
            result_df["predicted_label"] = labels
            
            # Save results
            output_path = Path(args.input_csv).with_suffix(".predictions.csv")
            result_df.to_csv(output_path, index=False)
            print(f"Predictions saved to: {output_path}")
            print(f"Prediction summary: {labels.sum()} positive out of {len(labels)} samples")
        else:
            print("No input CSV provided. Model loaded successfully.")
            print(f"Model info: {config.get('model_name', 'unknown')}")
            print(f"Run ID: {config.get('run_id', 'unknown')}")
            print(f"Best F1 threshold: {best_threshold}")
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())