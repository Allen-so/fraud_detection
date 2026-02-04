"""
Model loader for deployment - loads the latest model at startup.
"""
import os
from typing import Optional, Tuple, Any, Dict
from pathlib import Path

from src.pipelines.phase4_deploy_pipeline import (
    resolve_latest_run_dir,
    load_phase3_artifacts,
    get_expected_columns_from_config,
)
from src.deployment.explainability import (
    extract_feature_importance,
    generate_explainability_artifact,
    load_explainability_artifact,
    get_feature_importance_summary,
)


class ModelLoader:
    """
    Singleton-like model loader that loads and caches the model.
    
    Usage:
        loader = ModelLoader.get_instance()
        model, config, threshold = loader.get_model()
    """
    
    _instance = None
    _model = None
    _config = None
    _metrics = None
    _threshold_report = None
    _threshold = 0.5
    _run_dir = None
    _expected_columns = None
    _explainability_artifact = None
    _explainability_artifact_path = None
    
    def __init__(self, run_dir: Optional[str] = None, generate_explainability: bool = True):
        """
        Initialize the model loader.
        
        Args:
            run_dir: Explicit run directory to load. If None, uses latest run.
            generate_explainability: Whether to generate explainability artifact on load
        """
        if ModelLoader._instance is not None:
            return
        
        self._run_dir = run_dir
        self._generate_explainability = generate_explainability
        self._load_model()
        ModelLoader._instance = self
    
    @classmethod
    def get_instance(cls, run_dir: Optional[str] = None, generate_explainability: bool = True) -> "ModelLoader":
        """
        Get or create the singleton instance.
        
        Args:
            run_dir: Explicit run directory (only used on first call)
            generate_explainability: Whether to generate explainability artifact on load
            
        Returns:
            ModelLoader instance
        """
        if cls._instance is None:
            cls._instance = ModelLoader(run_dir, generate_explainability)
        return cls._instance
    
    def _load_model(self) -> None:
        """Load the model and artifacts."""
        try:
            # Resolve run directory
            resolved_run_dir = resolve_latest_run_dir(run_dir=self._run_dir)
            self._run_dir = str(resolved_run_dir)
            
            # Load artifacts
            (self._model, self._config, self._metrics, 
             self._threshold_report, self._threshold) = load_phase3_artifacts(resolved_run_dir)
            
            # Get expected columns
            self._expected_columns = get_expected_columns_from_config(self._config)
            
            # Generate explainability artifact if requested
            if self._generate_explainability:
                self._generate_explainability_artifact()
            
            print(f"Model loaded successfully from: {resolved_run_dir}")
            print(f"Model: {self._config.get('model_name', 'unknown')}")
            print(f"Run ID: {self._config.get('run_id', 'unknown')}")
            print(f"Threshold: {self._threshold}")
            
        except Exception as e:
            print(f"Failed to load model: {e}")
            raise
    
    def _generate_explainability_artifact(self) -> None:
        """Generate and save explainability artifact."""
        try:
            # Create phase4 artifacts directory
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            phase4_dir = Path("artifacts") / "phase4" / f"run_{timestamp}"
            phase4_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate artifact
            artifact = generate_explainability_artifact(
                model=self._model,
                config=self._config,
                metrics=self._metrics,
                output_dir=phase4_dir,
                feature_names=self._expected_columns
            )
            
            self._explainability_artifact = artifact
            self._explainability_artifact_path = phase4_dir / "explainability.json"
            
            print(f"Explainability artifact generated: {self._explainability_artifact_path}")
            
        except Exception as e:
            print(f"Warning: Failed to generate explainability artifact: {e}")
            # Don't raise - explainability is optional
    
    def get_model(self) -> Tuple[Any, Dict[str, Any], float]:
        """
        Get the loaded model, config, and threshold.
        
        Returns:
            Tuple of (model, config, threshold)
            
        Raises:
            RuntimeError: If model is not loaded
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        return self._model, self._config, self._threshold
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get the loaded metrics.
        
        Returns:
            Metrics dictionary
            
        Raises:
            RuntimeError: If model is not loaded
        """
        if self._metrics is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        return self._metrics
    
    def get_threshold_report(self) -> Dict[str, Any]:
        """
        Get the loaded threshold report.
        
        Returns:
            Threshold report dictionary
            
        Raises:
            RuntimeError: If model is not loaded
        """
        if self._threshold_report is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        return self._threshold_report
    
    def get_expected_columns(self) -> Optional[list]:
        """
        Get expected feature columns.
        
        Returns:
            List of expected column names, or None if not available
        """
        return self._expected_columns
    
    def get_run_dir(self) -> str:
        """
        Get the run directory path.
        
        Returns:
            Run directory path
            
        Raises:
            RuntimeError: If model is not loaded
        """
        if self._run_dir is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        return self._run_dir
    
    def get_explainability_artifact(self) -> Optional[Dict[str, Any]]:
        """
        Get the explainability artifact.
        
        Returns:
            Explainability artifact dictionary, or None if not available
        """
        return self._explainability_artifact
    
    def get_explainability_artifact_path(self) -> Optional[Path]:
        """
        Get the path to the explainability artifact.
        
        Returns:
            Path to explainability.json, or None if not available
        """
        return self._explainability_artifact_path
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, Any]:
        """
        Get feature importance information.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Feature importance information
        """
        if self._explainability_artifact is not None:
            # Use cached artifact
            return get_feature_importance_summary(self._explainability_artifact, top_n)
        
        # Extract on the fly
        try:
            importance_info = extract_feature_importance(self._model, self._expected_columns)
            
            if not importance_info.get("available", False):
                return {
                    "available": False,
                    "message": importance_info.get("message", "Feature importance not available")
                }
            
            top_features = importance_info.get("top_features", [])
            top_n = min(top_n, len(top_features))
            
            return {
                "available": True,
                "importance_type": importance_info.get("importance_type"),
                "total_features": importance_info.get("total_features"),
                "top_features": top_features[:top_n],
                "cumulative_importance": importance_info.get("cumulative_importance"),
                "model_type": type(self._model).__name__
            }
            
        except Exception as e:
            return {
                "available": False,
                "message": f"Failed to extract feature importance: {e}"
            }
    
    def reload(self, run_dir: Optional[str] = None, generate_explainability: Optional[bool] = None) -> None:
        """
        Reload the model (useful for hot reloading).
        
        Args:
            run_dir: New run directory to load. If None, reloads from current run_dir.
            generate_explainability: Whether to generate explainability artifact. If None, uses current setting.
        """
        if run_dir is not None:
            self._run_dir = run_dir
        
        if generate_explainability is not None:
            self._generate_explainability = generate_explainability
        
        # Clear cached values
        self._model = None
        self._config = None
        self._metrics = None
        self._threshold_report = None
        self._threshold = 0.5
        self._expected_columns = None
        self._explainability_artifact = None
        self._explainability_artifact_path = None
        
        # Reload
        self._load_model()


def get_model_loader(run_dir: Optional[str] = None, generate_explainability: bool = True) -> ModelLoader:
    """
    Convenience function to get the model loader instance.
    
    Args:
        run_dir: Explicit run directory (only used on first call)
        generate_explainability: Whether to generate explainability artifact on load
        
    Returns:
        ModelLoader instance
    """
    return ModelLoader.get_instance(run_dir, generate_explainability)