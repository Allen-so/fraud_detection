"""
Pydantic models for FastAPI request/response validation.
"""
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request schema for /predict endpoint."""
    rows: List[Dict[str, Any]] = Field(
        ...,
        description="List of data rows as dictionaries. Each row should contain feature values.",
        example=[
            {"Time": 0.0, "V1": -1.359807, "V2": -0.072781, "V3": 2.536347, "V4": 1.378155, 
             "V5": -0.338321, "V6": 0.462388, "V7": 0.239599, "V8": 0.098698, "V9": 0.363787,
             "V10": 0.090794, "V11": -0.551600, "V12": -0.617801, "V13": -0.991390, "V14": -0.311169,
             "V15": 1.468177, "V16": -0.470401, "V17": 0.207971, "V18": 0.025791, "V19": 0.403993,
             "V20": 0.251412, "V21": -0.018307, "V22": 0.277838, "V23": -0.110474, "V24": 0.066928,
             "V25": 0.128539, "V26": -0.189115, "V27": 0.133558, "V28": -0.021053, "Amount": 149.62},
            {"Time": 0.0, "V1": 1.191857, "V2": 0.266151, "V3": 0.166480, "V4": 0.448154,
             "V5": 0.060018, "V6": -0.082361, "V7": -0.078803, "V8": 0.085102, "V9": -0.255425,
             "V10": -0.166974, "V11": 1.612727, "V12": 1.065235, "V13": 0.489095, "V14": -0.143772,
             "V15": 0.635558, "V16": 0.463917, "V17": -0.114805, "V18": -0.183361, "V19": -0.145783,
             "V20": -0.069083, "V21": -0.225775, "V22": -0.638672, "V23": 0.101288, "V24": -0.339846,
             "V25": 0.167170, "V26": 0.125895, "V27": -0.008983, "V28": 0.014724, "Amount": 2.69}
        ]
    )


class PredictionResult(BaseModel):
    """Single prediction result."""
    probability: float = Field(..., description="Probability of fraud (positive class)", ge=0.0, le=1.0)
    label: int = Field(..., description="Predicted label (0=legitimate, 1=fraud)", ge=0, le=1)


class PredictionResponse(BaseModel):
    """Response schema for /predict endpoint."""
    predictions: List[PredictionResult] = Field(..., description="List of prediction results")
    model_info: Dict[str, Any] = Field(..., description="Information about the model used")
    threshold: float = Field(..., description="Threshold used for binary classification", ge=0.0, le=1.0)


class ModelInfoResponse(BaseModel):
    """Response schema for /model_info endpoint."""
    run_id: str = Field(..., description="Run ID of the loaded model")
    model_name: str = Field(..., description="Name of the model (e.g., 'rf', 'xgb')")
    threshold: float = Field(..., description="Current prediction threshold", ge=0.0, le=1.0)
    config: Dict[str, Any] = Field(..., description="Model configuration")
    metrics_summary: Dict[str, Any] = Field(..., description="Key metrics summary")


class HealthResponse(BaseModel):
    """Response schema for /health endpoint."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether a model is loaded")
    timestamp: str = Field(..., description="Current timestamp in ISO format")


class FeatureImportanceItem(BaseModel):
    """Single feature importance item."""
    feature: str = Field(..., description="Feature name")
    importance: float = Field(..., description="Normalized importance (0-1)")
    importance_raw: Optional[float] = Field(None, description="Raw importance value")


class FeatureImportanceResponse(BaseModel):
    """Response schema for /explain/feature_importance endpoint."""
    available: bool = Field(..., description="Whether feature importance is available")
    importance_type: Optional[str] = Field(None, description="Type of importance (feature_importance, coefficient_absolute, etc.)")
    total_features: Optional[int] = Field(None, description="Total number of features")
    top_features: Optional[List[FeatureImportanceItem]] = Field(None, description="Top N important features")
    cumulative_importance: Optional[float] = Field(None, description="Cumulative importance of top features")
    model_type: Optional[str] = Field(None, description="Type of model")
    message: Optional[str] = Field(None, description="Message if feature importance is not available")


class ExplainabilityArtifactResponse(BaseModel):
    """Response schema for explainability artifact information."""
    generated_at: str = Field(..., description="When the artifact was generated")
    run_id: str = Field(..., description="Run ID of the model (backward compatibility)")
    phase4_run_id: Optional[str] = Field(None, description="Phase 4 run ID")
    source_phase3_run_id: Optional[str] = Field(None, description="Source Phase 3 run ID")
    model_name: str = Field(..., description="Name of the model")
    model_type: str = Field(..., description="Type of model")
    artifact_path: Optional[str] = Field(None, description="Path to the artifact file")
    available: bool = Field(..., description="Whether artifact is available")
