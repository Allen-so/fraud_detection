from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(
        ...,
        description="List of feature dictionaries (each dict is one transaction).",
        example={"rows": [{"amount": 120.5, "hour": 14, "country_risk": 0.2}]},
    )


class PredictionResult(BaseModel):
    probability: float = Field(..., ge=0.0, le=1.0, description="Fraud probability.")
    prediction: int = Field(..., description="0 = legit, 1 = fraud (threshold applied).")


class PredictionResponse(BaseModel):
    probabilities: List[float]
    predictions: List[int]
    threshold: float
    run_info: Dict[str, Any]
    timestamp: datetime


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    run_info: Dict[str, Any]
    config: Dict[str, Any]
    model_type: str
    feature_count: Optional[int]


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float
    normalized_importance: Optional[float] = None


class FeatureImportanceResponse(BaseModel):
    available: bool
    method: Optional[str]
    top_features: List[FeatureImportanceItem]
    message: str


class ExplainabilityArtifactResponse(BaseModel):
    available: bool
    artifact_path: Optional[str]
    feature_importance: List[FeatureImportanceItem]
    summary: Dict[str, Any]
