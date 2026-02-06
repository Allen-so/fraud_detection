from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.deployment.model_loader import get_model_loader
from src.deployment.schemas import (
    ExplainabilityArtifactResponse,
    FeatureImportanceResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

app = FastAPI(
    title="Fraud Detection API",
    version="1.0.0",
    description="Local demo API for the latest trained fraud detection model.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _expected_columns_from_config(config: Dict[str, Any]) -> Optional[List[str]]:
    for key in ("expected_columns", "feature_columns", "features", "selected_features"):
        cols = config.get(key)
        if isinstance(cols, list) and all(isinstance(x, str) for x in cols):
            return cols
    return None


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "message": "Fraud Detection API is running.",
        "endpoints": ["/health", "/model_info", "/predict", "/feature_importance", "/explainability"],
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    loader = get_model_loader()
    return HealthResponse(status="ok", timestamp=datetime.utcnow(), model_loaded=loader.model is not None)


@app.get("/model_info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    loader = get_model_loader()
    model, config = loader.get_model()

    model_type = type(model).__name__
    cols = _expected_columns_from_config(config)
    feature_count = len(cols) if cols else None

    return ModelInfoResponse(
        run_info=loader.get_run_info(),
        config=config,
        model_type=model_type,
        feature_count=feature_count,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest) -> PredictionResponse:
    loader = get_model_loader()
    model, config = loader.get_model()

    df = pd.DataFrame(req.rows)

    expected_cols = _expected_columns_from_config(config)
    if expected_cols:
        for c in expected_cols:
            if c not in df.columns:
                df[c] = 0.0
        extra = [c for c in df.columns if c not in expected_cols]
        if extra:
            df = df.drop(columns=extra)
        df = df[expected_cols]

    try:
        from src.pipelines.phase4_deploy_pipeline import predict as phase4_predict

        probabilities, labels = phase4_predict(df=df, model=model, threshold=loader.threshold, expected_columns=expected_cols)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}") from e

    return PredictionResponse(
        probabilities=[float(x) for x in probabilities],
        predictions=[int(x) for x in labels],
        threshold=float(loader.threshold),
        run_info=loader.get_run_info(),
        timestamp=datetime.utcnow(),
    )


@app.get("/feature_importance", response_model=FeatureImportanceResponse)
def feature_importance(top_n: int = Query(20, ge=1, le=100)) -> FeatureImportanceResponse:
    loader = get_model_loader()
    loader.get_model()

    available, method, items, message = loader.get_feature_importance(top_n=top_n)
    return FeatureImportanceResponse(
        available=bool(available),
        method=method,
        top_features=items,
        message=message,
    )


@app.get("/explainability", response_model=ExplainabilityArtifactResponse)
def explainability(top_n: int = Query(20, ge=1, le=100)) -> ExplainabilityArtifactResponse:
    loader = get_model_loader()
    loader.get_model()

    ok, data, msg = loader.get_explainability_artifact()
    artifact_path = loader.get_explainability_artifact_path()

    feature_importance: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"message": msg}

    if ok and data:
        summary.update(
            {
                "method": data.get("method"),
                "total_features_in_artifact": len(data.get("feature_importance", []) or []),
            }
        )
        feature_importance = loader.get_feature_importance(top_n=top_n)[2]

    return ExplainabilityArtifactResponse(
        available=bool(ok),
        artifact_path=artifact_path,
        feature_importance=feature_importance,
        summary=summary,
    )
