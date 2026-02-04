"""
FastAPI app for fraud detection model deployment.
"""
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.deployment.schemas import (
    PredictionRequest,
    PredictionResponse,
    PredictionResult,
    ModelInfoResponse,
    HealthResponse,
    FeatureImportanceResponse,
    FeatureImportanceItem,
    ExplainabilityArtifactResponse,
)
from src.deployment.model_loader import get_model_loader
from src.pipelines.phase4_deploy_pipeline import predict


# Create FastAPI app
app = FastAPI(
    title="Fraud Detection API",
    description="API for fraud detection model predictions and explainability",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model loader instance
_model_loader = None


def get_model_loader_instance():
    """Get or initialize the model loader."""
    global _model_loader
    if _model_loader is None:
        try:
            _model_loader = get_model_loader()
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load model: {str(e)}"
            )
    return _model_loader


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    try:
        get_model_loader_instance()
        print("Model loaded successfully on startup")
    except Exception as e:
        print(f"Warning: Failed to load model on startup: {e}")
        print("Model will be loaded lazily on first request")


@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirects to docs."""
    return {"message": "Fraud Detection API - Visit /docs for API documentation"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status of the service
    """
    try:
        loader = get_model_loader_instance()
        model_loaded = loader._model is not None
    except Exception:
        model_loaded = False
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        timestamp=datetime.now().isoformat()
    )


@app.get("/model_info", response_model=ModelInfoResponse)
async def get_model_info():
    """
    Get information about the loaded model.
    
    Returns:
        Model information including run ID, model name, and threshold
    """
    try:
        loader = get_model_loader_instance()
        model, config, threshold = loader.get_model()
        metrics = loader.get_metrics()
        
        # Extract key metrics for summary
        metrics_summary = {
            "best_f1_threshold": metrics.get("best_f1_threshold", {}).get("threshold", 0.5),
            "roc_auc": metrics.get("roc_auc", 0.0),
            "pr_auc": metrics.get("pr_auc", 0.0),
        }
        
        return ModelInfoResponse(
            run_id=config.get("run_id", "unknown"),
            model_name=config.get("model_name", "unknown"),
            threshold=threshold,
            config=config,
            metrics_summary=metrics_summary,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get model info: {str(e)}"
        )


@app.get("/explain/feature_importance", response_model=FeatureImportanceResponse)
async def get_feature_importance(top_n: int = 20):
    """
    Get feature importance information for the loaded model.
    
    Args:
        top_n: Number of top features to return (default: 20)
        
    Returns:
        Feature importance information
    """
    try:
        loader = get_model_loader_instance()
        importance_info = loader.get_feature_importance(top_n=top_n)
        
        # Convert to response format
        if not importance_info.get("available", False):
            return FeatureImportanceResponse(
                available=False,
                message=importance_info.get("message", "Feature importance not available")
            )
        
        # Convert top features to FeatureImportanceItem objects
        top_features = []
        for item in importance_info.get("top_features", []):
            top_features.append(
                FeatureImportanceItem(
                    feature=item.get("feature", ""),
                    importance=item.get("importance", 0.0),
                    importance_raw=item.get("importance_raw")
                )
            )
        
        return FeatureImportanceResponse(
            available=True,
            importance_type=importance_info.get("importance_type"),
            total_features=importance_info.get("total_features"),
            top_features=top_features,
            cumulative_importance=importance_info.get("cumulative_importance"),
            model_type=importance_info.get("model_type"),
            message=None
        )
        
    except Exception as e:
        return FeatureImportanceResponse(
            available=False,
            message=f"Failed to get feature importance: {str(e)}"
        )


@app.get("/explain/artifact", response_model=ExplainabilityArtifactResponse)
async def get_explainability_artifact():
    """
    Get information about the explainability artifact.
    
    Returns:
        Explainability artifact information
    """
    try:
        loader = get_model_loader_instance()
        artifact = loader.get_explainability_artifact()
        artifact_path = loader.get_explainability_artifact_path()
        
        if artifact is None:
            return ExplainabilityArtifactResponse(
                generated_at=datetime.now().isoformat(),
                run_id="unknown",
                phase4_run_id=None,
                source_phase3_run_id=None,
                model_name="unknown",
                model_type="unknown",
                artifact_path=None,
                available=False
            )
        
        # For backward compatibility, use run_id as the main ID
        # but also include phase4_run_id and source_phase3_run_id if available
        run_id = artifact.get("run_id", "unknown")
        phase4_run_id = artifact.get("phase4_run_id")
        source_phase3_run_id = artifact.get("source_phase3_run_id")
        
        # If phase4_run_id is not available but run_id is, use run_id as phase4_run_id
        if phase4_run_id is None and run_id != "unknown":
            phase4_run_id = run_id
        
        return ExplainabilityArtifactResponse(
            generated_at=artifact.get("generated_at", datetime.now().isoformat()),
            run_id=run_id,
            phase4_run_id=phase4_run_id,
            source_phase3_run_id=source_phase3_run_id,
            model_name=artifact.get("model_name", "unknown"),
            model_type=artifact.get("model_type", "unknown"),
            artifact_path=str(artifact_path) if artifact_path else None,
            available=True
        )
        
    except Exception as e:
        return ExplainabilityArtifactResponse(
            generated_at=datetime.now().isoformat(),
            run_id="unknown",
            phase4_run_id=None,
            source_phase3_run_id=None,
            model_name="unknown",
            model_type="unknown",
            artifact_path=None,
            available=False
        )


@app.post("/predict", response_model=PredictionResponse)
async def make_prediction(request: PredictionRequest):
    """
    Make predictions on input data.
    
    Args:
        request: Prediction request containing rows of data
        
    Returns:
        Predictions with probabilities and labels
    """
    try:
        # Get model loader and model
        loader = get_model_loader_instance()
        model, config, threshold = loader.get_model()
        expected_columns = loader.get_expected_columns()
        
        # Convert request rows to DataFrame
        if not request.rows:
            raise HTTPException(
                status_code=400,
                detail="No rows provided in request"
            )
        
        df = pd.DataFrame(request.rows)
        
        # Make predictions
        proba, labels = predict(
            df=df,
            model=model,
            threshold=threshold,
            validate=True,
            expected_columns=expected_columns,
        )
        
        # Create prediction results
        predictions = []
        for p, l in zip(proba, labels):
            predictions.append(
                PredictionResult(
                    probability=float(p),
                    label=int(l)
                )
            )
        
        # Prepare model info for response
        model_info = {
            "run_id": config.get("run_id", "unknown"),
            "model_name": config.get("model_name", "unknown"),
            "data_mode": config.get("data_mode", "unknown"),
            "timestamp": config.get("timestamp", "unknown"),
        }
        
        return PredictionResponse(
            predictions=predictions,
            model_info=model_info,
            threshold=threshold,
        )
        
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid input data: {str(e)}"
        )
    except Exception as e:
        # Check if it's actually an HTTPException
        if isinstance(e, HTTPException):
            # Re-raise HTTP exceptions (like the 400 for empty rows)
            raise
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict_batch")
async def predict_batch(request: PredictionRequest):
    """
    Alternative batch prediction endpoint (legacy compatibility).
    
    This is an alias for /predict with a simpler response format.
    """
    response = await make_prediction(request)
    
    # Convert to simpler format
    return {
        "predictions": [
            {
                "probability": p.probability,
                "label": p.label
            }
            for p in response.predictions
        ],
        "count": len(response.predictions),
        "fraud_count": sum(p.label for p in response.predictions),
        "threshold": response.threshold,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)