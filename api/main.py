"""
ML Governance API
=================

FastAPI-based REST API for ML Governance including:
- Model management (list, get, register)
- Inference endpoints
- Drift monitoring
- Health checks

Author: Randy Tran
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import yaml
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="ML Governance API",
    description="Enterprise ML Model Governance and Management API",
    version="1.0.0",
    author="Randy Tran"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load configuration
CONFIG_PATH = Path(__file__).parent.parent / 'configs' / 'config.yaml'


def load_config() -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(CONFIG_PATH, 'r') as f:
        return yaml.safe_load(f)


config = load_config()


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    """Request model for predictions."""
    data: List[Dict[str, Any]] = Field(..., description="List of records to predict")
    return_proba: bool = Field(default=False, description="Return probabilities")


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    model_id: str
    predictions: List[Any]
    probabilities: Optional[List[List[float]]] = None
    n_samples: int
    inference_time_seconds: float
    inference_timestamp: str


class ModelInfo(BaseModel):
    """Model information response."""
    model_id: str
    algorithm: str
    status: str
    owner: str
    training_date: str
    metrics: Dict[str, float]
    n_features: int


class ModelRegisterRequest(BaseModel):
    """Request model for registering a model."""
    model_id: str
    algorithm: str
    features: List[str]
    metrics: Dict[str, float]
    hyperparameters: Optional[Dict[str, Any]] = None
    owner: str = "Unknown"


class DriftCheckRequest(BaseModel):
    """Request model for drift check."""
    reference_data: List[Dict[str, Any]]
    current_data: List[Dict[str, Any]]
    features: Optional[List[str]] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    version: str
    components: Dict[str, str]


# Dependency to get model loader
def get_model_loader():
    """Get ModelLoader instance."""
    from models.loader import ModelLoader
    return ModelLoader(config)


def get_model_registry():
    """Get ModelRegistry instance."""
    from models.registry import ModelRegistry
    return ModelRegistry(config)


def get_drift_detector():
    """Get DriftDetector instance."""
    from monitoring.drift import DriftDetector
    return DriftDetector(config)


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "ML Governance API",
        "version": "1.0.0",
        "description": "Enterprise ML Model Governance and Management API",
        "author": "Randy Tran",
        "endpoints": {
            "models": "/models",
            "predict": "/predict/{model_id}",
            "health": "/health",
            "drift": "/drift/check"
        }
    }


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    components = {
        "api": "healthy",
        "config": "healthy" if config else "unhealthy"
    }
    
    # Check if model registry is accessible
    try:
        registry = get_model_registry()
        registry.get_registry_summary()
        components["registry"] = "healthy"
    except Exception as e:
        components["registry"] = f"unhealthy: {str(e)}"
    
    # Check if artifacts directory exists
    artifacts_path = Path(config['training'].get('model_artifacts_path', 'models/artifacts/'))
    components["artifacts"] = "healthy" if artifacts_path.exists() else "missing"
    
    overall_status = "healthy" if all(v == "healthy" for v in components.values()) else "degraded"
    
    return HealthResponse(
        status=overall_status,
        timestamp=datetime.now().isoformat(),
        version="1.0.0",
        components=components
    )


# Model Management Endpoints
@app.get("/models")
async def list_models(
    status: Optional[str] = None,
    registry: ModelRegistry = Depends(get_model_registry)
):
    """List all registered models."""
    models = registry.list_models(status=status)
    return {
        "count": len(models),
        "models": models
    }


@app.get("/models/{model_id}")
async def get_model(
    model_id: str,
    loader: ModelLoader = Depends(get_model_loader)
):
    """Get model information."""
    info = loader.get_model_info(model_id)
    
    if 'error' in info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=info['error']
        )
    
    return info


@app.get("/models/{model_id}/health")
async def model_health_check(
    model_id: str,
    loader: ModelLoader = Depends(get_model_loader)
):
    """Perform health check on a specific model."""
    health = loader.health_check(model_id)
    return health


@app.post("/models/register")
async def register_model(
    request: ModelRegisterRequest,
    registry: ModelRegistry = Depends(get_model_registry)
):
    """Register a new model."""
    try:
        entry = registry.register_model(
            model_id=request.model_id,
            algorithm=request.algorithm,
            features=request.features,
            metrics=request.metrics,
            hyperparameters=request.hyperparameters,
            owner=request.owner
        )
        return {"status": "success", "model": entry}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@app.post("/models/{model_id}/approve")
async def approve_model(
    model_id: str,
    approver: str,
    registry: ModelRegistry = Depends(get_model_registry)
):
    """Approve a model."""
    success = registry.approve_model(model_id, approver)
    
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model {model_id} not found"
        )
    
    return {"status": "approved", "model_id": model_id, "approver": approver}


@app.post("/models/{model_id}/transition")
async def transition_model_status(
    model_id: str,
    new_status: str,
    actor: str = "api_user",
    registry: ModelRegistry = Depends(get_model_registry)
):
    """Transition model to a new status."""
    valid_statuses = ['development', 'staging', 'validated', 'production', 'deprecated']
    
    if new_status not in valid_statuses:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid status. Must be one of: {valid_statuses}"
        )
    
    success = registry.transition_status(model_id, new_status, actor)
    
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model {model_id} not found"
        )
    
    return {"status": "success", "model_id": model_id, "new_status": new_status}


# Prediction Endpoints
@app.post("/predict/{model_id}", response_model=PredictionResponse)
async def predict(
    model_id: str,
    request: PredictionRequest,
    loader: ModelLoader = Depends(get_model_loader)
):
    """Run predictions with a specific model."""
    try:
        result = loader.predict(
            model_id=model_id,
            data=request.data,
            return_proba=request.return_proba,
            validate_input=True
        )
        
        return PredictionResponse(
            model_id=result['model_id'],
            predictions=result['predictions'],
            probabilities=result.get('probabilities'),
            n_samples=result['n_samples'],
            inference_time_seconds=result['inference_time_seconds'],
            inference_timestamp=result['inference_timestamp']
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@app.post("/predict/production", response_model=PredictionResponse)
async def predict_production(
    request: PredictionRequest,
    loader: ModelLoader = Depends(get_model_loader)
):
    """Run predictions with the current production model."""
    try:
        result = loader.predict(
            model_id=None,  # Will use production model
            data=request.data,
            return_proba=request.return_proba,
            validate_input=True
        )
        
        return PredictionResponse(
            model_id=result['model_id'],
            predictions=result['predictions'],
            probabilities=result.get('probabilities'),
            n_samples=result['n_samples'],
            inference_time_seconds=result['inference_time_seconds'],
            inference_timestamp=result['inference_timestamp']
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


# Drift Detection Endpoints
@app.post("/drift/check")
async def check_drift(
    request: DriftCheckRequest,
    detector: DriftDetector = Depends(get_drift_detector)
):
    """Check for data drift between reference and current data."""
    try:
        reference_df = pd.DataFrame(request.reference_data)
        current_df = pd.DataFrame(request.current_data)
        
        results = detector.detect_drift(
            reference=reference_df,
            current=current_df,
            features=request.features
        )
        
        return results
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@app.get("/drift/report")
async def get_drift_report():
    """Get the latest drift report."""
    report_path = Path(config.get('monitoring', {}).get(
        'monitoring_report_path', 
        'metadata/monitoring_report.json'
    ))
    
    if not report_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No drift report found"
        )
    
    import json
    with open(report_path, 'r') as f:
        report = json.load(f)
    
    return report


# Registry Summary Endpoint
@app.get("/registry/summary")
async def get_registry_summary(
    registry: ModelRegistry = Depends(get_model_registry)
):
    """Get model registry summary."""
    return registry.get_registry_summary()


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error", "error": str(exc)}
    )


# Run with uvicorn if executed directly
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)