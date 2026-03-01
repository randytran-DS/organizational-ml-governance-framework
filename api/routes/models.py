"""
Model Registry API Routes
=========================

REST API endpoints for model registry operations.

Author: Randy Tran
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import List, Optional
from datetime import datetime

from database.session import get_session
from database.repositories import ModelRepository, AuditRepository
from database.models import ModelStatus
from pydantic import BaseModel, Field


router = APIRouter(prefix="/models", tags=["Models"])
security = HTTPBearer()


# Pydantic models for request/response
class ModelCreate(BaseModel):
    """Model registration request."""
    model_id: str = Field(..., description="Unique model identifier")
    algorithm: str = Field(..., description="Algorithm type")
    features: List[str] = Field(..., description="List of features")
    metrics: dict = Field(..., description="Model metrics")
    owner: str = Field(..., description="Model owner")
    hyperparameters: Optional[dict] = None
    description: Optional[str] = None
    version: Optional[str] = None
    training_data_hash: Optional[str] = None
    training_duration_seconds: Optional[float] = None
    artifact_path: Optional[str] = None
    scaler_path: Optional[str] = None
    tags: Optional[List[str]] = None
    feature_importance: Optional[dict] = None


class ModelUpdate(BaseModel):
    """Model update request."""
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    artifact_path: Optional[str] = None
    scaler_path: Optional[str] = None


class StatusTransition(BaseModel):
    """Status transition request."""
    status: str = Field(..., description="Target status")
    reason: Optional[str] = Field(None, description="Reason for transition")


class ModelResponse(BaseModel):
    """Model response."""
    id: int
    model_id: str
    algorithm: str
    version: Optional[str]
    description: Optional[str]
    owner: str
    status: str
    is_production: bool
    features: List[str]
    metrics: dict
    hyperparameters: Optional[dict]
    feature_importance: Optional[dict]
    training_date: str
    approver: Optional[str]
    approval_date: Optional[str]
    tags: List[str]
    created_at: str
    updated_at: str


class ModelSummary(BaseModel):
    """Model registry summary."""
    total_models: int
    production_models: int
    status_counts: dict
    algorithms: List[str]
    owners: List[str]


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Extract user from token (simplified)."""
    # In production, validate JWT and extract user info
    return "user_from_token"


@router.post("", response_model=ModelResponse, status_code=status.HTTP_201_CREATED)
def register_model(
    model_data: ModelCreate,
    user: str = Depends(get_current_user),
    session = Depends(get_session)
):
    """
    Register a new model in the registry.
    
    Creates a new model record with development status.
    """
    model_repo = ModelRepository(session)
    audit_repo = AuditRepository(session)
    
    try:
        model = model_repo.register_model(
            model_id=model_data.model_id,
            algorithm=model_data.algorithm,
            features=model_data.features,
            metrics=model_data.metrics,
            owner=model_data.owner,
            hyperparameters=model_data.hyperparameters,
            description=model_data.description,
            version=model_data.version,
            training_data_hash=model_data.training_data_hash,
            training_duration_seconds=model_data.training_duration_seconds,
            artifact_path=model_data.artifact_path,
            scaler_path=model_data.scaler_path,
            tags=model_data.tags,
            feature_importance=model_data.feature_importance
        )
        
        # Audit log
        audit_repo.log_action(
            action='model_register',
            resource_type='model',
            resource_id=model_data.model_id,
            actor=user,
            details={'algorithm': model_data.algorithm, 'owner': model_data.owner}
        )
        
        session.commit()
        return ModelResponse(**model.to_dict())
        
    except ValueError as e:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get("", response_model=List[ModelResponse])
def list_models(
    status: Optional[str] = Query(None, description="Filter by status"),
    owner: Optional[str] = Query(None, description="Filter by owner"),
    algorithm: Optional[str] = Query(None, description="Filter by algorithm"),
    query: Optional[str] = Query(None, description="Search query"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    session = Depends(get_session)
):
    """
    List models with optional filtering.
    
    Supports filtering by status, owner, algorithm, and text search.
    """
    model_repo = ModelRepository(session)
    
    if status:
        try:
            status_enum = ModelStatus(status.lower())
            models = model_repo.get_by_status(status_enum)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status. Valid values: {[s.value for s in ModelStatus]}"
            )
    elif owner:
        models = model_repo.get_by_owner(owner)
    else:
        models = model_repo.search(
            query=query,
            algorithm=algorithm,
            owner=owner,
            status=status_enum if 'status_enum' in dir() else None,
            skip=skip,
            limit=limit
        )
    
    return [ModelResponse(**m.to_dict()) for m in models]


@router.get("/summary", response_model=ModelSummary)
def get_summary(session = Depends(get_session)):
    """
    Get model registry summary statistics.
    
    Returns counts by status, production models, and unique values.
    """
    model_repo = ModelRepository(session)
    summary = model_repo.get_summary()
    return ModelSummary(**summary)


@router.get("/production", response_model=List[ModelResponse])
def list_production_models(session = Depends(get_session)):
    """
    List all production models.
    
    Returns models currently deployed in production.
    """
    model_repo = ModelRepository(session)
    models = model_repo.get_production_models()
    return [ModelResponse(**m.to_dict()) for m in models]


@router.get("/{model_id}", response_model=ModelResponse)
def get_model(
    model_id: str,
    session = Depends(get_session)
):
    """
    Get a specific model by ID.
    
    Returns full model details including metrics and metadata.
    """
    model_repo = ModelRepository(session)
    model = model_repo.get_by_model_id(model_id)
    
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found"
        )
    
    return ModelResponse(**model.to_dict())


@router.patch("/{model_id}", response_model=ModelResponse)
def update_model(
    model_id: str,
    update_data: ModelUpdate,
    user: str = Depends(get_current_user),
    session = Depends(get_session)
):
    """
    Update model metadata.
    
    Updates description, tags, and artifact paths.
    """
    model_repo = ModelRepository(session)
    audit_repo = AuditRepository(session)
    
    model = model_repo.get_by_model_id(model_id)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found"
        )
    
    # Update fields
    if update_data.description is not None:
        model.description = update_data.description
    if update_data.tags is not None:
        model.tags = update_data.tags
    if update_data.artifact_path is not None:
        model.artifact_path = update_data.artifact_path
    if update_data.scaler_path is not None:
        model.scaler_path = update_data.scaler_path
    
    model.updated_at = datetime.utcnow()
    
    audit_repo.log_action(
        action='model_update',
        resource_type='model',
        resource_id=model_id,
        actor=user,
        details={'updated_fields': list(update_data.dict(exclude_unset=True).keys())}
    )
    
    session.commit()
    return ModelResponse(**model.to_dict())


@router.post("/{model_id}/status", response_model=ModelResponse)
def transition_status(
    model_id: str,
    transition: StatusTransition,
    user: str = Depends(get_current_user),
    session = Depends(get_session)
):
    """
    Transition model to a new status.
    
    Valid transitions depend on current status and user permissions.
    Production transitions require approval workflow.
    """
    model_repo = ModelRepository(session)
    audit_repo = AuditRepository(session)
    
    try:
        new_status = ModelStatus(transition.status.lower())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid status. Valid values: {[s.value for s in ModelStatus]}"
        )
    
    model = model_repo.get_by_model_id(model_id)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found"
        )
    
    # Check if production transition requires approval
    if new_status == ModelStatus.PRODUCTION and model.status != ModelStatus.PRODUCTION:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Production deployment requires approval. Use /approvals endpoint."
        )
    
    try:
        updated = model_repo.transition_status(
            model_id=model_id,
            new_status=new_status,
            actor=user,
            reason=transition.reason
        )
        
        audit_repo.log_action(
            action='model_status_change',
            resource_type='model',
            resource_id=model_id,
            actor=user,
            details={
                'from_status': model.status.value,
                'to_status': new_status.value,
                'reason': transition.reason
            }
        )
        
        session.commit()
        return ModelResponse(**updated.to_dict())
        
    except ValueError as e:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/{model_id}/deprecate", response_model=ModelResponse)
def deprecate_model(
    model_id: str,
    reason: str = Query(..., description="Reason for deprecation"),
    user: str = Depends(get_current_user),
    session = Depends(get_session)
):
    """
    Deprecate a model.
    
    Marks model as deprecated and removes from production if applicable.
    """
    model_repo = ModelRepository(session)
    audit_repo = AuditRepository(session)
    
    model = model_repo.get_by_model_id(model_id)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found"
        )
    
    try:
        deprecated = model_repo.deprecate_model(
            model_id=model_id,
            deprecated_by=user,
            reason=reason
        )
        
        audit_repo.log_action(
            action='model_deprecate',
            resource_type='model',
            resource_id=model_id,
            actor=user,
            details={'reason': reason}
        )
        
        session.commit()
        return ModelResponse(**deprecated.to_dict())
        
    except ValueError as e:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get("/{model_id}/history")
def get_status_history(
    model_id: str,
    session = Depends(get_session)
):
    """
    Get status change history for a model.
    
    Returns chronological list of status transitions.
    """
    model_repo = ModelRepository(session)
    
    model = model_repo.get_by_model_id(model_id)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found"
        )
    
    history = model_repo.get_status_history(model_id)
    return history


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model(
    model_id: str,
    user: str = Depends(get_current_user),
    session = Depends(get_session)
):
    """
    Delete a model (soft delete by deprecating).
    
    Models are never hard-deleted for audit purposes.
    """
    model_repo = ModelRepository(session)
    audit_repo = AuditRepository(session)
    
    model = model_repo.get_by_model_id(model_id)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found"
        )
    
    if model.is_production:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete production model. Deprecate first."
        )
    
    # Soft delete by deprecating
    model_repo.deprecate_model(
        model_id=model_id,
        deprecated_by=user,
        reason="Deleted by user"
    )
    
    audit_repo.log_action(
        action='model_delete',
        resource_type='model',
        resource_id=model_id,
        actor=user
    )
    
    session.commit()