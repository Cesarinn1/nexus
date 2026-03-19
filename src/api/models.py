"""
Models API Router

REST endpoints for model registry management.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.database.models import ModelStatus
from src.database.postgres import get_db
from src.registry.model_registry import model_registry


router = APIRouter(prefix="/models", tags=["models"])


# ============================================================================
# Pydantic Models
# ============================================================================


class ModelCreate(BaseModel):
    """Schema for manually registering a model."""
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    base_model: str
    provider: str
    external_model_id: str
    hyperparameters: Optional[Dict[str, Any]] = None
    training_metrics: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None


class ModelUpdate(BaseModel):
    """Schema for updating a model."""
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    evaluation_metrics: Optional[Dict[str, Any]] = None


class ModelResponse(BaseModel):
    """Model response schema."""
    id: UUID
    name: str
    version: int
    description: Optional[str]
    experiment_id: Optional[UUID]
    base_model: str
    provider: str
    external_model_id: str
    status: str
    hyperparameters: Dict[str, Any]
    training_metrics: Dict[str, Any]
    evaluation_metrics: Dict[str, Any]
    dataset_info: Dict[str, Any]
    total_requests: int
    total_tokens: int
    tags: List[str]
    promoted_at: Optional[str]
    archived_at: Optional[str]
    created_at: str
    updated_at: str

    class Config:
        from_attributes = True


class ModelListResponse(BaseModel):
    """Response for listing models."""
    total: int
    models: List[ModelResponse]


class APIKeyCreate(BaseModel):
    """Schema for creating an API key."""
    name: str = Field(..., min_length=1, max_length=255)
    rate_limit_rpm: Optional[int] = Field(None, ge=1)
    expires_in_days: Optional[int] = Field(None, ge=1)


class APIKeyResponse(BaseModel):
    """API key response schema."""
    id: UUID
    name: str
    key_prefix: str
    is_active: bool
    rate_limit_rpm: Optional[int]
    total_requests: int
    last_used_at: Optional[str]
    expires_at: Optional[str]
    created_at: str


class APIKeyCreatedResponse(APIKeyResponse):
    """Response when creating an API key (includes raw key)."""
    key: str  # Only returned once on creation


class ModelComparisonResponse(BaseModel):
    """Response for model comparison."""
    models: List[Dict[str, Any]]
    metric_comparison: Dict[str, Any]


# ============================================================================
# Endpoints
# ============================================================================


@router.post("", response_model=ModelResponse, status_code=201)
async def register_model(
    model: ModelCreate,
    db: Session = Depends(get_db),
):
    """
    Manually register a model in the registry.

    This is useful for registering models that were trained outside of Nexus.
    """
    registered = model_registry.register_model(
        db=db,
        name=model.name,
        base_model=model.base_model,
        provider=model.provider,
        external_model_id=model.external_model_id,
        description=model.description,
        hyperparameters=model.hyperparameters,
        training_metrics=model.training_metrics,
        tags=model.tags,
    )

    return _model_to_response(registered)


@router.get("", response_model=ModelListResponse)
async def list_models(
    status: Optional[str] = Query(None, description="Filter by status"),
    provider: Optional[str] = Query(None, description="Filter by provider"),
    name: Optional[str] = Query(None, description="Filter by name"),
    tags: Optional[str] = Query(None, description="Filter by tags (comma-separated)"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """List all models with optional filtering."""
    status_enum = None
    if status:
        try:
            status_enum = ModelStatus(status)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status. Valid: {[s.value for s in ModelStatus]}"
            )

    tag_list = [t.strip() for t in tags.split(",")] if tags else None

    models = model_registry.list_models(
        db=db,
        status=status_enum,
        provider=provider,
        name_filter=name,
        tags=tag_list,
        skip=skip,
        limit=limit,
    )

    return ModelListResponse(
        total=len(models),
        models=[_model_to_response(m) for m in models],
    )


@router.get("/{model_id}", response_model=ModelResponse)
async def get_model(
    model_id: UUID,
    db: Session = Depends(get_db),
):
    """Get a model by ID."""
    model = model_registry.get_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    return _model_to_response(model)


@router.get("/name/{name}", response_model=ModelResponse)
async def get_model_by_name(
    name: str,
    version: Optional[int] = Query(None, description="Specific version (latest if not specified)"),
    db: Session = Depends(get_db),
):
    """Get a model by name and optional version."""
    model = model_registry.get_model_by_name(db, name, version)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    return _model_to_response(model)


@router.get("/name/{name}/history", response_model=ModelListResponse)
async def get_model_history(
    name: str,
    db: Session = Depends(get_db),
):
    """Get all versions of a model."""
    models = model_registry.get_model_history(db, name)

    return ModelListResponse(
        total=len(models),
        models=[_model_to_response(m) for m in models],
    )


@router.patch("/{model_id}", response_model=ModelResponse)
async def update_model(
    model_id: UUID,
    update: ModelUpdate,
    db: Session = Depends(get_db),
):
    """Update model metadata."""
    try:
        model = model_registry.update_model(
            db=db,
            model_id=model_id,
            description=update.description,
            tags=update.tags,
            evaluation_metrics=update.evaluation_metrics,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return _model_to_response(model)


@router.post("/{model_id}/promote", response_model=ModelResponse)
async def promote_to_production(
    model_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Promote a model to production.

    This will archive any existing production version of the same model.
    """
    try:
        model = model_registry.promote_to_production(db, model_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _model_to_response(model)


@router.post("/{model_id}/demote", response_model=ModelResponse)
async def demote_to_staging(
    model_id: UUID,
    db: Session = Depends(get_db),
):
    """Demote a model back to staging."""
    try:
        model = model_registry.demote_to_staging(db, model_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _model_to_response(model)


@router.post("/{model_id}/archive", response_model=ModelResponse)
async def archive_model(
    model_id: UUID,
    db: Session = Depends(get_db),
):
    """Archive a model."""
    try:
        model = model_registry.archive_model(db, model_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _model_to_response(model)


@router.post("/{model_id}/unarchive", response_model=ModelResponse)
async def unarchive_model(
    model_id: UUID,
    db: Session = Depends(get_db),
):
    """Restore an archived model to staging."""
    try:
        model = model_registry.unarchive_model(db, model_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _model_to_response(model)


@router.delete("/{model_id}", status_code=204)
async def delete_model(
    model_id: UUID,
    db: Session = Depends(get_db),
):
    """Delete a model from the registry."""
    try:
        deleted = model_registry.delete_model(db, model_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Model not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return None


@router.post("/compare", response_model=ModelComparisonResponse)
async def compare_models(
    model_ids: List[UUID],
    db: Session = Depends(get_db),
):
    """
    Compare multiple models.

    Provide a list of model IDs to compare their metrics and metadata.
    """
    try:
        comparison = model_registry.compare_models(db, model_ids)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return ModelComparisonResponse(**comparison)


# ============================================================================
# API Keys Endpoints
# ============================================================================


@router.post("/{model_id}/api-keys", response_model=APIKeyCreatedResponse, status_code=201)
async def create_api_key(
    model_id: UUID,
    key_data: APIKeyCreate,
    db: Session = Depends(get_db),
):
    """
    Create an API key for a model.

    The raw key is only returned once. Store it securely.
    """
    from datetime import timedelta

    expires_at = None
    if key_data.expires_in_days:
        expires_at = datetime.utcnow() + timedelta(days=key_data.expires_in_days)

    try:
        api_key, raw_key = model_registry.create_api_key(
            db=db,
            model_id=model_id,
            name=key_data.name,
            rate_limit_rpm=key_data.rate_limit_rpm,
            expires_at=expires_at,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return APIKeyCreatedResponse(
        id=api_key.id,
        name=api_key.name,
        key=raw_key,
        key_prefix=api_key.key_prefix,
        is_active=api_key.is_active,
        rate_limit_rpm=api_key.rate_limit_rpm,
        total_requests=api_key.total_requests,
        last_used_at=api_key.last_used_at.isoformat() if api_key.last_used_at else None,
        expires_at=api_key.expires_at.isoformat() if api_key.expires_at else None,
        created_at=api_key.created_at.isoformat(),
    )


@router.get("/{model_id}/api-keys", response_model=List[APIKeyResponse])
async def list_api_keys(
    model_id: UUID,
    db: Session = Depends(get_db),
):
    """List all API keys for a model."""
    keys = model_registry.list_api_keys(db, model_id)

    return [
        APIKeyResponse(
            id=k.id,
            name=k.name,
            key_prefix=k.key_prefix,
            is_active=k.is_active,
            rate_limit_rpm=k.rate_limit_rpm,
            total_requests=k.total_requests,
            last_used_at=k.last_used_at.isoformat() if k.last_used_at else None,
            expires_at=k.expires_at.isoformat() if k.expires_at else None,
            created_at=k.created_at.isoformat(),
        )
        for k in keys
    ]


@router.delete("/{model_id}/api-keys/{key_id}", status_code=204)
async def revoke_api_key(
    model_id: UUID,
    key_id: UUID,
    db: Session = Depends(get_db),
):
    """Revoke an API key."""
    revoked = model_registry.revoke_api_key(db, key_id)
    if not revoked:
        raise HTTPException(status_code=404, detail="API key not found")
    return None


# ============================================================================
# Helper Functions
# ============================================================================


def _model_to_response(model) -> ModelResponse:
    """Convert model to response schema."""
    return ModelResponse(
        id=model.id,
        name=model.name,
        version=model.version,
        description=model.description,
        experiment_id=model.experiment_id,
        base_model=model.base_model,
        provider=model.provider,
        external_model_id=model.external_model_id,
        status=model.status.value,
        hyperparameters=model.hyperparameters or {},
        training_metrics=model.training_metrics or {},
        evaluation_metrics=model.evaluation_metrics or {},
        dataset_info=model.dataset_info or {},
        total_requests=model.total_requests,
        total_tokens=model.total_tokens,
        tags=model.tags or [],
        promoted_at=model.promoted_at.isoformat() if model.promoted_at else None,
        archived_at=model.archived_at.isoformat() if model.archived_at else None,
        created_at=model.created_at.isoformat(),
        updated_at=model.updated_at.isoformat(),
    )
