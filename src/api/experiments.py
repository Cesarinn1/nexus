"""
Experiments API Router

REST endpoints for experiment management and training.
"""

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.database.models import ExperimentStatus
from src.database.postgres import get_db
from src.training.pipeline import TrainingPipeline, TrainingProvider


router = APIRouter(prefix="/experiments", tags=["experiments"])
pipeline = TrainingPipeline()


# ============================================================================
# Pydantic Models
# ============================================================================


class ExperimentCreate(BaseModel):
    """Schema for creating an experiment."""
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    dataset_id: UUID
    base_model: str = Field(..., description="Base model to fine-tune")
    provider: str = Field(..., description="Training provider: openai or huggingface")
    hyperparameters: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None


class HyperparametersSchema(BaseModel):
    """Schema for hyperparameters."""
    epochs: Optional[int] = Field(None, ge=1, le=100)
    batch_size: Optional[int] = Field(None, ge=1, le=64)
    learning_rate: Optional[float] = Field(None, gt=0, lt=1)
    # OpenAI specific
    n_epochs: Optional[int] = None
    # HuggingFace specific
    use_lora: Optional[bool] = True
    use_4bit: Optional[bool] = True
    lora_r: Optional[int] = 16
    lora_alpha: Optional[int] = 32
    max_length: Optional[int] = 512


class ExperimentResponse(BaseModel):
    """Experiment response schema."""
    id: UUID
    name: str
    description: Optional[str]
    dataset_id: UUID
    base_model: str
    provider: str
    hyperparameters: Dict[str, Any]
    status: str
    external_job_id: Optional[str]
    progress_percent: float
    current_step: int
    total_steps: Optional[int]
    training_loss: Optional[float]
    validation_loss: Optional[float]
    trained_model_id: Optional[str]
    error_message: Optional[str]
    tags: List[str]
    started_at: Optional[str]
    completed_at: Optional[str]
    created_at: str
    updated_at: str

    class Config:
        from_attributes = True


class ExperimentListResponse(BaseModel):
    """Response for listing experiments."""
    total: int
    experiments: List[ExperimentResponse]


class LossHistoryResponse(BaseModel):
    """Response for loss history."""
    experiment_id: str
    loss_history: List[float]
    steps: List[int]
    current_step: int
    total_steps: Optional[int]


class ExperimentComparisonResponse(BaseModel):
    """Response for experiment comparison."""
    experiments: List[Dict[str, Any]]
    metrics_comparison: Dict[str, Any]


# ============================================================================
# Endpoints
# ============================================================================


@router.post("", response_model=ExperimentResponse, status_code=201)
async def create_experiment(
    experiment: ExperimentCreate,
    db: Session = Depends(get_db),
):
    """
    Create a new training experiment.

    Supported providers:
    - **openai**: Fine-tune GPT models via OpenAI API
    - **huggingface**: Fine-tune open-source models locally

    Example hyperparameters:
    ```json
    {
        "epochs": 3,
        "batch_size": 4,
        "learning_rate": 2e-5,
        "use_lora": true,
        "use_4bit": true
    }
    ```
    """
    try:
        provider = TrainingProvider(experiment.provider.lower())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid provider. Supported: {[p.value for p in TrainingProvider]}"
        )

    try:
        exp = pipeline.create_experiment(
            db=db,
            name=experiment.name,
            dataset_id=experiment.dataset_id,
            base_model=experiment.base_model,
            provider=provider,
            hyperparameters=experiment.hyperparameters,
            description=experiment.description,
            tags=experiment.tags,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _experiment_to_response(exp)


@router.get("", response_model=ExperimentListResponse)
async def list_experiments(
    status: Optional[str] = Query(None, description="Filter by status"),
    provider: Optional[str] = Query(None, description="Filter by provider"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """List all experiments with optional filtering."""
    status_enum = None
    if status:
        try:
            status_enum = ExperimentStatus(status)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status. Valid: {[s.value for s in ExperimentStatus]}"
            )

    provider_enum = None
    if provider:
        try:
            provider_enum = TrainingProvider(provider)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid provider. Valid: {[p.value for p in TrainingProvider]}"
            )

    experiments = pipeline.list_experiments(
        db=db,
        status=status_enum,
        provider=provider_enum,
        skip=skip,
        limit=limit,
    )

    return ExperimentListResponse(
        total=len(experiments),
        experiments=[_experiment_to_response(e) for e in experiments],
    )


@router.get("/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """Get a specific experiment by ID."""
    experiment = pipeline.get_experiment(db, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    return _experiment_to_response(experiment)


@router.post("/{experiment_id}/start", response_model=ExperimentResponse)
async def start_training(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Start training for an experiment.

    The training job will be submitted to the configured provider
    and run asynchronously.
    """
    try:
        experiment = pipeline.start_training(db, experiment_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _experiment_to_response(experiment)


@router.post("/{experiment_id}/cancel", response_model=ExperimentResponse)
async def cancel_training(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """Cancel a running training job."""
    try:
        experiment = pipeline.cancel_training(db, experiment_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _experiment_to_response(experiment)


@router.post("/{experiment_id}/sync", response_model=ExperimentResponse)
async def sync_experiment_status(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """Sync experiment status with the training provider."""
    try:
        experiment = pipeline.sync_status(db, experiment_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _experiment_to_response(experiment)


@router.get("/{experiment_id}/loss", response_model=LossHistoryResponse)
async def get_loss_history(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """Get training loss history for an experiment."""
    experiment = pipeline.get_experiment(db, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    loss_history = experiment.loss_history or []

    return LossHistoryResponse(
        experiment_id=str(experiment.id),
        loss_history=loss_history,
        steps=list(range(1, len(loss_history) + 1)),
        current_step=experiment.current_step or 0,
        total_steps=experiment.total_steps,
    )


@router.post("/{experiment_id}/register", status_code=201)
async def register_model(
    experiment_id: UUID,
    name: Optional[str] = Query(None, description="Model name"),
    description: Optional[str] = Query(None, description="Model description"),
    db: Session = Depends(get_db),
):
    """
    Register a trained model in the model registry.

    The experiment must be completed with a trained model.
    """
    try:
        model = pipeline.register_model(
            db=db,
            experiment_id=experiment_id,
            name=name,
            description=description,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "model_id": str(model.id),
        "name": model.name,
        "version": model.version,
        "status": model.status.value,
    }


@router.post("/compare", response_model=ExperimentComparisonResponse)
async def compare_experiments(
    experiment_ids: List[UUID],
    db: Session = Depends(get_db),
):
    """
    Compare multiple experiments side by side.

    Provide a list of experiment IDs to compare their metrics,
    hyperparameters, and results.
    """
    if len(experiment_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 experiments required for comparison"
        )

    if len(experiment_ids) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 experiments can be compared at once"
        )

    comparison = pipeline.compare_experiments(db, experiment_ids)
    return ExperimentComparisonResponse(**comparison)


@router.delete("/{experiment_id}", status_code=204)
async def delete_experiment(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """Delete an experiment."""
    from src.database.models import Experiment

    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    if experiment.status == ExperimentStatus.RUNNING:
        raise HTTPException(
            status_code=400,
            detail="Cannot delete a running experiment. Cancel it first."
        )

    db.delete(experiment)
    db.commit()
    return None


# ============================================================================
# Helper Functions
# ============================================================================


def _experiment_to_response(exp) -> ExperimentResponse:
    """Convert experiment model to response schema."""
    return ExperimentResponse(
        id=exp.id,
        name=exp.name,
        description=exp.description,
        dataset_id=exp.dataset_id,
        base_model=exp.base_model,
        provider=exp.provider,
        hyperparameters=exp.hyperparameters or {},
        status=exp.status.value,
        external_job_id=exp.external_job_id,
        progress_percent=exp.progress_percent or 0,
        current_step=exp.current_step or 0,
        total_steps=exp.total_steps,
        training_loss=exp.training_loss,
        validation_loss=exp.validation_loss,
        trained_model_id=exp.trained_model_id,
        error_message=exp.error_message,
        tags=exp.tags or [],
        started_at=exp.started_at.isoformat() if exp.started_at else None,
        completed_at=exp.completed_at.isoformat() if exp.completed_at else None,
        created_at=exp.created_at.isoformat(),
        updated_at=exp.updated_at.isoformat(),
    )
