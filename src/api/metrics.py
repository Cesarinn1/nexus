"""
Metrics API Router

REST endpoints for production metrics and Argos integration.
"""

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.database.postgres import get_db
from src.integrations.argos import argos_integration


router = APIRouter(prefix="/metrics", tags=["metrics"])


# ============================================================================
# Pydantic Models
# ============================================================================


class ArgosConnectionResponse(BaseModel):
    """Response for Argos connection."""
    connected: bool
    monitor_id: Optional[str] = None
    error: Optional[str] = None


class ArgosMetricsResponse(BaseModel):
    """Response for Argos metrics."""
    deployment_id: str
    metrics: Dict[str, Any]
    period_hours: int


class ArgosAlertResponse(BaseModel):
    """Response for Argos alert."""
    id: str
    type: str
    severity: str
    message: str
    status: str
    created_at: str


class SyncStatusResponse(BaseModel):
    """Response for sync status."""
    synced: int
    failed: int


class OverallMetricsResponse(BaseModel):
    """Response for overall platform metrics."""
    total_deployments: int
    active_deployments: int
    total_models: int
    production_models: int
    total_experiments: int
    completed_experiments: int
    total_datasets: int
    total_requests: int
    total_tokens: int
    avg_latency_ms: float


# ============================================================================
# Endpoints
# ============================================================================


@router.get("", response_model=OverallMetricsResponse)
async def get_overall_metrics(
    db: Session = Depends(get_db),
):
    """
    Get overall platform metrics.

    Returns aggregated statistics across all resources.
    """
    from src.database.models import (
        Dataset,
        Deployment,
        DeploymentStatus,
        Experiment,
        ExperimentStatus,
        Model,
        ModelStatus,
    )

    # Count resources
    total_deployments = db.query(Deployment).count()
    active_deployments = db.query(Deployment).filter(
        Deployment.status == DeploymentStatus.ACTIVE
    ).count()

    total_models = db.query(Model).count()
    production_models = db.query(Model).filter(
        Model.status == ModelStatus.PRODUCTION
    ).count()

    total_experiments = db.query(Experiment).count()
    completed_experiments = db.query(Experiment).filter(
        Experiment.status == ExperimentStatus.COMPLETED
    ).count()

    total_datasets = db.query(Dataset).count()

    # Aggregate deployment stats
    from sqlalchemy import func
    stats = db.query(
        func.sum(Deployment.total_requests),
        func.sum(Deployment.total_tokens),
        func.avg(Deployment.avg_latency_ms),
    ).first()

    return OverallMetricsResponse(
        total_deployments=total_deployments,
        active_deployments=active_deployments,
        total_models=total_models,
        production_models=production_models,
        total_experiments=total_experiments,
        completed_experiments=completed_experiments,
        total_datasets=total_datasets,
        total_requests=stats[0] or 0,
        total_tokens=stats[1] or 0,
        avg_latency_ms=round(stats[2] or 0, 2),
    )


@router.post("/deployments/{deployment_id}/argos/connect", response_model=ArgosConnectionResponse)
async def connect_to_argos(
    deployment_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Connect a deployment to Argos monitoring.

    Once connected, metrics will be synced to Argos automatically.
    """
    result = argos_integration.connect_deployment(db, deployment_id)

    if "error" in result:
        return ArgosConnectionResponse(
            connected=False,
            error=result["error"],
        )

    return ArgosConnectionResponse(
        connected=True,
        monitor_id=result.get("id"),
    )


@router.post("/deployments/{deployment_id}/argos/disconnect", response_model=ArgosConnectionResponse)
async def disconnect_from_argos(
    deployment_id: UUID,
    db: Session = Depends(get_db),
):
    """Disconnect a deployment from Argos monitoring."""
    success = argos_integration.disconnect_deployment(db, deployment_id)

    return ArgosConnectionResponse(
        connected=not success,
        error=None if success else "Failed to disconnect",
    )


@router.get("/deployments/{deployment_id}/argos", response_model=ArgosMetricsResponse)
async def get_argos_metrics(
    deployment_id: UUID,
    hours: int = Query(24, ge=1, le=720),
    db: Session = Depends(get_db),
):
    """
    Get Argos metrics for a deployment.

    Requires the deployment to be connected to Argos.
    """
    metrics = argos_integration.get_deployment_metrics(db, deployment_id, hours)

    if "error" in metrics:
        raise HTTPException(status_code=400, detail=metrics["error"])

    return ArgosMetricsResponse(
        deployment_id=str(deployment_id),
        metrics=metrics,
        period_hours=hours,
    )


@router.get("/deployments/{deployment_id}/argos/alerts", response_model=List[ArgosAlertResponse])
async def get_argos_alerts(
    deployment_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Get Argos alerts for a deployment.

    Returns any active or recent alerts from Argos.
    """
    alerts = argos_integration.get_deployment_alerts(db, deployment_id)

    return [
        ArgosAlertResponse(
            id=alert.get("id", ""),
            type=alert.get("type", "unknown"),
            severity=alert.get("severity", "info"),
            message=alert.get("message", ""),
            status=alert.get("status", "unknown"),
            created_at=alert.get("created_at", ""),
        )
        for alert in alerts
    ]


@router.post("/argos/sync", response_model=SyncStatusResponse)
async def sync_all_to_argos(
    db: Session = Depends(get_db),
):
    """
    Sync metrics for all connected deployments to Argos.

    This is typically called by a scheduled task.
    """
    result = argos_integration.sync_all_deployments(db)
    return SyncStatusResponse(**result)


@router.get("/models/{model_id}/usage")
async def get_model_usage(
    model_id: UUID,
    hours: int = Query(24, ge=1, le=720),
    db: Session = Depends(get_db),
):
    """
    Get usage statistics for a specific model.

    Aggregates usage across all deployments of the model.
    """
    from src.database.models import Deployment, RequestLog
    from datetime import datetime, timedelta

    cutoff = datetime.utcnow() - timedelta(hours=hours)

    # Get all deployments for this model
    deployments = db.query(Deployment).filter(Deployment.model_id == model_id).all()

    if not deployments:
        raise HTTPException(status_code=404, detail="Model not found or has no deployments")

    deployment_ids = [d.id for d in deployments]

    # Get request logs
    logs = db.query(RequestLog).filter(
        RequestLog.deployment_id.in_(deployment_ids),
        RequestLog.created_at >= cutoff,
    ).all()

    # Calculate stats
    total_requests = len(logs)
    total_tokens = sum(log.total_tokens for log in logs)
    prompt_tokens = sum(log.prompt_tokens for log in logs)
    completion_tokens = sum(log.completion_tokens for log in logs)
    avg_latency = sum(log.latency_ms for log in logs) / total_requests if logs else 0
    errors = sum(1 for log in logs if log.status_code != 200)

    return {
        "model_id": str(model_id),
        "period_hours": hours,
        "total_requests": total_requests,
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "avg_latency_ms": round(avg_latency, 2),
        "error_count": errors,
        "error_rate": round(errors / total_requests * 100, 2) if total_requests else 0,
        "deployments_count": len(deployments),
    }


@router.get("/experiments/{experiment_id}/metrics")
async def get_experiment_metrics(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Get training metrics for an experiment.

    Returns loss history and other training statistics.
    """
    from src.database.models import Experiment, Evaluation

    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    # Get evaluations
    evaluations = db.query(Evaluation).filter(
        Evaluation.experiment_id == experiment_id
    ).all()

    return {
        "experiment_id": str(experiment_id),
        "status": experiment.status.value,
        "training": {
            "training_loss": experiment.training_loss,
            "validation_loss": experiment.validation_loss,
            "loss_history": experiment.loss_history or [],
            "total_steps": experiment.total_steps,
            "current_step": experiment.current_step,
            "progress_percent": experiment.progress_percent,
        },
        "evaluations": [
            {
                "id": str(e.id),
                "status": e.status,
                "accuracy": e.accuracy,
                "safety_score": e.safety_score,
                "coherence_score": e.coherence_score,
                "hallucination_rate": e.hallucination_rate,
                "improvement_percent": e.improvement_percent,
            }
            for e in evaluations
        ],
    }
