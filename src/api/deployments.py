"""
Deployments API Router

REST endpoints for model deployments.
"""

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.database.models import DeploymentStatus
from src.database.postgres import get_db
from src.deployment.deployer import model_deployer


router = APIRouter(prefix="/deployments", tags=["deployments"])


# ============================================================================
# Pydantic Models
# ============================================================================


class DeploymentCreate(BaseModel):
    """Schema for creating a deployment."""
    model_id: UUID
    endpoint_name: Optional[str] = Field(None, max_length=255)
    rate_limit_rpm: int = Field(100, ge=1)
    rate_limit_tpm: int = Field(100000, ge=1)


class DeploymentResponse(BaseModel):
    """Deployment response schema."""
    id: UUID
    model_id: UUID
    endpoint_name: str
    endpoint_url: Optional[str]
    status: str
    rate_limit_rpm: int
    rate_limit_tpm: int
    total_requests: int
    total_tokens: int
    avg_latency_ms: float
    error_count: int
    argos_connected: bool
    argos_monitor_id: Optional[str]
    deployed_at: Optional[str]
    stopped_at: Optional[str]
    created_at: str
    updated_at: str

    class Config:
        from_attributes = True


class DeploymentListResponse(BaseModel):
    """Response for listing deployments."""
    total: int
    deployments: List[DeploymentResponse]


class ChatMessage(BaseModel):
    """Chat message schema."""
    role: str = Field(..., description="Role: system, user, or assistant")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat completion request schema."""
    messages: List[ChatMessage]
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(1000, ge=1, le=4096)


class ChatResponse(BaseModel):
    """Chat completion response schema."""
    id: str
    request_id: str
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]
    latency_ms: float


class DeploymentStatsResponse(BaseModel):
    """Deployment statistics response."""
    deployment_id: str
    endpoint_name: str
    period_hours: int
    total_requests: int
    total_tokens: int
    avg_latency_ms: float
    error_rate: float
    requests_per_minute: float
    hourly_breakdown: Dict[str, Dict[str, int]]


class RequestLogResponse(BaseModel):
    """Request log response schema."""
    id: UUID
    request_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    status_code: int
    error_message: Optional[str]
    created_at: str


# ============================================================================
# Deployment Management Endpoints
# ============================================================================


@router.post("", response_model=DeploymentResponse, status_code=201)
async def create_deployment(
    deployment: DeploymentCreate,
    db: Session = Depends(get_db),
):
    """
    Deploy a model as a REST endpoint.

    The model will be available at `/api/v1/models/{endpoint_name}/chat`.
    """
    try:
        deployed = model_deployer.deploy_model(
            db=db,
            model_id=deployment.model_id,
            endpoint_name=deployment.endpoint_name,
            rate_limit_rpm=deployment.rate_limit_rpm,
            rate_limit_tpm=deployment.rate_limit_tpm,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _deployment_to_response(deployed)


@router.get("", response_model=DeploymentListResponse)
async def list_deployments(
    status: Optional[str] = Query(None, description="Filter by status"),
    model_id: Optional[UUID] = Query(None, description="Filter by model ID"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """List all deployments with optional filtering."""
    status_enum = None
    if status:
        try:
            status_enum = DeploymentStatus(status)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status. Valid: {[s.value for s in DeploymentStatus]}"
            )

    deployments = model_deployer.list_deployments(
        db=db,
        status=status_enum,
        model_id=model_id,
        skip=skip,
        limit=limit,
    )

    return DeploymentListResponse(
        total=len(deployments),
        deployments=[_deployment_to_response(d) for d in deployments],
    )


@router.get("/{deployment_id}", response_model=DeploymentResponse)
async def get_deployment(
    deployment_id: UUID,
    db: Session = Depends(get_db),
):
    """Get a deployment by ID."""
    deployment = model_deployer.get_deployment(db, deployment_id)
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found")

    return _deployment_to_response(deployment)


@router.post("/{deployment_id}/stop", response_model=DeploymentResponse)
async def stop_deployment(
    deployment_id: UUID,
    db: Session = Depends(get_db),
):
    """Stop a deployment."""
    try:
        deployment = model_deployer.stop_deployment(db, deployment_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _deployment_to_response(deployment)


@router.post("/{deployment_id}/restart", response_model=DeploymentResponse)
async def restart_deployment(
    deployment_id: UUID,
    db: Session = Depends(get_db),
):
    """Restart a stopped deployment."""
    try:
        deployment = model_deployer.restart_deployment(db, deployment_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _deployment_to_response(deployment)


@router.delete("/{deployment_id}", status_code=204)
async def delete_deployment(
    deployment_id: UUID,
    db: Session = Depends(get_db),
):
    """Delete a deployment."""
    try:
        deleted = model_deployer.delete_deployment(db, deployment_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Deployment not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return None


@router.get("/{deployment_id}/stats", response_model=DeploymentStatsResponse)
async def get_deployment_stats(
    deployment_id: UUID,
    hours: int = Query(24, ge=1, le=720, description="Hours of history"),
    db: Session = Depends(get_db),
):
    """Get deployment statistics for the specified time period."""
    try:
        stats = model_deployer.get_deployment_stats(db, deployment_id, hours)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return DeploymentStatsResponse(**stats)


@router.get("/{deployment_id}/logs", response_model=List[RequestLogResponse])
async def get_request_logs(
    deployment_id: UUID,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """Get request logs for a deployment."""
    logs = model_deployer.get_request_logs(db, deployment_id, skip, limit)

    return [
        RequestLogResponse(
            id=log.id,
            request_id=log.request_id,
            prompt_tokens=log.prompt_tokens,
            completion_tokens=log.completion_tokens,
            total_tokens=log.total_tokens,
            latency_ms=log.latency_ms,
            status_code=log.status_code,
            error_message=log.error_message,
            created_at=log.created_at.isoformat(),
        )
        for log in logs
    ]


# ============================================================================
# Chat Endpoint (Model Inference)
# ============================================================================


@router.post("/models/{endpoint_name}/chat", response_model=ChatResponse)
async def chat_completion(
    endpoint_name: str,
    request: ChatRequest,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    db: Session = Depends(get_db),
):
    """
    Send a chat completion request to a deployed model.

    This endpoint mimics the OpenAI chat completions API format.

    Authentication:
    - Pass API key in `X-API-Key` header
    - API keys can be created for each model via the models API
    """
    try:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]

        response = model_deployer.chat(
            db=db,
            endpoint_name=endpoint_name,
            messages=messages,
            api_key=x_api_key,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        return ChatResponse(**response)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


# ============================================================================
# Helper Functions
# ============================================================================


def _deployment_to_response(deployment) -> DeploymentResponse:
    """Convert deployment to response schema."""
    return DeploymentResponse(
        id=deployment.id,
        model_id=deployment.model_id,
        endpoint_name=deployment.endpoint_name,
        endpoint_url=deployment.endpoint_url,
        status=deployment.status.value,
        rate_limit_rpm=deployment.rate_limit_rpm,
        rate_limit_tpm=deployment.rate_limit_tpm,
        total_requests=deployment.total_requests,
        total_tokens=deployment.total_tokens,
        avg_latency_ms=deployment.avg_latency_ms,
        error_count=deployment.error_count,
        argos_connected=deployment.argos_connected,
        argos_monitor_id=deployment.argos_monitor_id,
        deployed_at=deployment.deployed_at.isoformat() if deployment.deployed_at else None,
        stopped_at=deployment.stopped_at.isoformat() if deployment.stopped_at else None,
        created_at=deployment.created_at.isoformat(),
        updated_at=deployment.updated_at.isoformat(),
    )
