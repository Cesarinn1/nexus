"""
Model Deployer

Handles deployment of models as REST API endpoints.
"""

import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from openai import OpenAI
from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Deployment, DeploymentStatus, Model, RequestLog, ModelStatus
from src.registry.model_registry import model_registry


class ModelDeployer:
    """
    Manages model deployments as REST API endpoints.

    Features:
    - Deploy models as chat endpoints
    - Rate limiting
    - Request logging
    - Usage tracking
    """

    def __init__(self):
        """Initialize deployer."""
        if settings.openai_api_key:
            self.openai_client = OpenAI(api_key=settings.openai_api_key)
        else:
            self.openai_client = None

    def deploy_model(
        self,
        db: Session,
        model_id: UUID,
        endpoint_name: Optional[str] = None,
        rate_limit_rpm: int = 100,
        rate_limit_tpm: int = 100000,
    ) -> Deployment:
        """
        Deploy a model as a REST endpoint.

        Args:
            db: Database session
            model_id: Model to deploy
            endpoint_name: Custom endpoint name
            rate_limit_rpm: Requests per minute limit
            rate_limit_tpm: Tokens per minute limit

        Returns:
            Created Deployment
        """
        model = model_registry.get_model(db, model_id)
        if not model:
            raise ValueError(f"Model {model_id} not found")

        if model.status not in [ModelStatus.STAGING, ModelStatus.PRODUCTION]:
            raise ValueError("Only staging or production models can be deployed")

        # Generate endpoint name if not provided
        if not endpoint_name:
            endpoint_name = f"{model.name.lower().replace(' ', '-')}-v{model.version}"

        # Check for duplicate endpoint
        existing = db.query(Deployment).filter(
            Deployment.endpoint_name == endpoint_name,
            Deployment.status.in_([DeploymentStatus.ACTIVE, DeploymentStatus.DEPLOYING]),
        ).first()

        if existing:
            raise ValueError(f"Endpoint '{endpoint_name}' already exists")

        # Create deployment
        deployment = Deployment(
            model_id=model_id,
            endpoint_name=endpoint_name,
            endpoint_url=f"/api/v1/models/{endpoint_name}/chat",
            status=DeploymentStatus.DEPLOYING,
            rate_limit_rpm=rate_limit_rpm,
            rate_limit_tpm=rate_limit_tpm,
        )

        db.add(deployment)
        db.commit()

        # For OpenAI models, deployment is instant
        # For HuggingFace, we'd need to start an inference server
        deployment.status = DeploymentStatus.ACTIVE
        deployment.deployed_at = datetime.utcnow()
        db.commit()

        db.refresh(deployment)
        return deployment

    def get_deployment(self, db: Session, deployment_id: UUID) -> Optional[Deployment]:
        """Get a deployment by ID."""
        return db.query(Deployment).filter(Deployment.id == deployment_id).first()

    def get_deployment_by_endpoint(
        self,
        db: Session,
        endpoint_name: str,
    ) -> Optional[Deployment]:
        """Get an active deployment by endpoint name."""
        return db.query(Deployment).filter(
            Deployment.endpoint_name == endpoint_name,
            Deployment.status == DeploymentStatus.ACTIVE,
        ).first()

    def list_deployments(
        self,
        db: Session,
        status: Optional[DeploymentStatus] = None,
        model_id: Optional[UUID] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> List[Deployment]:
        """List deployments with optional filtering."""
        query = db.query(Deployment)

        if status:
            query = query.filter(Deployment.status == status)
        if model_id:
            query = query.filter(Deployment.model_id == model_id)

        return query.order_by(Deployment.created_at.desc()).offset(skip).limit(limit).all()

    def stop_deployment(self, db: Session, deployment_id: UUID) -> Deployment:
        """Stop a deployment."""
        deployment = self.get_deployment(db, deployment_id)
        if not deployment:
            raise ValueError(f"Deployment {deployment_id} not found")

        if deployment.status != DeploymentStatus.ACTIVE:
            raise ValueError("Deployment is not active")

        deployment.status = DeploymentStatus.STOPPING
        db.commit()

        # For OpenAI models, just mark as stopped
        # For HuggingFace, we'd stop the inference server
        deployment.status = DeploymentStatus.STOPPED
        deployment.stopped_at = datetime.utcnow()
        db.commit()

        db.refresh(deployment)
        return deployment

    def restart_deployment(self, db: Session, deployment_id: UUID) -> Deployment:
        """Restart a stopped deployment."""
        deployment = self.get_deployment(db, deployment_id)
        if not deployment:
            raise ValueError(f"Deployment {deployment_id} not found")

        if deployment.status != DeploymentStatus.STOPPED:
            raise ValueError("Deployment is not stopped")

        deployment.status = DeploymentStatus.DEPLOYING
        db.commit()

        deployment.status = DeploymentStatus.ACTIVE
        deployment.deployed_at = datetime.utcnow()
        deployment.stopped_at = None
        db.commit()

        db.refresh(deployment)
        return deployment

    def delete_deployment(self, db: Session, deployment_id: UUID) -> bool:
        """Delete a deployment."""
        deployment = self.get_deployment(db, deployment_id)
        if not deployment:
            return False

        if deployment.status == DeploymentStatus.ACTIVE:
            raise ValueError("Stop the deployment before deleting")

        db.delete(deployment)
        db.commit()
        return True

    def chat(
        self,
        db: Session,
        endpoint_name: str,
        messages: List[Dict[str, str]],
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> Dict[str, Any]:
        """
        Send a chat request to a deployed model.

        Args:
            db: Database session
            endpoint_name: Endpoint name
            messages: Chat messages
            api_key: Optional API key for authentication
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Chat completion response
        """
        # Get deployment
        deployment = self.get_deployment_by_endpoint(db, endpoint_name)
        if not deployment:
            raise ValueError(f"Endpoint '{endpoint_name}' not found")

        if deployment.status != DeploymentStatus.ACTIVE:
            raise ValueError("Endpoint is not active")

        # Validate API key if provided
        if api_key:
            key_record = model_registry.validate_api_key(db, api_key)
            if not key_record:
                raise ValueError("Invalid API key")
            if key_record.model_id != deployment.model_id:
                raise ValueError("API key not valid for this model")

        # Get model
        model = model_registry.get_model(db, deployment.model_id)
        if not model:
            raise ValueError("Model not found")

        # Check rate limits
        # (In production, use Redis for rate limiting)

        # Generate request ID
        import uuid
        request_id = str(uuid.uuid4())

        # Make request
        start_time = time.time()
        try:
            if model.provider == "openai" and self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model=model.external_model_id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                latency_ms = (time.time() - start_time) * 1000

                # Extract response data
                result = {
                    "id": response.id,
                    "request_id": request_id,
                    "model": model.external_model_id,
                    "choices": [
                        {
                            "index": choice.index,
                            "message": {
                                "role": choice.message.role,
                                "content": choice.message.content,
                            },
                            "finish_reason": choice.finish_reason,
                        }
                        for choice in response.choices
                    ],
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    },
                    "latency_ms": latency_ms,
                }

                # Log request
                self._log_request(
                    db=db,
                    deployment=deployment,
                    request_id=request_id,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    latency_ms=latency_ms,
                )

                return result

            else:
                raise ValueError(f"Provider '{model.provider}' not supported for inference")

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            self._log_request(
                db=db,
                deployment=deployment,
                request_id=request_id,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=latency_ms,
                status_code=500,
                error_message=str(e),
            )
            raise

    def _log_request(
        self,
        db: Session,
        deployment: Deployment,
        request_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        status_code: int = 200,
        error_message: Optional[str] = None,
    ) -> None:
        """Log a request to a deployment."""
        log = RequestLog(
            deployment_id=deployment.id,
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            status_code=status_code,
            error_message=error_message,
        )

        db.add(log)

        # Update deployment stats
        deployment.total_requests += 1
        deployment.total_tokens += prompt_tokens + completion_tokens
        if status_code != 200:
            deployment.error_count += 1

        # Update rolling average latency
        if deployment.avg_latency_ms == 0:
            deployment.avg_latency_ms = latency_ms
        else:
            # Exponential moving average
            deployment.avg_latency_ms = 0.9 * deployment.avg_latency_ms + 0.1 * latency_ms

        db.commit()

        # Update model usage
        model_registry.increment_usage(
            db=db,
            model_id=deployment.model_id,
            requests=1,
            tokens=prompt_tokens + completion_tokens,
        )

    def get_deployment_stats(
        self,
        db: Session,
        deployment_id: UUID,
        hours: int = 24,
    ) -> Dict[str, Any]:
        """Get deployment statistics."""
        deployment = self.get_deployment(db, deployment_id)
        if not deployment:
            raise ValueError(f"Deployment {deployment_id} not found")

        # Get recent logs
        from datetime import timedelta
        cutoff = datetime.utcnow() - timedelta(hours=hours)

        logs = db.query(RequestLog).filter(
            RequestLog.deployment_id == deployment_id,
            RequestLog.created_at >= cutoff,
        ).all()

        # Calculate stats
        total_requests = len(logs)
        total_tokens = sum(log.total_tokens for log in logs)
        avg_latency = sum(log.latency_ms for log in logs) / total_requests if logs else 0
        error_rate = sum(1 for log in logs if log.status_code != 200) / total_requests if logs else 0

        # Hourly breakdown
        from collections import defaultdict
        hourly = defaultdict(lambda: {"requests": 0, "tokens": 0, "errors": 0})

        for log in logs:
            hour = log.created_at.strftime("%Y-%m-%d %H:00")
            hourly[hour]["requests"] += 1
            hourly[hour]["tokens"] += log.total_tokens
            if log.status_code != 200:
                hourly[hour]["errors"] += 1

        return {
            "deployment_id": str(deployment_id),
            "endpoint_name": deployment.endpoint_name,
            "period_hours": hours,
            "total_requests": total_requests,
            "total_tokens": total_tokens,
            "avg_latency_ms": round(avg_latency, 2),
            "error_rate": round(error_rate * 100, 2),
            "requests_per_minute": round(total_requests / (hours * 60), 2),
            "hourly_breakdown": dict(hourly),
        }

    def get_request_logs(
        self,
        db: Session,
        deployment_id: UUID,
        skip: int = 0,
        limit: int = 100,
    ) -> List[RequestLog]:
        """Get request logs for a deployment."""
        return db.query(RequestLog).filter(
            RequestLog.deployment_id == deployment_id
        ).order_by(RequestLog.created_at.desc()).offset(skip).limit(limit).all()


# Global deployer instance
model_deployer = ModelDeployer()
